"""Church Captions - live offline sermon captions (Parakeet TDT 0.6B v2).

Audio in -> voice detector -> Parakeet -> large text on the caption screen.
Nothing here uses the internet.
"""
import base64
import ctypes
import datetime as dt
import difflib
import http.server
import json
import os
import queue
import re
import secrets
import shutil
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sherpa_onnx

import document
import figures
import singing
import voices

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model"
SETTINGS = HERE / "settings.json"
RESUME = HERE / "resume.json"   # what was on screen, across a restart for an update
FIXES = HERE / "word fixes.txt"
RATE = 16000
WIN = 512                 # samples per voice-detector step
PREROLL = int(0.4 * RATE)  # audio kept from before speech was detected
SOFT_MAX = 7.0            # after this many seconds, lock in finished sentences
HARD_MAX = 14.0           # never let one phrase grow longer than this


class Resampler:
    """Streaming low-pass + linear interpolation to 16 kHz."""

    def __init__(self, src):
        self.step = src / RATE
        self.same = src == RATE
        n = 63
        fc = min(0.5, 0.46 * RATE / src)
        t = np.arange(n) - (n - 1) / 2
        h = np.sinc(2 * fc * t) * np.hamming(n)
        self.h = (h / h.sum()).astype(np.float32)
        self.hist = np.zeros(n - 1, np.float32)
        self.tail = np.zeros(0, np.float32)
        self.pos = 0.0

    def __call__(self, x):
        if self.same or not len(x):
            return x
        y = np.concatenate([self.hist, x])
        self.hist = y[-(len(self.h) - 1):]
        f = np.concatenate([self.tail, np.convolve(y, self.h, "valid")])
        if len(f) < 2:
            self.tail = f
            return np.zeros(0, np.float32)
        idx = np.arange(self.pos, len(f) - 1, self.step)
        out = np.interp(idx, np.arange(len(f)), f).astype(np.float32)
        nxt = (idx[-1] + self.step) if len(idx) else self.pos
        keep = min(int(nxt), len(f) - 1)
        self.tail = f[keep:]
        self.pos = nxt - keep
        return out


def load_fixes():
    fixes = []
    try:
        for line in FIXES.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith("#") or "=" not in line:
                continue
            wrong, right = (s.strip() for s in line.split("=", 1))
            if wrong:
                fixes.append((re.compile(r"(?<!\w)" + re.escape(wrong) + r"(?!\w)", re.I), right))
    except OSError:
        pass
    return fixes


def plain(word):
    """A word without its punctuation or capitals, for comparing."""
    return re.sub(r"[^\w']", "", word).lower() or word


def line_up(locked, heard):
    """Match words already on screen to a newer hearing of the same speech.

    Returns (words, to_heard): the locked words with the newer punctuation and
    capitals, and for each locked position 0..n the matching position in heard.
    """
    a, b = [plain(w) for w in locked], [plain(w) for w in heard]
    words, to = list(locked), [0] * (len(a) + 1)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, False).get_opcodes():
        for i in range(i1, i2):
            if op == "equal":
                words[i] = heard[j1 + i - i1]
                to[i + 1] = j1 + i - i1 + 1
            else:
                to[i + 1] = min(j2, j1 + i - i1 + 1)
        if op == "replace" and i2 < len(a):
            to[i2] = j2
    return words, to


# What the model says when it hears a cough, a breath or half a word.
FILLER = re.compile(r"\s*(yeah|yep|okay|mm-hmm|mm|mhm|hmm|uh-huh)\b[.,!?]*\s*", re.I)
SURE = -0.6               # a filler really spoken scores above this, a guess below


def drop_guess(r):
    """Take off a "Yeah" the model only guessed at, at the start of a phrase."""
    m = FILLER.match(r.text)
    odds = list(getattr(r, "ys_log_probs", None) or [])
    if not m or not odds or odds[0] > SURE:
        return r
    tokens, stamps = list(r.tokens), list(r.timestamps)
    k, size = 0, 0
    while k < len(tokens) and size < len(m[0].rstrip()):
        size += len(tokens[k]) if k else len(tokens[k].lstrip())
        k += 1
    text = r.text[m.end():]
    return SimpleNamespace(text=text[:1].upper() + text[1:], tokens=tokens[k:],
                           timestamps=stamps[k:], ys_log_probs=odds[k:])


def drop_echo(r, word):
    """After a cut in the middle of talking, the last word can be heard a second time."""
    tokens, stamps = list(r.tokens), list(r.timestamps)
    k = 1
    while k < len(tokens) and not tokens[k].startswith(" "):
        k += 1
    if (not word or not stamps or len(stamps) != len(tokens) or stamps[0] > 0.2
            or plain("".join(tokens[:k]).strip()) != word):
        return r
    odds = list(getattr(r, "ys_log_probs", None) or [])
    return SimpleNamespace(text="".join(tokens[k:]).strip(), tokens=tokens[k:],
                           timestamps=stamps[k:], ys_log_probs=odds[k:])


CLEAR = -0.3              # a word heard this surely can be shown right away


def sure_words(r, secs):
    """For each word, whether it was heard clearly and is certainly finished."""
    odds = list(getattr(r, "ys_log_probs", None) or [])
    tokens, stamps = list(r.tokens), list(r.timestamps)
    if len(odds) != len(tokens) or not tokens:
        return []
    out = []                                   # [lowest odds, time of its last piece]
    for t, o, at in zip(tokens, odds, stamps):
        if t.startswith(" ") or not out:
            out.append([0.0, at])
        if re.search(r"\w", t):
            out[-1] = [min(out[-1][0], o), at]
    ok = [o > CLEAR for o, _at in out]
    ok[-1] = ok[-1] and secs - out[-1][1] > 0.5     # the newest may be half spoken
    return ok if len(ok) == len(r.text.split()) else []


class Engine:
    """Turns 16 kHz audio into events: ('partial', text) and ('final', text)."""

    def __init__(self, emit, live=True):
        self.emit, self.live = emit, live
        self.fixes = load_fixes()
        n = os.cpu_count() or 2
        threads = max(1, min(4, n - 1), min(6, n // 2))
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(MODEL / "encoder.int8.onnx"),
            decoder=str(MODEL / "decoder.int8.onnx"),
            joiner=str(MODEL / "joiner.int8.onnx"),
            tokens=str(MODEL / "tokens.txt"),
            num_threads=threads, model_type="nemo_transducer")
        c = sherpa_onnx.VadModelConfig()
        c.silero_vad.model = str(MODEL / "silero_vad.onnx")
        c.silero_vad.threshold = 0.4
        c.silero_vad.min_silence_duration = 0.8
        c.silero_vad.min_speech_duration = 0.2
        c.silero_vad.max_speech_duration = 3600
        c.sample_rate = RATE
        self.vad = sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=60)
        self.voices = voices.Voices()
        self.reset()

    def reset(self):
        self.vad.reset()
        self.echo = ""        # the word just before a cut
        self.pending = np.zeros(0, np.float32)
        self.buf = np.zeros(0, np.float32)
        self.speaking = False
        self.last_len = 0
        self.locked = []      # words on screen for this phrase; these never change
        self.before = []      # the previous hearing of this phrase
        self.cost = 0.3       # seconds the last decode took
        self.clock = 0        # samples heard so far
        self.ended = None     # when the last words ended, in samples
        self.pause = 99.0     # quiet seconds before this phrase
        self.fresh = True     # this phrase hasn't been announced yet
        self.sentence = True  # the last phrase finished its sentence
        self.voices.ready()

    def drop(self):
        """Forget the phrase being written, and take it off the screen."""
        if not self.fresh:
            self.emit("final", "")
        self.reset()

    def _open(self, audio):
        """Announce a phrase, with what is needed to tell if a paragraph starts here."""
        if self.fresh:
            self.fresh = False
            self.emit("phrase", (self.pause, self.voices.changed(audio)))

    def _wait(self):
        """After a pause, hold the first words a moment to hear whose voice it is.

        Words never move once shown, so the paragraph has to be settled before them.
        """
        return (self.fresh and self.sentence and self.pause < 99 and self.voices.net
                and len(self.buf) < PREROLL + voices.SHORTEST * RATE)

    def decode(self, audio):
        t = time.perf_counter()
        s = self.rec.create_stream()
        s.accept_waveform(RATE, audio)
        self.rec.decode_stream(s)
        self.cost = time.perf_counter() - t
        return drop_echo(drop_guess(s.result), self.echo)

    def clean(self, text):
        text = re.sub(r"\s+", " ", text).strip()
        for rx, right in self.fixes:
            text = rx.sub(lambda _m, r=right: r, text)
        try:
            return figures.tidy_numbers(text)
        except Exception:                      # never lose words over how a number looks
            return text

    def _partial(self, text, sure=()):
        """Put a word on screen only once two hearings in a row agree on it.

        The newest word always waits, since it may be half spoken. Showing words sooner
        than this was tried: it saved little time and more than doubled the mistakes.
        """
        heard = text.split()
        self.locked, to = line_up(self.locked, heard)
        new = heard[to[-1]:]
        _, was = line_up(self.locked, self.before)
        old = self.before[was[-1]:]
        at = len(heard) - len(new)
        for i, n in enumerate(new):
            again = i < len(new) - 1 and i < len(old) and plain(n) == plain(old[i])
            if not (again or (at + i < len(sure) and sure[at + i])):
                break
            self.locked.append(n)
        self.before = heard
        if self.locked and not self._wait():
            self._open(self.buf[PREROLL:])
            self.emit("partial", self.clean(" ".join(self.locked)))

    def _final(self, text, rest="", audio=None, tail=None, pause=0.0):
        """Finish a phrase. rest is speech already heard that belongs to the next one,
        and tail is its sound."""
        heard, after = text.split(), rest.split()
        words, to = line_up(self.locked, heard + after)
        keep = len(words)
        if after:                              # some locked words belong to the next phrase
            while keep and to[keep] > len(heard):
                keep -= 1
        # The whole phrase has been heard now, so this hearing is the best one. Words that
        # were shown wrong are put right where they stand.
        text = self.clean(" ".join(heard or words[:keep]))
        self.locked, self.before = words[keep:], after
        send = []
        if re.search(r"\w", text):
            self._open(audio)
            send.append(("final", text))
            self.sentence = text.rstrip("\"')\u201d")[-1:] in (".", "?", "!")
            self.voices.learn(audio)
            self.fresh, self.pause = True, pause
            self.ended = self.clock
        elif not self.fresh:
            send.append(("final", ""))
            self.fresh = True
        if self.locked:                        # these stay on screen, so send both together
            if self.fresh:
                self.fresh = False
                send.append(("phrase", (self.pause, self.voices.changed(tail))))
            send.append(("partial", self.clean(" ".join(self.locked))))
        for kind, what in send:
            self.emit(kind, what)

    def feed(self, x):
        """Add audio. Call with everything that is waiting so we never fall behind."""
        self.pending = np.concatenate([self.pending, x])
        n = len(self.pending) // WIN * WIN
        chunk, self.pending = self.pending[:n], self.pending[n:]
        for i in range(0, n, WIN):
            w = chunk[i:i + WIN]
            self.vad.accept_waveform(w)
            while not self.vad.empty():
                self.vad.pop()
            self.buf = np.concatenate([self.buf, w])
            self.clock += len(w)
            now = self.vad.is_speech_detected()
            if now and not self.speaking and self.ended is not None:
                # speech is noticed 0.2 s after it starts, and its end 0.8 s late
                self.pause = max(0.0, (self.clock - self.ended) / RATE + 0.6)
            if self.speaking and not now:
                self.flush()
            elif not self.speaking and not now:
                self.buf = self.buf[-PREROLL:]
            self.speaking = now
        if self.speaking:
            self._update()

    def _update(self):
        secs = len(self.buf) / RATE
        wait = max(0.25, 1.2 * self.cost)
        if (len(self.buf) - self.last_len) / RATE < wait:
            return
        if not self.live and secs < SOFT_MAX:
            return
        self.last_len = len(self.buf)
        r = self.decode(self.buf)
        if secs >= SOFT_MAX:
            cut = self._cut(r, secs)
            if cut:
                k, at = cut
                n = int(at * RATE)
                self._final("".join(r.tokens[:k]), "".join(r.tokens[k:]),
                            self.buf[:n], self.buf[n:],
                            max(0.0, r.timestamps[k] - r.timestamps[k - 1] - 0.25)
                            if k < len(r.timestamps) else 0.0)
                self.buf = self.buf[n:]
                before = "".join(r.tokens[:k]).split()
                self.echo = plain(before[-1]) if before else ""
                self.last_len = 0
                return
        if self.live:
            self._partial(r.text, sure_words(r, secs))

    @staticmethod
    def _cut(r, secs):
        """Where to lock text in during a long run of speech: (token index, time)."""
        tok, ts = list(r.tokens), list(r.timestamps)
        ok = [i for i in range(1, len(tok))
              if tok[i].startswith(" ") and 2.0 < ts[i] < secs - 1.0]
        if not ok:
            return (len(tok), secs) if secs > 2 * HARD_MAX else None
        ends = [i for i in ok if tok[i - 1].strip()[-1:] in (".", "?", "!")]
        if ends:
            i = ends[-1]
        elif secs >= HARD_MAX:
            i = max(ok, key=lambda j: ts[j] - ts[j - 1])
        else:
            return None
        return i, max(ts[i] - 0.08, (ts[i - 1] + ts[i]) / 2)

    def flush(self):
        # only real speech: given silence, the model makes up a word
        heard = self.buf[PREROLL:-int(0.7 * RATE)]   # without the quiet around it
        if self.speaking and len(self.buf) > 0.3 * RATE:
            self._final(self.decode(self.buf).text, audio=heard)
        elif self.locked:
            self._final("", audio=heard)
        self.buf = self.buf[:0]
        self.echo = ""
        self.last_len = 0
        self.locked, self.before = [], []
        self.speaking = False


# ---------------------------------------------------------------- audio input

def list_inputs():
    """[(label, index)] - one entry per input, through the standard Windows mixer."""
    import sounddevice as sd
    sd._terminate()           # rescan, so a freshly plugged-in interface shows up
    sd._initialize()
    apis = sd.query_hostapis()
    order = ["Windows DirectSound", "MME", "Windows WASAPI"]
    names = [a["name"] for a in apis]
    api = next((names.index(n) for n in order if n in names), None)
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and (api is None or d["hostapi"] == api):
            out.append((d["name"], i))
    return out


class Worker(threading.Thread):
    """Owns the audio source and the engine. Posts events to the window's queue."""

    def __init__(self, engine, ui, source, channel, wav=None):
        super().__init__(daemon=True)
        self.engine, self.ui = engine, ui
        self.source, self.channel, self.wav = source, channel, wav
        self.q = queue.Queue()
        self.stop_flag = threading.Event()
        self.level = 0.0
        self.detect = True        # write Singing instead of guessing at the words
        self.music = singing.Listener()
        self.kept, self.song, self.said = [], False, ""

    def hear(self, x):
        """Pass sound on to the engine, unless there is singing."""
        state = self.music.hear(x) if self.detect else "talk"
        if state == "song":
            if not self.song:
                self.song, self.kept, self.said = True, [], ""
                self.engine.drop()             # the few words guessed from the first notes
            what = "\u266a Singing \u266a" if self.music.sung else "\u266a Music \u266a"
            if what != self.said and "Singing" not in self.said:
                self.said = what
                self.ui.put(("phrase", (99.0, False)))
                self.ui.put(("final", what))
        elif state == "maybe":                 # hold it back until we know
            self.kept.append(x)
        else:
            if self.song:                      # talking again: go back to where it started
                self.song = False
                self.engine.reset()
                x = self.music.last[-int(2.5 * RATE):] if self.detect else x
            elif self.kept:
                x = np.concatenate([*self.kept, x])
            self.kept = []
            self.engine.feed(x)

    def mono(self, data):
        if data.shape[1] < 2 or self.channel == "Left":
            x = data[:, 0]
        elif self.channel == "Right":
            x = data[:, 1]
        else:
            x = data[:, :2].mean(axis=1)
        return x.astype(np.float32)

    def run(self):
        try:
            self.engine.reset()
            self.music.ready()
            self.run_file() if self.wav else self.run_live()
            self.engine.flush()
        except Exception as e:                      # show it, never die silently
            self.ui.put(("error", f"{type(e).__name__}: {e}"))
        self.ui.put(("stopped", self))

    def take(self, rs, timeout):
        """Everything waiting in the queue, as 16 kHz mono."""
        parts = [self.q.get(timeout=timeout)]
        while not self.q.empty():
            parts.append(self.q.get_nowait())
        x = np.concatenate([self.mono(p) for p in parts])
        self.level = float(np.abs(x).max()) if len(x) else 0.0
        return rs(x)

    def run_live(self):
        import sounddevice as sd
        while not self.stop_flag.is_set():
            stream = None
            try:
                found = dict(list_inputs())
                if self.source not in found:
                    raise RuntimeError("input is not connected")
                info = sd.query_devices(found[self.source])
                rate = int(info["default_samplerate"])
                rs = Resampler(rate)
                stream = sd.InputStream(
                    device=found[self.source], samplerate=rate,
                    channels=min(2, info["max_input_channels"]), dtype="float32",
                    blocksize=rate // 10,
                    callback=lambda d, *_: self.q.put(d.copy()))
                stream.start()
                self.ui.put(("status", "Listening"))
                while not self.stop_flag.is_set():
                    try:
                        self.hear(self.take(rs, 3))
                    except queue.Empty:
                        raise RuntimeError("no audio is arriving") from None
            except Exception as e:
                self.level = 0.0
                if self.stop_flag.is_set():
                    return
                self.engine.flush()
                self.engine.reset()
                self.ui.put(("status", f"Sound input problem: {e}. Retrying..."))
                self.stop_flag.wait(3)
            finally:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def run_file(self):
        import soundfile as sf
        with sf.SoundFile(self.wav) as f:
            rs = Resampler(f.samplerate)
            n = f.samplerate // 10
            self.ui.put(("status", "Playing test recording (silent)"))
            start, sent = time.monotonic(), 0
            while not self.stop_flag.is_set():
                due = int((time.monotonic() - start) * 10) + 1
                while sent < due:
                    d = f.read(n, dtype="float32", always_2d=True)
                    if not len(d):
                        if not self.q.empty():
                            self.hear(self.take(rs, 1))
                        return
                    self.q.put(d)
                    sent += 1
                if not self.q.empty():
                    self.hear(self.take(rs, 1))
                time.sleep(0.05)


# ---------------------------------------------------------------- shared editing

def one_change(old, new):
    """If an edit swapped just one word or name, return (wrong, right)."""
    a, b = old.split(), new.split()
    ops = [o for o in difflib.SequenceMatcher(None, a, b, False).get_opcodes() if o[0] != "equal"]
    if len(ops) != 1 or ops[0][0] != "replace":
        return None
    _, i1, i2, j1, j2 = ops[0]
    strip = " .,?!;:\"()"
    wrong, right = " ".join(a[i1:i2]).strip(strip), " ".join(b[j1:j2]).strip(strip)
    if not wrong or not right or wrong == right or "=" in wrong + right:
        return None
    return (wrong, right) if i2 - i1 <= 3 and j2 - j1 <= 3 else None


def add_fix(wrong, right):
    """Remember a correction, so the program makes it by itself from now on."""
    wrong, right = " ".join(wrong.split()), " ".join(right.split())
    if not wrong or not right or len(wrong + right) > 120 or "=" in wrong + right \
            or wrong.startswith("#"):
        return False
    try:
        old = FIXES.read_text(encoding="utf-8-sig")
    except OSError:
        old = ""
    keep = [ln for ln in old.splitlines()
            if ln.lstrip().startswith("#") or ln.split("=")[0].strip().lower() != wrong.lower()]
    FIXES.write_text("\n".join([*keep, f"{wrong} = {right}"]) + "\n", encoding="utf-8")
    return True


class Doc:
    """Every finished line, shared by this window and the other computers."""

    def __init__(self, changed=lambda line: None):
        self.cond = threading.Condition()
        self.changed = changed
        self.rev = 0
        self.epoch = secrets.token_hex(4)
        self.lines, self.live, self.busy = [], "", {}

    def _bump(self):
        self.rev += 1
        self.cond.notify_all()
        return self.rev

    def clear(self):
        with self.cond:
            self.epoch = secrets.token_hex(4)
            self.lines, self.live, self.busy = [], "", {}
            self._bump()

    def add(self, text, gap):
        with self.cond:
            self.live = ""
            line = dict(id=len(self.lines), text=text, heard=text, gap=gap, by="",
                        at=f"{dt.datetime.now():%H:%M:%S}", rev=self._bump())
            self.lines.append(line)
            return line["id"]

    def set_live(self, text):
        with self.cond:
            if text != self.live:
                self.live = text
                self._bump()

    def _other(self, i, who):
        name, key, until = self.busy.get(i, ("", None, 0))
        return name if key != who[1] and until > time.monotonic() else ""

    def hold(self, i, who, on=True):
        """Claim a line while it is being fixed. who is (name, private key)."""
        with self.cond:
            if not 0 <= i < len(self.lines):
                return "That line isn't there any more."
            other = self._other(i, who)
            if other:
                return f"{other} is fixing this line."
            had = i in self.busy
            if on:
                self.busy[i] = (who[0], who[1], time.monotonic() + 20)
            else:
                self.busy.pop(i, None)
            if had != on:
                self._bump()
            return ""

    def edit(self, i, text, base, who):
        """Returns (problem, suggested always-fix)."""
        text = tidy(text)
        with self.cond:
            if not 0 <= i < len(self.lines):
                return "That line isn't there any more.", None
            line = self.lines[i]
            if self._other(i, who):
                return f"{self._other(i, who)} is fixing this line.", None
            if line["rev"] != base:
                return "Someone else just changed this line. Here is the newest version.", None
            self.busy.pop(i, None)
            old = line["text"]
            line.update(text=text, by=who[0], rev=self._bump())
            copy = dict(line)
        if text != old:
            self.changed(copy)
        return "", one_change(old, text)

    def put(self, i, text, who):
        """Save what was typed straight into the captions on this computer."""
        with self.cond:
            other = self._other(i, who)
            if other:
                return f"{other} is fixing this line."
            if self.lines[i]["text"] != text:
                self.lines[i].update(text=text, by=who[0], rev=self._bump())
            return ""

    def since(self, rev, epoch, wait=20):
        with self.cond:
            if epoch == self.epoch:
                self.cond.wait_for(lambda: self.rev > rev or self.epoch != epoch, wait)
            now = time.monotonic()
            fresh = epoch != self.epoch
            return dict(rev=self.rev, epoch=self.epoch, reset=fresh, live=self.live,
                        lines=[dict(ln) for ln in self.lines if fresh or ln["rev"] > rev],
                        busy={i: b[0] for i, b in self.busy.items() if b[2] > now})


class Share:
    """Serves the editing page to other computers on the same network."""
    PORT = 8765

    def __init__(self, doc, pin, fixed, build=None):
        self.build = build
        self.doc, self.pin, self.fixed = doc, pin, fixed
        self.people, self.misses = {}, []
        share = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 60

            def log_message(self, *_a):
                pass

            def reply(self, code, body, kind="application/json"):
                data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", kind + "; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Frame-Options", "DENY")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/":
                    self.reply(200, PAGE, "text/html")
                else:
                    self.close_connection = True
                    self.reply(404, {"error": "Not found"})

            def do_POST(self):
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    if not 0 < n <= 20000:
                        raise ValueError
                    d = json.loads(self.rfile.read(n))
                    code, out = share.handle(self.path, d, self.headers.get("X-Key", ""))
                except (ValueError, KeyError, TypeError, AttributeError):
                    self.close_connection = True
                    code, out = 400, {"error": "That request didn't make sense."}
                self.reply(code, out)

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = sys.platform != "win32"

            def handle_error(self, *_a):
                pass                     # a browser closing its tab is not a problem

        self.server = Server(("0.0.0.0", self.PORT), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def handle(self, path, d, key):
        if path == "/join":
            now = time.monotonic()
            self.misses = [t for t in self.misses if now - t < 60]
            if len(self.misses) >= 8:
                return 429, {"error": "Too many wrong PINs. Wait a minute and try again."}
            if not secrets.compare_digest(str(d["pin"]).strip().encode(), self.pin.encode()):
                self.misses.append(now)
                return 403, {"error": "That PIN isn't right."}
            key = secrets.token_urlsafe(24)
            self.people[key] = " ".join(str(d.get("name", "")).split())[:30] or "Another editor"
            return 200, {"key": key}
        if key not in self.people:
            return 401, {"error": "Please join again."}
        who = (self.people[key], key)
        if path == "/news":
            return 200, self.doc.since(int(d["rev"]), str(d["epoch"]))
        if path in ("/hold", "/edit") and d["epoch"] != self.doc.epoch:
            return 409, {"error": "A new transcript was started."}
        if path == "/file":
            name, data = self.build()
            return 200, {"name": name, "data": base64.b64encode(data).decode()}
        if path == "/hold":
            problem = self.doc.hold(int(d["id"]), who, bool(d["on"]))
            return (409, {"error": problem}) if problem else (200, {})
        if path == "/edit":
            problem, offer = self.doc.edit(int(d["id"]), str(d["text"]), int(d["rev"]), who)
            return (409, {"error": problem}) if problem else (200, {"offer": offer})
        if path == "/always":
            ok = add_fix(str(d["wrong"]), str(d["right"]))
            if ok:
                self.fixed()
            return (200, {}) if ok else (400, {"error": "That can't be saved as a fix."})
        return 404, {"error": "Not found"}

    def close(self):
        self.people.clear()
        threading.Thread(target=self.server.shutdown, daemon=True).start()
        self.server.server_close()

    @staticmethod
    def address():
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))       # sends nothing; just picks the network card
            ip = s.getsockname()[0]
        except OSError:
            ip = "127.0.0.1"
        finally:
            s.close()
        return f"http://{ip}:{Share.PORT}"


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Edit captions</title><style>
:root{color-scheme:light}*{box-sizing:border-box}
body{margin:0;font:18px/1.55 "Segoe UI",system-ui,sans-serif;background:#f1ece0;color:#2e2c29}
header{position:sticky;top:0;background:#1f2937;color:#fff;padding:10px 20px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header b{font-size:17px}#state{flex:1;font-size:15px;color:#cbd5e1}#state.bad{color:#fecaca;font-weight:600}
button{font:600 15px "Segoe UI",system-ui,sans-serif;border:0;border-radius:6px;padding:9px 14px;background:#1d4ed8;color:#fff;cursor:pointer}
button.quiet{background:#e2dccd;color:#2e2c29}header button{background:#374151}
button:focus-visible,.line:focus-visible,input:focus-visible{outline:3px solid #60a5fa;outline-offset:1px}
main{max-width:860px;margin:0 auto;padding:16px 20px 140px}
.line{white-space:pre-wrap;padding:8px 12px;border-radius:6px;cursor:text;border-left:4px solid transparent;overflow-wrap:anywhere}
.line:hover{background:#e7e0cf}.line.para{margin-top:18px}.line.mine{border-color:#1d4ed8}
.line small{color:#6b6558;font-size:13px;margin-left:8px}.line.busy{background:#fde9b8;cursor:not-allowed}
.line.gone{color:#6b6558;font-style:italic}#live{padding:8px 16px;color:#6b6558}
textarea{display:block;width:100%;font:inherit;padding:0;border:0;outline:0;background:transparent;color:inherit;resize:none;overflow:hidden}.line.open{background:#fff;border-color:#1d4ed8;box-shadow:0 0 0 1px #d8d0bd}.line.open:hover{background:#fff}
.row{display:flex;gap:8px;margin-top:6px;align-items:center;flex-wrap:wrap}.err{color:#b91c1c;font-size:15px}
#offer{position:fixed;left:0;right:0;bottom:0;background:#fff;border-top:3px solid #1d4ed8;padding:12px 20px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#down{position:fixed;right:24px;bottom:24px}[hidden]{display:none!important}
#join{max-width:360px;margin:12vh auto;padding:0 20px}#join h1{font-size:26px;margin:0 0 14px}
#join label{display:block;margin:12px 0 4px}#join input{width:100%;font:inherit;padding:10px;border:2px solid #a8a08d;border-radius:6px;background:#fff;color:inherit}
#join button{margin-top:18px;width:100%;padding:12px}
</style></head><body>
<form id="join"><h1>Edit captions</h1><label for="pin">PIN from the caption program</label>
<input id="pin" inputmode="numeric" autocomplete="off" required><label for="name">Your name</label>
<input id="name" maxlength="30" autocomplete="off"><button>Join</button><p class="err" id="jerr" role="alert"></p></form>
<div id="app" hidden><header><b>Captions</b><span id="state" role="status"></span><button id="save">Save a copy</button></header>
<main><div id="lines"></div><div id="live"></div></main>
<button id="down" hidden>Jump to live</button>
<div id="offer" hidden><span id="otext"></span><button id="oyes">Always fix it</button><button class="quiet" id="ono">No, just this once</button></div></div>
<script>
const $=id=>document.getElementById(id);let key="",pin="",name="",rev=0,epoch="",lines=[],els=[],open=null,busy={},follow=true,offer=null,beat;
const mem={get(k){try{return sessionStorage.getItem(k)||""}catch(e){return""}},set(k,v){try{sessionStorage.setItem(k,v)}catch(e){}}};
async function call(path,body){const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json","X-Key":key},body:JSON.stringify(body)});
 const d=await r.json();if(!r.ok){const e=new Error(d.error||"Something went wrong.");e.code=r.status;throw e}return d}
const wait=ms=>new Promise(f=>setTimeout(f,ms));
async function join(){key=(await call("/join",{pin,name})).key}
$("join").onsubmit=async e=>{e.preventDefault();pin=$("pin").value.trim();name=$("name").value.trim();$("jerr").textContent="";
 try{await join();mem.set("pin",pin);mem.set("name",name);start()}catch(x){$("jerr").textContent=x.code?x.message:"Can't reach the caption program."}};
function start(){$("join").hidden=true;$("app").hidden=false;news()}
function say(t,bad){$("state").textContent=t;$("state").className=bad?"bad":""}
async function news(){for(;;){try{const d=await call("/news",{rev,epoch});say("Click anywhere and type. Enter saves, Esc cancels.");take(d)}
 catch(x){if(x.code===401){try{await join();continue}catch(y){if(y.code===403){location.reload();mem.set("pin","");return}}}
 say("Lost the caption program. Trying again...",true);await wait(2000)}}}
function take(d){if(d.reset){open=null;clearInterval(beat);lines=[];els=[];$("lines").replaceChildren()}rev=d.rev;epoch=d.epoch;busy=d.busy;
 for(const l of d.lines){lines[l.id]=l;if(!els[l.id]){const e=els[l.id]=document.createElement("div");e.tabIndex=0;e.onclick=k=>edit(l.id,spot(e,k));
  e.onkeydown=k=>{if(k.target===e&&k.key==="Enter"){k.preventDefault();edit(l.id)}};$("lines").append(e)}}
 lines.forEach((l,i)=>{if(open!==i)draw(i)});$("live").textContent=d.live;if(follow&&open===null)bottom()}
function draw(i){const l=lines[i],e=els[i],b=open!==i&&busy[i];e.className="line"+(l.gap==="\n"?" para":"")+(b?" busy":"")+(l.by?" mine":"")+(l.text?"":" gone");
 const n=document.createElement("small");n.textContent=b?b+" is fixing this":l.by?"fixed by "+l.by:"";e.replaceChildren(l.text||"(removed)",n)}
function bottom(){scrollTo(0,document.body.scrollHeight)}
function spot(e,k){const p=document.caretPositionFromPoint?document.caretPositionFromPoint(k.clientX,k.clientY):null,q=!p&&document.caretRangeFromPoint?document.caretRangeFromPoint(k.clientX,k.clientY):null;
 const n=p?p.offsetNode:q&&q.startContainer,o=p?p.offset:q&&q.startOffset;return n&&n===e.firstChild?o:null}
let saving=null;
async function edit(i,at){if(open===i)return;if(open!==null)await saveNow();if(saving)await saving;if(open!==null)return;
 try{await call("/hold",{id:i,on:true,epoch})}catch(x){say(x.message,true);return}
 open=i;const base={rev:lines[i].rev},e=els[i],t=document.createElement("textarea"),m=document.createElement("div");
 t.value=lines[i].text;t.rows=1;t.setAttribute("aria-label","Fix this line");m.className="err";e.className="line open";e.replaceChildren(t,m);
 const fit=()=>{t.style.height="auto";t.style.height=t.scrollHeight+"px"};fit();t.focus({preventScroll:true});const c=at==null?t.value.length:at;t.setSelectionRange(c,c);
 beat=setInterval(()=>call("/hold",{id:i,on:true,epoch}).catch(()=>{}),8000);
 const save=async()=>{const v=t.value.trim();if(v===lines[i].text)return close(true);try{const d=await call("/edit",{id:i,text:v,rev:base.rev,epoch});
  lines[i]={...lines[i],text:v,by:name||"you"};close(false);if(d.offer)ask(d.offer)}
  catch(x){m.textContent=x.code?x.message:"Not saved yet: can't reach the caption program. Press Enter to try again.";if(x.code===409&&lines[i].rev!==base.rev){base.rev=lines[i].rev;m.textContent+=' Now: "'+lines[i].text+'"'}}};
 t.save=()=>saving||(saving=save().finally(()=>{saving=null}));t.oninput=fit;t.onblur=()=>{if(open===i)t.save()};
 t.onkeydown=async k=>{if(k.key==="Enter"&&!k.shiftKey){k.preventDefault();t.save()}else if(k.key==="Escape"){t.onblur=null;close(true)}
  else if(k.key==="ArrowUp"&&t.selectionEnd===0&&i>0){k.preventDefault();edit(i-1)}else if(k.key==="ArrowDown"&&t.selectionStart===t.value.length&&i<lines.length-1){k.preventDefault();edit(i+1,0)}}}
async function saveNow(){const t=open!==null&&els[open].querySelector("textarea");if(t)await t.save()}
async function close(release){const i=open;if(i===null)return;open=null;clearInterval(beat);draw(i);if(release)try{await call("/hold",{id:i,on:false,epoch})}catch(x){}if(follow)bottom()}
function ask(o){offer=o;$("otext").textContent='Always change "'+o[0]+'" to "'+o[1]+'" from now on?';$("offer").hidden=false}
$("ono").onclick=()=>{$("offer").hidden=true};$("oyes").onclick=async()=>{try{await call("/always",{wrong:offer[0],right:offer[1]});$("offer").hidden=true}catch(x){$("otext").textContent=x.message}};
addEventListener("scroll",()=>{follow=innerHeight+scrollY>=document.body.scrollHeight-80;$("down").hidden=follow},{passive:true});$("down").onclick=()=>{follow=true;bottom()};
$("save").onclick=async()=>{try{const f=await call("/file",{}),raw=atob(f.data),b=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)b[i]=raw.charCodeAt(i);const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([b],{type:"application/vnd.openxmlformats-officedocument.wordprocessingml.document"}));a.download=f.name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}catch(e){alert("That didn't save. Try again.")}};
pin=mem.get("pin");name=mem.get("name");$("name").value=name;if(pin)join().then(start,()=>{});
</script></body></html>"""


# ---------------------------------------------------------------- windows

def monitors():
    """[(x, y, w, h)] with the main screen first."""
    if sys.platform != "win32":
        return []
    from ctypes import wintypes
    found = []
    proto = ctypes.WINFUNCTYPE(ctypes.c_int, wintypes.HMONITOR, wintypes.HDC,
                               ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    def cb(_m, _dc, r, _p):
        r = r.contents
        found.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
        return 1
    ctypes.windll.user32.EnumDisplayMonitors(None, None, proto(cb), 0)
    return sorted(found, key=lambda m: (m[:2] != (0, 0), m[0], m[1]))


def version():
    try:
        return json.loads((HERE / "version.json").read_text())["version"]
    except (OSError, ValueError, KeyError):
        return "?"


def dark_title(window, dark):
    """Match the Windows title bar to the caption colors."""
    if sys.platform == "win32":
        try:
            window.update_idletasks()
            on = ctypes.c_int(1 if dark else 0)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(ctypes.windll.user32.GetParent(window.winfo_id())),
                20, ctypes.byref(on), 4)
        except Exception:
            pass


def dress(root, app_id):
    """Use our own icon on the window and the taskbar."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
            root.iconbitmap(default=str(HERE / "icon.ico"))
        except Exception:
            pass


def keep_awake(on):
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(
            0x80000000 | (0x1 | 0x2 if on else 0))


# Background and letter colors. The soft pairs are easier on the eyes.
THEMES = {"soft dark": ("#1c1f24", "#d8d4c7"), "soft light": ("#f1ece0", "#2e2c29"),
          "dark": ("black", "white"), "light": ("white", "black")}
FONTS = ["Segoe UI", "Verdana", "Calibri", "Georgia"]
WEIGHTS = ["Thin", "Medium", "Bold"]


def caption_font(name, weight, size):
    px = -int(size * 1.33)
    if weight == "Medium" and name == "Segoe UI":
        return ("Segoe UI Semibold", px)       # the only one with an in-between weight
    return (name, px, "bold" if weight == "Bold" else "normal")


# Words that are safe to lower-case when a sentence carries on after a pause.
SMALL = set("""a an the and but or nor so for yet of to in on at by with from into that which who
whom whose when where while if then than as because since until although though after before is
are was were be been has have had do does did will would can could should may might must not only
it its he she they we you his her their our your this these those there what how why all some
any each every enough just even also very""".split())


def tidy(text):
    """Clean up spacing but keep line breaks a person typed."""
    return "\n".join(" ".join(ln.split()) for ln in str(text).split("\n")).strip()[:4000]


# Typing goes straight into the caption text. This keeps it out of the words that
# are still being written at the bottom, and reports every change.
GUARD = r"""
rename %(w)s %(w)s_inner
proc %(w)s {cmd args} {
  if {!$::cc_ours && ($cmd eq "insert" || $cmd eq "delete" || $cmd eq "replace")} {
    set a [lindex $args 0]
    if {[%(w)s_inner compare $a > live] || ($cmd ne "insert" && [%(w)s_inner compare $a >= live])} {
      event generate %(w)s <<TooSoon>> -when tail
      return
    }
    if {$cmd ne "insert" && [llength $args] > 1 && [%(w)s_inner compare [lindex $args 1] > live]} {
      set args [lreplace $args 1 1 live]
    }
    event generate %(w)s <<Typed>> -when tail
  }
  return [uplevel 1 [linsert $args 0 %(w)s_inner $cmd]]
}
"""


def blend(a, b, part):
    """A color part of the way from a to b."""
    return "#" + "".join(f"{round(x + (y - x) * part):02x}" for x, y in zip(a, b))


# Ways a speaker often opens a new thought.
TURN = re.compile(r"(now|so then|but now|let's|let us|turn (with me |now )?to|first of all|first|"
                  r"second|third|secondly|thirdly|finally|lastly|in closing|in conclusion|"
                  r"another|next|as we close|today|this morning|good morning)\b", re.I)


class Paragraphs:
    """Decides where a new paragraph starts, going by how this speaker pauses."""
    SHORT, USUAL, LONG = 120, 350, 700        # letters
    ENOUGH = 1000                             # by now, any sentence end will do

    def __init__(self):
        self.pauses, self.pause, self.other = [], 99.0, False

    def phrase(self, pause, other):
        self.pause, self.other = pause, other
        if 0.8 <= pause < 8:
            self.pauses = [*self.pauses, pause][-40:]

    def starts(self, length, done, text):
        """Should a paragraph start here? length is the letters in the one so far."""
        if self.other or self.pause >= 99:     # another voice, or captions were stopped
            return True
        if not done:
            return False
        if length > self.ENOUGH:
            return True
        usual = float(np.percentile(self.pauses, 35)) if len(self.pauses) >= 6 else 1.1
        need = min(2.4, max(1.5, 1.5 * usual))
        if length < self.SHORT:
            return self.pause > 4
        need = float(np.interp(length, (self.SHORT, self.USUAL, self.LONG),
                               (1.35 * need, need, 0.8)))
        return self.pause * (1.5 if TURN.match(text) else 1) >= need


class CaptionText:
    """Captions that flow as paragraphs, glide upward, and can be edited while they run."""
    FADE = 7              # the newest letters fade in over this many
    KEEP = 1500           # paragraphs kept for scrolling back

    def __init__(self, tk, parent, pad=(18, 14), editable=False, margins=None, moved=None):
        self.editable, self.pad = editable, pad
        self.margins, self.moved = list(margins or (0.0, 0.0)), moved
        self.frame = tk.Frame(parent, bd=0)
        self.text = tk.Text(self.frame, wrap="word", bd=0, width=1, height=1, padx=0,
                            pady=pad[1], highlightthickness=0, takefocus=0, undo=False,
                            exportselection=False, cursor="xterm" if editable else "arrow",
                            state="normal" if editable else "disabled")
        self.grips = [self._grip(tk, side) for side in (0, 1)] if moved else []
        self.jump = tk.Button(self.frame, text="Jump to live", command=self.live_again,
                              font=("Segoe UI", 12, "bold"), bg="#2563eb", fg="white",
                              bd=0, highlightthickness=0, padx=16, pady=8)
        self.note = tk.Label(self.frame, bg="#2563eb", fg="white", padx=14, pady=7,
                             font=("Segoe UI", 11, "bold"))
        self.note_off = None
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>", "<B1-Motion>"):
            self.text.bind(ev, lambda _e: self.text.after(30, self._scrolled), add="+")
        self.frame.bind("<Configure>", lambda _e: self._margins())
        self.frame.bind("<MouseWheel>", self._wheel)
        self.text.mark_set("live", "1.0")
        self.text.tag_configure("fixed", background="#2563eb", foreground="white")
        self.text.tk.eval("set ::cc_ours 0")
        if editable:
            self.text.tk.eval(GUARD % {"w": self.text._w})
        self.shown, self.px = [], 40
        self.following, self.editing = True, False
        self.clear()
        self._glide()

    # writing without setting off the guard
    def __enter__(self):
        self.text.tk.eval("set ::cc_ours 1")
        if not self.editable:
            self.text.configure(state="normal")

    def __exit__(self, *_a):
        self.text.tk.eval("set ::cc_ours 0")
        if not self.editable:
            self.text.configure(state="disabled")

    # scrolling --------------------------------------------------------
    def page(self, way):
        self.text.yview_scroll(way, "pages")
        self._scrolled()

    def _scrolled(self):
        self.following = self.text.yview()[1] >= 0.9999
        self._jump_button()

    def _jump_button(self):
        if self.following:
            self.jump.place_forget()
        else:
            self.jump.place(relx=0.5, rely=1.0, y=-20, anchor="s")

    def live_again(self):
        self.following = True
        self._jump_button()
        self.text.see("end")

    def _glide(self):
        """Ease the text upward a few pixels at a time instead of jumping a whole line."""
        wait = 40
        t = self.text
        if self.following and t.yview()[1] < 1.0:
            h = t.winfo_height()
            left = int(t.tk.call(t._w, "count", "-ypixels", f"@0,{h}", "end")) + self.px
            step = max(1, min(left // 9 + 1, self.px))
            spot = t.bbox("insert") if self.editing else None
            if left > 3 * h and not self.editing:
                t.see("end")                   # far behind: go straight there
            elif not (self.editing and (spot is None or spot[1] < self.pad[1] + step)):
                t.yview_scroll(step, "pixels")  # unless it would push the cursor off screen
            wait = 15
        t.after(wait, self._glide)

    def say(self, words, ms=2500):
        """A short note over the captions, for whoever is editing."""
        self.note["text"] = words
        self.note.place(relx=0.5, y=14, anchor="n")
        if self.note_off:
            self.note.after_cancel(self.note_off)
        self.note_off = self.note.after(ms, self.note.place_forget)

    # look -------------------------------------------------------------
    def _grip(self, tk, side):
        """A handle on the left (0) or right (1) margin, to drag it."""
        g = tk.Frame(self.frame, width=16, cursor="sb_h_double_arrow")
        g.line = tk.Frame(g, width=3, cursor="sb_h_double_arrow")
        g.held = False

        def look(on):
            g.line.configure(bg="#3b82f6" if on else self.faint)
            g.line.place(relx=0.5, rely=0.5, anchor="center", width=3,
                         **(dict(relheight=1.0, height=0) if on else dict(relheight=0, height=70)))

        def drag(e):
            w = max(1, self.frame.winfo_width())
            x = e.x_root - self.frame.winfo_rootx()
            part = (x if side == 0 else w - x) / w
            room = 1 - self.margins[1 - side] - 0.2     # leave at least a fifth for the words
            self.margins[side] = round(max(0.0, min(room, part)), 4)
            self._margins()

        def hold(on):
            g.held = on
            look(on)
            if not on:
                self.moved()
        for w in (g, g.line):
            w.bind("<Enter>", lambda _e: look(True))
            w.bind("<Leave>", lambda _e: look(g.held))
            w.bind("<Button-1>", lambda _e: hold(True))
            w.bind("<B1-Motion>", drag)
            w.bind("<ButtonRelease-1>", lambda _e: hold(False))
            w.bind("<MouseWheel>", self._wheel)
        g.look = look
        return g

    def _wheel(self, e):
        self.text.yview_scroll(-1 if e.delta > 0 else 1, "units")
        self._scrolled()

    def set_margins(self, left, right):
        self.margins = [left, right]
        self._margins()

    def _margins(self):
        w = self.frame.winfo_width()
        left = max(self.pad[0], int(self.margins[0] * w))
        right = max(self.pad[0], int(self.margins[1] * w))
        # With almost no margin, keep the words above the Pause button.
        foot = -50 if self.moved and right < 130 else 0
        self.text.place(x=left, y=0, width=max(80, w - left - right), relheight=1.0, height=foot)
        for g, x in zip(self.grips, (left - 14, w - right + 14)):
            g.place(x=x, y=0, anchor="n", relheight=1.0)
        if self.following:
            self.text.after_idle(lambda: self.text.see("end"))

    def style(self, size, theme, font="Segoe UI", weight="Thin"):
        bg, fg = THEMES[theme]
        self.px = int(size * 1.33)
        self.text.configure(bg=bg, fg=fg, font=caption_font(font, weight, size),
                            insertbackground=fg, insertwidth=max(2, size // 12),
                            selectbackground="#2563eb", selectforeground="white",
                            inactiveselectbackground="#2563eb",
                            spacing2=size // 3, spacing3=size)
        self.text.tag_configure("unseen", foreground=bg)
        ends = [[v // 257 for v in self.text.winfo_rgb(x)] for x in (bg, fg)]
        for k in range(1, self.FADE):
            self.text.tag_configure(f"fade{k}", foreground=blend(*ends, k / self.FADE))
        self.frame.configure(bg=bg)
        self.faint = "#4a4d52" if theme.endswith("dark") else "#c9c2b2"
        for g in self.grips:
            g.configure(bg=bg)
            g.look(False)
        self._margins()
        if self.following:
            self.text.see("end")

    # text -------------------------------------------------------------
    def clear(self):
        with self:
            self.text.delete("1.0", "end")
            self.text.mark_set("live", "1.0")
        self.shown = []
        self.length, self.gap = 0, None
        self.paras = Paragraphs()
        self.live_again()

    def show(self, kind, text, line=None, typed=None, solid=0, ahead="", exact=False):
        """Draw a phrase at the bottom. Returns (gap, text) as drawn.

        typed is how far the writing has come, in letters; the last few are still fading
        in, so it runs to FADE past the end. The rest of the word is there but
        invisible, so a word never starts on one line and then hops to the next.
        """
        t = self.text
        before = t.get("live linestart", "live").rstrip()[-1:]
        first = t.compare("live", "==", "1.0")
        done = before in (".", "?", "!", ")", "")
        if text and self.gap is None:          # decide once per phrase how it joins on
            if first or t.get("live-1c") == "\n":
                self.gap = ""
            elif self.paras.starts(self.length, done, ahead or text):
                self.gap, self.length = "\n", 0
            else:
                self.gap = "" if t.get("live-1c").isspace() else " "
        if exact:
            pass
        elif text and not done and not first and self.gap != "\n":
            word = text.split(" ", 1)[0]       # the same sentence is carrying on
            if word.istitle() and word.lower() in SMALL:
                text = text[0].lower() + text[1:]
        elif text and done:
            text = text[0].upper() + text[1:]  # a new sentence
        gap = self.gap or ""
        new, old = (gap + text if text else ""), t.get("live", "end-1c")
        caret = t.index("insert")
        with self:
            t.mark_gravity("live", "left")
            # Change only the words that differ; everything else stays where it is.
            a, b = re.findall(r"\s+|\S+", old), re.findall(r"\s+|\S+", new)
            for op, i1, i2, j1, j2 in reversed(
                    difflib.SequenceMatcher(None, a, b, False).get_opcodes()):
                if op != "equal":
                    at = len("".join(a[:i1]))
                    size = len("".join(a[i1:i2]))
                    if size:
                        t.delete(f"live+{at}c", f"live+{at + size}c")
                    if j2 > j1:
                        t.insert(f"live+{at}c", "".join(b[j1:j2]))
            for tag in ("unseen", *(f"fade{k}" for k in range(1, self.FADE))):
                t.tag_remove(tag, "live", "end")
            if text and typed is not None:
                base = len(gap)
                if typed < len(text):
                    t.tag_add("unseen", f"live+{base + typed}c", "end-1c")
                for k in range(1, self.FADE):
                    if solid <= typed - k < len(text):
                        t.tag_add(f"fade{k}", f"live+{base + typed - k}c")
            if t.compare(caret, "<=", "live"):
                t.mark_set("insert", caret)    # the typing cursor stays put
            if kind == "final":
                if text:
                    if line is not None:
                        name = f"s{line}"
                        t.mark_set(name, f"live+{len(gap)}c")
                        t.mark_gravity(name, "left")
                        self.shown.append(line)
                    t.mark_set("live", "end-1c")
                    self.length += len(text)
                self.gap = None
                extra = int(t.index("end-1c").split(".")[0]) - self.KEEP
                if extra > 0 and self.following and not self.editing:
                    cut = f"{extra + 1}.0"
                    self.shown = [i for i in self.shown if t.compare(f"s{i}", ">=", cut)]
                    t.delete("1.0", cut)
            t.mark_gravity("live", "right")    # typing at the very end goes before it
        return gap, text

    def _span(self, at):
        """Start and end of the line at position `at` in self.shown."""
        i = self.shown[at]
        return f"s{i}", f"s{self.shown[at + 1]}" if at + 1 < len(self.shown) else "live"

    def line_here(self):
        """The line the typing cursor is in, or None."""
        lo, hi = 0, len(self.shown)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.text.compare(f"s{self.shown[mid]}", "<=", "insert"):
                lo = mid + 1
            else:
                hi = mid
        return self.shown[lo - 1] if lo else None

    def read(self):
        """Every line as it is on screen now: {number: text}."""
        return {i: tidy(self.text.get(*self._span(n))) for n, i in enumerate(self.shown)}

    def fix(self, line, text, light=True):
        """Put a correction from somewhere else on screen, lighting up what changed."""
        if line not in self.shown:             # cleared or scrolled off long ago
            return
        t = self.text
        start, end = self._span(self.shown.index(line))
        raw = t.get(start, end)
        old = raw.rstrip()
        at = t.index(start)
        with self:
            t.delete(at, f"{at}+{len(old)}c")
            t.insert(at, text)
        a, b = re.findall(r"\S+", old), list(re.finditer(r"\S+", text))
        words = [m[0] for m in b]
        for op, _i, _j, j1, j2 in difflib.SequenceMatcher(None, a, words, False).get_opcodes():
            if light and op in ("replace", "insert"):
                t.tag_add("fixed", f"{at}+{b[j1].start()}c", f"{at}+{b[j2 - 1].end()}c")
        t.after(2500, lambda: t.tag_remove("fixed", "1.0", "end"))


def part_of_day(when):
    """Such as Sunday morning."""
    part = "morning" if when.hour < 12 else "afternoon" if when.hour < 17 else "evening"
    return f"{when:%A} {part}"


def long_date(when):
    return f"{when:%B} {when.day}, {when.year}"


def file_safe(name):
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", " ".join(name.split())).strip(" .")[:80]


def copy_new(source, target, done, renamed=()):
    """Copy transcripts that are new or changed since last time. Returns what is there now.

    done is {file name: time it was changed}, so one deleted from the target stays gone.
    """
    target = Path(target)
    if not target.is_dir():
        raise OSError("that folder isn't there right now")
    done = dict(done)
    for old, new in renamed:
        if old in done:
            del done[old]
            if (target / old).exists():
                (target / old).replace(target / new)
    for f in sorted(source.glob("*.docx")):
        if f.name.startswith("~$"):           # Word has a file open
            continue
        when = f.stat().st_mtime_ns
        if done.get(f.name) != when:
            part = target / (f.name + ".part")
            shutil.copyfile(f, part)
            part.replace(target / f.name)
            done[f.name] = when
    return done


class App:
    """One window: the captions, with every control in the sidebar."""
    BG, CARD, KEY, HOVER = "#0f1217", "#1a1f27", "#2a313c", "#384252"
    INK, DIM, BLUE = "#e8eaee", "#8b95a5", "#2563eb"
    GREEN, RED = "#15803d", "#b91c1c"
    LIT = {KEY: HOVER, BG: CARD, GREEN: "#1a9447", RED: "#d12f2f", BLUE: "#3b76f2",
           "#1d4ed8": "#3565e0", "white": "#e3e9f5"}
    PAD = 16

    def __init__(self, tk, ttk, filedialog, messagebox):
        self.tk, self.messagebox, self.filedialog = tk, messagebox, filedialog
        self.events = queue.Queue()
        self.engine = self.worker = self.transcript = self.wav = None
        self.engines = {}
        self.again = self.updated = False
        self.why = ""
        self.alert = self.share = self.later = None
        self.go_on = self.again_after = False
        self.doc = Doc(lambda line: self.events.put(("fixed", line)))
        self.me = ("Church PC", "here")
        self.typed, self.before, self.undos, self.offers = 0.0, {}, [], []
        self.pace, self.out, self.next, self.slow = [], 0.0, 0.0, 0.0
        self.rate, self.drawn, self.solid = 0.0, "", 0
        self.came, self.every = 0.0, 0.35
        self.late = 0.0
        self.seen = 0                          # letters of this phrase written so far
        try:
            self.cfg = json.loads(SETTINGS.read_text())
        except (OSError, ValueError):
            self.cfg = {}

        c = self.cfg.get("copies")
        self.copies = {k: v for k, v in c.items() if isinstance(v, dict)} \
            if isinstance(c, dict) else {}
        self.copying = threading.Lock()
        self.renamed = {}                      # copy folder: [(old name, new name)]
        self.preacher, self.began = "", None
        self.kind, self.ending, self.unsaved = "Service", False, False
        p = self.cfg.get("preachers")
        self.preachers = [x for x in p if isinstance(x, str)][:12] if isinstance(p, list) else []

        def pick(key, allowed, default):
            return self.cfg.get(key) if self.cfg.get(key) in allowed else default

        r = self.root = tk.Tk()
        import look
        self.look_ = look
        self.W = int(360 * max(1.0, r.winfo_fpixels("1i") / 96))
        self.ROOM = self.W - 4 * self.PAD      # width inside a section
        r.title(f"Church Captions {version()}")
        dress(r, "ChurchCaptions.Main")
        r.minsize(640, 400)
        r.protocol("WM_DELETE_WINDOW", self.quit)
        self.size = tk.IntVar(value=self.cfg.get("size", 48))
        self.live = bool(self.cfg.get("live", True))
        self.detect = bool(self.cfg.get("detect", True))
        self.input = tk.StringVar(value=self.cfg.get("input", ""))
        self.theme = pick("theme", THEMES, "soft dark")
        self.font = pick("font", FONTS, FONTS[0])
        self.weight = pick("weight", WEIGHTS, "Thin")
        self.channel = pick("channel", ("Both", "Left", "Right"), "Both")
        self.model = pick("model", ("Parakeet", "Whisper"), "Parakeet")
        self.place()

        self.build_side(r)
        m = self.cfg.get("margins")
        ok = isinstance(m, list) and len(m) == 2 and all(
            isinstance(x, (int, float)) and 0 <= x <= 0.8 for x in m) and sum(m) <= 0.81
        self.caps = CaptionText(tk, r, (30, 32), editable=True, moved=self.save,
                                margins=m if ok else (0.15, 0.15))
        self.caps.frame.pack(side="left", fill="both", expand=True)
        self.hold_b = self.key(self.caps.frame, "", self.toggle, size=11, bold=True,
                               side="bottom")
        self.hold_b.pack_forget()
        self.hold_b.place(relx=1.0, rely=1.0, x=-14, y=-12, anchor="se")
        self.hold_b.configure(width=9)
        self.end_b = self.key(self.caps.frame, "End and save", self.end_page, size=11, bold=True,
                              side="bottom")
        self.end_b.pack_forget()
        self.build_offer(r)
        self.build_page()
        self.tab = tk.Button(r, text="\u2630", font=("Segoe UI", 16), bd=0, width=3,
                             highlightthickness=0, takefocus=0,
                             command=lambda: self.sidebar(True))
        t = self.caps.text
        t.bind("<<Typed>>", self.on_typed)
        t.bind("<<TooSoon>>", lambda _e: self.caps.say(
            "Those words are still being written. Give them a few seconds."))
        t.bind("<Button-1>", lambda _e: self.touch(), add="+")
        t.bind("<Key>", lambda _e: self.touch(), add="+")
        t.bind("<Control-z>", self.undo)
        t.bind("<Escape>", lambda _e: self.done_editing())
        r.bind("<F11>", lambda _e: r.attributes("-fullscreen", not r.attributes("-fullscreen")))
        r.bind("<Escape>", lambda _e: r.attributes("-fullscreen", False))
        for key, way in (("<Prior>", -1), ("<Next>", 1)):
            r.bind(key, lambda e, way=way: e.widget not in (t, self.page_n) and self.caps.page(way))
        self.sidebar(True)
        self.style()
        self.inputs()
        self.make_documents()
        self.carry_on()
        if self.cfg.get("share"):
            self.sharing(True)
        self.load(self.model)
        self.look()
        self.get_voices()
        self.show_copies()
        self.copy_often()
        self.show_page()
        if not self.doc.lines and not self.go_on:
            self.page_form()                   # a fresh page: ask who is preaching
        r.after(50, self.poll)

    # window -----------------------------------------------------------
    def place(self):
        """Open where it was last time, as long as that screen is still there."""
        r = self.root
        m = re.fullmatch(r"(\d+)x(\d+)\+?(-?\d+)\+?(-?\d+)", str(self.cfg.get("window", "")))
        x, y = (int(m[3]), int(m[4])) if m else (60, 40)
        mons = monitors()
        if m and (not mons or any(a <= x + 80 < a + w and b <= y + 20 < b + h
                                  for a, b, w, h in mons)):
            r.geometry(f"{m[1]}x{m[2]}+{x}+{y}")
        else:
            r.geometry("1100x700+60+40")
        if sys.platform == "win32" and self.cfg.get("full", True):
            r.update_idletasks()
            r.state("zoomed")

    # sidebar ----------------------------------------------------------
    def key(self, parent, text, cmd, bg=None, fg=None, size=10, bold=False, **pack):
        """A rounded button that lights up under the mouse."""
        bg = bg or self.KEY
        b = self.look_.Btn(parent, text, cmd, bg, fg or self.INK, self.LIT.get(bg),
                           ("Segoe UI", size, "bold" if bold else "normal"))
        if "column" in pack:
            b.grid(row=0, sticky="nsew", **pack)
        else:
            b.pack(**(pack or dict(fill="x")))
        return b

    def paint(self, b, bg, fg=None):
        b.hover = self.LIT.get(bg)
        b.configure(bg=bg, fg=fg or self.INK)

    def choices(self, parent, names, cmd):
        """A strip of names, where one is picked."""
        c = self.look_.Choices(parent, names, cmd, self.KEY, self.BLUE, self.HOVER)
        c.pack(fill="x")
        return c

    def switch(self, parent, text, get, flip, top=0):
        """An on/off switch with its label."""
        f = self.tk.Frame(parent, bg=self.CARD, cursor="hand2")
        f.pack(fill="x", pady=(top, 0))
        c = self.look_.Switch(f, self.BLUE)
        c.pack(side="right")
        self.tk.Label(f, text=text, bg=self.CARD, fg=self.INK, anchor="w", justify="left",
                      wraplength=self.ROOM - 60, font=("Segoe UI", 10)).pack(side="left")

        def draw():
            c.show(get())
        for w in (f, *f.winfo_children()):
            w.bind("<Button-1>", lambda _e: (flip(), draw()))
        draw()
        return draw

    def menu(self, parent, var=None, fill=None):
        """A drop-down list. fill() is called each time it opens."""
        m = self.look_.Btn(parent, "", None, self.KEY, self.INK, self.HOVER, anchor="w", var=var)
        m.list = self.tk.Menu(m, tearoff=0, bg=self.KEY, fg=self.INK, bd=0,
                              activebackground=self.BLUE, activeforeground="white",
                              font=("Segoe UI", 10), postcommand=fill)
        m.configure(mark="\u25be", command=lambda: m.list.tk_popup(
            m.winfo_rootx(), m.winfo_rooty() + m.winfo_height() + 2))
        return m

    def build_side(self, r):
        tk, pad = self.tk, self.PAD
        self.side = tk.Frame(r, bg=self.BG, width=self.W)
        self.side.pack_propagate(False)
        # The top and bottom stay put; the rest can be wheel-scrolled on a small screen.
        head = tk.Frame(self.side, bg=self.BG, padx=pad)
        head.pack(side="top", fill="x", pady=(16, 14))
        x = self.key(head, "\u2715", lambda: self.sidebar(False), self.BG, self.DIM, 11,
                     side="right", anchor="n")
        x.configure(padx=9, pady=5)
        tk.Label(head, text="Church Captions", bg=self.BG, fg="white", anchor="w",
                 font=("Segoe UI", 16, "bold")).pack(fill="x")
        f = tk.Frame(head, bg=self.BG)
        f.pack(fill="x")
        tk.Label(f, text=f"Version {version()}", bg=self.BG, fg=self.DIM, anchor="w",
                 font=("Segoe UI", 9)).pack(side="left")
        self.check_b = self.key(f, "Check for updates", self.check, self.BG, "#7cb0ff", 9,
                                side="left", padx=(4, 0))
        self.check_b.configure(pady=2, padx=6)
        foot = tk.Frame(self.side, bg=self.BG, padx=pad, pady=14)
        foot.pack(side="bottom", fill="x")
        self.key(foot, "Transcripts folder", self.open_folder, side="left", fill="x", expand=True,
                 padx=(0, 4))
        self.key(foot, "Clear screen", self.clear, side="left", fill="x", expand=True,
                 padx=(4, 0))
        can = tk.Canvas(self.side, bg=self.BG, highlightthickness=0, width=self.W)
        can.pack(fill="both", expand=True)
        s = tk.Frame(can, bg=self.BG, padx=pad)
        can.create_window(0, 0, window=s, anchor="nw", width=self.W)

        def fit(_e=None):
            can.configure(scrollregion=can.bbox("all"))
            if s.winfo_reqheight() <= can.winfo_height():
                can.yview_moveto(0)
        s.bind("<Configure>", fit)
        can.bind("<Configure>", fit)

        def wheel(e):
            if can.yview() != (0.0, 1.0):
                can.yview_scroll(-1 if e.delta > 0 else 1, "units")

        group, self.notes = [], {}

        def section(text):
            """A heading that opens to show what is under it."""
            c = self.notes[text] = self.look_.Section(s, text, self.CARD, "#222934", group, pad)
            return c.body

        def label(parent, text, top=12):
            tk.Label(parent, text=text, bg=self.CARD, fg=self.DIM, anchor="w", justify="left",
                     wraplength=self.ROOM, font=("Segoe UI", 9)).pack(fill="x", pady=(top, 4))

        self.notice = tk.Frame(s, bg="#1e3a8a", padx=14, pady=12)
        self.news = tk.Label(self.notice, bg="#1e3a8a", fg="white", anchor="w",
                             font=("Segoe UI", 10, "bold"))
        self.news.pack(fill="x", pady=(0, 8))
        n = tk.Frame(self.notice, bg="#1e3a8a")
        n.pack(fill="x")
        both = dict(side="left", fill="x", expand=True)
        self.up = self.key(n, "Update now", self.update, "white", "#1d4ed8", bold=True,
                           padx=(0, 4), **both)
        self.key(n, "Later", self.dismiss, "#1d4ed8", "white", padx=(4, 0), **both)

        self.go = self.key(s, "Start captions", self.toggle, self.GREEN, "white", 13, True)
        self.go.radius = 10
        self.go.configure(state="disabled", pady=12)
        self.end_s = self.key(s, "End and save", self.end_page, size=11, pady=(8, 0), fill="x")
        self.end_s.pack_forget()
        self.status = tk.Label(s, bg=self.BG, fg=self.DIM, anchor="w", justify="left",
                               wraplength=self.W - 2 * pad - 4, font=("Segoe UI", 10))
        self.status.pack(fill="x", pady=(10, 6))
        self.meter = tk.Canvas(s, height=4, width=self.W - 2 * pad, bg=self.KEY,
                               highlightthickness=0)
        self.meter.pack(fill="x", pady=(0, 16))
        self.bar = self.meter.create_rectangle(0, 0, 0, 4, fill="#22c55e", width=0)

        c = section("Service")
        self.page_t = tk.Label(c, bg=self.CARD, fg=self.INK, anchor="w", justify="left",
                               wraplength=self.ROOM - 4, font=("Segoe UI", 10))
        self.page_t.pack(fill="x", pady=(0, 10))
        f = tk.Frame(c, bg=self.CARD)
        f.pack(fill="x")
        self.key(f, "New page", self.page_form, side="left", fill="x", expand=True, padx=(0, 4))
        self.key(f, "Change", lambda: self.page_form(True), side="left", fill="x",
                 expand=True, padx=(4, 0))
        self.key(c, "Open a saved one", self.page_form, fill="x", pady=(8, 0))

        c = section("Sound")
        label(c, "Input", 0)
        self.input_m = self.menu(c, self.input, self.inputs)
        self.input_m.pack(fill="x")
        label(c, "Channel")
        self.channel_b = self.choices(c, ("Both", "Left", "Right"), self.set_channel)

        c = section("Text")
        label(c, "Size", 0)
        f = tk.Frame(c, bg=self.CARD)
        f.pack(fill="x")
        for i in range(3):
            f.columnconfigure(i, weight=1, uniform="x")
        for i, (word, way, size) in enumerate((("A\u2212", -1, 11), (None, 0, 0), ("A+", 1, 11))):
            if word:
                self.key(f, word, lambda way=way: self.resize(way), size=size, bold=True, column=i)
            else:
                tk.Label(f, textvariable=self.size, bg=self.CARD, fg=self.INK,
                         font=("Segoe UI", 13, "bold")).grid(row=0, column=i, sticky="nsew")
        label(c, "Font")
        self.font_v = tk.StringVar(value=self.font)
        m = self.menu(c, self.font_v)
        for name in FONTS:
            m.list.add_command(label=name, command=lambda n=name: self.set_look(font=n))
        m.pack(fill="x")
        label(c, "Thickness")
        self.weight_b = self.choices(c, WEIGHTS, lambda w: self.set_look(weight=w))

        c = section("Display")
        label(c, "Colors", 0)
        f = tk.Frame(c, bg=self.CARD)
        f.pack(fill="x")
        self.swatch = {}
        for i, (name, (bg, fg)) in enumerate(THEMES.items()):
            f.columnconfigure(i, weight=1, uniform="x")
            g = tk.Frame(f, bg=self.CARD)
            g.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 4, 0 if i == 3 else 4))
            self.key(g, "Aa", lambda n=name: self.set_look(theme=n), bg, fg, 13)
            self.swatch[name] = tk.Frame(g, height=3)
            self.swatch[name].pack(fill="x", padx=8, pady=(5, 0))
        label(c, "Column width. You can also drag the lines beside the text.")
        self.column_b = self.choices(c, ("Narrow", "Medium", "Wide"), self.set_column)

        c = section("Speech")
        self.model_b = self.choices(c, ("Parakeet", "Whisper"), self.set_model)
        self.get_b = self.key(c, "Install Whisper...", self.get_whisper, pady=(8, 0), fill="x")
        self.get_b.pack_forget()
        self.model_t = tk.Label(c, bg=self.CARD, fg="#fca5a5", anchor="w", justify="left",
                                wraplength=self.ROOM - 4, font=("Segoe UI", 10))
        self.switch(c, "Show words as they are spoken", lambda: self.live, self.set_live, 14)
        self.switch(c, "Say Singing during songs", lambda: self.detect, self.set_detect, 12)

        c = section("Transcripts")
        label(c, "Saved on this computer. Also copy them to:", 0)
        self.copy_f = tk.Frame(c, bg=self.CARD)
        self.copy_f.pack(fill="x")
        self.key(c, "Add a folder...", self.add_copy)
        self.copy_t = tk.Label(c, bg=self.CARD, fg=self.DIM, anchor="w", justify="left",
                               wraplength=self.ROOM - 4, font=("Segoe UI", 9))
        self.copy_t.pack(fill="x", pady=(8, 0))

        c = section("Editing")
        self.share_d = self.switch(c, "Edit from another computer", lambda: bool(self.share),
                                   self.flip_share)
        self.share_f = c.winfo_children()[0]
        self.share_t = tk.Label(c, bg=self.KEY, fg="white", justify="left", anchor="w",
                                padx=12, pady=10, font=("Segoe UI", 11, "bold"))
        label(c, "To edit here, click in the captions and type.", 10)

        def bind(w):
            w.bind("<MouseWheel>", wheel, add="+")
            for child in w.winfo_children():
                bind(child)
        bind(self.side)

    def summaries(self):
        """What each closed section is set to, beside its name."""
        n = len(self.copies)
        for name, text in dict(
                Service=self.preacher or self.kind,
                Sound=self.input.get() or "No input", Text=f"{self.font} {self.size.get()}",
                Display=self.theme.capitalize(), Speech=self.model,
                Transcripts="This computer" if not n else f"+ {n} folder{'s' if n > 1 else ''}",
                Editing="On" if self.share else "Off").items():
            self.notes[name].note(text)

    def say(self, text):
        self.status["text"] = text

    # editing ----------------------------------------------------------
    def touch(self):
        """Someone is working in the text: keep their place until they stop."""
        self.typed = time.monotonic()
        self.caps.editing = True

    def on_typed(self, _e=None):
        self.touch()
        i = self.caps.line_here()
        if i is not None and i not in self.before:
            problem = self.doc.hold(i, self.me)
            if problem:
                self.caps.fix(i, self.doc.lines[i]["text"], False)
                self.caps.say(problem)
                return
        if self.later:
            self.root.after_cancel(self.later)
        self.later = self.root.after(350, self.sync)

    def sync(self, undo=True):
        """Share and save what was typed."""
        if self.later:
            self.root.after_cancel(self.later)
            self.later = None
        batch = []
        for i, text in self.caps.read().items():
            old = self.doc.lines[i]["text"]
            if text == old:
                continue
            problem = self.doc.put(i, text, self.me)
            if problem:
                self.caps.fix(i, old, False)
                self.caps.say(problem)
                continue
            self.doc.hold(i, self.me)
            self.before.setdefault(i, old)
            batch.append((i, old))
        if batch:
            if undo:
                self.undos = [*self.undos, batch][-200:]
            self.rewrite()

    def undo(self, _e=None):
        self.sync()
        self.touch()
        if self.undos:
            for i, old in self.undos.pop():
                if not self.doc.put(i, old, self.me):
                    self.caps.fix(i, old, False)
            self.rewrite()
        return "break"

    def done_editing(self):
        """Let go of the lines, and offer to remember one-word corrections."""
        self.sync()
        self.caps.editing = False
        if self.root.focus_get() is self.caps.text:
            self.root.focus_set()
        for i, old in self.before.items():
            self.doc.hold(i, self.me, False)
            offer = one_change(old, self.doc.lines[i]["text"])
            if offer:
                self.offers.append(offer)
        self.before = {}
        self.next_offer()
        return "break"

    def build_offer(self, r):
        e = self.offer_f = self.tk.Frame(r, bg=self.BG, padx=20, pady=10)
        self.offer_t = self.tk.Label(e, bg=self.BG, fg=self.INK, font=("Segoe UI", 11))
        self.offer_t.pack(side="left", padx=(0, 14))
        self.key(e, "Always fix it", lambda: self.answer(True), self.BLUE, "white", bold=True,
                 side="left", padx=(0, 6))
        self.key(e, "Just this once", lambda: self.answer(False), side="left")
        self.offer_now, self.offer_off = None, None

    def next_offer(self):
        if self.offer_now or not self.offers:
            return
        self.offer_now = self.offers.pop(0)
        wrong, right = self.offer_now
        self.offer_t["text"] = f'Always change "{wrong}" to "{right}" from now on?'
        self.offer_f.pack(side="bottom", fill="x", before=self.caps.frame)
        self.offer_off = self.root.after(15000, lambda: self.answer(False))

    def answer(self, yes):
        self.root.after_cancel(self.offer_off)
        if yes and add_fix(*self.offer_now):
            self.reload_fixes()
        self.offer_now = None
        self.offer_f.pack_forget()
        self.next_offer()

    def reload_fixes(self):
        for e in self.engines.values():
            e.fixes = load_fixes()

    def flip_share(self):
        self.sharing(not self.share)
        self.save()

    def sharing(self, on):
        if on:
            pin = str(self.cfg.get("pin") or "")
            if not re.fullmatch(r"\d{6}", pin):
                pin = f"{secrets.randbelow(10 ** 6):06d}"
            try:
                self.share = Share(self.doc, pin, self.reload_fixes, self.as_document)
            except OSError as e:
                self.say(f"Couldn't turn on editing: {e}")
                return
            self.share_t["text"] = f"Open {Share.address()}\nPIN {pin}"
            self.share_t.pack(fill="x", pady=(8, 0), after=self.share_f)
        else:
            self.share.close()
            self.share = None
            self.cfg["pin"] = ""               # a new PIN next time
            self.share_t.pack_forget()
        self.share_d()

    def sidebar(self, show):
        if show:
            self.tab.place_forget()
            self.side.pack(side="right", fill="y", before=self.caps.frame)
        else:
            self.side.pack_forget()
            self.tab.place(relx=1.0, x=-8, y=6, anchor="ne")
            self.tab.lift()
        self.root.after(30, lambda: self.caps.following and self.caps.text.see("end"))

    def flag(self, color):
        """Color the sidebar button when something needs a look: red or blue."""
        self.alert = color
        bg, fg = THEMES[self.theme]
        self.tab.configure(bg=color or bg, fg="white" if color else fg,
                           activebackground="#6b7280", activeforeground="white")

    # look -------------------------------------------------------------
    def style(self):
        self.caps.style(self.size.get(), self.theme, self.font, self.weight)
        self.root.configure(bg=THEMES[self.theme][0])
        self.font_v.set(self.font)
        for group, on in ((self.weight_b, self.weight), (self.channel_b, self.channel),
                          (self.model_b, self.model)):
            group.select(on)
        left, right = self.caps.margins
        self.column_b.select(next((n for n, v in self.COLUMNS.items()
                                   if abs(left - v) + abs(right - v) < 0.01), None))
        for name, edge in self.swatch.items():
            edge["bg"] = self.BLUE if name == self.theme else self.CARD
        self.flag(self.alert)
        self.show_hold()
        dark_title(self.root, self.theme in ("soft dark", "dark"))

    def resize(self, way):
        now = self.size.get()
        step = 2 if now + way <= 40 else 5     # finer steps for small text
        self.size.set(max(12, min(140, now + way * step)))
        self.style()
        self.save()

    def show_hold(self):
        """The Pause / Resume button at the bottom right of the captions."""
        bg, fg = THEMES[self.theme]
        soft = "#2f333a" if self.theme.endswith("dark") else "#ddd5c3"
        self.paint(self.hold_b, soft, fg)
        self.hold_b.configure(
            text="Pause" if self.worker else "Resume" if self.doc.lines else "Start",
            state="normal" if self.engine else "disabled")
        if self.worker or self.doc.lines:
            self.paint(self.end_b, soft, fg)
            self.end_b.place(relx=1.0, rely=1.0, y=-12, anchor="se",
                             x=-22 - self.hold_b.winfo_reqwidth())
            if not self.end_s.winfo_manager():
                self.end_s.pack(fill="x", pady=(8, 0), after=self.go)
        else:
            self.end_b.place_forget()
            self.end_s.pack_forget()

    COLUMNS = dict(Narrow=0.28, Medium=0.15, Wide=0.02)

    def set_column(self, name):
        side = self.COLUMNS[name]
        self.caps.set_margins(side, side)
        self.column_b.select(name)
        self.save()

    def set_look(self, **look):
        """theme, font or weight, from the sidebar buttons."""
        for k, v in look.items():
            setattr(self, k, v)
        self.style()
        self.save()

    def clear(self):
        self.caps.clear()

    def save(self):
        full = sys.platform == "win32" and self.root.state() == "zoomed"
        window = self.cfg.get("window", "")
        if self.root.state() == "normal":
            window = self.root.geometry()
        elif full:                            # remember which screen it fills
            window = f"1100x700{self.root.winfo_rootx() + 60:+d}{self.root.winfo_rooty() + 40:+d}"
        self.cfg = dict(input=self.input.get(), channel=self.channel, size=self.size.get(),
                        live=self.live, detect=self.detect, theme=self.theme, font=self.font,
                        weight=self.weight, window=window, full=full,
                        margins=self.caps.margins,
                        preachers=self.preachers, copies=self.copies, model=self.model, share=bool(self.share), pin=self.share.pin if self.share else "")
        try:
            SETTINGS.write_text(json.dumps(self.cfg))
        except OSError:
            pass

    # updates ----------------------------------------------------------
    def look(self):
        """Check quietly when the program opens, and every few hours after that."""
        def work():
            try:
                import updater
                n = updater.available()
                if n:
                    self.events.put(("newer", n))
            except Exception:
                pass
        if not self.updated:
            threading.Thread(target=work, daemon=True).start()
            self.root.after(6 * 3600 * 1000, self.look)

    def check(self):
        """Look for a new version right now, and say what was found."""
        if self.updated:
            return
        self.check_b.configure(text="Checking...", state="disabled")

        def work():
            try:
                import updater
                n = updater.newest()
                self.events.put(("checked", (n, "")))
            except Exception as e:
                self.events.put(("checked", (0, str(e))))
        threading.Thread(target=work, daemon=True).start()

    def checked(self, newest, problem):
        self.check_b["state"] = "normal"
        if problem:
            self.check_b["text"] = "Check for updates"
            self.say(f"Couldn't check for updates. Is the internet on? ({problem})")
        elif newest > version():
            self.check_b["text"] = "Check for updates"
            self.events.put(("newer", newest))
        else:
            self.check_b["text"] = "Up to date"
            self.root.after(5000, lambda: self.check_b.configure(text="Check for updates"))

    def get_voices(self):
        """Fetch the voice file quietly when there is internet. Captions work without it."""
        def work():
            try:
                voices.fetch()
            except OSError:
                pass
            try:
                singing.fetch()
            except OSError:
                pass
        if not (voices.FILE.exists() and singing.there()):
            threading.Thread(target=work, daemon=True).start()

    def dismiss(self):
        self.notice.pack_forget()
        self.flag(None)

    def update(self):
        if self.updated:
            self.relaunch()
            return
        self.up["state"] = "disabled"          # captions carry on meanwhile
        self.news["text"] = "Updating..."

        def work():
            try:
                import updater
                self.events.put(("updated", updater.update()))
            except Exception as e:
                self.events.put(("updated", (False, f"Couldn't update: {e}")))
        threading.Thread(target=work, daemon=True).start()

    def relaunch(self):
        """Close and open again, carrying on with the same text and transcript."""
        self.up["state"] = "disabled"
        running = bool(self.worker)
        self.done_editing()
        self.finish_up()
        with self.doc.cond:
            lines = [{k: ln[k] for k in ("text", "heard", "gap", "at", "by")}
                     for ln in self.doc.lines]
        try:
            RESUME.write_text(json.dumps(dict(
                when=time.time(), running=running, lines=lines,
                preacher=self.preacher, kind=self.kind, began=self.began.isoformat() if self.began else "",
                transcript=str(self.transcript) if self.transcript else "")), encoding="utf-8")
        except OSError:
            pass
        if self.share:
            self.share.close()
        self.again_after = True
        self.root.destroy()

    def carry_on(self):
        """After a restart for an update, put everything back."""
        try:
            was = json.loads(RESUME.read_text(encoding="utf-8"))
            RESUME.unlink()
            if time.time() - was["when"] > 300:
                return
            self.put_back(was["lines"])
            self.preacher = str(was.get("preacher", ""))
            self.kind = str(was.get("kind", "Service"))
            self.began = (dt.datetime.fromisoformat(was["began"]) if was.get("began")
                          else dt.datetime.now())
            old = Path(was["transcript"]) if was["transcript"] else None
            if old and old.suffix == ".txt":   # it has just been made into a document
                old = old.with_suffix(".docx")
            if old and old.exists():
                self.transcript = old
            self.go_on = bool(was["running"])
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def put_back(self, lines):
        """Show saved lines, exactly as they were."""
        for ln in lines:
            i = self.doc.add(ln["text"], ln["gap"])
            self.doc.lines[i].update(heard=ln["heard"], at=ln["at"], by=ln["by"])
            if ln["text"]:
                self.caps.gap = ln["gap"]
                self.caps.show("final", ln["text"], i, exact=True)

    # speech model -----------------------------------------------------
    def load(self, name):
        """Get a speech model ready in the background."""
        self.say(f"Loading {name}...")
        emit = lambda k, t: self.events.put((k, t))     # noqa: E731

        def work():
            try:
                if name == "Whisper":
                    if not (HERE / "whisper" / "model.bin").exists():
                        raise RuntimeError("Whisper isn't installed on this computer")
                    import compare
                    e = compare.WhisperEngine(emit)
                    if e.why_cpu:
                        raise RuntimeError("Whisper couldn't use the graphics card, and would "
                                           "be too slow without it")
                else:
                    e = Engine(emit)
                self.events.put(("loaded", (name, e, "")))
            except Exception as x:
                self.events.put(("loaded", (name, None, str(x))))
        threading.Thread(target=work, daemon=True).start()

    def set_model(self, name):
        if name == self.model and self.engine:
            return
        self.model = name
        self.slow = 0.0
        self.get_b.pack_forget()
        self.model_t.pack_forget()
        self.style()
        self.save()
        if name in self.engines:
            self.use(name)
        else:
            self.load(name)                   # the other one keeps going meanwhile

    def use(self, name, why=""):
        new = self.engine is not self.engines[name]
        self.engine = self.engines[name]
        self.engine.live = self.live
        if why:                               # stays up, so the reason isn't missed
            self.model_t["text"] = why
            self.model_t.pack(fill="x", pady=(6, 0), after=self.model_b)
        self.say("Listening" if self.worker else "Ready.")
        if new:
            self.restart()
        if not self.worker:
            self.go["state"] = "normal"
        self.show_hold()
        if self.go_on and not self.worker:     # captions were running before the restart
            self.go_on = False
            self.start()

    def loaded(self, name, engine, problem):
        if engine:
            self.engines[name] = engine
            if name == self.model:
                self.use(name, self.why)
                self.why = ""
        elif name == "Whisper":
            if "installed" in problem:
                self.get_b.pack(fill="x", pady=(6, 0), after=self.model_b)
            self.fall_back(problem)
        else:
            self.say(f"Error: Could not load Parakeet: {problem}")
            self.flag(self.RED)

    def fall_back(self, problem):
        """Whisper won't do on this computer, so carry on with Parakeet."""
        if self.model != "Whisper":
            return
        self.model = "Parakeet"
        self.why = f"{problem}. Using Parakeet."
        self.style()
        self.save()
        if "Parakeet" in self.engines:
            self.use("Parakeet", self.why)
            self.why = ""
        else:
            self.load("Parakeet")

    def get_whisper(self):
        """Run the Whisper installer in its own window."""
        if sys.platform == "win32":
            import subprocess
            py = Path(sys.executable).with_name("python.exe")
            subprocess.Popen([str(py), str(HERE / "install_whisper.py")], cwd=str(HERE),
                             creationflags=subprocess.CREATE_NEW_CONSOLE)
            self.say("Whisper is installing in its own window (about 3 GB). When it says DONE, "
                     "close Church Captions, open it again and pick Whisper.")

    # setup ------------------------------------------------------------
    def inputs(self):
        """Fill the sound input list. Runs each time the list is opened."""
        if not self.worker:       # never rescan while a stream is open
            try:
                self.names = [n for n, _ in list_inputs()]
            except Exception as e:
                self.names = []
                self.say(f"Could not list sound inputs: {e}")
            want = self.input.get()
            self.input.set(want if want in self.names else (self.names or [""])[0])
        m = self.input_m.list
        m.delete(0, "end")
        for n in self.names or ["No sound input found"]:
            m.add_command(label=n, command=lambda n=n: self.set_input(n))

    def set_input(self, name):
        if name in self.names:
            self.input.set(name)
            self.save()
            self.restart()

    def set_channel(self, name):
        self.channel = name
        self.style()
        self.save()
        self.restart()

    def set_live(self):
        self.live = not self.live
        if self.engine:
            self.engine.live = self.live
        self.save()

    def set_detect(self):
        self.detect = not self.detect
        if self.worker:
            self.worker.detect = self.detect
        self.save()

    # transcript -------------------------------------------------------
    @staticmethod
    def folder():
        d = Path.home() / "Documents"
        d = (d if d.exists() else HERE) / "Church Captions"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def open_folder(self):
        if sys.platform == "win32":
            os.startfile(self.folder())

    def write(self, line):
        """Save one finished line."""
        if not line["text"]:
            return
        if self.transcript is None:
            self.began = self.began or dt.datetime.now()
            self.transcript = self.file_name()
            self.show_page()
        self.rewrite()

    def as_document(self):
        """This page as a Word document: (name, contents)."""
        began = self.began or dt.datetime.now()
        with self.doc.cond:
            lines = [dict(ln) for ln in self.doc.lines]
        return ((self.transcript or self.file_name(began)).name,
                document.build(f"{part_of_day(began)} {self.kind.lower()}", long_date(began),
                               self.preacher, lines, self.kind, began, self.font))

    def rewrite(self, last=False):
        """Save the page, with the corrections in it. last: there won't be another chance."""
        if self.transcript is None:
            return
        data = self.as_document()[1]
        self.unsaved = True
        try:
            self.put_file(self.transcript, data)
        except OSError as e:
            if not last:                       # such as when it is open in Word
                self.status["text"] = ("The transcript can't be saved right now. Is it open in "
                                       f"Word? It will keep trying. ({e.strerror or e})")
                return
            self.transcript = self.file_name(fresh=True)
            try:
                self.put_file(self.transcript, data)
            except OSError as x:
                self.messagebox.showerror("Church Captions",
                                          f"The transcript couldn't be saved: {x}")
                return
        self.unsaved = False
        with self.doc.cond:
            fixed = [f"{document.clock(ln['at'])}\nHeard: {ln['heard']}\n"
                     f"Changed: {ln['text'] or '(removed)'}"
                     for ln in self.doc.lines if ln["text"] != ln["heard"]]
        log = self.transcript.with_name(self.transcript.stem + " corrections.docx")
        try:
            if fixed or log.exists():
                self.put_file(log, document.notes("Corrections", fixed))
        except OSError:
            pass                               # the next change saves it again

    @staticmethod
    def put_file(path, data):
        part = path.with_suffix(".new")
        part.write_bytes(data)
        try:
            part.replace(path)
        except OSError:
            part.unlink(missing_ok=True)
            raise

    def make_documents(self):
        """Turn the older text files into documents, once. The text files are kept."""
        try:
            for f in list(self.folder().glob("*.txt")):
                raw = f.read_text(encoding="utf-8-sig", errors="replace")
                new = f.with_suffix(".docx")
                if f.stem.endswith(" corrections"):
                    data = document.notes("Corrections", [x for x in raw.strip().split("\n\n")
                                                          if x.strip()])
                else:
                    page = document.read_text(raw, f.stem)
                    if not page["lines"]:
                        continue
                    began = page["began"] or dt.datetime.fromtimestamp(f.stat().st_mtime)
                    data = document.build(
                        f"{part_of_day(began)} {page['kind'].lower()}", long_date(began),
                        page["speaker"], page["lines"], page["kind"], began, self.font)
                if not new.exists():
                    self.put_file(new, data)
                keep = self.folder() / "Old text files"
                keep.mkdir(exist_ok=True)
                f.replace(keep / f.name)
        except OSError as e:
            self.say(f"Some older transcripts couldn't be made into documents: {e}")

    # opening a saved page ----------------------------------------------
    def saved_pages(self):
        try:
            found = [f for f in self.folder().glob("*.docx")
                     if not f.stem.endswith(" corrections") and not f.name.startswith("~$")]
            return sorted(found, key=lambda f: f.stat().st_mtime, reverse=True)
        except OSError:
            return []

    def browse(self):
        f = self.filedialog.askopenfilename(
            parent=self.root, title="Open a transcript", initialdir=str(self.folder()),
            filetypes=[("Transcripts", "*.docx *.txt"), ("All files", "*.*")])
        if f:
            self.open_page(Path(f))

    def open_page(self, path):
        """Put a saved transcript back on the screen, to read, fix or carry on with."""
        if self.worker:
            self.caps.say("Press End and save first. Then you can open another one.", 4000)
            self.say("Press End and save first. Then you can open another one.")
            return
        try:
            page = document.read(path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.page_e["text"] = f"Couldn't open {path.name}: {e}"
            self.say(f"Couldn't open {path.name}: {e}")
            return
        self.close_page()
        self.new_page()
        self.preacher, self.kind = page["speaker"], page["kind"]
        self.began = page["began"] or dt.datetime.fromtimestamp(path.stat().st_mtime)
        self.put_back(page["lines"])
        self.transcript = path if path.suffix.lower() == ".docx" else self.file_name()
        self.unsaved = path.suffix.lower() != ".docx"
        self.caps.following = False            # start reading at the top
        self.caps.text.yview_moveto(0)
        self.caps._jump_button()
        self.show_page()
        self.show_hold()
        self.go["text"] = "Resume captions" if page["lines"] else "Start captions"
        self.say(f"Opened: {path.name}")

    # pages: one transcript each, with who is preaching and when
    def build_page(self):
        tk = self.tk
        g = self.page_f = tk.Frame(self.caps.frame, bg=self.BG, padx=30, pady=26)
        self.page_h = tk.Label(g, bg=self.BG, fg="white", anchor="w",
                               font=("Segoe UI", 17, "bold"))
        self.page_h.pack(fill="x")
        self.page_d = tk.Label(g, bg=self.BG, fg=self.DIM, anchor="w", font=("Segoe UI", 12))
        self.page_d.pack(fill="x", pady=(2, 18))
        self.page_s = tk.Label(g, bg=self.BG, fg="#4ade80", anchor="w", font=("Segoe UI", 11))
        self.page_s.pack(fill="x")
        tk.Label(g, text="What is it?", bg=self.BG, fg=self.INK, anchor="w",
                 font=("Segoe UI", 12)).pack(fill="x", pady=(6, 5))
        self.page_k = self.choices(g, self.KINDS, self.pick_kind)
        tk.Label(g, bg=self.BG, font=("Segoe UI", 5)).pack()
        tk.Label(g, text="Who is speaking?", bg=self.BG, fg=self.INK, anchor="w",
                 font=("Segoe UI", 12)).pack(fill="x", pady=(0, 5))
        self.page_n = tk.Entry(g, bg=self.KEY, fg="white", insertbackground="white", bd=0,
                               highlightthickness=0, font=("Segoe UI", 16))
        self.page_n.pack(fill="x", ipady=9)
        self.page_n.bind("<Return>", lambda _e: self.page_ok())
        self.page_n.bind("<Escape>", lambda _e: self.close_page())
        self.page_r = tk.Frame(g, bg=self.BG)
        self.page_r.pack(fill="x", pady=(10, 0))
        k = tk.Frame(g, bg=self.BG)
        k.pack(fill="x", pady=(22, 0))
        self.page_b = self.key(k, "", self.page_ok, self.BLUE, "white", 12, True, side="left",
                               padx=(0, 6))
        self.key(k, "Cancel", self.close_page, size=12, side="left")
        self.renaming = False
        self.page_e = tk.Label(g, bg=self.BG, fg="#fca5a5", anchor="w", font=("Segoe UI", 11))
        self.page_e.pack(fill="x", pady=(8, 0))
        self.page_o = tk.Frame(g, bg=self.BG)

    KINDS = ("Service", "Devotions", "Sunday school", "Meeting")

    def pick_kind(self, name):
        self.new_kind = name
        self.page_k.select(name)

    def page_form(self, rename=False):
        """Ask who is preaching, for a new page or for the one that is open."""
        self.renaming = rename
        now = self.began if rename and self.began else dt.datetime.now()
        self.page_h["text"] = "Change this page" if rename else "New page"
        self.page_d["text"] = f"{part_of_day(now)}, {long_date(now)}"
        self.page_s["text"] = ""
        self.pick_kind(self.kind)
        self.page_b["text"] = "Save" if rename else "Start this page"
        self.page_n.delete(0, "end")
        if rename:
            self.page_n.insert(0, self.preacher)
        for w in self.page_r.winfo_children():
            w.destroy()
        for i, name in enumerate(self.preachers[:9]):
            b = self.key(self.page_r, name if len(name) < 28 else name[:26] + "...",
                         lambda n=name: self.page_ok(n), size=11, column=i % 3)
            b.grid(row=i // 3, column=i % 3, sticky="ew", padx=(0, 6), pady=(0, 6))
        self.page_e["text"] = ""
        self.page_o.pack_forget()
        for w in self.page_o.winfo_children():
            w.destroy()
        if not rename:
            self.tk.Label(self.page_o, text="Or open a saved one", bg=self.BG, fg=self.INK,
                          anchor="w", font=("Segoe UI", 12)).pack(fill="x", pady=(18, 6))
            for f in self.saved_pages()[:5]:
                b = self.key(self.page_o, f.stem, lambda f=f: self.open_page(f), size=11,
                             fill="x", pady=(0, 6))
                b.anchor = "w"
            self.key(self.page_o, "Browse...", self.browse, size=11, anchor="w")
            self.page_o.pack(fill="x")
        self.page_f.place(x=0, y=0, relwidth=1, relheight=1)
        self.page_f.lift()
        self.page_n.focus_set()

    def close_page(self):
        self.page_f.place_forget()
        self.root.focus_set()

    def page_ok(self, name=None):
        name = " ".join((self.page_n.get() if name is None else name).split())[:80]
        self.close_page()
        if not self.renaming:
            self.new_page()
        self.preacher, self.kind = name, self.new_kind
        if name:
            self.preachers = [name, *(p for p in self.preachers
                                      if p.lower() != name.lower())][:12]
        self.rename_file()
        self.save()
        self.show_page()

    def end_page(self):
        """Stop, save this transcript, and get ready for the next one."""
        if self.ending or not (self.worker or self.doc.lines):
            return
        if not self.messagebox.askyesno("Church Captions",
                                        "End this transcript and save it?"):
            return
        if self.worker:
            self.ending = True                 # stopped() goes on from here
            self.toggle()
        else:
            self.ended()

    def ended(self):
        self.ending = False
        self.flush_words()
        self.done_editing()
        if self.unsaved:
            self.rewrite(last=True)
        name = self.transcript.name if self.transcript else ""
        self.new_page()
        self.kind = "Service"                  # what most often comes next
        self.show_page()
        self.show_hold()
        self.go["text"] = "Start captions"
        self.say(f"Saved: {name}" if name else "Nothing was said, so nothing was saved.")
        self.page_form()
        if name:
            self.page_s["text"] = f"Saved: {name}"

    def new_page(self):
        """Finish this transcript, and start an empty one. Captions can keep running."""
        self.done_editing()
        self.flush_words()
        self.copy_now()
        self.doc.clear()
        self.caps.clear()
        self.undos, self.before = [], {}
        self.transcript = self.began = None
        self.preacher = ""
        self.caps.live_again()

    def show_page(self):
        when = self.began or dt.datetime.now()
        self.page_t["text"] = (f"{part_of_day(when)}, {long_date(when)}\n{self.kind}\n"
                               f"Speaking: {self.preacher or 'not set'}")

    def file_name(self, began=None, fresh=False):
        """A free name such as 2026-12-27 Sunday morning service - John Smith.docx"""
        who = file_safe(self.preacher)
        began = began or self.began
        base = f"{began:%Y-%m-%d} {part_of_day(began)} {self.kind.lower()}" + (
            f" - {who}" if who else "")
        folder = self.transcript.parent if self.transcript else self.folder()
        n = 1
        while True:
            f = folder / (base + (f" ({n})" if n > 1 else "") + ".docx")
            if (f == self.transcript and not fresh) or not f.exists():
                return f
            n += 1

    def rename_file(self):
        """The preacher changed, so change the open transcript and its copies to match."""
        if self.transcript is None:
            return
        old, new = self.transcript, self.file_name()
        try:
            if new != old:
                for tail in ("", " corrections"):
                    a, b = (f.with_name(f.stem + tail + ".docx") for f in (old, new))
                    if a.exists():
                        a.replace(b)
                        for folder in self.copies:
                            self.renamed.setdefault(folder, []).append((a.name, b.name))
                self.transcript = new
        except OSError as e:
            self.say(f"The transcript's name couldn't be changed: {e}")
        self.rewrite()

    # copies, such as to a Google Drive or OneDrive folder on this computer
    def show_copies(self, note=""):
        for w in self.copy_f.winfo_children():
            w.destroy()
        for folder in self.copies:
            f = self.tk.Frame(self.copy_f, bg=self.KEY)
            f.pack(fill="x", pady=(0, 8))
            self.key(f, "\u2715", lambda d=folder: self.drop_copy(d), fg=self.DIM, side="right")
            short = folder if len(folder) < 36 else "..." + folder[-33:]
            self.tk.Label(f, text=short, bg=self.KEY, fg=self.INK, anchor="w", padx=10,
                          font=("Segoe UI", 10)).pack(side="left", fill="x")
        self.copy_t["text"] = note or ("" if self.copies else
                                       "Pick a Google Drive or OneDrive folder to put them online.")

    def add_copy(self):
        d = self.filedialog.askdirectory(parent=self.root, mustexist=True,
                                         title="Where should transcripts be copied?")
        if not d:
            return
        d = str(Path(d))
        if Path(d).resolve() == self.folder().resolve():
            self.show_copies("Transcripts are already saved in that folder.")
            return
        self.copies.setdefault(d, {})
        self.save()
        self.show_copies("Copying...")
        self.copy_now()

    def drop_copy(self, folder):
        self.copies.pop(folder, None)
        self.save()
        self.show_copies()

    def copy_all(self):
        """Runs away from the window, since an online folder can be slow."""
        with self.copying:
            for folder, done in list(self.copies.items()):
                try:
                    moves = list(self.renamed.get(folder, []))
                    now = copy_new(self.folder(), folder, done, moves)
                    if moves:
                        del self.renamed[folder][:len(moves)]
                    self.events.put(("copied", (folder, now, "")))
                except OSError as e:
                    self.events.put(("copied", (folder, None, str(e))))

    def copy_now(self):
        if self.copies and not self.copying.locked():
            threading.Thread(target=self.copy_all, daemon=True).start()

    def copy_often(self):
        if self.unsaved:
            self.rewrite()
        self.copy_now()
        self.root.after(60000, self.copy_often)

    def copied(self, folder, done, problem):
        if folder not in self.copies:          # removed meanwhile
            return
        if problem:
            self.copy_t["text"] = (f"Couldn't copy to {Path(folder).name or folder}: {problem}. "
                                   "It will keep trying.")
            return
        if done != self.copies[folder]:
            self.copies[folder] = done
            self.save()
        self.copy_t["text"] = f"Copied {dt.datetime.now():%I:%M %p}".replace(" 0", " ")

    def finish(self, text):
        """A phrase is done: put it on screen, share it and save it."""
        line = len(self.doc.lines)
        gap, text = self.caps.show("final", text, line)
        if text:
            self.doc.add(text, gap)
            self.write(self.doc.lines[line])
        else:
            self.doc.set_live("")

    # Words arrive in bursts. These type them out letter by letter at an even pace.
    def queue_words(self, kind, text):
        now = time.monotonic()
        if self.pace and self.pace[-1][0] == "partial":
            old = self.pace.pop()[1]          # newer words replace waiting ones
            if not self.pace and self.out > len(old):
                self.out = float(len(old))    # caught up: carry on from the last letter
                self.solid = len(old)
            # How often words arrive sets the pace, so the writing doesn't stop and start.
            self.every += (min(0.8, now - self.came) - self.every) * 0.3
        self.came = now
        self.pace.append((kind, text))
        self.drawn = ""

    def flow(self):
        now = time.monotonic()
        gone, self.next = min(0.1, now - self.next), now
        if not self.pace:
            self.rate = 0.0
            return
        # Aim to finish just as the next words arrive, easing between speeds.
        waiting = sum(len(p[1]) for p in self.pace if p[0] != "phrase") - self.out
        goal = max(30.0, waiting / max(0.2, 0.6 * self.every))
        self.rate += (goal - self.rate) * min(1.0, gone * 9)
        move = gone * self.rate
        fade = self.caps.FADE
        while self.pace:
            kind, text = self.pace[0]
            if kind == "phrase":
                self.caps.paras.phrase(*text)
                self.pace.pop(0)
                continue
            # A phrase with another behind it doesn't wait for its last letters to fade in.
            end = len(text) + (fade if len(self.pace) == 1 else 0)
            step = min(move, max(0.0, end - self.out))
            self.out += step
            move -= step
            if kind == "partial":
                self.seen = min(int(self.out), len(text))
            if self.out < end:
                n = int(self.out)
                stop = text.find(" ", n)
                part = text if stop < 0 else text[:stop]
                self.doc.set_live(self.caps.show("partial", part, typed=n, solid=self.solid,
                                                 ahead=text)[1])
                return
            if kind == "final":
                if len(self.pace) == 1 and self.seen > len(text) + 1:
                    # More was written than this sentence holds, so the next one is on its
                    # way. Give it a moment, or its words would blink off and on.
                    self.late = self.late or now
                    if now - self.late < 0.12:
                        return
                self.late = 0.0
                self.pace.pop(0)
                self.finish(text)
                # Words already written that belong to the next sentence stay written.
                nxt = next((p for p in self.pace if p[0] != "phrase"), None)
                self.out = 0.0
                if nxt and self.seen > len(text) + 1:
                    n = min(self.seen - len(text) - 1, len(nxt[1]))
                    self.out = float(len(nxt[1]) if nxt[1].find(" ", n) < 0
                                     else nxt[1].find(" ", n))
                self.solid, self.seen = int(self.out), 0
                continue
            if self.drawn != text:
                self.drawn = text
                self.doc.set_live(self.caps.show("partial", text)[1])
            if len(self.pace) == 1:
                return                        # all caught up; wait for more
            self.pace.pop(0)

    def flush_words(self):
        for kind, text in self.pace:
            if kind == "phrase":
                self.caps.paras.phrase(*text)
            elif kind == "final":
                self.finish(text)
        self.pace, self.out, self.seen = [], 0.0, 0

    # start / stop -----------------------------------------------------
    def toggle(self):
        if self.worker:
            self.again = False
            self.worker.stop_flag.set()
            self.go["state"] = "disabled"
            self.hold_b["state"] = "disabled"
            self.say("Pausing...")
        else:
            self.start()

    def start(self, wav=None):
        if not wav and not self.input.get():
            self.say("No sound input found. Plug in the soundboard interface, then open the "
                     "list under Sound.")
            return
        if self.page_f.winfo_ismapped():       # don't lose a name that was just typed
            self.page_ok()
        self.wav = wav
        self.listen()
        self.sidebar(False)                   # give the captions the whole window

    def listen(self):
        self.save()
        self.engine.fixes = load_fixes()
        self.engine.live = self.live
        self.again = False
        self.slow = 0.0
        self.worker = Worker(self.engine, self.events, self.input.get(), self.channel, self.wav)
        self.worker.detect = self.detect
        self.worker.start()
        keep_awake(True)
        self.paint(self.go, self.RED, "white")
        self.go.configure(text="Pause captions", state="normal")
        self.show_hold()

    def restart(self):
        """Use a newly picked input, channel or model right away."""
        if self.worker and not self.wav:
            self.again = True
            self.worker.stop_flag.set()

    def stopped(self):
        asked = self.worker.stop_flag.is_set()
        self.worker = None
        if self.again:
            self.listen()
            return
        keep_awake(False)
        self.paint(self.go, self.GREEN, "white")
        self.go.configure(text="Resume captions" if self.doc.lines else "Start captions",
                          state="normal")
        self.show_hold()
        if not self.status["text"].startswith("Error"):
            self.say("Paused." if asked else "Recording finished.")
        self.copy_now()
        if self.ending:
            self.ended()

    def watch(self):
        """If Whisper can't keep up for several seconds, go back to Parakeet."""
        if self.worker and self.model == "Whisper" and self.engine is self.engines.get("Whisper"):
            now = time.monotonic()
            if self.engine.cost < 2.0:
                self.slow = 0.0
            elif not self.slow:
                self.slow = now
            elif now - self.slow > 8:
                self.slow = 0.0
                self.fall_back("Whisper couldn't keep up on this computer")

    def poll(self):
        try:
            while True:
                kind, val = self.events.get_nowait()
                if kind in ("phrase", "partial", "final"):
                    self.queue_words(kind, val)
                elif kind == "fixed":
                    self.caps.fix(val["id"], val["text"])
                    self.rewrite()
                elif kind == "status":
                    self.say(val)
                    self.flag(self.RED if "problem" in val else None)
                elif kind == "error":
                    self.say("Error: " + val)
                    self.flag(self.RED)
                elif kind == "checked":
                    self.checked(*val)
                elif kind == "copied":
                    self.copied(*val)
                elif kind == "loaded":
                    self.loaded(*val)
                elif kind == "newer":
                    self.news["text"] = f"Version {val} is available"
                    self.notice.pack(fill="x", pady=(0, 12), before=self.go)
                    if not self.alert:
                        self.flag(self.BLUE)
                elif kind == "updated":
                    changed, words = val
                    self.up["state"] = "normal"
                    if changed:
                        self.updated = True
                        self.news["text"] = "Update installed. Restart to use it."
                        self.up["text"] = "Restart now"
                    else:
                        self.news["text"] = "The update didn't go through"
                    self.say(words)
                elif kind == "stopped" and val is self.worker:
                    self.stopped()
        except queue.Empty:
            pass
        self.flow()
        self.watch()
        self.summaries()
        if self.caps.editing and time.monotonic() - self.typed > 15:
            self.done_editing()
        lv = self.worker.level if self.worker else 0.0
        db = 20 * np.log10(max(lv, 1e-4))
        self.meter.coords(self.bar, 0, 0, int((self.W - 2 * self.PAD) * max(0, min(1, (db + 60) / 60))), 4)
        self.meter.itemconfigure(self.bar, fill="#ef4444" if lv > 0.98 else "#22c55e")
        self.root.after(15, self.poll)

    def quit(self):
        if self.worker:
            if not self.messagebox.askyesno("Church Captions",
                                            "Captions are running. Stop and close?"):
                return
        self.finish_up()
        self.root.destroy()

    def finish_up(self):
        """Stop, and see that every last word is saved and copied."""
        if self.worker:
            self.worker.stop_flag.set()
            self.worker.join(5)
        while not self.events.empty():        # keep the last words
            kind, val = self.events.get_nowait()
            if kind in ("phrase", "final"):
                self.queue_words(kind, val)
            elif kind == "fixed":
                self.caps.fix(val["id"], val["text"], False)
                self.rewrite()
        self.flush_words()
        self.sync()
        if self.unsaved:
            self.rewrite(last=True)
        self.save()
        if self.copies:                        # a last copy, without hanging on a slow drive
            last = threading.Thread(target=self.copy_all, daemon=True)
            last.start()
            last.join(8)
            while not self.events.empty():
                kind, val = self.events.get_nowait()
                if kind == "copied":
                    self.copied(*val)


def main():
    if sys.platform == "win32":
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)     # even timing for the writing
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    app = App(tk, ttk, filedialog, messagebox)
    app.root.mainloop()
    if app.again_after:
        import subprocess
        subprocess.Popen([sys.executable, str(HERE / "captions.py")], cwd=str(HERE))


if __name__ == "__main__":
    main()
