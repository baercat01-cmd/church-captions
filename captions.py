"""Church Captions - live offline sermon captions (Parakeet TDT 0.6B v2).

Audio in -> voice detector -> Parakeet -> large text on the caption screen.
Nothing here uses the internet.
"""
import ctypes
import datetime as dt
import difflib
import http.server
import json
import os
import queue
import re
import secrets
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sherpa_onnx

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model"
SETTINGS = HERE / "settings.json"
FIXES = HERE / "word fixes.txt"
RATE = 16000
WIN = 512                 # samples per voice-detector step
PREROLL = int(0.4 * RATE)  # audio kept from before speech was detected
SOFT_MAX = 12.0           # after this many seconds, lock in finished sentences
HARD_MAX = 20.0           # never let one phrase grow longer than this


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


class Engine:
    """Turns 16 kHz audio into events: ('partial', text) and ('final', text)."""

    def __init__(self, emit, live=True):
        self.emit, self.live = emit, live
        self.fixes = load_fixes()
        threads = max(1, min(4, (os.cpu_count() or 2) - 1))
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
        self.reset()

    def reset(self):
        self.vad.reset()
        self.pending = np.zeros(0, np.float32)
        self.buf = np.zeros(0, np.float32)
        self.speaking = False
        self.last_len = 0
        self.locked = []      # words on screen for this phrase; these never change
        self.before = []      # the previous hearing of this phrase
        self.cost = 0.3       # seconds the last decode took

    def decode(self, audio):
        t = time.perf_counter()
        s = self.rec.create_stream()
        s.accept_waveform(RATE, audio)
        self.rec.decode_stream(s)
        self.cost = time.perf_counter() - t
        return s.result

    def clean(self, text):
        text = re.sub(r"\s+", " ", text).strip()
        for rx, right in self.fixes:
            text = rx.sub(lambda _m, r=right: r, text)
        return text

    def _partial(self, text):
        """Put a word on screen only once two hearings in a row agree on it."""
        heard = text.split()
        self.locked, to = line_up(self.locked, heard)
        new = heard[to[-1]:]
        _, was = line_up(self.locked, self.before)
        old = self.before[was[-1]:]
        for n, o in zip(new[:-1], old):       # the newest word is often half spoken
            if plain(n) != plain(o):
                break
            self.locked.append(n)
        self.before = heard
        self.emit("partial", self.clean(" ".join(self.locked)))

    def _final(self, text, rest=""):
        """Finish a phrase. rest is speech already heard that belongs to the next one."""
        heard, after = text.split(), rest.split()
        words, to = line_up(self.locked, heard + after)
        keep = len(words)
        if after:                              # some locked words belong to the next phrase
            while keep and to[keep] > len(heard):
                keep -= 1
        text = " ".join(words[:keep] + heard[to[keep]:])
        self.locked, self.before = words[keep:], after
        text = self.clean(text)
        self.emit("final", text if re.search(r"\w", text) else "")
        if self.locked:                        # keep them on screen without a blink
            self.emit("partial", self.clean(" ".join(self.locked)))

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
            now = self.vad.is_speech_detected()
            if self.speaking and not now:
                self.flush()
            elif not self.speaking and not now:
                self.buf = self.buf[-PREROLL:]
            self.speaking = now
        if self.speaking:
            self._update()

    def _update(self):
        secs = len(self.buf) / RATE
        wait = max(0.5, 2.0 * self.cost)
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
                self._final("".join(r.tokens[:k]), "".join(r.tokens[k:]))
                self.buf = self.buf[int(at * RATE):]
                self.last_len = 0
                return
        if self.live:
            self._partial(r.text)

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
        if self.speaking and len(self.buf) > 0.3 * RATE:
            self._final(self.decode(self.buf).text)
        elif self.locked:
            self._final("")
        self.buf = self.buf[:0]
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
                        self.engine.feed(self.take(rs, 3))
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
                            self.engine.feed(self.take(rs, 1))
                        return
                    self.q.put(d)
                    sent += 1
                if not self.q.empty():
                    self.engine.feed(self.take(rs, 1))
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
            line = dict(id=len(self.lines), text=text, gap=gap, by="",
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
        text = " ".join(text.split())[:2000]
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

    def __init__(self, doc, pin, fixed):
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
button:focus-visible,.line:focus-visible,textarea:focus-visible,input:focus-visible{outline:3px solid #60a5fa;outline-offset:1px}
main{max-width:860px;margin:0 auto;padding:16px 20px 140px}
.line{padding:8px 12px;border-radius:6px;cursor:text;border-left:4px solid transparent;overflow-wrap:anywhere}
.line:hover{background:#e7e0cf}.line.para{margin-top:18px}.line.mine{border-color:#1d4ed8}
.line small{color:#6b6558;font-size:13px;margin-left:8px}.line.busy{background:#fde9b8;cursor:not-allowed}
.line.gone{color:#6b6558;font-style:italic}#live{padding:8px 16px;color:#6b6558}
textarea{width:100%;font:inherit;padding:8px;border:2px solid #1d4ed8;border-radius:6px;background:#fff;color:inherit;resize:vertical}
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
async function news(){for(;;){try{const d=await call("/news",{rev,epoch});say("Click a line to fix it");take(d)}
 catch(x){if(x.code===401){try{await join();continue}catch(y){if(y.code===403){location.reload();mem.set("pin","");return}}}
 say("Lost the caption program. Trying again...",true);await wait(2000)}}}
function take(d){if(d.reset){open=null;clearInterval(beat);lines=[];els=[];$("lines").replaceChildren()}rev=d.rev;epoch=d.epoch;busy=d.busy;
 for(const l of d.lines){lines[l.id]=l;if(!els[l.id]){const e=els[l.id]=document.createElement("div");e.tabIndex=0;e.onclick=()=>edit(l.id);
  e.onkeydown=k=>{if(k.target===e&&k.key==="Enter"){k.preventDefault();edit(l.id)}};$("lines").append(e)}}
 lines.forEach((l,i)=>{if(open!==i)draw(i)});$("live").textContent=d.live;if(follow&&open===null)bottom()}
function draw(i){const l=lines[i],e=els[i],b=open!==i&&busy[i];e.className="line"+(l.gap==="\n"?" para":"")+(b?" busy":"")+(l.by?" mine":"")+(l.text?"":" gone");
 const n=document.createElement("small");n.textContent=b?b+" is fixing this":l.by?"fixed by "+l.by:"";e.replaceChildren(l.text||"(removed)",n)}
function bottom(){scrollTo(0,document.body.scrollHeight)}
async function edit(i){if(open===i)return;if(open!==null){const t=els[open].querySelector("textarea");if(t&&t.value.trim()!==lines[open].text){t.focus();return}await close(true)}
 try{await call("/hold",{id:i,on:true,epoch})}catch(x){say(x.message,true);return}
 open=i;const base={rev:lines[i].rev},e=els[i],t=document.createElement("textarea"),r=document.createElement("div"),s=document.createElement("button"),c=document.createElement("button"),m=document.createElement("span");
 t.value=lines[i].text;t.rows=Math.max(2,Math.ceil(t.value.length/75));t.setAttribute("aria-label","Fix this line");r.className="row";s.textContent="Save";c.textContent="Cancel";c.className="quiet";m.className="err";r.append(s,c,m);e.className="line";e.replaceChildren(t,r);t.focus();
 beat=setInterval(()=>call("/hold",{id:i,on:true,epoch}).catch(()=>{}),8000);
 const save=async()=>{if(t.value.trim()===lines[i].text)return close(true);s.disabled=true;try{const d=await call("/edit",{id:i,text:t.value,rev:base.rev,epoch});
  lines[i]={...lines[i],text:t.value.trim().replace(/\s+/g," "),by:name||"you"};close(false);if(d.offer)ask(d.offer)}
  catch(x){s.disabled=false;m.textContent=x.code?x.message:"Not saved. Still trying to reach the caption program.";if(x.code===409&&lines[i].rev!==base.rev){base.rev=lines[i].rev;m.textContent+=' Now: "'+lines[i].text+'"'}}};
 s.onclick=x=>{x.stopPropagation();save()};c.onclick=x=>{x.stopPropagation();close(true)};
 t.onkeydown=k=>{if(k.key==="Enter"&&!k.shiftKey){k.preventDefault();save()}else if(k.key==="Escape")close(true)}}
async function close(release){const i=open;if(i===null)return;open=null;clearInterval(beat);draw(i);els[i].focus({preventScroll:true});if(release)try{await call("/hold",{id:i,on:false,epoch})}catch(x){}if(follow)bottom()}
function ask(o){offer=o;$("otext").textContent='Always change "'+o[0]+'" to "'+o[1]+'" from now on?';$("offer").hidden=false}
$("ono").onclick=()=>{$("offer").hidden=true};$("oyes").onclick=async()=>{try{await call("/always",{wrong:offer[0],right:offer[1]});$("offer").hidden=true}catch(x){$("otext").textContent=x.message}};
addEventListener("scroll",()=>{follow=innerHeight+scrollY>=document.body.scrollHeight-80;$("down").hidden=follow},{passive:true});$("down").onclick=()=>{follow=true;bottom()};
$("save").onclick=()=>{const t=lines.filter(l=>l.text).map(l=>"["+l.at+"] "+l.text).join("\r\n"),a=document.createElement("a");a.href=URL.createObjectURL(new Blob([t],{type:"text/plain"}));a.download="captions.txt";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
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


class CaptionText:
    """Captions that flow as paragraphs and can be scrolled back while they run."""
    PARAGRAPH = 500       # start a new paragraph after about this many letters
    PAUSE = 5.0           # ...or after this many quiet seconds
    KEEP = 400            # paragraphs kept for scrolling back

    def __init__(self, tk, parent, pad=(18, 14)):
        self.frame = tk.Frame(parent, bd=0)
        self.text = tk.Text(self.frame, wrap="word", bd=0, width=1, height=1, padx=pad[0],
                            pady=pad[1], highlightthickness=0, state="disabled", takefocus=0,
                            cursor="arrow")
        self.text.pack(side="left", fill="both", expand=True)
        self.jump = tk.Button(self.frame, text="Jump to live", command=self.live_again,
                              font=("Segoe UI", 14, "bold"), bg="#2563eb", fg="white",
                              bd=0, padx=16, pady=8)
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>", "<B1-Motion>"):
            self.text.bind(ev, lambda _e: self.text.after(30, self._scrolled), add="+")
        self.text.mark_set("live", "1.0")
        self.text.mark_gravity("live", "left")
        self.following = True
        self.clear()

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

    def clear(self):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.mark_set("live", "1.0")
        self.text.configure(state="disabled")
        self.last, self.length, self.when, self.gap = "", 0, 0.0, None
        self.live_again()

    def style(self, size, theme, font="Segoe UI", weight="Thin"):
        bg, fg = THEMES[theme]
        self.text.configure(bg=bg, fg=fg, font=caption_font(font, weight, size),
                            selectbackground="#2563eb", selectforeground="white",
                            spacing2=size // 3, spacing3=size)
        self.frame.configure(bg=bg)
        if self.following:
            self.text.see("end")

    def show(self, kind, text, line=None):
        """Draw a phrase. Returns (gap, text) as drawn."""
        t = self.text
        if text and self.gap is None:          # decide once per phrase how it joins on
            done = self.last[-1:] in (".", "?", "!")
            if not self.last:
                self.gap = ""
            elif done and (self.length > self.PARAGRAPH
                           or time.monotonic() - self.when > self.PAUSE):
                self.gap, self.length = "\n", 0
            else:
                self.gap = " "
        if text and self.last and self.last[-1:] not in (".", "?", "!"):
            first = text.split(" ", 1)[0]      # the same sentence is carrying on
            if first.istitle() and first.lower() in SMALL:
                text = text[0].lower() + text[1:]
        gap = self.gap or ""
        t.configure(state="normal")
        t.delete("live", "end")
        if text:
            t.insert("end", gap + text)
            if line is not None:
                t.tag_add(f"line{line}", f"end-1c-{len(text)}c", "end-1c")
        if kind == "final":
            if text:
                t.mark_set("live", "end-1c")
                self.last, self.when = text, time.monotonic()
                self.length += len(text)
            self.gap = None
            extra = int(t.index("end-1c").split(".")[0]) - self.KEEP
            if extra > 0 and self.following:
                t.delete("1.0", f"{extra + 1}.0")
        t.configure(state="disabled")
        if self.following:
            t.see("end")
        return gap, text

    def line_at(self, event):
        """Which finished line was clicked, or None."""
        for tag in self.text.tag_names(f"@{event.x},{event.y}"):
            if tag.startswith("line"):
                return int(tag[4:])
        return None

    def fix(self, line, text):
        """Put a person's correction on screen, marked for a moment."""
        t, tag = self.text, f"line{line}"
        where = t.tag_ranges(tag)
        if not where:                          # cleared or scrolled off long ago
            return
        start = t.index(where[0])
        a, b = t.get(*where[:2]).split(), text.split()
        last = t.compare(where[1], "==", "live")
        t.configure(state="normal")
        t.delete(where[0], where[1])
        t.insert(start, text or "\u200b", tag)
        for op, _i1, _i2, j1, j2 in difflib.SequenceMatcher(None, a, b, False).get_opcodes():
            if op in ("replace", "insert"):    # light up only the words that changed
                at = len(" ".join(b[:j1])) + (1 if j1 else 0)
                t.tag_add("fixed", f"{start}+{at}c", f"{start}+{at + len(' '.join(b[j1:j2]))}c")
        if last:                               # live words go after the corrected line
            t.mark_set("live", t.tag_ranges(tag)[1])
            self.last = text or self.last
        t.configure(state="disabled")
        t.tag_configure("fixed", background="#2563eb", foreground="white")
        t.after(2500, lambda: t.tag_remove("fixed", "1.0", "end"))
        if self.following:
            t.see("end")


class App:
    """One window: the captions, with every control in the sidebar."""
    SIDE, KEY = "#1f2937", "#374151"

    def __init__(self, tk, ttk, filedialog, messagebox):
        self.tk, self.ttk = tk, ttk
        self.filedialog, self.messagebox = filedialog, messagebox
        self.events = queue.Queue()
        self.engine = self.worker = self.transcript = self.wav = None
        self.again = self.updated = False
        self.alert = self.share = self.editing = None
        self.doc = Doc(lambda line: self.events.put(("fixed", line)))
        self.me = ("Church PC", "here")
        try:
            self.cfg = json.loads(SETTINGS.read_text())
        except (OSError, ValueError):
            self.cfg = {}

        def pick(key, allowed, default):
            return self.cfg.get(key) if self.cfg.get(key) in allowed else default

        r = self.root = tk.Tk()
        r.title(f"Church Captions {version()}")
        dress(r, "ChurchCaptions.Main")
        r.minsize(640, 400)
        r.protocol("WM_DELETE_WINDOW", self.quit)
        self.size = tk.IntVar(value=self.cfg.get("size", 48))
        self.live = tk.BooleanVar(value=self.cfg.get("live", True))
        self.theme = pick("theme", THEMES, "soft dark")
        self.font = pick("font", FONTS, FONTS[0])
        self.weight = pick("weight", WEIGHTS, "Thin")
        self.place()

        self.build_side(r, pick("channel", ("Both", "Left", "Right"), "Both"))
        self.caps = CaptionText(tk, r, (48, 32))
        self.caps.frame.pack(side="left", fill="both", expand=True)
        self.tab = tk.Button(r, text="\u2630", font=("Segoe UI", 16), bd=0, width=3,
                             highlightthickness=0, takefocus=0,
                             command=lambda: self.sidebar(True))
        r.bind("<F11>", lambda _e: r.attributes("-fullscreen", not r.attributes("-fullscreen")))
        r.bind("<Escape>", lambda _e: r.attributes("-fullscreen", False))
        r.bind("<Prior>", lambda _e: self.caps.page(-1))
        r.bind("<Next>", lambda _e: self.caps.page(1))
        self.caps.text.bind("<Double-Button-1>", self.edit_line)
        self.build_editor(r)
        self.sidebar(True)
        self.style()
        self.inputs()
        if self.cfg.get("share"):
            self.sharing(True)
        threading.Thread(target=self.load, daemon=True).start()
        self.look()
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

    def build_side(self, r, channel):
        tk, ttk = self.tk, self.ttk
        self.side = tk.Frame(r, bg=self.SIDE, width=320)
        self.side.pack_propagate(False)
        # A canvas, so the sidebar can be wheel-scrolled on a small screen.
        can = tk.Canvas(self.side, bg=self.SIDE, highlightthickness=0, width=320)
        can.pack(fill="both", expand=True)
        s = tk.Frame(can, bg=self.SIDE, padx=16, pady=10)
        can.create_window(0, 0, window=s, anchor="nw", width=320)
        s.bind("<Configure>", lambda _e: can.configure(scrollregion=can.bbox("all")))

        def wheel(e):
            if can.yview() != (0.0, 1.0):
                can.yview_scroll(-1 if e.delta > 0 else 1, "units")

        def label(text):
            tk.Label(s, text=text, bg=self.SIDE, fg="#cbd5e1", anchor="w",
                     font=("Segoe UI", 10)).pack(fill="x", pady=(9, 2))

        def row():
            f = tk.Frame(s, bg=self.SIDE)
            f.pack(fill="x")
            return f

        def button(parent, text, cmd, bg=self.KEY, fg="white", share=False, pady=5):
            b = tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg, bd=0, pady=pady,
                          activebackground="#4b5563", activeforeground="white", takefocus=0,
                          disabledforeground="#9ca3af", font=("Segoe UI", 11, "bold"))
            b.pack(**(dict(side="left", fill="x", expand=True, padx=1) if share
                      else dict(fill="x", pady=2)))
            return b

        button(s, "Close sidebar  \u00bb", lambda: self.sidebar(False))
        self.notice = tk.Frame(s, bg="#2563eb", padx=10, pady=8)
        self.news = tk.Label(self.notice, bg="#2563eb", fg="white", anchor="w",
                             font=("Segoe UI", 11, "bold"))
        self.news.pack(fill="x", pady=(0, 6))
        n = tk.Frame(self.notice, bg="#2563eb")
        n.pack(fill="x")
        self.up = button(n, "Update now", self.update, "white", "#1d4ed8", True)
        button(n, "Later", self.dismiss, "#1d4ed8", "white", True)

        self.go = button(s, "Start captions", self.toggle, "#15803d", pady=9)
        self.go["state"] = "disabled"
        self.status = tk.Label(s, text="Loading Parakeet...", bg=self.SIDE, fg="white",
                               anchor="w", justify="left", wraplength=284,
                               font=("Segoe UI", 10))
        self.status.pack(fill="x", pady=(2, 4))

        label("Sound input and level")
        self.input = ttk.Combobox(s, state="readonly", postcommand=self.inputs)
        self.input.pack(fill="x")
        self.meter = tk.Canvas(s, width=288, height=12, bg="#111827", highlightthickness=0)
        self.meter.pack(fill="x", pady=6)
        self.bar = self.meter.create_rectangle(0, 0, 0, 12, fill="#3c3", width=0)
        f = row()
        self.channel_b = {c: button(f, c, lambda c=c: self.set_channel(c), share=True)
                          for c in ("Both", "Left", "Right")}
        self.channel = channel

        label("Text size")
        f = row()
        button(f, "A \u2212", lambda: self.resize(-1), share=True)
        tk.Label(f, textvariable=self.size, bg=self.SIDE, fg="white", width=5,
                 font=("Segoe UI", 12, "bold")).pack(side="left")
        button(f, "A +", lambda: self.resize(1), share=True)
        label("Colors")
        f = row()
        for name in THEMES:
            button(f, "Soft" if name.startswith("soft") else "Bright",
                   lambda n=name: self.set_look(theme=n), *THEMES[name], share=True)
        label("Letters")
        f = row()
        self.weight_b = {w: button(f, w, lambda w=w: self.set_look(weight=w), share=True)
                         for w in WEIGHTS}
        self.font_b = button(s, "", lambda: self.set_look(
            font=FONTS[(FONTS.index(self.font) + 1) % len(FONTS)]))
        label("More")
        tk.Checkbutton(s, text="Show words as they are spoken", variable=self.live,
                       command=self.set_live, bg=self.SIDE, fg="white", selectcolor="#111827",
                       activebackground=self.SIDE, activeforeground="white", anchor="w",
                       font=("Segoe UI", 10), bd=0, highlightthickness=0).pack(fill="x")
        f = row()
        button(f, "Clear screen", self.clear, share=True)
        button(f, "Transcripts", self.open_folder, share=True)
        self.share_b = button(s, "Edit from another computer", self.flip_share)
        self.share_t = tk.Label(s, bg="#111827", fg="white", justify="left", anchor="w",
                                wraplength=270, padx=8, pady=6, font=("Segoe UI", 11, "bold"))
        self.test = button(s, "Test with a recording...", self.test_file)
        self.test["state"] = "disabled"

        def bind(w):
            if w is not self.input:
                w.bind("<MouseWheel>", wheel)
            for child in w.winfo_children():
                bind(child)
        bind(self.side)

    # editing ----------------------------------------------------------
    def build_editor(self, r):
        """The box at the bottom for fixing a line on this computer."""
        tk = self.tk
        e = self.editor = tk.Frame(r, bg=self.SIDE, padx=14, pady=10)
        self.edit_note = tk.Label(e, bg=self.SIDE, fg="#cbd5e1", anchor="w",
                                  font=("Segoe UI", 10))
        self.edit_note.pack(fill="x")
        self.edit_box = tk.Text(e, height=3, wrap="word", font=("Segoe UI", 15), undo=True,
                                bg="white", fg="black", insertbackground="black")
        self.edit_box.pack(fill="x", pady=6)
        self.edit_row = tk.Frame(e, bg=self.SIDE)
        self.edit_row.pack(anchor="w")

        def button(text, cmd, bg):
            b = tk.Button(self.edit_row, text=text, command=cmd, bg=bg, fg="white", bd=0,
                          padx=14, pady=5, font=("Segoe UI", 11, "bold"))
            b.pack(side="left", padx=(0, 8))
            return b
        self.save_b = button("Save", self.edit_save, "#1d4ed8")
        self.cancel_b = button("Cancel", self.edit_close, self.KEY)

        def key(fn):
            return lambda _e: (fn(), "break")[1]
        self.edit_box.bind("<Return>", key(self.edit_save))
        self.edit_box.bind("<Escape>", key(self.edit_close))

    def edit_line(self, event):
        i = self.caps.line_at(event)
        if i is None:
            return None
        self.edit_close()
        problem = self.doc.hold(i, self.me)
        if problem:
            self.status["text"] = problem
            return "break"
        line = self.doc.lines[i]
        self.editing = (i, line["rev"])
        self.edit_note["text"] = "Fix this line, then press Enter. Esc cancels."
        self.edit_box.delete("1.0", "end")
        self.edit_box.insert("1.0", line["text"])
        self.save_b.configure(text="Save", command=self.edit_save)
        self.cancel_b["text"] = "Cancel"
        self.edit_box.pack(fill="x", pady=6, before=self.edit_row)
        self.editor.pack(side="bottom", fill="x", before=self.caps.frame)
        self.edit_box.focus_set()
        self.keep_hold(self.editing)
        return "break"

    def keep_hold(self, which):
        if self.editing == which and which:
            self.doc.hold(which[0], self.me)
            self.root.after(8000, lambda: self.keep_hold(which))

    def edit_save(self):
        if not self.editing:
            return
        i, rev = self.editing
        problem, offer = self.doc.edit(i, self.edit_box.get("1.0", "end"), rev, self.me)
        if problem:
            line = self.doc.lines[i] if i < len(self.doc.lines) else None
            if line:
                self.editing = (i, line["rev"])
                problem += f'  Now: "{line["text"]}"'
            self.edit_note["text"] = problem
            return
        self.editing = None
        if not offer:
            self.edit_close()
            return
        wrong, right = offer
        self.edit_note["text"] = f'Saved. Always change "{wrong}" to "{right}" from now on?'
        self.edit_box.pack_forget()
        self.save_b.configure(text="Always fix it", command=lambda: self.always(wrong, right))
        self.cancel_b["text"] = "No, just this once"

    def always(self, wrong, right):
        if add_fix(wrong, right):
            self.reload_fixes()
        self.edit_close()

    def reload_fixes(self):
        if self.engine:
            self.engine.fixes = load_fixes()

    def edit_close(self):
        if self.editing:
            self.doc.hold(self.editing[0], self.me, False)
            self.editing = None
        self.editor.pack_forget()

    def flip_share(self):
        self.sharing(not self.share)
        self.save()

    def sharing(self, on):
        if on:
            pin = str(self.cfg.get("pin") or "")
            if not re.fullmatch(r"\d{6}", pin):
                pin = f"{secrets.randbelow(10 ** 6):06d}"
            try:
                self.share = Share(self.doc, pin, self.reload_fixes)
            except OSError as e:
                self.status["text"] = f"Couldn't turn on editing: {e}"
                return
            self.share_t["text"] = f"On the other computer, open\n{Share.address()}\nPIN: {pin}"
            self.share_t.pack(fill="x", pady=2, after=self.share_b)
            self.share_b.configure(text="Stop editing from others", bg="#2563eb")
        else:
            self.share.close()
            self.share = None
            self.cfg["pin"] = ""               # a new PIN next time
            self.share_t.pack_forget()
            self.share_b.configure(text="Edit from another computer", bg=self.KEY)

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
        self.font_b["text"] = f"Font: {self.font}"
        for group, on in ((self.weight_b, self.weight), (self.channel_b, self.channel)):
            for name, b in group.items():
                b["bg"] = "#2563eb" if name == on else self.KEY
        self.flag(self.alert)
        dark_title(self.root, self.theme in ("soft dark", "dark"))

    def resize(self, way):
        now = self.size.get()
        step = 2 if now + way <= 40 else 5     # finer steps for small text
        self.size.set(max(12, min(140, now + way * step)))
        self.style()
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
                        live=self.live.get(), theme=self.theme, font=self.font,
                        weight=self.weight, window=window, full=full,
                        share=bool(self.share), pin=self.share.pin if self.share else "")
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

    def dismiss(self):
        self.notice.pack_forget()
        self.flag(None)

    def update(self):
        if self.worker:
            self.status["text"] = "Stop the captions before updating."
            return
        self.up["state"] = self.go["state"] = self.test["state"] = "disabled"
        self.status["text"] = "Updating..."

        def work():
            try:
                import updater
                self.events.put(("updated", updater.update()))
            except Exception as e:
                self.events.put(("updated", (False, f"Couldn't update: {e}")))
        threading.Thread(target=work, daemon=True).start()

    # setup ------------------------------------------------------------
    def load(self):
        try:
            self.engine = Engine(lambda k, t: self.events.put((k, t)))
            self.events.put(("ready", None))
        except Exception as e:
            self.events.put(("error", f"Could not load Parakeet: {e}"))

    def inputs(self):
        """Fill the sound input list. Runs each time the list is opened."""
        if not self.worker:       # never rescan while a stream is open
            try:
                names = [n for n, _ in list_inputs()]
            except Exception as e:
                names = []
                self.status["text"] = f"Could not list sound inputs: {e}"
            self.input["values"] = names
            want = self.input.get() or self.cfg.get("input", "")
            self.input.set(want if want in names else (names[0] if names else ""))
        self.input.bind("<<ComboboxSelected>>", lambda _e: self.restart())

    def set_channel(self, name):
        self.channel = name
        self.style()
        self.restart()

    def set_live(self):
        if self.engine:
            self.engine.live = self.live.get()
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
        try:
            if self.transcript is None:
                name = dt.datetime.now().strftime("%Y-%m-%d %H%M%S") + ".txt"
                self.transcript = self.folder() / name
            with open(self.transcript, "a", encoding="utf-8") as f:
                f.write(f"[{line['at']}] {line['text']}\n")
        except OSError as e:
            self.status["text"] = f"Captions are running, but the transcript can't be saved: {e}"

    def rewrite(self):
        """Save the whole transcript again, with the corrections in it."""
        if self.transcript is None:
            return
        try:
            new = self.transcript.with_suffix(".new")
            with self.doc.cond:
                text = "".join(f"[{ln['at']}] {ln['text']}\n" for ln in self.doc.lines
                               if ln["text"])
            new.write_text(text, encoding="utf-8")
            new.replace(self.transcript)
        except OSError as e:
            self.status["text"] = f"The correction couldn't be saved to the transcript: {e}"

    def finish(self, text):
        """A phrase is done: put it on screen, share it and save it."""
        line = len(self.doc.lines)
        gap, text = self.caps.show("final", text, line)
        if text:
            self.doc.add(text, gap)
            self.write(self.doc.lines[line])
        else:
            self.doc.set_live("")

    # start / stop -----------------------------------------------------
    def toggle(self):
        if self.worker:
            self.again = False
            self.worker.stop_flag.set()
            self.go["state"] = "disabled"
            self.status["text"] = "Stopping..."
        else:
            self.start()

    def test_file(self):
        p = self.filedialog.askopenfilename(
            title="Pick a recording",
            filetypes=[("Recordings", "*.wav *.mp3 *.flac *.ogg"), ("All files", "*.*")])
        if p:
            self.start(p)

    def start(self, wav=None):
        if not wav and not self.input.get():
            self.status["text"] = "No sound input found. Plug in the soundboard interface, " \
                                  "then open the sound input list."
            return
        if wav or self.wav:                   # keep tests out of the real transcript
            self.transcript = None
            self.edit_close()
            self.doc.clear()
            self.caps.clear()
        self.wav = wav
        self.listen()
        self.sidebar(False)                   # give the captions the whole window

    def listen(self):
        self.save()
        self.engine.fixes = load_fixes()
        self.engine.live = self.live.get()
        self.again = False
        self.worker = Worker(self.engine, self.events, self.input.get(), self.channel, self.wav)
        self.worker.start()
        keep_awake(True)
        self.go.configure(text="Stop captions", bg="#b91c1c", state="normal")
        self.test["state"] = "disabled"

    def restart(self):
        """Use a newly picked input or channel right away."""
        self.save()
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
        self.go.configure(text="Start captions", bg="#15803d", state="normal")
        self.test["state"] = "normal"
        if not self.status["text"].startswith("Error"):
            self.status["text"] = "Stopped." if asked else "Recording finished."

    def poll(self):
        latest = None         # only the newest in-progress text matters
        try:
            while True:
                kind, val = self.events.get_nowait()
                if kind == "partial":
                    latest = val
                elif kind == "final":
                    latest = None
                    self.finish(val)
                elif kind == "fixed":
                    self.caps.fix(val["id"], val["text"])
                    self.rewrite()
                elif kind == "status":
                    self.status["text"] = val
                    self.flag("#b91c1c" if "problem" in val else None)
                elif kind == "error":
                    self.status["text"] = "Error: " + val
                    self.flag("#b91c1c")
                elif kind == "newer":
                    self.news["text"] = f"Version {val} is available."
                    self.notice.pack(fill="x", pady=4, before=self.go)
                    if not self.alert:
                        self.flag("#2563eb")
                elif kind == "updated":
                    changed, words = val
                    self.up["state"] = "normal"
                    if changed:
                        self.updated = True
                        self.dismiss()
                    if self.engine:
                        self.go["state"] = self.test["state"] = "normal"
                    self.status["text"] = words + (
                        " Close Church Captions and open it again." if changed else "")
                elif kind == "ready":
                    self.status["text"] = "Ready."
                    self.go["state"] = self.test["state"] = "normal"
                elif kind == "stopped" and val is self.worker:
                    self.stopped()
        except queue.Empty:
            pass
        if latest is not None:
            self.doc.set_live(self.caps.show("partial", latest)[1])
        lv = self.worker.level if self.worker else 0.0
        db = 20 * np.log10(max(lv, 1e-4))
        self.meter.coords(self.bar, 0, 0, int(288 * max(0, min(1, (db + 60) / 60))), 12)
        self.meter.itemconfigure(self.bar, fill="#e33" if lv > 0.98 else "#3c3")
        self.root.after(60, self.poll)

    def quit(self):
        if self.worker:
            if not self.messagebox.askyesno("Church Captions",
                                            "Captions are running. Stop and close?"):
                return
            self.worker.stop_flag.set()
            self.worker.join(5)
            while not self.events.empty():      # keep the last words
                kind, val = self.events.get_nowait()
                if kind == "final":
                    self.finish(val)
                elif kind == "fixed":
                    self.rewrite()
        self.save()
        self.root.destroy()


def main():
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    App(tk, ttk, filedialog, messagebox).root.mainloop()


if __name__ == "__main__":
    main()
