"""Church Captions - live offline sermon captions (Parakeet TDT 0.6B v2).

Audio in -> voice detector -> Parakeet -> large text on the caption screen.
Nothing here uses the internet.
"""
import ctypes
import datetime as dt
import difflib
import json
import os
import queue
import re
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

    def show(self, kind, text):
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
        t.configure(state="normal")
        t.delete("live", "end")
        if text:
            t.insert("end", self.gap + text)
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


class App:

    def __init__(self, tk, ttk, filedialog, messagebox):
        self.tk, self.filedialog, self.messagebox = tk, filedialog, messagebox
        self.events = queue.Queue()
        self.engine = self.worker = None
        self.cap = None
        self.transcript = None
        try:
            self.cfg = json.loads(SETTINGS.read_text())
        except (OSError, ValueError):
            self.cfg = {}

        r = self.root = tk.Tk()
        r.title("Church Captions")
        dress(r, "ChurchCaptions.Main")
        r.resizable(False, False)
        r.protocol("WM_DELETE_WINDOW", self.quit)
        f = ttk.Frame(r, padding=16)
        f.grid()
        pad = dict(sticky="w", pady=5)

        ttk.Label(f, text="Sound input").grid(row=0, column=0, **pad)
        self.input = ttk.Combobox(f, width=44, state="readonly")
        self.input.grid(row=0, column=1, columnspan=2, **pad)
        ttk.Button(f, text="Refresh", command=self.refresh).grid(row=0, column=3, padx=6)

        ttk.Label(f, text="Channel").grid(row=1, column=0, **pad)
        self.channel = ttk.Combobox(f, width=12, state="readonly",
                                    values=["Both", "Left", "Right"])
        self.channel.set(self.cfg.get("channel", "Both"))
        self.channel.grid(row=1, column=1, **pad)

        ttk.Label(f, text="Caption screen").grid(row=2, column=0, **pad)
        self.screen = ttk.Combobox(f, width=24, state="readonly")
        self.screen.grid(row=2, column=1, **pad)

        ttk.Label(f, text="Text size").grid(row=3, column=0, **pad)
        self.size = tk.IntVar(value=self.cfg.get("size", 60))
        self.theme = self.cfg.get("theme") if self.cfg.get("theme") in THEMES else "soft dark"
        self.font = self.cfg.get("font") if self.cfg.get("font") in FONTS else FONTS[0]
        self.weight = self.cfg.get("weight") if self.cfg.get("weight") in WEIGHTS else "Thin"
        tk.Scale(f, from_=12, to=140, orient="horizontal", length=280,
                 variable=self.size, command=lambda _v: self.style()).grid(
                     row=3, column=1, columnspan=2, **pad)

        self.live = tk.BooleanVar(value=self.cfg.get("live", True))
        ttk.Checkbutton(f, text="Show words while the sentence is still being spoken",
                        variable=self.live, command=self.set_live).grid(
                            row=4, column=1, columnspan=3, **pad)

        ttk.Label(f, text="Sound level").grid(row=5, column=0, **pad)
        self.meter = tk.Canvas(f, width=320, height=18, bg="#222", highlightthickness=0)
        self.meter.grid(row=5, column=1, columnspan=2, **pad)
        self.bar = self.meter.create_rectangle(0, 0, 0, 18, fill="#3c3", width=0)

        b = ttk.Frame(f)
        b.grid(row=6, column=0, columnspan=4, pady=(12, 4), sticky="w")
        self.go = ttk.Button(b, text="Start captions", command=self.toggle, state="disabled")
        self.go.grid(row=0, column=0, padx=(0, 6))
        self.test = ttk.Button(b, text="Test with a recording...",
                               command=self.test_file, state="disabled")
        self.test.grid(row=0, column=1, padx=6)
        self.reopen = ttk.Button(b, text="Show captions", command=self.unhide,
                                 state="disabled")
        self.reopen.grid(row=0, column=2, padx=6)
        ttk.Button(b, text="Transcripts", command=self.open_folder).grid(row=0, column=3, padx=6)

        self.status = ttk.Label(f, text="Loading Parakeet...", wraplength=520)
        self.status.grid(row=7, column=0, columnspan=4, **pad)

        # Only on screen when there is a newer version.
        self.notice = tk.Frame(f, bg="#2563eb", padx=12, pady=8)
        self.news = tk.Label(self.notice, bg="#2563eb", fg="white",
                             font=("Segoe UI", 10, "bold"))
        self.news.pack(side="left")
        self.later = ttk.Button(self.notice, text="Later", command=self.notice.grid_remove)
        self.later.pack(side="right")
        self.up = ttk.Button(self.notice, text="Update now", command=self.update)
        self.up.pack(side="right", padx=8)
        self.updated = False

        self.refresh()
        threading.Thread(target=self.load, daemon=True).start()
        self.look()
        r.after(50, self.poll)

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

    def refresh(self):
        if not self.worker:       # never rescan while a stream is open
            try:
                names = [n for n, _ in list_inputs()]
            except Exception as e:
                names = []
                self.status["text"] = f"Could not list sound inputs: {e}"
            self.input["values"] = names
            want = self.input.get() or self.cfg.get("input", "")
            self.input.set(want if want in names else (names[0] if names else ""))
        self.mons = monitors() or [(0, 0, self.root.winfo_screenwidth(),
                                    self.root.winfo_screenheight())]
        labels = [f"Screen {i + 1}{' (main)' if i == 0 else ''} - {m[2]}x{m[3]}"
                  for i, m in enumerate(self.mons)]
        self.screen["values"] = labels
        i = self.cfg.get("screen", len(labels) - 1)
        self.screen.current(i if 0 <= i < len(labels) else len(labels) - 1)

    def set_live(self):
        if self.engine:
            self.engine.live = self.live.get()

    def save(self):
        self.cfg = dict(input=self.input.get(), channel=self.channel.get(),
                        screen=self.screen.current(), size=self.size.get(),
                        live=self.live.get(), theme=self.theme,
                        font=self.font, weight=self.weight)
        try:
            SETTINGS.write_text(json.dumps(self.cfg))
        except OSError:
            pass

    # caption window ---------------------------------------------------
    def open_caption(self):
        if self.cap:
            self.cap.destroy()
        tk = self.tk
        x, y, w, h = self.mons[self.screen.current()]
        c = self.cap = tk.Toplevel(self.root)
        c.title("Captions")
        c.overrideredirect(True)
        c.geometry(f"{w}x{h}+{x}+{y}")
        self.top = tk.Frame(c)
        self.top.pack(side="top", fill="x")
        self.tops = []
        for sign, cmd in (("\u2715", self.stop), ("\u2013", self.hide),
                          ("\u2630", lambda: self.sidebar(not self.side.winfo_ismapped()))):
            b = tk.Button(self.top, text=sign, command=cmd, font=("Segoe UI", 16), bd=0,
                          highlightthickness=0, width=3, pady=2, takefocus=0)
            b.pack(side="right", padx=2, pady=2)
            self.tops.append(b)
        self.build_side(c)
        self.caps = CaptionText(tk, c, (int(w * 0.04), int(h * 0.04)))
        self.caps.frame.pack(side="left", fill="both", expand=True)
        c.bind("<Escape>", lambda _e: self.hide())
        c.bind("<Prior>", lambda _e: self.caps.page(-1))
        c.bind("<Next>", lambda _e: self.caps.page(1))
        self.sidebar(False)
        self.style()

    def build_side(self, c):
        """The collapsible sidebar on the caption screen."""
        tk = self.tk
        s = self.side = tk.Frame(c, bg="#1f2937", width=290, padx=18, pady=14)
        s.pack_propagate(False)

        def label(text):
            tk.Label(s, text=text, bg="#1f2937", fg="#cbd5e1", anchor="w",
                     font=("Segoe UI", 12)).pack(fill="x", pady=(14, 4))

        def button(parent, text, cmd, bg="#374151", fg="white", **pack):
            b = tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg, bd=0, pady=8,
                          activebackground="#4b5563", activeforeground="white",
                          font=("Segoe UI", 13, "bold"))
            b.pack(**(pack or dict(fill="x", pady=4)))
            return b

        button(s, "Close sidebar  \u00bb", lambda: self.sidebar(False))
        label("Text size")
        row = tk.Frame(s, bg="#1f2937")
        row.pack(fill="x")
        side = dict(side="left", fill="x", expand=True)
        button(row, "A \u2212", lambda: self.resize(-1), **side)
        tk.Label(row, textvariable=self.size, bg="#1f2937", fg="white", width=5,
                 font=("Segoe UI", 14, "bold")).pack(side="left")
        button(row, "A +", lambda: self.resize(1), **side)
        label("Colors")
        for pair in (("soft dark", "soft light"), ("dark", "light")):
            row = tk.Frame(s, bg="#1f2937")
            row.pack(fill="x", pady=2)
            for name in pair:
                words = "Soft" if name.startswith("soft") else "Bright"
                button(row, words, lambda n=name: self.set_look(theme=n), *THEMES[name],
                       side="left", fill="x", expand=True, padx=2)
        label("Letters")
        row = tk.Frame(s, bg="#1f2937")
        row.pack(fill="x")
        self.weight_b = {w: button(row, w, lambda w=w: self.set_look(weight=w), side="left",
                                   fill="x", expand=True, padx=2) for w in WEIGHTS}
        self.font_b = button(s, "", lambda: self.set_look(
            font=FONTS[(FONTS.index(self.font) + 1) % len(FONTS)]))
        label("Captions")
        self.pause_b = button(s, "Pause", self.pause)
        button(s, "Clear screen", self.clear)

    def sidebar(self, show):
        if show:
            self.side.pack(side="right", fill="y", before=self.caps.frame)
        else:
            self.side.pack_forget()
        self.cap.after(30, lambda: self.caps.following and self.caps.text.see("end"))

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

    def style(self):
        if self.cap:
            self.caps.style(self.size.get(), self.theme, self.font, self.weight)
            self.font_b["text"] = f"Font: {self.font}"
            for w, b in self.weight_b.items():
                b["bg"] = "#2563eb" if w == self.weight else "#374151"
            bg, fg = THEMES[self.theme]
            self.top.configure(bg=bg)
            for b in self.tops:
                red = b is self.tops[0]
                b.configure(bg=bg, fg=fg, activebackground="#b91c1c" if red else "#6b7280",
                            activeforeground="white")

    def hide(self):
        """Close the caption screen but keep transcribing."""
        self.cap.withdraw()
        self.reopen["state"] = "normal"
        self.root.deiconify()
        self.root.lift()

    def unhide(self):
        if self.cap:
            self.cap.deiconify()
            self.cap.lift()
        self.reopen["state"] = "disabled"

    def show(self, kind, text):
        if self.cap:
            self.caps.show(kind, text)

    def clear(self):
        if self.cap:
            self.caps.clear()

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

    def write(self, text):
        try:
            if self.transcript is None:
                name = dt.datetime.now().strftime("%Y-%m-%d %H%M%S") + ".txt"
                self.transcript = self.folder() / name
            with open(self.transcript, "a", encoding="utf-8") as f:
                f.write(f"[{dt.datetime.now():%H:%M:%S}] {text}\n")
        except OSError as e:
            self.status["text"] = f"Captions are running, but the transcript can't be saved: {e}"

    # start / stop -----------------------------------------------------
    def toggle(self):
        self.stop() if (self.worker or self.cap) else self.start()

    def test_file(self):
        p = self.filedialog.askopenfilename(
            title="Pick a recording",
            filetypes=[("Recordings", "*.wav *.mp3 *.flac *.ogg"), ("All files", "*.*")])
        if p:
            self.start(p)

    def start(self, wav=None):
        if not wav and not self.input.get():
            self.messagebox.showinfo("Church Captions",
                                     "No sound input found. Plug in the soundboard "
                                     "interface and press Refresh.")
            return
        self.save()
        self.transcript = None
        self.wav = wav
        self.open_caption()
        self.listen()

    def listen(self):
        self.engine.fixes = load_fixes()
        self.engine.live = self.live.get()
        self.closing = False
        self.worker = Worker(self.engine, self.events, self.input.get(),
                             self.channel.get(), self.wav)
        self.worker.start()
        keep_awake(True)
        self.go["text"] = "Stop captions"
        self.test["state"] = "disabled"
        self.pause_b.configure(text="Pause", state="normal")

    def pause(self):
        """Stop listening but leave the words on screen; press again to carry on."""
        if self.worker:
            self.pause_b["state"] = "disabled"
            self.worker.stop_flag.set()
        else:
            self.wav = None                   # after a test recording, go live
            if self.input.get():
                self.listen()

    def stop(self):
        self.closing = True
        if self.worker:
            self.worker.stop_flag.set()
            self.go["state"] = "disabled"
            self.status["text"] = "Stopping..."
        else:
            self.close_caption()
            self.status["text"] = "Stopped."

    def close_caption(self):
        if self.cap:
            self.cap.destroy()
            self.cap = None
        self.reopen["state"] = "disabled"
        self.go.configure(text="Start captions", state="normal")
        self.test["state"] = "normal"

    def stopped(self):
        self.worker = None
        keep_awake(False)
        if self.closing:
            self.close_caption()
            done = "Stopped."
        else:
            self.pause_b.configure(text="Resume", state="normal")
            done = "Recording finished." if self.wav else "Paused."
        if not self.status["text"].startswith("Error"):
            self.status["text"] = done

    def poll(self):
        latest = None         # only the newest in-progress text matters
        try:
            while True:
                kind, val = self.events.get_nowait()
                if kind == "partial":
                    latest = val
                elif kind == "final":
                    latest = None
                    self.show("final", val)
                    if val:
                        self.write(val)
                elif kind == "status":
                    self.status["text"] = val
                elif kind == "error":
                    self.status["text"] = "Error: " + val
                elif kind == "newer":
                    self.news["text"] = f"Version {val} is available."
                    self.notice.grid(row=8, column=0, columnspan=4, sticky="ew", pady=(10, 0))
                elif kind == "updated":
                    changed, words = val
                    if changed:
                        self.updated = True
                        self.notice.grid_remove()
                    self.up["state"] = "normal"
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
            self.show("partial", latest)
        lv = self.worker.level if self.worker else 0.0
        db = 20 * np.log10(max(lv, 1e-4))
        self.meter.coords(self.bar, 0, 0, int(320 * max(0, min(1, (db + 60) / 60))), 18)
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
                if kind == "final" and val:
                    self.write(val)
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
