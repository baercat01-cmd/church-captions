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
    """One window: the captions, with every control in the sidebar."""
    SIDE, KEY = "#1f2937", "#374151"

    def __init__(self, tk, ttk, filedialog, messagebox):
        self.tk, self.ttk = tk, ttk
        self.filedialog, self.messagebox = filedialog, messagebox
        self.events = queue.Queue()
        self.engine = self.worker = self.transcript = self.wav = None
        self.again = self.updated = False
        self.alert = None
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
        self.sidebar(True)
        self.style()
        self.inputs()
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
        self.test = button(s, "Test with a recording...", self.test_file)
        self.test["state"] = "disabled"

        def bind(w):
            if w is not self.input:
                w.bind("<MouseWheel>", wheel)
            for child in w.winfo_children():
                bind(child)
        bind(self.side)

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
                        weight=self.weight, window=window, full=full)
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
                    self.caps.show("final", val)
                    if val:
                        self.write(val)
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
            self.caps.show("partial", latest)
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
