"""Parakeet and Whisper side by side, hearing the same audio."""
import datetime as dt
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"
HERE = Path(__file__).resolve().parent


def add_gpu_files():
    """Let Windows find the NVIDIA libraries that were installed with pip."""
    if sys.platform != "win32":
        return
    for d in (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"):
        os.add_dll_directory(str(d))
        os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]


add_gpu_files()
import numpy as np          # noqa: E402
import captions as c        # noqa: E402

WHISPER = HERE / "whisper"
WORDS = HERE / "church words.txt"


class WhisperEngine(c.Engine):
    """Same phrase handling as Parakeet, with Whisper doing the listening."""

    def __init__(self, emit, live=True):
        self._setup(emit, live)
        from faster_whisper import WhisperModel
        self.why_cpu = ""
        try:
            self.model = WhisperModel(str(WHISPER), device="cuda", compute_type="int8_float16")
            self.where = "graphics card"
            self.decode(np.zeros(c.RATE, np.float32))   # fails here if NVIDIA files are missing
        except Exception as e:
            self.why_cpu = str(e)
            self.model = WhisperModel(str(WHISPER), device="cpu", compute_type="int8",
                                      cpu_threads=4)
            self.where = "processor"
            self.decode(np.zeros(c.RATE, np.float32))
        self.reset()

    def _setup(self, emit, live):
        # The parts of Engine.__init__ that aren't Parakeet. captions.py as installed
        # builds both together, so the voice detector is set up again here.
        self.emit, self.live = emit, live
        self.fixes = c.load_fixes()
        v = c.sherpa_onnx.VadModelConfig()
        v.silero_vad.model = str(c.MODEL / "silero_vad.onnx")
        v.silero_vad.threshold = 0.4
        v.silero_vad.min_silence_duration = 0.8
        v.silero_vad.min_speech_duration = 0.2
        v.silero_vad.max_speech_duration = 3600
        v.sample_rate = c.RATE
        self.vad = c.sherpa_onnx.VoiceActivityDetector(v, buffer_size_in_seconds=60)
        self.voices = c.voices.Voices()
        self.closing = False

    def reset(self):
        super().reset()
        self.closing = False
        try:
            lines = WORDS.read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            lines = []
        self.words = ", ".join(s.strip() for s in lines
                               if s.strip() and not s.startswith("#")) or None

    def decode(self, audio):
        t = time.perf_counter()
        need_times = not self.closing and len(audio) >= c.SOFT_MAX * c.RATE
        segs, _ = self.model.transcribe(
            audio, language="en", beam_size=5 if self.closing else 1,
            temperature=[0.0, 0.2, 0.4], condition_on_previous_text=False,
            word_timestamps=need_times, without_timestamps=not need_times,
            hotwords=getattr(self, "words", None))
        segs = list(segs)
        words = [w for s in segs for w in (s.words or [])]
        self.cost = time.perf_counter() - t
        return SimpleNamespace(text="".join(s.text for s in segs),
                               tokens=[w.word for w in words],
                               timestamps=[w.start for w in words])

    def flush(self):
        self.closing = True
        try:
            super().flush()
        finally:
            self.closing = False


class Lane(threading.Thread):
    """Runs one model on its own, so a slow one can't hold up the other."""

    def __init__(self, engine, name, emit):
        super().__init__(daemon=True)
        self.engine, self.label, self.emit = engine, name, emit
        self.q = queue.Queue()
        self.start()

    def run(self):
        while True:
            jobs = [self.q.get()]
            while not self.q.empty():
                jobs.append(self.q.get_nowait())
            audio = []
            for kind, val in jobs + [(None, None)]:
                try:
                    if kind == "audio":
                        audio.append(val)
                        continue
                    if audio:
                        self.engine.feed(np.concatenate(audio))
                        audio = []
                    if kind == "flush":
                        self.engine.flush()
                    elif kind == "reset":
                        self.engine.reset()
                except Exception as e:
                    audio = []
                    self.emit(self.label, "error", f"{type(e).__name__}: {e}")
                if kind == "flush":
                    val.set()


class Pair:
    """Looks like one engine to the audio code, but feeds both models."""

    def __init__(self, lanes):
        self.lanes = lanes

    def feed(self, x):
        for lane in self.lanes:
            lane.q.put(("audio", x))

    def reset(self):
        for lane in self.lanes:
            lane.q.put(("reset", None))

    def flush(self):
        waits = [threading.Event() for _ in self.lanes]
        for lane, w in zip(self.lanes, waits):
            lane.q.put(("flush", w))
        for w in waits:
            w.wait(60)


class App:
    def __init__(self, tk, ttk, filedialog, messagebox):
        self.filedialog, self.messagebox = filedialog, messagebox
        self.events = queue.Queue()
        self.pair = self.worker = None
        self.stamp = ""
        r = self.root = tk.Tk()
        r.title("Parakeet and Whisper side by side")
        r.geometry("1280x760")
        c.dress(r, "ChurchCaptions.Compare")
        r.protocol("WM_DELETE_WINDOW", self.quit)
        r.bind("<F11>", lambda _e: r.attributes("-fullscreen", not r.attributes("-fullscreen")))
        r.bind("<Escape>", lambda _e: r.attributes("-fullscreen", False))
        bar = ttk.Frame(r, padding=8)
        bar.pack(fill="x")
        try:
            cfg = json.loads(c.SETTINGS.read_text())
        except (OSError, ValueError):
            cfg = {}
        self.input = ttk.Combobox(bar, width=38, state="readonly")
        self.input.pack(side="left")
        ttk.Button(bar, text="Refresh", command=self.refresh).pack(side="left", padx=4)
        self.channel = ttk.Combobox(bar, width=7, state="readonly",
                                    values=["Both", "Left", "Right"])
        self.channel.set(cfg.get("channel", "Both"))
        self.channel.pack(side="left", padx=4)
        self.go = ttk.Button(bar, text="Start", command=self.toggle, state="disabled")
        self.go.pack(side="left", padx=4)
        self.test = ttk.Button(bar, text="Test with a recording...", state="disabled",
                               command=self.test_file)
        self.test.pack(side="left", padx=4)
        self.size = tk.IntVar(value=30)
        self.theme = "soft dark"
        ttk.Label(bar, text="Text size").pack(side="left", padx=(10, 2))
        ttk.Spinbox(bar, from_=12, to=90, increment=2, width=4, textvariable=self.size,
                    command=self.style).pack(side="left")
        ttk.Button(bar, text="Dark / light", command=self.flip).pack(side="left", padx=6)
        self.meter = tk.Canvas(bar, width=120, height=16, bg="#222", highlightthickness=0)
        self.meter.pack(side="left", padx=10)
        self.bar = self.meter.create_rectangle(0, 0, 0, 16, fill="#3c3", width=0)
        self.status = ttk.Label(r, text="Loading both models. This can take a minute...",
                                padding=(8, 0))
        self.status.pack(fill="x")
        body = tk.Frame(r, bg="#444")
        body.pack(fill="both", expand=True, pady=(8, 0))
        body.rowconfigure(1, weight=1)
        self.text, self.head = {}, {}
        for i, name in enumerate(("Parakeet", "Whisper")):
            body.columnconfigure(i, weight=1, uniform="x")
            h = self.head[name] = tk.Label(body, text=name, bg="#222", fg="white",
                                           font=("Segoe UI", 13, "bold"), pady=6)
            h.grid(row=0, column=i, sticky="ew", padx=1)
            t = self.text[name] = c.CaptionText(tk, body)
            t.frame.grid(row=1, column=i, sticky="nsew", padx=1)
        self.style()
        self.refresh()
        if cfg.get("input") in list(self.input["values"]):
            self.input.set(cfg["input"])
        threading.Thread(target=self.load, daemon=True).start()
        r.after(50, self.poll)

    def load(self):
        def emit(name, kind, text):
            self.events.put((name, (kind, text)))
        try:
            p = c.Engine(lambda k, t: emit("Parakeet", k, t))
            w = WhisperEngine(lambda k, t: emit("Whisper", k, t))
            self.pair = Pair([Lane(p, "Parakeet", emit), Lane(w, "Whisper", emit)])
            self.where = {"Parakeet": "processor", "Whisper": w.where}
            self.events.put(("ready", w.why_cpu))
        except Exception as e:
            self.events.put(("error", f"Could not load the models: {e}"))

    def refresh(self):
        if self.worker:
            return
        try:
            names = [n for n, _ in c.list_inputs()]
        except Exception as e:
            names = []
            self.status["text"] = f"Could not list sound inputs: {e}"
        self.input["values"] = names
        if self.input.get() not in names:
            self.input.set(names[0] if names else "")

    def style(self):
        for t in self.text.values():
            t.style(self.size.get(), self.theme)

    def flip(self):
        self.theme = "soft light" if self.theme == "soft dark" else "soft dark"
        self.style()

    def toggle(self):
        if self.worker:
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
            self.messagebox.showinfo("Side by side", "No sound input found.")
            return
        for t in self.text.values():
            t.clear()
        fixes = c.load_fixes()
        for lane in self.pair.lanes:
            lane.engine.fixes = fixes
        self.stamp = dt.datetime.now().strftime("%Y-%m-%d %H%M%S")
        self.worker = c.Worker(self.pair, self.events, self.input.get(),
                               self.channel.get(), wav)
        self.worker.start()
        c.keep_awake(True)
        self.go["text"] = "Stop"
        self.test["state"] = "disabled"

    def write(self, name, text):
        try:
            with open(c.App.folder() / f"{self.stamp} {name}.txt", "a", encoding="utf-8") as f:
                f.write(f"[{dt.datetime.now():%H:%M:%S}] {text}\n")
        except OSError as e:
            self.status["text"] = f"The transcript can't be saved: {e}"

    def poll(self):
        latest = {}
        try:
            while True:
                who, val = self.events.get_nowait()
                if who in self.text:
                    kind, text = val
                    if kind == "phrase":
                        self.text[who].paras.phrase(*text)
                    elif kind == "partial":
                        latest[who] = text
                    elif kind == "final":
                        latest.pop(who, None)
                        self.text[who].show("final", text)
                        if text:
                            self.write(who, text)
                    else:
                        self.status["text"] = f"{who} error: {text}"
                elif who == "status":
                    self.status["text"] = val
                elif who == "error":
                    self.status["text"] = "Error: " + val
                elif who == "ready":
                    self.status["text"] = "Ready." if not val else (
                        "Ready, but Whisper couldn't use the graphics card and will be "
                        f"slow. Reason: {val}")
                    self.go["state"] = self.test["state"] = "normal"
                elif who == "stopped" and val is self.worker:
                    self.worker = None
                    c.keep_awake(False)
                    self.go.configure(text="Start", state="normal")
                    self.test["state"] = "normal"
                    if "rror" not in self.status["text"]:
                        self.status["text"] = "Stopped. Both transcripts are in " \
                                              "Documents > Church Captions."
        except queue.Empty:
            pass
        for who, text in latest.items():
            self.text[who].show("partial", text)
        if self.pair:
            for lane in self.pair.lanes:
                self.head[lane.label]["text"] = (
                    f"{lane.label}  -  {self.where[lane.label]}, "
                    f"{lane.engine.cost:.2f} s per update")
        lv = self.worker.level if self.worker else 0.0
        db = 20 * np.log10(max(lv, 1e-4))
        self.meter.coords(self.bar, 0, 0, int(120 * max(0, min(1, (db + 60) / 60))), 16)
        self.root.after(60, self.poll)

    def quit(self):
        if self.worker:
            self.worker.stop_flag.set()
            self.worker.join(5)
            while not self.events.empty():
                who, val = self.events.get_nowait()
                if who in self.text and val[0] == "final" and val[1]:
                    self.write(who, val[1])
        self.root.destroy()


def main():
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    App(tk, ttk, filedialog, messagebox).root.mainloop()


if __name__ == "__main__":
    main()
