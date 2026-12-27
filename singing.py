"""Tells singing and music from talking. Works without the internet once installed."""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

import updater

HERE = Path(__file__).resolve().parent
URL = updater.SOURCE + "models/"
FILES = {"singing.onnx": "73aa22e783115f6a4ae169b36089907e07d0fd44795595eddea9c1bfc74cc945",
         "singing.csv": "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429"}
RATE = 16000
WINDOW, HOP = 3 * RATE, RATE // 2
TALK = {"Speech", "Conversation", "Narration, monologue", "Male speech, man speaking",
        "Female speech, woman speaking", "Child speech, kid speaking"}
VOICES = {"Singing", "Choir", "A capella", "Vocal music", "Chant", "Mantra", "Male singing",
          "Female singing", "Child singing", "Christian music", "Gospel music", "Lullaby",
          "Humming", "Opera", "Song", "Carnatic music"}


def there():
    return all((HERE / "model" / f).exists() for f in FILES)


def fetch():
    """Get the files (6 MB) once."""
    for name, digest in FILES.items():
        f = HERE / "model" / name
        if f.exists():
            continue
        req = urllib.request.Request(URL + name, headers={"User-Agent": "ChurchCaptions"})
        with urllib.request.urlopen(req, timeout=30, context=updater.trust()) as r:
            data = r.read(20_000_000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise OSError(f"{name} didn't download correctly")
        part = f.with_suffix(".part")
        part.write_bytes(data)
        part.replace(f)


class Listener:
    """Hears a stream of sound and says talk, maybe or song."""

    def __init__(self):
        self.net = None
        self.reset()

    def reset(self):
        self.last = np.zeros(0, np.float32)    # the newest few seconds
        self.new = 0
        self.state, self.count = "talk", 0
        self.sung = False                      # voices, not only instruments

    def ready(self):
        if self.net is None and there():
            try:
                import sherpa_onnx as s
                d = HERE / "model"
                self.net = s.AudioTagging(s.AudioTaggingConfig(
                    model=s.AudioTaggingModelConfig(ced=str(d / "singing.onnx"), num_threads=1),
                    labels=str(d / "singing.csv"), top_k=527))
            except Exception:                  # captions matter more
                self.net = False
        return bool(self.net)

    def score(self, x):
        """(talking, music, singing voices), each 0 to 1."""
        st = self.net.create_stream()
        st.accept_waveform(RATE, x)
        talk = music = voices = 0.0
        for e in self.net.compute(st, 527):
            if e.name in TALK:
                talk = max(talk, e.prob)
            elif e.name == "Music":
                music = e.prob
            elif e.name in VOICES:
                voices = max(voices, e.prob)
        return talk, music, voices

    def hear(self, x):
        """Returns talk, maybe (sounds like a song, not sure yet) or song."""
        self.last = np.concatenate([self.last, x])[-WINDOW:]
        self.new += len(x)
        if self.new < HOP or len(self.last) < 2 * RATE or not self.ready():
            return self.state
        self.new = 0
        talk, music, voices = self.score(self.last)
        if self.state == "song":
            self.sung = self.sung or voices > 0.12
            self.count = self.count + 1 if talk > 0.4 else 0
            if self.count >= 2:
                self.state, self.count = "talk", 0
        else:
            song = talk < 0.25 and max(music, voices) > 0.3
            self.count = self.count + 1 if song else 0
            self.state = "song" if self.count >= 5 else "maybe" if self.count else "talk"
            if self.state == "song":
                self.count, self.sung = 0, voices > 0.12
        return self.state
