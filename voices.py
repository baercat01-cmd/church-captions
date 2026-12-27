"""Tells when the person talking has changed. Works without the internet once installed."""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

import updater

HERE = Path(__file__).resolve().parent
FILE = HERE / "model" / "voices.onnx"
SIZE = 26530589
SHA = "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"
URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
       "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx")
RATE = 16000
SHORTEST = 1.0            # seconds of sound needed to judge a voice
DIFFERENT = (0.38, 0.47, 0.52)   # less alike than this is another person, after 1, 1.5 and 2.5 s


def fetch():
    """Get the voice file (27 MB) once. Returns True if it is there."""
    if FILE.exists():
        return True
    part = FILE.with_suffix(".part")
    req = urllib.request.Request(URL, headers={"User-Agent": "ChurchCaptions"})
    with urllib.request.urlopen(req, timeout=30, context=updater.trust()) as r:
        data = r.read(SIZE + 1)
    if hashlib.sha256(data).hexdigest() != SHA:
        raise OSError("the voice file didn't download correctly")
    part.write_bytes(data)
    part.replace(FILE)
    return True


class Voices:
    """Remembers the voice that is talking now."""

    def __init__(self):
        self.net, self.now, self.weight = None, None, 0.0

    def ready(self):
        """Start using the voice file as soon as it is there."""
        if self.net is None and FILE.exists():
            try:
                import sherpa_onnx
                self.net = sherpa_onnx.SpeakerEmbeddingExtractor(
                    sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(FILE), num_threads=1))
            except Exception:                  # captions matter more than paragraphs
                self.net = False
        return bool(self.net)

    def hear(self, audio):
        """A voice as numbers, or None if there is too little to go by."""
        if not self.ready() or len(audio) < SHORTEST * RATE:
            return None
        s = self.net.create_stream()
        s.accept_waveform(RATE, audio[-8 * RATE:])
        s.input_finished()
        v = np.array(self.net.compute(s), np.float32)
        return v / max(1e-6, float(np.linalg.norm(v)))

    def changed(self, audio):
        """Is this somebody other than the last person?"""
        if self.now is None:
            return False
        v = self.hear(audio)
        return v is not None and self.differs(v, audio)

    def differs(self, v, audio):
        limit = np.interp(len(audio) / RATE, (SHORTEST, 1.5, 2.5), DIFFERENT)
        return float(v @ self.now) < limit

    def learn(self, audio):
        """A phrase is finished: this is who is talking now."""
        v = self.hear(audio)
        if v is None:
            return
        n = min(len(audio) / RATE, 8.0)
        if self.now is None or self.differs(v, audio):
            self.now, self.weight = v, n
            return
        mix = self.now * self.weight + v * n
        self.now = mix / float(np.linalg.norm(mix))
        self.weight = min(30.0, self.weight + n)
