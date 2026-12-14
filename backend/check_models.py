"""Warm the persistent cache and run each speech model against a test WAV."""

import subprocess
import sys
from pathlib import Path

import soundfile as sf
from store import LANGUAGES
from worker import diarizer, recognizer, spans


def check(path):
    audio, rate = sf.read(path, dtype="float32")
    if rate != 16000 or audio.ndim != 1 or not len(audio):
        raise ValueError("Provide a nonempty mono 16 kHz WAV.")
    if len(sys.argv) == 2:
        for stage in ["speakers", *LANGUAGES]:
            subprocess.run([sys.executable, __file__, str(path), stage], check=True)
    elif sys.argv[2] == "speakers":
        segments = diarizer().diarize(audio=[str(path)], batch_size=1)[0]
        print("Detected turns", len(list(spans(segments))))
    else:
        lang = sys.argv[2]
        text = recognizer(lang)(audio[:320000])
        print(lang, "decoded characters", len(text), flush=True)
        recognizer.cache_clear()


if __name__ == "__main__":
    check(Path(sys.argv[1]))
