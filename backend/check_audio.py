"""Run with python check_audio.py in the worker image, no recordings needed."""
import numpy as np
import soundfile as sf
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import enhance


def check():
    assert enhance.match_order([[.6, .1], [.2, .7]]) == [0, 1]
    assert enhance.match_order([[.1, .6], [.7, .2]]) == [1, 0]
    assert enhance.match_order([[.6, .58], [.2, .7]]) is None
    assert enhance.match_order([[.6, .1], [.7, .2]]) is None
    assert enhance.match_order([[np.nan, .1], [.2, .7]]) is None
    tone = np.sin(2*np.pi*425*np.arange(16000)/16000)
    assert enhance.opening_tone(tone) == 425
    assert enhance.opening_tone(tone[:1500]) is None
    assert enhance.opening_tone(np.zeros(32000)) is None
    assert list(enhance.overlaps([(0, 4, "a"), (3, 5, "b")])) == [
        (0, 3, ("a",)), (3, 4, ("a", "b")), (4, 5, ("b",))]
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "stem.wav"
        sf.write(file, np.full(1000, 0.5), 16000)
        clip = np.zeros(900)
        enhance.apply_stems(clip, 700, [(500, 1000, file)])
        assert np.all(clip[:800] == .5) and not clip[800:].any()
    mask = np.arange(16000) < 12000
    base = np.where(mask, 0.3, 0.05)
    with patch.object(enhance, "speech_mask", side_effect=[mask, mask, ~mask]):
        name, y = enhance.choose(base, {"clean": base*mask, "bad": base*~mask}, None)
        assert name == "clean" and len(y) == len(base)
    print("Audio checks passed")


if __name__ == "__main__":
    check()
