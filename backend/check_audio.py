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
    check_language()
    print("Audio checks passed")


def check_language():
    from identify import LANGS, combine, decide, read_speech, windows

    # MMS-LID leans Amharic on Tigrinya speech. Ethio-ASR corrects it.
    tigrinya = combine(np.log([.7, .01, .28, .005, .005]), np.log([.01, .01, .98]))
    assert LANGS[tigrinya.argmax()] == "ti"
    # Ethio-ASR cannot recognize Somali, so it must not override MMS-LID.
    somali = combine(np.log([.01, .01, .01, .96, .01]), np.log([.01, .98, .01]))
    assert decide([somali], [1])[0] == "so"
    assert decide([somali, tigrinya], [1, 1])[0] is None
    assert decide([somali], [.1])[0] is None  # Mostly a language we do not support.
    assert decide([], [])[0] is None
    picked = windows(np.arange(100 * 16000))
    assert len(picked) == 6 and picked[0][0] == 0 and picked[-1][0] >= 60 * 16000
    assert [len(w) for w in windows(np.zeros(10 * 16000))] == [80000, 80000]
    assert windows(np.zeros(100)) == []
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "call.wav"
        sf.write(file, np.r_[np.full(16000, .5), np.zeros(16000), np.full(8000, .25)], 16000)
        speech = read_speech(file, [(0, 1, "A"), (.5, 1, "B"), (2, 2.5, "A")])
        assert len(speech) == 24000 and speech.all()


if __name__ == "__main__":
    check()
