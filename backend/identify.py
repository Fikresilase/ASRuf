"""Identify the spoken language of a call from a few of its speech windows.

MMS-LID covers all five languages but often labels Tigrinya as Amharic.
Ethio-ASR separates Amharic, Oromo and Tigrinya, but knows no Somali or Arabic.
So MMS-LID decides between groups, and both share the decision within the first.
"""
from functools import cache

RATE = 16000
MMS = "facebook/mms-lid-256"
MMS_REVISION = "edc73fd00996e671dfc59d16436a29b12b10588a"
LANGS = ("am", "om", "ti", "so", "ar")
MMS_LABELS = ("amh", "orm", "tir", "som", "ara")
SHARED = 3  # Leading entries of LANGS which Ethio-ASR also knows.
SHARED_TAGS = ("[AMH]", "[ORM]", "[TIR]")
WINDOW = 8 * RATE
CONFIDENT = 0.7


def mms_path():
    from huggingface_hub import snapshot_download

    return snapshot_download(MMS, revision=MMS_REVISION, ignore_patterns=["*.md", "*.bin"])


@cache
def models(device, ethio_path):
    import torch
    from transformers import (AutoFeatureExtractor, AutoModelForCTC, AutoTokenizer,
                              Wav2Vec2ForSequenceClassification)

    dtype = torch.float16 if device == "cuda" else torch.float32
    loaded = []
    for path, kind in ((mms_path(), Wav2Vec2ForSequenceClassification),
                       (ethio_path, AutoModelForCTC)):
        loaded.append((AutoFeatureExtractor.from_pretrained(path),
                       kind.from_pretrained(path, dtype=dtype).eval().to(device)))
    ids = {label: int(i) for i, label in loaded[0][1].config.id2label.items()}
    vocab = AutoTokenizer.from_pretrained(ethio_path).get_vocab()
    return loaded, [ids[x] for x in MMS_LABELS], [vocab[x] for x in SHARED_TAGS]


def windows(speech, limit=6):
    """Cut joined speech into equal windows of up to 8 s, spread across the call.

    Turns are joined first because windows below 4 s are often inconclusive.
    """
    import numpy as np

    if len(speech) < RATE // 2:
        return []
    parts = np.array_split(speech, -(-len(speech) // WINDOW))
    return [parts[i * len(parts) // limit] for i in range(limit)] if len(parts) > limit else parts


def read_speech(wav, segments):
    import numpy as np
    import soundfile as sf

    audio, _ = sf.read(wav, dtype="float32")
    spoken = np.zeros(len(audio), dtype=bool)
    for begin, end, _ in segments:
        spoken[max(0, int(begin * RATE)):int(end * RATE)] = True
    return audio[spoken]


def combine(mms, ethio):
    """Merge log scores of one window into probabilities ordered like LANGS."""
    import numpy as np

    mms, ethio = np.asarray(mms, float), np.asarray(ethio, float)
    mms = mms - np.logaddexp.reduce(mms)
    group = np.logaddexp.reduce(mms[:SHARED])
    inside = (mms[:SHARED] - group + ethio - np.logaddexp.reduce(ethio)) / 2
    mms[:SHARED] = group + inside - np.logaddexp.reduce(inside)
    return np.exp(mms)


def decide(votes, covered):
    """Return (language or None, confidence). None means a person should choose.

    `covered` is the share MMS-LID gave our languages among all 256 it knows.
    """
    import numpy as np

    if not len(votes):
        return None, 0.0
    mean = np.mean(votes, axis=0)
    best = int(mean.argmax())
    confidence = float(mean[best] * np.mean(covered))
    return (LANGS[best] if confidence >= CONFIDENT else None), confidence


def identify(wav, segments, device, ethio_path):
    import torch

    (mms, ethio), labels, tags = models(device, ethio_path)
    votes, covered = [], []
    with torch.inference_mode():
        def score(pair, clip):
            extract, model = pair
            inputs = extract(clip, sampling_rate=RATE, return_tensors="pt").to(device)
            inputs = {k: v.to(model.dtype) if v.is_floating_point() else v for k, v in inputs.items()}
            return model(**inputs).logits[0].float().log_softmax(-1)

        for clip in windows(read_speech(wav, segments)):
            general = score(mms, clip)[labels]
            shared = score(ethio, clip)[:, tags].max(0).values
            votes.append(combine(general.cpu(), shared.cpu()))
            covered.append(float(general.exp().sum()))
    language, confidence = decide(votes, covered)
    print(f"Language windows={len(votes)} choice={language} confidence={confidence:.2f}", flush=True)
    return language
