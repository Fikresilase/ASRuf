"""Time-preserving call preprocessing. No generated high frequencies enter ASR."""
import logging
from threading import Lock
import subprocess
from contextlib import chdir
from contextlib import contextmanager
from functools import cache

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from audio_models import GAN, ROOT, SE, SR, SS

RATE = 16000
MODEL_INIT = Lock()


def opening_tone(x):
    # Require a sustained, almost pure call-progress tone in the first 2 s.
    run = 0
    previous = -1
    for offset in range(0, min(len(x), 2 * RATE) - 639, 640):
        frame = x[offset:offset + 640]
        power = abs(np.fft.rfft(frame * np.hanning(640))) ** 2
        peak = int(power.argmax())
        if (14 <= peak <= 20 and power.sum() > 0.1 and
                power[peak-1:peak+2].sum() > 0.97 * power.sum()):
            run = run + 1 if peak == previous else 1
            previous = peak
            if run >= 5:
                return peak * 25
        else:
            run = 0
    return None


def fit(x, n):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if abs(len(x) - n) > 1024 or not np.isfinite(x).all() or not np.any(x):
        raise ValueError("Invalid audio model output")
    return np.pad(x[:n], (0, max(0, n - len(x))))


@contextmanager
def visible_device(model):
    # ClearVoice parses nvidia-smi free VRAM, which is unavailable on GB10.
    # Each inference child is single-job and sees only its assigned devices.
    original = model.get_free_gpu
    try:
        model.get_free_gpu = lambda self: 0
        yield
    finally:
        model.get_free_gpu = original


@cache
def moss(name):
    from clearvoice import ClearVoice
    from clearvoice.networks import SpeechModel, decode_one_audio

    task = {SS: "speech_separation", SR: "speech_super_resolution"}.get(name, "speech_enhancement")
    # ClearVoice configures process-wide paths and device selection at startup.
    with MODEL_INIT, chdir(ROOT), visible_device(SpeechModel):
        net = ClearVoice(task, [name]).models[0]

    @torch.no_grad()
    def run(x):
        raw = decode_one_audio(net.model, net.device, x[None, :].copy(), net.args)
        if name == SS:
            return [fit(y[:len(x)], len(x)) for y in raw]
        return fit(raw, len(x))
    return run


@cache
def vad_model():
    from silero_vad import load_silero_vad

    return load_silero_vad()


@cache
def extractor_model(device):
    import wesep

    extractor = wesep.load_model_local(str(ROOT / "wesep"))
    extractor.set_device(device)
    extractor.set_vad(False)
    return extractor


def same_length(run, x, n):
    """Pad to one input length: the GPU spends seconds preparing each new shape."""
    return run(np.pad(x, (0, n - len(x))))[:len(x)]


def speech_mask(vad, audio):
    from silero_vad import get_speech_timestamps

    mask = np.zeros(len(audio), dtype=bool)
    for turn in get_speech_timestamps(torch.from_numpy(audio), vad, sampling_rate=RATE,
                                      min_speech_duration_ms=100, threshold=0.35):
        mask[turn["start"]:turn["end"]] = True
    return mask


def rms(x):
    return np.sqrt(np.mean(x*x) + 1e-12)


def choose(base, candidates, vad):
    # Rank by pause noise only after checking that detected speech survived.
    mask = speech_mask(vad, base)
    if mask.sum() < 1600 or (~mask).sum() < 1600:
        return "original", base
    best = rms(base[~mask]) * 0.9
    choice = "original", base
    for name, y in candidates.items():
        detected = speech_mask(vad, y)
        if detected[mask].mean() < 0.90 or rms(y[mask]) < 1e-6:
            continue
        # Reject candidates which lose a quiet reply inside a longer turn.
        if any(m.sum() >= 1600 and detected[i:i+4000][m].mean() < 0.6
               for i in range(0, len(mask), 4000) if (m := mask[i:i+4000]).any()):
            continue
        y = y * (rms(base[mask]) / rms(y[mask]))
        noise = rms(y[~mask])
        if noise < best:
            best = noise
            choice = name, 0.8 * y + 0.2 * base
    return choice


def render(src, dst, filters, rate):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src),
                    "-af", filters, "-ar", str(rate), "-ac", "1", str(dst)],
                   check=True, timeout=600)


def enhance(wav, folder):
    vad = vad_model()
    # The 48K cleaner dithers randomly. Seed it so a recording always reads the same.
    torch.manual_seed(0)
    tone = opening_tone(sf.read(wav, frames=32000, dtype="float32")[0])
    filters = ["highpass=f=65", "adeclick=t=4"]
    if tone:
        filters.insert(0, f"bandreject=f={tone}:t=h:w=40:enable='lt(t,2)'")
    clean = folder / "filtered.wav"
    render(folder / "wide.wav", clean, ",".join(filters), 48000)
    target = folder / "selected.wav"
    with sf.SoundFile(clean) as src, sf.SoundFile(target, "w", RATE, 1) as dst:
        models = {}
        frames = sf.info(wav).frames
        for start in range(0, frames, 12 * RATE):
            # One second of context on both sides, discarded after processing.
            src.seek(3 * max(0, start - RATE))
            left = min(start, RATE)
            n = min(left + 13 * RATE, frames - start + left)
            wide = src.read(3*n, dtype="float32")
            if len(wide) < 3*n:
                wide = np.pad(wide, (0, 3*n-len(wide)))
            x = resample_poly(wide, 1, 3)
            candidates = {}
            if len(x) >= RATE and rms(x) > 0.0001:
                # One at a time: side by side the two models stall each other on the GPU.
                for name in (SE, GAN):
                    try:
                        if name not in models:
                            models[name] = moss(name)
                        y = (same_length(models[name], wide, 14 * 48000) if name == SE
                             else same_length(models[name], x, 14 * RATE))
                        candidates[name] = resample_poly(y, 1, 3) if name == SE else y
                    except Exception:
                        logging.exception("Skipping %s", name)
            name, y = choose(x, candidates, vad)
            print("Audio selection", start // RATE, name, flush=True)
            dst.write(np.clip(y[left:left+12*RATE], -1, 1))
    result = folder / "enhanced.wav"
    render(target, result, "dynaudnorm=f=250:g=9:m=5:p=0.9", RATE)
    if sf.info(result).frames != sf.info(wav).frames:
        raise ValueError("Unexpected change in recording duration")
    return result


def playback(wav, folder, preloaded=None):
    # Restoration is a listening aid only. Keep it separate from recognition.
    out = folder / "enhanced.mp3"
    restored = folder / "restored.wav"
    try:
        run = preloaded.result() if preloaded else moss(SR)
        with sf.SoundFile(wav) as src, sf.SoundFile(restored, "w", 48000, 1) as dst:
            for start in range(0, len(src), RATE * 10):
                src.seek(max(0, start - RATE))
                left = min(start, RATE)
                x = src.read(left + RATE * 11, dtype="float32")
                high = resample_poly(x, 3, 1)
                if len(x) >= RATE and rms(x) > 0.0001:
                    y = same_length(run, high, 12 * 48000 + 1024)
                    high = 0.65 * high + 0.35 * y * rms(high) / rms(y)
                dst.write(high[3*left:3*left+480000])
        render(restored, out, "anull", 48000)
    except Exception:
        logging.exception("Using enhanced playback without bandwidth extension")
        render(wav, out, "anull", RATE)
    return out


def overlaps(turns):
    """Pairwise intersections only. Do not force three voices into two stems."""
    events = {}
    for a, b, speaker in turns:
        if a < b:
            events.setdefault(a, []).append((speaker, 1))
            events.setdefault(b, []).append((speaker, -1))
    active = {}
    previous = 0
    for time in sorted(events):
        if time > previous:
            yield previous, time, tuple(active)
        for speaker, delta in events[time]:
            active[speaker] = active.get(speaker, 0) + delta
            if not active[speaker]:
                del active[speaker]
        previous = time


@torch.no_grad()
def isolate(wav, turns, device, folder):
    """Use WeSep as a speaker reference to assign unordered MossFormer stems."""
    intervals = list(overlaps(turns))
    references = {}
    for a, b, labels in intervals:
        if len(labels) == 1 and b-a >= 2:
            references[labels[0]] = max(references.get(labels[0], (0, 0)), (min(b-a, 6), a))
    pairs = [(a, b, labels) for a, b, labels in intervals
             if len(labels) == 2 and b-a >= 0.4 and all(s in references for s in labels)]
    if not pairs:
        return {}
    extractor = extractor_model(device)
    separate = moss(SS)
    edits = {}
    with sf.SoundFile(wav) as src:
        def read(start, length):
            src.seek(start)
            return src.read(length, dtype="float32")

        for a, b, labels in pairs:
            for start in range(round(a*RATE), round(b*RATE), 8*RATE):
                x = read(start, min(8*RATE, round(b*RATE)-start))
                if len(x) < 6400 or rms(x) < 0.0001:
                    continue
                stems = separate(x)
                matches = []
                for speaker in labels:
                    length, pos = references[speaker]
                    ref = read(round(pos*RATE), round(length*RATE))
                    voice = extractor.extract_speech_from_pcm(
                        torch.from_numpy(x[None]), RATE, torch.from_numpy(ref[None]), RATE
                    )
                    if voice is None:
                        break
                    y = fit(voice.cpu().numpy(), len(x))
                    scores = [abs(np.mean(y*z))/(rms(y)*rms(z)) for z in stems]
                    if max(scores) < 0.45 or abs(scores[0]-scores[1]) < 0.15:
                        break
                    matches.append(int(np.argmax(scores)))
                if len(set(matches)) != 2:
                    continue
                for speaker, index in zip(labels, matches):
                    path = folder / f"stem-{start}-{index}.wav"
                    sf.write(path, stems[index], RATE)
                    edits.setdefault(speaker, []).append((start, len(x), path))
    return edits


def apply_stems(clip, start, edits):
    for offset, length, path in edits:
        a, b = max(start, offset), min(start+len(clip), offset+length)
        if a < b:
            clip[a-start:b-start] = sf.read(path, start=a-offset, frames=b-a, dtype="float32")[0]
