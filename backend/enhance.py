"""Time-preserving call preprocessing. No generated high frequencies enter ASR."""
import logging
from concurrent.futures import ThreadPoolExecutor, wait
from time import perf_counter
import subprocess
from functools import cache

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from audio_models import ROOT

RATE = 16000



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


@cache
def denoiser(slot):
    import sherpa_onnx
    config = sherpa_onnx.OfflineSpeechDenoiserConfig()
    config.model.dpdfnet.model = str(ROOT / "fast-t1-v1.onnx")
    return sherpa_onnx.OfflineSpeechDenoiser(config)


@cache
def restorer(device):
    from LavaSR.enhancer.enhancer import LavaBWE
    return LavaBWE(str(ROOT / "lava/enhancer_v2"), device=device)


@cache
def separator(device):
    from asteroid.models import ConvTasNet
    checkpoint = torch.load(ROOT / "tasnet/pytorch_model.bin", map_location="cpu", weights_only=True)
    return ConvTasNet.from_pretrained(checkpoint).eval().to(device)


@cache
def vad_model(slot):
    from silero_vad import load_silero_vad

    return load_silero_vad()


@cache
def speaker_encoder(device):
    from wespeaker.models.campplus import CAMPPlus
    model = CAMPPlus()
    weights = torch.load(ROOT / "campplus/avg_model.pt", map_location="cpu", weights_only=True)
    weights.pop("projection.weight", None)  # Training classifier only.
    model.load_state_dict(weights)
    return model.eval().to(device)


@cache
def filterbank(device):
    from torchaudio.compliance.kaldi import get_mel_banks
    banks, _ = get_mel_banks(80, 512, RATE, 20, 0, 100, -500, 1.0)
    window = torch.hann_window(400, periodic=False).pow(0.85)
    return banks.T.contiguous().to(device), window.to(device)


def embedding_pair(waves):
    # Batched Kaldi 25 ms Povey windows, 10 ms hop, no dither.
    banks, window = filterbank(waves.device)
    frames = (waves * 32768).unfold(1, 400, 160)
    frames = frames - frames.mean(-1, keepdim=True)
    frames = frames - 0.97 * torch.cat((frames[..., :1], frames[..., :-1]), dim=-1)
    power = torch.fft.rfft(frames * window, n=512).abs().square()
    features = (power[..., :-1] @ banks).clamp_min(torch.finfo(torch.float32).eps).log()
    features = features - features.mean(1, keepdim=True)
    model = speaker_encoder(waves.device.type)
    with torch.autocast("cuda", enabled=waves.is_cuda, dtype=torch.float16):
        vectors = model(features)
    return torch.nn.functional.normalize(vectors.float(), dim=1)


# Only the single-job worker calls these; capture before concurrent ASR starts.
_graphs = {}


@torch.no_grad()
def warm_matching():
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    separator("cuda")
    speaker_encoder("cuda")
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        for name, fn, batch in (("split", separator("cuda"), 1), ("embed", embedding_pair, 2)):
            sample = torch.randn(batch, 2 * RATE, device="cuda") * 0.05
            for _ in range(3):
                fn(sample)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph, stream=stream):
                    output = fn(sample)
                graph.replay()
                _graphs[name] = (graph, sample, output)
                print(f"CUDA graph ready: {name}", flush=True)
            except RuntimeError:
                logging.exception("Using eager %s inference", name)
    torch.cuda.current_stream().wait_stream(stream)


def infer_pair(name, fn, x):
    if x.is_cuda and name in _graphs and x.shape == _graphs[name][1].shape:
        graph, sample, output = _graphs[name]
        sample.copy_(x)
        graph.replay()
        return output.clone()
    return fn(x)


def match_order(scores):
    # Require both stems to independently support the same one-to-one mapping.
    order = []
    for row in scores:
        if not np.isfinite(row).all() or max(row) < 0.35 or abs(row[0]-row[1]) < 0.10:
            return None
        order.append(int(np.argmax(row)))
    return order if len(set(order)) == 2 else None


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


CLEANERS = ThreadPoolExecutor(max_workers=5)


def clean_chunk(slot, x):
    # Each slot owns its recurrent VAD and ONNX session.
    model, vad = denoiser(slot), vad_model(slot)
    if len(x) < RATE or rms(x) <= 0.0001:
        return "original", x
    y = fit(model.run(x, RATE).samples, len(x))
    return choose(x, {"Fast-DPDFNet": y}, vad)


def enhance(wav, folder):
    tone = opening_tone(sf.read(wav, frames=32000, dtype="float32")[0])
    filters = ["highpass=f=65", "adeclick=t=4"]
    if tone:
        filters.insert(0, f"bandreject=f={tone}:t=h:w=40:enable='lt(t,2)'")
    clean = folder / "filtered.wav"
    render(wav, clean, ",".join(filters), RATE)
    target = folder / "selected.wav"
    with sf.SoundFile(clean) as src, sf.SoundFile(target, "w", RATE, 1) as dst:
        frames = sf.info(wav).frames
        starts = range(0, frames, 12 * RATE)
        for offset in range(0, len(starts), 5):
            jobs = []
            try:
                for slot, start in enumerate(starts[offset:offset+5]):
                    left = min(start, RATE)
                    src.seek(start - left)
                    x = src.read(left + 13 * RATE, dtype="float32")
                    jobs.append((start, left, CLEANERS.submit(clean_chunk, slot, x)))
                for start, left, job in jobs:
                    name, y = job.result()
                    print("Audio selection", start // RATE, name, flush=True)
                    dst.write(np.clip(y[left:left+12*RATE], -1, 1))
            finally:
                # Drain outstanding work before reusing a slot after a failed chunk.
                wait([job for _, _, job in jobs])
    result = folder / "enhanced.wav"
    render(target, result, "dynaudnorm=f=250:g=9:m=5:p=0.9", RATE)
    if sf.info(result).frames != sf.info(wav).frames:
        raise ValueError("Unexpected change in recording duration")
    return result


def playback(wav, folder, device):
    # Restoration is a listening aid only. Keep it separate from recognition.
    out = folder / "enhanced.mp3"
    restored = folder / "restored.wav"
    try:
        run = restorer(device)
        with sf.SoundFile(wav) as src, sf.SoundFile(restored, "w", 48000, 1) as dst:
            for start in range(0, len(src), RATE * 10):
                src.seek(max(0, start - RATE))
                left = min(start, RATE)
                x = src.read(left + RATE * 11, dtype="float32")
                high = resample_poly(x, 3, 1)
                if len(x) >= RATE and rms(x) > 0.0001:
                    batch = np.pad(high, (0, 12 * 48000 - len(high)))
                    y = run.infer(torch.from_numpy(batch[None])).cpu().numpy()
                    y = fit(y, len(batch))[:len(high)]
                    high = 0.65 * high + 0.35 * y * rms(high) / rms(y)
                dst.write(high[3*left:3*left+480000])
        render(restored, out, "anull", 48000)
        print("LavaSR v2 playback encoded", flush=True)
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
    """Match separated voices to clean references from this recording only."""
    intervals = list(overlaps(turns))
    references = {}
    for a, b, labels in intervals:
        if len(labels) == 1 and b-a >= 2:
            references[labels[0]] = max(references.get(labels[0], (0, 0)), (min(b-a, 6), a))
    pairs = [(a, b, labels) for a, b, labels in intervals
             if len(labels) == 2 and b-a >= 0.4 and all(s in references for s in labels)]
    if not pairs:
        return {}
    embeddings = {}
    separate = separator(device)
    print(f"Conv-TasNet overlap windows={len(pairs)}", flush=True)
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
                before = perf_counter()
                # Use real neighboring speech as context for short overlaps.
                width = max(2*RATE, len(x))
                origin = max(0, min(start - (width-len(x))//2, len(src)-width))
                mix = torch.from_numpy(read(origin, width)[None]).to(device)
                separated = infer_pair("split", separate, mix)[0]
                offset = start-origin
                stems = separated[:, offset:offset+len(x)]
                if not all(label in embeddings for label in labels):
                    refs = []
                    for label in labels:
                        length, pos = references[label]
                        refs.append(read(round((pos + length/2)*RATE)-RATE, 2*RATE))
                    vectors = infer_pair("embed", embedding_pair, torch.from_numpy(np.stack(refs)).to(device))
                    embeddings.update(zip(labels, vectors))
                refs = torch.stack([embeddings[label] for label in labels])
                # Repeat only the overlap for matching; surrounding speech would
                # otherwise bias a stem toward a neighboring speaker.
                probe = stems.repeat(1, (2*RATE+len(x)-1)//len(x))[:, :2*RATE]
                voices = infer_pair("embed", embedding_pair, probe)
                scores = (refs @ voices.T).cpu().numpy()
                matches = match_order(scores)
                print(f"CAM++ overlap={len(x)/RATE:.2f}s wall={perf_counter()-before:.4f}s accepted={bool(matches)}", flush=True)
                if not matches:
                    continue
                stems = [fit(z, len(x)) for z in stems.cpu().numpy()]
                for speaker, index in zip(labels, matches):
                    path = folder / f"stem-{start}-{index}.wav"
                    sf.write(path, stems[index], RATE)
                    edits.setdefault(speaker, []).append((start, len(x), path))
    print(f"Matched overlap windows={sum(map(len, edits.values())) // 2}", flush=True)
    return edits


def apply_stems(clip, start, edits):
    for offset, length, path in edits:
        a, b = max(start, offset), min(start+len(clip), offset+length)
        if a < b:
            clip[a-start:b-start] = sf.read(path, start=a-offset, frames=b-a, dtype="float32")[0]
