FROM nvcr.io/nvidia/pytorch:26.11-py3
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libboost-program-options-dev libboost-thread-dev libboost-system-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
# Preserve NVIDIA's CUDA-enabled torch, torchvision and Triton builds.
RUN printf 'torch\ntorchvision\ntriton\n' > /tmp/provided && uv venv --system-site-packages && \
    uv pip install --excludes /tmp/provided --no-cache minio 'psycopg[binary]' httpx \
    'transformers[audio]>=5.27' 'nemo_toolkit[asr]' torchaudio soundfile pyctcdecode kenlm
ENV PATH="/srv/.venv/bin:$PATH"
RUN uv pip install --no-cache --no-deps pyarrow==20.0.0 fasttext-wheel==0.9.2
RUN uv pip install --no-cache --no-deps clearvoice==0.1.2 silero-vad==6.3 && uv pip install --excludes /tmp/provided --no-cache gdown pydub python_speech_features==0.6 rotary_embedding_torch==0.8.3 scenedetect==0.6.6 torchinfo yamlargparse opencv-python-headless==4.10.0.84 "numpy<2" kaldiio tableprint fire
RUN curl -fsSL --connect-timeout 15 --retry 4 https://codeload.github.com/wenet-e2e/wesep/zip/4c899c49c300a83f9cfd0d06a4acde7894abae0c -o /tmp/wesep.zip && \
    curl -fsSL --connect-timeout 15 --retry 4 https://codeload.github.com/wenet-e2e/wespeaker/zip/9fecd6cb4f47475d01761d87c826298dff4ef18c -o /tmp/wespeaker.zip && \
    echo "c8bc252bacec5e03d7651975610ee4ca0185cd9604b789b85c1677637e1f41bc  /tmp/wesep.zip" | sha256sum -c - && \
    echo "bd5a560e671c644e6ed83cbcd780643b7ad8132324f2b9187da5b5e6229ccca2  /tmp/wespeaker.zip" | sha256sum -c - && \
    uv pip install --no-deps /tmp/wesep.zip /tmp/wespeaker.zip
# The WeSep wheel omits utils. Load only ECAPA to avoid legacy s3prl audio backends.
RUN python -m zipfile -e /tmp/wesep.zip /tmp/src && cp -r /tmp/src/*/wesep/utils /srv/.venv/lib/python3.12/site-packages/wesep/ && rm -r /tmp/src /tmp/wesep.zip /tmp/wespeaker.zip && cd /srv/.venv/lib/python3.12/site-packages/wespeaker && \
    printf '%s\n' '"""ECAPA inference only."""' > __init__.py && \
    printf '%s\n' 'from . import ecapa_tdnn' 'def get_speaker_model(name):' '    return getattr(ecapa_tdnn, name)' > models/speaker_model.py && \
    python -c "import wesep"
RUN curl -fsSL --connect-timeout 10 --max-time 45 --retry 4 https://codeload.github.com/suyash-singh101/fast-dpdfnet/zip/87b4d587038bf1c64cc5473da5c1af39cd970329 -o /tmp/fast.zip && \
    curl -fsSL --connect-timeout 10 --max-time 45 --retry 4 https://codeload.github.com/ysharma3501/LavaSR/zip/33ac040892519c1bb4aed7eb32e79af51cc29e2a -o /tmp/lava.zip && \
    curl -fsSL --connect-timeout 10 --max-time 45 --retry 4 https://codeload.github.com/langtech-bsc/vocos/zip/451e522f7a11c3652c9522f63ea6780736d93de0 -o /tmp/vocos.zip && \
    echo "b08ccce73afb6b0976cb9a8dc1dc762f25e1cc4a9cac6024f7568ec3c8012970  /tmp/fast.zip" | sha256sum -c - && \
    echo "57452d467adc640d87408eebf640a805b440f969891c9ac836c85b219dffa757  /tmp/lava.zip" | sha256sum -c - && \
    echo "054e0a23ec261e795d82017cb2f2e513483cf6322937e5d48caa2a84645b8ff1  /tmp/vocos.zip" | sha256sum -c - && \
    uv pip install --no-deps /tmp/fast.zip /tmp/lava.zip /tmp/vocos.zip encodec==0.1.1 asteroid==0.7.0 asteroid-filterbanks==0.4.0 torch-optimizer==0.3.0 pytorch-ranger==0.1.1 && \
    uv pip install --excludes /tmp/provided onnxruntime==1.32.0 sherpa-onnx==2.0.4 "numpy<2" && \
    python -c "import sherpa_onnx; from fast_dpdfnet import optimize_t1_onnx; from LavaSR.enhancer.enhancer import LavaBWE; from asteroid.models import ConvTasNet"
# Asteroid 0.7 creates a CPU scalar on every forward, which breaks CUDA capture.
RUN sed -i 's/skip_connection = torch.tensor(\[0.0\], device=output.device)/skip_connection = output.new_zeros(1)/' /srv/.venv/lib/python3.12/site-packages/asteroid/masknn/convolutional.py
COPY store.py worker.py check_models.py translation.py enhance.py audio_models.py identify.py check_audio.py ./
RUN python check_audio.py
CMD ["python","-u","worker.py"]
