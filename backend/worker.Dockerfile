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
COPY store.py worker.py check_models.py translation.py ./
CMD ["python","-u","worker.py"]
