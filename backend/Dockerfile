FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache
ENV PATH="/app/.venv/bin:$PATH"
COPY store.py access.py api.py ./
USER 65534:65534
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000","--no-server-header","--no-access-log"]
