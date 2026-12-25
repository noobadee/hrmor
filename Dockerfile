FROM ghcr.io/astral-sh/uv:0.13.7 AS uv

FROM python:3.12-slim
COPY --from=uv /uv /bin/uv
WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    PORT=8080

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

# Download the BM25 model at build time, not on a cold start.
RUN python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25')"

RUN useradd --create-home --uid 1000 app \
    && chown app:app /app \
    && chown -R app:app /opt/fastembed

COPY src/ ./src/
COPY --chown=app:app data/ ./data/

USER app
EXPOSE 8080

# CORS and XSRF protection stay at Streamlit's defaults (enabled).
CMD ["python", "-m", "app.entrypoint"]
