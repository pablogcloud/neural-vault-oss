# brain/Dockerfile
# Build context must be the neural-vault root (not brain/ itself)
# so that `brain.main` and `brain.mcp_server` are importable as packages.
FROM python:3.12-slim

WORKDIR /app

# System deps for spaCy, sqlite-vec, and age (archive cold store).
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc curl age && \
    rm -rf /var/lib/apt/lists/*

COPY brain/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && \
    pip install --no-cache-dir https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl

# Copy the brain package plus classifier taxonomy and prompt assets
# (never vault data, public exports, etc.).
COPY brain/ /app/brain/
COPY docs/taxonomy.yaml /app/docs/taxonomy.yaml
COPY scripts/prompts/ /app/scripts/prompts/

# Download ONNX model on build
RUN python -c "from brain.utils.embeddings import _ensure_model; _ensure_model()"

EXPOSE 8100 3334

# API first, then MCP. Parallel start races sqlite and can hang :8100.
CMD ["sh", "/app/brain/entrypoint.sh"]
