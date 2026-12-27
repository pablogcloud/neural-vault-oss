# brain/utils/embeddings.py
"""ONNX-based sentence embeddings using all-MiniLM-L6-v2."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np

_session = None
_tokenizer = None
_model_lock = threading.Lock()

MODEL_DIR = Path(__file__).parent.parent.parent / "vendor" / "onnx-model"

# Tokenizer caps at 256 tokens ≈ roughly 1,000–1,200 chars, so 500 wasted more
# than half the model's capacity while going far beyond ~1,200 buys nothing
# for a single vector. Overridable via EMBED_TEXT_MAX_CHARS env (same knobs
# embed_worker / backfill_embeddings historically exposed).
_DEFAULT_EMBED_TEXT_MAX_CHARS = 1100
EMBED_TEXT_MAX_CHARS = int(
    os.environ.get("EMBED_TEXT_MAX_CHARS", str(_DEFAULT_EMBED_TEXT_MAX_CHARS))
)


def build_embed_text(
    title: Optional[str],
    body: Optional[str],
    *,
    max_chars: Optional[int] = None,
) -> str:
    """Canonical embed input: ``f\"{title} {body}\"`` truncated to *max_chars*.

    Budgets the title so a long title cannot squeeze out all body text (title
    is capped at half the window; residual capacity goes to body). All write
    paths must use this helper so the same note lands in the same place in
    vector space regardless of which path embeds it.
    """
    t = title or ""
    b = body or ""
    limit = (
        max_chars
        if max_chars is not None
        else int(os.environ.get("EMBED_TEXT_MAX_CHARS", str(_DEFAULT_EMBED_TEXT_MAX_CHARS)))
    )
    if limit <= 0:
        return ""
    if not t:
        return b[:limit]
    if not b:
        return t[:limit]
    # Both present: cap title at half the budget so body retains residual capacity.
    title_cap = min(len(t), limit // 2)
    t = t[:title_cap]
    remaining = limit - len(t) - 1  # space separator
    if remaining <= 0:
        return t[:limit]
    b = b[:remaining]
    return f"{t} {b}"


def _ensure_model():
    """Download model if not cached.

    Tokenizer is published before session so a concurrent embed() on
    another thread cannot observe a live session with tokenizer still None
    (worker to_thread + request-path embed).
    """
    global _session, _tokenizer
    if _session is not None and _tokenizer is not None:
        return
    with _model_lock:
        if _session is not None and _tokenizer is not None:
            return

        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_path = MODEL_DIR / "model.onnx"
        tokenizer_path = MODEL_DIR / "tokenizer.json"

        if not model_path.exists():
            # Download from HuggingFace
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            import urllib.request
            base = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx"
            urllib.request.urlretrieve("%s/model.onnx" % base, str(model_path))
            urllib.request.urlretrieve(
                "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json",
                str(tokenizer_path)
            )

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.enable_truncation(max_length=256)
        tokenizer.enable_padding(length=256)
        session = ort.InferenceSession(str(model_path))
        _tokenizer = tokenizer
        _session = session


def embed(text: str) -> List[float]:
    """Generate 384-dim embedding for text."""
    _ensure_model()
    encoded = _tokenizer.encode(text)
    input_ids = np.array([encoded.ids], dtype=np.int64)
    attention_mask = np.array([encoded.attention_mask], dtype=np.int64)
    token_type_ids = np.zeros_like(input_ids)

    outputs = _session.run(None, {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
    })

    # Mean pooling
    embeddings = outputs[0]
    mask_expanded = attention_mask[:, :, np.newaxis].astype(np.float32)
    pooled = (embeddings * mask_expanded).sum(axis=1) / mask_expanded.sum(axis=1)

    # Normalize
    norm = np.linalg.norm(pooled, axis=1, keepdims=True)
    normalized = (pooled / norm).flatten().tolist()
    return normalized


def embed_batch(texts: List[str]) -> List[List[float]]:
    """Embed multiple texts."""
    return [embed(t) for t in texts]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_np = np.array(a)
    b_np = np.array(b)
    dot = np.dot(a_np, b_np)
    norm = np.linalg.norm(a_np) * np.linalg.norm(b_np)
    return float(dot / norm) if norm > 0 else 0.0
