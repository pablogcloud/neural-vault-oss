"""Shared infrastructure for Neural Vault reproducible benchmarks.

Provides:
- Exact o200k_base token counting via tiktoken (with transparent reporting).
- Isolated temporary Vault DB lifecycle (schema init + clean teardown).
- Real all-MiniLM-L6-v2 ONNX embeddings (or deterministic hash embeddings for
  offline CI smoke tests via ``embed_mode="hash"``).
- Exact L2 vector KNN adapter when sqlite-vec native extension is unavailable
  on Windows, preserving identical (note_id, l2_distance) math as sqlite-vec.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import sqlite3
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from brain import database, migrate
from brain.api import search as search_api
from brain.utils import embeddings as emb_mod

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(__file__).resolve().parent / ".cache"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

_TIKTOKEN_ENC = None
_TOKENIZER_NAME: Optional[str] = None


def count_tokens(text: str, *, encoding_name: str = "o200k_base") -> Tuple[int, str]:
    """Count tokens using tiktoken o200k_base when available, else whitespace estimate."""
    global _TIKTOKEN_ENC, _TOKENIZER_NAME
    if _TIKTOKEN_ENC is None:
        try:
            import tiktoken  # type: ignore

            _TIKTOKEN_ENC = tiktoken.get_encoding(encoding_name)
            _TOKENIZER_NAME = f"tiktoken:{encoding_name}"
        except Exception:
            _TIKTOKEN_ENC = False
            _TOKENIZER_NAME = "approx:chars_div_4"
    if _TIKTOKEN_ENC:
        return len(_TIKTOKEN_ENC.encode(text or "")), str(_TOKENIZER_NAME)
    return max(1, (len(text or "") + 3) // 4) if text else 0, str(_TOKENIZER_NAME)


def truncate_to_tokens(
    text: str, max_tokens: int, *, encoding_name: str = "o200k_base"
) -> str:
    """Truncate text to at most *max_tokens* under the active tokenizer."""
    if max_tokens <= 0 or not text:
        return ""
    cnt, _ = count_tokens(text, encoding_name=encoding_name)
    if cnt <= max_tokens:
        return text
    if _TIKTOKEN_ENC:
        toks = _TIKTOKEN_ENC.encode(text)[:max_tokens]
        return _TIKTOKEN_ENC.decode(toks)
    return text[: max_tokens * 4]


def deterministic_hash_embed(text: str, dim: int = 384) -> List[float]:
    """Fast, offline, deterministic bag-of-trigrams + words unit vector (384-d).

    Used only when ``embed_mode="hash"`` (e.g. CI smoke tests without ONNX model).
    Production benchmarks use ``embed_mode="onnx"`` (all-MiniLM-L6-v2).
    """
    vec = np.zeros(dim, dtype=np.float32)
    raw = (text or "").lower()
    tokens = [t for t in raw.replace("/", " ").replace("_", " ").replace("-", " ").split() if len(t) >= 2]
    for tok in tokens:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * 2.0
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                tri = tok[i : i + 3]
                th = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=8).hexdigest(), 16)
                vec[th % dim] += (0.5 if ((th >> 16) & 1) == 0 else -0.5)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


def make_embedder(embed_mode: str = "onnx") -> Tuple[Callable[[str], List[float]], str]:
    """Return (embed_fn, backend_label)."""
    mode = (embed_mode or "onnx").strip().lower()
    if mode == "hash":
        return deterministic_hash_embed, "deterministic-hash-384"
    # Warm up real ONNX all-MiniLM-L6-v2 model
    try:
        test_v = emb_mod.embed("warmup neural vault")
        if len(test_v) == 384:
            return emb_mod.embed, "onnx:all-MiniLM-L6-v2"
    except Exception as exc:
        if mode == "onnx-strict":
            raise RuntimeError(f"ONNX embedder failed: {exc}") from exc
    return deterministic_hash_embed, "deterministic-hash-384 (onnx-fallback)"


class NumpyExactVectorIndex:
    """In-memory exact L2 index mirroring sqlite-vec's vec_chunks_v2 math."""

    def __init__(self) -> None:
        self._ids: List[str] = []
        self._vecs: List[np.ndarray] = []
        self._matrix: Optional[np.ndarray] = None
        self._dirty: bool = False

    def add(self, note_id: str, embedding: Sequence[float]) -> None:
        arr = np.asarray(embedding, dtype=np.float32)
        n = float(np.linalg.norm(arr))
        if n > 0:
            arr = arr / n
        self._ids.append(note_id)
        self._vecs.append(arr)
        self._dirty = True

    def add_batch(self, note_ids: Sequence[str], matrix: np.ndarray) -> None:
        if len(note_ids) == 0:
            return
        mat = np.asarray(matrix, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        mat = mat / norms
        self._ids.extend(note_ids)
        self._vecs.extend(mat)
        self._dirty = True

    def _ensure_matrix(self) -> Optional[np.ndarray]:
        if not self._ids:
            return None
        if self._dirty or self._matrix is None:
            self._matrix = np.vstack(self._vecs).astype(np.float32, copy=False)
            self._dirty = False
        return self._matrix

    def knn(
        self,
        _conn: Any,
        query_embedding: Any,
        k: int,
        *,
        preferred_fallbacks: Optional[Sequence[int]] = None,
    ) -> List[Tuple[str, float]]:
        del preferred_fallbacks
        if k <= 0:
            return []
        mat = self._ensure_matrix()
        if mat is None or mat.shape[0] == 0:
            return []
        if isinstance(query_embedding, str):
            q = np.asarray(json.loads(query_embedding), dtype=np.float32)
        else:
            q = np.asarray(list(query_embedding), dtype=np.float32)
        qn = float(np.linalg.norm(q))
        if qn > 0:
            q = q / qn
        # Exact L2 distance on unit vectors: sqrt(max(0, 2 - 2 * dot))
        dots = mat @ q
        dists = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.clip(dots, -1.0, 1.0)))
        kk = min(int(k), len(self._ids))
        if kk < len(self._ids):
            idx = np.argpartition(dists, kk - 1)[:kk]
            idx = idx[np.argsort(dists[idx])]
        else:
            idx = np.argsort(dists)
        return [(self._ids[int(i)], float(dists[int(i)])) for i in idx]


def _close_thread_local_db() -> None:
    conn = getattr(database._local, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        database._local.conn = None


@contextmanager
def isolated_vault(
    *,
    embed_mode: str = "onnx",
    approval_mode: str = "auto",
    use_vector_index: bool = True,
):
    """Create a fresh temporary Vault DB and wire brain.database + search cleanly.

    Yields a dict:
      ``{"db_path", "embed", "embed_backend", "vector_backend", "vec_index", "has_sqlite_vec"}``
    """
    embed_fn, embed_backend = make_embedder(embed_mode)
    orig_db_path = database.DB_PATH
    orig_mig_path = migrate.DB_PATH
    orig_search_embed = search_api.embed
    orig_emb_embed = emb_mod.embed
    orig_vec_knn = search_api._vec_knn
    orig_env = {
        k: os.environ.get(k)
        for k in ("COMPANY_VAULT", "VAULT_APPROVAL_MODE", "VAULT_API_TOKEN")
    }

    with tempfile.TemporaryDirectory(prefix="nv_bench_", ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "brain.db"
        _close_thread_local_db()
        database.DB_PATH = db_path
        migrate.DB_PATH = db_path
        os.environ.pop("COMPANY_VAULT", None)
        os.environ.pop("VAULT_API_TOKEN", None)
        os.environ["VAULT_APPROVAL_MODE"] = approval_mode

        migrate.init_schema()

        # Detect whether native sqlite-vec vec_chunks_v2 is live.
        has_sqlite_vec = False
        conn = sqlite3.connect(str(db_path))
        try:
            conn.enable_load_extension(True)
            import sqlite_vec  # type: ignore

            sqlite_vec.load(conn)
            has_sqlite_vec = True
        except Exception:
            has_sqlite_vec = False
            conn.execute(
                "CREATE TABLE IF NOT EXISTS vec_chunks_v2 (note_id TEXT PRIMARY KEY, embedding TEXT)"
            )
            conn.commit()
        finally:
            conn.close()

        vec_index = NumpyExactVectorIndex()
        search_api.embed = embed_fn
        emb_mod.embed = embed_fn

        if use_vector_index and not has_sqlite_vec:
            search_api._vec_knn = vec_index.knn
            vector_backend = "numpy-exact-l2"
        elif use_vector_index and has_sqlite_vec:
            vector_backend = "sqlite-vec"
        else:
            search_api._vec_knn = lambda *_a, **_kw: []
            vector_backend = "disabled"

        try:
            yield {
                "db_path": db_path,
                "embed": embed_fn,
                "embed_backend": embed_backend,
                "vector_backend": vector_backend,
                "vec_index": vec_index,
                "has_sqlite_vec": has_sqlite_vec,
            }
        finally:
            _close_thread_local_db()
            gc.collect()
            database.DB_PATH = orig_db_path
            migrate.DB_PATH = orig_mig_path
            search_api.embed = orig_search_embed
            emb_mod.embed = orig_emb_embed
            search_api._vec_knn = orig_vec_knn
            for k, v in orig_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def open_write_conn(db_path: Path, *, has_sqlite_vec: bool = False) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    if has_sqlite_vec:
        conn.enable_load_extension(True)
        import sqlite_vec  # type: ignore

        sqlite_vec.load(conn)
    return conn


def insert_note(
    conn: sqlite3.Connection,
    *,
    note_id: str,
    title: str,
    body: str,
    category: str = "reference",
    tags: Optional[List[str]] = None,
    provenance: str = "benchmark",
    review_status: str = "approved",
    valid_until: Optional[str] = None,
    strength: float = 5.0,
    created_at: Optional[str] = None,
    embedding: Optional[Sequence[float]] = None,
    vec_index: Optional[NumpyExactVectorIndex] = None,
    has_sqlite_vec: bool = False,
) -> None:
    """Insert a note into notes, FTS5 chunks, and vector index."""
    now = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    tag_list = list(tags or [])
    if not any(t.startswith("kind:") for t in tag_list):
        tag_list.append(f"kind:{category}")
    conn.execute(
        """INSERT OR REPLACE INTO notes
             (id, title, category, body, tags, strength, created_at, updated_at,
              provenance, valid_until, review_status)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            note_id,
            title,
            category,
            body,
            json.dumps(tag_list),
            float(strength),
            now,
            now,
            provenance,
            valid_until,
            review_status,
        ),
    )
    conn.execute("DELETE FROM chunks WHERE note_id = ?", (note_id,))
    conn.execute(
        "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
        (note_id, title, body, " ".join(tag_list)),
    )
    if embedding is not None:
        if has_sqlite_vec:
            conn.execute("DELETE FROM vec_chunks_v2 WHERE note_id = ?", (note_id,))
            conn.execute(
                "INSERT INTO vec_chunks_v2 (note_id, embedding) VALUES (?, ?)",
                (note_id, json.dumps(list(embedding))),
            )
        if vec_index is not None:
            vec_index.add(note_id, embedding)


def insert_link(
    conn: sqlite3.Connection,
    source_id: str,
    target_id: str,
    relation: str,
    *,
    strength: float = 0.85,
    provenance: str = "manual",
) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.execute(
        """INSERT OR IGNORE INTO links
             (source_id, target_id, relation, base_strength, reinforcement,
              effective_strength, decay_factor, traversal_count, created_at,
              provenance, evidence_json)
           VALUES (?, ?, ?, ?, 0.0, ?, 1.0, 0, ?, ?, '{}')""",
        (source_id, target_id, relation, strength, strength, now, provenance),
    )


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute percentile in [0, 100] with linear interpolation."""
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def latency_summary(samples_ms: Sequence[float]) -> Dict[str, float]:
    if not samples_ms:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    return {
        "count": len(samples_ms),
        "mean_ms": round(sum(samples_ms) / len(samples_ms), 2),
        "p50_ms": round(percentile(samples_ms, 50), 2),
        "p95_ms": round(percentile(samples_ms, 95), 2),
        "p99_ms": round(percentile(samples_ms, 99), 2),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out
    except Exception:
        return "unknown"


def env_metadata(*, embed_backend: str = "", vector_backend: str = "") -> Dict[str, Any]:
    _, tok_name = count_tokens("probe")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_head_sha(),
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "tokenizer": tok_name,
        "embed_backend": embed_backend,
        "vector_backend": vector_backend,
    }
