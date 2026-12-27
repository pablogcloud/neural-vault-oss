"""Workers must not occupy the uvicorn loop before /health can bind."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKERS = REPO / "brain" / "workers"
LOOPS = (
    "embed_worker.py",
    "lint_worker.py",
    "link_worker.py",
    "pattern_worker.py",
    "personality_worker.py",
    "toolbox_scanner.py",
    "tier_worker.py",
    "ingest_worker.py",
)


def test_boot_helper_sleeps_then_yields():
    src = (WORKERS / "_boot.py").read_text()
    assert "startup_grace_sec" in src
    assert 'os.getenv("WORKER_STARTUP_GRACE_SEC"' in src
    assert "await asyncio.sleep(sec)" in src


def test_every_worker_loop_waits_for_health_bind():
    for name in LOOPS:
        src = (WORKERS / name).read_text()
        wait = src.index("await wait_for_health_bind()")
        if name == "toolbox_scanner.py":
            heavy = src.index("await full_scan()")
        elif name == "embed_worker.py":
            heavy = src.index("while True:")
        elif name == "lint_worker.py":
            heavy = src.index("for scope in")
        else:
            heavy = src.index("while True:")
        assert wait < heavy, f"{name}: wait_for_health_bind must precede first heavy work"


def test_embed_offloads_onnx_and_yields():
    src = (WORKERS / "embed_worker.py").read_text()
    assert "await asyncio.to_thread(embed," in src
    assert "await asyncio.sleep(0)" in src


def test_link_token_loop_yields():
    src = (WORKERS / "link_worker.py").read_text()
    extract = src.index("Extracting NLP tokens")
    assert "await asyncio.sleep(0)" in src[extract : extract + 500]


def test_embed_model_init_is_locked_and_tokenizer_first():
    src = (REPO / "brain" / "utils" / "embeddings.py").read_text()
    assert "_model_lock = threading.Lock()" in src
    assert "with _model_lock:" in src
    assert src.index("_tokenizer = tokenizer") < src.index("_session = session")


def test_lifespan_still_yields_before_workers():
    src = (REPO / "brain" / "main.py").read_text()
    start = src.index("async def lifespan")
    body = src[start : src.index("app = FastAPI")]
    assert 'os.getenv("BRAIN_INPROCESS_WORKERS")' in body
    entry = (REPO / "brain" / "entrypoint.sh").read_text()
    assert "python -m brain.workers.scheduler" in entry
