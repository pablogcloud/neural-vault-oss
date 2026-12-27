# brain/config.py
from __future__ import annotations

import os
from pathlib import Path

# Paths
# Data root for the SQLite database (brain.db) and optional markdown notes.
# Set VAULT_DIR=/data/vault in Docker or any local directory on your machine.
VAULT_DIR = Path(os.getenv("VAULT_DIR", str(Path.home() / ".neural-vault")))
NOTES_DIR = VAULT_DIR / "notes"
STATE_DIR = VAULT_DIR / ".state"
DB_PATH = VAULT_DIR / "brain.db"

# Server
BRAIN_API_PORT = int(os.getenv("BRAIN_API_PORT", "8100"))
MCP_PORT = int(os.getenv("MCP_PORT", "3334"))
MCP_TRANSPORT = os.getenv("MCP_TRANSPORT", "sse")

# Embeddings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Synaptic model
DECAY_RATE_PER_DAY = 0.02
DECAY_FLOOR = 0.3
REINFORCEMENT_INCREMENT = 1.0

# Lint schedule (seconds)
LINT_QUICK_INTERVAL = 6 * 3600      # 6 hours
LINT_FULL_INTERVAL = 24 * 3600      # daily
LINT_DEEP_INTERVAL = 7 * 24 * 3600  # weekly

# Workers
INGEST_POLL_INTERVAL = 10  # seconds
PATTERN_INTERVAL = 4 * 3600  # 4 hours
LINK_INTERVAL = 900  # 15 minutes
