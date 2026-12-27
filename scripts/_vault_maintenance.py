"""Shared database targeting and structural-note exclusions for maintenance."""
from __future__ import annotations

import argparse
from pathlib import Path

from brain import database as DB

# is_cluster is canonical; `clusters` is the legacy category (link_worker).
CONTENT_NOTE_SQL = """notes.id NOT GLOB 'hub_*'
    AND notes.id NOT GLOB 'cluster_*'
    AND notes.retracted_at IS NULL
    AND notes.review_status = 'approved'
    AND COALESCE(notes.is_cluster, 0) = 0
    AND lower(trim(notes.category)) NOT IN ('hub', 'hubs', 'system', 'cluster', 'clusters')"""


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return parsed


def parser(description: str) -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=description)
    mode = result.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true', help='write changes (default: dry-run)')
    mode.add_argument('--dry-run', action='store_true', help='count candidates without writes or model calls')
    result.add_argument('--db', type=Path, default=DB.DB_PATH, help='existing Vault database (default: server path)')
    return result


def configure_db(path: Path) -> None:
    # Never silently create an empty database at a mistyped path.
    if not path.is_file():
        raise FileNotFoundError(f'Database does not exist: {path}')
    DB._invalidate_connection()
    DB.DB_PATH = path.resolve()
