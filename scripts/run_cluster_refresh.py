#!/usr/bin/env python3
"""Run one v3 cluster refresh and print the JSON summary.

    python scripts/run_cluster_refresh.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from brain.workers.cluster_worker import refresh_clusters


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh neural-vault v3 clusters")
    parser.add_argument("--dry-run", action="store_true", help="Compute clusters without writing")
    parser.add_argument(
        "--migrate-legacy",
        action="store_true",
        help="Also replace legacy v2 cluster_* rows tagged kind:cluster",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            refresh_clusters(
                dry_run=args.dry_run,
                migrate_legacy_clusters=args.migrate_legacy,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
