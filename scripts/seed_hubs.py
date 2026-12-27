"""Create hub notes from the public taxonomy. Preview changes by default."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.database import transaction
from brain.note_writes import insert_tagged_note, supersede_jobs, update_tagged_note
from brain.utils.ingest_hygiene import _delete_vec_rows
from brain.valid_until_backfill import column_value_for_tags
from scripts._vault_maintenance import configure_db, parser


ROOT = Path(__file__).resolve().parents[1]


def _load_taxonomy():
    return yaml.safe_load((ROOT / "docs" / "taxonomy.yaml").read_text(encoding="utf-8"))


def seed(live=False, force=False):
    hubs = _load_taxonomy()["hubs"]
    now = datetime.now(timezone.utc).isoformat()
    for hub_id, spec in hubs.items():
        title = spec.get("title") or hub_id
        body = spec["description"].strip()
        if not body:
            raise ValueError("A hub must have a description")
        kind = spec.get("kind", "entity")
        tags = [f"kind:{kind}"]
        if spec.get("primary_tag"):
            tags.append(spec["primary_tag"])
        tags.extend(spec.get("tags", []))
        column_value_for_tags(tags)
        if not live:
            print(f"Preview: {hub_id} ({kind})")
            continue
        fields = dict(title=title, body=body, category=kind, strength=spec.get("initial_strength", 8.0))
        with transaction(immediate=True) as conn:
            exists = conn.execute("SELECT 1 FROM notes WHERE id=?", (hub_id,)).fetchone()
            if exists:
                if not force:
                    continue
                update_tagged_note(conn, hub_id, tags, now, is_cluster=0, **fields)
                supersede_jobs(conn, hub_id, "manual hub seed", now)
                conn.execute("DELETE FROM chunks WHERE note_id=?", (hub_id,))
                # The regular embedding worker will index the replacement body.
                _delete_vec_rows(conn, {hub_id})
            else:
                insert_tagged_note(conn, note_id=hub_id, tags=tags, now=now,
                                   provenance="taxonomy", **fields)
            conn.execute(
                "INSERT INTO chunks (note_id, title, body, tags) VALUES (?, ?, ?, ?)",
                (hub_id, title, body, json.dumps(tags)),
            )
    return 0


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--force", action="store_true", help="Replace existing hub content")
    args = p.parse_args()
    if args.apply:
        configure_db(args.db)
    raise SystemExit(seed(live=args.apply, force=args.force))
