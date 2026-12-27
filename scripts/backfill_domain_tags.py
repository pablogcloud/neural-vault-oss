"""Apply reviewed classifications from a JSON list. Dry run unless --apply is set."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.database import transaction
from brain.note_writes import supersede_jobs, update_tagged_note
from brain.utils.anchor import sync_category_hub
from brain.valid_until_backfill import column_value_for_tags
from scripts._vault_maintenance import configure_db, parser


def _validate(*, note_id, new_tags, new_category, new_strength, hub_id=None, run_id=None):
    if not isinstance(note_id, str) or not note_id.strip():
        raise ValueError("A note ID is required")
    if hub_id is not None and (not isinstance(hub_id, str) or not hub_id.strip() or hub_id == note_id):
        raise ValueError("Choose a different hub")
    if run_id is not None and not isinstance(run_id, str):
        raise ValueError("Run ID must be text")
    if not isinstance(new_tags, list) or not all(isinstance(t, str) and t.strip() for t in new_tags):
        raise ValueError("Expected an array of nonempty string tags")
    if not isinstance(new_category, str) or not new_category.strip():
        raise ValueError("A category is required")
    if type(new_strength) not in (int, float) or not math.isfinite(new_strength) or not 0 <= new_strength <= 10:
        raise ValueError("Strength must be between 0 and 10")
    column_value_for_tags(new_tags)


def _write(conn, now, *, note_id, new_tags, new_category, new_strength, hub_id=None, run_id=None):
    row = conn.execute("SELECT category FROM notes WHERE id = ?", (note_id,)).fetchone()
    if not row:
        raise KeyError("Unknown note ID")
    if hub_id and not conn.execute(
        "SELECT 1 FROM notes WHERE id = ?", (hub_id,)
    ).fetchone():
        raise ValueError("Choose a different, existing hub")
    update_tagged_note(conn, note_id, new_tags, now, category=new_category, strength=new_strength)
    conn.execute("UPDATE chunks SET tags = ? WHERE note_id = ?", (json.dumps(new_tags), note_id))
    supersede_jobs(conn, note_id, "manual classification", now)
    sync_category_hub(conn, note_id, row[0], new_category, now)
    if hub_id:
        conn.execute(
            """INSERT OR IGNORE INTO links
               (source_id, target_id, relation, base_strength, effective_strength, provenance,
                evidence_json, created_at, created_by_run_id)
               VALUES (?, ?, 'derives_from', 0.7, 0.7, 'manual', ?, ?, ?)""",
            (note_id, hub_id, json.dumps({"kind": "backfill_hub_link"}), now, run_id),
        )


def apply_updates(rows):
    """Commit all reviewed edits, indexes and job changes in one transaction."""
    rows = list(rows)
    for row in rows:
        _validate(**row)
    now = datetime.now(timezone.utc).isoformat()
    with transaction(immediate=True) as conn:
        for row in rows:
            _write(conn, now, **row)


def apply_update(**row):
    apply_updates([row])


def main():
    args_parser = parser(__doc__)
    args_parser.add_argument("input", type=Path, help="JSON array of reviewed note edits")
    args = args_parser.parse_args()
    rows = json.loads(args.input.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list):
        args_parser.error("Expected a list of note edits")
    if args.apply:
        configure_db(args.db)
        apply_updates(rows)
    else:
        for row in rows:
            _validate(**row)
    print(json.dumps({"dry_run": not args.apply, "notes": len(rows)}))


if __name__ == "__main__":
    main()
