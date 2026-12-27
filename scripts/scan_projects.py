"""Export reviewed project notes as offline SQLite statements.

Accept an explicit JSON array. Never enumerate home directories, contact
remote machines or run the resulting SQL. Review the output before use.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.valid_until_backfill import resolve_writer_expiry


def build_sql_script(notes, existing_ids):
    """Produce a restartable import and the number of rows included or skipped."""
    seen = set(existing_ids)
    lines = ["BEGIN IMMEDIATE;"]
    inserted = skipped = 0
    db = sqlite3.connect(":memory:")
    try:
        for note in notes:
            note_id = note["id"]
            if not isinstance(note_id, str) or not note_id.strip():
                raise ValueError("Missing project note ID")
            if note_id in seen:
                skipped += 1
                continue
            tags = note.get("tags", [])
            if isinstance(tags, str):
                tags = json.loads(tags)
            if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
                raise ValueError("Expected a tag list")
            expiry = resolve_writer_expiry(note.get("valid_until"), tags)
            values = (note_id, note["title"], note["category"], note["body"], json.dumps(tags),
                      note.get("strength", 4.0), note["created_at"], note["updated_at"], expiry)
            if any(isinstance(v, str) and "\0" in v for v in values):
                raise ValueError("NUL is not supported in a SQLite script")
            literals = db.execute("SELECT " + ", ".join("quote(?)" for _ in values), values).fetchone()
            lines.append(
                "INSERT INTO notes (id,title,category,body,tags,strength,created_at,updated_at,valid_until) "
                f"VALUES ({', '.join(literals)}) ON CONFLICT(id) DO NOTHING;"
            )
            lines.append(
                "INSERT INTO chunks (note_id,title,body,tags) SELECT id,title,body,tags FROM notes "
                f"WHERE id={literals[0]} AND changes()=1;"
            )
            seen.add(note_id)
            inserted += 1
    finally:
        db.close()
    lines.append("COMMIT;")
    return "\n".join(lines), inserted, skipped


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Reviewed JSON note array")
    args = p.parse_args()
    sql, _, _ = build_sql_script(json.loads(args.input.read_text(encoding="utf-8-sig")), set())
    print(sql)
