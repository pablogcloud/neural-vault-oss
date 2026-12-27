#!/usr/bin/env python3
"""Ingest plain markdown files from a local repo into the vault.

Two-tier shape: body = short summary, metadata.full_body = full markdown.
Category override applies — caller picks the viewer bucket (default: infrastructure).

Usage:
    python3 scripts/ingest_repo_docs.py \\
        --repo ~/example-project \\
        --files README.md \\
        --category infrastructure \\
        --primary-tag practice:operating-principles \\
        --tags origin:repo-doc tool:example-project \\
        --title-prefix "example-project" \\
        --run-id example-docs

The script uses the local Vault CLI connection. Review the files before upload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import ssl
import sys
from pathlib import Path
from urllib import request as urlreq, error as urlerr

if __package__:
    from .sync_agent_config_to_vault import _resolve_api
else:
    from sync_agent_config_to_vault import _resolve_api

BODY_MAX_CHARS = 350


def short_body(full: str, max_chars: int = BODY_MAX_CHARS) -> str:
    paras: list[str] = []
    for chunk in full.split("\n\n"):
        chunk = chunk.strip()
        if not chunk or chunk.startswith("```"):
            continue
        if chunk.startswith("#"):
            if not paras:
                paras.append(re.sub(r"^#+\s*", "", chunk.splitlines()[0]))
            continue
        paras.append(chunk)
        if sum(len(p) for p in paras) > max_chars:
            break
    body = re.sub(r"\s+", " ", " ".join(paras)).strip()
    if len(body) > max_chars:
        body = body[:max_chars - 1].rstrip() + "…"
    return body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path,
                    help="repo root, files paths are relative to this")
    ap.add_argument("--files", nargs="+", required=True,
                    help="markdown filenames to ingest")
    ap.add_argument("--category", default="infrastructure",
                    help="viewer bucket (default: infrastructure)")
    ap.add_argument("--primary-tag", default="practice:operating-principles",
                    help="axis:value tag (must contain ':')")
    ap.add_argument("--tags", nargs="*", default=[],
                    help="extra secondary tags")
    ap.add_argument("--title-prefix", default="",
                    help="prepended to derived title")
    ap.add_argument("--run-id", default="repo_docs_ingest",
                    help="run identifier for traceability")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    base, token = _resolve_api(argparse.Namespace(api_url=None))
    if not token:
        sys.exit("Set up the Vault CLI with vault init first.")
    ingest_url = base + "/ingest/classified"
    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        sys.exit(f"not a directory: {repo}")

    stats = {"ok": 0, "skipped": 0, "errors": 0}
    for filename in args.files:
        path = repo / filename
        if not path.exists():
            print(f"  MISSING {filename}")
            stats["errors"] += 1
            continue
        full = path.read_text(encoding="utf-8")
        derived_title = filename.removesuffix(".md").replace("_", " ").replace("-", " ").title()
        title = f"{args.title_prefix}: {derived_title}".strip(": ") if args.title_prefix else derived_title
        body = short_body(full)
        content_hash = hashlib.sha256(full.encode()).hexdigest()

        payload = {
            "content_hash": content_hash,
            "title": title,
            "body": body,
            "primary_tag": args.primary_tag,
            "secondary_tags": list(args.tags) + ["origin:repo-doc"],
            "strength": 6.0,
            "confidence": 1.0,
            "rationale": f"Repo doc {filename} ingested via {args.run_id}",
            "source_path": str(path),
            "source_type": "repo_doc",
            "run_id": args.run_id,
            "category": args.category,
            "metadata": {
                "source_path": str(path),
                "source_type": "repo_doc",
                "repo": repo.name,
                "filename": filename,
                "full_body": full,
            },
        }

        if args.dry_run:
            print(f"  [{filename}] DRY  title={title!r}")
            print(f"           body[{len(body)}c]={body[:100]}…")
            stats["ok"] += 1
            continue

        try:
            req = urlreq.Request(
                ingest_url,
                data=json.dumps(payload).encode(),
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urlreq.urlopen(req, timeout=60, context=ssl.create_default_context()) as r:
                resp = json.loads(r.read())
        except (urlerr.HTTPError, urlerr.URLError, TimeoutError) as e:
            print(f"  [{filename}] FAIL {e}")
            stats["errors"] += 1
            continue

        if resp.get("skipped_reason") == "exists":
            status = "skip"
            stats["skipped"] += 1
        elif resp.get("written"):
            status = "ok"
            stats["ok"] += 1
        else:
            status = "fail"
            stats["errors"] += 1
        print(f"  [{filename}] {status} id={resp.get('note_id')}")

    print(f"\nDONE: {stats}")


if __name__ == "__main__":
    main()
