#!/usr/bin/env python3
"""Extract and redact agent conversation transcripts from JSONL logs."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

USER_MAX_CHARS = 3000
ASSISTANT_MAX_CHARS = 800
TRUNCATION_SUFFIX = "... [truncated]"
SUPPORTED_FORMATS = ("auto", "claude", "codex", "jsonl")

_SYSTEM_REMINDER_RE = re.compile(
    r"<system-reminder>.*?</system-reminder>",
    re.IGNORECASE | re.DOTALL,
)

_REDACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"<private>.*?</private>", re.IGNORECASE | re.DOTALL),
        "[REDACTED:PRIVATE]",
    ),
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.IGNORECASE,
        ),
        "[REDACTED:PRIVATE_KEY]",
    ),
    (
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{6,}", re.IGNORECASE),
        "Bearer [REDACTED]",
    ),
    (
        re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{10,}\b"),
        "[REDACTED:API_KEY]",
    ),
    (
        re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
        "[REDACTED:GH_TOKEN]",
    ),
    (
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "[REDACTED:AWS_KEY]",
    ),
    (
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]+\b"),
        "[REDACTED:SLACK_TOKEN]",
    ),
    (
        re.compile(r"\bnv_[A-Za-z0-9_-]{16,}\b"),
        "[REDACTED:VAULT_TOKEN]",
    ),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        "[REDACTED:JWT]",
    ),
    (
        re.compile(
            r"""(\b[A-Z0-9_]*(?:TOKEN|API_KEY|SECRET|PASSWORD)\s*=\s*)(?:"[^"]*"|'[^']*'|[^\s"';,]+)""",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
)

_ISO_DATE_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:$|[T ])")
_COMPACT_TZ_RE = re.compile(r"([+-]\d{2})(\d{2})$")
_UNSAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


_JSON_SECRET_RE = re.compile(
    r'("[A-Za-z0-9._-]*(?:api[_-]?key|access[_-]?token|auth[_-]?token|'
    r'refresh[_-]?token|client[_-]?secret|session[_-]?token|private[_-]?key|'
    r'secret|password|passwd|pwd|cookie|authorization|token)"\s*:\s*")'
    r'((?:\\.|[^"\\]){6,})(")',
    re.IGNORECASE,
)


def _redact_json_secret(match: re.Match[str]) -> str:
    value = match.group(2)
    if "[REDACTED" in value:
        return match.group(0)
    return f"{match.group(1)}[REDACTED]{match.group(3)}"


def redact_secrets(text: str) -> str:
    """Replace sensitive tags, tokens, and secret assignments with placeholders."""
    redacted = text
    for pattern, replacement in _REDACTION_RULES:
        redacted = pattern.sub(replacement, redacted)
    return _JSON_SECRET_RE.sub(_redact_json_secret, redacted)


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass


def _write_private_text(path: Path, text: str) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        handle = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
    except Exception:
        os.close(fd)
        raise
    with handle:
        handle.write(text)
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _strip_system_reminders(text: str) -> str:
    return _SYSTEM_REMINDER_RE.sub("", text).strip()


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + TRUNCATION_SUFFIX


def _sanitize_stem(stem: str) -> str:
    cleaned = _UNSAFE_STEM_RE.sub("_", redact_secrets(stem))
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("._-")
    if not cleaned:
        return "transcript"
    return cleaned[:80]


def _extract_content_text(content: Any, block_types: tuple[str, ...]) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") in block_types:
            text = block.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
    return "\n".join(parts)


def _parse_iso_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not _ISO_DATE_PREFIX_RE.match(raw):
        return None
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    elif _COMPACT_TZ_RE.search(raw):
        raw = _COMPACT_TZ_RE.sub(r"\1:\2", raw)
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _record_timestamp(record: dict[str, Any]) -> datetime | None:
    candidates: list[Any] = [
        record.get("timestamp"),
        record.get("ts"),
        record.get("created_at"),
        record.get("time"),
    ]
    payload = record.get("payload")
    if isinstance(payload, dict):
        candidates.append(payload.get("timestamp"))
    for candidate in candidates:
        parsed = _parse_iso_timestamp(candidate)
        if parsed is not None:
            return parsed
    return None


def _detect_format(records: list[dict[str, Any]]) -> str:
    has_claude = False
    has_codex = False
    has_generic = False

    for record in records:
        rec_type = record.get("type")
        payload = record.get("payload")
        if rec_type in ("response_item", "event_msg") and isinstance(payload, dict):
            has_codex = True
            break
        if rec_type in ("user", "assistant") and isinstance(record.get("message"), dict):
            has_claude = True
        role = record.get("role")
        if isinstance(role, str) and role.lower() in ("user", "human", "assistant", "model", "ai"):
            if "content" in record or "text" in record:
                has_generic = True

    if has_codex:
        return "codex"
    if has_claude:
        return "claude"
    if has_generic:
        return "jsonl"
    return "unknown"


def _extract_claude_turn(record: dict[str, Any]) -> tuple[str, str] | None:
    if record.get("isMeta"):
        return None
    rec_type = record.get("type")
    if rec_type not in ("user", "assistant"):
        return None
    message = record.get("message")
    if not isinstance(message, dict):
        return None
    raw_text = _extract_content_text(message.get("content"), ("text",))
    if not raw_text:
        return None
    role = "USER" if rec_type == "user" else "ASSISTANT"
    return role, raw_text


def _extract_codex_turn(record: dict[str, Any]) -> tuple[str, str] | None:
    rec_type = record.get("type")
    payload = record.get("payload")

    if rec_type == "response_item" and isinstance(payload, dict):
        if payload.get("type") == "message" and payload.get("role") in ("user", "assistant"):
            raw_text = _extract_content_text(
                payload.get("content"),
                ("input_text", "output_text", "text"),
            )
            if raw_text:
                role = "USER" if payload["role"] == "user" else "ASSISTANT"
                return role, raw_text
        return None

    if rec_type == "event_msg" and isinstance(payload, dict):
        event_type = payload.get("type")
        if event_type in ("user_message", "agent_message"):
            message = payload.get("message")
            if isinstance(message, str) and message:
                role = "USER" if event_type == "user_message" else "ASSISTANT"
                return role, message
        return None

    role_val = record.get("role")
    if role_val in ("user", "assistant"):
        if "content" in record:
            raw_text = _extract_content_text(
                record.get("content"),
                ("input_text", "output_text", "text"),
            )
        else:
            text_val = record.get("text")
            raw_text = text_val if isinstance(text_val, str) else ""
        if raw_text:
            role = "USER" if role_val == "user" else "ASSISTANT"
            return role, raw_text
    return None


def _extract_generic_turn(record: dict[str, Any]) -> tuple[str, str] | None:
    role_val = record.get("role")
    if not isinstance(role_val, str):
        return None
    role_lower = role_val.lower()
    if role_lower in ("user", "human"):
        role = "USER"
    elif role_lower in ("assistant", "model", "ai"):
        role = "ASSISTANT"
    else:
        return None

    if "content" in record:
        raw_text = _extract_content_text(
            record.get("content"),
            ("text", "input_text", "output_text"),
        )
    else:
        text_val = record.get("text")
        raw_text = text_val if isinstance(text_val, str) else ""
    if not raw_text:
        return None
    return role, raw_text


def _extract_turn(record: dict[str, Any], fmt: str) -> tuple[str, str] | None:
    if fmt == "claude":
        return _extract_claude_turn(record)
    if fmt == "codex":
        return _extract_codex_turn(record)
    if fmt == "jsonl":
        return _extract_generic_turn(record)
    return None


def _clean_turn_text(role: str, raw_text: str) -> str:
    stripped = _strip_system_reminders(raw_text)
    if not stripped:
        return ""
    redacted = redact_secrets(stripped)
    limit = USER_MAX_CHARS if role == "USER" else ASSISTANT_MAX_CHARS
    return _truncate(redacted, limit)


def parse_transcript_file(path: Path, fmt: str = "auto") -> dict[str, Any]:
    """Parse one JSONL transcript file into metadata and redacted turns."""
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: {fmt!r}")

    file_path = Path(path)
    stat = file_path.stat()
    records: list[dict[str, Any]] = []
    earliest_dt: datetime | None = None

    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue
            records.append(parsed)
            rec_dt = _record_timestamp(parsed)
            if rec_dt is not None and (earliest_dt is None or rec_dt < earliest_dt):
                earliest_dt = rec_dt

    if earliest_dt is None:
        session_dt = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    else:
        session_dt = earliest_dt

    detected_fmt = _detect_format(records) if fmt == "auto" else fmt
    turns: list[dict[str, str]] = []
    for record in records:
        extracted = _extract_turn(record, detected_fmt)
        if extracted is None:
            continue
        role, raw_text = extracted
        cleaned = _clean_turn_text(role, raw_text)
        if not cleaned:
            continue
        turns.append({"role": role, "text": cleaned})

    return {
        "path": str(file_path),
        "name": file_path.name,
        "format": detected_fmt,
        "date": session_dt.strftime("%Y-%m-%d"),
        "timestamp": session_dt.timestamp(),
        "size": stat.st_size,
        "turns": turns,
    }


def _parse_date_arg(value: str | None, label: str) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid {label} date {value!r}; expected YYYY-MM-DD") from exc


def _render_transcript(name: str, parsed: dict[str, Any]) -> str:
    header = redact_secrets(
        "\n".join(
            [
                f"# Transcript: {name}",
                f"# Date: {parsed['date']}",
                f"# Format: {parsed['format']}",
                f"# Turns: {len(parsed['turns'])}",
            ]
        )
    )
    blocks = [header]
    for turn in parsed["turns"]:
        blocks.append(f"[{turn['role']}]\n{turn['text']}")
    return "\n\n".join(blocks) + "\n"


def extract_transcripts(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    fmt: str = "auto",
    batches: int = 4,
    date_from: str | None = None,
    date_to: str | None = None,
    min_size: int = 0,
) -> dict[str, Any]:
    """Scan JSONL transcripts, redact secrets, write extracted files and batches."""
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: {fmt!r}")
    if batches < 1:
        raise ValueError("batches must be at least 1")
    if min_size < 0:
        raise ValueError("min_size must be non-negative")

    start_date = _parse_date_arg(date_from, "--from")
    end_date = _parse_date_arg(date_to, "--to")
    if start_date and end_date and start_date > end_date:
        raise ValueError("--from date must not be after --to date")

    in_path = Path(input_dir)
    if not in_path.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {in_path}")

    out_path = Path(output_dir)
    batches_dir = out_path / "batches"
    _ensure_private_dir(out_path)
    _ensure_private_dir(batches_dir)

    candidates = sorted(
        (p for p in in_path.rglob("*.jsonl") if p.is_file()),
        key=lambda p: (p.name, str(p)),
    )
    files_scanned = len(candidates)

    matched: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate.stat().st_size < min_size:
            continue
        parsed = parse_transcript_file(candidate, fmt=fmt)
        if not parsed["turns"]:
            continue
        session_date = date.fromisoformat(parsed["date"])
        if start_date and session_date < start_date:
            continue
        if end_date and session_date > end_date:
            continue
        matched.append(parsed)

    matched.sort(key=lambda item: (-item["timestamp"], item["name"], item["path"]))

    extracted_files: list[str] = []
    rendered_items: list[tuple[str, str]] = []
    for idx, item in enumerate(matched):
        stem = _sanitize_stem(Path(item["name"]).stem)
        out_name = f"{idx:03d}_{stem}.txt"
        out_file = out_path / out_name
        content = _render_transcript(out_name, item)
        _write_private_text(out_file, content)
        extracted_files.append(str(out_file))
        rendered_items.append((out_name, content))

    for stale_batch in sorted(batches_dir.glob("batch_*.txt")):
        if stale_batch.is_file():
            stale_batch.unlink()

    batch_files: list[str] = []
    if rendered_items:
        num_batches = min(max(1, batches), len(rendered_items))
        groups: list[list[tuple[str, str]]] = [[] for _ in range(num_batches)]
        for idx, pair in enumerate(rendered_items):
            groups[idx % num_batches].append(pair)
        for batch_idx, group in enumerate(groups):
            batch_path = batches_dir / f"batch_{batch_idx}.txt"
            batch_text = "\n\n".join(
                f"=== TRANSCRIPT: {name} ===\n{content.rstrip()}"
                for name, content in group
            ) + "\n"
            _write_private_text(batch_path, batch_text)
            batch_files.append(str(batch_path))

    return {
        "output_dir": str(out_path),
        "files_scanned": files_scanned,
        "files_extracted": len(extracted_files),
        "files_skipped": files_scanned - len(extracted_files),
        "extracted_files": extracted_files,
        "batches": batch_files,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract and redact JSONL conversation transcripts.",
    )
    parser.add_argument("input_dir", help="Directory to scan recursively for *.jsonl files")
    parser.add_argument("output_dir", help="Directory to write extracted transcripts and batches")
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=SUPPORTED_FORMATS,
        default="auto",
        help="Input transcript format (default: auto)",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=4,
        help="Target number of batch files (default: 4)",
    )
    parser.add_argument(
        "--from",
        dest="date_from",
        default=None,
        help="Inclusive start date filter (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--to",
        dest="date_to",
        default=None,
        help="Inclusive end date filter (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=0,
        help="Minimum input file size in bytes (default: 0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a JSON summary to stdout",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = extract_transcripts(
            args.input_dir,
            args.output_dir,
            fmt=args.fmt,
            batches=args.batches,
            date_from=args.date_from,
            date_to=args.date_to,
            min_size=args.min_size,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(str(Path(args.output_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
