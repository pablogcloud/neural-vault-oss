# brain/workers/toolbox_scanner.py
"""Cold-start scanner for cataloging skills, MCPs, tools."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
from datetime import datetime, timezone
from pathlib import Path

from brain.database import read_query, write_query
from brain.utils import llm_provider

logger = logging.getLogger("toolbox")

SKILLS_DIR = Path.home() / ".agents" / "skills"
SETTINGS_FILE = Path.home() / ".claude" / "settings.json"
CLAUDE_MD = Path.home() / ".claude" / "CLAUDE.md"
# Peer harness configs scanned alongside Claude. Missing files are skipped.
CODEX_HOOKS_FILE = Path.home() / ".codex" / "hooks.json"
CODEX_AGENTS_MD = Path.home() / ".codex" / "AGENTS.md"
GEMINI_SETTINGS_FILE = Path.home() / ".gemini" / "settings.json"
GEMINI_HOOKS_FILE = Path.home() / ".gemini" / "config" / "hooks.json"
GEMINI_MD = Path.home() / ".gemini" / "GEMINI.md"


_ENV_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SCRIPT_SUFFIXES = (".js", ".mjs", ".cjs", ".py", ".sh", ".ps1", ".bat", ".cmd")


def _path_basename(token: str) -> str:
    """Last path segment of a token, with any URL userinfo/host dropped."""
    cleaned = token.strip().strip("\"'")
    if "://" in cleaned:
        cleaned = cleaned.split("://", 1)[1]
        cleaned = cleaned.split("/", 1)[1] if "/" in cleaned else cleaned
    parts = [p for p in re.split(r"[/\\]+", cleaned) if p]
    return parts[-1] if parts else ""


def _safe_hook_command(command: object) -> str:
    """Store only safe executable + script basename for a hook command.

    Raw hook commands routinely embed credentials (``--token=...``,
    env assignments, URLs with userinfo). The toolbox row must never
    persist them (H6): redact secrets first, drop leading env
    assignments and every argument except a script-file basename,
    e.g. ``node vault-stuck-detector.js``.
    """
    text = llm_provider.redact_secrets(str(command or ""))
    try:
        tokens = shlex.split(text, posix=True)
    except ValueError:
        tokens = text.split()
    tokens = [t for t in tokens if t and t != "[REDACTED]"]
    while tokens and _ENV_ASSIGNMENT_RE.match(tokens[0]):
        tokens.pop(0)
    if not tokens:
        return ""
    executable = _path_basename(tokens[0])
    if (
        not executable
        or _ENV_ASSIGNMENT_RE.match(executable)
        or "=" in executable
        or executable.startswith("-")
    ):
        return ""
    script = ""
    for token in tokens[1:]:
        # Reject quoted shell scripts/snippets containing spaces or shell operators.
        if any(ch.isspace() for ch in token) or any(op in token for op in (";", "&", "|", "$", "`", ">", "<")):
            continue
        candidate = _path_basename(token)
        if "=" in candidate or candidate.startswith("-"):
            continue
        if candidate.lower().endswith(_SCRIPT_SUFFIXES):
            script = candidate
            break
    summary = f"{executable} {script}".strip() if script else executable
    return llm_provider.redact_secrets(summary)[:200]


def _set_toolbox_pack(tool_id: str, pack: str) -> None:
    """Set pack on a toolbox row only when empty. Never touches notes."""
    write_query(
        "UPDATE toolbox SET pack = ? WHERE id = ? AND (pack IS NULL OR pack = '')",
        (pack, tool_id),
    )


async def toolbox_scan_loop() -> None:
    """Scan for new tools periodically (every 12 hours)."""
    from brain.workers._boot import wait_for_health_bind
    await wait_for_health_bind()
    await full_scan()
    while True:
        await asyncio.sleep(12 * 3600)
        try:
            await full_scan()
        except Exception as e:
            logger.error(f"Toolbox scan error: {e}")


async def full_scan() -> None:
    """Full scan of all tool sources."""
    logger.info("Starting toolbox scan")
    now = datetime.now(timezone.utc).isoformat()

    # 1. Scan skills (one bad skill dir never aborts the scan — M7)
    if SKILLS_DIR.exists():
        try:
            skill_dirs = list(SKILLS_DIR.iterdir())
        except OSError as e:
            logger.warning("toolbox: skipping unreadable skills dir: %s", e)
            skill_dirs = []
        for skill_dir in skill_dirs:
            try:
                if skill_dir.is_dir():
                    await _catalog_skill(skill_dir, now)
            except (OSError, UnicodeDecodeError) as e:
                logger.warning("toolbox: skipping unreadable skill %s: %s", skill_dir, e)

    # 2. Scan settings for MCPs, hooks, permissions
    if SETTINGS_FILE.exists():
        try:
            settings = json.loads(SETTINGS_FILE.read_text())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            logger.warning("toolbox: skipping unreadable Claude settings: %s", e)
        else:
            if isinstance(settings, dict):
                await _catalog_settings(settings, now)
            else:
                logger.warning("toolbox: skipping non-object Claude settings")

    # 2b. Peer harness hook files (Codex, Gemini, operator extras).
    if CODEX_HOOKS_FILE.exists():
        await _catalog_hooks_file(CODEX_HOOKS_FILE, now, "codex")
    if GEMINI_SETTINGS_FILE.exists():
        await _catalog_hooks_file(
            GEMINI_SETTINGS_FILE, now, "gemini:settings", require_hooks_key=True,
        )
    if GEMINI_HOOKS_FILE.exists():
        await _catalog_hooks_file(GEMINI_HOOKS_FILE, now, "gemini")
    for idx, extra in enumerate(_env_paths("VAULT_TOOLBOX_EXTRA_HOOK_FILES")):
        if extra.exists():
            await _catalog_hooks_file(extra, now, "extra", extra_index=idx)

    # 3. Scan rule files for tool usage rules (Claude, Codex, Gemini, extras)
    if CLAUDE_MD.exists():
        await _catalog_claude_md(now)
    if CODEX_AGENTS_MD.exists():
        await _catalog_rule_file(
            CODEX_AGENTS_MD, now,
            id_prefix="setting:codex_agents_md_rule_", name_prefix="AGENTS.md rule",
        )
    if GEMINI_MD.exists():
        await _catalog_rule_file(
            GEMINI_MD, now,
            id_prefix="setting:gemini_md_rule_", name_prefix="GEMINI.md rule",
        )
    for idx, extra in enumerate(_env_paths("VAULT_TOOLBOX_EXTRA_RULE_FILES")):
        if extra.exists():
            await _catalog_rule_file(
                extra, now,
                id_prefix=f"setting:extra_rule_{idx}_", name_prefix=f"extra rule file {idx}",
            )

    logger.info("Toolbox scan complete")


def _env_paths(name: str) -> list[Path]:
    """Path-separated env var (os.pathsep) parsed into existing-style Paths."""
    raw = os.environ.get(name, "")
    return [Path(part.strip()).expanduser() for part in raw.split(os.pathsep) if part.strip()]


async def _catalog_hooks_file(
    path: Path,
    now: str,
    harness: str,
    *,
    extra_index: int = 0,
    require_hooks_key: bool = False,
) -> None:
    """Catalog hooks from a hooks.json-shaped file for one harness."""
    try:
        data = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        logger.warning("toolbox: skipping unreadable hooks file %s: %s", path, e)
        return
    if not isinstance(data, dict):
        return
    hooks_map = data.get("hooks") if require_hooks_key else data.get("hooks", data)
    if not isinstance(hooks_map, dict):
        return

    def make_id(event, i, j=0):  # noqa: E731 - M6 nested index when j > 0
        base = (
            f"hook:extra:{extra_index}:{event}:{i}"
            if harness == "extra"
            else f"hook:{harness}:{event}:{i}"
        )
        return f"{base}:{j}" if j else base

    await _catalog_hook_entries(hooks_map, now, make_id)


def _hook_id(make_id, event, i: int, j: int) -> str:
    """Backwards-compatible hook ID: ``j == 0`` omits the nested index."""
    try:
        return make_id(event, i, j)
    except TypeError:
        return make_id(event, i)


async def _catalog_hook_entries(hooks_map, now: str, make_id) -> None:
    """Catalog hook entries from an event -> [entries] mapping."""
    if not isinstance(hooks_map, dict):
        return
    for event, hook_list in hooks_map.items():
        if not isinstance(hook_list, list):
            continue
        for i, hook_entry in enumerate(hook_list):
            if not isinstance(hook_entry, dict):
                continue
            nested = hook_entry.get("hooks")
            commands = nested if isinstance(nested, list) else [hook_entry]
            for j, h in enumerate(commands):
                if not isinstance(h, dict) or "command" not in h:
                    continue
                hook_id = _hook_id(make_id, event, i, j)
                # H6: never persist raw shell arguments/secrets — store
                # only the safe executable + script basename.
                cmd = _safe_hook_command(h.get("command", ""))
                matcher = llm_provider.redact_secrets(
                    str(hook_entry.get("matcher", "all"))
                )[:200]
                existing = read_query(
                    "SELECT id FROM toolbox WHERE id = ?", (hook_id,)
                )
                if not existing:
                    write_query(
                        """INSERT INTO toolbox (id, category, name, description, usage_pattern, status, pack)
                           VALUES (?, 'hook', ?, ?, ?, 'active', ?)""",
                        (
                            hook_id,
                            f"{event} hook {i}:{j}" if j else f"{event} hook {i}",
                            f"Matcher: {matcher}",
                            cmd,
                            "hook",
                        ),
                    )
                else:
                    _set_toolbox_pack(hook_id, "hook")


async def _catalog_skill(skill_dir: Path, now: str) -> None:
    """Catalog a skill from its directory."""
    skill_id = f"skill:{skill_dir.name}"
    existing = read_query("SELECT id FROM toolbox WHERE id = ?", (skill_id,))

    # Try to find description from skill files
    desc = ""
    try:
        md_files = list(skill_dir.glob("*.md"))
    except OSError:
        md_files = []
    for f in md_files:
        try:
            content = f.read_text(errors="ignore")[:500]
        except (OSError, UnicodeDecodeError):
            continue
        if "description:" in content.lower():
            for line in content.split("\n"):
                if line.strip().lower().startswith("description:"):
                    desc = line.split(":", 1)[1].strip()
                    break
        if not desc and content:
            desc = content[:200]
        break
    desc = llm_provider.redact_secrets(desc)[:300]

    if not existing:
        write_query(
            """INSERT INTO toolbox (id, category, name, description, status, pack)
               VALUES (?, 'skill', ?, ?, 'active', ?)""",
            (skill_id, skill_dir.name, desc, "skill"),
        )
    else:
        write_query(
            "UPDATE toolbox SET description = ? WHERE id = ? AND (description IS NULL OR description = '')",
            (desc, skill_id),
        )
        _set_toolbox_pack(skill_id, "skill")


async def _catalog_settings(settings: dict, now: str) -> None:
    """Catalog MCPs, hooks, and permissions from settings."""
    if not isinstance(settings, dict):
        return
    # Disabled MCPs (validate shape — M7)
    disabled_mcps = settings.get("disabledMcpjsonServers", [])
    if not isinstance(disabled_mcps, list):
        disabled_mcps = []
    for mcp_name in disabled_mcps:
        if not isinstance(mcp_name, str):
            continue
        tool_id = f"mcp_server:{mcp_name}"
        existing = read_query("SELECT id FROM toolbox WHERE id = ?", (tool_id,))
        if not existing:
            write_query(
                """INSERT INTO toolbox (id, category, name, description, status, notes, pack)
                   VALUES (?, 'mcp_server', ?, 'Disabled MCP server', 'disabled', 'User disabled', ?)""",
                (tool_id, mcp_name, "mcp_server"),
            )
        else:
            write_query(
                "UPDATE toolbox SET status = 'disabled' WHERE id = ?", (tool_id,)
            )
            _set_toolbox_pack(tool_id, "mcp_server")

    # Enabled plugins (validate shape — M7)
    enabled_plugins = settings.get("enabledPlugins", {})
    if not isinstance(enabled_plugins, dict):
        enabled_plugins = {}
    for plugin_id, enabled in enabled_plugins.items():
        if not isinstance(plugin_id, str):
            plugin_id = str(plugin_id)
        tool_id = f"connector:{plugin_id}"
        status = "active" if enabled else "disabled"
        existing = read_query("SELECT id FROM toolbox WHERE id = ?", (tool_id,))
        if not existing:
            write_query(
                """INSERT INTO toolbox (id, category, name, status, pack)
                   VALUES (?, 'connector', ?, ?, ?)""",
                (tool_id, plugin_id, status, "connector"),
            )
        else:
            _set_toolbox_pack(tool_id, "connector")

    # Hooks (legacy unprefixed IDs preserved for Claude settings)
    def _legacy_hook_id(event, i, j=0):
        base = f"hook:{event}:{i}"
        return f"{base}:{j}" if j else base

    hooks_map = settings.get("hooks", {})
    if isinstance(hooks_map, dict):
        await _catalog_hook_entries(hooks_map, now, _legacy_hook_id)


async def _catalog_claude_md(now: str) -> None:
    """Extract tool usage rules from CLAUDE.md (legacy IDs preserved)."""
    await _catalog_rule_file(
        CLAUDE_MD, now,
        id_prefix="setting:claude_md_rule_", name_prefix="CLAUDE.md rule",
    )


async def _catalog_rule_file(path: Path, now: str, *, id_prefix: str, name_prefix: str) -> None:
    """Extract tool usage rules from one harness rule file."""
    try:
        content = path.read_text()
    except (OSError, UnicodeDecodeError) as e:
        logger.warning("toolbox: skipping unreadable rule file %s: %s", path, e)
        return

    # Look for explicit tool rules
    rules = []
    for line in content.split("\n"):
        line = line.strip()
        if any(
            w in line.lower()
            for w in ["always use", "never use", "prefer", "fallback", "instead of"]
        ):
            # H6: rule lines routinely quote credentials/URLs; redact
            # before anything reaches SQLite.
            rules.append(llm_provider.redact_secrets(line))

    for i, rule in enumerate(rules[:20]):
        tool_id = f"{id_prefix}{i}"
        existing = read_query("SELECT id FROM toolbox WHERE id = ?", (tool_id,))
        if not existing:
            write_query(
                """INSERT INTO toolbox (id, category, name, description, status, pack)
                   VALUES (?, 'setting', ?, ?, 'active', ?)""",
                (tool_id, f"{name_prefix} {i}", rule[:300], "setting"),
            )
        else:
            _set_toolbox_pack(tool_id, "setting")
