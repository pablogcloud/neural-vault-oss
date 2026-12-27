"""Shared classification + salience module for the Neural Vault.

Used by the bulk-feeder (P1), the session ingest_worker (P2, after migration),
the backfill script (P3), and /vault-curate (P4). Single source of truth for
how content gets classified and scored.

Reads `docs/taxonomy.yaml` at module load; cache-invalidates on file mtime
change. Invokes `claude -p --model sonnet` for classification + salience.
Sets `CLAUDE_LESSONS_SUBPROCESS=1` to prevent the flight-recorder/injector
from picking up these subprocess invocations as user-driven events.

Public API:
    classify(content, metadata=None) -> ClassificationResult
    score_salience(content, metadata, primary_tag) -> SalienceResult
    load_taxonomy() -> Taxonomy

Failure mode: if Sonnet errors or returns malformed output, returns a
result with confidence=0.0 and a rationale field describing the failure.
Never raises — callers must inspect `confidence`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from brain.utils import llm_provider
from brain.utils.llm_provider import ProviderInvocationError

logger = logging.getLogger("classification")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parent.parent.parent  # brain/utils/ -> brain/ -> repo root
TAXONOMY_YAML_PATH = _REPO_ROOT / "docs" / "taxonomy.yaml"
PROMPTS_DIR = _REPO_ROOT / "scripts" / "prompts"
CLASSIFY_PROMPT_PATH = PROMPTS_DIR / "classify-content.md"
SALIENCE_PROMPT_PATH = PROMPTS_DIR / "score-salience.md"
COMBINED_PROMPT_PATH = PROMPTS_DIR / "classify-and-score.md"

# Claude invocation
CLAUDE_BIN = os.environ.get("CLAUDE_BIN", "claude")
CLAUDE_MODEL = "sonnet"
CLAUDE_TIMEOUT_SECONDS = 90

# Grok invocation. Peer of the claude CLI path: same rendered prompt, same
# JSON parsing/validation — only the binary differs. Selected via
# INGEST_CLASSIFY_BACKEND=grok. Grok auth (~/.grok/auth.json) is an OAuth
# token that can expire without warning, so `_run_cli` always falls back to
# the claude CLI rather than failing the job — a stale grok token degrades
# throughput, never ingestion itself.
GROK_BIN = os.environ.get("GROK_BIN", "grok")
GROK_TIMEOUT_SECONDS = int(os.environ.get("GROK_TIMEOUT_SECONDS", "90"))
# Mirrors ClassificationResult.accepted: below this the result is not
# actionable, so a grok verdict under it must fall back rather than stand.
_MIN_ACCEPT_CONFIDENCE = 0.5

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Taxonomy:
    version: int
    last_updated: str
    axes: dict[str, dict[str, Any]]
    hubs: dict[str, dict[str, Any]]
    deprecated: dict[str, dict[str, Any]]
    raw_yaml: str  # Cached for embedding inline in prompts

    @property
    def primary_eligible_axes(self) -> list[str]:
        return [name for name, spec in self.axes.items() if spec.get("primary_eligible")]

    @property
    def all_tags(self) -> list[str]:
        tags: list[str] = []
        for axis_name, axis_spec in self.axes.items():
            for value_name in axis_spec.get("values", {}).keys():
                tags.append(f"{axis_name}:{value_name}")
        return tags

    @property
    def all_hub_ids(self) -> set[str]:
        return set(self.hubs.keys())


# Dynamic-slug tags the classifier may invent at runtime without a prior
# taxonomy.yaml entry. Configurable via VAULT_PROJECT_TAG_PREFIX (default
# `subject:project-`). Slug = lowercased + hyphenated leaf folder name.
_PROJECT_TAG_PREFIX = os.environ.get("VAULT_PROJECT_TAG_PREFIX", "subject:project-").strip() or "subject:project-"
_DYNAMIC_TAG_RE = re.compile(rf"^{re.escape(_PROJECT_TAG_PREFIX)}[a-z0-9][a-z0-9-]{{0,58}}[a-z0-9]$")


def is_valid_dynamic_tag(tag: str) -> bool:
    """True when `tag` matches a documented dynamic-slug pattern.

    Default prefix is `subject:project-<slug>` (configurable via
    VAULT_PROJECT_TAG_PREFIX). Slug must be lowercase alphanumerics + hyphens,
    2-60 chars, leading and trailing alphanumeric.
    """
    return bool(_DYNAMIC_TAG_RE.match(tag))


# Axes whose VALUE (not the axis word) is stored as the note's `category`.
# The v2 taxonomy makes `kind` the primary axis, and its value (solution,
# problem, finding, ...) is the category the graph viewer buckets by. Legacy
# axes (subject/industry/practice) keep the axis word as category.
_VALUE_IS_CATEGORY_AXES = {"kind"}


def category_for_primary_tag(primary_tag: str) -> str:
    """Return the `notes.category` value for a primary_tag.

    For `kind:*` the category is the VALUE (the epistemic kind); for legacy
    axes it's the axis word, preserving pre-v2 behavior. Single source of
    truth shared by the reclassify endpoint (P3 backfill) and the session
    ingest_worker (P2) so note categories agree post-migration.
    """
    axis, _, value = primary_tag.partition(":")
    return value if axis in _VALUE_IS_CATEGORY_AXES and value else axis


@dataclass
class ClassificationResult:
    primary_tag: str | None
    secondary_tags: list[str] = field(default_factory=list)
    hub_id: str | None = None
    rationale: str = ""
    confidence: float = 0.0
    raw_response: str | None = None  # For debugging / decision log
    # True when the underlying `claude -p` subprocess failed (timeout,
    # non-zero exit, missing binary). Distinct from low-confidence: this
    # signals "retry me later," not "the content doesn't classify."
    infra_failed: bool = False
    infra_error: str | None = None
    # Which backend actually produced this result: "local-agents" or "claude"
    # (claude also covers the local-agents-failure fallback). Used for note
    # provenance so daemon-classified notes are traceable to their classifier.
    backend: str = "claude"

    @property
    def accepted(self) -> bool:
        """True when the classifier produced a usable result above confidence floor."""
        return (
            self.primary_tag is not None
            and isinstance(self.primary_tag, str)
            and math.isfinite(self.confidence)
            and self.confidence >= _MIN_ACCEPT_CONFIDENCE
            and not self.infra_failed
        )


@dataclass
class SalienceResult:
    strength: float = 3.0  # Sane default if scoring fails
    decay_factor: float = 1.0
    rationale: str = ""
    raw_response: str | None = None
    infra_failed: bool = False
    infra_error: str | None = None

    # False for missing, malformed, or failed scores; distinguishes real defaults.
    scored: bool = False
    # Which backend actually produced this result (provenance, as on
    # ClassificationResult).
    backend: str = "claude"


# ---------------------------------------------------------------------------
# Taxonomy loading + caching
# ---------------------------------------------------------------------------

_taxonomy_cache: Taxonomy | None = None
_taxonomy_cache_mtime: float | None = None
_taxonomy_cache_key: tuple | None = None

TAXONOMY_LOCAL_YAML_PATH = _REPO_ROOT / "docs" / "taxonomy.local.yaml"


def _taxonomy_overlay_path() -> Path | None:
    env_path = os.environ.get("VAULT_TAXONOMY_OVERLAY", "").strip()
    if env_path:
        path = Path(env_path)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        return path if path.exists() else None
    return TAXONOMY_LOCAL_YAML_PATH if TAXONOMY_LOCAL_YAML_PATH.exists() else None


def _deep_merge_dict(base: dict, overlay: dict) -> dict:
    merged = dict(base)
    for key, value in (overlay or {}).items():
        if isinstance(merged.get(key), dict) and not isinstance(value, dict):
            # Refuse to clobber a mapping (such as axes.kind or axes.kind.values)
            # with a scalar or list from a malformed overlay.
            logger.warning("Ignoring non-dict taxonomy overlay for mapping key %r", key)
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dict(merged[key], value)
        elif value is not None:
            merged[key] = value
        elif key not in merged:
            merged[key] = value
    return merged


def _taxonomy_cache_key_for(overlay_path: Path | None) -> tuple:
    overlay_mtime = overlay_path.stat().st_mtime if overlay_path is not None else None
    overlay_str = str(overlay_path) if overlay_path is not None else None
    return (TAXONOMY_YAML_PATH.stat().st_mtime, overlay_str, overlay_mtime)


def load_taxonomy(force: bool = False) -> Taxonomy:
    """Load taxonomy.yaml with mtime-based caching.

    Cache invalidates automatically when the file is edited. An optional
    local overlay (env ``VAULT_TAXONOMY_OVERLAY`` or
    ``docs/taxonomy.local.yaml``) is deep-merged into ``axes`` and
    ``hubs``; its mtime is part of the cache key.
    """
    global _taxonomy_cache, _taxonomy_cache_mtime, _taxonomy_cache_key

    if not TAXONOMY_YAML_PATH.exists():
        raise FileNotFoundError(f"Taxonomy file not found: {TAXONOMY_YAML_PATH}")

    overlay_path = _taxonomy_overlay_path()
    cache_key = _taxonomy_cache_key_for(overlay_path)
    current_mtime = cache_key[0]
    if (
        not force
        and _taxonomy_cache is not None
        and _taxonomy_cache_key == cache_key
    ):
        return _taxonomy_cache

    raw = TAXONOMY_YAML_PATH.read_text()
    parsed = yaml.safe_load(raw) or {}

    axes = parsed.get("axes", {}) or {}
    hubs = parsed.get("hubs", {}) or {}
    deprecated = parsed.get("deprecated", {}) or {}
    raw_yaml = raw

    if overlay_path is not None:
        try:
            overlay_raw = overlay_path.read_text()
            overlay_parsed = yaml.safe_load(overlay_raw) or {}
            if isinstance(overlay_parsed, dict):
                if isinstance(overlay_parsed.get("axes"), dict):
                    axes = _deep_merge_dict(axes, overlay_parsed["axes"])
                if isinstance(overlay_parsed.get("hubs"), dict):
                    hubs = _deep_merge_dict(hubs, overlay_parsed["hubs"])
                if isinstance(overlay_parsed.get("deprecated"), dict):
                    deprecated = _deep_merge_dict(
                        deprecated, overlay_parsed["deprecated"]
                    )
                raw_yaml = raw + "\n\n# --- taxonomy.local.yaml overlay ---\n" + overlay_raw
        except Exception as exc:  # noqa: BLE001 - overlay must not break ingest
            logger.warning("taxonomy overlay %s ignored: %s", overlay_path, exc)

    _taxonomy_cache = Taxonomy(
        version=parsed.get("version", 0),
        last_updated=parsed.get("last_updated", ""),
        axes=axes,
        hubs=hubs,
        deprecated=deprecated,
        raw_yaml=raw_yaml,
    )
    _taxonomy_cache_mtime = current_mtime
    _taxonomy_cache_key = cache_key
    return _taxonomy_cache


# ---------------------------------------------------------------------------
# Claude invocation
# ---------------------------------------------------------------------------


class ClaudeInvocationError(ProviderInvocationError):
    """Raised by `_run_claude` when the CLI itself fails (timeout, non-zero
    exit, missing binary). Distinct from "the model returned malformed
    output" — that's a separate condition the caller handles via
    `_extract_json` returning None.

    Subclasses `ProviderInvocationError` so every backend in
    `llm_provider` shares one infra-failure type while existing
    `except ClaudeInvocationError` callers keep working.

    Callers should distinguish infra-level failure (this exception) from
    semantic-level failure (low-confidence or invalid model output) so
    that batch jobs can retry the former and skip the latter."""


def _run_claude(prompt: str) -> str:
    """Invoke `claude -p --model sonnet` synchronously.

    Returns stdout text on success. Raises `ClaudeInvocationError` on any
    infrastructure-level failure (timeout, non-zero exit, missing binary)
    so callers can distinguish infra failure from a successful invocation
    that produced unparseable output.

    Sets CLAUDE_LESSONS_SUBPROCESS=1 to prevent the flight-recorder/
    injector from picking up these calls.
    """
    env = {**os.environ, "CLAUDE_LESSONS_SUBPROCESS": "1"}
    try:
        result = subprocess.run(
            [CLAUDE_BIN, "-p", prompt, "--model", CLAUDE_MODEL, "--output-format", "text"],
            env=env,
            capture_output=True,
            text=True,
            timeout=CLAUDE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise ClaudeInvocationError(f"claude -p timed out after {CLAUDE_TIMEOUT_SECONDS}s")
    except FileNotFoundError:
        raise ClaudeInvocationError(f"claude binary not found at {CLAUDE_BIN}")
    except Exception as e:  # noqa: BLE001
        raise ClaudeInvocationError(
            llm_provider.redact_secrets(f"claude -p subprocess failed: {e}")
        ) from None

    if result.returncode != 0:
        raise ClaudeInvocationError(
            f"claude -p exit {result.returncode}: "
            f"{llm_provider.redact_secrets(result.stderr or '')[:500]}"
        )
    return (result.stdout or "").strip()


def _run_grok(prompt: str) -> str:
    """Invoke `grok -p` synchronously. Mirrors `_run_claude`.

    Raises `ClaudeInvocationError` (the shared CLI-infra failure type) so
    callers can't tell the two runners apart at the error boundary.
    Sets CLAUDE_LESSONS_SUBPROCESS=1 like every other subprocess (M1).
    """
    env = {**os.environ, "CLAUDE_LESSONS_SUBPROCESS": "1"}
    try:
        result = subprocess.run(
            [GROK_BIN, "-p", prompt],
            env=env,
            capture_output=True,
            text=True,
            timeout=GROK_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise ClaudeInvocationError(f"grok -p timed out after {GROK_TIMEOUT_SECONDS}s")
    except FileNotFoundError:
        raise ClaudeInvocationError(f"grok binary not found at {GROK_BIN}")
    except Exception as e:  # noqa: BLE001
        raise ClaudeInvocationError(
            llm_provider.redact_secrets(f"grok -p subprocess failed: {e}")
        ) from None

    if result.returncode != 0:
        raise ClaudeInvocationError(
            f"grok -p exit {result.returncode}: "
            f"{llm_provider.redact_secrets(result.stderr or '')[:500]}"
        )
    return (result.stdout or "").strip()


def _looks_like_a_verdict(raw: str, kind: str) -> bool:
    """True when `raw` carries a USABLE payload for `kind`.

    Presence of *some* JSON is not enough, and neither is "any expected key":
    an exit-0 grok response like `{"error": "token expired", "confidence": 0}`
    satisfies a loose key check, suppresses the claude fallback, and gets
    written as an unclassified note while the job is marked done. Validate
    the field the caller will actually read, per operation.

    kind: "classify"  -> needs a non-empty primary_tag
          "salience"  -> needs a numeric strength
          "combined"  -> needs both
    """
    obj = _extract_json(raw)
    if not isinstance(obj, dict) or "error" in obj:
        return False

    def _has_tag() -> bool:
        # M9: a usable tag must be a str AND taxonomy-valid (or a
        # documented dynamic slug). An invalid/list-valued/unknown tag
        # must trigger fallback, not crash or stop the chain.
        tag = obj.get("primary_tag")
        if not isinstance(tag, str) or not tag.strip():
            return False
        try:
            taxonomy = load_taxonomy()
        except Exception:  # noqa: BLE001 - verdict check must not crash
            return True
        return tag in taxonomy.all_tags or is_valid_dynamic_tag(tag)

    def _finite(key: str) -> float | None:
        """Parsed value, or None if absent/unparseable/non-finite.

        NaN and inf are float()-convertible, and the downstream clamps
        (max(1.0, min(10.0, x))) turn NaN into the BOUND rather than rejecting
        it — so `{"strength": "NaN"}` was promoted to maximum salience and a
        NaN confidence to 1.0. Malformed uncertainty must never become
        maximum certainty.
        """
        raw_val = obj.get(key)
        if isinstance(raw_val, bool):
            return None
        try:
            val = float(raw_val)
        except (TypeError, ValueError, OverflowError):
            return None
        return val if math.isfinite(val) else None

    def _has_strength() -> bool:
        return _finite("strength") is not None

    def _has_confidence() -> bool:
        # Require a confidence the caller would actually ACT on. classify()
        # accepts at >= 0.5; below that the artifact is filed kind:unsorted.
        # Treating a 0.1 verdict as usable suppressed the claude fallback and
        # silently buried the artifact — grok being unsure is precisely when
        # the better classifier should get a turn.
        conf = _finite("confidence")
        return conf is not None and conf >= _MIN_ACCEPT_CONFIDENCE

    def _has_valid_hub_id() -> bool:
        hub_id = obj.get("hub_id")
        return hub_id is None or isinstance(hub_id, str)

    if kind == "classify":
        return _has_tag() and _has_confidence() and _has_valid_hub_id()
    if kind == "salience":
        return _has_strength()
    return _has_tag() and _has_confidence() and _has_strength() and _has_valid_hub_id()


def _run_cli(prompt: str, kind: str = "classify") -> str:
    """Run the rendered prompt on the configured CLI backend.

    backend=grok  → grok, falling back to claude on any infra failure.
    anything else → claude.

    The fallback is deliberate: grok's token expires, and a dead token must
    not stall the ingest queue (a stalled queue is invisible until the
    nightly drain discards the backlog).
    """
    if _backend() == "grok":
        try:
            raw = _run_grok(prompt)
        except ClaudeInvocationError as e:
            logger.warning("grok CLI FAILED (%s); falling back to claude CLI", e)
        else:
            # Exit 0 is not success — grok can return prose, chatter or a
            # truncated object. Unparseable output must fall back too, or the
            # caller records a malformed result and the worker buries the
            # artifact in kind:unsorted while marking the job done.
            if _looks_like_a_verdict(raw, kind):
                return raw
            logger.warning(
                "grok CLI returned no usable verdict (%r...); falling back to claude CLI",
                llm_provider.redact_secrets(raw)[:120],
            )
    return _run_claude(prompt)


# Backends that skip the LLM entirely (rules-only ingest paths).
_DISABLED_BACKENDS = {"none", "rules"}


def _disabled_classification() -> ClassificationResult:
    return ClassificationResult(
        primary_tag="kind:unsorted",
        confidence=0.0,
        backend="none",
        rationale="LLM classification disabled",
    )


def _run_backend(prompt: str, kind: str, backend_name: str) -> tuple[str, str]:
    """Run one non-local backend; return (raw_text, resolved_label).

    The claude/grok CLI paths stay routed through `_run_cli`/`_run_claude`/
    `_run_grok` so existing monkeypatches of those runners keep working;
    every other backend goes through `llm_provider.complete_text`.
    """
    if backend_name == "claude":
        if _backend() == "claude":
            return _run_cli(prompt, kind), "claude"
        return _run_claude(prompt), "claude"
    if backend_name == "grok":
        return _run_grok(prompt), "grok"
    if backend_name == "local-agents":
        # Handled by _complete_with_fallbacks via local_raw_fn (needs
        # content/metadata, which _run_backend does not have).
        raise ProviderInvocationError(
            "local-agents backend requires content/metadata"
        )
    return llm_provider.complete_text(prompt, backend=backend_name)


def _complete_with_fallbacks(
    prompt: str,
    kind: str,
    chain: list[str],
    *,
    default_label: str = "claude",
    local_raw_fn=None,
    primary_attempted: bool = False,
) -> tuple[str | None, str, Exception | None]:
    """Try each backend in `chain` until one returns a usable verdict.

    A backend wins only when `_looks_like_a_verdict` accepts its output;
    infra failures and unusable verdicts log a warning and advance.

    Exhaustion contract (H5): the FIRST backend that produced an
    unaccepted verdict keeps its label — a later failing backend's label
    never overwrites it, and a rejected verdict is returned as rejected
    (callers must not promote it). Only when every backend failed at the
    infra level is ``(None, last_label, last_exc)`` returned.
    ``local-agents`` is honoured at any chain position via
    ``local_raw_fn`` (M8).
    """
    first_rejected_raw: str | None = None
    first_rejected_label: str | None = None
    last_label = chain[0] if chain else default_label
    last_exc: Exception | None = None
    for idx, backend_name in enumerate(chain):
        last_label = backend_name
        is_fallback = primary_attempted or idx > 0
        try:
            with llm_provider.fallback_invocation(is_fallback):
                if backend_name == "local-agents":
                    if local_raw_fn is None:
                        raise ProviderInvocationError(
                            "local-agents backend requires content/metadata"
                        )
                    raw, label = local_raw_fn(), "local-agents"
                else:
                    raw, label = _run_backend(prompt, kind, backend_name)
        except Exception as e:  # noqa: BLE001 - any infra failure advances
            last_exc = e
            logger.warning(
                "classify backend=%s FAILED (%s); trying next backend",
                backend_name,
                llm_provider.redact_secrets(str(e)),
            )
            continue
        last_exc = None
        if _looks_like_a_verdict(raw, kind):
            return raw, label, None
        if first_rejected_raw is None:
            first_rejected_raw = raw
            first_rejected_label = label
        logger.warning(
            "classify backend=%s returned no usable %s verdict (%r...); "
            "trying next backend",
            label,
            kind,
            llm_provider.redact_secrets(raw)[:120],
        )
    if first_rejected_raw is not None:
        return first_rejected_raw, first_rejected_label or last_label, None
    return None, last_label, last_exc


def _extract_json(text: str) -> dict | None:
    """Extract the first JSON object from text, tolerating code fences.

    Uses json.JSONDecoder.raw_decode so brace counting respects string
    literals and escapes — a naive brace counter terminates early on
    payloads like {"k": "}"} where braces appear inside strings.
    """
    if not text:
        return None
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidate = fence_match.group(1) if fence_match else text
    start = candidate.find("{")
    if start < 0:
        return None
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(candidate[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _render_prompt(template: str, vars: dict[str, str]) -> str:
    """Substitute {{var}} placeholders. Missing vars render as empty string."""
    out = template
    for key, value in vars.items():
        out = out.replace(f"{{{{{key}}}}}", value)
    # Strip any remaining unfilled placeholders so they don't confuse the model
    out = re.sub(r"\{\{[a-zA-Z_]+\}\}", "", out)
    return out


# ---------------------------------------------------------------------------
# local-agents backend (LM Studio via /agents/v1/vault/classify)
#
# The always-on ingest daemon can classify+score via local-agents instead of
# the `claude` CLI: ~4s/call, $0, no ChatGPT/Sonnet quota. Gated by
# INGEST_CLASSIFY_BACKEND (default "claude") so the shared bulk/backfill/curate
# callers keep Sonnet unless they opt in. On ANY local-agents failure
# (missing token, network, 5xx, timeout, malformed) the caller falls back to
# the claude path. Reuses classify_queue.py's client/auth pattern.
# ---------------------------------------------------------------------------

_LOCAL_AGENTS_URL = os.environ.get("LOCAL_AGENTS_URL", "").strip()
_LOCAL_AGENTS_TIMEOUT = float(os.environ.get("LOCAL_AGENTS_TIMEOUT", "120"))


def _backend() -> str:
    """Which classifier backend to use.

    Reads `INGEST_CLASSIFY_BACKEND`, falling back to `VAULT_LLM_BACKEND`,
    defaulting to 'claude' for backwards compatibility. Any backend
    `llm_provider` supports (`openai-compat`, `anthropic`, `codex`,
    `gemini`, `grok`, `command`) plus 'local-agents', 'none', and 'rules'
    may be named here; `VAULT_LLM_FALLBACKS` controls failover.
    """
    return (
        os.environ.get("INGEST_CLASSIFY_BACKEND", "").strip()
        or os.environ.get("VAULT_LLM_BACKEND", "").strip()
        or "claude"
    ).lower()


def _local_agents_classify_raw(content: str, metadata: dict, taxonomy: Taxonomy) -> dict:
    """POST to /agents/v1/vault/classify; return the parsed JSON dict.

    Raises on any infra/HTTP/error condition so callers can fall back to claude.
    """
    token = os.environ.get("LOCAL_AGENTS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("LOCAL_AGENTS_TOKEN not set")
    import httpx

    payload = {
        "content": content[:8000],
        "taxonomy_yaml": taxonomy.raw_yaml,
        "source_type": str(metadata.get("source_type", "session_artifact")),
        "source_url": metadata.get("source_url"),
    }
    resp = httpx.post(
        f"{_LOCAL_AGENTS_URL}/v1/vault/classify",
        json=payload,
        headers={"Authorization": f"Bearer {token}"},
        timeout=_LOCAL_AGENTS_TIMEOUT,
    )
    if resp.status_code != 200:
        raise RuntimeError(
            f"local-agents status={resp.status_code} "
            f"body={llm_provider.redact_secrets(resp.text)[:300]}"
        )
    obj = resp.json()
    if not isinstance(obj, dict):
        raise RuntimeError(
            "local-agents returned non-object: "
            f"{llm_provider.redact_secrets(str(obj))[:200]}"
        )
    if obj.get("error"):
        raise RuntimeError(
            f"local-agents error: {llm_provider.redact_secrets(str(obj['error']))}"
        )
    return obj


def _finite_clamped(value: Any, low: float, high: float, *, default: float) -> float:
    """Clamp only finite numerics; bool/NaN/inf/unparseable -> default.

    Clamping NaN directly is the H5 bug: ``max(0.0, min(1.0, nan))``
    evaluates to ``1.0``, promoting malformed output to certainty.
    """
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(number):
        return default
    return max(low, min(high, number))


def _classification_from_parsed(parsed: dict, taxonomy: Taxonomy, raw: str) -> ClassificationResult:
    """Build + validate a ClassificationResult from a parsed classifier dict.

    Shared by the claude and local-agents paths so validation (taxonomy tag
    check, hub registry check, secondary-tag filter, confidence clamp) is
    identical regardless of backend.
    """
    if "error" in parsed:
        # H5: an error verdict is never an accepted classification, even
        # when it also carries a plausible tag/confidence.
        return ClassificationResult(
            primary_tag=None,
            rationale=(
                "classifier error verdict rejected: "
                f"{llm_provider.redact_secrets(str(parsed.get('error')))[:200]}"
            ),
            confidence=0.0,
            raw_response=raw,
        )
    primary_tag = parsed.get("primary_tag")
    raw_secondary = parsed.get("secondary_tags")
    secondary_tags = raw_secondary if isinstance(raw_secondary, list) else []
    hub_id = parsed.get("hub_id")
    rationale = parsed.get("classify_rationale") or parsed.get("rationale", "")
    if not isinstance(rationale, str):
        rationale = str(rationale)
    # Reject non-finite confidence BEFORE clamping: max/min turn NaN
    # into a bound (1.0), promoting malformed output to certainty (H5).
    confidence = _finite_clamped(parsed.get("confidence", 0.0), 0.0, 1.0, default=0.0)

    if primary_tag is not None and (
        not isinstance(primary_tag, str)
        or (primary_tag not in taxonomy.all_tags and not is_valid_dynamic_tag(primary_tag))
    ):
        return ClassificationResult(
            primary_tag=None,
            secondary_tags=secondary_tags,
            rationale=(
                f"invalid primary tag '{llm_provider.redact_secrets(str(primary_tag))[:120]}': "
                "not in taxonomy"
            ),
            confidence=0.0,
            raw_response=raw,
        )
    if hub_id is not None and (not isinstance(hub_id, str) or hub_id not in taxonomy.all_hub_ids):
        hub_label = llm_provider.redact_secrets(str(hub_id))[:120]
        logger.warning("Classifier returned unregistered hub_id '%s'; nulling it out", hub_label)
        rationale = (rationale + f" [note: rejected unregistered hub_id '{hub_label}']").strip()
        hub_id = None
    valid_secondary = [t for t in secondary_tags if isinstance(t, str) and t in taxonomy.all_tags]
    if len(valid_secondary) != len(secondary_tags):
        rationale = (
            rationale + f" [note: dropped {len(secondary_tags) - len(valid_secondary)} invalid secondary tags]"
        ).strip()

    return ClassificationResult(
        primary_tag=primary_tag,
        secondary_tags=valid_secondary,
        hub_id=hub_id,
        rationale=rationale,
        confidence=confidence,
        raw_response=raw,
    )


def _salience_from_parsed(parsed: dict, raw: str) -> SalienceResult:
    """Build a clamped SalienceResult from a parsed classifier dict."""
    value = parsed.get("strength")
    try:
        scored = "error" not in parsed and not isinstance(value, bool) and math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        scored = False
    # Non-finite strength/decay must fall back to defaults BEFORE any
    # clamp sees them (NaN clamps to the 10.0 bound otherwise — H5).
    strength = _finite_clamped(parsed.get("strength", 3.0), 1.0, 10.0, default=3.0)
    decay_factor = _finite_clamped(parsed.get("decay_factor", 1.0), 0.5, 1.5, default=1.0)
    return SalienceResult(
        strength=strength,
        scored=scored,
        decay_factor=decay_factor,
        rationale=parsed.get("salience_rationale") or parsed.get("rationale", ""),
        raw_response=raw,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def classify(content: str, metadata: dict | None = None) -> ClassificationResult:
    """Classify content against the taxonomy.

    Returns a ClassificationResult. Inspect `.accepted` to check whether the
    result is usable; inspect `.confidence` to see the model's certainty.

    Failure modes (all return ClassificationResult with confidence=0.0):
    - taxonomy.yaml missing or malformed → rationale="taxonomy load failed: <reason>"
    - claude -p invocation failed → rationale="claude invocation failed"
    - response not parseable as JSON → rationale="malformed response: ..."
    - primary_tag not in taxonomy → rationale="invalid primary tag: ..."
    - hub_id not in registered hubs → hub_id set to null, rationale notes the mismatch
    """
    metadata = metadata or {}
    if _backend() in _DISABLED_BACKENDS:
        return _disabled_classification()
    try:
        taxonomy = load_taxonomy()
    except Exception as e:  # noqa: BLE001
        return ClassificationResult(
            primary_tag=None,
            rationale=f"taxonomy load failed: {e}",
            confidence=0.0,
        )

    # Walk the fallback chain: local-agents first when configured, then the
    # remaining backends. An infra failure or unusable verdict advances.
    chain = llm_provider.resolve_fallback_chain(_backend())
    first_label = chain[0] if chain else _backend()
    local_obj: dict | None = None
    local_exc: Exception | None = None
    local_attempted = False
    if chain and chain[0] == "local-agents":
        local_attempted = True
        chain = chain[1:]
        try:
            obj = _local_agents_classify_raw(content, metadata, taxonomy)
            logger.info(
                "classify backend=local-agents primary_tag=%s conf=%s",
                obj.get("primary_tag"), obj.get("confidence"),
            )
            if _looks_like_a_verdict(json.dumps(obj), "classify"):
                result = _classification_from_parsed(obj, taxonomy, json.dumps(obj)[:2000])
                result.backend = "local-agents"
                return result
            local_obj = obj
            logger.warning(
                "classify backend=local-agents returned no usable verdict; "
                "trying next backend"
            )
        except Exception as e:  # noqa: BLE001
            local_exc = e
            logger.warning(
                "classify backend=%s FAILED (%s); trying next backend",
                "local-agents", e,
            )

    try:
        template = CLASSIFY_PROMPT_PATH.read_text()
    except FileNotFoundError:
        return ClassificationResult(
            primary_tag=None,
            rationale=f"classifier prompt missing: {CLASSIFY_PROMPT_PATH}",
            confidence=0.0,
        )

    prompt = _render_prompt(
        template,
        {
            "taxonomy_yaml": taxonomy.raw_yaml,
            "source_type": str(metadata.get("source_type", "unknown")),
            "source_url": str(metadata.get("source_url", "")),
            "content": content[:8000],  # Cap content to keep prompts tight
        },
    )

    def _local_raw() -> str:
        return json.dumps(_local_agents_classify_raw(content, metadata, taxonomy))

    raw, label, exc = _complete_with_fallbacks(
        prompt, "classify", chain, default_label=first_label,
        local_raw_fn=_local_raw, primary_attempted=local_attempted,
    )
    if raw is None:
        if local_obj is not None:
            result = _classification_from_parsed(local_obj, taxonomy, json.dumps(local_obj)[:2000])
            result.backend = "local-agents"
            return result
        return ClassificationResult(
            primary_tag=None,
            rationale="claude invocation failed" if label == "claude" else f"{label} invocation failed",
            confidence=0.0,
            infra_failed=True,
            infra_error=llm_provider.redact_secrets(str(exc or local_exc)) if (exc or local_exc) is not None else None,
            backend=label,
        )

    # H5: when local-agents (earlier in the chain) already produced a
    # rejected verdict, that original rejected result stands — a later
    # backend's rejected output must not overwrite its label.
    if local_obj is not None and not _looks_like_a_verdict(raw, "classify"):
        result = _classification_from_parsed(local_obj, taxonomy, json.dumps(local_obj)[:2000])
        result.backend = "local-agents"
        return result

    parsed = _extract_json(raw)
    if parsed is None:
        return ClassificationResult(
            primary_tag=None,
            rationale=f"malformed response: {llm_provider.redact_secrets(raw)[:200]}",
            confidence=0.0,
            raw_response=raw,
            backend=label,
        )

    # Shared validation: error verdicts, non-finite confidence, and
    # non-str/unknown tags all land as confidence=0.0 rejected results
    # stamped with the backend that actually produced them (H5/M9).
    result = _classification_from_parsed(parsed, taxonomy, raw)
    result.backend = label
    return result


def score_salience(
    content: str, metadata: dict | None, primary_tag: str, *,
    backend: str | None = None,
) -> SalienceResult:
    """Score salience for content with a known primary tag.

    Returns a SalienceResult. Strength is in 1.0-10.0; decay_factor in 0.5-1.5.
    Defaults to strength=3.0, decay_factor=1.0 with scored=False on failure.
    backend="local-agents-only" never invokes a CLI; None honours the environment.
    """
    metadata = metadata or {}
    if backend not in (None, "local-agents-only"):
        raise ValueError("Use backend=None for INGEST_CLASSIFY_BACKEND or local-agents-only")
    selected_backend = backend or _backend()
    if selected_backend in _DISABLED_BACKENDS:
        return SalienceResult(scored=False, backend="none")

    # Walk the fallback chain. local-agents-only never leaves the local
    # backend; every other selection may fail over per VAULT_LLM_FALLBACKS.
    only_local = selected_backend == "local-agents-only"
    chain = ["local-agents"] if only_local else llm_provider.resolve_fallback_chain(selected_backend)
    first_label = chain[0] if chain else selected_backend
    local_obj: dict | None = None
    local_exc: Exception | None = None
    local_attempted = False
    if chain and chain[0] == "local-agents":
        local_attempted = True
        chain = chain[1:]
        try:
            taxonomy = load_taxonomy()
            obj = _local_agents_classify_raw(content, metadata, taxonomy)
            logger.info("score_salience backend=local-agents strength=%s", obj.get("strength"))
            salience = _salience_from_parsed(obj, json.dumps(obj)[:2000])
            salience.backend = "local-agents"
            if only_local or _looks_like_a_verdict(json.dumps(obj), "salience"):
                return salience
            local_obj = obj
            logger.warning(
                "score_salience backend=local-agents returned no usable "
                "verdict; trying next backend"
            )
        except Exception as e:  # noqa: BLE001
            if only_local:
                return SalienceResult(
                    rationale="local-agents invocation failed; fallback disabled",
                    infra_failed=True, infra_error=str(e), backend="local-agents",
                )
            local_exc = e
            logger.warning(
                "score_salience backend=%s FAILED (%s); trying next backend",
                "local-agents", e,
            )

    try:
        template = SALIENCE_PROMPT_PATH.read_text()
    except FileNotFoundError:
        return SalienceResult(rationale=f"salience prompt missing: {SALIENCE_PROMPT_PATH}")

    prompt = _render_prompt(
        template,
        {
            "primary_tag": primary_tag,
            "secondary_tags": ", ".join(metadata.get("secondary_tags") or []),
            "source_type": str(metadata.get("source_type", "unknown")),
            "source_url": str(metadata.get("source_url", "")),
            "content": content[:8000],
        },
    )

    def _local_raw() -> str:
        return json.dumps(_local_agents_classify_raw(content, metadata, load_taxonomy()))

    raw, label, exc = _complete_with_fallbacks(
        prompt, "salience", chain, default_label=first_label,
        local_raw_fn=_local_raw, primary_attempted=local_attempted,
    )
    if raw is None:
        if local_obj is not None:
            salience = _salience_from_parsed(local_obj, json.dumps(local_obj)[:2000])
            salience.backend = "local-agents"
            return salience
        return SalienceResult(
            rationale="claude invocation failed" if label == "claude" else f"{label} invocation failed",
            infra_failed=True,
            infra_error=llm_provider.redact_secrets(str(exc or local_exc)) if (exc or local_exc) is not None else None,
            backend=label,
        )

    if local_obj is not None and not _looks_like_a_verdict(raw, "salience"):
        salience = _salience_from_parsed(local_obj, json.dumps(local_obj)[:2000])
        salience.backend = "local-agents"
        return salience

    parsed = _extract_json(raw)
    if parsed is None:
        return SalienceResult(
            rationale=f"malformed response: {llm_provider.redact_secrets(raw)[:200]}",
            raw_response=raw,
            backend=label,
        )

    result = _salience_from_parsed(parsed, raw)
    result.backend = label
    return result


def classify_and_score(
    content: str, metadata: dict | None = None
) -> tuple[ClassificationResult, SalienceResult]:
    """Run classification AND salience scoring in a single Sonnet call.

    Halves round trips vs. calling `classify()` + `score_salience()`
    sequentially. Used by bulk paths (P3 backfill, future bulk imports)
    where the 2x latency improvement matters at scale.

    Behavior parity:
    - On infra failure → both results flagged `infra_failed=True`.
    - On low classifier confidence → returns the ClassificationResult plus
      a default SalienceResult (strength=3.0, decay=1.0). Matches the
      pattern where backfill skips salience for low-conf classifications.
    - Validation rules for primary_tag / hub_id / secondary tags match
      `classify()` exactly.
    """
    metadata = metadata or {}
    if _backend() in _DISABLED_BACKENDS:
        return _disabled_classification(), SalienceResult(scored=False, backend="none")
    try:
        taxonomy = load_taxonomy()
    except Exception as e:  # noqa: BLE001
        return (
            ClassificationResult(primary_tag=None, rationale=f"taxonomy load failed: {e}", confidence=0.0),
            SalienceResult(rationale="not scored: classification failed"),
        )

    # Walk the fallback chain: local-agents returns both halves in one
    # response when it is the configured primary.
    chain = llm_provider.resolve_fallback_chain(_backend())
    first_label = chain[0] if chain else _backend()
    local_obj: dict | None = None
    local_exc: Exception | None = None
    local_attempted = False
    if chain and chain[0] == "local-agents":
        local_attempted = True
        chain = chain[1:]
        try:
            obj = _local_agents_classify_raw(content, metadata, taxonomy)
            if _looks_like_a_verdict(json.dumps(obj), "combined"):
                cls_local = _classification_from_parsed(obj, taxonomy, json.dumps(obj)[:2000])
                cls_local.backend = "local-agents"
                sal_local = _salience_from_parsed(obj, json.dumps(obj)[:2000])
                sal_local.backend = "local-agents"
                return cls_local, sal_local
            local_obj = obj
            logger.warning(
                "classify_and_score backend=local-agents returned no usable "
                "verdict; trying next backend"
            )
        except Exception as e:  # noqa: BLE001
            local_exc = e
            logger.warning(
                "classify_and_score backend=%s FAILED (%s); trying next backend",
                "local-agents", e,
            )

    try:
        template = COMBINED_PROMPT_PATH.read_text()
    except FileNotFoundError:
        return (
            ClassificationResult(primary_tag=None, rationale=f"combined prompt missing: {COMBINED_PROMPT_PATH}", confidence=0.0),
            SalienceResult(rationale="not scored: prompt missing"),
        )

    prompt = _render_prompt(
        template,
        {
            "taxonomy_yaml": taxonomy.raw_yaml,
            "source_type": str(metadata.get("source_type", "unknown")),
            "source_url": str(metadata.get("source_url", "")),
            "content": content[:8000],
        },
    )

    def _local_raw() -> str:
        return json.dumps(_local_agents_classify_raw(content, metadata, taxonomy))

    raw, label, exc = _complete_with_fallbacks(
        prompt, "combined", chain, default_label=first_label,
        local_raw_fn=_local_raw, primary_attempted=local_attempted,
    )
    if raw is None:
        if local_obj is not None:
            cls_local = _classification_from_parsed(local_obj, taxonomy, json.dumps(local_obj)[:2000])
            cls_local.backend = "local-agents"
            sal_local = _salience_from_parsed(local_obj, json.dumps(local_obj)[:2000])
            sal_local.backend = "local-agents"
            return cls_local, sal_local
        failure = "claude invocation failed" if label == "claude" else f"{label} invocation failed"
        error_text = (
            llm_provider.redact_secrets(str(exc or local_exc))
            if (exc or local_exc) is not None
            else None
        )
        return (
            ClassificationResult(
                primary_tag=None,
                rationale=failure,
                confidence=0.0,
                infra_failed=True,
                infra_error=error_text,
                backend=label,
            ),
            SalienceResult(
                rationale=failure,
                infra_failed=True,
                infra_error=error_text,
                backend=label,
            ),
        )

    if local_obj is not None and not _looks_like_a_verdict(raw, "combined"):
        cls_local = _classification_from_parsed(local_obj, taxonomy, json.dumps(local_obj)[:2000])
        cls_local.backend = "local-agents"
        sal_local = _salience_from_parsed(local_obj, json.dumps(local_obj)[:2000])
        sal_local.backend = "local-agents"
        return cls_local, sal_local

    parsed = _extract_json(raw)
    if parsed is None:
        return (
            ClassificationResult(
                primary_tag=None,
                rationale=f"malformed response: {llm_provider.redact_secrets(raw)[:200]}",
                confidence=0.0,
                raw_response=raw,
                backend=label,
            ),
            SalienceResult(rationale="not scored: parse failure", raw_response=raw, backend=label),
        )

    # --- Classification half ---
    # Shared rejected-verdict handling (H5): error keys and non-finite
    # confidence/tag values land as confidence=0.0, never accepted.
    if "error" in parsed:
        rejected = _classification_from_parsed(parsed, taxonomy, raw)
        rejected.backend = label
        return (
            rejected,
            SalienceResult(
                rationale="not scored: error verdict",
                raw_response=raw,
                backend=label,
            ),
        )
    primary_tag = parsed.get("primary_tag")
    raw_secondary = parsed.get("secondary_tags")
    secondary_tags = raw_secondary if isinstance(raw_secondary, list) else []
    hub_id = parsed.get("hub_id")
    classify_rationale = parsed.get("classify_rationale") or parsed.get("rationale", "")
    if not isinstance(classify_rationale, str):
        classify_rationale = str(classify_rationale)
    confidence = _finite_clamped(parsed.get("confidence", 0.0), 0.0, 1.0, default=0.0)

    if primary_tag is not None and (
        not isinstance(primary_tag, str)
        or (primary_tag not in taxonomy.all_tags and not is_valid_dynamic_tag(primary_tag))
    ):
        return (
            ClassificationResult(
                primary_tag=None,
                secondary_tags=secondary_tags,
                rationale=(
                    f"invalid primary tag "
                    f"'{llm_provider.redact_secrets(str(primary_tag))[:120]}': "
                    "not in taxonomy"
                ),
                confidence=0.0,
                raw_response=raw,
                backend=label,
            ),
            SalienceResult(rationale="not scored: invalid primary tag", raw_response=raw, backend=label),
        )

    if hub_id is not None and (not isinstance(hub_id, str) or hub_id not in taxonomy.all_hub_ids):
        hub_label = llm_provider.redact_secrets(str(hub_id))[:120]
        logger.warning("Classifier returned unregistered hub_id '%s'; nulling it out", hub_label)
        classify_rationale = (
            classify_rationale + f" [note: rejected unregistered hub_id '{hub_label}']"
        ).strip()
        hub_id = None

    valid_secondary = [t for t in secondary_tags if isinstance(t, str) and t in taxonomy.all_tags]
    if len(valid_secondary) != len(secondary_tags):
        classify_rationale = (
            classify_rationale
            + f" [note: dropped {len(secondary_tags) - len(valid_secondary)} invalid secondary tags]"
        ).strip()

    cls = ClassificationResult(
        primary_tag=primary_tag,
        secondary_tags=valid_secondary,
        hub_id=hub_id,
        rationale=classify_rationale,
        confidence=confidence,
        raw_response=raw,
        backend=label,
    )

    # --- Salience half ---
    salience = _salience_from_parsed(parsed, raw)
    salience.backend = label
    # H5: if a combined verdict supplied a malformed/non-finite salience (e.g.
    # "strength": "NaN"), reject the combined classification rather than
    # promoting an invalid verdict to accepted=True after fallback exhaustion.
    if "strength" in parsed and not salience.scored:
        cls.confidence = 0.0
        cls.rationale = (cls.rationale + " [rejected invalid salience]").strip()
    return cls, salience


# ---------------------------------------------------------------------------
# CLI smoke test (for `python -m brain.utils.classification "<text>"`)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m brain.utils.classification '<content to classify>'")
        sys.exit(1)

    test_content = sys.argv[1]
    logging.basicConfig(level=logging.INFO)

    print("--- classify() ---")
    result = classify(test_content, metadata={"source_type": "test"})
    print(json.dumps(
        {
            "primary_tag": result.primary_tag,
            "secondary_tags": result.secondary_tags,
            "hub_id": result.hub_id,
            "rationale": result.rationale,
            "confidence": result.confidence,
            "accepted": result.accepted,
        },
        indent=2,
    ))

    if result.accepted:
        print("\n--- score_salience() ---")
        sal = score_salience(test_content, {"source_type": "test"}, result.primary_tag)
        print(json.dumps(
            {
                "strength": sal.strength,
                "decay_factor": sal.decay_factor,
                "rationale": sal.rationale,
            },
            indent=2,
        ))
