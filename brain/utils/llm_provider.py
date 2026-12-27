"""Pluggable LLM provider adapter for Neural Vault background workers.

One entry point, ``complete_text``, fronts every supported backend so the
classification, salience, and second-stage categorization workers stay
agent-agnostic: swap the backend by environment variable, never by code.

Backends:
    openai-compat  POST {base}/chat/completions (LiteLLM, Ollama, LM Studio,
                   OpenRouter, OpenAI, vLLM, Groq, DeepSeek, ...)
    anthropic      POST {base}/v1/messages (Anthropic Messages API)
    claude         `claude -p` CLI subprocess
    codex          `codex exec` CLI subprocess (prompt on stdin)
    gemini         `gemini -p` CLI subprocess
    grok           `grok -p` CLI subprocess
    command        arbitrary adapter from VAULT_LLM_COMMAND_JSON (stdin/stdout)

Only the standard library plus the already-required ``httpx`` is used.
Every failure raises :class:`ProviderInvocationError`; API keys are
redacted from all error strings.
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
import json
import logging
import math
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Iterator, Optional
from urllib.parse import urlparse

import httpx

logger = logging.getLogger("llm_provider")

__all__ = [
    "ProviderInvocationError",
    "complete_text",
    "resolve_fallback_chain",
    "list_supported_backends",
    "redact_secrets",
]

_SECRET_ENV_VARS = (
    "VAULT_LLM_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "JEV_API_KEY",
    "LOCAL_AGENTS_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "OPENROUTER_API_KEY",
)

_URL_USERINFO_RE = re.compile(r"(https?://)[^/\s@]+@")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/=]+")
_BASIC_RE = re.compile(r"(?i)\bBasic\s+[A-Za-z0-9\-._~+/=]+")
_SK_TOKEN_RE = re.compile(r"\bsk-(?:ant-|or-)?[A-Za-z0-9_\-]{4,}")
_X_API_KEY_RE = re.compile(r"(?i)\bx-api-key\s*[:=]\s*\S+")
_AUTHORIZATION_RE = re.compile(r"(?i)\bAuthorization\s*[:=]\s*\S+(?:\s+\S+)?")
_API_KEY_VALUE_RE = re.compile(r"(?i)\b((?:api[_-]?key|token|secret|password|passwd)\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|\S+)")
_CLI_SECRET_FLAG_RE = re.compile(r"(?i)(--(?:token|api[-_]?key|secret|password|passwd|auth)(?:=|\s+))(?:\"[^\"]*\"|'[^']*'|\S+)")


def redact_secrets(value: Any, *extra_secrets: str) -> str:
    """Redact every configured provider secret and secret-shaped token.

    Covers all provider env vars, caller-supplied extras, URL userinfo,
    Authorization/Bearer/Basic headers, ``x-api-key`` values, and
    ``sk-``/``sk-ant-``/``sk-or-`` token shapes. Callers must redact
    BEFORE truncating so a secret straddling the cut cannot leak a
    prefix and a redacted secret past the cut stays redacted.
    """
    out = str(value)
    secrets: list[str] = []
    for name in _SECRET_ENV_VARS:
        env_value = (os.environ.get(name) or "").strip()
        if env_value:
            secrets.append(env_value)
    for extra in extra_secrets:
        cleaned = (extra or "").strip()
        if cleaned:
            secrets.append(cleaned)
    for secret in sorted(set(secrets), key=len, reverse=True):
        out = out.replace(secret, "[REDACTED]")
    out = _URL_USERINFO_RE.sub(r"\1[redacted]@", out)
    out = _BEARER_RE.sub("Bearer [REDACTED]", out)
    out = _BASIC_RE.sub("Basic [REDACTED]", out)
    out = _X_API_KEY_RE.sub("x-api-key: [REDACTED]", out)
    out = _AUTHORIZATION_RE.sub("Authorization: [REDACTED]", out)
    out = _CLI_SECRET_FLAG_RE.sub(r"\1[REDACTED]", out)
    out = _API_KEY_VALUE_RE.sub(r"\1[REDACTED]", out)
    out = _SK_TOKEN_RE.sub("[REDACTED]", out)
    return out


class ProviderInvocationError(RuntimeError):
    """Raised when a backend invocation fails at the infrastructure level.

    Distinct from a successful invocation returning unusable output; the
    caller decides whether that output is a usable verdict.

    The structured fields let callers (e.g. the Jev categorization path)
    preserve transient/status/retry semantics instead of collapsing every
    failure into one opaque class. The message is always redacted.
    """

    def __init__(
        self,
        message: str,
        *,
        transient: bool = False,
        status_code: Optional[int] = None,
        retry_after_seconds: Optional[float] = None,
        error_class: str = "provider_error",
    ) -> None:
        super().__init__(redact_secrets(message))
        self.transient = transient
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.error_class = error_class


_SUPPORTED_BACKENDS = [
    "openai-compat",
    "anthropic",
    "claude",
    "codex",
    "gemini",
    "grok",
    "command",
]

# Friendly aliases that all resolve to the OpenAI-compatible HTTP shape.
_BACKEND_ALIASES = {
    "openai": "openai-compat",
    "openai_compat": "openai-compat",
    "ollama": "openai-compat",
    "litellm": "openai-compat",
    "lm-studio": "openai-compat",
    "lmstudio": "openai-compat",
    "openrouter": "openai-compat",
    "local": "openai-compat",
}


def list_supported_backends() -> list[str]:
    """Return the canonical backend names accepted by ``complete_text``."""
    return list(_SUPPORTED_BACKENDS)


def _normalize_backend(name: str) -> str:
    cleaned = str(name or "").strip().lower()
    return _BACKEND_ALIASES.get(cleaned, cleaned)


# Non-provider names callers dispatch on themselves (local-agents HTTP
# endpoint, none/rules disabled modes). Valid anywhere in a chain.
_EXTRA_KNOWN_BACKENDS = {"local-agents", "none", "rules"}


def _known_backend(name: str) -> Optional[str]:
    """Preserve provider aliases (ollama/lmstudio/openrouter/local/openai) so
    endpoint isolation runs with the original alias rather than collapsing to
    generic ``openai-compat`` before dispatch."""
    cleaned = str(name or "").strip().lower()
    if not cleaned:
        return None
    if cleaned in _BACKEND_ALIASES:
        return cleaned
    if cleaned in _SUPPORTED_BACKENDS or cleaned in _EXTRA_KNOWN_BACKENDS:
        return cleaned
    return None


def resolve_fallback_chain(primary: str) -> list[str]:
    """Return the ordered backends to try for ``primary``.

    Reads ``VAULT_LLM_FALLBACKS`` (alias ``INGEST_CLASSIFY_FALLBACKS``):

    - unknown primary -> :class:`ProviderInvocationError` (fail closed,
      never silently substitute a backend the operator did not name).
    - ``"none"`` / ``"off"`` / ``"-"`` -> ``[primary]`` (fail closed; never
      silently call a backend the operator did not ask for).
    - comma-separated list -> deduplicated ``[primary, *fallbacks]``;
      unknown fallback names are dropped with a warning, and
      ``local-agents`` is valid at any position, not only primary.
    - unset -> legacy behaviour: ``grok`` and ``local-agents`` fall back to
      ``claude``; any other single backend stands alone.
    """
    canonical = _known_backend(primary) if primary else "claude"
    if canonical is None:
        raise ProviderInvocationError(
            f"unknown backend {str(primary)!r}; supported: "
            f"{', '.join(_SUPPORTED_BACKENDS)}, "
            f"{', '.join(sorted(_EXTRA_KNOWN_BACKENDS))}, "
            f"aliases: {', '.join(sorted(_BACKEND_ALIASES))}"
        )
    primary = canonical
    raw = os.environ.get("VAULT_LLM_FALLBACKS")
    if raw is None or not str(raw).strip():
        raw = os.environ.get("INGEST_CLASSIFY_FALLBACKS")
    if raw is not None and str(raw).strip():
        value = str(raw).strip().lower()
        if value in {"none", "off", "-"}:
            return [primary]
        chain: list[str] = [primary]
        for candidate in value.split(","):
            normalized = _known_backend(candidate)
            if normalized is None:
                if candidate.strip():
                    logger.warning(
                        "ignoring unknown fallback backend %r in %s",
                        candidate.strip(),
                        "VAULT_LLM_FALLBACKS",
                    )
                continue
            if normalized not in chain:
                chain.append(normalized)
        return chain
    if primary in {"grok", "local-agents"}:
        return [primary, "claude"]
    return [primary]


def _redact(text: Any, *secrets: str) -> str:
    return redact_secrets(text, *secrets)


_TIMEOUT_MIN_SECONDS = 1.0
_TIMEOUT_MAX_SECONDS = 600.0


def _validate_timeout(value: Any, *, label: str) -> float:
    """Return ``value`` bounded to [1.0, 600.0]; reject non-finite/<=0."""
    if isinstance(value, bool):
        raise ProviderInvocationError(f"{label} must be a finite positive number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ProviderInvocationError(
            f"{label} must be a finite positive number"
        ) from None
    if not math.isfinite(number) or number <= 0:
        raise ProviderInvocationError(f"{label} must be a finite positive number")
    return max(_TIMEOUT_MIN_SECONDS, min(_TIMEOUT_MAX_SECONDS, number))


def _env_timeout(timeout: Optional[float]) -> float:
    if timeout is not None:
        return _validate_timeout(timeout, label="timeout")
    raw = os.environ.get("VAULT_LLM_TIMEOUT_SECONDS", "").strip()
    if raw:
        return _validate_timeout(raw, label="VAULT_LLM_TIMEOUT_SECONDS")
    return 90.0


def _run_subprocess(
    argv: list[str],
    *,
    label: str,
    timeout: float,
    input_text: Optional[str] = None,
    extra_env: Optional[dict[str, str]] = None,
) -> str:
    # M1: every subprocess (CLI agents and the custom command backend)
    # must carry the lessons-subprocess marker so the flight recorder
    # never picks these calls up as user-driven events.
    env = {**os.environ, **(extra_env or {}), "CLAUDE_LESSONS_SUBPROCESS": "1"}
    try:
        result = subprocess.run(
            argv,
            input=input_text,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
        )
    except subprocess.TimeoutExpired:
        raise ProviderInvocationError(
            f"{label} timed out after {timeout}s",
            transient=True,
            error_class="timeout",
        ) from None
    except FileNotFoundError:
        raise ProviderInvocationError(f"{label} binary not found: {argv[0]}") from None
    except Exception as exc:  # noqa: BLE001
        raise ProviderInvocationError(
            redact_secrets(f"{label} subprocess failed: {exc}")
        ) from None
    if result.returncode != 0:
        # Redact BEFORE truncating: a secret later in stderr must never
        # survive, and a secret straddling the cut must not leak a prefix.
        stderr = redact_secrets(result.stderr or "")[:500]
        raise ProviderInvocationError(f"{label} exit {result.returncode}: {stderr}")
    return (result.stdout or "").strip()


def _sanitize_retry_after(value: Any) -> Optional[float]:
    """Finite, non-negative Retry-After seconds, or None."""
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, 86400.0)


def _retry_after_header(response: httpx.Response) -> Optional[float]:
    raw = (response.headers.get("retry-after") or "").strip()
    if not raw:
        return None
    sanitized = _sanitize_retry_after(raw)
    if sanitized is not None:
        return sanitized
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return _sanitize_retry_after(
        max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    )


def _billing_backoff_seconds() -> float:
    try:
        value = float(os.environ.get("JEV_BILLING_BACKOFF_SECONDS", "900"))
    except (TypeError, ValueError, OverflowError):
        return 900.0
    if not math.isfinite(value) or value <= 0:
        return 900.0
    return value


def _http_error_metadata(status_code: int, retry_after: Optional[float]) -> dict[str, Any]:
    """Structured transient/class/retry metadata for an HTTP status."""
    if status_code == 402:
        return {
            "transient": True,
            "error_class": "payment_required",
            "retry_after_seconds": _sanitize_retry_after(
                max(retry_after or 0.0, _billing_backoff_seconds())
            ),
        }
    if status_code in {408, 429} or status_code >= 500:
        return {
            "transient": True,
            "error_class": "http_status",
            "retry_after_seconds": retry_after,
        }
    return {
        "transient": False,
        "error_class": "http_status",
        "retry_after_seconds": None,
    }


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float,
    client: Optional[httpx.Client],
    label: str,
    secrets: tuple[str, ...],
) -> dict[str, Any]:
    own_client = client is None
    active = client or httpx.Client(timeout=timeout, follow_redirects=False)
    try:
        response = active.post(
            url,
            json=payload,
            headers=headers,
            timeout=timeout,
            follow_redirects=False,
        )
    except httpx.TimeoutException as exc:
        raise ProviderInvocationError(
            redact_secrets(f"{label} request failed: {exc}", *secrets),
            transient=True,
            error_class="timeout",
        ) from None
    except httpx.HTTPError as exc:
        raise ProviderInvocationError(
            redact_secrets(f"{label} request failed: {exc}", *secrets),
            transient=True,
            error_class="network",
        ) from None
    finally:
        if own_client:
            active.close()
    if response.status_code != 200:
        # Redact BEFORE truncating so raw provider bodies never leak
        # credentials, and the "HTTP <status>" shape the billing-revive
        # sweep greps for ("HTTP 402") is preserved.
        body = redact_secrets(response.text or "", *secrets)[:500]
        metadata = _http_error_metadata(
            response.status_code, _retry_after_header(response)
        )
        raise ProviderInvocationError(
            f"{label} HTTP {response.status_code}: {body}",
            status_code=response.status_code,
            **metadata,
        )
    try:
        parsed = response.json()
    except ValueError as exc:
        raise ProviderInvocationError(f"{label} returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise ProviderInvocationError(f"{label} returned a non-object JSON response")
    return parsed


_IN_FALLBACK: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "vault_llm_in_fallback", default=False
)


@contextmanager
def fallback_invocation(enabled: bool = True) -> Iterator[None]:
    """Mark calls made as fallback attempts so provider credentials stay isolated."""
    token = _IN_FALLBACK.set(bool(enabled))
    try:
        yield
    finally:
        _IN_FALLBACK.reset(token)


def _openai_compat_endpoint(
    alias: str, *, is_fallback: Optional[bool] = None
) -> tuple[str, str]:
    """Resolve (base_url, api_key) per alias. Privacy fail-closed:

    local/ollama/lmstudio/openrouter must NEVER silently land on
    api.openai.com, and ollama/lmstudio/openrouter must never carry the
    operator's OPENAI_API_KEY. ``local``/``litellm``/``openai-compat``
    require an explicit base URL (``OPENAI_BASE_URL`` counts only for
    the literal ``openai``/``openai-compat`` names).
    """
    fallback = _IN_FALLBACK.get() if is_fallback is None else bool(is_fallback)
    vault_base = os.environ.get("VAULT_LLM_BASE_URL", "").strip().rstrip("/")
    vault_key = os.environ.get("VAULT_LLM_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    name = alias.strip().lower()
    if name == "ollama":
        return vault_base or "http://127.0.0.1:11434/v1", vault_key
    if name in {"lmstudio", "lm-studio"}:
        return vault_base or "http://127.0.0.1:1234/v1", vault_key
    if name == "openrouter":
        default_or_base = "https://openrouter.ai/api/v1"
        explicit_or_base = os.environ.get("OPENROUTER_BASE_URL", "").strip().rstrip("/")
        openrouter_base = explicit_or_base or default_or_base
        openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if fallback:
            # Fallback openrouter is strictly isolated from primary VAULT_LLM_* vars.
            return openrouter_base, openrouter_key
        if explicit_or_base:
            # Direct call with the canonical default URL matches omitting it when
            # VAULT_LLM_BASE_URL is unset; custom gateway overrides stay restricted
            # to OPENROUTER_API_KEY only.
            if explicit_or_base.lower() == default_or_base and not vault_base:
                return openrouter_base, openrouter_key or vault_key
            return explicit_or_base, openrouter_key
        if vault_base:
            parsed_host = (urlparse(vault_base).hostname or "").lower()
            is_openrouter_host = (
                parsed_host == "openrouter.ai" or parsed_host.endswith(".openrouter.ai")
            )
            if is_openrouter_host:
                return vault_base, openrouter_key or vault_key
            # Direct openrouter backend pointed at an explicit custom gateway:
            # honor VAULT_LLM_BASE_URL + VAULT_LLM_API_KEY without leaking OPENROUTER_API_KEY.
            return vault_base, vault_key
        return openrouter_base, openrouter_key or vault_key
    if name == "openai":
        return (
            vault_base
            or os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
            or "https://api.openai.com/v1",
            vault_key or openai_key,
        )
    # local / litellm / openai-compat / openai_compat / unspecified.
    openai_base = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
    used_openai_base = False
    if name in {"openai-compat", "openai_compat"}:
        if vault_base:
            base_url = vault_base
        else:
            base_url = openai_base
            used_openai_base = bool(base_url)
    else:
        base_url = vault_base
    if not base_url:
        raise ProviderInvocationError(
            f"VAULT_LLM_BASE_URL is required for backend {name or 'openai-compat'!r}; "
            "refusing to guess a remote endpoint"
        )
    # Never forward an unrelated OPENAI_API_KEY to local/litellm or to a
    # loopback VAULT_LLM_BASE_URL. Preserve the explicit OPENAI_BASE_URL +
    # OPENAI_API_KEY pairing when openai-compat selected that loopback URL.
    parsed_base_host = (urlparse(base_url).hostname or "").lower()
    is_loopback = parsed_base_host in {"127.0.0.1", "localhost", "::1"}
    if name in {"local", "litellm"} or (is_loopback and not used_openai_base):
        return base_url, vault_key
    return base_url, vault_key or openai_key


def _complete_openai_compat(
    prompt: str,
    *,
    timeout: float,
    client: Optional[httpx.Client],
    alias: str = "",
) -> tuple[str, str]:
    base_url, api_key = _openai_compat_endpoint(alias)
    model = os.environ.get("VAULT_LLM_MODEL", "").strip() or "gpt-4o-mini"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }
    parsed = _http_post_json(
        f"{base_url}/chat/completions",
        payload,
        headers,
        timeout=timeout,
        client=client,
        label="openai-compat",
        secrets=(api_key,),
    )
    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderInvocationError("openai-compat response has no choices")
    first = choices[0] if isinstance(choices[0], dict) else None
    message = first.get("message") if first else None
    if not isinstance(message, dict):
        raise ProviderInvocationError("openai-compat response has no message")
    content = message.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type", "text") != "text":
                continue
            part_text = part.get("text")
            if isinstance(part_text, str):
                parts.append(part_text)
        text = "".join(parts)
    elif isinstance(content, str):
        text = content
    else:
        raise ProviderInvocationError("openai-compat response content is not text")
    if not isinstance(text, str) or not text.strip():
        raise ProviderInvocationError("openai-compat response has no text content")
    return text.strip(), "openai-compat"


def _complete_anthropic(
    prompt: str, *, timeout: float, client: Optional[httpx.Client]
) -> tuple[str, str]:
    base_url = (
        os.environ.get("VAULT_ANTHROPIC_BASE_URL", "").strip()
        or "https://api.anthropic.com"
    ).rstrip("/")
    api_key = (
        os.environ.get("VAULT_LLM_API_KEY", "").strip()
        or os.environ.get("ANTHROPIC_API_KEY", "").strip()
    )
    model = (
        os.environ.get("VAULT_ANTHROPIC_MODEL", "").strip()
        or os.environ.get("VAULT_LLM_MODEL", "").strip()
        or "claude-sonnet-4-6"
    )
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    if api_key:
        headers["x-api-key"] = api_key
    payload = {
        "model": model,
        "max_tokens": 1024,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }
    parsed = _http_post_json(
        f"{base_url}/v1/messages",
        payload,
        headers,
        timeout=timeout,
        client=client,
        label="anthropic",
        secrets=(api_key,),
    )
    content = parsed.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "text":
                continue
            block_text = block.get("text")
            if isinstance(block_text, str):
                parts.append(block_text)
        text = "".join(parts)
    else:
        raise ProviderInvocationError("anthropic response has no text content")
    if not isinstance(text, str) or not text.strip():
        raise ProviderInvocationError("anthropic response has no text content")
    return text.strip(), "anthropic"


def _parse_command_argv() -> list[str]:
    raw = os.environ.get("VAULT_LLM_COMMAND_JSON", "").strip()
    if not raw:
        raise ProviderInvocationError("VAULT_LLM_COMMAND_JSON is not configured")
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ProviderInvocationError(
            "VAULT_LLM_COMMAND_JSON is not valid JSON"
        ) from exc
    if (
        not isinstance(parsed, list)
        or not parsed
        or not all(isinstance(item, str) and item.strip() for item in parsed)
    ):
        raise ProviderInvocationError(
            "VAULT_LLM_COMMAND_JSON must be a non-empty JSON list of strings"
        )
    argv = list(parsed)
    # M2: no control characters anywhere (NUL/CR/LF smuggling), no blank
    # executable, and no relative paths with separators (./foo, ../foo,
    # sub/dir/foo). Allowed: an absolute path, or a bare executable name
    # resolved through PATH via shutil.which when one exists.
    for item in argv:
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in item):
            raise ProviderInvocationError(
                "VAULT_LLM_COMMAND_JSON contains control characters"
            )
    executable = argv[0]
    if not executable.strip():
        raise ProviderInvocationError(
            "VAULT_LLM_COMMAND_JSON executable must not be blank"
        )
    has_separator = "/" in executable or "\\" in executable
    has_drive = ":" in executable
    # Cross-platform absolute check: POSIX `/...` or Windows `C:\...` / `C:/...`.
    # Rejects Windows drive-relative (`C:rel.exe`) and root-relative (`\rel.exe`).
    is_strict_abs = executable.startswith("/") or bool(re.match(r"^[A-Za-z]:[\\/]", executable))
    if (has_separator or has_drive) and not is_strict_abs:
        raise ProviderInvocationError(
            "VAULT_LLM_COMMAND_JSON executable must be an absolute path "
            "or a bare executable name resolved via PATH"
        )
    if not has_separator and not has_drive:
        resolved_executable = shutil.which(executable)
        if resolved_executable:
            argv[0] = resolved_executable
    return argv


def complete_text(
    prompt: str,
    *,
    backend: Optional[str] = None,
    timeout: Optional[float] = None,
    client: Optional[httpx.Client] = None,
) -> tuple[str, str]:
    """Run ``prompt`` on one backend; return ``(text, resolved_backend)``.

    ``backend`` defaults to ``VAULT_LLM_BACKEND``, then
    ``INGEST_CLASSIFY_BACKEND``, then ``"claude"``. Raises
    :class:`ProviderInvocationError` on any infrastructure failure.
    """
    requested = (
        backend
        or os.environ.get("VAULT_LLM_BACKEND", "").strip()
        or os.environ.get("INGEST_CLASSIFY_BACKEND", "").strip()
        or "claude"
    )
    # Keep the operator's literal alias: ollama/lmstudio/openrouter/local
    # have different privacy defaults than a bare openai-compat request.
    alias = str(requested).strip().lower()
    resolved = _normalize_backend(requested)
    effective_timeout = _env_timeout(timeout)

    if resolved == "openai-compat":
        return _complete_openai_compat(
            prompt, timeout=effective_timeout, client=client, alias=alias
        )
    if resolved == "anthropic":
        return _complete_anthropic(prompt, timeout=effective_timeout, client=client)
    if resolved == "claude":
        binary = os.environ.get("CLAUDE_BIN", "").strip() or "claude"
        model = os.environ.get("CLAUDE_MODEL", "").strip() or "sonnet"
        text = _run_subprocess(
            [binary, "-p", prompt, "--model", model, "--output-format", "text", "--tools", ""],
            label="claude",
            timeout=effective_timeout,
            extra_env={"CLAUDE_LESSONS_SUBPROCESS": "1"},
        )
        return text, "claude"
    if resolved == "codex":
        binary = os.environ.get("CODEX_BIN", "").strip() or "codex"
        argv = [binary, "exec", "--skip-git-repo-check", "--sandbox", "read-only"]
        model = os.environ.get("CODEX_MODEL", "").strip()
        if model:
            argv += ["-m", model]
        argv.append("-")
        text = _run_subprocess(argv, label="codex", timeout=effective_timeout, input_text=prompt)
        return text, "codex"
    if resolved == "gemini":
        binary = os.environ.get("GEMINI_BIN", "").strip() or "gemini"
        argv = [binary, "-p", prompt]
        model = os.environ.get("GEMINI_MODEL", "").strip()
        if model:
            argv += ["-m", model]
        text = _run_subprocess(argv, label="gemini", timeout=effective_timeout)
        return text, "gemini"
    if resolved == "grok":
        binary = os.environ.get("GROK_BIN", "").strip() or "grok"
        text = _run_subprocess([binary, "-p", prompt], label="grok", timeout=effective_timeout)
        return text, "grok"
    if resolved == "command":
        argv = _parse_command_argv()
        text = _run_subprocess(argv, label="command", timeout=effective_timeout, input_text=prompt)
        return text, "command"
    raise ProviderInvocationError(
        f"unsupported backend {resolved!r}; supported: {', '.join(_SUPPORTED_BACKENDS)}"
    )
