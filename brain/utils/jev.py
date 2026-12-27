"""Typed, side-effect-free client for Jev decisions.

Credentials come only from an injected token or ``JEV_API_KEY``. The client
never reads the filesystem or Keychain, and callers can inject an httpx client
to keep tests offline.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Mapping, Optional

import httpx

from brain.utils import llm_provider
from brain.utils.classification import load_taxonomy

JEV_ENDPOINT = os.environ.get(
    "JEV_ENDPOINT", "https://openrouter.ai/api/alpha/decisions"
)
JEV_MODEL = os.environ.get("JEV_MODEL", "~typesafe/jev-latest")
JEV_TIMEOUT_SECONDS = float(os.environ.get("JEV_TIMEOUT_SECONDS", "30"))
JEV_MIN_CONFIDENCE = float(os.environ.get("JEV_MIN_CONFIDENCE", "0.55"))
JEV_RETRY_AFTER_MAX_SECONDS = float(
    os.environ.get("JEV_RETRY_AFTER_MAX_SECONDS", "86400")
)
if (
    not math.isfinite(JEV_RETRY_AFTER_MAX_SECONDS)
    or JEV_RETRY_AFTER_MAX_SECONDS <= 0
):
    JEV_RETRY_AFTER_MAX_SECONDS = 86400.0
JEV_RELEVANCE_CHOICES = {
    "relevant": "The candidate directly helps answer the query.",
    "irrelevant": "The candidate does not materially help answer the query.",
}
_MAX_PROVIDER_MODEL_LENGTH = 200


class JevError(RuntimeError):
    """A provider, validation, or response-shape failure."""

    def __init__(
        self,
        message: str,
        *,
        transient: bool = False,
        status_code: Optional[int] = None,
        retry_after_seconds: Optional[float] = None,
        request_id: Optional[str] = None,
        error_class: str = "validation",
        raw_response: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(redact_jev_secrets(message))
        self.transient = transient
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.request_id = (
            redact_jev_secrets(request_id) if request_id is not None else None
        )
        self.error_class = error_class
        self.raw_response = dict(raw_response) if raw_response is not None else None


def redact_jev_secrets(value: Any, *additional_secrets: str) -> str:
    """Remove configured and per-call provider keys from observable strings.

    Delegates to the central ``llm_provider.redact_secrets`` so every
    provider's env vars (Vault/OpenAI/Anthropic/Jev/local-agents/OAuth),
    URL userinfo, and header/token shapes are redacted here too — the
    categorization worker's ``_safe_error`` goes through this function.
    """
    return llm_provider.redact_secrets(value, *additional_secrets)


def _request_id(response: httpx.Response, api_key: str = "") -> Optional[str]:
    for header in ("x-request-id", "x-openrouter-request-id", "request-id"):
        value = response.headers.get(header)
        if value:
            # Redact BEFORE truncating so a secret straddling byte 200 cannot leak a prefix.
            return redact_jev_secrets(value, api_key)[:200]
    return None


def sanitize_retry_after_seconds(value: Any) -> Optional[float]:
    """Return a finite delay bounded to the configurable 24-hour default."""
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, JEV_RETRY_AFTER_MAX_SECONDS)


def _retry_after_seconds(response: httpx.Response) -> Optional[float]:
    value = response.headers.get("retry-after", "").strip()
    if not value:
        return None
    try:
        number = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return sanitize_retry_after_seconds(
                max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
            )
        except (TypeError, ValueError, OverflowError):
            return None
    return sanitize_retry_after_seconds(number)


@dataclass(frozen=True)
class JevDecision:
    choice: str
    confidence: float
    probabilities: Mapping[str, float] = field(default_factory=dict)
    model: Optional[str] = None
    request_id: Optional[str] = None
    raw_response: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JevRelevance:
    score: float
    model: Optional[str] = None
    raw_response: Mapping[str, Any] = field(default_factory=dict)


def category_choices() -> dict[str, str]:
    """Return governed kind choices and their taxonomy descriptions."""
    taxonomy = load_taxonomy()
    values = taxonomy.axes.get("kind", {}).get("values", {})
    return {
        str(name): str(spec.get("description", ""))
        for name, spec in values.items()
    }


def build_payload(title: str, body: str) -> dict[str, Any]:
    """Build a deterministic Jev request from the governed kind taxonomy."""
    choices = category_choices()
    if not choices:
        raise JevError("taxonomy has no kind choices")
    return {
        "model": JEV_MODEL,
        "state": {"title": title, "body": body},
        "questions": {
            "kind": {
                "type": "choice",
                "instructions": (
                    "Choose exactly one epistemic kind for this note. "
                    "Use the note's primary meaning, not its subject or domain. "
                    "Choose unsorted when the evidence is genuinely ambiguous."
                ),
                "criteria": choices,
            }
        },
    }


def build_relevance_payload(query: str, title: str, body: str) -> dict[str, Any]:
    """Build the explicit opt-in query/candidate relevance evaluation."""
    return {
        "model": JEV_MODEL,
        "state": {"query": query, "candidate": {"title": title, "body": body}},
        "questions": {
            "relevance": {
                "type": "choice",
                "instructions": (
                    "Judge whether this candidate materially answers the query. "
                    "Use relevant only when the candidate's evidence is useful."
                ),
                "criteria": JEV_RELEVANCE_CHOICES,
            }
        },
    }


def _unit_interval_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise JevError(f"Jev response is missing numeric {label}")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise JevError(f"Jev {label} is out of range: {number!r}")
    return number


def _probabilities(value: Any) -> dict[str, float]:
    """Keep only finite unit-interval probabilities from optional evidence."""
    if not isinstance(value, Mapping):
        return {}
    parsed: dict[str, float] = {}
    for key, raw in value.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        number = float(raw)
        if math.isfinite(number) and 0.0 <= number <= 1.0:
            parsed[str(key)] = number
    return parsed


def _provider_model(value: Any) -> Optional[str]:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise JevError("Jev response model must be a string")
    if len(value) > _MAX_PROVIDER_MODEL_LENGTH or not value.isprintable():
        raise JevError("Jev response model is invalid")
    return value


def _sanitize_provider_value(value: Any, api_key: str) -> Any:
    if isinstance(value, str):
        return redact_jev_secrets(value, api_key)
    if isinstance(value, Mapping):
        return {
            _sanitize_provider_value(key, api_key): _sanitize_provider_value(
                item, api_key
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_provider_value(item, api_key) for item in value]
    return value


def parse_response(
    payload: Mapping[str, Any], *, request_id: Optional[str] = None
) -> JevDecision:
    """Validate the structured kind answer without accepting generated prose."""
    if not isinstance(payload, Mapping):
        raise JevError("Jev response must be an object")
    answers = payload.get("answers")
    answer = answers.get("kind") if isinstance(answers, Mapping) else None
    if not isinstance(answer, Mapping):
        raise JevError("Jev response is missing answers.kind")
    choice = answer.get("choice")
    if not isinstance(choice, str) or choice not in category_choices():
        raise JevError("Jev returned an invalid kind choice")
    try:
        confidence = _unit_interval_number(
            answer.get("confidence"), label="answers.kind.confidence"
        )
    except JevError as exc:
        raise JevError(str(exc)) from exc
    return JevDecision(
        choice=choice,
        confidence=confidence,
        probabilities=_probabilities(answer.get("probabilities")),
        model=_provider_model(payload.get("model")),
        request_id=request_id,
        raw_response=dict(payload),
    )


def parse_relevance_response(payload: Mapping[str, Any]) -> JevRelevance:
    """Parse a bounded relevance response into a normalized score."""
    if not isinstance(payload, Mapping):
        raise JevError("Jev response must be an object")
    answers = payload.get("answers")
    answer = answers.get("relevance") if isinstance(answers, Mapping) else None
    if not isinstance(answer, Mapping):
        raise JevError("Jev response is missing answers.relevance")
    choice = answer.get("choice")
    if choice not in JEV_RELEVANCE_CHOICES:
        raise JevError("Jev returned an invalid relevance choice")
    probabilities = _probabilities(answer.get("probabilities"))
    if "relevant" in probabilities:
        score = probabilities["relevant"]
    else:
        try:
            confidence = _unit_interval_number(
                answer.get("confidence"), label="answers.relevance.confidence"
            )
        except JevError as exc:
            raise JevError(str(exc)) from exc
        score = confidence if choice == "relevant" else 1.0 - confidence
    return JevRelevance(
        score=score,
        model=_provider_model(payload.get("model")),
        raw_response=dict(payload),
    )


def _request(
    payload: Mapping[str, Any],
    *,
    token: Optional[str],
    client: Optional[httpx.Client],
    timeout_seconds: Optional[float],
) -> tuple[Mapping[str, Any], Optional[str]]:
    api_key = (
        token if token is not None else os.environ.get("JEV_API_KEY", "")
    ).strip()
    if not api_key:
        raise JevError("JEV_API_KEY is not configured")
    request_client = client or httpx.Client(
        http2=True,
        timeout=(
            timeout_seconds
            if timeout_seconds is not None
            else JEV_TIMEOUT_SECONDS
        ),
    )
    close_client = client is None
    try:
        response = request_client.post(
            JEV_ENDPOINT,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        request_id = _request_id(response, api_key)
        if response.status_code >= 400:
            status_code = response.status_code
            is_billing = status_code == 402
            transient = is_billing or status_code in {408, 429} or status_code >= 500
            if is_billing:
                try:
                    billing_backoff = float(
                        os.environ.get("JEV_BILLING_BACKOFF_SECONDS", "900")
                    )
                except (TypeError, ValueError):
                    billing_backoff = 900.0
                if not math.isfinite(billing_backoff) or billing_backoff <= 0:
                    billing_backoff = 900.0
                retry_after = sanitize_retry_after_seconds(
                    max(_retry_after_seconds(response) or 0.0, billing_backoff)
                )
            elif transient:
                retry_after = _retry_after_seconds(response)
            else:
                retry_after = None
            request_suffix = f" request_id={request_id}" if request_id else ""
            raise JevError(
                f"Jev provider HTTP {status_code}{request_suffix}",
                transient=transient,
                status_code=status_code,
                retry_after_seconds=retry_after,
                request_id=request_id,
                error_class="payment_required" if is_billing else "http_status",
            )
        try:
            parsed = response.json()
        except ValueError as exc:
            raise JevError(
                "Jev provider returned invalid JSON", error_class="invalid_json"
            ) from exc
        if not isinstance(parsed, Mapping):
            raise JevError(
                "Jev provider returned a non-object JSON response",
                error_class="invalid_response",
            )
        return _sanitize_provider_value(parsed, api_key), request_id
    except httpx.TimeoutException as exc:
        raise JevError(
            "Jev provider request timed out",
            transient=True,
            error_class="timeout",
        ) from exc
    except httpx.HTTPError as exc:
        raise JevError(
            "Jev provider network request failed",
            transient=True,
            error_class="network",
        ) from exc
    finally:
        if close_client:
            request_client.close()


def categorization_backend() -> str:
    """Second-stage categorization backend; default ``"jev"`` (legacy)."""
    return os.environ.get("CATEGORIZATION_BACKEND", "").strip().lower() or "jev"


def _build_llm_categorization_prompt(
    title: str, body: str, choices: Mapping[str, str]
) -> str:
    """Strict structured prompt for non-Jev categorization backends."""
    lines = [
        "Choose exactly one epistemic kind for this note.",
        "Use the note's primary meaning, not its subject or domain.",
        "Choose unsorted when the evidence is genuinely ambiguous.",
        "",
        "Allowed choices (choice: description):",
    ]
    for name, description in choices.items():
        lines.append(f"- {name}: {description}")
    lines += [
        "",
        f"Title: {title}",
        "",
        "Body:",
        body[:8000],
        "",
        'Reply with ONLY a JSON object: {"choice": "<kind>", "confidence": <0.0-1.0>}',
    ]
    return "\n".join(lines)


def _parse_llm_categorization(
    text: str, *, backend_label: str, choices: Mapping[str, str]
) -> JevDecision:
    """Validate a non-Jev JSON verdict against the governed choices.

    Strict shape (M5): strip at most one enclosing ```json fence that
    covers the whole output, then ``json.loads`` the entire remaining
    payload and require a single dict. Arrays, prose around the object,
    and trailing/multiple objects are all rejected.
    """
    import json as _json
    import re as _re

    candidate = (text or "").strip()
    fence = _re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, _re.DOTALL)
    if fence:
        candidate = fence.group(1).strip()
    try:
        parsed = _json.loads(candidate)
    except ValueError:
        raise JevError("categorization backend returned no JSON verdict") from None
    if not isinstance(parsed, Mapping):
        raise JevError("categorization backend returned no JSON verdict")
    if "error" in parsed:
        raise JevError("categorization backend returned an error verdict")
    choice = parsed.get("choice")
    if not isinstance(choice, str) or choice not in choices:
        raise JevError("categorization backend returned an invalid kind choice")
    confidence = _unit_interval_number(
        parsed.get("confidence"), label="confidence"
    )
    return JevDecision(
        choice=choice,
        confidence=confidence,
        model=backend_label,
        raw_response=dict(parsed),
    )


def categorize(
    title: str,
    body: str,
    *,
    token: Optional[str] = None,
    client: Optional[httpx.Client] = None,
) -> JevDecision:
    """Evaluate one note through the configured categorization backend.

    Default ``CATEGORIZATION_BACKEND=jev`` keeps the Jev endpoint path
    unchanged. Any other backend goes through ``llm_provider`` with a
    strict JSON prompt validated against ``category_choices()``.
    """
    backend = categorization_backend()
    if backend != "jev":
        choices = category_choices()
        if not choices:
            raise JevError("taxonomy has no kind choices")
        prompt = _build_llm_categorization_prompt(title, body, choices)
        try:
            text, label = llm_provider.complete_text(
                prompt, backend=backend, client=client
            )
        except llm_provider.ProviderInvocationError as exc:
            # H2: preserve the structured transient/status/retry metadata
            # exactly; collapsing it here would lose the HTTP 402 billing
            # pause (900s backoff, attempt-budget preservation) and the
            # 429/5xx retry behaviour the worker keys off.
            raise JevError(
                redact_jev_secrets(str(exc)),
                transient=getattr(exc, "transient", False),
                status_code=getattr(exc, "status_code", None),
                retry_after_seconds=getattr(exc, "retry_after_seconds", None),
                error_class=getattr(exc, "error_class", None) or "provider_invocation",
            ) from exc
        return _parse_llm_categorization(
            text, backend_label=label, choices=choices
        )
    response, request_id = _request(
        build_payload(title, body),
        token=token,
        client=client,
        timeout_seconds=None,
    )
    return parse_response(response, request_id=request_id)


def score_relevance(
    query: str,
    title: str,
    body: str,
    *,
    token: Optional[str] = None,
    client: Optional[httpx.Client] = None,
    timeout_seconds: Optional[float] = None,
) -> JevRelevance:
    """Score one candidate for an explicitly requested, bounded rerank."""
    response, _request_id_value = _request(
        build_relevance_payload(query, title, body),
        token=token,
        client=client,
        timeout_seconds=timeout_seconds,
    )
    return parse_relevance_response(response)
