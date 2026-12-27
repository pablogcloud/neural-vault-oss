"""URL adapter tests — Firecrawl v2 request contract and response parsing.

All HTTP interactions use httpx.MockTransport so no network traffic occurs.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _load_url_adapter_module():
    """Import scripts/source_adapters/url.py.

    Falls back to loading base.py and url.py directly on platforms without
    fcntl (Windows), where sibling rss.py cannot be imported.
    """
    try:
        from source_adapters import url as mod
        return mod
    except ModuleNotFoundError as exc:
        if exc.name != "fcntl":
            raise
        pkg_name = "_url_adapter_test_pkg"
        pkg = sys.modules.get(pkg_name)
        if pkg is None:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(REPO_ROOT / "scripts" / "source_adapters")]
            sys.modules[pkg_name] = pkg

        for sub in ("base", "url"):
            full_name = f"{pkg_name}.{sub}"
            if full_name not in sys.modules:
                spec = importlib.util.spec_from_file_location(
                    full_name,
                    REPO_ROOT / "scripts" / "source_adapters" / f"{sub}.py",
                )
                assert spec is not None and spec.loader is not None
                loaded = importlib.util.module_from_spec(spec)
                sys.modules[full_name] = loaded
                spec.loader.exec_module(loaded)
        return sys.modules[f"{pkg_name}.url"]


url_mod = _load_url_adapter_module()
URLAdapter = url_mod.URLAdapter


def _patch_httpx_transport(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    real_client = httpx.Client

    def _mock_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _mock_client)


def test_firecrawl_endpoint_uses_v2() -> None:
    assert url_mod._FIRECRAWL_ENDPOINT == "https://api.firecrawl.dev/v2/scrape"


def test_try_firecrawl_sends_v2_request_and_parses_v2_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "markdown": "# Example Article\n\nBody text from Firecrawl v2.",
                    "metadata": {
                        "title": "Example Article",
                        "description": "Short summary",
                        "language": "en",
                        "sourceURL": "https://example.com/article",
                        "url": "https://example.com/article",
                        "statusCode": 200,
                        "contentType": "text/html; charset=utf-8",
                        "concurrencyLimited": False,
                        "ogLocaleAlternate": ["es_MX"],
                        "provider": {"name": "none"},
                        "html": "<p>must be excluded</p>",
                    },
                },
            },
        )

    _patch_httpx_transport(monkeypatch, handler)

    result = url_mod._try_firecrawl(
        "https://example.com/article", "fc-test-placeholder"
    )
    assert result is not None
    markdown, meta = result

    assert len(captured) == 1
    req = captured[0]
    assert req.method == "POST"
    assert str(req.url) == "https://api.firecrawl.dev/v2/scrape"
    assert req.headers["authorization"] == "Bearer fc-test-placeholder"
    assert req.headers["content-type"] == "application/json"
    assert json.loads(req.content) == {
        "url": "https://example.com/article",
        "formats": ["markdown"],
    }

    assert markdown == "# Example Article\n\nBody text from Firecrawl v2."
    assert meta["extractor"] == "firecrawl"
    assert meta["raw_title"] == "Example Article"
    assert meta["page_metadata"] == {
        "title": "Example Article",
        "description": "Short summary",
        "language": "en",
        "sourceURL": "https://example.com/article",
        "url": "https://example.com/article",
        "statusCode": 200,
        "contentType": "text/html; charset=utf-8",
        "concurrencyLimited": False,
    }


def test_try_firecrawl_normalizes_v2_list_title(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "markdown": "Content with array title.",
                    "metadata": {
                        "title": ["", "Primary Title", "Secondary Title"],
                        "statusCode": 200,
                    },
                },
            },
        )

    _patch_httpx_transport(monkeypatch, handler)

    result = url_mod._try_firecrawl("https://example.com/list-title", "fc-test-key")
    assert result is not None
    _, meta = result
    assert meta["raw_title"] == "Primary Title"
    assert "title" not in meta["page_metadata"]
    assert meta["page_metadata"]["statusCode"] == 200


@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (500, {"success": False, "error": "Internal error"}),
        (200, {"success": False, "error": "Scrape failed"}),
        (200, {"success": True, "data": {"markdown": "   \n", "metadata": {}}}),
        (200, {"success": True, "data": None}),
    ],
)
def test_try_firecrawl_returns_none_on_error_or_empty(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    body: dict[str, Any],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=body)

    _patch_httpx_transport(monkeypatch, handler)

    assert url_mod._try_firecrawl("https://example.com/fail", "fc-test-key") is None


def test_url_adapter_extract_uses_firecrawl_v2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "markdown": "# Guide\n\nScraped through v2.",
                    "metadata": {
                        "title": "Guide Title",
                        "sourceURL": "https://example.com/guide",
                        "url": "https://example.com/guide",
                        "statusCode": 200,
                    },
                },
            },
        )

    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-placeholder")
    _patch_httpx_transport(monkeypatch, handler)

    items = list(URLAdapter().extract("https://example.com/guide"))
    assert len(items) == 1
    item = items[0]
    assert item.content == "# Guide\n\nScraped through v2."
    assert item.metadata["source_type"] == "url"
    assert item.metadata["source_url"] == "https://example.com/guide"
    assert item.metadata["final_url"] == "https://example.com/guide"
    assert item.metadata["extractor"] == "firecrawl"
    assert item.metadata["raw_title"] == "Guide Title"
    assert item.metadata["page_metadata"]["statusCode"] == 200
    assert len(captured) == 1
    assert str(captured[0].url) == "https://api.firecrawl.dev/v2/scrape"


def test_url_adapter_falls_back_when_firecrawl_v2_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if str(request.url) == "https://api.firecrawl.dev/v2/scrape":
            return httpx.Response(502, json={"success": False, "error": "upstream"})
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text=(
                "<html><title>Fallback</title>"
                "<body><p>Fallback body</p></body></html>"
            ),
        )

    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-placeholder")
    _patch_httpx_transport(monkeypatch, handler)
    monkeypatch.setattr(
        url_mod,
        "_try_trafilatura",
        lambda html, u: (
            "Fallback body",
            {"extractor": "trafilatura", "raw_title": "Fallback"},
        ),
    )

    items = list(URLAdapter().extract("https://example.com/fallback"))
    assert len(items) == 1
    assert items[0].content == "Fallback body"
    assert items[0].metadata["extractor"] == "trafilatura"
    assert seen_urls == [
        "https://api.firecrawl.dev/v2/scrape",
        "https://example.com/fallback",
    ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
