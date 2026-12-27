"""RSS adapter tests.

Uses feedparser's ability to parse XML strings (pass the XML directly) so
we don't need real HTTP. The state-file behavior is tested with a tmp
state path injected per-test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from source_adapters.rss import RSSAdapter  # noqa: E402
from source_adapters import AdapterError  # noqa: E402


SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Sample Feed</title>
    <link>https://example.com</link>
    <description>A sample feed for tests.</description>
    <item>
      <title>First entry</title>
      <link>https://example.com/1</link>
      <guid>entry-1</guid>
      <description>This is the body of the first entry. It is long enough to be a real piece of content with multiple sentences for the classifier downstream.</description>
      <pubDate>Mon, 13 May 2026 12:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Second entry</title>
      <link>https://example.com/2</link>
      <guid>entry-2</guid>
      <description>Different body content for the second entry, also long enough to clear the classifier confidence floor.</description>
      <pubDate>Tue, 14 May 2026 12:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Empty body entry</title>
      <link>https://example.com/3</link>
      <guid>entry-3</guid>
      <description></description>
      <pubDate>Wed, 15 May 2026 12:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""


MALFORMED_FEED = "this is not XML and never will be"


def _stub_feedparser_result(feed_xml: str, status: int = 200, etag: str | None = None, modified: str | None = None):
    """Build a feedparser parse result object from a raw XML string.
    We use feedparser itself to parse, then patch the http-fetch path."""
    import feedparser
    return feedparser.parse(feed_xml)


def _make_304_result():
    """A 304 response: feedparser sets status=304 and no entries."""
    class FakeFeedParserDict(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as e:
                raise AttributeError(name) from e

    return FakeFeedParserDict(
        bozo=False, status=304, entries=[], feed=FakeFeedParserDict(title=""),
        etag=None, modified=None,
    )


# ---------------------------------------------------------------------------
# Yield behavior
# ---------------------------------------------------------------------------


def test_extract_yields_items_per_entry(tmp_path: Path):
    state_file = tmp_path / "feed_state.json"
    adapter = RSSAdapter(state_path=state_file)

    with patch("feedparser.parse", return_value=_stub_feedparser_result(SAMPLE_RSS)):
        items = list(adapter.extract("https://example.com/feed.xml"))

    # 3 entries in feed, one has empty body → 2 items yielded
    assert len(items) == 2
    titles = {it.metadata["raw_title"] for it in items}
    assert "First entry" in titles
    assert "Second entry" in titles
    # All carry source_type=rss and feed_url
    for it in items:
        assert it.metadata["source_type"] == "rss"
        assert it.metadata["feed_url"] == "https://example.com/feed.xml"
        assert it.metadata["rss_entry_id"]


def test_state_file_persists_entry_ids(tmp_path: Path):
    state_file = tmp_path / "feed_state.json"
    adapter = RSSAdapter(state_path=state_file)
    with patch("feedparser.parse", return_value=_stub_feedparser_result(SAMPLE_RSS)):
        list(adapter.extract("https://example.com/feed.xml"))
    state = json.loads(state_file.read_text())
    feed_state = state["https://example.com/feed.xml"]
    # Yielded entries are tracked; empty-body entries are NOT marked seen so
    # they re-check on next poll (cheap, no classifier call) and pick up
    # content if it lands later.
    assert "entry-1" in feed_state["seen_ids"]
    assert "entry-2" in feed_state["seen_ids"]
    assert "entry-3" not in feed_state["seen_ids"]


def test_empty_entry_picked_up_when_content_arrives(tmp_path: Path):
    """Regression: an entry with empty body on first poll, then a body on
    the next poll, must be yielded (not permanently skipped)."""
    state_file = tmp_path / "feed_state.json"
    adapter = RSSAdapter(state_path=state_file)

    empty_first = """<?xml version="1.0"?><rss version="2.0"><channel>
        <title>x</title><link>https://example.com</link><description>x</description>
        <item>
          <title>Will-fill-later</title>
          <link>https://example.com/late</link>
          <guid>late-id</guid>
          <description></description>
        </item>
      </channel></rss>"""
    with patch("feedparser.parse", return_value=_stub_feedparser_result(empty_first)):
        first = list(adapter.extract("https://example.com/feed.xml"))
    assert first == []

    filled_later = """<?xml version="1.0"?><rss version="2.0"><channel>
        <title>x</title><link>https://example.com</link><description>x</description>
        <item>
          <title>Will-fill-later</title>
          <link>https://example.com/late</link>
          <guid>late-id</guid>
          <description>Body finally arrived, well above the classifier floor.</description>
        </item>
      </channel></rss>"""
    with patch("feedparser.parse", return_value=_stub_feedparser_result(filled_later)):
        second = list(adapter.extract("https://example.com/feed.xml"))
    assert len(second) == 1
    assert second[0].metadata["rss_entry_id"] == "late-id"


def test_repoll_yields_zero_when_entries_unchanged(tmp_path: Path):
    state_file = tmp_path / "feed_state.json"
    adapter = RSSAdapter(state_path=state_file)
    with patch("feedparser.parse", return_value=_stub_feedparser_result(SAMPLE_RSS)):
        first = list(adapter.extract("https://example.com/feed.xml"))
    assert len(first) == 2

    # Second poll: same feed, all entries now in seen_ids
    with patch("feedparser.parse", return_value=_stub_feedparser_result(SAMPLE_RSS)):
        second = list(adapter.extract("https://example.com/feed.xml"))
    assert second == []


def test_304_not_modified_yields_nothing(tmp_path: Path):
    state_file = tmp_path / "feed_state.json"
    # Seed prior state so 304 makes sense
    state_file.write_text(json.dumps({
        "https://example.com/feed.xml": {
            "etag": "\"abc\"", "modified": "Mon, 13 May 2026 12:00:00 GMT",
            "seen_ids": ["entry-1", "entry-2"], "last_polled": 0,
        }
    }))
    adapter = RSSAdapter(state_path=state_file)
    with patch("feedparser.parse", return_value=_make_304_result()):
        items = list(adapter.extract("https://example.com/feed.xml"))
    assert items == []
    # State preserved
    state = json.loads(state_file.read_text())
    assert state["https://example.com/feed.xml"]["etag"] == "\"abc\""


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------


def test_malformed_feed_raises_adapter_error(tmp_path: Path):
    state_file = tmp_path / "feed_state.json"
    adapter = RSSAdapter(state_path=state_file)
    # feedparser parses MALFORMED_FEED and produces bozo=True, no entries
    with patch("feedparser.parse", return_value=_stub_feedparser_result(MALFORMED_FEED)):
        with pytest.raises(AdapterError):
            list(adapter.extract("https://example.com/bad"))


def test_non_url_source_raises_adapter_error(tmp_path: Path):
    adapter = RSSAdapter(state_path=tmp_path / "s.json")
    with pytest.raises(AdapterError):
        list(adapter.extract("not-a-url"))


# ---------------------------------------------------------------------------
# Caps
# ---------------------------------------------------------------------------


def test_poll_cap_limits_yielded(tmp_path: Path, monkeypatch):
    """Synthesize a feed with 100 entries and assert MAX_ENTRIES_PER_POLL caps output."""
    from source_adapters import rss as rss_mod

    big_items = "".join(
        f"""<item>
          <title>Entry {i}</title>
          <link>https://example.com/{i}</link>
          <guid>e-{i}</guid>
          <description>Body of entry {i} containing enough text to clear the classifier confidence floor and not be empty.</description>
        </item>"""
        for i in range(100)
    )
    big_feed = f"""<?xml version="1.0"?><rss version="2.0"><channel>
        <title>Big</title><link>https://example.com</link><description>x</description>
        {big_items}
      </channel></rss>"""

    state_file = tmp_path / "feed_state.json"
    adapter = rss_mod.RSSAdapter(state_path=state_file)
    with patch("feedparser.parse", return_value=_stub_feedparser_result(big_feed)):
        items = list(adapter.extract("https://example.com/big.xml"))
    assert len(items) == rss_mod.MAX_ENTRIES_PER_POLL


def test_cap_hit_preserves_prior_validators(tmp_path: Path):
    """Regression: when MAX_ENTRIES_PER_POLL is hit, the prior etag/modified
    MUST be preserved. Otherwise the next conditional GET returns 304 and
    the deferred entries are permanently lost."""
    from source_adapters import rss as rss_mod

    # Seed prior state with validators.
    state_file = tmp_path / "feed_state.json"
    state_file.write_text(json.dumps({
        "https://example.com/big.xml": {
            "etag": "\"old-etag\"",
            "modified": "Mon, 12 May 2026 12:00:00 GMT",
            "seen_ids": [],
            "last_polled": 0,
        }
    }))

    big_items = "".join(
        f"""<item>
          <title>Entry {i}</title>
          <link>https://example.com/{i}</link>
          <guid>cap-e-{i}</guid>
          <description>Body of entry {i} long enough for the classifier floor.</description>
        </item>"""
        for i in range(rss_mod.MAX_ENTRIES_PER_POLL * 2)
    )
    big_feed = f"""<?xml version="1.0"?><rss version="2.0"><channel>
        <title>x</title><link>https://example.com</link><description>x</description>
        {big_items}
      </channel></rss>"""

    # Patch the feedparser result to include a NEW etag — the bug would be
    # advancing to this etag despite the cap hit.
    import feedparser
    result = feedparser.parse(big_feed)
    result["etag"] = "\"new-etag-from-server\""
    result["modified"] = "Tue, 13 May 2026 12:00:00 GMT"

    adapter = rss_mod.RSSAdapter(state_path=state_file)
    with patch("feedparser.parse", return_value=result):
        list(adapter.extract("https://example.com/big.xml"))

    state = json.loads(state_file.read_text())["https://example.com/big.xml"]
    assert state["etag"] == "\"old-etag\"", (
        "cap-hit poll must preserve prior etag so next poll re-fetches"
    )
    assert state["modified"] == "Mon, 12 May 2026 12:00:00 GMT"


def test_no_cap_advances_validators(tmp_path: Path):
    """Complementary: when the cap is NOT hit, server-provided validators
    must replace the prior ones."""
    state_file = tmp_path / "feed_state.json"
    state_file.write_text(json.dumps({
        "https://example.com/feed.xml": {
            "etag": "\"old\"", "modified": "old", "seen_ids": [], "last_polled": 0,
        }
    }))
    import feedparser
    result = feedparser.parse(SAMPLE_RSS)
    result["etag"] = "\"new\""
    result["modified"] = "new"

    adapter = RSSAdapter(state_path=state_file)
    with patch("feedparser.parse", return_value=result):
        list(adapter.extract("https://example.com/feed.xml"))
    state = json.loads(state_file.read_text())["https://example.com/feed.xml"]
    assert state["etag"] == "\"new\""
    assert state["modified"] == "new"


def test_state_lock_file_created(tmp_path: Path):
    """Smoke test: a sibling .lock file accompanies the state file. The lock
    primitive itself is fcntl.flock which is OS-tested; we just verify the
    integration wires it through."""
    state_file = tmp_path / "feed_state.json"
    adapter = RSSAdapter(state_path=state_file)
    with patch("feedparser.parse", return_value=_stub_feedparser_result(SAMPLE_RSS)):
        list(adapter.extract("https://example.com/feed.xml"))
    assert (tmp_path / "feed_state.json.lock").exists()


def test_fifo_does_not_replay_stable_feed(tmp_path: Path):
    """Regression: a stable feed with N entries (N > MAX_ENTRIES_PER_POLL but
    <= STATE_KEEP_IDS) must NOT replay early entries after seen_ids fills up.
    With STATE_KEEP_IDS=200 and MAX=25, an 80-entry stable feed drains in
    polls 1-4 and pollers 5+ yield zero (validators short-circuit to 304 once
    cap stops being hit; even without 304, no entry should re-yield)."""
    from source_adapters import rss as rss_mod

    n_entries = 80
    items_xml = "".join(
        f"""<item>
          <title>e{i}</title>
          <link>https://example.com/{i}</link>
          <guid>fifo-{i}</guid>
          <description>Body of entry {i} long enough for the classifier floor.</description>
        </item>"""
        for i in range(n_entries)
    )
    feed_xml = f"""<?xml version="1.0"?><rss version="2.0"><channel>
        <title>x</title><link>https://example.com</link><description>x</description>
        {items_xml}
      </channel></rss>"""

    state_file = tmp_path / "feed_state.json"
    adapter = rss_mod.RSSAdapter(state_path=state_file)

    seen_globally: set[str] = set()
    for poll in range(6):
        with patch("feedparser.parse", return_value=_stub_feedparser_result(feed_xml)):
            items = list(adapter.extract("https://example.com/fifo.xml"))
        ids = {it.metadata["rss_entry_id"] for it in items}
        overlap = ids & seen_globally
        assert not overlap, f"poll {poll}: entries replayed: {overlap}"
        seen_globally |= ids

    # All 80 unique entries must have been yielded exactly once across the polls.
    assert len(seen_globally) == n_entries


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
