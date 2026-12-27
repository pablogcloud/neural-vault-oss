"""The public diagrams and donation link must agree with their sources."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bin"))
from vault_agents.routing import analyze  # noqa: E402


def test_readme_support_and_illustrations():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").strip()
    funding = yaml.safe_load((ROOT / ".github/FUNDING.yml").read_text(encoding="utf-8"))
    handle = funding["ko_fi"]
    assert re.fullmatch(r"[a-zA-Z0-9_]+", handle)
    assert readme.endswith(f"[![Donate on Ko-fi](docs/assets/donate.svg)](https://ko-fi.com/{handle})")
    for name in ("memory-flow", "deployment", "routing-example", "retrieval", "donate"):
        path = f"docs/assets/{name}.svg"
        assert f"]({path})" in readme
        root = ET.parse(ROOT / path).getroot()
        assert root.get("viewBox") and root.findtext("{*}title")
        assert root.find(".//{*}script") is None
        assert all(not key.endswith("href") for node in root.iter() for key in node.attrib)


def test_routing_illustration_matches_real_engine():
    guide = (ROOT / "docs/agent-router-bundle.md").read_text(encoding="utf-8")
    sample = json.loads(re.search(r"```json\n(.*?)\n```", guide, re.S)[1])
    for plan in sample["plans"]:
        for field in ("promos", "observedAt", "windows"):
            plan.pop(field, None)
    routes = analyze(sample)["routes"]
    labels = Counter(node.text for node in ET.parse(ROOT / "docs/assets/routing-example.svg").iter()
                     if node.tag.endswith("}text"))
    prices = Counter()
    for task, winner in (("normal", "standard"), ("complex", "deep")):
        route = routes[task]
        assert route["winner"]["model"] == winner
        assert labels[winner.title()] >= 2
        assert labels[f'Min. {route["qualityFloor"]:.1f}']
        for row in route["candidates"]:
            prices[f'Est. ${row["costUsd"]:.3f} / task'] += 1
            assert labels[f'{row["quality"]:.2f}'.rstrip("0").rstrip(".")]
    assert prices == Counter({k: v for k, v in labels.items() if k.startswith("Est. ")})
