"""The documentation points at things that are there."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest

from motus.server import HOW

ROOT = Path(__file__).resolve().parent.parent
HOME = "https://github.com/mananbharti/Motus"
RAW = "https://raw.githubusercontent.com/mananbharti/Motus/main/"
PAGES = [
    "README.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "bench/README.md",
    "bench/PROTOCOL.md",
    "docs/how-it-works.md",
    "npm/README.md",
]
LINK = re.compile(
    r"\]\(([^)\s]+)\)|\]\(<([^>]+)>\)|(?:href|src)=\"([^\"]+)\"|^\[[^\]]+\]: (\S+)$", re.M
)


def text(page: Path) -> str:
    """Without code, where brackets mean something else."""
    return re.sub(r"```.*?```|`[^`\n]*`", "", page.read_text(encoding="utf-8"), flags=re.S)


def anchors(page: Path) -> set[str]:
    """What GitHub calls the headings, and those named by hand."""
    found = set(re.findall(r'<a id="([^"]+)">', page.read_text(encoding="utf-8")))
    for heading in re.findall(r"^#+ (.+)$", text(page), re.M):
        found.add(re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-"))
    return found


def target(page: Path, link: str) -> tuple[Path, str] | None:
    """The file and heading that ``link`` on ``page`` means, or None if it isn't one of ours."""
    link, _, heading = link.partition("#")
    for start in (f"{HOME}/blob/main/", f"{HOME}/tree/main/", RAW):
        if link.startswith(start):
            return ROOT / link.removeprefix(start), heading
    if link == HOME:
        return ROOT / "README.md", heading
    if "://" in link or link.startswith("mailto:"):
        return None
    return ((page.parent / link).resolve() if link else page), heading


@pytest.mark.parametrize("name", PAGES)
def test_links_lead_somewhere(name: str) -> None:
    page = ROOT / name
    links = ["".join(found) for found in LINK.findall(text(page))]
    for link in links:
        if there := target(page, link):
            path, heading = there
            assert path.exists(), f"{name}: {link}"
            if heading and path.suffix == ".md":
                assert heading in anchors(path), f"{name}: {link}"


def test_the_readme_works_on_pypi_too() -> None:
    """PyPI shows it without the repository around it, so every link has to be a full address. So
    does the page of a release, which has the version's part of the changelog."""
    for name in ("README.md", "npm/README.md", "CHANGELOG.md"):
        for found in LINK.findall(text(ROOT / name)):
            link = "".join(found)
            assert link.startswith(("https://", "#")), f"{name}: {link}"


def test_the_hint_of_the_server_leads_to_the_readme() -> None:
    there = target(ROOT / "README.md", HOW)
    assert there == (ROOT / "README.md", "quick-start")
    assert there[1] in anchors(there[0])


def test_every_place_that_names_the_version_names_the_same() -> None:
    """The registry of MCP servers takes an entry only if the README on PyPI names it."""
    project = tomllib.loads(text(ROOT / "pyproject.toml"))["project"]
    entry = json.loads(text(ROOT / "server.json"))
    npm = json.loads(text(ROOT / "npm" / "package.json"))
    [package] = entry["packages"]
    assert (package["identifier"], package["version"]) == (project["name"], project["version"])
    assert entry["version"] == npm["version"]
    assert re.sub(r"-(a|b|rc)[a-z]*\.", r"\1", npm["version"]) == project["version"]
    assert entry["name"] == npm["mcpName"]
    assert f"<!-- mcp-name: {entry['name']} -->\n" in text(ROOT / "README.md")
    assert len(entry["title"]) <= 100 and len(entry["description"]) <= 100, "the registry's limit"
    source = "".join(text(p) for p in (ROOT / "src" / "motus").glob("*.py"))
    for setting in package["environmentVariables"]:
        assert f'"{setting["name"]}"' in source


def test_the_changelog_knows_this_version() -> None:
    """The release workflow takes its notes from there."""
    from motus import __version__

    log = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## {re.escape(__version__)} \(\d{{4}}-\d\d-\d\d\)$", log, re.M)
