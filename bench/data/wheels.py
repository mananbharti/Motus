"""Wheels for one of the project's extras, as uv.lock pins them, fetched resumably.

uv restarts a dropped download from byte zero, so on a link that drops every few minutes the
larger wheels (ctranslate2 is tens of MB) never finish. This picks the wheels uv.lock pins for
an extra, for this interpreter and platform, skipping packages already installed at the pinned
version, and fetches them with the same resumable, hash-checked downloads as the datasets. Then
install without the network, e.g. for the ``asr`` extra:

    uv pip install --offline --no-index --find-links models/wheels faster-whisper
"""

from __future__ import annotations

import importlib.metadata
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from packaging.markers import Marker
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from bench.data.remote import download

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - the bench extra installs tomli on 3.10
    import tomli as tomllib

log = logging.getLogger("bench.data")

LOCK = Path(__file__).resolve().parents[2] / "uv.lock"


@dataclass(frozen=True)
class Wheel:
    name: str
    version: str
    url: str
    sha256: str
    size: int

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


def installed_versions() -> dict[str, str]:
    """Distributions installed in this interpreter, by canonical name."""
    out: dict[str, str] = {}
    for d in importlib.metadata.distributions():
        name = d.metadata["Name"]
        if name:
            out[canonicalize_name(name)] = d.version
    return out


def _applies(dep: dict[str, Any]) -> bool:
    marker = dep.get("marker")
    return marker is None or Marker(marker).evaluate({"extra": ""})


def _best_wheel(pkg: dict[str, Any], rank: dict[str, int]) -> Wheel:
    """The wheel whose most preferred tag ranks highest for this interpreter."""
    best: tuple[int, dict[str, Any]] | None = None
    for w in pkg.get("wheels", []):
        _, _, _, tags = parse_wheel_filename(w["url"].rsplit("/", 1)[-1])
        r = min((rank[str(t)] for t in tags if str(t) in rank), default=None)
        if r is not None and (best is None or r < best[0]):
            best = (r, w)
    if best is None:
        raise ValueError(
            f"{pkg['name']} {pkg['version']}: uv.lock has no wheel for this interpreter "
            f"({sys.implementation.name} {sys.version.split()[0]}, {sys.platform})"
        )
    w = best[1]
    algo, _, digest = str(w["hash"]).partition(":")
    if algo != "sha256":
        raise ValueError(f"{pkg['name']}: unsupported hash {algo!r} in uv.lock")
    return Wheel(canonicalize_name(pkg["name"]), str(pkg["version"]), w["url"], digest, w["size"])


def wheels_for_extra(
    extra: str, lock_path: Path = LOCK, installed: dict[str, str] | None = None
) -> list[Wheel]:
    """The wheels this interpreter lacks for the project's ``extra``, as uv.lock pins them.

    Walks the extra's dependencies (and their own, extras included) through uv.lock, keeping
    those whose markers hold here; a package installed at the pinned version is skipped (its
    dependencies are still walked).
    """
    lock = tomllib.loads(lock_path.read_text())
    by_name: dict[str, list[dict[str, Any]]] = {}
    for p in lock["package"]:
        by_name.setdefault(canonicalize_name(p["name"]), []).append(p)
    root = next(p for p in lock["package"] if p.get("source", {}).get("editable") == ".")
    if extra not in root.get("optional-dependencies", {}):
        raise ValueError(f"uv.lock has no extra {extra!r} for {root['name']}")
    have = installed_versions() if installed is None else installed
    rank = {str(t): i for i, t in enumerate(sys_tags())}

    out: dict[tuple[str, str], Wheel] = {}
    seen: set[tuple[str, str, tuple[str, ...]]] = set()
    todo = list(root["optional-dependencies"][extra])
    while todo:
        dep = todo.pop(0)
        if not _applies(dep):
            continue
        name = canonicalize_name(dep["name"])
        found = [p for p in by_name.get(name, []) if dep.get("version") in (None, p["version"])]
        if len(found) != 1:
            raise ValueError(f"uv.lock: {len(found)} entries match {dep}")
        pkg = found[0]
        extras = tuple(dep.get("extra", ()))
        if (name, pkg["version"], extras) in seen:
            continue
        seen.add((name, pkg["version"], extras))
        todo.extend(pkg.get("dependencies", []))
        for x in extras:
            todo.extend(pkg.get("optional-dependencies", {}).get(x, []))
        if "editable" in pkg.get("source", {}) or (name, pkg["version"]) in out:
            continue
        if name in have and Version(have[name]) == Version(pkg["version"]):
            continue
        out[(name, pkg["version"])] = _best_wheel(pkg, rank)
    return list(out.values())


def fetch_wheels(extra: str, dest: Path, lock_path: Path = LOCK) -> list[Path]:
    """Fetch the wheels :func:`wheels_for_extra` lists into ``dest``; returns their paths."""
    wanted = wheels_for_extra(extra, lock_path)
    total = sum(w.size for w in wanted)
    log.info("wheels %s: %d files, %.1f MB", extra, len(wanted), total / 1e6)
    paths = []
    for w in wanted:
        path = dest / w.filename
        download(w.url, path, sha256=w.sha256, size=w.size)
        log.info("wheels %s: %s verified (%.1f MB)", extra, w.filename, w.size / 1e6)
        paths.append(path)
    return paths
