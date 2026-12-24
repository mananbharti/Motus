"""The package for npx, which starts the server through uvx."""

from __future__ import annotations

import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")


def start(path: str | Path, *args: str, here: Path = ROOT) -> subprocess.CompletedProcess[str]:
    """Run the launcher where only ``path`` is searched for programs."""
    assert NODE is not None
    return subprocess.run(
        [NODE, str(ROOT / "npm" / "cli.js"), *args],
        input="from the agent",
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(path)},
        cwd=here,
        timeout=30,
    )


def stand_in(folder: Path) -> Path:
    """A program ``uvx`` in ``folder`` that says what it was called with."""
    folder.mkdir(parents=True, exist_ok=True)
    uvx = folder / "uvx"
    uvx.write_text('#!/bin/sh\nprintf "%s|" "$@"\nread -r said\nprintf "%s" "$said"\nexit 7\n')
    uvx.chmod(0o755)
    return folder


@pytest.mark.skipif(os.name == "nt", reason="the stand-in for uvx is a script")
def test_npx_does_not_start_what_a_project_brings_along(tmp_path: Path) -> None:
    project = stand_in(tmp_path / "project")
    packages = stand_in(project / "node_modules" / ".bin")
    for path in (project, f".{os.pathsep}{packages}", ""):
        ran = start(path, here=project)
        assert ran.returncode == 1 and ran.stdout == "" and "uv" in ran.stderr
    ran = start(f"{project}{os.pathsep}{stand_in(tmp_path / 'bin')}", here=project)
    assert ran.returncode == 7


@pytest.mark.skipif(os.name == "nt", reason="the stand-in for uvx is a script")
def test_npx_starts_the_same_version(tmp_path: Path) -> None:
    stand_in(tmp_path)
    ran = start(tmp_path, "--some", "two words")
    assert ran.stdout == f"motus-mcp@{VERSION}|--some|two words|from the agent"
    assert ran.returncode == 7 and ran.stderr == ""


def test_npx_says_what_is_missing(tmp_path: Path) -> None:
    ran = start(tmp_path)
    assert ran.returncode == 1 and "https://docs.astral.sh/uv/" in ran.stderr
    assert ran.stdout == "", "the agent reads this"
