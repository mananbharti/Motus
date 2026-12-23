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


def start(path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the launcher where only ``path`` is searched for programs."""
    assert NODE is not None
    return subprocess.run(
        [NODE, str(ROOT / "npm" / "cli.js"), *args],
        input="from the agent",
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(path)},
        timeout=30,
    )


@pytest.mark.skipif(os.name == "nt", reason="the stand-in for uvx is a script")
def test_npx_starts_the_same_version(tmp_path: Path) -> None:
    uvx = tmp_path / "uvx"
    uvx.write_text('#!/bin/sh\nprintf "%s|" "$@"\nread -r said\nprintf "%s" "$said"\nexit 7\n')
    uvx.chmod(0o755)
    ran = start(tmp_path, "--some", "two words")
    assert ran.stdout == f"motus-mcp@{VERSION}|--some|two words|from the agent"
    assert ran.returncode == 7 and ran.stderr == ""


def test_npx_says_what_is_missing(tmp_path: Path) -> None:
    ran = start(tmp_path)
    assert ran.returncode == 1 and "https://docs.astral.sh/uv/" in ran.stderr
    assert ran.stdout == "", "the agent reads this"
