"""Where MOTUS keeps what it has worked out and downloaded: ``$MOTUS_CACHE``, else
``$XDG_CACHE_HOME/motus``, else ``~/.cache/motus``.

It holds frames and speech of private videos, so its folders are for the user alone. A folder
that the user names in ``$MOTUS_CACHE`` keeps the rights it has.
"""

from __future__ import annotations

import os
from contextlib import suppress
from pathlib import Path


def _default() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "motus"


def cache_root(cache: str | Path | None = None) -> Path:
    named = cache if cache is not None else os.environ.get("MOTUS_CACHE")
    return (Path(named).expanduser() if named else _default()).absolute()


def private_folder(folder: Path) -> Path:
    """Make ``folder``, and those above it that are missing, for this user alone."""
    for p in reversed([p for p in (folder, *folder.parents) if not p.exists()]):
        p.mkdir(mode=0o700, exist_ok=True)
    ours = _default().absolute()
    if os.name == "posix" and ours in folder.parents and ours.stat().st_mode & 0o077:
        with suppress(OSError):  # as versions before 0.1.0a2 made it
            ours.chmod(0o700)
    return folder
