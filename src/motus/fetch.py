"""Videos from the web, fetched by yt-dlp: a program of its own, which MOTUS only starts.

Neither the address nor the folder that an agent works in can be trusted. So yt-dlp is looked for
only where programs are installed, it runs in a new folder of its own, where it finds no settings
but the user's, and it is stopped, with whatever it has started, once it takes too long or fills
the disk. A download is kept in MOTUS's cache until its index is deleted.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

from motus import errors
from motus.cache import private_folder

TIMEOUT_S = 1800
MOST_BYTES = 10 << 30  # of one download, all its files together
SPARE_BYTES = 1 << 30  # stays free on the disk
VIDEOS = (".mp4", ".mkv", ".webm", ".mov")
_NAME = re.compile(r"[0-9a-f]{16}")  # of a download's folder: a hash of its address


def installed(program: str) -> str | None:
    """Where ``program`` is on the PATH, leaving out the folder that MOTUS was started in and
    those of a project's npm packages: Windows and npm look there first, and in a project from a
    stranger anything can lie there under that name."""
    here = Path.cwd().resolve()
    # a batch file would read parts of an address as commands
    file = program if os.name != "nt" else f"{program}.exe"
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        folder = Path(entry)
        if not folder.is_absolute() or "node_modules" in folder.parts:
            continue
        if folder.resolve() == here:
            continue
        if (folder / file).is_file() and os.access(folder / file, os.X_OK):
            return str(folder / file)
    return None


def fetch(url: str, cache: Path) -> Path:
    """The video at ``url``, from ``cache`` if it was fetched before."""
    program = installed("yt-dlp")
    if program is None:
        raise errors.url_unsupported(url, "yt-dlp is not installed")
    folder = cache / "downloads" / hashlib.sha256(url.encode()).hexdigest()[:16]
    if (found := _video(folder)) is not None:
        return found
    private_folder(folder.parent)
    new = Path(tempfile.mkdtemp(dir=folder.parent, prefix=f".{folder.name}."))
    try:
        _run(_command(program, url, new), new, url)
        if _video(new) is None:
            raise errors.url_unsupported(url, _last_words(new))
        if folder.exists() and _video(folder) is None:
            shutil.rmtree(folder)  # what a download left that did not finish
        (new / LOG).unlink()
        with suppress(OSError):  # somebody else fetched it in the meantime
            new.rename(folder)
    finally:
        shutil.rmtree(new, ignore_errors=True)
    found = _video(folder)
    if found is None:
        raise errors.url_unsupported(url, "the download is gone")
    return found


def forget(video: Path, cache: Path) -> None:
    """Delete the download that ``video`` is, if it is one that MOTUS made. An agent named the
    path, which can have ``..`` in it: what counts is where it leads."""
    folder = video.parent.resolve()
    if folder.parent == (cache / "downloads").resolve() and _NAME.fullmatch(folder.name):
        shutil.rmtree(folder, ignore_errors=True)


def _video(folder: Path) -> Path | None:
    return next((p for p in sorted(folder.glob("video.*")) if p.suffix in VIDEOS), None)


def _command(program: str, url: str, folder: Path) -> list[str]:
    return [
        program,
        *("--paths", str(folder)),  # without it, settings in the current folder count
        *("--output", "video.%(ext)s"),
        "--no-playlist",
        *("--match-filters", "!is_live"),
        *("--max-filesize", str(MOST_BYTES)),
        *("--format", "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b"),
        *("--merge-output-format", "mp4"),
        *("--write-subs", "--write-auto-subs", "--sub-langs", "en.*,en", "--sub-format", "vtt"),
        "--no-progress",
        "--",
        url,
    ]


LOG = "yt-dlp.log"


def _run(command: list[str], folder: Path, url: str) -> None:
    """Run ``command`` in ``folder`` until it ends, or stop it when it goes too far."""
    end = time.monotonic() + TIMEOUT_S
    with (folder / LOG).open("wb") as log:
        # a file, not a pipe: a pipe would stay open for as long as anything it started
        running = subprocess.Popen(
            command,
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # so that all it starts can be stopped with it
        )
        why = None
        try:
            while why is None and running.poll() is None:
                if time.monotonic() > end:
                    why = f"stopped after {TIMEOUT_S // 60} minutes"
                elif _size(folder) > MOST_BYTES:
                    why = f"stopped at {MOST_BYTES >> 30} GB"
                elif shutil.disk_usage(folder).free < SPARE_BYTES:
                    why = "stopped: the disk is nearly full"
                else:
                    with suppress(subprocess.TimeoutExpired):
                        running.wait(0.5)
        finally:
            _stop(running)
    if why is not None:
        raise errors.url_unsupported(url, why)
    if running.returncode != 0:
        raise errors.url_unsupported(url, _last_words(folder))


def _stop(running: subprocess.Popen[bytes]) -> None:
    """End what yt-dlp has started, and yt-dlp itself unless it has ended already."""
    if sys.platform == "win32":
        if running.poll() is None:
            system = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
            kill = [str(system / "taskkill.exe"), "/F", "/T", "/PID", str(running.pid)]
            subprocess.run(kill, capture_output=True, check=False)
    else:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(running.pid, signal.SIGKILL)
    running.wait()


def _size(folder: Path) -> int:
    total = 0
    for p in folder.rglob("*"):
        with suppress(OSError):  # renamed or deleted just now
            total += p.lstat().st_size
    return total


def _last_words(folder: Path) -> str:
    """The end of yt-dlp's output. A site can have a say in it, so it is marked as a quote."""
    with (folder / LOG).open("rb") as log:
        log.seek(max(0, log.seek(0, os.SEEK_END) - 4000))
        lines = log.read().decode("utf-8", "replace").strip().splitlines()
    said = lines[-1] if lines else ""
    return f"yt-dlp ended with {json.dumps(said[:300], ensure_ascii=False)}"
