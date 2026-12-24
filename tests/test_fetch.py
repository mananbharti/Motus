"""Videos from the web, with a script in the place of yt-dlp: where it is looked for, how it is
stopped, and what is left behind."""

from __future__ import annotations

import os
import shutil
import stat
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from motus import fetch
from motus.errors import MotusError

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in for yt-dlp is a script")

URL = "https://videos.example/talk?id=1"
CHILD = "import subprocess, pathlib\nc = subprocess.Popen(['sleep', '60'])\n"
CHILD += "pathlib.Path({pid!r}).write_text(str(c.pid))\n"


@pytest.fixture
def ytdlp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Path]:
    """Puts a script with this body on the PATH as yt-dlp."""

    def put(body: str, folder: Path = tmp_path / "bin") -> Path:
        folder.mkdir(exist_ok=True)
        exe = folder / "yt-dlp"
        exe.write_text(f"#!{sys.executable} -I\nimport os, sys, time\n{body}\n")
        exe.chmod(0o755)
        monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.defpath}")
        return exe

    return put


def why(cache: Path) -> str:
    """What a download that fails says, after making sure that nothing is left of it."""
    with pytest.raises(MotusError) as e:
        fetch.fetch(URL, cache)
    assert e.value.code == "url_unsupported" and not list((cache / "downloads").glob("*"))
    return e.value.message


def ended(pid: Path) -> bool:
    for _ in range(40):
        try:
            os.kill(int(pid.read_text()), 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_a_download_has_a_folder_of_its_own(ytdlp: Callable[[str], Path], tmp_path: Path) -> None:
    told, pid = tmp_path / "told", tmp_path / "pid"
    ytdlp(
        CHILD.format(pid=str(pid))
        + f"open({str(told)!r}, 'w').write('\\n'.join([os.getcwd(), *sys.argv[1:]]))\n"
        "open('video.mp4', 'w').write('film')\nprint('done')"
    )
    video = fetch.fetch(URL, tmp_path / "cache")
    here, *args = told.read_text().split("\n")
    assert video.read_text() == "film" and [p.name for p in video.parent.iterdir()] == [video.name]
    assert Path(here).parent == video.parent.parent and Path(here) != Path.cwd()
    assert args[args.index("--paths") + 1] == here  # settings in a folder count without this
    assert args[-2:] == ["--", URL]
    assert ended(pid)
    if os.name != "nt":
        assert stat.S_IMODE(video.parent.stat().st_mode) == 0o700
    told.unlink()
    assert fetch.fetch(URL, tmp_path / "cache") == video and not told.exists()
    fetch.forget(video, tmp_path / "cache")
    assert not video.parent.exists()


def test_only_what_was_downloaded_is_deleted(tmp_path: Path) -> None:
    downloads = tmp_path / "downloads"
    got, mine = downloads / "0123456789abcdef", downloads / "mine"
    videos = [f / "video.mp4" for f in (got, mine, tmp_path)]
    for v in videos:
        v.parent.mkdir(parents=True, exist_ok=True)
        v.write_text("film")
    for path in (downloads / "..", got / "..", got / ".." / "..", mine, tmp_path):
        fetch.forget(path / "video.mp4", tmp_path)
        assert all(v.exists() for v in videos)
    fetch.forget(mine / ".." / got.name / "video.mp4", tmp_path)  # another way to the same
    assert [v.exists() for v in videos] == [False, True, True]


def test_a_project_does_not_bring_its_own(
    ytdlp: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, ran = tmp_path / "project", tmp_path / "ran"
    planted = ytdlp(f"open({str(ran)!r}, 'w')", project)
    modules = project / "node_modules" / ".bin"
    modules.mkdir(parents=True)
    shutil.copy(planted, modules)
    monkeypatch.chdir(project)
    for path in (str(project), ".", "", str(modules), "node_modules/.bin"):
        monkeypatch.setenv("PATH", path)
        assert fetch.installed("yt-dlp") is None
    monkeypatch.setenv("PATH", f"{project}{os.pathsep}.")
    assert "not installed" in why(tmp_path / "cache") and not ran.exists()


def test_what_a_failure_says(ytdlp: Callable[[str], Path], tmp_path: Path) -> None:
    pid = tmp_path / "pid"
    ytdlp(
        CHILD.format(pid=str(pid))
        + "open('video.mp4.part', 'w').write('half')\n"
        + "print('one')\nprint('ERROR: \"gone\" ' + 'x' * 2000)\nsys.exit(1)"
    )
    said = why(tmp_path / "cache")
    assert 'yt-dlp ended with "ERROR: \\"gone\\" xxx' in said and len(said) < 500
    assert ended(pid)
    ytdlp("print('nothing to do')")  # as for a live stream, which is left out
    assert "nothing to do" in why(tmp_path / "cache")


@pytest.mark.parametrize(
    ("name", "limit", "said"),
    [("TIMEOUT_S", 1, "minutes"), ("MOST_BYTES", 5000, "stopped at")],
)
def test_a_download_that_goes_too_far(
    name: str,
    limit: int,
    said: str,
    ytdlp: Callable[[str], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid = tmp_path / "pid"
    size = 1000 if name == "TIMEOUT_S" else 9000
    ytdlp(CHILD.format(pid=str(pid)) + f"open('v', 'w').write('x' * {size})\ntime.sleep(60)")
    monkeypatch.setattr(fetch, name, limit)
    start = time.monotonic()
    assert said in why(tmp_path / "cache") and time.monotonic() - start < 20
    assert ended(pid)


def test_a_download_leaves_room_on_the_disk(
    ytdlp: Callable[[str], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ytdlp("time.sleep(60)")
    monkeypatch.setattr(fetch, "SPARE_BYTES", 1 << 62)
    assert "disk is nearly full" in why(tmp_path / "cache")
