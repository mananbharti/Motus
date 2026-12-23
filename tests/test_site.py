"""The website: its reader of video files and its copy of the picker agree with the tool, the
waitlist's requests do what the page promises, and the page shows only what was measured."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import av
import numpy as np
import pytest

from motus.allocator import uniform
from motus.packets import read_tier0
from motus.scout import Scout, allocate_scout
from motus.tokens import VENDORS

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
PUBLIC = SITE / "public"
PAGE = (PUBLIC / "index.html").read_text()
FILM = json.loads((PUBLIC / "film" / "data.json").read_text())
TEXT = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", PAGE))

node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def probe(*args: str | Path) -> list[dict]:
    ran = subprocess.run(
        ["node", str(ROOT / "tests" / "site" / "probe.mjs"), *map(str, args)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(ran.stdout)


def copied(source: Path, to: Path, **options: str) -> Path:
    """The same packets in another container."""
    with av.open(str(source)) as i, av.open(str(to), "w", options=options) as o:
        video = i.streams.video[0]
        out = o.add_stream_from_template(video)
        for packet in i.demux(video):
            if packet.dts is not None:
                packet.stream = out
                o.mux(packet)
    return to


# --- reading files ---------------------------------------------------------------------------


@node
def test_the_page_reads_the_same_sizes_as_the_tool(
    clip: Callable[[str], Path], tmp_path: Path
) -> None:
    files = [clip(k) for k in ("h264_mp4", "hevc_mp4", "mpeg4_mp4", "vp9_webm", "av1_mp4")]
    h264, vp9 = files[0], files[3]
    files += [
        copied(h264, tmp_path / "whole.mov"),
        copied(h264, tmp_path / "pieces.mp4", movflags="frag_keyframe+empty_moov"),
        copied(h264, tmp_path / "sound-first.mkv"),
        copied(vp9, tmp_path / "live.webm", live="1"),
    ]
    for file, page in zip(files, probe("sizes", *files), strict=True):
        tool = read_tier0(file, audio=False).video
        t = np.array(page["t"])
        assert t.size == tool.t.size, file.name
        assert np.allclose(t - t[0], tool.t - tool.t[0], atol=2e-3), file.name
        assert page["bytes"] == tool.size.tolist(), file.name
        assert page["key"] == tool.key.astype(int).tolist(), file.name


@node
def test_the_page_says_what_it_cannot_read(tmp_path: Path) -> None:
    words = tmp_path / "words.mp4"
    words.write_text("not a video\n" * 100)
    empty = tmp_path / "empty.webm"
    empty.write_bytes(b"")
    for answer in probe("sizes", words, empty):
        assert "can't read" in answer["error"] or "isn't a file" in answer["error"]


# --- choosing frames -------------------------------------------------------------------------


def _film(seed: int, seconds: float, fps: float, every: int) -> dict:
    """Times, sizes and keyframes of a made-up video with a few sudden changes."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fps)
    t = np.arange(n) / fps
    size = rng.integers(40, 90, n).astype(float)
    for at in rng.integers(0, n, max(2, int(seconds / 9))):
        size[at : at + 2] += rng.integers(2_000, 40_000)
    key = np.arange(n) % every == 0
    size[key] = rng.integers(18_000, 30_000, key.sum())
    return {"t": t, "size": size, "key": key}


@node
def test_the_page_chooses_as_the_tool_does(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    small = rng.integers(0, 256, (7, 9, 16, 3)).repeat(4, 1).repeat(4, 2).astype(np.uint8)
    small[3] = 9  # one is blank
    stamps = [base64.b64encode(x.tobytes()).decode() for x in small]
    films = [_film(1, 60, 30, 250), _film(2, 600, 10, 100), _film(3, 0.4, 25, 5)]
    films += [_film(4, 45, 24, 1), _film(5, 2400, 5, 60)]
    cases, expected = [], []
    for film in films:
        for n in (4, 8, 16, 32):
            looked: list[int] = []

            def look(frames: np.ndarray, looked: list[int] = looked) -> np.ndarray:
                looked[:] = frames.tolist()
                return small[frames % len(small)]

            t, size, key = film["t"], film["size"], film["key"]
            sent = allocate_scout(t, np.zeros(t.size), size, key, n, look, scout=Scout())
            expected.append((list(looked), [f.index for f in sent.frames], uniform(t, n).tolist()))
            case = {"t": t.tolist(), "bytes": size.tolist(), "key": key.astype(int).tolist()}
            cases.append({**case, "n": n, "thumbs": stamps, "w": 64, "h": 36})
    given = tmp_path / "cases.json"
    given.write_text(json.dumps(cases))
    for case, page, (looked_at, picked, even) in zip(
        cases, probe("picks", given), expected, strict=True
    ):
        what = f"{len(case['t'])} frames, {case['n']} to send"
        if looked_at:  # the tool sends a video with fewer frames than asked for as it is
            assert page["listed"] == looked_at, what
        assert page["picked"] == picked, what
        assert page["even"] == even, what
        assert page["tokens"] == VENDORS["claude"].tokens(320, 180)


# --- the waitlist, and the rules of the challenge --------------------------------------------


@node
@pytest.mark.parametrize("what", ["worker", "challenge"])
def test_what_runs_behind_the_page(what: str) -> None:
    ran = subprocess.run(
        ["node", "--test", str(ROOT / "tests" / "site" / f"{what}.test.mjs")],
        capture_output=True,
        text=True,
    )
    assert ran.returncode == 0, ran.stdout


# --- the challenge ---------------------------------------------------------------------------

CHALLENGE = json.loads((PUBLIC / "film" / "challenge.json").read_text())


def _caught(film: dict, times: list[float]) -> int:
    """The page's rules, written once more: judge() in site/public/js/challenge.js."""
    fps, n = film["fps"], len(film["bytes"])
    looks = [min(n - 1, max(0, int(t * fps + 0.02))) / fps for t in sorted(times)]
    if max(np.diff([0, *looks, n / fps])) > CHALLENGE["steps"] * n / fps / CHALLENGE["n"] + 1 / fps:
        return 0
    return sum(any(a <= t <= b for t in looks) for a, b in film["events"])


@node
def test_the_ranking_of_the_challenge_is_counted() -> None:
    films = CHALLENGE["films"]
    events = sum(len(f["events"]) for f in films)
    part = PAGE[PAGE.index('id="developers"') :].split("</section>")[0]
    said = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", part))
    assert f"on {len(films)} recordings that hide {events} short events" in said
    shown = {
        name: (int(count), float(wide))
        for name, wide, count in re.findall(
            r'value="(\w+)".*?width="([\d.]+)%".*?<b>(\d+)</b></button>', part
        )
    }
    assert shown.keys() == {"best", "motus", "sizes", "even"}
    for name, (count, wide) in shown.items():
        assert sum(_caught(f, f[name]) for f in films) == count, name
        assert abs(100 * count / events - wide) < 0.06, name
    assert f"<b>{shown['motus'][0]}</b> <span>of {events} events caught by" in part
    for name in ("best", "even"):  # what their code picks today, by the judge that people run
        judge = ["node", str(SITE / "judge.mjs"), str(PUBLIC / "pickers" / f"{name}.js")]
        ran = subprocess.run([*judge, "--picks"], capture_output=True, text=True, check=True)
        for film, times in zip(films, json.loads(ran.stdout), strict=True):
            assert np.allclose(film[name], times, atol=1e-3), name
        ran = subprocess.run(judge, capture_output=True, text=True, check=True)
        assert ran.stdout.splitlines()[-1].startswith(f"{shown[name][0]} of {events} events")


@pytest.mark.skipif(not (ROOT / "data" / "screens" / "dev.json").exists(), reason="needs the data")
def test_the_challenge_holds_what_the_benchmark_made() -> None:
    made = json.loads((ROOT / "data" / "screens" / "dev.json").read_text())
    known = {(r["kind"], r["minutes"]): r for r in made}
    assert len(known) == len(CHALLENGE["films"]) == len(made)
    for film in CHALLENGE["films"]:
        record = known[film["kind"], film["minutes"]]
        assert film["fps"] == record["fps"]
        assert len(film["bytes"]) == record["fps"] * record["minutes"] * 60


def test_the_flaw_that_the_page_admits(clip: Callable[[str], Path]) -> None:
    video = read_tier0(clip("av1_mp4"), audio=False).video
    assert f"that was {video.hidden.sum()} of {video.hidden.size} frames" in TEXT


# --- what the page says ----------------------------------------------------------------------


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def test_measured_numbers_are_those_of_the_benchmark() -> None:
    subprocess.run([sys.executable, str(SITE / "measured.py"), "--check"], check=True)


def test_the_film_shows_what_happened() -> None:
    sizes, fps = np.array(FILM["bytes"]), FILM["fps"]
    assert FILM["frames"] == sizes.size == 3600 and "3,600 frames" in TEXT
    assert FILM["caught"]["motus"] and not FILM["caught"]["even"]
    assert f"{len(FILM['looked'])} quick looks" in TEXT
    assert f"{FILM['tokens']['motus']} tokens with Claude" in TEXT
    assert f"{FILM['tokens']['all']:,}" in TEXT
    plain = np.setdiff1d(np.arange(sizes.size), FILM["keys"])
    assert f"about {np.median(sizes[plain]):.0f} bytes" in TEXT
    script = (PUBLIC / "js" / "main.js").read_text()
    error = slice(*(round(x * fps) for x in FILM["error"]))
    two = int(np.sort(sizes[error.start - 1 : error.stop])[-2:].sum())
    assert f"The error: {two:,} bytes in two frames" in script
    assert f"{two // 10_000 * 10_000:,}" in TEXT
    for frames, where in ((FILM["even"], 'id="even"'), (FILM["motus"], 'id="sheet"')):
        part = PAGE[PAGE.index(where) :].split("</section>")[0]
        shown = re.findall(r"<figcaption>([\d:]+)</figcaption>", part)
        assert shown == [_clock(i / fps) for i in frames]
    called = re.findall(r"t=([\d.]+) s", PAGE)
    assert [float(x) for x in called] == [round(i / fps, 3) for i in FILM["motus"]]


def test_the_page_needs_nothing_from_elsewhere_and_nothing_inline() -> None:
    for page in ("index.html", "404.html"):
        html = (PUBLIC / page).read_text()
        assert " style=" not in html and "<style" not in html  # _headers forbids both
        assert not re.search(r"<script(?![^>]* src=)", html)
        assert not re.search(r"\son\w+=", html)
        for name in re.findall(r'(?:src|href)="([^"#:]+)"', html):
            path = PUBLIC / name.lstrip("/")
            assert path.is_file() or name == "/", name
        ids = re.findall(r'\sid="([^"]+)"', html)
        assert len(ids) == len(set(ids))
        assert {x[1:] for x in re.findall(r'href="(#[^"]+)"', html)} <= set(ids)
    for script in (PUBLIC / "js").glob("*.js"):
        for name in re.findall(r'(?:from|import)\s*\(?"(\./[^"]+)"', script.read_text()):
            assert (script.parent / name).is_file(), name
    assert "http" not in re.sub(r"http://www\.w3\.org\S*", "", (PUBLIC / "style.css").read_text())


def test_the_page_can_be_told_its_address() -> None:
    sys.path.insert(0, str(SITE))
    try:
        import address
    finally:
        sys.path.remove(str(SITE))
    once = address.place(PAGE, "https://motus.example")
    assert '<meta property="og:image" content="https://motus.example/card.jpg">' in once
    assert address.place(once, "https://motus.example") == once
    with pytest.raises(SystemExit):
        address.place(PAGE, "http://motus.example/page")
