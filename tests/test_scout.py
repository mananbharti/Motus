"""Shortlist, look, spread: are brief things found, and is time still covered?"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from PIL import Image, ImageDraw

from motus.errors import MotusError
from motus.index import index_video, load_index
from motus.pipeline import choose
from motus.scout import (
    SIDE,
    Scout,
    allocate_scout,
    around,
    bursts,
    difference,
    shortlist,
    spread,
    stir,
)
from motus.transcript import Cue, Transcript

Clip = Callable[[str], Path]

FPS = 10
T = np.arange(0, 120, 1 / FPS)
KEY = np.arange(T.size) % 100 == 0  # a keyframe every ten seconds


def sizes(*changes: tuple[float, float]) -> np.ndarray:
    """A quiet stream with large keyframes, and extra data at (time, amount)."""
    s = np.where(KEY, 20_000.0, 100.0 + 5 * np.sin(np.arange(T.size)))
    for at, amount in changes:
        s[round(at * FPS)] += amount
    return s


def test_bursts_are_found_in_order_of_size_and_keyframes_are_not_bursts() -> None:
    size = sizes((33.0, 900), (33.1, 600), (33.2, 400), (71.5, 5000))
    found = bursts(T, size, KEY)
    assert [round(b.peak) for b in found] == [71 if found[0].peak < 71.5 else 72, 33]
    assert found[0].size > found[1].size > 2
    assert 33.2 <= found[1].after <= 33.7  # once all three packets are in
    assert 71.5 <= found[0].after <= 72.1
    assert bursts(T, sizes(), KEY) == []
    assert bursts(T, size, np.ones(T.size, dtype=bool)) == []  # nothing but keyframes


def test_only_what_no_keyframe_shows_costs_a_look_of_its_own() -> None:
    # A stays from 33 to 71 s: the keyframe at 40 s shows it. B is gone after two seconds.
    size = sizes((33.0, 3000), (71.0, 3000), (73.0, 3000))
    at = T[shortlist(T, KEY, bursts(T, size, KEY), 4)]
    extra = [x for x in at if x % 10 > 0.05 and 10 - x % 10 > 0.05]
    assert [round(x, 1) for x in extra if x > 30 and x < 80] == [pytest.approx(71, abs=0.5)]
    # with a keyframe budget the list stays short, and callers can add moments of their own
    few = T[
        shortlist(T, KEY, bursts(T, size, KEY), 4, scout=Scout(keyframes=3, bursts=1, per_frame=0))
    ]
    assert len(few) <= 3 + 1 + 4
    more = T[shortlist(T, KEY, bursts(T, size, KEY), 4, extra=[55.0, 40.2])]
    assert 55.0 in np.round(more, 3)
    assert not np.any(np.isclose(more, 40.2))  # the keyframe next to it does


def test_moments_after_large_bursts_count_for_more() -> None:
    found = bursts(T, sizes((33.0, 900), (71.5, 50_000)), KEY)
    at = np.array([10.0, 32.0, 33.3, 71.4, 72.0, 90.0])
    got = stir(at, found)
    assert list(got[[0, 1, 5]]) == [0, 0, 0] and got[4] == 1 and 0.2 < got[2] < 0.9
    assert list(stir(at, [])) == [0] * 6


def test_every_even_step_has_a_candidate_without_any_keyframe() -> None:
    none = np.zeros(T.size, dtype=bool)
    at = T[shortlist(T, none, bursts(T, sizes(), none), 6)]
    assert np.histogram(at, bins=6, range=(0, 120))[0].min() >= 1


def test_difference_is_the_share_of_the_picture_that_changed() -> None:
    a = np.full((36, 64, 3), 100, dtype=np.uint8)
    quarter, faint, odd = a.copy(), a.copy(), a.copy()
    quarter[:18, :32] = 200
    faint[:18, :32, 1] = 112  # half of what counts as clear
    d = difference(np.stack([a, quarter, faint, odd]))
    assert np.allclose(d, d.T) and np.allclose(np.diag(d), 0) and d[0, 3] == 0
    assert d[0, 1] == pytest.approx(25, abs=3) and d[0, 2] == pytest.approx(12.5, abs=1.5)
    ragged = np.stack([a, quarter])[:, :27, :50]  # sides that are not whole blocks
    assert difference(ragged)[0, 1] == pytest.approx(100 * 18 * 32 / (27 * 50), abs=6)


def test_with_one_unchanging_picture_it_is_close_to_even_sampling() -> None:
    t = np.linspace(0, 100, 641)
    same = np.zeros((t.size, t.size))
    for n in range(2, 65):
        assert np.diff(t[spread(t, same, n, (0.0, 100.0))]).max() <= 1.8 * 100 / n
    t = np.arange(0.5, 100, 1.0)
    same = np.zeros((t.size, t.size))
    for n in (1, 2, 4, 8):
        got = t[spread(t, same, n, (0.0, 100.0))]
        gaps = np.diff([-got[0], *got, 200 - got[-1]])  # the ends count double
        assert len(got) == n and gaps.max() <= 2.05 * 100 / n


def test_a_look_seen_nowhere_else_is_taken_early() -> None:
    t = np.arange(0.5, 100, 1.0)
    odd = np.zeros((t.size, t.size))
    odd[61], odd[:, 61] = 30.0, 30.0
    odd[61, 61] = 0
    for n in (2, 3, 6):
        assert 61 in spread(t, odd, n, (0.0, 100.0))
    assert 61 not in spread(t, odd, 3, (0.0, 100.0), scout=Scout(alike=1e9))  # looks ignored
    blank = np.arange(t.size) == 61
    assert 61 not in spread(t, odd, 12, (0.0, 100.0), blank=blank)
    assert 61 in spread(t, odd, t.size, (0.0, 100.0), blank=blank)  # when all are wanted


def test_plain_pictures_are_taken_when_there_is_nothing_else() -> None:
    t = np.array([1.1, 1.4, 1.7, 1.8])
    for n in (1, 2, 3, 4):
        got = spread(t, np.zeros((4, 4)), n, (1.0, 2.2), blank=np.ones(4, dtype=np.bool_))
        assert len(set(got)) == n


def test_when_every_shot_is_new_time_is_still_covered() -> None:
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 600, 128))
    all_new = np.where(np.eye(t.size, dtype=bool), 0.0, rng.uniform(40, 90, (t.size, t.size)))
    got = t[spread(t, (all_new + all_new.T) / 2, 16, (0.0, 600.0))]
    assert np.diff([0, *got, 600]).max() < 3 * 600 / 16


def test_what_matters_more_gets_more_and_what_was_seen_gets_none() -> None:
    t = np.arange(0.5, 100, 1.0)
    same = np.zeros((t.size, t.size))
    weight = np.where((t > 40) & (t < 60), 3.0, 1.0)
    plain, drawn = (spread(t, same, 10, (0.0, 100.0), weight=w) for w in (None, weight))
    inside = [sum(40 < t[k] < 60 for k in got) for got in (plain, drawn)]
    assert inside[1] > inside[0]
    first = spread(t, same, 5, (0.0, 100.0))
    second = spread(t, same, 5, (0.0, 100.0), seen=first)
    assert len(second) == 5 and not set(first) & set(second)
    both = t[sorted({*first, *second})]
    assert np.diff([0, *both, 100]).max() <= 20
    assert spread(t, same, 5, (0.0, 100.0), seen=range(t.size)) == []


def test_a_notice_of_two_seconds_is_caught_by_four_frames() -> None:
    def look(frames: np.ndarray) -> np.ndarray:
        out = np.random.default_rng(0).integers(90, 110, (36, 64, 3), dtype=np.uint8)
        thumbs = np.repeat(out[None], frames.size, 0)
        up = (T[frames] >= 47) & (T[frames] < 49)
        thumbs[up, 4:12, 36:60] = (200, 40, 40)
        return thumbs

    size = sizes((47.0, 3000), (49.0, 2500), (80.0, 300))
    alloc = allocate_scout(T, np.zeros(T.size), size, KEY, 4, look)
    times = [f.t for f in alloc.frames]
    assert len(times) == 4 and any(47 <= x < 49 for x in times)
    assert [s.frames for s in alloc.segments] == [1] * 4
    assert alloc.segments[0].t0 == 0 and alloc.segments[-1].t1 == T[-1]
    assert all(s.t0 <= f.t <= s.t1 for s, f in zip(alloc.segments, alloc.frames, strict=True))
    more = allocate_scout(T, np.zeros(T.size), size, KEY, 4, look, seen=times)
    assert not {f.t for f in more.frames} & set(times)

    late = allocate_scout(T, np.zeros(T.size), size, KEY, 4, look, eligible=T >= 60)
    assert min(f.t for f in late.frames) >= 60
    rel = np.where(np.abs(T - 100) < 5, 1.0, 0.0)
    near = allocate_scout(T, np.zeros(T.size), size, KEY, 6, look, relevance=rel)
    assert any(95 <= f.t <= 105 for f in near.frames)
    end = "What is shown at the very end?"
    even = Scout(burst=0)
    asked = allocate_scout(T, np.zeros(T.size), size, KEY, 6, look, question=end, scout=even)
    assert any(f.t >= 108 for f in asked.frames)
    plain = allocate_scout(T, np.zeros(T.size), size, KEY, 6, look, scout=even)
    assert not any(f.t >= 108 for f in plain.frames)
    everything = allocate_scout(T[:7], np.zeros(7), size[:7], KEY[:7], 20, look)
    assert len(everything.frames) == 7
    assert allocate_scout(T, np.zeros(T.size), size, KEY, 0, look).frames == []


def test_what_the_speech_points_at_is_looked_at() -> None:
    assert around(30, 34) == [29, 31, 33, 35]
    assert around(0.5, 1)[0] == 0  # nothing before the start
    lines = [f"{i} the weather was mild and nothing much happened" for i in range(24)]
    lines[13] = "now the old harbour with its three cranes"  # 65 to 70 s
    cues = tuple(Cue(5.0 * i, 5.0 * i + 5, x) for i, x in enumerate(lines))
    said = Transcript(cues, "sidecar", "talk.srt")
    looked: list[float] = []

    def look(frames: np.ndarray) -> np.ndarray:
        looked.extend(T[frames])
        return np.full((frames.size, 36, 64, 3), 100, dtype=np.uint8)

    def times(
        scout: Scout, query: str | None = "What did they say about the old harbour?"
    ) -> list[float]:
        looked.clear()
        one_key = np.arange(T.size) == 0
        nothing, visible = np.zeros(T.size), np.zeros(T.size, dtype=bool)
        got = choose(
            T, nothing, 4, keyframe=one_key, hidden=visible, change_points=[], transcript=said,
            source_long_side=640, query=query, scout=scout, size=sizes(), look=look,
        )  # fmt: skip
        return [f.t for f in got.frames]

    during = lambda ts: [x for x in ts if 64 <= x <= 71]  # noqa: E731
    assert during(times(Scout())) and len(during(looked)) >= 3
    asked = list(looked)
    times(Scout(spoken=0))
    assert len(during(looked)) < len(during(asked))
    assert not during(times(Scout(), query=None))
    assert not during(times(Scout(), query="Who won the match?"))  # nobody talks about it


@pytest.fixture(scope="module")
def notice(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A minute of a still page on which a box shows from 37 to 39 s, with a single keyframe."""
    path = tmp_path_factory.mktemp("notice") / "page.mp4"
    page = Image.new("RGB", (640, 360), (245, 246, 250))
    d = ImageDraw.Draw(page)
    for i in range(12):
        d.rectangle((30, 20 + 28 * i, 200 + 37 * i % 400, 30 + 28 * i), fill=(90, 96, 110))
    boxed = page.copy()
    ImageDraw.Draw(boxed).rectangle((400, 40, 620, 120), fill=(200, 40, 48))
    with av.open(str(path), "w") as out:
        s = out.add_stream("libx264", rate=FPS, options={"preset": "veryfast", "crf": "23"})
        s.codec_context.width, s.codec_context.height = page.size
        s.codec_context.pix_fmt, s.codec_context.gop_size = "yuv420p", 10_000
        for i in range(60 * FPS):
            frame = av.VideoFrame.from_image(boxed if 37 <= i / FPS < 39 else page)
            frame = frame.reformat(format="yuv420p")
            frame.pts, frame.time_base = i, Fraction(1, FPS)
            out.mux(s.encode(frame))
        out.mux(s.encode(None))
    return path


def test_an_index_scouts_a_real_file_and_looks_only_once(notice: Path, tmp_path: Path) -> None:
    source = tmp_path / notice.name
    source.write_bytes(notice.read_bytes())
    ix = index_video(source, cache=tmp_path / "cache")
    kept = ix.root / "thumbs.npz"
    ix.allocate(3)
    assert not kept.exists()  # nobody asked for a look
    got = ix.allocate(3, scout=Scout())
    assert any(37 <= f.t < 39 for f in got.frames)
    looked = np.load(kept)["frame"]
    assert 3 <= looked.size < 20 and ix.thumbs_s > 0  # of 600 frames
    assert ix.thumbnails(looked[:2]).shape == (2, 36, SIDE, 3)

    source.unlink()  # from here on only what was kept can answer
    again = load_index(ix.video_id, tmp_path / "cache")
    assert again.allocate(3, scout=Scout()).frames == got.frames
    assert again.thumbs_s == pytest.approx(ix.thumbs_s)
    kept.write_bytes(b"damaged")
    with pytest.raises(MotusError):
        again.allocate(3, scout=Scout())


def test_looking_ahead_changes_no_choice(
    clip: Clip, notice: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Thumbnails read along with the sound are the ones that a choice would read by itself."""
    video = clip("h264_mp4")
    plain, early = (index_video(video, cache=tmp_path / str(n), look_ahead=n) for n in (0, 16))
    assert not (plain.root / "thumbs.npz").exists()
    with np.load(early.root / "thumbs.npz") as z:
        before = z["frame"]
    for n in (2, 5, 16):
        want = plain.allocate(n, scout=Scout())
        assert early.allocate(n, scout=Scout()).frames == want.frames
    assert plain.thumbs_s > early.thumbs_s  # indexing counts the time of what it read
    with np.load(early.root / "thumbs.npz") as z:
        assert set(before) <= set(z["frame"]) and before.size >= z["frame"].size / 2

    silent = index_video(notice, cache=tmp_path / "silent", look_ahead=16)
    assert not (silent.root / "thumbs.npz").exists()  # no sound to wait for: nothing gained

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk")

    with monkeypatch.context() as m:
        m.setattr("motus.index.extract", fail)
        broken = index_video(video, cache=tmp_path / "broken", look_ahead=16)
        with pytest.raises(OSError, match="disk"):  # not hidden from whoever needs them
            broken.allocate(3, scout=Scout())
    assert broken.allocate(5, scout=Scout()).frames == plain.allocate(5, scout=Scout()).frames


def test_an_index_from_before_sizes_were_kept_reads_them_once(notice: Path, tmp_path: Path) -> None:
    ix = index_video(notice, cache=tmp_path)
    want = ix.packet_bytes().copy()
    signals = ix.root / "signals.npz"
    with np.load(signals) as z:
        assert "bytes" in z.files
        old = {k: z[k] for k in z.files if k != "bytes"}
    np.savez_compressed(signals, **old)
    old_ix = load_index(ix.video_id, tmp_path)
    assert old_ix.bytes is None
    assert np.array_equal(old_ix.packet_bytes(), want)
    with np.load(signals) as z:
        assert "bytes" in z.files


def test_bad_settings_are_refused() -> None:
    for bad in ({"keyframes": 0}, {"bursts": -1}, {"alike": 0.0}, {"burst": -1.0}, {"gap": 0.5}):
        with pytest.raises(ValueError):
            Scout(**bad)  # type: ignore[arg-type]
