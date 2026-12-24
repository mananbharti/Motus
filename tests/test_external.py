"""The rebuilt pickers of ``bench.external``: each rule alone, then clips with known structure."""

from __future__ import annotations

import colorsys
import shutil
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image, ImageDraw

from bench import external as ex
from bench import native
from bench.methods import ClaudeRealVideo, Keyframes, Request, Videoctx, _duration, differs
from motus.errors import MotusError
from motus.frames import extract
from tests import synth
from tests.synth import BURST_S, CUTS_S
from tests.test_bench import question

Clip = Callable[[str], Path]
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg command")


def test_hsv_is_the_exact_conversion_to_a_rounding_step() -> None:
    bgr = np.random.default_rng(0).integers(0, 256, (3000, 3)).astype(np.int32)
    h, s, v = ex.hsv(bgr)
    exact = np.array([colorsys.rgb_to_hsv(r / 255, g / 255, b / 255) for b, g, r in bgr.tolist()])
    hue = np.abs(h - exact[:, 0] * 180)
    assert np.minimum(hue, 180 - hue).max() < 1 and h.min() >= 0 and h.max() < 180
    assert np.abs(s - exact[:, 1] * 255).max() < 1 and (v == bgr.max(axis=1)).all()
    pure = np.array([[0, 0, 255], [0, 255, 0], [255, 0, 0], [90, 90, 90]], dtype=np.int32)
    assert [x.tolist() for x in ex.hsv(pure)] == [
        [0, 60, 120, 0],
        [255, 255, 255, 0],
        [255] * 3 + [90],
    ]


@pytest.mark.parametrize(
    ("w", "h", "small"),
    [
        (1280, 720, (256, 144)),
        (854, 480, (256, 144)),
        (406, 720, (144, 256)),
        (200, 100, (200, 100)),
    ],
)
def test_shrink_is_a_two_tap_bilinear_resize(w: int, h: int, small: tuple[int, int]) -> None:
    rng = np.random.default_rng(1)
    blocks = rng.integers(0, 256, (h // 8 + 1, w // 8 + 1, 4), dtype=np.uint8)
    img = np.ascontiguousarray(np.kron(blocks, np.ones((8, 8, 1), np.uint8))[:h, :w])
    shrink = ex.Shrink(w, h)
    assert (shrink.width, shrink.height) == small
    got = shrink(img.view(np.uint32).reshape(-1), w)
    scale = (w / small[0], 0, 0, 0, h / small[1], 0)
    ref = Image.fromarray(img[..., :3]).transform(
        small, Image.Transform.AFFINE, scale, Image.Resampling.BILINEAR
    )
    off = np.abs(got - np.asarray(ref).astype(int))
    assert off[1:-1, 1:-1].max() <= 1  # PIL leaves a border where a tap falls outside


def test_compiled_loops_and_numpy_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    if native.loops() is None:
        pytest.skip("no C compiler")
    rng = np.random.default_rng(3)
    for w, h in ((1280, 720), (406, 720), (322, 182), (64, 36)):
        frames = [
            av.VideoFrame.from_ndarray(
                rng.integers(0, most, (h, w, 4), dtype=np.uint8), format="bgra"
            )
            for most in (256, 256, 4, 4)  # nearly black pictures have many ties between channels
        ]
        compiled = ex.Change(w, h)
        with monkeypatch.context() as m:
            m.setattr(native, "loops", lambda: None)
            plain = ex.Change(w, h)
        scores = [compiled(f.planes[0]) for f in frames]
        assert scores == [plain(f.planes[0]) for f in frames] and scores[0] == 0 < scores[1]

    ref = rng.integers(0, 200, (182, 322), dtype=np.uint8)
    answers = []
    for level in (0, 3, 5, 6, 7, 30):  # up to this much noise, in part of the picture
        for rows in (8, 40, 182):
            cur = ref.copy()
            cur[:rows] += rng.integers(0, level + 1, (rows, 322), dtype=np.uint8) * 2
            with monkeypatch.context() as m:
                m.setattr(native, "loops", lambda: None)
                expected = differs(cur, ref)
            assert differs(cur, ref) == expected
            answers.append(expected)
    assert 4 < sum(answers) < 14


def test_adaptive_cuts_stand_out_from_their_neighbours() -> None:
    fps = 25.0
    t = np.arange(200) / fps

    def cuts(peaks: dict[int, float], floor: float = 2.0) -> list[int]:
        score = np.full(t.size, floor)
        score[list(peaks)] = list(peaks.values())
        return [round(c * fps) for c in ex.adaptive_cuts(t, score, fps)]

    assert cuts({50: 40.0}) == [50]
    assert cuts({50: 14.0}) == []  # below the absolute floor
    assert cuts({50: 40.0}, floor=14.0) == []  # under 3x its neighbours: motion, not a cut
    assert cuts({50: 40.0}, floor=0.0) == [50]  # neighbours that do not change at all
    assert cuts({50: 40.0, 51: 40.0, 52: 40.0}) == []  # lasting change is motion as well
    assert cuts({50: 40.0, 64: 40.0, 65: 2.0, 66: 2.0}) == [50]  # 14 frames later: too soon
    assert cuts({50: 40.0, 65: 40.0}) == [50, 65]
    assert cuts({14: 40.0}) == [] and cuts({15: 40.0}) == [15]  # counted from the first frame
    assert cuts({198: 40.0}) == []  # needs two frames after it
    assert ex.adaptive_cuts(np.array([]), np.array([]), fps) == []


def test_videoctx_shots_and_keyframes() -> None:
    assert ex.shots([3.0, 5.0], 8.0, 8.0) == [(0.0, 3.0), (3.0, 5.0), (5.0, 8.0)]
    assert ex.shots([3.0], 8.0, 8.4) == [(0.0, 3.0), (3.0, 8.0)]
    assert ex.shots([3.0], 8.0, 9.0)[-1] == (8.0, 9.0)  # sound that outlasts the picture
    assert ex.shots([], 70.0, 70.0) == [(0.0, 30.0), (30.0, 60.0), (60.0, 70.0)]
    assert ex.keyframe_times(4.0, 24.0) == [14.0]
    assert ex.keyframe_times(0.0, 65.0) == [10.0, 30.0, 50.0]


def test_contact_sheet_shows_the_middle_of_each_shot(clip: Clip, tmp_path: Path) -> None:
    path = clip("h264_mp4")
    s = ex.content_scores(path)
    assert ex.adaptive_cuts(s.t, s.content, s.fps) == pytest.approx(list(CUTS_S), abs=1e-6)
    a, b = CUTS_S
    sheet = [a / 2, (a + b) / 2, (b + synth.SECONDS) / 2]
    assert ex.contact_sheet(path) == pytest.approx(sheet, abs=0.03)
    plan = Videoctx(tmp_path).plan(question(path), Request(budget=5, subtitles=False))
    assert len(plan.frames) == 5 and plan.notes == ("3 candidates", "2 added in the widest gaps")
    assert set(ex.contact_sheet(path)) <= {t for t, _ in plan.frames}


def _still(slant: int | None = None, box: tuple[int, int] | None = None) -> Image.Image:
    im = Image.new("RGB", (640, 360), (40, 60, 90))
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 180, 640, 360), fill=(70, 90, 60))
    if box is not None:
        draw.rectangle((*box, box[0] + 60, box[1] + 60), fill=(250, 250, 250))
    for x in range(200, 380, 30) if slant is not None else ():  # strokes, like a line of text
        draw.line((x, 60, x + slant, 86), fill=(255, 255, 255), width=5)
    return im


def _kept(frames: list[Image.Image]) -> list[int]:
    return ex.novel_frames(ex.signature(f) for f in frames)


def test_duplicate_filter_has_three_ways_in() -> None:
    a, c = _still(), Image.new("RGB", (640, 360), (200, 40, 40))
    assert _kept([]) == [] and _kept([a]) == [0]
    assert _kept([a, a, a, c, c]) == [0, 3]
    assert _kept([a, c, a, c, a]) == [0, 1]  # shots seen within the last four do not come back
    others = [
        Image.new("RGB", (640, 360), rgb) for rgb in ((0, 200, 0), (0, 0, 220), (220, 220, 0))
    ]
    assert _kept([a, c, *others, a]) == [0, 1, 2, 3, 4, 5]  # but older ones do
    small = [_still(box=(x, 90)) for x in (100, 300, 500)]  # a small subject, 2% of the picture
    assert ex._changed_pct(ex.signature(small[0]).coarse, ex.signature(small[1]).coarse) < 8
    assert _kept([a, *small]) == [0, 1, 2, 3]
    slide, caption = _still(slant=0), _still(slant=22)
    before, after = ex.signature(slide), ex.signature(caption)
    assert ex._changed_pct(before.coarse, after.coarse) < 8
    assert not ex._strong(before.medium, after.medium)
    assert _kept([slide, slide, caption, caption]) == [0, 2]  # new text that stays is new


def test_a_picture_of_another_size_is_another_picture() -> None:
    """A video may change its size on the way."""
    a = np.zeros((90, 160), dtype=np.uint8)
    assert not differs(a, a.copy()) and differs(a, np.zeros((180, 320), dtype=np.uint8))


def test_a_video_does_not_last_longer_than_a_day(
    clip: Clip, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = clip("h264_mp4")
    seconds = _duration(video)
    monkeypatch.setattr(ex, "LONGEST_S", seconds / 2)
    for look in (_duration, ex.content_scores):
        with pytest.raises(MotusError, match="more than a day"):
            look(video)


def test_times_of_written_pictures_are_exact() -> None:
    assert ex._times("0 1/30000\n370370 1/30000\n") == [0.0, 370370 / 30000]
    assert ex._times("") == []


@needs_ffmpeg
def test_crv_pictures_have_their_own_times(tmp_path: Path) -> None:
    """Of two pictures chosen at almost the same moment ffmpeg writes one: here the one that
    was due and the cut right after it, in a recording that has no steady rate."""
    path, out = tmp_path / "uneven.mp4", tmp_path / "out"
    out.mkdir()
    uneven = np.random.default_rng(0).uniform(0, 0.08, 21)
    at = [round(i / 5 + float(x), 4) for i, x in enumerate(uneven)]
    at = [0.0, *at[1:10], 2.15, 2.1667, 2.1834, *at[11:]]
    shades = [20 + 6 * i for i in range(11)] + [240 - 6 * i for i in range(12)]
    with av.open(str(path), "w") as c:
        stream = c.add_stream("libx264", rate=5)
        stream.width, stream.height, stream.pix_fmt = 320, 180, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 10000)
        for t, shade in zip(at, shades, strict=True):
            grey = np.full((180, 320, 3), shade, np.uint8)
            frame = av.VideoFrame.from_ndarray(grey, format="rgb24")
            frame.pts, frame.time_base = round(t * 10000), Fraction(1, 10000)
            c.mux(stream.encode(frame))
        c.mux(stream.encode(None))
    files, times = ex.crv_candidates(path, out)
    assert len(files) == len(times) and {2.15, 2.1667} & set(times)
    for f, t in zip(files, times, strict=True):
        with Image.open(f) as im:
            assert np.asarray(im).mean() == pytest.approx(shades[at.index(t)], abs=4)


@needs_ffmpeg
def test_crv_keeps_what_changed(clip: Clip, tmp_path: Path) -> None:
    path = clip("h264_mp4")
    kept = ex.crv_frames(path)
    assert kept[0] == 0.0 and not [t for t in kept if 0 < t < CUTS_S[0]]  # one still shot
    assert CUTS_S[0] in kept and CUTS_S[1] in kept
    assert any(BURST_S[0] <= t <= BURST_S[1] for t in kept)  # the moving square
    got = extract(path, [(CUTS_S[0], 320), (CUTS_S[0] - 0.01, 320)])
    assert got[0].t == pytest.approx(CUTS_S[0]) and got[1].t < CUTS_S[0]
    (tmp_path / "broken.mp4").write_bytes(path.read_bytes()[:2000])
    with pytest.raises(Exception, match=r"ffmpeg wrote 0 frames|Invalid data|moov atom"):
        ex.crv_frames(tmp_path / "broken.mp4")


@needs_ffmpeg
def test_crv_gets_a_copy_of_what_its_ffmpeg_cannot_decode(clip: Clip, tmp_path: Path) -> None:
    """Same pictures, same times, same choice; and HEVC works whether ffmpeg decodes it or not."""
    path, copy = clip("h264_mp4"), tmp_path / "copy.nut"
    ex.lossless_copy(path, copy)
    with av.open(str(path)) as a, av.open(str(copy)) as b:
        pairs = list(zip(a.decode(video=0), b.decode(video=0), strict=True))
    assert len(pairs) > 100
    for f, g in pairs:
        assert f.time == g.time and np.array_equal(f.to_ndarray(), g.to_ndarray())
    assert ex.crv_frames(copy) == ex.crv_frames(path)
    kept = ex.crv_frames(clip("hevc_mp4"))
    assert CUTS_S[0] in kept and CUTS_S[1] in kept


def test_budgets_are_thinned_by_each_tools_own_rule(tmp_path: Path) -> None:
    times = [float(i) for i in range(11)]
    assert Videoctx(tmp_path).thin(times, 5) == [0, 2, 5, 8, 10]  # round(2.5 * i), halves to even
    assert Videoctx(tmp_path).thin(times, 1) == [0]
    assert ClaudeRealVideo(tmp_path).thin(times, 5) == [0, 2, 4, 6, 8]  # int(2.2 * i)


def test_cached_scans_show_the_same_frames(tmp_path: Path) -> None:
    """A keyframe at 5.3333... s must not come back from the cache a hair earlier: the frame on
    screen then is the previous one."""
    path = synth.encode(tmp_path / "thirds.mp4", synth.SPECS["h264_mp4"], fps=27)
    scan = Keyframes(tmp_path / "cache")
    first, _, _ = scan.scanned(question(path))
    again, _, _ = scan.scanned(question(path))
    assert first == again and len(first) == 5
    frames = extract(path, [(t, 64) for t in again])
    assert [f.t for f in frames] == pytest.approx([48 * i / 27 for i in range(5)], abs=1e-3)
