"""Frame extraction returns exactly the requested frames, in display geometry."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

from motus import errors
from motus.frames import ExtractedFrame, _Reader, display_size, extract, fit
from motus.packets import read_tier0
from tests import synth

Clip = Callable[[str], Path]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


def _decoded(path: Path) -> list[av.VideoFrame]:
    with av.open(str(path)) as c:
        return list(c.decode(c.streams.video[0]))


@pytest.mark.parametrize("key", ["h264_mp4", "h264_ts"])
def test_returns_the_exact_frame(clip: Clip, key: str) -> None:
    path = clip(key)
    t = read_tier0(path, audio=False).video.t  # the frame grid, as the allocator sees it
    reference = [f.to_ndarray(format="rgb24") for f in _decoded(path)]
    source = synth.frames()
    wanted = [10, 75, 76, 100, 101, 147, 148, 190]  # static, pan, burst, near the end
    got = extract(path, [(float(t[i]), 320) for i in wanted])
    for i, frame in zip(wanted, got, strict=True):
        assert frame.t == pytest.approx(t[i], abs=1e-6) and frame.size == (320, 180)
        arr = np.asarray(frame.image)
        assert np.array_equal(arr, reference[i])  # what a sequential decode shows at frame i
        if 72 <= i < 120:  # mid-pan, against the source: the neighbouring frame is far worse
            assert psnr(arr, source[i]) > psnr(arr, source[i + 1]) + 5.0


@pytest.mark.parametrize("key", list(synth.SPECS))
def test_shortcuts_never_change_the_picture(
    clip: Clip, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every codec, one frame at a time and all together, against a plain sequential decode."""
    path = clip(key)
    with av.open(str(path)) as c:
        start = (c.start_time or 0) / 1e6
        shown = [(f.time - start, f.to_ndarray(format="rgb24")) for f in c.decode(video=0)]
    t = np.array([s for s, _ in shown])
    rng = np.random.default_rng(0)
    exact = rng.choice(t, 12, replace=False)
    between = rng.uniform(0, t[-1], 12)
    wanted = [float(x) for x in np.concatenate([exact, between, t[[0, 48, 96, -1]]])]

    def check(frames: list[ExtractedFrame]) -> None:
        for want, frame in zip(wanted, frames, strict=True):
            i = int(np.searchsorted(t, want + 1e-6, side="right")) - 1
            assert frame.t == pytest.approx(t[i], abs=1e-6)
            assert np.array_equal(np.asarray(frame.image), shown[i][1])

    check(extract(path, [(w, 320) for w in wanted], workers=1))
    check([extract(path, [(w, 320)])[0] for w in wanted])
    monkeypatch.setattr("motus.frames.LARGE", 0)  # as for 4K: fewer decoders at once
    check(extract(path, [(w, 320) for w in wanted]))


def test_a_skipped_frame_that_stays_on_screen_is_found_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a slideshow a frame shows for longer than the guard, so the one on screen may be one
    that was skipped on the way: it is noticed and decoded after all."""
    path = synth.encode(tmp_path / "slides.mp4", synth.X264, fps=1, seconds=40)
    again: list[float] = []
    find = _Reader.find

    def spy(self: _Reader, want: float, every: bool = False) -> tuple[float, av.VideoFrame]:
        if every:
            again.append(want)
        return find(self, want, every)

    monkeypatch.setattr(_Reader, "find", spy)
    reference = [f.to_ndarray(format="rgb24") for f in _decoded(path)]
    wanted = [i + 0.9 for i in range(1, 39)]
    got = [extract(path, [(w, 320)])[0] for w in wanted]
    assert [f.t for f in got] == pytest.approx([float(int(w)) for w in wanted], abs=1e-6)
    for i, frame in zip(range(1, 39), got, strict=True):
        assert np.array_equal(np.asarray(frame.image), reference[i])
    assert again  # it did happen


def test_request_order_duplicates_and_tiers(clip: Clip) -> None:
    path = clip("h264_mp4")
    t = read_tier0(path, audio=False).video.t
    reqs = [(float(t[150]), 224), (float(t[3]), 448), (float(t[150]), 224), (float(t[90]), 160)]
    got = extract(path, reqs, workers=2)
    assert [round(f.requested_t, 6) for f in got] == [round(r[0], 6) for r in reqs]
    assert [f.size for f in got] == [
        (224, 126),
        (320, 180),
        (224, 126),
        (160, 90),
    ]  # 448: no upscale
    assert np.array_equal(np.asarray(got[0].image), np.asarray(got[2].image))


def test_between_and_beyond_the_frame_grid(clip: Clip) -> None:
    path = clip("h264_mp4")
    t = read_tier0(path, audio=False).video.t
    mid = (t[80] + t[81]) / 2  # between two frames: the one on screen is the earlier
    got = extract(path, [(float(mid), 320), (-5.0, 320), (1e6, 320)])
    assert got[0].t == pytest.approx(t[80], abs=1e-6)
    assert got[1].t == pytest.approx(t[0], abs=1e-6)  # before the start: the first frame
    assert got[2].t == pytest.approx(t[-1], abs=1e-6)  # past the end: the last frame


def test_rotation_and_pixel_aspect(tmp_path: Path) -> None:
    path = tmp_path / "rotated.mp4"
    source = synth.frames()[:24]
    with av.open(str(path), "w") as out:
        vs = out.add_stream("libx264", rate=24)
        cc = vs.codec_context
        cc.width, cc.height, cc.pix_fmt = 320, 180, "yuv420p"
        cc.sample_aspect_ratio = Fraction(2, 1)  # anamorphic: displays 640x180
        vs.set_display_rotation(90)  # counter-clockwise: displays portrait, 180x640
        for i, img in enumerate(source):
            f = av.VideoFrame.from_ndarray(img, format="rgb24")
            f.pts, f.time_base = i, Fraction(1, 24)
            out.mux(vs.encode(f))
        out.mux(vs.encode(None))
    got = extract(path, [(0.0, 1000), (0.0, 320)])
    assert got[0].size == (180, 640) and got[1].size == (90, 320)
    first = _decoded(path)[0]
    assert first.rotation == 90
    stretched = first.reformat(width=640, height=180, format="rgb24", interpolation="AREA")
    expected = stretched.to_image().rotate(90, expand=True)  # counter-clockwise, as displayed
    assert np.array_equal(np.asarray(got[0].image), np.asarray(expected))
    # orientation sanity against the source: the source's top-left lands bottom-left
    assert (
        psnr(
            np.asarray(got[0].image),
            np.asarray(Image.fromarray(source[0]).resize((640, 180)).rotate(90, expand=True)),
        )
        > psnr(
            np.asarray(got[0].image),
            np.asarray(Image.fromarray(source[0]).resize((640, 180)).rotate(-90, expand=True)),
        )
        + 3.0
    )


def test_geometry_helpers() -> None:
    assert fit(1920, 1080, 448) == (448, 252)
    assert fit(1080, 1920, 448) == (252, 448)
    assert fit(320, 180, 896) == (320, 180)
    assert display_size(720, 576, 64 / 45, 0) == (1024, 576)
    assert display_size(1920, 1080, 1.0, 90) == (1080, 1920)


def test_errors(tmp_path: Path) -> None:
    with pytest.raises(errors.MotusError) as e:
        extract(tmp_path / "missing.mp4", [(0.0, 224)])
    assert e.value.code == "input_not_found"
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00" * 1000)
    with pytest.raises(errors.MotusError) as e:
        extract(bad, [(0.0, 224)])
    assert e.value.code == "unreadable_media"
    assert extract(bad, []) == []
