"""Frame pickers of two published video tools for agents, rebuilt from their source.

Each function answers one question: which moments of a whole video would this tool show a model?
The runner then sends those moments through the same decoder, resize, encoder and prompt as every
other method, so only the choice of frames is compared, not the tools' own image sizes, prompts
or agent loops.

``contact_sheet``: videoctx (github.com/dunfred/videoctx, commit 72fac17, v0.1.5, Apache-2.0)
    Its whole-video view, the contact sheet that ``ask`` puts in the prompt and ``survey_video``
    returns: the middle keyframe of each shot. Shots come from PySceneDetect's AdaptiveDetector
    with videoctx's settings (30 s chunks when it finds no cut), a shot over 20 s has a keyframe
    every 20 s. The detector follows PySceneDetect 0.7.4 (the release videoctx's requirement
    resolves to; BSD 3-Clause, Copyright (C) Brandon Castellano) and OpenCV's 8-bit resize and
    HSV conversion (Apache-2.0). videoctx's other tool, ``get_frames``, samples a whole video
    uniformly when the source file is at hand, which is the ``uniform`` baseline.

``crv_frames``: claude-real-video (github.com/HUANGCHIHHUNGLeo/claude-real-video, commit 531ec42,
    v2.1.0, MIT, Copyright (c) 2026 LeoAido)
    Every scene change plus one frame a second, extracted with the tool's own ffmpeg command,
    then its three-channel duplicate filter. Its MCP tool shows the first 12 of these in time
    order and pages for the rest; its ``--max-frames`` option thins them evenly over the video,
    which is what a frame budget means here (see ``bench.methods``).
"""

from __future__ import annotations

import itertools
import re
import shutil
import subprocess
import tempfile
from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

import av
import numpy as np
import numpy.typing as npt
from av.video.reformatter import VideoReformatter
from PIL import Image

from bench import native
from motus import errors
from motus.fetch import SPARE_BYTES
from motus.media import DECODE, open_media

F64 = npt.NDArray[np.float64]
I32 = npt.NDArray[np.int32]
I16 = npt.NDArray[np.int16]
Bool = npt.NDArray[np.bool_]

# ---------------------------------------------------------------- PySceneDetect's detector

WORKING_SIDE = 256  # frames are scaled so the longer side is this
ADAPTIVE_THRESHOLD = 3.0  # a cut scores this many times its neighbours' mean
MIN_CONTENT = 15.0  # and at least this much in absolute terms
WINDOW = 2  # neighbours on each side
MIN_SCENE_FRAMES = 15  # videoctx: int(1.0 s * 15)

_SHIFT = 12
_LEVEL = np.arange(1, 256, dtype=np.float64)
_SDIV = np.concatenate([[0.0], np.rint((255 << _SHIFT) / _LEVEL)]).astype(np.int32)
_HDIV = np.concatenate([[0.0], np.rint((180 << _SHIFT) / (6.0 * _LEVEL))]).astype(np.int32)


def hsv(bgr: I32) -> tuple[I32, I32, I32]:
    """Hue (0-179), saturation and value of 8-bit BGR pixels, in OpenCV's integer arithmetic."""
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    v = np.maximum(np.maximum(b, g), r)
    diff = v - np.minimum(np.minimum(b, g), r)
    half = 1 << (_SHIFT - 1)
    s = (diff * _SDIV[v] + half) >> _SHIFT
    h = np.where(v == r, g - b, np.where(v == g, b - r + 2 * diff, r - g + 4 * diff))
    h = (h * _HDIV[diff] + half) >> _SHIFT
    return np.where(h < 0, h + 180, h), s, v


class Shrink:
    """Bilinear resize of one frame size to the detector's working size, as OpenCV does it for
    8-bit images: two taps per axis at pixel centres (no antialiasing), 11-bit weights."""

    def __init__(self, width: int, height: int) -> None:
        factor = max(width, height) / WORKING_SIDE
        self.width, self.height = width, height
        if factor > 1:
            self.width = max(1, round(width / factor))
            self.height = max(1, round(height / factor))
        self.x = self._axis(width, self.width)
        self.y = self._axis(height, self.height)
        self._stride = -1
        self._at: list[npt.NDArray[np.intp]] = []

    @staticmethod
    def _axis(src: int, dst: int) -> tuple[Any, Any, I32, I32]:
        at = (np.arange(dst) + 0.5) * (src / dst) - 0.5
        low = np.clip(np.floor(at), 0, src - 1).astype(np.intp)
        frac = np.where(low >= src - 1, 0.0, np.clip(at - low, 0.0, 1.0))
        near = np.rint((1.0 - frac) * 2048).astype(np.int32)
        return low, np.minimum(low + 1, src - 1), near, np.rint(frac * 2048).astype(np.int32)

    def __call__(self, pixels: npt.NDArray[np.uint32], stride: int) -> I32:
        """``pixels`` is a flat BGRA image, one 32-bit word per pixel, ``stride`` words a row."""
        x0, x1, ax, bx = self.x
        y0, y1, ay, by = self.y
        if stride != self._stride:
            self._stride = stride
            self._at = [y[:, None] * stride + x[None, :] for y in (y0, y1) for x in (x0, x1)]
        taps = [
            pixels[at].view(np.uint8).reshape(self.height, self.width, 4)[..., :3].astype(np.int32)
            for at in self._at
        ]
        wx0, wx1 = ax[None, :, None], bx[None, :, None]
        top = (taps[0] * wx0 + taps[1] * wx1) >> 4
        low = (taps[2] * wx0 + taps[3] * wx1) >> 4
        out: I32 = (((top * ay[:, None, None]) >> 16) + ((low * by[:, None, None]) >> 16) + 2) >> 2
        return out


class Scores(NamedTuple):
    t: F64  # frame times from the start of the video stream
    content: F64  # PySceneDetect's content_val: mean change in hue, saturation and value
    fps: float
    duration: float  # of the container


class Change:
    """The detector's difference between each BGRA frame it is given and the one before."""

    def __init__(self, width: int, height: int) -> None:
        self.shrink = Shrink(width, height)
        self.first = True
        self.last: tuple[I32, I32, I32] | None = None
        self.loops = native.loops()
        w, h = self.shrink.width, self.shrink.height
        self.kept = np.zeros((h, w, 3), np.int32)
        self.tables = [
            np.ascontiguousarray(a, dtype=np.int32).ctypes.data_as(native.TABLE)
            for a in (np.concatenate(self.shrink.x), np.concatenate(self.shrink.y), _SDIV, _HDIV)
        ]

    def __call__(self, plane: Any) -> float:
        shrink = self.shrink
        size = 3 * shrink.width * shrink.height
        if self.loops is not None:
            total = self.loops.change(
                np.frombuffer(plane, np.uint8).ctypes.data_as(native.PIXELS),
                plane.line_size,
                shrink.width,
                shrink.height,
                *self.tables,
                self.kept.ctypes.data_as(native.TABLE),
            )
            first, self.first = self.first, False
            return 0.0 if first else total / size
        cur = hsv(shrink(np.frombuffer(plane, np.uint32), plane.line_size // 4))
        last, self.last = self.last, cur
        if last is None:
            return 0.0
        return sum(float(np.abs(a - b).sum()) for a, b in zip(cur, last, strict=True)) / size


def content_scores(path: Path) -> Scores:
    """How much every frame differs from the one before it (0 for the first)."""
    times: list[float] = []
    scores: list[float] = []
    change: Change | None = None
    size: tuple[int, int] | None = None
    to_bgra = VideoReformatter()
    with open_media(path) as c:
        vs = c.streams.video[0]
        vs.codec_context.thread_type = "AUTO"
        vs.codec_context.options = dict(DECODE)
        fps = float(vs.average_rate or 0.0)
        duration = float(c.duration or 0) / 1e6
        first = float((vs.start_time or 0) * vs.time_base)
        for frame in c.decode(vs):
            if frame.pts is None:
                continue
            if size is None or change is None:
                size, change = (frame.width, frame.height), Change(frame.width, frame.height)
            elif size != (frame.width, frame.height):
                continue  # the detector skips frames whose size changes mid-stream
            scores.append(change(to_bgra.reformat(frame, format="bgra").planes[0]))
            times.append(float(frame.pts * frame.time_base) - first)
    if max(duration, *times[-1:]) > LONGEST_S:
        raise errors.unreadable(str(path), "it claims to last for more than a day")
    return Scores(np.array(times), np.array(scores), fps, duration)


def adaptive_cuts(t: F64, score: F64, fps: float) -> list[float]:
    """Times where a new shot starts: the frame's score stands out from the two frames on either
    side, and the last cut (or the first frame) is at least MIN_SCENE_FRAMES earlier."""
    cuts: list[float] = []
    if len(t) == 0:
        return cuts
    last = float(t[0])
    for i in np.flatnonzero(score >= MIN_CONTENT):
        if i < WINDOW or i + WINDOW >= len(score):
            continue
        around = np.concatenate([score[i - WINDOW : i], score[i + 1 : i + 1 + WINDOW]])
        mean = float(around.sum()) / (2 * WINDOW)
        ratio = 255.0 if abs(mean) < 1e-5 else min(float(score[i]) / mean, 255.0)
        if ratio >= ADAPTIVE_THRESHOLD and round((float(t[i]) - last) * fps) >= MIN_SCENE_FRAMES:
            last = float(t[i])
            cuts.append(last)
    return cuts


# ---------------------------------------------------------------- videoctx's contact sheet

CHUNK_S = 30.0  # shots when the detector finds no cut
SHOT_GAP_S = 20.0  # longer shots have a keyframe every this many seconds
LONGEST_S = 24 * 3600.0  # not the tool's: how long a video lasts is only what its file says


def shots(cuts: Sequence[float], end: float, duration: float) -> list[tuple[float, float]]:
    """videoctx's shots: between cuts, or fixed chunks when there are none; a last one covers
    whatever the container's duration has beyond the final frame, if over half a second."""
    if cuts:
        spans = list(itertools.pairwise([0.0, *cuts, end]))
    else:
        starts = np.arange(0.0, duration, CHUNK_S)
        spans = [(float(a), min(float(a) + CHUNK_S, duration)) for a in starts]
    if spans and spans[-1][1] < duration - 0.5:
        spans.append((spans[-1][1], duration))
    return [(round(a, 3), round(b, 3)) for a, b in spans]


def keyframe_times(start: float, end: float) -> list[float]:
    """A shot's keyframes: its midpoint, or one every SHOT_GAP_S when it is longer than that."""
    if end - start <= SHOT_GAP_S:
        return [start + (end - start) / 2]
    times = []
    t = start + SHOT_GAP_S / 2
    while t < end:
        times.append(t)
        t += SHOT_GAP_S
    return times


def contact_sheet(path: Path) -> list[float]:
    """The moment videoctx shows for each shot of a video: the middle one of its keyframes."""
    s = content_scores(path)
    end = (float(s.t[-1]) if len(s.t) else 0.0) + (1.0 / s.fps if s.fps else 0.0)
    out = []
    for a, b in shots(adaptive_cuts(s.t, s.content, s.fps), end, s.duration):
        times = keyframe_times(a, b)
        out.append(round(times[len(times) // 2], 3))
    return out


# ---------------------------------------------------------------- claude-real-video

SCENE = 0.3  # ffmpeg scene score of a candidate
FLOOR_S = 1.0  # and at least one candidate per this many seconds
WIDTH = 640  # candidates are compared at this width
MOST_CANDIDATES = 50_000  # not the tool's: with more than this the video is given up, ...
TIMEOUT_S = 3600.0  # ... and after this long

CHANGED_PCT = 8.0  # the tool's dedup threshold: % of cells that must change
KEPT_WINDOW = 4  # a frame is compared with this many kept frames
CELL_TOL = 25  # a cell of the 16x16 signature changed (levels, any channel)
STRONG_TOL, STRONG_CELLS = 45, 3  # action: this many 32x32 cells changed this much
FINE = 192  # settled changes are looked for at this size, ...
SOFT_TOL, HARD_TOL = 80, 105  # ... at two contrast levels, ...
STILL_PCT = 3.0  # ... only when the frame barely differs from the one before
GATE = 0.85 * CHANGED_PCT  # % of a 12x12 px block that must have settled into something new
HARD_GATE = 0.4 * GATE
BUMP, DECAY = 2.0, 0.7  # each settled keep raises the gate; it relaxes frame by frame
_NEARBY = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]


class Signature(NamedTuple):  # three sizes of the picture, channels first
    coarse: I16  # 16x16 cells
    medium: I16  # 32x32 cells
    fine: I16  # FINE x FINE pixels


def signature(image: Image.Image) -> Signature:
    im = image.convert("RGB")
    bicubic, box = Image.Resampling.BICUBIC, Image.Resampling.BOX

    def pixels(side: int, how: Image.Resampling) -> I16:
        rgb = np.asarray(im.resize((side, side), how), dtype=np.int16)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))

    return Signature(pixels(16, bicubic), pixels(32, bicubic), pixels(FINE, box))


def _changed_pct(a: I16, b: I16) -> float:
    return 100.0 * float(np.count_nonzero(np.abs(a - b).max(axis=0) > CELL_TOL)) / (16 * 16)


def _strong(a: I16, b: I16) -> bool:
    return int(np.count_nonzero(np.abs(a - b).max(axis=0) > STRONG_TOL)) >= STRONG_CELLS


def _unmatched(old: I16, new: I16, tol: int) -> Bool:
    """Pixels of ``new`` further than ``tol`` from ``old`` at every shift of up to one pixel."""
    out: Bool = np.abs(old - new).max(axis=0) > tol
    y, x = np.nonzero(out)
    for dy, dx in _NEARBY:
        if not y.size:
            break
        far = np.abs(old[:, (y - dy) % FINE, (x - dx) % FINE] - new[:, y, x]).max(axis=0) > tol
        y, x = y[far], x[far]
    out[:] = False
    out[y, x] = True
    return out


def _settled(new: I16, after: I16 | None, kept: Sequence[I16], tol: int) -> F64:
    """Per 12x12 px block, the % of pixels that differ from every kept frame and no longer change
    towards the next frame."""
    mask = np.ones((FINE, FINE), dtype=np.bool_)
    for old in reversed(kept):  # the latest is the likeliest match
        mask &= _unmatched(old, new, tol)
        if not mask.any():
            return np.zeros((16, 16))
    if after is not None:
        mask &= ~_unmatched(after, new, tol)
    blocks = Image.fromarray(mask.astype(np.uint8) * 255).resize((16, 16), Image.Resampling.BOX)
    return np.asarray(blocks, dtype=np.float64) * 100.0 / 255.0


def novel_frames(signatures: Iterator[Signature]) -> list[int]:
    """Positions the tool's duplicate filter keeps, judging each frame against the last
    KEPT_WINDOW it kept: enough coarse cells changed, or a few changed hard in every comparison
    (small moving subjects), or something new settled in an otherwise still picture (text)."""
    keep: list[int] = []
    window: deque[Signature] = deque(maxlen=KEPT_WINDOW)
    before: I16 | None = None
    gate = 1.0
    cur = next(signatures, None)
    i = 0
    while cur is not None:
        after = next(signatures, None)
        changed = [_changed_pct(cur.coarse, k.coarse) for k in window]
        new = all(
            pct > CHANGED_PCT or _strong(cur.medium, k.medium)
            for pct, k in zip(changed, window, strict=True)
        )
        if not new:
            still = before is not None and _changed_pct(cur.coarse, before) < STILL_PCT
            if still or after is None:
                fine = after.fine if after is not None else None
                kept = [k.fine for k in window]
                soft = _settled(cur.fine, fine, kept, SOFT_TOL)
                if (soft > GATE * gate).any():
                    hard = _settled(cur.fine, fine, kept, HARD_TOL)
                    if ((soft > GATE * gate) & (hard > HARD_GATE)).any():
                        new = True
                        gate += BUMP
        before = cur.coarse
        gate = max(1.0, gate * DECAY)
        if new:
            keep.append(i)
            window.append(cur)
        cur, i = after, i + 1
    return keep


def _times(written: str) -> list[float]:
    """The times of the pictures ffmpeg wrote, from its own list of them: integer timestamps times
    the stream's time base (the seconds it prints are rounded, and a cut's time must not fall
    before the cut)."""
    listed = re.findall(r"^(-?\d+) (\d+)/(\d+)$", written, re.MULTILINE)
    return [max(0.0, int(pts) * int(num) / int(den)) for pts, num, den in listed]


def lossless_copy(path: Path, out: Path) -> None:
    """The same pictures at the same timestamps, in a codec that every ffmpeg can decode."""
    with open_media(path) as src, av.open(str(out), "w", format="nut") as dst:
        stream = src.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.options = dict(DECODE)
        copy = dst.add_stream("ffv1", rate=stream.average_rate)
        copy.codec_context.width, copy.codec_context.height = stream.width, stream.height
        copy.codec_context.pix_fmt = cast(str, stream.pix_fmt)
        assert stream.time_base is not None
        copy.codec_context.time_base = copy.time_base = stream.time_base
        for i, frame in enumerate(src.decode(stream)):
            if i % 100 == 0 and shutil.disk_usage(out.parent).free < SPARE_BYTES:
                raise RuntimeError(f"no room on the disk for a lossless copy of {path}")
            frame.pict_type = av.video.frame.PictureType.NONE
            dst.mux(copy.encode(frame))
        dst.mux(copy.encode(None))


def crv_candidates(path: Path, out: Path) -> tuple[list[Path], list[float]]:
    """Run the tool's extraction command, leaving JPEGs in ``out``; the files and their times.

    Of two pictures chosen at almost the same moment ffmpeg writes one. The tool then does without
    times. Here ffmpeg also lists what it wrote, so every picture has its own.

    Some builds of ffmpeg have no decoder for some codecs (Fedora's has none for HEVC). That is
    no fault of the tool's, so it is then given a lossless copy of the video."""
    with open_media(path) as c:
        rate = c.streams.video[0].average_rate
    every = max(1, round(float(rate or 25.0) * FLOOR_S))
    chain = f"select='gt(scene,{SCENE})+not(mod(n,{every}))',showinfo,scale={WIDTH}:-1"
    listed = out / "written.txt"

    def run(source: Path) -> str:
        cmd = ["ffmpeg", "-i", str(source), "-vf", chain, "-fps_mode", "vfr"]
        cmd += ["-frames:v", str(MOST_CANDIDATES)]
        cmd += ["-stats_enc_pre:v", str(listed), "-stats_enc_pre_fmt:v", "{ptsi} {tbi}"]
        cmd += [str(out / "raw_%05d.jpg"), "-hide_banner", "-loglevel", "info"]
        return subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=TIMEOUT_S,
        ).stderr

    said = run(path)
    if "no decoder found" in said:
        disk = "/var/tmp" if Path("/var/tmp").is_dir() else None  # /tmp may be memory
        with tempfile.TemporaryDirectory(prefix="motus-copy-", dir=disk) as tmp:
            copy = Path(tmp) / "copy.nut"
            lossless_copy(path, copy)
            said = run(copy)
    files = sorted(out.glob("raw_*.jpg"))
    times = _times(listed.read_text() if listed.is_file() else "")
    if not files or len(files) != len(times):
        tail = "\n".join(said.strip().splitlines()[-4:])
        raise RuntimeError(f"ffmpeg wrote {len(files)} frames with {len(times)} times:\n{tail}")
    return files, times


def crv_frames(path: Path) -> list[float]:
    """The moments claude-real-video keeps from a video, before any cap on their number."""

    def signatures(files: list[Path]) -> Iterator[Signature]:
        for f in files:
            with Image.open(f) as im:
                yield signature(im)

    with tempfile.TemporaryDirectory(prefix="motus-crv-") as tmp:
        files, times = crv_candidates(path, Path(tmp))
        return [times[i] for i in novel_frames(signatures(files))]
