"""Synthetic test clips with known structure, encoded through PyAV's bundled encoders.

Default layout (8 s, 24 fps, 320x180, fixed 2 s GOP, encoder scene-cut detection off):
    0-3 s  static texture A
    3-5 s  texture B panning 2 px/frame          (hard cut at 3.0 s)
    5-8 s  static texture C, a square moves 6.0-6.5 s  (hard cut at 5.0 s)
Audio (when requested): 440 Hz tone 0-3 s, silence 3-5 s, 880 Hz tone 5-8 s.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

W, H, FPS, SECONDS = 320, 180, 24, 8
CUTS_S = (3.0, 5.0)
BURST_S = (6.0, 6.5)


@dataclass(frozen=True)
class Spec:
    codec: str
    suffix: str
    gop: int = 48
    bframes: int = 0
    options: dict[str, str] = field(default_factory=dict)
    audio: bool = False


def _texture(seed: int, w: int, h: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, (h // 4 + 1, w // 4 + 1, 3), dtype=np.uint8)
    return np.repeat(np.repeat(coarse, 4, axis=0), 4, axis=1)[:h, :w]


def frames(w: int = W, h: int = H, fps: int = FPS, seconds: int = SECONDS) -> list[np.ndarray]:
    a = _texture(1, w, h)
    b = _texture(2, w * 2, h)
    c = _texture(3, w, h)
    out = []
    for i in range(fps * seconds):
        t = i / fps
        if t < CUTS_S[0]:
            img = a
        elif t < CUTS_S[1]:
            shift = 2 * (i - int(CUTS_S[0] * fps))
            img = b[:, shift : shift + w]
        else:
            img = c.copy()
            if BURST_S[0] <= t < BURST_S[1]:
                x = 8 * (i - int(BURST_S[0] * fps))
                img[60:110, x : x + 50] = 255
        out.append(np.ascontiguousarray(img))
    return out


def _audio_track(sample_rate: int = 48000, seconds: int = SECONDS) -> np.ndarray:
    t = np.arange(sample_rate * seconds) / sample_rate
    tone = np.where(
        t < CUTS_S[0],
        np.sin(2 * np.pi * 440 * t),
        np.where(t >= CUTS_S[1], np.sin(2 * np.pi * 880 * t), 0.0),
    )
    return (0.3 * tone).astype(np.float32)


def encode(
    path: Path, spec: Spec, *, w: int = W, h: int = H, fps: int = FPS, seconds: int = SECONDS
) -> Path:
    with av.open(str(path), "w") as out:
        vs = out.add_stream(spec.codec, rate=fps)
        cc = vs.codec_context
        cc.width, cc.height, cc.pix_fmt = w, h, "yuv420p"
        cc.gop_size = spec.gop
        cc.max_b_frames = spec.bframes
        if spec.codec in ("mpeg4", "mpeg2video", "libvpx-vp9"):
            cc.bit_rate = 400_000
        cc.options = dict(spec.options)
        aus = None
        if spec.audio:
            aus = out.add_stream("aac", rate=48000)
            aus.codec_context.layout = "mono"
        for i, img in enumerate(frames(w, h, fps, seconds)):
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = i
            frame.time_base = Fraction(1, fps)
            out.mux(vs.encode(frame))
        out.mux(vs.encode(None))
        if aus is not None:
            pcm = _audio_track(seconds=seconds)
            n = aus.codec_context.frame_size or 1024
            for k in range(0, pcm.size - n + 1, n):
                af = av.AudioFrame.from_ndarray(pcm[None, k : k + n], format="fltp", layout="mono")
                af.sample_rate = 48000
                af.pts = k
                af.time_base = Fraction(1, 48000)
                out.mux(aus.encode(af))
            out.mux(aus.encode(None))
    return path


X264 = Spec(
    "libx264",
    ".mp4",
    bframes=2,
    audio=True,
    options={
        "preset": "veryfast",
        "x264-params": "keyint=48:min-keyint=48:scenecut=0:bframes=2:b-adapt=0",
    },
)
SPECS: dict[str, Spec] = {
    "h264_mp4": X264,
    "h264_ts": Spec("libx264", ".ts", bframes=2, options=X264.options),
    "hevc_mp4": Spec(
        "libx265",
        ".mp4",
        bframes=2,
        options={
            "preset": "ultrafast",
            "x265-params": "keyint=48:min-keyint=48:scenecut=0:bframes=2:b-adapt=0:log-level=error",
        },
    ),
    "mpeg4_mp4": Spec("mpeg4", ".mp4", bframes=2),
    "mpeg2_ts": Spec("mpeg2video", ".ts", bframes=2),
    "vp9_webm": Spec(
        "libvpx-vp9",
        ".webm",
        options={"deadline": "good", "cpu-used": "8", "lag-in-frames": "16", "auto-alt-ref": "1"},
    ),
    "av1_mp4": Spec("libsvtav1", ".mp4", options={"preset": "12"}),
}


_PICT = {1: "I", 2: "P", 3: "B", 4: "S", 5: "SI", 6: "SP", 7: "BI"}  # AVPictureType


def decoded_types(path: Path) -> dict[int, str]:
    """Ground truth: decoder-reported picture type per presentation timestamp."""
    out: dict[int, str] = {}
    with av.open(str(path)) as c:
        for f in c.decode(c.streams.video[0]):
            pt = f.pict_type
            out[int(f.pts)] = _PICT.get(int(pt), "?") if isinstance(pt, int) else pt.name
    return out
