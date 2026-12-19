"""Synthetic test clips with known structure, encoded through PyAV's bundled encoders.

Default layout (8 s, 24 fps, 320x180, fixed 2 s GOP, encoder scene-cut detection off):
    0-3 s  static texture A
    3-5 s  texture B panning 2 px/frame          (hard cut at 3.0 s)
    5-8 s  static texture C, a square moves 6.0-6.5 s  (hard cut at 5.0 s)
Audio (when requested): 440 Hz tone 0-3 s, silence 3-5 s, 880 Hz tone 5-8 s.

``soundtrack()`` is a separate 20 s audio-only scene with known acoustic events (SOUND_EVENTS).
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


# speech-like 0-4 s, near-silence 4-6 s, speech-like 6-10 s, music-like 10-14 s (with a click at
# 12 s), speech-like 14-20 s
SOUND_EVENTS = [
    ("pause_end", 6.0),
    ("acoustic_change", 10.0),
    ("sound_event", 12.0),
    ("acoustic_change", 14.0),
]


def soundtrack(sample_rate: int = 44100, seconds: float = 20.0, seed: int = 0) -> np.ndarray:
    """Mono float32 audio with the events in SOUND_EVENTS."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sample_rate * seconds)) / sample_rate
    f0 = 140 * (1 + 0.03 * np.sin(2 * np.pi * 0.7 * t))
    phase = 2 * np.pi * np.cumsum(f0) / sample_rate
    voiced = sum(np.sin(k * phase) / k * (1.6 if 4 <= k <= 6 else 1.0) for k in range(1, 21))
    syllables = (0.5 * (1 - np.cos(2 * np.pi * 4 * t))) ** 1.5
    speech = (0.12 * voiced + 0.01 * rng.standard_normal(t.size)) * syllables
    chord = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 277.2, 329.6, 440.0))
    band = np.fft.rfftfreq(t.size, 1 / sample_rate)
    hiss = np.fft.irfft(
        np.fft.rfft(rng.standard_normal(t.size)) * ((band > 4000) & (band < 6000)), n=t.size
    )
    music = 0.08 * chord + 0.1 * hiss / np.abs(hiss).max()
    x = np.where(t < 4, speech, 0.0)
    x = np.where((t >= 6) & (t < 10), speech, x)
    x = np.where((t >= 10) & (t < 14), music, x)
    x = np.where(t >= 14, speech, x)
    x = x + 1.8e-4 * rng.standard_normal(t.size)  # a room-noise floor, about -75 dBFS
    click = (t >= 12.0) & (t < 12.005)
    x[click] += 0.9 * rng.standard_normal(int(click.sum()))
    return np.clip(x, -1, 1).astype(np.float32)


def encode_audio(
    path: Path,
    pcm: np.ndarray,
    *,
    sample_rate: int = 44100,
    codec: str = "aac",
    gaps: dict[float, float] | None = None,
) -> Path:
    """Write mono ``pcm``; ``gaps`` maps a time in the audio to seconds of timestamps skipped."""
    with av.open(str(path), "w") as out:
        s = out.add_stream(codec, rate=sample_rate)
        s.codec_context.layout = "mono"
        n = s.codec_context.frame_size or 1024
        for k in range(0, pcm.size - n + 1, n):
            skip = sum(d for at, d in (gaps or {}).items() if k >= at * sample_rate)
            f = av.AudioFrame.from_ndarray(pcm[None, k : k + n], format="fltp", layout="mono")
            f.sample_rate = sample_rate
            f.pts = k + round(skip * sample_rate)
            f.time_base = Fraction(1, sample_rate)
            out.mux(s.encode(f))
        out.mux(s.encode(None))
    return path


def encode(
    path: Path,
    spec: Spec,
    *,
    w: int = W,
    h: int = H,
    fps: int = FPS,
    seconds: int = SECONDS,
    audio_offset_s: float = 0.0,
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
                af.pts = k + round(audio_offset_s * 48000)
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
