"""Container and stream facts, read from headers only (no packet scan, no decoding)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from motus import errors
from motus.codecs import Capabilities, static
from motus.media import codec, is_cover_art, open_media


@dataclass(frozen=True)
class VideoInfo:
    index: int
    codec: str
    profile: str | None
    width: int
    height: int
    fps: float
    duration_s: float
    frames: int  # container's frame count; 0 when the container does not record it
    pix_fmt: str | None


@dataclass(frozen=True)
class AudioInfo:
    index: int
    codec: str
    sample_rate: int
    channels: int
    duration_s: float


@dataclass(frozen=True)
class MediaInfo:
    path: str
    container: str
    size_bytes: int
    duration_s: float
    video: VideoInfo
    audio: AudioInfo | None
    subtitle_streams: int
    capabilities: Capabilities
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["capabilities"] = self.capabilities.to_dict()
        return d


def _seconds(value: int | None, time_base: object) -> float:
    if value is None or time_base is None:
        return 0.0
    return float(value * time_base)  # type: ignore[operator]


def probe(path: str | Path) -> MediaInfo:
    p = Path(path)
    with open_media(p) as container:
        videos = [s for s in container.streams.video if not is_cover_art(s)]
        if not videos:
            raise errors.no_video_stream(str(path))
        v = videos[0]
        cc = v.codec_context
        rate = v.average_rate or v.guessed_rate or v.base_rate
        fps = float(rate) if rate else 0.0
        container_s = container.duration / 1e6 if container.duration else 0.0
        video_s = _seconds(v.duration, v.time_base) or container_s
        video = VideoInfo(
            v.index,
            cc.name,
            getattr(v, "profile", None),
            cc.width,
            cc.height,
            fps,
            video_s,
            int(v.frames or 0),
            getattr(cc, "pix_fmt", None),
        )
        audio = None
        a = next(iter(container.streams.audio), None)
        if a is not None and codec(a) is not None:  # else there is no use in it
            ac = a.codec_context
            audio = AudioInfo(
                a.index,
                ac.name,
                int(ac.sample_rate or 0),
                int(getattr(ac, "channels", 0) or 0),
                _seconds(a.duration, a.time_base) or container_s,
            )
        caps = static(cc.name)
        notes = []
        if not caps.motion_vectors:
            notes.append(
                f"{cc.name}: no motion vectors through FFmpeg; Tier 0 (packet "
                "statistics) only. Re-encode to H.264 for the full signal."
            )
        return MediaInfo(
            str(p.resolve()),
            container.format.name,
            p.stat().st_size,
            container_s or video_s,
            video,
            audio,
            len(container.streams.subtitles),
            caps,
            notes,
        )
