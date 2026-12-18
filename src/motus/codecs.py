"""Which signals each codec exposes through FFmpeg's public API.

Static table: measured on 2026-12-16 with PyAV 19.1 (bundled libavcodec 63.24) by decoding
synthetic clips with ``flags2=+export_mvs`` and ``export_side_data=venc_params``.
``detect()`` re-measures on the actual file and FFmpeg build, which is the ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av

from motus.bitstream import make_parser


@dataclass(frozen=True)
class Capabilities:
    codec: str
    frame_types: bool  # Tier 0 can read I/P/B from packet headers
    motion_vectors: bool  # Tier 1 motion-vector statistics available
    qp: bool  # per-frame quantiser available
    measured: bool  # True when checked on this file, False when from the static table

    @property
    def tier(self) -> int:
        return 1 if self.motion_vectors else 0

    def to_dict(self) -> dict[str, object]:
        return {
            "codec": self.codec,
            "frame_types": self.frame_types,
            "motion_vectors": self.motion_vectors,
            "qp": self.qp,
            "measured": self.measured,
            "tier": self.tier,
        }


# codec -> (motion_vectors, qp), from the measurement described in the module docstring
_MEASURED: dict[str, tuple[bool, bool]] = {
    "h264": (True, True),
    "mpeg4": (True, True),
    "hevc": (False, False),
    "vp9": (False, True),
    "av1": (False, False),
    "libdav1d": (False, False),
}


def static(codec: str) -> Capabilities:
    mv, qp = _MEASURED.get(codec, (False, False))
    return Capabilities(codec, make_parser(codec, None) is not None, mv, qp, measured=False)


def detect(path: str | Path, frames: int = 16) -> Capabilities:
    """Decode the first ``frames`` frames with side-data export on and see what arrives."""
    with av.open(str(path)) as container:
        stream = next(s for s in container.streams.video if not _is_cover_art(s))
        cc = stream.codec_context
        cc.options = {"flags2": "+export_mvs", "export_side_data": "venc_params"}
        mv = qp = False
        for n, frame in enumerate(container.decode(stream)):
            kinds = " ".join(str(k) for k in frame.side_data)
            mv |= "MOTION_VECTORS" in kinds
            qp |= "VIDEO_ENC_PARAMS" in kinds
            if n + 1 >= frames or (mv and qp):
                break
        return Capabilities(cc.name, make_parser(cc.name, None) is not None, mv, qp, measured=True)


def _is_cover_art(stream: av.stream.Stream) -> bool:
    disposition = int(getattr(stream, "disposition", 0) or 0)
    return bool(disposition & int(av.stream.Disposition.attached_pic))
