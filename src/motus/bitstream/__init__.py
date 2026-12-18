"""Frame types straight from compressed packets, without decoding.

Each parser reads a few header bytes of one demuxed packet and reports the coded picture type
(I, P or B) plus whether the packet carries a frame that is never shown (VP9/AV1 hidden
reference frames). This is what lets Tier 0 normalise packet sizes by frame type for free.

Supported: H.264, HEVC, VP9, AV1, MPEG-4 Part 2, MPEG-2. Anything else reports UNKNOWN and
Tier 0 falls back to the container's keyframe flag.
"""

from __future__ import annotations

from collections.abc import Callable

from motus.bitstream.common import FrameType, ParsedFrame

FrameParser = Callable[[bytes], ParsedFrame]


def make_parser(codec: str, extradata: bytes | None) -> FrameParser | None:
    """Return a packet parser for ``codec`` (FFmpeg decoder name), or None if unsupported."""
    if codec == "h264":
        from motus.bitstream.h264 import H264Parser

        return H264Parser(extradata).parse
    if codec == "hevc":
        from motus.bitstream.hevc import HevcParser

        return HevcParser(extradata).parse
    if codec in ("vp9", "libvpx-vp9"):
        from motus.bitstream.vp9 import parse_vp9

        return parse_vp9
    if codec in ("av1", "libdav1d", "libaom-av1"):
        from motus.bitstream.av1 import Av1Parser

        return Av1Parser(extradata).parse
    if codec == "mpeg4":
        from motus.bitstream.mpeg import parse_mpeg4

        return parse_mpeg4
    if codec in ("mpeg2video", "mpeg1video"):
        from motus.bitstream.mpeg import parse_mpeg2

        return parse_mpeg2
    return None


__all__ = ["FrameParser", "FrameType", "ParsedFrame", "make_parser"]
