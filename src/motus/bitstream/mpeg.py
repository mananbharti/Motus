"""MPEG-4 Part 2 (VOP header) and MPEG-1/2 (picture header) picture types."""

from __future__ import annotations

from motus.bitstream.common import UNKNOWN, FrameType, ParsedFrame

_VOP = b"\x00\x00\x01\xb6"
_PICTURE = b"\x00\x00\x01\x00"
_MPEG4_TYPES = (FrameType.I, FrameType.P, FrameType.B, FrameType.P)  # S-VOP counts as P
_MPEG2_TYPES = {1: FrameType.I, 2: FrameType.P, 3: FrameType.B}


def parse_mpeg4(data: bytes) -> ParsedFrame:
    raw = bytes(data)
    i = raw.find(_VOP)
    if i < 0 or i + 4 >= len(raw):
        return UNKNOWN
    return ParsedFrame(_MPEG4_TYPES[raw[i + 4] >> 6])


def parse_mpeg2(data: bytes) -> ParsedFrame:
    raw = bytes(data)
    i = raw.find(_PICTURE)
    if i < 0 or i + 5 >= len(raw):
        return UNKNOWN
    return ParsedFrame(_MPEG2_TYPES.get((raw[i + 5] >> 3) & 7, FrameType.UNKNOWN))
