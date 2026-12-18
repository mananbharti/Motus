"""AV1: frame type from OBU frame headers (AV1 spec, 5.9.2), temporal-unit aware.

A temporal unit may hold several frames, typically a hidden alt-ref plus a shown frame.
"""

from __future__ import annotations

from collections.abc import Iterator

from motus.bitstream.common import BitReader, BitstreamError, FrameType, ParsedFrame

_SEQUENCE_HEADER, _FRAME_HEADER, _FRAME = 1, 3, 6


def _leb128(mv: memoryview, i: int) -> tuple[int, int]:
    value = 0
    for k in range(8):
        if i + k >= len(mv):
            raise BitstreamError("truncated leb128")
        b = mv[i + k]
        value |= (b & 0x7F) << (7 * k)
        if not b & 0x80:
            return value, k + 1
    raise BitstreamError("leb128 too long")


def iter_obus(data: bytes | memoryview) -> Iterator[tuple[int, memoryview]]:
    mv = memoryview(data)
    i, n = 0, len(mv)
    while i < n:
        header = mv[i]
        i += 1
        obu_type = (header >> 3) & 0xF
        if (header >> 2) & 1:  # obu_extension_flag
            i += 1
        if (header >> 1) & 1:  # obu_has_size_field
            size, used = _leb128(mv, i)
            i += used
        else:
            size = n - i
        if i + size > n:
            raise BitstreamError("truncated OBU")
        yield obu_type, mv[i : i + size]
        i += size


class Av1Parser:
    def __init__(self, extradata: bytes | None) -> None:
        self.reduced_still_picture_header = False
        if extradata and len(extradata) > 4 and extradata[0] & 0x80:  # av1C marker
            self._scan(memoryview(extradata)[4:])

    def _scan(self, data: memoryview) -> None:
        try:
            for obu_type, payload in iter_obus(data):
                if obu_type == _SEQUENCE_HEADER:
                    self._sequence_header(payload)
        except BitstreamError:
            pass

    def _sequence_header(self, payload: memoryview) -> None:
        r = BitReader(bytes(payload[:2]))
        r.skip(4)  # seq_profile, still_picture
        self.reduced_still_picture_header = r.flag()

    def parse(self, data: bytes) -> ParsedFrame:
        ftype, hidden, repeat = FrameType.UNKNOWN, False, False
        try:
            for obu_type, payload in iter_obus(data):
                if obu_type == _SEQUENCE_HEADER:
                    self._sequence_header(payload)
                    continue
                if obu_type not in (_FRAME_HEADER, _FRAME):
                    continue
                if self.reduced_still_picture_header:
                    t, show = FrameType.I, True
                else:
                    r = BitReader(bytes(payload[:2]))
                    if r.flag():  # show_existing_frame
                        repeat = True
                        continue
                    frame_type = r.u(2)  # KEY, INTER, INTRA_ONLY, SWITCH
                    show = r.flag()
                    t = FrameType.I if frame_type in (0, 2) else FrameType.P
                hidden |= not show
                if ftype == FrameType.UNKNOWN or t == FrameType.I:
                    ftype = t
        except BitstreamError:
            pass
        if ftype == FrameType.UNKNOWN and repeat:
            ftype = FrameType.REPEAT
        return ParsedFrame(ftype, hidden)
