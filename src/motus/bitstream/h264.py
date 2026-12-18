"""H.264 / AVC: picture type from the first slice header (ITU-T H.264, 7.3.3)."""

from __future__ import annotations

from motus.bitstream.common import (
    UNKNOWN,
    BitReader,
    BitstreamError,
    FrameType,
    ParsedFrame,
    iter_annexb,
    iter_length_prefixed,
    unescape,
)

# slice_type % 5 -> picture type (SP counts as P, SI as I)
_SLICE_TYPES = (FrameType.P, FrameType.B, FrameType.I, FrameType.P, FrameType.I)
_SLICE_NALS = (1, 2, 5)  # non-IDR slice, data partition A, IDR slice


class H264Parser:
    """Parses AVCC (MP4/MKV) samples, or Annex B (MPEG-TS, raw) when there is no avcC box."""

    def __init__(self, extradata: bytes | None) -> None:
        self.size_len: int | None = None
        if extradata and len(extradata) >= 7 and extradata[0] == 1:  # avcC configurationVersion
            self.size_len = (extradata[4] & 0x03) + 1

    def parse(self, data: bytes) -> ParsedFrame:
        units = iter_length_prefixed(data, self.size_len) if self.size_len else iter_annexb(data)
        for nal in units:
            if len(nal) < 2 or (nal[0] & 0x1F) not in _SLICE_NALS:
                continue
            try:
                r = BitReader(unescape(nal[1:], 16))
                r.ue()  # first_mb_in_slice
                slice_type = r.ue()
            except BitstreamError:
                return UNKNOWN
            return ParsedFrame(_SLICE_TYPES[slice_type % 5])
        return UNKNOWN
