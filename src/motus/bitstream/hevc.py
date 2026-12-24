"""HEVC / H.265: picture type from the first slice segment header (ITU-T H.265, 7.3.6.1).

The slice header carries ``num_extra_slice_header_bits`` from the PPS before ``slice_type``,
so PPS NAL units are tracked from the hvcC box and from the stream itself.
"""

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

_PPS = 34
_SLICE_TYPES = {0: FrameType.B, 1: FrameType.P, 2: FrameType.I}


def _nal_type(nal: memoryview | bytes) -> int:
    return (nal[0] >> 1) & 0x3F


class HevcParser:
    def __init__(self, extradata: bytes | None) -> None:
        self.size_len: int | None = None
        self.extra_bits: dict[int, int] = {}  # pps id -> num_extra_slice_header_bits
        if extradata and len(extradata) > 23 and extradata[0] == 1:  # hvcC
            self.size_len = (extradata[21] & 0x03) + 1
            self._scan_hvcc(extradata)
        elif extradata:
            for nal in iter_annexb(extradata):
                if len(nal) > 2 and _nal_type(nal) == _PPS:
                    self._pps(nal)

    def _scan_hvcc(self, ed: bytes) -> None:
        i, n_arrays = 23, ed[22]
        for _ in range(n_arrays):
            if i + 3 > len(ed):
                return
            nal_type, count = ed[i] & 0x3F, int.from_bytes(ed[i + 1 : i + 3], "big")
            i += 3
            for _ in range(count):
                length = int.from_bytes(ed[i : i + 2], "big")
                nal = ed[i + 2 : i + 2 + length]
                i += 2 + length
                if nal_type == _PPS and len(nal) > 2:
                    self._pps(memoryview(nal))

    def _pps(self, nal: memoryview) -> None:
        try:
            r = BitReader(unescape(nal[2:], 16))
            pps_id = r.ue()
            r.ue()  # pps_seq_parameter_set_id
            r.skip(2)  # dependent_slice_segments_enabled_flag, output_flag_present_flag
            if pps_id < 64:  # there are no others, though a file can say so
                self.extra_bits[pps_id] = r.u(3)
        except BitstreamError:
            pass

    def parse(self, data: bytes) -> ParsedFrame:
        units = iter_length_prefixed(data, self.size_len) if self.size_len else iter_annexb(data)
        for nal in units:
            if len(nal) < 3:
                continue
            t = _nal_type(nal)
            if t == _PPS:
                self._pps(nal)
                continue
            if t > 21 or 10 <= t <= 15:  # non-VCL or reserved VCL
                continue
            try:
                r = BitReader(unescape(nal[2:], 24))
                if not r.flag():  # not the first slice segment of the picture
                    return UNKNOWN
                if 16 <= t <= 23:
                    r.skip(1)  # no_output_of_prior_pics_flag
                pps_id = r.ue()
                r.skip(self.extra_bits.get(pps_id, 0))
                slice_type = r.ue()
            except BitstreamError:
                return UNKNOWN
            if 16 <= t <= 21:  # IRAP pictures are intra by definition
                return ParsedFrame(FrameType.I)
            return ParsedFrame(_SLICE_TYPES.get(slice_type, FrameType.UNKNOWN))
        return UNKNOWN
