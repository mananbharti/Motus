"""VP9: frame type from the uncompressed header (VP9 bitstream spec, 6.2), superframe-aware.

A VP9 packet may be a superframe holding several frames, typically a hidden alt-ref frame
followed by a shown frame. Hidden frames are large and periodic, so they are flagged.
"""

from __future__ import annotations

from motus.bitstream.common import BitReader, BitstreamError, FrameType, ParsedFrame


def split_superframe(data: bytes | memoryview) -> list[memoryview]:
    mv = memoryview(data)
    n = len(mv)
    if n == 0:
        return []
    marker = mv[-1]
    if marker & 0xE0 == 0xC0:
        frames = (marker & 0x7) + 1
        mag = ((marker >> 3) & 0x3) + 1
        index_size = 2 + mag * frames
        if n >= index_size and mv[n - index_size] == marker:
            out: list[memoryview] = []
            p, offset = n - index_size + 1, 0
            for _ in range(frames):
                size = int.from_bytes(mv[p : p + mag], "little")
                p += mag
                out.append(mv[offset : offset + size])
                offset += size
            return out
    return [mv]


def parse_vp9(data: bytes) -> ParsedFrame:
    ftype, hidden, repeat = FrameType.UNKNOWN, False, False
    for frame in split_superframe(data):
        try:
            r = BitReader(bytes(frame[:8]))
            if r.u(2) != 2:  # frame_marker
                continue
            profile = r.u(1) | (r.u(1) << 1)
            if profile == 3:
                r.skip(1)
            if r.flag():  # show_existing_frame: repeats a decoded frame, nothing new coded
                repeat = True
                continue
            key = r.u(1) == 0
            show = r.flag()
            r.skip(1)  # error_resilient_mode
            intra_only = (not key) and (not show) and r.flag()
        except BitstreamError:
            continue
        t = FrameType.I if key or intra_only else FrameType.P
        hidden |= not show
        if ftype == FrameType.UNKNOWN or t == FrameType.I:
            ftype = t
    if ftype == FrameType.UNKNOWN and repeat:
        ftype = FrameType.REPEAT
    return ParsedFrame(ftype, hidden)
