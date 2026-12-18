"""Shared bit-level helpers for the packet parsers."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple


class FrameType(IntEnum):
    UNKNOWN = 0
    I = 1  # noqa: E741  (codec vocabulary)
    P = 2
    B = 3
    REPEAT = 4  # VP9/AV1 "show existing frame": displays an earlier hidden frame, codes nothing


class ParsedFrame(NamedTuple):
    ftype: FrameType
    hidden: bool = False  # packet carries a frame that is decoded but never shown


UNKNOWN = ParsedFrame(FrameType.UNKNOWN, False)


class BitstreamError(ValueError):
    """Raised when header bytes are truncated or malformed."""


def unescape(data: bytes | memoryview, limit: int = 64) -> bytes:
    """Strip H.264/HEVC emulation-prevention bytes (00 00 03 -> 00 00) from the first bytes."""
    out = bytearray()
    zeros = 0
    for b in bytes(data[:limit]):
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


class BitReader:
    """MSB-first bit reader with Exp-Golomb support."""

    __slots__ = ("_data", "_nbits", "pos")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._nbits = len(data) * 8
        self.pos = 0

    def u(self, n: int) -> int:
        if self.pos + n > self._nbits:
            raise BitstreamError("read past end of header bytes")
        v = 0
        for _ in range(n):
            byte = self._data[self.pos >> 3]
            v = (v << 1) | ((byte >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return v

    def flag(self) -> bool:
        return self.u(1) == 1

    def ue(self) -> int:
        zeros = 0
        while self.u(1) == 0:
            zeros += 1
            if zeros > 31:
                raise BitstreamError("Exp-Golomb code too long")
        return (1 << zeros) - 1 + (self.u(zeros) if zeros else 0)

    def se(self) -> int:
        k = self.ue()
        return (k + 1) // 2 if k & 1 else -(k // 2)

    def skip(self, n: int) -> None:
        if self.pos + n > self._nbits:
            raise BitstreamError("skip past end of header bytes")
        self.pos += n


def iter_length_prefixed(data: bytes | memoryview, size_len: int) -> list[memoryview]:
    """Split an AVCC/HVCC sample (length-prefixed NAL units) into NAL units."""
    mv = memoryview(data)
    units: list[memoryview] = []
    i, n = 0, len(mv)
    while i + size_len <= n:
        length = int.from_bytes(mv[i : i + size_len], "big")
        i += size_len
        if length <= 0 or i + length > n:
            break
        units.append(mv[i : i + length])
        i += length
    return units


def iter_annexb(data: bytes | memoryview) -> list[memoryview]:
    """Split an Annex B byte stream (start-code delimited) into NAL units."""
    raw = bytes(data)
    mv = memoryview(raw)
    starts: list[int] = []
    i = raw.find(b"\x00\x00\x01")
    while i != -1:
        starts.append(i + 3)
        i = raw.find(b"\x00\x00\x01", i + 3)
    units: list[memoryview] = []
    for k, s in enumerate(starts):
        e = starts[k + 1] - 3 if k + 1 < len(starts) else len(raw)
        while e > s and raw[e - 1] == 0:  # trailing zero of a 4-byte start code
            e -= 1
        if e > s:
            units.append(mv[s:e])
    return units


def looks_annexb(data: bytes | memoryview) -> bool:
    head = bytes(data[:4])
    return head.startswith(b"\x00\x00\x01") or head == b"\x00\x00\x00\x01"
