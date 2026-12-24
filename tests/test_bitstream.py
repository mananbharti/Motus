from __future__ import annotations

import pytest

from motus.bitstream import FrameType, make_parser
from motus.bitstream.av1 import _leb128, iter_obus
from motus.bitstream.common import (
    BitReader,
    BitstreamError,
    iter_annexb,
    iter_length_prefixed,
    unescape,
)
from motus.bitstream.hevc import HevcParser
from motus.bitstream.mpeg import parse_mpeg2, parse_mpeg4
from motus.bitstream.vp9 import split_superframe
from motus.packets import read_tier0
from tests import synth

# ---------------------------------------------------------------- bit-level units


def test_exp_golomb() -> None:
    # bits: 1 | 010 | 011 | 00100 | 00101  ->  ue: 0, 1, 2, 3, 4
    r = BitReader(bytes([0b10100110, 0b01000010, 0b10000000]))
    assert [r.ue() for _ in range(5)] == [0, 1, 2, 3, 4]


def test_signed_exp_golomb() -> None:
    # ue codes 1, 2, 3, 4 map to se +1, -1, +2, -2
    r = BitReader(bytes([0b01001100, 0b10000101, 0b00000000]))
    assert [r.se() for _ in range(4)] == [1, -1, 2, -2]


def test_reader_bounds() -> None:
    r = BitReader(b"\xff")
    r.u(8)
    with pytest.raises(BitstreamError):
        r.u(1)
    with pytest.raises(BitstreamError):
        BitReader(b"\x00\x00\x00\x00\x00").ue()


def test_unescape_removes_emulation_prevention() -> None:
    assert unescape(b"\x00\x00\x03\x01\x00\x00\x03\x00") == b"\x00\x00\x01\x00\x00\x00"
    assert unescape(b"\x01\x03\x00\x03") == b"\x01\x03\x00\x03"


def test_nal_splitting() -> None:
    avcc = b"\x00\x00\x00\x02\x65\x88" + b"\x00\x00\x00\x01\x41"
    assert [bytes(u) for u in iter_length_prefixed(avcc, 4)] == [b"\x65\x88", b"\x41"]
    annexb = b"\x00\x00\x00\x01\x09\xf0\x00\x00\x01\x65\x88\x00"
    assert [bytes(u) for u in iter_annexb(annexb)] == [b"\x09\xf0", b"\x65\x88"]


def test_h264_slice_type_from_handmade_nal() -> None:
    parse = make_parser("h264", None)
    assert parse is not None
    # Annex B, NAL type 5 (IDR), first_mb=0 ('1'), slice_type=7 ('0001000') -> I
    assert parse(b"\x00\x00\x01\x65" + bytes([0b10001000, 0])).ftype == FrameType.I
    # NAL type 1, first_mb=0, slice_type=1 ('010') -> B
    assert parse(b"\x00\x00\x01\x41" + bytes([0b10100000])).ftype == FrameType.B
    assert parse(b"\x00\x00\x01\x09\xf0").ftype == FrameType.UNKNOWN  # no slice at all


def test_hevc_keeps_no_more_parameter_sets_than_there_can_be() -> None:
    parser = HevcParser(None)
    for k in range(1000):
        code = f"{k + 1:b}"  # Exp-Golomb: as many zeros before it as it has digits, less one
        bits = "0" * (len(code) - 1) + code + "1" + "00" + "010"
        nal = int(bits.ljust(40, "1"), 2).to_bytes(5, "big")
        parser.parse(b"\x00\x00\x01\x44\x01" + nal)  # 34 << 1: a picture parameter set
    assert parser.extra_bits == dict.fromkeys(range(64), 2)


def test_mpeg_picture_headers() -> None:
    # MPEG-2 picture header: temporal_reference (10 bits) then picture_coding_type (3 bits)
    assert parse_mpeg2(b"\x00\x00\x01\x00\x00" + bytes([0b00011000])).ftype == FrameType.B
    assert parse_mpeg2(b"\x00\x00\x01\x00\x00" + bytes([0b00001000])).ftype == FrameType.I
    # MPEG-4 VOP: vop_coding_type in the top two bits after the start code
    assert parse_mpeg4(b"\x00\x00\x01\xb6" + bytes([0b01000000])).ftype == FrameType.P
    assert parse_mpeg4(b"junk").ftype == FrameType.UNKNOWN


def test_vp9_superframe_split() -> None:
    frame_a, frame_b = b"\xaa" * 3, b"\xbb" * 5
    marker = 0b11000001  # 2 frames, 1 byte per size
    data = frame_a + frame_b + bytes([marker, 3, 5, marker])
    assert [bytes(f) for f in split_superframe(data)] == [frame_a, frame_b]
    assert [bytes(f) for f in split_superframe(b"\x82\x49")] == [b"\x82\x49"]


def test_av1_obu_walk() -> None:
    assert _leb128(memoryview(b"\xe5\x8e\x26"), 0) == (624485, 3)
    # temporal delimiter (type 2, size 0) then padding (type 15) with a 2-byte payload
    obus = list(iter_obus(bytes([0x12, 0x00, 0x7A, 0x02, 0xAB, 0xCD])))
    assert [(t, bytes(p)) for t, p in obus] == [(2, b""), (15, b"\xab\xcd")]


def test_unsupported_codec_has_no_parser() -> None:
    assert make_parser("prores", None) is None


# ---------------------------------------------- parser vs decoder on real encodes

EXACT = ["h264_mp4", "h264_ts", "hevc_mp4", "mpeg4_mp4", "mpeg2_ts"]
INTRA_ONLY_CHECK = ["vp9_webm", "av1_mp4"]  # these decoders report I vs P only


def _parsed_by_pts(path: object) -> dict[int, FrameType]:
    v = read_tier0(path, audio=False).video  # type: ignore[arg-type]
    return {int(p): FrameType(int(t)) for p, t in zip(v.pts, v.ftype, strict=True)}


@pytest.mark.parametrize("key", EXACT)
def test_frame_types_match_decoder(clip, key: str) -> None:  # type: ignore[no-untyped-def]
    path = clip(key)
    truth = synth.decoded_types(path)
    parsed = _parsed_by_pts(path)
    assert set(truth) == set(parsed), "packet and frame timestamps must line up"
    mismatches = {p: (truth[p], parsed[p].name) for p in truth if truth[p] != parsed[p].name}
    assert not mismatches, f"{len(mismatches)} mismatches, e.g. {list(mismatches.items())[:5]}"
    if synth.SPECS[key].bframes:
        assert FrameType.B in parsed.values()


@pytest.mark.parametrize("key", INTRA_ONLY_CHECK)
def test_intra_flags_match_decoder(clip, key: str) -> None:  # type: ignore[no-untyped-def]
    path = clip(key)
    truth = synth.decoded_types(path)
    parsed = _parsed_by_pts(path)
    shared = set(truth) & set(parsed)
    assert len(shared) >= 0.9 * len(truth)
    # REPEAT packets display an earlier hidden frame; the decoder labels that frame, not the packet
    coded = [p for p in shared if parsed[p] != FrameType.REPEAT]
    wrong = [p for p in coded if (truth[p] == "I") != (parsed[p] == FrameType.I)]
    assert not wrong, f"intra mismatch at pts {wrong[:5]}"
    assert all(t != FrameType.UNKNOWN for t in parsed.values())
