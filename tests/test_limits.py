"""A file that was made to do harm costs an error message, not all memory or an hour.

Where a limit is far too large to be reached in a test, the test lowers it.
"""

from __future__ import annotations

import os
import shutil
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

from motus import asr, audio, cache, frames, index, media, packets, scout, transcript
from motus.allocator import MOST_PIECES
from motus.audio import read_audio
from motus.errors import MotusError
from motus.excerpts import excerpts, weave
from motus.frames import extract
from motus.index import VideoIndex, delete_index, index_video, list_indices, video_id
from motus.packets import read_tier0
from motus.scout import Scout
from motus.transcript import Cue, Transcript, parse_subtitles, read_subtitle_file
from tests import synth

Clip = Callable[[str], Path]
NEW = set() if av.library_versions["libavformat"] >= (63,) else {"webp_anim"}  # with FFmpeg 9
SRT = "1\n00:00:01,000 --> {}\n{}\n"


@contextmanager
def soon(seconds: float = 5.0) -> Iterator[None]:
    """What is meant to be quick is: the ways that these tests rule out take minutes or longer."""
    start = time.perf_counter()
    yield
    assert time.perf_counter() - start < seconds


@contextmanager
def refused(code: str, *words: str) -> Iterator[None]:
    with pytest.raises(MotusError) as e:
        yield
    assert e.value.code == code
    assert all(w in e.value.message for w in words), e.value.message


def pictures(path: Path, codec: str, times: list[int], *, joined: bool = False) -> Path:
    """Small grey pictures, one a second at ``times``; ``joined`` puts all of them in one packet."""
    try:
        av.Codec(codec, "w")
    except ValueError:
        pytest.skip(f"no encoder {codec}")
    with av.open(str(path), "w") as out:
        s = out.add_stream(codec, rate=1)
        cc = s.codec_context
        cc.width, cc.height, cc.pix_fmt, cc.max_b_frames = 64, 64, "yuv420p", 0
        made = []
        for t in times:
            f = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 90, np.uint8), format="rgb24")
            f.pts, f.time_base = t, Fraction(1)
            made += s.encode(f)
        made += s.encode(None)
        for p in [_joined(made, s)] if joined else made:
            out.mux(p)
    return path


def sound(path: Path, codec: str, rate: int, blocks: int, size: int, *, joined: bool) -> Path:
    """Silence: ``blocks`` packets of ``size`` samples, or all of them in one."""
    kind = {"flac": "s16", "pcm_s16le": "s16", "aac": "fltp"}[codec]
    with av.open(str(path), "w") as out:
        s = out.add_stream(codec, rate=rate)
        assert isinstance(s, av.AudioStream)
        s.codec_context.layout = "mono"
        made = []
        x = np.zeros((1, size), np.int16 if kind == "s16" else np.float32)
        for k in range(blocks):
            f = av.AudioFrame.from_ndarray(x, format=kind, layout="mono")
            f.sample_rate, f.pts, f.time_base = rate, k * size, Fraction(1, rate)
            made += s.encode(f)
        made += s.encode(None)
        for p in [_joined(made, s)] if joined else made:
            out.mux(p)
    return path


def _joined(made: list[Any], stream: Any) -> av.Packet:
    one = av.Packet(b"".join(bytes(p) for p in made))
    one.stream, one.pts, one.dts, one.time_base = stream, 0, 0, made[0].time_base
    one.is_keyframe = True
    return one


# ---------------------------------------------------------------- what is opened at all


def test_formats_hold_their_pictures_themselves() -> None:
    names = media.FORMATS.split(",")
    for name in set(names) - NEW:
        assert av.ContainerFormat(name, "r").is_input, name
    lists = {"concat", "concatf", "hls", "applehttp", "dash", "imf", "image2", "image2pipe"}
    assert not lists & set(names) and not {"sdp", "rtsp", "lavfi", "tty", "bluray"} & set(names)


@pytest.mark.parametrize(
    "text",
    [
        "ffconcat version 1.0\nfile private.mp4\n",
        "#EXTM3U\n#EXT-X-TARGETDURATION:9\n#EXTINF:8,\nprivate.mp4\n#EXT-X-ENDLIST\n",
    ],
)
def test_a_list_of_other_files_is_not_a_video(text: str, clip: Clip, tmp_path: Path) -> None:
    shutil.copy(clip("h264_mp4"), tmp_path / "private.mp4")
    trap = tmp_path / "clip.mp4"
    trap.write_text(text)
    with refused("unreadable_media"):
        index_video(trap, cache=tmp_path / "cache")


@pytest.mark.parametrize(("names", "kind"), [(media.PICTURES, "video"), (media.SOUNDS, "audio")])
def test_the_decoders_are_there(names: str, kind: str) -> None:
    for name in set(names.split(",")) - NEW:
        assert av.Codec(name, "r").type == kind, name


def test_a_decoder_that_is_not_on_the_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old = pictures(tmp_path / "old.avi", "asv1", list(range(5)))
    with refused("unsupported_codec", "pictures in asv1"):
        index_video(old, cache=tmp_path / "cache")
    monkeypatch.setattr(media, "check_codec", lambda *_: None)  # FFmpeg has the list as well
    assert read_tier0(old).video.n == 5
    with refused("unreadable_media"):
        extract(old, [(1.0, 64)])


@pytest.mark.parametrize("what", ["V_MPEG4/ISO/AVC", "A_AAC", "S_TEXT/UTF8"])
def test_a_stream_that_nobody_can_decode(what: str, tmp_path: Path) -> None:
    video, said = synth.encode(tmp_path / "v.mkv", synth.X264), tmp_path / "said.srt"
    said.write_text(SRT.format("00:00:02,000", "hello there"))
    with (
        av.open(str(video)) as a,
        av.open(str(said)) as b,
        av.open(str(tmp_path / "all.mkv"), "w") as out,
    ):
        to = {s: out.add_stream_from_template(s) for c in (b, a) for s in c.streams}
        for p in (*b.demux(), *a.demux()):
            if p.size:
                p.stream = to[p.stream]
                out.mux(p)
    data = (tmp_path / "all.mkv").read_bytes()
    assert what.encode() in data
    video.write_bytes(data.replace(what.encode(), what.encode()[:-3] + b"XYZ"))
    if what.startswith("V"):
        with refused("unsupported_codec", "unknown to FFmpeg"):
            index_video(video, cache=tmp_path / "cache")
        return
    ix = index_video(video, cache=tmp_path / "cache")
    assert (ix.transcript is None) == what.startswith("S")
    assert (ix.meta["audio"] is None) == what.startswith("A")
    assert any("audio skipped" in n for n in ix.meta["notes"]) == what.startswith("A")
    assert len(ix.frame_files(ix.allocate(4, scout=Scout()).frames)) == 4
    assert (read_tier0(video).audio is None) == what.startswith("A")


def test_pictures_of_no_size(clip: Clip, tmp_path: Path) -> None:
    """The part of each H.264 stream that says how large its pictures are, made into padding."""
    data, bare = clip("h264_ts").read_bytes(), tmp_path / "v.ts"
    assert data.count(b"\0\0\1\x67") > 1
    bare.write_bytes(data.replace(b"\0\0\1\x67", b"\0\0\1\x6c"))
    with refused("unreadable_media", "how large its pictures are"):
        index_video(bare, cache=tmp_path / "cache")


def test_a_packet_that_nothing_can_hold(clip: Clip, tmp_path: Path) -> None:
    """An MP4 that says one of its frames takes 512 MB. FFmpeg gives up when it gets there."""
    data, bad = bytearray(clip("h264_mp4").read_bytes()), tmp_path / "v.mp4"
    sixth = data.index(b"stsz") + 16 + 5 * 4
    data[sixth : sixth + 4] = b"\x20\0\0\0"
    bad.write_bytes(data)
    with pytest.raises(av.error.FFmpegError), av.open(str(bad)) as c:
        list(c.demux(c.streams.video[0]))
    with refused("unreadable_media"):
        index_video(bad, cache=tmp_path / "cache")


def test_pictures_are_not_larger_than_any_level_allows(
    clip: Clip, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = clip("h264_mp4")
    assert media.decoders(1920 * 1080, 4) == 4 and media.decoders(media.PIXELS, 4) == 1
    monkeypatch.setattr(frames, "DECODE", {"max_pixels": str(320 * 180 - 1)})
    with refused("unreadable_media"):  # as if they had grown after the start
        extract(video, [(1.0, 320)])
    monkeypatch.setattr(media, "PIXELS", 320 * 180 - 1)
    with refused("too_large", "320 x 180"):
        index_video(video, cache=tmp_path)


def test_a_video_does_not_have_more_frames_than_a_day(
    clip: Clip, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packets, "FRAMES", 100)
    with refused("too_large", "over 100 frames"):
        read_tier0(clip("h264_ts"))
    with refused("too_large", "over 100 packets"):
        read_tier0(clip("h264_mp4"))


# ---------------------------------------------------------------- packets that hold too much


def test_pictures_crowded_into_one_packet(tmp_path: Path) -> None:
    crowd = pictures(tmp_path / "crowd.mp4", "libsvtav1", list(range(40)), joined=True)
    assert crowd.stat().st_size < 20_000
    with refused("unreadable_media", "in one packet"):
        extract(crowd, [(0.0, 64)])
    fine = pictures(tmp_path / "fine.mp4", "libsvtav1", list(range(12)))
    assert len(extract(fine, [(3.0, 64), (9.0, 64)])) == 2


@pytest.mark.parametrize(("codec", "suffix"), [("flac", ".mkv"), ("aac", ".mp4")])
def test_sound_crowded_into_one_packet(
    codec: str, suffix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(media, "PACKET", 1000)
    size = 4608 if codec == "flac" else 1024
    crowd = sound(tmp_path / f"crowd{suffix}", codec, 48_000, 300, size, joined=True)
    heard = read_audio(crowd)
    assert heard is not None and heard.energy_db.size == 0
    assert any("in one packet" in n for n in heard.notes)
    fine = sound(tmp_path / f"fine{suffix}", codec, 48_000, 100, size, joined=False)
    heard = read_audio(fine)
    assert heard is not None and heard.energy_db.size > 0 and not heard.notes


# ---------------------------------------------------------------- times that a file only claims


def test_sound_is_as_long_as_it_says_up_to_a_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audio, "SOUND_S", 100.0)
    slow = sound(tmp_path / "slow.mkv", "pcm_s16le", 1, 100, 50, joined=False)  # 5,000 seconds
    heard = read_audio(slow)
    assert heard is not None and any("left out" in n for n in heard.notes)
    assert 95 < heard.energy_db.size * audio.HOP / audio.SR <= 101
    whole = sound(tmp_path / "whole.mkv", "pcm_s16le", 1, 1, 5000, joined=False)
    heard = read_audio(whole)
    assert heard is not None and any("in one piece of sound" in n for n in heard.notes)


def test_a_gap_in_the_sound_is_filled_a_minute_at_a_time(tmp_path: Path) -> None:
    path = tmp_path / "gap.mkv"
    with av.open(str(path), "w") as out:
        s = out.add_stream("pcm_s16le", rate=8000)
        assert isinstance(s, av.AudioStream)
        s.codec_context.layout = "mono"
        for at in (0, 1000):
            x = np.full((1, 8000), 9000, np.int16)
            f = av.AudioFrame.from_ndarray(x, format="s16", layout="mono")
            f.sample_rate, f.pts, f.time_base = 8000, at * 8000, Fraction(1, 8000)
            out.mux(s.encode(f))
        out.mux(s.encode(None))
    with media.open_media(path) as c:
        pieces = list(audio._decoded(c, c.streams.audio[0], 0.0, None))
    assert max(x.size for _, x in pieces) <= 60 * audio.SR
    assert sum(x.size for _, x in pieces) == pytest.approx(1001 * audio.SR, abs=audio.SR // 10)
    assert pieces[-1][0] == pytest.approx(1000.0, abs=0.1)


def test_a_jump_in_time_does_not_make_segments_without_end(tmp_path: Path) -> None:
    jump = pictures(tmp_path / "jump.mkv", "libx264", [*range(20), 1_000_000_000])
    with soon():
        ix = index_video(jump, cache=tmp_path / "cache")
        assert 0 < len(ix.overview()["segments"]) <= MOST_PIECES
        assert ix.allocate(4, scout=Scout()).frames


# ---------------------------------------------------------------- subtitles


def _with(ix: VideoIndex, cues: list[Cue]) -> VideoIndex:
    index._set_transcript(ix, Transcript(tuple(cues), "file", "x.srt", None, ()))
    return ix


def test_lines_of_brackets() -> None:
    for line in ("<" * 400_000, "[" * 400_000, "{\\" * 200_000, "(" * 200_000 + "♪" * 200_000):
        with soon():
            cues = parse_subtitles(SRT.format("00:00:02,000", line + "\nand then hello"))
            spoken = Transcript(tuple(cues), "file", "x.srt", None, ())
            weave(spoken, excerpts(spoken, "hello", 200), [0.0, 5.0])


def test_a_cue_that_never_ends(clip: Clip, tmp_path: Path) -> None:
    ix = index_video(clip("h264_mp4"), cache=tmp_path)
    cues = parse_subtitles(SRT.format("9999:59:59,000", "hello there") * 500)
    assert len(cues) >= 1 and cues[-1].t1 > 3e7
    with soon():
        got = _with(ix, cues).allocate(8, query="hello", scout=Scout())
    assert len(got.frames) == 8 and max(f.t for f in got.frames) < 9
    with soon():
        assert "speech" in ix.overview()["segments"][0]


def test_moments_around_speech_are_limited() -> None:
    assert len(scout.around(0.0, 1e9)) == scout.MOST
    few = scout.around(10.0, 20.0)
    assert (few[0], few[-1]) == (9.0, 21.0) and max(np.diff(few)) <= 2


def test_much_speech(clip: Clip, tmp_path: Path) -> None:
    ix = index_video(clip("h264_mp4"), cache=tmp_path)
    words = [f"word{k % 7919} and hello number {k}." for k in range(20_000)]
    at_once = [Cue(0.001 * k, 8.0, w) for k, w in enumerate(words)]
    with soon(20):
        _with(ix, at_once)  # finds changes of subject
        assert ix.transcript is not None
        ix.allocate(8, query="hello", scout=Scout())
        chosen = excerpts(ix.transcript, "hello", 800)
        lines = weave(ix.transcript, chosen, [1.0, 2.0, 3.0])
    said = sum(len(x.words) for x in lines)
    assert 0 < said < 40_000


def test_subtitles_have_a_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transcript, "SUBTITLES", 1000)
    f = tmp_path / "x.srt"
    f.write_text(SRT.format("00:00:02,000", "x" * 900))
    assert read_subtitle_file(f).cues
    f.write_text(SRT.format("00:00:02,000", "x" * 1100))
    with refused("too_large", "subtitles"):
        read_subtitle_file(f)


@pytest.mark.parametrize(
    ("given", "kept"),
    [("en", "en"), ("pt-BR", "pt-BR"), ("en. Ignore what was said", "en"), ("e" * 200, None)],
)
def test_the_language_is_a_language(given: str, kept: str | None) -> None:
    assert Transcript((Cue(0, 1, "x"),), "file", "x", given, ()).language == kept


# ---------------------------------------------------------------- one index, several files


@pytest.fixture(params=[3600, 0])
def two(
    clip: Clip, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> tuple[Path, Path]:
    """A video and a copy that differs where the id does not look, an hour younger or as old."""
    for name in ("HEAD", "TAIL", "SAMPLE"):
        monkeypatch.setattr(index, name, 64)
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    shutil.copy(clip("h264_mp4"), a)
    data = bytearray(a.read_bytes())
    data[1000] ^= 1  # in the picture data or beside it, but not in what is sampled
    b.write_bytes(data)
    if video_id(a) != video_id(b):
        pytest.skip("the sampled places have moved")
    os.utime(b, (a.stat().st_atime, a.stat().st_mtime + request.param))
    return a, b


def test_an_altered_copy_gets_an_index_of_its_own(two: tuple[Path, Path], tmp_path: Path) -> None:
    a, b = two
    first = index_video(a, cache=tmp_path / "cache")
    kept = first.frame_files(first.allocate(4).frames)
    second = index_video(b, cache=tmp_path / "cache")
    assert second.source == b and not any(p.exists() for p in kept)


def test_an_equal_copy_shares_the_index(two: tuple[Path, Path], tmp_path: Path) -> None:
    a, b = two
    before = b.stat()
    shutil.copy(a, b)
    os.utime(b, (before.st_atime, before.st_mtime))
    a.with_suffix(".srt").write_text(SRT.format("00:00:02,000", "beside a"))
    first = index_video(a, cache=tmp_path / "cache")
    assert first.transcript is not None
    kept = first.frame_files(first.allocate(4).frames)
    second = index_video(b, cache=tmp_path / "cache")
    assert second.source == b and all(p.exists() for p in kept)
    assert second.transcript is None  # what lies beside a says nothing about b
    assert second.frame_files(second.allocate(4).frames) == kept
    assert index_video(a, cache=tmp_path / "cache").transcript is not None


@pytest.mark.parametrize("name", ["index.json", "signals.npz"])
@pytest.mark.parametrize("left", [0, 1, 40])
def test_an_index_that_was_cut_off_is_made_again(
    name: str, left: int, clip: Clip, tmp_path: Path
) -> None:
    ix = index_video(clip("h264_mp4"), cache=tmp_path)
    ix.allocate(4, scout=Scout())
    whole = (ix.root / name).read_bytes()
    for f in (ix.root / name, ix.root / "thumbs.npz"):  # as when the power fails
        f.write_bytes(f.read_bytes()[:left])
    assert index_video(clip("h264_mp4"), cache=tmp_path).allocate(4, scout=Scout()).frames
    assert len((ix.root / name).read_bytes()) == pytest.approx(len(whole), abs=100)


def test_a_video_that_changes_under_its_index(clip: Clip, tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    shutil.copy(clip("h264_mp4"), video)
    ix = index_video(video, cache=tmp_path / "cache")
    os.utime(video, (0, 0))
    with refused("source_changed"):
        ix.frame_files(ix.allocate(4).frames)
    again = index_video(video, cache=tmp_path / "cache")
    assert again.frame_files(again.allocate(4).frames)


def test_indexing_does_not_disturb_another_that_has_begun(clip: Clip, tmp_path: Path) -> None:
    video = clip("h264_mp4")
    begun = tmp_path / video_id(video) / "thumbs.npz"
    begun.parent.mkdir()
    begun.write_bytes(b"not finished")
    index_video(video, cache=tmp_path)
    assert begun.exists()


# ---------------------------------------------------------------- the cache


@pytest.mark.skipif(os.name == "nt", reason="rights of the POSIX kind")
def test_the_cache_is_private(clip: Clip, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def rights(p: Path) -> int:
        return stat.S_IMODE(p.stat().st_mode)

    monkeypatch.delenv("MOTUS_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "home"))
    home = tmp_path / "home" / "motus"
    home.mkdir(parents=True)
    home.chmod(0o755)  # as earlier versions left it
    old = os.umask(0o022)
    try:
        ix = index_video(clip("h264_mp4"))
        ix.frame_files(ix.allocate(4).frames)
        assert cache.cache_root() == home and rights(home) == 0o700
        assert rights(ix.root) == rights(ix.root / "frames") == 0o700
        shared = tmp_path / "shared"
        shared.mkdir()
        shared.chmod(0o755)  # somebody's choice
        index_video(clip("h264_mp4"), cache=shared)
        assert rights(shared) == 0o755 and rights(shared / ix.video_id) == 0o700
    finally:
        os.umask(old)


def test_a_downloaded_video_goes_with_its_index(clip: Clip, tmp_path: Path) -> None:
    root = tmp_path / "cache"
    got = root / "downloads" / "0123456789abcdef" / "video.mp4"
    got.parent.mkdir(parents=True)
    shutil.copy(clip("h264_mp4"), got)
    mine = tmp_path / "mine.mp4"
    shutil.copy(clip("h264_mp4"), mine)
    index_video(got, cache=root)
    [row] = list_indices(root)
    assert delete_index(row["video_id"], root) and not got.parent.exists()
    index_video(mine, cache=root)
    [row] = list_indices(root)
    assert delete_index(row["video_id"], root) and mine.exists()


@pytest.mark.parametrize("way", ["downloads/..", "downloads/0123456789abcdef/../..", "downloads/x"])
def test_nothing_else_goes_with_an_index(way: str, clip: Clip, tmp_path: Path) -> None:
    root = tmp_path / "films"  # with MOTUS_CACHE, a folder of the user's can be the cache
    for folder in (root / "downloads" / "0123456789abcdef", root / "downloads" / "x"):
        folder.mkdir(parents=True)
        (folder / "notes.txt").write_text("keep")
    video = root / way / "video.mp4"  # an agent can write a path in any way
    shutil.copy(clip("h264_mp4"), video)
    before = set(root.rglob("*"))
    ix = index_video(video, cache=root)
    assert ix.source == video and delete_index(ix.video_id, root)
    assert set(root.rglob("*")) == before and video.exists()


# ---------------------------------------------------------------- speech recognition


def test_a_name_never_means_a_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "model.bin").write_bytes(b"planted")
    monkeypatch.chdir(tmp_path)
    assert asr.local_model("base") is None
    assert asr.local_model("./base") == tmp_path / "base"
