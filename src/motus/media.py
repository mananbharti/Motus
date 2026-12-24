"""Opening a media file that may come from anybody.

FFmpeg knows hundreds of formats and goes by what a file holds, not by its name. Some formats are
lists that name other files, so a line of text called ``clip.mp4`` could make it open whatever that
line says. MOTUS therefore names the formats it opens, each of which holds its pictures itself, and
FFmpeg may read nothing but files.

The limits lie above anything that was made to be watched. They are there so that a crafted file
costs an error message and not the memory of the computer.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import av

from motus import errors
from motus.bitstream.av1 import pictures

FORMATS = (  # FFmpeg's names for the readers of containers, and of bare streams without one
    "mov,matroska,webm,avi,mpegts,mpeg,flv,live_flv,asf,ogg,mxf,nut,rm,wtv,dv,gxf,nuv,ivf,gif,"
    "apng,webp_anim,"
    "h264,hevc,vvc,av1,obu,m4v,mpegvideo,vc1,dirac,mjpeg,yuv4mpegpipe"
)

PIXELS = 8192 * 4352  # in a picture: the most in level 6.2 of H.264, HEVC and AV1
FRAMES = 6_000_000  # in a video: a whole day at 60 a second has 5.2 million
SOUND_S = 24 * 3600.0  # of a soundtrack
SUBTITLES = 16 << 20  # bytes of subtitles; a day of speech with a time for every word has less
LAYERS = 8  # pictures in a packet
PACKET = 64 << 10  # bytes of compressed sound in a packet: a frame in a real file has a tenth
LOSSLESS = 2 << 20  # the same for what keeps every sample
SYNCS = 64  # FLAC frames in a packet, by a mark of two bytes that also turns up by chance

_READ = {"format_whitelist": FORMATS, "protocol_whitelist": "file"}
# for decoders: pictures can grow in the middle of a video, and a frame of sound can claim hours
DECODE = {"max_pixels": str(PIXELS)}
DECODE_SOUND = {"max_samples": str(1 << 23)}  # over all channels


def is_cover_art(stream: av.stream.Stream) -> bool:
    disposition = int(getattr(stream, "disposition", 0) or 0)
    return bool(disposition & int(av.stream.Disposition.attached_pic))


def open_media(path: str | Path) -> av.container.InputContainer:
    """``av.open`` for a file from anywhere; raises only :class:`~motus.errors.MotusError`."""
    if not Path(path).is_file():
        raise errors.input_not_found(str(path))
    try:
        container = av.open(f"file:{path}", options=_READ)
    except av.error.ArgumentError as e:  # what FFmpeg says to a format that is not on the list
        raise errors.unreadable(str(path), "not in a format that holds a video") from e
    except av.error.FFmpegError as e:
        raise errors.unreadable(str(path), e.strerror or str(e)) from e
    for s in container.streams.video:
        w, h = s.codec_context.width, s.codec_context.height
        if w * h > PIXELS and not is_cover_art(s):
            container.close()
            raise errors.too_large(str(path), f"pictures of {w} x {h} pixels")
    return container


def check_packet(packet: av.Packet[Any], path: str | Path) -> None:
    """Refuse a packet that would unpack to far more than one belongs in it: PyAV hands over all
    that a packet holds at once, however much that is."""
    stream: Any = packet.stream
    codec = stream.codec_context.name
    if not packet.size:  # the last one, which only asks for what is left
        crowded = False
    elif stream.type == "video":
        crowded = "av1" in codec and pictures(memoryview(packet)) > LAYERS
    elif codec.startswith(("pcm_", "adpcm_")):  # as large as it looks
        crowded = False
    elif codec == "flac":
        data = bytes(packet)
        marks = data.count(b"\xff\xf8") + data.count(b"\xff\xf9")
        crowded = marks > SYNCS or packet.size > LOSSLESS
    else:
        crowded = packet.size > (LOSSLESS if codec in ("alac", "tta", "wavpack") else PACKET)
    if crowded:
        raise errors.unreadable(str(path), f"too much {codec} in one packet")


def decoded(container: av.container.InputContainer, stream: Any, path: str | Path) -> Iterator[Any]:
    """``container.decode(stream)`` with that check."""
    for packet in container.demux(stream):
        check_packet(packet, path)
        yield from packet.decode()


def decoders(pixels: int, workers: int) -> int:
    """How many of ``workers`` decoders may run at once. Each holds a dozen or more pictures, so
    together theirs may be as large as one of the largest allowed: four of 4K, one of 8K."""
    return max(1, min(workers, PIXELS // max(pixels, 1)))
