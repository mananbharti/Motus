# How MOTUS chooses

Most tools either sample a video evenly, and miss what is only up for a moment, or decode all of it
to compare its frames, which takes minutes on a long one. MOTUS starts with what the compressed file
says for free.

```mermaid
flowchart LR
    file[(video)] --> packets[packet sizes,<br>times, keyframes]
    file --> sound[pauses and changes<br>in the sound]
    file --> speech[subtitles, or<br>recognised speech]
    question([question]) --> speech
    packets --> list[shortlist]
    sound --> list
    speech --> list
    list --> looks[64-pixel<br>thumbnails]
    looks --> spread[spread over time<br>and appearance]
    spread --> out([frames, times,<br>matching speech])
```

1. **Read, don't decode.** One pass over the packets gives sizes, times and keyframes. A video is
   stored as changes, so a large packet means that much of the picture is new. The soundtrack is
   decoded, for pauses and changes. Subtitles are read if there are any.
2. **Shortlist.** Up to 128 keyframes, which decode alone; the largest bursts of data whose outcome
   no keyframe shows; changes in the sound; the stretches of speech that match the question best; and
   one candidate for every even step in time.
3. **Look.** A 64-pixel thumbnail of each of those, and of nothing else.
4. **Spread.** One moment after another, always the one farthest from all those taken, counting time
   and how much of the picture differs. Moments that the question points at, by time or by what is
   said, count for more. No stretch is left longer than 2.5 even steps.
5. **Say what is said.** Speech that matches the question is printed between the frames, where it
   belongs in time. A small model reads it far better there than in a list after the frames.

With one unchanging picture this comes close to even sampling. In a film, where every shot is new,
looks stop telling moments apart, and time decides again.

`--picker segments` is the allocator MOTUS started from, on codec statistics alone.

## Tokens

A budget can be given in frames or in the tokens of the model that will see them. The rules are the
published ones for Claude, GPT and Gemini, in [`tokens.py`](../src/motus/tokens.py). Unless told
otherwise, `query_frames` sends 16 frames of 320 px, a little larger where the model charges no more
for it.

## Codecs

| Codec | Packet sizes, frame types | Motion vectors | Per-frame QP |
|---|---|---|---|
| H.264, MPEG-4 Part 2 | yes | yes | yes |
| HEVC, AV1 | yes | no | no |
| VP9 | yes | no | yes |

The default needs packet sizes only. Motion vectors are used by `--detail full`; they take a full
decode, and FFmpeg exports none for HEVC, VP9 and AV1. This was measured with PyAV 19.1, whose bundled
FFmpeg does all decoding, so the system's `ffmpeg` is not needed. `motus probe FILE --detect` measures
your file.

## Speech recognition

With the `asr` extra, faster-whisper recognises speech on the CPU when a video has no subtitles. Its
model downloads on first use. To use one you already have, set `MOTUS_WHISPER_DIR` to a folder that
holds `whisper-base/`. Long videos are recognised an hour at a time.

## Limits

MOTUS reads what phones, cameras, browsers and editors write. For other formats the error message says
how to convert them. Beyond these limits it gives an error message, too, or leaves out the rest and
says so.

| | At most |
|---|---|
| Pictures | 8192 × 4352 pixels |
| A video | 6 million frames, more than a day at 60 a second |
| Its sound | 24 hours |
| Subtitles | 16 MB |
| Frames in one answer | 256, and 163 at 1280 × 720 |
| A transcript in one answer | 40,000 characters; `next_t0` leads to the next part |
| A download with `yt-dlp` | 30 minutes, 10 GB, no live streams |

An index belongs to a file as it was. If the file changes, `index_video` makes a new one.

## Related work

MOTUS does not claim to have invented choosing frames from the compressed bitstream.
[CodecSelect](https://arxiv.org/abs/2611.36681) (Zanella et al.) does so from residual energy and
intra-block ratio, and other work, such as [CoPE-VideoLM](https://arxiv.org/abs/2602.13191), feeds
codec signals to the model itself. MOTUS is a tool for agents that works with any model, uses only
what a demultiplexer returns before it looks, and says what it cost.
