# MOTUS

![The word MOTUS, made of the 3,600 frames of a two-minute video. An AI needs eight.](https://raw.githubusercontent.com/mananbharti/Motus/main/site/public/card.jpg)

**Video input for AI agents, for few tokens.** MOTUS picks the moments of a video that a
vision-language model should see, before any model sees it. It runs on the CPU, works with any
model that takes images, and comes as an MCP server and a command-line tool.

Most tools either sample evenly, and miss what is only up for a moment, or decode the whole
video to compare its frames, which takes minutes on a long one. MOTUS reads the compressed file
first: the size of each packet says when much of the picture changed. That gives a shortlist of
moments, and MOTUS decodes thumbnails of those alone to see which ones differ. It then spreads
the frames so that rare pictures are included and no long stretch goes without one. Pauses and
changes in the sound, and speech that matches the question, count as well.

> **Status: pre-release (0.1).** What is described here works and is tested. The results are
> from development questions, on which the design was tuned; the held-out test is running, and
> what it will decide was written down beforehand in the
> [protocol](https://github.com/mananbharti/Motus/blob/main/bench/PROTOCOL.md).

**You can make it better.** Send a video it gets wrong, bring an idea, or write a picker that
catches more: no model and no graphics card needed.
[How to help](https://github.com/mananbharti/Motus/blob/main/CONTRIBUTING.md) says how. And if you
like where this is going, give it a star, so that others find it.

Not affiliated with [thu-ml/Motus](https://github.com/thu-ml/Motus), an unrelated world-model
project. The name is a working name and may change.

Right answers in %, by a small model (Qwen3-VL-2B) on development questions. N is a budget in
tokens: what N frames of 448 px cost. Frames are 320 px long unless a row says 448 (the first
allocator chose its own sizes), and of those the budget buys 14 for N = 8 and 28 for N = 16.

<!-- results:start -->

| Method | Screens (synthetic), N = 8 | Screens (synthetic), N = 16 | Video-MME, N = 8 | Video-MME, N = 16 |
|---|---:|---:|---:|---:|
| MOTUS | 54.2 | 66.7 | 57.5 | 60.8 |
| MOTUS, packets only | 48.6 | 55.6 | 55.8 | 61.7 |
| Even sampling | 34.7 | 47.2 | 59.2 | 59.2 |
| One frame a second, thinned | 34.7 | 45.8 | -- | -- |
| Keyframes | 36.1 | 45.8 | -- | -- |
| Scene score (FFmpeg) | 31.9 | 50.0 | -- | -- |
| mpdecimate (FFmpeg) | 43.1 | 63.9 | -- | -- |
| videoctx | 41.7 | 48.6 | -- | -- |
| claude-real-video | 47.2 | 52.8 | -- | -- |
| MOTUS, 448 px | 47.2 | 63.9 | 51.7 | 60.8 |
| Even sampling, 448 px | 29.2 | 51.4 | 55.0 | 60.8 |
| First allocator, with motion vectors | 44.4 | 56.9 | 53.3 | 60.0 |
| First allocator, packets only | 50.0 | 63.9 | 51.7 | 58.3 |

<!-- results:end -->

## Use it from an agent (MCP, stdio)

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed:

```
claude mcp add motus -- uvx motus-mcp
```

Hosts with a configuration file take the same command:

```json
{
  "mcpServers": {
    "motus": {
      "command": "uvx",
      "args": ["motus-mcp"]
    }
  }
}
```

From a checkout, it is `uv run --directory /path/to/Motus motus-mcp`.

| Tool | |
|---|---|
| `index_video` | analyse a file once (or a URL, when `yt-dlp` is installed); later calls reuse it |
| `get_video_overview` | segments, sound changes and speech as text, before any frame is spent |
| `query_frames` | the frames, each with its time, and between them what is said about the question; for the whole video or a range, for a budget in frames or in the model's own tokens, and without those already `seen` |
| `get_transcript`, `search_moments` | what is said, and where |
| `analyze_video` | all of it in one call |
| `list_indices`, `delete_index` | the local cache (`$MOTUS_CACHE`, by default `~/.cache/motus`) |

`query_frames` sends 16 frames of 320 px unless told otherwise, a little larger where the model
charges no more for it. That is 1,344 tokens for Claude, by its published prices. An agent that
is not sure yet asks again with `seen`, and gets other frames; for small print it asks for a few
frames of a short range with a larger `max_side`.

When the video has a transcript, a question also brings the speech that matches it, each line
next to the frames it was said at. A small model reads it far better there than in a list after
the frames.

Transcripts come from subtitles (a sidecar file or a track in the video), else from speech
recognition with faster-whisper on the CPU when the `asr` extra is installed.

## Use it from the command line

```
uv tool install motus-mcp                     # or: pip install motus-mcp
motus frames clip.mp4 --budget 16 --out frames/
motus frames lecture.mp4 --query "when is the proof finished?"
motus index lecture.mp4
motus overview lecture.mp4
motus probe clip.mp4 --detect                 # what this file's codec gives away
```

`--picker segments` is the allocator MOTUS started from, on codec statistics alone. The `asr`
extra adds speech recognition (`uv tool install "motus-mcp[asr]"`). Its model downloads on first
use, or set `MOTUS_WHISPER_DIR` to a folder that holds `whisper-base/`.

## How it chooses

1. **Read, don't decode.** One pass over the packets: sizes, times, keyframes. The soundtrack is
   decoded, for pauses and changes. Subtitles are read if there are any.
2. **Shortlist.** Up to 128 keyframes, which decode alone; the largest bursts of data whose
   outcome no keyframe shows; sound changes; the stretches of speech that match the question
   best; and one candidate for every even step in time.
3. **Look.** A 64-pixel thumbnail of each of those, and of nothing else.
4. **Spread.** One moment after another, always the one farthest from all those taken, counting
   time and how much of the picture differs. Moments that the question points at, by time or by
   what is said, count for more. No stretch is left longer than 2.5 even steps.
5. **Say what is said.** Speech that matches the question is printed between the frames, where it
   belongs in time.

With one unchanging picture this comes close to even sampling. In a film, where every shot is new,
looks stop telling moments apart and time decides again.

## Codec support (measured)

| Codec | Packet sizes, frame types | Motion vectors | Per-frame QP |
|---|---|---|---|
| H.264, MPEG-4 Part 2 | yes | yes | yes |
| HEVC, AV1 | yes | no | no |
| VP9 | yes | no | yes |

The default needs packet sizes only. Motion vectors are used by `--detail full`; they take a
full decode, and FFmpeg exports none for HEVC, VP9 and AV1. Measured with PyAV 19.1, whose
bundled FFmpeg does all decoding, so the system's `ffmpeg` is not needed. `motus probe FILE
--detect` measures your file.

## Reproduce the benchmark

Every method's frames go through the same decoder, resize, JPEG encoder and prompt; only the
choice of frames differs. Budgets are matched in tokens, captions included. Interrupted runs
resume, and every answer is logged with its frames, tokens and probabilities.

```
uv sync --extra bench
uv run python -m bench.data fetch                      # models, videos and subtitles, about 52 GB
uv run python -m bench.screens --split test            # makes the synthetic screen recordings
uv run python -m bench.talks --split test              # and the talks (needs espeak-ng)
uv run python -m bench.costs --backend qwen3vl-2b      # measures the model's tokens per image
uv run python -m bench.prep --task screens --split test
uv run python -m bench.run --task screens --split test --backend qwen3vl-2b --untimed \
    --match tokens --budgets 8,16 --name test-2b-screens \
    --methods uniform-320,scout-320,videoctx-320,claude-real-video-320
uv run python -m bench.report bench/results/test-2b-*  # the protocol's questions, answered
```

Baselines: even sampling (`uniform`), one frame a second (`fps1`), keyframes, FFmpeg's scene
score and `mpdecimate` (its rule rebuilt, because PyAV's FFmpeg lacks the filter), and the
frame pickers of two published tools, rebuilt from their source at a pinned commit
(`bench/external.py`):

- `videoctx`: its contact sheet, the middle frame of each shot. The shot detector follows
  PySceneDetect 0.7.4 and was checked piece by piece, not against the library itself.
- `claude-real-video`: the frames it keeps, capped by its own rule. The duplicate filter kept
  the same 4,256 of 5,299 candidates as the tool's own code on 18 videos.

Only their choice of frames is compared, not their prompts or their agents.

The recordings of `screens` and `talks` are drawn by a program and free to use. The videos and
questions of [Video-MME](https://github.com/MME-Benchmarks/Video-MME) (academic research only, not
to be passed on) and [EgoSchema](https://github.com/egoschema/EgoSchema) belong to others: `fetch`
gets them from their publishers, and the result files here hold ids, letters and measurements,
not their texts.

## What has not been tested

- Accuracy with hosted models (Claude, GPT, Gemini). Their prices come from documentation.
- Videos from a real `yt-dlp` download.
- Real screen recordings: the ones in the benchmark are drawn by a program.
- Real use on macOS and Windows. The tests pass there, and with Python 3.11 to 3.14 on Linux, but
  so far MOTUS has only been used on one laptop with Linux.

## Research positioning

MOTUS does not claim to have invented choosing frames from the compressed bitstream.
**CodecSelect** (Zanella et al., arXiv 2611.36681) does so from residual energy and intra-block
ratio, and other work feeds codec signals to the model itself. MOTUS is a tool for agents that
works with any model, uses only what a demultiplexer returns before it looks, and says what it
cost.

## License

[MIT](https://github.com/mananbharti/Motus/blob/main/LICENSE).
