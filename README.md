[![The word MOTUS, made of the 3,600 frames of a two-minute video. An AI needs eight.](https://raw.githubusercontent.com/mananbharti/Motus/main/docs/images/banner.jpg)](https://motus-mcp.pages.dev)

# MOTUS

[![PyPI](https://img.shields.io/pypi/v/motus-mcp?label=PyPI&color=ff3b1f)](https://pypi.org/project/motus-mcp/)
[![npm](https://img.shields.io/npm/v/motus-mcp?label=npm&color=ff3b1f)](https://www.npmjs.com/package/motus-mcp)
[![Python](https://img.shields.io/pypi/pyversions/motus-mcp?label=Python)](https://pypi.org/project/motus-mcp/)
[![Tests](https://github.com/mananbharti/Motus/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mananbharti/Motus/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/mananbharti/Motus/blob/main/LICENSE)

**Video input for AI agents, for few tokens.** MOTUS finds the moments of a video that are worth
showing to a vision-language model, before any model sees it. It runs on the CPU, works with every
model that takes images, and comes as an MCP server and a command-line tool.

**[Try it in your browser](https://motus-mcp.pages.dev/#yours)** with a video of your own; nothing is
uploaded. Or read the **[documentation](https://motus-mcp.pages.dev/docs)**.

![Two rows of eight frames from a two-minute recording. The evenly spaced ones miss an error that is on screen for one second. The ones MOTUS chose include it.](https://raw.githubusercontent.com/mananbharti/Motus/main/docs/images/demo.jpg)

*What an agent gets from a two-minute recording of a made-up web shop.*

- **Few tokens.** An agent gets 16 frames unless it asks for more: 1,344 tokens with Claude. One
  frame a second of the recording above would be 10,080.
- **Brief moments.** The compressed file already says when much of the picture changed. MOTUS reads
  that first, without decoding the video, and looks only where it pays.
- **Sound and speech.** Pauses, changes in the sound and speech that matches the question count as
  well. What is said arrives next to the frames it was said at.
- **On your computer.** No graphics card and no account. Only the frames and words that the agent
  asks for leave MOTUS.

> **Status: pre-release.** What is described here works and is tested on Linux, macOS and Windows.
> The results below are from development questions, on which the design was tuned. The held-out test
> is running, and what it will decide was
> [written down beforehand](https://github.com/mananbharti/Motus/blob/main/bench/PROTOCOL.md).

<a id="use-it-from-an-agent-mcp-stdio"></a>

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then add MOTUS to your agent.
In Claude Code:

```bash
claude mcp add motus -- uvx motus-mcp
```

Anywhere else, in the agent's MCP configuration:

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

`npx -y motus-mcp` starts the same server, for those who are used to npm. It needs uv, too.
[Add MOTUS to your agent](https://motus-mcp.pages.dev/docs/agents) has the settings for Claude Desktop,
Codex, Cursor, VS Code, Gemini CLI and Zed.

Then ask about a video: *"Watch ~/Videos/checkout.mp4. Why did the payment fail?"* There is a page on
[debugging from a screen recording](https://motus-mcp.pages.dev/docs/screen-recordings).

## Tools

| Tool | What the agent gets |
|---|---|
| `analyze_video` | the overview, the frames and the speech that matches, in one call |
| `index_video` | one analysis of a file, or of a URL if `yt-dlp` is installed; later calls reuse it |
| `get_video_overview` | segments, sound changes and speech as text, before any frame is spent |
| `query_frames` | the frames with their times, and what is said about the question between them |
| `get_transcript`, `search_moments` | what is said, and where |
| `list_indices`, `delete_index` | the local cache: `$MOTUS_CACHE`, or `~/.cache/motus` |

`query_frames` takes a range, a budget in frames or in the model's own tokens, and the times the
agent has already `seen`. So an agent that is not sure yet can ask again and gets other frames, and
for small print it can ask for a few larger ones from a short range.

Transcripts come from subtitles, in the video or next to it. Without any, the `asr` extra recognises
speech on the CPU: `uvx --from "motus-mcp[asr]" motus-mcp`.

## Command line

```bash
uv tool install motus-mcp    # or: pip install motus-mcp

motus frames clip.mp4 --budget 16 --out frames/
motus frames lecture.mp4 --query "when is the proof finished?"
motus overview lecture.mp4
motus probe clip.mp4 --detect    # what this file's codec gives away
```

## How it works

1. **Read the packets.** Their sizes and times say when much of the picture changed.
2. **Make a shortlist** of keyframes, bursts of data, changes in the sound and matching speech.
3. **Look** at a 64-pixel thumbnail of each of those, and of nothing else.
4. **Spread the budget**, so that rare pictures are in and no long stretch goes without one.

[How MOTUS chooses](https://github.com/mananbharti/Motus/blob/main/docs/how-it-works.md) has the
details, the codecs it reads, and the research it builds on.

## Results so far

Right answers in %, by a small model (Qwen3-VL-2B) on development questions. All methods spend the
same tokens: N is a budget, namely what N frames of 448 px cost.

<!-- results:start scout-320 uniform-320 videoctx-320 claude-real-video-320 -->

| Method | Screens (synthetic), N = 8 | Screens (synthetic), N = 16 | Video-MME, N = 8 | Video-MME, N = 16 |
|---|---:|---:|---:|---:|
| MOTUS | 54.2 | 66.7 | 57.5 | 60.8 |
| Even sampling | 34.7 | 47.2 | 59.2 | 59.2 |
| videoctx | 41.7 | 48.6 | -- | -- |
| claude-real-video | 47.2 | 52.8 | -- | -- |

<!-- results:end -->

MOTUS helps when what matters is brief, as in screen recordings. On ordinary films, how the frames
were chosen made no measurable difference; the two other tools (`--`) are only tried there in the
held-out test. [The benchmark](https://github.com/mananbharti/Motus/tree/main/bench) has every method,
how to reproduce it, and where MOTUS loses.

**Not tested yet:** accuracy with hosted models such as Claude, GPT and Gemini, whose token prices
come from their documentation; real screen recordings, since those in the benchmark are drawn by a
program; downloads with `yt-dlp`; and daily use on macOS and Windows, where so far only the tests
have run.

## Contributing

Send a video that MOTUS gets wrong, bring an idea, or write a picker that catches more.
[CONTRIBUTING.md](https://github.com/mananbharti/Motus/blob/main/CONTRIBUTING.md) says how, and
[these issues](https://github.com/mananbharti/Motus/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)
are waiting for somebody. If you like where this is going, a star helps others find it.

## License

[MIT](https://github.com/mananbharti/Motus/blob/main/LICENSE). Not affiliated with
[thu-ml/Motus](https://github.com/thu-ml/Motus), an unrelated world-model project.

<!-- mcp-name: io.github.mananbharti/motus-mcp -->
