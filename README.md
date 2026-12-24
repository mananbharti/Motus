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

> **Status: early version.** What is described here works, and its tests pass on Linux, macOS and
> Windows. [What hasn't been tested yet](#not-tested-yet) is listed, too.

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
Codex, Cursor, VS Code, Gemini CLI and Zed. uvx keeps the version it fetched first;
`uvx motus-mcp@latest --version` gets the newest.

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

## Results

Right answers in %, by a small model (Qwen3-VL-2B), on questions the design was never tuned on.
What the test decides was
[written down before it ran](https://github.com/mananbharti/Motus/blob/main/bench/PROTOCOL.md). All
methods spend the same tokens: N is a budget that buys 14 small frames at N = 8 and 28 at N = 16.

<!-- results:start scout-320 uniform-320 videoctx-320 claude-real-video-320 -->

| Method | Screens (synthetic), N = 8 | Screens (synthetic), N = 16 | Video-MME, N = 8 | Video-MME, N = 16 | EgoSchema, N = 8 | EgoSchema, N = 16 |
|---|---:|---:|---:|---:|---:|---:|
| MOTUS | 55.2 | 70.8 | 51.8 | 53.9 | 64.5 | 66.5 |
| Even sampling | 39.6 | 50.7 | 53.4 | 54.7 | 65.0 | 67.0 |
| videoctx | 39.2 | 52.1 | 50.1 | 54.1 | 64.8 | 66.8 |
| claude-real-video | 52.4 | 63.2 | 52.3 | 55.4 | 64.8 | 67.8 |

<!-- results:end -->

- **Brief events on a drawn screen:** clearly ahead. With 2,007 tokens a question, MOTUS gets further
  than even sampling with 3,955 (70.8% to 62.5%).
- **Brief events on real websites:** no lead. The way of videoctx is ahead, with 71.8% to 56.5% at N = 8
  and 79.2% to 69.4% at N = 16, and MOTUS is not shown to be better than even sampling. There a new page
  often brings no more data than scrolling does.
  [216 questions](https://github.com/mananbharti/Motus/tree/main/bench#on-real-websites) about real
  websites on a real desktop; the person is a script.
- **Speech that explains a picture:** clearly ahead. In made-up talks, the model is right on 81.2%
  with MOTUS and on 30.2% with even sampling and the same speech.
- **Films and everyday clips:** no measurable difference, whoever picks the frames.
- **Speed:** on a laptop's processor, the first 28 frames of a three-minute clip are ready after 0.4
  seconds, and those of a film of about 40 minutes after 5.2. The ways of claude-real-video and
  videoctx go through every frame, which takes 27.2 and 43.5 seconds for the film. Even sampling looks
  at nothing first and needs 0.4.
- **A larger model** (Qwen3-VL-8B), shown the same frames, gets more right on drawn screens: 62.5% and
  75.3% with MOTUS, 44.4% and 59.7% with even sampling. On real websites it sees what the small one
  does: 56.9% and 69.0% with MOTUS, 73.6% and 81.5% with videoctx's way.
- **The closest rival** on the drawn screens is claude-real-video. MOTUS's lead over it is clear only
  at N = 16 with the small model, and on pages that scroll that tool does better.

[The benchmark](https://github.com/mananbharti/Motus/tree/main/bench) has every method, how to
reproduce it, and where MOTUS loses. [Compared with others](https://motus-mcp.pages.dev/docs/compare)
says which video tool fits when.

<a id="not-tested-yet"></a>
**Not tested yet:** accuracy with hosted models such as Claude, GPT and Gemini, whose token prices
come from their documentation; recordings of people at work, since on the real websites it is a script
that reads and clicks; downloads with `yt-dlp`; and daily use on macOS and Windows, where so far only
the tests have run.

## Contributing

Send a video that MOTUS gets wrong, bring an idea, or write a picker that catches more.
[CONTRIBUTING.md](https://github.com/mananbharti/Motus/blob/main/CONTRIBUTING.md) says how, and
[these issues](https://github.com/mananbharti/Motus/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)
are waiting for somebody. If you like where this is going, a star helps others find it.

## License

[MIT](https://github.com/mananbharti/Motus/blob/main/LICENSE). Not affiliated with
[thu-ml/Motus](https://github.com/thu-ml/Motus), an unrelated world-model project.

<!-- mcp-name: io.github.mananbharti/motus-mcp -->
