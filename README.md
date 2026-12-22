# MOTUS

**Codec-domain video input allocator for AI agents.** MOTUS reads a video's compressed
bitstream (packet sizes, frame types, motion vectors) and its audio track, and decides which
frames a vision-language model should see, and at what resolution, before any model sees a
pixel. It runs on CPU, works with any VLM, and will be exposed to agents as an MCP server.

Not affiliated with [thu-ml/Motus](https://github.com/thu-ml/Motus), an unrelated world-model
project. The name is a working name and may change.

> **Status: pre-release, under active development.** Only what is listed as working below
> exists. There are no accuracy results yet: no model has answered a question through MOTUS.

## What works today

| Piece | State |
|---|---|
| Probe: container and stream facts from headers | working, tested |
| Tier 0: one demux pass, per-packet size, time, keyframe flag | working, tested |
| Frame types (I/P/B) parsed from packet headers, no decoding: H.264, HEVC, VP9, AV1, MPEG-4 Part 2, MPEG-2 | working; tested against decoder-reported types on synthetic encodes |
| Codec capability detection (motion vectors, QP) on the actual file | working, tested |
| Novelty v0: packet bytes + keyframes, robust z-scores | working, tested; weights not yet fitted |
| Tier 1: per-frame motion-vector mean, p95, near-zero fraction and spread, plus mean QP | working, tested; chunked parallel decoding checked identical to one sequential pass |
| Full novelty (motion terms + bytes + keyframes) | working, tested; weights not yet fitted |
| Allocator: segments, water-filling over novelty mass, resolution tiers (master doc 5.5) | working, tested on synthetic curves; not yet evaluated on any benchmark |
| Allocator candidates beyond the doc: frames at calm points within segments instead of novelty peaks (peaks land mid-transition on real footage), and tiers from spatial detail (intra-coding cost) that never spend more pixels than all frames at the middle tier | working, tested on synthetic curves; checked by eye on 2 real videos; the Video-MME dev split decides whether they replace the doc's rules |
| Frame extraction at chosen times, in display geometry (pixel aspect, rotation) | working; tested bit-exact against sequential decoding, MP4 and MPEG-TS |
| `motus frames`: file to chosen, extracted frames | working; a 95 s 720p clip takes 0.8 s end to end |
| Audio signals: sound activity, spectral flux, change points (pause ends, acoustic changes, sound events), no model needed | working; tested on synthetic soundtracks with known events, timestamp gaps and delayed audio in MP4, MPEG-TS and MKV; 425x to 577x realtime on 13 real clips |
| Transcripts from subtitles: a given file, a sidecar (`name.srt`, `name.en.vtt`), or an embedded text stream | working, tested (SubRip, WebVTT, YouTube rolling captions, MKV); MP4 `mov_text` is read the same way but untested |
| Semantic change points (lexical TextTiling) and query relevance (BM25) on the transcript | working, tested on synthetic transcripts; not yet evaluated on real speech |
| Fusion: audio and semantic boundaries with the doc's audio-boundary bonus; query reweighting | working, tested end to end on synthetic clips; not yet evaluated on any benchmark |
| Speech recognition for videos without subtitles: faster-whisper on CPU (int8), Silero VAD, cues tightened to word timestamps, on the same clock as the frames; kept across re-indexing, replaced by subtitles found later; a missing or failing recogniser is recorded, never fatal | working; tested against a stand-in (call arguments, timing, caching, failures) and with the real `base` model. First minute of 8 dev videos: on the 5 with clear English speech it found 84 to 99% of the subtitle file's words, in 1.8 to 3.1 s per minute of audio; it missed speech under loud music (5% on one sports clip); the other two are mostly music and a Russian vlog |
| Index and cache: content-addressed, reused across renames, rebuilt on format change | working, tested |
| MCP server: the doc's 7 tools plus `delete_index`, structured errors, inline or saved frames | working; contract-tested in memory and over stdio |
| Benchmark harness: Video-MME and EgoSchema loaders; uniform, 1 fps, keyframe, FFmpeg scene-score and mpdecimate baselines; the frame pickers of videoctx and claude-real-video; MOTUS variants and ablations; llama.cpp server backend; resumable runner; cluster-bootstrap CIs and McNemar tests | working; tested against a stand-in server, and the real Qwen3-VL-2B answers on the GPU (its token cost per image is measured exactly); no accuracy results yet |

## Codec support (measured)

Measured with PyAV 19.1 (bundled FFmpeg, libavcodec 63.24) by decoding with motion-vector and
encoding-parameter export switched on. `motus probe FILE --detect` re-measures on your file.

| Codec | Frame types from packets | Motion vectors | Per-frame QP |
|---|---|---|---|
| H.264 | yes | yes | yes |
| MPEG-4 Part 2 | yes | yes | yes |
| HEVC | yes | no | no |
| VP9 | yes | no | yes |
| AV1 | yes | no | no |

Codecs without motion vectors run on packet statistics only, and MOTUS says so in its output.
MOTUS decodes with PyAV's bundled FFmpeg, so it does not depend on the system `ffmpeg`.

## Tier 0 speed (synthetic clips, not yet real footage)

On an Intel Core i7-14650HX, a 10-minute 1080p30 H.264 clip (NVENC, B-frames, AAC) takes
0.23 s for the full Tier 0 pass including frame-type parsing and novelty: about 2,600x
realtime. The file was in the OS page cache; cold-disk and real-footage numbers will replace
this. Reproduce with `python scripts/gate_p0.py VIDEO`.

## Tier 1 speed

Motion vectors need a real decode. Measured on the same CPU with 4 decoders, median of 3 runs,
each result checked identical to a single sequential pass (`python scripts/gate_p1.py VIDEO`):

| Footage | Tier 1 speed |
|---|---|
| 5 real Video-MME clips, 1280x720 H.264 (30-95 s) | 82x to 175x realtime |
| 3 real Video-MME clips, 640x360 H.264 | 257x to 276x realtime |
| Synthetic 10-minute 1920x1080 H.264 | 41x realtime |

The master doc's bar is 3x realtime at 1080p. No real 1080p clip has been measured yet.

FFmpeg's frame-threaded H.264 decoder exported wrong motion vectors for some B-frames, and
different ones on each run, in our tests (3 to 15 of 192 frames on a B-frame clip; none with one
thread). MOTUS therefore never uses frame threading for this pass: it splits the file at
keyframes and decodes the chunks concurrently, each single-threaded.

## Try it (development install)

```
uv sync --extra bench
uv run motus probe clip.mp4 --detect
uv run motus tier0 clip.mp4 --mode per_type
uv run motus tier1 clip.mp4 --mode per_type
uv run motus frames clip.mp4 --budget 16 --out frames/
uv run motus frames lecture.mp4 --budget 16 --query "when is the proof finished?"
uv run motus index lecture.mp4 --detail full
uv run motus overview lecture.mp4
```

Speech recognition for videos without subtitles is the `asr` extra (`uv sync --extra asr`, or
`pip install 'motus-mcp[asr]'`). `--whisper-model` picks the model (`base` by default, `small`
is slower and more accurate, `none` skips it); its weights download on first use, or set
`MOTUS_WHISPER_DIR` to a folder holding `whisper-base/` and the like.

## Use it from an agent (MCP, stdio)

Not on PyPI yet, so point the agent at this checkout:

```
claude mcp add motus -- uv run --directory /path/to/Motus motus-mcp
```

Tools: `index_video`, `get_video_overview`, `query_frames`, `get_transcript`,
`search_moments`, `analyze_video`, `list_indices`, `delete_index`. The server tells the agent to
read the overview before spending frames and to cite frames by timestamp. Analyses are cached
by content in `$MOTUS_CACHE` (default `~/.cache/motus`), so a second question about the same
video costs milliseconds. URLs work when `yt-dlp` is installed (tested with a stand-in script,
not against a live site). Transcripts come from subtitles (sidecar or embedded), else from
speech recognition when the `asr` extra is installed (`whisper_model` on `index_video` and
`analyze_video`); `index_video` says which, or why there is none.

## Benchmark (`bench/`)

Every method's frames go through the same decoder, resize, JPEG encoder and prompt (lmms-eval's
Qwen3-VL wording); only which frames, and how large, differ. Rows log measured prompt tokens and
time per stage, and reruns resume where they stopped. Every download resumes after a dropped
connection and is checked against pinned sizes and hashes, the `asr` extra's wheels included
(taken from `uv.lock`), since a plain `uv sync` restarts dropped downloads from the first byte.

```
uv sync --extra bench
uv run python -m bench.data fetch                 # staged downloads: models, ASR, subtitles, videos
uv pip install --offline --no-index --find-links models/wheels faster-whisper  # ASR, once fetched
uv run python -m bench.costs --backend qwen3vl-2b  # measure the model's tokens per image
uv run python -m bench.prep --split dev --jobs 5  # optional: scan and index videos in parallel
uv run python -m bench.run --task videomme --split dev --backend qwen3vl-2b \
    --methods uniform,fps1,keyframe,scene,mpdecimate,videoctx,claude-real-video,motus,motus-fast \
    --budgets 8,16
uv run python -m bench.score bench/results/videomme-dev-qwen3vl-2b-none-frames
```

`--subtitles sampled` puts the cues shown at each method's frames in the prompt (lmms-eval's
"sampled" mode), and only then may selectors read subtitles. `--match tokens` gives every method
the visual tokens of N frames at 448 px instead of N frames; MOTUS variants fit their tiers to
that cap, lowering the least important frames when over it and raising the most important when
under it. `--plan-only` measures selection without a VLM. After `bench.prep`, runs report no
preparation times, because jobs that compete for the CPU cannot be timed fairly. The `mpdecimate` baseline
reimplements FFmpeg's rule in NumPy, because PyAV's FFmpeg build lacks the filter, so its timing
is not FFmpeg's.

Two published tools for agents are baselines too, rebuilt from their source at a pinned commit
(`bench/external.py`). Only their choice of frames is compared, not their prompts, image sizes
or agent loops:

- `videoctx`: its contact sheet, the middle frame of each shot, shots thinned evenly. The shot
  detector follows PySceneDetect 0.7.4; its colour conversion and resize agree with independent
  implementations to a rounding step, and its cuts are tested on synthetic clips. Not yet
  compared with the real library.
- `claude-real-video`: the frames it keeps, capped with its own `--max-frames` rule. It runs the
  tool's exact `ffmpeg` command (so it needs `ffmpeg` on PATH); on 18 dev videos the duplicate
  filter kept the same 4,256 of 5,299 candidates as the tool's own code. One call to its MCP tool
  shows the *first* frames it kept instead (12 by default) and leaves paging to the agent; that
  is not benchmarked, because in a single-call test it would be a straw man.

## Research positioning

MOTUS does not claim to invent codec-domain frame selection. Selecting frames from signals in
the compressed bitstream was shown by **CodecSelect** (Zanella et al., arXiv 2611.36681), and
**CoPE-VideoLM** (arXiv 2602.13191) uses codec primitives at the token level. MOTUS aims to be a
usable, model-agnostic tool built on the signals FFmpeg exposes publicly. It does not use
CodecSelect's residual-energy or intra-block-ratio signals, which FFmpeg's public API does not
export.

## License

MIT. See [LICENSE](LICENSE).
