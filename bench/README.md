# The benchmark

Does a model answer more questions about a video when MOTUS chooses the frames, for the same tokens?
This folder compares MOTUS with even sampling, the usual FFmpeg recipes and the frame pickers of two
published tools.

What the held-out test decides, and how, was written down before it ran: [PROTOCOL.md](PROTOCOL.md).

## Results so far

Right answers in %, by Qwen3-VL-2B, on **development questions**, on which the design was tuned. The
held-out test is running. N is a budget in tokens, namely what N frames of 448 px cost. Frames are
320 px long unless a row says 448, and of those the budget buys 14 for N = 8 and 28 for N = 16. The
first allocator chose its own sizes.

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

MOTUS is ahead on screen recordings, where what matters is brief. On ordinary films it makes no
measurable difference. It does no better than even sampling
[on pages that scroll](https://github.com/mananbharti/Motus/issues/5), and it sends
[smeared frames](https://github.com/mananbharti/Motus/issues/6) more often.

## The questions

| Set | What it is | Test split | Terms |
|---|---|---:|---|
| Screens | **synthetic** screen recordings of 2 to 16 minutes with brief events, drawn by `screens.py` | 288 | free to use |
| Talks | **synthetic** talks through numbered pages, where only the voice says what each is about, by `talks.py` | 96 | free to use |
| [Video-MME](https://github.com/MME-Benchmarks/Video-MME) | ordinary videos, from under a minute to an hour | 711 | academic research only, not to be passed on |
| [EgoSchema](https://github.com/egoschema/EgoSchema) | three-minute first-person clips | 400 | names no licence |

The videos and questions of the last two belong to others. `python -m bench.data fetch` gets them from
their publishers. The splits are in [`splits/`](splits).

## The methods

Every method's frames go through the same decoder, resize, JPEG encoder and prompt. Only the choice of
frames differs. Budgets are matched in tokens, captions included.

- `scout`: MOTUS as it ships. `motus-fast`: its first version, from packet sizes alone.
- `uniform`: even sampling. `fps1`: one frame a second, thinned. `keyframe`: keyframes.
- `scene`, `mpdecimate`: FFmpeg's scene score and its filter for near-duplicates. The rule of the
  second is rebuilt here, because PyAV's FFmpeg lacks the filter.
- `videoctx`: that tool's contact sheet, the middle frame of each shot. Its shot detector follows
  PySceneDetect 0.7.4 and was checked piece by piece, not against the library itself.
- `claude-real-video`: the frames that tool keeps, capped by its own rule. The duplicate filter kept
  the same 4,256 of 5,299 candidates as the tool's own code on 18 videos.

The last two are rebuilt from their source at a pinned commit ([`external.py`](external.py)). Only
their choice of frames is compared, not their prompts or their agents.

## Run it yourself

It takes a graphics card with 8 GB, llama.cpp's `llama-server` and about 52 GB for models, videos and
subtitles. Every download is checked against a list of checksums. An interrupted run goes on where it
stopped, and every answer is logged with its frames, tokens and probabilities.

```bash
uv sync --extra bench
uv run python -m bench.data fetch                      # about 52 GB
uv run python -m bench.screens --split test            # draws the screen recordings
uv run python -m bench.talks --split test              # and the talks (needs espeak-ng)
uv run python -m bench.costs --backend qwen3vl-2b      # measures the model's tokens per image
uv run python -m bench.prep --task screens --split test
uv run python -m bench.run --task screens --split test --backend qwen3vl-2b --untimed \
    --match tokens --budgets 8,16 --name test-2b-screens \
    --methods uniform-320,scout-320,videoctx-320,claude-real-video-320
uv run python -m bench.report bench/results/test-2b-*  # the protocol's questions, answered
```

Which events a picker catches can be seen without any model or graphics card:
[CONTRIBUTING.md](../CONTRIBUTING.md#a-better-frame-picker) shows how.

## The raw answers

Results are written to `bench/results/`, which git ignores. Those behind the table above are
[in the history](https://github.com/mananbharti/Motus/tree/73ae3f9/bench/results), one line per answer.
They hold ids, letters and measurements, not the texts of the datasets. Those of the held-out test will
be attached to release 0.1.0, without letters where these would give away a dataset's right answers.

## What is where

| File | |
|---|---|
| `run.py`, `prep.py` | runs methods against a model; does their work per video ahead of that |
| `methods.py`, `external.py`, `native.py` | the methods, the two published tools, and two inner loops in C |
| `speech.py`, `prompt.py`, `vlm.py` | speech within the budget, the prompt, and local models through llama.cpp |
| `screens.py`, `talks.py` | the two synthetic sets |
| `tasks.py`, `splits/`, `data/` | questions, splits, and fetching from pinned sources |
| `score.py`, `report.py` | statistics, and the answers to the protocol's questions |
| `missed.py`, `smeared.py`, `moments.py`, `moments_score.py` | where and why MOTUS misses, and what a better choice could gain |
| `costs.py`, `token_costs.json` | a local model's tokens per image, measured |
| `share.py` | cuts the datasets' words and right letters out of results before they are passed on |
