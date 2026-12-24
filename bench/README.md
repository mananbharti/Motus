# The benchmark

Does a model answer more questions about a video when MOTUS chooses the frames, for the same tokens?
This folder compares MOTUS with even sampling, the usual FFmpeg recipes and the frame pickers of two
published tools.

What the held-out test decides, and how, was written down before it ran: [PROTOCOL.md](PROTOCOL.md).

## Results of the held-out test

Right answers in %, by Qwen3-VL-2B, on questions the design was never tuned on. N is a budget in
tokens, namely what N frames of 448 px cost. Frames are 320 px long unless a row says 448. Of those
the budget buys 14 for N = 8 and 28 for N = 16, or 13 and 26 on EgoSchema. The first allocator
chose its own sizes.

<!-- results:start -->

| Method | Screens (synthetic), N = 8 | Screens (synthetic), N = 16 | Video-MME, N = 8 | Video-MME, N = 16 | EgoSchema, N = 8 | EgoSchema, N = 16 |
|---|---:|---:|---:|---:|---:|---:|
| MOTUS | 55.2 | 70.8 | 51.8 | 53.9 | 64.5 | 66.5 |
| MOTUS, packets only | 48.6 | 58.7 | 51.2 | 54.4 | 65.8 | 66.8 |
| Even sampling | 39.6 | 50.7 | 53.4 | 54.7 | 65.0 | 67.0 |
| One frame a second, thinned | 38.9 | 51.7 | 52.9 | 56.3 | 65.5 | 67.5 |
| Keyframes | 39.2 | 49.3 | 52.5 | 55.3 | 64.2 | 66.0 |
| Scene score (FFmpeg) | 41.0 | 48.6 | 51.3 | 53.9 | 65.5 | 66.8 |
| mpdecimate (FFmpeg) | 47.6 | 59.4 | 52.3 | 54.7 | 66.0 | 67.0 |
| videoctx | 39.2 | 52.1 | 50.1 | 54.1 | 64.8 | 66.8 |
| claude-real-video | 52.4 | 63.2 | 52.3 | 55.4 | 64.8 | 67.8 |
| MOTUS, 448 px | 50.0 | 63.9 | 51.9 | 52.6 | 64.8 | 67.5 |
| Even sampling, 448 px | 36.5 | 46.2 | 51.1 | 54.9 | 64.8 | 68.8 |
| First allocator, with motion vectors | 44.1 | 54.9 | 47.4 | 49.8 | 60.0 | 60.8 |
| First allocator, packets only | 46.2 | 58.3 | 50.2 | 52.2 | 62.7 | 65.5 |
| No frames, the question alone | 26.7 | -- | 35.3 | -- | 26.5 | -- |

<!-- results:end -->

What the [protocol](PROTOCOL.md) asked, and what came out. Differences are in points, with 95%
intervals from drawing whole videos again, and p-values are corrected for the number of
comparisons.

1. **Brief events.** MOTUS against even sampling, on screens: +15.6 [+9.4, +22.2] points at N = 8
   and +20.1 [+14.9, +25.3] at N = 16. More accurate: **yes**, twice.
2. **Published tools**, on screens. Against videoctx: +16.0 [+9.4, +22.6] and +18.8 [+12.5, +25.0],
   **yes**, twice. Against claude-real-video: +2.8 [−3.1, +9.0] at N = 8, which is **not shown**
   (p = 0.48), and +7.6 [+1.4, +13.5] at N = 16, **yes** (p = 0.04).
3. **No price elsewhere.** On Video-MME and EgoSchema together, 1,111 questions, MOTUS minus even
   sampling is −1.0 [−2.5, +0.5]. At most 3 points worse: **yes**. But no gain either.
4. **What looking is worth.** Against choosing by packet sizes alone, on screens: +6.6
   [+0.7, +12.5] at N = 8, **not shown** (p = 0.056), and +12.2 [+6.2, +18.4] at N = 16, **yes**.
5. **The first allocator**, which MOTUS began with and which was replaced before the test, is
   **worse** than even sampling on Video-MME: −3.7 [−6.9, −0.4] and −5.1 [−8.0, −2.1].
6. **What is said.** On talks, all with matching speech from the same tokens, right answers in % at
   N = 8 and 16: MOTUS 81.2 and 78.1, even sampling 30.2 and 54.2, videoctx 25.0 and 37.5,
   claude-real-video 32.3 and 55.2. More accurate: **yes**, six of six.

### With a larger model

The first three questions again, answered by Qwen3-VL-8B. It was shown the very same frames.

<!-- 8b/results:start -->

| Method | Screens (synthetic), N = 8 | Screens (synthetic), N = 16 | Video-MME, N = 8 | Video-MME, N = 16 | EgoSchema, N = 8 | EgoSchema, N = 16 |
|---|---:|---:|---:|---:|---:|---:|
| MOTUS | 62.5 | 75.3 | 60.2 | 63.3 | 68.8 | 71.5 |
| Even sampling | 44.4 | 59.7 | 59.4 | 62.4 | 70.8 | 71.0 |
| videoctx | 45.5 | 61.1 | -- | -- | -- | -- |
| claude-real-video | 58.0 | 72.2 | -- | -- | -- | -- |
| No frames, the question alone | 24.3 | -- | 42.1 | -- | 34.0 | -- |

<!-- 8b/results:end -->

1. **Brief events.** MOTUS against even sampling: +18.1 [+11.5, +25.0] at N = 8 and +15.6
   [+10.1, +21.5] at N = 16, **yes**, twice.
2. **Published tools.** Against videoctx: +17.0 [+9.7, +24.0] and +14.2 [+8.0, +20.5], **yes**, twice.
   Against claude-real-video: +4.5 [−1.7, +11.1] and +3.1 [−2.8, +8.7], both **not shown**
   (p = 0.46). So the small model's yes at N = 16 did not repeat.
3. **No price elsewhere.** MOTUS minus even sampling is +0.3 [−1.3, +1.9]. At most 3 points worse:
   **yes**. No gain here either.

### Where it loses, and why

- On recordings of a page being scrolled, claude-real-video is ahead: 58.3 to 45.8 at N = 8 and
  75.0 to 70.8 at N = 16, on 48 questions, and 54.2 to 50.0 and 72.9 to 66.7 with the larger model
  ([issue 5](https://github.com/mananbharti/Motus/issues/5)).
- It misses events. At N = 16, 200 of the 288 are on one of its frames. It had looked at 48 more
  and passed them over, and never looked at the other 40. `python -m bench.missed` counts them by
  kind of recording.
- With an event on one of the frames, the 2B model is right 86 to 92% of the time at N = 8 and 16,
  whoever picked it, and the 8B model 91 to 96%. Terminals are the exception: there it is 41 to 62%
  and 50 to 75%, because the print is small at 320 px.
- MOTUS sends smeared frames more often ([issue 6](https://github.com/mananbharti/Motus/issues/6)).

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

The last two are rebuilt from the source of videoctx 0.1.5 and claude-real-video 2.1.0, at a pinned
commit ([`external.py`](external.py)). Only their choice of frames is compared, not their prompts or
their agents.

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

The larger model takes `--backend qwen3vl-8b --ctx 8192` and names of its own, such as
`test-8b-screens`.

Which events a picker catches can be seen without any model or graphics card:
[CONTRIBUTING.md](../CONTRIBUTING.md#a-better-frame-picker) shows how.

## The raw answers

Results are written to `bench/results/`, which git ignores. Those of the held-out test are attached
to [release 0.1.0](https://github.com/mananbharti/Motus/releases/tag/v0.1.0), one line per answer:
ids, frames, tokens, and whether it was right. The texts of the datasets are left out, and so are
letters that would give away their right answers. Those of the development questions are
[in the history](https://github.com/mananbharti/Motus/tree/73ae3f9/bench/results).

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
