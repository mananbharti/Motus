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

### On real websites

The screens above are drawn by a program. Is the lead there on real pages, too? **No: videoctx is
ahead there.** This was asked after the results above were known, by
[rules](PROTOCOL.md#added-on-24-december-2026-in-the-evening-real-websites) written down before the
recordings existed.

There are 72 recordings of 2, 4 and 8 minutes, with 216 questions. In them somebody reads Wikipedia,
looks through the photos of Wikimedia Commons, a practice bookshop or the documentation of Python,
moves a map of OpenStreetMap, or sketches on a drawing board. Three times something else is in front
for 1 to 16 seconds, and a question asks what it was. **The websites, the desktop and its recorder are
real; the person is a script.** Half of the recordings are H.264 and half VP8, the two formats that
GNOME writes. Right answers in %, by Qwen3-VL-2B:

<!-- sites/results:start -->

| Method | Real websites, N = 8 | Real websites, N = 16 |
|---|---:|---:|
| MOTUS | 56.5 | 69.4 |
| MOTUS, packets only | 44.9 | 54.6 |
| Even sampling | 54.6 | 63.9 |
| mpdecimate (FFmpeg) | 48.6 | 56.5 |
| videoctx | 71.8 | 79.2 |
| claude-real-video | 50.9 | 64.4 |
| No frames, the question alone | 22.7 | -- |

<!-- sites/results:end -->

By Qwen3-VL-8B, from the very same frames:

<!-- sites/8b/results:start -->

| Method | Real websites, N = 8 | Real websites, N = 16 |
|---|---:|---:|
| MOTUS | 56.9 | 69.0 |
| MOTUS, packets only | 40.7 | 50.0 |
| Even sampling | 55.6 | 65.7 |
| mpdecimate (FFmpeg) | 45.4 | 55.6 |
| videoctx | 73.6 | 81.5 |
| claude-real-video | 47.2 | 65.3 |
| No frames, the question alone | 22.2 | -- |

<!-- sites/8b/results:end -->

7. **Real websites.** What MOTUS gets right minus what the other does, in points:

   | Against | 2B, N = 8 | 2B, N = 16 | 8B, N = 8 | 8B, N = 16 |
   |---|---:|---:|---:|---:|
   | Even sampling | +1.9 [−5.1, +9.3] | +5.6 [−1.9, +13.0] | +1.4 [−5.1, +7.9] | +3.2 [−2.3, +9.3] |
   | videoctx | −15.3 [−23.6, −6.5] | −9.7 [−17.1, −2.3] | −16.7 [−24.5, −8.3] | −12.5 [−19.0, −5.6] |
   | claude-real-video | +5.6 [−1.9, +13.0] | +5.1 [−1.9, +12.0] | +9.7 [+2.8, +16.2] | +3.7 [−2.8, +10.2] |

   More accurate than even sampling: **not shown**, in none of four cases. Than videoctx: **no, it is
   worse**, four times of four. Than claude-real-video: **yes** once, with the larger model at N = 8
   (p = 0.045), and not shown three times.

How often the small model was right, by how long the event was there, and in brackets on how many of
the events there was a frame, all in %:

<!-- sites/seconds:start scout-320 uniform-320 videoctx-320 claude-real-video-320 -->

| Method | N | All | 1 s | 2 s | 4 s | 8 s | 16 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| MOTUS | 8 | 56 (41) | 41 (20) | 37 (23) | 51 (35) | 65 (51) | 88 (77) |
| MOTUS | 16 | 69 (59) | 48 (32) | 51 (40) | 72 (53) | 81 (77) | 95 (95) |
| Even sampling | 8 | 55 (42) | 34 (14) | 30 (26) | 49 (28) | 67 (63) | 93 (81) |
| Even sampling | 16 | 64 (59) | 32 (23) | 37 (30) | 60 (51) | 93 (91) | 98 (100) |
| videoctx | 8 | 72 (68) | 59 (50) | 65 (65) | 70 (65) | 77 (77) | 88 (84) |
| videoctx | 16 | 79 (78) | 61 (57) | 72 (70) | 84 (86) | 88 (91) | 91 (88) |
| claude-real-video | 8 | 51 (34) | 39 (16) | 42 (30) | 49 (33) | 63 (47) | 63 (44) |
| claude-real-video | 16 | 64 (54) | 59 (39) | 56 (49) | 63 (56) | 70 (65) | 74 (63) |

<!-- sites/seconds:end -->

**Why.** MOTUS takes a look where the most data arrives. Of the 288 events on the drawn screens, 278
begin with a burst of data. Of the 216 on real pages only 95 do: a page that loads bit by bit brings
no more data than one that is being scrolled. So at N = 16, MOTUS had never looked at 74 of the events
and had passed over another 14 that it had looked at. videoctx compares every picture with the one
before, and a new page is a cut to it. It had 169 of the events on a frame, MOTUS 128. MOTUS is ahead
only on the drawing board, where little else changes: with the small model 86.1% at both budgets, to
50.0% and 63.9%. Whoever picked the frames, with the event on one of them both models are right 94 to
100% of the time.

### How long it takes

Median seconds from a new file to the 28 frames of the first question, on the processor of a laptop
(Core i7-14650HX) that did nothing else, with at most 8 threads. These are development videos: 24
screen recordings of 2 to 16 minutes, 8 clips of 3 minutes from EgoSchema, and from Video-MME 6 short
videos (1 to 2 minutes), 6 medium ones (5 to 14) and 4 long ones (33 to 42).

<!-- times:start -->

| Method | Screens | EgoSchema | Video-MME, short | Video-MME, medium | Video-MME, long |
|---|---:|---:|---:|---:|---:|
| MOTUS | 0.6 | 0.4 | 0.4 | 1.9 | 5.2 |
| MOTUS, packets only | 0.2 | 0.2 | 0.4 | 1.4 | 3.5 |
| Even sampling | 0.3 | 0.4 | 0.3 | 0.4 | 0.4 |
| Keyframes | 0.1 | 0.2 | 0.1 | 0.3 | 0.4 |
| Scene score (FFmpeg) | 1.6 | 1.2 | 1.0 | 5.3 | 20.1 |
| mpdecimate (FFmpeg) | 2.4 | 1.3 | 1.2 | 6.8 | 25.2 |
| videoctx | 3.6 | 3.4 | 1.8 | 11.4 | 43.5 |
| claude-real-video | 3.2 | 1.6 | 1.3 | 6.9 | 27.2 |
| First allocator, with motion vectors | 0.5 | 1.7 | 1.2 | 7.7 | 28.0 |

<!-- times:end -->

- Even sampling and keyframes are the fastest on long videos: they look at nothing but the frames they
  send.
- To compare all frames, a method has to decode the whole video. MOTUS decodes what it takes a look
  at, and the sound, which is more than half of its time in a long film.
- The next question about the same video takes any of them less than half a second. The model itself
  needs 0.8 seconds to answer from 28 frames, on the laptop's graphics card.
- videoctx and claude-real-video are timed as they are rebuilt here, not as whole tools. The second
  one runs the `ffmpeg` that is installed. This was the static build of 7.0.2: the 9.0.3 from Fedora
  decodes H.264 on a single thread and took almost five times as long for the films.
- **WebM recordings made by GNOME are slow**, which is a fault of version 0.1.0a2: they have a single
  keyframe, and MOTUS goes back to it for nearly every picture. For the development recordings of real
  websites, 2 and 4 minutes long, it takes 12 and 28 seconds in VP8 (WebM). In H.264 it takes 0.3, and
  videoctx's way 0.7 and 1.1. Two VP8 recordings of 8 minutes took 41 and 136 seconds for 16 frames,
  although all their pictures can be decoded in 3 to 4.

### Where it loses, and why

- [On real websites](#on-real-websites), videoctx is ahead by 10 to 17 points.
- On recordings of a page being scrolled, claude-real-video is ahead: 58.3 to 45.8 at N = 8 and
  75.0 to 70.8 at N = 16, on 48 questions, and 54.2 to 50.0 and 72.9 to 66.7 with the larger model
  ([issue 5](https://github.com/mananbharti/Motus/issues/5)).
- It misses events. On the drawn screens at N = 16, 200 of the 288 are on one of its frames. It had looked at 48 more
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
| Sites | real websites, filmed by the desktop's own recorder while **a script** uses them, by `sites.py` | 216 | the pages belong to others: film your own |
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
  the same 4,256 of 5,299 candidates as the tool's own code on 18 videos. Which frames it keeps also
  depends a little on the version of `ffmpeg`. The test used 9.0.3; with 7.0.2 it was right on 52.1%
  and 61.1% on screens, instead of 52.4% and 63.2%.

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
uv run python -m bench.sites --split test              # films websites (GNOME, Chromium, 2 hours)
uv run python -m bench.costs --backend qwen3vl-2b      # measures the model's tokens per image
uv run python -m bench.prep --task screens --split test
uv run python -m bench.run --task screens --split test --backend qwen3vl-2b --untimed \
    --match tokens --budgets 8,16 --name test-2b-screens \
    --methods uniform-320,scout-320,videoctx-320,claude-real-video-320
uv run python -m bench.report bench/results/test-2b-*  # the protocol's questions, answered
uv run python -m bench.run --task screens --split dev --backend qwen3vl-2b --plan-only \
    --match tokens --budgets 16 --cache bench/cache/quiet --name times \
    --methods uniform-320,scout-320                    # how long it takes, on an idle machine
```

The larger model takes `--backend qwen3vl-8b --ctx 8192` and names of its own, such as
`test-8b-screens`. The websites take `--task sites` and a report of their own:
`bench.report bench/results/sites-2b`.

Which events a picker catches can be seen without any model or graphics card:
[CONTRIBUTING.md](../CONTRIBUTING.md#a-better-frame-picker) shows how.

## The raw answers

Results are written to `bench/results/`, which git ignores. Those of the held-out test, the
development questions and the measured times are attached to
[version 0.1.0a2](https://github.com/mananbharti/Motus/releases/tag/v0.1.0a2), one line per answer:
ids, frames, tokens, and whether it was right. The texts of the datasets are left out, and so are
letters that would give away their right answers. The answers on real websites are newer and not
among them.

## What is where

| File | |
|---|---|
| `run.py`, `prep.py` | runs methods against a model; does their work per video ahead of that |
| `methods.py`, `external.py`, `native.py` | the methods, the two published tools, and two inner loops in C |
| `speech.py`, `prompt.py`, `vlm.py` | speech within the budget, the prompt, and local models through llama.cpp |
| `screens.py`, `talks.py` | the two synthetic sets |
| `sites.py`, `desk.py` | the recordings of real websites: what opens when, and the desktop it happens on |
| `tasks.py`, `splits/`, `data/` | questions, splits, and fetching from pinned sources |
| `score.py`, `report.py` | statistics, and the answers to the protocol's questions |
| `missed.py`, `smeared.py`, `moments.py`, `moments_score.py` | where and why MOTUS misses, and what a better choice could gain |
| `costs.py`, `token_costs.json` | a local model's tokens per image, measured |
| `share.py` | cuts the datasets' words and right letters out of results before they are passed on |
