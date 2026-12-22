# What the held-out questions will decide

Written on 22 December 2026, before any method had chosen a frame or answered a question on a
test split, and before the test recordings existed. The code is frozen at the commit that adds
this file (local tag `design-freeze`). Whatever comes out is reported, losses included.

## Questions

| Set | Videos | Questions | |
|---|---:|---:|---|
| Video-MME, test split | 237 | 711 | 79 short, 79 medium, 79 long; real footage |
| EgoSchema public answers, test split | 400 | 400 | three-minute first-person clips |
| Screens, test split | 96 | 288 | **synthetic** screen recordings (`bench/screens.py`, seeds `test-*`) |

The splits were drawn by seed before development (`bench/splits/`). Development used other videos.
The screens test split was planned with 2 videos per kind and length; it has 4, so that
differences of about ten points can be seen. That was changed here, before any was made.

## Rules for every method

- One call per question, no speech or subtitles in the prompt, the same decoder, resize, JPEG
  encoder and prompt. Only the choice of frames differs.
- A budget of N means at most the tokens that N frames of 448 px and their captions cost
  Qwen3-VL (`--match tokens`). N is 8 and 16.
- All methods are compared with frames of 320 px, as many as the budget buys: on the development
  questions that size was as good as or better than 448 px for even sampling, and one size for
  all keeps the frame size out of the comparison. Some also run at 448 px, as published.
- An error counts as a wrong answer.

| Method | |
|---|---|
| `scout-320` | MOTUS as it ships: packet sizes, sound, thumbnails of a shortlist |
| `motus-fast-320` | the master doc's allocator on packet statistics, no thumbnails |
| `motus`, `motus-fast` | the master doc's allocator as written: three frame sizes, with and without motion vectors |
| `uniform-320`, `fps1-320` | even sampling; one frame a second, thinned |
| `keyframe-320`, `scene-320`, `mpdecimate-320` | the usual FFmpeg recipes |
| `videoctx-320`, `claude-real-video-320` | the frame pickers of two published tools, rebuilt from source |
| `uniform`, `scout` | at 448 px |

## Main questions, on Qwen3-VL-2B

1. **Brief events.** On screens, is `scout-320` more accurate than `uniform-320`, at N = 8 and
   at N = 16?
2. **Published tools.** On screens, is it more accurate than `videoctx-320` and than
   `claude-real-video-320`, at each N?
3. **No price elsewhere.** On Video-MME and EgoSchema together, averaged over both N, is
   `scout-320` at most 3 points worse than `uniform-320` (lower end of the 95% interval)?
4. **What looking is worth.** On screens, is `scout-320` more accurate than `motus-fast-320`?
5. **The master doc's own test (gate P2).** Does its allocator (`motus`) beat `uniform` on
   Video-MME at N = 8 or 16?

Differences are paired by question, with 95% intervals from resampling whole videos, and exact
McNemar tests, corrected by Holm's method within each numbered question. Everything else is
secondary and labelled so.

## Secondary

- Tokens for the same accuracy: `uniform-320`, `scout-320`, `motus-fast-320`, `videoctx-320` and
  `claude-real-video-320` on screens at N = 4 and 32 as well.
- A second model, Qwen3-VL-8B, on the comparisons of questions 1 to 3, as time allows.
- Speech: Video-MME with subtitles, matching speech paid for from the same tokens.
- Time: preparation, selection and extraction per video, on an idle machine with an empty cache.
