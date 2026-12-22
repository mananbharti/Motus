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

## Added on 22 December 2026, in the evening

Written before any test question had been answered, and before the recordings of the talks test
split existed. The questions above stand as they were.

**What changed after the freeze.** Only what MOTUS does when it has a transcript. It now looks
for frames around the stretches of speech that match the question best, up to four, and trusts a
match three times as much. The reason was a gap found on the development half of a new synthetic
set, talks (`bench/talks.py`): numbered pages, and only the voice says what each is about. The
values were chosen on 32 of its questions. Without a transcript nothing changed: 1,472 of 1,472
choices of frames on 184 development videos are the same as at the freeze. Questions 1 to 5 use
no transcript.

6. **What is said.** On the test split of talks (24 **synthetic** recordings, 96 questions), is
   `scout-320+speech` more accurate than `uniform-320+speech`, `videoctx-320+speech` and
   `claude-real-video-320+speech`, at N = 8 and at N = 16? Every method may spend up to 40% of
   its tokens on subtitles that match the question, picked in the same way. The tests are
   corrected together, as above.

Secondary, and labelled so:

- **Asking again**, on the test split of screens. The model starts with the tokens of N = 8 and
  gets as many again, up to N = 32, while its belief in its own answer is below 0.8; frames it
  has seen are kept (`-again`, put together by `bench.report`). Reported: accuracy next to always
  sending N = 32, and tokens per question, counted in full for every call and counted once per
  frame. The rule and its values come from the development questions of screens. On those of
  Video-MME asking again gained nothing, so it is not tested there.
- **Speech on Video-MME**, on the 195 test videos with subtitles: `scout-320` and `uniform-320`,
  each with and without `+speech`. On 120 development questions `scout-320+speech` was 7.5 points
  behind `uniform-320+speech` at N = 8 [-15.8, 0.0] and 5.0 ahead at N = 16 [-0.8, +11.7].

**A false start.** At 18:30 a second copy of the job queue was started by mistake. It began six
runs on test splits; each stopped before its model was up, so no frame was chosen and no question
answered. The three that got far enough to write a `run.json` left an entry there.
