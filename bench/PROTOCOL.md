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

## Amended on 22 December 2026, at night

Written before any test run with speech had started, and while the first test runs without speech
were being answered; nobody had looked at their results. Questions 1 to 5 stand as they were.

**How speech is shown.** On the development talks MOTUS had the right page among its frames in 9
of 10 cases, and the model still named another page: it had to match the times in a list of
subtitles with the times of the frames. So speech can now stand between the frames, each line
where it is said. Tried on the 48 development questions of talks and on 120 of Video-MME, in %
right at N = 8 | 16, always within the same tokens:

| Speech in the prompt | Talks, MOTUS | Talks, even | Video-MME, MOTUS | Video-MME, even |
|---|---:|---:|---:|---:|
| none (MOTUS still picks by it) | 54.2 \| 43.8 | 33.3 \| 39.6 | 53.3 \| 57.5 | 60.0 \| 56.7 |
| `+speech`: matches and samples of the rest, listed after the frames | 64.6 \| 58.3 | 41.7 \| 31.2 | 53.3 \| 61.7 | 60.8 \| 56.7 |
| `+woven`: the same text between the frames | 77.1 \| 83.3 | 35.4 \| 39.6 | 56.7 \| 60.8 | 55.8 \| 62.5 |
| `+matched`: only what matches, between the frames | 79.2 \| 66.7 | 33.3 \| 50.0 | | |
| `+context`: that, with what is said right before and after | 87.5 \| 72.9 | 18.8 \| 43.8 | 56.7 \| 63.3 | 59.2 \| 62.5 |
| `+said`: `+context`, then samples of the rest | 83.3 \| 83.3 | 27.1 \| 39.6 | 50.8 \| 60.8 | 53.3 \| 63.3 |

MOTUS uses `+context`. `+said` was to replace it if it did more than 3 points better on talks,
averaged over N, and at most 3 worse on Video-MME; it did 3.1 better and 4.2 worse.

**Question 6 becomes:** is `scout-320+context` more accurate than even sampling, `videoctx-320`
and `claude-real-video-320`, at N = 8 and at N = 16, when each of those is shown speech in the
layout, `+speech` or `+context`, that does better for it on the test questions themselves? That
choice can only favour the others. The six tests are corrected together, as before.

**Speech on Video-MME** (secondary) likewise: `scout-320+context` against `uniform-320` with
`+context` and with `+speech`, and each without speech in the prompt.

**A floor** (descriptive, added at 20:05, still without a look at any result): `blind`, the same
prompt without frames, on Video-MME, EgoSchema and screens. It says how much of each score the
question alone explains, and so how much any choice of frames could matter.

**Speed.** Reading the sound took most of the time on long videos and was made faster after the
freeze. Its result is the same: the change points and pauses of all 72 development videos with
sound, 18.9 hours, did not change.

## Notes of 23 December 2026

**Interrupted.** The computer was restarted at 20:14 on the 22nd and stayed off until 18:41 on the
23rd. The runs went on where they had stopped: 8,061 answers were on disk, none of them damaged.

**Seen too early.** Log lines printed after that restart held running totals of right answers for
some methods, on about 250 questions of Video-MME and 100 of EgoSchema. The design had been frozen
the evening before. How frames and speech are chosen has not changed since, and will not before
all results are in.

**Speed, again.** Thumbnails for the first choice are now read while the sound is, not after it.
The choices stay the same: checked on 15 development videos of Video-MME at six budgets each, and
by a test.

**Order.** Times are measured before the 8B model is tested, not after, so that a complete set of
results exists as early as possible.

**Answers that were not read.** Replies end after 16 tokens. Where one named a letter and went on
to repeat that option until it was cut off, it was read as no answer, so as wrong, if the words of
the option held another letter standing alone. In EgoSchema that is common: "C" is the person with
the camera. It met 560 of the 6,027 EgoSchema answers there were by then, all of the form "E. C
puts the" where option E begins with just these words; on Video-MME, screens and talks it met none,
in development and in the test. The reader now accepts the beginning of the letter's own option.
All stored replies are read again with it, for every method alike (`bench.share`), before anything
is scored. It was found while counting which result files repeat the datasets' texts; nobody had
looked at a score.

**Texts left out.** The terms of Video-MME forbid passing on any part of it. In the result files
here a reply to a question of Video-MME or EgoSchema is therefore cut to the letter it was read as.
For the same reason the history of this repository was written anew once, before it was first made
public: authors, dates and messages stayed, and commit ids in the run records were translated.

**Recordings drawn again.** `bench.screens` draws the same pictures and questions every time, but the
VP9 encoder, with its row threading on, doesn't always write the same bytes. Drawing the development
recordings a second time on the same laptop gave 22 of 24 with every frame's bytes the same, and two
of the six in VP9 with small differences. With eight frames MOTUS then caught 34 of the 72 events
instead of 33, `motus-fast` 30 instead of 28, even spacing 9 both times. All results here come from
one set of files, whose checksums are in `bench/splits/recordings_v1.sha256`
(`cd data && sha256sum -c ../bench/splits/recordings_v1.sha256`). New recordings will be drawn with
row threading off, which gave the same file in 12 of 12 tries.

**Where the result files are.** They had grown to 35 MB and were taken out of the source code. "The
result files here", above, are now attached to
[version 0.1.0a2](https://github.com/mananbharti/Motus/releases/tag/v0.1.0a2). "The master doc" is the
design document that MOTUS started from, which is not public; its allocator is
`motus frames --picker segments`.

## Notes of 24 December 2026

**Order, changed.** The first three timing runs were disturbed by other work on the computer. They were
put aside and will be repeated. The 8B model is now tested first, and the times come last.

**Videos that are there twice.** EgoSchema's 500 files are 453 videos: 47 are there twice, the same
to the byte, under another name and with another question. In 32 of these pairs both are in the test
half; in 15 one of the two is among the 100 development videos. This was found when the answers of the
2B model had been scored. The halves stay as they are. The report adds the comparison on EgoSchema
without those 15 questions, and with a pair counted as one video.

**Intervals that moved.** Two parts of `bench.report`, the pooled comparison and `-asks`, went through
the questions in an order that is another one in every run of Python, and the draws for the intervals
followed it. So their ends moved by up to 0.4 points from one report to the next. They now go through
them in a fixed order. No answer to the questions above depends on it.

**Limits.** MOTUS got limits for files from strangers (`SECURITY.md`). They change no choice: for all
953 videos of the four sets, each choice of frames and speech was made again by the new code at up to
four budgets, 28,321 in all, and none differed; 148 of the videos were also indexed again from
scratch. The answers of both models were given with the code before, the times are taken with the
code after.

**Letters left out as well.** The letter that a model chose gives away the right one as soon as it says
that it was right. So result files that are passed on no longer hold letters for questions of
Video-MME and EgoSchema, only whether an answer was right, and how much of the model's belief lay on
the right one.

**Times.** Taken on development videos at N = 16, with at most 8 threads, while nothing else ran on the
laptop. The way of claude-real-video runs the `ffmpeg` that is installed. Fedora's 9.0.3 decodes H.264
with OpenH264 on one thread and has no decoder for HEVC, which made that method look almost five times
slower on long films than it is with a common build. So it was timed again with the static build of
7.0.2, and only these times are reported.

**Another FFmpeg, other frames.** With 7.0.2 the same method also keeps slightly different frames. That
version scales pictures a little differently, and what passes for a near-duplicate changes with it. The
test had used 9.0.3. So the method was run once more on the test recordings of screens, with 7.0.2: on
231 of 288 questions the frames were the same, and so were all answers; in all, it was right on 52.1%
and 61.1% instead of 52.4% and 63.2%. The results of the test stay those of 9.0.3, the better of the
two for that method.

## Added on 24 December 2026, in the evening: real websites

Written before the test recordings described here existed. The questions above stand as they were,
and their results are known by now: MOTUS's lead comes from recordings that `bench.screens` had
drawn. This asks whether it is there on real pages too. How MOTUS chooses frames without a
transcript has not changed since the freeze, and will not change for this.

**The recordings** (`bench/sites.py`, `bench/desk.py`). A GNOME desktop of its own, Chromium on it,
real websites, filmed by the desktop's own recorder. **The person is a script**: it moves the
pointer, scrolls, clicks, drags and draws at a person's speed. It reads an encyclopedia, looks
through photos, a bookshop or documentation, moves a map, or sketches on a drawing board. Three
times per recording something else is in front for 1, 2, 4, 8 or 16 seconds: an article, a photo,
an island on a map, a chart, a book, a page of documentation, an error of the browser, one of its
own pages, or another program's window. A question asks which it was; the four options are of the
same sort. The test split has 72 recordings of 2, 4 and 8 minutes, 336 minutes in all, with 216
questions; the development split has 12 others with 36. Half of them are H.264 and half VP8, which
is what GNOME writes with and without its H.264 encoder. In both a picture is only written when
something has changed, and those in VP8 have a single keyframe.

**What the development recordings decide.** Only the frame size, one for all methods: the smallest
of 320, 448 and 640 px at which the two models together are right on at least 85% of the questions
when the middle of the event is among the frames (`oracle`, N = 8). If none gets there, the best of
the three. N is 8 and 16, as before; with 640 px it would be 16 and 32, because 8 buys four frames.

7. **Real websites.** On the test split of sites, is MOTUS more accurate than even sampling,
   `videoctx` and `claude-real-video`, at each N? For Qwen3-VL-2B and for Qwen3-VL-8B, the six
   tests of each model corrected together. Tokens, differences, intervals and tests as above.

Secondary, and labelled so: MOTUS from packets only and `mpdecimate` at the same size, and which
events had a frame in them, by length, by what the person was doing and by format.

**What to expect.** These pages are scrolled much of the time. On the drawn recordings of scrolled
pages `claude-real-video` was ahead of MOTUS, 58.3% to 45.8% at N = 8 and 75.0% to 70.8% at N = 16.
It may be here as well.

**What is filmed again.** Only what failed for technical reasons: no readable file, an event that
didn't open or showed an error page instead, or one that can't be found in the picture. The program
decides that, and I look at a picture of every event, before any method has seen a recording. How
many were filmed again is reported. Afterwards no recording is replaced.

**The frame size is 320 px**, decided the same evening, while the test recordings were being filmed.
With the middle of the event among the frames, the two models together were right on 65 of the 72
questions at 320 px (90.3%), 68 at 448 px and 71 at 640 px. So N = 8 buys 14 frames and N = 16 buys
28, as in the first test.

**Repaired before the test.** On one of the twelve development recordings the rebuilt
`claude-real-video` stopped with an error: of two pictures chosen at almost the same moment `ffmpeg`
writes only one, and then the times no longer fitted the pictures. They now come from `ffmpeg`'s own
list. The tool itself would show such frames without times. Another thing is as in the tool and
stays: it wants a picture a second, counted by the rate the file states. GNOME's VP8 files state 30
frames a second and have 7 to 11, so from those it gets one picture in 3 to 5 seconds.

**The test recordings**, filmed the same evening. One was filmed again, because the content of a
window came so late that it wasn't found in the picture. Three were cut off when the filming was
started again with a correction, and filmed anew from the start. Looking at a picture of all 216
events, and at the log, showed two faults of the program that finds the first and the last frame of
each: a preview that Wikipedia opens under the pointer ended one event seven seconds early, and
where the picture was a second behind the log two events began with an empty page. That is put right,
and four of the 252 events of both splits moved. No method had seen a test recording by then.

**It ran once**, from 22:41 on 24 December to 00:04, and both models answered with the code of commit
`d80cc77`: 5,184 answers, none with an error. One thing was asked afterwards and is not among the rules
above: the same questions without any frames, to see what guessing gives. `bench.missed` says whether
MOTUS had looked at the events it missed. It used to count the first picture after an event, too; that
was put right before its numbers were written down, and those of the drawn screens stay as they were.
The results are [in the README](README.md#on-real-websites).
