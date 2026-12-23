# Helping with MOTUS

You don't have to know codecs or Python to help. The most useful things, easiest first:

- **Say what goes wrong.** Which video, what you asked, what the agent should have seen. A link or
  a few seconds of screen recording is enough. [Tell us](https://github.com/mananbharti/Motus/issues/new/choose).
- **Bring an idea** for what an agent should get out of a video.
- **Pick better.** Write a function that chooses eight frames, and see at once what it catches.
  Below, in JavaScript or in Python.
- **Take a known gap** from the list at the end.

If you like the project, a star on GitHub helps others find it.

## Set it up

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Node.js 22.13 or newer runs the
tests of the website; without it they are skipped.

```bash
git clone https://github.com/mananbharti/Motus
cd Motus
uv sync --extra bench
uv run pytest -q
```

The tests make their own small videos, so nothing else is downloaded. Before you send a change:

```bash
uv run ruff check . && uv run ruff format . && uv run mypy
```

So far MOTUS has only been run on Linux with Python 3.12. If something breaks on your machine, that
is worth an issue by itself.

## A better picker, in a few lines of JavaScript

The project's website, which isn't online yet, runs your function in the browser and shows what it
catches. Start it on your machine, then open http://localhost:8787/#developers:

```bash
node site/dev.mjs 8787
```

The same judge works on the command line:

```bash
node site/judge.mjs site/public/pickers/best.js
```

Your file holds one function, `pick(frames, n, gap)`. It gets the time, the bytes and the keyframe
flag of every frame, and returns `n` times. It is tried on 24 synthetic screen recordings with 72
short events. No stretch may stay longer than `gap` seconds without a look, or the recording counts
for nothing: an agent's next question may be about anything.

## A better picker, in Python

In Python a picker sees more: the picture, the sound, the transcript and the question. No model and
no graphics card is needed to see which events it catches.

1. Draw the recordings, once. Plan for 20 minutes with four cores, and 0.5 GB. Those in VP9 can come
   out a little different from ours, which may move a count by one or two:

   ```bash
   uv run python -m bench.screens
   ```

2. Add your picker to `bench/methods.py`, and its name to the dictionary in `methods()` there:

   ```python
   class Largest(Method):
       """The largest frames that aren't keyframes."""

       name = "largest"

       def plan(self, q: Question, req: Request) -> Plan:
           start = time.perf_counter()
           video = read_tier0(q.path, audio=False).video
           size = np.where(video.key, 0, video.size)
           best = np.sort(video.t[np.argsort(size)[-req.budget :]])
           frames = tuple((float(t), DEFAULT_SIDE) for t in best)
           return Plan(frames, 0.0, time.perf_counter() - start)
   ```

3. See what it catches, next to MOTUS (`scout`) and even spacing (`uniform`):

   ```bash
   uv run python -m bench.run --task screens --plan-only --match frames --budgets 8 \
       --methods largest,scout,uniform --name mine
   uv run python -m bench.screens --hits bench/results/mine
   ```

Whether a model then answers more questions right takes a graphics card with 8 GB and the
downloads in the [README](README.md#reproduce-the-benchmark). If you have neither, send the picker
anyway, and we run it.

## What counts as better

MOTUS was tuned on the development recordings, so doing well there is only the ticket in. A picker
goes in when it also holds up on recordings nobody tuned on, and doesn't lose on ordinary films and
lectures. The rules we keep to, and ask you to keep to:

- Never choose anything by looking at the test split. [bench/PROTOCOL.md](bench/PROTOCOL.md) says
  what was fixed when, and what went wrong.
- Compare at equal tokens, not at equal frames.
- Report what got worse along with what got better.
- Numbers in the README and on the website come from the result files in `bench/results/`, never by
  hand.

Whoever sends a picker, a fix or an idea that goes in is named in the [changelog](CHANGELOG.md).

## Known gaps

| Where | What | How hard |
|---|---|---|
| `src/motus/bitstream/vp9.py`, `av1.py` | A packet can hold a hidden frame and a shown one. It is taken for hidden as a whole, so the shown frame is skipped: 48 of 192 in the small AV1 test clip. | medium |
| anywhere | Never tried on macOS or Windows. | easy to find out |
| `src/motus/tokens.py` | Prices of models other than Claude, GPT and Gemini. | easy |
| `src/motus/scout.py` | Pages that scroll: everything moves, sizes say little, and MOTUS does no better than even spacing. | hard |
| `src/motus/scout.py` | Moments just after a cut are sometimes still smeared: 4.8% of the frames MOTUS sends of ordinary videos, 1.1% with even spacing (development set). | medium |

## Small print

What you send comes under the project's [MIT licence](LICENSE). Please don't send datasets, or videos
that aren't yours to share.
