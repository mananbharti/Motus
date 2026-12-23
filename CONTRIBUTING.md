# Contributing to MOTUS

Thank you for helping. You don't have to know codecs, or even Python:

- **Report a video it gets wrong.** Which video, what you asked, and what the agent should have seen.
  A link or a few seconds of screen recording is enough.
  [Open an issue](https://github.com/mananbharti/Motus/issues/new/choose).
- **Suggest** what an agent should get out of a video.
- **Take an issue** that is
  [waiting for somebody](https://github.com/mananbharti/Motus/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22).
  Say so in a comment, so that nobody does it twice.
- **Write a better frame picker.** Below.

## Set up

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). With Node.js, the tests of the npm
launcher run as well.

```bash
git clone https://github.com/mananbharti/Motus
cd Motus
uv sync --extra bench
uv run pytest -q
```

The tests make their own small videos, so nothing else is downloaded. To try your copy in an agent,
start it with `uv run --directory /path/to/Motus motus-mcp`.

| Folder | |
|---|---|
| `src/motus/` | the tool: `server.py` (MCP), `cli.py`, `scout.py` (the picker), `bitstream/` (codecs) |
| `tests/` | tests of the tool and of the benchmark |
| `bench/` | the [benchmark](bench/README.md) |
| `docs/` | [how MOTUS chooses](docs/how-it-works.md) |
| `npm/` | a small launcher, for `npx motus-mcp` |

## Before you open a pull request

```bash
uv run ruff check . && uv run ruff format . && uv run mypy && uv run pytest -q
```

- One topic per pull request, with a test that fails without it.
- If it changes which frames are picked, add what `python -m bench.screens --hits` says before and
  after, including what got worse.
- If users will notice it, add a line to the [changelog](CHANGELOG.md). Whoever sends a picker, a fix
  or an idea that goes in is named there.

## A better frame picker

The quickest start is [on the website](https://motus-mcp.pages.dev/#developers): write a function that
sees the frame sizes, and run it there against the same 72 events.

In the benchmark, a picker sees the picture, the sound, the transcript and the question, too. Which
events it catches can be seen without a model or a graphics card.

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

Whether a model then answers more questions right takes a graphics card with 8 GB and
[the downloads](bench/README.md#run-it-yourself). If you have neither, send the picker anyway, and we
run it.

### What counts as better

MOTUS was tuned on the development recordings, so doing well there is only the ticket in. A picker goes
in when it also holds up on recordings nobody tuned on, and doesn't lose on ordinary films and lectures.
The rules we keep to, and ask you to keep to:

- Never choose anything by looking at the test split. The [protocol](bench/PROTOCOL.md) says what was
  fixed when, and what went wrong.
- Compare at equal tokens, not at equal frames.
- Report what got worse along with what got better.
- Results in the documentation come out of `bench.report`, never by hand.

## Releases

The version stands in `pyproject.toml`, `src/motus/__init__.py` and, in npm's form, `npm/package.json`.
Give it a section in the changelog, run `uv lock`, and push a tag such as `v0.1.0`. The
[release workflow](.github/workflows/release.yml) does the rest.

## Small print

What you send comes under the project's [MIT licence](LICENSE). Please don't send datasets, or videos
that aren't yours to share.
