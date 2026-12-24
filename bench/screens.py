"""The "screens" task: made-up screen recordings with brief events, and questions about them.

    python -m bench.screens --split dev       # data/screens/videos/*.mp4|webm and dev.json
    python -m bench.screens --hits bench/results/<run>     # which events did the frames catch?

Agents mostly watch screens: long quiet stretches with a little movement (a clock, a cursor,
typing, scrolling) and now and then something that matters for a few seconds. The public video
benchmarks hardly test that. Here dashboards, terminals, slide decks, a fixed camera, a code
editor and a web page run for 2 to 16 minutes, each with three events that stay in view for 1 to
16 seconds. A question asks for the number an event showed; the wrong options are numbers shown
at other moments of the same video, so neither a guess nor the rest of the video gives it away.

Everything is drawn from a seed in the video's name: there is nothing to license, and anyone can
build the same recordings again (those in VP9 up to small differences, see PROTOCOL.md). They are
synthetic, and results on them are reported as that: they say how well a method catches brief
events on a quiet screen, not how agents do on real recordings. The questions are fixed here before
any method runs; the dev and the test split share no seed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import multiprocessing
import os
import random
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger("bench.screens")

W, H = 1280, 720
MINUTES = (2, 4, 8, 16)
EVENT_S = (1.0, 2.0, 4.0, 8.0, 16.0)
EVENTS = 3  # per video
REPEATS = {"dev": 1, "test": 4}  # videos per kind of screen and length

# How screens get recorded: a desktop recorder's H.264 with the encoder's own keyframes (up to
# 250 frames apart), a meeting recorder's keyframe every two seconds, a browser's VP9, HEVC.
CODECS: dict[str, tuple[str, str, dict[str, str], float | None]] = {
    "h264": ("libx264", "mp4", {"preset": "veryfast", "crf": "23"}, None),
    "h264-2s": ("libx264", "mp4", {"preset": "veryfast", "crf": "23"}, 2.0),
    "vp9": ("libvpx-vp9", "webm", {"deadline": "realtime", "cpu-used": "8", "row-mt": "1"}, None),
    "hevc": (
        "libx265",
        "mp4",
        {
            "preset": "ultrafast",
            "crf": "26",
            "x265-params": "log-level=none:pools=2:frame-threads=1",
        },
        None,
    ),
}
FPS = (10, 15, 30)

Box = tuple[float, float, float, float]
Colour = tuple[int, int, int]
INK, PALE, WHITE = (24, 28, 44), (110, 118, 138), (255, 255, 255)
PALEST = (243, 243, 243)  # as bright as the camera's picture gets before the noise
RED, GREEN, BLUE = (196, 40, 48), (36, 140, 84), (40, 92, 200)


@dataclass(frozen=True)
class Notice:
    """A number in view from ``t0`` to ``t1``. ``ask``: the question about it, if it is one of
    the three events; the others are there to be mistaken for them."""

    t0: float
    t1: float
    text: str
    number: int
    ask: str | None = None


@lru_cache(maxsize=32)
def _font(size: int) -> Any:
    return ImageFont.load_default(size=size)  # Pillow's own: the same on every machine


def _poisson(rng: random.Random, seconds: float, every: float) -> list[float]:
    out, t = [], rng.expovariate(1 / every)
    while t < seconds:
        out.append(t)
        t += rng.expovariate(1 / every)
    return out


def _spans(
    rng: random.Random, seconds: float, lengths: Sequence[float], margin: float, apart: float
) -> list[tuple[float, float]]:
    """A random start for each length, ``margin`` away from the ends and ``apart`` seconds from
    each other, as (start, length) in time order."""
    for _ in range(10_000):
        spans = sorted((rng.uniform(margin, seconds - margin - d), d) for d in lengths)
        if all(a + d + apart < b for (a, d), (b, _) in itertools.pairwise(spans)):
            return spans
    raise ValueError(f"no room for events of {list(lengths)} s in {seconds:g} s")


class Scene:
    """What is on the screen. ``state`` sums up a moment and ``draw`` paints it, so a frame is
    painted only when something on it has changed."""

    asked: ClassVar[tuple[tuple[str, str], ...]]
    usual: ClassVar[tuple[str, ...]]
    usual_every: ClassVar[float] = 25.0

    def __init__(self, rng: random.Random, seconds: float, lengths: Sequence[float]) -> None:
        self.rng, self.seconds = rng, seconds
        self.numbers = iter(rng.sample(range(1000, 10000), 2000))
        self.notices = self._schedule(lengths)
        self.starts = [n.t0 for n in self.notices]
        self.moves = self._cursor()
        self.prepare()

    def prepare(self) -> None:
        """Lay out whatever else happens in the scene."""

    def state(self, t: float) -> Hashable:
        raise NotImplementedError

    def draw(self, state: Any) -> Image.Image:
        raise NotImplementedError

    def _events(self, lengths: Sequence[float]) -> list[Notice]:
        spans = _spans(self.rng, self.seconds, lengths, margin=5, apart=3)
        kinds = self.rng.sample(self.asked, len(spans))
        return [
            Notice(t, t + d, text.format(n := next(self.numbers)), n, ask)
            for (t, d), (text, ask) in zip(spans, kinds, strict=True)
        ]

    def _schedule(self, lengths: Sequence[float]) -> list[Notice]:
        """The events at random times, and the usual notices at other random times."""
        events = self._events(lengths)
        while True:
            out = list(events)
            for t in _poisson(self.rng, self.seconds, self.usual_every):
                end = min(t + self.rng.uniform(2, 6), self.seconds)
                if all(end + 0.5 < n.t0 or t > n.t1 + 0.5 for n in out):
                    n = next(self.numbers)
                    out.append(Notice(t, end, self.rng.choice(self.usual).format(n), n))
            if len(out) > len(lengths):
                return sorted(out, key=lambda n: n.t0)

    def notice(self, t: float) -> int | None:
        i = bisect_right(self.starts, t) - 1
        return i if i >= 0 and t < self.notices[i].t1 else None

    def _cursor(self) -> list[tuple[float, float, int, int]]:
        """Times at which the mouse starts and stops moving, and where it goes."""
        out, t, seen = [(0.0, 0.0, W // 2, H // 2)], 0.0, 0
        while (t := t + self.rng.uniform(2, 12)) < self.seconds and seen < 10**6:
            took = self.rng.uniform(0.3, 1.0)
            out.append(
                (t, t + took, self.rng.randrange(40, W - 40), self.rng.randrange(60, H - 40))
            )
            t, seen = t + took, seen + 1
        return out

    def cursor(self, t: float) -> tuple[int, int]:
        i = bisect_right(self.moves, (t, float("inf"), 0, 0)) - 1
        t0, t1, x, y = self.moves[i]
        if t >= t1 or i == 0:
            return x, y
        k = (t - t0) / (t1 - t0)
        k = k * k * (3 - 2 * k)
        _, _, x0, y0 = self.moves[i - 1]
        return round(x0 + k * (x - x0)), round(y0 + k * (y - y0))


def _text(d: ImageDraw.ImageDraw, x: float, y: float, s: str, size: int, fill: Colour) -> None:
    d.text((x, y), s, font=_font(size), fill=fill)


def _point(d: ImageDraw.ImageDraw, at: tuple[int, int]) -> None:
    x, y = at
    arrow = [(x, y), (x, y + 22), (x + 5, y + 17), (x + 10, y + 26), (x + 13, y + 24)]
    d.polygon([*arrow, (x + 9, y + 15), (x + 16, y + 15)], fill=(0, 0, 0), outline=WHITE)


def _panel(d: ImageDraw.ImageDraw, box: Box, fill: Colour, line: Colour | None = None) -> None:
    d.rounded_rectangle(box, radius=10, fill=fill, outline=line)


class Dashboard(Scene):
    """Six numbers that change now and then, a clock, and messages in the corner."""

    asked = (
        ("Payment failed for order {}", "Which order's payment failed?"),
        ("Order {} was returned", "Which order was returned?"),
        ("Order {} is on hold", "Which order was put on hold?"),
    )
    usual = ("Order {} has shipped", "Order {} was delivered")
    CARDS = ("Visitors", "Orders", "Revenue", "Returns", "Tickets", "Low stock")

    def prepare(self) -> None:
        self.clock = self.rng.randrange(8 * 3600, 17 * 3600)
        values = [self.rng.randrange(10, 999) for _ in self.CARDS]
        self.values = [(0.0, tuple(values))]
        for t in _poisson(self.rng, self.seconds, 4.0):
            values[self.rng.randrange(len(values))] = self.rng.randrange(10, 999)
            self.values.append((t, tuple(values)))
        self.times = [t for t, _ in self.values]

    def state(self, t: float) -> Hashable:
        return bisect_right(self.times, t) - 1, int(t), self.notice(t), self.cursor(t)

    @lru_cache(maxsize=2)  # noqa: B019 - a scene lives as long as its video is being made
    def _cards(self, k: int) -> Image.Image:
        im = Image.new("RGB", (W, H), (243, 245, 249))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, W, 58), fill=(30, 40, 66))
        _text(d, 24, 14, "Store dashboard", 24, WHITE)
        for i, (name, value) in enumerate(zip(self.CARDS, self.values[k][1], strict=True)):
            x, y = 30 + i % 3 * 410, 90 + i // 3 * 305
            _panel(d, (x, y, x + 390, y + 280), WHITE, (214, 218, 228))
            _text(d, x + 22, y + 18, name, 22, PALE)
            _text(d, x + 22, y + 56, str(value), 54, INK)
            for j in range(12):  # the last few values as bars
                past = self.values[max(0, k - j)][1][i]
                d.rectangle(
                    (x + 350 - j * 28, y + 260 - past // 8, x + 368 - j * 28, y + 260), BLUE
                )
        return im

    def draw(self, state: Any) -> Image.Image:
        k, second, notice, cursor = state
        im = self._cards(k).copy()
        d = ImageDraw.Draw(im)
        s = self.clock + second
        _text(d, W - 140, 14, f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}", 24, WHITE)
        if notice is not None:
            n = self.notices[notice]
            _panel(d, (780, 74, 1256, 150), RED if n.ask else GREEN)
            _text(d, 802, 96, n.text, 28, WHITE)
        _point(d, cursor)
        return im


class Terminal(Scene):
    """Log lines in bursts. An event is a line like the others that is cleared away again."""

    asked = (
        ("worker {} ran out of memory", "Which worker ran out of memory?"),
        ("worker {} lost its database", "Which worker lost its database?"),
        ("worker {} read a bad checksum", "Which worker read a bad checksum?"),
    )
    usual = ("worker {} finished", "worker {} started")
    usual_every = 15.0
    ROWS, LINE = 23, 30

    def prepare(self) -> None:
        busy: list[float] = []
        t = 0.0
        while t < self.seconds:  # a burst, then quiet
            burst = self.rng.uniform(1, 5)
            busy += [t + x for x in _poisson(self.rng, burst, 0.15)]
            t += burst + self.rng.uniform(4, 25)
            busy += [t - x for x in _poisson(self.rng, 4, 3.0)]
        events = [n for n in self.notices if n.ask]
        room = [0] * len(events)
        lines: list[tuple[float, str, Colour]] = []
        for x in sorted(busy):
            inside = [i for i, n in enumerate(events) if n.t0 <= x < n.t1]
            if inside:  # keep the event's line from scrolling off before its time
                room[inside[0]] += 1
                if room[inside[0]] > self.ROWS - 3:
                    continue
            what = self.rng.choice(("GET /items", "GET /cart", "cache hit", "cache miss", "retry"))
            took = self.rng.uniform(1, 900)
            lines.append((x, f"{what}  {took:.1f} ms", (170, 178, 190)))
        for n in self.notices:
            lines.append((n.t0, n.text, (255, 110, 100) if n.ask else (150, 200, 160)))
        self.lines = sorted(lines)
        self.times = [x for x, _, _ in self.lines]
        self.clears = [n.t1 for n in events]

    def state(self, t: float) -> Hashable:
        last = bisect_right(self.times, t)
        k = bisect_right(self.clears, t)
        first = bisect_right(self.times, self.clears[k - 1]) if k else 0
        return max(first, last - self.ROWS), last

    def draw(self, state: Any) -> Image.Image:
        first, last = state
        im = Image.new("RGB", (W, H), (16, 18, 24))
        d = ImageDraw.Draw(im)
        for row, (_, text, colour) in enumerate(self.lines[first:last]):
            _text(d, 18, 12 + row * self.LINE, text, 24, colour)
        y = 14 + (last - first) * self.LINE
        d.rectangle((18, y, 30, y + 24), fill=(200, 205, 215))
        return im


class Slides(Scene):
    """A talk. The events are slides that are skipped through."""

    PLACES: ClassVar[str] = (
        "Poland Spain Italy Norway Japan Kenya Brazil Chile India Egypt Ghana Peru Canada "
        "Greece Turkey France Austria Ireland Finland Mexico Vietnam Morocco Iceland Croatia "
        "Portugal Sweden Denmark Hungary Estonia Latvia Serbia Malta Nepal Oman Qatar Jordan "
        "Uruguay Ecuador Panama Bolivia Cuba Jamaica Senegal Rwanda Uganda Zambia Namibia "
        "Angola Mongolia Thailand Laos Cambodia Malaysia Indonesia Tunisia Algeria Bulgaria "
        "Romania Slovakia Slovenia Belgium Germany Lithuania Ukraine Georgia Armenia Kuwait "
        "Bahrain Pakistan Bangladesh Australia Fiji Samoa Tonga Ethiopia Tanzania Botswana "
        "Mali"
    )
    asked = ()
    usual = ()

    def _schedule(self, lengths: Sequence[float]) -> list[Notice]:
        names = self.PLACES.split()
        places = iter(self.rng.sample(names, len(names)))
        spans = _spans(self.rng, self.seconds, lengths, margin=8, apart=6)

        def slide(t0: float, t1: float, asked: bool) -> Notice:
            place, n = next(places), next(self.numbers)
            ask = f"According to the slide about {place}, how many shops are there?"
            return Notice(t0, t1, place, n, ask if asked else None)

        out: list[Notice] = []
        t = 0.0
        for start, length in [*spans, (self.seconds, 0.0)]:
            gap = start - t  # filled with slides of 15 to 45 seconds, or fewer if there is no room
            n = max(1, round(gap / self.rng.uniform(18, 40)))
            cuts = [t + gap * (i + self.rng.uniform(-0.25, 0.25)) / n for i in range(1, n)]
            out += [slide(a, b, False) for a, b in itertools.pairwise([t, *cuts, start])]
            if length:
                out.append(slide(start, start + length, True))
            t = start + length
        return out

    def state(self, t: float) -> Hashable:
        return self.notice(t)

    def draw(self, state: Any) -> Image.Image:
        i = len(self.notices) - 1 if state is None else state
        n = self.notices[i]
        im = Image.new("RGB", (W, H), WHITE)
        d = ImageDraw.Draw(im)
        accent = ((40, 92, 200), (150, 70, 30), (30, 120, 100), (120, 50, 140))[i % 4]
        d.rectangle((0, 0, 28, H), fill=accent)
        _text(d, 90, 60, n.text, 56, INK)
        _text(d, 90, 190, f"{n.number} shops", 88, accent)
        for j in range(3):
            y = 380 + j * 70
            d.ellipse((96, y + 12, 108, y + 24), fill=accent)
            d.rectangle(
                (130, y + 8, 130 + 260 + (n.number * (j + 3)) % 620, y + 26), (206, 211, 222)
            )
        _text(d, W - 90, H - 50, str(i + 1), 24, PALE)
        return im


class Camera(Scene):
    """A fixed camera with sensor noise. Vans drive by, each with a number on its side."""

    asked = (
        ("red", "What number is on the side of the red van?"),
        ("yellow", "What number is on the side of the yellow van?"),
        ("blue", "What number is on the side of the blue van?"),
    )
    usual = ("white", "grey", "black")
    usual_every = 30.0
    PAINT: ClassVar[dict[str, Colour]] = {
        "red": (190, 36, 40),
        "yellow": (226, 186, 30),
        "blue": (36, 78, 180),
        "white": (226, 228, 230),
        "grey": (128, 132, 138),
        "black": (44, 46, 52),
    }
    LONG = 470
    NUMBER: ClassVar[tuple[int, int]] = (60, 250)  # where the number starts and ends on the side

    def prepare(self) -> None:
        im = Image.new("RGB", (W, H), (166, 186, 204))
        d = ImageDraw.Draw(im)
        for _ in range(9):  # houses
            x, y = self.rng.randrange(-60, W), self.rng.randrange(120, 260)
            tone = self.rng.randrange(120, 190)
            wide = self.rng.randrange(120, 260)
            d.rectangle((x, y, x + wide, 400), fill=(tone, tone - 14, tone - 30))
            for wx, wy in itertools.product(
                range(x + 16, x + wide - 30, 44), range(y + 18, 370, 50)
            ):
                d.rectangle((wx, wy, wx + 20, wy + 26), fill=(70, 80, 96))
        d.rectangle((0, 400, W, H), fill=(92, 94, 98))
        for x in range(0, W, 160):
            d.rectangle((x, 640, x + 90, 650), fill=(214, 214, 206))
        self.background = Image.fromarray(np.minimum(np.asarray(im), 243))  # room for the noise
        self.empty = np.asarray(self.background)
        noise = np.random.default_rng(self.rng.randrange(2**32))
        self.noise = [
            np.clip(noise.normal(6, 2.0, (H, W, 1)), 0, 12).astype(np.uint8) for _ in range(16)
        ]

    def state(self, t: float) -> Hashable:
        return round(t * 1000)  # never still

    def draw(self, state: Any) -> Image.Image:
        t = state / 1000
        here = [n for n in self.notices if n.t0 - 3 < t < n.t1 + 3]
        picture = self._vans(t, here) if here else self.empty
        return Image.fromarray(picture + self.noise[state // 37 % len(self.noise)])

    def _vans(self, t: float, here: list[Notice]) -> Any:
        im = self.background.copy()
        d = ImageDraw.Draw(im)
        first, last = self.NUMBER
        for n in here:
            speed = (W - (last - first)) / (n.t1 - n.t0)  # its number is in view from t0 to t1
            x = (t - n.t0) * speed - first
            if not -self.LONG < x < W:
                continue
            d.rounded_rectangle((x, 420, x + self.LONG, 610), radius=16, fill=self.PAINT[n.text])
            d.rectangle((x + 370, 440, x + 450, 510), fill=(60, 72, 88))
            for wheel in (90, 370):
                d.ellipse((x + wheel - 34, 576, x + wheel + 34, 644), fill=(26, 26, 28))
            pale = n.text in ("yellow", "white")
            _text(d, x + first, 460, str(n.number), 80, INK if pale else PALEST)
        return np.asarray(im)


class Editor(Scene):
    """Code being typed, with a dialog now and then."""

    asked = (
        ("Build {} failed", "Which build failed?"),
        ("Build {} was cancelled", "Which build was cancelled?"),
        ("Build {} timed out", "Which build timed out?"),
    )
    usual = ("Build {} passed", "Build {} was queued")
    WORDS = "count total price item user cart stock order shop value rate name page"
    ROWS, LINE = 21, 30

    def prepare(self) -> None:
        words = self.WORDS.split()
        code: list[str] = []
        for _ in range(600):
            a, b, c = self.rng.sample(words, 3)
            code += self.rng.choice(
                (
                    [f"def {a}_{b}({c}):", f"    return {c}.{a} * {self.rng.randrange(2, 99)}", ""],
                    [f"for {a} in {b}s:", f"    {c} += {a}.{b}"],
                    [f"if {a} > {self.rng.randrange(2, 99)}:", f"    {b} = {c}"],
                    [f"{a}_{b} = {c}({a})"],
                )
            )
        self.code = "\n".join(code)
        self.typed = [(0.0, 400)]
        t, at = 0.0, 400
        while t < self.seconds:  # some typing, then a pause
            for x in _poisson(self.rng, self.rng.uniform(2, 12), 0.14):
                at += 1
                self.typed.append((t + x, at))
            t = max(t, self.typed[-1][0]) + self.rng.uniform(1, 20)
        self.times = [x for x, _ in self.typed]

    def state(self, t: float) -> Hashable:
        at = self.typed[bisect_right(self.times, t) - 1][1]
        return at, int(2 * t) % 2, self.notice(t), self.cursor(t)

    def draw(self, state: Any) -> Image.Image:
        at, blink, notice, cursor = state
        im = Image.new("RGB", (W, H), (250, 250, 250))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 220, H), fill=(236, 238, 242))
        for j, name in enumerate(("shop.py", "cart.py", "users.py", "tests.py", "README")):
            _text(d, 22, 20 + 38 * j, name, 20, PALE)
        lines = self.code[:at].split("\n")
        shown = lines[-self.ROWS :]
        for j, line in enumerate(shown):
            y = 14 + j * self.LINE
            _text(d, 236, y, str(len(lines) - len(shown) + j + 1), 20, (170, 176, 188))
            indent = len(line) - len(line.lstrip())
            keyword = line.lstrip().split(" ")[0] in ("def", "for", "if", "return")
            _text(d, 300 + 12 * indent, y, line.lstrip(), 22, BLUE if keyword else INK)
        last = shown[-1]
        x = 302 + 12 * (len(last) - len(last.lstrip())) + _font(22).getlength(last.lstrip())
        if blink:
            y = 14 + (len(shown) - 1) * self.LINE
            d.rectangle((x, y, x + 2, y + 26), fill=INK)
        if notice is not None:
            n = self.notices[notice]
            _panel(d, (410, 250, 900, 440), WHITE, PALE)
            _text(d, 440, 280, n.text, 34, RED if n.ask else INK)
            _panel(d, (770, 372, 870, 418), BLUE)
            _text(d, 802, 380, "OK", 24, WHITE)
        _point(d, cursor)
        return im


class Browser(Scene):
    """A long page being scrolled, with a pop-up now and then."""

    asked = (
        ("Your discount code is {}", "What was the discount code?"),
        ("Your ticket number is {}", "What was the ticket number?"),
        ("Your booking number is {}", "What was the booking number?"),
    )
    usual = ("{} people read this today", "Join {} other readers")
    LONG = 9000

    def prepare(self) -> None:
        im = Image.new("RGB", (W, self.LONG), WHITE)
        d = ImageDraw.Draw(im)
        y = 40
        while y < self.LONG - 400:
            kind = self.rng.random()
            if kind < 0.25:
                a, b = (tuple(self.rng.randrange(60, 230) for _ in range(3)) for _ in range(2))
                d.rectangle((200, y, 1080, y + 320), fill=a)
                for _ in range(14):
                    x0, y0 = self.rng.randrange(200, 1000), self.rng.randrange(y, y + 250)
                    d.ellipse((x0, y0, x0 + 70, y0 + 70), fill=b)
                y += 350
            elif kind < 0.45:
                title = self.rng.choice(("Getting there", "Where to stay", "What to eat", "Walks"))
                _text(d, 200, y + 14, title, 40, INK)
                y += 80
            else:
                for _ in range(self.rng.randrange(3, 8)):  # a paragraph
                    x = 200
                    while x < 1000:
                        long = self.rng.randrange(20, 110)
                        d.rectangle((x, y + 8, min(x + long, 1080), y + 20), fill=(150, 156, 168))
                        x += long + 12
                    y += 32
                y += 24
        self.page = im
        self.scrolls = [(0.0, 0.0, 0)]
        t, at = 0.0, 0
        while (t := t + self.rng.uniform(1.5, 14)) < self.seconds:
            took = self.rng.uniform(0.3, 1.2)
            at = min(
                max(at + self.rng.choice((-1, 1, 1, 1)) * self.rng.randrange(150, 900), 0),
                self.LONG - H,
            )
            if at == self.LONG - H:
                at = 0
            self.scrolls.append((t, t + took, at))
            t += took
        self.times = [t for t, _, _ in self.scrolls]

    def state(self, t: float) -> Hashable:
        i = bisect_right(self.times, t) - 1
        t0, t1, at = self.scrolls[i]
        if t < t1:
            before = self.scrolls[i - 1][2]
            at = round(before + (t - t0) / (t1 - t0) * (at - before))
        return at, self.notice(t), self.cursor(t)

    def draw(self, state: Any) -> Image.Image:
        at, notice, cursor = state
        im = self.page.crop((0, at, W, at + H))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, W, 50), fill=(228, 231, 237))
        _panel(d, (180, 9, 1100, 41), WHITE)
        _text(d, 200, 12, "travel.example/guide", 20, PALE)
        if notice is not None:
            n = self.notices[notice]
            if n.ask:
                _panel(d, (360, 250, 920, 450), WHITE, PALE)
                _text(d, 396, 300, n.text, 34, INK)
            else:
                _panel(d, (820, 630, 1250, 696), (30, 40, 66))
                _text(d, 842, 648, n.text, 24, WHITE)
        _point(d, cursor)
        return im


SCENES: dict[str, type[Scene]] = {
    "dashboard": Dashboard,
    "terminal": Terminal,
    "slides": Slides,
    "camera": Camera,
    "editor": Editor,
    "browser": Browser,
}


@dataclass(frozen=True)
class Spec:
    """One video of the set; its name is also its seed."""

    name: str
    kind: str
    minutes: float
    codec: str
    fps: int
    lengths: tuple[float, ...]

    @property
    def file(self) -> str:
        return f"{self.name}.{CODECS[self.codec][1]}"


def specs(split: str) -> list[Spec]:
    """Every kind of screen at every length, with codecs, frame rates and event lengths dealt
    out evenly over them."""
    out: list[Spec] = []
    for r, (k, kind), (m, minutes) in itertools.product(
        range(REPEATS[split]), enumerate(SCENES), enumerate(MINUTES)
    ):
        i = len(out)
        lengths = tuple(EVENT_S[(i + 2 * j) % len(EVENT_S)] for j in range(EVENTS))
        codec = list(CODECS)[(k + m + r) % len(CODECS)]
        fps = FPS[(k + 2 * m + r) % len(FPS)]
        if kind == "camera":  # fixed cameras rarely run faster
            fps = min(fps, 15)
        out.append(Spec(f"{split}-{r}-{kind}-{minutes:02d}", kind, minutes, codec, fps, lengths))
    return out


def questions(spec: Spec, scene: Scene, rng: random.Random) -> list[dict[str, Any]]:
    out = []
    for i, n in enumerate(x for x in scene.notices if x.ask):
        others = sorted({x.number for x in scene.notices} - {n.number})
        wrong = rng.sample(others, min(3, len(others)))
        while len(wrong) < 3:  # a short video with little else in it
            wrong.append(next(scene.numbers))
        options = [n.number, *wrong]
        rng.shuffle(options)
        out.append(
            {
                "qid": f"{spec.name}-{i}",
                "question": n.ask,
                "options": [f"{'ABCD'[j]}. {x}" for j, x in enumerate(options)],
                "answer": "ABCD"[options.index(n.number)],
                "t0": round(n.t0, 3),
                "t1": round(n.t1, 3),
                "seconds": round(n.t1 - n.t0, 3),
            }
        )
    return out


def make(spec: Spec, folder: Path) -> dict[str, Any]:
    """Draw and encode one video; its entry in the annotations."""
    rng = random.Random(spec.name)
    scene = SCENES[spec.kind](rng, spec.minutes * 60, spec.lengths)
    asked = questions(spec, scene, rng)
    encode(spec, scene, folder / spec.file)
    return entry(spec, asked)


def encode(spec: Spec, scene: Scene, path: Path) -> None:
    """Paint the scene frame by frame, without sound."""
    encoder, _, options, gop_s = CODECS[spec.codec]
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    try:
        with av.open(str(tmp), "w") as out:
            stream = out.add_stream(encoder, rate=spec.fps, options=options)
            assert isinstance(stream, av.VideoStream)
            cc = stream.codec_context
            cc.width, cc.height, cc.pix_fmt, cc.thread_count = W, H, "yuv420p", 2
            if spec.codec == "vp9":
                cc.bit_rate = 2_500_000  # what browsers record at
            if gop_s is not None:
                cc.gop_size = round(gop_s * spec.fps)
            before: Hashable = object()
            frame: Any = None
            for i in range(round(spec.minutes * 60 * spec.fps)):
                state = scene.state(i / spec.fps)
                if state != before:
                    frame = av.VideoFrame.from_image(scene.draw(state)).reformat(format="yuv420p")
                    before = state
                frame.pts, frame.time_base = i, Fraction(1, spec.fps)
                out.mux(stream.encode(frame))
            out.mux(stream.encode(None))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def entry(spec: Spec, asked: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "video": spec.name,
        "file": spec.file,
        "kind": spec.kind,
        "minutes": spec.minutes,
        "codec": spec.codec,
        "fps": spec.fps,
        "questions": asked,
    }


def _add(spec: Spec, folder: Path) -> Spec:
    entry = make(spec, folder / "videos")
    (folder / "parts" / f"{spec.name}.json").write_text(json.dumps(entry, indent=1) + "\n")
    return spec


def build(split: str, root: Path = Path("data"), jobs: int = 3) -> Path:
    """Make every video of the split that is missing, then write its annotations."""
    folder = root / "screens"
    videos, parts = folder / "videos", folder / "parts"  # an entry per finished video
    for d in (videos, parts):
        d.mkdir(parents=True, exist_ok=True)
    todo = [
        s
        for s in specs(split)
        if not ((videos / s.file).is_file() and (parts / f"{s.name}.json").is_file())
    ]
    context = multiprocessing.get_context("spawn")  # forking a process with threads can hang
    with ProcessPoolExecutor(jobs, mp_context=context) as pool:
        for future in as_completed([pool.submit(_add, s, folder) for s in todo]):
            s = future.result()
            size = (videos / s.file).stat().st_size / 1e6
            log.info("%s  %s, %d fps, %.1f MB", s.name, s.codec, s.fps, size)
    out = folder / f"{split}.json"
    entries = [json.loads((parts / f"{s.name}.json").read_text()) for s in specs(split)]
    out.write_text(json.dumps(entries, indent=1) + "\n")
    return out


def hits(rows: Iterable[dict[str, Any]]) -> str:
    """How many events had at least one of a method's frames in them, by the event's length."""
    cells: dict[tuple[int, str], dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["task"] not in ("screens", "sites") or "frames" not in r:
            continue
        t0, t1 = float(r["meta"]["t0"]), float(r["meta"]["t1"])
        hit = any(t0 <= t < t1 for t, _ in r["frames"])
        cells[r["budget"], r["method"]][r["meta"]["seconds"]].append(hit)
    lengths = sorted({s for c in cells.values() for s in c}, key=float)
    lines = [
        "| N | method | all | " + " | ".join(f"{float(s):g} s" for s in lengths) + " |",
        "|---:|---|---:|" + "---:|" * len(lengths),
    ]
    for (budget, method), c in sorted(cells.items()):
        columns = [[x for v in c.values() for x in v], *(c[s] for s in lengths)]
        shares = [f"{100 * float(np.mean(v)):.0f}" if v else "-" for v in columns]
        lines.append(f"| {budget} | {method} | " + " | ".join(shares) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.screens", description=__doc__.split("\n")[0])
    p.add_argument("--split", choices=sorted(REPEATS), default="dev")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--hits", type=Path, nargs="+", metavar="RUN", help="score runs, build nothing")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.hits:
        files = [f for r in a.hits for f in (r / "rows.jsonl", r / "plans.jsonl") if f.is_file()]
        rows = [json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()]
        print(hits(rows))
        return
    print(build(a.split, a.data, a.jobs))


if __name__ == "__main__":
    main()
