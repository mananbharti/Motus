"""Draws the recording that the website is built from: two minutes of someone in a web shop.

    python site/film.py            # site/public/film/shop.mp4 and .json (what is on show when)

A bug report, as an agent might get it: for one second a payment error is on the screen. The shop
is made up and everything is drawn here, so there is nothing to license. It is encoded as screen
recorders do (x264, 30 frames a second, the encoder's own keyframes) and nothing in it was
adjusted to what MOTUS picks. Needs rsvg-convert and the Inter Display font.
"""

from __future__ import annotations

# ruff: noqa: E501  (drawings read best as one line per shape)
import json
import subprocess
import tempfile
from fractions import Fraction
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

import av
from PIL import Image, ImageDraw

W, H, FPS, SECONDS = 1280, 720, 30, 120
OUT = Path(__file__).resolve().parent / "public" / "film"
FONT = "font-family='Inter Display'"
ERROR, ERROR_CODE = (86.4, 87.4), "4071"
QUESTION = "The payment failed for a moment. Which error code was on the screen?"


def svg(width: int, height: int, body: str) -> Image.Image:
    """The drawing as a picture, through rsvg-convert."""
    text = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>"
        "<defs><filter id='soft' x='-50%' y='-50%' width='200%' height='200%'>"
        "<feGaussianBlur stdDeviation='22'/></filter>"
        "<linearGradient id='shine' x1='0' y1='0' x2='1' y2='1'>"
        "<stop offset='0' stop-color='#fff' stop-opacity='.38'/>"
        "<stop offset='.5' stop-color='#fff' stop-opacity='0'/>"
        "<stop offset='1' stop-color='#000' stop-opacity='.24'/></linearGradient></defs>"
        f"{body}</svg>"
    )
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "o.png"
        subprocess.run(["rsvg-convert", "-o", out], input=text.encode(), check=True)
        return Image.open(out).convert("RGBA").copy()


def words(
    x: float, y: float, s: str, size: float, fill: str, weight: int = 700, **more: str
) -> str:
    extra = "".join(f" {k.replace('_', '-')}='{v}'" for k, v in more.items())
    return (
        f"<text x='{x}' y='{y}' {FONT} font-size='{size}' font-weight='{weight}' "
        f"letter-spacing='{-0.022 * size:.2f}' fill='{fill}'{extra}>{s}</text>"
    )


# Things for sale, each in a square of 560 units.
def shaded(shape: str, colour: str) -> str:
    return shape.format(f"fill='{colour}'") + shape.format("fill='url(#shine)'")


def shadow(cx: float, cy: float, rx: float, ry: float) -> str:
    return (
        f"<ellipse cx='{cx}' cy='{cy}' rx='{rx}' ry='{ry}' fill='#000' opacity='.34' "
        "filter='url(#soft)'/>"
    )


def lamp(a: str, b: str) -> str:
    return (
        shadow(280, 520, 190, 24)
        + "<ellipse cx='280' cy='300' rx='175' ry='60' fill='#fff' opacity='.55' filter='url(#soft)'/>"
        + shaded("<rect x='252' y='250' width='56' height='240' rx='10' {}/>", b)
        + shaded("<path d='M150 520a130 38 0 0 1 260 0z' {}/>", b)
        + shaded("<path d='M40 286a240 236 0 0 1 480 0q-240 44 -480 0z' {}/>", a)
    )


def chair(a: str, b: str) -> str:
    legs = "".join(
        f"<path d='{d}' stroke='{b}' stroke-width='16' stroke-linecap='round' fill='none'/>"
        for d in ("M170 350L110 520", "M400 350L460 520", "M230 356L215 500", "M345 356L362 500")
    )
    back = "<path d='M140 60q140 -44 280 0q34 120 -6 262q-134 40 -268 0q-40 -142 -6 -262z' {}/>"
    seat = "<path d='M112 300q168 -30 336 0q40 66 -20 78q-148 22 -296 0q-60 -12 -20 -78z' {}/>"
    return shadow(285, 522, 210, 20) + legs + shaded(back, a) + shaded(seat, a)


def vase(a: str, b: str) -> str:
    stems = "".join(
        f"<path d='M280 300Q{280 + dx * 0.3} 200 {280 + dx} {y}' stroke='#123c2c' stroke-width='9' "
        f"fill='none'/>" + shaded(f"<circle cx='{280 + dx}' cy='{y}' r='{r}' {{}}/>", b)
        for dx, y, r in ((-150, 110, 46), (-52, 52, 58), (74, 84, 50), (166, 160, 40))
    )
    body = "<path d='M236 268h88q-6 60 50 108q56 84 -20 144h-148q-76 -60 -20 -144q56 -48 50 -108z' {}/>"
    return shadow(280, 522, 170, 22) + stems + shaded(body, a)


def clock(a: str, b: str) -> str:
    ticks = "".join(
        f"<rect x='273' y='78' width='14' height='{54 if k % 3 == 0 else 30}' fill='{b}' "
        f"transform='rotate({30 * k} 280 280)'/>"
        for k in range(12)
    )
    hands = (
        f"<path d='M280 280L190 178' stroke='{b}' stroke-width='22' stroke-linecap='round'/>"
        f"<path d='M280 280L392 128' stroke='{b}' stroke-width='14' stroke-linecap='round'/>"
        "<path d='M250 318L356 424' stroke='#ff3b1f' stroke-width='7' stroke-linecap='round'/>"
        "<circle cx='280' cy='280' r='17' fill='#ff3b1f'/>"
    )
    face = "<circle cx='280' cy='280' r='236' {}/>"
    return (
        shadow(300, 520, 200, 22)
        + shaded(face, b)
        + shaded(face.replace("236", "212"), a)
        + ticks
        + hands
    )


def radio(a: str, b: str) -> str:
    holes = "".join(
        f"<circle cx='{102 + 25 * c}' cy='{252 + 25 * r}' r='7.5' fill='{b}'/>"
        for r in range(9)
        for c in range(9)
    )
    return (
        shadow(280, 522, 250, 20)
        + "<path d='M430 170L530 24' stroke='#d8d8d8' stroke-width='8' stroke-linecap='round'/>"
        + shaded("<rect x='34' y='170' width='492' height='344' rx='44' {}/>", a)
        + holes
        + shaded("<circle cx='420' cy='318' r='76' {}/>", b)
        + "<path d='M420 318L462 268' stroke='#fff' stroke-width='10' stroke-linecap='round'/>"
        + f"<rect x='350' y='436' width='140' height='26' rx='13' fill='{b}'/>"
    )


def teapot(a: str, b: str) -> str:
    return (
        shadow(280, 516, 230, 22)
        + f"<path d='M420 236q140 -40 108 90q-22 84 -128 100' stroke='{b}' stroke-width='34' fill='none'/>"
        + shaded("<path d='M150 400q-90 -20 -104 -176l-34 -20q50 -34 96 -10q10 70 84 100z' {}/>", a)
        + shaded("<path d='M96 330q0 -150 184 -150t184 150t-90 176h-188q-90 -30 -90 -176z' {}/>", a)
        + shaded("<path d='M176 196q104 -66 208 0q-104 34 -208 0z' {}/>", b)
        + shaded("<circle cx='280' cy='138' r='26' {}/>", b)
    )


# name, price, what it says about itself, page colour, ink, drawing
GOODS: dict[str, tuple[str, str, str, str, str, str]] = {
    "lamp": (
        "Halo lamp",
        "€89",
        "Warm light, no glare.",
        "#ffc400",
        "#1b1400",
        lamp("#e4261c", "#fff3dc"),
    ),
    "chair": (
        "Perch chair",
        "€140",
        "One shell, four legs.",
        "#1f49ff",
        "#ffffff",
        chair("#ffc0d6", "#fff3dc"),
    ),
    "vase": (
        "Bulb vase",
        "€45",
        "Room for four stems.",
        "#00a06c",
        "#ffffff",
        vase("#fff3dc", "#ff5a36"),
    ),
    "clock": (
        "Noon clock",
        "€62",
        "Silent, and big.",
        "#ff93c1",
        "#40001f",
        clock("#fff6ea", "#5a0a2e"),
    ),
    "radio": (
        "Dial radio",
        "€118",
        "One knob. That's all.",
        "#ff6a13",
        "#1c0a00",
        radio("#14224e", "#ffd9a8"),
    ),
    "teapot": (
        "Drip teapot",
        "€54",
        "Pours without a drop.",
        "#00b1c9",
        "#00282e",
        teapot("#ffd33d", "#14224e"),
    ),
}


def bar(ink: str, cart: int) -> str:
    nav = "".join(
        words(x, 47, s, 17, ink, 500)
        for x, s in ((520, "Light"), (590, "Seats"), (662, "Table"), (734, "Sound"))
    )
    return (
        words(48, 50, "Oddment", 30, ink, 800) + nav + words(1148, 47, f"Cart {cart}", 17, ink, 600)
    )


def button(x: float, y: float, w: float, s: str, fill: str, ink: str) -> str:
    return f"<rect x='{x}' y='{y}' width='{w}' height='58' rx='29' fill='{fill}'/>" + words(
        x + w / 2, y + 37, s, 20, ink, 650, text_anchor="middle"
    )


@cache
def product(name: str, cart: int) -> Image.Image:
    title, price, about, page, ink, drawing = GOODS[name]
    first, second = title.split(" ")
    paper = "#fff" if ink != "#ffffff" else "#101010"
    return svg(
        W,
        H,
        f"<rect width='{W}' height='{H}' fill='{page}'/>"
        f"<circle cx='930' cy='390' r='318' fill='#fff' opacity='.16'/>"
        f"<g transform='translate(640 92) scale(1.04)'>{drawing}</g>"
        + bar(ink, cart)
        + words(44, 288, first, 128, ink, 850)
        + words(44, 400, second, 128, ink, 850)
        + words(50, 462, price, 25, ink, 700)
        + words(134, 462, about, 25, ink, 450)
        + button(48, 512, 218, "Add to cart", ink, paper),
    ).convert("RGB")


@cache
def home(cart: int) -> Image.Image:
    """The front page, 1,560 pixels high, to be scrolled."""
    tiles = ""
    for k, (title, price, _, page, ink, drawing) in enumerate(GOODS.values()):
        x, y = 40 + 404 * (k % 3), 740 + 404 * (k // 3)
        tiles += (
            f"<rect x='{x}' y='{y}' width='392' height='392' rx='26' fill='{page}'/>"
            f"<g transform='translate({x + 62} {y + 26}) scale(.48)'>{drawing}</g>"
            + words(x + 24, y + 366, title, 22, ink, 700)
            + words(x + 368, y + 366, price, 22, ink, 500, text_anchor="end")
        )
    return svg(
        W,
        1560,
        "<rect width='1280' height='1560' fill='#fff7ea'/><rect width='1280' height='720' fill='#ff4f38'/>"
        "<circle cx='960' cy='410' r='300' fill='#fff' opacity='.15'/>"
        f"<g transform='translate(660 96) scale(1.06)'>{GOODS['radio'][5]}</g>"
        + bar("#fff", cart)
        + words(44, 300, "Odd things", 112, "#fff", 850)
        + words(44, 404, "for homes.", 112, "#fff", 850)
        + button(48, 500, 210, "See them all", "#fff", "#ff4f38")
        + tiles,
    ).convert("RGB")


@cache
def basket() -> Image.Image:
    lines = ""
    for k, name in enumerate(("lamp", "chair", "clock")):
        title, price, about, page, _, drawing = GOODS[name]
        y = 176 + 156 * k
        lines += (
            f"<rect x='48' y='{y}' width='190' height='136' rx='20' fill='{page}'/>"
            f"<g transform='translate(82 {y + 8}) scale(.215)'>{drawing}</g>"
            + words(270, y + 62, title, 32, "#1b1400", 750)
            + words(270, y + 96, about, 19, "#6b6250", 450)
            + words(760, y + 72, price, 32, "#1b1400", 650, text_anchor="end")
        )
    return svg(
        W,
        H,
        "<rect width='1280' height='720' fill='#ffe9c9'/>"
        + bar("#1b1400", 3)
        + words(48, 144, "Your cart", 56, "#1b1400", 850)
        + lines
        + "<rect x='852' y='176' width='380' height='292' rx='26' fill='#fff'/>"
        + words(884, 236, "Three things", 24, "#1b1400", 550)
        + words(1200, 236, "€291", 24, "#1b1400", 550, text_anchor="end")
        + words(884, 278, "Delivery", 24, "#6b6250", 450)
        + words(1200, 278, "Free", 24, "#6b6250", 450, text_anchor="end")
        + words(884, 350, "€291", 60, "#1b1400", 850)
        + button(884, 382, 316, "Check out", "#1b1400", "#fff"),
    ).convert("RGB")


FIELDS = (("Name", "Ida Berg"), ("Street", "12 Orchard Lane"), ("City", "Tromsø"))


@lru_cache(maxsize=512)
def checkout(typed: tuple[int, ...], paying: int) -> Image.Image:
    rows = ""
    for k, ((label, value), count) in enumerate(zip(FIELDS, typed, strict=True)):
        y = 208 + 122 * k
        on = 0 < count < len(value)
        rows += (
            words(110, y, label, 18, "#5b4a8f", 600)
            + f"<rect x='108' y='{y + 14}' width='500' height='62' rx='14' fill='#f4f0ff' "
            f"stroke='{'#5a31ff' if on else '#ddd3ff'}' stroke-width='{3 if on else 2}'/>"
            + words(130, y + 54, value[:count], 25, "#190a4a", 550)
        )
    dots = "".join(
        f"<circle cx='{886 + 26 * k}' cy='554' r='7' fill='#fff' opacity='{1 if k == paying % 3 else 0.35}'/>"
        for k in range(3)
    )
    pay = button(752, 524, 320, "" if paying >= 0 else "Pay €291", "#190a4a", "#fff")
    return svg(
        W,
        H,
        "<rect width='1280' height='720' fill='#b49cff'/>"
        + bar("#190a4a", 3)
        + "<rect x='64' y='100' width='590' height='560' rx='34' fill='#fff'/>"
        + words(108, 162, "Where to?", 40, "#190a4a", 850)
        + rows
        + "<rect x='708' y='100' width='408' height='560' rx='34' fill='#190a4a' opacity='.1'/>"
        + words(752, 172, "€291", 76, "#190a4a", 850)
        + words(752, 214, "Three odd things", 22, "#190a4a", 500)
        + "".join(
            f"<rect x='{752 + 112 * k}' y='262' width='98' height='98' rx='20' fill='{GOODS[g][3]}'/>"
            f"<g transform='translate({766 + 112 * k} 274) scale(.13)'>{GOODS[g][5]}</g>"
            for k, g in enumerate(("lamp", "chair", "clock"))
        )
        + pay
        + (dots if paying >= 0 else ""),
    ).convert("RGB")


@cache
def thanks() -> Image.Image:
    return svg(
        W,
        H,
        "<rect width='1280' height='720' fill='#b8f02a'/>"
        + bar("#142000", 0)
        + "<circle cx='960' cy='390' r='236' fill='#142000'/>"
        "<path d='M850 396L930 474L1078 312' stroke='#b8f02a' stroke-width='46' fill='none' "
        "stroke-linecap='round' stroke-linejoin='round'/>"
        + words(44, 330, "Paid.", 150, "#142000", 850)
        + words(50, 398, "Three odd things are on their way.", 28, "#142000", 550),
    ).convert("RGB")


@cache
def failed() -> Image.Image:
    """What covers the page for a second."""
    return svg(
        W,
        H,
        "<rect width='1280' height='720' fill='#12062e' opacity='.62'/>"
        "<rect x='330' y='196' width='620' height='316' rx='34' fill='#fff'/>"
        "<circle cx='404' cy='282' r='34' fill='#e4261c'/>"
        "<path d='M391 269L417 295M417 269L391 295' stroke='#fff' stroke-width='8' stroke-linecap='round'/>"
        + words(462, 296, "Payment failed", 44, "#190a4a", 800)
        + words(372, 414, f"Error {ERROR_CODE}", 84, "#e4261c", 850)
        + words(376, 466, "Nothing was charged.", 24, "#5b4a8f", 500),
    )


@cache
def offer() -> Image.Image:
    """What every shop puts in the way."""
    return svg(
        W,
        H,
        "<rect width='1280' height='720' fill='#000' opacity='.45'/>"
        "<rect x='390' y='170' width='500' height='360' rx='34' fill='#fff'/>"
        + words(434, 262, "10% off", 72, "#ff4f38", 850)
        + words(436, 312, "for your address. No, really.", 24, "#1b1400", 500)
        + "<rect x='434' y='344' width='412' height='58' rx='14' fill='#f3efe8'/>"
        + words(456, 381, "you@example.com", 21, "#9a917f", 450)
        + button(434, 424, 412, "Fine", "#1b1400", "#fff"),
    )


@cache
def added(title: str) -> Image.Image:
    return svg(
        330,
        76,
        "<rect width='330' height='76' rx='20' fill='#101010'/>"
        + words(26, 47, f"{title} added", 22, "#fff", 600),
    )


# What is on the screen from when on. Scrolling: (starts, ends, from, to), eased.
PAGES: list[tuple[float, str, Any]] = [
    (0, "home", 0),
    (19.6, "lamp", 0),
    (31.2, "chair", 1),
    (42.8, "vase", 2),
    (51.5, "clock", 2),
    (62.3, "basket", None),
    (69.7, "checkout", None),
    (93.6, "thanks", None),
    (101.9, "radio", 0),
    (111.2, "teapot", 0),
]
SCROLLS = [(4.2, 5.4, 0, 560), (9.1, 10.2, 560, 840), (15.6, 16.6, 840, 560)]
TOASTS = [(28.3, 30.9, "Halo lamp"), (39.9, 42.4, "Perch chair"), (59.4, 61.9, "Noon clock")]
OFFER = (11.4, 14.1)
TYPING = [(71.2, 0.16), (74.4, 0.13), (77.9, 0.2)]  # starts, seconds a letter
PAYING = [(85.1, ERROR[0]), (91.4, 93.6)]
# where the mouse is told to go, and when it gets there
MOUSE = [
    (0, 700, 420), (3.8, 330, 530), (8.4, 820, 300), (11.0, 910, 480), (13.9, 640, 452),
    (17.6, 620, 400), (19.4, 210, 420), (24.0, 980, 360), (28.2, 156, 541), (31.0, 760, 610),
    (35.5, 900, 300), (39.8, 160, 542), (42.6, 700, 47), (47.0, 980, 250), (51.3, 1010, 500),
    (55.9, 930, 380), (59.3, 150, 541), (62.1, 1170, 44), (66.0, 520, 390), (69.5, 1040, 411),
    (71.0, 330, 256), (74.2, 340, 378), (77.7, 350, 500), (84.9, 912, 552), (90.0, 840, 470),
    (91.2, 910, 553), (97.0, 420, 390), (101.7, 752, 46), (106.0, 1060, 420), (111.0, 690, 46),
    (115.3, 940, 300), (119.0, 300, 560),
]  # fmt: skip


def eased(k: float) -> float:
    k = min(max(k, 0.0), 1.0)
    return k * k * (3 - 2 * k)


def mouse(t: float) -> tuple[int, int]:
    x0, y0 = MOUSE[0][1:]
    for at, x, y in MOUSE[1:]:
        k = eased((t - at + 0.8) / 0.8)
        if k <= 0:
            break
        x0, y0 = x0 + (x - x0) * k, y0 + (y - y0) * k
    return round(x0), round(y0)


def moment(t: float) -> tuple[Any, ...]:
    """Everything that decides what frame ``t`` shows."""
    _, page, cart = [p for p in PAGES if p[0] <= t][-1]
    scroll = 0
    for a, b, y0, y1 in SCROLLS:
        if page == "home" and t >= a:
            scroll = round(y0 + (y1 - y0) * eased((t - a) / (b - a)))
    toast = next((name for a, b, name in TOASTS if a <= t < b), None)
    typed = tuple(
        min(len(v), max(0, int((t - a) / each)))
        for (a, each), (_, v) in zip(TYPING, FIELDS, strict=True)
    )
    paying = next((int((t - a) / 0.3) % 3 for a, b in PAYING if a <= t < b), -1)
    over = "failed" if ERROR[0] <= t < ERROR[1] else "offer" if OFFER[0] <= t < OFFER[1] else None
    if page != "checkout":
        typed, paying = (), -1
    if page in GOODS and any(name == GOODS[page][0] and t >= a for a, _, name in TOASTS):
        cart += 1
    return page, cart, scroll, toast, typed, paying, over, mouse(t)


def draw(state: tuple[Any, ...]) -> Image.Image:
    page, cart, scroll, toast, typed, paying, over, at = state
    if page == "home":
        out = home(cart).crop((0, scroll, W, scroll + H))
    elif page == "checkout":
        out = checkout(typed, paying).copy()
    else:
        out = {"basket": basket, "thanks": thanks}.get(page, lambda: product(page, cart))().copy()
    if toast:
        card = added(toast)
        out.paste(card, (W - 378, 88), card)
    if over:
        card = failed() if over == "failed" else offer()
        out.paste(card, (0, 0), card)
    x, y = at
    arrow = [
        (x, y),
        (x, y + 25),
        (x + 6, y + 19),
        (x + 11, y + 29),
        (x + 15, y + 27),
        (x + 10, y + 17),
        (x + 18, y + 17),
    ]
    ImageDraw.Draw(out).polygon(arrow, fill=(0, 0, 0), outline=(255, 255, 255))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "shop.mp4"
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=FPS, options={"preset": "veryfast", "crf": "23"})
        assert isinstance(stream, av.VideoStream)
        cc = stream.codec_context
        cc.width, cc.height, cc.pix_fmt, cc.thread_count = W, H, "yuv420p", 2
        before: tuple[Any, ...] | None = None
        frame: Any = None
        for i in range(SECONDS * FPS):
            state = moment(i / FPS)
            if state != before:
                frame = av.VideoFrame.from_image(draw(state)).reformat(format="yuv420p")
                before = state
            frame.pts, frame.time_base = i, Fraction(1, FPS)
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    about = {
        "seconds": SECONDS,
        "fps": FPS,
        "error": ERROR,
        "question": QUESTION,
        "answer": ERROR_CODE,
    }
    path.with_suffix(".json").write_text(json.dumps(about) + "\n")
    print(path, f"{path.stat().st_size / 1e6:.2f} MB, {SECONDS * FPS} frames")


if __name__ == "__main__":
    main()
