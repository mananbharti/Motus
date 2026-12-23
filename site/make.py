"""Runs MOTUS on the website's recording and writes what the page shows of it.

    python site/film.py && python site/make.py       # site/public/film/*

Nothing on the page is staged: the eight frames are what ``index_video`` and ``allocate`` choose
with their defaults, the evenly spaced ones are the middles of eight equal parts, and the sizes
are those of the file's packets. The pictures are thumbnails and stills of the same recording.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from motus.index import index_video  # noqa: E402
from motus.scout import Scout  # noqa: E402
from motus.tokens import VENDORS  # noqa: E402

FILM = ROOT / "site" / "public" / "film"
FRAMES = 8
CELL, COLUMNS, CELLS = (128, 64), 16, 256  # thumbnails on one sheet of 2048 x 1024 pixels
SLIT = 0.72  # the column of each frame that the side of the block shows, as a share of its width
STILL = (640, 360)


def runs(values: list[int]) -> list[int]:
    """1, 1, 1, 4, 4 as [1, 3, 4, 2]."""
    out: list[int] = []
    for v in values:
        if out and out[-2] == v:
            out[-1] += 1
        else:
            out += [v, 1]
    return out


def distinct(small: list[np.ndarray]) -> tuple[list[int], list[int]]:
    """Which frames to keep a picture of, and which of those each frame looks like. Most frames
    are the same as the one before; the limit is raised until the rest fit on the sheet."""
    stack = np.stack(small).astype(np.int16)
    for limit in range(4, 60, 2):
        kept: list[int] = []
        like: list[int] = []
        for i, one in enumerate(stack):
            if kept:
                off = np.abs(stack[kept] - one).max(axis=(1, 2, 3))
                k = int(off.argmin())
                if off[k] <= limit:
                    like.append(k)
                    continue
            if len(kept) == CELLS:
                break
            kept.append(i)
            like.append(len(kept) - 1)
        if len(like) == len(small):
            return kept, like
    raise SystemExit(f"more than {CELLS} different pictures")


INK, RED = (10, 10, 11), (255, 59, 31)


def bars(sizes: np.ndarray, keys: np.ndarray, hot: slice) -> Image.Image:
    """What the file spends on each moment, for readers who see the page without the stage.
    Keyframes repeat the whole picture whether it changed or not, so they count as usual frames."""
    plain = np.flatnonzero(~keys)
    usual = np.median(sizes[plain])
    s = np.interp(np.arange(sizes.size), plain, sizes[plain])
    s[keys] = np.minimum(s[keys], usual)
    high = (np.clip(s - usual, 0, None) / (s.max() - usual)) ** 0.6
    wide, tall, step = 1800, 256, 6
    picture = Image.new("RGB", (wide, tall), INK)
    draw = ImageDraw.Draw(picture)
    for k in range(wide // step):
        part = slice(k * sizes.size * step // wide, (k + 1) * sizes.size * step // wide)
        up = max(3, round(float(high[part].max()) * (tall - 4)))
        red = part.start < hot.stop and part.stop > hot.start and high[part].max() > 0.5
        colour = RED if red else (255, 255, 255)
        draw.rectangle((k * step, tall - up, k * step + step - 3, tall), fill=colour)
    return picture


def stamps(cells: list[Image.Image], looked: list[int], chosen: set[int]) -> Image.Image:
    """The thumbnails that MOTUS looked at, the chosen ones marked."""
    (w, h), gap, across = (140, 79), 16, 9
    rows = -(-len(looked) // across)
    picture = Image.new("RGB", (across * (w + gap) - gap + 8, rows * (h + gap) - gap + 8), INK)
    draw = ImageDraw.Draw(picture)
    for k, i in enumerate(looked):
        x, y = 4 + k % across * (w + gap), 4 + k // across * (h + gap)
        stamp = cells[i].resize((w, h), Image.Resampling.LANCZOS)
        if i in chosen:
            draw.rounded_rectangle((x - 4, y - 4, x + w + 3, y + h + 3), 7, fill=RED)
        else:
            stamp = Image.blend(Image.new("RGB", (w, h), INK), stamp, 0.38)
        picture.paste(stamp, (x, y))
    return picture


def main() -> None:
    about = json.loads((FILM / "shop.json").read_text())
    path = FILM / "shop.mp4"
    with tempfile.TemporaryDirectory(prefix="motus-site-") as cache:
        ix = index_video(path, cache=cache, look_ahead=FRAMES)
        chosen = ix.allocate(FRAMES, scout=Scout())
        with np.load(ix.root / "thumbs.npz") as z:
            looked = sorted(int(i) for i in z["frame"])
        sizes, times, keys = ix.packet_bytes(), ix.t, ix.key
    count, seconds = times.size, about["seconds"]
    mine = [f.index for f in chosen.frames]
    even = [int((i + 0.5) / FRAMES * count) for i in range(FRAMES)]

    cells: list[Image.Image] = []
    small: list[np.ndarray] = []
    slit = np.zeros((256, count // 2, 3), dtype=np.uint8)
    stills = {0: "start"} | {f: f"even-{k}" for k, f in enumerate(even)}
    stills |= {f: f"motus-{k}" for k, f in enumerate(mine)}
    with av.open(str(path)) as video:
        for i, frame in enumerate(video.decode(video=0)):
            image = frame.to_image()
            cells.append(image.resize(CELL, Image.Resampling.BOX))
            small.append(np.asarray(cells[-1].resize((16, 8), Image.Resampling.BOX)))
            if i % 2 == 0:
                x = round(SLIT * image.width)
                column = image.crop((x - 1, 0, x + 2, image.height))
                slit[:, i // 2] = np.asarray(column.resize((1, 256), Image.Resampling.BOX))[:, 0]
            if i in stills:
                still = image.resize(STILL, Image.Resampling.LANCZOS)
                still.save(FILM / f"{stills[i]}.webp", quality=86, method=6)
    kept, like = distinct(small)
    sheet = Image.new("RGB", (COLUMNS * CELL[0], CELLS // COLUMNS * CELL[1]))
    for k, i in enumerate(kept):
        sheet.paste(cells[i], (k % COLUMNS * CELL[0], k // COLUMNS * CELL[1]))
    sheet.save(FILM / "frames.webp", quality=80, method=6)
    Image.fromarray(slit).save(FILM / "slit.webp", quality=86, method=6)
    fails = slice(*(round(t * about["fps"]) for t in about["error"]))
    bars(sizes.astype(float), keys.astype(bool), fails).save(FILM / "sizes.webp", lossless=True)
    stamps(cells, looked, set(mine)).save(FILM / "looks.webp", quality=84, method=6)

    each = VENDORS["claude"].tokens(320, 180)
    error = about["error"]
    data = {
        **about,
        "frames": count,
        "size": path.stat().st_size,
        "bytes": [int(b) for b in sizes],
        "keys": [int(i) for i in np.nonzero(keys)[0]],
        "looked": looked,
        "motus": mine,
        "even": even,
        "caught": {
            "motus": [k for k, i in enumerate(mine) if error[0] <= times[i] < error[1]],
            "even": [k for k, i in enumerate(even) if error[0] <= times[i] < error[1]],
        },
        "tokens": {
            "each": each,
            "motus": each * FRAMES,
            "all": each * count,
            "second": each * seconds,
        },
        "like": runs(like),
        "slit": SLIT,
    }
    (FILM / "data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(len(kept), "different pictures")
    print("MOTUS", [round(float(times[i]), 1) for i in mine], "looked at", len(looked))
    print("even ", [round(float(times[i]), 1) for i in even], "caught", data["caught"])
    for f in sorted(FILM.iterdir()):
        print(f"{f.stat().st_size / 1000:8.1f} kB  {f.name}")


if __name__ == "__main__":
    main()
