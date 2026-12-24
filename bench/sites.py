"""The "sites" task: real websites on a real desktop, filmed by its own screen recorder.

    python -m bench.sites --split dev         # data/sites/videos/*.mp4|webm and dev.json
    python -m bench.sites --split dev --sheet data/sites/dev.jpg     # a picture of every event

``bench.screens`` draws its recordings; here nothing is drawn. Someone reads an encyclopedia, looks
through photos, a bookshop or documentation, moves a map or sketches on a drawing board, for 2 to 8
minutes. Three times something else is on the screen for 1 to 16 seconds: another page, a photo, an
error of the browser, another program's window. A question asks what it was; the wrong options are
other things of the same sort, which that recording never opens.

What happens is a script (``bench.desk``), and that is how results on it are reported: the pages,
the pointer, the scrolling and the recorder are real, the person is not. The sites change, so the
same recordings can't be made twice. They show other people's pages and are not passed on; the
questions are fixed here before any method runs, and the dev and the test split share no seed.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import av
import numpy as np
from PIL import Image, ImageDraw

from bench.screens import EVENT_S, EVENTS, _font, _spans

log = logging.getLogger("bench.sites")

MINUTES = {"dev": (2, 4), "test": (2, 4, 8)}
REPEATS = {"dev": 1, "test": 4}  # recordings per kind and length
FORMATS = {"h264": ".mp4", "vp8": ".webm"}  # what GNOME's recorder writes with and without OpenH264
PLUGINS = Path("/usr/lib64/gstreamer-1.0")  # where Fedora has them
WIKI, DOCS = "https://en.wikipedia.org/wiki/", "https://docs.python.org/3/library/"
THUMBS = "https://thumb.wikimedia.org/wikipedia/commons/thumb/"
GALLERY = "https://commons.wikimedia.org/wiki/Commons:Featured_pictures/"
SHOP = "https://books.toscrape.com/catalogue/"
CHART, MAP = "https://ourworldindata.org/grapher/", "https://www.openstreetmap.org/#map="


@dataclass(frozen=True)
class Pool:
    """Things of one sort. ``things`` maps what an option says to what opens it."""

    ask: str
    things: dict[str, dict[str, Any]]


def _pages(base: str, end: str = "", **names: str) -> dict[str, dict[str, Any]]:
    return {k.replace("_", " "): {"address": f"{base}{v}{end}"} for k, v in names.items()}


def _articles(names: str) -> dict[str, dict[str, Any]]:
    return {n: {"address": WIKI + n.replace(" ", "_")} for n in names.split(", ")}


def _under(base: str, names: str, end: str = "") -> tuple[str, ...]:
    return tuple(base + n + end for n in names.split())


def _photo(place: str, file: str) -> dict[str, Any]:
    return {"address": f"{THUMBS}{place}/{file}/1280px-{file}"}


POOLS = {
    "animal": Pool(
        "At one point, an encyclopedia article about an animal was open. Which animal?",
        _articles("Elephant, Giraffe, Penguin, Kangaroo, Octopus, Flamingo, Hedgehog, Crocodile"),
    ),
    "instrument": Pool(
        "At one point, an encyclopedia article about a musical instrument was open. Which one?",
        _articles("Violin, Trumpet, Drum kit, Piano, Harp, Accordion, Saxophone, Bagpipes"),
    ),
    "fruit": Pool(
        "At one point, an encyclopedia article about a fruit was open. Which fruit?",
        _articles(
            "Banana, Strawberry, Pineapple, Watermelon, Coconut, Grape, Kiwifruit, Pomegranate"
        ),
    ),
    "sight": Pool(
        "At one point, an encyclopedia article about a famous sight was open. Which one?",
        _articles(
            "Eiffel Tower, Taj Mahal, Colosseum, Golden Gate Bridge, "
            "Machu Picchu, Sydney Opera House, Stonehenge, Great Wall of China"
        ),
    ),
    "photo": Pool(
        "At one point, a single photo was open. What did it show?",
        {
            "A lighthouse": _photo(
                "a/a6", "Aerial_photograph_60D_2012_05_13_8760_DxO_retusche.jpg"
            ),
            "An owl": _photo("5/56", "Bubo_bubo_sibiricus_-_01.JPG"),
            "A steam locomotive": _photo("5/5a", "Number_4468_Mallard_in_York.jpg"),
            "A windmill": _photo("f/fd", "DK_Fanoe_Windmill01.JPG"),
            "A hot-air balloon": _photo("8/8a", "2006_Ojiya_balloon_festival_011.jpg"),
            "A volcano": _photo("4/48", "Augustine_volcano_Jan_24_2006_-_Cyrus_Read.jpg"),
            "A waterfall": _photo(
                "c/c5",
                "Cascada_Dynjandi%2C_Vestfir%C3%B0ir%2C_Islandia%2C_2014-08-14%2C_DD_136-138_HDR.JPG",
            ),
            "A butterfly": {
                "address": "https://upload.wikimedia.org/wikipedia/commons/3/3d/"
                "Fesoj_-_Papilio_machaon_%28by%29.jpg"
            },
        },
    ),
    "island": Pool(
        "At one point, a map with an island in the middle was open. Which island?",
        _pages(
            MAP,
            Iceland="6/64.90/-18.60",
            Madagascar="5/-19.00/46.70",
            Sri_Lanka="7/7.90/80.80",
            Cuba="6/21.90/-79.20",
            Sicily="8/37.60/14.20",
            Crete="8/35.20/24.90",
            Tasmania="7/-42.10/146.60",
            Ireland="6/53.40/-8.00",
        ),
    ),
    "error": Pool(
        "At one point, a page could not be opened. What did the browser say?",
        {
            "Press space to play": {"address": WIKI + "Main_Page", "offline": True},
            "This site can't be reached": {"address": "http://intranet.invalid/start"},
            "Your connection is not private": {"address": "https://expired.badssl.com/"},
            "This page isn't working": {"address": "http://{broken}/reports"},
        },
    ),
    "module": Pool(
        "At one point, the documentation of a Python module was open. Which module?",
        {n: {"address": f"{DOCS}{n}.html"} for n in ("json", "random", "sqlite3", "datetime")}
        | {n: {"address": f"{DOCS}{n}.html"} for n in ("csv", "socket", "turtle", "calendar")},
    ),
    "chart": Pool(
        "At one point, a page with a chart was open. What was the chart about?",
        _pages(
            CHART,
            Life_expectancy="life-expectancy",
            Child_mortality="child-mortality",
            Population="population",
            CO2_emissions="annual-co2-emissions-per-country",
            Electricity_from_renewables="share-electricity-renewables",
            Cereal_yields="cereal-yield",
            Literacy="literacy-rate-adults",
            Calories_per_person="daily-per-capita-caloric-supply",
        ),
    ),
    "own": Pool(
        "At one point, one of the browser's own pages was open. Which one?",
        _pages(
            "chrome://",
            Downloads="downloads",
            Bookmarks="bookmarks",
            Settings="settings",
            Extensions="extensions",
        ),
    ),
    "program": Pool(
        "At one point, another program's window was in front of the browser. Which program?",
        {
            "Calculator": {"command": ["gnome-calculator"]},
            "Files": {"command": ["nautilus", "--new-window"]},
            "Text Editor": {"command": ["gnome-text-editor", "--new-window"]},
            "Characters": {"command": ["gnome-characters"]},
            "Clocks": {"command": ["gnome-clocks"]},
            "Calendar": {"command": ["gnome-calendar"]},
        },
    ),
    "book": Pool(
        "At one point, a bookshop's page about one book was open. Which book?",
        _pages(
            SHOP,
            "/index.html",
            Sharp_Objects="sharp-objects_997",
            The_Secret_Garden="the-secret-garden_413",
            The_Metamorphosis="the-metamorphosis_409",
            The_Stranger="the-stranger_861",
            How_Music_Works="how-music-works_979",
            The_Bear_and_the_Piano="the-bear-and-the-piano_967",
            A_Light_in_the_Attic="a-light-in-the-attic_1000",
        )
        | {"Sophie's World": {"address": SHOP + "sophies-world_966/index.html"}},
    ),
}


@dataclass(frozen=True)
class Kind:
    """What the person is doing between the events."""

    does: str  # a method of bench.desk.Person
    pages: tuple[str, ...]
    stay: tuple[float, float]  # seconds on a page
    without: tuple[str, ...] = ()  # pools that can't be told from what is there anyway


KINDS = {
    "reading": Kind(
        "read",
        _under(
            WIKI,
            "Photosynthesis Plate_tectonics Printing_press French_Revolution "
            "Cryptography Industrial_Revolution Electricity Glass Algebra Democracy "
            "Climate Silk_Road",
        ),
        (45, 110),
    ),
    "photos": Kind(
        "read",
        _under(
            GALLERY,
            "Places/Architecture/Bridges Astronomy Space_exploration "
            "Places/Architecture/Religious_buildings Places/Interiors "
            "Objects/Sculptures Places/Architecture/Cityscapes Places/Industry",
        ),
        (30, 70),
        ("photo", "sight"),
    ),
    "shop": Kind(
        "shop",
        _under(
            SHOP + "category/books/",
            "travel_2 mystery_3 historical-fiction_4 sequential-art_5 romance_8 "
            "fiction_10 nonfiction_13 science-fiction_16 fantasy_19 food-and-drink_33",
            "/index.html",
        ),
        (25, 60),
        ("book",),
    ),
    "map": Kind(
        "map",
        _under(
            MAP,
            "14/38.7139/-9.1400 14/48.2085/16.3730 14/42.3560/-71.0620 "
            "14/50.0870/14.4210 13/59.9130/10.7460 14/45.4400/12.3300 13/52.3700/4.8950 "
            "14/47.4980/19.0400",
        ),
        (40, 90),
        ("island",),
    ),
    "docs": Kind(
        "read",
        _under(
            DOCS,
            "itertools argparse pathlib logging re functools collections subprocess "
            "typing unittest",
            ".html",
        ),
        (45, 110),
        ("module",),
    ),
    "drawing": Kind("draw", ("https://excalidraw.com/",), (10_000, 10_001)),
}


@dataclass(frozen=True)
class Spec:
    """One recording of the set; its name is also its seed."""

    name: str
    kind: str
    minutes: float
    format: str
    events: tuple[tuple[str, str, float], ...]  # pool, the right option, seconds

    @property
    def file(self) -> str:
        return self.name + FORMATS[self.format]


def _least(used: Counter[str], among: list[str], rng: random.Random) -> str:
    """One of those that were used least so far."""
    few = min(used[a] for a in among)
    return rng.choice([a for a in among if used[a] == few])


def specs(split: str) -> list[Spec]:
    """Every kind at every length; formats, lengths of events, sorts of events and the things
    themselves are dealt out evenly."""
    rng = random.Random(f"sites/{split}")
    pools: Counter[str] = Counter()
    things: Counter[str] = Counter()
    out: list[Spec] = []
    for r in range(REPEATS[split]):
        for k, (kind, about) in enumerate(KINDS.items()):
            for m, minutes in enumerate(MINUTES[split]):
                i, events, taken = len(out), [], set(about.without)
                for j in range(EVENTS):
                    pool = _least(pools, [p for p in POOLS if p not in taken], rng)
                    thing = _least(things, [f"{pool}/{t}" for t in POOLS[pool].things], rng)
                    pools[pool] += 1
                    things[thing] += 1
                    taken.add(pool)
                    seconds = EVENT_S[(i + 2 * j) % len(EVENT_S)]
                    events.append((pool, thing.partition("/")[2], seconds))
                form = list(FORMATS)[(k + m + r) % len(FORMATS)]
                out.append(
                    Spec(f"{split}-{r}-{kind}-{minutes:02d}", kind, minutes, form, tuple(events))
                )
    return out


def plan(spec: Spec) -> dict[str, Any]:
    """What ``bench.desk`` is to do: pages, and when what else opens for how long."""
    rng, kind = random.Random(spec.name), KINDS[spec.kind]
    spans = _spans(rng, spec.minutes * 60, [s for _, _, s in spec.events], margin=8, apart=8)
    left = list(spec.events)
    events = []
    for at, seconds in spans:  # _spans sorts by time: find the event that has this length
        pool, thing, _ = left.pop(next(i for i, e in enumerate(left) if e[2] == seconds))
        opens = POOLS[pool].things[thing]
        events.append({"pool": pool, "label": thing, "at": at, "seconds": seconds} | opens)
    pages = rng.sample(kind.pages, len(kind.pages))
    return {
        "name": spec.name,
        "does": kind.does,
        "pages": pages,
        "stay": kind.stay,
        "seconds": spec.minutes * 60,
        "events": events,
    }


def questions(spec: Spec, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One question per event, in the order they happen."""
    rng, out = random.Random(spec.name + "/options"), []
    for i, e in enumerate(events):
        pool = POOLS[e["pool"]]
        options = [e["label"], *rng.sample(sorted(pool.things.keys() - {e["label"]}), 3)]
        rng.shuffle(options)
        out.append(
            {
                "qid": f"{spec.name}-{i}",
                "question": pool.ask,
                "options": [f"{'ABCD'[j]}. {x}" for j, x in enumerate(options)],
                "answer": "ABCD"[options.index(e["label"])],
                "pool": e["pool"],
                "t0": e["t0"],
                "t1": e["t1"],
                "seconds": e["seconds"],
            }
        )
    return out


# filming

SETTINGS = """[org/gnome/desktop/session]
idle-delay=uint32 0
[org/gnome/desktop/screensaver]
lock-enabled=false
idle-activation-enabled=false
[org/gnome/desktop/lockdown]
disable-lock-screen=true
[org/gnome/desktop/interface]
enable-hot-corners=false
[org/gnome/shell]
welcome-dialog-last-shown-version='99.0'
[org/gnome/system/wsdd]
display-mode='disabled'
[org/gnome/system/dns-sd]
display-local='disabled'
"""  # the last two: Files is not to look for devices in the network
NO_DEVICES = (
    "wireplumber.profiles = { main = { hardware.audio = disabled,"
    " hardware.bluetooth = disabled, hardware.video-capture = disabled } }\n"
)


def surroundings(folder: Path, form: str) -> dict[str, str]:
    """A home, a place for sockets and an environment that know nothing of the real ones."""
    home, run = folder / "home", folder / "run"
    for file, text in (
        (home / ".config/glib-2.0/settings/keyfile", SETTINGS),
        (home / ".config/wireplumber/wireplumber.conf.d/none.conf", NO_DEVICES),
    ):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    run.mkdir(mode=0o700)
    out = {"HOME": str(home), "XDG_RUNTIME_DIR": str(run), "PATH": "/usr/bin:/bin"}
    out |= {"LANG": "en_US.UTF-8", "TZ": "UTC", "USER": "desk", "LOGNAME": "desk"}
    out |= {"GSETTINGS_BACKEND": "keyfile", "XDG_CURRENT_DESKTOP": "GNOME"}
    out |= {"XDG_SESSION_TYPE": "wayland", "NO_AT_BRIDGE": "1"}
    out |= {"GIO_USE_VOLUME_MONITOR": "unix"}  # not the names of the computer's own disks
    if form == "vp8":  # as on a computer without OpenH264, where the recorder takes VP8 by itself
        plugins = folder / "plugins"
        plugins.mkdir()
        for p in PLUGINS.glob("*.so"):
            if p.name != "libgstopenh264.so":
                (plugins / p.name).symlink_to(p)
        out |= {
            "GST_PLUGIN_SYSTEM_PATH_1_0": str(plugins),
            "GST_REGISTRY": str(folder / "registry"),
        }
    return out


def film(spec: Spec, videos: Path) -> dict[str, Any]:
    """Have it filmed; what happened when, in seconds of the video."""
    with tempfile.TemporaryDirectory(prefix="motus-desk-", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        (folder / "plan.json").write_text(json.dumps(plan(spec), indent=1))
        with (folder / "desk.log").open("wb") as told:
            subprocess.run(
                [
                    *("dbus-run-session", "--", "/usr/bin/python3", "-u"),
                    *(str(Path(__file__).with_name("desk.py")), str(folder / "plan.json"), tmp),
                ],
                env=surroundings(folder, spec.format),
                stdin=subprocess.DEVNULL,
                stdout=told,
                stderr=told,
                timeout=spec.minutes * 60 + 240,
                check=False,
            )
        if not (folder / "log.json").is_file():
            last = (folder / "desk.log").read_text(errors="replace").splitlines()[-6:]
            raise RuntimeError(f"{spec.name}: " + " / ".join(last))
        happened: dict[str, Any] = json.loads((folder / "log.json").read_text())
        written = Path(happened.pop("film"))
        if written.suffix != FORMATS[spec.format]:
            raise RuntimeError(f"{spec.name}: the recorder wrote {written.name}")
        half = videos / f".{spec.file}"
        shutil.copyfile(written, half)
        os.replace(half, videos / spec.file)
    return happened


# when each event was in view, by the video's own clock


TILE = 10  # pixels of a frame made 160 by 90
HAIR = 0.0005  # s; an event begins this much before its first frame, and frames are never so close


def small(path: Path, spans: list[tuple[float, float]]) -> tuple[Any, Any]:
    """The times of all frames of a recording, counted from its start, and the frames within
    ``spans``, small and grey, each span's with the one before it: the recorder writes none while
    nothing changes."""

    def grey(frame: av.VideoFrame) -> Any:
        return frame.reformat(width=160, height=90, format="gray").to_ndarray().astype(np.int16)

    times: list[float] = []
    frames: dict[int, Any] = {}
    last = None
    with av.open(str(path)) as c:
        origin = (c.start_time or 0) / av.time_base
        stream = c.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for frame in c.decode(stream):
            if frame.pts is None or frame.time_base is None:
                continue
            times.append(float(frame.pts * frame.time_base) - origin)
            if any(a <= times[-1] <= b for a, b in spans):
                if last is not None and len(times) - 2 not in frames:
                    frames[len(times) - 2] = grey(last)
                frames[len(times) - 1] = grey(frame)
            last = frame
    return np.array(times), frames


def in_view(path: Path, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add ``t0`` and ``t1``: from the first frame that shows the event as its middle does to the
    first one after it that doesn't. Compared are the parts of the picture where the event has put
    something, and four of five have to be there: the top of a page that is still loading, or an
    empty window, is not the event yet. It is there at least until it was closed: an article that
    opens a preview under the pointer hasn't gone."""
    times, frames = small(path, [(e["began"] - 1, e["closed"] + 3) for e in events])

    def at(t: float) -> int:
        return max(int(np.searchsorted(times, t, side="right")) - 1, 0)

    def as_in(middle: int, e: dict[str, Any]) -> tuple[float, float]:
        there, gone = frames[middle], frames[at(e["began"] - 0.3)]
        changed = np.abs(there - gone) > 12
        ground = np.median(there[changed]) if changed.any() else 0
        drawn = changed & (np.abs(there - ground) > 12)
        parts = []
        for y in range(0, 90, TILE):
            for x in range(0, 160, TILE):
                tile = np.s_[y : y + TILE, x : x + TILE]
                if (mask := drawn[tile]).sum() >= 5:
                    without = [np.abs(there[tile] - g)[mask].mean() for g in (gone[tile], ground)]
                    parts.append((tile, mask, min(without) / 2))
        if len(parts) < 4:
            raise ValueError(f"{path.name}: nothing to be seen of {e['label']}")

        def shows(i: int) -> bool:
            if i not in frames:
                return False
            off = np.abs(frames[i] - there)
            here = sum(off[tile][mask].mean() < half for tile, mask, half in parts)
            return here >= 0.8 * len(parts)

        first, last = middle, max(middle, at(e["closed"]))
        while shows(first - 1):
            first -= 1
        while shows(last + 1):
            last += 1
        t1 = times[last + 1] if last + 1 < len(times) else e["closed"]
        return float(times[first]), float(t1)

    out = []
    for e in events:
        # On a busy machine the picture is behind the log, and the page can still be empty where
        # the log has the middle of it. How far behind is seen when it is closed.
        middle = (e["shown"] + e["closed"]) / 2
        _, end = as_in(at(middle), e)
        t0, t1 = as_in(at(middle + end - e["closed"]), e)
        out.append(e | {"t0": round(t0 - HAIR, 4), "t1": round(max(t1, end) - HAIR, 4)})
    return out


def as_asked(e: dict[str, Any]) -> bool:
    """Whether what opened is what was to open, going by its title or its text. Without a network
    the browser shows an error instead, with the name of the site for a title."""
    thing, title = POOLS[e["pool"]].things[e["label"]], e["title"]
    if e["pool"] == "error":
        return e["label"] in e["said"].replace("\u2019", "'")
    if e["pool"] in ("animal", "instrument", "fruit", "sight", "module", "book"):
        return bool(title.startswith(e["label"]))
    if e["pool"] == "photo":
        return bool(title.startswith(unquote(thing["address"].rpartition("/")[2])))
    return title not in ("", urlsplit(thing.get("address", "")).hostname)


def make(spec: Spec, folder: Path) -> dict[str, Any]:
    """Film one recording, find its events in it and write down the questions."""
    happened = film(spec, folder / "videos")
    lengths = {e["label"]: e["seconds"] for e in plan(spec)["events"]}
    if [e["label"] for e in happened["events"]] != list(lengths):
        raise RuntimeError(f"{spec.name}: not everything happened")
    if wrong := [f"{e['label']}: {e['title']}" for e in happened["events"] if not as_asked(e)]:
        raise RuntimeError(f"{spec.name}: something else opened: {', '.join(wrong)}")
    events = [e | {"seconds": lengths[e["label"]]} for e in happened["events"]]
    return describe(spec, folder, events, happened["trouble"])


def describe(
    spec: Spec, folder: Path, events: list[dict[str, Any]], trouble: list[str]
) -> dict[str, Any]:
    """What is written down about a recording once its events are found in it."""
    events = in_view(folder / "videos" / spec.file, events)
    return {
        "video": spec.name,
        "file": spec.file,
        "kind": spec.kind,
        "minutes": spec.minutes,
        "codec": spec.format,
        "fps": 30,
        "questions": questions(spec, events),
        "events": events,
        "trouble": trouble,
    }


def build(split: str, root: Path = Path("data"), jobs: int = 3, only: str = "") -> Path:
    """Film everything that is missing, then write the split's questions."""
    folder = root / "sites"
    parts = folder / "parts"
    for d in (folder / "videos", parts):
        d.mkdir(parents=True, exist_ok=True)
    wanted = [s for s in specs(split) if only in s.name]
    todo = [s for s in wanted if not (parts / f"{s.name}.json").is_file()]

    def add(spec: Spec) -> Spec:
        for left in (2, 1, 0):
            try:
                entry = make(spec, folder)
                break
            except (RuntimeError, ValueError, subprocess.TimeoutExpired) as e:
                log.warning("%s, %d tries left", e, left)
                if not left:
                    raise
        (parts / f"{spec.name}.json").write_text(json.dumps(entry, indent=1) + "\n")
        return spec

    with ThreadPoolExecutor(jobs) as pool:
        for n, future in enumerate(as_completed([pool.submit(add, s) for s in todo]), 1):
            s = future.result()
            size = (folder / "videos" / s.file).stat().st_size / 1e6
            log.info("%d/%d %s  %s, %.1f MB", n, len(todo), s.name, s.format, size)
    out = folder / f"{split}.json"
    if not only:
        entries = [json.loads((parts / f"{s.name}.json").read_text()) for s in wanted]
        out.write_text(json.dumps(entries, indent=1) + "\n")
    return out


def sheet(split: str, root: Path, out: Path, only: str = "") -> None:
    """One picture with the middle of every event, to see that it shows what the answer says."""
    tiles = []
    for spec in specs(split):
        part = root / "sites" / "parts" / f"{spec.name}.json"
        if only not in spec.name or not part.is_file():
            continue
        entry = json.loads(part.read_text())
        for q, e in zip(entry["questions"], entry["events"], strict=True):
            with av.open(str(root / "sites" / "videos" / spec.file)) as c:
                middle, frame = (q["t0"] + q["t1"]) / 2, None
                c.seek(max(int((q["t0"] - 1) * av.time_base), 0))
                for f in c.decode(video=0):
                    if frame is not None and (f.time or 0) > middle:
                        break
                    frame = f
                assert frame is not None
                tile = Image.new("RGB", (400, 250), "white")
                tile.paste(frame.to_image().resize((400, 225)), (0, 25))
            text = f"{spec.name[-13:]} {e['label'][:24]} {e['seconds']:g}s: {q['t1'] - q['t0']:.2f}"
            ImageDraw.Draw(tile).text((4, 4), text, font=_font(15), fill="black")
            tiles.append(tile)
    wide = 5
    grid = Image.new("RGB", (400 * wide, 250 * -(-len(tiles) // wide)), "white")
    for i, tile in enumerate(tiles):
        grid.paste(tile, (400 * (i % wide), 250 * (i // wide)))
    grid.save(out, quality=88)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.sites", description=__doc__.split("\n")[0])
    p.add_argument("--split", choices=sorted(REPEATS), default="dev")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--only", default="", help="recordings with this in their name")
    p.add_argument("--sheet", type=Path, help="film nothing, draw a picture of every event")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.sheet:
        sheet(a.split, a.data, a.sheet, a.only)
        return
    print(build(a.split, a.data, a.jobs, a.only))


if __name__ == "__main__":
    main()
