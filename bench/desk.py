#!/usr/bin/python3
"""Someone at a desktop of their own, filmed by GNOME's screen recorder. ``bench.sites`` starts it.

    dbus-run-session -- /usr/bin/python3 bench/desk.py plan.json folder

It runs in a session of its own, with its own message bus, home folder and invisible screen, so it
neither sees nor disturbs the desktop of whoever started it. In there it opens a real browser on
real websites, moves a real pointer, scrolls and types, and has the desktop's own recorder film it.
At the times the plan names, it opens something else for a while and closes it again.

This file runs under the system's Python, because that one has PyGObject, and uses nothing else
that is not in the standard library. It needs GNOME Shell, PipeWire, WirePlumber and Chromium.
"""

from __future__ import annotations

import fcntl
import http.server
import itertools
import json
import math
import os
import queue
import random
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import gi  # type: ignore[import-not-found, import-untyped, unused-ignore]

gi.require_version("Gio", "2.0")
from gi.repository import Gio, GLib  # type: ignore[import-not-found, unused-ignore]  # noqa: E402

assert sys.platform == "linux"  # only there is GNOME's desktop
W, H = 1280, 720
CAST, CONTROL = "org.gnome.Mutter.ScreenCast", "org.gnome.Mutter.RemoteDesktop"
KEYS = {"Control": 0xFFE3, "Alt": 0xFFE9, "Left": 0xFF51, "Escape": 0xFF1B}
LEFT = 0x110  # the left button, as the kernel numbers it

# how much a page has fetched so far; nothing while it is the empty one from before, still
# loading, or waiting for a picture that is in view
FETCHED = """(() => {
  const waits = i => !i.complete && (r => r.width && r.bottom > 0 && r.right > 0 &&
    r.top < innerHeight && r.left < innerWidth)(i.getBoundingClientRect());
  if (location.href === "about:blank" || document.readyState !== "complete") return null;
  if ([...document.images].some(waits)) return null;
  return performance.getEntriesByType("resource").length;
})()"""
# done when the page has been drawn twice, or after a while when nobody draws it
PAINTED = """Promise.race([new Promise(done => setTimeout(done, 900)),
  new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))])"""
# no to cookies that a site can do without, its greeting and its appeal for donations put away
TIDY = """{
  const no = /^(reject optional cookies|reject all|decline)$/i;
  [...document.querySelectorAll("button")].find(b => no.test(b.innerText.trim()))?.click();
  for (const b of document.querySelectorAll("#sidebar .btn-close")) if (b.offsetParent) b.click();
}"""


def path_of(name: str) -> str:
    return "/" + name.replace(".", "/")


class Desktop:
    """The desktop: starting it, asking it things, and its recorder."""

    def __init__(self) -> None:
        self.running: list[subprocess.Popen[bytes]] = []
        for command in (["pipewire"], ["wireplumber"]):
            self.start(command)
            time.sleep(0.6)
        size = f"{W}x{H}@60"
        self.start(
            [
                *("gnome-shell", "--headless", "--unsafe-mode", "--no-x11"),
                *("--wayland-display=desk-0", "--virtual-monitor", size),
            ]
        )
        self.bus = Gio.bus_get_sync(Gio.BusType.SESSION)
        os.environ["WAYLAND_DISPLAY"] = "desk-0"
        self.until(lambda: self.ask("Main.layoutManager._startingUp") is False, 40, "the desktop")
        self.ask("Main.overview.hide()")

    def start(self, command: list[str], **more: Any) -> subprocess.Popen[bytes]:
        none = subprocess.DEVNULL
        child: subprocess.Popen[bytes]
        child = subprocess.Popen(command, stdin=none, stdout=none, stderr=none, **more)
        self.running.append(child)
        return child

    def call(self, name: str, path: str, method: str, args: Any = None, on: str = "") -> Any:
        flags = Gio.DBusCallFlags.NONE
        return self.bus.call_sync(
            name, path, on or name, method, args, None, flags, 20_000, None
        ).unpack()

    def ask(self, script: str) -> Any:
        """What a line of the shell's own language gives; None when it can't answer yet."""
        try:
            fine, said = self.call(
                "org.gnome.Shell", "/org/gnome/Shell", "Eval", GLib.Variant("(s)", (script,))
            )
        except GLib.Error:
            return None
        return json.loads(said) if fine and said else None

    def until(self, there: Callable[[], Any], seconds: float, what: str) -> Any:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if found := there():
                return found
            time.sleep(0.05)
        raise TimeoutError(what)

    def windows(self) -> dict[int, str]:
        listed = self.ask(
            "JSON.stringify(global.get_window_actors().map(a => a.meta_window)"
            ".map(w => [w.get_id(), w.get_wm_class() ?? '']))"
        )
        return dict(json.loads(listed)) if isinstance(listed, str) else dict(listed or [])

    def window(self, number: int, does: str) -> None:
        self.ask(
            "{ const w = global.get_window_actors().map(a => a.meta_window)"
            f".find(w => w.get_id() === {number}); if (w) {{ {does} }} }}"
        )

    def film(self, file: Path) -> tuple[str, float]:
        """Start the recorder of the desktop; the file it writes, and when it began."""
        options = {"draw-cursor": GLib.Variant("b", True), "framerate": GLib.Variant("i", 30)}
        name = "org.gnome.Shell.Screencast"
        args = GLib.Variant("(sa{sv})", (str(file), options))
        fine, written = self.call(name, path_of(name), "Screencast", args)
        if not fine:
            raise RuntimeError("the recorder did not start")
        return str(written), time.monotonic()

    def cut(self) -> None:
        name = "org.gnome.Shell.Screencast"
        self.call(name, path_of(name), "StopScreencast")

    def close(self) -> None:
        for child in reversed(self.running):
            with suppress(ProcessLookupError):
                child.terminate()
        for child in reversed(self.running):
            with suppress(subprocess.TimeoutExpired):
                child.wait(5)
            with suppress(ProcessLookupError):
                child.kill()


class Hand:
    """The mouse and the keyboard, through the interface that remote desktops use."""

    def __init__(self, desk: Desktop, rng: random.Random) -> None:
        self.desk, self.rng = desk, rng
        self.path = desk.call(CONTROL, path_of(CONTROL), "CreateSession")[0]
        named = GLib.Variant("(ss)", (CONTROL + ".Session", "SessionId"))
        about = "org.freedesktop.DBus.Properties"
        number = desk.call(CONTROL, self.path, "Get", named, on=about)[0]
        joined = {"remote-desktop-session-id": GLib.Variant("s", number)}
        cast = desk.call(CAST, path_of(CAST), "CreateSession", GLib.Variant("(a{sv})", (joined,)))
        screen = GLib.Variant("(sa{sv})", ("", {}))
        self.screen = desk.call(CAST, cast[0], "RecordMonitor", screen, on=CAST + ".Session")[0]
        self._do("Start")
        self.x, self.y = W / 2, H / 2
        self._at(self.x, self.y)

    def _do(self, method: str, args: Any = None) -> None:
        self.desk.call(CONTROL, self.path, method, args, on=CONTROL + ".Session")

    def _at(self, x: float, y: float) -> None:
        self._do("NotifyPointerMotionAbsolute", GLib.Variant("(sdd)", (self.screen, x, y)))

    def to(self, x: float, y: float) -> None:
        """Move there as a hand does: fast in the middle, slow at the ends, not quite straight."""
        far = math.hypot(x - self.x, y - self.y)
        seconds = min(0.25 + far / 1400, 1.1) * self.rng.uniform(0.8, 1.3)
        bend = self.rng.uniform(-0.12, 0.12)
        x0, y0, began = self.x, self.y, time.monotonic()
        while (k := (time.monotonic() - began) / seconds) < 1:
            s = k * k * (3 - 2 * k)
            off = bend * math.sin(math.pi * s)
            self._at(x0 + s * (x - x0) - off * (y - y0), y0 + s * (y - y0) + off * (x - x0))
            time.sleep(1 / 60)
        self.x, self.y = x, y
        self._at(x, y)

    def button(self, down: bool) -> None:
        self._do("NotifyPointerButton", GLib.Variant("(ib)", (LEFT, down)))

    def click(self) -> None:
        time.sleep(self.rng.uniform(0.05, 0.2))
        self.button(True)
        time.sleep(0.07)
        self.button(False)

    def drag(self, x: float, y: float) -> None:
        self.button(True)
        time.sleep(0.08)
        self.to(x, y)
        self.button(False)

    def wheel(self, notches: int) -> None:
        for _ in range(abs(notches)):
            step = 1 if notches > 0 else -1
            self._do("NotifyPointerAxisDiscrete", GLib.Variant("(ui)", (0, step)))
            time.sleep(self.rng.uniform(0.05, 0.22))

    def keys(self, *names: str) -> None:
        codes = [KEYS.get(n) or ord(n) for n in names]
        for code, down in [(c, True) for c in codes] + [(c, False) for c in reversed(codes)]:
            self._do("NotifyKeyboardKeysym", GLib.Variant("(ub)", (code, down)))
            time.sleep(0.02)

    def write(self, text: str) -> None:
        for letter in text:
            self.keys(letter)
            time.sleep(self.rng.uniform(0.04, 0.2))


class Browser:
    """Chromium, over the pipe it offers for testing."""

    def __init__(self, desk: Desktop, home: Path) -> None:
        self.desk = desk
        ours_in, theirs_out = os.pipe()
        theirs_in, ours_out = os.pipe()
        high = [fcntl.fcntl(fd, fcntl.F_DUPFD, 60) for fd in (theirs_in, theirs_out)]

        def wires() -> None:
            os.dup2(high[0], 3)
            os.dup2(high[1], 4)

        desk.start(
            [
                *("chromium-browser", "--ozone-platform=wayland", "--remote-debugging-pipe"),
                *("--no-first-run", "--no-default-browser-check", "--password-store=basic"),
                *("--disable-sync", "--lang=en-US", "--start-maximized"),
                *(f"--user-data-dir={home / 'browser'}", "about:blank"),
            ],
            preexec_fn=wires,
            close_fds=False,
        )
        for fd in (theirs_in, theirs_out, *high):
            os.close(fd)
        self.out, self.numbers = ours_out, itertools.count(1)
        self.waiting: dict[int, queue.Queue[dict[str, Any]]] = {}
        threading.Thread(target=self._listen, args=(ours_in,), daemon=True).start()
        found = desk.until(self._pages, 30, "the browser")
        self.tab = found[0]["targetId"]
        self.session = self._attach(self.tab)

    def _listen(self, source: int) -> None:
        rest = b""
        while part := os.read(source, 1 << 20):
            *whole, rest = (rest + part).split(b"\0")
            for m in map(json.loads, whole):
                if "id" in m and (box := self.waiting.pop(m["id"], None)):
                    box.put(m)

    def send(self, method: str, session: str | None = None, **params: Any) -> dict[str, Any]:
        n = next(self.numbers)
        box: queue.Queue[dict[str, Any]] = queue.Queue()
        self.waiting[n] = box
        message: dict[str, Any] = {"id": n, "method": method, "params": params}
        if session:
            message["sessionId"] = session
        data = json.dumps(message).encode() + b"\0"
        while data:
            data = data[os.write(self.out, data) :]
        reply = box.get(timeout=20)
        if "error" in reply:
            raise RuntimeError(f"{method}: {reply['error']['message']}")
        result: dict[str, Any] = reply["result"]
        return result

    def _pages(self) -> list[dict[str, Any]]:
        listed = self.send("Target.getTargets")["targetInfos"]
        return [t for t in listed if t["type"] in ("page", "other") and not t.get("subtype")]

    def _attach(self, tab: str) -> str:
        session: str = self.send("Target.attachToTarget", targetId=tab, flatten=True)["sessionId"]
        return session

    def js(self, script: str, session: str | None = None) -> Any:
        given = {"expression": script, "returnByValue": True, "awaitPromise": True}
        said = self.send("Runtime.evaluate", session or self.session, **given)
        if "exceptionDetails" in said:
            raise RuntimeError(str(said["exceptionDetails"].get("text")))
        return said["result"].get("value")

    def ready(self, session: str | None = None, seconds: float = 8) -> None:
        """Wait until the page is there and has fetched nothing more for a moment, or go on."""
        since = time.monotonic()
        end, before, fetched = since + seconds, None, None
        while (now := time.monotonic()) < end:
            fetched = None
            with suppress(RuntimeError, queue.Empty):
                fetched = self.js(FETCHED, session)
            if fetched is None or fetched != before:
                before, since = fetched, now
            elif now - since > 0.25:
                break
            time.sleep(0.04)
        with suppress(RuntimeError, queue.Empty):
            self.js(PAINTED, session)

    def go(self, address: str) -> None:
        self.send("Page.navigate", self.session, url=address)
        self.ready()

    def open(self, address: str, offline: bool = False) -> tuple[str, str]:
        """A new tab in front, as when a link is opened from another program."""
        if not offline:
            tab = self.send("Target.createTarget", url=address)["targetId"]
            return tab, self._attach(tab)
        tab = self.send("Target.createTarget", url="about:blank")["targetId"]
        session = self._attach(tab)
        self.send("Network.enable", session)
        off = {"offline": True, "latency": 0, "downloadThroughput": 0, "uploadThroughput": 0}
        self.send("Network.emulateNetworkConditions", session, **off)
        self.send("Page.navigate", session, url=address)
        return tab, session

    def shut(self, tab: str) -> None:
        with suppress(RuntimeError):
            self.send("Target.closeTarget", targetId=tab)

    def there(self, tab: str) -> bool:
        return any(t["targetId"] == tab for t in self._pages())


class Person:
    """What someone does at that desktop. Every step takes a few seconds."""

    def __init__(self, plan: dict[str, Any], folder: Path) -> None:
        self.plan, self.folder = plan, folder
        self.rng = random.Random(plan["name"] + "/person")
        self.desk = Desktop()
        self.browser = Browser(self.desk, folder / "home")
        self.main = self.desk.until(self.desk.windows, 20, "the browser's window")
        for number in self.main:
            self.desk.window(number, "w.maximize(3); w.activate(global.get_current_time());")
        self.hand = Hand(self.desk, self.rng)
        self.pages = itertools.cycle(plan["pages"])
        self.left = 0.0  # when to leave this page
        self.log: dict[str, Any] = {"events": [], "trouble": []}

    # places on the page

    def top(self) -> float:
        return H - float(self.browser.js("innerHeight"))

    def seen(self, selector: str) -> list[list[float]]:
        """The middles of the elements in view that ``selector`` finds."""
        found: list[list[float]] = self.browser.js(
            f"[...document.querySelectorAll({json.dumps(selector)})]"
            ".map(e => e.getBoundingClientRect()).filter(r => r.width > 8 && r.height > 8 &&"
            " r.top > 60 && r.bottom < innerHeight - 10 && r.left > 0 && r.right < innerWidth)"
            ".map(r => [r.x + r.width / 2, r.y + r.height / 2])"
        )
        return found

    def point(self, x: float, y: float) -> None:
        self.hand.to(x, y + self.top())

    def wander(self) -> None:
        self.point(self.rng.uniform(80, W - 80), self.rng.uniform(60, H - 180))

    def pause(self, low: float, high: float) -> None:
        time.sleep(self.rng.uniform(low, high))

    def next_page(self) -> None:
        self.browser.go(next(self.pages))
        self.left = time.monotonic() + self.rng.uniform(*self.plan["stay"])

    # the things people do

    def read(self) -> None:
        """Scroll on, sometimes back, move the pointer out of the way, and look for a while."""
        if time.monotonic() > self.left:
            self.next_page()
            return self.pause(1, 3)
        what = self.rng.random()
        if what < 0.66:
            self.hand.wheel(self.rng.randint(1, 5))
        elif what < 0.76:
            self.hand.wheel(-self.rng.randint(1, 4))
        elif what < 0.9:
            self.wander()
        if self.browser.js("scrollY + innerHeight > document.documentElement.scrollHeight - 30"):
            self.left = 0  # read to the end
        self.pause(0.6, 5)

    def shop(self) -> None:
        """As ``read``, and now and then a book's own page for a while, then back to the list."""
        if self.rng.random() < 0.16 and (covers := self.seen("article.product_pod img")):
            self.point(*self.rng.choice(covers))
            self.hand.click()
            self.browser.ready()
            for _ in range(self.rng.randint(2, 4)):
                self.pause(1, 4)
                self.wander() if self.rng.random() < 0.5 else self.hand.wheel(1)
            self.hand.keys("Alt", "Left")
            self.browser.ready()
            return self.pause(1, 3)
        self.read()

    def map(self) -> None:
        """Move the map, sometimes nearer or further, and now and then to another town."""
        if time.monotonic() > self.left:
            self.next_page()
            return self.pause(1, 3)
        x, y = self.rng.uniform(420, W - 160), self.rng.uniform(140, 440)
        self.point(x, y)
        if self.rng.random() < 0.72:
            away = [self.rng.choice((-1, 1)) * self.rng.uniform(60, 260) for _ in range(2)]
            self.hand.drag(
                min(max(x + away[0], 400), W - 60), min(max(self.hand.y + away[1] / 2, 200), H - 60)
            )
        else:
            self.hand.wheel(self.rng.choice((-1, 1, 1)))
        self.pause(0.8, 5)

    def draw(self) -> None:
        """Boxes, arrows and words on a drawing board."""
        tool = self.rng.choice(["r", "o", "a", "l", "p", "t", "r", "a"])
        self.point(self.rng.uniform(300, W - 320), self.rng.uniform(110, H - 330))
        if not self.browser.js("document.hasFocus()"):
            self.hand.click()
        self.hand.keys(tool)
        self.pause(0.1, 0.4)
        if tool == "t":
            self.hand.click()
            self.pause(0.2, 0.4)
            self.hand.write(self.rng.choice(["start here", "api", "queue", "later?", "cache"]))
            self.hand.keys("Escape")
        else:
            self.hand.drag(
                self.hand.x + self.rng.uniform(70, 230), self.hand.y + self.rng.uniform(40, 130)
            )
            self.hand.keys("Escape")
        self.pause(0.8, 5)

    def tidy(self, session: str | None = None) -> None:
        for _ in range(2):  # putting one thing away can bring up another
            self.browser.js(TIDY, session)
            time.sleep(0.4)

    # the events

    def look_up(self, event: dict[str, Any]) -> dict[str, Any]:
        """Another page is in front for a while."""
        began = time.monotonic()
        tab, session = self.browser.open(event["address"], event.get("offline", False))
        self.browser.ready(session)
        if event.get("tidy"):
            self.tidy(session)
        title = self.browser.js("document.title", session)
        said = self.browser.js("(document.body?.innerText ?? '').slice(0, 300)", session)
        shown = time.monotonic()
        self.stay(event["seconds"])
        closed = time.monotonic()
        self.hand.keys("Control", "w")
        with suppress(TimeoutError):
            self.desk.until(lambda: not self.browser.there(tab), 1.5, "the tab to close")
        self.browser.shut(tab)
        return {"began": began, "shown": shown, "closed": closed, "title": title, "said": said}

    def program(self, event: dict[str, Any]) -> dict[str, Any]:
        """Another program's window is in front for a while."""
        before, began = self.desk.windows(), time.monotonic()
        child = self.desk.start(event["command"])
        new = self.desk.until(
            lambda: self.desk.windows().keys() - before.keys(), 12, " ".join(event["command"])
        )
        shown = time.monotonic()
        self.stay(event["seconds"])
        closed = time.monotonic()
        title = " ".join(name for n, name in self.desk.windows().items() if n in new)
        for number in new:
            self.desk.window(number, "w.delete(global.get_current_time());")
        with suppress(subprocess.TimeoutExpired):
            child.wait(1.5)
        for number in self.main:
            self.desk.window(number, "w.activate(global.get_current_time());")
        return {"began": began, "shown": shown, "closed": closed, "title": title, "said": ""}

    def stay(self, seconds: float) -> None:
        """Look at it; when that takes long, the pointer moves a little."""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            time.sleep(min(left, self.rng.uniform(1.5, 4)))
            if end - time.monotonic() > 1.5:
                near = self.hand.x + self.rng.uniform(-90, 90), self.rng.uniform(-60, 60)
                self.hand.to(
                    min(max(near[0], 60), W - 60), min(max(self.hand.y + near[1], 160), 660)
                )

    def happen(self, event: dict[str, Any]) -> dict[str, Any]:
        return self.program(event) if "command" in event else self.look_up(event)

    # all of it

    def work(self) -> dict[str, Any]:
        plan = self.plan
        for event in plan["events"]:  # once before the film, so that nothing waits for the network
            try:
                self.happen(event | {"seconds": 1.2, "tidy": True})
            except (TimeoutError, RuntimeError, queue.Empty) as e:
                self.log["trouble"].append(f"before: {event['label']}: {e!r}")
        self.next_page()
        self.tidy()
        self.pause(1, 2)
        step = getattr(self, plan["does"])
        file, began = self.desk.film(self.folder / "film")
        events = list(plan["events"])
        while (now := time.monotonic() - began) < plan["seconds"]:
            if events and now >= events[0]["at"]:
                event = events.pop(0)
                times = self.happen(event)
                for k in ("began", "shown", "closed"):
                    times[k] = round(times[k] - began, 3)
                self.log["events"].append({"label": event["label"], "pool": event["pool"]} | times)
                self.pause(0.8, 2)
                continue
            try:
                step()
            except (TimeoutError, RuntimeError, queue.Empty) as e:
                self.log["trouble"].append(f"{time.monotonic() - began:.1f} s: {e!r}")
                self.pause(1, 2)
        self.desk.cut()
        self.log |= {"film": file, "seconds": round(time.monotonic() - began, 3)}
        return self.log


class Broken(http.server.BaseHTTPRequestHandler):
    """A site that is out of order: it answers every request with an error and nothing else."""

    def do_GET(self) -> None:
        self.send_response(500)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *_: Any) -> None:
        pass


def main() -> None:
    plan, folder = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    broken = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Broken)
    threading.Thread(target=broken.serve_forever, daemon=True).start()
    for event in plan["events"]:
        if "address" in event:
            event["address"] = event["address"].replace(
                "{broken}", f"localhost:{broken.server_port}"
            )
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    person: Person | None = None
    try:
        person = Person(plan, folder)
        log = person.work()
        (folder / "log.json").write_text(json.dumps(log, indent=1) + "\n")
    finally:
        if person is not None:
            person.desk.close()


if __name__ == "__main__":
    main()
