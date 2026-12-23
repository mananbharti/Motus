// Eight looks at a recording of the benchmark: somewhere in it something shows for one second.
// First with nothing to go by, then with the sizes that the file has for each of its frames.

import { sizes } from "./boxes.js";
import { clock, Reader, skyline, still, weights } from "./player.js";

const LOOKS = 8;
const [FROM, TO] = [63.709, 64.709]; // when the message is up: bench/screens.py's dev-0-dashboard-02
const LENGTH = 120;

const box = document.getElementById("game");
const $ = (what) => box.querySelector(what);
const [view, when, line, bars, spots, cursor, told, more] = [".view", ".when", ".time", ".time canvas", ".spots", ".cursor", ".told", ".more"].map($);
const reader = new Reader("film/alerts.mp4");
let [used, round, busy, over, at] = [0, 1, false, false, 30];
let [data, high] = [null, null];

const tell = (text) => (told.textContent = text);
const place = (s) => `${(100 * s) / LENGTH}%`;
const say = () => line.setAttribute("aria-valuetext", `${clock(at)}, ${LOOKS - used} looks left`);

function point(s) {
  at = Math.min(LENGTH - 0.1, Math.max(0, s));
  cursor.style.left = place(at);
  line.setAttribute("aria-valuenow", at.toFixed(1));
  say();
}

async function look() {
  if (busy || over) return;
  busy = true;
  const s = at;
  try {
    const picture = await reader.at(s, (v) => still(v, 1280));
    view.replaceChildren(picture);
    when.textContent = clock(s);
    const spot = document.createElement("span"), stamp = document.createElement("canvas");
    [stamp.width, stamp.height] = [192, 108];
    stamp.getContext("2d").drawImage(picture, 0, 0, 192, 108);
    spot.append(stamp);
    spot.style.left = place(s);
    spots.append(spot);
    used++;
    // the recording has ten frames a second, and the first with the message is the one after FROM
    const found = s >= FROM + 0.09 && s < TO + 0.09;
    if (found) {
      over = true;
      spot.classList.add("hit");
      box.classList.add("won");
      tell(round === 1
        ? `There it is: order 5738, on look ${used}. That was luck. Eight evenly spaced looks catch a message like this one time in fifteen.`
        : `There it is: order 5738, on look ${used}. You did what MOTUS does: read the sizes, then look where something happened.`);
      offer();
    } else if (used === LOOKS) {
      over = true;
      tell(round === 1
        ? "That was your last look, and the message is still in there somewhere. Eight evenly spaced frames miss a message like this fourteen times out of fifteen."
        : "Not this time. The message came up just after 1:03, under the second tallest bar. MOTUS checks all the tall ones before it chooses.");
      offer();
    } else tell(`Not here. ${LOOKS - used} ${LOOKS - used === 1 ? "look" : "looks"} left.`);
    say();
  } catch {
    tell("Your browser can't play the recording, sorry.");
  }
  busy = false;
}

function offer() {
  more.classList.add("on");
  more.textContent = round === 1 ? "Show me the file's sizes" : "Play again";
}

async function again() {
  const next = round === 1 ? 2 : 1;
  [used, round, over] = [0, next, false];
  more.classList.remove("on");
  box.classList.remove("won");
  spots.replaceChildren();
  box.classList.toggle("helped", round === 2);
  tell(round === 2 ? "Eight more looks. The bars show how much the file spends on each moment. Try the tall ones." : "Eight looks. Pick a spot on the line.");
  if (round === 2) {
    data ??= await sizes(await (await fetch("film/alerts.mp4")).blob());
    high ??= weights(data, 1);
    const began = performance.now();
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const grow = () => {
      const k = calm ? 1 : Math.min(1, (performance.now() - began) / 900);
      skyline(bars, data, high, { grown: 1 - (1 - k) ** 3 });
      if (k < 1 && round === 2) requestAnimationFrame(grow);
    };
    grow();
  }
  line.focus({ preventScroll: true });
}

/** The time under the pointer; once the bars are drawn, a tall one nearby attracts it. */
const under = (e) => {
  const r = line.getBoundingClientRect(), a_pixel = LENGTH / r.width;
  const s = (e.clientX - r.left) * a_pixel, reach = (matchMedia("(pointer: coarse)").matches ? 12 : 6) * a_pixel;
  if (round === 1 || !high) return s;
  let top = -1;
  data.t.forEach((t, k) => Math.abs(t - s) <= reach && high[k] > (high[top] ?? 0.2) && (top = k));
  return top < 0 ? s : data.t[top] + 0.05;
};
line.addEventListener("pointermove", (e) => e.pointerType === "mouse" && point(under(e)));
line.addEventListener("click", (e) => (point(under(e)), look()));
line.addEventListener("keydown", (e) => {
  const by = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10, Home: -LENGTH, End: LENGTH }[e.key];
  if (by) point(at + by);
  else if (e.key === "Enter" || e.key === " ") look();
  else return;
  e.preventDefault();
});
more.addEventListener("click", again);
addEventListener("resize", () => round === 2 && high && skyline(bars, data, high));
point(30);
box.classList.add("ready");
