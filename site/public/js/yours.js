// MOTUS on a video of the visitor's own, in their browser: the file's frame sizes, a thumbnail of
// each moment worth a look, and the frames that an agent would get. Nothing leaves the page.

import { sizes } from "./boxes.js";
import { keep } from "./keep.js";
import { choose, even, scout, tokens } from "./pick.js";
import { clock, Reader, skyline, still, thumbnail, weights } from "./player.js";

const READERS = 3; // players that look for pictures side by side
const SENT = 320; // pixels along the longer side of a frame, as the tool sends them
const count = (n) => n.toLocaleString("en-US");
const $ = (what, from = document) => from.querySelector(what);

const box = $("#demo");
const [drop, open, out] = [$(".drop", box), $("input[type=file]", box), $(".found", box)];
const [status, line, looks, tally, ours, theirs] = [".status", ".line canvas", ".stamps", ".tally", ".ours", ".theirs"].map((s) => $(s, box));
let now = null; // the video on show

const say = (what, bad = false) => {
  status.textContent = what;
  status.classList.toggle("bad", bad);
};

async function show(file, name) {
  now?.close();
  const mine = (now = { stopped: false, readers: [], pictures: new Map(), close() { this.stopped = true; this.readers.forEach((r) => r.close()); URL.revokeObjectURL(this.url); } });
  drop.classList.add("busy");
  try {
    say("Reading how large each frame is in the file.");
    const began = performance.now();
    mine.video = await sizes(file);
    mine.read = performance.now() - began;
    if (mine.stopped) return;
    mine.high = weights(mine.video);
    mine.name = name;
    mine.url = URL.createObjectURL(file);
    mine.readers = Array.from({ length: READERS }, () => new Reader(mine.url));
    out.hidden = false;
    out.classList.remove("unseen-by-us");
    box.classList.add("full");
    $(".choose", drop).textContent = "Another video";
    for (const e of [looks, ours, theirs]) e.replaceChildren();
    tally.textContent = "";
    grow(mine);
    try {
      await mine.readers[0].ready;
    } catch {
      out.classList.add("unseen-by-us");
      throw new Error(`Your browser can't play this file, so there are no pictures to show. Its ${count(mine.video.t.length)} frame sizes are drawn below all the same. MOTUS itself brings its own decoder.`);
    }
    const { width, height } = mine.readers[0];
    out.style.setProperty("--shape", `${width} / ${height}`);
    out.classList.toggle("upright", height > width);
    await pick(mine);
  } catch (e) {
    if (mine.stopped) return;
    say(e.message, true);
    if (!mine.high) out.hidden = true;
  } finally {
    if (!mine.stopped) drop.classList.remove("busy");
  }
}

function grow(mine) {
  const began = performance.now(), calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const step = () => {
    if (mine.stopped) return;
    const k = calm ? 1 : Math.min(1, (performance.now() - began) / 900);
    skyline(line, mine.video, mine.high, { grown: 1 - (1 - k) ** 3, hot: mine.times ?? [] });
    if (k < 1) requestAnimationFrame(step);
  };
  step();
}

/** Pictures of these frames, by several players at once; ``each`` is told of every one. */
async function pictures(mine, frames, side, each) {
  const { t } = mine.video, left = [...frames.entries()];
  await Promise.all(mine.readers.map(async (reader) => {
    await reader.ready;
    for (let job; (job = left.shift()) && !mine.stopped; ) {
      const [i, k] = job, hold = k + 1 < t.length ? (t[k + 1] - t[k]) / 2 : 0;
      each(i, k, await reader.at(t[k] + Math.min(hold, 0.01), (v) => still(v, side)));
    }
  }));
}

async function pick(mine) {
  const run = (mine.run = {}), late = () => mine.stopped || mine.run !== run;
  const { video } = mine, n = Number($("input[name=frames]:checked", box).value);
  drop.classList.add("busy");
  const began = performance.now(), plan = scout(video, n);
  looks.replaceChildren(...plan.listed.map(() => document.createElement("i")));
  let done = 0;
  const placed = (i, picture) => {
    if (late()) return;
    const stamp = document.createElement("canvas");
    [stamp.width, stamp.height] = [picture.width, picture.height];
    stamp.getContext("2d").drawImage(picture, 0, 0);
    looks.children[i].replaceChildren(stamp);
    say(`Looking at ${++done} of ${count(plan.listed.length)} moments.`);
  };
  const missing = [];
  plan.listed.forEach((k, i) => (mine.pictures.has(k) ? placed(i, mine.pictures.get(k)) : missing.push([i, k])));
  await pictures(mine, missing.map(([, k]) => k), 160, (i, k, picture) => {
    mine.pictures.set(k, picture);
    placed(missing[i][0], picture);
  });
  if (late()) return;
  const thumbs = plan.listed.map((k) => thumbnail(mine.pictures.get(k)));
  const chosen = choose(video, n, plan, thumbs.map((x) => x.rgb), thumbs[0].w, thumbs[0].h);
  const took = performance.now() - began;
  const kept = new Set(chosen);
  plan.listed.forEach((k, i) => looks.children[i].classList.toggle("kept", kept.has(k)));
  looks.classList.add("sorted");
  mine.times = chosen.map((k) => video.t[k]);
  skyline(line, video, mine.high, { hot: mine.times });
  const steady = even(video.t, n);
  await Promise.all([sheet(mine, ours, chosen, late), sheet(mine, theirs, steady, late)]);
  if (late()) return;
  mine.sent = chosen;
  const { width, height } = mine.readers[0], scale = Math.min(1, SENT / Math.max(width, height));
  const each = tokens(Math.round(width * scale), Math.round(height * scale));
  say("");
  const seconds = Math.round(video.seconds), instead = seconds > chosen.length ? `; one frame a second would cost ${count(seconds * each)}` : "";
  tally.textContent = `${count(video.t.length)} frames in the file, and their sizes read in ${count(Math.max(1, Math.round(mine.read)))} ms. ${count(plan.listed.length)} quick looks took this browser ${(took / 1000).toFixed(1)} s. The ${chosen.length} frames cost ${count(chosen.length * each)} tokens with Claude${instead}.`;
  drop.classList.remove("busy");
}

async function sheet(mine, place, frames, late) {
  const figures = frames.map((k) => {
    const figure = document.createElement("figure"), caption = document.createElement("figcaption"), room = document.createElement("i");
    caption.textContent = clock(mine.video.t[k] - mine.video.t[0]);
    figure.append(room, caption);
    return figure;
  });
  place.replaceChildren(...figures);
  await pictures(mine, frames, 640, (i, k, picture) => {
    if (late()) return;
    picture.setAttribute("role", "img");
    picture.setAttribute("aria-label", `The picture at ${clock(mine.video.t[k] - mine.video.t[0])}`);
    figures[i].firstChild.replaceWith(picture);
  });
}

/** The sheet as a picture to keep. */
function save() {
  const frames = [...ours.querySelectorAll("figure")];
  if (!frames.length || !now?.sent) return;
  const { width, height } = now.readers[0], across = height > width ? Math.min(8, frames.length) : 4;
  const [gap, wide] = [24, height > width ? 220 : 440], tall = Math.round((wide * height) / width), rows = Math.ceil(frames.length / across);
  const canvas = document.createElement("canvas"), g = canvas.getContext("2d");
  [canvas.width, canvas.height] = [across * wide + (across + 1) * gap, rows * (tall + 34) + (rows + 1) * gap + 56];
  g.fillStyle = "#fff";
  g.fillRect(0, 0, canvas.width, canvas.height);
  g.fillStyle = "#0a0a0b";
  frames.forEach((figure, i) => {
    const [x, y] = [gap + (i % across) * (wide + gap), gap + Math.floor(i / across) * (tall + 34 + gap)];
    g.drawImage(figure.querySelector("canvas"), x, y, wide, tall);
    g.font = '500 20px "Red Hat Mono"';
    g.fillText(figure.querySelector("figcaption").textContent, x, y + tall + 26);
  });
  g.font = '850 30px "Red Hat Display"';
  g.fillText(`${frames.length} of ${count(now.video.t.length)} frames, picked by MOTUS`, gap, canvas.height - 30);
  g.textAlign = "right";
  g.font = '500 20px "Red Hat Text"';
  g.fillText(location.host, canvas.width - gap, canvas.height - 30);
  canvas.toBlob((blob) => keep(blob, "motus-frames.png"));
}

// --- what can be pressed, dropped and chosen --------------------------------------------------

$(".choose", drop).addEventListener("click", () => open.click());
open.addEventListener("change", () => {
  if (open.files[0]) show(open.files[0], open.files[0].name);
  open.value = "";
});
$(".ours-instead", drop).addEventListener("click", async () => {
  drop.classList.add("busy");
  say("Fetching our recording.");
  try {
    const answer = await fetch("film/shop.mp4");
    if (!answer.ok) throw new Error();
    show(await answer.blob(), "our recording");
  } catch {
    drop.classList.remove("busy");
    say("Our recording didn't load. Please try again.", true);
  }
});
$(".save", box).addEventListener("click", save);
for (const radio of box.querySelectorAll("input[name=frames]"))
  radio.addEventListener("change", () => now?.high && pick(now).catch((e) => say(e.message, true)));

let over = 0;
const holds = (e) => [...(e.dataTransfer?.types ?? [])].includes("Files");
addEventListener("dragenter", (e) => holds(e) && (over++, drop.classList.add("over")));
addEventListener("dragleave", (e) => holds(e) && --over <= 0 && ((over = 0), drop.classList.remove("over")));
addEventListener("dragover", (e) => holds(e) && e.preventDefault());
addEventListener("drop", (e) => {
  if (!holds(e)) return;
  e.preventDefault();
  over = 0;
  drop.classList.remove("over");
  const file = e.dataTransfer.files[0];
  if (!file) return;
  box.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  show(file, file.name);
});
let wide = innerWidth;
addEventListener("resize", () => {
  if (innerWidth === wide || !now?.high) return;
  wide = innerWidth;
  skyline(line, now.video, now.high, { hot: now.times ?? [] });
});
