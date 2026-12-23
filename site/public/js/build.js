// The challenge for developers: an editor, a worker that runs what is in it, and a board that
// shows what its looks catch. And the box for ideas.

import { HARNESS, check, judge, total } from "./challenge.js";
import { closed, post } from "./join.js";
import { weights } from "./player.js";

const REPO = "https://github.com/mananbharti/Motus";
const KEEP = "motus-picker"; // where this browser remembers the visitor's own code
const LIMIT = 10; // seconds a picker may take for all recordings
const NAMES = { browser: "Browser", camera: "Camera", dashboard: "Dashboard", editor: "Editor", slides: "Slides", terminal: "Terminal" };
const [RED, SIZES] = ["#ff3b1f", "#77777f"];
const opened = performance.now();
const $ = (what, from = document) => from.querySelector(what);
const box = $("#try"), board = $(".board");
const [area, colours, button, said, send] = ["#code", ".pad pre", ".run", ".said", ".send"].map((s) => $(s, box));
const [points, whose, rivals, starts] = [$(".points b", box), $(".whose", box), $(".rivals", box), $(".starts", box)];
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

const memory = {
  get() { try { return localStorage.getItem(KEEP); } catch { return null; } },
  set(code) { try { localStorage.setItem(KEEP, code); } catch { /* private window */ } },
};
const say = (what, bad = false) => {
  said.textContent = what;
  said.classList.toggle("bad", bad);
};

// --- the board ------------------------------------------------------------------------------

const { n, steps, films } = await fetch("film/challenge.json").then((r) => r.json()).catch((e) => {
  say("The recordings didn't load. Please reload the page.", true);
  throw e;
});
const events = films.reduce((sum, f) => sum + f.events.length, 0);
const verdicts = Object.fromEntries(["best", "motus", "sizes", "even"].map((k) => [k, films.map((f) => judge(f, f[k], n, steps))]));
let shown = "motus", turn = 0;

for (const film of films) {
  const key = new Uint8Array(film.bytes.length);
  for (const k of film.keys) key[k] = 1;
  film.high = weights({ bytes: film.bytes, key });
  film.seconds = film.bytes.length / film.fps;
  const figure = document.createElement("figure"), caption = document.createElement("figcaption");
  film.canvas = document.createElement("canvas");
  film.count = document.createElement("span");
  caption.append(`${NAMES[film.kind]}, ${film.minutes} min`, film.count);
  figure.append(film.canvas, caption);
  board.append(figure);
}

/** The sizes of a recording's frames as bars, drawn once for each width. */
function bars(film) {
  const { canvas, high } = film, dense = Math.min(3, devicePixelRatio || 1);
  const [w, h] = [Math.round(canvas.clientWidth * dense), Math.round(canvas.clientHeight * dense)];
  if (film.bars?.width === w && film.bars.height === h) return film.bars;
  const out = (film.bars = document.createElement("canvas")), g = out.getContext("2d");
  [out.width, out.height] = [canvas.width, canvas.height] = [w, h];
  const step = Math.max(2, Math.round(3 * dense)), many = Math.max(1, Math.floor(w / step)), tall = new Float32Array(many);
  high.forEach((x, i) => {
    const k = Math.min(many - 1, Math.floor((i / high.length) * many));
    if (x > tall[k]) tall[k] = x;
  });
  g.fillStyle = SIZES;
  tall.forEach((x, k) => {
    const up = Math.max(dense, x * h);
    g.fillRect(k * step, h - up, step - Math.max(1, Math.round(dense)), up);
  });
  return out;
}

/** One recording, up to the share ``grown`` of its time. Gives how many events are caught by then. */
function strip(film, { shown: looks, hit, kept, widest, most }, grown) {
  const sizes = bars(film), g = film.canvas.getContext("2d"), { width: w, height: h } = sizes;
  const dense = w / film.canvas.clientWidth, x = (t) => (t / film.seconds) * w;
  g.clearRect(0, 0, w, h);
  let caught = 0;
  film.events.forEach(([from, to], i) => {
    const first = hit[i] ? looks.find((t) => t >= from && t <= to) : Infinity;
    const wide = Math.max(6 * dense, x(to) - x(from)), left = (x(from) + x(to) - wide) / 2;
    const got = kept && x(first) <= grown * w;
    caught += got;
    g.strokeStyle = g.fillStyle = got ? "#fff" : "rgb(255 255 255 / 0.6)";
    g.lineWidth = 1.5 * dense;
    if (got) g.fillRect(left, 0, wide, h);
    else g.strokeRect(left + g.lineWidth / 2, g.lineWidth / 2, wide - g.lineWidth, h - g.lineWidth);
  });
  g.drawImage(sizes, 0, 0);
  g.fillStyle = RED;
  for (const t of looks) if (x(t) <= grown * w) g.fillRect(x(t) - dense, 0, 2 * dense, h);
  film.count.textContent = kept ? `${caught} of ${hit.length}` : `${Math.round(widest)} s gap`;
  film.canvas.parentElement.classList.toggle("broken", !kept);
  film.count.title = kept ? "" : `${Math.round(most)} s are allowed`;
  return caught;
}

/** Shows whose looks catch what: all at once, or running through the recordings. */
function show(name, move = true) {
  const mine = ++turn, all = verdicts[name], began = performance.now();
  shown = name;
  whose.textContent = { own: "your function", best: "the best so far", motus: "MOTUS", sizes: "MOTUS from sizes only", even: "even spacing" }[name];
  for (const b of rivals.children) b.setAttribute("aria-pressed", b.value === name);
  const step = () => {
    if (mine !== turn) return;
    const now = move && !calm() ? (performance.now() - began) / 1100 : 9;
    let caught = 0;
    films.forEach((film, i) => (caught += strip(film, all[i], Math.min(1, Math.max(0, now * 1.7 - (0.7 * i) / films.length)))));
    points.textContent = caught;
    if (now < 1) requestAnimationFrame(step);
  };
  step();
}

for (const b of rivals.children) b.addEventListener("click", () => show(b.value));
let width = innerWidth;
addEventListener("resize", () => {
  if (innerWidth === width) return;
  width = innerWidth;
  show(shown, false);
});
show(shown, false);

// --- the editor -----------------------------------------------------------------------------

const PARTS = /(\/\/.*|\/\*[^]*?\*\/)|("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`)|\b(const|let|var|function|return|for|of|in|if|else|while|do|break|continue|new|class|null|true|false|undefined|Infinity|NaN|typeof)\b|\b(\d[\d_.]*(?:e[+-]?\d+)?)\b/g;
const KINDS = ["comment", "string", "word", "number"];

function paint() {
  const code = area.value, out = document.createDocumentFragment();
  let from = 0;
  for (const m of code.matchAll(PARTS)) {
    const part = document.createElement("span");
    part.className = KINDS[[1, 2, 3, 4].findIndex((k) => m[k] !== undefined)];
    part.textContent = m[0];
    out.append(code.slice(from, m.index), part);
    from = m.index + m[0].length;
  }
  out.append(`${code.slice(from)}\n`);
  colours.replaceChildren(out);
}

/** Keeps the cursor in sight. The box around the text scrolls, not the text itself. */
const pad = $(".pad", box), pen = document.createElement("canvas").getContext("2d");
function follow() {
  const before = area.value.slice(0, area.selectionEnd).split("\n"), style = getComputedStyle(area);
  const high = parseFloat(style.lineHeight), y = parseFloat(style.paddingTop) + (before.length - 1) * high;
  pen.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
  const x = parseFloat(style.paddingLeft) + pen.measureText(before.pop()).width;
  pad.scrollLeft = Math.min(Math.max(pad.scrollLeft, x + 30 - pad.clientWidth), x - 30);
  pad.scrollTop = Math.min(Math.max(pad.scrollTop, y + 2 * high - pad.clientHeight), y - high);
}

/** Types into the editor, so that it can be undone. */
function type(text) {
  if (!document.execCommand("insertText", false, text)) {
    area.setRangeText(text, area.selectionStart, area.selectionEnd, "end");
    area.dispatchEvent(new Event("input"));
  }
}
async function start(name) {
  const code = name === "own" ? memory.get() : await (await fetch(`pickers/${name}.js`)).text();
  area.value = code.trimEnd();
  pad.scrollTo(0, 0);
  for (const b of starts.children) b.setAttribute("aria-pressed", b.value === name);
  paint();
}
let coming; // the code that was asked for last, if it is still on its way
for (const b of starts.children) b.addEventListener("click", () => {
  coming = start(b.value).then(() => say("")).catch(() => say("That didn't load. Please try again.", true));
});

let leaving = false; // after Escape, the Tab key leaves the editor instead of indenting
area.addEventListener("input", () => {
  paint();
  follow();
  memory.set(area.value);
  starts.lastElementChild.hidden = false;
  for (const b of starts.children) b.setAttribute("aria-pressed", b.value === "own");
});
area.addEventListener("keydown", (e) => {
  if (e.key === "Escape") leaving = true;
  else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) (e.preventDefault(), go());
  else if (e.key === "Tab" && !e.shiftKey && !leaving) (e.preventDefault(), type("  "));
  else if (e.key === "Enter" && !e.isComposing) {
    const line = area.value.slice(0, area.selectionStart).split("\n").pop();
    e.preventDefault();
    type(`\n${/^\s*/.exec(line)[0]}${/[{([]\s*$/.test(line) ? "  " : ""}`);
  } else if (e.key !== "Tab" && e.key !== "Shift") leaving = false;
});
area.addEventListener("blur", () => (leaving = false));

// --- running it -----------------------------------------------------------------------------

/** The times that this code picks, from a worker that knows the sizes but not the events. */
function run(code) {
  const src = URL.createObjectURL(new Blob([code, HARNESS], { type: "text/javascript" })), worker = new Worker(src);
  let late;
  return new Promise((done, failed) => {
    late = setTimeout(() => failed(new Error(`Stopped after ${LIMIT} seconds. Is there a loop that never ends?`)), LIMIT * 1000);
    worker.onmessage = ({ data }) => done(data);
    worker.onerror = (e) => {
      e.preventDefault();
      const what = (e.message ?? "It stopped with an error.").replace(/^uncaught (exception: )?/i, "").replace(/^\w*Error: /, "");
      failed(new Error(e.lineno && e.lineno <= code.split("\n").length ? `Line ${e.lineno}: ${what}` : what));
    };
    worker.postMessage({ films: films.map(({ bytes, keys, fps }) => ({ bytes, keys, fps })), n, steps });
  }).finally(() => {
    clearTimeout(late);
    worker.terminate();
    URL.revokeObjectURL(src);
  });
}

const scored = (name) => total(verdicts[name]);

/** A new issue on GitHub with the code in it, or room for it where an address can't hold it. */
function letter(code, score) {
  const body = (what) => `It catches ${score} of ${events} events on the website. MOTUS catches ${scored("motus")}.\n\n\`\`\`js\n${what}\n\`\`\`\n\nWhy it works:\n`;
  const link = (what) => `${REPO}/issues/new?${new URLSearchParams({ title: `A picker that catches ${score} of ${events}`, body: body(what) })}`;
  return link(code).length < 7500 ? link(code) : link("(paste your function here)");
}

async function go() {
  await coming;
  if (button.disabled) return;
  const code = area.value;
  button.disabled = true;
  say("Running.");
  try {
    const { picks, took } = await run(code);
    films.forEach((film, i) => check(film, picks[i], n));
    verdicts.own = films.map((film, i) => judge(film, picks[i], n, steps));
    const score = scored("own"), broken = verdicts.own.filter((v) => !v.kept).length, row = rivals.firstElementChild;
    row.disabled = false;
    $("b", row).textContent = score;
    $("rect", row).setAttribute("width", `${(100 * score) / events}%`);
    show("own");
    const lines = [`${score} of ${events}, in ${took < 50 ? "less than 0.1" : (took / 1000).toFixed(1)} s.`];
    if (broken) lines.push(`${broken === 1 ? "One recording counts" : `${broken} recordings count`} for nothing: too long a gap.`);
    if (score > scored("best")) lines.push("That's better than anything we know. Please send it in!");
    else if (score === scored("best")) lines.push("As good as the best so far.");
    else if (score > scored("motus")) lines.push("That beats MOTUS.");
    else if (score > scored("sizes")) lines.push("More than MOTUS gets from the sizes only.");
    say(lines.join(" "));
    send.href = letter(code, score);
    send.hidden = false;
  } catch (e) {
    say(e.message, true);
  } finally {
    button.disabled = false;
  }
}
button.addEventListener("click", go);

await start(memory.get() ? "own" : "even");
starts.lastElementChild.hidden = !memory.get();
box.classList.add("ready");

// --- ideas ----------------------------------------------------------------------------------

const form = $("#idea"), note = $(".note", form);
if (closed) note.textContent = "This box opens when the site goes live.";
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const { text, name, website } = form.elements, [submit] = form.querySelectorAll("[type=submit]");
  const tell = (what, bad) => {
    note.textContent = what;
    note.classList.toggle("bad", bad);
  };
  if (submit.disabled) return;
  if (closed) return tell("This box opens when the site goes live.", true);
  if (text.value.trim().length < 3) return tell("Write a few words first.", true), text.focus();
  submit.disabled = true;
  try {
    const came = new URLSearchParams(location.search).get("from") ?? undefined;
    await post("idea", { text: text.value, name: name.value, came, trap: website.value, ms: Math.round(performance.now() - opened) + 1500 });
    text.value = "";
    tell("Thank you, we have it. Got another?", false);
  } catch (e) {
    tell(e.message, true);
  } finally {
    submit.disabled = false;
  }
});
