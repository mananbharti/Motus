// The page: moves the stage's picture along as it is scrolled, and starts the rest when needed.

import "./join.js";
import { keep } from "./keep.js";
import { Reel, STAR, ease } from "./reel.js";

const root = document.documentElement;
const $ = (id) => document.getElementById(id);
const clamp = (x) => Math.min(1, Math.max(0, x));
const LAST = 5.7; // the acts are numbered 0 to 5, and the last one is held a little longer
const NAME = "MOTUS";
const RESTING = { block: 0, lower: 0, even: 0, sky: 0, look: 0, keep: 0, pick: 0, lit: 0 };

const load = (src) =>
  new Promise((done, failed) => {
    const image = new Image();
    image.onload = () => done(image);
    image.onerror = () => failed(new Error(`cannot load ${src}`));
    image.src = src;
  });

// --- the bar --------------------------------------------------------------------------------

const [tones, parts] = ["[data-tone]", ".act, .part, .close"].map((s) => [...document.querySelectorAll(s)]);
let lit = 0;
function bar() {
  const live = root.classList.contains("live");
  const under = (live ? tones : parts).find((e) => {
    const r = e.getBoundingClientRect();
    return r.top <= 36 && r.bottom > 36;
  });
  const film = under?.id === "reel";
  const leaving = film && under.getBoundingClientRect().bottom < innerHeight - 8; // the stage moves off
  const light = film ? lit > 0.5 : under?.dataset.tone === "light" || under?.classList.contains("end");
  root.classList.toggle("over-light", light);
  root.classList.toggle("over-page", live && (leaving || (!film && under?.id !== "join")));
  root.classList.toggle("at-close", under?.id === "join");
  if (under && !film) root.classList.add("scrolled"); // on the stage, following the scroll says so
}
addEventListener("scroll", bar, { passive: true });
addEventListener("resize", bar);
bar();

// --- the stage ------------------------------------------------------------------------------

async function start() {
  const film = await (await fetch("film/data.json")).json();
  const [frames, slit, begin, motus, even] = await Promise.all([
    load("film/frames.webp"),
    load("film/slit.webp"),
    load("film/start.webp"),
    Promise.all(film.motus.map((_, i) => load(`film/motus-${i}.webp`))),
    Promise.all(film.even.map((_, i) => load(`film/even-${i}.webp`))),
    document.fonts.load('900 200px "Red Hat Display"'),
  ]);
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  const [stage, reel, close] = [$("stage"), $("reel"), $("join")];
  stage.prepend(canvas);
  // phones take the graphics away from pages in the background, and mostly give them back
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    setTimeout(() => { // or they don't
      running = false;
      watch.disconnect();
      plain();
    }, 4000);
  });
  canvas.addEventListener("webglcontextrestored", () => location.reload());
  const show = new Reel(canvas, film, { frames, slit, start: begin, motus, even });
  const acts = [...document.querySelectorAll(".act")];

  // the word: the name, or what a link brings along (?say=hi+sam)
  const own = (text) => {
    const said = (text ?? "").trim().slice(0, 22).toUpperCase(), fine = /[\p{L}\p{N}]/u.test(said);
    root.classList.toggle("own", fine && said !== NAME); // then the bar says whose page it is
    return fine ? said : NAME;
  };
  let word = own(new URLSearchParams(location.search).get("say"));

  // where things go on the page
  let here = stage, box = "";
  const rects = (id, what) => [...$(id).querySelectorAll(what)].map((e) => e.getBoundingClientRect());
  function fit(anew = false) {
    const r = canvas.getBoundingClientRect(), now = `${r.width}x${r.height}@${show.sharp}`;
    if (now === box && !anew) return;
    const same = now === box;
    box = now;
    root.classList.add("measuring"); // captions on their way in or out are not where they belong
    const middle = $(here === stage ? "word" : "closeword").getBoundingClientRect();
    const ok = show.measure({
      word: middle,
      block: here === stage ? $("blockplace").getBoundingClientRect() : middle,
      low: here === stage ? $("blocklow").getBoundingClientRect() : middle,
      even: rects("even", "img"),
      pick: rects("sheet", "img"),
      look: rects("looks", "i"),
    });
    root.classList.remove("measuring");
    if (ok && !same) show.resized();
  }
  fit();
  show.write(word, true);
  addEventListener("resize", () => fit());

  // labels on the block
  const [from, to] = film.error.map((t) => Math.round(t * film.fps));
  const near = [...film.bytes.keys()].slice(from - 3, from + 9);
  const peak = near.reduce((a, b) => (film.bytes[b] > film.bytes[a] ? b : a));
  const pins = [
    { frame: (from + to) >> 1, say: "Error on screen for 1 second", on: [0.95, 2.42], hot: true },
    { frame: peak, say: "The error: 30,665 bytes in two frames", on: [2.95, 3.42], hot: true },
    { frame: quiet(show), say: "Nothing moves: 58 bytes each", on: [2.95, 3.42], wide: true },
  ].map((p) => {
    const el = document.createElement("div");
    el.className = p.hot ? "pin hot" : "pin";
    el.innerHTML = "<i></i><b></b>";
    el.lastChild.textContent = p.say;
    stage.append(el);
    return { ...p, el };
  });
  function label(s) {
    for (const { el, frame, on, wide } of pins) {
      const shown = s > on[0] && s < on[1] && !(wide && show.box.width < 760);
      el.classList.toggle("on", shown);
      if (!shown) continue;
      const [x, y] = show.tip(frame), half = el.lastChild.offsetWidth / 2 + 12;
      el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
      el.style.setProperty("--rise", `${Math.max(22, show.box.height * 0.045).toFixed(0)}px`);
      el.style.setProperty("--nudge", `${(Math.max(half - x, 0) - Math.max(x + half - show.box.width, 0)).toFixed(0)}px`);
    }
  }
  const chosen = new Set(film.motus);
  film.looked.forEach((f, i) => chosen.has(f) && $("looks").children[i].classList.add("kept"));

  // following the scroll
  const target = () => {
    const r = reel.getBoundingClientRect();
    return clamp(-r.top / (r.height - stage.offsetHeight)) * LAST;
  };
  let s = target();
  function follow() {
    const span = (a, over) => clamp((s - a) / over);
    const low = ease(span(1.25, 0.4)) - 0.62 * ease(span(2.45, 0.5)) + 0.75 * ease(span(3.35, 0.4));
    Object.assign(show.set, {
      block: span(0.1, 0.8),
      lower: low,
      even: span(1.3, 0.5) * (1 - span(2.42, 0.3)),
      sky: span(2.5, 0.5),
      look: span(3.4, 0.45),
      keep: span(3.95, 0.12),
      pick: span(4.3, 0.65),
      lit: span(4.42, 0.4),
    });
    lit = show.set.lit;
    stage.style.setProperty("--lit", ease(lit).toFixed(3));
    acts.forEach((a, i) => {
      const on = i === 0 ? s < 0.26 : s > i - 0.4 && (s < i + 0.42 || i === 5);
      if (a.classList.contains("on") === on) return;
      a.classList.toggle("on", on);
      a.inert = !on;
    });
    root.classList.toggle("scrolled", s > 0.3);
    root.classList.toggle("keeping", s > 3.95 && s < 4.32);
  }
  acts.forEach((a) => (a.inert = !a.classList.contains("on")));

  // the film by itself, until the visitor takes over: [seconds to get there, act, seconds to read it]
  const FILM = [[2.2, 1, 3.2], [2.4, 2, 3.6], [2.2, 3, 4.2], [2.2, 4, 3.4], [2.6, 5.4, 0]];
  let playing = false;
  function play() {
    const r = reel.getBoundingClientRect(), top = scrollY + r.top, act = (r.height - stage.offsetHeight) / LAST;
    const begun = performance.now() / 1000, from = target();
    playing = true;
    const next = (ms) => {
      if (!playing) return;
      let t = ms / 1000 - begun, a = from;
      for (const [go, to, stay] of FILM) {
        a += (to - a) * ease(t / go);
        if ((t -= go) < 0 || (t -= stay) < 0) break;
      }
      scrollTo({ top: top + a * act, behavior: "instant" });
      if (t < 0) requestAnimationFrame(next);
      else playing = false;
    };
    requestAnimationFrame(next);
  }
  $("play").addEventListener("click", play);
  for (const e of ["wheel", "touchstart", "pointerdown", "keydown"])
    addEventListener(e, () => (playing = false), { passive: true, capture: true });

  // as many pixels as the machine can keep up with
  let took = 0, count = -40;
  function pace(dt) {
    if (count++ < 0) return;
    took += dt;
    if (count < 45) return;
    if (took / count > 1 / 40 && show.sharp > 1 && !show.held) {
      show.sharp = Math.max(1, show.sharp - 0.5);
      fit();
    }
    [took, count] = [0, 0];
  }

  // the picture is on the stage, and at the end of the page once more
  const visible = new Map();
  let running = false, before = 0;
  function tick(ms) {
    if (!running) return;
    const t = ms / 1000, dt = Math.min(0.2, Math.max(0.001, t - before));
    before = t;
    if (here === stage) {
      s += (target() - s) * (1 - Math.exp(-dt * 9));
      follow();
      bar();
    }
    show.draw(t, dt);
    if (here === stage) label(s);
    pace(dt);
    requestAnimationFrame(tick);
  }
  const watch = new IntersectionObserver((entries) => {
    for (const e of entries) visible.set(e.target, e.isIntersecting);
    const next = visible.get(close) ? close : stage;
    if (next !== here) {
      here = next;
      here.prepend(canvas);
      fit(true);
      if (here === close) {
        Object.assign(show.set, RESTING);
        show.write(word, true);
      } else show.resized();
    }
    const on = [...visible.values()].some(Boolean);
    if (on && !running) {
      running = true;
      before = performance.now() / 1000;
      count = -10;
      requestAnimationFrame(tick);
    } else if (!on) running = false;
  });
  watch.observe(stage);
  watch.observe(close);

  // the word under the pointer
  const over = (e) => {
    const r = canvas.getBoundingClientRect();
    return [e.clientX - r.left + show.box.left, e.clientY - r.top + show.box.top, performance.now() / 1000];
  };
  const still = () => here === close || s < 0.4;
  addEventListener("pointermove", (e) => {
    if (!running) return;
    if (e.pointerType === "mouse") show.lean = [(e.clientX / innerWidth) * 2 - 1, (e.clientY / innerHeight) * 2 - 1];
    if (still()) show.stroke(...over(e));
  }, { passive: true });
  addEventListener("pointerdown", (e) => {
    if (running && still() && here.contains(e.target) && !e.target.closest("form, button, input, a")) show.ring(...over(e));
  });

  // all frames make a star while the pointer is on a link to give one
  const starred = (e) => e.target.closest?.(".star");
  addEventListener("pointerover", (e) => running && still() && starred(e) && show.text !== STAR && show.write(STAR));
  addEventListener("pointerout", (e) => starred(e) && !starred({ target: e.relatedTarget ?? document }) && show.text === STAR && show.write(word));

  // words of one's own
  const speller = $("speller");
  speller.firstElementChild.addEventListener("click", () => {
    speller.innerHTML = '<label class="unseen" for="own">A word or two</label><input id="own" maxlength="22" autocomplete="off" spellcheck="false" placeholder="Type a word or two">';
    const input = speller.querySelector("input");
    const link = () => `${location.origin}/${word === NAME ? "" : `?${new URLSearchParams({ say: word.toLowerCase() })}`}`;
    const offer = (name, act) => {
      const b = Object.assign(document.createElement("button"), { type: "button", className: "link", textContent: name });
      b.addEventListener("click", () => act(b));
      speller.append(b);
    };
    const copy = async (b) => {
      try {
        await navigator.clipboard.writeText(link());
        const before = b.textContent;
        b.textContent = "Copied";
        setTimeout(() => (b.textContent = before), 1600);
      } catch { // not allowed: at least show it
        [input.maxLength, input.value] = [200, link()];
        input.select();
      }
    };
    const phone = matchMedia("(pointer: coarse)").matches;
    if (phone && navigator.share) offer("Share it", () => picture(show, word, link()));
    else {
      if (!phone) offer("Save as a picture", () => picture(show, word));
      offer("Copy a link to it", copy);
    }
    let wait;
    input.addEventListener("input", () => {
      clearTimeout(wait);
      wait = setTimeout(() => show.write((word = own(input.value))), 160);
    });
    input.focus();
  });
  addEventListener("waitlist", (e) => {
    word = e.detail === "joined" ? "YOU'RE IN" : NAME;
    fit(true); // the form has made way for something taller, or come back
    show.write(word);
    if (here === stage && s > 0.4) return;
    const r = $(here === stage ? "word" : "closeword").getBoundingClientRect();
    show.ring(r.left + r.width / 2, r.top + r.height / 2, performance.now() / 1000 + 0.5);
  });
  window.motus = show; // for a look around in the console
}

/** The middle of the longest stretch in the first half in which nothing moves. */
function quiet(show) {
  let [best, length, run] = [0, 0, 0];
  show.high.slice(0, show.n >> 1).forEach((h, i) => {
    run = h < 0.12 ? run + 1 : 0;
    if (run > length) [best, length] = [i, run];
  });
  return best - (length >> 1);
}

/** The same story, as an ordinary page. */
function plain() {
  root.classList.remove("live");
  document.querySelector(":is(.stage, .close) > canvas")?.remove();
  for (const act of document.querySelectorAll(".act")) act.inert = false;
  bar();
}

/** The word as it stands, as a picture to keep, or to share with a link. */
function picture(show, word, link) {
  const { canvas, box, places } = show, r = places.word, k = canvas.width / box.width;
  const out = document.createElement("canvas");
  [out.width, out.height] = [1600, 900];
  const g = out.getContext("2d");
  g.fillStyle = "#0a0a0b";
  g.fillRect(0, 0, 1600, 900);
  show.draw(performance.now() / 1000, 0.001); // the picture is only there until the browser has shown it
  const [pad, wide] = [r.width * 0.03, r.width * 1.06], high = (wide * 640) / 1600;
  g.drawImage(canvas, (r.left - box.left - pad) * k, (r.top - box.top + r.height / 2 - high / 2) * k, wide * k, high * k, 0, 70, 1600, 640);
  g.fillStyle = "#fff";
  g.font = '850 44px "Red Hat Display"';
  g.fillText("This is 3,600 frames of video.", 90, 800);
  g.textAlign = "right";
  g.font = '500 30px "Red Hat Text"';
  g.fillText(location.host, 1510, 800);
  out.toBlob((blob) => keep(blob, `motus-${word.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-")}.png`, link));
}

// the demo with the page, so that a file can be dropped at any time; the game and the challenge,
// which load recordings, once they are near
const get = (file) => import(file).catch((e) => console.error(e));
if (document.readyState === "complete") get("./yours.js");
else addEventListener("load", () => get("./yours.js"));
for (const [id, file] of [["game", "./game.js"], ["developers", "./build.js"]])
  new IntersectionObserver((entries, me) => {
    if (!entries.some((e) => e.isIntersecting)) return;
    me.disconnect();
    get(file);
  }, { rootMargin: "120%" }).observe($(id));

if (root.classList.contains("live"))
  start().catch((e) => {
    console.error(e);
    plain();
  });
