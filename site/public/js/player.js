// Pictures out of a video at given times, and the drawing of what its file spends on each frame.

import { evened, SIDE } from "./pick.js";

const SAFARI = /^((?!chrome|chromium|android).)*safari/i.test(navigator.userAgent);
const wait = (ms) => new Promise((done) => setTimeout(done, ms));
export const clock = (s) => {
  const whole = Math.floor(s + 1e-6), [h, m] = [Math.floor(whole / 3600), Math.floor((whole % 3600) / 60)];
  return `${h ? `${h}:${String(m).padStart(2, "0")}` : m}:${String(whole % 60).padStart(2, "0")}`;
};

/** Resolves once the video shows the frame of this time. Safari says "seeked" before it does. */
const shown = (video, time) =>
  new Promise((done) => {
    const late = setTimeout(done, 250);
    const ask = () => video.requestVideoFrameCallback((_, { mediaTime }) => (Math.abs(mediaTime - time) < 0.1 ? (clearTimeout(late), done()) : ask()));
    ask();
  });

/** A video that can be asked for the picture at any time. ``src``: an address or a blob's. */
export class Reader {
  constructor(src) {
    this.video = Object.assign(document.createElement("video"), { className: "reader", muted: true, playsInline: true, preload: "auto", tabIndex: -1, src });
    this.video.setAttribute("aria-hidden", "true");
    document.body.append(this.video); // Safari's engine has no picture of a video that is not in the page
    this.ready = new Promise((done, failed) => {
      const { video } = this;
      video.addEventListener("loadeddata", () => (video.videoWidth ? done() : failed(new Error("no picture"))), { once: true });
      video.addEventListener("error", () => failed(new Error(video.error?.message ?? "cannot play")), { once: true });
      // an iPhone may load nothing until the video plays
      setTimeout(() => video.readyState < 2 && video.isConnected && video.play().then(() => video.pause(), () => {}), 1500);
      setTimeout(() => failed(new Error("cannot open")), 30000);
    });
    this.ready.catch(() => {});
    this.turn = Promise.resolve();
  }
  get width() { return this.video.videoWidth; }
  get height() { return this.video.videoHeight; }

  /** Goes to a time and hands the video to ``then`` while its picture is there; one at a time. */
  at(time, then) {
    const job = this.turn.then(async () => {
      await this.ready;
      const { video } = this;
      if (!Number.isFinite(video.duration)) await this.measure();
      await new Promise((done, failed) => {
        const stop = setTimeout(() => failed(new Error("The browser took too long to find that moment.")), 20000);
        video.addEventListener("seeked", () => (clearTimeout(stop), done()), { once: true });
        const picture = SAFARI && video.requestVideoFrameCallback && shown(video, time);
        video.currentTime = time;
        this.picture = picture;
      });
      if (this.picture) await this.picture;
      return then(video);
    });
    this.turn = job.catch(() => {});
    return job;
  }
  /** Files written live do not say how long they are until one has been to the end. */
  async measure() {
    this.video.currentTime = 1e9;
    for (let i = 0; i < 100 && !Number.isFinite(this.video.duration); i++) await wait(50);
  }
  close() {
    this.video.removeAttribute("src");
    this.video.load();
    this.video.remove();
  }
}

/** The video's picture on a canvas of its own, ``side`` pixels along its longer side. */
export function still(video, side) {
  const scale = Math.min(1, side / Math.max(video.videoWidth, video.videoHeight));
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = [Math.max(1, Math.round(video.videoWidth * scale)), Math.max(1, Math.round(video.videoHeight * scale))];
  const g = canvas.getContext("2d", { willReadFrequently: side <= 200 });
  g.imageSmoothingQuality = "high";
  g.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas;
}

/** The picker's thumbnail: 3 bytes a pixel. */
export function thumbnail(picture) {
  const scale = Math.min(1, SIDE / Math.max(picture.width, picture.height));
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = [Math.max(1, Math.round(picture.width * scale)), Math.max(1, Math.round(picture.height * scale))];
  const g = canvas.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingQuality = "high";
  g.drawImage(picture, 0, 0, canvas.width, canvas.height);
  const { data } = g.getImageData(0, 0, canvas.width, canvas.height), rgb = new Uint8Array((data.length / 4) * 3);
  for (let i = 0, k = 0; i < data.length; i += 4) for (let c = 0; c < 3; c++) rgb[k++] = data[i + c];
  return { rgb, w: canvas.width, h: canvas.height };
}

/** What the file spends on every frame, from 0 (as usual) to 1 (the most); ``power`` under 1
 *  lifts the small ones. Keyframes repeat the whole picture whether it changed or not, so they
 *  are left out. */
export function weights({ bytes, key }, power = 0.6) {
  const s = evened(bytes, key), sorted = Float64Array.from(s).sort();
  const [usual, most] = [sorted[sorted.length >> 1], sorted[sorted.length - 1]];
  return Array.from(s, (x) => (most > usual ? Math.max(0, (x - usual) / (most - usual)) ** power : 0));
}

/** Draws them as bars from left to right in time; those near the times ``hot`` in red. */
export function skyline(canvas, video, high, { grown = 1, hot = [], ink = "#0a0a0b", red = "#ff3b1f" } = {}) {
  const box = canvas.getBoundingClientRect(), dense = Math.min(3, window.devicePixelRatio || 1);
  const [w, h] = [Math.round(box.width * dense), Math.round(box.height * dense)];
  if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
  const g = canvas.getContext("2d"), step = Math.max(2, Math.round(3 * dense)), bar = Math.max(1, Math.round(2 * dense));
  const many = Math.max(1, Math.floor(w / step)), tall = new Float32Array(many), { t } = video;
  const [start, length] = [t[0], video.seconds];
  for (let i = 0; i < t.length; i++) {
    const k = Math.min(many - 1, Math.floor(((t[i] - start) / length) * many));
    if (high[i] > tall[k]) tall[k] = high[i];
  }
  const red_ = new Set(hot.map((x) => Math.min(many - 1, Math.floor(((x - start) / length) * many))));
  g.clearRect(0, 0, w, h);
  for (let k = 0; k < many; k++) {
    const up = Math.max(bar, tall[k] * h * Math.min(1, Math.max(0, grown * 1.6 - (0.6 * k) / many)));
    g.fillStyle = red_.has(k) ? red : ink;
    g.beginPath();
    g.roundRect(k * step, h - up, bar, up + 4, [bar / 2, bar / 2, 0, 0]);
    g.fill();
  }
}
