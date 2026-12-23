// Judges a picker for the challenge on the website, by the page's own rules:
//
//   node site/judge.mjs my-picker.js            # what it catches, recording by recording
//   node site/judge.mjs my-picker.js --picks    # its times, as JSON
//
// The file holds one function, pick(frames, n, gap), like those in site/public/pickers. It runs
// with the rights of this process: read a stranger's code before you judge it.

import { readFileSync } from "node:fs";
import vm from "node:vm";
import { HARNESS, check, judge, total } from "./public/js/challenge.js";

const [file, option] = process.argv.slice(2);
const { n, steps, films } = JSON.parse(readFileSync(new URL("public/film/challenge.json", import.meta.url), "utf8"));
const said = [], room = { postMessage: (x) => said.push(x), performance, console };
vm.runInNewContext(readFileSync(file, "utf8") + HARNESS, room, { filename: file });
room.onmessage({ data: { films, n, steps } });
const [{ picks, took }] = said;
films.forEach((film, i) => check(film, picks[i], n));
if (option === "--picks") console.log(JSON.stringify(picks.map((p) => [...p])));
else {
  const verdicts = films.map((film, i) => judge(film, picks[i], n, steps));
  verdicts.forEach(({ caught, kept, widest, most, hit }, i) => {
    const { kind, minutes } = films[i], why = kept ? "" : `  a stretch of ${widest.toFixed(0)} s, ${most.toFixed(0)} s allowed`;
    console.log(`${kind.padEnd(10)} ${String(minutes).padStart(2)} min  ${caught} of ${hit.length}${why}`);
  });
  const events = films.reduce((sum, f) => sum + f.events.length, 0);
  console.log(`${total(verdicts)} of ${events} events, in ${(took / 1000).toFixed(1)} s`);
}
