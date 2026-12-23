// The rules of the challenge for developers: what a picker is given, and what counts. The page
// runs a picker in a worker of its own; site/judge.mjs runs one from a file, by the same rules.

/** Follows a picker's code, in a worker: hands it every recording and sends back its times. The
 *  code comes first, so that the line numbers of its errors are its own. */
export const HARNESS = `
;onmessage = ({ data: { films, n, steps } }) => {
  if (typeof pick !== "function") throw new Error("Your function has to be called pick.");
  const began = performance.now();
  const picks = films.map(({ bytes, keys, fps }) => {
    const key = new Set(keys), frames = bytes.map((b, i) => ({ t: i / fps, bytes: b, key: key.has(i) }));
    const got = pick(frames, n, (steps * bytes.length) / fps / n);
    return got && typeof got !== "string" && got[Symbol.iterator] ? [...got] : null;
  });
  postMessage({ picks, took: performance.now() - began });
};`;

const name = ({ kind, minutes }) => `the ${kind} recording of ${minutes} minutes`;

/** Whether these times are an answer at all. Throws what is wrong with them. */
export function check(film, times, n) {
  if (!times) throw new Error(`pick has to return an array of times. For ${name(film)} it didn't.`);
  if (times.length > n) throw new Error(`pick returned ${times.length} times for ${name(film)}. ${n} are allowed.`);
  const odd = times.find((t) => typeof t !== "number" || !Number.isFinite(t));
  if (odd !== undefined) throw new Error(`pick returned ${typeof odd === "string" ? JSON.stringify(odd) : String(odd)} for ${name(film)}. Times are numbers, in seconds.`);
}

/** What eight looks at a recording show. A look shows the frame that is on the screen at that
 *  time; an event is caught by any frame of it. With too long a stretch between two looks, before
 *  the first or after the last, none of it counts. */
export function judge(film, times, n, steps) {
  const { fps, bytes, events } = film, seconds = bytes.length / fps;
  const shown = [...times] // times may be rounded to a thousandth of a second
    .sort((a, b) => a - b).map((t) => Math.min(bytes.length - 1, Math.max(0, Math.floor(t * fps + 0.02))) / fps);
  const edges = [0, ...shown, seconds], most = (steps * seconds) / n;
  const widest = Math.max(...edges.slice(1).map((t, i) => t - edges[i]));
  const kept = widest <= most + 1 / fps + 1e-6;
  const hit = events.map(([from, to]) => shown.some((t) => t >= from && t <= to));
  return { shown, widest, most, kept, hit, caught: kept ? hit.filter(Boolean).length : 0 };
}

export const total = (verdicts) => verdicts.reduce((sum, v) => sum + v.caught, 0);
