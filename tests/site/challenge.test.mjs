// The rules of the challenge on the page: node --test

import assert from "node:assert/strict";
import { test } from "node:test";
import vm from "node:vm";
import { HARNESS, check, judge, total } from "../../site/public/js/challenge.js";

// 80 seconds at 10 frames a second; with 8 looks, no stretch may be longer than 25 seconds
const film = { kind: "editor", minutes: 2, fps: 10, bytes: new Array(800).fill(50), keys: [0, 400], events: [[12, 13], [41.5, 42.5], [79, 79.9]] };
const even = [5, 15, 25, 35, 45, 55, 65, 75];

test("an event is caught by any frame of it, and only by those", () => {
  const caught = (times) => judge(film, times, 8, 2.5).hit;
  assert.deepEqual(caught(even), [false, false, false]);
  assert.deepEqual(caught([12, 42.5, 79.9]), [true, true, true]);
  assert.deepEqual(caught([11.9, 42.6, 78.9]), [false, false, false]);
  assert.deepEqual(caught([13.09, 41.49, 78.99]), [true, false, false]); // the frame on screen then
});

test("a time beyond the ends shows the first or the last frame", () => {
  assert.deepEqual(judge(film, [-5, 1e9], 8, 2.5).shown, [0, 79.9]);
});

test("too long a stretch between looks makes a recording count for nothing", () => {
  const verdict = (times) => judge(film, times, 8, 2.5);
  assert.equal(verdict([12, 37, 42, 60]).kept, true);
  assert.equal(verdict([12, 37, 42, 60]).caught, 2);
  assert.deepEqual([verdict([12, 42, 60]).kept, verdict([12, 42, 60]).caught], [false, 0]); // 30 s in the middle
  assert.equal(verdict([26, 42, 60]).kept, false); // before the first
  assert.equal(verdict([12, 37, 42, 54]).kept, false); // after the last
  assert.equal(verdict([]).kept, false);
  assert.equal(total([verdict([12, 37, 42, 60]), verdict([]), verdict([12, 37, 42, 60])]), 4);
});

test("what isn't an answer is explained", () => {
  assert.throws(() => check(film, null, 8), /return an array of times. For the editor recording of 2 minutes it didn't/);
  assert.throws(() => check(film, [...even, 1], 8), /returned 9 times .* 8 are allowed/);
  assert.throws(() => check(film, [1, NaN], 8), /returned NaN .* numbers, in seconds/);
  assert.throws(() => check(film, ["3"], 8), /returned "3" /);
  check(film, even, 8);
  check(film, [], 8);
});

function run(code) {
  const said = [], room = { postMessage: (x) => said.push(x), performance };
  vm.runInNewContext(code + HARNESS, room);
  room.onmessage({ data: { films: [film], n: 8, steps: 2.5 } });
  return said[0].picks[0];
}

test("a picker gets every frame, how many to pick and the longest stretch", () => {
  assert.deepEqual([...run("function pick(frames, n, gap) { return [frames.length, n, gap, frames[400].t, frames[400].bytes, frames.filter((f) => f.key).length]; }")], [800, 8, 25, 40, 50, 2]);
  assert.deepEqual([...run("const pick = () => new Set([1, 2]);")], [1, 2]);
  assert.equal(run("function pick() { return 'now'; }"), null);
  assert.throws(() => run("const choose = 1;"), /has to be called pick/);
});
