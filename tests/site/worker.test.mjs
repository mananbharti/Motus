// The waitlist's requests, against the SQLite stand-in for the database: node --test

import assert from "node:assert/strict";
import { test } from "node:test";
import { d1 } from "../../site/dev.mjs";
import worker, { address } from "../../site/worker.js";

const HOME = "https://motus.example";
const GOOD = { email: "ada@example.com", agreed: "One email when it's out.", came: "hn", trap: "", ms: 9000 };

function list(more = {}) {
  const env = { DB: d1(), ASSETS: { fetch: async () => new Response("the page", { status: 404 }) }, ...more };
  const post = async (path, body, headers = {}) => {
    const answer = await worker.fetch(
      new Request(HOME + path, { method: "POST", headers: { "content-type": "application/json", ...headers }, body: typeof body === "string" ? body : JSON.stringify(body) }),
      env,
    );
    return { status: answer.status, ...(await answer.json()) };
  };
  return { env, post, rows: () => env.DB.db?.prepare("select * from people").all() };
}

test("signing up stores the address, the sentence agreed to and where they came from", async () => {
  const { post, rows } = list();
  const { status, ok, key } = await post("/api/join", { ...GOOD, email: "  Ada@Example.COM " });
  assert.deepEqual([status, ok, rows().length], [200, true, 1]);
  const [row] = rows();
  assert.deepEqual([row.email, row.agreed, row.came, row.use, row.key], ["Ada@example.com", GOOD.agreed, "hn", null, key]);
  assert.match(row.joined, /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/);
  assert.deepEqual(Object.keys(row).sort(), ["agreed", "came", "email", "id", "joined", "key", "use"]);
});

test("signing up twice keeps one row, tells nothing, and gives both browsers the same key", async () => {
  const { post, rows } = list();
  const first = await post("/api/join", GOOD), second = await post("/api/join", { ...GOOD, email: "ADA@example.com", came: "x" });
  assert.deepEqual(first, second);
  assert.deepEqual([rows().length, rows()[0].came], [1, "hn"]);
  await post("/api/leave", { key: second.key });
  assert.equal(rows().length, 0);
});

test("the answer about use is kept, others are not", async () => {
  const { post, rows } = list();
  const { key } = await post("/api/join", GOOD);
  assert.equal((await post("/api/about", { key, use: "meetings" })).ok, true);
  assert.equal(rows()[0].use, "meetings");
  assert.equal((await post("/api/about", { key, use: "anything" })).status, 422);
  assert.equal(rows()[0].use, "meetings");
});

test("a wrong key changes nothing", async () => {
  const { post, rows } = list();
  await post("/api/join", GOOD);
  await post("/api/leave", { key: "someone else" });
  await post("/api/leave", {});
  await post("/api/about", { key: "someone else", use: "film" });
  assert.deepEqual([rows().length, rows()[0].use], [1, null]);
});

test("programs that fill in everything, or at once, are answered and forgotten", async () => {
  const { post, rows } = list();
  for (const odd of [{ trap: "http://spam.example" }, { ms: 200 }, { ms: undefined }, { ms: "soon" }]) {
    const { status, ok, key } = await post("/api/join", { ...GOOD, ...odd });
    assert.deepEqual([status, ok, key.length], [200, true, 36]);
  }
  assert.equal(rows().length, 0);
});

test("addresses", () => {
  for (const good of ["a@b.co", "first.last+tag@sub.example.org", "o'neil@example.ie", "用户@例子.公司", "x@xn--fiqs8s.xn--fiqs8s", "a_b-c@my-host.museum"])
    assert.ok(address(good), good);
  for (const bad of [null, 7, "", "a", "@b.co", "a@", "a@b", "a@b.c", "a b@c.de", "a@b..de", "a@-b.de", "a@b-.de", ".a@b.de", "a.@b.de", "a..b@c.de", "a@b.de, c@d.ef", "<a@b.de>", "a@1.2.3.4", `${"a".repeat(65)}@b.de`, `a@${"b".repeat(250)}.de`])
    assert.equal(address(bad), null, String(bad));
});

test("what isn't a sign-up from the site is refused", async () => {
  const { env, post, rows } = list();
  assert.equal((await post("/api/join", { ...GOOD, email: "ada" })).status, 422);
  assert.equal((await post("/api/join", "{")).status, 400);
  assert.equal((await post("/api/join", "null")).status, 400);
  assert.equal((await post("/api/join", { ...GOOD, came: "x".repeat(6000) })).status, 413);
  assert.equal((await post("/api/join", GOOD, { "content-type": "text/plain" })).status, 415);
  assert.equal((await post("/api/join", GOOD, { origin: "https://elsewhere.example" })).status, 403);
  assert.equal((await post("/api/join", GOOD, { origin: HOME })).status, 200);
  assert.equal((await post("/api/people", GOOD)).status, 404);
  assert.equal((await post("/api/constructor", GOOD)).status, 404);
  assert.equal((await worker.fetch(new Request(`${HOME}/api/join`), env)).status, 405);
  assert.equal(rows().length, 1);
});

test("long answers are cut, not refused", async () => {
  const { post, rows } = list();
  await post("/api/join", { ...GOOD, came: "y".repeat(90), agreed: "z".repeat(900) });
  assert.deepEqual([rows()[0].came.length, rows()[0].agreed.length], [40, 200]);
});

test("ten tries a minute from one visitor, without holding up the others", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: 30_000 });
  const { post, rows } = list();
  const from = async (ip) => (await post("/api/join", GOOD, { "cf-connecting-ip": ip })).status;
  for (let i = 0; i < 10; i++) assert.equal(await from("192.0.2.1"), 200);
  assert.deepEqual([await from("192.0.2.1"), await from("192.0.2.2")], [429, 200]);
  t.mock.timers.tick(29_999);
  assert.equal(await from("192.0.2.1"), 429);
  t.mock.timers.tick(1); // the next minute
  assert.equal(await from("192.0.2.1"), 200);
  assert.doesNotMatch(JSON.stringify(rows()), /192\.0\.2/);
});

test("a database that is down", async () => {
  const down = list({ DB: { prepare() { throw new Error("no such table: people"); } } });
  const { error } = console;
  console.error = () => {};
  const { status, why } = await down.post("/api/join", GOOD);
  console.error = error;
  assert.equal(status, 503);
  assert.doesNotMatch(why, /table/);
});

test("ideas are kept with a name only if one is given, and never with an address", async () => {
  const { env, post } = list();
  const ideas = () => env.DB.db.prepare("select * from ideas").all();
  const good = { text: "  Find the moment a test\nturned red.  ", name: "ada", came: "hn", trap: "", ms: 9000 };
  assert.deepEqual(await post("/api/idea", good), { status: 200, ok: true });
  assert.equal((await post("/api/idea", { ...good, name: " ", came: undefined })).ok, true);
  assert.deepEqual(ideas().map((x) => [x.text, x.name, x.came]), [["Find the moment a test\nturned red.", "ada", "hn"], ["Find the moment a test\nturned red.", null, null]]);
  assert.deepEqual(Object.keys(ideas()[0]).sort(), ["came", "id", "name", "sent", "text"]);
  assert.equal((await post("/api/idea", { ...good, text: "é".repeat(2000) })).status, 200);
  for (const [bad, status] of [[{ text: "" }, 422], [{ text: " a " }, 422], [{ text: 7 }, 422], [{ text: "x".repeat(2001) }, 413]])
    assert.equal((await post("/api/idea", { ...good, ...bad })).status, status);
  for (const program of [{ trap: "x" }, { ms: 10 }]) assert.equal((await post("/api/idea", { ...good, ...program })).status, 200);
  assert.equal(ideas().length, 3);
});

test("a day has room for so many ideas, and the next day for more", async () => {
  const { env, post } = list();
  const good = { text: "Read the small print.", trap: "", ms: 9000 };
  const fill = env.DB.db.prepare("insert into ideas (text) values ('x')");
  for (let i = 0; i < 499; i++) fill.run();
  assert.equal((await post("/api/idea", good)).status, 200);
  assert.equal((await post("/api/idea", good)).status, 429);
  env.DB.db.exec("update ideas set sent = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-1 day')");
  assert.equal((await post("/api/idea", good)).status, 200);
});

test("everything that isn't a request to the list is left to the files", async () => {
  const { env } = list();
  const answer = await worker.fetch(new Request(`${HOME}/nothing`), env);
  assert.deepEqual([answer.status, await answer.text()], [404, "the page"]);
});
