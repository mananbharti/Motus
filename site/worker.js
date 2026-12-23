// The waitlist's requests, and the box for ideas. Everything else on the site is a file, served
// without this code, so that a busy day uses up neither the free plan's requests nor its database
// reads.
//
//   POST /api/join  {email, agreed, came?, trap, ms}      -> {ok, key}
//   POST /api/about {key, use}                            -> {ok}
//   POST /api/leave {key}                                 -> {ok}
//   POST /api/idea  {text, name?, came?, trap, ms}        -> {ok}
//
// Whether an address was already on the list is never told: the answer is the same either way, and
// signing up again gives back the same key, so every browser that did can delete the address.
// No IP address, browser or place is stored.

const LONGEST = 254; // characters in an email address
const IDEA = 2000; // characters in an idea
const IDEAS = 500; // a day, so that nobody can fill the free plan's database with them
const USES = ["screens", "meetings", "lessons", "cameras", "film", "other"];
const SOON = 1200; // ms: nobody reads and fills in the form faster than this
const HEADERS = {
  "content-type": "application/json",
  "cache-control": "no-store",
  "x-content-type-options": "nosniff",
};

const say = (status, body) => new Response(JSON.stringify(body), { status, headers: HEADERS });
const no = (status, why) => say(status, { ok: false, why });

/** The address as it will be stored, or null if mail could not reach it. */
export function address(raw) {
  if (typeof raw !== "string") return null;
  const s = raw.trim();
  const at = s.lastIndexOf("@");
  const [name, host] = [s.slice(0, at), s.slice(at + 1).toLowerCase()];
  const label = "[\\p{L}\\p{N}](?:[\\p{L}\\p{N}-]*[\\p{L}\\p{N}])?";
  const fine =
    at > 0 &&
    s.length <= LONGEST &&
    name.length <= 64 &&
    /^[^\s@"(),:;<>[\]\\]+$/u.test(name) &&
    !/^\.|\.\.|\.$/.test(name) &&
    new RegExp(`^(?:${label}\\.)+${label}$`, "u").test(host) &&
    /[\p{L}]{2,}$|\.xn--[a-z0-9-]+$/u.test(host);
  return fine ? `${name}@${host}` : null;
}

const short = (x, most) => (typeof x === "string" && x.trim() ? x.trim().slice(0, most) : null);

async function join(db, asked) {
  const fresh = crypto.randomUUID();
  const email = address(asked.email);
  if (email === null) return no(422, "That doesn't look like an email address.");
  // Filled in by a program: answered like anyone, and forgotten.
  if (asked.trap || !(asked.ms >= SOON)) return say(200, { ok: true, key: fresh });
  const row = await db
    .prepare(
      "insert into people (email, key, agreed, came) values (?, ?, ?, ?) " +
        "on conflict (email) do update set key = key returning key",
    )
    .bind(email, fresh, short(asked.agreed, 200) ?? "", short(asked.came, 40))
    .first();
  return say(200, { ok: true, key: row.key });
}

async function about(db, asked) {
  if (!USES.includes(asked.use)) return no(422, "Pick one of the answers.");
  await db.prepare("update people set use = ? where key = ?").bind(asked.use, String(asked.key)).run();
  return say(200, { ok: true });
}

async function leave(db, asked) {
  await db.prepare("delete from people where key = ?").bind(String(asked.key)).run();
  return say(200, { ok: true });
}

async function idea(db, asked) {
  const text = short(asked.text, IDEA + 1);
  if (!text || text.length < 3) return no(422, "Write a few words first.");
  if (text.length > IDEA) return no(413, "That's too long. 2,000 characters fit.");
  if (asked.trap || !(asked.ms >= SOON)) return say(200, { ok: true });
  const { today } = await db.prepare("select count(*) as today from ideas where sent >= date('now')").first();
  if (today >= IDEAS) return no(429, "That's all the ideas we can take today. Please open an issue on GitHub instead.");
  await db
    .prepare("insert into ideas (text, name, came) values (?, ?, ?)")
    .bind(text, short(asked.name, 60), short(asked.came, 40))
    .run();
  return say(200, { ok: true });
}

const DOES = { "/api/join": join, "/api/about": about, "/api/leave": leave, "/api/idea": idea };

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(request); // the 404 page
    const act = Object.hasOwn(DOES, url.pathname) ? DOES[url.pathname] : null;
    if (!act) return no(404, "There is nothing here.");
    if (request.method !== "POST") return no(405, "Send this as a POST request.");
    // Other sites cannot send this content type without asking first, and are not let.
    if (!/^application\/json\b/.test(request.headers.get("content-type") ?? ""))
      return no(415, "Send JSON.");
    const from = request.headers.get("origin");
    if (from && from !== url.origin) return no(403, "Sign up on the site itself.");
    const who = request.headers.get("cf-connecting-ip") ?? "here"; // used here, stored nowhere
    if (env.LIMIT && !(await env.LIMIT.limit({ key: who })).success)
      return no(429, "That's a lot of tries. Wait a minute, then try again.");
    let asked;
    try {
      const text = await request.text();
      if (text.length > 6000) return no(413, "That's too long.");
      asked = JSON.parse(text);
    } catch {
      return no(400, "Send JSON.");
    }
    if (asked === null || typeof asked !== "object") return no(400, "Send a JSON object.");
    try {
      return await act(env.DB, asked);
    } catch (e) {
      console.error(e);
      return no(503, "The list can't be reached right now. Please try again in a minute.");
    }
  },
};
