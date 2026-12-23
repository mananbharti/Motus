// Signing up, in both places where the page offers it.

const KEEP = "motus-waitlist"; // where this browser remembers its key to the list, and the answer
const opened = performance.now();
const forms = [...document.querySelectorAll("form.join")];
const closed = document.querySelector('meta[name="waitlist"]')?.content; // why nobody can join now, if so
const say = (what) => window.dispatchEvent(new CustomEvent("waitlist", { detail: what }));

const memory = {
  get() { try { return (localStorage.getItem(KEEP) ?? "").split(" "); } catch { return []; } },
  set(...what) { try { what.length ? localStorage.setItem(KEEP, what.join(" ")) : localStorage.removeItem(KEEP); } catch { /* private window */ } },
};

async function post(what, body) {
  let answer;
  try {
    answer = await fetch(`/api/${what}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    throw new Error("You seem to be offline. Please try again.");
  }
  const said = await answer.json().catch(() => ({}));
  if (!answer.ok || !said.ok) throw new Error(said.why ?? "That didn't work. Please try again in a minute.");
  return said;
}

function thank(use) {
  for (const b of document.querySelectorAll(".uses button")) b.setAttribute("aria-pressed", b.value === use);
  for (const p of document.querySelectorAll(".joined .ask")) p.textContent = "Good to know, thank you.";
}

/** Shows everywhere that this browser's owner is on the list. */
function welcome(key, focus) {
  for (const form of forms) {
    const card = document.getElementById("joined").content.cloneNode(true).firstElementChild;
    const note = card.querySelector(".note");
    for (const use of card.querySelectorAll(".uses button"))
      use.addEventListener("click", async () => {
        try {
          await post("about", { key, use: use.value });
          memory.set(key, use.value);
          thank(use.value);
        } catch (e) {
          note.textContent = e.message;
        }
      });
    card.querySelector(".leave").addEventListener("click", async (event) => {
      event.target.disabled = true;
      try {
        await post("leave", { key });
        memory.set();
        for (const f of forms) {
          f.parentElement.querySelector(".joined")?.remove();
          f.hidden = false;
          f.querySelector(".note").textContent = "You're off the list, and your address is deleted.";
        }
        form.querySelector("input").focus({ preventScroll: true });
        say("left");
      } catch (e) {
        event.target.disabled = false;
        note.firstChild.textContent = `${e.message} `;
      }
    });
    form.hidden = true;
    form.after(card);
    if (form === focus) card.querySelector(".yes").focus({ preventScroll: true });
  }
}

for (const form of forms) {
  const [field, button, note] = [form.elements.email, form.querySelector("[type=submit]"), form.querySelector(".note")];
  const promise = note.textContent;
  const wrong = (why) => {
    note.textContent = why;
    note.classList.add("bad");
    field.setAttribute("aria-invalid", "true");
    field.focus({ preventScroll: true });
  };
  if (closed) note.textContent = closed;
  field.addEventListener("input", () => {
    if (!field.hasAttribute("aria-invalid")) return;
    field.removeAttribute("aria-invalid");
    note.classList.remove("bad");
    note.textContent = promise;
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (button.disabled) return;
    if (closed) return wrong(closed);
    if (!field.value.trim()) return wrong("Type your email address first.");
    if (!field.checkValidity()) return wrong("That doesn't look like an email address.");
    button.disabled = true;
    try {
      const { key } = await post("join", {
        email: field.value,
        agreed: promise,
        came: new URLSearchParams(location.search).get("from") ?? undefined,
        trap: form.elements.website.value,
        ms: Math.round(performance.now() - opened),
      });
      memory.set(key);
      welcome(key, form);
      say("joined");
    } catch (e) {
      wrong(e.message);
    } finally {
      button.disabled = false;
    }
  });
}

const [key, use] = closed ? [] : memory.get();
if (key) welcome(key);
if (key && use) thank(use);
