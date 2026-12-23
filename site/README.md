# The website and its waitlist

One page, three requests, one table. The page is plain HTML, CSS and JavaScript with no libraries and no build step; it loads nothing from other sites and sets no cookies.

## On this computer

```bash
node site/dev.mjs 8787
```

Then open http://localhost:8787. Sign-ups go to `site/dev.db`, an SQLite file that git ignores. `?calm` at the end of the address shows the page as people see it who asked their system for less motion.

| File | What it is |
|---|---|
| `film.py` | draws the web shop recording (`public/film/shop.mp4`) and the one for the game |
| `make.py` | runs MOTUS on the recording and writes what the page shows of it |
| `numbers.py` | copies the benchmark's numbers from `paper/numbers/` into the page; `--check` compares |
| `address.py` | tells the page its own address, for link previews |
| `public/js/reel.js` | the 3,600 frames in 3D (WebGL 2) |
| `public/js/boxes.js`, `pick.js` | reading a video file's sizes, and MOTUS's way of choosing, in the browser |
| `worker.js`, `schema.sql` | the waitlist |

`python -m pytest tests/test_site.py` compares the page's reader and picker with the tool's, runs the waitlist's own tests (these need Node.js 22.13 or newer), and checks every number on the page.

## Going live

It needs a free Cloudflare account. **These steps have not been run yet**, only their local stand-in has.

```bash
cd site
npx wrangler login
npx wrangler d1 create motus-waitlist      # put the id it prints into wrangler.jsonc
npx wrangler d1 execute motus-waitlist --remote --file=schema.sql
npx wrangler deploy                        # prints the address
python address.py https://THE-ADDRESS && npx wrangler deploy
```

Then sign up once on the live page and take yourself off again.

To stop taking sign-ups for a while, add `<meta name="waitlist" content="The list is closed for now.">` to the head of `index.html`: both forms then say so instead of sending anything.

## Reading the list

```bash
npx wrangler d1 execute motus-waitlist --remote --command "select count(*) from people"
npx wrangler d1 execute motus-waitlist --remote --json --command "select email, joined, came, use from people order by joined"
```

A copy of everything, to keep or to move elsewhere (sign-ups wait while it runs):

```bash
npx wrangler d1 export motus-waitlist --remote --output=waitlist.sql
```

`came` is what a link said about itself: share `https://THE-ADDRESS/?from=hn` on Hacker News and `?from=x` on X to see which one brought people. Nobody gets a confirmation email, so expect some typos among the addresses. People take themselves off with "Take me off again" in the browser they signed up with; to remove someone who writes to you:

```bash
npx wrangler d1 execute motus-waitlist --remote --command "delete from people where email = 'someone@example.com'"
```

## Browsers

Looked at in Chromium, Firefox 162 and WebKitGTK 2.54 (Safari's engine on Linux), from 360 to 1920 pixels wide: the film, the game, the demo with our recording and the sign-up. Not yet tried on a real iPhone, iPad or Mac.

## Fonts

Red Hat Display, Text and Mono, under the SIL Open Font License (`public/fonts/OFL.txt`).
