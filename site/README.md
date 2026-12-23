# The website and its waitlist

One page, four requests, two tables. The page is plain HTML, CSS and JavaScript with no libraries and no build step; it loads nothing from other sites and sets no cookies.

## On this computer

```bash
node site/dev.mjs 8787
```

Then open http://localhost:8787. Sign-ups go to `site/dev.db`, an SQLite file that git ignores. `?calm` at the end of the address shows the page as people see it who asked their system for less motion.

| File | What it is |
|---|---|
| `film.py` | draws the web shop recording (`public/film/shop.mp4`) and the one for the game |
| `make.py` | runs MOTUS on the recording and writes what the page shows of it |
| `measured.py` | counts the page's numbers from `bench/results/`; `--check` only compares |
| `address.py` | tells the page its own address, for link previews |
| `public/js/reel.js` | the 3,600 frames in 3D (WebGL 2) |
| `public/js/boxes.js`, `pick.js` | reading a video file's sizes, and MOTUS's way of choosing, in the browser |
| `challenge.py`, `public/pickers/` | the recordings of the challenge for developers, and the functions to start from |
| `public/js/challenge.js`, `judge.mjs` | the rules of the challenge, and a judge for the command line |
| `worker.js`, `schema.sql` | the waitlist and the box for ideas |

`python -m pytest tests/test_site.py` compares the page's reader and picker with the tool's, runs the waitlist's own tests (these need Node.js 22.13 or newer), and checks every number on the page.

## Going live

The site runs on Cloudflare Pages, on its free plan. **These steps have not been run yet**, only their local stand-in has.

```bash
cd site
npx wrangler login
npx wrangler d1 create motus-waitlist      # put the id it prints into wrangler.jsonc
npx wrangler d1 execute motus-waitlist --remote --file=schema.sql
npx wrangler pages project create motus-mcp --production-branch=main
python address.py https://motus-mcp.pages.dev
npx wrangler pages deploy --branch=main
```

If somebody has taken the name by then, Cloudflare adds a few characters to it: give `address.py` the address that `project create` prints. The last command alone puts a changed page online. A domain of your own can be added later, in Cloudflare's dashboard under the project's custom domains.

To try it the way Cloudflare runs it, without an account and with a database on this computer:

```bash
npx wrangler d1 execute motus-waitlist --local --file=schema.sql
npx wrangler pages dev
```

Then sign up once on the live page, and delete your address again: the button is in the answer to "What happens to my email address?".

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

`came` is what a link said about itself: share `https://THE-ADDRESS/?from=hn` on Hacker News and `?from=x` on X to see which one brought people. Nobody gets a confirmation email, so expect some typos among the addresses. People can delete their address themselves, with the button in the answer to "What happens to my email address?" in the browser they signed up with. To remove someone who writes to you:

```bash
npx wrangler d1 execute motus-waitlist --remote --command "delete from people where email = 'someone@example.com'"
```

## Ideas

What people write into the idea box, with a name if they want credit. The box takes 500 a day, so that nobody can fill the free database with them:

```bash
npx wrangler d1 execute motus-waitlist --remote --json --command "select sent, name, text from ideas order by sent"
```

## The challenge

Developers write a function that picks eight frames, and the page runs it in a worker of its own on the 24 development recordings of the benchmark. `public/film/challenge.json` holds the sizes, the events and the picks of MOTUS, all taken from the benchmark's own code. To make it again (needs `data/screens`, see the main README):

```bash
python site/challenge.py
```

The rules are in `public/js/challenge.js`, for the page and for the command line:

```bash
node site/judge.mjs site/public/pickers/best.js
```

Read a function that somebody sends in before you run it there: on the command line it has all the rights that you have. When one beats "Best so far", put it into `public/pickers/best.js` with the sender's name, run `challenge.py`, and change the numbers in `index.html`. `tests/test_site.py` says whether they fit.

## Links with a word in them

`https://THE-ADDRESS/?say=hi+sam` opens the page with "HI SAM" in place of the name. "Copy a link to it", next to the word, makes such links.

## Browsers

Looked at in Chromium, Firefox 162 and WebKitGTK 2.54 (Safari's engine on Linux), from 360 to 1920 pixels wide: the film, the game, the demo with our recording, the challenge and the sign-up. Not yet tried on a real iPhone, iPad or Mac.

## Fonts

Red Hat Display, Text and Mono, under the SIL Open Font License (`public/fonts/OFL.txt`).
