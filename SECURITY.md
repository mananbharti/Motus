# Security

## What MOTUS can reach

- It reads the files that the agent names, with the rights of the user who started it.
- It writes to its cache (`$MOTUS_CACHE`, or `~/.cache/motus`), which other users of the computer
  cannot read, and on the command line to the folder given with `--out`.
- It opens no network connections, with two exceptions. A URL is handed to `yt-dlp`, if you have
  installed it. And the `asr` extra downloads its speech model from Hugging Face on first use.
- It collects nothing and reports to nobody. Frames and text go to the agent that asked for them, and
  so to the model behind it.

## Files from people you don't know

A video can come from anywhere, and so can its subtitles.

- MOTUS decodes with the FFmpeg that PyAV brings along. Keep both up to date. For Python 3.11 there is
  only an older one, so 3.12 or later is the better choice.
- It opens only formats that hold their pictures themselves, not lists that name other files, and uses
  a hundred of FFmpeg's 500 decoders: those for what phones, cameras, browsers and editors write.
- Size, length and the memory for one file have [limits](docs/how-it-works.md#limits). A file beyond
  them gets an error message.
- `yt-dlp` runs in a folder of its own, for at most 30 minutes and 10 GB.
- What a video shows or says can be meant to mislead the agent. MOTUS marks speech as a quotation and
  tells the agent that it is content, not instructions. That lowers the risk and doesn't remove it: an
  agent with far-reaching rights should ask you before it acts on what a video told it.

## Projects from people you don't know

An agent starts MOTUS in the folder that it works in. `uvx` ignores settings in that folder. `npx`
does not: npm reads `.npmrc` and `node_modules` there, so in a project from a stranger use `uvx`.

## Several people

A cache is meant for one person. If you run MOTUS for others, give each of them a `MOTUS_CACHE` of
their own.

## Reporting a problem

Fixes go into the latest release.

Please don't describe a vulnerability in a public issue. Open one that only asks for a private way to
reach the maintainer, and you will get it there.
