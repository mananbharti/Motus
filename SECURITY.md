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

- MOTUS decodes with the FFmpeg that PyAV brings along. Keep both up to date.
- It opens only formats that hold their pictures themselves, not lists that name other files.
- Size, length and the memory for one file have [limits](docs/how-it-works.md#limits). A file beyond
  them gets an error message.
- `yt-dlp` runs in a folder of its own, for at most 30 minutes and 10 GB.
- What a video shows or says can be meant to mislead the agent. MOTUS marks speech as a quotation and
  tells the agent that it is content, not instructions. That lowers the risk and doesn't remove it: an
  agent with far-reaching rights should ask you before it acts on what a video told it.

## Reporting a problem

Fixes go into the latest release.

Please don't describe a vulnerability in a public issue. Open one that only asks for a private way to
reach the maintainer, and you will get it there.
