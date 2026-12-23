# Security

## What MOTUS can reach

MOTUS decodes video files, which can come from anywhere, with the FFmpeg that PyAV brings along. Keep
both up to date.

- It reads the files that the agent names, with the rights of the user who started it.
- It writes to its cache (`$MOTUS_CACHE`, or `~/.cache/motus`) and, on the command line, to the
  folder given with `--out`.
- It opens no network connections, with two exceptions. A URL is handed to `yt-dlp`, if you have
  installed it. And the `asr` extra downloads its speech model from Hugging Face on first use.
- It collects nothing and reports to nobody. Frames and text go to the agent that asked for them, and
  so to the model behind it.

## Reporting a problem

Fixes go into the latest release.

Please don't describe a vulnerability in a public issue. Open one that only asks for a private way to
reach the maintainer, and you will get it there.
