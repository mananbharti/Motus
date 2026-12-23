"""Tells the page its own address, which link previews need in full.

python site/address.py https://motus.example.workers.dev
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PAGE = Path(__file__).resolve().parent / "public" / "index.html"


def place(page: str, address: str) -> str:
    if not re.fullmatch(r"https://[a-z0-9.-]+", address):
        raise SystemExit("give the address as https://name.example, without a path")
    lines = [
        f'<link rel="canonical" href="{address}/">',
        f'<meta property="og:url" content="{address}/">',
        f'<meta property="og:image" content="{address}/card.jpg">',
        '<meta property="og:image:width" content="1200">',
        '<meta property="og:image:height" content="630">',
        '<meta property="og:image:alt" content="The word MOTUS, made of 3,600 frames of video">',
    ]
    inside = "<!-- address -->\n" + "\n".join(lines) + "\n<!-- /address -->"
    page, n = re.subn(r"<!-- address -->.*?<!-- /address -->", lambda _: inside, page, flags=re.S)
    assert n == 1
    return page


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    PAGE.write_text(place(PAGE.read_text(), sys.argv[1].rstrip("/")))
    print(f"{PAGE.name} knows its address: {sys.argv[1]}")
