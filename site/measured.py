"""Puts the benchmark's numbers on the website, or checks that they are there.

    python site/measured.py            # writes them into site/public/index.html
    python site/measured.py --check    # fails if the page says anything else

Every measured number on the page carries ``data-n``, the name it has in ``paper/numbers/*.tex``,
which ``bench.report`` writes from the result files. Shares of right answers are shown without
decimals: the questions are too few for one to mean anything.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "site" / "public" / "index.html"
DEFINED = re.compile(r"\\csname n@(.+?)\\endcsname\{(.*?)\}")


def measured() -> dict[str, str]:
    out: dict[str, str] = {}
    for file in sorted((ROOT / "paper" / "numbers").glob("*.tex")):
        out |= dict(DEFINED.findall(file.read_text()))
    return out


def fill(page: str, numbers: dict[str, str]) -> str:
    def shown(name: str) -> str:
        return str(int(float(numbers[name]) + 0.5))

    page = re.sub(
        r'(<rect data-n="([^"]+)" width=")[^"]*(")',
        lambda m: f"{m[1]}{shown(m[2])}%{m[3]}",
        page,
    )
    return re.sub(
        r'(<(?:td|b)\b[^>]* data-n="([^"]+)">)[^<]*(<)', lambda m: m[1] + shown(m[2]) + m[3], page
    )


def main() -> None:
    before = PAGE.read_text()
    after = fill(before, measured())
    if "--check" in sys.argv[1:]:
        if after != before:
            raise SystemExit("the page's numbers differ from paper/numbers: run site/measured.py")
    elif after != before:
        PAGE.write_text(after)
    count = len(re.findall("data-n=", after))
    print(count, "numbers,", "changed" if after != before else "as measured")


if __name__ == "__main__":
    main()
