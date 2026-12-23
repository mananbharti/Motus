"""Puts the benchmark's numbers on the website, or checks that they are there.

    python site/measured.py            # writes them into site/public/index.html
    python site/measured.py --check    # fails if the page says anything else

Every measured number on the page carries ``data-n``, its name: ``dev/screens/scout-320/8`` is the
share of right answers in the development runs, on screens, of that method with the tokens of
eight frames. It is counted here from the result files in ``bench/results``. Shares are shown
without decimals: the questions are too few for one to mean anything.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.report import table  # noqa: E402
from bench.score import read  # noqa: E402

PAGE = ROOT / "site" / "public" / "index.html"
RUNS = {"dev": ("dev-2b-none-tokens", "dev-2b-screens-tokens")}


def measured() -> dict[str, float]:
    out: dict[str, float] = {}
    for name, runs in RUNS.items():
        rows = read(ROOT / "bench" / "results" / run / "rows.jsonl" for run in runs)
        for (task, method, budget), answers in table(rows).items():
            right = [bool(r["correct"]) for r in answers.values()]
            out[f"{name}/{task}/{method}/{budget}"] = 100 * sum(right) / len(right)
    return out


def fill(page: str, numbers: dict[str, float]) -> str:
    def shown(name: str) -> str:
        return str(int(numbers[name] + 0.5))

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
            raise SystemExit("the page's numbers differ from bench/results: run site/measured.py")
    elif after != before:
        PAGE.write_text(after)
    count = len(re.findall("data-n=", after))
    print(count, "numbers,", "changed" if after != before else "as measured")


if __name__ == "__main__":
    main()
