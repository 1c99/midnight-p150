"""Write the card's throughput rows from <stage_check.EVIDENCE>/speed_table.<profile>.json (bench.py --out).

    PYTHONPATH=code .venv/bin/python code/scripts/speed_table.py               # print the rows
    PYTHONPATH=code .venv/bin/python code/scripts/speed_table.py --write-card  # put them in tt-model.yaml
    PYTHONPATH=code .venv/bin/python code/scripts/speed_table.py --check       # exit 1 if the card differs

One table, both profiles side by side, between `<!-- speed-table:begin -->` and `<!-- speed-table:end -->`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from tt_midnight import speed  # noqa: E402
from tt_midnight.stage_check import EVIDENCE  # noqa: E402

CARD = ROOT / "tt-model.yaml"
INDENT = "    "


def splice(card: str, lines: list[str]) -> str:
    begin, end = "<!-- speed-table:begin -->", "<!-- speed-table:end -->"
    head, sep, rest = card.partition(INDENT + begin)
    _, sep2, tail = rest.partition(INDENT + end)
    if not sep or not sep2:
        raise SystemExit(f"{CARD.name}: no {begin} ... {end} block")
    return f"{head}{INDENT}{begin}\n" + "".join(f"{INDENT}{x}\n" for x in lines) + f"{INDENT}{end}{tail}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write-card", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    card = CARD.read_text()
    tables = {}
    for profile in ("fast", "accurate"):
        t = json.loads((EVIDENCE / f"speed_table.{profile}.json").read_text())
        if t.get("schema") != speed.SCHEMA:
            raise SystemExit(f"speed_table.{profile}.json: schema {t.get('schema')!r}, expected {speed.SCHEMA!r}")
        tables[profile] = t
    lines = speed.render(tables)
    print("\n".join(lines))
    new = splice(card, lines)
    if a.check:
        print("ok" if new == card else "FAIL: card rows differ; run --write-card")
        return int(new != card)
    if a.write_card:
        CARD.write_text(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
