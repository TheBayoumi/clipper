"""Write the per-module coverage table to the job summary.

Reads the coverage JSON that the quality job writes next to the JUnit XML. The
modules below the floor are named at the top, and when every module is at or
above the floor the summary is a single line, so the page stays quiet on a
healthy run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FLOOR = 90.0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0] if args else "coverage.json")
    if not path.exists():
        print("### Coverage")
        print()
        print(f"Coverage table unavailable: no {path.name} was written.")
        return 0
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print("### Coverage")
        print()
        print(f"Coverage table unavailable: {type(exc).__name__} reading {path.name}.")
        return 0
    files = data.get("files") or {}
    rows = []
    for name, entry in files.items():
        summary = entry.get("summary") or {}
        statements = int(summary.get("num_statements", 0))
        missed = int(summary.get("missing_lines", 0))
        percent = float(summary.get("percent_covered", 0.0))
        rows.append((name.replace("src/", "", 1), statements, missed, percent))
    totals = data.get("totals") or {}
    total_percent = float(totals.get("percent_covered", 0.0))
    total_statements = int(totals.get("num_statements", 0))
    total_missed = int(totals.get("missing_lines", 0))
    weak = sorted((row for row in rows if row[3] < FLOOR), key=lambda row: (row[3], -row[1]))
    print("### Coverage")
    print()
    print(
        f"Total {total_percent:.2f}% over {len(rows)} modules, "
        f"{total_missed} of {total_statements} statements missed."
    )
    print()
    if not weak:
        print(f"Every module is at or above the {FLOOR:.0f}% floor.")
        return 0
    print(f"{len(weak)} module(s) below the {FLOOR:.0f}% floor:")
    print()
    print("| module | coverage | missed | statements |")
    print("| --- | --- | --- | --- |")
    for name, statements, missed, percent in weak:
        print(f"| {name} | {percent:.0f}% | {missed} | {statements} |")
    print()
    print("<details><summary>Full per-module table</summary>")
    print()
    print("| module | coverage | missed | statements |")
    print("| --- | --- | --- | --- |")
    for name, statements, missed, percent in sorted(rows, key=lambda row: (row[3], row[0])):
        print(f"| {name} | {percent:.0f}% | {missed} | {statements} |")
    print()
    print("</details>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
