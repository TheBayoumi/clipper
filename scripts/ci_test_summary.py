"""Write the collected test count and the pass/fail split to the job summary.

The JUnit XML reports results, not collection, so the collected count is read
from a separate file written by a collect-only run. Outcomes are counted per
test case, so a test that fails in its call phase and again in teardown is
counted once, and an expected failure is reported in its own column rather than
inside skipped.
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ACCEPTANCE = "acceptance"
INTEGRATION = "integration"
GROUPS = (
    "acceptance-named file",
    "integration-named file",
    "other files (unit by convention)",
)


def tier(classname: str) -> str:
    if ACCEPTANCE in classname:
        return GROUPS[0]
    if INTEGRATION in classname:
        return GROUPS[1]
    return GROUPS[2]


def is_xfail(case: ET.Element) -> bool:
    skipped = case.find("skipped")
    return skipped is not None and "xfail" in (skipped.get("type") or "")


def read_collected(path: Path) -> int | None:
    if not path.exists():
        return None
    match = re.search(r"(\d[\d,]*)\s+(?:tests?\s+)?collected", path.read_text())
    return int(match.group(1).replace(",", "")) if match else None


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    junit = Path(args[0] if args else "pytest-junit.xml")
    collected = read_collected(Path(args[1] if len(args) > 1 else "pytest-collected.txt"))
    print("### Test counts")
    print()
    try:
        root = ET.parse(junit).getroot()  # noqa: S314 - written by this job's own pytest run
    except (OSError, ET.ParseError) as exc:
        print(f"Counts unavailable: {type(exc).__name__} reading {junit.name}.")
        return 0
    cases = list(root.iter("testcase"))
    if not cases:
        print(f"Counts unavailable: {junit.name} holds no test cases.")
        return 0
    per_tier: Counter[str] = Counter()
    failures = errors = skipped_total = xfailed = 0
    for case in cases:
        per_tier[tier(case.get("classname", ""))] += 1
        failures += 1 if case.find("failure") is not None else 0
        errors += 1 if case.find("error") is not None else 0
        skipped = case.find("skipped")
        if skipped is not None:
            skipped_total += 1
            xfailed += 1 if is_xfail(case) else 0
    reported = len(cases)
    skipped = max(0, skipped_total - xfailed)
    passed = max(0, reported - failures - errors - skipped_total)
    print("| collected | reported | passed | failed | errors | skipped | xfailed |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    print(
        f"| {collected if collected is not None else 'n/a'} | {reported} | {passed} | "
        f"{failures} | {errors} | {skipped} | {xfailed} |"
    )
    print()
    print("Reported is what the run executed; collected is what the suite collects.")
    print(
        "The suite has no unit/integration/acceptance markers, so the only split is by file name:"
    )
    print()
    print("| group | tests |")
    print("| --- | --- |")
    for name in GROUPS:
        print(f"| {name} | {per_tier[name]} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
