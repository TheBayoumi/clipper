"""Write the collected test count and the pass/fail split to the job summary.

The JUnit XML reports results, not collection, so the collected count is read
from a separate file written by a collect-only run. A test that is reported as
skipped because it is an expected failure is counted once, in the xfailed
column, and subtracted from skipped.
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
    collected_path = Path(args[1] if len(args) > 1 else "pytest-collected.txt")
    collected = read_collected(collected_path)
    try:
        root = ET.parse(junit).getroot()  # noqa: S314 - written by this job's own pytest run
    except (OSError, ET.ParseError) as exc:
        print("### Test counts")
        print()
        print(f"Test counts unavailable: {type(exc).__name__} reading {junit.name}.")
        return 0
    totals: Counter[str] = Counter()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    for suite in suites:
        for key in ("tests", "failures", "errors", "skipped"):
            try:
                totals[key] += int(suite.get(key, 0))
            except (TypeError, ValueError):
                continue
    per_tier: Counter[str] = Counter()
    xfailed = 0
    for case in root.iter("testcase"):
        per_tier[tier(case.get("classname", ""))] += 1
        xfailed += 1 if is_xfail(case) else 0
    skipped = max(0, totals["skipped"] - xfailed)
    passed = totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"]
    print("### Test counts")
    print()
    print("| collected | reported | passed | failed | errors | skipped | xfailed |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    print(
        f"| {collected if collected is not None else 'n/a'} | {totals['tests']} | {passed} | "
        f"{totals['failures']} | {totals['errors']} | {skipped} | {xfailed} |"
    )
    print()
    print("Reported is what the run executed; collected is what the suite collects.")
    print("collection fails or a file is deselected. The suite has no unit/integration/acceptance")
    print("markers, so the only split is by file name:")
    print()
    print("| group | tests |")
    print("| --- | --- |")
    for name in GROUPS:
        print(f"| {name} | {per_tier[name]} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
