"""Compose a source-bound narration script from a reviewed chapter review packet.

Offline and model-free: the script is built from the beats' own source sentences. Nothing is
published and no model is called, so this is safe to run against a private packet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from clipper.books import editorial


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--loop-question", required=True)
    parser.add_argument("--narration", type=Path)
    parser.add_argument("--total-words", type=int, default=editorial.TOTAL_WORDS)
    args = parser.parse_args(argv)
    brief = json.loads(args.packet.read_text(encoding="utf-8"))
    plan = editorial.plan(brief, loop_question=args.loop_question, total_words=args.total_words)
    script = editorial.extractive(brief, plan)
    report = editorial.validate(script, brief, plan)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(script, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    args.report.write_text(
        json.dumps({"plan": plan, "report": report}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if args.narration is not None:
        args.narration.write_text(editorial.render(script), encoding="utf-8")
    print(
        f"words={report['word_count']} glue={report['glue_ratio']} "
        f"beats={len(report['beats'])} passed={report['passed']}"
    )
    for finding in report["findings"]:
        print(f"  {finding['code']} {finding['beat_id']} {finding['detail']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
