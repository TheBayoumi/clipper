"""Compare grouping variants on a private phase checkpoint (text-free output).

Usage: python scripts/compare_variants.py CHECKPOINT.bin [--json]
Replays the stored audit decisions through the current host grouping, then reports the
structure metrics of every variant in clipper.books.variant_comparison.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
from pathlib import Path

from clipper.books import chapter_hybrid as hybrid
from clipper.books import model_profile, private_phase, variant_comparison

MAX_BEATS = 20


def main(argv: list[str]) -> int:
    files = private_phase.unpack(Path(argv[1]).read_bytes())
    with tempfile.TemporaryDirectory(prefix="clipper-variants-") as tmp:
        private_phase.restore(Path(tmp), files)
        base = Path(tmp) / "book-candidates"
        ledger = json.loads(
            next(base.glob("chapter-evaluations/*/source-ledger.json")).read_bytes()
        )
        decisions: dict[str, dict[str, object]] = {}
        for path in base.glob("hybrid_audit/*/validated.json"):
            for row in json.loads(path.read_bytes())["payload"]["decisions"]:
                decisions[row["id"]] = row
        entries = hybrid.validate_ledger(ledger)
        with model_profile.use("qwen3.5-4b-constrained-audit"):
            groups, _ = hybrid._build_beats(
                entries, hybrid._effective_decisions(entries, decisions), MAX_BEATS
            )
        rows = variant_comparison.compare(groups, entries)
    if "--json" in argv:
        print(json.dumps([dataclasses.asdict(r) for r in rows], indent=2))
    else:
        print(variant_comparison.table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
