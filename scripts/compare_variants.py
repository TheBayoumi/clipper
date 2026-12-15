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


def ordered_audit_rows(base: Path, ledger: dict[str, object]) -> dict[str, dict[str, object]]:
    """One attempt's audit rows, in the ledger's own window order (FP-20).

    Several audit files per attempt are normal, so the selection is the ledger's
    ordered audit identities, not every file that happens to match the glob.
    """
    decisions: dict[str, dict[str, object]] = {}
    expected = [str(window["audit_id"]) for window in hybrid.audit_windows(ledger)]
    present = {path.parent.name: path for path in base.glob("hybrid_audit/*/validated.json")}
    missing = [ident for ident in expected if ident not in present]
    foreign = sorted(set(present) - set(expected))
    if foreign:
        raise SystemExit(f"checkpoint carries audit rows from another attempt: {foreign}")
    if missing:
        raise SystemExit(f"checkpoint is missing audit windows {missing}")
    for ident in expected:
        for row in json.loads(present[ident].read_bytes())["payload"]["decisions"]:
            decisions[row["id"]] = row
    return decisions


def main(argv: list[str]) -> int:
    files = private_phase.unpack(Path(argv[1]).read_bytes())
    with tempfile.TemporaryDirectory(prefix="clipper-variants-") as tmp:
        private_phase.restore(Path(tmp), files)
        base = Path(tmp) / "book-candidates"
        ledger = json.loads(
            next(base.glob("chapter-evaluations/*/source-ledger.json")).read_bytes()
        )
        decisions = ordered_audit_rows(base, ledger)
        expected = [str(window["audit_id"]) for window in hybrid.audit_windows(ledger)]
        entries = hybrid.validate_ledger(ledger)
        with model_profile.use("qwen3.5-4b-constrained-audit"):
            groups, _ = hybrid._build_beats(
                entries, hybrid._effective_decisions(entries, decisions), MAX_BEATS
            )
        rows = variant_comparison.compare(groups, entries)
    # FP-20: the report names the attempt whose audit windows it used, so a
    # comparison can be traced to one attempt rather than to a merged pool.
    report = {
        "audit_ids": expected,
        "variants": [dataclasses.asdict(r) for r in rows],
    }
    if "--json" in argv:
        print(json.dumps(report, indent=2))
    else:
        print(variant_comparison.table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
