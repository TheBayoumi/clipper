"""Run the mechanical acceptance criteria on a private phase checkpoint.

Usage: python scripts/accept_checkpoint.py CHECKPOINT.bin
Restores into a temporary private directory, prints criteria with ids only (no source
text) and exits 1 on any non-advisory failure.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from clipper.books import brief_acceptance, model_profile, private_phase


def main(argv: list[str]) -> int:
    files = private_phase.unpack(Path(argv[1]).read_bytes())
    with tempfile.TemporaryDirectory(prefix="clipper-accept-") as tmp:
        root = Path(tmp)
        private_phase.restore(root, files)
        base = root / "book-candidates"
        ledger = json.loads(
            next(base.glob("chapter-evaluations/*/source-ledger.json")).read_bytes()
        )
        briefs = [
            payload
            for path in base.glob("hybrid_reconcile/*/validated.json")
            if "beats" in (payload := json.loads(path.read_bytes())["payload"])
        ]
        with model_profile.use("qwen3.5-4b-constrained-audit"):
            results = brief_acceptance.check_brief(briefs[0], ledger)
    if "--json" in argv:
        print(
            json.dumps(
                {
                    "hard_failed": [c.name for c in results if not c.passed and not c.advisory],
                    "advisory_failed": [c.name for c in results if not c.passed and c.advisory],
                    "passed": [c.name for c in results if c.passed],
                },
                indent=2,
            )
        )
    else:
        print(brief_acceptance.report(results))
    return int(any(not c.passed and not c.advisory for c in results))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
