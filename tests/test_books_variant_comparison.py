"""A/B grouping layer over an invented ledger, plus the committed run 20 baseline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from _integration_fixtures import Model, chapter_texts, selected_source
from test_books_chapter_integration import artifacts

from clipper.books import brief_acceptance, model_profile, variant_comparison
from clipper.books import chapter_hybrid as hybrid

BASELINE = Path(__file__).resolve().parents[1] / "run-records" / "run-020-structure-baseline.json"


def _entries() -> list[dict[str, Any]]:
    texts = [
        "Alpha opens the chapter plainly.",
        "Beta continues with detail.",
        "Gamma adds more detail.",
        "Delta states a point.",
        "Epsilon asks what comes next?",
        "Zeta answers the matter.",
        "Eta closes the chapter.",
    ]
    return [{"id": f"s{i:04d}", "text": t, "order": i} for i, t in enumerate(texts, 1)]


def _groups() -> list[dict[str, Any]]:
    ids = [f"s{i:04d}" for i in range(1, 8)]
    return [
        {"beat_id": "beat-001", "role": "setup", "unit_ids": ids[:3], "loop_ending": False},
        {"beat_id": "beat-002", "role": "lesson", "unit_ids": ids[3:5], "loop_ending": False},
        {"beat_id": "beat-003", "role": "setup", "unit_ids": ids[5:], "loop_ending": True},
    ]


def test_variants_change_only_what_they_name() -> None:
    rows = {r.variant: r for r in variant_comparison.compare(_groups(), _entries())}
    base = rows["host_default"]
    assert (base.beats, base.heading_ended, base.parallel_cuts) == (3, 0, 0)
    assert base.host_narrative_complete is False
    assert base.loop_beats_from_end == 0 and base.loop_unit_is_question is False
    assert rows["structure_open_close"].host_narrative_complete is True
    moved = rows["loop_last_question"]
    assert moved.loop_beats_from_end == 1 and moved.loop_unit_is_question is True
    assert rows["structure_open_close"].beats == base.beats == moved.beats
    text = variant_comparison.table(list(rows.values()))
    assert text.splitlines()[0].startswith("variant |") and len(text.splitlines()) == 4
    assert "Alpha" not in text


def test_variants_handle_no_loop_and_short_chapters() -> None:
    groups = _groups()
    for group in groups:
        group["loop_ending"] = False
    entries = [dict(e, text=e["text"].replace("?", ".")) for e in _entries()]
    rows = {r.variant: r for r in variant_comparison.compare(groups, entries)}
    assert rows["host_default"].loop_beats_from_end is None
    assert rows["host_default"].loop_unit_is_question is None
    assert rows["loop_last_question"].loop_beats_from_end is None
    one = [{"beat_id": "beat-001", "role": "setup", "unit_ids": ["s0001"], "loop_ending": False}]
    assert variant_comparison.structure_open_close(one, {})[0]["role"] == "setup"


def test_committed_run_20_baseline_matches_current_criteria(tmp_path: Path) -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert baseline["schema"] == "clipper-structure-baseline-v1" and baseline["run"] == 20
    accepted = baseline["stored_brief_acceptance"]
    assert accepted["hard_failed"] == [
        "no_dangling_heading_at_beat_end",
        "no_boundary_inside_enumeration",
        "prose_terms_grounded_in_own_spans",
    ]
    with model_profile.use("qwen3.5-4b-constrained-audit"):
        source = selected_source(tmp_path, chapter_texts())
        waiting = Model(chapter_texts()).run(source)
        _, ledger, brief = artifacts(source[0].root / "book-candidates", waiting)
        names = {c.name for c in brief_acceptance.check_brief(brief, ledger)}
    recorded = set(accepted["hard_failed"] + accepted["advisory_failed"] + accepted["passed"])
    assert recorded == names, "criteria were added, removed or renamed since the baseline"
    assert accepted["structural_boundary_valid"] is True
    assert set(brief_acceptance.STRUCTURAL_CRITERIA) <= set(accepted["passed"])
    replay = {row["variant"]: row for row in baseline["grouping_variants_replay"]}
    assert set(replay) == set(variant_comparison.VARIANTS)
    assert replay["host_default"]["heading_ended"] == 0
    assert replay["host_default"]["beats"] == 12
    assert replay["structure_open_close"]["host_narrative_complete"] is True
    assert hybrid.MAX_HEADING_WORDS == 12


def test_variant_comparison_is_type_clean() -> None:
    """dict(group, **extra) widens unit_ids to bool | Any, so the module must stay mypy-clean."""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--no-error-summary",
            "src/clipper/books/variant_comparison.py",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
