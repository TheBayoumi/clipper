from __future__ import annotations

import copy
from collections.abc import Iterator
from pathlib import Path

import pytest
from _integration_fixtures import Model, chapter_texts, selected_source
from test_books_chapter_integration import artifacts

from clipper.books import brief_acceptance, model_profile, variant_comparison


@pytest.fixture(autouse=True)
def constrained_profile() -> Iterator[None]:
    with model_profile.use("qwen3.5-4b-constrained-audit"):
        yield


def _built(tmp_path: Path) -> tuple[dict, dict]:  # type: ignore[type-arg]
    source = selected_source(tmp_path, chapter_texts())
    root = source[0].root / "book-candidates"
    _, ledger, brief = artifacts(root, Model(chapter_texts()).run(source))
    return brief, ledger


def _by_name(brief: dict, ledger: dict, **kwargs: str) -> dict[str, brief_acceptance.Criterion]:  # type: ignore[type-arg]
    return {c.name: c for c in brief_acceptance.check_brief(brief, ledger, **kwargs)}


def test_valid_structure_with_noisy_labels_is_structurally_valid(tmp_path: Path) -> None:
    brief, ledger = _built(tmp_path)
    noisy = copy.deepcopy(brief)
    noisy["beats"][0]["narrative_role"] = "setup"
    noisy["beats"][-1]["narrative_role"] = "setup"
    noisy["narrative_complete"] = False
    results = brief_acceptance.check_brief(noisy, ledger)
    assert brief_acceptance.structural_boundary_valid(results)
    assert noisy["narrative_complete"] is False


def test_swapped_boundary_beats_fail_structure_and_name_no_text(tmp_path: Path) -> None:
    brief, ledger = _built(tmp_path)
    assert len(brief["beats"]) >= 2
    swapped = copy.deepcopy(brief)
    swapped["beats"][0], swapped["beats"][-1] = swapped["beats"][-1], swapped["beats"][0]
    results = _by_name(swapped, ledger)
    anchored = results["boundary_source_anchored"]
    assert not anchored.passed
    assert not anchored.advisory
    assert not brief_acceptance.structural_boundary_valid(list(results.values()))
    for text in (e["text"] for e in ledger["entries"]):
        assert text not in anchored.detail


def test_heading_only_boundary_beat_fails_content_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brief, ledger = _built(tmp_path)
    first_units = {s["id"] for s in brief["beats"][0]["spans"]}
    real = brief_acceptance.hybrid._heading_like
    monkeypatch.setattr(
        brief_acceptance.hybrid,
        "_heading_like",
        lambda text: (
            True
            if any(text == e["text"] for e in ledger["entries"] if e["id"] in first_units)
            else real(text)
        ),
    )
    results = _by_name(brief, ledger)
    assert not results["boundary_content_present"].passed
    assert not brief_acceptance.structural_boundary_valid(list(results.values()))


def test_loop_policy_is_advisory_by_default_and_required_on_request(tmp_path: Path) -> None:
    brief, ledger = _built(tmp_path)
    flags = copy.deepcopy(brief)
    flags["loop_in_final"] = True
    default = _by_name(flags, ledger)["loop_ending_is_open"]
    required = _by_name(flags, ledger, loop_policy="required")["loop_ending_is_open"]
    assert default.advisory
    assert not required.advisory
    assert default.passed == required.passed
    with pytest.raises(ValueError, match="loop_policy"):
        brief_acceptance.check_brief(brief, ledger, loop_policy="always")


def test_loop_policy_never_changes_narrative_flag(tmp_path: Path) -> None:
    brief, ledger = _built(tmp_path)
    before = copy.deepcopy(brief)
    brief_acceptance.check_brief(brief, ledger, loop_policy="required")
    assert brief == before


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What now?", True),
        ("ماذا الآن؟", True),
        ("Done.", False),
        ("Why? Because.", False),
        ("", False),
    ],
)
def test_question_detection_supports_arabic(text: str, expected: bool) -> None:
    assert variant_comparison.is_question(text) is expected


def test_late_question_candidate_is_latest_and_inside_final_third() -> None:
    units = [
        {"id": f"u{i}", "text": "Statement." if i not in (1, 6, 8) else "Q?"} for i in range(12)
    ]
    groups = [
        {"unit_ids": [f"u{i}", f"u{i + 1}"], "role": "x", "loop_ending": False}
        for i in range(0, 12, 2)
    ]
    by_id = {u["id"]: u for u in units}
    assert variant_comparison.late_question_candidate(groups, by_id) == "u8"
    early_only = {**by_id, "u6": {"id": "u6", "text": "S."}, "u8": {"id": "u8", "text": "S."}}
    assert variant_comparison.late_question_candidate(groups, early_only) is None


def test_boundary_length_balance_rule_is_advisory_and_pure() -> None:
    bad = brief_acceptance.boundary_length_problems
    assert bad([6, 6, 6, 7, 6]) == []
    assert bad([6, 6, 6, 7, 1]) == ["last beat has 1 units vs median 6"]
    assert bad([20, 6, 6, 7, 6]) == ["first beat has 20 units vs median 6"]
    assert bad([5]) == []


def test_boundary_length_balance_never_blocks_structure(tmp_path: Path) -> None:
    brief, ledger = _built(tmp_path)
    results = _by_name(brief, ledger)
    balance = results["boundary_length_balanced"]
    assert balance.advisory
    assert "boundary_length_balanced" not in brief_acceptance.STRUCTURAL_CRITERIA


def test_required_loop_cannot_pass_a_missing_or_omitted_ending(tmp_path):
    brief, ledger = _built(tmp_path)
    for row in brief["coverage"]:
        row["beat_role"] = "setup"
    for present in (False, True):
        brief["loop_in_final"] = present
        brief["beats"][-1]["loop_ending"] = present
        result = _by_name(brief, ledger, loop_policy="required")["loop_ending_is_open"]
        assert not result.passed and not result.advisory
