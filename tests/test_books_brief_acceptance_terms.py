"""Hard grounding check: prose terms must come from the beat's own spans."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from _integration_fixtures import Model, chapter_texts, selected_source
from test_books_chapter_integration import artifacts

from clipper.books import brief_acceptance, model_profile
from clipper.books import chapter_hybrid as hybrid


@pytest.fixture(autouse=True)
def constrained_profile() -> Iterator[None]:
    with model_profile.use("qwen3.5-4b-constrained-audit"):
        yield


def _criterion(results: list[brief_acceptance.Criterion], name: str) -> brief_acceptance.Criterion:
    return next(c for c in results if c.name == name)


def test_grounded_prose_passes_and_borrowed_terms_fail(tmp_path: Path) -> None:
    source = selected_source(tmp_path, chapter_texts())
    root = source[0].root / "book-candidates"
    waiting = Model(chapter_texts()).run(source)
    _, ledger, brief = artifacts(root, waiting)
    name = "prose_terms_grounded_in_own_spans"
    assert _criterion(brief_acceptance.check_brief(brief, ledger), name).passed

    entries = ledger["entries"]
    first_ids = {s["id"] for s in brief["beats"][0]["spans"]}
    foreign = next(e for e in entries if e["id"] not in first_ids)
    word = foreign["text"].split()[0].strip(".,;:\"'").capitalize()

    cases = {
        "number": "It happened 9171 times",
        "term": f"Later {word} appears",
        "quote": 'He said "zzqq wxyv nothing here"',
    }
    for kind, sentence in cases.items():
        mutated = copy.deepcopy(brief)
        mutated["beats"][0]["meaning"] = mutated["beats"][0]["meaning"] + " " + sentence
        result = _criterion(brief_acceptance.check_brief(mutated, ledger), name)
        if kind == "term" and word.lower() in " ".join(
            e["text"].lower() for e in entries if e["id"] in first_ids
        ):
            continue
        assert not result.passed, kind
        assert "beat-001.meaning" in result.detail
        assert word.lower() not in result.detail.lower()
    json.dumps(brief)


def test_heading_boundary_and_loop_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = selected_source(tmp_path, chapter_texts())
    root = source[0].root / "book-candidates"
    waiting = Model(chapter_texts()).run(source)
    _, ledger, brief = artifacts(root, waiting)
    entries = copy.deepcopy(ledger["entries"])
    by_id = {e["id"]: e for e in entries}
    beats = brief["beats"]

    def last_unit(beat: dict[str, object]) -> str:
        return str(beat["spans"][-1]["id"])  # type: ignore[index]

    def first_unit(beat: dict[str, object]) -> str:
        return str(beat["spans"][0]["id"])  # type: ignore[index]

    assert hybrid._heading_like("Problem #2 Something short")
    assert hybrid._heading_like("Short title without a stop")
    assert not hybrid._heading_like("A full sentence ends properly.")
    assert not hybrid._heading_like("word " * 20)

    # Make beat 1 end on a heading and beat 2 begin as a continuation of a list.
    by_id[last_unit(beats[0])]["text"] = "Problem #2 Short title"
    by_id[first_unit(beats[1])]["text"] = "and then the next item"
    monkeypatch.setattr(brief_acceptance.hybrid, "validate_ledger", lambda _ledger: entries)
    monkeypatch.setattr(brief_acceptance.hybrid, "_non_narratable", lambda *_a: False)
    results = {c.name: c for c in brief_acceptance.check_brief(brief, ledger)}
    assert not results["no_dangling_heading_at_beat_end"].passed
    assert not results["no_boundary_inside_enumeration"].passed
    assert "beat-001/beat-002" in results["no_boundary_inside_enumeration"].detail
    soft = results["boundary_continuation_word (heuristic)"]
    assert soft.advisory

    by_id[first_unit(beats[1])]["text"] = "And then the next item"
    by_id[last_unit(beats[0])]["text"] = "The line ends here."
    results = {c.name: c for c in brief_acceptance.check_brief(brief, ledger)}
    assert not results["boundary_continuation_word (heuristic)"].passed
    assert results["no_boundary_inside_enumeration"].passed

    by_id[last_unit(beats[0])]["text"] = "Item one,"
    by_id[first_unit(beats[1])]["text"] = "Item two"
    results = {c.name: c for c in brief_acceptance.check_brief(brief, ledger)}
    assert not results["no_boundary_inside_enumeration"].passed

    by_id[last_unit(beats[0])]["text"] = "Coffee with milk"
    by_id[first_unit(beats[1])]["text"] = "Coffee with sugar"
    results = {c.name: c for c in brief_acceptance.check_brief(brief, ledger)}
    assert not results["no_boundary_inside_enumeration"].passed

    # Loop ending: a statement in the final beat is flagged, a question passes.
    final_loop = copy.deepcopy(brief)
    final_loop["loop_in_final"] = True
    loop_ids = [
        row["id"]
        for row in final_loop["coverage"]
        if row.get("beat_role") == "loop" and row["decision"] != "omit"
    ]
    assert loop_ids
    if True:
        final_ids = {s["id"] for s in final_loop["beats"][-1]["spans"]}
        mine = [u for u in loop_ids if u in final_ids]
        if mine:
            by_id[mine[-1]]["text"] = "A plain closing statement."
            res = {c.name: c for c in brief_acceptance.check_brief(final_loop, ledger)}
            assert not res["loop_ending_is_open"].passed
            by_id[mine[-1]]["text"] = "What comes next?"
            res = {c.name: c for c in brief_acceptance.check_brief(final_loop, ledger)}
            assert res["loop_ending_is_open"].passed


def test_stored_resolution_rejects_missing_and_unverifiable_evidence() -> None:
    check = brief_acceptance._rationale_failures
    assert check(None, {}, resolutions=True) == ["INVALID_ROWS"]
    assert check([None], {}, resolutions=True) == ["0 INVALID_ROW"]
    row = {"resolution": "accepted", "reason": "Protect private text here.", "evidence": []}
    assert check([row], {}, resolutions=True) == ["0 INVALID_REASON"]
    row["evidence"] = [{"id": "s0001", "role": "ASSERTION"}]
    assert check([row], {}, resolutions=True) == ["0 INVALID_EVIDENCE"]
    assert check([{"decision": "omit", "evidence": []}], {}) == []
