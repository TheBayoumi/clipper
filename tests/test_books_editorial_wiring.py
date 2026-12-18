"""The rewrite stage as the chapter pipeline uses it: reviewed question in, script out."""

from __future__ import annotations

import pytest

from clipper.books import chapter, chapter_hybrid, editorial

LONG = (
    "The team had endured nearly one hundred years of mediocrity before it changed. "
    "A manufacturer refused to sell bikes to the riders because it feared for its sales. "
    "Then a coach arrived with a plan of small improvements in everything the team did. "
    "Each rider gained a little speed from the seats, the tires and the heated shorts. "
    "The results arrived faster than anyone expected when the small gains accumulated. "
    "Nobody watching from outside could see the work that had been stored up first."
)


def _brief(spans: bool = True) -> dict[str, object]:
    beats = []
    for index in range(1, 4):
        beat: dict[str, object] = {
            "beat_id": f"beat-00{index}",
            "meaning": "m",
            "qualification": "",
            "causal_link": "c",
            "essential": True,
        }
        if spans:
            beat["spans"] = [{"id": f"s000{index}", "quote": LONG}]
        beats.append(beat)
    return {"brief_sha256": "b" * 64, "beats": beats}


def test_reviewed_loop_question_is_optional() -> None:
    assert chapter_hybrid.reviewed_loop_question({"reviewer": "x"}) is None


def test_reviewed_loop_question_must_ask() -> None:
    with pytest.raises(chapter_hybrid.HybridStop):
        chapter_hybrid.reviewed_loop_question({"loop_question": "a statement"})
    assert (
        chapter_hybrid.reviewed_loop_question({"loop_question": " Why does it last? "})
        == "Why does it last?"
    )


def test_narration_script_is_skipped_without_a_question() -> None:
    assert chapter_hybrid.narration_script(_brief(), None) is None


def test_narration_script_builds_and_validates() -> None:
    result = chapter_hybrid.narration_script(_brief(), "So how do you keep it?")
    assert result is not None
    assert result["report"]["passed"] is True
    assert result["script"]["beats"][0]["function"] == "hook"
    assert result["script"]["beats"][-1]["segments"][-1]["kind"] == "glue"


def test_narration_script_fails_closed_without_spans() -> None:
    with pytest.raises(chapter_hybrid.HybridStop):
        chapter_hybrid.narration_script(_brief(spans=False), "So how do you keep it?")


def test_narration_text_lists_beats_in_order() -> None:
    result = chapter_hybrid.narration_script(_brief(), "So how do you keep it?")
    assert result is not None
    spoken = chapter_hybrid.narration_text(result)
    assert spoken is not None
    assert [beat["beat_id"] for beat in spoken] == ["beat-001", "beat-002", "beat-003"]
    assert spoken[-1]["text"].endswith("?")
    assert chapter_hybrid.narration_text(None) is None


def test_narration_text_rejects_a_broken_script() -> None:
    with pytest.raises(chapter_hybrid.HybridStop):
        chapter_hybrid.narration_text({"script": {"beats": "no"}})


def test_review_document_may_carry_the_question() -> None:
    review = {
        "schema": chapter_hybrid.REVIEW_SCHEMA,
        "brief_sha256": "b" * 64,
        "reviewer": "owner",
        "unit_decisions": [],
        "beat_decisions": [],
        "loop_question": "Why does it last?",
    }
    assert chapter_hybrid.reviewed_loop_question(review) == "Why does it last?"
    with pytest.raises(chapter_hybrid.HybridStop):
        chapter_hybrid.reviewed_loop_question({**review, "loop_question": 7})


def test_reviewed_loop_question_rejects_an_over_long_question() -> None:
    with pytest.raises(chapter_hybrid.HybridStop):
        chapter_hybrid.reviewed_loop_question({"loop_question": "x" * 201 + "?"})


def _built() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    brief = _brief()
    result = chapter_hybrid.narration_script(brief, "So how do you keep it?")
    assert result is not None
    return brief, result["plan"], result["script"]


def test_validator_rejects_a_substituted_closing_question() -> None:
    brief, plan, script = _built()
    script["beats"][-1]["segments"][-1]["text"] = "What happens when everything changes?"
    report = editorial.validate(script, brief, plan)
    assert report["passed"] is False
    assert "loop_question_differs" in {item["code"] for item in report["findings"]}


def test_validator_rejects_extra_duplicate_or_reordered_beats() -> None:
    brief, plan, script = _built()
    extra = {**script, "beats": [*script["beats"], dict(script["beats"][0])]}
    assert "beat_inventory" in {
        i["code"] for i in editorial.validate(extra, brief, plan)["findings"]
    }
    swapped = {**script, "beats": [script["beats"][1], script["beats"][0], script["beats"][2]]}
    assert "beat_inventory" in {
        i["code"] for i in editorial.validate(swapped, brief, plan)["findings"]
    }


def test_validator_rejects_question_glue_outside_the_closing_slot() -> None:
    brief, plan, script = _built()
    script["beats"][0]["segments"].append({"text": "Why?", "kind": "glue"})
    report = editorial.validate(script, brief, plan)
    assert "glue_misplaced" in {item["code"] for item in report["findings"]}


def test_failed_validation_report_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*_args: object, **_kwargs: object) -> dict[str, object]:
        return {"passed": False, "findings": []}

    monkeypatch.setattr(editorial, "validate", failing)
    with pytest.raises(chapter_hybrid.HybridStop):
        chapter_hybrid.narration_script(_brief(), "So how do you keep it?")


def _hybrid_run(tmp_path, monkeypatch, loop_question):  # type: ignore[no-untyped-def]
    """Drive the real hybrid evaluator to adaptation; return (summary, adaptation requests)."""
    import json
    from unittest.mock import Mock

    from public_book_fixture_support import (
        _hybrid_creative_output,
        _injected_hybrid_response,
        _selected_hybrid_source,
    )

    from clipper.books.orchestrator import BookOrchestrator

    runner, selected, section = _selected_hybrid_source(tmp_path, paragraphs=48)
    monkeypatch.setattr(BookOrchestrator, "mine_candidate", Mock(side_effect=AssertionError))
    adaptation_requests: list[dict[str, object]] = []

    def producer(kind: str):  # type: ignore[no-untyped-def]
        def run(req: dict[str, object]) -> str:
            if kind in {"argument", "audit", "reconcile"}:
                return _injected_hybrid_response(kind, req)
            if kind == "adaptation":
                adaptation_requests.append(req)
            return _hybrid_creative_output(kind, req)

        return run

    plan = chapter.ChapterPlan(brief_cpu=True, adaptation_cpu=True, script_cpu=True)
    args = {
        "plan": plan,
        "argument_completion": producer("argument"),
        "audit_completion": producer("audit"),
        "reconcile_completion": producer("reconcile"),
        "adaptation_completion": producer("adaptation"),
        "script_completion": producer("chapter_script"),
        "script_only": True,
        "token_counter": lambda _messages: 1200,
    }
    waiting = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    base = runner.root / "book-candidates"
    ledger = json.loads(
        next((base / "chapter-evaluations").glob("*/source-ledger.json")).read_bytes()
    )
    brief = json.loads(next((base / "hybrid_reconcile").glob("*/validated.json")).read_bytes())[
        "payload"
    ]
    review: dict[str, object] = {
        "schema": chapter_hybrid.REVIEW_SCHEMA,
        "brief_sha256": brief["brief_sha256"],
        "brief_artifact_identity": waiting["brief_identity"],
        "reviewer": "Synthetic test human",
        "unit_decisions": [
            {"id": entry["id"], "review": "accept", "reason": "Original source considered"}
            for entry in ledger["entries"]
        ],
        "beat_decisions": [
            {"beat_id": b["beat_id"], "review": "support_attested", "reason": "Synthetic check"}
            for b in brief["beats"]
        ],
    }
    if loop_question is not None:
        review["loop_question"] = loop_question
    review_file = tmp_path / "review.json"
    review_file.write_text(json.dumps(review), encoding="utf-8")
    summary = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        review_file=review_file,
        expected_brief_identity=waiting["brief_identity"],
        **args,
    )
    return summary, adaptation_requests


def test_hybrid_route_without_a_reviewed_question_skips_and_says_so(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    summary, requests = _hybrid_run(tmp_path, monkeypatch, None)
    assert summary["narration_status"] == "SKIPPED_NO_REVIEWED_QUESTION"
    assert requests
    assert '"narration"' not in str(requests[0]["messages"])


def test_hybrid_route_builds_and_consumes_the_narration(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    question = "So what keeps it going?"
    # The synthetic fixture's beats are far shorter than a real chapter's.
    monkeypatch.setattr(editorial, "MIN_BEAT_WORDS", 1)
    monkeypatch.setattr(editorial, "MIN_TOTAL_WORDS", 1)
    monkeypatch.setattr(editorial, "_speakable", lambda _text: True)
    monkeypatch.setattr(editorial, "MAX_GLUE_RATIO", 1.0)
    summary, requests = _hybrid_run(tmp_path, monkeypatch, question)
    assert summary["narration_status"] == "APPLIED"
    assert requests
    assert question in str(requests[0]["messages"])


def test_hybrid_route_rejects_an_over_long_question_before_adaptation(
    tmp_path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(chapter.ChapterReviewPending):
        _hybrid_run(tmp_path, monkeypatch, "x" * 201 + "?")


def test_reviewed_speech_rejects_model_substitution_and_omissions() -> None:
    plan = chapter.ChapterPlan()
    spoken = [
        {"beat_id": "first", "text": "We saw a change. The cause is unknown."},
        {"beat_id": "second", "text": "This still needs an independent test."},
    ]
    first = {"narration": "FROM_REVIEWED_BEATS", "beat_ids": ["first"], "dialogue": []}
    second = {**first, "beat_ids": ["second"]}
    bad = [
        [{**first, "narration": "The cause is proven."}, second],
        [{**first, "dialogue": [{"text": "The cause is proven."}]}, second],
        [second, first],
        [first],
        [first, first],
        [first, second, second],
    ]
    for scenes in bad:
        with pytest.raises(chapter_hybrid.HybridStop):
            chapter_hybrid._assemble_reviewed({"scenes": scenes}, spoken, plan)
    result = chapter_hybrid._assemble_reviewed({"scenes": [first, second]}, spoken, plan)
    assert result["scenes"][0]["narration"] == spoken[0]["text"]
    assert first["narration"] == "FROM_REVIEWED_BEATS"
    assert chapter_hybrid.reviewed_loop_question({"loop_question": "لماذا؟"}) == "لماذا؟"
