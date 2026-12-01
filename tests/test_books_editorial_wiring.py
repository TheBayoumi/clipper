"""The rewrite stage as the chapter pipeline uses it: reviewed question in, script out."""

from __future__ import annotations

import pytest

from clipper.books import chapter, chapter_hybrid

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


def test_pipeline_skips_the_stage_without_a_reviewed_question() -> None:
    assert chapter._narration_script({}, _brief()) is None


def test_pipeline_skips_the_stage_without_spans() -> None:
    assert chapter._narration_script({"loop_question": "Why?"}, _brief(spans=False)) is None


def test_pipeline_builds_the_script_from_a_reviewed_question() -> None:
    result = chapter._narration_script({"loop_question": "Why does it last?"}, _brief())
    assert result is not None
    assert result["report"]["word_count"] > 0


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
