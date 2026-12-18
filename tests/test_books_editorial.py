import json

import pytest

from clipper.books import editorial as ed

LONG = (
    "The team had endured nearly one hundred years of mediocrity before it changed. "
    "A manufacturer refused to sell bikes to the riders because it feared for its sales. "
    "Then a coach arrived with a plan of small improvements in everything the team did. "
    "Each rider gained a little speed from the seats, the tires and the heated shorts. "
    "The results arrived faster than anyone expected when the small gains accumulated. "
    "Nobody watching from outside could see the work that had been stored up first."
)


def _brief(loop_ending: bool = True) -> dict[str, object]:
    return {
        "brief_sha256": "a" * 64,
        "beats": [
            {
                "beat_id": "beat-001",
                "narrative_role": "setup",
                "loop_ending": False,
                "spans": [{"id": "s0001", "quote": LONG}],
            },
            {
                "beat_id": "beat-002",
                "narrative_role": "lesson",
                "loop_ending": False,
                "spans": [{"id": "s0002", "quote": LONG}],
            },
            {
                "beat_id": "beat-003",
                "narrative_role": "setup",
                "loop_ending": loop_ending,
                "spans": [{"id": "s0003", "quote": LONG}],
            },
        ],
    }


def _plan(brief: dict[str, object] | None = None) -> dict[str, object]:
    return ed.plan(brief or _brief(), loop_question="So how do you keep the good habit?")


def test_plan_assigns_functions_spans_and_budgets() -> None:
    plan = _plan()
    beats = plan["beats"]
    assert [beat["function"] for beat in beats] == ["hook", "lesson", "payoff"]
    assert [beat["span_ids"] for beat in beats] == [["s0001"], ["s0002"], ["s0003"]]
    assert all(ed.BUDGET_FLOOR <= beat["word_budget"] <= ed.MAX_BEAT_WORDS for beat in beats)
    assert beats[0]["word_budget"] >= ed.HOOK_BUDGET
    assert plan["loop_question"].endswith("?")


def test_plan_rejects_a_statement_loop_question() -> None:
    with pytest.raises(ed.EditorialStop):
        ed.plan(_brief(), loop_question="no question here")


def test_plan_rejects_a_brief_without_beats() -> None:
    with pytest.raises(ed.EditorialStop):
        ed.plan({"beats": []}, loop_question="Why?")


def test_plan_rejects_an_out_of_range_budget() -> None:
    with pytest.raises(ed.EditorialStop):
        ed.plan(_brief(), loop_question="Why?", total_words=50)


def test_extractive_script_is_source_bound_and_passes() -> None:
    brief = _brief()
    plan = _plan(brief)
    script = ed.extractive(brief, plan)
    report = ed.validate(script, brief, plan)
    assert report["findings"] == []
    assert report["passed"] is True
    assert report["glue_ratio"] <= ed.MAX_GLUE_RATIO
    assert script["brief_sha256"] == "a" * 64
    assert script["word_count"] == report["word_count"]
    for beat in script["beats"]:
        for sentence in beat["segments"]:
            if sentence["kind"] == "source":
                assert ed._normalise(sentence["text"]) in ed._normalise(LONG)


def test_extractive_hook_opens_on_the_stake() -> None:
    brief = _brief()
    script = ed.extractive(brief, _plan(brief))
    first = script["beats"][0]["segments"][0]
    assert first["kind"] == "source"
    assert "refused" in first["text"] or "mediocrity" in first["text"]


def test_extractive_payoff_ends_on_the_question() -> None:
    brief = _brief()
    script = ed.extractive(brief, _plan(brief))
    last = script["beats"][-1]["segments"][-1]
    assert last["kind"] == "glue"
    assert last["text"].endswith("?")


def test_validate_flags_a_fabricated_sentence() -> None:
    brief = _brief()
    plan = _plan(brief)
    script = ed.extractive(brief, plan)
    script["beats"][0]["segments"].append(
        {"text": "The coach was secretly a genius.", "kind": "source", "span_id": "s0001"}
    )
    report = ed.validate(script, brief, plan)
    codes = [finding["code"] for finding in report["findings"]]
    assert "source_unbound" in codes
    assert report["passed"] is False


def test_validate_flags_a_span_from_another_beat() -> None:
    brief = _brief()
    plan = _plan(brief)
    script = ed.extractive(brief, plan)
    script["beats"][0]["segments"].append(
        {"text": LONG.split(".")[0] + ".", "kind": "source", "span_id": "s0003"}
    )
    report = ed.validate(script, brief, plan)
    assert any(finding["code"] == "span_not_own" for finding in report["findings"])


def test_validate_flags_a_missing_beat_and_a_closed_loop() -> None:
    brief = _brief(loop_ending=False)
    plan = _plan(brief)
    script = ed.extractive(brief, plan)
    script["beats"][-1]["segments"][-1] = {
        "text": LONG.split(".")[0] + ".",
        "kind": "source",
        "span_id": "s0003",
    }
    script["beats"] = script["beats"][:-1]
    report = ed.validate(script, brief, plan)
    codes = [finding["code"] for finding in report["findings"]]
    assert "beat_missing" in codes


def test_validate_flags_a_loop_that_does_not_ask() -> None:
    brief = _brief()
    plan = _plan(brief)
    script = ed.extractive(brief, plan)
    script["beats"][-1]["segments"][-1] = {"text": "That is the end.", "kind": "glue"}
    report = ed.validate(script, brief, plan)
    codes = [finding["code"] for finding in report["findings"]]
    assert "loop_not_closed" in codes
    assert "glue_not_question" in codes


def test_validate_flags_glue_over_budget_and_short_beats() -> None:
    brief = _brief()
    plan = _plan(brief)
    script = ed.extractive(brief, plan)
    script["beats"][0]["segments"] = [{"text": "Short.", "kind": "source", "span_id": "s0001"}]
    script["beats"][1]["segments"] = [
        {"text": f"Why does this matter so much to everyone here, number {index}?", "kind": "glue"}
        for index in range(30)
    ]
    report = ed.validate(script, brief, plan)
    codes = [finding["code"] for finding in report["findings"]]
    assert "beat_too_short" in codes
    assert "beat_too_long" in codes
    assert "glue_over_budget" in codes


def test_validate_rejects_an_unknown_sentence_kind() -> None:
    brief = _brief()
    plan = _plan(brief)
    script = ed.extractive(brief, plan)
    script["beats"][1]["segments"][0] = {"text": "Fine text here.", "kind": "model"}
    report = ed.validate(script, brief, plan)
    assert any(finding["code"] == "sentence_kind" for finding in report["findings"])


def test_validate_requires_the_chapter_to_open_on_source() -> None:
    brief = _brief()
    plan = _plan(brief)
    script = ed.extractive(brief, plan)
    script["beats"][0]["segments"][0] = {"text": "Welcome back to the show.", "kind": "glue"}
    report = ed.validate(script, brief, plan)
    assert any(finding["code"] == "hook_not_source" for finding in report["findings"])


def test_render_writes_one_paragraph_per_beat() -> None:
    brief = _brief()
    script = ed.extractive(brief, _plan(brief))
    text = ed.render(script)
    assert text.count("\n\n") == 2
    assert text.endswith("?\n")


def test_validate_requires_a_plan() -> None:
    brief = _brief()
    script = ed.extractive(brief, _plan(brief))
    with pytest.raises(ed.EditorialStop):
        ed.validate(script, brief, {"beats": []})


def test_extractive_rejects_a_plan_naming_an_unknown_beat() -> None:
    brief = _brief()
    plan = _plan(brief)
    plan["beats"][0]["beat_id"] = "beat-999"
    with pytest.raises(ed.EditorialStop):
        ed.extractive(brief, plan)


def test_report_is_json_serialisable() -> None:
    brief = _brief()
    plan = _plan(brief)
    report = ed.validate(ed.extractive(brief, plan), brief, plan)
    assert json.loads(json.dumps(report))["passed"] is True


HUGE = " ".join(
    ["The team measured one more detail of the ride before it changed anything at all."] * 14
)


def test_extractive_cuts_a_paragraph_that_cannot_fit_a_beat() -> None:
    brief = _brief()
    brief["beats"][-1]["spans"] = [{"id": "s0003", "quote": HUGE}]  # type: ignore[index]
    plan = _plan(brief)
    script = ed.extractive(brief, plan)
    report = ed.validate(script, brief, plan)
    beat = script["beats"][-1]
    assert beat["segments"][-1]["kind"] == "glue"
    assert beat["segments"][-1]["text"].endswith("?")
    words = sum(len(item["text"].split()) for item in beat["segments"])
    assert words <= ed.MAX_BEAT_WORDS
    assert "beat_too_long" not in [finding["code"] for finding in report["findings"]]


def test_shares_and_spoken_paragraphs_never_overrun_chapter_budget():
    brief = {
        "beats": [
            {"beat_id": f"beat-{i:03}", "spans": [{"id": str(i), "quote": LONG * 2}]}
            for i in range(13)
        ]
    }
    plan = ed.plan(brief, loop_question="Which choices would you change?")
    assert sum(row["word_budget"] for row in plan["beats"]) <= 900
    script = ed.extractive(brief, plan)
    assert ed.validate(script, brief, plan)["passed"]
    assert script["word_count"] <= 900
    for beat in script["beats"]:
        beat["segments"].insert(0, beat["segments"][0])
    result = ed.validate(script, brief, plan)
    assert {"beat_over_budget", "chapter_over_budget"} <= {r["code"] for r in result["findings"]}


def test_statement_rewrite_does_not_invent_an_ending():
    brief = _brief()
    plan = ed.plan(brief, loop_question=None)
    script = ed.extractive(brief, plan)
    assert ed.validate(script, brief, plan)["passed"]
    assert all(s["kind"] == "source" for b in script["beats"] for s in b["segments"])


def test_unsplittable_paragraph_or_impossible_budget_fails_closed():
    brief = _brief()
    plan = _plan(brief)
    brief["beats"][0]["spans"][0]["quote"] = "single " * 200
    with pytest.raises(ed.EditorialStop):
        ed.extractive(brief, plan)
    brief["beats"] *= 11
    with pytest.raises(ed.EditorialStop, match="cannot fit"):
        ed.plan(brief, loop_question=None)


@pytest.mark.parametrize(
    "beat",
    [
        None,
        {},
        {"beat_id": "a", "spans": []},
        {"beat_id": "a", "spans": [None]},
        {"beat_id": "a", "spans": [{"id": "q", "quote": " "}]},
    ],
)
def test_malformed_evidence_cannot_be_planned(beat):
    with pytest.raises(ed.EditorialStop):
        ed.plan({"beats": [beat]}, loop_question=None)


@pytest.mark.parametrize("plan", [{}, {"beats": [None]}, {"beats": [{"beat_id": "unrelated"}]}])
def test_unbound_plan_cannot_generate_or_validate_a_script(plan):
    with pytest.raises(ed.EditorialStop):
        ed.extractive(_brief(), plan)
    with pytest.raises(ed.EditorialStop):
        ed.validate({"beats": []}, _brief(), plan)


def test_spoken_segments_require_well_formed_beats():
    for script in ({}, {"beats": [None]}):
        with pytest.raises(ed.EditorialStop):
            ed._spoken(script)
    with pytest.raises(ed.EditorialStop):
        ed.validate({}, _brief(), _plan())


def test_narration_candidates_keep_source_prose_and_drop_equations():
    brief = _brief()
    del brief["brief_sha256"]
    assert _plan(brief)["brief_sha256"] == ed._sha256(brief)
    assert ed._clean("* " + LONG) == LONG
    assert not ed._speakable("short heading")
    assert not ed._speakable("Here is an equation for the daily cost = extra time")
    assert ed._trim_lead("However, " + LONG) == LONG
    assert ed._trim_lead("However, the team") == "However, the team"
    for role in ("hook", "lesson", "payoff"):
        rows = ed._sentence_candidates(brief["beats"][0], role)
        assert len(rows) > 1
        assert all(row["text"] in LONG and row["span_id"] == "s0001" for row in rows)
        assert (
            rows[0]["priority"] >= rows[-1]["priority"]
            if role != "payoff"
            else rows[0]["priority"] < rows[-1]["priority"]
        )
