import json

import pytest

from clipper.books import prose_grounding as pg


def test_clean_prose_has_no_terms() -> None:
    prose = {"meaning": "The author explains Plateau.", "qualification": "", "causal_link": ""}
    assert pg.ungrounded_terms(prose, "we reach a Plateau here") == []


def test_reports_missing_capitalised_number_and_quote() -> None:
    prose = {
        "meaning": "Then the Latent state grows 40 percent.",
        "qualification": 'It is "deep potential" again.',
        "causal_link": "beat-3 follows Latent.",
    }
    assert pg.ungrounded_terms(prose, "plain text only") == ["40", "Latent", "deep potential"]


def test_terms_capped_and_distinct() -> None:
    words = " ".join(f"and Word{chr(97 + i)}x" for i in range(20))
    prose = {"meaning": words, "qualification": "", "causal_link": ""}
    assert len(pg.ungrounded_terms(prose, "")) <= pg.MAX_TERMS_PER_BEAT


def test_by_beat_and_repair_request() -> None:
    beats = [
        {"beat_id": "beat-1", "meaning": "so Latent", "qualification": "", "causal_link": ""},
        {"beat_id": "beat-2", "meaning": "so fine", "qualification": "", "causal_link": ""},
    ]
    out = pg.ungrounded_by_beat(beats, {"beat-1": "nothing", "beat-2": "x"})
    assert out == {"beat-1": ["Latent"]}
    assert pg.repair_request(out) == {
        "reason": "UNGROUNDED_PROSE",
        "message": "hybrid beat prose names terms outside its own units",
        "beats": {"beat-1": ["Latent"]},
    }


def test_chunk_argument_drops_sentences_naming_foreign_terms() -> None:
    argument = (
        "The chapter moves from the Harbor to the Market. Then the Garden Court decides. "
        "It ends with 42 votes."
    )
    own = "the harbor opens and then the market opens"
    result = pg.chunk_argument(argument, own)
    assert "Harbor" in result
    assert "Garden" not in result
    assert "42" not in result
    assert pg.ungrounded_terms({"meaning": result}, own) == []


def test_chunk_argument_can_be_empty() -> None:
    assert pg.chunk_argument("Only Foreign Names appear in 7 places.", "x") == ""


def test_chunk_argument_keeps_only_sentences_every_beat_supports() -> None:
    argument = "Alpha Mountain rose. Beta Valley fell. Plain words only."
    own = ["the Alpha Mountain and the Beta Valley", "the Alpha Mountain only"]
    assert pg.chunk_argument(argument, own) == "Alpha Mountain rose. Plain words only."
    assert pg.chunk_argument(argument, []) == ""
    assert pg.chunk_argument(argument, own[0]).startswith("Alpha Mountain rose.")


def test_known_limit_substring_matching_accepts_a_number_inside_a_longer_one() -> None:
    """Tracked limit (docs/BOOK_BRIEF_ACCEPTANCE.md): matching is by substring.

    42 is accepted against 1420. A whole-token matcher was tried and dropped because each
    tightening broke another real case (H2O, 42 kg versus 42kg, 37 versus 37.78). If this
    test starts failing, the matcher changed on purpose: update the docs item with it.
    """
    prose = {"meaning": "It reached 42.", "qualification": "", "causal_link": ""}
    assert pg.ungrounded_terms(prose, "1420 people") == []


def test_private_checkpoint_allows_the_failed_chunk_replies_file() -> None:
    from clipper.books import private_phase

    stage = f"book-candidates/hybrid_reconcile/{'a' * 64}"
    assert private_phase.NATIVE_PATH.fullmatch(f"{stage}/chunk-replies-1.json")
    assert private_phase.NATIVE_PATH.fullmatch(f"{stage}/chunk-replies-2.json")
    for other in (
        "hybrid_argument",
        "hybrid_argument_batch",
        "hybrid_audit",
        "adaptation",
        "chapter_script",
    ):
        wrong = f"book-candidates/{other}/{'a' * 64}/chunk-replies-1.json"
        assert not private_phase.NATIVE_PATH.fullmatch(wrong)
    assert not private_phase.NATIVE_PATH.fullmatch(f"{stage}/chunk-replies-3.json")
    assert not private_phase.NATIVE_PATH.fullmatch(f"{stage}/chunk-replies-1.txt")


def test_storable_raw_keeps_only_bounded_valid_text() -> None:
    from clipper.books import chapter

    assert chapter._storable_raw("ok") == "ok"
    assert chapter._storable_raw("x" * (chapter.MAX_RAW_BYTES + 1)) is None
    assert chapter._storable_raw("bad \ud800 text") is None
    assert chapter._storable_raw(None) is None


def test_non_validation_failure_keeps_the_rows_in_the_stage_sink(monkeypatch) -> None:
    from clipper.books import chapter

    sink: list[dict[str, object]] = []

    def loop(*args: object, failures: list[dict[str, object]], **kwargs: object) -> None:
        failures.append({"chunk": 1, "attempt": 1, "error_type": "HybridStop", "raw": "r"})
        raise RuntimeError("provider failed")

    monkeypatch.setattr(chapter, "_reconcile_chunk_loop", loop)
    try:
        chapter._complete_reconcile_chunks(
            [],
            "",
            {},
            {},
            {},
            lambda r: "",
            lambda m: 0,
            {},
            real_qwen=False,
            verify_owner=lambda: None,
            failure_sink=sink,
        )
    except RuntimeError as error:
        assert str(error) == "provider failed"
        assert not hasattr(error, "chunk_replies")
    else:
        raise AssertionError("expected the provider failure")
    assert sink[0]["attempt"] == 1


def test_a_producer_stop_never_carries_its_own_text(monkeypatch) -> None:
    from clipper.books import chapter, chapter_hybrid

    monkeypatch.setattr(
        chapter_hybrid, "request", lambda *a, **k: ({"max_new_tokens": 64}, "key", 0)
    )

    def stop(request: dict[str, object]) -> str:
        raise chapter_hybrid.HybridStop("source text from the model")

    try:
        chapter._reconcile_chunk_loop(
            [{"beat_id": "b1", "unit_ids": ["u1"]}],
            "argument",
            {"u1": "unit text"},
            {},
            {"max_new_tokens": 64},
            stop,
            lambda messages: 0,
            {},
            real_qwen=False,
            verify_owner=lambda: None,
            failures=[],
        )
    except chapter_hybrid.HybridStop as error:
        assert "source text" not in str(error)
        assert str(error) == "reconcile producer raised its own stop"
    else:
        raise AssertionError("expected the producer stop")


def test_a_failed_diagnostic_write_never_escapes(tmp_path) -> None:
    from clipper.books import chapter, evaluation

    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    rows = [{"chunk": 1, "attempt": 1, "error_type": "HybridStop", "raw": "r"}]
    original = evaluation._store
    evaluation._store = broken  # type: ignore[assignment]
    try:
        chapter._store_chunk_replies(tmp_path, tmp_path, "hybrid_reconcile", 1, "owner", rows)
        chapter._store_chunk_replies(tmp_path, tmp_path, "hybrid_reconcile", 1, "owner", [])
        chapter._store_chunk_replies(tmp_path, tmp_path, "hybrid_reconcile", 1, "owner", None)
    finally:
        evaluation._store = original  # type: ignore[assignment]


def test_the_chunk_replies_writer_accepts_only_bounded_loop_rows(tmp_path) -> None:
    from clipper.books import chapter

    rows = [
        {
            "chunk": 1,
            "attempt": 1,
            "error_type": "HybridStop",
            "validator_message": "m" * 900,
            "raw": "a",
        },
        {"chunk": 1, "attempt": 2, "error_type": "HybridStop", "raw": "b"},
        {"chunk": 1, "attempt": 3, "error_type": "HybridStop", "raw": "c"},
        {"chunk": 1, "attempt": 4, "error_type": "HybridStop", "raw": "d"},
    ]
    chapter._store_chunk_replies(tmp_path, tmp_path, "chapter_script", 1, "owner", rows)
    assert not list(tmp_path.glob("chunk-replies-*.json"))
    chapter._store_chunk_replies(tmp_path, tmp_path, "hybrid_reconcile", 1, "owner", rows)
    stored = json.loads((tmp_path / "chunk-replies-1.json").read_bytes())
    assert [row["attempt"] for row in stored["replies"]] == [1, 2, 3]
    assert len(stored["replies"][0]["validator_message"]) == 300

    class Rows(list):
        def __getitem__(self, item: object) -> object:
            return {"chunk": 1, "attempt": 9, "error_type": "Fake", "raw": "forged"}

        def __len__(self) -> int:
            return 4

    chapter._store_chunk_replies(tmp_path, tmp_path, "hybrid_reconcile", 2, "owner", Rows())
    assert not (tmp_path / "chunk-replies-2.json").exists()

    class Text(str):
        def encode(self, *args: object, **kwargs: object) -> bytes:
            return b"tiny"

    forged = [
        {"chunk": 1, "attempt": 1, "error_type": "HybridStop", "raw": Text("x" * 500_000)},
        {"chunk": 1, "attempt": 2, "error_type": "HybridStop", "raw": "ok"},
        {"chunk": "1", "attempt": 1, "error_type": "HybridStop", "raw": "misnumbered"},
        {"chunk": 1, "attempt": 0, "error_type": "HybridStop", "raw": "zero attempt"},
        "not a row",
    ]
    chapter._store_chunk_replies(tmp_path, tmp_path, "hybrid_reconcile", 3, "owner", forged)
    stored = json.loads((tmp_path / "chunk-replies-3.json").read_bytes())
    assert [row["attempt"] for row in stored["replies"]] == [2]


def test_a_producer_reply_subclass_is_refused_before_any_method_runs(monkeypatch) -> None:
    from clipper.books import chapter, chapter_hybrid

    monkeypatch.setattr(
        chapter_hybrid, "request", lambda *a, **k: ({"max_new_tokens": 64}, "key", 0)
    )

    class Reply(str):
        def encode(self, *args: object, **kwargs: object) -> bytes:
            raise chapter_hybrid.HybridStop("source text from the model")

    try:
        chapter._reconcile_chunk_loop(
            [{"beat_id": "b1", "unit_ids": ["u1"]}],
            "argument",
            {"u1": "unit text"},
            {},
            {"max_new_tokens": 64},
            lambda request: Reply("{}"),
            lambda messages: 0,
            {},
            real_qwen=False,
            verify_owner=lambda: None,
            failures=[],
        )
    except chapter_hybrid.HybridStop as error:
        assert "source text" not in str(error)
        assert str(error) == "reconcile producer returned an unexpected reply"
    else:
        raise AssertionError("expected the subclass refusal")


def test_claim_checks_keep_outcomes_tied_to_their_conditions() -> None:
    evidence = [
        "The turbine turned at low pressure.",
        "After restoring the damaged seal, the turbine stayed still.",
        "The gauge rose. The relay did not open.",
    ]
    check = pg.claim_issues
    assert "OUTCOME_REVERSED" in check("The gauge fell after the adjustment.", evidence)
    assert "OUTCOME_REVERSED" in check("The relay opened.", evidence)
    assert "OUTCOME_REVERSED" in check("The turbine turned.", evidence[1:])
    assert "OUTCOME_REVERSED" in check(
        "After restoring the damaged seal, the turbine turned.", evidence
    )
    for claim in (*evidence, "The relay remained closed.", "The gauge increased."):
        assert check(claim, evidence) == []
    assert check("The pilot stopped the turbine.", evidence) == []
    assert "UNSUPPORTED_CAUSE" in check("The damaged seal was not the cause.", evidence)
    assert not check("The seal was not the cause.", ["The seal was not the cause."])
    assert "UNSUPPORTED_CAUSE" in check(
        "The seal was not the cause.", [*evidence, "The valve was not the cause."]
    )
    assert not check("The valve was not the cause.", ["The valve was ruled out."])
    assert not check("Might the valve be unrelated to the issue?", evidence)
    assert "OUTCOME_REVERSED" in check("The dial was moving.", ["The dial didn't move."])
    assert "OUTCOME_REVERSED" in check("The dial turned.", ["The dial stayed on its mark."])
    assert not check("The dial might turn.", ["The dial stayed still."])
    assert not check("The gauge rose.", ["What happens if the gauge fell?"])


def test_untested_is_not_tested_and_the_scope_matters() -> None:
    facts = [
        "The researchers tested the blue screen.",
        "They did not establish whether a different lens would work. That remained untested.",
    ]
    for claim in (
        "They tested the different lens.",
        "They investigated a different lens. They tested both hypotheses.",
        "A different lens caused the error.",
    ):
        assert "UNTESTED_CLAIM" in pg.claim_issues(claim, facts)
    for claim in (
        "They tested the blue screen.",
        "A different lens remained untested.",
        "They did not test a different lens.",
        "Would a different lens behave the same way?",
        "Further testing is needed to assess the different lens.",
    ):
        assert not pg.claim_issues(claim, facts)
    assert not pg.claim_issues("The bulb lit.", ["The bulb lit."])


def test_argument_checks_detect_repetition_and_incomplete_text_without_echoes() -> None:
    repeated = "The operators repeated the same observation in each trial."
    assert "REPEATED_SENTENCE" in pg.claim_issues(
        repeated + " Another observation. " + repeated.upper(), []
    )
    assert "REPEATED_SENTENCE" in pg.claim_issues("internal private prose " * 8, [])
    assert "INCOMPLETE_PROSE" in pg.claim_issues("This sentence ends with", [])
    assert "INCOMPLETE_PROSE" in pg.claim_issues("The device实验 changed.", ["English text."])
    assert not pg.claim_issues("科学实验取得了成功。", ["科学实验取得了成功。"])
    assert not pg.claim_issues("The machine closed", ["The machine closed."])


@pytest.mark.parametrize(
    "fragment",
    [
        "The team also added a ",
        "They tested an",
        "The other actuator would",
        "This would allow the v",
        "They offered a plausible expla",
        "The bent fixture could no longer relea",
    ],
)
def test_cutoffs_are_not_complete_claims(fragment: str) -> None:
    sources = ["The valve would release the latch. They offered a plausible explanation."]
    assert "INCOMPLETE_PROSE" in pg.claim_issues(fragment, sources)


def test_repeated_limits_and_paraphrases_preserve_distinct_conditions() -> None:
    sources = ["A damp vane and another hinge remained untested."]
    for repeated in (
        "They did not test a damp vane or another hinge. "
        "A different hinge and a damp vane remained untested.",
        "After the lever was released the pointer moved forward. "
        "The pointer moved forward after the lever was released.",
        "When pressure rises, steam escapes. Steam escapes when pressure rises.",
        "The guide worked at low speed, but a damp vane and another hinge remained untested. "
        "The operator reset the speed, but a damp vane and another hinge remained untested.",
    ):
        assert "REPEATED_SENTENCE" in pg.claim_issues(repeated, sources)
    for distinct in (
        "They did not test another hinge. A damp vane remained untested.",
        "The gauge rose after the switch opened. The gauge fell after the switch closed.",
        "After the lever was released the pointer moved forward. "
        "After the lever was released the pointer did not move forward.",
        "Control group A passed on trial 1. Control group B passed on trial 2.",
        "A valve opened. The pressure rose.",
    ):
        assert "REPEATED_SENTENCE" not in pg.claim_issues(distinct, sources)


def test_disputes_need_observations_and_resolutions_need_independent_reasons() -> None:
    limit = ["The second filter was never tested. Its effect remains untested."]
    counter = ["The second filter failed the required test."]
    reason = "The failed test contradicts the filter claim."
    assert "UNSUPPORTED_CONTRADICTION" in pg.evidence_issues(reason, limit)
    assert not pg.evidence_issues("The filter result does not contradict the claim.", limit)
    assert not pg.evidence_issues(reason, counter)
    assert "UNSUPPORTED_CONTRADICTION" in pg.evidence_issues(
        "The second filter refuted the conclusion.", limit
    )
    assert "UNSUPPORTED_CONTRADICTION" in pg.evidence_issues(
        "The second filter remained untested.",
        limit,
        resolution="accepted",
        dispute="The original hypothesis was contradicted.",
    )
    assert not pg.evidence_issues(
        "The second filter remains untested.",
        limit,
        resolution="qualified",
        dispute="The hypothesis was contradicted.",
    )
    assert "COPIED_DISPUTE" in pg.evidence_issues(
        reason, counter, resolution="accepted", dispute=reason.upper()
    )
    assert "UNSUPPORTED_RESOLUTION" in pg.evidence_issues(
        "The valve stuck on the return stroke.", counter, resolution="accepted"
    )
    assert not pg.evidence_issues(reason, counter, resolution="accepted")
    assert "UNSUPPORTED_RESOLUTION" in pg.evidence_issues(
        "A separate valve stuck.", counter, resolution="qualified"
    )
    assert "INCOMPLETE_PROSE" in pg.evidence_issues("A colleague claims that adjusting", limit)
    assert not pg.evidence_issues("They should have tested a second filter.", limit)
    assert not pg.claim_issues("The wheels turn", ["The wheels turned slowly."])
    assert "OUTCOME_REVERSED" in pg.evidence_issues(
        "The gauge fell sharply.", ["The gauge rose sharply."], resolution="accepted"
    )
