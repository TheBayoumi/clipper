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
    assert not private_phase.NATIVE_PATH.fullmatch(f"{stage}/chunk-replies-3.json")
    assert not private_phase.NATIVE_PATH.fullmatch(f"{stage}/chunk-replies-1.txt")


def test_storable_raw_keeps_only_bounded_valid_text() -> None:
    from clipper.books import chapter

    assert chapter._storable_raw("ok") == "ok"
    assert chapter._storable_raw("x" * (chapter.MAX_RAW_BYTES + 1)) is None
    assert chapter._storable_raw("bad \ud800 text") is None
    assert chapter._storable_raw(None) is None
