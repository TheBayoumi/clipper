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
