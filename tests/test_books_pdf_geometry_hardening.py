"""Synthetic regression tests for PDF geometry hardening."""

from __future__ import annotations

import logging
from dataclasses import replace

import pytest
from test_books_pdf_chapters import (
    BODY,
    CONFIG,
    cluster_span,
    contents,
    divider_page,
    document,
    document_with_divider,
    extract,
    large_initial,
    line,
    mapped_ranges,
    normalized_lines,
    page,
    plain_chapter,
    regular_body,
    repair,
    small_caps_span,
    span,
    text_block,
    text_line,
    wrapped_chapter,
)

from clipper.books import pdf_chapters as pdf


def test_unresolved_candidates_are_private(
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = pdf.UnresolvedHyphenError(("selftesting", "replay", "selftesting"))

    assert error.candidates == ("replay", "selftesting")
    assert error.tokens == error.candidates
    assert str(error) == "unreviewed hyphen candidates: count=2"

    assert "selftesting" not in repr(error)
    assert "replay" not in repr(error)

    logger = logging.getLogger(__name__)

    with caplog.at_level(logging.ERROR):
        try:
            raise error
        except pdf.UnresolvedHyphenError:
            logger.exception("Synthetic extraction failed")

    assert "selftesting" not in caplog.text
    assert "replay" not in caplog.text
    assert "count=2" in caplog.text


def test_empty_private_candidate_inventory() -> None:
    error = pdf.UnresolvedHyphenError(())

    assert error.candidates == ()
    assert str(error) == "unreviewed hyphen candidates: count=0"


# ---------------------------------------------------------------------------
# Divider proof
# ---------------------------------------------------------------------------


def test_strict_divider_preserves_preceding_body_and_summary() -> None:
    pages, config = document_with_divider()

    result = extract(pages, config=config)
    first = result.chapters[0]

    assert first.first_page == first.last_page == 2
    assert first.diagnostics.excluded_pages == (3,)

    assert any(block.kind == "h2" and block.text == "Chapter summary" for block in first.blocks)


@pytest.mark.parametrize(
    "first_size,second_size",
    [
        (BODY * 1.40, BODY * 1.65),
        (BODY * 1.70, BODY * 1.65),
        (BODY * 1.85, BODY * 1.40),
        (BODY * 1.85, BODY * 1.90),
    ],
)
def test_divider_requires_distinct_font_size_evidence(
    first_size: float,
    second_size: float,
) -> None:
    pages, config = document_with_divider(
        divider_page(
            first_size=first_size,
            second_size=second_size,
        )
    )

    first = mapped_ranges(pages, config)[0]

    assert first.last_page == 3
    assert first.excluded_pages == ()


def test_divider_first_line_must_be_bold() -> None:
    raw = page(
        text_block(
            text_line(
                "PART TWO",
                y=90.0,
                size=BODY * 1.85,
                centered=True,
                bold=False,
            ),
            text_line(
                "Gardens and Rivers",
                y=135.0,
                size=BODY * 1.65,
                centered=True,
            ),
        )
    )

    normalized = pdf.normalize_pages([raw])[0]

    assert not pdf._is_part_divider(
        normalized,
        BODY,
        CONFIG,
    )


def test_divider_requires_body_text_on_preceding_page() -> None:
    pages, _ = document_with_divider()

    pages.insert(
        2,
        page(
            text_block(
                text_line(
                    "Closing heading",
                    y=100.0,
                    size=BODY * 1.40,
                    bold=True,
                )
            )
        ),
    )

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    first = mapped_ranges(pages, config)[0]

    assert first.last_page == 4
    assert first.excluded_pages == ()


def test_body_size_numeric_only_text_is_insufficient() -> None:
    normalized = pdf.normalize_pages([page(text_block(text_line("12345")))])[0]

    assert not pdf._has_body_size_text(
        normalized,
        BODY,
        CONFIG,
    )


def test_body_size_alphabetic_text_is_sufficient() -> None:
    normalized = pdf.normalize_pages([page(text_block(regular_body()))])[0]

    assert pdf._has_body_size_text(
        normalized,
        BODY,
        CONFIG,
    )


def test_final_chapter_divider_is_retained_without_next_opening() -> None:
    pages = document()
    pages.append(divider_page())

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    final = mapped_ranges(pages, config)[-1]

    assert final.last_page == 5
    assert final.excluded_pages == ()


def test_divider_nonadjacent_opening_fails_closed() -> None:
    pages, config = document_with_divider()
    normalized = pdf.normalize_pages(pages)

    chapter = replace(
        mapped_ranges(pages, config)[0],
        last_page=3,
        excluded_pages=(),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"adjacent chapter opening",
    ):
        pdf._trim_trailing_divider(
            normalized,
            chapter,
            body_size=BODY,
            config=config,
            next_opening_page=5,
        )


def test_divider_following_opening_cannot_exceed_document() -> None:
    pages = document()
    pages.append(divider_page())

    normalized = pdf.normalize_pages(pages)

    config = replace(
        CONFIG,
        body_end_page_exclusive=6,
    )

    chapter = mapped_ranges(pages, config)[-1]

    with pytest.raises(
        pdf.ExtractionError,
        match=r"outside PDF pages",
    ):
        pdf._trim_trailing_divider(
            normalized,
            chapter,
            body_size=BODY,
            config=config,
            next_opening_page=6,
        )


def test_divider_preceding_page_identity_must_match() -> None:
    pages, config = document_with_divider()
    normalized = list(pdf.normalize_pages(pages))

    chapter = replace(
        mapped_ranges(pages, config)[0],
        last_page=3,
        excluded_pages=(),
    )

    normalized[1] = replace(
        normalized[1],
        number=99,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"preceding page identity",
    ):
        pdf._trim_trailing_divider(
            normalized,
            chapter,
            body_size=BODY,
            config=config,
            next_opening_page=4,
        )


# ---------------------------------------------------------------------------
# Wrapped-title geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "second_y,second_size",
    [
        (105.0, BODY * 1.65),
        (120.0, BODY * 1.65),
        (105.0, BODY * 1.68),
    ],
)
def test_wrapped_title_accepts_coherent_geometry(
    second_y: float,
    second_size: float,
) -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        ("Silver",),
        text_line(
            "Rivers",
            y=second_y,
            size=second_size,
            centered=True,
        ),
        regular_body(y=220.0),
    )

    assert extract(pages).chapters[1].title == "Silver Rivers"


@pytest.mark.parametrize(
    "second_y,second_size",
    [
        (180.0, BODY * 1.65),
        (105.0, BODY * 1.78),
        (105.0, BODY * 1.50),
        (75.0, BODY * 1.65),
    ],
)
def test_wrapped_title_rejects_incoherent_geometry(
    second_y: float,
    second_size: float,
) -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        ("Silver",),
        text_line(
            "Rivers",
            y=second_y,
            size=second_size,
            centered=True,
        ),
        regular_body(y=260.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"complete PDF body opening is absent from contents",
    ):
        extract(pages)


def test_title_lines_cannot_span_physical_pages() -> None:
    pages = pdf.normalize_pages(
        [
            page(text_block(text_line("Silver", size=BODY * 1.65))),
            page(text_block(text_line("Rivers", size=BODY * 1.65))),
        ]
    )

    assert not pdf._adjacent_title_lines(
        pages[0].lines[0],
        pages[1].lines[0],
    )


def test_wrapped_title_preserves_observed_hyphen() -> None:
    pages = document()

    pages[0] = contents(
        (
            (1, "Copper Gardens"),
            (2, "Silver-Rivers"),
            (3, "Golden Towers"),
        )
    )

    pages[2] = wrapped_chapter(
        2,
        ("Silver-", "Rivers"),
        regular_body(y=220.0),
    )

    assert extract(pages).chapters[1].title == "Silver-Rivers"


# ---------------------------------------------------------------------------
# Ordinary paragraph line-end hyphens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "preceding,following,expected",
    [
        ("inter-", "national", "inter-national"),
        ("inter\u2010", "national", "inter\u2010national"),
        ("inter\u2011", "national", "inter\u2011national"),
        ("inter-", "National", "inter- National"),
        ("inter-", " national", "inter- national"),
        ("inter-", "123", "inter- 123"),
        ("ordinary", "words", "ordinary words"),
        ("word\u2014", "word", "word\u2014word"),
    ],
)
def test_hyphen_wrap_rule(
    preceding: str,
    following: str,
    expected: str,
) -> None:
    continuation = normalized_lines(line(span(following)))[0]

    assert pdf._join_paragraph_line(preceding, continuation) == expected


def test_line_end_hyphen_preserved_in_extracted_paragraph() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        regular_body(
            y=150.0,
            text="A synthetic inter-",
        ),
        regular_body(
            y=168.0,
            text="national event takes place.",
        ),
    )

    chapter = extract(pages).chapters[1]

    assert [block.text for block in chapter.blocks if block.kind == "p"] == [
        "A synthetic inter-national event takes place.",
    ]


def test_observed_hyphen_does_not_trigger_missing_hyphen_review() -> None:
    lexicon = pdf.HyphenLexicon(
        words=frozenset({"testing"}),
        hyphenated=frozenset({"self-testing"}),
    )

    assert (
        pdf.hyphen_splits(
            "self-testing",
            prefixes=("self",),
            lexicon=lexicon,
        )
        == ()
    )

    assert pdf.hyphen_splits(
        "selftesting",
        prefixes=("self",),
        lexicon=lexicon,
    ) == ("self-testing",)


def test_empty_paragraph_continuation_fails() -> None:
    original = normalized_lines(text_line("Synthetic continuation"))[0]

    empty = replace(
        original,
        spans=(replace(original.spans[0], text=""),),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"empty PDF paragraph continuation",
    ):
        pdf._join_paragraph_line("word-", empty)


# ---------------------------------------------------------------------------
# Drop-cap single-baseline proof
# ---------------------------------------------------------------------------


def test_drop_cap_accepts_one_continuation_baseline() -> None:
    text, consumed, evidence = repair(
        line(
            large_initial(),
            cluster_span(
                "ARDEN",
                x=77.0,
                width=40.0,
                y=149.0,
                height=14.0,
            ),
            small_caps_span(
                " STONE",
                x=117.0,
                width=35.0,
            ),
        )
    )

    assert text == "GARDEN STONE"
    assert consumed == 1
    assert evidence is not None


def test_drop_cap_rejects_two_baselines_within_initial_band() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"multiple continuation baselines",
    ):
        repair(
            line(large_initial()),
            line(
                cluster_span(
                    "ARDEN",
                    x=77.0,
                    width=40.0,
                    y=140.0,
                    height=14.0,
                )
            ),
            line(
                cluster_span(
                    " stones.",
                    x=117.0,
                    width=55.0,
                    y=151.0,
                    height=14.0,
                )
            ),
        )


@pytest.mark.parametrize(
    "difference,accepted",
    [
        (0.0, True),
        (0.24 * BODY, True),
        (0.25 * BODY, True),
        (0.26 * BODY, False),
    ],
)
def test_drop_cap_baseline_tolerance(
    difference: float,
    accepted: bool,
) -> None:
    spans = normalized_lines(
        line(
            large_initial(),
            cluster_span(
                "ARDEN",
                x=77.0,
                width=35.0,
                y=145.0,
                height=14.0,
            ),
            cluster_span(
                " stones.",
                x=112.0,
                width=50.0,
                y=145.0 + difference,
                height=14.0,
            ),
        )
    )[0].spans

    if accepted:
        pdf._validate_drop_baseline(
            spans,
            spans[0],
            BODY,
        )
    else:
        with pytest.raises(
            pdf.ExtractionError,
            match=r"multiple continuation baselines",
        ):
            pdf._validate_drop_baseline(
                spans,
                spans[0],
                BODY,
            )


def test_drop_cap_requires_visible_continuation_glyphs() -> None:
    spans = normalized_lines(
        line(
            large_initial(),
            cluster_span(
                " ",
                x=77.0,
                width=3.0,
            ),
        )
    )[0].spans

    with pytest.raises(
        pdf.ExtractionError,
        match=r"no visible glyphs",
    ):
        pdf._validate_drop_baseline(
            spans,
            spans[0],
            BODY,
        )
