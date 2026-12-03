"""Regression tests for terminal evidence and warned-page input isolation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest
from test_books_pdf_chapters import (
    BODY,
    CONFIG,
    document,
    page,
    regular_body,
    text_block,
    text_line,
)
from test_books_pdf_complete_evidence import SOURCE_SHA

from clipper.books import pdf_chapters as pdf


def terminal_document() -> tuple[list[pdf.PageDict], pdf.LayoutConfig]:
    pages: list[pdf.PageDict] = list(document())

    pages.append(
        page(
            text_block(
                text_line(
                    "Notes",
                    y=90.0,
                    size=BODY * 1.4,
                    centered=True,
                    bold=True,
                ),
                regular_body(
                    y=180.0,
                    text="Synthetic terminal material.",
                ),
            )
        )
    )

    config = replace(
        CONFIG,
        body_end_page_exclusive=None,
    )

    return pages, config


def test_inferred_terminal_boundary_participates_in_evidence() -> None:
    pages, config = terminal_document()

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        chapter_numbers=(1,),
    )

    assert result.evidence.terminal_boundary_page == 5
    assert 5 in result.evidence.used_pages

    assert result.evidence.chapter_ranges[-1].last_page == 4

    assert (
        pdf.validate_extraction_evidence(
            result,
            page_count=len(pages),
        )
        == result.evidence.used_pages
    )


def test_warned_terminal_boundary_is_rejected_for_selected_subset() -> None:
    pages, config = terminal_document()

    with pytest.raises(
        pdf.WarnedStructuralPageError,
        match=r"native diagnostics",
    ):
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
            chapter_numbers=(1,),
            warned_pages=(5,),
        )


def test_explicit_boundary_does_not_claim_terminal_heading_evidence() -> None:
    pages, _ = terminal_document()

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=CONFIG,
        chapter_numbers=(1,),
        warned_pages=(5,),
    )

    assert result.evidence.terminal_boundary_page is None
    assert 5 not in result.evidence.used_pages


def test_warned_offmap_page_is_not_a_typography_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = terminal_document()

    pages.append(
        page(
            text_block(
                text_line(
                    "Synthetic oversized text " * 100,
                    size=BODY * 2.0,
                )
            )
        )
    )

    original = pdf.estimate_body_size
    observed: list[int] = []

    def estimate(inputs: Sequence[pdf.Page]) -> float:
        observed.extend(item.number for item in inputs)
        return original(inputs)

    monkeypatch.setattr(pdf, "estimate_body_size", estimate)

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        chapter_numbers=(1,),
        warned_pages=(6,),
    )

    assert observed == [2, 3, 4, 5]
    assert result.evidence.terminal_boundary_page == 5
    assert 6 not in result.evidence.used_pages


def test_warned_offmap_page_is_not_a_lexical_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = terminal_document()

    pages.append(page(text_block(regular_body(text="Synthetic lexical evidence."))))

    original = pdf.build_lexicon
    observed: list[int] = []

    def build(inputs: Sequence[pdf.Page]) -> pdf.HyphenLexicon:
        observed.extend(item.number for item in inputs)
        return original(inputs)

    monkeypatch.setattr(pdf, "build_lexicon", build)

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        chapter_numbers=(1,),
        warned_pages=(6,),
    )

    assert observed == [1, 2, 3, 4, 5]
    assert result.evidence.terminal_boundary_page == 5


def test_clean_offmap_inputs_preserve_existing_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = terminal_document()

    pages.append(page(text_block(regular_body(text="Synthetic additional material."))))

    original = pdf.build_lexicon
    observed: list[int] = []

    def build(inputs: Sequence[pdf.Page]) -> pdf.HyphenLexicon:
        observed.extend(item.number for item in inputs)
        return original(inputs)

    monkeypatch.setattr(pdf, "build_lexicon", build)

    pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        chapter_numbers=(1,),
    )

    assert observed == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize(
    "boundary",
    [0, 3, 4, 6, True],
)
def test_invalid_terminal_evidence_is_rejected(
    boundary: int,
) -> None:
    pages, config = terminal_document()

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        chapter_numbers=(1,),
    )

    changed = replace(
        result,
        evidence=replace(
            result.evidence,
            terminal_boundary_page=boundary,
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"terminal boundary evidence is invalid",
    ):
        pdf.validate_extraction_evidence(
            changed,
            page_count=len(pages),
        )


@pytest.mark.parametrize(
    "warned",
    [
        (0,),
        (6,),
        (True,),
        (2, 2),
        (3, 2),
    ],
)
def test_malformed_warning_inventory_is_rejected(
    warned: tuple[int, ...],
) -> None:
    pages, config = terminal_document()

    with pytest.raises(
        pdf.ExtractionError,
        match=r"warning page inventory",
    ):
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
            warned_pages=warned,
        )


def test_empty_warning_inventory_preserves_clean_extraction() -> None:
    pages, config = terminal_document()

    first = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        chapter_numbers=(1,),
    )

    second = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        chapter_numbers=(1,),
        warned_pages=(),
    )

    assert first == second
    assert first.fingerprint == second.fingerprint
