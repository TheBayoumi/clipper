"""Synthetic tests for complete contents and scoped normalization."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from test_books_pdf_chapters import (
    CONFIG,
    document,
    page,
    regular_body,
    text_block,
)
from test_books_pdf_complete_evidence import (
    SOURCE_SHA,
    acquire_with_warnings,
    evidence_document,
    extract_selected,
)
from test_books_pdf_warning_inputs import terminal_document

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapters as pdf


def unknown_glyph_page() -> pdf.PageDict:
    return page(
        text_block(
            regular_body(
                text="Synthetic \ufffd glyph.",
            )
        )
    )


def test_full_contents_interval_is_structural_evidence() -> None:
    result = extract_selected()

    assert result.evidence.contents_range_pages == (1, 2)
    assert result.evidence.contents_entry_pages == (2,)
    assert result.evidence.used_pages == frozenset({1, 2, 3, 4, 5, 6})


def test_clean_noncontributing_contents_page_remains_supported() -> None:
    pages, config = evidence_document()

    selected = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        chapter_numbers=(1,),
    )

    complete = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
    )

    assert selected.chapters[0] == complete.chapters[0]
    assert selected.evidence == complete.evidence
    assert selected.evidence.contents_range_pages == (1, 2)
    assert selected.evidence.contents_entry_pages == (2,)


@pytest.mark.parametrize("warned", [(1,), (2,), (1, 2)])
def test_every_configured_contents_page_must_be_clean(
    warned: tuple[int, ...],
) -> None:
    pages, config = evidence_document()

    with pytest.raises(
        pdf.WarnedStructuralPageError,
        match=r"native diagnostics",
    ):
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
            chapter_numbers=(1,),
            warned_pages=warned,
        )


def test_contents_warning_is_rejected_before_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = evidence_document()

    def forbidden_normalization(
        inputs: object,
        **kwargs: object,
    ) -> tuple[pdf.Page, ...]:
        pytest.fail("warned contents must fail before normalization")

    monkeypatch.setattr(
        pdf,
        "normalize_scoped_pages",
        forbidden_normalization,
    )

    with pytest.raises(pdf.WarnedStructuralPageError):
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
            warned_pages=(1,),
        )


def test_acquisition_rejects_warned_noncontributing_contents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"native diagnostics",
    ):
        acquire_with_warnings(tmp_path, monkeypatch, (1,))


@pytest.mark.parametrize(
    "contents_range",
    [
        (),
        (0,),
        (7,),
        (True,),
        (1, 1, 2),
        (2, 1),
        (1, 3),
    ],
)
def test_invalid_contents_interval_evidence_is_rejected(
    contents_range: tuple[int, ...],
) -> None:
    original = extract_selected()

    changed = replace(
        original,
        evidence=replace(
            original.evidence,
            contents_range_pages=contents_range,
        ),
    )

    with pytest.raises(pdf.ExtractionError):
        pdf.validate_extraction_evidence(
            changed,
            page_count=6,
        )


def test_contents_entries_must_belong_to_contents_interval() -> None:
    original = extract_selected()

    changed = replace(
        original,
        evidence=replace(
            original.evidence,
            contents_range_pages=(1,),
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"entry evidence lies outside configured interval",
    ):
        pdf.validate_extraction_evidence(
            changed,
            page_count=6,
        )


def test_chapter_cannot_overlap_noncontributing_contents_page() -> None:
    original = extract_selected()

    changed = replace(
        original,
        evidence=replace(
            original.evidence,
            contents_range_pages=(1, 2, 3),
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"range is invalid or overlapping",
    ):
        pdf.validate_extraction_evidence(
            changed,
            page_count=6,
        )


def test_contents_interval_participates_in_fingerprint() -> None:
    original = extract_selected()

    changed = replace(
        original,
        evidence=replace(
            original.evidence,
            contents_range_pages=(2,),
        ),
    )

    assert changed.chapters == original.chapters
    assert changed.fingerprint != original.fingerprint


def test_warned_explicitly_excluded_page_gets_empty_placeholder() -> None:
    pages: list[pdf.PageDict] = list(document())
    pages.append(unknown_glyph_page())

    normalized = pdf.normalize_scoped_pages(
        pages,
        config=CONFIG,
        warned_pages=(5,),
    )

    assert len(normalized) == 5

    placeholder = normalized[4]

    assert placeholder.number == 5
    assert placeholder.width == pages[4]["width"]
    assert placeholder.height == pages[4]["height"]
    assert placeholder.lines == ()
    assert placeholder.images == ()


def test_warned_offmap_unknown_glyph_does_not_reject_valid_chapter() -> None:
    baseline = pdf.extract_chapters(
        document(),
        source_sha256=SOURCE_SHA,
        config=CONFIG,
        chapter_numbers=(1,),
    )

    pages: list[pdf.PageDict] = list(document())
    pages.append(unknown_glyph_page())

    actual = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=CONFIG,
        chapter_numbers=(1,),
        warned_pages=(5,),
    )

    assert actual.chapters == baseline.chapters
    assert actual.body_size == baseline.body_size
    assert actual.evidence == baseline.evidence


def test_unwarned_offmap_unknown_glyph_still_fails_closed() -> None:
    pages: list[pdf.PageDict] = list(document())
    pages.append(unknown_glyph_page())

    with pytest.raises(pdf.ExtractionError):
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=CONFIG,
        )


def test_inferred_boundary_does_not_skip_warned_pages() -> None:
    pages, config = terminal_document()
    pages.append(unknown_glyph_page())

    with pytest.raises(pdf.ExtractionError):
        pdf.normalize_scoped_pages(
            pages,
            config=config,
            warned_pages=(6,),
        )


def test_warned_page_inside_explicit_body_range_is_not_skipped() -> None:
    pages: list[pdf.PageDict] = list(document())
    pages[2] = unknown_glyph_page()

    with pytest.raises(pdf.ExtractionError):
        pdf.normalize_scoped_pages(
            pages,
            config=CONFIG,
            warned_pages=(3,),
        )


def test_placeholder_dimensions_remain_strictly_validated() -> None:
    pages: list[pdf.PageDict] = list(document())

    pages.append(
        {
            "width": -1,
            "height": 800.0,
            "blocks": [],
        }
    )

    with pytest.raises(pdf.ExtractionError):
        pdf.normalize_scoped_pages(
            pages,
            config=CONFIG,
            warned_pages=(5,),
        )


def test_warning_free_normalization_remains_identical() -> None:
    pages = document()

    assert pdf.normalize_scoped_pages(
        pages,
        config=CONFIG,
        warned_pages=(),
    ) == pdf.normalize_pages(pages)
