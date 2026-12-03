"""Synthetic qualification of complete PDF structural warning evidence."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
from test_books_pdf_chapters import (
    CONFIG,
    contents,
    divider_page,
    document,
    page,
    text_block,
    text_line,
)

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapters as pdf

RAW = b"%PDF-1.7\nsynthetic structural evidence\n"
SOURCE_SHA = hashlib.sha256(RAW).hexdigest()


def evidence_document() -> tuple[
    list[pdf.PageDict],
    pdf.LayoutConfig,
]:
    pages: list[pdf.PageDict] = list(document())

    # Physical page 1 contributes no entries.
    pages.insert(
        0,
        page(text_block(text_line("Synthetic contents cover"))),
    )

    # Page 2 now contains the existing numbered TOC entries.
    #
    # Chapter 1: page 3
    # Chapter 2: page 4
    # Excluded divider: page 5
    # Chapter 3: page 6
    pages.insert(4, divider_page())

    config = replace(
        CONFIG,
        contents_start_page=1,
        contents_end_page=2,
        body_end_page_exclusive=7,
    )

    return pages, config


def extract_selected() -> pdf.ExtractionResult:
    pages, config = evidence_document()

    return pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        chapter_numbers=(1,),
    )


def acquire_with_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    warned: tuple[int, ...],
) -> pdf_acquisition.AcquiredPrivatePDF:
    pages, config = evidence_document()

    candidate = pdf_acquisition.PrivatePDFCandidate(
        book_id="synthetic-evidence",
        title="Synthetic Book",
        author="Synthetic Author",
        edition_identity="synthetic-edition",
        expected_sha256=SOURCE_SHA,
        expected_bytes=len(RAW),
        expected_pages=len(pages),
    )

    source = tmp_path / "synthetic.pdf"
    source.write_bytes(RAW)

    def native_boundary(
        raw: bytes,
        *,
        expected_pages: int,
    ) -> tuple[
        tuple[pdf.PageDict, ...],
        tuple[int, ...],
    ]:
        assert raw == RAW
        assert expected_pages == len(pages)

        return tuple(pages), warned

    monkeypatch.setattr(
        pdf_acquisition,
        "_page_dictionaries_with_diagnostics",
        native_boundary,
    )

    return pdf_acquisition.acquire_private_pdf(
        source,
        candidate,
        config=config,
        chapter_numbers=(1,),
    )


def test_evidence_contains_full_map_despite_chapter_selection() -> None:
    result = extract_selected()

    assert [chapter.number for chapter in result.chapters] == [1]

    assert result.evidence.contents_entry_pages == (2,)

    assert result.evidence.contents_range_pages == (1, 2)

    assert result.evidence.chapter_ranges == (
        pdf.ChapterMapEvidence(1, 3, 3),
        pdf.ChapterMapEvidence(2, 4, 4, (5,)),
        pdf.ChapterMapEvidence(3, 6, 6),
    )

    assert result.evidence.used_pages == frozenset({1, 2, 3, 4, 5, 6})


def test_evidence_does_not_change_selected_chapter_content() -> None:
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


def test_contributing_contents_pages_are_recorded_exactly() -> None:
    raw = [
        contents(((1, "Copper Gardens"),)),
        page(text_block(text_line("Synthetic part divider"))),
        contents(
            (
                (2, "Silver Rivers"),
                (3, "Golden Towers"),
            )
        ),
        *document()[1:],
    ]

    config = pdf.LayoutConfig(
        contents_start_page=1,
        contents_end_page=3,
        body_end_page_exclusive=7,
    )

    normalized = pdf.normalize_pages(raw)

    titles, contributing = pdf._parse_contents_with_evidence(
        normalized,
        config,
    )

    assert [title.number for title in titles] == [1, 2, 3]
    assert contributing == (1, 3)


@pytest.mark.parametrize(
    "warned",
    [
        (2,),
        (3,),
        (4,),
        (5,),
        (6,),
        (1, 4),
    ],
    ids=[
        "contributing-contents",
        "selected-chapter",
        "unselected-chapter",
        "unselected-excluded-divider",
        "later-unselected-chapter",
        "mixed-used-and-unused",
    ],
)
def test_warning_on_any_structural_evidence_page_fails(
    warned: tuple[int, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"native diagnostics",
    ):
        acquire_with_warnings(
            tmp_path,
            monkeypatch,
            warned,
        )


def test_warning_on_noncontributing_contents_page_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"native diagnostics",
    ):
        acquire_with_warnings(
            tmp_path,
            monkeypatch,
            (1,),
        )


def test_clean_structural_inventory_is_accepted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_with_warnings(
        tmp_path,
        monkeypatch,
        (),
    )

    assert acquired.native_warning_pages == ()
    assert acquired.fingerprint == acquired.provenance.fingerprint


def test_evidence_participates_in_extraction_fingerprint() -> None:
    original = extract_selected()

    changed = replace(
        original,
        evidence=replace(
            original.evidence,
            contents_entry_pages=(1, 2),
        ),
    )

    assert changed.chapters == original.chapters
    assert changed.fingerprint != original.fingerprint


@pytest.mark.parametrize(
    "contents_pages",
    [
        (),
        (0,),
        (7,),
        (True,),
        (2, 2),
        (2, 1),
    ],
)
def test_malformed_contents_evidence_is_rejected(
    contents_pages: tuple[int, ...],
) -> None:
    result = extract_selected()

    invalid = replace(
        result,
        evidence=replace(
            result.evidence,
            contents_entry_pages=contents_pages,
        ),
    )

    with pytest.raises(pdf.ExtractionError):
        pdf.validate_extraction_evidence(
            invalid,
            page_count=6,
        )


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param(
            {"chapter_number": 0},
            id="invalid-number",
        ),
        pytest.param(
            {"chapter_number": True},
            id="boolean-number",
        ),
        pytest.param(
            {"first_page": 2},
            id="overlaps-contents",
        ),
        pytest.param(
            {"last_page": 7},
            id="outside-document",
        ),
        pytest.param(
            {"last_page": 2},
            id="inverted-range",
        ),
        pytest.param(
            {"excluded_pages": (3,)},
            id="excludes-retained-page",
        ),
        pytest.param(
            {"excluded_pages": (7,)},
            id="excluded-outside-document",
        ),
        pytest.param(
            {"excluded_pages": (4, 5)},
            id="multiple-exclusions",
        ),
    ],
)
def test_malformed_chapter_map_is_rejected(
    changes: dict[str, object],
) -> None:
    result = extract_selected()

    original = result.evidence.chapter_ranges

    # dataclasses.replace accepts runtime-invalid fixture fields.
    invalid_first = replace(
        original[0],
        **changes,
    )

    invalid = replace(
        result,
        evidence=replace(
            result.evidence,
            chapter_ranges=(
                invalid_first,
                *original[1:],
            ),
        ),
    )

    with pytest.raises(pdf.ExtractionError):
        pdf.validate_extraction_evidence(
            invalid,
            page_count=6,
        )


def test_missing_full_chapter_inventory_is_rejected() -> None:
    result = extract_selected()

    invalid = replace(
        result,
        evidence=replace(
            result.evidence,
            chapter_ranges=(),
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"structural evidence is missing",
    ):
        pdf.validate_extraction_evidence(
            invalid,
            page_count=6,
        )


def test_unexplained_gap_in_full_map_is_rejected() -> None:
    result = extract_selected()

    ranges = result.evidence.chapter_ranges

    invalid = replace(
        result,
        evidence=replace(
            result.evidence,
            chapter_ranges=(
                ranges[0],
                replace(
                    ranges[1],
                    first_page=5,
                    last_page=5,
                    excluded_pages=(),
                ),
                ranges[2],
            ),
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"unexplained page gap",
    ):
        pdf.validate_extraction_evidence(
            invalid,
            page_count=6,
        )


def test_selected_chapter_must_match_full_map() -> None:
    result = extract_selected()

    selected = replace(
        result.chapters[0],
        last_page=4,
    )

    invalid = replace(
        result,
        chapters=(selected,),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"disagrees with complete map evidence",
    ):
        pdf.validate_extraction_evidence(
            invalid,
            page_count=6,
        )


def test_selected_chapter_cannot_be_missing_from_map() -> None:
    result = extract_selected()

    invalid = replace(
        result,
        chapters=(
            replace(
                result.chapters[0],
                number=99,
            ),
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"absent or unordered",
    ):
        pdf.validate_extraction_evidence(
            invalid,
            page_count=6,
        )


def test_empty_selection_evidence_is_rejected() -> None:
    result = replace(
        extract_selected(),
        chapters=(),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"no selected chapters",
    ):
        pdf.validate_extraction_evidence(
            result,
            page_count=6,
        )


@pytest.mark.parametrize("page_count", [0, -1, True])
def test_invalid_evidence_page_bound(
    page_count: int,
) -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"invalid extraction evidence page bound",
    ):
        pdf.validate_extraction_evidence(
            extract_selected(),
            page_count=page_count,
        )
