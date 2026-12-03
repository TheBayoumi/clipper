# FILE: tests/test_books_pdf_openings_review7.py
# ADD new file.

"""Regression tests for distant folios and numeric chapter titles."""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_books_pdf_list_assembly_review5 import (
    BODY,
    CONFIG,
    SOURCE_SHA,
    body_line,
    chapter_page,
    contents_page,
    raw_page,
)
from test_books_pdf_unlisted_openings_review6 import (
    _document,
    _number_row,
    _numbered_opening_page,
    _title_row,
)

from clipper.books import pdf_chapters as pdf


def test_distant_folio_and_heading_are_not_complete_opening_geometry() -> None:
    raw = raw_page(
        [
            _number_row(
                2,
                y=20.0,
            ),
            _title_row(
                "Synthetic Preface Heading",
                y=250.0,
            ),
            body_line(
                "Ordinary introductory material.",
                y=320.0,
            ),
        ]
    )

    page = pdf.normalize_pages([raw])[0]

    assert pdf._separate_opening_rows(
        page.lines[0],
        page.lines[1],
    )

    assert not pdf._has_numbered_opening_geometry(
        page,
        1,
        (page.lines[1],),
        body_size=BODY,
        config=CONFIG,
    )


def test_distant_frontmatter_folio_does_not_reject_public_extraction() -> None:
    preface = raw_page(
        [
            _number_row(
                2,
                y=20.0,
            ),
            _title_row(
                "Synthetic Preface Heading",
                y=250.0,
            ),
            body_line(
                "Ordinary introductory material.",
                y=320.0,
            ),
            body_line(
                "Additional introductory material.",
                y=360.0,
            ),
        ]
    )

    pages = [
        contents_page(),
        preface,
        chapter_page(
            [
                body_line(
                    "Additional synthetic chapter material.",
                    y=200.0,
                ),
            ]
        ),
    ]

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=replace(
            CONFIG,
            body_end_page_exclusive=4,
            expected_chapter_count=1,
        ),
    )

    assert len(result.chapters) == 1
    assert result.chapters[0].first_page == 3
    assert result.evidence.searched_pre_opening_pages == (2,)


def test_nearby_number_and_title_still_establish_opening_geometry() -> None:
    page = pdf.normalize_pages([_numbered_opening_page()])[0]

    assert pdf._has_numbered_opening_geometry(
        page,
        1,
        (page.lines[1],),
        body_size=BODY,
        config=CONFIG,
    )


def test_unlisted_numeric_chapter_title_rejects_public_extraction() -> None:
    pages, config = _document(
        _numbered_opening_page(
            number=2,
            title_lines=("1984",),
        ),
        expected=1,
    )

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
            chapter_numbers=(1,),
        )

    assert str(excinfo.value) == ("complete PDF body opening is absent from contents")


def test_numeric_title_with_additional_title_row_is_not_absorbed() -> None:
    pages, config = _document(
        _numbered_opening_page(
            number=2,
            title_lines=(
                "1984",
                "Silver Rivers",
            ),
        ),
        expected=1,
    )

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
        )

    assert str(excinfo.value) == ("complete PDF body opening is absent from contents")


def test_listed_numeric_title_can_be_extracted() -> None:
    toc = raw_page(
        [
            body_line(
                "1 Copper Gardens",
                y=70.0,
            ),
            body_line(
                "2 1984",
                y=100.0,
            ),
        ]
    )

    pages = [
        toc,
        chapter_page(
            [
                body_line(
                    "Additional synthetic chapter material.",
                    y=200.0,
                )
            ]
        ),
        _numbered_opening_page(
            number=2,
            title_lines=("1984",),
        ),
    ]

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=replace(
            CONFIG,
            body_end_page_exclusive=4,
            expected_chapter_count=2,
        ),
    )

    assert tuple(chapter.number for chapter in result.chapters) == (1, 2)

    assert result.chapters[1].title == "1984"

    assert tuple(block.text for block in result.chapters[1].blocks if block.kind == "h1") == (
        "2",
        "1984",
    )


def test_ordinary_numbered_unlisted_opening_still_rejects() -> None:
    pages, config = _document(
        _numbered_opening_page(
            number=2,
            title_lines=("Silver Rivers",),
        )
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"complete PDF body opening is absent from contents",
    ):
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
        )


def test_numeric_body_line_alone_is_not_unlisted_opening() -> None:
    following = raw_page(
        [
            body_line(
                "1984",
                y=70.0,
            ),
            body_line(
                "Ordinary continuation paragraph.",
                y=110.0,
            ),
        ]
    )

    pages, config = _document(following)

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
    )

    assert len(result.chapters) == 1
    assert result.chapters[0].last_page == 3
