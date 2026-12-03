"""Regression tests for complete body openings missing from contents."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest
from test_books_pdf_complete_evidence import evidence_document
from test_books_pdf_list_assembly_review5 import (
    BODY,
    CONFIG,
    SOURCE_SHA,
    body_line,
    centered_line,
    chapter_page,
    contents_page,
    raw_line,
    raw_page,
)

from clipper.books import pdf_chapters as pdf

OPENING_SIZE = BODY * 1.65


def _number_row(
    number: int,
    *,
    y: float = 35.0,
    size: float = OPENING_SIZE,
    bold: bool = False,
) -> dict[str, object]:
    return centered_line(
        str(number),
        y=y,
        size=size,
        width=20.0,
        bold=bold,
    )


def _title_row(
    text: str,
    *,
    y: float = 80.0,
    bold: bool = False,
) -> dict[str, object]:
    return centered_line(
        text,
        y=y,
        size=OPENING_SIZE,
        bold=bold,
    )


def _numbered_opening_page(
    *,
    number: int = 2,
    title_lines: Sequence[str] = ("Silver Rivers",),
) -> pdf.PageDict:
    lines = [
        _number_row(number),
        *[
            _title_row(
                text,
                y=80.0 + 30.0 * index,
            )
            for index, text in enumerate(title_lines)
        ],
        body_line(
            "Synthetic material on another physical page.",
            y=280.0,
        ),
        body_line(
            "Additional ordinary synthetic paragraph text.",
            y=320.0,
        ),
    ]

    return raw_page(lines)


def _document(
    following: pdf.PageDict,
    *,
    expected: int | None = 1,
) -> tuple[tuple[pdf.PageDict, ...], pdf.LayoutConfig]:
    pages = (
        contents_page(),
        chapter_page(
            [
                body_line(
                    "Additional synthetic first chapter material.",
                    y=200.0,
                ),
            ]
        ),
        following,
    )

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
        expected_chapter_count=expected,
    )

    return pages, config


def _locate(
    following: pdf.PageDict,
    *,
    expected: int | None = 1,
) -> tuple[pdf.ChapterRange, ...]:
    raw_pages, config = _document(
        following,
        expected=expected,
    )

    pages = pdf.normalize_pages(raw_pages)

    titles, _contributing_pages = pdf._parse_contents_with_evidence(
        pages,
        config,
    )

    return pdf.locate_chapters(
        pages,
        titles,
        BODY,
        config,
    )


def test_unlisted_fixture_has_complete_numbered_opening_geometry() -> None:
    raw_pages, config = _document(_numbered_opening_page())

    pages = pdf.normalize_pages(raw_pages)
    page = pages[2]

    assert pdf.NUMBER_LINE.fullmatch(page.lines[0].text) is not None

    assert pdf._opening_line(
        page.lines[0],
        page,
        BODY,
        config,
    )

    assert pdf._opening_line(
        page.lines[1],
        page,
        BODY,
        config,
    )

    title_lines = pdf._collect_title_run(
        page,
        1,
        body_size=BODY,
        config=config,
    )

    assert pdf._join_title_lines(title_lines) == "Silver Rivers"

    assert pdf._has_numbered_opening_geometry(
        page,
        1,
        title_lines,
        body_size=BODY,
        config=config,
    )

    titles, _contributing_pages = pdf._parse_contents_with_evidence(
        pages,
        config,
    )

    assert len(titles) == 1
    assert titles[0].title == "Copper Gardens"


@pytest.mark.parametrize("expected", [None, 1])
@pytest.mark.parametrize("number", [1, 2, 99])
def test_unlisted_complete_opening_is_rejected(
    expected: int | None,
    number: int,
) -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _locate(
            _numbered_opening_page(number=number),
            expected=expected,
        )

    assert str(excinfo.value) == ("complete PDF body opening is absent from contents")

    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


@pytest.mark.parametrize(
    "title_lines",
    [
        ("Silver Rivers",),
        ("Silver", "Rivers"),
        ("Silver", "Quiet", "Rivers"),
    ],
)
def test_complete_unlisted_wrapped_title_is_rejected(
    title_lines: tuple[str, ...],
) -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _locate(
            _numbered_opening_page(
                title_lines=title_lines,
            )
        )

    assert str(excinfo.value) == ("complete PDF body opening is absent from contents")


def test_unlisted_overlong_numbered_opening_is_not_absorbed() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _locate(
            _numbered_opening_page(
                title_lines=(
                    "Silver",
                    "Quiet",
                    "Garden",
                    "Rivers",
                ),
            )
        )

    assert str(excinfo.value) == ("chapter opening title exceeds supported line bound")


def test_complete_unlisted_opening_is_rejected_before_selection() -> None:
    pages, config = _document(_numbered_opening_page())

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
            chapter_numbers=(1,),
        )

    assert str(excinfo.value) == ("complete PDF body opening is absent from contents")


def test_count_pin_cannot_authorize_absorbing_unlisted_opening() -> None:
    pages, config = _document(
        _numbered_opening_page(),
        expected=1,
    )

    # The configured count agrees with the contents count.
    # It must not conceal the extra complete body opening.
    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
            chapter_numbers=(1,),
            warned_pages=(1,),
        )

    assert str(excinfo.value) == ("complete PDF body opening is absent from contents")


def test_unlisted_opening_failure_does_not_disclose_title() -> None:
    private_title = "Synthetic Private River Heading"

    with pytest.raises(pdf.ExtractionError) as excinfo:
        _locate(
            _numbered_opening_page(
                title_lines=(private_title,),
            )
        )

    assert str(excinfo.value) == ("complete PDF body opening is absent from contents")

    assert private_title not in str(excinfo.value)


# Partial typography must not trigger the new rejection.


def test_unknown_title_without_number_is_not_a_complete_opening() -> None:
    following = raw_page(
        [
            _title_row("Silver Rivers"),
            body_line(
                "Ordinary synthetic continuation.",
                y=200.0,
            ),
        ]
    )

    ranges = _locate(following)

    assert len(ranges) == 1
    assert ranges[0].last_page == 3


def test_body_sized_number_is_not_complete_opening_evidence() -> None:
    following = raw_page(
        [
            _number_row(
                2,
                size=BODY,
            ),
            _title_row("Silver Rivers"),
            body_line(
                "Ordinary synthetic continuation.",
                y=200.0,
            ),
        ]
    )

    ranges = _locate(following)

    assert len(ranges) == 1
    assert ranges[0].last_page == 3


def test_bold_title_is_not_complete_opening_evidence() -> None:
    following = raw_page(
        [
            _number_row(2),
            _title_row(
                "Silver Rivers",
                bold=True,
            ),
            body_line(
                "Ordinary synthetic continuation.",
                y=200.0,
            ),
        ]
    )

    ranges = _locate(following)

    assert len(ranges) == 1
    assert ranges[0].last_page == 3


def test_noncentered_title_is_not_complete_opening_evidence() -> None:
    following = raw_page(
        [
            _number_row(2),
            raw_line(
                "Silver Rivers",
                x=60.0,
                y=80.0,
                width=180.0,
                size=OPENING_SIZE,
                height=OPENING_SIZE,
            ),
            body_line(
                "Ordinary synthetic continuation.",
                y=200.0,
            ),
        ]
    )

    ranges = _locate(following)

    assert len(ranges) == 1
    assert ranges[0].last_page == 3


def test_overprinted_unknown_title_is_not_independently_proven() -> None:
    following = raw_page(
        [
            _number_row(
                2,
                y=35.0,
            ),
            _title_row(
                "Silver Rivers",
                y=36.0,
            ),
            body_line(
                "Ordinary synthetic continuation.",
                y=200.0,
            ),
        ]
    )

    # This is a locator-level test. Other paragraph geometry checks
    # may independently reject the overprinted physical lines.
    ranges = _locate(following)

    assert len(ranges) == 1
    assert ranges[0].last_page == 3


def test_numbered_typography_after_body_text_is_not_an_opening() -> None:
    following = raw_page(
        [
            body_line(
                "Ordinary preceding paragraph.",
                y=35.0,
            ),
            _number_row(
                2,
                y=80.0,
            ),
            _title_row(
                "Silver Rivers",
                y=125.0,
            ),
            body_line(
                "Ordinary synthetic continuation.",
                y=200.0,
            ),
        ]
    )

    ranges = _locate(following)

    assert len(ranges) == 1
    assert ranges[0].last_page == 3


def test_overlong_unnumbered_decoration_is_not_an_opening() -> None:
    following = raw_page(
        [
            _title_row(
                text,
                y=80.0 + 30.0 * index,
            )
            for index, text in enumerate(
                (
                    "Silver",
                    "Quiet",
                    "Garden",
                    "Rivers",
                )
            )
        ]
        + [
            body_line(
                "Ordinary synthetic continuation.",
                y=280.0,
            )
        ]
    )

    ranges = _locate(following)

    assert len(ranges) == 1
    assert ranges[0].last_page == 3


# Existing matching and rejection policies remain active.


def test_qualified_prefix_match_retains_existing_error() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _locate(
            _numbered_opening_page(
                number=1,
                title_lines=(
                    "Copper Gardens",
                    "Additional Words",
                ),
            )
        )

    assert str(excinfo.value) == ("chapter opening title only prefix-matches contents")


def test_complete_prefix_with_wrong_ordinal_is_unlisted_opening() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _locate(
            _numbered_opening_page(
                number=2,
                title_lines=(
                    "Copper Gardens",
                    "Additional Words",
                ),
            )
        )

    assert str(excinfo.value) == ("complete PDF body opening is absent from contents")


def test_exact_contents_title_with_wrong_ordinal_still_rejects() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"opening number mismatch",
    ):
        _locate(
            _numbered_opening_page(
                number=2,
                title_lines=("Copper Gardens",),
            )
        )


def test_duplicate_exact_opening_still_rejects() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"opening found more than once",
    ):
        _locate(
            _numbered_opening_page(
                number=1,
                title_lines=("Copper Gardens",),
            )
        )


def test_matching_complete_map_preserves_selected_chapters() -> None:
    pages, config = evidence_document()

    strict = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=replace(
            config,
            expected_chapter_count=None,
        ),
        chapter_numbers=(1, 3),
    )

    pinned = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=replace(
            config,
            expected_chapter_count=3,
        ),
        chapter_numbers=(1, 3),
    )

    assert strict.chapters == pinned.chapters

    assert strict.evidence.chapter_ranges == pinned.evidence.chapter_ranges

    assert len(pinned.evidence.chapter_ranges) == 3

    assert tuple(chapter.number for chapter in pinned.chapters) == (1, 3)


def test_ordinary_continuation_page_remains_part_of_chapter() -> None:
    following = raw_page(
        [
            body_line(
                "Ordinary continuation paragraph.",
                y=70.0,
            ),
            body_line(
                "Additional ordinary paragraph.",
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
    assert result.chapters[0].first_page == 2
    assert result.chapters[0].last_page == 3

    assert any(
        block.text == "Ordinary continuation paragraph." for block in result.chapters[0].blocks
    )
