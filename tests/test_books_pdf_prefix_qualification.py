"""Synthetic tests for qualified partial-title opening evidence."""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_books_pdf_chapters import (
    BODY,
    CONFIG,
    document,
    extract,
    mapped_ranges,
    page,
    regular_body,
    text_block,
    text_line,
    wrapped_chapter,
)
from test_books_pdf_opening_rows import opening_row

from clipper.books import pdf_chapters as pdf


def prefix_page(
    *,
    number: int = 2,
    number_top: float = 35.0,
    title_top: float = 75.0,
) -> pdf.PageDict:
    return page(
        text_block(
            opening_row(str(number), y=number_top),
            opening_row("Silver Rivers", y=title_top),
            text_line(
                "Additional decorative wording",
                y=title_top + 30.0,
                size=BODY * 1.65,
                centered=True,
            ),
            regular_body(y=250.0),
        )
    )


def test_matching_prefix_returns_actual_toc_record() -> None:
    normalized = pdf.normalize_pages([prefix_page()])[0]

    title_lines = pdf._collect_title_run(
        normalized,
        1,
        body_size=BODY,
        config=CONFIG,
    )

    title = pdf.ChapterTitle(2, "Silver Rivers")

    assert pdf._matching_title_prefixes(
        title_lines,
        {pdf._norm(title.title): title},
    ) == (title,)


@pytest.mark.parametrize(
    "number",
    [1, 3, 99],
)
def test_prefix_with_wrong_ordinal_is_not_opening_evidence(
    number: int,
) -> None:
    pages = document()

    pages.insert(
        3,
        prefix_page(number=number),
    )

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    # R6-3: the inserted page independently establishes a complete
    # numbered opening absent from contents, so it can no longer be
    # absorbed into the preceding chapter's range.
    with pytest.raises(
        pdf.ExtractionError,
        match=r"complete PDF body opening is absent from contents",
    ):
        mapped_ranges(pages, config)


def test_prefix_with_overprinted_number_is_not_opening_evidence() -> None:
    pages = document()

    pages.insert(
        3,
        prefix_page(
            number=2,
            number_top=35.0,
            title_top=36.0,
        ),
    )

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    # Test opening classification independently: paragraph assembly may
    # still reject actual overprinted body geometry.
    ranges = mapped_ranges(pages, config)

    assert ranges[1].last_page == 4


def test_qualified_prefix_still_fails_closed() -> None:
    pages = document()
    pages[2] = prefix_page()

    with pytest.raises(
        pdf.ExtractionError,
        match=r"only prefix-matches contents",
    ):
        extract(pages)


def test_wrong_ordinal_prefix_cannot_replace_missing_opening() -> None:
    pages = document()
    pages[2] = prefix_page(number=9)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"complete PDF body opening is absent from contents",
    ):
        extract(pages)


def test_overprinted_prefix_cannot_replace_missing_opening() -> None:
    pages = document()

    pages[2] = prefix_page(
        number=2,
        number_top=35.0,
        title_top=36.0,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"chapter 2 opening not found",
    ):
        extract(pages)


def test_exact_title_wrong_ordinal_remains_rejected() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        9,
        ("Silver Rivers",),
        regular_body(y=250.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"opening number mismatch",
    ):
        extract(pages)


def test_valid_complete_title_remains_unchanged() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers"),
        regular_body(
            y=250.0,
            text="Synthetic paragraph.",
        ),
    )

    result = extract(pages)
    chapter = result.chapters[1]

    assert chapter.title == "Silver Rivers"

    assert [block.text for block in chapter.blocks if block.kind == "h1"] == ["2", "Silver Rivers"]
