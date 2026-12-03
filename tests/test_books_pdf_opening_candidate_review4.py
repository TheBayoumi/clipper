"""Regression tests for decorative headings and true opening candidates."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from test_books_pdf_chapters import (
    BODY,
    CONFIG,
    document,
    extract,
    mapped_ranges,
    page,
    plain_chapter,
    regular_body,
    text_block,
    text_line,
    wrapped_chapter,
)

from clipper.books import pdf_chapters as pdf

PREFIX_RUN = (
    "Silver Rivers",
    "Decorative second row",
    "Decorative third row",
    "Decorative fourth row",
)


def prefix_run(
    *,
    start_y: float = 250.0,
    count: int = 4,
) -> list[dict[str, Any]]:
    return [
        text_line(
            text,
            y=start_y + 30.0 * index,
            size=BODY * 1.65,
            centered=True,
        )
        for index, text in enumerate(PREFIX_RUN[:count])
    ]


def test_four_line_body_heading_with_toc_prefix_is_retained() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        regular_body(y=150.0),
        *prefix_run(),
        regular_body(
            y=420.0,
            text="Synthetic concluding material.",
        ),
    )

    chapter = extract(pages).chapters[1]

    assert chapter.title == "Silver Rivers"

    body = " ".join(block.text for block in chapter.blocks if block.kind != "h1")

    for text in PREFIX_RUN:
        assert body.count(text) == 1


def test_short_body_heading_with_toc_prefix_is_retained() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        regular_body(y=150.0),
        *prefix_run(count=2),
        regular_body(y=420.0),
    )

    chapter = extract(pages).chapters[1]

    body = " ".join(block.text for block in chapter.blocks if block.kind != "h1")

    assert "Silver Rivers" in body
    assert "Decorative second row" in body


def test_prefix_heading_at_top_of_continuation_page_is_retained() -> None:
    pages = document()

    pages.insert(
        3,
        page(
            text_block(
                *prefix_run(start_y=80.0),
                regular_body(y=250.0),
            )
        ),
    )

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    chapter = extract(pages, config=config).chapters[1]

    assert chapter.last_page == 4

    body = " ".join(block.text for block in chapter.blocks if block.first_page == 4)

    for text in PREFIX_RUN:
        assert text in body


def test_numbered_body_prefix_is_not_a_new_opening() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        regular_body(y=150.0),
        text_line(
            "2",
            y=210.0,
            size=BODY * 1.65,
            centered=True,
        ),
        *prefix_run(),
        regular_body(y=420.0),
    )

    ranges = mapped_ranges(pages, CONFIG)

    assert len(ranges) == 3
    assert ranges[1].opening.title_text == "Silver Rivers"


def test_nonopening_number_typography_does_not_establish_prefix() -> None:
    pages = document()

    pages.insert(
        3,
        page(
            text_block(
                text_line(
                    "2",
                    y=30.0,
                    size=BODY,
                    centered=True,
                ),
                *prefix_run(start_y=80.0),
                regular_body(y=250.0),
            )
        ),
    )

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    ranges = mapped_ranges(pages, config)

    assert len(ranges) == 3
    assert ranges[1].last_page == 4


def test_true_numbered_prefix_only_opening_remains_rejected() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        PREFIX_RUN[:2],
        regular_body(y=250.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"only prefix-matches contents",
    ):
        extract(pages)


def test_true_numbered_overlong_opening_remains_rejected() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        PREFIX_RUN,
        regular_body(y=250.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"title exceeds supported line bound",
    ):
        extract(pages)


def test_unqualified_prefix_does_not_satisfy_missing_opening() -> None:
    pages = document()

    pages[2] = page(
        text_block(
            *prefix_run(start_y=80.0),
            regular_body(y=250.0),
        )
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"chapter 2 opening not found",
    ):
        extract(pages)


def test_exact_title_without_number_remains_rejected() -> None:
    pages = document()

    pages[2] = page(
        text_block(
            text_line(
                "Silver Rivers",
                y=80.0,
                size=BODY * 1.65,
                centered=True,
            ),
            regular_body(y=200.0),
        )
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"title has no number line",
    ):
        extract(pages)


def test_exact_title_with_wrong_number_remains_rejected() -> None:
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
