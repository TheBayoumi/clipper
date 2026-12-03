"""Regression tests for distinct chapter number and title rows."""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_books_pdf_chapters import (
    BODY,
    document,
    extract,
    line,
    normalized_lines,
    page,
    regular_body,
    span,
    text_block,
)

from clipper.books import pdf_chapters as pdf

OPENING_SIZE = BODY * 1.65


def opening_row(
    text: str,
    *,
    y: float,
    height: float = 24.0,
) -> dict[str, object]:
    width = 20.0 if text.isdecimal() else 160.0

    return line(
        span(
            text,
            x=300.0 - width / 2,
            y=y,
            size=OPENING_SIZE,
            width=width,
            height=height,
        )
    )


@pytest.mark.parametrize(
    "title_top",
    [36.0, 40.0, 45.0, 50.0],
)
def test_overprinted_number_and_title_are_rejected(
    title_top: float,
) -> None:
    pages = document()

    pages[2] = page(
        text_block(
            opening_row("2", y=35.0),
            opening_row("Silver Rivers", y=title_top),
            regular_body(y=150.0),
        )
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"number and title rows overlap",
    ):
        extract(pages)


@pytest.mark.parametrize(
    "title_top",
    [53.0, 55.0, 59.0, 65.0, 75.0],
)
def test_bounded_font_box_overlap_is_accepted(
    title_top: float,
) -> None:
    pages = document()

    pages[2] = page(
        text_block(
            opening_row("2", y=35.0),
            opening_row("Silver Rivers", y=title_top),
            regular_body(
                y=150.0,
                text="Synthetic paragraph.",
            ),
        )
    )

    chapter = extract(pages).chapters[1]

    assert chapter.title == "Silver Rivers"

    assert [block.text for block in chapter.blocks if block.kind == "h1"] == ["2", "Silver Rivers"]


def test_overlap_above_exact_threshold_is_rejected() -> None:
    number, title = normalized_lines(
        opening_row("2", y=35.0),
        opening_row("Silver Rivers", y=52.99),
    )

    assert not pdf._separate_opening_rows(number, title)


def test_overlap_at_exact_threshold_is_accepted() -> None:
    number, title = normalized_lines(
        opening_row("2", y=35.0),
        opening_row("Silver Rivers", y=53.0),
    )

    assert pdf._separate_opening_rows(number, title)


def test_title_starting_above_number_is_rejected() -> None:
    title, number = normalized_lines(
        opening_row("Silver Rivers", y=30.0),
        opening_row("2", y=35.0),
    )

    assert not pdf._separate_opening_rows(number, title)


def test_title_with_bottom_inside_number_row_is_rejected() -> None:
    number, title = normalized_lines(
        opening_row("2", y=35.0, height=24.0),
        opening_row(
            "Silver Rivers",
            y=50.0,
            height=5.0,
        ),
    )

    assert not pdf._separate_opening_rows(number, title)


def test_number_and_title_must_share_physical_page() -> None:
    number, title = normalized_lines(
        opening_row("2", y=35.0),
        opening_row("Silver Rivers", y=75.0),
    )

    assert not pdf._separate_opening_rows(
        number,
        replace(title, page=number.page + 1),
    )


def test_distinct_rows_preserve_normal_opening() -> None:
    number, title = normalized_lines(
        opening_row("2", y=35.0),
        opening_row("Silver Rivers", y=75.0),
    )

    assert pdf._separate_opening_rows(number, title)
