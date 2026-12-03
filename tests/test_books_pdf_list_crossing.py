"""Regression tests for fragments crossing the list-marker boundary."""

from __future__ import annotations

import pytest
from test_books_pdf_chapters import (
    BODY,
    line,
    list_item,
    list_marker,
    normalized_lines,
    span,
)

from clipper.books import pdf_chapters as pdf


def crossing_fragment(
    x: float,
    width: float,
    y: float = 150.0,
) -> dict[str, object]:
    return line(
        span(
            "Synthetic fragment.",
            x=x,
            y=y,
            width=width,
            height=BODY,
        )
    )


@pytest.mark.parametrize(
    ("x", "width"),
    [
        (10.0, 180.0),
        (70.0, 100.0),
        (82.0, 100.0),
        (90.0, 80.0),
    ],
)
def test_fragment_crossing_marker_boundary_is_rejected(
    x: float,
    width: float,
) -> None:
    lines = normalized_lines(
        list_marker("1.", y=150.0),
        list_item("Blue stones.", x=130.0, y=150.0),
        crossing_fragment(x, width),
    )

    marker = next(item for item in lines if item.text == "1.")
    selected = next(item for item in lines if item.text == "Blue stones.")
    other = next(item for item in lines if item.text == "Synthetic fragment.")

    assert other.bbox[0] < marker.bbox[2]
    assert other.bbox[2] > marker.bbox[2]

    assert pdf._competes_with_list_row(marker, selected, other)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"competing same-row text",
    ):
        pdf._merge_list_markers(lines, body_size=BODY)


@pytest.mark.parametrize(
    "right_edge",
    [50.0, 82.0, 95.0, 96.0],
)
def test_fragment_ending_before_item_region_is_not_competing(
    right_edge: float,
) -> None:
    lines = normalized_lines(
        list_marker("1.", y=150.0),
        list_item("Blue stones.", x=130.0, y=150.0),
        crossing_fragment(10.0, right_edge - 10.0),
    )

    marker = next(item for item in lines if item.text == "1.")
    selected = next(item for item in lines if item.text == "Blue stones.")
    other = next(item for item in lines if item.text == "Synthetic fragment.")

    assert not pdf._competes_with_list_row(marker, selected, other)


def test_crossing_fragment_on_distinct_row_is_not_competing() -> None:
    lines = normalized_lines(
        list_marker("1.", y=150.0),
        list_item("Blue stones.", x=130.0, y=150.0),
        crossing_fragment(10.0, 180.0, y=180.0),
    )

    marker, item, other = lines

    assert not pdf._competes_with_list_row(marker, item, other)


def test_crossing_fragment_overlapping_item_only_is_rejected() -> None:
    lines = normalized_lines(
        list_marker("1.", y=150.0),
        list_item("Blue stones.", x=130.0, y=152.0),
        crossing_fragment(70.0, 100.0, y=154.0),
    )

    marker, item, other = lines

    height = other.bbox[3] - other.bbox[1]

    assert pdf._vertical_overlap(marker.bbox, other.bbox) < 0.8 * height
    assert pdf._vertical_overlap(item.bbox, other.bbox) >= 0.8 * height

    with pytest.raises(
        pdf.ExtractionError,
        match=r"competing same-row text",
    ):
        pdf._merge_list_markers(lines, body_size=BODY)


def test_clean_list_row_merge_remains_identical() -> None:
    lines = normalized_lines(
        list_marker("1.", y=150.0),
        list_item("Blue stones.", x=130.0, y=152.0),
    )

    expected = pdf._merge_list_pair(lines[0], lines[1])

    assert pdf._merge_list_markers(lines, body_size=BODY) == (expected,)
