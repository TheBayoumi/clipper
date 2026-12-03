"""Synthetic regression tests for complete list-row geometry."""

from __future__ import annotations

import pytest
from test_books_pdf_chapters import (
    BODY,
    list_item,
    list_marker,
    merge_markers,
    normalized_lines,
    page,
    regular_body,
    text_block,
)

from clipper.books import pdf_chapters as pdf


def test_competing_fragment_overlaps_item_but_not_marker() -> None:
    lines = normalized_lines(
        list_marker("1.", y=150.0),
        list_item("Blue stones.", x=130.0, y=152.0),
        list_item("Competing fragment.", x=400.0, y=154.0),
    )

    marker, item, other = lines

    marker_overlap = pdf._vertical_overlap(marker.bbox, other.bbox)
    item_overlap = pdf._vertical_overlap(item.bbox, other.bbox)
    other_height = other.bbox[3] - other.bbox[1]

    # Establish the actual geometry that escaped the previous check.
    assert marker_overlap < 0.80 * other_height
    assert item_overlap >= 0.80 * other_height
    assert pdf._same_list_row(marker, item, BODY)
    assert not pdf._same_list_row(marker, other, BODY)

    assert pdf._competes_with_list_row(marker, item, other)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"competing same-row text",
    ):
        pdf._merge_list_markers(lines, body_size=BODY)


def test_competing_fragment_can_sort_before_marker() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"competing same-row text",
    ):
        merge_markers(
            list_marker("1.", y=150.0),
            list_item("Blue stones.", x=130.0, y=148.0),
            list_item("Earlier competing text.", x=400.0, y=146.0),
        )


def test_competing_fragment_can_overlap_item_horizontally() -> None:
    lines = normalized_lines(
        list_marker("1.", y=150.0),
        list_item("Blue stones.", x=130.0, y=152.0),
        list_item("Overlapping text.", x=155.0, y=154.0),
    )

    marker, item, other = lines

    assert other.bbox[0] < item.bbox[2]
    assert pdf._competes_with_list_row(marker, item, other)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"competing same-row text",
    ):
        pdf._merge_list_markers(lines, body_size=BODY)


def test_marker_only_overlap_remains_a_competing_fragment() -> None:
    lines = normalized_lines(
        list_item("Competing fragment.", x=400.0, y=148.0),
        list_marker("1.", y=150.0),
        list_item("Blue stones.", x=130.0, y=152.0),
    )

    other, marker, item = lines

    assert pdf._competes_with_list_row(marker, item, other)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"competing same-row text",
    ):
        pdf._merge_list_markers(lines, body_size=BODY)


def test_text_left_of_marker_is_not_right_hand_competition() -> None:
    lines = normalized_lines(
        list_item("Left", x=10.0, y=150.0),
        list_marker("1.", y=150.0),
        list_item("Blue stones.", x=130.0, y=152.0),
    )

    other, marker, item = lines

    assert not pdf._competes_with_list_row(marker, item, other)


def test_line_on_another_page_is_not_competing_text() -> None:
    pages = pdf.normalize_pages(
        [
            page(
                text_block(
                    list_marker("1.", y=150.0),
                    list_item("Blue stones.", y=152.0),
                )
            ),
            page(
                text_block(
                    list_item("Other page.", x=400.0, y=152.0),
                )
            ),
        ]
    )

    marker, item = pages[0].lines
    other = pages[1].lines[0]

    assert not pdf._competes_with_list_row(marker, item, other)


def test_distinct_following_row_is_not_competing_text() -> None:
    merged = merge_markers(
        list_marker("1.", y=150.0),
        list_item("Blue stones.", y=152.0),
        regular_body(
            y=175.0,
            text="A separate physical row.",
        ),
    )

    assert [item.text for item in merged] == [
        "1. Blue stones.",
        "A separate physical row.",
    ]


def test_clean_list_pair_preserves_existing_merge_result() -> None:
    lines = normalized_lines(
        list_marker("1.", y=150.0),
        list_item("Blue stones.", y=152.0),
    )

    expected = pdf._merge_list_pair(lines[0], lines[1])

    actual = pdf._merge_list_markers(lines, body_size=BODY)

    assert actual == (expected,)
    assert actual[0].text == "1. Blue stones."


def test_clean_multiple_list_rows_remain_separate() -> None:
    merged = merge_markers(
        list_marker("1.", y=150.0),
        list_item("Blue stones.", y=152.0),
        list_marker("2.", y=175.0),
        list_item("White flowers.", y=173.0),
    )

    assert [item.text for item in merged] == [
        "1. Blue stones.",
        "2. White flowers.",
    ]


def test_competing_item_geometry_is_checked_before_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    original = pdf._merge_list_pair

    def track_merge(marker: pdf.Line, item: pdf.Line) -> pdf.Line:
        nonlocal calls
        calls += 1
        return original(marker, item)

    monkeypatch.setattr(pdf, "_merge_list_pair", track_merge)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"competing same-row text",
    ):
        merge_markers(
            list_marker("1.", y=100.0),
            list_item("Valid first item.", y=100.0),
            list_marker("2.", y=150.0),
            list_item("Blue stones.", y=152.0),
            list_item("Competing fragment.", x=400.0, y=154.0),
        )

    assert calls == 0
