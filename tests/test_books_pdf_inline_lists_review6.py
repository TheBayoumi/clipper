"""Regression tests for inline list-item continuation evidence."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from test_books_pdf_list_assembly_review5 import (
    BODY,
    body_line,
    extract_blocks,
    item,
    marker,
    paragraphs,
    raw_line,
    raw_page,
)

from clipper.books import pdf_chapters as pdf


def _span(
    text: str,
    *,
    x: float,
    y: float,
    width: float,
) -> dict[str, object]:
    return {
        "text": text,
        "size": BODY,
        "font": "Synthetic",
        "flags": 0,
        "bbox": (x, y, x + width, y + BODY),
    }


def _inline_line(
    marker_text: str,
    item_text: str,
    *,
    y: float = 200.0,
    marker_x: float = 82.0,
    marker_width: float = 14.0,
    item_x: float = 130.0,
) -> dict[str, object]:
    return {
        "bbox": (
            marker_x,
            y,
            item_x + 230.0,
            y + BODY,
        ),
        "dir": (1.0, 0.0),
        "wmode": 0,
        "spans": [
            _span(
                marker_text + " ",
                x=marker_x,
                y=y,
                width=marker_width,
            ),
            _span(
                item_text,
                x=item_x,
                y=y,
                width=230.0,
            ),
        ],
    }


def _fused_line(
    text: str,
    *,
    y: float = 200.0,
) -> dict[str, object]:
    return raw_line(
        text,
        x=82.0,
        y=y,
        width=250.0,
    )


def _normalize_line(
    raw: dict[str, object],
) -> pdf.Line:
    return pdf.normalize_pages([raw_page([raw])])[0].lines[0]


def _multi_span_line(
    spans: Sequence[dict[str, object]],
    *,
    y: float = 200.0,
) -> dict[str, object]:
    return {
        "bbox": (82.0, y, 360.0, y + BODY),
        "dir": (1.0, 0.0),
        "wmode": 0,
        "spans": list(spans),
    }


def test_inline_item_recovers_independent_marker_and_item_columns() -> None:
    line = _normalize_line(
        _inline_line(
            "1.",
            "Blue stones",
        )
    )

    assert line.list_item_x0 is None
    assert line.text == "1. Blue stones"

    evidence = pdf._inline_list_continuation(line, body_size=BODY)

    assert evidence == pdf.ListContinuationEvidence(
        page=line.page,
        marker_x0=82.0,
        item_x0=130.0,
    )


@pytest.mark.parametrize(
    "marker_text",
    ["1.", "12.", "\u2022", "\u25cf", "\u25e6"],
)
def test_supported_inline_markers_can_establish_item_geometry(
    marker_text: str,
) -> None:
    line = _normalize_line(
        _inline_line(
            marker_text,
            "Blue stones",
        )
    )

    evidence = pdf._inline_list_continuation(line, body_size=BODY)

    assert evidence.marker_x0 == 82.0
    assert evidence.item_x0 == 130.0


def test_inline_marker_distributed_across_multiple_spans_is_supported() -> None:
    line = _normalize_line(
        _multi_span_line(
            [
                _span(
                    "1",
                    x=82.0,
                    y=200.0,
                    width=7.0,
                ),
                _span(
                    ". ",
                    x=89.0,
                    y=200.0,
                    width=7.0,
                ),
                _span(
                    "Blue stones",
                    x=130.0,
                    y=200.0,
                    width=230.0,
                ),
            ]
        )
    )

    assert line.text == "1. Blue stones"

    evidence = pdf._inline_list_continuation(line, body_size=BODY)

    assert evidence.marker_x0 == 82.0
    assert evidence.item_x0 == 130.0


def test_inline_item_text_can_use_multiple_independent_spans() -> None:
    line = _normalize_line(
        _multi_span_line(
            [
                _span(
                    "1. ",
                    x=82.0,
                    y=200.0,
                    width=14.0,
                ),
                _span(
                    "Blue ",
                    x=130.0,
                    y=200.0,
                    width=40.0,
                ),
                _span(
                    "stones",
                    x=175.0,
                    y=200.0,
                    width=185.0,
                ),
            ]
        )
    )

    evidence = pdf._inline_list_continuation(line, body_size=BODY)

    assert line.text == "1. Blue stones"
    assert evidence.item_x0 == 130.0


def test_fused_inline_span_has_no_proven_item_column() -> None:
    line = _normalize_line(_fused_line("1. Blue stones"))

    evidence = pdf._inline_list_continuation(line, body_size=BODY)

    assert evidence.marker_x0 == 82.0
    assert evidence.item_x0 is None


def test_touching_marker_and_item_spans_do_not_prove_indentation() -> None:
    line = _normalize_line(
        _inline_line(
            "1.",
            "Blue stones",
            marker_x=82.0,
            marker_width=14.0,
            item_x=96.0,
        )
    )

    evidence = pdf._inline_list_continuation(line, body_size=BODY)

    assert evidence.item_x0 is None


def test_overlapping_marker_and_item_spans_do_not_prove_indentation() -> None:
    line = _normalize_line(
        _inline_line(
            "1.",
            "Blue stones",
            marker_x=82.0,
            marker_width=14.0,
            item_x=94.0,
        )
    )

    evidence = pdf._inline_list_continuation(line, body_size=BODY)

    assert evidence.item_x0 is None


def test_partially_fused_marker_span_does_not_prove_item_column() -> None:
    line = _normalize_line(
        _multi_span_line(
            [
                _span(
                    "1. Blue ",
                    x=82.0,
                    y=200.0,
                    width=80.0,
                ),
                _span(
                    "stones",
                    x=170.0,
                    y=200.0,
                    width=190.0,
                ),
            ]
        )
    )

    assert line.text == "1. Blue stones"

    evidence = pdf._inline_list_continuation(line, body_size=BODY)

    assert evidence.item_x0 is None


def test_non_list_line_cannot_create_inline_list_evidence() -> None:
    line = _normalize_line(_fused_line("Ordinary synthetic paragraph."))

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf._inline_list_continuation(line, body_size=BODY)

    assert str(excinfo.value) == ("invalid PDF inline list marker")


# Public extraction regressions.


def test_proven_inline_item_wrap_becomes_one_paragraph() -> None:
    blocks = extract_blocks(
        [
            _inline_line(
                "1.",
                "Blue stones",
            ),
            item(
                "lie beside the river.",
                x=130.0,
                y=217.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones lie beside the river.",
    )


def test_proven_inline_item_retains_state_across_multiple_wraps() -> None:
    blocks = extract_blocks(
        [
            _inline_line(
                "1.",
                "Blue stones",
            ),
            item(
                "lie beside",
                x=130.0,
                y=217.0,
            ),
            item(
                "the quiet river.",
                x=130.0,
                y=234.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones lie beside the quiet river.",
    )


def test_inline_bullet_with_proven_geometry_can_wrap() -> None:
    blocks = extract_blocks(
        [
            _inline_line(
                "\u2022",
                "Blue stones",
            ),
            item(
                "remain visible.",
                x=130.0,
                y=217.0,
            ),
        ]
    )

    assert paragraphs(blocks)[-1] == ("\u2022 Blue stones remain visible.")


def test_fused_inline_item_wrap_fails_closed() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        extract_blocks(
            [
                _fused_line("1. Blue stones"),
                item(
                    "lie beside the river.",
                    x=130.0,
                    y=217.0,
                ),
            ]
        )

    error = excinfo.value

    assert type(error) is pdf.ExtractionError
    assert str(error) == ("unproven PDF list continuation alignment")
    assert error.__cause__ is None
    assert error.__context__ is None


def test_touching_inline_spans_with_wrap_fail_closed() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        extract_blocks(
            [
                _inline_line(
                    "1.",
                    "Blue stones",
                    item_x=96.0,
                ),
                item(
                    "remain visible.",
                    x=96.0,
                    y=217.0,
                ),
            ]
        )

    assert str(excinfo.value) == ("unproven PDF list continuation alignment")


def test_unwrapped_fused_inline_item_remains_valid() -> None:
    blocks = extract_blocks([_fused_line("1. Blue stones.")])

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
    )


def test_consecutive_fused_inline_items_remain_valid() -> None:
    blocks = extract_blocks(
        [
            _fused_line(
                "1. Blue stones.",
                y=200.0,
            ),
            _fused_line(
                "2. White flowers.",
                y=217.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "2. White flowers.",
    )


def test_paragraph_gap_ends_unproven_inline_item_without_rejection() -> None:
    blocks = extract_blocks(
        [
            _fused_line("1. Blue stones."),
            body_line(
                "Ordinary paragraph.",
                y=250.0,
            ),
            body_line(
                "Ordinary continuation.",
                y=267.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "Ordinary paragraph. Ordinary continuation.",
    )


def test_new_proven_inline_item_replaces_unproven_state() -> None:
    blocks = extract_blocks(
        [
            _fused_line(
                "1. Blue stones.",
                y=200.0,
            ),
            _inline_line(
                "2.",
                "White flowers",
                y=217.0,
            ),
            item(
                "grow nearby.",
                x=130.0,
                y=234.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "2. White flowers grow nearby.",
    )


def test_new_fused_inline_item_does_not_inherit_old_proven_column() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        extract_blocks(
            [
                _inline_line(
                    "1.",
                    "Blue stones.",
                    y=200.0,
                ),
                _fused_line(
                    "2. White flowers",
                    y=217.0,
                ),
                item(
                    "grow nearby.",
                    x=130.0,
                    y=234.0,
                ),
            ]
        )

    assert str(excinfo.value) == ("unproven PDF list continuation alignment")


def test_proven_inline_item_can_be_followed_by_ordinary_margin() -> None:
    blocks = extract_blocks(
        [
            _inline_line(
                "1.",
                "Blue stones.",
            ),
            body_line(
                "Ordinary paragraph",
                x=60.0,
                y=217.0,
            ),
            body_line(
                "continues normally.",
                x=60.0,
                y=234.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "Ordinary paragraph continues normally.",
    )


def test_merged_and_inline_list_items_can_coexist() -> None:
    blocks = extract_blocks(
        [
            marker(
                "1.",
                y=200.0,
            ),
            item(
                "Blue stones",
                y=200.0,
            ),
            item(
                "remain visible.",
                y=217.0,
            ),
            _inline_line(
                "2.",
                "White flowers",
                y=244.0,
            ),
            item(
                "grow nearby.",
                y=261.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones remain visible.",
        "2. White flowers grow nearby.",
    )


def test_invalid_merged_item_indentation_still_rejects() -> None:
    from dataclasses import replace

    line = _normalize_line(
        _inline_line(
            "1.",
            "Blue stones.",
        )
    )

    malformed = replace(
        line,
        list_item_x0=line.bbox[0],
    )

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf._list_continuation_evidence(malformed, body_size=BODY)

    assert str(excinfo.value) == ("merged PDF list item has invalid indentation evidence")


def test_inline_item_wrap_preserves_existing_line_joining_rule() -> None:
    blocks = extract_blocks(
        [
            _inline_line(
                "1.",
                "Blue stones\u2014",
            ),
            item(
                "white flowers.",
                y=217.0,
            ),
        ]
    )

    assert paragraphs(blocks)[-1] == ("1. Blue stones\u2014white flowers.")
