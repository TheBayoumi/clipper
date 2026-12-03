"""Regression tests for closely spaced list continuation columns."""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_books_pdf_list_assembly_review5 import (
    BODY,
    CONFIG,
    body_line,
    extract_blocks,
    item,
    marker,
    paragraphs,
    raw_page,
)

from clipper.books import pdf_chapters as pdf


def _line(*, x: float, y: float) -> pdf.Line:
    return pdf.normalize_pages(
        [
            raw_page(
                [
                    body_line(
                        "Synthetic line.",
                        x=x,
                        y=y,
                    )
                ]
            )
        ]
    )[0].lines[0]


def _classify(
    *,
    current_x: float,
    marker_x: float = 60.0,
    item_x: float = 68.0,
    margin: float = 50.0,
    current_y: float = 117.0,
) -> str:
    previous = _line(
        x=item_x,
        y=100.0,
    )

    current = _line(
        x=current_x,
        y=current_y,
    )

    evidence = pdf.ListContinuationEvidence(
        page=1,
        marker_x0=marker_x,
        item_x0=item_x,
    )

    return pdf._classify_list_continuation(
        evidence,
        previous,
        current,
        margin=margin,
        body_size=BODY,
        config=CONFIG,
    )


def test_exact_close_item_column_is_unambiguous() -> None:
    tolerance = CONFIG.indent_tolerance_em * BODY

    # Establish the original failure condition.
    assert tolerance > 8.0

    assert (
        _classify(
            current_x=68.0,
            marker_x=60.0,
            item_x=68.0,
            margin=50.0,
        )
        == "continue"
    )


def test_exact_close_marker_column_ends_list_item() -> None:
    assert (
        _classify(
            current_x=60.0,
            marker_x=60.0,
            item_x=68.0,
            margin=50.0,
        )
        == "break"
    )


def test_exact_close_ordinary_margin_ends_list_item() -> None:
    assert (
        _classify(
            current_x=72.0,
            marker_x=60.0,
            item_x=68.0,
            margin=72.0,
        )
        == "break"
    )


def test_exact_item_hit_remains_valid_with_two_close_break_columns() -> None:
    assert (
        _classify(
            current_x=68.0,
            marker_x=60.0,
            item_x=68.0,
            margin=72.0,
        )
        == "continue"
    )


@pytest.mark.parametrize(
    "current_x",
    [61.0, 63.0, 64.0, 65.0, 67.0],
)
def test_intermediate_position_remains_ambiguous(
    current_x: float,
) -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _classify(
            current_x=current_x,
            marker_x=60.0,
            item_x=68.0,
            margin=50.0,
        )

    assert str(excinfo.value) == ("ambiguous PDF list continuation alignment")


def test_true_midpoint_tie_is_not_assigned_to_either_column() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _classify(current_x=64.0)

    assert str(excinfo.value) == ("ambiguous PDF list continuation alignment")


def test_midpoint_between_item_and_margin_remains_ambiguous() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _classify(
            current_x=70.0,
            margin=72.0,
        )

    assert str(excinfo.value) == ("ambiguous PDF list continuation alignment")


def test_coincident_marker_and_item_columns_remain_ambiguous() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _classify(
            current_x=68.0,
            marker_x=68.0,
            item_x=68.0,
        )

    assert str(excinfo.value) == ("ambiguous PDF list continuation alignment")


def test_coincident_margin_and_item_columns_remain_ambiguous() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _classify(
            current_x=68.0,
            item_x=68.0,
            margin=68.0,
        )

    assert str(excinfo.value) == ("ambiguous PDF list continuation alignment")


def test_coincident_break_columns_do_not_create_false_ambiguity() -> None:
    assert (
        _classify(
            current_x=68.0,
            marker_x=60.0,
            item_x=68.0,
            margin=60.0,
        )
        == "continue"
    )

    assert (
        _classify(
            current_x=60.0,
            marker_x=60.0,
            item_x=68.0,
            margin=60.0,
        )
        == "break"
    )


def test_all_three_columns_coincident_remain_ambiguous() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _classify(
            current_x=68.0,
            marker_x=68.0,
            item_x=68.0,
            margin=68.0,
        )

    assert str(excinfo.value) == ("ambiguous PDF list continuation alignment")


def test_previously_exclusive_outward_item_alignment_is_rejected() -> None:
    # Marker x=60, item x=68: the continuation bound is four points.
    # The raw 9.36-point tolerance cannot override that bound.
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _classify(
            current_x=73.0,
            marker_x=60.0,
            item_x=68.0,
        )

    assert str(excinfo.value) == ("unproven PDF list continuation alignment")


def test_previously_exclusive_ordinary_alignment_is_preserved() -> None:
    assert _classify(current_x=55.0) == "break"


def test_widely_separated_item_columns_preserve_existing_behavior() -> None:
    assert (
        _classify(
            current_x=134.0,
            marker_x=82.0,
            item_x=130.0,
            margin=60.0,
        )
        == "continue"
    )

    assert (
        _classify(
            current_x=60.0,
            marker_x=82.0,
            item_x=130.0,
            margin=60.0,
        )
        == "break"
    )


def test_unrecognized_alignment_retains_fixed_error() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _classify(current_x=100.0)

    assert str(excinfo.value) == ("unproven PDF list continuation alignment")


def test_vertical_paragraph_gap_takes_precedence_over_column_tie() -> None:
    assert (
        _classify(
            current_x=64.0,
            current_y=150.0,
        )
        == "break"
    )


def test_physical_page_break_takes_precedence_over_column_tie() -> None:
    previous = _line(
        x=68.0,
        y=100.0,
    )

    current = replace(
        _line(
            x=64.0,
            y=117.0,
        ),
        page=2,
    )

    evidence = pdf.ListContinuationEvidence(
        page=1,
        marker_x0=60.0,
        item_x0=68.0,
    )

    assert (
        pdf._classify_list_continuation(
            evidence,
            previous,
            current,
            margin=50.0,
            body_size=BODY,
            config=CONFIG,
        )
        == "break"
    )


def test_bounded_neighborhoods_exclude_exact_midpoint() -> None:
    columns = (60.0, 68.0)

    assert pdf._bounded_list_alignment(
        68.0,
        68.0,
        columns=columns,
        tolerance=9.36,
    )

    assert not pdf._bounded_list_alignment(
        64.0,
        68.0,
        columns=columns,
        tolerance=9.36,
    )

    assert not pdf._bounded_list_alignment(
        64.0,
        60.0,
        columns=columns,
        tolerance=9.36,
    )


def test_bounded_alignment_without_distinct_neighbor_uses_raw_tolerance() -> None:
    assert pdf._bounded_list_alignment(
        64.0,
        60.0,
        columns=(60.0, 60.0),
        tolerance=9.36,
    )


def test_bounded_alignment_retains_smaller_configured_tolerance() -> None:
    assert not pdf._bounded_list_alignment(
        64.0,
        60.0,
        columns=(60.0, 130.0),
        tolerance=3.0,
    )


# Public extraction regressions.


def test_close_bullet_wrap_continues_through_public_extraction() -> None:
    blocks = extract_blocks(
        [
            marker(
                "\u2022",
                x=60.0,
                y=200.0,
                width=4.0,
            ),
            item(
                "Blue stones",
                x=68.0,
                y=200.0,
            ),
            item(
                "lie beside the river.",
                x=68.0,
                y=217.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "\u2022 Blue stones lie beside the river.",
    )


def test_close_bullet_midpoint_wrap_rejects_through_public_extraction() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        extract_blocks(
            [
                marker(
                    "\u2022",
                    x=60.0,
                    y=200.0,
                    width=4.0,
                ),
                item(
                    "Blue stones",
                    x=68.0,
                    y=200.0,
                ),
                item(
                    "Ambiguous continuation.",
                    x=64.0,
                    y=217.0,
                ),
            ]
        )

    assert str(excinfo.value) == ("ambiguous PDF list continuation alignment")


def test_close_bullet_following_ordinary_paragraph_still_breaks() -> None:
    blocks = extract_blocks(
        [
            marker(
                "\u2022",
                x=60.0,
                y=200.0,
                width=4.0,
            ),
            item(
                "Blue stones.",
                x=68.0,
                y=200.0,
            ),
            body_line(
                "Ordinary paragraph.",
                x=60.0,
                y=217.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "\u2022 Blue stones.",
        "Ordinary paragraph.",
    )
