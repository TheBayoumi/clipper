"""Regression tests for images interrupting PDF list marker/item pairs."""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_books_pdf_list_assembly_review5 import (
    BODY,
    extract_blocks,
    item,
    marker,
    paragraphs,
    raw_page,
)

from clipper.books import pdf_chapters as pdf


def _image(
    *,
    x0: float = 105.0,
    y0: float = 201.0,
    x1: float = 120.0,
    y1: float = 210.0,
) -> dict[str, object]:
    return {
        "type": 1,
        "bbox": (x0, y0, x1, y1),
        "image": b"synthetic-image",
        "ext": "png",
    }


def _normalized_row(
    image_block: dict[str, object],
    *,
    marker_y: float = 200.0,
    item_y: float = 202.0,
    item_x: float = 130.0,
) -> tuple[pdf.Line, pdf.Line, pdf.Image]:
    page = pdf.normalize_pages(
        [
            raw_page(
                [
                    marker(
                        "1.",
                        x=82.0,
                        y=marker_y,
                        width=14.0,
                    ),
                    item(
                        "Blue stones.",
                        x=item_x,
                        y=item_y,
                    ),
                ],
                images=[image_block],
            )
        ]
    )[0]

    marker_line, item_line = page.lines
    image = page.images[0]

    return marker_line, item_line, image


def test_interrupted_pair_otherwise_satisfies_same_row_geometry() -> None:
    marker_line, item_line, image = _normalized_row(_image())

    assert pdf._same_list_row(
        marker_line,
        item_line,
        BODY,
    )

    assert pdf._image_interrupts_list_pair(
        marker_line,
        item_line,
        image,
    )


def test_image_between_marker_and_item_rejects_merge() -> None:
    marker_line, item_line, image = _normalized_row(_image())

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf._merge_list_markers(
            (marker_line, item_line),
            body_size=BODY,
            images=(image,),
        )

    error = excinfo.value

    assert type(error) is pdf.ExtractionError
    assert str(error) == ("image interrupts PDF list marker and item row")
    assert error.__cause__ is None
    assert error.__context__ is None


def test_image_between_components_rejects_public_extraction() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        extract_blocks(
            [
                marker(
                    "1.",
                    x=82.0,
                    y=200.0,
                    width=14.0,
                ),
                item(
                    "Blue stones.",
                    x=130.0,
                    y=202.0,
                ),
            ],
            images=[
                _image(
                    x0=105.0,
                    y0=201.0,
                    x1=120.0,
                    y1=210.0,
                )
            ],
        )

    assert str(excinfo.value) == ("image interrupts PDF list marker and item row")


@pytest.mark.parametrize(
    ("y0", "y1"),
    [
        (190.0, 201.0),
        (200.0, 201.0),
        (201.0, 202.0),
        (202.0, 210.0),
        (215.0, 220.0),
    ],
)
def test_image_intersection_covers_both_component_vertical_extents(
    y0: float,
    y1: float,
) -> None:
    marker_line, item_line, image = _normalized_row(
        _image(
            y0=y0,
            y1=y1,
        )
    )

    assert pdf._image_interrupts_list_pair(
        marker_line,
        item_line,
        image,
    )


def test_image_starting_left_of_marker_can_cross_interruption_band() -> None:
    marker_line, item_line, image = _normalized_row(
        _image(
            x0=60.0,
            x1=110.0,
        )
    )

    assert pdf._image_interrupts_list_pair(
        marker_line,
        item_line,
        image,
    )


def test_image_starting_inside_gap_and_extending_past_item_is_fatal() -> None:
    marker_line, item_line, image = _normalized_row(
        _image(
            x0=110.0,
            x1=180.0,
        )
    )

    assert pdf._image_interrupts_list_pair(
        marker_line,
        item_line,
        image,
    )


def test_image_spanning_entire_pair_gap_is_fatal() -> None:
    marker_line, item_line, image = _normalized_row(
        _image(
            x0=70.0,
            x1=180.0,
        )
    )

    assert pdf._image_interrupts_list_pair(
        marker_line,
        item_line,
        image,
    )


@pytest.mark.parametrize(
    ("x0", "x1"),
    [
        (10.0, 50.0),
        (60.0, 82.0),
        (70.0, 96.0),
        (130.0, 180.0),
        (400.0, 450.0),
    ],
)
def test_images_outside_horizontal_connection_do_not_interrupt_pair(
    x0: float,
    x1: float,
) -> None:
    marker_line, item_line, image = _normalized_row(
        _image(
            x0=x0,
            x1=x1,
        )
    )

    assert not pdf._image_interrupts_list_pair(
        marker_line,
        item_line,
        image,
    )

    merged = pdf._merge_list_markers(
        (marker_line, item_line),
        body_size=BODY,
        images=(image,),
    )

    assert merged == (
        pdf._merge_list_pair(
            marker_line,
            item_line,
        ),
    )


def test_image_touching_top_edge_does_not_interrupt_pair() -> None:
    marker_line, item_line, image = _normalized_row(
        _image(
            y0=180.0,
            y1=200.0,
        )
    )

    assert not pdf._image_interrupts_list_pair(
        marker_line,
        item_line,
        image,
    )


def test_image_touching_bottom_edge_does_not_interrupt_pair() -> None:
    band_bottom = 202.0 + BODY

    marker_line, item_line, image = _normalized_row(
        _image(
            y0=band_bottom,
            y1=band_bottom + 10.0,
        )
    )

    assert not pdf._image_interrupts_list_pair(
        marker_line,
        item_line,
        image,
    )


def test_image_on_another_physical_page_does_not_interrupt_pair() -> None:
    marker_line, item_line, image = _normalized_row(_image())

    other_page_image = replace(
        image,
        page=image.page + 1,
    )

    assert not pdf._image_interrupts_list_pair(
        marker_line,
        item_line,
        other_page_image,
    )

    merged = pdf._merge_list_markers(
        (marker_line, item_line),
        body_size=BODY,
        images=(other_page_image,),
    )

    assert len(merged) == 1


def test_image_crossing_zero_width_connection_still_interrupts() -> None:
    marker_line, item_line, image = _normalized_row(
        _image(
            x0=95.0,
            x1=97.0,
        ),
        item_x=96.0,
    )

    assert marker_line.bbox[2] == item_line.bbox[0]

    assert pdf._image_interrupts_list_pair(
        marker_line,
        item_line,
        image,
    )


def test_zero_width_connection_touch_from_one_side_is_not_interruption() -> None:
    marker_line, item_line, image = _normalized_row(
        _image(
            x0=90.0,
            x1=96.0,
        ),
        item_x=96.0,
    )

    assert marker_line.bbox[2] == item_line.bbox[0]

    assert not pdf._image_interrupts_list_pair(
        marker_line,
        item_line,
        image,
    )


def test_nonintersecting_image_preserves_exact_merge_result() -> None:
    marker_line, item_line, image = _normalized_row(
        _image(
            y0=240.0,
            y1=260.0,
        )
    )

    expected = pdf._merge_list_markers(
        (marker_line, item_line),
        body_size=BODY,
    )

    actual = pdf._merge_list_markers(
        (marker_line, item_line),
        body_size=BODY,
        images=(image,),
    )

    assert actual == expected
    assert actual[0].text == "1. Blue stones."
    assert actual[0].list_item_x0 == 130.0


def test_any_interrupting_image_is_sufficient_to_reject_pair() -> None:
    marker_line, item_line, interrupting = _normalized_row(_image())

    harmless = replace(
        interrupting,
        bbox=(105.0, 240.0, 120.0, 260.0),
    )

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf._merge_list_markers(
            (marker_line, item_line),
            body_size=BODY,
            images=(
                harmless,
                interrupting,
                harmless,
            ),
        )

    assert str(excinfo.value) == ("image interrupts PDF list marker and item row")


def test_image_validation_precedes_all_marker_item_consumption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = pdf.normalize_pages(
        [
            raw_page(
                [
                    marker(
                        "1.",
                        y=100.0,
                    ),
                    item(
                        "First valid item.",
                        y=100.0,
                    ),
                    marker(
                        "2.",
                        y=200.0,
                    ),
                    item(
                        "Second interrupted item.",
                        y=202.0,
                    ),
                ],
                images=[_image()],
            )
        ]
    )[0]

    merge_calls = 0
    original_merge = pdf._merge_list_pair

    def track_merge(
        marker_line: pdf.Line,
        item_line: pdf.Line,
    ) -> pdf.Line:
        nonlocal merge_calls

        merge_calls += 1

        return original_merge(
            marker_line,
            item_line,
        )

    monkeypatch.setattr(
        pdf,
        "_merge_list_pair",
        track_merge,
    )

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf._merge_list_markers(
            page.lines,
            body_size=BODY,
            images=page.images,
        )

    assert str(excinfo.value) == ("image interrupts PDF list marker and item row")

    # Even the earlier valid pair must not have been consumed.
    assert merge_calls == 0


def test_image_after_complete_list_row_remains_valid() -> None:
    blocks = extract_blocks(
        [
            marker(
                "1.",
                y=200.0,
            ),
            item(
                "Blue stones.",
                y=202.0,
            ),
        ],
        images=[
            _image(
                y0=240.0,
                y1=260.0,
            )
        ],
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
    )

    assert tuple(block.kind for block in blocks)[-2:] == ("p", "image")


def test_image_before_complete_list_row_remains_valid() -> None:
    blocks = extract_blocks(
        [
            marker(
                "1.",
                y=200.0,
            ),
            item(
                "Blue stones.",
                y=202.0,
            ),
        ],
        images=[
            _image(
                y0=175.0,
                y1=185.0,
            )
        ],
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
    )

    assert tuple(block.kind for block in blocks)[-2:] == ("image", "p")


def test_image_still_resets_active_list_continuation_state() -> None:
    blocks = extract_blocks(
        [
            marker(
                "1.",
                y=200.0,
            ),
            item(
                "Blue stones.",
                y=202.0,
            ),
            item(
                "Independent first line.",
                y=300.0,
            ),
            item(
                "Independent second line.",
                y=317.0,
            ),
        ],
        images=[
            _image(
                y0=240.0,
                y1=260.0,
            )
        ],
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "Independent first line.",
        "Independent second line.",
    )

    assert sum(block.kind == "image" for block in blocks) == 1


def test_existing_missing_candidate_gate_is_not_weakened() -> None:
    page = pdf.normalize_pages(
        [
            raw_page(
                [
                    marker(
                        "1.",
                        y=200.0,
                    )
                ],
                images=[_image()],
            )
        ]
    )[0]

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf._merge_list_markers(
            page.lines,
            body_size=BODY,
            images=page.images,
        )

    assert str(excinfo.value) == ("isolated PDF list marker has missing or ambiguous item geometry")
