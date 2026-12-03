# FILE: tests/test_books_pdf_list_geometry_review7.py
# ADD new file.

"""Regression tests for bounded list ownership and reading order."""

from __future__ import annotations

import pytest
from test_books_pdf_inline_lists_review6 import (
    _fused_line,
    _inline_line,
    _normalize_line,
)
from test_books_pdf_list_assembly_review5 import (
    BODY,
    CONFIG,
    body_line,
    extract_blocks,
    item,
    marker,
    paragraphs,
    raw_line,
    raw_page,
)
from test_books_pdf_list_columns_review6 import _classify
from test_books_pdf_list_images_review6 import _image

from clipper.books import pdf_chapters as pdf

# R7-5: continuation must remain within its independently bounded column.


def test_outward_raw_alignment_cannot_bypass_bounded_tolerance() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        _classify(
            marker_x=60.0,
            item_x=76.0,
            margin=50.0,
            current_x=85.0,
        )

    assert str(excinfo.value) == ("unproven PDF list continuation alignment")


def test_outward_alignment_inside_bound_remains_valid() -> None:
    assert (
        _classify(
            marker_x=60.0,
            item_x=76.0,
            margin=50.0,
            current_x=83.0,
        )
        == "continue"
    )


def test_exact_item_column_remains_valid() -> None:
    assert (
        _classify(
            marker_x=60.0,
            item_x=76.0,
            margin=50.0,
            current_x=76.0,
        )
        == "continue"
    )


def test_public_extraction_rejects_wrap_outside_bounded_column() -> None:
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
                    x=76.0,
                    y=200.0,
                ),
                item(
                    "Unproven continuation.",
                    x=85.0,
                    y=217.0,
                ),
            ]
        )

    assert str(excinfo.value) == ("unproven PDF list continuation alignment")


# R7-6: inline evidence must not cross an unsupported horizontal gutter.


def test_inline_cross_gutter_gap_is_rejected() -> None:
    line = _normalize_line(
        _inline_line(
            "1.",
            "Independent right column text",
            marker_x=82.0,
            marker_width=14.0,
            item_x=330.0,
        )
    )

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf._inline_list_continuation(
            line,
            body_size=BODY,
        )

    assert str(excinfo.value) == ("inline PDF list marker exceeds supported item gap")


def test_public_extraction_cannot_absorb_inline_right_column() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        extract_blocks(
            [
                _inline_line(
                    "1.",
                    "Independent right column text",
                    item_x=330.0,
                ),
                item(
                    "Independent right continuation.",
                    x=330.0,
                    y=217.0,
                ),
            ]
        )

    assert str(excinfo.value) == ("inline PDF list marker exceeds supported item gap")


def test_inline_gap_at_supported_maximum_remains_valid() -> None:
    marker_right = 96.0
    item_x = marker_right + pdf._LIST_MAX_GAP_EM * BODY

    line = _normalize_line(
        _inline_line(
            "1.",
            "Blue stones.",
            item_x=item_x,
        )
    )

    evidence = pdf._inline_list_continuation(
        line,
        body_size=BODY,
    )

    assert evidence.item_x0 == item_x


def test_ordinary_inline_item_wrap_remains_valid() -> None:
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


# R7-7: a proven ordinary margin can end an unproven inline item.


def test_fused_inline_item_followed_by_left_margin_breaks_cleanly() -> None:
    blocks = extract_blocks(
        [
            _fused_line("1. Blue stones."),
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


def test_fused_inline_item_with_unknown_hanging_indent_still_rejects() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        extract_blocks(
            [
                _fused_line("1. Blue stones"),
                item(
                    "Unproven continuation.",
                    x=130.0,
                    y=217.0,
                ),
            ]
        )

    assert str(excinfo.value) == ("unproven PDF list continuation alignment")


def test_unknown_item_column_does_not_authorize_near_marker_break() -> None:
    previous = _normalize_line(
        _fused_line(
            "1. Blue stones.",
            y=200.0,
        )
    )

    current = _normalize_line(
        body_line(
            "Ambiguous continuation.",
            x=79.0,
            y=217.0,
        )
    )

    state = pdf.ListContinuationEvidence(
        page=1,
        marker_x0=82.0,
        item_x0=None,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"unproven PDF list continuation alignment",
    ):
        pdf._classify_list_continuation(
            state,
            previous,
            current,
            margin=79.0,
            body_size=BODY,
            config=CONFIG,
        )


# R7-8: inline and standalone pairs share the image corridor gate.


def test_inline_image_inside_marker_item_gap_rejects() -> None:
    page = pdf.normalize_pages(
        [
            raw_page(
                [
                    _inline_line(
                        "1.",
                        "Blue stones.",
                    )
                ],
                images=[
                    _image(
                        x0=105.0,
                        x1=120.0,
                        y0=201.0,
                        y1=210.0,
                    )
                ],
            )
        ]
    )[0]

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf._inline_list_continuation(
            page.lines[0],
            body_size=BODY,
            images=page.images,
        )

    assert str(excinfo.value) == ("image interrupts PDF list marker and item row")


def test_public_extraction_rejects_inline_image_corridor() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        extract_blocks(
            [
                _inline_line(
                    "1.",
                    "Blue stones.",
                )
            ],
            images=[
                _image(
                    x0=105.0,
                    x1=120.0,
                    y0=201.0,
                    y1=210.0,
                )
            ],
        )

    assert str(excinfo.value) == ("image interrupts PDF list marker and item row")


def test_inline_image_after_completed_row_remains_valid() -> None:
    blocks = extract_blocks(
        [
            _inline_line(
                "1.",
                "Blue stones.",
            )
        ],
        images=[
            _image(
                y0=240.0,
                y1=260.0,
            )
        ],
    )

    assert paragraphs(blocks)[-1] == "1. Blue stones."
    assert tuple(block.kind for block in blocks)[-2:] == ("p", "image")


# R7-9: a proven side image must not split a wrapped list.


def test_right_side_image_does_not_split_proven_list_wrap() -> None:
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
                "lie beside the river.",
                y=217.0,
            ),
        ],
        images=[
            _image(
                x0=400.0,
                x1=450.0,
                y0=215.0,
                y1=230.0,
            )
        ],
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones lie beside the river.",
    )

    assert tuple(block.kind for block in blocks)[-2:] == ("p", "image")

    image_blocks = tuple(block for block in blocks if block.kind == "image")

    assert len(image_blocks) == 1
    assert image_blocks[0].first_page == 2
    assert image_blocks[0].last_page == 2


def test_side_image_preserves_multiple_inline_wraps() -> None:
    blocks = extract_blocks(
        [
            _inline_line(
                "1.",
                "Blue stones",
            ),
            item(
                "lie beside",
                y=217.0,
            ),
            item(
                "the quiet river.",
                y=234.0,
            ),
        ],
        images=[
            _image(
                x0=400.0,
                x1=450.0,
                y0=215.0,
                y1=245.0,
            )
        ],
    )

    assert paragraphs(blocks)[-1] == ("1. Blue stones lie beside the quiet river.")

    assert sum(block.kind == "image" for block in blocks) == 1


def test_image_overlapping_list_text_rejects_unproven_reading_order() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        extract_blocks(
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
                    "lie beside the river.",
                    y=217.0,
                ),
            ],
            images=[
                _image(
                    x0=340.0,
                    x1=390.0,
                    y0=215.0,
                    y1=230.0,
                )
            ],
        )

    assert str(excinfo.value) == ("ambiguous PDF list image reading order")


def test_later_wrap_cannot_expand_into_deferred_image() -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        extract_blocks(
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
                    "lie beside",
                    y=217.0,
                ),
                raw_line(
                    "a much wider continuation.",
                    x=130.0,
                    y=234.0,
                    width=300.0,
                ),
            ],
            images=[
                _image(
                    x0=400.0,
                    x1=450.0,
                    y0=215.0,
                    y1=245.0,
                )
            ],
        )

    assert str(excinfo.value) == ("ambiguous PDF list image reading order")


def test_image_before_independent_paragraph_still_flushes_list() -> None:
    blocks = extract_blocks(
        [
            marker(
                "1.",
                y=200.0,
            ),
            item(
                "Blue stones.",
                y=200.0,
            ),
            body_line(
                "Independent paragraph.",
                x=60.0,
                y=250.0,
            ),
        ],
        images=[
            _image(
                x0=400.0,
                x1=450.0,
                y0=220.0,
                y1=240.0,
            )
        ],
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "Independent paragraph.",
    )

    assert tuple(block.kind for block in blocks)[-3:] == ("p", "image", "p")


# R7-10: column qualification must precede list ownership.


def _two_column_lines() -> list[dict[str, object]]:
    return [
        body_line(
            "Additional left column introduction.",
            x=60.0,
            y=175.0,
        ),
        marker(
            "1.",
            x=82.0,
            y=200.0,
            width=14.0,
        ),
        raw_line(
            "Blue stones",
            x=130.0,
            y=200.0,
            width=140.0,
        ),
        raw_line(
            "Right column first line.",
            x=350.0,
            y=200.0,
            width=180.0,
        ),
        raw_line(
            "lie beside the river.",
            x=130.0,
            y=217.0,
            width=140.0,
        ),
        raw_line(
            "Right column second line.",
            x=350.0,
            y=217.0,
            width=180.0,
        ),
        body_line(
            "Left column final paragraph.",
            x=60.0,
            y=260.0,
        ),
    ]


def test_independent_right_column_has_repeated_row_evidence() -> None:
    page = pdf.normalize_pages([raw_page(_two_column_lines())])[0]

    split = pdf._verified_list_column_split(
        page.lines,
        body_size=BODY,
        config=CONFIG,
    )

    assert split is not None
    assert 290.0 < split < 350.0

    flows = pdf._list_page_flows(
        page,
        page.lines,
        body_size=BODY,
        config=CONFIG,
    )

    assert len(flows) == 2

    left, right = flows

    assert all(line.bbox[2] <= split for line in left[0])

    assert all(line.bbox[0] >= split for line in right[0])

    assert len(left[0]) + len(right[0]) == len(page.lines)


def test_public_extraction_preserves_two_column_list_reading_order() -> None:
    blocks = extract_blocks(_two_column_lines())

    observed = paragraphs(blocks)

    assert "1. Blue stones lie beside the river." in observed

    list_index = observed.index("1. Blue stones lie beside the river.")

    final_left_index = observed.index("Left column final paragraph.")

    first_right_index = next(
        index for index, text in enumerate(observed) if text.startswith("Right column first line.")
    )

    assert list_index < final_left_index < first_right_index

    text = " ".join(observed)

    assert text.count("Blue stones") == 1
    assert text.count("lie beside the river.") == 1
    assert text.count("Right column first line.") == 1
    assert text.count("Right column second line.") == 1


def test_single_distant_fragment_is_not_verified_column() -> None:
    lines = [
        marker(
            "1.",
            x=82.0,
            y=200.0,
            width=14.0,
        ),
        raw_line(
            "Blue stones.",
            x=130.0,
            y=200.0,
            width=140.0,
        ),
        raw_line(
            "Competing fragment.",
            x=350.0,
            y=200.0,
            width=180.0,
        ),
    ]

    page = pdf.normalize_pages([raw_page(lines)])[0]

    assert (
        pdf._verified_list_column_split(
            page.lines,
            body_size=BODY,
            config=CONFIG,
        )
        is None
    )

    with pytest.raises(pdf.ExtractionError) as excinfo:
        extract_blocks(lines)

    assert str(excinfo.value) == ("isolated PDF list marker has competing same-row text")


def test_line_crossing_proposed_gutter_prevents_column_partition() -> None:
    lines = _two_column_lines()

    lines.append(
        raw_line(
            "Unproven cross-column material.",
            x=60.0,
            y=300.0,
            width=450.0,
        )
    )

    page = pdf.normalize_pages([raw_page(lines)])[0]

    assert (
        pdf._verified_list_column_split(
            page.lines,
            body_size=BODY,
            config=CONFIG,
        )
        is None
    )


def test_image_crossing_verified_column_boundary_rejects() -> None:
    page = pdf.normalize_pages(
        [
            raw_page(
                _two_column_lines(),
                images=[
                    _image(
                        x0=300.0,
                        x1=340.0,
                        y0=300.0,
                        y1=330.0,
                    )
                ],
            )
        ]
    )[0]

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf._list_page_flows(
            page,
            page.lines,
            body_size=BODY,
            config=CONFIG,
        )

    assert str(excinfo.value) == ("image crosses PDF list column boundary")


def test_same_row_competitor_inside_list_column_remains_fatal() -> None:
    lines = _two_column_lines()

    lines.append(
        raw_line(
            "Competing left fragment.",
            x=275.0,
            y=200.0,
            width=12.0,
        )
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"isolated PDF list marker has competing same-row text",
    ):
        extract_blocks(lines)
