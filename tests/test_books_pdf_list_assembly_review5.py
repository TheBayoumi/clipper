"""Synthetic integration tests for hanging-indent list assembly."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest

from clipper.books import pdf_chapters as pdf

BODY = 14.4
SOURCE_SHA = "a" * 64

CONFIG = pdf.LayoutConfig(
    contents_start_page=1,
    contents_end_page=1,
    body_end_page_exclusive=3,
)


def raw_line(
    text: str,
    *,
    x: float,
    y: float,
    width: float,
    size: float = BODY,
    height: float = BODY,
    bold: bool = False,
) -> dict[str, object]:
    bbox = (x, y, x + width, y + height)

    return {
        "bbox": bbox,
        "dir": (1.0, 0.0),
        "wmode": 0,
        "spans": [
            {
                "text": text,
                "size": size,
                "font": ("Synthetic-Bold" if bold else "Synthetic"),
                "flags": 16 if bold else 0,
                "bbox": bbox,
            }
        ],
    }


def raw_page(
    lines: Sequence[dict[str, object]],
    *,
    images: Sequence[dict[str, object]] = (),
) -> pdf.PageDict:
    return {
        "width": 600.0,
        "height": 800.0,
        "blocks": [
            {
                "type": 0,
                "lines": list(lines),
            },
            *images,
        ],
    }


def centered_line(
    text: str,
    *,
    y: float,
    size: float,
    width: float = 180.0,
    bold: bool = False,
) -> dict[str, object]:
    return raw_line(
        text,
        x=300.0 - width / 2,
        y=y,
        width=width,
        size=size,
        height=size,
        bold=bold,
    )


def body_line(
    text: str,
    *,
    y: float,
    x: float = 60.0,
) -> dict[str, object]:
    return raw_line(
        text,
        x=x,
        y=y,
        width=230.0,
    )


def marker(
    text: str,
    *,
    y: float,
    x: float = 82.0,
    width: float = 14.0,
) -> dict[str, object]:
    return raw_line(
        text,
        x=x,
        y=y,
        width=width,
    )


def item(
    text: str,
    *,
    y: float,
    x: float = 130.0,
) -> dict[str, object]:
    return body_line(
        text,
        y=y,
        x=x,
    )


def contents_page() -> pdf.PageDict:
    return raw_page(
        [
            body_line(
                "1 Copper Gardens",
                y=70.0,
            )
        ]
    )


def chapter_page(
    lines: Sequence[dict[str, object]],
    *,
    images: Sequence[dict[str, object]] = (),
) -> pdf.PageDict:
    return raw_page(
        [
            centered_line(
                "1",
                y=35.0,
                size=BODY * 1.65,
                width=20.0,
            ),
            centered_line(
                "Copper Gardens",
                y=80.0,
                size=BODY * 1.65,
            ),
            body_line(
                "Synthetic opening paragraph.",
                y=150.0,
            ),
            *lines,
        ],
        images=images,
    )


def extract_blocks(
    lines: Sequence[dict[str, object]],
    *,
    images: Sequence[dict[str, object]] = (),
    following_page: pdf.PageDict | None = None,
) -> tuple[pdf.ExtractedBlock, ...]:
    pages = [
        contents_page(),
        chapter_page(
            lines,
            images=images,
        ),
    ]

    if following_page is not None:
        pages.append(following_page)

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=replace(
            CONFIG,
            body_end_page_exclusive=len(pages) + 1,
        ),
    )

    return result.chapters[0].blocks


def paragraphs(
    blocks: Sequence[pdf.ExtractedBlock],
) -> tuple[str, ...]:
    return tuple(block.text for block in blocks if block.kind == "p")


def test_merged_line_retains_original_item_left_edge() -> None:
    normalized = pdf.normalize_pages(
        [
            raw_page(
                [
                    marker("1.", y=200.0),
                    item("Blue stones.", y=200.0),
                ]
            )
        ]
    )[0]

    merged = pdf._merge_list_markers(
        normalized.lines,
        body_size=BODY,
    )

    assert len(merged) == 1
    assert merged[0].bbox[0] == 82.0
    assert merged[0].list_item_x0 == 130.0
    assert merged[0].text == "1. Blue stones."


def test_ordinary_line_has_no_list_continuation_evidence() -> None:
    normalized = pdf.normalize_pages(
        [
            raw_page(
                [
                    body_line(
                        "Ordinary text.",
                        y=200.0,
                    )
                ]
            )
        ]
    )[0]

    assert normalized.lines[0].list_item_x0 is None


def test_wrapped_item_becomes_one_paragraph() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("Blue stones", y=200.0),
            item("lie beside the river.", y=217.0),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones lie beside the river.",
    )


def test_item_state_survives_multiple_continuation_lines() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("Blue stones", y=200.0),
            item("lie beside", y=217.0),
            item("the quiet river.", y=234.0),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones lie beside the quiet river.",
    )


@pytest.mark.parametrize("continuation_x", [126.0, 130.0, 134.0])
def test_minor_item_indent_variation_is_accepted(
    continuation_x: float,
) -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("Blue stones", y=200.0),
            item(
                "remain visible.",
                y=217.0,
                x=continuation_x,
            ),
        ]
    )

    assert paragraphs(blocks)[-1] == ("1. Blue stones remain visible.")


def test_new_marker_replaces_previous_item_reference() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("Blue stones", y=200.0),
            item("remain visible.", y=217.0),
            marker("2.", y=244.0),
            item(
                "White flowers",
                y=244.0,
                x=145.0,
            ),
            item(
                "grow nearby.",
                y=261.0,
                x=145.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones remain visible.",
        "2. White flowers grow nearby.",
    )


def test_ordinary_margin_ends_active_list_item() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("Blue stones.", y=200.0),
            body_line("Ordinary paragraph", y=217.0),
            body_line("continues normally.", y=234.0),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "Ordinary paragraph continues normally.",
    )


def test_marker_column_ends_active_list_item() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("Blue stones.", y=200.0),
            body_line(
                "Separate indented paragraph.",
                y=217.0,
                x=82.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "Separate indented paragraph.",
    )


def test_large_vertical_gap_ends_list_item() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("Blue stones.", y=200.0),
            item(
                "Separate indented paragraph.",
                y=250.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "Separate indented paragraph.",
    )


def test_heading_resets_list_continuation_evidence() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("Blue stones.", y=200.0),
            centered_line(
                "GARDEN NOTES",
                y=235.0,
                size=BODY,
                bold=True,
            ),
            item(
                "Independent first line.",
                y=270.0,
            ),
            item(
                "Independent second line.",
                y=287.0,
            ),
        ]
    )

    assert any(block.kind == "h2" and block.text == "GARDEN NOTES" for block in blocks)

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "Independent first line.",
        "Independent second line.",
    )


def test_image_resets_list_continuation_evidence() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("Blue stones.", y=200.0),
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
            {
                "type": 1,
                "bbox": (60.0, 235.0, 180.0, 280.0),
                "image": b"synthetic-image",
                "ext": "png",
            }
        ],
    )

    assert sum(block.kind == "image" for block in blocks) == 1

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "Independent first line.",
        "Independent second line.",
    )


def test_physical_page_change_resets_list_evidence() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=700.0),
            item("Blue stones.", y=700.0),
        ],
        following_page=raw_page(
            [
                body_line(
                    "Independent paragraph.",
                    y=70.0,
                    x=130.0,
                ),
                body_line(
                    "Ordinary text.",
                    y=130.0,
                ),
            ]
        ),
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "Independent paragraph.",
        "Ordinary text.",
    )

    list_block = next(block for block in blocks if block.text == "1. Blue stones.")

    assert list_block.first_page == 2
    assert list_block.last_page == 2


def test_unrecognized_intermediate_indent_fails_closed() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"unproven PDF list continuation alignment",
    ):
        extract_blocks(
            [
                marker("1.", y=200.0),
                item("Blue stones", y=200.0),
                item(
                    "Ambiguous continuation.",
                    y=217.0,
                    x=105.0,
                ),
            ]
        )


def test_item_and_marker_alignment_conflict_fails_closed() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"ambiguous PDF list continuation alignment",
    ):
        extract_blocks(
            [
                marker(
                    "1.",
                    y=200.0,
                    x=82.0,
                    width=4.0,
                ),
                item(
                    "Blue stones",
                    y=200.0,
                    x=88.0,
                ),
                item(
                    "Ambiguous continuation.",
                    y=217.0,
                    x=85.0,
                ),
            ]
        )


def test_vertical_overlap_gate_remains_active() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"ambiguous PDF paragraph reading order",
    ):
        extract_blocks(
            [
                marker("1.", y=200.0),
                item("Blue stones", y=200.0),
                item(
                    "Overlapping continuation.",
                    y=207.0,
                ),
            ]
        )


def test_list_continuation_preserves_observed_hyphen() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("A synthetic inter-", y=200.0),
            item("national event.", y=217.0),
        ]
    )

    assert paragraphs(blocks)[-1] == ("1. A synthetic inter-national event.")


def test_list_continuation_preserves_em_dash_joining() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("Blue stones\u2014", y=200.0),
            item("white flowers.", y=217.0),
        ]
    )

    assert paragraphs(blocks)[-1] == ("1. Blue stones\u2014white flowers.")


def test_ordinary_paragraph_behavior_is_unchanged() -> None:
    blocks = extract_blocks(
        [
            body_line("Ordinary first line", y=200.0),
            body_line("continues normally.", y=217.0),
            body_line(
                "Independent indented paragraph.",
                y=234.0,
                x=85.0,
            ),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "Ordinary first line continues normally.",
        "Independent indented paragraph.",
    )


def test_unwrapped_list_items_remain_separate() -> None:
    blocks = extract_blocks(
        [
            marker("1.", y=200.0),
            item("Blue stones.", y=200.0),
            marker("2.", y=225.0),
            item("White flowers.", y=225.0),
        ]
    )

    assert paragraphs(blocks) == (
        "Synthetic opening paragraph.",
        "1. Blue stones.",
        "2. White flowers.",
    )


def normalized_body_line(
    *,
    x: float,
    y: float,
) -> pdf.Line:
    return pdf.normalize_pages(
        [
            raw_page(
                [
                    body_line(
                        "Synthetic text.",
                        x=x,
                        y=y,
                    )
                ]
            )
        ]
    )[0].lines[0]


def test_ordinary_paragraph_break_retains_old_indent_threshold() -> None:
    previous = normalized_body_line(x=60.0, y=100.0)
    current = normalized_body_line(x=80.0, y=117.0)

    assert pdf._paragraph_break(
        previous,
        current,
        margin=60.0,
        body_size=BODY,
        config=CONFIG,
    )


def test_list_continuation_overrides_ordinary_indent_break() -> None:
    previous = normalized_body_line(x=130.0, y=100.0)
    current = normalized_body_line(x=130.0, y=117.0)

    state = pdf.ListContinuationEvidence(
        page=1,
        marker_x0=82.0,
        item_x0=130.0,
    )

    assert not pdf._paragraph_break(
        previous,
        current,
        margin=60.0,
        body_size=BODY,
        config=CONFIG,
        list_continuation=state,
    )


def test_list_item_aligned_with_page_margin_is_ambiguous() -> None:
    previous = normalized_body_line(x=130.0, y=100.0)
    current = normalized_body_line(x=130.0, y=117.0)

    state = pdf.ListContinuationEvidence(
        page=1,
        marker_x0=82.0,
        item_x0=130.0,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"ambiguous PDF list continuation alignment",
    ):
        pdf._paragraph_break(
            previous,
            current,
            margin=130.0,
            body_size=BODY,
            config=CONFIG,
            list_continuation=state,
        )


def test_stale_list_page_evidence_cannot_join_lines() -> None:
    previous = normalized_body_line(x=130.0, y=100.0)
    current = normalized_body_line(x=130.0, y=117.0)

    state = pdf.ListContinuationEvidence(
        page=2,
        marker_x0=82.0,
        item_x0=130.0,
    )

    assert pdf._paragraph_break(
        previous,
        current,
        margin=60.0,
        body_size=BODY,
        config=CONFIG,
        list_continuation=state,
    )


def test_paragraph_break_preserves_physical_page_boundary() -> None:
    previous = normalized_body_line(x=130.0, y=100.0)

    current = replace(
        normalized_body_line(x=130.0, y=117.0),
        page=2,
    )

    state = pdf.ListContinuationEvidence(
        page=1,
        marker_x0=82.0,
        item_x0=130.0,
    )

    assert pdf._paragraph_break(
        previous,
        current,
        margin=60.0,
        body_size=BODY,
        config=CONFIG,
        list_continuation=state,
    )
