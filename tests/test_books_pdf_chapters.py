"""Synthetic qualification of deterministic PDF chapter extraction."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from clipper.books import pdf_chapters as pdf

SOURCE_SHA = hashlib.sha256(b"synthetic-pdf-source").hexdigest()
OTHER_SHA = hashlib.sha256(b"different-synthetic-source").hexdigest()

BODY = 14.0
PAGE_WIDTH = 600.0
PAGE_HEIGHT = 800.0

CONFIG = pdf.LayoutConfig(
    contents_start_page=1,
    contents_end_page=1,
    body_end_page_exclusive=5,
)


# ---------------------------------------------------------------------------
# Synthetic geometry constructors
# ---------------------------------------------------------------------------


def span(
    text: str,
    *,
    x: float = 60.0,
    y: float = 100.0,
    size: float = BODY,
    width: float | None = None,
    height: float | None = None,
    bold: bool = False,
    italic: bool = False,
    font: str | None = None,
) -> dict[str, Any]:
    actual_width = width if width is not None else max(1.0, len(text) * size * 0.48)
    actual_height = height if height is not None else size
    return {
        "text": text,
        "size": size,
        "flags": (16 if bold else 0) | (2 if italic else 0),
        "font": font if font is not None else ("Test-Bold" if bold else "Test-Regular"),
        "bbox": (x, y, x + actual_width, y + actual_height),
    }


def line(*spans: dict[str, Any]) -> dict[str, Any]:
    return {
        "dir": (1.0, 0.0),
        "wmode": 0,
        "spans": list(spans),
    }


def text_line(
    text: str,
    *,
    y: float = 100.0,
    x: float = 60.0,
    size: float = BODY,
    bold: bool = False,
    centered: bool = False,
    italic: bool = False,
) -> dict[str, Any]:
    width = max(1.0, len(text) * size * 0.48)
    if centered:
        x = (PAGE_WIDTH - width) / 2
    return line(
        span(
            text,
            x=x,
            y=y,
            size=size,
            width=width,
            bold=bold,
            italic=italic,
        )
    )


def text_block(*lines: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": 0,
        "lines": list(lines),
    }


def image_block(
    *,
    y: float = 450.0,
    data: bytes = b"synthetic-image-bytes",
) -> dict[str, Any]:
    return {
        "type": 1,
        "bbox": (60.0, y, 220.0, y + 80.0),
        "image": data,
        "ext": "png",
    }


def page(*blocks: dict[str, Any]) -> dict[str, Any]:
    return {
        "width": PAGE_WIDTH,
        "height": PAGE_HEIGHT,
        "blocks": list(blocks),
    }


def contents(
    entries: Sequence[tuple[int, str]] = (
        (1, "Copper Gardens"),
        (2, "Silver Rivers"),
        (3, "Golden Towers"),
    ),
) -> dict[str, Any]:
    lines = [
        text_line("Contents", y=40.0, size=BODY * 1.65, centered=True),
        text_line("PART ONE", y=80.0, bold=True),
    ]
    for index, (number, title) in enumerate(entries):
        lines.append(
            text_line(
                f"{number}. {title}",
                y=120.0 + 30.0 * index,
            )
        )
    return page(text_block(*lines))


def opening(number: int, title: str) -> list[dict[str, Any]]:
    return [
        text_line(
            str(number),
            y=35.0,
            size=BODY * 1.65,
            centered=True,
        ),
        text_line(
            title,
            y=75.0,
            size=BODY * 1.65,
            centered=True,
        ),
    ]


def plain_chapter(
    number: int,
    title: str,
    *body_lines: dict[str, Any],
) -> dict[str, Any]:
    return page(text_block(*opening(number, title), *body_lines))


def regular_body(
    *,
    y: float = 150.0,
    text: str = "Quiet stones sit beside a narrow garden path.",
) -> dict[str, Any]:
    return text_line(text, y=y)


def drop_cap_lines() -> list[dict[str, Any]]:
    """The oversized initial is emitted before the smaller continuation."""
    return [
        line(
            span(
                "G",
                x=60.0,
                y=140.0,
                size=BODY * 1.85,
                width=17.0,
                height=27.0,
                bold=True,
            ),
            span(
                "ARDEN stones shine.",
                x=77.5,
                y=144.0,
                width=155.0,
            ),
        ),
        text_line("Small birds visit the path.", y=172.0),
    ]


def rich_chapter() -> dict[str, Any]:
    return page(
        text_block(
            *opening(1, "Copper Gardens"),
            *drop_cap_lines(),
            text_line("Flowers grow beside the wall.", y=190.0),
            text_line(
                "A separate paragraph starts here.",
                y=208.0,
                x=74.0,
            ),
            text_line("Another ordinary line follows.", y=226.0),
            text_line("GARDEN DETAILS", y=275.0, bold=True, centered=True),
            line(
                span("The ", x=60.0, y=305.0, width=28.0),
                span(
                    "bright",
                    x=88.0,
                    y=305.0,
                    width=42.0,
                    italic=True,
                ),
                span(" stones remain.", x=130.0, y=305.0, width=100.0),
            ),
            text_line(
                "Small heading",
                y=350.0,
                size=BODY * 0.75,
                bold=True,
            ),
            text_line(
                "Small sidebar words.",
                y=370.0,
                size=BODY * 0.75,
            ),
            text_line(
                "Tiny figure labels.",
                y=405.0,
                size=BODY * 0.40,
            ),
        ),
        image_block(y=440.0),
        text_block(
            text_line(
                "Chapter summary",
                y=560.0,
                size=BODY * 1.40,
                bold=True,
            ),
            text_line("Gardens contain paths and stones.", y=600.0),
        ),
    )


def document() -> list[dict[str, Any]]:
    return [
        contents(),
        rich_chapter(),
        plain_chapter(
            2,
            "Silver Rivers",
            regular_body(text="Water passes through a quiet valley."),
            regular_body(
                y=168.0,
                text="Several birds gather beside the water.",
            ),
        ),
        plain_chapter(
            3,
            "Golden Towers",
            regular_body(text="Tall towers stand beside a garden."),
            regular_body(
                y=168.0,
                text="Evening light falls across the walls.",
            ),
        ),
    ]


def extract(
    pages: Sequence[pdf.PageDict] | None = None,
    *,
    config: pdf.LayoutConfig = CONFIG,
    resolutions: pdf.HyphenResolutions | None = None,
    chapter_numbers: Sequence[int] | None = None,
    source_sha256: str = SOURCE_SHA,
) -> pdf.ExtractionResult:
    return pdf.extract_chapters(
        document() if pages is None else pages,
        config=config,
        resolutions=resolutions,
        source_sha256=source_sha256,
        chapter_numbers=chapter_numbers,
    )


def canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def resolution_payload(
    entries: dict[str, object] | None = None,
    *,
    prefixes: Sequence[str] = ("self", "re"),
    source_sha256: str = SOURCE_SHA,
) -> dict[str, Any]:
    return {
        "schema": pdf.RESOLUTION_SCHEMA,
        "source_sha256": source_sha256,
        "prefixes": list(prefixes),
        "resolutions": {} if entries is None else entries,
    }


def reviewed(
    entries: dict[str, object],
    *,
    prefixes: Sequence[str] = ("self", "re"),
) -> pdf.HyphenResolutions:
    return pdf.parse_hyphen_resolutions(
        canonical(resolution_payload(entries, prefixes=prefixes)),
        source_sha256=SOURCE_SHA,
    )


def normalized_line(
    text: str,
    **kwargs: Any,
) -> pdf.Line:
    pages = pdf.normalize_pages([page(text_block(text_line(text, **kwargs)))])
    return pages[0].lines[0]


# ---------------------------------------------------------------------------
# Positive extraction and deterministic identity
# ---------------------------------------------------------------------------


def test_complete_document_produces_three_typed_chapters() -> None:
    result = extract()

    assert result.body_size == pytest.approx(BODY)
    assert result.source_sha256 == SOURCE_SHA

    assert [chapter.number for chapter in result.chapters] == [1, 2, 3]
    assert [chapter.section_id for chapter in result.chapters] == [
        "pdf-chapter-0001",
        "pdf-chapter-0002",
        "pdf-chapter-0003",
    ]

    assert [(chapter.first_page, chapter.last_page) for chapter in result.chapters] == [
        (2, 2),
        (3, 3),
        (4, 4),
    ]

    first = result.chapters[0]
    kinds = {block.kind for block in first.blocks}

    assert kinds == {
        "h1",
        "h2",
        "h3",
        "p",
        "caption",
        "figcaption",
        "image",
    }

    assert first.blocks[0].text == "1"
    assert first.blocks[1].text == "Copper Gardens"

    for chapter in result.chapters:
        assert chapter.diagnostics.word_count > 0

        for index, block in enumerate(chapter.blocks, start=1):
            assert block.anchor == f"{chapter.section_id}:b{index:04d}"
            assert block.section_id == chapter.section_id
            assert block.first_page == chapter.first_page
            assert block.last_page == chapter.last_page

        assert sum(count for _, count in chapter.diagnostics.block_counts) == len(chapter.blocks)


def test_image_payload_and_hash_are_preserved() -> None:
    chapter = extract().chapters[0]
    image = next(block for block in chapter.blocks if block.kind == "image")

    assert image.text == ""
    assert image.image_extension == "png"
    assert image.image_data == b"synthetic-image-bytes"
    assert image.image_sha256 == hashlib.sha256(b"synthetic-image-bytes").hexdigest()

    assert chapter.diagnostics.warnings == ("IMAGE_TEXT_REVIEW_REQUIRED",)

    assert extract().chapters[1].diagnostics.warnings == ()


def test_paragraph_wrap_indent_and_vertical_gap() -> None:
    chapter = extract().chapters[0]
    paragraphs = [block.text for block in chapter.blocks if block.kind == "p"]

    assert any("GARDEN stones shine." in text for text in paragraphs)
    assert any(
        "Small birds visit the path. Flowers grow beside the wall." in text for text in paragraphs
    )
    assert "A separate paragraph starts here. Another ordinary line follows." in paragraphs

    assert "The bright stones remain." in paragraphs
    assert "Gardens contain paths and stones." in paragraphs


def test_selected_chapters_preserve_document_order() -> None:
    result = extract(chapter_numbers=(3, 1))

    assert [chapter.number for chapter in result.chapters] == [1, 3]


def test_deterministic_content_diagnostics_and_hash() -> None:
    left = extract(document())
    right = extract(document())

    assert left == right
    assert left.fingerprint == right.fingerprint
    assert canonical(left.diagnostics()) == canonical(right.diagnostics())

    assert [chapter.diagnostics.content_sha256 for chapter in left.chapters] == [
        chapter.diagnostics.content_sha256 for chapter in right.chapters
    ]


def test_layout_configuration_participates_in_identity() -> None:
    left = extract()
    right = extract(config=replace(CONFIG, paragraph_gap_em=0.50))

    assert left.config_sha256 != right.config_sha256
    assert left.fingerprint != right.fingerprint


def test_source_sha_participates_in_identity() -> None:
    left = extract()
    right = extract(source_sha256=OTHER_SHA)

    assert left.source_sha256 != right.source_sha256
    assert left.fingerprint != right.fingerprint


def test_diagnostics_exclude_private_source_text() -> None:
    result = extract()
    diagnostic_bytes = canonical(result.diagnostics())

    for chapter in result.chapters:
        assert chapter.title.encode() not in diagnostic_bytes

        for block in chapter.blocks:
            if len(block.text) > 8:
                assert block.text.encode() not in diagnostic_bytes

    for forbidden in (
        b"synthetic-image-bytes",
        b"GARDEN stones shine.",
        b"Small sidebar words.",
        b"Tiny figure labels.",
        b"Copper Gardens",
    ):
        assert forbidden not in diagnostic_bytes

    assert b"source_sha256" in diagnostic_bytes
    assert b"content_sha256" in diagnostic_bytes
    assert b"block_counts" in diagnostic_bytes
    assert b"glyph_count" in diagnostic_bytes
    assert b"drop_cap_geometry" in diagnostic_bytes


def test_source_path_for_single_and_multiple_pages() -> None:
    block = extract().chapters[0].blocks[0]

    assert block.source_path == "pdf/page-0002"

    spanning = replace(block, last_page=3)

    assert spanning.source_path == "pdf/page-0002-0003"


# ---------------------------------------------------------------------------
# Contents parsing and chapter boundary failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "entries",
    [
        ((1, "Copper Gardens"), (3, "Golden Towers")),
        ((2, "Silver Rivers"),),
        ((1, "Copper Gardens"), (1, "Silver Rivers")),
    ],
)
def test_contents_numbering_gap_or_duplicate(
    entries: Sequence[tuple[int, str]],
) -> None:
    pages = document()
    pages[0] = contents(entries)

    with pytest.raises(pdf.ExtractionError, match="numbering"):
        extract(pages)


def test_duplicate_contents_title_fails() -> None:
    pages = document()
    pages[0] = contents(
        (
            (1, "Copper Gardens"),
            (2, "copper gardens"),
            (3, "Golden Towers"),
        )
    )

    with pytest.raises(pdf.ExtractionError, match="duplicate or empty"):
        extract(pages)


def test_contents_without_numbered_chapters_fails() -> None:
    pages = document()
    pages[0] = page(text_block(text_line("Contents")))

    with pytest.raises(pdf.ExtractionError, match="no numbered chapters"):
        extract(pages)


def test_contents_accepts_parenthesized_number_separator() -> None:
    raw = page(
        text_block(
            text_line("1) Copper Gardens", y=40.0),
            text_line("PART TWO", y=65.0),
            text_line("2 Silver Rivers", y=90.0),
        )
    )
    pages = pdf.normalize_pages([raw, document()[1]])

    titles = pdf.parse_contents(
        pages,
        replace(CONFIG, body_end_page_exclusive=3),
    )

    assert titles == (
        pdf.ChapterTitle(1, "Copper Gardens"),
        pdf.ChapterTitle(2, "Silver Rivers"),
    )


def test_contents_can_span_multiple_pages() -> None:
    raw = [
        page(text_block(text_line("1 Copper Gardens"))),
        page(text_block(text_line("2 Silver Rivers"))),
        document()[1],
        document()[2],
    ]
    config = pdf.LayoutConfig(1, 2, 5)
    pages = pdf.normalize_pages(raw)

    assert [title.number for title in pdf.parse_contents(pages, config)] == [1, 2]


def test_missing_chapter_title_fails() -> None:
    pages = document()
    pages[2] = plain_chapter(
        2,
        "Unknown Synthetic Title",
        regular_body(),
    )

    with pytest.raises(
        pdf.ExtractionError, match=r"complete PDF body opening is absent from contents"
    ):
        extract(pages)


def test_duplicate_chapter_opening_fails() -> None:
    pages = document()
    pages.insert(3, pages[2])

    with pytest.raises(pdf.ExtractionError, match="more than once"):
        extract(
            pages,
            config=replace(CONFIG, body_end_page_exclusive=6),
        )


def test_chapters_out_of_order_fail() -> None:
    pages = document()
    pages[1], pages[2] = pages[2], pages[1]

    with pytest.raises(pdf.ExtractionError, match="out of order"):
        extract(pages)


def test_chapter_opening_overlaps_previous_text() -> None:
    pages = document()
    pages[2] = page(
        text_block(
            text_line("Earlier chapter material.", y=5.0),
            *opening(2, "Silver Rivers"),
            regular_body(),
        )
    )

    with pytest.raises(pdf.ExtractionError, match="overlaps"):
        extract(pages)


def test_two_openings_on_same_page_fail_closed() -> None:
    pages = document()

    later = [
        text_line(
            "2",
            y=400.0,
            size=BODY * 1.65,
            centered=True,
        ),
        text_line(
            "Silver Rivers",
            y=440.0,
            size=BODY * 1.65,
            centered=True,
        ),
        regular_body(y=490.0),
    ]

    pages[1] = page(
        text_block(
            *opening(1, "Copper Gardens"),
            regular_body(),
            *later,
        )
    )
    del pages[2]

    with pytest.raises(pdf.ExtractionError, match="overlaps"):
        extract(
            pages,
            config=replace(CONFIG, body_end_page_exclusive=4),
        )


def test_chapter_title_without_number_fails() -> None:
    pages = document()
    pages[2] = page(
        text_block(
            text_line(
                "Silver Rivers",
                y=75.0,
                size=BODY * 1.65,
                centered=True,
            ),
            regular_body(),
        )
    )

    with pytest.raises(pdf.ExtractionError, match="no number line"):
        extract(pages)


@pytest.mark.parametrize(
    "number_text,centered,message",
    [
        ("9", True, "number mismatch"),
        ("not a number", True, "chapter 2 opening not found"),
        ("2", False, "number mismatch"),
    ],
)
def test_invalid_opening_number_line(
    number_text: str,
    centered: bool,
    message: str,
) -> None:
    pages = document()
    pages[2] = page(
        text_block(
            text_line(
                number_text,
                y=35.0,
                size=BODY * 1.65,
                centered=centered,
            ),
            opening(2, "Silver Rivers")[1],
            regular_body(),
        )
    )

    with pytest.raises(pdf.ExtractionError, match=message):
        extract(pages)


@pytest.mark.parametrize(
    "size,bold,centered",
    [
        (BODY, False, True),
        (BODY * 1.65, True, True),
        (BODY * 1.65, False, False),
        (BODY * 2.0, False, True),
    ],
)
def test_title_requires_opening_typography(
    size: float,
    bold: bool,
    centered: bool,
) -> None:
    pages = document()
    pages[2] = page(
        text_block(
            opening(2, "Silver Rivers")[0],
            text_line(
                "Silver Rivers",
                y=75.0,
                size=size,
                bold=bold,
                centered=centered,
            ),
            regular_body(),
        )
    )

    with pytest.raises(pdf.ExtractionError, match="opening not found"):
        extract(pages)


def test_chapter_with_only_heading_has_no_body() -> None:
    pages = document()
    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        text_line(
            "CHAPTER DETAILS",
            y=150.0,
            bold=True,
            centered=True,
        ),
    )

    with pytest.raises(pdf.ExtractionError, match="zero body words"):
        extract(pages)


def test_chapter_with_only_number_and_title_is_rejected() -> None:
    pages = document()
    pages[2] = plain_chapter(2, "Silver Rivers")

    with pytest.raises(pdf.ExtractionError, match="empty physical page"):
        extract(pages)


def test_zero_body_words_detected_in_unselected_chapter() -> None:
    pages = document()
    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        text_line("12345", y=150.0),
    )

    with pytest.raises(pdf.ExtractionError, match="zero body words"):
        extract(pages, chapter_numbers=(1,))


def test_blank_page_inside_chapter_is_rejected() -> None:
    pages = document()
    pages.insert(2, page())

    with pytest.raises(pdf.ExtractionError, match="empty physical page"):
        extract(
            pages,
            config=replace(CONFIG, body_end_page_exclusive=6),
        )


def test_multiple_pages_belong_to_same_chapter() -> None:
    pages = document()
    pages.insert(
        2,
        page(
            text_block(
                regular_body(text="Additional garden material appears."),
            )
        ),
    )

    result = extract(
        pages,
        config=replace(CONFIG, body_end_page_exclusive=6),
    )

    first = result.chapters[0]

    assert (first.first_page, first.last_page) == (2, 3)
    assert first.blocks[-1].first_page == 3
    assert first.blocks[-1].last_page == 3


def test_endnotes_are_not_interpreted_as_chapter_openings() -> None:
    pages = document()
    pages.append(
        page(
            text_block(
                text_line(
                    "Endnotes",
                    y=35.0,
                    size=BODY * 1.40,
                    bold=True,
                    centered=True,
                ),
                *[
                    text_line(
                        str(number),
                        y=100.0 + 50.0 * index,
                        size=BODY * 1.65,
                        centered=True,
                    )
                    for index, number in enumerate((1, 2, 3))
                ],
                regular_body(y=350.0),
            )
        )
    )
    pages.append(
        plain_chapter(
            1,
            "Copper Gardens",
            regular_body(),
        )
    )

    result = extract(
        pages,
        config=replace(CONFIG, body_end_page_exclusive=None),
    )

    assert len(result.chapters) == 3
    assert result.chapters[-1].last_page == 4


def test_missing_final_body_boundary_fails() -> None:
    with pytest.raises(pdf.ExtractionError, match="exclusive end page"):
        extract(config=replace(CONFIG, body_end_page_exclusive=None))


def test_terminal_heading_inside_body_page_fails() -> None:
    pages = document()
    pages.append(
        page(
            text_block(
                regular_body(y=50.0),
                text_line(
                    "Endnotes",
                    y=200.0,
                    size=BODY * 1.40,
                    bold=True,
                    centered=True,
                ),
            )
        )
    )

    with pytest.raises(pdf.ExtractionError, match="shares a body page"):
        extract(
            pages,
            config=replace(CONFIG, body_end_page_exclusive=None),
        )


def test_explicit_body_range_cannot_include_back_matter() -> None:
    pages = document()
    pages.append(
        page(
            text_block(
                text_line(
                    "References",
                    size=BODY * 1.40,
                    bold=True,
                    centered=True,
                ),
                regular_body(y=150.0),
            )
        )
    )

    with pytest.raises(pdf.ExtractionError, match="back matter occurs"):
        extract(
            pages,
            config=replace(CONFIG, body_end_page_exclusive=6),
        )


@pytest.mark.parametrize(
    "selection",
    [
        (),
        (0,),
        (-1,),
        (True,),
        (1, 1),
        (4,),
    ],
)
def test_invalid_chapter_selection(
    selection: Sequence[int],
) -> None:
    with pytest.raises(pdf.ExtractionError, match="chapter selection"):
        extract(chapter_numbers=selection)


# ---------------------------------------------------------------------------
# Layout validation and typography
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"contents_start_page": 0},
        {"contents_start_page": True},
        {"contents_end_page": True},
        {"contents_start_page": 2},
        {"contents_end_page": 4},
        {"body_end_page_exclusive": 2},
        {"body_end_page_exclusive": 6},
        {"body_end_page_exclusive": True},
    ],
)
def test_invalid_layout_page_bounds(
    changes: dict[str, Any],
) -> None:
    with pytest.raises(pdf.ExtractionError, match=r"range|boundary"):
        extract(config=replace(CONFIG, **changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"opening_min_ratio": 0.0},
        {"opening_max_ratio": float("nan")},
        {"paragraph_gap_em": float("inf")},
        {"drop_join_gap_em": -1.0},
        {"sidebar_max_ratio": 0.50},
        {"summary_min_ratio": 2.0},
    ],
)
def test_invalid_typography_ratios(
    changes: dict[str, Any],
) -> None:
    with pytest.raises(pdf.ExtractionError, match=r"ratio|threshold"):
        extract(config=replace(CONFIG, **changes))


def test_body_size_uses_character_weighted_mode() -> None:
    pages = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line("A", size=30.0, y=30.0),
                    text_line("B", size=30.0, y=70.0),
                    text_line("C", size=30.0, y=110.0),
                    text_line(
                        "A long ordinary paragraph supplies many glyphs.",
                        size=14.4,
                        y=200.0,
                    ),
                )
            )
        ]
    )

    assert pdf.estimate_body_size(pages) == pytest.approx(14.4)


def test_body_size_quantizes_incidental_size_differences() -> None:
    pages = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line("abcdef", size=14.39, y=40.0),
                    text_line("ghijkl", size=14.41, y=60.0),
                    text_line("xyz", size=21.0, y=90.0),
                )
            )
        ]
    )

    assert pdf.estimate_body_size(pages) == pytest.approx(14.4)


def test_body_size_with_equal_competing_modes_fails() -> None:
    pages = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line("abc", size=10.0, y=40.0),
                    text_line("def", size=14.0, y=60.0),
                )
            )
        ]
    )

    with pytest.raises(pdf.ExtractionError, match="ambiguous modal"):
        pdf.estimate_body_size(pages)


def test_empty_text_layer_has_no_body_mode() -> None:
    pages = pdf.normalize_pages([page(image_block())])

    with pytest.raises(pdf.ExtractionError, match="no usable text"):
        pdf.estimate_body_size(pages)


@pytest.mark.parametrize(
    "text,size,bold,centered,expected",
    [
        ("FIGURE", BODY * 0.40, False, False, "figcaption"),
        ("Small heading", BODY * 0.75, True, False, "h3"),
        ("Small text", BODY * 0.75, False, False, "caption"),
        ("SECTION HEADING", BODY, True, True, "h2"),
        ("Summary", BODY * 1.40, True, False, "h2"),
        ("SECTION HEADING", BODY, True, False, "p"),
        ("Ordinary title case", BODY, True, True, "p"),
        ("Ordinary words", BODY, False, False, "p"),
        ("OVERSIZED TEXT", BODY * 1.65, False, True, "p"),
    ],
)
def test_line_classification(
    text: str,
    size: float,
    bold: bool,
    centered: bool,
    expected: str,
) -> None:
    pages = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line(
                        text,
                        size=size,
                        bold=bold,
                        centered=centered,
                    )
                )
            )
        ]
    )

    assert (
        pdf.classify_line(
            pages[0].lines[0],
            pages[0],
            BODY,
            CONFIG,
        )
        == expected
    )


def test_font_name_can_supply_bold_evidence() -> None:
    raw = span("Bold font", font="Synthetic-Bold")
    normalized = pdf.normalize_pages([page(text_block(line(raw)))])[0].lines[0]

    assert normalized.spans[0].bold
    assert normalized.bold


def test_emphasis_run_does_not_make_paragraph_heading() -> None:
    raw = line(
        span("Ordinary text ", width=90.0),
        span("BOLD", x=150.0, width=30.0, bold=True),
        span(" continues.", x=180.0, width=80.0),
    )
    normalized = pdf.normalize_pages([page(text_block(raw))])[0]

    assert not normalized.lines[0].bold
    assert (
        pdf.classify_line(
            normalized.lines[0],
            normalized,
            BODY,
            CONFIG,
        )
        == "p"
    )


def test_line_size_tie_prefers_smaller_mode() -> None:
    raw = line(
        span("abc", size=14.0, width=30.0),
        span("def", size=18.0, x=90.0, width=30.0),
    )
    normalized = pdf.normalize_pages([page(text_block(raw))])[0].lines[0]

    assert normalized.size == 14.0


def test_paragraph_break_at_physical_page_boundary() -> None:
    pages = pdf.normalize_pages(
        [
            page(text_block(text_line("First page."))),
            page(text_block(text_line("Second page."))),
        ]
    )

    assert pdf._paragraph_break(
        pages[0].lines[0],
        pages[1].lines[0],
        margin=60.0,
        body_size=BODY,
        config=CONFIG,
    )


def test_paragraph_break_from_vertical_gap() -> None:
    previous = normalized_line("First line.", y=100.0)
    current = normalized_line("Second line.", y=140.0)

    assert pdf._paragraph_break(
        previous,
        current,
        margin=60.0,
        body_size=BODY,
        config=CONFIG,
    )


def test_paragraph_wrap_without_gap_or_indent() -> None:
    previous = normalized_line("First line.", y=100.0)
    current = normalized_line("Second line.", y=116.0)

    assert not pdf._paragraph_break(
        previous,
        current,
        margin=60.0,
        body_size=BODY,
        config=CONFIG,
    )


def test_page_margin_fallback_for_centered_body() -> None:
    normalized = pdf.normalize_pages(
        [page(text_block(text_line("Centered ordinary prose.", centered=True)))]
    )[0]

    assert (
        pdf._page_margin(
            normalized,
            BODY,
            CONFIG,
        )
        == normalized.lines[0].bbox[0]
    )


def test_page_margin_without_paragraphs() -> None:
    normalized = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line(
                        "SECTION",
                        centered=True,
                        bold=True,
                    )
                )
            )
        ]
    )[0]

    assert pdf._page_margin(normalized, BODY, CONFIG) == 0.0


def test_overlapping_spans_fail_closed() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        line(
            span("First word", x=60.0, y=150.0, width=80.0),
            span("second word", x=90.0, y=150.0, width=90.0),
        ),
        regular_body(y=190.0),
    )

    with pytest.raises(pdf.ExtractionError, match="overlapping PDF glyph"):
        extract(pages)


def test_overlapping_paragraph_lines_fail_closed() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        regular_body(y=150.0),
        regular_body(y=152.0),
    )

    with pytest.raises(pdf.ExtractionError, match="paragraph reading order"):
        extract(pages)


# ---------------------------------------------------------------------------
# Drop-cap reconstruction
# ---------------------------------------------------------------------------


def drop_span(
    text: str = "G",
    *,
    x: float = 60.0,
    y: float = 140.0,
) -> dict[str, Any]:
    return span(
        text,
        x=x,
        y=y,
        size=BODY * 1.85,
        width=17.0,
        height=27.0,
        bold=True,
    )


def continuation_span(
    text: str = "ARDEN",
    *,
    x: float = 77.5,
    y: float = 144.0,
) -> dict[str, Any]:
    return span(
        text,
        x=x,
        y=y,
        width=42.0,
    )


def repair(
    *raw_lines: dict[str, Any],
) -> tuple[str, int, pdf.RepairEvidence | None]:
    normalized = pdf.normalize_pages([page(text_block(*raw_lines))])

    return pdf._repair_drop_cap(
        normalized[0].lines,
        body_size=BODY,
        config=CONFIG,
    )


def test_drop_cap_same_line_success() -> None:
    text, consumed, evidence = repair(line(drop_span(), continuation_span()))

    assert text == "GARDEN"
    assert consumed == 1
    assert evidence is not None
    assert evidence.kind == "drop_cap_geometry"
    assert evidence.glyph_count == 6
    assert evidence.observed_sha256 == evidence.normalized_sha256


def test_drop_cap_separate_lines_preserves_observed_glyphs() -> None:
    text, consumed, evidence = repair(
        line(drop_span()),
        line(continuation_span()),
    )

    assert text == "GARDEN"
    assert consumed == 2
    assert evidence is not None
    assert evidence.glyph_count == 6

    # Both observed and normalized inventories retain the actual
    # characters; extracted line boundaries are not source spaces.
    assert evidence.observed_sha256 == evidence.normalized_sha256


def test_drop_cap_reorders_later_continuation_before_body_words() -> None:
    text, consumed, evidence = repair(
        line(
            drop_span(),
            span(
                " stones shine",
                x=119.5,
                y=145.0,
                width=100.0,
            ),
        ),
        line(continuation_span()),
    )

    assert text == "GARDEN stones shine"
    assert consumed == 2
    assert evidence is not None
    assert evidence.observed_sha256 != evidence.normalized_sha256


def test_drop_cap_evidence_is_bound_to_output_anchor() -> None:
    chapter = extract().chapters[0]

    assert len(chapter.diagnostics.repairs) == 1

    evidence = chapter.diagnostics.repairs[0]
    repaired = next(block for block in chapter.blocks if block.anchor == evidence.anchor)

    assert repaired.kind == "p"
    assert repaired.text.startswith("GARDEN stones shine.")
    assert repaired.first_page == evidence.page == 2


def test_drop_cap_competing_geometry_is_rejected() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="overlapping glyph geometry",
    ):
        repair(
            line(drop_span()),
            line(continuation_span("ARDEN", y=144.0)),
            line(continuation_span("LOW", y=148.0)),
        )


@pytest.mark.parametrize(
    "initial",
    [
        "123",
        "GARDEN",
        "G!",
    ],
)
def test_drop_cap_invalid_initial_fragment(initial: str) -> None:
    with pytest.raises(pdf.ExtractionError, match="initial fragment"):
        repair(line(drop_span(initial), continuation_span()))


def test_multiple_oversized_initials_fail() -> None:
    with pytest.raises(pdf.ExtractionError, match="ambiguous oversized"):
        repair(
            line(
                drop_span("G"),
                drop_span("A", x=90.0),
                continuation_span(),
            )
        )


@pytest.mark.parametrize(
    "x,y,text,error",
    [
        (
            130.0,
            144.0,
            "ARDEN",
            "disconnected glyph geometry",
        ),
        (
            77.5,
            200.0,
            "ARDEN",
            "outside-band spans",
        ),
        (
            20.0,
            144.0,
            "ARDEN",
            "overlapping glyph geometry",
        ),
    ],
)
def test_drop_cap_missing_geometry_proof(
    x: float,
    y: float,
    text: str,
    error: str,
) -> None:
    with pytest.raises(pdf.ExtractionError, match=error):
        repair(
            line(
                drop_span(),
                continuation_span(text, x=x, y=y),
            )
        )


def test_drop_cap_unrelated_overlapping_span_fails() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="overlapping glyph geometry",
    ):
        repair(
            line(
                drop_span(),
                span(
                    "unrelated",
                    x=110.0,
                    y=145.0,
                    width=60.0,
                ),
            ),
            line(continuation_span()),
        )


def test_drop_cap_without_lines_returns_empty() -> None:
    assert pdf._repair_drop_cap(
        (),
        body_size=BODY,
        config=CONFIG,
    ) == ("", 0, None)


def test_normal_opening_has_no_repair() -> None:
    assert repair(text_line("Ordinary first paragraph.")) == ("Ordinary first paragraph.", 1, None)


def test_image_interrupts_unproven_drop_cap_repair() -> None:
    pages = document()

    pages[1] = page(
        text_block(
            *opening(1, "Copper Gardens"),
            line(drop_span()),
        ),
        image_block(y=142.0),
        text_block(
            line(continuation_span()),
            regular_body(y=190.0),
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"continuation|interrupts",
    ):
        extract(pages)


# ---------------------------------------------------------------------------
# Hyphen lexical evidence and reviewed decisions
# ---------------------------------------------------------------------------


def hyphen_document() -> list[dict[str, Any]]:
    pages = document()

    pages[1] = plain_chapter(
        1,
        "Copper Gardens",
        regular_body(text="Selftesting and selftesting occur beside testing."),
        regular_body(
            y=168.0,
            text="A replay follows an earlier play.",
        ),
        regular_body(
            y=186.0,
            text="A self-testing form supplies direct evidence.",
        ),
    )

    return pages


def test_unresolved_hyphen_candidates_are_reported_privately() -> None:
    with pytest.raises(pdf.UnresolvedHyphenError) as captured:
        extract(hyphen_document())

    assert captured.value.tokens == ("replay", "selftesting")
    assert isinstance(captured.value, pdf.ExtractionError)


def test_reviewed_hyphen_restore_and_keep() -> None:
    resolutions = reviewed(
        {
            "selftesting": "restore_hyphen",
            "replay": "keep_joined",
        }
    )
    result = extract(hyphen_document(), resolutions=resolutions)

    chapter = result.chapters[0]

    text = " ".join(block.text for block in chapter.blocks)

    assert "Self-testing and self-testing" in text
    assert "A replay follows" in text
    assert "A re-play follows" not in text

    evidence = chapter.diagnostics.hyphen_resolutions

    assert len(evidence) == 3
    assert sum(record.decision == "restore_hyphen" for record in evidence) == 2
    assert sum(record.decision == "keep_joined" for record in evidence) == 1

    anchors = {block.anchor for block in chapter.blocks}

    for record in evidence:
        assert record.page == 2
        assert record.anchor in anchors
        assert len(record.token_sha256) == 64
        assert len(record.replacement_sha256) == 64

        if record.decision == "restore_hyphen":
            assert record.token_sha256 != record.replacement_sha256
        else:
            assert record.token_sha256 == record.replacement_sha256

    diagnostic_bytes = canonical(result.diagnostics())

    for forbidden in (
        b"selftesting",
        b"Selftesting",
        b"self-testing",
        b"Self-testing",
        b"replay",
    ):
        assert forbidden not in diagnostic_bytes


def test_partial_hyphen_review_does_not_silence_other_candidates() -> None:
    resolutions = reviewed({"selftesting": "restore_hyphen"})

    with pytest.raises(pdf.UnresolvedHyphenError) as captured:
        extract(hyphen_document(), resolutions=resolutions)

    assert captured.value.tokens == ("replay",)


def test_hyphen_resolution_hash_changes_extraction_identity() -> None:
    pages = hyphen_document()

    restore = extract(
        pages,
        resolutions=reviewed(
            {
                "selftesting": "restore_hyphen",
                "replay": "keep_joined",
            }
        ),
    )

    keep = extract(
        pages,
        resolutions=reviewed(
            {
                "selftesting": "keep_joined",
                "replay": "keep_joined",
            }
        ),
    )

    assert restore.resolution_sha256 != keep.resolution_sha256
    assert restore.fingerprint != keep.fingerprint


def test_unselected_chapter_hyphen_candidate_does_not_block_selection() -> None:
    result = extract(
        hyphen_document(),
        chapter_numbers=(2,),
    )

    assert [chapter.number for chapter in result.chapters] == [2]


def test_existing_hyphenated_form_is_sufficient_evidence() -> None:
    lexicon = pdf.HyphenLexicon(
        words=frozenset(),
        hyphenated=frozenset({"self-testing"}),
    )

    assert pdf.hyphen_splits(
        "selftesting",
        prefixes=("self",),
        lexicon=lexicon,
    ) == ("self-testing",)


def test_observed_remainder_is_sufficient_evidence() -> None:
    lexicon = pdf.HyphenLexicon(
        words=frozenset({"testing"}),
        hyphenated=frozenset(),
    )

    assert pdf.hyphen_splits(
        "SELFTESTING",
        prefixes=("self",),
        lexicon=lexicon,
    ) == ("self-testing",)


@pytest.mark.parametrize(
    "token",
    [
        "self",
        "selfx",
        "selfinvented",
        "self-testing",
        "testing",
        "123",
        "self_testing",
    ],
)
def test_tokens_without_plausible_split_are_unchanged(token: str) -> None:
    lexicon = pdf.HyphenLexicon(
        words=frozenset({"testing"}),
        hyphenated=frozenset(),
    )

    assert (
        pdf.hyphen_splits(
            token,
            prefixes=("self",),
            lexicon=lexicon,
        )
        == ()
    )


def test_multiple_plausible_splits_are_discovered() -> None:
    lexicon = pdf.HyphenLexicon(
        words=frozenset({"play", "eplay"}),
        hyphenated=frozenset(),
    )

    assert pdf.hyphen_splits(
        "replay",
        prefixes=("re", "r"),
        lexicon=lexicon,
    ) == ("r-eplay", "re-play")


@pytest.mark.parametrize(
    "decision",
    ["restore_hyphen", "keep_joined"],
)
def test_multiple_plausible_splits_fail_even_when_reviewed(
    decision: str,
) -> None:
    pages = document()

    pages[1] = plain_chapter(
        1,
        "Copper Gardens",
        regular_body(text="Restarting and starting are observed."),
        regular_body(
            y=170.0,
            text="The art of arting supplies another synthetic word.",
        ),
        regular_body(
            y=190.0,
            text="The token tarting is also observed.",
        ),
    )

    resolutions = reviewed(
        {"restarting": decision},
        prefixes=("re", "rest"),
    )

    with pytest.raises(pdf.ExtractionError, match="multiple plausible"):
        extract(pages, resolutions=resolutions)


def test_resolution_without_lexical_evidence_does_not_rewrite() -> None:
    pages = document()

    pages[1] = plain_chapter(
        1,
        "Copper Gardens",
        regular_body(text="A selfquartz object sits beside the garden."),
    )

    result = extract(
        pages,
        resolutions=reviewed({"selfquartz": "restore_hyphen"}),
    )

    chapter = result.chapters[0]

    assert any("selfquartz" in block.text for block in chapter.blocks)
    assert chapter.diagnostics.hyphen_resolutions == ()


def test_hyphen_restoration_rejects_casefold_expansion() -> None:
    lexicon = pdf.HyphenLexicon(
        words=frozenset({"ss"}),
        hyphenated=frozenset(),
    )

    resolutions = reviewed(
        {"ress": "restore_hyphen"},
        prefixes=("re",),
    )

    with pytest.raises(pdf.ExtractionError, match="character mapping"):
        pdf._normalize_hyphens(
            "reß",
            page=1,
            anchor="synthetic-anchor",
            lexicon=lexicon,
            resolutions=resolutions,
            unresolved=set(),
        )


def test_lexicon_normalizes_unicode_hyphens() -> None:
    pages = pdf.normalize_pages(
        [page(text_block(text_line("Self\u2010testing testing self-testing.")))]
    )

    lexicon = pdf.build_lexicon(pages)

    assert "self-testing" in lexicon.hyphenated
    assert "testing" in lexicon.words


def test_unresolved_error_deduplicates_and_sorts_tokens() -> None:
    error = pdf.UnresolvedHyphenError(("selftesting", "replay", "selftesting"))

    assert error.tokens == ("replay", "selftesting")


# ---------------------------------------------------------------------------
# Private resolution file validation
# ---------------------------------------------------------------------------


def test_load_resolution_file(tmp_path: Path) -> None:
    path = tmp_path / "reviewed.json"

    path.write_bytes(
        canonical(
            resolution_payload(
                {
                    "selftesting": "restore_hyphen",
                    "replay": "keep_joined",
                }
            )
        )
    )

    result = pdf.load_hyphen_resolutions(
        path,
        source_sha256=SOURCE_SHA,
    )

    assert result.source_sha256 == SOURCE_SHA
    assert result.prefixes == ("re", "self")
    assert dict(result.resolutions) == {
        "replay": "keep_joined",
        "selftesting": "restore_hyphen",
    }

    assert len(result.fingerprint) == 64


def test_resolution_file_key_order_is_canonical() -> None:
    first = resolution_payload(
        {
            "selftesting": "restore_hyphen",
            "replay": "keep_joined",
        },
        prefixes=("self", "re"),
    )

    second = resolution_payload(
        {
            "replay": "keep_joined",
            "selftesting": "restore_hyphen",
        },
        prefixes=("re", "self"),
    )

    left = pdf.parse_hyphen_resolutions(
        json.dumps(first).encode(),
        source_sha256=SOURCE_SHA,
    )
    right = pdf.parse_hyphen_resolutions(
        json.dumps(second, indent=2).encode(),
        source_sha256=SOURCE_SHA,
    )

    assert left == right
    assert left.fingerprint == right.fingerprint


def test_resolution_file_wrong_source_hash(tmp_path: Path) -> None:
    path = tmp_path / "wrong-source.json"
    path.write_bytes(canonical(resolution_payload(source_sha256=OTHER_SHA)))

    with pytest.raises(pdf.ExtractionError, match="source binding"):
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"schema": "wrong-schema"},
        {"extra": True},
        {"prefixes": []},
        {"prefixes": ["re", "re"]},
        {"prefixes": ["R"]},
        {"prefixes": ["re-"]},
        {"prefixes": ["a" * 21]},
        {"prefixes": [1]},
        {"prefixes": "re"},
        {"resolutions": []},
        {"resolutions": {"Replay": "keep_joined"}},
        {"resolutions": {"re-play": "keep_joined"}},
        {"resolutions": {"testing": "keep_joined"}},
        {"resolutions": {"re" + "a" * 127: "keep_joined"}},
        {"resolutions": {"replay": "guess"}},
        {"resolutions": {"replay": None}},
    ],
)
def test_invalid_resolution_records(
    changes: dict[str, Any],
) -> None:
    data = resolution_payload()
    data.update(changes)

    with pytest.raises(pdf.ExtractionError):
        pdf.parse_hyphen_resolutions(
            canonical(data),
            source_sha256=SOURCE_SHA,
        )


def test_missing_resolution_schema_field() -> None:
    data = resolution_payload()
    del data["prefixes"]

    with pytest.raises(pdf.ExtractionError, match="schema"):
        pdf.parse_hyphen_resolutions(
            canonical(data),
            source_sha256=SOURCE_SHA,
        )


@pytest.mark.parametrize(
    "raw",
    [
        b"{",
        b"\xff",
        b"null",
        b"[]",
        b'{"schema":"one","schema":"two"}',
    ],
)
def test_malformed_resolution_json(raw: bytes) -> None:
    with pytest.raises(pdf.ExtractionError):
        pdf.parse_hyphen_resolutions(
            raw,
            source_sha256=SOURCE_SHA,
        )


def test_duplicate_resolution_token_is_rejected() -> None:
    raw = (
        '{"schema":"clipper-pdf-hyphen-resolutions-v1",'
        f'"source_sha256":"{SOURCE_SHA}",'
        '"prefixes":["re"],'
        '"resolutions":{"replay":"keep_joined",'
        '"replay":"restore_hyphen"}}'
    ).encode()

    with pytest.raises(pdf.ExtractionError, match="invalid hyphen resolution JSON"):
        pdf.parse_hyphen_resolutions(
            raw,
            source_sha256=SOURCE_SHA,
        )


@pytest.mark.parametrize("raw", [b"", b"x" * 20])
def test_resolution_file_byte_limit(
    raw: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pdf, "MAX_RESOLUTION_BYTES", 10)

    with pytest.raises(pdf.ExtractionError, match="byte bound"):
        pdf.parse_hyphen_resolutions(
            raw,
            source_sha256=SOURCE_SHA,
        )


def test_resolution_entry_count_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pdf, "MAX_RESOLUTIONS", 1)

    with pytest.raises(pdf.ExtractionError, match="too many"):
        reviewed(
            {
                "replay": "keep_joined",
                "selftesting": "restore_hyphen",
            }
        )


def test_resolution_prefix_count_limit() -> None:
    prefixes = [f"a{chr(97 + index // 26)}{chr(97 + index % 26)}" for index in range(65)]

    with pytest.raises(pdf.ExtractionError, match="prefixes"):
        reviewed({}, prefixes=prefixes)


def test_missing_resolution_file(tmp_path: Path) -> None:
    with pytest.raises(pdf.ExtractionError, match="cannot be read"):
        pdf.load_hyphen_resolutions(
            tmp_path / "missing.json",
            source_sha256=SOURCE_SHA,
        )


def test_resolution_file_symlink_is_rejected(tmp_path: Path) -> None:
    original = tmp_path / "original.json"
    original.write_bytes(canonical(resolution_payload()))

    link = tmp_path / "linked.json"

    try:
        link.symlink_to(original)
    except (OSError, NotImplementedError):
        pytest.skip("filesystem does not support test symlinks")

    with pytest.raises(pdf.ExtractionError, match="symlink"):
        pdf.load_hyphen_resolutions(
            link,
            source_sha256=SOURCE_SHA,
        )


def test_direct_resolution_object_wrong_source_fails() -> None:
    wrong = pdf.empty_hyphen_resolutions(OTHER_SHA)

    with pytest.raises(pdf.ExtractionError, match="another source"):
        extract(resolutions=wrong)


def test_direct_resolution_object_is_revalidated() -> None:
    invalid = pdf.HyphenResolutions(
        SOURCE_SHA,
        ("re", "re"),
        (),
    )

    with pytest.raises(pdf.ExtractionError, match="prefixes"):
        extract(resolutions=invalid)


@pytest.mark.parametrize(
    "digest",
    [
        "",
        "a" * 63,
        "g" * 64,
        "A" * 64,
    ],
)
def test_invalid_source_digest(digest: str) -> None:
    with pytest.raises(pdf.ExtractionError, match="SHA-256"):
        extract(source_sha256=digest)


# ---------------------------------------------------------------------------
# Geometry validation and finite limits
# ---------------------------------------------------------------------------


def test_geometry_preserves_source_spans_and_sort_order() -> None:
    normalized = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line("Later line.", y=200.0),
                    text_line("Earlier line.", y=100.0),
                    line(span("   ", y=300.0)),
                ),
                image_block(y=450.0),
                image_block(y=350.0),
            )
        ]
    )[0]

    assert [item.text for item in normalized.lines] == [
        "Earlier line.",
        "Later line.",
    ]

    assert [item.bbox[1] for item in normalized.images] == [
        350.0,
        450.0,
    ]


@pytest.mark.parametrize(
    "value",
    [
        True,
        None,
        "14",
        float("inf"),
        float("-inf"),
        float("nan"),
        10**400,
    ],
)
def test_invalid_geometry_numbers(value: object) -> None:
    raw = page()
    raw["width"] = value

    with pytest.raises(pdf.ExtractionError, match="geometry"):
        pdf.normalize_pages([raw])


@pytest.mark.parametrize(
    "width,height",
    [
        (0.0, 800.0),
        (-1.0, 800.0),
        (600.0, 0.0),
        (600.0, -1.0),
    ],
)
def test_invalid_page_dimensions(
    width: float,
    height: float,
) -> None:
    raw = page()
    raw.update(width=width, height=height)

    with pytest.raises(pdf.ExtractionError, match="dimensions"):
        pdf.normalize_pages([raw])


@pytest.mark.parametrize(
    "bbox",
    [
        (),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0, 0.0),
        (2.0, 0.0, 1.0, 1.0),
        (0.0, 2.0, 1.0, 1.0),
        (0.0, 0.0, float("nan"), 1.0),
    ],
)
def test_invalid_span_bbox(
    bbox: tuple[float, ...],
) -> None:
    raw = span("Synthetic")
    raw["bbox"] = bbox

    with pytest.raises(pdf.ExtractionError):
        pdf.normalize_pages([page(text_block(line(raw)))])


@pytest.mark.parametrize(
    "changes",
    [
        {"text": 123},
        {"text": "\ufffd"},
        {"size": 0.0},
        {"size": -1.0},
        {"flags": True},
        {"flags": -1},
        {"flags": 1.5},
        {"font": None},
    ],
)
def test_invalid_span_fields(
    changes: dict[str, Any],
) -> None:
    raw = span("Synthetic")
    raw.update(changes)

    with pytest.raises(pdf.ExtractionError):
        pdf.normalize_pages([page(text_block(line(raw)))])


@pytest.mark.parametrize(
    "direction",
    [
        (),
        (1.0,),
        (0.0, 1.0),
        (-1.0, 0.0),
        (1.0, 0.5),
    ],
)
def test_unsupported_text_direction(
    direction: tuple[float, ...],
) -> None:
    raw = text_line("Synthetic")
    raw["dir"] = direction

    with pytest.raises(pdf.ExtractionError, match="rotated"):
        pdf.normalize_pages([page(text_block(raw))])


def test_vertical_writing_mode_is_rejected() -> None:
    raw = text_line("Synthetic")
    raw["wmode"] = 1

    with pytest.raises(pdf.ExtractionError, match="vertical"):
        pdf.normalize_pages([page(text_block(raw))])


@pytest.mark.parametrize(
    "raw",
    [
        {"type": 2},
        {"type": 0, "lines": None},
        {"type": 0, "lines": [None]},
        {"type": 0, "lines": [{"spans": None}]},
        {"type": 0, "lines": [{"spans": [None]}]},
        {"type": 0, "lines": [{"spans": [{1: "invalid"}]}]},
        {"type": 1, "image": b""},
        {"type": 1, "image": "not bytes"},
    ],
)
def test_malformed_pdf_blocks(raw: dict[str, Any]) -> None:
    with pytest.raises(pdf.ExtractionError):
        pdf.normalize_pages([page(raw)])


def test_geometry_dictionary_requires_string_keys() -> None:
    with pytest.raises(pdf.ExtractionError, match="keys"):
        pdf._mapping({1: "synthetic"})


def test_geometry_dictionary_rejects_nonmapping() -> None:
    with pytest.raises(pdf.ExtractionError, match="dictionary"):
        pdf._mapping(None)


def test_geometry_array_accepts_tuple() -> None:
    assert pdf._array((1, 2)) == [1, 2]


def test_geometry_array_rejects_string() -> None:
    with pytest.raises(pdf.ExtractionError, match="array"):
        pdf._array("not an array")


def test_empty_geometry_union_fails() -> None:
    with pytest.raises(pdf.ExtractionError, match="empty PDF geometry"):
        pdf._union(())


def test_empty_page_list_fails() -> None:
    with pytest.raises(pdf.ExtractionError, match="page count"):
        pdf.normalize_pages([])


@pytest.mark.parametrize(
    "constant,limit,match",
    [
        ("MAX_PAGES", 1, "page count"),
        ("MAX_LINES", 1, "line bound"),
        ("MAX_SPANS", 1, "span bound"),
        ("MAX_TEXT_CHARS", 1, "text bound"),
        ("MAX_IMAGE_BYTES", 1, "image bound"),
        ("MAX_TOTAL_IMAGE_BYTES", 1, "image bound"),
    ],
)
def test_geometry_resource_limits(
    constant: str,
    limit: int,
    match: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pdf, constant, limit)

    with pytest.raises(pdf.ExtractionError, match=match):
        pdf.normalize_pages(document())


def test_missing_image_extension_uses_generic_label() -> None:
    raw = image_block()
    del raw["ext"]

    normalized = pdf.normalize_pages([page(raw)])

    assert normalized[0].images[0].extension == "image"


def test_image_extension_must_be_text() -> None:
    raw = image_block()
    raw["ext"] = None

    with pytest.raises(pdf.ExtractionError, match="font value"):
        pdf.normalize_pages([page(raw)])


# ---------------------------------------------------------------------------
# Actual synthetic PyMuPDF integration
# ---------------------------------------------------------------------------


def build_real_pdf() -> bytes:
    pymupdf = pytest.importorskip(
        "pymupdf",
        reason="optional book-pdf dependency is not installed",
    )

    def insert(
        target: Any,
        text: str,
        *,
        y: float,
        size: float = BODY,
        centered: bool = False,
        bold: bool = False,
        x: float = 60.0,
    ) -> None:
        font = "hebo" if bold else "helv"

        if centered:
            width = pymupdf.get_text_length(
                text,
                fontname=font,
                fontsize=size,
            )
            x = (PAGE_WIDTH - width) / 2

        target.insert_text(
            (x, y),
            text,
            fontsize=size,
            fontname=font,
        )

    with pymupdf.open() as doc:
        toc = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)

        insert(toc, "Contents", y=50.0, centered=True, bold=True)

        for index, title in enumerate(
            ("Copper Gardens", "Silver Rivers", "Golden Towers"),
            start=1,
        ):
            insert(
                toc,
                f"{index} {title}",
                y=80.0 + 28.0 * index,
            )

        for number, title in enumerate(
            ("Copper Gardens", "Silver Rivers", "Golden Towers"),
            start=1,
        ):
            current = doc.new_page(
                width=PAGE_WIDTH,
                height=PAGE_HEIGHT,
            )

            insert(
                current,
                str(number),
                y=50.0,
                size=BODY * 1.65,
                centered=True,
            )
            insert(
                current,
                title,
                y=90.0,
                size=BODY * 1.65,
                centered=True,
            )

            insert(
                current,
                "Quiet stones sit beside a narrow garden path.",
                y=160.0,
            )

            insert(
                current,
                "Small birds gather near the water.",
                y=180.0,
            )

            insert(
                current,
                "A new paragraph starts beside the wall.",
                y=225.0,
                x=75.0,
            )

            if number == 1:
                insert(
                    current,
                    "GARDEN DETAILS",
                    y=275.0,
                    centered=True,
                    bold=True,
                )

                insert(
                    current,
                    "Tiny figure label.",
                    y=320.0,
                    size=BODY * 0.40,
                )

                pixmap = pymupdf.Pixmap(
                    pymupdf.csRGB,
                    pymupdf.IRect(0, 0, 16, 16),
                    False,
                )
                pixmap.clear_with(200)

                current.insert_image(
                    pymupdf.Rect(60.0, 350.0, 160.0, 400.0),
                    pixmap=pixmap,
                )

                insert(
                    current,
                    "Chapter summary",
                    y=475.0,
                    size=BODY * 1.40,
                    bold=True,
                )

                insert(
                    current,
                    "Gardens contain paths and stones.",
                    y=520.0,
                )

        return bytes(doc.tobytes())


def real_pdf_pages(raw: bytes) -> list[pdf.PageDict]:
    pymupdf = pytest.importorskip(
        "pymupdf",
        reason="optional book-pdf dependency is not installed",
    )

    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        return [current.get_text("dict", sort=False) for current in doc]


def test_real_pdf_chapter_extraction() -> None:
    raw = build_real_pdf()
    digest = hashlib.sha256(raw).hexdigest()

    result = pdf.extract_chapters(
        real_pdf_pages(raw),
        source_sha256=digest,
        config=CONFIG,
    )

    assert len(result.chapters) == 3
    assert result.body_size == pytest.approx(BODY)

    assert [chapter.title for chapter in result.chapters] == [
        "Copper Gardens",
        "Silver Rivers",
        "Golden Towers",
    ]

    first = result.chapters[0]

    assert any(block.kind == "image" for block in first.blocks)
    assert any(block.kind == "figcaption" for block in first.blocks)
    assert any(block.kind == "h2" and block.text == "GARDEN DETAILS" for block in first.blocks)
    assert any(block.kind == "h2" and block.text == "Chapter summary" for block in first.blocks)

    assert first.diagnostics.word_count > 0
    assert first.diagnostics.repairs == ()


def test_real_pdf_extraction_is_deterministic_for_same_bytes() -> None:
    raw = build_real_pdf()
    digest = hashlib.sha256(raw).hexdigest()

    left = pdf.extract_chapters(
        real_pdf_pages(raw),
        source_sha256=digest,
        config=CONFIG,
    )
    right = pdf.extract_chapters(
        real_pdf_pages(raw),
        source_sha256=digest,
        config=CONFIG,
    )

    assert left == right
    assert canonical(left.diagnostics()) == canonical(right.diagnostics())
    assert left.fingerprint == right.fingerprint


def test_real_pdf_missing_title_fails_closed() -> None:
    raw = build_real_pdf()
    pages = list(real_pdf_pages(raw))

    # Replace an opening page with a genuine PDF-generated nonchapter page.
    pymupdf = pytest.importorskip(
        "pymupdf",
        reason="optional book-pdf dependency is not installed",
    )

    with pymupdf.open() as doc:
        current = doc.new_page(
            width=PAGE_WIDTH,
            height=PAGE_HEIGHT,
        )
        current.insert_text(
            (60.0, 100.0),
            "Ordinary synthetic material without an opening.",
            fontsize=BODY,
        )
        pages[2] = current.get_text("dict", sort=False)

    with pytest.raises(pdf.ExtractionError, match="opening not found"):
        pdf.extract_chapters(
            pages,
            source_sha256=hashlib.sha256(raw).hexdigest(),
            config=CONFIG,
        )


# ---------------------------------------------------------------------------
# Additional defensive branches and explicit invariant tests
# ---------------------------------------------------------------------------


def test_canonical_serialization_matches_public_diagnostics() -> None:
    result = extract()

    assert result.fingerprint == hashlib.sha256(canonical(result.diagnostics())).hexdigest()

    assert result.chapters[0].diagnostics.to_dict() == asdict(result.chapters[0].diagnostics)


def test_default_resolution_identity_is_stable() -> None:
    result = pdf.empty_hyphen_resolutions(SOURCE_SHA)

    assert result.prefixes == tuple(sorted(pdf.DEFAULT_PREFIXES))
    assert result.resolutions == ()
    assert result.fingerprint == pdf.empty_hyphen_resolutions(SOURCE_SHA).fingerprint


def test_drop_cap_visible_character_inventory_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = pdf._visible
    calls = 0

    def altered_inventory(text: str) -> str:
        nonlocal calls

        if text == "GARDEN":
            calls += 1
            if calls == 2:
                return "GARDENX"

        return original(text)

    monkeypatch.setattr(pdf, "_visible", altered_inventory)

    with pytest.raises(
        pdf.ExtractionError,
        match="character inventory",
    ):
        repair(
            line(drop_span()),
            line(continuation_span()),
        )


def test_drop_cap_rejects_nonword_continuation() -> None:
    # Under the generalized row algorithm, numeric text is not itself
    # invalid. Reject the invalid initial rather than discarding
    # legitimate numeric or punctuation spans elsewhere in the row.
    with pytest.raises(
        pdf.ExtractionError,
        match="initial fragment",
    ):
        repair(
            line(
                drop_span("1234"),
                continuation_span("ARDEN"),
            )
        )


def test_no_terminal_heading_when_text_is_not_centered() -> None:
    normalized = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line(
                        "Notes",
                        bold=True,
                        centered=False,
                        size=BODY * 1.40,
                    )
                )
            )
        ]
    )[0]

    assert not pdf._terminal_heading(
        normalized.lines[0],
        normalized,
        BODY,
        CONFIG,
    )


def test_terminal_heading_requires_typography() -> None:
    normalized = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line(
                        "Notes",
                        centered=True,
                    )
                )
            )
        ]
    )[0]

    assert not pdf._terminal_heading(
        normalized.lines[0],
        normalized,
        BODY,
        CONFIG,
    )


def test_bold_body_size_terminal_heading_is_recognized() -> None:
    normalized = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line(
                        "Notes",
                        centered=True,
                        bold=True,
                    )
                )
            )
        ]
    )[0]

    assert pdf._terminal_heading(
        normalized.lines[0],
        normalized,
        BODY,
        CONFIG,
    )


def test_oversized_nonbold_terminal_heading_is_recognized() -> None:
    normalized = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line(
                        "Notes",
                        centered=True,
                        size=BODY * 1.40,
                    )
                )
            )
        ]
    )[0]

    assert pdf._terminal_heading(
        normalized.lines[0],
        normalized,
        BODY,
        CONFIG,
    )


def test_drop_cap_repair_result_must_be_proven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def invalid_repair(
        _lines: Sequence[pdf.Line],
        *,
        body_size: float,
        config: pdf.LayoutConfig,
    ) -> tuple[str, int, pdf.RepairEvidence | None]:
        assert body_size > 0
        assert config.drop_cap_min_ratio > 0
        return "", 0, None

    monkeypatch.setattr(pdf, "_repair_drop_cap", invalid_repair)

    with pytest.raises(pdf.ExtractionError, match="lacks proven"):
        extract()


def test_no_text_in_extraction_result_repr() -> None:
    result = extract()

    assert "Copper Gardens" not in repr(result)
    assert "GARDEN stones shine." not in repr(result)
    assert "synthetic-image-bytes" not in repr(result)


def wrapped_chapter(
    number: int,
    title_lines: Sequence[str],
    *body_lines: dict[str, Any],
) -> dict[str, Any]:
    """Build an opening with independently positioned synthetic title lines."""
    return page(
        text_block(
            text_line(
                str(number),
                y=35.0,
                size=BODY * 1.65,
                centered=True,
            ),
            *[
                text_line(
                    title,
                    y=75.0 + index * 30.0,
                    size=BODY * 1.65,
                    centered=True,
                )
                for index, title in enumerate(title_lines)
            ],
            *body_lines,
        )
    )


@pytest.mark.parametrize(
    ("title_lines", "expected_title"),
    [
        (("Silver", "Rivers"), "Silver Rivers"),
        (("Silver Rivers",), "Silver Rivers"),
        (
            ("Silver", "Mountain", "Rivers"),
            "Silver Mountain Rivers",
        ),
    ],
)
def test_wrapped_chapter_title_is_matched_and_consumed(
    title_lines: tuple[str, ...],
    expected_title: str,
) -> None:
    pages = document()
    pages[0] = contents(
        (
            (1, "Copper Gardens"),
            (2, expected_title),
            (3, "Golden Towers"),
        )
    )
    pages[2] = wrapped_chapter(
        2,
        title_lines,
        regular_body(
            y=200.0,
            text="Quiet water flows beside the valley.",
        ),
        regular_body(
            y=218.0,
            text="Small birds gather along the banks.",
        ),
    )

    result = extract(pages)
    chapter = result.chapters[1]

    assert chapter.number == 2
    assert chapter.section_id == "pdf-chapter-0002"
    assert chapter.title == expected_title
    assert chapter.first_page == chapter.last_page == 3

    assert [block.text for block in chapter.blocks if block.kind == "h1"] == ["2", expected_title]

    assert [block.text for block in chapter.blocks if block.kind == "p"] == [
        "Quiet water flows beside the valley. Small birds gather along the banks."
    ]

    assert len(chapter.blocks) == 3

    assert chapter.diagnostics.title_sha256 == hashlib.sha256(expected_title.encode()).hexdigest()

    normalized = pdf.normalize_pages(pages)
    titles = pdf.parse_contents(normalized, CONFIG)
    ranges = pdf.locate_chapters(
        normalized,
        titles,
        BODY,
        CONFIG,
    )

    matched = ranges[1].opening

    assert isinstance(matched.title_lines, tuple)
    assert tuple(item.text for item in matched.title_lines) == title_lines
    assert matched.title_text == expected_title
    assert matched.number_line.text == "2"


@pytest.mark.parametrize(
    "title_lines",
    [
        ("Silver", "Lakes"),
        ("Silver", "Mountain", "Lakes"),
        ("Silver Rivers Extra",),
        ("Silver", "Rivers Extra"),
    ],
)
def test_wrapped_title_requires_exact_normalized_equality(
    title_lines: tuple[str, ...],
) -> None:
    pages = document()
    pages[2] = wrapped_chapter(
        2,
        title_lines,
        regular_body(y=200.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"complete PDF body opening is absent from contents",
    ):
        extract(pages)


def test_opening_size_text_after_complete_title_fails_closed() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers"),
        text_line(
            "An additional opening line",
            y=135.0,
            size=BODY * 1.65,
            centered=True,
        ),
        regular_body(
            y=200.0,
            text="Quiet water flows along the valley.",
        ),
    )

    # The complete coherent run no longer matches short: an extra
    # opening-typography line after a complete title fails closed
    # instead of leaking into body extraction.
    with pytest.raises(
        pdf.ExtractionError,
        match="only prefix-matches contents",
    ):
        extract(pages)


@pytest.mark.parametrize(
    ("contents_title", "title_lines", "should_match"),
    [
        (
            "Silver-Rivers",
            ("Silver-", "Rivers"),
            True,
        ),
        (
            "Silver- Rivers",
            ("Silver-", "Rivers"),
            False,
        ),
        (
            "Silver Rivers",
            ("Silver-", "Rivers"),
            False,
        ),
    ],
)
def test_wrapped_title_preserves_observed_hyphens(
    contents_title: str,
    title_lines: tuple[str, ...],
    should_match: bool,
) -> None:
    pages = document()
    pages[0] = contents(
        (
            (1, "Copper Gardens"),
            (2, contents_title),
            (3, "Golden Towers"),
        )
    )
    pages[2] = wrapped_chapter(
        2,
        title_lines,
        regular_body(y=200.0),
    )

    if not should_match:
        with pytest.raises(
            pdf.ExtractionError,
            match=r"complete PDF body opening is absent from contents",
        ):
            extract(pages)
        return

    chapter = extract(pages).chapters[1]

    assert chapter.title == contents_title
    assert chapter.blocks[1].text == contents_title


def test_wrapped_title_normalizes_case_and_whitespace() -> None:
    pages = document()
    pages[2] = wrapped_chapter(
        2,
        ("SILVER", "rivers"),
        regular_body(y=200.0),
    )

    chapter = extract(pages).chapters[1]

    # Matching is normalized; emitted text retains observed spelling.
    assert chapter.title == "SILVER rivers"
    assert chapter.blocks[1].text == "SILVER rivers"


def test_wrapped_title_cannot_exceed_three_lines() -> None:
    pages = document()
    pages[0] = contents(
        (
            (1, "Copper Gardens"),
            (2, "Silver Mountain Valley Rivers"),
            (3, "Golden Towers"),
        )
    )
    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Mountain", "Valley", "Rivers"),
        regular_body(y=230.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match="title exceeds supported line bound",
    ):
        extract(pages)


@pytest.mark.parametrize(
    ("size", "bold", "centered"),
    [
        (BODY, False, True),
        (BODY * 1.65, True, True),
        (BODY * 1.65, False, False),
    ],
)
def test_every_wrapped_title_line_requires_opening_typography(
    size: float,
    bold: bool,
    centered: bool,
) -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        ("Silver",),
        text_line(
            "Rivers",
            y=105.0,
            size=size,
            bold=bold,
            centered=centered,
        ),
        regular_body(y=200.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"complete PDF body opening is absent from contents",
    ):
        extract(pages)


def test_wrapped_title_cannot_skip_intervening_lines() -> None:
    pages = document()
    pages[2] = wrapped_chapter(
        2,
        ("Silver",),
        text_line(
            "Intervening material",
            y=105.0,
            size=BODY,
        ),
        text_line(
            "Rivers",
            y=135.0,
            size=BODY * 1.65,
            centered=True,
        ),
        regular_body(y=200.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"complete PDF body opening is absent from contents",
    ):
        extract(pages)


def test_wrapped_title_requires_correct_chapter_number() -> None:
    pages = document()
    pages[2] = wrapped_chapter(
        9,
        ("Silver", "Rivers"),
        regular_body(y=200.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match="chapter 2 opening number mismatch",
    ):
        extract(pages)


def test_wrapped_title_without_number_is_rejected() -> None:
    pages = document()
    pages[2] = page(
        text_block(
            text_line(
                "Silver",
                y=75.0,
                size=BODY * 1.65,
                centered=True,
            ),
            text_line(
                "Rivers",
                y=105.0,
                size=BODY * 1.65,
                centered=True,
            ),
            regular_body(y=200.0),
        )
    )

    with pytest.raises(
        pdf.ExtractionError,
        match="chapter 2 title has no number line",
    ):
        extract(pages)


def test_wrapped_opening_must_start_page() -> None:
    pages = document()
    pages[2] = page(
        text_block(
            text_line(
                "Earlier material",
                y=5.0,
            ),
            text_line(
                "2",
                y=35.0,
                size=BODY * 1.65,
                centered=True,
            ),
            text_line(
                "Silver",
                y=75.0,
                size=BODY * 1.65,
                centered=True,
            ),
            text_line(
                "Rivers",
                y=105.0,
                size=BODY * 1.65,
                centered=True,
            ),
            regular_body(y=200.0),
        )
    )

    with pytest.raises(
        pdf.ExtractionError,
        match="chapter 2 overlaps preceding page text",
    ):
        extract(pages)


def test_duplicate_openings_with_different_title_wrapping_fail() -> None:
    pages = document()
    pages.insert(
        3,
        wrapped_chapter(
            2,
            ("Silver", "Rivers"),
            regular_body(y=200.0),
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match="chapter 2 opening found more than once",
    ):
        extract(
            pages,
            config=replace(CONFIG, body_end_page_exclusive=6),
        )


def test_wrapped_openings_out_of_order_fail() -> None:
    pages = document()
    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers"),
        regular_body(y=200.0),
    )
    pages[2], pages[3] = pages[3], pages[2]

    with pytest.raises(
        pdf.ExtractionError,
        match="out of order",
    ):
        extract(pages)


def test_wrapped_title_does_not_count_as_body_words() -> None:
    pages = document()
    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers"),
        text_line(
            "SECTION",
            y=200.0,
            bold=True,
            centered=True,
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match="chapter 2 has zero body words",
    ):
        extract(pages)


def test_wrapped_title_diagnostics_are_private_and_deterministic() -> None:
    pages = document()
    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers"),
        regular_body(
            y=200.0,
            text="Quiet water moves across the valley.",
        ),
    )

    first = extract(pages)
    second = extract(pages)

    assert first == second
    assert first.fingerprint == second.fingerprint

    first_bytes = canonical(first.diagnostics())
    second_bytes = canonical(second.diagnostics())

    assert first_bytes == second_bytes
    assert b"Silver Rivers" not in first_bytes
    assert b"Silver" not in first_bytes
    assert b"Rivers" not in first_bytes

    assert b"Quiet water moves across the valley." not in first_bytes


def list_marker(
    marker: str,
    *,
    x: float = 82.0,
    y: float = 150.0,
) -> dict[str, Any]:
    return line(
        span(
            marker,
            x=x,
            y=y,
            width=14.0,
            height=BODY,
        )
    )


def list_item(
    text: str,
    *,
    x: float = 130.0,
    y: float = 150.0,
) -> dict[str, Any]:
    return line(
        span(
            text,
            x=x,
            y=y,
            height=BODY,
        )
    )


def normalized_lines(
    *raw_lines: dict[str, Any],
) -> tuple[pdf.Line, ...]:
    return pdf.normalize_pages([page(text_block(*raw_lines))])[0].lines


def merge_markers(
    *raw_lines: dict[str, Any],
) -> tuple[pdf.Line, ...]:
    return pdf._merge_list_markers(
        normalized_lines(*raw_lines),
        body_size=BODY,
    )


@pytest.mark.parametrize(
    "marker",
    [
        "1.",
        "12.",
        "\u2022",
        "\u25cf",
        "\u25e6",
        "\u25aa",
        "\u2023",
        "\u2043",
    ],
)
def test_isolated_list_marker_merges_with_same_row(
    marker: str,
) -> None:
    merged = merge_markers(
        list_marker(marker),
        list_item("Place stones beside the garden."),
    )

    assert len(merged) == 1
    assert merged[0].text == (f"{marker} Place stones beside the garden.")

    assert len(merged[0].spans) == 2
    assert merged[0].bbox[0] == 82.0
    assert merged[0].spans[0].bbox[2] == 96.0
    assert merged[0].spans[1].bbox[0] == 130.0


def test_numbered_list_items_remain_separate_paragraphs() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        regular_body(
            y=125.0,
            text="Several activities take place near the river.",
        ),
        list_marker("1.", y=160.0),
        list_item(
            "Place stones beside the garden.",
            y=160.0,
        ),
        list_marker("2.", y=178.0),
        list_item(
            "Move flowers toward the wall.",
            y=178.0,
        ),
        list_marker("3.", y=196.0),
        list_item(
            "Watch birds near the water.",
            y=196.0,
        ),
    )

    chapter = extract(pages).chapters[1]

    paragraphs = [block.text for block in chapter.blocks if block.kind == "p"]

    assert paragraphs == [
        "Several activities take place near the river.",
        "1. Place stones beside the garden.",
        "2. Move flowers toward the wall.",
        "3. Watch birds near the water.",
    ]

    assert len(chapter.blocks) == 6


def test_bullet_items_remain_separate_paragraphs() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        list_marker("\u2022", y=150.0),
        list_item("Blue stones.", y=150.0),
        list_marker("\u2022", y=168.0),
        list_item("White flowers.", y=168.0),
    )

    chapter = extract(pages).chapters[1]

    assert [block.text for block in chapter.blocks if block.kind == "p"] == [
        "\u2022 Blue stones.",
        "\u2022 White flowers.",
    ]


def test_inline_numbered_items_also_remain_separate() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        regular_body(
            y=150.0,
            text="1. Place stones beside the garden.",
        ),
        regular_body(
            y=168.0,
            text="2. Watch birds near the water.",
        ),
    )

    chapter = extract(pages).chapters[1]

    assert [block.text for block in chapter.blocks if block.kind == "p"] == [
        "1. Place stones beside the garden.",
        "2. Watch birds near the water.",
    ]


def test_list_merge_keeps_exactly_one_separator_space() -> None:
    merged = merge_markers(
        line(
            span(
                "1.  ",
                x=82.0,
                y=150.0,
                width=14.0,
            )
        ),
        line(
            span(
                "   Blue stones.",
                x=130.0,
                y=150.0,
            )
        ),
    )

    assert merged[0].text == "1. Blue stones."


def test_list_merge_preserves_inline_emphasis() -> None:
    merged = merge_markers(
        list_marker("1."),
        line(
            span(
                "A ",
                x=130.0,
                y=150.0,
                width=14.0,
            ),
            span(
                "bright",
                x=144.0,
                y=150.0,
                width=42.0,
                italic=True,
            ),
            span(
                " stone.",
                x=186.0,
                y=150.0,
                width=49.0,
            ),
        ),
    )

    assert merged[0].text == "1. A bright stone."
    assert len(merged[0].spans) == 4
    assert merged[0].spans[2].flags & 2


@pytest.mark.parametrize(
    "x",
    [
        96.0,
        100.0,
        130.0,
        96.0 + 4.0 * BODY,
    ],
)
def test_list_marker_accepts_bounded_horizontal_gap(
    x: float,
) -> None:
    merged = merge_markers(
        list_marker("1."),
        list_item("Blue stones.", x=x),
    )

    assert merged[0].text == "1. Blue stones."


@pytest.mark.parametrize(
    "x,y",
    [
        (95.0, 150.0),
        (40.0, 150.0),
        (96.0 + 4.0 * BODY + 0.01, 150.0),
        (130.0, 150.0 + 0.21 * BODY),
        (130.0, 150.0 + BODY),
    ],
)
def test_list_marker_rejects_unproven_alignment(
    x: float,
    y: float,
) -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="missing or ambiguous",
    ):
        merge_markers(
            list_marker("1."),
            list_item("Blue stones.", x=x, y=y),
        )


def test_list_marker_accepts_small_vertical_difference() -> None:
    merged = merge_markers(
        list_marker("1."),
        list_item(
            "Blue stones.",
            y=150.0 + 0.19 * BODY,
        ),
    )

    assert merged[0].text == "1. Blue stones."


def test_list_marker_without_item_fails() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="missing or ambiguous",
    ):
        merge_markers(list_marker("1."))


def test_list_marker_with_two_same_row_items_fails() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="missing or ambiguous",
    ):
        merge_markers(
            list_marker("1."),
            list_item("Blue stones.", x=110.0),
            list_item("White flowers.", x=140.0),
        )


def test_list_marker_with_distant_competing_row_text_fails() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="competing same-row text",
    ):
        merge_markers(
            list_marker("1."),
            list_item("Blue stones.", x=130.0),
            list_item("White flowers.", x=400.0),
        )


def test_list_marker_cannot_use_another_marker_as_item() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="followed by another marker",
    ):
        merge_markers(
            list_marker("1."),
            list_marker("2.", x=130.0),
        )


def test_list_marker_cannot_match_item_on_another_page() -> None:
    pages = pdf.normalize_pages(
        [
            page(text_block(list_marker("1."))),
            page(text_block(list_item("Blue stones."))),
        ]
    )

    assert not pdf._same_list_row(
        pages[0].lines[0],
        pages[1].lines[0],
        BODY,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match="missing or ambiguous",
    ):
        pdf._merge_list_markers(
            (*pages[0].lines, *pages[1].lines),
            body_size=BODY,
        )


def test_list_marker_with_unrelated_next_row_is_not_ambiguous() -> None:
    merged = merge_markers(
        list_marker("1."),
        list_item("Blue stones."),
        regular_body(
            y=190.0,
            text="Flowers grow nearby.",
        ),
    )

    assert [item.text for item in merged] == [
        "1. Blue stones.",
        "Flowers grow nearby.",
    ]


def test_list_merge_is_deterministic() -> None:
    raw = [
        list_marker("1."),
        list_item("Blue stones."),
        list_marker("2.", y=170.0),
        list_item("White flowers.", y=170.0),
    ]

    first = merge_markers(*raw)
    second = merge_markers(*reversed(raw))

    assert [item.text for item in first] == [item.text for item in second]

    assert [item.bbox for item in first] == [item.bbox for item in second]


def test_unmatched_list_marker_fails_chapter_extraction() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        regular_body(y=125.0),
        list_marker("1.", y=170.0),
        regular_body(y=220.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match="isolated PDF list marker",
    ):
        extract(pages)


def cluster_span(
    text: str,
    *,
    x: float,
    width: float,
    size: float = BODY,
    y: float = 149.0,
    height: float | None = None,
    bold: bool = False,
) -> dict[str, Any]:
    return span(
        text,
        x=x,
        y=y,
        size=size,
        width=width,
        height=height,
        bold=bold,
    )


def small_caps_span(
    text: str,
    *,
    x: float,
    width: float,
) -> dict[str, Any]:
    return cluster_span(
        text,
        x=x,
        width=width,
        size=BODY * 0.40,
        y=157.0,
        height=BODY * 0.40,
    )


def large_initial(
    text: str = "G",
    *,
    x: float = 60.0,
    width: float = 17.0,
) -> dict[str, Any]:
    return cluster_span(
        text,
        x=x,
        width=width,
        size=BODY * 1.85,
        y=140.0,
        height=27.0,
        bold=True,
    )


def test_drop_cap_b1_normal_glyph_precedes_oversized_initial() -> None:
    text, consumed, evidence = repair(
        line(
            cluster_span(
                "A",
                x=60.0,
                width=8.0,
            ),
            large_initial("G", x=68.0),
            small_caps_span(
                "ATE",
                x=85.0,
                width=20.0,
            ),
            cluster_span(
                " ",
                x=105.0,
                width=3.0,
            ),
            small_caps_span(
                "OPENS",
                x=108.0,
                width=25.0,
            ),
            cluster_span(
                " today.",
                x=133.0,
                width=45.0,
            ),
        )
    )

    assert text == "AGATE OPENS today."
    assert consumed == 1
    assert evidence is not None
    assert evidence.kind == "drop_cap_geometry"
    assert evidence.glyph_count == 5


def test_drop_cap_b1_preserves_space_attached_to_observed_span() -> None:
    text, consumed, evidence = repair(
        line(
            cluster_span(
                "A",
                x=60.0,
                width=8.0,
            ),
            large_initial("G", x=68.0),
            small_caps_span(
                "ATE",
                x=85.0,
                width=20.0,
            ),
            cluster_span(
                " O",
                x=105.0,
                width=11.0,
            ),
            small_caps_span(
                "PENS",
                x=116.0,
                width=20.0,
            ),
            cluster_span(
                " today.",
                x=136.0,
                width=45.0,
            ),
        )
    )

    assert text == "AGATE OPENS today."
    assert consumed == 1
    assert evidence is not None
    assert evidence.glyph_count == 5


def test_drop_cap_b2_alternating_typography_and_punctuation() -> None:
    text, consumed, evidence = repair(
        line(
            large_initial(),
            small_caps_span(
                "ARDEN",
                x=77.0,
                width=25.0,
            ),
            cluster_span(
                ", ",
                x=102.0,
                width=7.0,
            ),
            small_caps_span(
                "STONE",
                x=109.0,
                width=25.0,
            ),
            cluster_span(
                ", ",
                x=134.0,
                width=7.0,
            ),
            small_caps_span(
                "WATER",
                x=141.0,
                width=25.0,
            ),
            cluster_span(
                " and birds.",
                x=166.0,
                width=70.0,
            ),
        )
    )

    assert text == "GARDEN, STONE, WATER and birds."
    assert consumed == 1
    assert evidence is not None
    assert evidence.glyph_count == 6


def test_drop_cap_b3_consumes_separately_extracted_same_row() -> None:
    text, consumed, evidence = repair(
        line(
            large_initial(),
            small_caps_span(
                "ARDEN",
                x=77.0,
                width=25.0,
            ),
        ),
        line(
            cluster_span(
                " stones shine.",
                x=102.0,
                width=100.0,
            )
        ),
        regular_body(
            y=180.0,
            text="A subsequent row remains independent.",
        ),
    )

    assert text == "GARDEN stones shine."
    assert consumed == 2
    assert evidence is not None


def test_drop_cap_initial_can_be_in_second_extracted_line() -> None:
    text, consumed, evidence = repair(
        line(
            cluster_span(
                "A",
                x=60.0,
                width=8.0,
                y=149.0,
                height=BODY,
            )
        ),
        line(
            large_initial("G", x=68.0),
            small_caps_span(
                "ATE",
                x=85.0,
                width=20.0,
            ),
            cluster_span(
                " opens.",
                x=105.0,
                width=40.0,
            ),
        ),
    )

    assert text == "AGATE opens."
    assert consumed == 2
    assert evidence is not None


def test_drop_cap_geometry_ignores_extracted_span_order() -> None:
    spans = [
        large_initial(),
        small_caps_span(
            "ARDEN",
            x=77.0,
            width=25.0,
        ),
        cluster_span(
            " stones.",
            x=102.0,
            width=50.0,
        ),
    ]

    normal, count_a, evidence_a = repair(line(*spans))

    reversed_order, count_b, evidence_b = repair(line(*reversed(spans)))

    assert normal == reversed_order == "GARDEN stones."
    assert count_a == count_b == 1
    assert evidence_a is not None
    assert evidence_b is not None

    assert evidence_a.normalized_sha256 == evidence_b.normalized_sha256

    assert evidence_a.observed_sha256 != evidence_b.observed_sha256


def test_drop_cap_geometry_ignores_same_row_line_grouping() -> None:
    initial = large_initial()

    continuation = small_caps_span(
        "ARDEN",
        x=77.0,
        width=25.0,
    )

    suffix = cluster_span(
        " stones.",
        x=102.0,
        width=50.0,
    )

    grouped, grouped_count, grouped_evidence = repair(line(initial, continuation, suffix))

    separated, separated_count, separated_evidence = repair(
        line(initial),
        line(continuation),
        line(suffix),
    )

    assert grouped == separated == "GARDEN stones."
    assert grouped_count == 1
    assert separated_count == 3

    assert grouped_evidence is not None
    assert separated_evidence is not None

    assert grouped_evidence.normalized_sha256 == separated_evidence.normalized_sha256


def test_drop_cap_cluster_accepts_four_extracted_lines() -> None:
    text, consumed, evidence = repair(
        line(large_initial()),
        line(
            small_caps_span(
                "ARDEN",
                x=77.0,
                width=25.0,
            )
        ),
        line(
            cluster_span(
                ", ",
                x=102.0,
                width=7.0,
            )
        ),
        line(
            small_caps_span(
                "STONE",
                x=109.0,
                width=25.0,
            )
        ),
    )

    assert text == "GARDEN, STONE"
    assert consumed == 4
    assert evidence is not None


def test_drop_cap_cluster_rejects_fifth_same_row_line() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="extracted-line bound",
    ):
        repair(
            line(large_initial()),
            line(
                small_caps_span(
                    "AR",
                    x=77.0,
                    width=10.0,
                )
            ),
            line(
                small_caps_span(
                    "DE",
                    x=87.0,
                    width=10.0,
                )
            ),
            line(
                small_caps_span(
                    "N",
                    x=97.0,
                    width=5.0,
                )
            ),
            line(
                cluster_span(
                    " stones.",
                    x=102.0,
                    width=50.0,
                )
            ),
        )


def test_drop_cap_cluster_rejects_two_oversized_initials() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="ambiguous oversized",
    ):
        repair(
            line(
                large_initial(),
                large_initial("A", x=77.0),
                small_caps_span(
                    "TE",
                    x=94.0,
                    width=10.0,
                ),
            )
        )


def test_drop_cap_cluster_rejects_second_initial_on_separate_line() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="ambiguous oversized",
    ):
        repair(
            line(large_initial()),
            line(large_initial("A", x=77.0)),
            line(
                small_caps_span(
                    "TE",
                    x=94.0,
                    width=10.0,
                )
            ),
        )


@pytest.mark.parametrize(
    "fragment",
    [
        "GATE",
        "1",
        "G!",
    ],
)
def test_drop_cap_cluster_requires_short_alphabetic_initial(
    fragment: str,
) -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="initial fragment",
    ):
        repair(
            line(
                large_initial(fragment),
                small_caps_span(
                    "ARDEN",
                    x=77.0,
                    width=25.0,
                ),
            )
        )


@pytest.mark.parametrize(
    "gap",
    [
        -0.11 * BODY,
        0.0,
        0.39 * BODY,
    ],
)
def test_drop_cap_cluster_accepts_bounded_horizontal_gaps(
    gap: float,
) -> None:
    text, consumed, evidence = repair(
        line(
            large_initial(),
            small_caps_span(
                "ARDEN",
                x=77.0 + gap,
                width=25.0,
            ),
        )
    )

    assert text == "GARDEN"
    assert consumed == 1
    assert evidence is not None


def test_drop_cap_cluster_rejects_excessive_horizontal_overlap() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="overlapping glyph geometry",
    ):
        repair(
            line(
                large_initial(),
                small_caps_span(
                    "ARDEN",
                    x=77.0 - 0.13 * BODY,
                    width=25.0,
                ),
            )
        )


def test_drop_cap_cluster_rejects_excessive_horizontal_gap() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="disconnected glyph geometry",
    ):
        repair(
            line(
                large_initial(),
                small_caps_span(
                    "ARDEN",
                    x=77.0 + 0.41 * BODY,
                    width=25.0,
                ),
            )
        )


def test_drop_cap_band_accepts_exact_half_overlap() -> None:
    spans = normalized_lines(
        line(
            large_initial(),
            cluster_span(
                "ARDEN",
                x=77.0,
                width=35.0,
                y=160.0,
                height=14.0,
            ),
        )
    )[0].spans

    assert pdf._inside_drop_band(
        spans[1],
        spans[0],
    )


def test_drop_cap_band_rejects_less_than_half_overlap() -> None:
    spans = normalized_lines(
        line(
            large_initial(),
            cluster_span(
                "ARDEN",
                x=77.0,
                width=35.0,
                y=160.1,
                height=14.0,
            ),
        )
    )[0].spans

    assert not pdf._inside_drop_band(
        spans[1],
        spans[0],
    )


def test_drop_cap_cluster_rejects_partially_outside_band_line() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="outside-band spans",
    ):
        repair(
            line(
                large_initial(),
                small_caps_span(
                    "ARDEN",
                    x=77.0,
                    width=25.0,
                ),
                cluster_span(
                    " unrelated lower row.",
                    x=102.0,
                    y=180.0,
                    width=110.0,
                ),
            )
        )


def test_drop_cap_cluster_rejects_insufficient_band_overlap() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match="outside the opening row band",
    ):
        repair(
            line(
                large_initial(),
                small_caps_span(
                    "ARDEN",
                    x=77.0,
                    width=25.0,
                ),
            ),
            line(
                cluster_span(
                    "Uncertain row.",
                    x=102.0,
                    y=165.0,
                    width=90.0,
                )
            ),
        )


def test_drop_cap_cluster_rejects_nonconsecutive_same_row_spans() -> None:
    lines = normalized_lines(
        line(
            large_initial(),
            small_caps_span(
                "ARDEN",
                x=77.0,
                width=25.0,
            ),
        ),
        line(
            cluster_span(
                " stones.",
                x=102.0,
                width=50.0,
            )
        ),
        regular_body(y=190.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match="unconsumed nonconsecutive spans",
    ):
        pdf._repair_drop_cap(
            (lines[0], lines[2], lines[1]),
            body_size=BODY,
            config=CONFIG,
        )


def test_drop_cap_cluster_does_not_consume_following_rows() -> None:
    text, consumed, evidence = repair(
        line(
            large_initial(),
            small_caps_span(
                "ARDEN",
                x=77.0,
                width=25.0,
            ),
            cluster_span(
                " stones.",
                x=102.0,
                width=50.0,
            ),
        ),
        regular_body(
            y=167.0,
            text="A following row starts here.",
        ),
        regular_body(
            y=185.0,
            text="Another following row.",
        ),
    )

    assert text == "GARDEN stones."
    assert consumed == 1
    assert evidence is not None


def test_drop_cap_cluster_stops_at_physical_page_boundary() -> None:
    pages = pdf.normalize_pages(
        [
            page(
                text_block(
                    line(
                        large_initial(),
                        small_caps_span(
                            "ARDEN",
                            x=77.0,
                            width=25.0,
                        ),
                    )
                )
            ),
            page(
                text_block(
                    line(
                        cluster_span(
                            "Another page.",
                            x=102.0,
                            width=90.0,
                        )
                    )
                )
            ),
        ]
    )

    text, consumed, evidence = pdf._repair_drop_cap(
        (*pages[0].lines, *pages[1].lines),
        body_size=BODY,
        config=CONFIG,
    )

    assert text == "GARDEN"
    assert consumed == 1
    assert evidence is not None


def test_drop_cap_cluster_preserves_numeric_and_punctuation_glyphs() -> None:
    text, consumed, evidence = repair(
        line(
            large_initial(),
            small_caps_span(
                "ARDEN",
                x=77.0,
                width=25.0,
            ),
            cluster_span(
                " 12, ",
                x=102.0,
                width=25.0,
            ),
            small_caps_span(
                "STONE",
                x=127.0,
                width=25.0,
            ),
        )
    )

    assert text == "GARDEN 12, STONE"
    assert consumed == 1
    assert evidence is not None


def test_drop_cap_b3_integrates_with_chapter_paragraph_assembly() -> None:
    pages = document()

    pages[1] = plain_chapter(
        1,
        "Copper Gardens",
        line(
            large_initial(),
            small_caps_span(
                "ARDEN",
                x=77.0,
                width=25.0,
            ),
        ),
        line(
            cluster_span(
                " stones shine.",
                x=102.0,
                width=100.0,
            )
        ),
        regular_body(
            y=171.0,
            text="Small birds gather nearby.",
        ),
        regular_body(
            y=210.0,
            text="A distinct paragraph begins.",
        ),
    )

    chapter = extract(pages).chapters[0]

    paragraphs = [block.text for block in chapter.blocks if block.kind == "p"]

    assert paragraphs == [
        "GARDEN stones shine. Small birds gather nearby.",
        "A distinct paragraph begins.",
    ]

    assert len(chapter.diagnostics.repairs) == 1

    evidence = chapter.diagnostics.repairs[0]

    assert evidence.anchor == chapter.blocks[2].anchor
    assert evidence.page == 2
    assert evidence.glyph_count == 6


def test_drop_cap_and_list_markers_can_coexist() -> None:
    pages = document()

    pages[1] = plain_chapter(
        1,
        "Copper Gardens",
        line(
            large_initial(),
            small_caps_span(
                "ARDEN",
                x=77.0,
                width=25.0,
            ),
            cluster_span(
                " stones shine.",
                x=102.0,
                width=100.0,
            ),
        ),
        list_marker("1.", y=210.0),
        list_item("Blue stones.", y=210.0),
        list_marker("2.", y=228.0),
        list_item("White flowers.", y=228.0),
    )

    chapter = extract(pages).chapters[0]

    assert [block.text for block in chapter.blocks if block.kind == "p"] == [
        "GARDEN stones shine.",
        "1. Blue stones.",
        "2. White flowers.",
    ]

    assert len(chapter.diagnostics.repairs) == 1


def test_complex_drop_cap_diagnostics_are_private_and_deterministic() -> None:
    pages = document()

    pages[1] = plain_chapter(
        1,
        "Copper Gardens",
        line(
            large_initial(),
            small_caps_span(
                "ARDEN",
                x=77.0,
                width=25.0,
            ),
        ),
        line(
            cluster_span(
                " stones shine.",
                x=102.0,
                width=100.0,
            )
        ),
        regular_body(y=180.0),
        list_marker("1.", y=220.0),
        list_item("Blue stones.", y=220.0),
    )

    first = extract(pages)
    second = extract(pages)

    assert first == second
    assert first.fingerprint == second.fingerprint

    diagnostic_bytes = canonical(first.diagnostics())

    assert diagnostic_bytes == canonical(second.diagnostics())
    assert b"GARDEN stones shine." not in diagnostic_bytes
    assert b"Blue stones." not in diagnostic_bytes
    assert b"Copper Gardens" not in diagnostic_bytes
    assert b"drop_cap_geometry" in diagnostic_bytes


def test_drop_cap_preserves_independent_whitespace_separator_spans() -> None:
    text, consumed, evidence = repair(
        line(
            large_initial(),
            small_caps_span(
                "ARDEN",
                x=77.0,
                width=25.0,
            ),
            cluster_span(
                " ",
                x=102.0,
                width=3.0,
            ),
            small_caps_span(
                "STONE",
                x=105.0,
                width=25.0,
            ),
            cluster_span(
                " ",
                x=130.0,
                width=3.0,
            ),
            small_caps_span(
                "WATER",
                x=133.0,
                width=25.0,
            ),
        )
    )

    assert text == "GARDEN STONE WATER"
    assert consumed == 1
    assert evidence is not None


def test_normalization_keeps_internal_whitespace_spans() -> None:
    normalized = normalized_lines(
        line(
            span("Blue", x=60.0, width=28.0),
            span(" ", x=88.0, width=4.0),
            span("stones", x=92.0, width=42.0),
        ),
        line(span("   ", y=200.0)),
        line(span("", y=220.0)),
    )

    assert len(normalized) == 1
    assert normalized[0].text == "Blue stones"
    assert len(normalized[0].spans) == 3
    assert normalized[0].spans[1].text == " "


def divider_page(
    *,
    extra_line: bool = False,
    include_image: bool = False,
    first_size: float = BODY * 1.85,
    second_size: float = BODY * 1.65,
    first_centered: bool = True,
    second_centered: bool = True,
) -> dict[str, Any]:
    lines = [
        text_line(
            "PART TWO",
            y=90.0,
            size=first_size,
            centered=first_centered,
            bold=True,
        ),
        text_line(
            "Gardens and Rivers",
            y=135.0,
            size=second_size,
            centered=second_centered,
        ),
    ]

    if extra_line:
        lines.append(
            text_line(
                "Additional divider wording",
                y=180.0,
                size=BODY * 1.50,
                centered=True,
            )
        )

    blocks = [text_block(*lines)]

    if include_image:
        blocks.append(image_block(y=350.0))

    return page(*blocks)


def document_with_divider(
    divider: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], pdf.LayoutConfig]:
    pages = document()

    pages.insert(
        2,
        divider_page() if divider is None else divider,
    )

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    return pages, config


def mapped_ranges(
    pages: Sequence[pdf.PageDict],
    config: pdf.LayoutConfig,
) -> tuple[pdf.ChapterRange, ...]:
    normalized = pdf.normalize_pages(pages)
    titles = pdf.parse_contents(normalized, config)

    return pdf.locate_chapters(
        normalized,
        titles,
        BODY,
        config,
    )


def test_trailing_part_divider_is_excluded_from_chapter_range() -> None:
    pages, config = document_with_divider()

    ranges = mapped_ranges(pages, config)

    assert len(ranges) == 3

    first, second, third = ranges

    assert first.section_id == "pdf-chapter-0001"
    assert first.first_page == 2
    assert first.last_page == 2
    assert first.excluded_pages == (3,)

    assert second.first_page == second.last_page == 4
    assert second.excluded_pages == ()

    assert third.first_page == third.last_page == 5
    assert third.excluded_pages == ()


def test_divider_exclusion_preserves_summary_and_body_accounting() -> None:
    baseline = extract().chapters[0]

    pages, config = document_with_divider()
    result = extract(pages, config=config)

    chapter = result.chapters[0]

    assert chapter.first_page == chapter.last_page == 2
    assert chapter.diagnostics.excluded_pages == (3,)

    # No extra block, word, heading or repair may originate from
    # the excluded page.
    assert chapter.blocks == baseline.blocks

    assert chapter.diagnostics.word_count == baseline.diagnostics.word_count

    assert chapter.diagnostics.block_counts == baseline.diagnostics.block_counts

    assert chapter.diagnostics.repairs == baseline.diagnostics.repairs

    assert chapter.diagnostics.hyphen_resolutions == baseline.diagnostics.hyphen_resolutions

    assert chapter.diagnostics.content_sha256 == baseline.diagnostics.content_sha256

    assert any(block.kind == "h2" and block.text == "Chapter summary" for block in chapter.blocks)

    assert any(
        block.kind == "p" and block.text == "Gardens contain paths and stones."
        for block in chapter.blocks
    )

    assert not any(block.first_page == 3 or block.last_page == 3 for block in chapter.blocks)


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param(
            {"extra_line": True},
            id="three-lines",
        ),
        pytest.param(
            {"include_image": True},
            id="contains-image",
        ),
        pytest.param(
            {"first_size": BODY},
            id="first-line-body-size",
        ),
        pytest.param(
            {"second_size": BODY},
            id="second-line-body-size",
        ),
        pytest.param(
            {"first_centered": False},
            id="first-line-not-centered",
        ),
        pytest.param(
            {"second_centered": False},
            id="second-line-not-centered",
        ),
    ],
)
def test_divider_near_miss_is_not_trimmed(
    changes: dict[str, Any],
) -> None:
    pages, config = document_with_divider(divider_page(**changes))

    ranges = mapped_ranges(pages, config)

    first = ranges[0]

    assert first.first_page == 2
    assert first.last_page == 3
    assert first.excluded_pages == ()

    result = extract(pages, config=config)
    chapter = result.chapters[0]

    assert chapter.last_page == 3
    assert chapter.diagnostics.excluded_pages == ()

    assert any(block.first_page == 3 for block in chapter.blocks)

    assert any(block.kind == "h2" and block.text == "Chapter summary" for block in chapter.blocks)


def test_divider_rejects_body_size_span_inside_large_line() -> None:
    # The line's modal size is large, but it contains a smaller
    # body-size glyph. Such a page must not be discarded.
    raw = divider_page()

    raw["blocks"][0]["lines"][0] = line(
        span(
            "LARGE DIVIDER WORDING",
            x=130.0,
            y=90.0,
            size=BODY * 1.85,
            width=320.0,
            bold=True,
        ),
        span(
            "x",
            x=450.0,
            y=90.0,
            size=BODY,
            width=8.0,
        ),
    )

    normalized = pdf.normalize_pages([raw])[0]

    assert normalized.lines[0].size > BODY

    assert not pdf._is_part_divider(
        normalized,
        BODY,
        CONFIG,
    )

    pages, config = document_with_divider(raw)

    first = mapped_ranges(pages, config)[0]

    assert first.last_page == 3
    assert first.excluded_pages == ()


@pytest.mark.parametrize(
    "size",
    [
        BODY * CONFIG.opening_min_ratio,
        BODY * 1.65,
        BODY * CONFIG.opening_max_ratio,
    ],
)
def test_divider_size_threshold_is_inclusive(size: float) -> None:
    normalized = pdf.normalize_pages(
        [
            divider_page(
                first_size=BODY * CONFIG.drop_cap_min_ratio,
                second_size=size,
            )
        ]
    )[0]

    assert pdf._is_part_divider(
        normalized,
        BODY,
        CONFIG,
    )


def test_divider_below_summary_size_is_not_trimmed() -> None:
    pages, config = document_with_divider(
        divider_page(
            second_size=BODY * (CONFIG.summary_min_ratio - 0.01),
        )
    )

    first = mapped_ranges(pages, config)[0]

    assert first.last_page == 3
    assert first.excluded_pages == ()


def test_divider_center_tolerance_uses_document_body_size() -> None:
    size = BODY * 1.65
    width = 120.0

    center = PAGE_WIDTH / 2 + CONFIG.center_tolerance_em * BODY

    raw = page(
        text_block(
            line(
                span(
                    "PART TWO",
                    x=center - width / 2,
                    y=90.0,
                    size=BODY * 1.85,
                    width=width,
                    bold=True,
                )
            ),
            text_line(
                "Gardens and Rivers",
                y=135.0,
                size=size,
                centered=True,
            ),
        )
    )

    normalized = pdf.normalize_pages([raw])[0]

    assert pdf._is_part_divider(
        normalized,
        BODY,
        CONFIG,
    )


def test_empty_page_is_not_a_part_divider() -> None:
    normalized = pdf.normalize_pages([page()])[0]

    assert not pdf._is_part_divider(
        normalized,
        BODY,
        CONFIG,
    )


def test_one_line_page_is_not_a_part_divider() -> None:
    normalized = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line(
                        "PART TWO",
                        size=BODY * 1.85,
                        centered=True,
                        bold=True,
                    )
                )
            )
        ]
    )[0]

    assert not pdf._is_part_divider(
        normalized,
        BODY,
        CONFIG,
    )


def test_single_page_opening_is_never_excluded() -> None:
    # A number-and-title opening has two large centered lines.
    # The divider predicate can therefore match it, but the range
    # eligibility guard must prevent its exclusion.
    pages = document()

    pages[1] = plain_chapter(
        1,
        "Copper Gardens",
    )

    normalized = pdf.normalize_pages(pages)
    ranges = mapped_ranges(pages, CONFIG)

    first = ranges[0]

    assert not pdf._is_part_divider(
        normalized[1],
        BODY,
        CONFIG,
    )

    assert first.first_page == first.last_page == 2
    assert first.excluded_pages == ()

    # The existing empty-body validation must remain authoritative.
    with pytest.raises(
        pdf.ExtractionError,
        match=r"empty physical page|zero body words",
    ):
        extract(pages)


def test_zero_page_range_fails_closed_before_trimming() -> None:
    pages, config = document_with_divider()
    normalized = pdf.normalize_pages(pages)
    chapter = mapped_ranges(pages, config)[0]

    invalid = replace(
        chapter,
        last_page=chapter.first_page - 1,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"chapter range contains zero pages",
    ):
        pdf._trim_trailing_divider(
            normalized,
            invalid,
            body_size=BODY,
            config=config,
        )


@pytest.mark.parametrize(
    "first,last",
    [
        (0, 2),
        (-1, 2),
        (2, 999),
    ],
)
def test_divider_trim_rejects_out_of_bounds_range(
    first: int,
    last: int,
) -> None:
    pages, config = document_with_divider()
    normalized = pdf.normalize_pages(pages)
    chapter = mapped_ranges(pages, config)[0]

    invalid = replace(
        chapter,
        first_page=first,
        last_page=last,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"outside physical PDF pages",
    ):
        pdf._trim_trailing_divider(
            normalized,
            invalid,
            body_size=BODY,
            config=config,
        )


def test_divider_trim_requires_matching_opening_page() -> None:
    pages, config = document_with_divider()
    normalized = pdf.normalize_pages(pages)
    chapter = mapped_ranges(pages, config)[0]

    invalid = replace(
        chapter,
        first_page=1,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"disagrees with its opening page",
    ):
        pdf._trim_trailing_divider(
            normalized,
            invalid,
            body_size=BODY,
            config=config,
        )


def test_divider_trim_requires_physical_page_identity() -> None:
    pages, config = document_with_divider()
    normalized = list(pdf.normalize_pages(pages))

    chapter = replace(
        mapped_ranges(pages, config)[0],
        last_page=3,
        excluded_pages=(),
    )

    normalized[2] = replace(
        normalized[2],
        number=99,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"physical page identity mismatch",
    ):
        pdf._trim_trailing_divider(
            normalized,
            chapter,
            body_size=BODY,
            config=config,
        )


def test_nontrailing_divider_is_not_excluded() -> None:
    pages, _config = document_with_divider()

    # The divider is followed by another page of the same chapter.
    # Only the actual trailing physical page may be considered.
    pages.insert(
        3,
        page(text_block(regular_body(text="Additional garden material remains visible."))),
    )

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    first = mapped_ranges(pages, config)[0]

    assert first.first_page == 2
    assert first.last_page == 4
    assert first.excluded_pages == ()

    chapter = extract(pages, config=config).chapters[0]

    assert any(block.first_page == 3 for block in chapter.blocks)

    assert any(block.first_page == 4 for block in chapter.blocks)


def test_only_one_trailing_divider_is_excluded_per_range() -> None:
    # Consecutive divider-like pages lack preceding body-size evidence.
    # Neither may be automatically excluded.
    pages, _config = document_with_divider()
    pages.insert(3, divider_page())

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    first = mapped_ranges(pages, config)[0]

    assert first.first_page == 2
    assert first.last_page == 4
    assert first.excluded_pages == ()


def test_divider_exclusion_works_for_multiple_chapters() -> None:
    pages = document()

    pages.insert(2, divider_page())
    pages.insert(4, divider_page())

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    result = extract(pages, config=config)

    assert [
        (
            chapter.first_page,
            chapter.last_page,
            chapter.diagnostics.excluded_pages,
        )
        for chapter in result.chapters
    ] == [
        (2, 2, (3,)),
        (4, 4, (5,)),
        (6, 6, ()),
    ]


def test_final_chapter_trailing_divider_is_excluded() -> None:
    # Despite the legacy test name, no automatic exclusion is permitted
    # without a following verified chapter opening.
    pages = document()
    pages.append(divider_page())

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    final = extract(
        pages,
        config=config,
    ).chapters[-1]

    assert final.first_page == 4
    assert final.last_page == 5
    assert final.diagnostics.excluded_pages == ()


def test_divider_exclusion_preserves_reviewed_hyphen_decisions() -> None:
    pages = hyphen_document()

    resolutions = reviewed(
        {
            "selftesting": "restore_hyphen",
            "replay": "keep_joined",
        }
    )

    baseline = extract(
        pages,
        resolutions=resolutions,
    ).chapters[0]

    pages.insert(2, divider_page())

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    result = extract(
        pages,
        config=config,
        resolutions=resolutions,
    )

    chapter = result.chapters[0]

    assert chapter.blocks == baseline.blocks

    assert chapter.diagnostics.word_count == baseline.diagnostics.word_count

    assert chapter.diagnostics.hyphen_resolutions == baseline.diagnostics.hyphen_resolutions

    assert chapter.diagnostics.excluded_pages == (3,)

    assert (
        dict(chapter.diagnostics.block_counts)["h1"]
        == dict(baseline.diagnostics.block_counts)["h1"]
        == 2
    )


def test_divider_exclusion_does_not_bypass_unresolved_hyphens() -> None:
    pages = hyphen_document()
    pages.insert(2, divider_page())

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    with pytest.raises(pdf.UnresolvedHyphenError) as captured:
        extract(pages, config=config)

    assert captured.value.tokens == (
        "replay",
        "selftesting",
    )


def test_divider_diagnostics_contain_page_ids_but_no_text() -> None:
    pages, config = document_with_divider()

    result = extract(pages, config=config)

    diagnostic = result.chapters[0].diagnostics.to_dict()

    assert diagnostic["excluded_pages"] == (3,)
    assert diagnostic["last_page"] == 2

    diagnostic_bytes = canonical(result.diagnostics())

    assert b"PART TWO" not in diagnostic_bytes
    assert b"Gardens and Rivers" not in diagnostic_bytes
    assert b"Chapter summary" not in diagnostic_bytes

    decoded = json.loads(diagnostic_bytes)

    assert decoded["chapters"][0]["excluded_pages"] == [3]
    assert decoded["chapters"][1]["excluded_pages"] == []


def test_divider_exclusion_is_deterministic() -> None:
    pages_a, config_a = document_with_divider()
    pages_b, config_b = document_with_divider()

    first = extract(pages_a, config=config_a)
    second = extract(pages_b, config=config_b)

    assert first == second
    assert first.fingerprint == second.fingerprint

    assert canonical(first.diagnostics()) == canonical(second.diagnostics())

    assert first.chapters[0].diagnostics.excluded_pages == (3,)


def test_selected_chapter_retains_divider_exclusion_evidence() -> None:
    pages, config = document_with_divider()

    result = extract(
        pages,
        config=config,
        chapter_numbers=(1,),
    )

    assert len(result.chapters) == 1
    assert result.chapters[0].number == 1
    assert result.chapters[0].last_page == 2
    assert result.chapters[0].diagnostics.excluded_pages == (3,)
