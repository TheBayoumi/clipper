"""Synthetic regression tests for opening-specific title-run bounds."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from test_books_pdf_chapters import (
    BODY,
    CONFIG,
    contents,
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

DECORATIVE_LINES = (
    "Decorative first row",
    "Decorative second row",
    "Decorative third row",
    "Decorative fourth row",
)


def decorative_run(
    *,
    start_y: float = 250.0,
) -> list[dict[str, Any]]:
    return [
        text_line(
            text,
            y=start_y + 30.0 * index,
            size=BODY * 1.65,
            centered=True,
        )
        for index, text in enumerate(DECORATIVE_LINES)
    ]


def test_collect_title_run_does_not_raise_on_four_lines() -> None:
    normalized = pdf.normalize_pages([page(text_block(*decorative_run()))])[0]

    collected = pdf._collect_title_run(
        normalized,
        0,
        body_size=BODY,
        config=CONFIG,
    )

    assert tuple(item.text for item in collected) == DECORATIVE_LINES
    assert len(collected) == 4


def test_unrelated_four_line_run_inside_chapter_is_retained() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        regular_body(y=150.0),
        *decorative_run(),
        regular_body(
            y=420.0,
            text="The chapter body continues here.",
        ),
    )

    result = extract(pages)
    chapter = result.chapters[1]

    assert chapter.title == "Silver Rivers"

    assert [block.text for block in chapter.blocks if block.kind == "h1"] == ["2", "Silver Rivers"]

    body = " ".join(block.text for block in chapter.blocks if block.kind != "h1")

    for text in DECORATIVE_LINES:
        assert body.count(text) == 1


def test_unrelated_four_line_run_on_continuation_page_is_retained() -> None:
    pages = document()

    pages.insert(
        3,
        page(
            text_block(
                regular_body(y=100.0),
                *decorative_run(),
            )
        ),
    )

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
    )

    result = extract(pages, config=config)
    chapter = result.chapters[1]

    assert chapter.first_page == 3
    assert chapter.last_page == 4

    continuation_text = " ".join(block.text for block in chapter.blocks if block.first_page == 4)

    for text in DECORATIVE_LINES:
        assert continuation_text.count(text) == 1


def test_unrelated_numbered_large_font_run_is_not_a_chapter_opening() -> None:
    pages = document()

    pages[2] = plain_chapter(
        2,
        "Silver Rivers",
        regular_body(y=150.0),
        text_line(
            "99",
            y=210.0,
            size=BODY * 1.65,
            centered=True,
        ),
        *decorative_run(),
        regular_body(y=420.0),
    )

    ranges = mapped_ranges(pages, CONFIG)

    assert len(ranges) == 3
    assert ranges[1].opening.title_text == "Silver Rivers"


def test_numbered_four_line_toc_prefix_is_rejected() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers", "Additional", "Title"),
        regular_body(y=260.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"title exceeds supported line bound",
    ):
        extract(pages)


def test_numbered_four_line_exact_toc_title_is_rejected() -> None:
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
        regular_body(y=260.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"title exceeds supported line bound",
    ):
        extract(pages)


def test_overlong_contents_related_title_without_number_fails() -> None:
    pages = document()

    pages[2] = page(
        text_block(
            *[
                text_line(
                    text,
                    y=75.0 + 30.0 * index,
                    size=BODY * 1.65,
                    centered=True,
                )
                for index, text in enumerate(("Silver", "Rivers", "Additional", "Title"))
            ],
            regular_body(y=260.0),
        )
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"chapter 2 opening not found",
    ):
        extract(pages)


def test_short_toc_prefix_still_fails_closed() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        ("Silver Rivers", "Additional Title"),
        regular_body(y=220.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"only prefix-matches contents",
    ):
        extract(pages)


def test_short_title_without_number_still_fails_closed() -> None:
    pages = document()

    pages[2] = page(
        text_block(
            text_line(
                "Silver Rivers",
                y=75.0,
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


def test_short_title_with_wrong_number_still_fails_closed() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        9,
        ("Silver", "Rivers"),
        regular_body(y=220.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"opening number mismatch",
    ):
        extract(pages)


def test_title_collection_stops_before_number_line() -> None:
    normalized = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line(
                        "Decorative heading",
                        y=100.0,
                        size=BODY * 1.65,
                        centered=True,
                    ),
                    text_line(
                        "7",
                        y=130.0,
                        size=BODY * 1.65,
                        centered=True,
                    ),
                    text_line(
                        "Another heading",
                        y=160.0,
                        size=BODY * 1.65,
                        centered=True,
                    ),
                )
            )
        ]
    )[0]

    collected = pdf._collect_title_run(
        normalized,
        0,
        body_size=BODY,
        config=CONFIG,
    )

    assert tuple(item.text for item in collected) == ("Decorative heading",)


@pytest.mark.parametrize(
    ("title_lines", "expected"),
    [
        (("Silver Rivers",), "Silver Rivers"),
        (("Silver", "Rivers"), "Silver Rivers"),
        (
            ("Silver", "Mountain", "Rivers"),
            "Silver Mountain Rivers",
        ),
    ],
)
def test_supported_complete_titles_remain_unchanged(
    title_lines: tuple[str, ...],
    expected: str,
) -> None:
    pages = document()

    pages[0] = contents(
        (
            (1, "Copper Gardens"),
            (2, expected),
            (3, "Golden Towers"),
        )
    )

    pages[2] = wrapped_chapter(
        2,
        title_lines,
        regular_body(
            y=250.0,
            text="A synthetic paragraph remains unchanged.",
        ),
    )

    first = extract(pages)
    second = extract(pages)

    assert first == second
    assert first.fingerprint == second.fingerprint

    chapter = first.chapters[1]

    assert chapter.title == expected

    assert [block.text for block in chapter.blocks if block.kind == "h1"] == ["2", expected]

    assert [block.text for block in chapter.blocks if block.kind == "p"] == [
        "A synthetic paragraph remains unchanged."
    ]


def test_unrelated_run_does_not_match_contents_prefix() -> None:
    normalized = pdf.normalize_pages([page(text_block(*decorative_run()))])[0]

    by_title = {
        pdf._norm("Silver Rivers"): pdf.ChapterTitle(
            2,
            "Silver Rivers",
        )
    }

    assert not pdf._title_prefix_matches_contents(
        normalized.lines,
        by_title,
    )


def test_empty_run_has_no_contents_prefix() -> None:
    assert not pdf._title_prefix_matches_contents((), {})


def test_complete_run_is_not_its_own_proper_prefix() -> None:
    normalized = pdf.normalize_pages(
        [
            page(
                text_block(
                    text_line(
                        "Silver Rivers",
                        size=BODY * 1.65,
                        centered=True,
                    )
                )
            )
        ]
    )[0]

    by_title = {
        pdf._norm("Silver Rivers"): pdf.ChapterTitle(
            2,
            "Silver Rivers",
        )
    }

    assert not pdf._title_prefix_matches_contents(
        normalized.lines,
        by_title,
    )
