"""Synthetic tests for complete title runs and exclusive row ownership."""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_books_pdf_chapters import (
    BODY,
    CONFIG,
    cluster_span,
    contents,
    document,
    extract,
    large_initial,
    line,
    list_item,
    list_marker,
    merge_markers,
    normalized_lines,
    regular_body,
    repair,
    small_caps_span,
    text_line,
    wrapped_chapter,
)

from clipper.books import pdf_chapters as pdf

# ---------------------------------------------------------------------------
# Finding 2: complete title runs
# ---------------------------------------------------------------------------


def test_complete_two_line_title_is_accepted() -> None:
    pages = document()
    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers"),
        regular_body(y=200.0),
    )

    chapter = extract(pages).chapters[1]

    assert chapter.title == "Silver Rivers"
    assert [block.text for block in chapter.blocks if block.kind == "h1"] == ["2", "Silver Rivers"]


def test_complete_three_line_title_is_accepted() -> None:
    pages = document()

    pages[0] = contents(
        (
            (1, "Copper Gardens"),
            (2, "Silver Mountain Rivers"),
            (3, "Golden Towers"),
        )
    )

    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Mountain", "Rivers"),
        regular_body(y=220.0),
    )

    chapter = extract(pages).chapters[1]

    assert chapter.title == "Silver Mountain Rivers"

    assert [block.text for block in chapter.blocks if block.kind == "h1"] == [
        "2",
        "Silver Mountain Rivers",
    ]


def test_one_line_prefix_of_two_line_visual_title_fails() -> None:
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


def test_two_line_prefix_of_three_line_visual_title_fails() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers", "Additional Title"),
        regular_body(y=220.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"only prefix-matches contents",
    ):
        extract(pages)


def test_title_run_beyond_three_lines_fails() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers", "Additional", "Title"),
        regular_body(y=240.0),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"title exceeds supported line bound",
    ):
        extract(pages)


def test_full_title_preferred_over_another_toc_prefix() -> None:
    pages = document()

    pages[0] = contents(
        (
            (1, "Copper Gardens"),
            (2, "Silver Rivers"),
            (3, "Silver"),
        )
    )

    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers"),
        regular_body(y=220.0),
    )

    pages[3] = wrapped_chapter(
        3,
        ("Silver",),
        regular_body(y=200.0),
    )

    result = extract(pages)

    assert [chapter.title for chapter in result.chapters] == [
        "Copper Gardens",
        "Silver Rivers",
        "Silver",
    ]


def test_geometrically_separate_large_line_is_preserved() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers"),
        text_line(
            "Separate opening statement",
            y=190.0,
            size=BODY * 1.65,
            centered=True,
        ),
        regular_body(
            y=260.0,
            text="Quiet water passes through a valley.",
        ),
    )

    chapter = extract(pages).chapters[1]

    assert chapter.title == "Silver Rivers"

    assert any(block.text == "Separate opening statement" for block in chapter.blocks)


def test_title_run_stops_at_body_typography() -> None:
    pages = document()

    pages[2] = wrapped_chapter(
        2,
        ("Silver", "Rivers"),
        regular_body(y=145.0),
    )

    chapter = extract(pages).chapters[1]

    assert chapter.title == "Silver Rivers"
    assert any(block.kind == "p" for block in chapter.blocks)


# ---------------------------------------------------------------------------
# Finding 5: complete same-row inspection
# ---------------------------------------------------------------------------


def test_list_item_can_sort_before_its_marker() -> None:
    merged = merge_markers(
        list_marker("1.", y=150.0),
        list_item(
            "Blue stones.",
            y=148.0,
        ),
    )

    assert len(merged) == 1
    assert merged[0].text == "1. Blue stones."
    assert merged[0].bbox[1] == 148.0


def test_earlier_competing_list_line_is_not_ignored() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"missing or ambiguous item geometry",
    ):
        merge_markers(
            list_item(
                "Earlier competing text.",
                x=130.0,
                y=148.0,
            ),
            list_marker("1.", y=150.0),
            list_item(
                "Later competing text.",
                x=140.0,
                y=151.0,
            ),
        )


def test_earlier_distant_competing_row_is_not_ignored() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"competing same-row text",
    ):
        merge_markers(
            list_item(
                "Distant competing text.",
                x=400.0,
                y=148.0,
            ),
            list_marker("1.", y=150.0),
            list_item(
                "Ordinary item.",
                x=130.0,
                y=151.0,
            ),
        )


def test_list_item_cannot_have_two_marker_owners() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"multiple competing marker owners",
    ):
        merge_markers(
            list_marker("1.", x=82.0, y=150.0),
            list_marker("2.", x=82.0, y=151.0),
            list_item(
                "Shared item.",
                x=130.0,
                y=150.0,
            ),
        )


def test_two_valid_list_rows_preserve_text_and_order() -> None:
    merged = merge_markers(
        list_marker("1.", y=150.0),
        list_item("Blue stones.", y=148.0),
        list_marker("2.", y=175.0),
        list_item("White flowers.", y=176.0),
    )

    assert [item.text for item in merged] == [
        "1. Blue stones.",
        "2. White flowers.",
    ]


def test_list_without_markers_retains_original_lines() -> None:
    lines = normalized_lines(
        regular_body(y=150.0),
        regular_body(y=170.0),
    )

    assert (
        pdf._merge_list_markers(
            lines,
            body_size=BODY,
        )
        == lines
    )


def test_marker_ownership_is_checked_before_any_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    original = pdf._merge_list_pair

    def count_merge(
        marker: pdf.Line,
        item: pdf.Line,
    ) -> pdf.Line:
        nonlocal calls
        calls += 1
        return original(marker, item)

    monkeypatch.setattr(
        pdf,
        "_merge_list_pair",
        count_merge,
    )

    with pytest.raises(pdf.ExtractionError):
        merge_markers(
            list_marker("1.", y=150.0),
            list_item("Valid first item.", y=150.0),
            list_marker("2.", y=200.0),
        )

    assert calls == 0


def test_marker_without_item_remains_a_typed_failure() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"missing or ambiguous",
    ):
        merge_markers(
            list_marker("1."),
        )


# ---------------------------------------------------------------------------
# Finding 6: proven drop-cap joins
# ---------------------------------------------------------------------------


def test_drop_cap_with_unrelated_preceding_body_word_fails() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"unproven preceding fragment",
    ):
        repair(
            line(
                cluster_span(
                    "STONE",
                    x=60.0,
                    width=35.0,
                    y=149.0,
                ),
                large_initial("G", x=95.0),
                small_caps_span(
                    "ARDEN",
                    x=112.0,
                    width=25.0,
                ),
            )
        )


def test_drop_cap_accepts_proven_single_letter_prefix() -> None:
    rebuilt, consumed, evidence = repair(
        line(
            cluster_span(
                "A",
                x=60.0,
                width=8.0,
                y=149.0,
            ),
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
                y=149.0,
            ),
        )
    )

    assert rebuilt == "AGATE opens."
    assert consumed == 1
    assert evidence is not None
    assert evidence.glyph_count == 5


def test_drop_cap_single_letter_prefix_requires_tight_adjacency() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"preceding glyph lacks proven word adjacency",
    ):
        repair(
            line(
                cluster_span(
                    "A",
                    x=60.0,
                    width=8.0,
                    y=149.0,
                ),
                large_initial("G", x=72.0),
                small_caps_span(
                    "ATE",
                    x=89.0,
                    width=20.0,
                ),
            )
        )


@pytest.mark.parametrize(
    "prefix",
    ["A ", "1", ",", "AB"],
)
def test_drop_cap_prefix_cannot_contain_unproven_characters(
    prefix: str,
) -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"unproven preceding fragment",
    ):
        repair(
            line(
                cluster_span(
                    prefix,
                    x=60.0,
                    width=8.0,
                    y=149.0,
                ),
                large_initial("G", x=68.0),
                small_caps_span(
                    "ATE",
                    x=85.0,
                    width=20.0,
                ),
            )
        )


def test_drop_cap_multiple_preceding_fragments_fail() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"unproven preceding fragment",
    ):
        repair(
            line(
                cluster_span(
                    "A",
                    x=60.0,
                    width=8.0,
                ),
                cluster_span(
                    "B",
                    x=68.0,
                    width=8.0,
                ),
                large_initial("G", x=76.0),
                small_caps_span(
                    "ATE",
                    x=93.0,
                    width=20.0,
                ),
            )
        )


def test_drop_cap_prefix_must_use_body_typography() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"unproven preceding fragment",
    ):
        repair(
            line(
                small_caps_span(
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
            )
        )


def test_cross_line_word_join_requires_stronger_adjacency() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"word boundary lacks adjacency evidence",
    ):
        repair(
            line(large_initial()),
            line(
                small_caps_span(
                    "ARDEN",
                    x=77.0 + 0.30 * BODY,
                    width=25.0,
                )
            ),
        )


def test_cross_line_word_join_with_close_geometry_passes() -> None:
    rebuilt, consumed, evidence = repair(
        line(large_initial()),
        line(
            small_caps_span(
                "ARDEN",
                x=77.0 + 0.05 * BODY,
                width=25.0,
            )
        ),
    )

    assert rebuilt == "GARDEN"
    assert consumed == 2
    assert evidence is not None


def test_cross_line_join_preserves_literal_separator() -> None:
    rebuilt, consumed, evidence = repair(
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
                x=102.0 + 0.30 * BODY,
                width=50.0,
            )
        ),
    )

    assert rebuilt == "GARDEN stones."
    assert consumed == 2
    assert evidence is not None


def test_cross_line_join_preserves_punctuation() -> None:
    rebuilt, consumed, evidence = repair(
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
                ", stones.",
                x=102.0,
                width=55.0,
            )
        ),
    )

    assert rebuilt == "GARDEN, stones."
    assert consumed == 2
    assert evidence is not None


def test_reconstructed_boundary_rejects_empty_span() -> None:
    normalized = normalized_lines(
        line(
            large_initial(),
            small_caps_span(
                "ARDEN",
                x=77.0,
                width=25.0,
            ),
        )
    )

    original = normalized[0].spans

    invalid = (
        original[0],
        replace(original[1], text=""),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"empty source span",
    ):
        pdf._validate_reconstructed_boundaries(
            invalid,
            normalized,
            body_size=BODY,
        )


def test_literal_character_inventory_preserved() -> None:
    rebuilt, consumed, evidence = repair(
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
        )
    )

    assert rebuilt == "GARDEN STONE"
    assert consumed == 1
    assert evidence is not None


def test_clean_geometry_retains_deterministic_result() -> None:
    first = extract(document(), config=CONFIG)
    second = extract(document(), config=CONFIG)

    assert first == second
    assert first.fingerprint == second.fingerprint
