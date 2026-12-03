"""Synthetic regression tests for reconstructed punctuation boundaries."""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_books_pdf_chapters import (
    BODY,
    cluster_span,
    large_initial,
    line,
    normalized_lines,
    repair,
    small_caps_span,
)

from clipper.books import pdf_chapters as pdf


@pytest.mark.parametrize(
    ("left_text", "right_text"),
    [
        ("ARDEN,", "STONES"),
        ("ARDEN", ",STONES"),
        ("ARDEN-", "STONES"),
        ("ARDEN:", "STONES"),
        ("ARDEN.", "STONES"),
        ("ARDEN)", "STONES"),
        ("ARDEN", "(STONES"),
        ("ARDEN", "\u2014STONES"),
        ("ARDEN!", "?"),
    ],
)
def test_new_punctuation_boundary_requires_tight_adjacency(
    left_text: str,
    right_text: str,
) -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"word boundary lacks adjacency evidence",
    ):
        repair(
            line(
                large_initial(),
                small_caps_span(
                    left_text,
                    x=77.0,
                    width=25.0,
                ),
            ),
            line(
                cluster_span(
                    right_text,
                    x=102.0 + 0.30 * BODY,
                    width=45.0,
                )
            ),
        )


@pytest.mark.parametrize(
    ("left_text", "right_text", "expected"),
    [
        ("ARDEN,", "STONES", "GARDEN,STONES"),
        ("ARDEN", ", STONES", "GARDEN, STONES"),
        ("ARDEN-", "STONES", "GARDEN-STONES"),
        ("ARDEN", "!", "GARDEN!"),
        ("ARDEN", "12", "GARDEN12"),
    ],
)
def test_tightly_adjacent_new_boundary_preserves_exact_glyphs(
    left_text: str,
    right_text: str,
    expected: str,
) -> None:
    rebuilt, consumed, evidence = repair(
        line(
            large_initial(),
            small_caps_span(
                left_text,
                x=77.0,
                width=25.0,
            ),
        ),
        line(
            cluster_span(
                right_text,
                x=102.0 + 0.05 * BODY,
                width=45.0,
            )
        ),
    )

    assert rebuilt == expected
    assert consumed == 2
    assert evidence is not None


@pytest.mark.parametrize(
    ("left_text", "right_text", "expected"),
    [
        ("ARDEN, ", "STONES", "GARDEN, STONES"),
        ("ARDEN,", " STONES", "GARDEN, STONES"),
        ("ARDEN, ", " STONES", "GARDEN,  STONES"),
    ],
)
def test_literal_whitespace_preserves_original_separator(
    left_text: str,
    right_text: str,
    expected: str,
) -> None:
    rebuilt, consumed, evidence = repair(
        line(
            large_initial(),
            small_caps_span(
                left_text,
                x=77.0,
                width=25.0,
            ),
        ),
        line(
            cluster_span(
                right_text,
                x=102.0 + 0.30 * BODY,
                width=45.0,
            )
        ),
    )

    assert rebuilt == expected
    assert consumed == 2
    assert evidence is not None


def test_existing_same_line_adjacency_is_not_newly_introduced() -> None:
    rebuilt, consumed, evidence = repair(
        line(
            large_initial(),
            small_caps_span(
                "ARDEN,",
                x=77.0,
                width=25.0,
            ),
            cluster_span(
                "STONES",
                x=102.0 + 0.30 * BODY,
                width=45.0,
            ),
        )
    )

    assert rebuilt == "GARDEN,STONES"
    assert consumed == 1
    assert evidence is not None


def test_reordered_same_line_punctuation_requires_adjacency() -> None:
    # Physical x ordering introduces a boundary that was not present
    # in the original within-line span order.
    with pytest.raises(
        pdf.ExtractionError,
        match=r"word boundary lacks adjacency evidence",
    ):
        repair(
            line(
                large_initial(),
                cluster_span(
                    "STONES",
                    x=102.0 + 0.30 * BODY,
                    width=45.0,
                ),
                small_caps_span(
                    "ARDEN,",
                    x=77.0,
                    width=25.0,
                ),
            )
        )


@pytest.mark.parametrize(
    ("gap_em", "accepted"),
    [
        (-0.13, False),
        (-0.11, True),
        (0.00, True),
        (0.14, True),
        (0.16, False),
        (0.30, False),
    ],
)
def test_punctuation_boundary_gap_limits(
    gap_em: float,
    accepted: bool,
) -> None:
    lines = normalized_lines(
        line(
            small_caps_span(
                "GARDEN,",
                x=77.0,
                width=35.0,
            )
        ),
        line(
            cluster_span(
                "STONES",
                x=112.0 + gap_em * BODY,
                width=45.0,
            )
        ),
    )

    # ordered is the reconstruction order (drop-cap row first), not the
    # y-sorted line order returned by normalization.
    spans = {span.text: span for item in lines for span in item.spans}
    ordered = (spans["GARDEN,"], spans["STONES"])

    if accepted:
        pdf._validate_reconstructed_boundaries(
            ordered,
            lines,
            body_size=BODY,
        )
    else:
        with pytest.raises(
            pdf.ExtractionError,
            match=r"word boundary lacks adjacency evidence",
        ):
            pdf._validate_reconstructed_boundaries(
                ordered,
                lines,
                body_size=BODY,
            )


def test_empty_span_boundary_remains_rejected() -> None:
    lines = normalized_lines(
        line(
            small_caps_span("GARDEN,", x=77.0, width=35.0),
        ),
        line(
            cluster_span("STONES", x=112.0, width=45.0),
        ),
    )

    ordered = (
        replace(lines[0].spans[0], text=""),
        lines[1].spans[0],
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"empty source span",
    ):
        pdf._validate_reconstructed_boundaries(
            ordered,
            lines,
            body_size=BODY,
        )


def test_clean_punctuation_repair_is_deterministic() -> None:
    geometry = (
        line(
            large_initial(),
            small_caps_span("ARDEN,", x=77.0, width=25.0),
        ),
        line(
            cluster_span(" STONES", x=102.0, width=45.0),
        ),
    )

    first = repair(*geometry)
    second = repair(*geometry)

    assert first == second
    assert first[0] == "GARDEN, STONES"
