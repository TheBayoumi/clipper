"""Wrapped-line joining rules for PDF paragraphs."""

from __future__ import annotations

import pytest

from clipper.books import pdf_chapters as pdf


def line(text: str) -> pdf.Line:
    span = pdf.Span(text=text, size=10.0, flags=0, font="Serif", bbox=(72.0, 100.0, 200.0, 112.0))
    return pdf.Line(
        page=1, block_index=0, line_index=0, spans=(span,), bbox=(72.0, 100.0, 200.0, 112.0)
    )


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("plain words", "continue here", "plain words continue here"),
        ("ends with dash\u2014", "next line", "ends with dash\u2014next line"),
        ("line end", "\u2014starts with dash", "line end\u2014starts with dash"),
    ],
)
def test_join_paragraph_line_dash_rules(left: str, right: str, expected: str) -> None:
    assert pdf._join_paragraph_line(left, line(right)) == expected
