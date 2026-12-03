"""Regression tests for undecodable Unicode source span rejection."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from clipper.books import pdf_chapters as pdf

SOURCE_SHA256 = "a" * 64
BODY_SIZE = 14.4

CONFIG = pdf.LayoutConfig(
    contents_start_page=1,
    contents_end_page=1,
    body_end_page_exclusive=3,
)


def _line(
    text: str,
    *,
    x: float,
    y: float,
    width: float,
    size: float = BODY_SIZE,
) -> dict[str, object]:
    bbox = (x, y, x + width, y + size)

    return {
        "bbox": bbox,
        "dir": (1.0, 0.0),
        "wmode": 0,
        "spans": [
            {
                "text": text,
                "size": size,
                "font": "Synthetic",
                "flags": 0,
                "bbox": bbox,
            }
        ],
    }


def _page(
    lines: Sequence[dict[str, object]],
) -> pdf.PageDict:
    return {
        "width": 600.0,
        "height": 800.0,
        "blocks": [
            {
                "type": 0,
                "lines": list(lines),
            }
        ],
    }


def _document(body_text: str) -> tuple[pdf.PageDict, ...]:
    opening_size = BODY_SIZE * 1.65

    return (
        _page(
            [
                _line(
                    "1 Copper Gardens",
                    x=60.0,
                    y=70.0,
                    width=200.0,
                )
            ]
        ),
        _page(
            [
                _line(
                    "1",
                    x=290.0,
                    y=35.0,
                    width=20.0,
                    size=opening_size,
                ),
                _line(
                    "Copper Gardens",
                    x=200.0,
                    y=80.0,
                    width=200.0,
                    size=opening_size,
                ),
                _line(
                    body_text,
                    x=60.0,
                    y=150.0,
                    width=300.0,
                ),
                _line(
                    "Additional synthetic body material.",
                    x=60.0,
                    y=190.0,
                    width=300.0,
                ),
            ]
        ),
    )


def _extract(body_text: str) -> pdf.ExtractionResult:
    return pdf.extract_chapters(
        _document(body_text),
        source_sha256=SOURCE_SHA256,
        config=CONFIG,
    )


@pytest.mark.parametrize(
    "invalid_character",
    [
        "\ud800",
        "\udbff",
        "\udc00",
        "\udfff",
        "\ud800\udc00",
        "\ufffd",
    ],
    ids=[
        "first-high-surrogate",
        "last-high-surrogate",
        "first-low-surrogate",
        "last-low-surrogate",
        "explicit-surrogate-pair",
        "replacement-character",
    ],
)
def test_public_extraction_rejects_undecodable_source_span(
    invalid_character: str,
) -> None:
    text = "Synthetic private prefix " + invalid_character + " synthetic private suffix."

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        _extract(text)

    error = excinfo.value

    assert type(error) is pdf.WarnedStructuralPageError
    assert str(error) == "private PDF parser emitted native diagnostics"

    assert error.__cause__ is None
    assert error.__context__ is None

    assert "Synthetic private prefix" not in str(error)
    assert "synthetic private suffix" not in str(error)
    assert not isinstance(error, UnicodeEncodeError)


@pytest.mark.parametrize(
    "text",
    [
        "Ordinary synthetic text.",
        "A cafe\u0301 beside the river.",
        "A synthetic supplementary symbol \U0001f600.",
        "A supplementary letter \U00010400 remains valid.",
        "Valid characters \ud7ff and \ue000.",
    ],
    ids=[
        "ascii",
        "combining-mark",
        "supplementary-symbol",
        "supplementary-letter",
        "outside-surrogate-boundaries",
    ],
)
def test_valid_unicode_source_text_is_preserved(text: str) -> None:
    result = _extract(text)

    assert len(result.chapters) == 1

    assert any(block.kind == "p" and block.text == text for block in result.chapters[0].blocks)


def test_valid_source_extraction_remains_deterministic() -> None:
    text = "A synthetic cafe\u0301 beside the river."

    first = _extract(text)
    second = _extract(text)

    assert first == second
    assert first.fingerprint == second.fingerprint
