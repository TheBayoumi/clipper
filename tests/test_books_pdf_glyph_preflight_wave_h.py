"""Regression tests for glyph preflight container and resource consistency."""

from __future__ import annotations

from copy import deepcopy
from typing import cast

import pytest
from test_books_pdf_warning_verification_wave_d import (
    SOURCE_SHA,
    _document,
)

from clipper.books import pdf_chapters as pdf
from clipper.books import pdf_page_verification as verification


def _tuple_arrays(value: object) -> object:
    """Convert synthetic native arrays to concrete tuple-backed arrays."""
    if type(value) is dict:
        return {key: _tuple_arrays(child) for key, child in value.items()}

    if type(value) is list or type(value) is tuple:
        return tuple(_tuple_arrays(child) for child in value)

    return value


@pytest.mark.parametrize("tuple_backed", [False, True])
@pytest.mark.parametrize("warned", [(), (3,)])
def test_glyph_failure_precedes_earlier_rotated_geometry_in_both_containers(
    tuple_backed: bool,
    warned: tuple[int, ...],
) -> None:
    pages, config = _document(body_text="Blue\ufffdstones remain visible.")

    modified = list(deepcopy(pages))

    first = modified[0]["blocks"][0]["lines"][0]

    first["dir"] = (0.0, 1.0)

    if tuple_backed:
        supplied = cast(
            tuple[pdf.PageDict, ...],
            _tuple_arrays(modified),
        )

    else:
        supplied = tuple(modified)

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf.extract_chapters(
            supplied,
            source_sha256=SOURCE_SHA,
            config=config,
            warned_pages=warned,
        )

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


@pytest.mark.parametrize("tuple_backed", [False, True])
def test_clean_seventeen_million_character_preflight_passes(
    tuple_backed: bool,
) -> None:
    pages, config = _document(body_text="a" * 17_000_000)

    supplied = (
        cast(
            tuple[pdf.PageDict, ...],
            _tuple_arrays(pages),
        )
        if tuple_backed
        else pages
    )

    assert not pdf._has_scoped_undecodable_glyphs(
        supplied,
        config=config,
        warned_pages=(),
    )


def test_preflight_still_rejects_above_established_character_ceiling() -> None:
    pages, config = _document(body_text="a" * 20_000_001)

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf._has_scoped_undecodable_glyphs(
            pages,
            config=config,
            warned_pages=(),
        )

    assert str(excinfo.value) == verification.ERROR


def test_tuple_backed_clean_document_keeps_extraction_identity() -> None:
    pages, config = _document()

    tuple_pages = cast(
        tuple[pdf.PageDict, ...],
        _tuple_arrays(pages),
    )

    original = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
    )

    converted = pdf.extract_chapters(
        tuple_pages,
        source_sha256=SOURCE_SHA,
        config=config,
    )

    assert original == converted
    assert original.fingerprint == converted.fingerprint


def _with_extra_spans(extra: int) -> tuple[tuple[pdf.PageDict, ...], pdf.LayoutConfig, int]:
    pages, config = _document()
    modified = list(deepcopy(pages))
    line = modified[0]["blocks"][0]["lines"][0]
    existing = len(line["spans"])
    shared = {"text": "", "font": "x", "size": 10.0, "flags": 0, "bbox": (0, 0, 1, 1)}
    line["spans"] = [*line["spans"], *([shared] * extra)]
    total = sum(
        len(ln["spans"])
        for page in modified
        for block in page["blocks"]
        if block.get("type") == 0
        for ln in block["lines"]
    )
    assert existing >= 1
    return tuple(modified), config, total


def test_preflight_accepts_span_count_exactly_at_normalizer_limit() -> None:
    _, _, base = _with_extra_spans(0)
    pages, config, total = _with_extra_spans(pdf.MAX_SPANS - base)

    assert total == pdf.MAX_SPANS
    assert not pdf._has_scoped_undecodable_glyphs(
        pages,
        config=config,
        warned_pages=(),
    )


def test_preflight_rejects_span_count_one_above_normalizer_limit() -> None:
    _, _, base = _with_extra_spans(0)
    pages, config, total = _with_extra_spans(pdf.MAX_SPANS - base + 1)

    assert total == pdf.MAX_SPANS + 1

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf._has_scoped_undecodable_glyphs(
            pages,
            config=config,
            warned_pages=(),
        )

    assert str(excinfo.value) == verification.ERROR
