"""Synthetic regression tests for acquisition-derived page exclusions."""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_books_pdf_chapter_text import (
    EXCLUDED_SHA,
    acquisition,
    chapter,
    convert,
)

from clipper.books import pdf_acquisition as acquisition_module
from clipper.books import pdf_chapter_text as conversion


def test_converter_uses_acquired_exclusion_inventory() -> None:
    acquired = acquisition(
        chapter(excluded=(3,)),
        excluded_digests=((3, EXCLUDED_SHA),),
    )

    book = convert(acquired)

    assert len(book.excluded_pages) == 1
    assert book.excluded_pages[0].page_number == 3
    assert book.excluded_pages[0].observed_text_sha256 == EXCLUDED_SHA


def test_identical_explicit_inventory_is_accepted() -> None:
    acquired = acquisition(
        chapter(excluded=(3,)),
        excluded_digests=((3, EXCLUDED_SHA),),
    )

    implicit = convert(acquired)

    explicit = convert(
        acquired,
        excluded_text_digests={3: EXCLUDED_SHA},
    )

    assert implicit == explicit
    assert implicit.fingerprint == explicit.fingerprint


@pytest.mark.parametrize(
    "supplied",
    [
        {},
        {3: "a" * 64},
        {4: EXCLUDED_SHA},
        {3: EXCLUDED_SHA, 4: EXCLUDED_SHA},
    ],
)
def test_caller_cannot_substitute_acquisition_evidence(
    supplied: dict[int, str],
) -> None:
    acquired = acquisition(
        chapter(excluded=(3,)),
        excluded_digests=((3, EXCLUDED_SHA),),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"differs from acquisition|complete excluded page evidence inventory mismatch",
    ):
        convert(
            acquired,
            excluded_text_digests=supplied,
        )


def test_caller_cannot_invent_missing_acquisition_evidence() -> None:
    acquired = replace(
        acquisition(chapter(excluded=(3,))),
        excluded_text_digests=(),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"differs from acquisition|complete excluded page evidence inventory mismatch",
    ):
        convert(
            acquired,
            excluded_text_digests={3: EXCLUDED_SHA},
        )


def test_duplicate_acquisition_exclusion_pages_are_rejected() -> None:
    base = acquisition(chapter(excluded=(3,)))
    pin = base.fingerprint

    acquired = replace(
        base,
        excluded_text_digests=(
            (3, EXCLUDED_SHA),
            (3, EXCLUDED_SHA),
        ),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            acquired,
            expected_acquisition_fingerprint=pin,
        )


@pytest.mark.parametrize(
    ("inventory", "expected_message"),
    [
        (((0, EXCLUDED_SHA),), "private PDF parser emitted native diagnostics"),
        (((99, EXCLUDED_SHA),), "private PDF parser emitted native diagnostics"),
        (((True, EXCLUDED_SHA),), "private PDF parser emitted native diagnostics"),
        (((3, "invalid"),), "private PDF parser emitted native diagnostics"),
    ],
)
def test_malformed_acquisition_exclusion_evidence_is_rejected(
    inventory: tuple[tuple[int, str], ...],
    expected_message: str,
) -> None:
    base = acquisition(chapter(excluded=(3,)))
    pin = base.fingerprint

    acquired = replace(
        base,
        excluded_text_digests=inventory,
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=expected_message,
    ):
        conversion.convert_private_pdf(
            acquired,
            expected_acquisition_fingerprint=pin,
        )


def test_empty_acquired_and_explicit_inventory_is_valid() -> None:
    acquired = replace(
        acquisition(chapter()),
        excluded_text_digests=(),
    )

    result = convert(
        acquired,
        excluded_text_digests={},
    )

    assert result.excluded_pages == ()


@pytest.mark.parametrize(
    ("inventory", "expected_message"),
    [
        (((0, EXCLUDED_SHA),), "acquired excluded page evidence is malformed"),
        (((99, EXCLUDED_SHA),), "acquired excluded page evidence is malformed"),
        (((True, EXCLUDED_SHA),), "private PDF parser emitted native diagnostics"),
        (((3, "invalid"),), "acquired excluded page evidence is malformed"),
    ],
)
def test_malformed_exclusion_evidence_with_matching_pin_reaches_semantic_check(
    inventory: tuple[tuple[int, str], ...],
    expected_message: str,
) -> None:
    base = acquisition(chapter(excluded=(3,)))

    acquired = replace(
        base,
        excluded_text_digests=inventory,
        provenance=replace(
            base.provenance,
            page_inventory_sha256=acquisition_module.inventory_fingerprint(
                inventory,
                base.native_warning_pages,
            ),
        ),
    )

    with pytest.raises(conversion.PDFChapterTextError, match=expected_message):
        conversion.convert_private_pdf(
            acquired,
            expected_acquisition_fingerprint=acquired.fingerprint,
        )


def test_duplicate_exclusions_with_matching_pin_reach_semantic_check() -> None:
    base = acquisition(chapter(excluded=(3,)))
    inventory = ((3, EXCLUDED_SHA), (3, EXCLUDED_SHA))

    acquired = replace(
        base,
        excluded_text_digests=inventory,
        provenance=replace(
            base.provenance,
            page_inventory_sha256=acquisition_module.inventory_fingerprint(
                inventory,
                base.native_warning_pages,
            ),
        ),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match="acquired excluded page evidence contains duplicate pages",
    ):
        conversion.convert_private_pdf(
            acquired,
            expected_acquisition_fingerprint=acquired.fingerprint,
        )
