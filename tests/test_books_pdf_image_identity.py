"""Regression tests for acquisition-bound image media identity."""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_books_pdf_chapter_text import (
    acquisition,
    chapter,
    image_block,
    text_block,
)

from clipper.books import pdf_chapter_text as conversion
from clipper.books import pdf_chapters as pdf


def test_image_extension_participates_in_content_identity() -> None:
    original = image_block(2)
    changed = replace(original, image_extension="jpeg")

    assert original.image_sha256 == changed.image_sha256
    assert original.image_data == changed.image_data

    assert pdf.chapter_content_sha256((original,)) != pdf.chapter_content_sha256((changed,))


def test_extension_case_normalization_is_deterministic() -> None:
    original = image_block(2)
    changed = replace(original, image_extension="PNG")

    assert pdf.chapter_content_sha256((original,)) == pdf.chapter_content_sha256((changed,))


def test_missing_image_extension_changes_content_identity() -> None:
    original = image_block(2)
    changed = replace(original, image_extension=None)

    assert pdf.chapter_content_sha256((original,)) != pdf.chapter_content_sha256((changed,))


def test_text_block_has_stable_content_identity() -> None:
    block = text_block(1, "p", "Synthetic paragraph.")

    assert pdf.chapter_content_sha256((block,)) == (pdf.chapter_content_sha256((block,)))


def test_ordered_block_identity_remains_order_sensitive() -> None:
    first = text_block(1, "p", "Synthetic paragraph.")
    second = image_block(2)

    assert pdf.chapter_content_sha256((first, second)) != pdf.chapter_content_sha256(
        (second, first)
    )


def test_clean_image_conversion_preserves_media_type() -> None:
    original = chapter(
        blocks=(
            text_block(1, "p", "Synthetic paragraph."),
            image_block(2),
        )
    )
    acquired = acquisition(original)
    pin = acquired.fingerprint

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=pin,
    )

    assert len(book.images) == 1
    assert book.images[0].media_type == "image/png"


def test_extension_substitution_with_original_pin_is_rejected() -> None:
    original = chapter(
        blocks=(
            text_block(1, "p", "Synthetic paragraph."),
            image_block(2),
        )
    )

    acquired = acquisition(original)
    pin = acquired.fingerprint

    changed_chapter = replace(
        original,
        blocks=(
            original.blocks[0],
            replace(
                original.blocks[1],
                image_extension="jpeg",
            ),
        ),
    )

    changed = replace(
        acquired,
        extraction=replace(
            acquired.extraction,
            chapters=(changed_chapter,),
        ),
    )

    # The unchanged diagnostics still expose the original identity.
    # Conversion must recompute the actual ordered block identity.
    assert changed.fingerprint == pin

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"chapter content fingerprint mismatch",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=pin,
        )


def test_extension_substitution_and_rehashed_diagnostics_are_rejected() -> None:
    original = chapter(
        blocks=(
            text_block(1, "p", "Synthetic paragraph."),
            image_block(2),
        )
    )
    acquired = acquisition(original)
    pin = acquired.fingerprint

    blocks = (
        original.blocks[0],
        replace(original.blocks[1], image_extension="jpeg"),
    )

    changed_chapter = replace(
        original,
        blocks=blocks,
        diagnostics=replace(
            original.diagnostics,
            content_sha256=pdf.chapter_content_sha256(blocks),
        ),
    )

    extraction = replace(
        acquired.extraction,
        chapters=(changed_chapter,),
    )

    changed = replace(
        acquired,
        extraction=extraction,
        provenance=replace(
            acquired.provenance,
            extraction_sha256=extraction.fingerprint,
        ),
    )

    assert changed.fingerprint != pin

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=pin,
        )
