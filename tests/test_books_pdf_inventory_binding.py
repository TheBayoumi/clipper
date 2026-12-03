"""Synthetic tests for immutable private PDF page-inventory binding."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from test_books_pdf_acquisition import (
    CANDIDATE,
    CONFIG,
    RAW,
    synthetic_result,
)
from test_books_pdf_chapter_text import (
    EXCLUDED_SHA,
    acquisition,
    chapter,
)

from clipper.books import pdf_acquisition, pdf_chapters
from clipper.books import pdf_chapter_text as conversion


def bound_acquisition(
    *,
    excluded: tuple[tuple[int, str], ...] = (),
    warned: tuple[int, ...] = (),
) -> pdf_acquisition.AcquiredPrivatePDF:
    acquired = acquisition(chapter(excluded=tuple(number for number, _ in excluded)))

    provenance = replace(
        acquired.provenance,
        page_inventory_sha256=pdf_acquisition.inventory_fingerprint(
            excluded,
            warned,
        ),
    )

    return replace(
        acquired,
        provenance=provenance,
        excluded_text_digests=excluded,
        native_warning_pages=warned,
    )


def test_empty_inventory_is_bound_by_default() -> None:
    acquired = acquisition(chapter())

    assert acquired.provenance.page_inventory_sha256 == pdf_acquisition.inventory_fingerprint(
        (), ()
    )

    assert acquired.fingerprint == acquired.provenance.fingerprint

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=acquired.fingerprint,
    )

    assert book.excluded_pages == ()


def test_valid_exclusion_inventory_converts() -> None:
    acquired = bound_acquisition(
        excluded=((3, EXCLUDED_SHA),),
    )

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=acquired.fingerprint,
    )

    assert len(book.excluded_pages) == 1

    assert book.excluded_pages[0].page_number == 3
    assert book.excluded_pages[0].observed_text_sha256 == EXCLUDED_SHA


def test_valid_unused_warning_page_is_retained() -> None:
    acquired = bound_acquisition(
        warned=(8,),
    )

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=acquired.fingerprint,
    )

    assert acquired.native_warning_pages == (8,)
    assert book.source.authorization_status == "unverified"


def test_exclusion_digest_substitution_invalidates_acquisition() -> None:
    acquired = bound_acquisition(
        excluded=((3, EXCLUDED_SHA),),
    )

    tampered = replace(
        acquired,
        excluded_text_digests=((3, "c" * 64),),
    )

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"private PDF page inventory fingerprint mismatch",
    ):
        _ = tampered.fingerprint

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            tampered,
            expected_acquisition_fingerprint=acquired.fingerprint,
        )


@pytest.mark.parametrize(
    "warned",
    [
        (),
        (9,),
        (8, 9),
    ],
)
def test_warning_inventory_cannot_be_changed_after_acquisition(
    warned: tuple[int, ...],
) -> None:
    acquired = bound_acquisition(
        warned=(8,),
    )

    tampered = replace(
        acquired,
        native_warning_pages=warned,
    )

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"private PDF page inventory fingerprint mismatch",
    ):
        _ = tampered.fingerprint

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            tampered,
            expected_acquisition_fingerprint=acquired.fingerprint,
        )


def test_provenance_binds_exclusion_inventory_order() -> None:
    first = (
        (3, "a" * 64),
        (4, "b" * 64),
    )

    second = tuple(reversed(first))

    assert pdf_acquisition.inventory_fingerprint(
        first, ()
    ) != pdf_acquisition.inventory_fingerprint(second, ())


def test_provenance_binds_warning_inventory_order() -> None:
    assert pdf_acquisition.inventory_fingerprint(
        (), (8, 9)
    ) != pdf_acquisition.inventory_fingerprint((), (9, 8))


def test_valid_but_different_inventory_changes_provenance() -> None:
    first = bound_acquisition(
        warned=(8,),
    )

    second = bound_acquisition(
        warned=(9,),
    )

    assert first.extraction == second.extraction
    assert first.fingerprint != second.fingerprint

    first_book = conversion.convert_private_pdf(
        first,
        expected_acquisition_fingerprint=first.fingerprint,
    )
    second_book = conversion.convert_private_pdf(
        second,
        expected_acquisition_fingerprint=second.fingerprint,
    )

    assert first_book.blocks == second_book.blocks
    assert first_book.sections == second_book.sections

    assert first_book.parser_config_sha256 != second_book.parser_config_sha256


def test_even_bound_warning_inventory_cannot_include_body_page() -> None:
    acquired = bound_acquisition(
        warned=(2,),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            acquired,
            expected_acquisition_fingerprint=acquired.fingerprint,
        )


@pytest.mark.parametrize(
    ("warned", "expected_message"),
    [
        ((0,), "warning page inventory is malformed"),
        ((11,), "warning page inventory is malformed"),
        ((True,), "private PDF parser emitted native diagnostics"),
    ],
)
def test_bound_warning_inventory_requires_valid_physical_pages(
    warned: tuple[int, ...],
    expected_message: str,
) -> None:
    acquired = bound_acquisition(warned=warned)

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=expected_message,
    ):
        conversion.convert_private_pdf(
            acquired,
            expected_acquisition_fingerprint=acquired.fingerprint,
        )


@pytest.mark.parametrize(
    "warned",
    [
        (8, 8),
        (9, 8),
    ],
)
def test_bound_warning_inventory_must_be_unique_and_sorted(
    warned: tuple[int, ...],
) -> None:
    acquired = bound_acquisition(warned=warned)

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"duplicated or unordered",
    ):
        conversion.convert_private_pdf(
            acquired,
            expected_acquisition_fingerprint=acquired.fingerprint,
        )


def test_duplicate_exclusion_inventory_is_rejected() -> None:
    acquired = bound_acquisition(
        excluded=((3, EXCLUDED_SHA),),
    )

    duplicates = (
        (3, EXCLUDED_SHA),
        (3, EXCLUDED_SHA),
    )

    invalid = replace(
        acquired,
        excluded_text_digests=duplicates,
        provenance=replace(
            acquired.provenance,
            page_inventory_sha256=pdf_acquisition.inventory_fingerprint(
                duplicates,
                (),
            ),
        ),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"duplicate pages",
    ):
        conversion.convert_private_pdf(
            invalid,
            expected_acquisition_fingerprint=invalid.fingerprint,
        )


def test_unordered_exclusion_inventory_is_rejected() -> None:
    acquired = bound_acquisition(
        excluded=((3, EXCLUDED_SHA),),
    )

    unordered = (
        (4, "a" * 64),
        (3, EXCLUDED_SHA),
    )

    invalid = replace(
        acquired,
        excluded_text_digests=unordered,
        provenance=replace(
            acquired.provenance,
            page_inventory_sha256=pdf_acquisition.inventory_fingerprint(
                unordered,
                (),
            ),
        ),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"evidence is unordered",
    ):
        conversion.convert_private_pdf(
            invalid,
            expected_acquisition_fingerprint=invalid.fingerprint,
        )


def test_caller_cannot_override_bound_exclusion_inventory() -> None:
    acquired = bound_acquisition(
        excluded=((3, EXCLUDED_SHA),),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"differs from acquisition",
    ):
        conversion.convert_private_pdf(
            acquired,
            excluded_text_digests={3: "c" * 64},
            expected_acquisition_fingerprint=acquired.fingerprint,
        )


def test_inventory_fingerprint_is_deterministic() -> None:
    first = bound_acquisition(
        excluded=((3, EXCLUDED_SHA),),
        warned=(8, 9),
    )

    second = bound_acquisition(
        excluded=((3, EXCLUDED_SHA),),
        warned=(8, 9),
    )

    assert first == second
    assert first.fingerprint == second.fingerprint
    assert first.provenance.to_dict() == second.provenance.to_dict()


def test_acquisition_binds_native_warning_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "synthetic.pdf"
    source_path.write_bytes(RAW)

    def page_dicts(
        raw: bytes,
        *,
        expected_pages: int,
    ) -> tuple[
        tuple[pdf_chapters.PageDict, ...],
        tuple[int, ...],
    ]:
        assert raw == RAW
        assert expected_pages == 3

        return ({}, {}, {}), (3,)

    monkeypatch.setattr(
        pdf_acquisition,
        "_page_dictionaries_with_diagnostics",
        page_dicts,
    )

    def extract_chapters(
        pages: object,
        *,
        source_sha256: str,
        config: pdf_chapters.LayoutConfig,
        resolutions: pdf_chapters.HyphenResolutions,
        chapter_numbers: object,
        warned_pages: tuple[int, ...] = (),
        verification_provider: pdf_chapters.PageVerificationProvider | None = None,
    ) -> pdf_chapters.ExtractionResult:
        assert config == CONFIG
        assert chapter_numbers is None

        return synthetic_result(
            source_sha256=source_sha256,
            resolution_sha256=resolutions.fingerprint,
        )

    monkeypatch.setattr(
        pdf_chapters,
        "extract_chapters",
        extract_chapters,
    )

    acquired = pdf_acquisition.acquire_private_pdf(
        source_path,
        replace(CANDIDATE, expected_pages=3),
        config=CONFIG,
    )

    assert acquired.native_warning_pages == (3,)
    assert acquired.excluded_text_digests == ()

    assert acquired.provenance.page_inventory_sha256 == pdf_acquisition.inventory_fingerprint(
        (), (3,)
    )

    assert acquired.fingerprint == acquired.provenance.fingerprint
