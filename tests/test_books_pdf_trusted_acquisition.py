"""Verify private acquisition identity against an independent trusted pin."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from test_books_pdf_chapters import (
    page,
    text_block,
    text_line,
)
from test_books_pdf_complete_evidence import (
    RAW,
    SOURCE_SHA,
    acquire_with_warnings,
    evidence_document,
)

from clipper.books import pdf_acquisition, pdf_chapters
from clipper.books import pdf_chapter_text as conversion


def test_real_acquisition_pin_authorizes_clean_conversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_with_warnings(
        tmp_path,
        monkeypatch,
        (),
    )

    trusted_pin = acquired.fingerprint

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=trusted_pin,
    )

    assert len(book.sections) == 1
    assert book.source.authorization_status == "unverified"

    assert book.sections[0].chapter_id == "pdf-chapter-0001"


def _acquire_with_backmatter_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> pdf_acquisition.AcquiredPrivatePDF:
    """Acquire a document whose only warned page is out-of-scope backmatter."""
    pages, config = evidence_document()

    # Page 7 is the terminal boundary; page 8 is out-of-scope backmatter.
    pages.append(page(text_block(text_line("Synthetic backmatter marker"))))
    pages.append(page(text_block(text_line("Synthetic backmatter detail"))))

    candidate = pdf_acquisition.PrivatePDFCandidate(
        book_id="synthetic-evidence",
        title="Synthetic Book",
        author="Synthetic Author",
        edition_identity="synthetic-edition",
        expected_sha256=SOURCE_SHA,
        expected_bytes=len(RAW),
        expected_pages=len(pages),
    )

    source = tmp_path / "synthetic.pdf"
    source.write_bytes(RAW)

    def native_boundary(
        raw: bytes,
        *,
        expected_pages: int,
    ) -> tuple[
        tuple[pdf_chapters.PageDict, ...],
        tuple[int, ...],
    ]:
        assert raw == RAW
        assert expected_pages == len(pages)

        return tuple(pages), (8,)

    monkeypatch.setattr(
        pdf_acquisition,
        "_page_dictionaries_with_diagnostics",
        native_boundary,
    )

    return pdf_acquisition.acquire_private_pdf(
        source,
        candidate,
        config=config,
        chapter_numbers=(1,),
    )


def test_joint_warning_inventory_and_digest_substitution_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _acquire_with_backmatter_warning(
        tmp_path,
        monkeypatch,
    )

    trusted_pin = acquired.fingerprint

    # Remove the tolerated warning and recompute its internal binding.
    # The resulting object is internally consistent but not trusted.
    changed = replace(
        acquired,
        native_warning_pages=(),
        provenance=replace(
            acquired.provenance,
            page_inventory_sha256=(
                pdf_acquisition.inventory_fingerprint(
                    acquired.excluded_text_digests,
                    (),
                )
            ),
        ),
    )

    assert changed.fingerprint != trusted_pin

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=trusted_pin,
        )


def test_joint_exclusion_inventory_and_digest_substitution_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_books_pdf_complete_evidence import (
        RAW,
        SOURCE_SHA,
        evidence_document,
    )

    pages, config = evidence_document()

    candidate = pdf_acquisition.PrivatePDFCandidate(
        book_id="synthetic-evidence",
        title="Synthetic Book",
        author="Synthetic Author",
        edition_identity="synthetic-edition",
        expected_sha256=SOURCE_SHA,
        expected_bytes=len(RAW),
        expected_pages=len(pages),
    )

    source = tmp_path / "synthetic.pdf"
    source.write_bytes(RAW)

    def native_boundary(
        raw: bytes,
        *,
        expected_pages: int,
    ) -> tuple[
        tuple[pdf_acquisition.pdf_chapters.PageDict, ...],
        tuple[int, ...],
    ]:
        assert raw == RAW
        assert expected_pages == len(pages)

        return tuple(pages), ()

    monkeypatch.setattr(
        pdf_acquisition,
        "_page_dictionaries_with_diagnostics",
        native_boundary,
    )

    acquired = pdf_acquisition.acquire_private_pdf(
        source,
        candidate,
        config=config,
        chapter_numbers=(2,),
    )

    trusted_pin = acquired.fingerprint

    assert len(acquired.excluded_text_digests) == 1
    assert acquired.excluded_text_digests[0][0] == 5

    substituted = ((5, "f" * 64),)

    assert substituted != acquired.excluded_text_digests

    changed = replace(
        acquired,
        excluded_text_digests=substituted,
        provenance=replace(
            acquired.provenance,
            page_inventory_sha256=(
                pdf_acquisition.inventory_fingerprint(
                    substituted,
                    (),
                )
            ),
        ),
    )

    assert changed.fingerprint != trusted_pin

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=trusted_pin,
        )


def test_conversion_rechecks_warning_scope_for_unselected_chapters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_with_warnings(
        tmp_path,
        monkeypatch,
        (),
    )

    changed = replace(
        acquired,
        native_warning_pages=(4,),
        provenance=replace(
            acquired.provenance,
            page_inventory_sha256=(
                pdf_acquisition.inventory_fingerprint(
                    acquired.excluded_text_digests,
                    (4,),
                )
            ),
        ),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=changed.fingerprint,
        )


@pytest.mark.parametrize(
    "pin",
    [
        "",
        "invalid",
        "a" * 63,
        "A" * 64,
    ],
)
def test_invalid_trusted_fingerprint_is_rejected(
    pin: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_with_warnings(
        tmp_path,
        monkeypatch,
        (),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            acquired,
            expected_acquisition_fingerprint=pin,
        )


def test_wrong_well_formed_trusted_fingerprint_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_with_warnings(
        tmp_path,
        monkeypatch,
        (),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            acquired,
            expected_acquisition_fingerprint="f" * 64,
        )


def test_internal_inventory_mismatch_remains_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_with_warnings(
        tmp_path,
        monkeypatch,
        (),
    )

    trusted_pin = acquired.fingerprint

    changed = replace(
        acquired,
        native_warning_pages=(1,),
    )

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"private PDF page inventory fingerprint mismatch",
    ):
        _ = changed.fingerprint

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=trusted_pin,
        )


def test_trusted_conversion_is_deterministic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_with_warnings(
        tmp_path,
        monkeypatch,
        (),
    )

    pin = acquired.fingerprint

    first = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=pin,
    )

    second = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=pin,
    )

    assert first == second
    assert first.fingerprint == second.fingerprint
