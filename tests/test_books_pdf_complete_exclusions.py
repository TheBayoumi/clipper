"""Synthetic tests for complete acquisition exclusion inventories."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
from test_books_pdf_complete_evidence import (
    RAW,
    SOURCE_SHA,
    evidence_document,
)
from test_books_pdf_scope_review5 import unknown_glyph_page

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapter_text as conversion
from clipper.books import pdf_chapters as pdf


def acquire_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    selected: tuple[int, ...],
    warned: tuple[int, ...] = (),
    append_unknown: bool = False,
) -> pdf_acquisition.AcquiredPrivatePDF:
    pages, config = evidence_document()

    if append_unknown:
        pages.append(unknown_glyph_page())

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
        tuple[pdf.PageDict, ...],
        tuple[int, ...],
    ]:
        assert raw == RAW
        assert expected_pages == len(pages)

        return tuple(pages), warned

    monkeypatch.setattr(
        pdf_acquisition,
        "_page_dictionaries_with_diagnostics",
        native_boundary,
    )

    return pdf_acquisition.acquire_private_pdf(
        source,
        candidate,
        config=config,
        chapter_numbers=selected,
    )


def test_unselected_chapter_exclusion_is_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        selected=(1,),
    )

    assert pdf.mapped_excluded_pages(acquired.extraction.evidence) == (5,)

    assert tuple(number for number, _digest in acquired.excluded_text_digests) == (5,)

    pages, _config = evidence_document()
    observed = pdf.normalize_pages(pages)[4]

    expected_digest = hashlib.sha256(
        "\n".join(line.text for line in observed.lines).encode("utf-8")
    ).hexdigest()

    assert acquired.excluded_text_digests == ((5, expected_digest),)

    assert acquired.provenance.page_inventory_sha256 == pdf_acquisition.inventory_fingerprint(
        acquired.excluded_text_digests,
        acquired.native_warning_pages,
    )


@pytest.mark.parametrize(
    ("selected", "projected"),
    [
        ((1,), ()),
        ((2,), (5,)),
        ((3,), ()),
        ((1, 2), (5,)),
        ((1, 3), ()),
        ((1, 2, 3), (5,)),
    ],
)
def test_booktext_projects_only_selected_exclusions(
    selected: tuple[int, ...],
    projected: tuple[int, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        selected=selected,
    )

    pin = acquired.fingerprint

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=pin,
    )

    assert tuple(page.page_number for page in book.excluded_pages) == projected

    assert tuple(number for number, _digest in acquired.excluded_text_digests) == (5,)

    assert len(book.sections) == len(selected)


def test_complete_inventory_is_independent_of_chapter_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = acquire_document(
        tmp_path,
        monkeypatch,
        selected=(1,),
    )

    second = acquire_document(
        tmp_path,
        monkeypatch,
        selected=(2,),
    )

    assert first.excluded_text_digests == second.excluded_text_digests

    assert first.provenance.page_inventory_sha256 == second.provenance.page_inventory_sha256


def test_unselected_exclusion_cannot_be_removed_and_rehashed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        selected=(1,),
    )

    pin = acquired.fingerprint

    changed = replace(
        acquired,
        excluded_text_digests=(),
        provenance=replace(
            acquired.provenance,
            page_inventory_sha256=(pdf_acquisition.inventory_fingerprint((), ())),
        ),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=pin,
        )


def test_unselected_exclusion_digest_cannot_be_replaced_and_rehashed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        selected=(1,),
    )

    pin = acquired.fingerprint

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

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=pin,
        )


def test_caller_supplied_inventory_must_cover_complete_map(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        selected=(1,),
    )

    pin = acquired.fingerprint

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"differs from acquisition",
    ):
        conversion.convert_private_pdf(
            acquired,
            expected_acquisition_fingerprint=pin,
            excluded_text_digests={},
        )

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=pin,
        excluded_text_digests=dict(acquired.excluded_text_digests),
    )

    assert book.excluded_pages == ()


def test_exclusion_hashing_does_not_renormalize_invalid_warned_backmatter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = acquire_document(
        tmp_path,
        monkeypatch,
        selected=(2,),
    )

    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        selected=(2,),
        warned=(7,),
        append_unknown=True,
    )

    assert acquired.native_warning_pages == (7,)
    assert acquired.excluded_text_digests == (baseline.excluded_text_digests)
    assert acquired.extraction.chapters == (baseline.extraction.chapters)


def test_warned_unselected_divider_remains_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"native diagnostics",
    ):
        acquire_document(
            tmp_path,
            monkeypatch,
            selected=(1,),
            warned=(5,),
        )


def test_empty_exclusion_inventory_requires_no_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = evidence_document()

    def forbidden(
        inputs: object,
        **kwargs: object,
    ) -> tuple[pdf.Page, ...]:
        pytest.fail("empty exclusions require no text hashing")

    monkeypatch.setattr(
        pdf,
        "normalize_scoped_pages",
        forbidden,
    )

    assert (
        pdf_acquisition._excluded_text_digests(
            pages,
            (),
            config=config,
            warned_pages=(),
        )
        == ()
    )


@pytest.mark.parametrize(
    "numbers",
    [
        (0,),
        (7,),
        (True,),
        (5, 5),
        (5, 4),
    ],
)
def test_malformed_exclusion_hashing_inventory_is_rejected(
    numbers: tuple[int, ...],
) -> None:
    pages, config = evidence_document()

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
    ):
        pdf_acquisition._excluded_text_digests(
            pages,
            numbers,
            config=config,
            warned_pages=(),
        )


def test_exclusion_hashing_rejects_warned_target() -> None:
    pages, config = evidence_document()

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"native diagnostics",
    ):
        pdf_acquisition._excluded_text_digests(
            pages,
            (5,),
            config=config,
            warned_pages=(5,),
        )
