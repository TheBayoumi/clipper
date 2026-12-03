"""Regression tests for complete-map warned-page verification scope."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest
from test_books_pdf_warning_verification_wave_d import (
    CONFIG,
    RAW,
    SOURCE_SHA,
    _body_line,
    _install_primary,
    _page,
)

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapters as pdf
from clipper.books import pdf_page_verification as verification


def _fixture() -> tuple[
    tuple[pdf.PageDict, ...],
    pdf.ExtractionEvidence,
]:
    texts = (
        "Synthetic contents.",
        "Synthetic introduction.",
        "First chapter material.",
        "Synthetic excluded divider.",
        "Second chapter material.",
        "Synthetic terminal boundary.",
    )

    pages = tuple(
        _page(
            [
                _body_line(
                    text,
                    y=70.0,
                )
            ]
        )
        for text in texts
    )

    evidence = pdf.ExtractionEvidence(
        contents_entry_pages=(1,),
        contents_range_pages=(1,),
        chapter_ranges=(
            pdf.ChapterMapEvidence(
                chapter_number=1,
                first_page=3,
                last_page=3,
                excluded_pages=(4,),
            ),
            pdf.ChapterMapEvidence(
                chapter_number=2,
                first_page=5,
                last_page=5,
                excluded_pages=(),
            ),
        ),
        terminal_boundary_page=6,
        expected_chapter_count=2,
    )

    return pages, evidence


def _verified_evidence(
    warned_pages: tuple[int, ...],
    *,
    calls: list[int],
) -> pdf.ExtractionEvidence:
    pages, evidence = _fixture()
    normalized = pdf.normalize_pages(pages)

    def independent(
        raw: bytes,
        *,
        page: int,
        expected_pages: int,
    ) -> verification.SecondaryWords:
        assert raw == RAW
        assert expected_pages == len(pages)

        calls.append(page)

        return verification.SecondaryWords(
            version="6.1.3",
            words=verification.word_sequence(verification.raw_page_text(pages[page - 1])),
        )

    provider = pdf.PageVerificationProvider(
        raw=RAW,
        expected_pages=len(pages),
        source_sha256=SOURCE_SHA,
        initial_warnings=warned_pages,
    )

    with pytest.MonkeyPatch.context() as patch:
        primary_calls = _install_primary(
            patch,
            pages,
            warned_pages=warned_pages,
        )

        patch.setattr(
            verification,
            "read_secondary_words",
            independent,
        )

        result = pdf._verify_structural_pages(
            evidence,
            page_dicts=pages,
            pages=normalized,
            source_sha256=SOURCE_SHA,
            warned_pages=warned_pages,
            provider=provider,
        )

        assert primary_calls == [1, 2]

    return result


def test_complete_scope_requires_every_noncontents_structural_warning() -> None:
    calls: list[int] = []

    evidence = _verified_evidence(
        (1, 2, 3, 4, 5, 6),
        calls=calls,
    )

    assert calls == [2, 3, 4, 5, 6]

    assert evidence.used_pages == frozenset({1, 2, 3, 4, 5, 6})

    assert tuple(record.page for record in evidence.warned_page_verifications) == (2, 3, 4, 5, 6)

    pdf.validate_structural_warnings(
        evidence,
        warned_pages=(1, 2, 3, 4, 5, 6),
        page_count=6,
        source_sha256=SOURCE_SHA,
    )


@pytest.mark.parametrize(
    "warned_page",
    [
        2,  # Searched pre-opening interval.
        3,  # First chapter.
        4,  # Excluded divider.
        5,  # Second chapter.
        6,  # Inferred terminal boundary.
    ],
)
def test_no_structural_zone_is_exempted_from_verification(
    warned_page: int,
) -> None:
    _, evidence = _fixture()

    with pytest.raises(pdf.WarnedStructuralPageError):
        pdf.validate_structural_warnings(
            evidence,
            warned_pages=(warned_page,),
            page_count=6,
            source_sha256=SOURCE_SHA,
        )


def test_verified_terminal_boundary_is_accepted() -> None:
    calls: list[int] = []

    evidence = _verified_evidence(
        (6,),
        calls=calls,
    )

    assert calls == [6]

    assert evidence.terminal_boundary_page == 6

    pdf.validate_structural_warnings(
        evidence,
        warned_pages=(6,),
        page_count=6,
        source_sha256=SOURCE_SHA,
    )


def test_verified_excluded_divider_can_be_hashed() -> None:
    pages, _ = _fixture()

    evidence = _verified_evidence(
        (4,),
        calls=[],
    )

    pdf.validate_structural_warnings(
        evidence,
        warned_pages=(4,),
        page_count=6,
        source_sha256=SOURCE_SHA,
    )

    verified_pages = frozenset(record.page for record in evidence.warned_page_verifications)

    config = replace(
        CONFIG,
        body_end_page_exclusive=7,
    )

    digests = pdf_acquisition._excluded_text_digests(
        pages,
        (4,),
        config=config,
        warned_pages=(4,),
        verified_pages=verified_pages,
    )

    expected = hashlib.sha256(b"Synthetic excluded divider.").hexdigest()

    assert digests == ((4, expected),)


def test_unverified_excluded_divider_still_rejects_hashing() -> None:
    pages, _ = _fixture()

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=verification.ERROR,
    ):
        pdf_acquisition._excluded_text_digests(
            pages,
            (4,),
            config=replace(
                CONFIG,
                body_end_page_exclusive=7,
            ),
            warned_pages=(4,),
        )


def test_duplicate_verification_receipts_are_rejected() -> None:
    evidence = _verified_evidence(
        (3,),
        calls=[],
    )

    receipt = evidence.warned_page_verifications[0]

    malformed = replace(
        evidence,
        warned_page_verifications=(receipt, receipt),
    )

    with pytest.raises(pdf.WarnedStructuralPageError):
        pdf.validate_structural_warnings(
            malformed,
            warned_pages=(3,),
            page_count=6,
            source_sha256=SOURCE_SHA,
        )


def test_unordered_verification_receipts_are_rejected() -> None:
    evidence = _verified_evidence(
        (3, 5),
        calls=[],
    )

    malformed = replace(
        evidence,
        warned_page_verifications=tuple(reversed(evidence.warned_page_verifications)),
    )

    with pytest.raises(pdf.WarnedStructuralPageError):
        pdf.validate_structural_warnings(
            malformed,
            warned_pages=(3, 5),
            page_count=6,
            source_sha256=SOURCE_SHA,
        )


def test_receipt_source_binding_is_required_at_validation() -> None:
    evidence = _verified_evidence(
        (3,),
        calls=[],
    )

    with pytest.raises(pdf.WarnedStructuralPageError):
        pdf.validate_structural_warnings(
            evidence,
            warned_pages=(3,),
            page_count=6,
        )


def test_invalid_engine_identity_cannot_enter_serialized_evidence() -> None:
    evidence = _verified_evidence(
        (3,),
        calls=[],
    )

    malformed = replace(
        evidence,
        warned_page_verifications=(
            replace(
                evidence.warned_page_verifications[0],
                secondary_version="synthetic-private-path",
            ),
        ),
    )

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        malformed.to_dict()

    assert str(excinfo.value) == verification.ERROR
    assert "synthetic-private-path" not in str(excinfo.value)


def test_partial_success_does_not_authorize_failed_remaining_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, evidence = _fixture()
    normalized = pdf.normalize_pages(pages)

    warned_pages = (3, 5)
    calls: list[int] = []

    primary_calls = _install_primary(
        monkeypatch,
        pages,
        warned_pages=warned_pages,
    )

    def independent(
        raw: bytes,
        *,
        page: int,
        expected_pages: int,
    ) -> verification.SecondaryWords:
        assert raw == RAW
        assert expected_pages == len(pages)

        calls.append(page)

        if page == 5:
            raise verification.VerificationFailure(verification.ERROR)

        return verification.SecondaryWords(
            version="6.1.3",
            words=verification.word_sequence(verification.raw_page_text(pages[page - 1])),
        )

    monkeypatch.setattr(
        verification,
        "read_secondary_words",
        independent,
    )

    provider = pdf.PageVerificationProvider(
        raw=RAW,
        expected_pages=len(pages),
        source_sha256=SOURCE_SHA,
        initial_warnings=warned_pages,
    )

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf._verify_structural_pages(
            evidence,
            page_dicts=pages,
            pages=normalized,
            source_sha256=SOURCE_SHA,
            warned_pages=warned_pages,
            provider=provider,
        )

    assert primary_calls == [1, 2]
    assert calls == [3, 5]

    assert evidence.warned_page_verifications == ()

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None
