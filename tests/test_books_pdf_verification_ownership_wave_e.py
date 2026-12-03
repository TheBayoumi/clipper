"""Regression tests for internally controlled verification issuance."""

from __future__ import annotations

import hashlib
from typing import cast

import pytest
from test_books_pdf_warning_verification_wave_d import (
    RAW,
    SOURCE_SHA,
    _document,
    _install_primary,
    _install_secondary,
)

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapters as pdf
from clipper.books import pdf_page_verification as verification


def _request(
    *,
    raw: bytes = RAW,
    source_sha256: str = SOURCE_SHA,
    warned_pages: tuple[int, ...] = (3,),
    expected_pages: int = 3,
) -> pdf.PageVerificationProvider:
    return pdf.PageVerificationProvider(
        raw=raw,
        expected_pages=expected_pages,
        source_sha256=source_sha256,
        initial_warnings=warned_pages,
    )


def _assert_fixed_error(error: BaseException) -> None:
    assert str(error) == verification.ERROR
    assert error.__cause__ is None
    assert error.__context__ is None


def test_matching_fabricated_receipt_cannot_authorize_extraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    primary = pages[2]

    normalized = pdf.normalize_pages(pages)

    normalized_text = "\n".join(line.text for line in normalized[2].lines)

    words = verification.word_sequence(verification.raw_page_text(primary))

    fabricated = verification.PageVerification(
        page=3,
        source_sha256=SOURCE_SHA,
        snapshot_sha256=hashlib.sha256(verification.snapshot_bytes(primary)).hexdigest(),
        primary_engine="pymupdf",
        primary_version="1.26.7",
        secondary_engine="pypdf",
        secondary_version="6.1.3",
        primary_words=words,
        secondary_words=words,
    )

    # Establish that the fabricated receipt would have passed the
    # previous Wave D page-binding validation.
    assert (
        verification.validate_page_binding(
            fabricated,
            page=3,
            source_sha256=SOURCE_SHA,
            primary=primary,
            normalized_text=normalized_text,
        )
        == fabricated
    )

    calls: list[int] = []

    def forge(
        number: int,
        snapshot: pdf.PageDict,
        text: str,
    ) -> verification.PageVerification:
        calls.append(number)
        return fabricated

    def forbidden(*args: object, **kwargs: object) -> object:
        pytest.fail("invalid receipt issuer must reject before engine execution")

    monkeypatch.setattr(
        pdf_acquisition,
        "_page_dictionaries_with_diagnostics",
        forbidden,
    )

    monkeypatch.setattr(
        verification,
        "read_secondary_words",
        forbidden,
    )

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
            warned_pages=(3,),
            verification_provider=cast(
                pdf.PageVerificationProvider,
                forge,
            ),
        )

    _assert_fixed_error(excinfo.value)

    assert calls == []


def test_raw_backed_request_executes_two_real_engine_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    primary_calls = _install_primary(
        monkeypatch,
        pages,
        warned_pages=(3,),
    )

    secondary_calls = _install_secondary(monkeypatch)

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        warned_pages=(3,),
        verification_provider=_request(),
    )

    # Direct extraction has two internally executed primary reads.
    assert primary_calls == [1, 2]
    assert secondary_calls == [3]

    assert tuple(receipt.page for receipt in result.evidence.warned_page_verifications) == (3,)

    assert result.evidence.warned_page_verifications[0].checks == (verification.CHECKS)


def test_matching_raw_digest_does_not_authorize_invalid_pdf() -> None:
    pages, config = _document()

    invalid_raw = b"synthetic-not-a-pdf"
    source = hashlib.sha256(invalid_raw).hexdigest()

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf.extract_chapters(
            pages,
            source_sha256=source,
            config=config,
            warned_pages=(3,),
            verification_provider=_request(
                raw=invalid_raw,
                source_sha256=source,
            ),
        )

    _assert_fixed_error(excinfo.value)


@pytest.mark.parametrize(
    "provider_request",
    [
        _request(raw=b"synthetic-altered-bytes"),
        _request(source_sha256="f" * 64),
        _request(warned_pages=(2,)),
        _request(expected_pages=4),
    ],
)
def test_inconsistent_raw_verification_request_rejects_before_engines(
    provider_request: pdf.PageVerificationProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    def forbidden(*args: object, **kwargs: object) -> object:
        pytest.fail("invalid source binding must precede native extraction")

    monkeypatch.setattr(
        pdf_acquisition,
        "_page_dictionaries_with_diagnostics",
        forbidden,
    )

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
            warned_pages=(3,),
            verification_provider=provider_request,
        )

    _assert_fixed_error(excinfo.value)


def test_caller_page_dictionary_must_match_actual_raw_source_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    changed = (
        pages[0],
        pages[1],
        {
            **pages[2],
            "width": 601.0,
        },
    )

    primary_calls = _install_primary(
        monkeypatch,
        pages,
        warned_pages=(3,),
    )

    secondary_calls = _install_secondary(monkeypatch)

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf.extract_chapters(
            changed,
            source_sha256=SOURCE_SHA,
            config=config,
            warned_pages=(3,),
            verification_provider=_request(),
        )

    _assert_fixed_error(excinfo.value)

    assert primary_calls == [1, 2]
    assert secondary_calls == [3]
