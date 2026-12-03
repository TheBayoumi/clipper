"""Regression tests for conversion expansion budgets and pre-authentication errors."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from test_books_pdf_warning_verification_wave_d import _verified_acquisition

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapter_text as conversion
from clipper.books import pdf_chapters as pdf
from clipper.books import pdf_page_verification as verification


def _assert_fixed_error(error: BaseException) -> None:
    assert type(error) is conversion.PDFChapterTextError
    assert str(error) == verification.ERROR
    assert error.__cause__ is None
    assert error.__context__ is None


def _with_warnings(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
    warnings: tuple[str, ...],
) -> pdf_acquisition.AcquiredPrivatePDF:
    chapter = acquired.extraction.chapters[0]

    changed = replace(
        chapter,
        diagnostics=replace(
            chapter.diagnostics,
            warnings=warnings,
        ),
    )

    return replace(
        acquired,
        extraction=replace(
            acquired.extraction,
            chapters=(changed,),
        ),
    )


def test_reused_megabyte_scalar_is_charged_per_occurrence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(tmp_path, monkeypatch)
    trusted_pin = acquired.fingerprint

    text = "x" * (1024 * 1024)

    malformed = _with_warnings(
        acquired,
        (text,) * 10_000,
    )

    fingerprint_calls: list[bool] = []

    def unexpected_fingerprint(self: pdf.ExtractionResult) -> str:
        fingerprint_calls.append(True)

        raise AssertionError("oversized serialized evidence reached fingerprinting")

    # This instrumentation is deliberately after constructing the
    # genuine pin. It does not replace the size-budget protection.
    # It prevents allocating gigabytes if that protection is removed.
    monkeypatch.setattr(
        pdf.ExtractionResult,
        "fingerprint",
        property(unexpected_fingerprint),
    )

    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion.convert_private_pdf(
            malformed,
            expected_acquisition_fingerprint=trusted_pin,
        )

    _assert_fixed_error(excinfo.value)

    assert fingerprint_calls == []


def test_single_scalar_size_limit_is_enforced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(tmp_path, monkeypatch)
    trusted_pin = acquired.fingerprint

    monkeypatch.setattr(
        conversion,
        "_MAX_CONVERSION_STRING_CHARS",
        4096,
    )

    malformed = _with_warnings(
        acquired,
        ("x" * 4097,),
    )

    fingerprint_calls: list[bool] = []

    def unexpected_fingerprint(self: pdf.ExtractionResult) -> str:
        fingerprint_calls.append(True)
        raise AssertionError("oversized scalar reached fingerprinting")

    monkeypatch.setattr(
        pdf.ExtractionResult,
        "fingerprint",
        property(unexpected_fingerprint),
    )

    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion.convert_private_pdf(
            malformed,
            expected_acquisition_fingerprint=trusted_pin,
        )

    _assert_fixed_error(excinfo.value)

    assert fingerprint_calls == []


def test_cumulative_budget_counts_repeated_unicode_expansion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(tmp_path, monkeypatch)

    monkeypatch.setattr(
        conversion,
        "_MAX_CONVERSION_ENCODED_BYTES",
        2 * 1024 * 1024,
    )

    text = "\U0001f600" * 20_000

    # The individual scalar is within its limit.
    assert len(text) < conversion._MAX_CONVERSION_STRING_CHARS

    malformed = _with_warnings(
        acquired,
        (text,) * 20,
    )

    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion._own_concrete_acquisition(malformed)

    _assert_fixed_error(excinfo.value)


def test_small_repeated_strings_remain_supported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(tmp_path, monkeypatch)

    changed = _with_warnings(
        acquired,
        ("synthetic-warning",) * 4,
    )

    owned = conversion._own_concrete_acquisition(changed)

    assert owned == changed

    assert owned.extraction.chapters[0].diagnostics.warnings == ("synthetic-warning",) * 4


@pytest.mark.parametrize("matching_guess", [False, True])
def test_wrong_pin_cannot_expose_receipt_word_equality(
    matching_guess: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(tmp_path, monkeypatch)

    receipt = acquired.extraction.evidence.warned_page_verifications[0]

    guessed_words = (
        receipt.primary_words
        if matching_guess
        else replace(
            receipt.primary_words,
            sha256="f" * 64,
        )
    )

    changed_receipt = replace(
        receipt,
        secondary_words=guessed_words,
    )

    changed = replace(
        acquired,
        extraction=replace(
            acquired.extraction,
            evidence=replace(
                acquired.extraction.evidence,
                warned_page_verifications=(changed_receipt,),
            ),
        ),
    )

    wrong_pin = "0" * 64

    assert acquired.fingerprint != wrong_pin

    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=wrong_pin,
        )

    _assert_fixed_error(excinfo.value)


def test_malformed_pin_and_wrong_pin_have_same_public_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(tmp_path, monkeypatch)

    for pin in (
        "synthetic-private-invalid-pin",
        "0" * 64,
    ):
        with pytest.raises(conversion.PDFChapterTextError) as excinfo:
            conversion.convert_private_pdf(
                acquired,
                expected_acquisition_fingerprint=pin,
            )

        _assert_fixed_error(excinfo.value)


def test_authentic_pin_still_authorizes_valid_conversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(tmp_path, monkeypatch)

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=acquired.fingerprint,
    )

    assert book.sections
