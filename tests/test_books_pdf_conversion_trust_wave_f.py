"""Regression tests for concrete conversion identity and error boundaries."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from test_books_pdf_warning_verification_wave_d import (
    _acquire,
    _document,
    _install_primary,
    _verified_acquisition,
)

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapter_text as conversion
from clipper.books import pdf_page_verification as verification


def _assert_verification_error(error: BaseException) -> None:
    assert type(error) is conversion.PDFChapterTextError
    assert str(error) == verification.ERROR
    assert error.__cause__ is None
    assert error.__context__ is None


def test_forged_acquisition_subclass_cannot_override_trusted_pin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    trusted_pin = acquired.fingerprint
    receipt = acquired.extraction.evidence.warned_page_verifications[0]

    modified_receipt = replace(
        receipt,
        snapshot_sha256="f" * 64,
    )

    assert modified_receipt != receipt

    extraction = replace(
        acquired.extraction,
        evidence=replace(
            acquired.extraction.evidence,
            warned_page_verifications=(modified_receipt,),
        ),
    )

    provenance = replace(
        acquired.provenance,
        extraction_sha256=extraction.fingerprint,
    )

    concrete = replace(
        acquired,
        extraction=extraction,
        provenance=provenance,
    )

    assert concrete.fingerprint != trusted_pin

    property_calls: list[bool] = []

    class ForgedAcquisition(pdf_acquisition.AcquiredPrivatePDF):
        @property
        def fingerprint(self) -> str:
            property_calls.append(True)
            return trusted_pin

    forged = ForgedAcquisition(
        candidate=concrete.candidate,
        provenance=concrete.provenance,
        extraction=concrete.extraction,
        excluded_text_digests=concrete.excluded_text_digests,
        native_warning_pages=concrete.native_warning_pages,
    )

    # Establish that the old virtual-dispatch gate would accept the pin.
    assert forged.fingerprint == trusted_pin

    property_calls.clear()

    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion.convert_private_pdf(
            forged,
            expected_acquisition_fingerprint=trusted_pin,
        )

    _assert_verification_error(excinfo.value)

    # Rejection must precede the overridable property.
    assert property_calls == []


def test_nested_provenance_subclass_cannot_override_serialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    trusted_pin = acquired.fingerprint

    original_record = acquired.provenance.to_dict()
    serialization_calls: list[bool] = []

    class ForgedProvenance(pdf_acquisition.PrivatePDFProvenance):
        def to_dict(self) -> dict[str, object]:
            serialization_calls.append(True)
            return original_record

    original = acquired.provenance

    forged_provenance = ForgedProvenance(
        candidate_fingerprint=original.candidate_fingerprint,
        source_sha256=original.source_sha256,
        observed_bytes=original.observed_bytes,
        observed_pages=original.observed_pages,
        config_sha256=original.config_sha256,
        resolution_sha256=original.resolution_sha256,
        extraction_sha256="f" * 64,
        source_kind=original.source_kind,
        authorization_status=original.authorization_status,
        page_inventory_sha256=original.page_inventory_sha256,
    )

    forged = replace(
        acquired,
        provenance=forged_provenance,
    )

    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion.convert_private_pdf(
            forged,
            expected_acquisition_fingerprint=trusted_pin,
        )

    _assert_verification_error(excinfo.value)

    assert serialization_calls == []


@pytest.mark.parametrize(
    "policy",
    [
        "clipper-pdf-ordered-words-v1",
        "clipper-pdf-ordered-words-v2",
        "synthetic-private-invalid-policy",
    ],
)
def test_invalid_receipt_policy_has_fixed_conversion_error(
    policy: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    trusted_pin = acquired.fingerprint

    receipt = replace(
        acquired.extraction.evidence.warned_page_verifications[0],
        normalization_policy=policy,
    )

    changed = replace(
        acquired,
        extraction=replace(
            acquired.extraction,
            evidence=replace(
                acquired.extraction.evidence,
                warned_page_verifications=(receipt,),
            ),
        ),
    )

    # Do not recompute the malformed extraction fingerprint here:
    # the real conversion boundary must catch that failure itself.
    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=trusted_pin,
        )

    _assert_verification_error(excinfo.value)

    assert policy not in str(excinfo.value)


def test_missing_and_malformed_receipts_have_same_public_error_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    missing_extraction = replace(
        acquired.extraction,
        evidence=replace(
            acquired.extraction.evidence,
            warned_page_verifications=(),
        ),
    )

    missing = replace(
        acquired,
        extraction=missing_extraction,
        provenance=replace(
            acquired.provenance,
            extraction_sha256=missing_extraction.fingerprint,
        ),
    )

    # Use an internally consistent synthetic pin to reach the
    # missing-receipt validation rather than the changed-pin gate.
    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion.convert_private_pdf(
            missing,
            expected_acquisition_fingerprint=missing.fingerprint,
        )

    _assert_verification_error(excinfo.value)


def test_concrete_fingerprint_matches_existing_clean_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    trusted_pin = acquired.fingerprint

    assert conversion._concrete_acquisition_fingerprint(acquired) == trusted_pin

    result = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=trusted_pin,
    )

    assert result.sections


def test_clean_acquisition_keeps_existing_concrete_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    _install_primary(
        monkeypatch,
        pages,
        warned_pages=(),
    )

    acquired = _acquire(
        tmp_path,
        pages,
        config,
    )

    assert acquired.extraction.evidence.warned_page_verifications == ()

    assert conversion._concrete_acquisition_fingerprint(acquired) == acquired.fingerprint
