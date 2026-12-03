"""Integration regressions for automatic structural warning verification."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapter_text as conversion
from clipper.books import pdf_chapters as pdf
from clipper.books import pdf_page_verification as verification

RAW = b"%PDF-1.7\n% synthetic verification fixture\n%%EOF\n"
SOURCE_SHA = hashlib.sha256(RAW).hexdigest()

BODY = 14.4
OPENING = BODY * 1.65

PREFACE_TEXT = "Synthetic introductory material.\nAdditional ordinary introductory text."

BODY_TEXT = "Blue stones remain visible."

CHAPTER_TEXT = "1\nCopper Gardens\nSynthetic opening paragraph.\nBlue stones remain visible."

EXPECTED_ENGINE_TEXT: dict[int, str] = {
    2: PREFACE_TEXT,
    3: CHAPTER_TEXT,
}

CONFIG = pdf.LayoutConfig(
    contents_start_page=1,
    contents_end_page=1,
    body_end_page_exclusive=4,
)


def _line(
    text: str,
    *,
    x: float,
    y: float,
    width: float,
    size: float = BODY,
) -> dict[str, object]:
    bbox = (x, y, x + width, y + size)

    return {
        "bbox": bbox,
        "dir": (1.0, 0.0),
        "wmode": 0,
        "spans": [
            {
                "text": text,
                "size": size,
                "font": "Synthetic",
                "flags": 0,
                "bbox": bbox,
            }
        ],
    }


def _body_line(text: str, *, y: float) -> dict[str, object]:
    return _line(
        text,
        x=60.0,
        y=y,
        width=300.0,
    )


def _page(
    lines: Sequence[dict[str, object]],
) -> pdf.PageDict:
    return {
        "width": 600.0,
        "height": 800.0,
        "blocks": [
            {
                "type": 0,
                "lines": list(lines),
            }
        ],
    }


def _document(
    *,
    expected_count: int | None = None,
    body_text: str = BODY_TEXT,
) -> tuple[tuple[pdf.PageDict, ...], pdf.LayoutConfig]:
    contents = _page(
        [
            _body_line(
                "1 Copper Gardens",
                y=70.0,
            )
        ]
    )

    preface = _page(
        [
            _body_line(
                "Synthetic introductory material.",
                y=70.0,
            ),
            _body_line(
                "Additional ordinary introductory text.",
                y=110.0,
            ),
        ]
    )

    chapter = _page(
        [
            _line(
                "1",
                x=290.0,
                y=35.0,
                width=20.0,
                size=OPENING,
            ),
            _line(
                "Copper Gardens",
                x=200.0,
                y=80.0,
                width=200.0,
                size=OPENING,
            ),
            _body_line(
                "Synthetic opening paragraph.",
                y=150.0,
            ),
            _body_line(
                body_text,
                y=200.0,
            ),
        ]
    )

    return (
        (contents, preface, chapter),
        replace(
            CONFIG,
            expected_chapter_count=expected_count,
        ),
    )


def _provider(
    pages: Sequence[pdf.PageDict],
    *,
    observed_calls: list[int],
    monkeypatch: pytest.MonkeyPatch,
    warned_pages: tuple[int, ...],
    secondary_texts: Mapping[int, str] = EXPECTED_ENGINE_TEXT,
) -> pdf.PageVerificationProvider:
    """Supply synthetic engine observations, never preauthorized receipts."""
    _install_primary(
        monkeypatch,
        pages,
        warned_pages=warned_pages,
    )

    def read_secondary(
        raw: bytes,
        *,
        page: int,
        expected_pages: int,
    ) -> verification.SecondaryWords:
        assert raw == RAW
        assert expected_pages == len(pages)

        observed_calls.append(page)

        return verification.SecondaryWords(
            version="6.1.3",
            words=verification.word_sequence(secondary_texts[page]),
        )

    monkeypatch.setattr(
        verification,
        "read_secondary_words",
        read_secondary,
    )

    return pdf.PageVerificationProvider(
        raw=RAW,
        expected_pages=len(pages),
        source_sha256=SOURCE_SHA,
        initial_warnings=warned_pages,
    )


def _extract(
    *,
    expected_count: int | None = None,
    warned_pages: tuple[int, ...] = (),
    provider: pdf.PageVerificationProvider | None = None,
) -> pdf.ExtractionResult:
    pages, config = _document(expected_count=expected_count)

    return pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        chapter_numbers=(1,),
        warned_pages=warned_pages,
        verification_provider=provider,
    )


def _assert_native_error(error: BaseException) -> None:
    assert str(error) == verification.ERROR
    assert error.__cause__ is None
    assert error.__context__ is None


def _install_primary(
    monkeypatch: pytest.MonkeyPatch,
    pages: Sequence[pdf.PageDict],
    *,
    warned_pages: tuple[int, ...],
    repeated_pages: Sequence[pdf.PageDict] | None = None,
    repeated_warnings: tuple[int, ...] | None = None,
) -> list[int]:
    calls: list[int] = []

    def native_boundary(
        raw: bytes,
        *,
        expected_pages: int,
    ) -> tuple[tuple[pdf.PageDict, ...], tuple[int, ...]]:
        assert raw == RAW
        assert expected_pages == len(pages)

        calls.append(len(calls) + 1)

        if len(calls) <= 2:
            return tuple(deepcopy(pages)), warned_pages

        repeated = pages if repeated_pages is None else repeated_pages

        warnings = warned_pages if repeated_warnings is None else repeated_warnings

        return tuple(deepcopy(repeated)), warnings

    def isolated_boundary(
        raw: bytes,
        *,
        expected_pages: int,
        required: tuple[int, ...],
    ) -> verification.PrimaryInventoryObservation:
        # Delegate to the installed synthetic native boundary. This
        # preserves existing per-pass instrumentation and permits
        # individual tests to replace its synthetic observations.
        observed, warnings = pdf_acquisition._page_dictionaries_with_diagnostics(
            raw,
            expected_pages=expected_pages,
        )

        return verification.primary_inventory_observation(
            observed,
            required=required,
            warned_pages=warnings,
            source_sha256=hashlib.sha256(raw).hexdigest(),
            version="1.26.7",
        )

    monkeypatch.setattr(
        pdf_acquisition,
        "_page_dictionaries_with_diagnostics",
        native_boundary,
    )

    monkeypatch.setattr(
        pdf_acquisition,
        "_primary_engine_version",
        lambda: "1.26.7",
    )

    monkeypatch.setattr(
        verification,
        "read_primary_inventory",
        isolated_boundary,
    )

    return calls


def _install_secondary(
    monkeypatch: pytest.MonkeyPatch,
    *,
    texts: Mapping[int, str] = EXPECTED_ENGINE_TEXT,
) -> list[int]:
    calls: list[int] = []

    def read_secondary(
        raw: bytes,
        *,
        page: int,
        expected_pages: int,
    ) -> verification.SecondaryWords:
        assert raw == RAW
        assert 1 <= page <= expected_pages

        calls.append(page)

        return verification.SecondaryWords(
            version="6.1.3",
            words=verification.word_sequence(texts[page]),
        )

    monkeypatch.setattr(
        verification,
        "read_secondary_words",
        read_secondary,
    )

    return calls


def _acquire(
    tmp_path: Path,
    pages: Sequence[pdf.PageDict],
    config: pdf.LayoutConfig,
    *,
    selected: tuple[int, ...] = (1,),
) -> pdf_acquisition.AcquiredPrivatePDF:
    candidate = pdf_acquisition.PrivatePDFCandidate(
        book_id="synthetic-verification",
        title="Synthetic Book",
        author="Synthetic Author",
        edition_identity="synthetic-edition",
        expected_sha256=SOURCE_SHA,
        expected_bytes=len(RAW),
        expected_pages=len(pages),
    )

    path = tmp_path / "synthetic.pdf"
    path.write_bytes(RAW)

    return pdf_acquisition.acquire_private_pdf(
        path,
        candidate,
        config=config,
        chapter_numbers=selected,
    )


# Public pure extraction behavior.


@pytest.mark.parametrize("expected_count", [None, 1])
@pytest.mark.parametrize("warned_page", [2, 3])
def test_verified_structural_page_is_accepted_in_both_modes(
    expected_count: int | None,
    warned_page: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document(expected_count=expected_count)

    calls: list[int] = []

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        warned_pages=(warned_page,),
        verification_provider=_provider(
            pages,
            observed_calls=calls,
            monkeypatch=monkeypatch,
            warned_pages=(warned_page,),
        ),
    )

    assert calls == [warned_page]
    assert warned_page in result.evidence.used_pages

    assert tuple(receipt.page for receipt in result.evidence.warned_page_verifications) == (
        warned_page,
    )

    receipt = result.evidence.warned_page_verifications[0]

    assert receipt.source_sha256 == SOURCE_SHA
    assert receipt.checks == verification.CHECKS
    assert receipt.primary_words == receipt.secondary_words

    baseline = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
    )

    assert result.chapters == baseline.chapters


def test_strict_contents_warning_does_not_invoke_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, _ = _document()
    calls: list[int] = []

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        _extract(
            warned_pages=(1,),
            provider=_provider(
                pages,
                observed_calls=calls,
                monkeypatch=monkeypatch,
                warned_pages=(1,),
            ),
        )

    _assert_native_error(excinfo.value)
    assert calls == []


def test_count_exception_does_not_cover_searched_preopening_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, _ = _document(expected_count=1)
    calls: list[int] = []

    result = _extract(
        expected_count=1,
        warned_pages=(1, 2),
        provider=_provider(
            pages,
            observed_calls=calls,
            monkeypatch=monkeypatch,
            warned_pages=(1, 2),
        ),
    )

    assert calls == [2]
    assert result.evidence.searched_pre_opening_pages == (2,)

    assert tuple(receipt.page for receipt in result.evidence.warned_page_verifications) == (2,)


def test_provider_is_not_called_on_warning_free_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, _ = _document()
    calls: list[int] = []

    result = _extract(
        provider=_provider(
            pages,
            observed_calls=calls,
            monkeypatch=monkeypatch,
            warned_pages=(),
        ),
    )

    assert calls == []
    assert result.evidence.warned_page_verifications == ()


@pytest.mark.parametrize(
    ("character", "expected_secondary_calls"),
    [
        ("\ufffd", []),
        ("\ud800", []),
        ("\x00", [3]),
        ("\u202e", [3]),
        ("\u200d", [3]),
    ],
)
def test_warned_page_hygiene_failure_rejects_public_extraction(
    character: str,
    expected_secondary_calls: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document(body_text=f"Blue{character}stones remain visible.")

    calls: list[int] = []

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
            warned_pages=(3,),
            verification_provider=_provider(
                pages,
                observed_calls=calls,
                monkeypatch=monkeypatch,
                warned_pages=(3,),
            ),
        )

    _assert_native_error(excinfo.value)
    assert calls == expected_secondary_calls


@pytest.mark.parametrize("expected_count", [None, 1])
@pytest.mark.parametrize("warned_page", [2, 3])
def test_conflicting_warning_without_provider_still_rejects(
    expected_count: int | None,
    warned_page: int,
) -> None:
    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        _extract(
            expected_count=expected_count,
            warned_pages=(warned_page,),
        )

    _assert_native_error(excinfo.value)


def test_count_pinned_contents_exception_is_unchanged() -> None:
    result = _extract(
        expected_count=1,
        warned_pages=(1,),
    )

    assert result.evidence.expected_chapter_count == 1
    assert result.evidence.warned_page_verifications == ()

    assert 1 in result.evidence.used_pages


def test_wrong_expected_count_cannot_authorize_contents_warning() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"expected chapter count mismatch",
    ):
        _extract(
            expected_count=2,
            warned_pages=(1,),
        )


def test_warned_offmap_page_does_not_require_provider() -> None:
    pages, config = _document()

    extended = (
        *pages,
        _page(
            [
                _body_line(
                    "Synthetic off-map material.",
                    y=70.0,
                )
            ]
        ),
    )

    result = pdf.extract_chapters(
        extended,
        source_sha256=SOURCE_SHA,
        config=config,
        warned_pages=(4,),
    )

    assert 4 not in result.evidence.used_pages
    assert result.evidence.warned_page_verifications == ()


def test_provider_private_exception_cannot_escape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, _ = _document()

    provider = _provider(
        pages,
        observed_calls=[],
        monkeypatch=monkeypatch,
        warned_pages=(3,),
    )

    def failed_engine(
        raw: bytes,
        *,
        page: int,
        expected_pages: int,
    ) -> verification.SecondaryWords:
        raise UnicodeDecodeError(
            "utf-8",
            b"synthetic-private-payload\xff",
            0,
            1,
            "synthetic private decoder failure",
        )

    monkeypatch.setattr(
        verification,
        "read_secondary_words",
        failed_engine,
    )

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        _extract(
            warned_pages=(3,),
            provider=provider,
        )

    _assert_native_error(excinfo.value)


def test_verification_request_must_bind_actual_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, _ = _document()
    calls: list[int] = []

    original = _provider(
        pages,
        observed_calls=calls,
        monkeypatch=monkeypatch,
        warned_pages=(3,),
    )

    wrong_source = replace(
        original,
        source_sha256="f" * 64,
    )

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        _extract(
            warned_pages=(3,),
            provider=wrong_source,
        )

    _assert_native_error(excinfo.value)
    assert calls == []


@pytest.mark.parametrize("expected_count", [None, 1])
def test_acquisition_automatically_verifies_warned_chapter(
    expected_count: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document(expected_count=expected_count)

    primary_calls = _install_primary(
        monkeypatch,
        pages,
        warned_pages=(3,),
    )

    secondary_calls = _install_secondary(monkeypatch)

    acquired = _acquire(
        tmp_path,
        pages,
        config,
    )

    assert primary_calls == [1, 2, 3]
    assert secondary_calls == [3]

    assert acquired.native_warning_pages == (3,)

    assert tuple(
        record.page for record in acquired.extraction.evidence.warned_page_verifications
    ) == (3,)

    assert acquired.provenance.extraction_sha256 == acquired.extraction.fingerprint

    assert acquired.provenance.page_inventory_sha256 == pdf_acquisition.inventory_fingerprint(
        acquired.excluded_text_digests,
        (3,),
    )


def test_multiple_warned_pages_share_two_independent_primary_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    clean_page = _page(
        [
            _body_line(
                "Clean synthetic continuation.",
                y=70.0,
            ),
            _body_line(
                "Another ordinary continuation paragraph.",
                y=110.0,
            ),
        ]
    )

    extended = (*pages, clean_page)

    config = replace(
        config,
        body_end_page_exclusive=5,
    )

    primary_calls = _install_primary(
        monkeypatch,
        extended,
        warned_pages=(2, 3),
    )

    secondary_calls = _install_secondary(monkeypatch)

    acquired = _acquire(
        tmp_path,
        extended,
        config,
    )

    assert primary_calls == [1, 2, 3]
    assert secondary_calls == [2, 3]

    assert tuple(
        record.page for record in acquired.extraction.evidence.warned_page_verifications
    ) == (2, 3)


def test_determinism_failure_rejects_after_scheduled_secondary_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    repeated = (
        pages[0],
        pages[1],
        {**pages[2], "width": 601.0},
    )

    primary_calls = _install_primary(
        monkeypatch,
        pages,
        warned_pages=(3,),
        repeated_pages=repeated,
    )

    secondary_calls = _install_secondary(monkeypatch)

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
    ) as excinfo:
        _acquire(
            tmp_path,
            pages,
            config,
        )

    _assert_native_error(excinfo.value)

    assert primary_calls == [1, 2, 3]
    assert secondary_calls == [3]


def test_changed_warning_inventory_during_repeat_is_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    _install_primary(
        monkeypatch,
        pages,
        warned_pages=(3,),
        repeated_warnings=(2, 3),
    )

    secondary_calls = _install_secondary(monkeypatch)

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
    ) as excinfo:
        _acquire(
            tmp_path,
            pages,
            config,
        )

    _assert_native_error(excinfo.value)

    assert secondary_calls == [3]


def test_independent_engine_disagreement_rejects_acquisition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    _install_primary(
        monkeypatch,
        pages,
        warned_pages=(3,),
    )

    _install_secondary(
        monkeypatch,
        texts={
            3: CHAPTER_TEXT.replace(
                "Blue stones",
                "White flowers",
            )
        },
    )

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
    ) as excinfo:
        _acquire(
            tmp_path,
            pages,
            config,
        )

    _assert_native_error(excinfo.value)


def test_independent_engine_unavailability_rejects_acquisition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    _install_primary(
        monkeypatch,
        pages,
        warned_pages=(3,),
    )

    def unavailable(
        raw: bytes,
        *,
        page: int,
        expected_pages: int,
    ) -> verification.SecondaryWords:
        raise ModuleNotFoundError("synthetic-private-import-diagnostic")

    monkeypatch.setattr(
        verification,
        "read_secondary_words",
        unavailable,
    )

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
    ) as excinfo:
        _acquire(
            tmp_path,
            pages,
            config,
        )

    _assert_native_error(excinfo.value)


def test_clean_acquisition_does_not_require_independent_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    primary_calls = _install_primary(
        monkeypatch,
        pages,
        warned_pages=(),
    )

    def forbidden(
        raw: bytes,
        *,
        page: int,
        expected_pages: int,
    ) -> verification.SecondaryWords:
        pytest.fail("clean acquisition must not invoke pypdf")

    monkeypatch.setattr(
        verification,
        "read_secondary_words",
        forbidden,
    )

    acquired = _acquire(
        tmp_path,
        pages,
        config,
    )

    assert primary_calls == [1]

    assert acquired.native_warning_pages == ()
    assert acquired.extraction.evidence.warned_page_verifications == ()


def test_contents_exception_does_not_trigger_primary_repeat_or_pypdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document(
        expected_count=1,
    )

    primary_calls = _install_primary(
        monkeypatch,
        pages,
        warned_pages=(1,),
    )

    secondary_calls = _install_secondary(monkeypatch)

    acquired = _acquire(
        tmp_path,
        pages,
        config,
    )

    assert primary_calls == [1]
    assert secondary_calls == []

    assert acquired.native_warning_pages == (1,)
    assert acquired.extraction.evidence.warned_page_verifications == ()


def test_contents_and_chapter_warnings_remain_separately_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document(
        expected_count=1,
    )

    _install_primary(
        monkeypatch,
        pages,
        warned_pages=(1, 3),
    )

    secondary_calls = _install_secondary(monkeypatch)

    acquired = _acquire(
        tmp_path,
        pages,
        config,
    )

    assert secondary_calls == [3]
    assert acquired.native_warning_pages == (1, 3)

    assert tuple(
        receipt.page for receipt in acquired.extraction.evidence.warned_page_verifications
    ) == (3,)

    assert acquired.provenance.page_inventory_sha256 == pdf_acquisition.inventory_fingerprint(
        acquired.excluded_text_digests,
        (1, 3),
    )


# Conversion and trusted-pin integrity.


def _verified_acquisition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> pdf_acquisition.AcquiredPrivatePDF:
    pages, config = _document()

    _install_primary(
        monkeypatch,
        pages,
        warned_pages=(3,),
    )

    _install_secondary(monkeypatch)

    return _acquire(
        tmp_path,
        pages,
        config,
    )


def test_verified_acquisition_converts_without_reextracting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    def forbidden(
        *args: object,
        **kwargs: object,
    ) -> verification.SecondaryWords:
        pytest.fail("conversion must use the trusted receipt")

    monkeypatch.setattr(
        verification,
        "read_secondary_words",
        forbidden,
    )

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=acquired.fingerprint,
    )

    assert len(book.sections) == 1

    assert any(block.kind == "p" and block.text == BODY_TEXT for block in book.blocks)


def test_missing_verification_receipt_rejects_conversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    extraction = replace(
        acquired.extraction,
        evidence=replace(
            acquired.extraction.evidence,
            warned_page_verifications=(),
        ),
    )

    changed = replace(
        acquired,
        extraction=extraction,
        provenance=replace(
            acquired.provenance,
            extraction_sha256=extraction.fingerprint,
        ),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
    ) as excinfo:
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=changed.fingerprint,
        )

    _assert_native_error(excinfo.value)


def test_rehashed_receipt_cannot_bypass_original_trusted_pin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(tmp_path, monkeypatch)

    trusted_pin = acquired.fingerprint
    receipt = acquired.extraction.evidence.warned_page_verifications[0]

    extraction = replace(
        acquired.extraction,
        evidence=replace(
            acquired.extraction.evidence,
            warned_page_verifications=(
                replace(
                    receipt,
                    snapshot_sha256="f" * 64,
                ),
            ),
        ),
    )

    changed = replace(
        acquired,
        extraction=extraction,
        provenance=replace(
            acquired.provenance,
            extraction_sha256=extraction.fingerprint,
        ),
    )

    assert changed.fingerprint != trusted_pin

    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=trusted_pin,
        )

    _assert_native_error(excinfo.value)


def test_receipt_inventory_must_match_warning_inventory_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, _ = _document()

    result = _extract(
        warned_pages=(3,),
        provider=_provider(
            pages,
            observed_calls=[],
            monkeypatch=monkeypatch,
            warned_pages=(3,),
        ),
    )

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf.validate_structural_warnings(
            result.evidence,
            warned_pages=(),
            page_count=3,
            source_sha256=SOURCE_SHA,
        )

    _assert_native_error(excinfo.value)


def test_receipt_cannot_cover_a_different_warned_structural_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, _ = _document()

    result = _extract(
        warned_pages=(3,),
        provider=_provider(
            pages,
            observed_calls=[],
            monkeypatch=monkeypatch,
            warned_pages=(3,),
        ),
    )

    with pytest.raises(pdf.WarnedStructuralPageError):
        pdf.validate_structural_warnings(
            result.evidence,
            warned_pages=(2,),
            page_count=3,
            source_sha256=SOURCE_SHA,
        )


def test_successful_verification_is_serialized_and_fingerprint_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, _ = _document()

    result = _extract(
        warned_pages=(3,),
        provider=_provider(
            pages,
            observed_calls=[],
            monkeypatch=monkeypatch,
            warned_pages=(3,),
        ),
    )

    evidence = result.evidence

    assert evidence.to_dict()["warned_page_verifications"] == tuple(
        asdict(receipt) for receipt in evidence.warned_page_verifications
    )

    changed = replace(
        result,
        evidence=replace(
            evidence,
            warned_page_verifications=(),
        ),
    )

    assert result.chapters == changed.chapters
    assert result.fingerprint != changed.fingerprint

    serialized = json.dumps(
        result.diagnostics(),
        ensure_ascii=False,
        sort_keys=True,
    )

    assert BODY_TEXT not in serialized
    assert CHAPTER_TEXT not in serialized


@pytest.mark.parametrize("expected_count", [None, 1])
def test_empty_verification_inventory_preserves_legacy_serialization(
    expected_count: int | None,
) -> None:
    result = _extract(
        expected_count=expected_count,
    )

    evidence = result.evidence

    legacy: dict[str, object] = {
        "contents_entry_pages": evidence.contents_entry_pages,
        "chapter_ranges": tuple(asdict(chapter) for chapter in evidence.chapter_ranges),
        "contents_range_pages": evidence.contents_range_pages,
        "terminal_boundary_page": evidence.terminal_boundary_page,
    }

    if expected_count is not None:
        legacy["expected_chapter_count"] = expected_count

    assert evidence.to_dict() == legacy

    assert "warned_page_verifications" not in evidence.to_dict()

    record = result.diagnostics()
    record["evidence"] = legacy

    encoded = json.dumps(
        record,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    assert result.fingerprint == hashlib.sha256(encoded).hexdigest()
