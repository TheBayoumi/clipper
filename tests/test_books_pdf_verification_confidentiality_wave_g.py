"""Regressions for uniform glyph errors and aggregate observation phases."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from test_books_pdf_page_verification_wave_d import (
    PRIMARY_VERSION,
    SECONDARY_VERSION,
    _page,
)
from test_books_pdf_warning_verification_wave_d import (
    SOURCE_SHA,
    _acquire,
    _document,
    _install_primary,
    _install_secondary,
)

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapters as pdf
from clipper.books import pdf_page_verification as verification


def _assert_fixed_error(error: BaseException) -> None:
    assert str(error) == verification.ERROR
    assert error.__cause__ is None
    assert error.__context__ is None


@pytest.mark.parametrize(
    "character",
    [
        "\ufffd",
        "\ud800",
        "\udfff",
    ],
)
@pytest.mark.parametrize(
    "warned",
    [(), (3,)],
)
def test_public_extraction_has_uniform_glyph_error(
    character: str,
    warned: tuple[int, ...],
) -> None:
    pages, config = _document(body_text=f"Blue{character}stones remain visible.")

    with pytest.raises(
        pdf.WarnedStructuralPageError,
    ) as excinfo:
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
            warned_pages=warned,
        )

    _assert_fixed_error(excinfo.value)


@pytest.mark.parametrize(
    "character",
    [
        "\ufffd",
        "\ud800",
    ],
)
@pytest.mark.parametrize(
    "warned",
    [(), (3,)],
)
def test_acquisition_has_uniform_glyph_error(
    character: str,
    warned: tuple[int, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document(body_text=f"Blue{character}stones remain visible.")

    primary_calls = _install_primary(
        monkeypatch,
        pages,
        warned_pages=warned,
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

    _assert_fixed_error(excinfo.value)

    assert primary_calls == [1]
    assert secondary_calls == []


@pytest.mark.parametrize(
    "invalid_position",
    [0, 127, 255],
)
def test_hygiene_scans_entire_bounded_input(
    invalid_position: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "a" * invalid_position + "\u202e" + "b" * (255 - invalid_position)

    original_category = verification.unicodedata.category

    observed: list[str] = []

    def category(character: str) -> str:
        observed.append(character)

        return original_category(character)

    monkeypatch.setattr(
        verification.unicodedata,
        "category",
        category,
    )

    with pytest.raises(
        verification.VerificationFailure,
    ) as excinfo:
        verification.check_hygiene(text)

    _assert_fixed_error(excinfo.value)

    assert observed == list(text)


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "snapshot",
        "hygiene",
        "secondary",
        "word_disagreement",
    ],
)
def test_page_verification_executes_same_observation_phases(
    failure: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "All-American blue stones."

    primary = _page(text if failure != "hygiene" else "All-American blue\u202estones.")

    consumed = deepcopy(primary)
    repeated = deepcopy(primary)

    if failure == "snapshot":
        repeated["width"] = 601.0

    snapshot_calls: list[bool] = []
    word_calls: list[bool] = []
    independent_calls: list[bool] = []
    receipt_calls: list[bool] = []

    original_snapshot = verification._observe_snapshot_encoding
    original_words = verification.word_sequence
    original_record = verification.validate_record

    secondary_words = original_words(text if failure != "word_disagreement" else "Different words.")

    def snapshot(value: object) -> tuple[bytes, bool]:
        snapshot_calls.append(True)
        return original_snapshot(value)

    def words(value: str) -> verification.WordSequence:
        word_calls.append(True)
        return original_words(value)

    def record(
        value: object,
        *,
        page: int,
        source_sha256: str,
    ) -> verification.PageVerification:
        receipt_calls.append(True)

        return original_record(
            value,
            page=page,
            source_sha256=source_sha256,
        )

    def independent() -> verification.SecondaryWords:
        independent_calls.append(True)

        if failure == "secondary":
            raise verification.VerificationFailure(verification.ERROR)

        return verification.SecondaryWords(
            version=SECONDARY_VERSION,
            words=secondary_words,
        )

    monkeypatch.setattr(
        verification,
        "_observe_snapshot_encoding",
        snapshot,
    )

    monkeypatch.setattr(
        verification,
        "word_sequence",
        words,
    )

    monkeypatch.setattr(
        verification,
        "validate_record",
        record,
    )

    def execute() -> verification.PageVerification:
        return verification.verify_page(
            page=1,
            source_sha256=SOURCE_SHA,
            primary=primary,
            repeated=repeated,
            consumed=consumed,
            normalized_text=text,
            primary_version=PRIMARY_VERSION,
            secondary=independent,
        )

    if failure is None:
        receipt = execute()

        assert receipt.primary_words == receipt.secondary_words

    else:
        with pytest.raises(verification.VerificationFailure) as excinfo:
            execute()

        _assert_fixed_error(excinfo.value)

    assert len(snapshot_calls) == 3
    assert len(word_calls) == 3
    assert len(independent_calls) == 1
    assert len(receipt_calls) == 1


def test_glyph_preflight_character_budget_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    monkeypatch.setattr(
        pdf,
        "_MAX_GLYPH_PREFLIGHT_CHARS",
        1,
    )

    with pytest.raises(
        pdf.WarnedStructuralPageError,
    ) as excinfo:
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
        )

    _assert_fixed_error(excinfo.value)


def test_glyph_preflight_record_budget_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    monkeypatch.setattr(
        pdf,
        "MAX_LINES",
        1,
    )

    with pytest.raises(
        pdf.WarnedStructuralPageError,
    ) as excinfo:
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=config,
        )

    _assert_fixed_error(excinfo.value)


@pytest.mark.parametrize(
    "mismatch_index",
    [0, 2],
)
def test_native_comparison_does_not_skip_remaining_siblings(
    mismatch_index: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = [10, 20, 30]
    second = list(first)

    second[mismatch_index] = 999

    original = verification.native_snapshots_equal
    observed: list[tuple[object, object]] = []

    def compare(
        left: object,
        right: object,
    ) -> bool:
        observed.append((left, right))

        return original(left, right)

    monkeypatch.setattr(
        verification,
        "native_snapshots_equal",
        compare,
    )

    assert not original(first, second)

    assert observed == list(zip(first, second, strict=True))
