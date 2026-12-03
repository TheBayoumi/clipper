"""Regression tests for complete bounded verification observations."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy

import pytest
from test_books_pdf_page_verification_wave_d import (
    PRIMARY_VERSION,
    SECONDARY_VERSION,
    _page,
)
from test_books_pdf_verification_scope_wave_d import _fixture
from test_books_pdf_warning_verification_wave_d import (
    RAW,
    SOURCE_SHA,
)

from clipper.books import pdf_chapters as pdf
from clipper.books import pdf_page_verification as verification


@pytest.mark.parametrize("bad_index", [0, 2])
def test_surrogate_snapshot_failure_still_observes_later_scalar_strings(
    bad_index: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = [
        "Synthetic first.",
        "Synthetic second.",
        "Synthetic third.",
    ]

    values[bad_index] += "\ud800"

    observed: list[str] = []

    class ObservedCanonical:
        def __call__(self, value: object) -> bytes:
            # Inspect the actual tagged representation passed into
            # the real canonical serializer.
            assert isinstance(value, list)
            assert value[0] == "list"

            for item in value[1]:
                assert item[0] == "scalar"
                observed.append(item[1])

            return actual_canonical(value)

    actual_canonical = verification._canonical

    monkeypatch.setattr(
        verification,
        "_canonical",
        ObservedCanonical(),
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.snapshot_bytes(values)

    assert str(excinfo.value) == verification.ERROR

    assert observed == values


@pytest.mark.parametrize("failure", [None, "snapshot", "hygiene", "secondary"])
def test_verification_completes_snapshot_and_word_observations(
    failure: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "All-American blue stones."

    primary = _page(text if failure != "hygiene" else "All-American blue\u202estones.")

    consumed = deepcopy(primary)
    repeated = deepcopy(primary)

    if failure == "snapshot":
        repeated["width"] = 601.0

    actual_encoding = verification._observe_snapshot_encoding
    actual_words = verification.word_sequence

    observed_snapshots: list[object] = []
    observed_texts: list[str] = []

    def encoding(value: object) -> tuple[bytes, bool]:
        observed_snapshots.append(value)
        return actual_encoding(value)

    def words(value: str) -> verification.WordSequence:
        observed_texts.append(value)
        return actual_words(value)

    independent_words = actual_words(text)

    monkeypatch.setattr(
        verification,
        "_observe_snapshot_encoding",
        encoding,
    )

    monkeypatch.setattr(
        verification,
        "word_sequence",
        words,
    )

    def independent() -> verification.SecondaryWords:
        if failure == "secondary":
            raise verification.VerificationFailure(verification.ERROR)

        return verification.SecondaryWords(
            version=SECONDARY_VERSION,
            words=independent_words,
        )

    def run() -> verification.PageVerification:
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
        assert run().primary_words == independent_words

    else:
        with pytest.raises(verification.VerificationFailure):
            run()

    assert observed_snapshots == [
        consumed,
        primary,
        repeated,
    ]

    assert len(observed_texts) == 3

    if failure == "hygiene":
        assert "\u202e" in observed_texts[0]
        assert "\u202e" in observed_texts[1]


def test_parent_inventory_observed_after_first_primary_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, evidence = _fixture()
    normalized = pdf.normalize_pages(pages)
    warned = (3, 5)

    primary_calls: list[int] = []
    inventory_calls: list[int] = []
    comparison_calls: list[bool] = []
    independent_calls: list[int] = []

    actual_observation = verification.primary_inventory_observation
    actual_comparison = verification.primary_observations_match

    successful = actual_observation(
        pages,
        required=warned,
        warned_pages=warned,
        source_sha256=SOURCE_SHA,
        version=PRIMARY_VERSION,
    )

    def primary(
        raw: bytes,
        *,
        expected_pages: int,
        required: tuple[int, ...],
    ) -> verification.PrimaryInventoryObservation:
        assert raw == RAW
        assert expected_pages == len(pages)
        assert required == warned

        primary_calls.append(len(primary_calls) + 1)

        if len(primary_calls) == 1:
            raise verification.VerificationFailure(verification.ERROR)

        return successful

    def inventory(
        observed: Sequence[object],
        *,
        required: tuple[int, ...],
        warned_pages: tuple[int, ...],
        source_sha256: str,
        version: str,
    ) -> verification.PrimaryInventoryObservation:
        inventory_calls.append(len(observed))

        return actual_observation(
            observed,
            required=required,
            warned_pages=warned_pages,
            source_sha256=source_sha256,
            version=version,
        )

    def compare(
        first: verification.PrimaryInventoryObservation,
        second: verification.PrimaryInventoryObservation,
    ) -> bool:
        comparison_calls.append(True)
        return actual_comparison(first, second)

    def independent(
        raw: bytes,
        *,
        page: int,
        expected_pages: int,
    ) -> verification.SecondaryWords:
        independent_calls.append(page)

        return verification.SecondaryWords(
            version=SECONDARY_VERSION,
            words=verification.word_sequence(verification.raw_page_text(pages[page - 1])),
        )

    monkeypatch.setattr(
        verification,
        "read_primary_inventory",
        primary,
    )

    monkeypatch.setattr(
        verification,
        "primary_inventory_observation",
        inventory,
    )

    monkeypatch.setattr(
        verification,
        "primary_observations_match",
        compare,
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
        initial_warnings=warned,
    )

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf._verify_structural_pages(
            evidence,
            page_dicts=pages,
            pages=normalized,
            source_sha256=SOURCE_SHA,
            warned_pages=warned,
            provider=provider,
        )

    assert str(excinfo.value) == verification.ERROR

    assert primary_calls == [1, 2]
    assert inventory_calls == [len(pages)]
    assert comparison_calls == [True, True]
    assert independent_calls == [3, 5]

    assert evidence.warned_page_verifications == ()
