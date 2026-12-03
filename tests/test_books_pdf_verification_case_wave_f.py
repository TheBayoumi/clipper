"""Regression tests for language-independent exact-case verification."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest
from test_books_pdf_page_verification_wave_d import (
    PRIMARY_VERSION,
    SECONDARY_VERSION,
    SOURCE_SHA,
    _page,
    _verify,
)

from clipper.books import pdf_page_verification as verification


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("KIR", "kir"),
        ("KIR", "kır"),  # noqa: RUF001 - deliberate Turkish dotless-i input
        ("kir", "kır"),  # noqa: RUF001 - deliberate Turkish dotless-i input
        ("I", "i"),
        ("I", "ı"),  # noqa: RUF001 - deliberate Turkish dotless-i input
        ("İ", "i"),
        ("Maße", "Masse"),
        ("Maße", "maße"),
        ("Blue", "blue"),
        ("ÉCOLE", "école"),
    ],
)
def test_verification_preserves_case_and_language_distinctions(
    first: str,
    second: str,
) -> None:
    assert verification.word_sequence(first) != (verification.word_sequence(second))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("All-American", "All-\nAmerican"),
        ("all-American", "all-\nAmerican"),
        ("Blue stones.", "Blue stones."),
        ("Blue, stones", "Blue, stones"),
        ("KIR.", "KIR."),
        ("A cafe\u0301", "A café"),
    ],
)
def test_approved_boundary_normalization_remains_available(
    first: str,
    second: str,
) -> None:
    assert verification.word_sequence(first) == (verification.word_sequence(second))


def test_turkish_case_collision_cannot_issue_successful_receipt() -> None:
    primary = _page("Synthetic KIR sample.")

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.verify_page(
            page=1,
            source_sha256=SOURCE_SHA,
            primary=primary,
            repeated=deepcopy(primary),
            normalized_text="Synthetic KIR sample.",
            primary_version=PRIMARY_VERSION,
            secondary=lambda: verification.SecondaryWords(
                version=SECONDARY_VERSION,
                words=verification.word_sequence("Synthetic kir sample."),
            ),
        )

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_exact_case_independent_agreement_can_issue_receipt() -> None:
    text = "Synthetic KIR sample."
    primary = _page(text)

    receipt = verification.verify_page(
        page=1,
        source_sha256=SOURCE_SHA,
        primary=primary,
        repeated=deepcopy(primary),
        normalized_text=text,
        primary_version=PRIMARY_VERSION,
        secondary=lambda: verification.SecondaryWords(
            version=SECONDARY_VERSION,
            words=verification.word_sequence(text),
        ),
    )

    assert receipt.primary_words == receipt.secondary_words
    assert receipt.normalization_policy == ("clipper-pdf-ordered-words-v5")


@pytest.mark.parametrize(
    "obsolete_policy",
    [
        "clipper-pdf-ordered-words-v1",
        "clipper-pdf-ordered-words-v2",
        "clipper-pdf-ordered-words-v3",
    ],
)
def test_obsolete_case_policies_cannot_authorize_verification(
    obsolete_policy: str,
) -> None:
    obsolete = replace(
        _verify(),
        normalization_policy=obsolete_policy,
    )

    with pytest.raises(
        verification.VerificationFailure,
    ) as excinfo:
        verification.validate_record(
            obsolete,
            page=1,
            source_sha256=SOURCE_SHA,
        )

    assert str(excinfo.value) == verification.ERROR
