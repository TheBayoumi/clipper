"""Regressions for exact-case canonical word and punctuation comparison."""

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
        ("1.23", "1,23"),
        ("1.23", "1 23"),
        ("1-23", "1 23"),
        ("-12", "12"),
        ("1,000", "1000"),
        ("a+b", "a-b"),
        ("A/B", "A B"),
        ("don't", "don t"),
        ("Blue, stones", "Blue stones"),
        ("Blue stones.", "Blue stones"),
        ("KIR", "kir"),
        ("KIR", "kır"),  # noqa: RUF001 - deliberate ambiguous-unicode test data
        ("Maße", "Masse"),
        ("ﬁle", "file"),
    ],
)
def test_meaningful_distinctions_are_preserved(
    first: str,
    second: str,
) -> None:
    assert verification.word_sequence(first) != (verification.word_sequence(second))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("café", "cafe\u0301"),
        ("Å", "A\u030a"),
        ("école", "e\u0301cole"),
        ("All-American", "All-\nAmerican"),
        ("all-American", "all-\nAmerican"),
        ("all\u2010American", "all\u2010\nAmerican"),
        ("all\u2011American", "all\u2011\nAmerican"),
        ("Blue\tstones", "Blue stones"),
        ("1.23", "1.23"),
    ],
)
def test_canonical_equivalence_and_approved_boundaries(
    first: str,
    second: str,
) -> None:
    assert verification.word_sequence(first) == (verification.word_sequence(second))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Value 1.23.", "Value 1,23."),
        ("Synthetic KIR sample.", "Synthetic kir sample."),
    ],
)
def test_engine_disagreement_cannot_issue_receipt(
    first: str,
    second: str,
) -> None:
    primary = _page(first)

    with pytest.raises(
        verification.VerificationFailure,
    ) as excinfo:
        verification.verify_page(
            page=1,
            source_sha256=SOURCE_SHA,
            primary=primary,
            repeated=deepcopy(primary),
            normalized_text=first,
            primary_version=PRIMARY_VERSION,
            secondary=lambda: verification.SecondaryWords(
                version=SECONDARY_VERSION,
                words=verification.word_sequence(second),
            ),
        )

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_canonical_unicode_equivalence_can_issue_receipt() -> None:
    first = "Synthetic café sample."
    second = "Synthetic cafe\u0301 sample."

    primary = _page(first)

    receipt = verification.verify_page(
        page=1,
        source_sha256=SOURCE_SHA,
        primary=primary,
        repeated=deepcopy(primary),
        normalized_text=first,
        primary_version=PRIMARY_VERSION,
        secondary=lambda: verification.SecondaryWords(
            version=SECONDARY_VERSION,
            words=verification.word_sequence(second),
        ),
    )

    assert receipt.primary_words == receipt.secondary_words
    assert receipt.normalization_policy == ("clipper-pdf-ordered-words-v5")


def test_hygiene_rejects_prohibited_text_before_nfc_authorization() -> None:
    for prohibited in (
        "\ufffd",
        "\ud800",
        "\u202e",
        "\u200d",
    ):
        with pytest.raises(
            verification.VerificationFailure,
            match=verification.ERROR,
        ):
            verification.word_sequence(f"cafe\u0301{prohibited}")


@pytest.mark.parametrize(
    "policy",
    [
        "clipper-pdf-ordered-words-v1",
        "clipper-pdf-ordered-words-v2",
        "clipper-pdf-ordered-words-v3",
        "clipper-pdf-ordered-words-v4",
    ],
)
def test_old_comparison_receipts_require_reverification(
    policy: str,
) -> None:
    obsolete = replace(
        _verify(),
        normalization_policy=policy,
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.validate_record(
            obsolete,
            page=1,
            source_sha256=SOURCE_SHA,
        )

    assert str(excinfo.value) == verification.ERROR


def test_nfc_is_not_compatibility_normalization() -> None:
    assert verification.word_sequence("ﬁle") != (verification.word_sequence("file"))

    assert verification.word_sequence("①") != (verification.word_sequence("1"))
