"""Regressions for meaning-bearing hyphens and bounded canonical normalization."""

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
        ("man-eating shark", "man eating shark"),
        ("All-American", "All American"),
        ("All-American", "All- American"),
        ("All-American", "All\nAmerican"),
        ("All-American", "AllAmerican"),
        ("re-cover", "recover"),
        ("1-23", "1 23"),
        ("1.23", "1,23"),
        ("KIR", "kir"),
        ("Maße", "Masse"),
    ],
)
def test_meaning_bearing_distinctions_remain_unequal(
    first: str,
    second: str,
) -> None:
    assert verification.word_sequence(first) != (verification.word_sequence(second))


@pytest.mark.parametrize("hyphen", ["-", "\u2010", "\u2011"])
@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\r"])
def test_proven_hyphen_line_wrap_preserves_word_identity(
    hyphen: str,
    line_break: str,
) -> None:
    first = f"All{hyphen}American"

    second = f"All{hyphen}{line_break}American"

    assert verification.word_sequence(first) == (verification.word_sequence(second))


def test_indented_hyphen_continuation_requires_actual_line_break() -> None:
    ordinary = verification.word_sequence("All-American")

    assert ordinary == verification.word_sequence("All-\n    American")

    assert ordinary != verification.word_sequence("All-    American")


def test_hyphenated_compound_word_count_is_preserved() -> None:
    compound = verification.word_sequence("All-American blue stones.")

    split = verification.word_sequence("All American blue stones.")

    assert compound.word_count == 3
    assert split.word_count == 4
    assert compound != split


def test_meaning_bearing_hyphen_disagreement_cannot_issue_receipt() -> None:
    text = "man-eating shark"
    primary = _page(text)

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.verify_page(
            page=1,
            source_sha256=SOURCE_SHA,
            primary=primary,
            repeated=deepcopy(primary),
            normalized_text=text,
            primary_version=PRIMARY_VERSION,
            secondary=lambda: verification.SecondaryWords(
                version=SECONDARY_VERSION,
                words=verification.word_sequence("man eating shark"),
            ),
        )

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_proven_hyphen_line_wrap_can_issue_receipt() -> None:
    primary = _page("All-American")

    receipt = verification.verify_page(
        page=1,
        source_sha256=SOURCE_SHA,
        primary=primary,
        repeated=deepcopy(primary),
        normalized_text="All-American",
        primary_version=PRIMARY_VERSION,
        secondary=lambda: verification.SecondaryWords(
            version=SECONDARY_VERSION,
            words=verification.word_sequence("All-\nAmerican"),
        ),
    )

    assert receipt.primary_words == receipt.secondary_words
    assert receipt.normalization_policy == "clipper-pdf-ordered-words-v5"


def test_canonical_equivalents_agree_above_old_pre_nfc_limit() -> None:
    count = 500_001

    composed = "\u00e9" * count
    decomposed = "e\u0301" * count

    assert len(composed) <= verification.MAX_TEXT_CHARS
    assert len(decomposed) > verification.MAX_TEXT_CHARS

    assert verification.word_sequence(composed) == (verification.word_sequence(decomposed))


def test_canonical_equivalents_agree_at_normalized_limit() -> None:
    count = verification.MAX_TEXT_CHARS

    composed = "\u00e9" * count
    decomposed = "e\u0301" * count

    assert verification.word_sequence(composed) == (verification.word_sequence(decomposed))


def test_native_text_observation_uses_pre_nfc_allowance() -> None:
    count = 500_001

    composed = "\u00e9" * count
    decomposed = "e\u0301" * count

    observation = verification._observe_native_text(_page(decomposed))

    assert observation.valid

    assert verification.word_sequence(observation.text) == (verification.word_sequence(composed))


@pytest.mark.parametrize("decomposed", [False, True])
def test_normalized_character_limit_is_still_enforced(
    decomposed: bool,
) -> None:
    count = verification.MAX_TEXT_CHARS + 1

    text = ("e\u0301" if decomposed else "\u00e9") * count

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.word_sequence(text)

    assert str(excinfo.value) == verification.ERROR


def test_pre_nfc_expansion_budget_remains_finite() -> None:
    text = "a" * (verification.MAX_PRE_NFC_CHARS + 1)

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.word_sequence(text)

    assert str(excinfo.value) == verification.ERROR


def test_nfc_cannot_authorize_prohibited_original_code_points() -> None:
    with pytest.raises(verification.VerificationFailure):
        verification.word_sequence("e\u0301\u202e")


@pytest.mark.parametrize(
    "policy",
    [
        "clipper-pdf-ordered-words-v1",
        "clipper-pdf-ordered-words-v2",
        "clipper-pdf-ordered-words-v3",
        "clipper-pdf-ordered-words-v4",
    ],
)
def test_old_policy_receipts_are_rejected(policy: str) -> None:
    receipt = replace(
        _verify(),
        normalization_policy=policy,
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.validate_record(
            receipt,
            page=1,
            source_sha256=SOURCE_SHA,
        )

    assert str(excinfo.value) == verification.ERROR
