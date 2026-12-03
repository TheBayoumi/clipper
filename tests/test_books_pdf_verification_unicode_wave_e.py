"""Regression tests for lossless warned-page Unicode comparison."""

from __future__ import annotations

import json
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
        ("Maße", "Masse"),
        ("maße", "masse"),
        ("Straße", "Strasse"),
        ("ﬁle", "file"),
        ("ﬂower", "flower"),
        ("ſtone", "stone"),  # noqa: RUF001 - deliberate ambiguous-unicode test data
    ],
)
def test_unicode_comparison_preserves_distinct_word_sequences(
    first: str,
    second: str,
) -> None:
    assert first.casefold() == second.casefold()

    assert verification.word_sequence(first) != (verification.word_sequence(second))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("BLUE STONES", "BLUE STONES"),
        ("Maße", "Maße"),
        ("ÉCOLE", "ÉCOLE"),
        ("CAFÉ", "CAFÉ"),
        ("All-American", "All-\nAmerican"),
        ("A CAFE\u0301", "A CAFÉ"),
    ],
)
def test_exact_case_and_token_boundary_differences_remain_accepted(
    first: str,
    second: str,
) -> None:
    assert verification.word_sequence(first) == (verification.word_sequence(second))


def test_case_normalization_does_not_expand_character_sequences() -> None:
    original = "Maße ﬁle İ \u212a"

    assert verification.word_sequence(original) != (verification.word_sequence("masse file i K"))


def test_engine_disagreement_hidden_by_casefold_is_now_fatal() -> None:
    primary = _page("Synthetic Maße sample.")

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.verify_page(
            page=1,
            source_sha256=SOURCE_SHA,
            primary=primary,
            repeated=deepcopy(primary),
            normalized_text="Synthetic Maße sample.",
            primary_version=PRIMARY_VERSION,
            secondary=lambda: verification.SecondaryWords(
                version=SECONDARY_VERSION,
                words=verification.word_sequence("Synthetic Masse sample."),
            ),
        )

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_exact_case_agreement_still_produces_receipt() -> None:
    text = "Synthetic Maße sample."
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


def test_old_casefold_policy_receipt_cannot_be_reused() -> None:
    obsolete = replace(
        _verify(),
        normalization_policy="clipper-pdf-ordered-words-v1",
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.validate_record(
            obsolete,
            page=1,
            source_sha256=SOURCE_SHA,
        )

    assert str(excinfo.value) == verification.ERROR


# R8-4: the old serializer had an astral/surrogate collision.


def test_regression_reproduces_ascii_json_surrogate_collision() -> None:
    scalar = "\U0001f600"
    surrogate_pair = "\ud83d\ude00"

    assert scalar != surrogate_pair

    assert json.dumps(
        scalar,
        ensure_ascii=True,
    ) == json.dumps(
        surrogate_pair,
        ensure_ascii=True,
    )


@pytest.mark.parametrize(
    "surrogate",
    [
        "\ud800",
        "\udbff",
        "\udc00",
        "\udfff",
        "\ud83d\ude00",
    ],
)
def test_snapshot_rejects_surrogates_in_string_values(
    surrogate: str,
) -> None:
    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.snapshot_bytes(
            {
                "metadata": [
                    {
                        "font": "Synthetic" + surrogate,
                    }
                ]
            }
        )

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


@pytest.mark.parametrize(
    "surrogate",
    [
        "\ud800",
        "\udfff",
        "\ud83d\ude00",
    ],
)
def test_snapshot_rejects_surrogates_in_dictionary_keys(
    surrogate: str,
) -> None:
    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.snapshot_bytes(
            {
                "metadata": {
                    surrogate: 1,
                }
            }
        )

    assert str(excinfo.value) == verification.ERROR


def test_snapshot_preserves_valid_supplementary_plane_characters() -> None:
    snapshot = {
        "text": "\U0001f600",
        "\U00010400": "Synthetic metadata.",
    }

    assert verification.snapshot_bytes(snapshot) == (
        verification.snapshot_bytes(deepcopy(snapshot))
    )


def test_valid_snapshot_serialization_remains_byte_identical() -> None:
    snapshot = {
        "text": "Synthetic \U0001f600",
    }

    legacy = json.dumps(
        [
            "dict",
            [
                [
                    "text",
                    ["scalar", "Synthetic \U0001f600"],
                ]
            ],
        ],
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")

    assert verification.snapshot_bytes(snapshot) == legacy


def test_repeat_with_surrogate_pair_cannot_match_clean_first_snapshot() -> None:
    primary = _page()
    primary["metadata"] = "\U0001f600"

    repeated = deepcopy(primary)
    repeated["metadata"] = "\ud83d\ude00"

    secondary_calls: list[bool] = []

    def independent() -> verification.SecondaryWords:
        secondary_calls.append(True)

        return verification.SecondaryWords(
            version=SECONDARY_VERSION,
            words=verification.word_sequence("All-American blue stones."),
        )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.verify_page(
            page=1,
            source_sha256=SOURCE_SHA,
            primary=primary,
            repeated=repeated,
            normalized_text="All-American blue stones.",
            primary_version=PRIMARY_VERSION,
            secondary=independent,
        )

    assert str(excinfo.value) == verification.ERROR

    # F6: rejection remains mandatory, but this scheduled read must run.
    assert secondary_calls == [True]


def test_surrogate_in_first_snapshot_also_rejects() -> None:
    primary = _page()
    primary["metadata"] = "\ud83d\ude00"

    repeated = deepcopy(primary)

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.verify_page(
            page=1,
            source_sha256=SOURCE_SHA,
            primary=primary,
            repeated=repeated,
            normalized_text="All-American blue stones.",
            primary_version=PRIMARY_VERSION,
            secondary=lambda: verification.SecondaryWords(
                version=SECONDARY_VERSION,
                words=verification.word_sequence("All-American blue stones."),
            ),
        )

    assert str(excinfo.value) == verification.ERROR


def test_kelvin_sign_canonical_equivalence_is_preserved() -> None:
    assert verification.word_sequence("\u212a") == (verification.word_sequence("K"))

    assert verification.word_sequence("\u212a") != (verification.word_sequence("k"))
