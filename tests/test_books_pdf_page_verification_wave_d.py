"""Offline synthetic regressions for warned-page verification."""

from __future__ import annotations

import hashlib
import subprocess
from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from clipper.books import pdf_page_verification as verification

SOURCE_SHA = "a" * 64
PRIMARY_VERSION = "1.26.7"
SECONDARY_VERSION = "6.1.3"


def _page(text: str = "All-American blue stones.") -> dict[str, object]:
    bbox = (60.0, 70.0, 260.0, 84.4)

    return {
        "width": 600.0,
        "height": 800.0,
        "blocks": [
            {
                "type": 0,
                "lines": [
                    {
                        "bbox": bbox,
                        "dir": (1.0, 0.0),
                        "wmode": 0,
                        "spans": [
                            {
                                "text": text,
                                "font": "Synthetic",
                                "size": 14.4,
                                "flags": 0,
                                "bbox": bbox,
                            }
                        ],
                    }
                ],
            }
        ],
    }


def _secondary(text: str) -> verification.SecondaryWords:
    return verification.SecondaryWords(
        version=SECONDARY_VERSION,
        words=verification.word_sequence(text),
    )


def _verify(
    *,
    primary: dict[str, object] | None = None,
    repeated: dict[str, object] | None = None,
    normalized_text: str = "All-American blue stones.",
    secondary_text: str = "All-\nAmerican blue stones.",
) -> verification.PageVerification:
    original = _page() if primary is None else primary
    second = deepcopy(original) if repeated is None else repeated

    return verification.verify_page(
        page=1,
        source_sha256=SOURCE_SHA,
        primary=original,
        repeated=second,
        normalized_text=normalized_text,
        primary_version=PRIMARY_VERSION,
        secondary=lambda: _secondary(secondary_text),
    )


def test_complete_primary_snapshots_compare_identically() -> None:
    primary = _page()
    repeated = deepcopy(primary)

    assert primary is not repeated

    assert verification.snapshot_bytes(primary) == verification.snapshot_bytes(repeated)


def test_snapshot_key_order_is_canonical() -> None:
    first = {"height": 800.0, "width": 600.0}
    second = {"width": 600.0, "height": 800.0}

    assert verification.snapshot_bytes(first) == verification.snapshot_bytes(second)


def test_snapshot_preserves_value_types() -> None:
    assert verification.snapshot_bytes({"value": b"abc"}) != verification.snapshot_bytes(
        {"value": "616263"}
    )

    assert verification.snapshot_bytes({"value": [1, 2]}) != verification.snapshot_bytes(
        {"value": (1, 2)}
    )

    assert verification.snapshot_bytes({"value": 1}) != verification.snapshot_bytes({"value": 1.0})


def test_snapshot_preserves_binary_image_evidence() -> None:
    first = {
        "blocks": [
            {
                "type": 1,
                "image": b"synthetic-image-a",
            }
        ]
    }

    second = {
        "blocks": [
            {
                "type": 1,
                "image": b"synthetic-image-b",
            }
        ]
    }

    assert verification.snapshot_bytes(first) != verification.snapshot_bytes(second)


def test_snapshot_preserves_exact_float_geometry() -> None:
    first = {"bbox": (60.0, 70.0, 260.0, 84.4)}
    second = {"bbox": (60.0, 70.0, 260.001, 84.4)}

    assert verification.snapshot_bytes(first) != verification.snapshot_bytes(second)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_snapshot_geometry_is_rejected(value: float) -> None:
    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        verification.snapshot_bytes({"value": value})


def test_nondeterministic_geometry_fails_even_when_words_agree() -> None:
    primary = _page()
    repeated = {**primary, "width": 601.0}

    with pytest.raises(verification.VerificationFailure) as excinfo:
        _verify(
            primary=primary,
            repeated=repeated,
        )

    assert str(excinfo.value) == verification.ERROR


def test_nondeterministic_text_fails_even_when_normalization_agrees() -> None:
    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        _verify(
            primary=_page("All-American blue stones."),
            repeated=_page("all American blue stones."),
        )


# Unicode hygiene.


@pytest.mark.parametrize(
    "character",
    [
        "\ufffd",
        "\ud800",
        "\udfff",
        "\x00",
        "\x01",
        "\x7f",
        "\u0085",
        "\u00ad",
        "\u200c",
        "\u200d",
        "\u202e",
        "\u2060",
        "\ufeff",
        "\U000e0061",
    ],
)
def test_prohibited_unicode_character_fails_hygiene(
    character: str,
) -> None:
    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.word_sequence("Synthetic prefix" + character + "suffix")

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_ordinary_whitespace_is_permitted() -> None:
    assert verification.word_sequence(
        "Blue\tstones\r\nremain visible."
    ) == verification.word_sequence("Blue stones remain visible.")


# Rename to reflect canonical-equivalence verification.


def test_combining_marks_are_canonically_normalized() -> None:
    decomposed = verification.word_sequence("A cafe\u0301 beside the river.")

    composed = verification.word_sequence("A caf\u00e9 beside the river.")

    assert decomposed == composed


def test_raw_span_hygiene_precedes_normalized_word_comparison() -> None:
    original = "All-American blue stones.\u202e"

    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        _verify(
            primary=_page(original),
            normalized_text="All-American blue stones.",
        )


def test_secondary_text_must_also_pass_hygiene() -> None:
    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        _verify(secondary_text="All-American blue\u200dstones.")


# Conservative ordered-word agreement.


@pytest.mark.parametrize(
    ("primary", "secondary"),
    [
        ("All-American", "All-\nAmerican"),
        ("ALL-AMERICAN", "ALL-\nAMERICAN"),
        ("Blue stones.", "Blue stones."),
        ("Blue, stones", "Blue, stones"),
        ("A cafe\u0301", "A café"),
        ("Blue\u00a0stones", "Blue stones"),
    ],
)
def test_permitted_normalization_differences(
    primary: str,
    secondary: str,
) -> None:
    assert verification.word_sequence(primary) == (verification.word_sequence(secondary))


@pytest.mark.parametrize(
    ("primary", "secondary"),
    [
        ("all-American", "allAmerican"),
        ("international", "inter-national"),
        ("blue stones", "stones blue"),
        ("blue stones", "blue"),
        ("blue stones", "blue extra stones"),
        ("blue stones", "blue stone"),
        ("a+b", "a-b"),
        ("value 123", "value 124"),
    ],
)
def test_non_tokenization_differences_are_not_tolerated(
    primary: str,
    secondary: str,
) -> None:
    assert verification.word_sequence(primary) != verification.word_sequence(secondary)


@pytest.mark.parametrize(
    "text",
    ["", " \t\n", ".,!?", "\u0301", "+", "$"],
)
def test_inconclusive_word_sequence_fails_closed(text: str) -> None:
    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        verification.word_sequence(text)


def test_independent_engine_word_reordering_fails() -> None:
    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        _verify(
            secondary_text="blue stones all American",
        )


def test_primary_normalized_order_must_match_raw_order() -> None:
    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        _verify(
            normalized_text="Blue stones all-American.",
            secondary_text="Blue stones all-American.",
        )


# Verification receipt integrity.


def test_all_checks_pass_and_receipt_contains_only_metadata() -> None:
    receipt = _verify()

    assert receipt.page == 1
    assert receipt.source_sha256 == SOURCE_SHA

    assert receipt.primary_engine == "pymupdf"
    assert receipt.primary_version == PRIMARY_VERSION

    assert receipt.secondary_engine == "pypdf"
    assert receipt.secondary_version == SECONDARY_VERSION

    assert receipt.checks == verification.CHECKS
    assert receipt.normalization_policy == verification.POLICY

    assert receipt.primary_words == receipt.secondary_words
    assert receipt.primary_words.word_count == 3

    assert (
        receipt.snapshot_sha256 == hashlib.sha256(verification.snapshot_bytes(_page())).hexdigest()
    )

    serialized = repr(asdict(receipt))

    assert "All-American blue stones." not in serialized
    assert "All-\nAmerican blue stones." not in serialized


def test_receipt_cannot_be_reused_for_another_page() -> None:
    receipt = _verify()

    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        verification.validate_record(
            receipt,
            page=2,
            source_sha256=SOURCE_SHA,
        )


def test_receipt_cannot_be_reused_for_another_source() -> None:
    receipt = _verify()

    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        verification.validate_record(
            receipt,
            page=1,
            source_sha256="b" * 64,
        )


def test_receipt_cannot_authorize_changed_primary_snapshot() -> None:
    receipt = _verify()

    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        verification.validate_page_binding(
            receipt,
            page=1,
            source_sha256=SOURCE_SHA,
            primary={**_page(), "width": 601.0},
            normalized_text="All-American blue stones.",
        )


def test_receipt_cannot_authorize_missing_check() -> None:
    receipt = replace(
        _verify(),
        checks=("text_hygiene",),
    )

    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        verification.validate_record(
            receipt,
            page=1,
            source_sha256=SOURCE_SHA,
        )


@pytest.mark.parametrize(
    "version",
    ["5.9.0", "6.0.0", "6.1.2", "7.0.0", "unknown"],
)
def test_unapproved_secondary_engine_version_is_rejected(
    version: str,
) -> None:
    receipt = replace(
        _verify(),
        secondary_version=version,
    )

    with pytest.raises(
        verification.VerificationFailure,
        match=verification.ERROR,
    ):
        verification.validate_record(
            receipt,
            page=1,
            source_sha256=SOURCE_SHA,
        )


# Isolated worker failure boundaries.


@pytest.mark.parametrize(
    ("returncode", "output"),
    [
        (1, b""),
        (1, b"synthetic-private-parser-output"),
        (0, b""),
        (0, b"{malformed"),
        (0, b'{"unexpected":"synthetic-private-value"}'),
    ],
)
def test_failed_or_malformed_worker_result_is_sanitized(
    returncode: int,
    output: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def exchange(
        command: list[str],
        raw: bytes,
    ) -> bytes:
        if returncode != 0:
            raise subprocess.CalledProcessError(
                returncode,
                command,
                output=output,
            )

        return output

    monkeypatch.setattr(
        verification,
        "_exchange_worker_bytes",
        exchange,
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            b"%PDF-synthetic",
            page=1,
            expected_pages=1,
        )

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None

    assert "synthetic-private" not in str(excinfo.value)


def test_worker_timeout_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def exchange(
        command: list[str],
        raw: bytes,
    ) -> bytes:
        raise subprocess.TimeoutExpired(
            cmd=["synthetic-private-path"],
            timeout=1,
            output=b"synthetic-private-payload",
        )

    monkeypatch.setattr(
        verification,
        "_exchange_worker_bytes",
        exchange,
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            b"%PDF-synthetic",
            page=1,
            expected_pages=1,
        )

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_missing_independent_engine_cannot_skip_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_command = verification._worker_command

    def without_site_packages(
        page: int,
        expected_pages: int,
    ) -> list[str]:
        command = original_command(
            page,
            expected_pages,
        )

        return [
            command[0],
            "-S",
            *command[1:],
        ]

    monkeypatch.setattr(
        verification,
        "_worker_command",
        without_site_packages,
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            b"%PDF-synthetic",
            page=1,
            expected_pages=1,
        )

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_actual_engines_agree_on_synthetic_pdf() -> None:
    pymupdf = pytest.importorskip("pymupdf")

    pypdf = pytest.importorskip(
        "pypdf",
        minversion="6.1.3",
    )

    assert verification._secondary_version_valid(pypdf.__version__)

    text = "All-American blue stones."

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72.0, 72.0), text)
        raw = document.tobytes()

    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE

    with pymupdf.open(
        stream=raw,
        filetype="pdf",
    ) as first:
        primary = first[0].get_text(
            "dict",
            sort=False,
            flags=flags,
        )

    with pymupdf.open(
        stream=raw,
        filetype="pdf",
    ) as second:
        repeated = second[0].get_text(
            "dict",
            sort=False,
            flags=flags,
        )

    receipt = verification.verify_page(
        page=1,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        primary=primary,
        repeated=repeated,
        normalized_text=text,
        primary_version=pymupdf.VersionBind,
        secondary=lambda: verification.read_secondary_words(
            raw,
            page=1,
            expected_pages=1,
        ),
    )

    assert receipt.primary_words == receipt.secondary_words
    assert receipt.primary_words.word_count == 3
    assert receipt.secondary_version == pypdf.__version__
