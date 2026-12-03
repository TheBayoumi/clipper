"""Regression tests for private resolution parser traceback confidentiality."""

from __future__ import annotations

import json
import traceback
from pathlib import Path

import pytest

from clipper.books import pdf_chapters as pdf

SOURCE_SHA = "a" * 64


def rendered_traceback(error: BaseException) -> str:
    return "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )


@pytest.mark.parametrize(
    "raw",
    [
        b"\xff",
        b'{"synthetic-private-key":"\xfe"}',
        b'{"synthetic-private-key":"\xc3"}',
        b'{"synthetic-private-key":',
        b'{"synthetic-private-key" "value"}',
        b'{"synthetic-private-key":"value",}',
        (b'{"synthetic-private-key":1,"synthetic-private-key":2}'),
        (b'{"resolutions":{"synthetic-private-token":1,"synthetic-private-token":2}}'),
        b"[" * 10_000 + b"]" * 10_000,
    ],
    ids=[
        "invalid-utf8",
        "invalid-byte-inside-value",
        "incomplete-multibyte-sequence",
        "incomplete-json",
        "missing-colon",
        "trailing-comma",
        "duplicate-top-level-key",
        "duplicate-nested-key",
        "excessive-nesting",
    ],
)
def test_direct_parser_hides_private_decoder_and_json_causes(
    raw: bytes,
) -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"invalid hyphen resolution JSON",
    ) as captured:
        pdf.parse_hyphen_resolutions(
            raw,
            source_sha256=SOURCE_SHA,
        )

    error = captured.value
    rendered = rendered_traceback(error)

    assert str(error) == "invalid hyphen resolution JSON"
    assert error.__cause__ is None
    assert error.__context__ is None
    assert error.__cause__ is None

    assert "UnicodeDecodeError" not in rendered
    assert "JSONDecodeError" not in rendered
    assert "RecursionError" not in rendered

    assert "synthetic-private-key" not in rendered
    assert "synthetic-private-token" not in rendered

    assert "invalid start byte" not in rendered
    assert "invalid continuation byte" not in rendered
    assert "unexpected end of data" not in rendered
    assert "0xff" not in rendered
    assert "0xfe" not in rendered
    assert "0xc3" not in rendered
    assert "position " not in rendered
    assert "duplicate hyphen resolution JSON key" not in rendered


@pytest.mark.parametrize(
    "raw",
    [
        b"\xff",
        b'{"synthetic-private-token":"\xfe"}',
        (b'{"synthetic-private-token":1,"synthetic-private-token":2}'),
        b'{"synthetic-private-token":',
    ],
)
def test_file_loader_hides_private_filename_and_parser_input(
    raw: bytes,
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-private-source-title.json"
    path.write_bytes(raw)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"invalid hyphen resolution JSON",
    ) as captured:
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )

    rendered = rendered_traceback(captured.value)

    assert path.name not in rendered
    assert str(path) not in rendered

    assert "synthetic-private-token" not in rendered
    assert "UnicodeDecodeError" not in rendered
    assert "JSONDecodeError" not in rendered
    assert "0xff" not in rendered
    assert "0xfe" not in rendered
    assert "position " not in rendered

    assert captured.value.__cause__ is None
    assert captured.value.__cause__ is None
    assert captured.value.__context__ is None


def test_duplicate_key_handler_itself_does_not_disclose_key_text() -> None:
    private_key = "synthetic-private-duplicate-key"

    with pytest.raises(
        pdf.ExtractionError,
        match=r"duplicate hyphen resolution JSON key",
    ) as captured:
        pdf._unique_object(
            [
                (private_key, 1),
                (private_key, 2),
            ]
        )

    assert private_key not in str(captured.value)
    assert private_key not in rendered_traceback(captured.value)


def test_valid_duplicate_handler_preserves_object_values() -> None:
    result = pdf._unique_object(
        [
            ("schema", "synthetic"),
            ("resolutions", {"example": "keep_joined"}),
        ]
    )

    assert result == {
        "schema": "synthetic",
        "resolutions": {"example": "keep_joined"},
    }


def valid_payload() -> bytes:
    return json.dumps(
        {
            "schema": pdf.RESOLUTION_SCHEMA,
            "source_sha256": SOURCE_SHA,
            "prefixes": ["self"],
            "resolutions": {
                "selftesting": "restore_hyphen",
                "selfte\u0301sting": "keep_joined",
            },
        },
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")


def test_valid_file_loading_matches_direct_parsing(
    tmp_path: Path,
) -> None:
    raw = valid_payload()

    path = tmp_path / "synthetic-resolutions.json"
    path.write_bytes(raw)

    expected = pdf.parse_hyphen_resolutions(
        raw,
        source_sha256=SOURCE_SHA,
    )

    actual = pdf.load_hyphen_resolutions(
        path,
        source_sha256=SOURCE_SHA,
    )

    assert actual == expected
    assert actual.fingerprint == expected.fingerprint


def test_valid_decoder_returns_unmodified_json_object() -> None:
    raw = b'{"synthetic":["first","second"]}'

    assert pdf._decode_private_resolution_json(raw) == {"synthetic": ["first", "second"]}


def test_source_binding_error_retains_typed_fixed_message(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-private-source-title.json"
    path.write_bytes(valid_payload())

    with pytest.raises(
        pdf.ExtractionError,
        match=r"hyphen resolution source binding mismatch",
    ) as captured:
        pdf.load_hyphen_resolutions(
            path,
            source_sha256="b" * 64,
        )

    rendered = rendered_traceback(captured.value)

    assert path.name not in rendered
    assert str(path) not in rendered
    assert "selftesting" not in rendered
    assert "selfte\u0301sting" not in rendered


def test_invalid_review_token_does_not_disclose_token_text() -> None:
    private_word = "synthetic-private-invalid-token"

    raw = json.dumps(
        {
            "schema": pdf.RESOLUTION_SCHEMA,
            "source_sha256": SOURCE_SHA,
            "prefixes": ["self"],
            "resolutions": {
                private_word: "restore_hyphen",
            },
        }
    ).encode("utf-8")

    with pytest.raises(
        pdf.ExtractionError,
        match=r"invalid reviewed hyphen token",
    ) as captured:
        pdf.parse_hyphen_resolutions(
            raw,
            source_sha256=SOURCE_SHA,
        )

    assert private_word not in rendered_traceback(captured.value)


def test_invalid_decision_does_not_disclose_decision_value() -> None:
    private_decision = "synthetic-private-invalid-decision"

    raw = json.dumps(
        {
            "schema": pdf.RESOLUTION_SCHEMA,
            "source_sha256": SOURCE_SHA,
            "prefixes": ["self"],
            "resolutions": {
                "selftesting": private_decision,
            },
        }
    ).encode("utf-8")

    with pytest.raises(
        pdf.ExtractionError,
        match=r"invalid reviewed hyphen decision",
    ) as captured:
        pdf.parse_hyphen_resolutions(
            raw,
            source_sha256=SOURCE_SHA,
        )

    assert private_decision not in rendered_traceback(captured.value)


def test_invalid_prefix_does_not_disclose_prefix_text() -> None:
    private_prefix = "SYNTHETIC-PRIVATE-PREFIX"

    raw = json.dumps(
        {
            "schema": pdf.RESOLUTION_SCHEMA,
            "source_sha256": SOURCE_SHA,
            "prefixes": [private_prefix],
            "resolutions": {},
        }
    ).encode("utf-8")

    with pytest.raises(
        pdf.ExtractionError,
        match=r"invalid reviewed hyphen prefixes",
    ) as captured:
        pdf.parse_hyphen_resolutions(
            raw,
            source_sha256=SOURCE_SHA,
        )

    assert private_prefix not in rendered_traceback(captured.value)


def test_empty_file_retains_original_byte_bound_rejection() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"hyphen resolution file exceeds byte bound",
    ):
        pdf.parse_hyphen_resolutions(
            b"",
            source_sha256=SOURCE_SHA,
        )


def test_oversized_payload_rejected_before_decoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pdf,
        "MAX_RESOLUTION_BYTES",
        16,
    )

    def forbidden_decode(raw: bytes) -> object:
        pytest.fail("oversized payload must not reach decoder")

    monkeypatch.setattr(
        pdf,
        "_decode_private_resolution_json",
        forbidden_decode,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"hyphen resolution file exceeds byte bound",
    ):
        pdf.parse_hyphen_resolutions(
            b"x" * 17,
            source_sha256=SOURCE_SHA,
        )
