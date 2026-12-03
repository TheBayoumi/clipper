"""Regression tests for detached private decoder exceptions."""

from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

import pytest

from clipper.books import pdf_chapters as pdf

SOURCE_SHA256 = "a" * 64

requires_secure_open = pytest.mark.skipif(
    not hasattr(os, "O_NONBLOCK") or not hasattr(os, "O_NOFOLLOW"),
    reason="POSIX secure descriptor-open flags are unavailable",
)

INVALID_PAYLOADS = (
    pytest.param(
        b'{"synthetic-private-value":"\xff"}',
        id="invalid-utf8",
    ),
    pytest.param(
        b'{"synthetic-private-value":',
        id="malformed-json",
    ),
    pytest.param(
        (b'{"synthetic-private-value":1,"synthetic-private-value":2}'),
        id="duplicate-key",
    ),
    pytest.param(
        b"[" * 10_000 + b"]" * 10_000,
        id="excessive-nesting",
    ),
)


def _assert_detached_decoder_error(
    error: pdf.ExtractionError,
) -> None:
    assert type(error) is pdf.ExtractionError
    assert str(error) == "invalid hyphen resolution JSON"

    assert error.__cause__ is None
    assert error.__context__ is None

    rendered = "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )

    assert "UnicodeDecodeError" not in rendered
    assert "JSONDecodeError" not in rendered
    assert "RecursionError" not in rendered

    assert "synthetic-private-value" not in rendered
    assert "0xff" not in rendered


@pytest.mark.parametrize("raw", INVALID_PAYLOADS)
def test_decoder_error_contains_no_original_exception_context(
    raw: bytes,
) -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf._decode_private_resolution_json(raw)

    _assert_detached_decoder_error(excinfo.value)


@pytest.mark.parametrize("raw", INVALID_PAYLOADS)
def test_public_resolution_parser_does_not_restore_exception_context(
    raw: bytes,
) -> None:
    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf.parse_hyphen_resolutions(
            raw,
            source_sha256=SOURCE_SHA256,
        )

    _assert_detached_decoder_error(excinfo.value)


@requires_secure_open
@pytest.mark.parametrize("raw", INVALID_PAYLOADS)
def test_file_loader_does_not_restore_decoder_context(
    raw: bytes,
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-private-resolution-file.json"
    path.write_bytes(raw)

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA256,
        )

    _assert_detached_decoder_error(excinfo.value)

    rendered = "".join(
        traceback.format_exception(
            type(excinfo.value),
            excinfo.value,
            excinfo.value.__traceback__,
        )
    )

    assert path.name not in rendered
    assert str(path) not in rendered


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"null", None),
        (b"false", False),
        (b"0", 0),
        (b'""', ""),
        (b"[]", []),
        (b"{}", {}),
        (
            b'{"example":["first","second"]}',
            {"example": ["first", "second"]},
        ),
    ],
)
def test_successful_decoder_retains_json_value_semantics(
    raw: bytes,
    expected: object,
) -> None:
    result = pdf._decode_private_resolution_json(raw)

    assert result == expected
    assert type(result) is type(expected)


def test_valid_resolution_parser_preserves_decisions_and_identity() -> None:
    raw = json.dumps(
        {
            "schema": pdf.RESOLUTION_SCHEMA,
            "source_sha256": SOURCE_SHA256,
            "prefixes": ["self"],
            "resolutions": {
                "selftesting": "restore_hyphen",
                "selftraining": "keep_joined",
            },
        },
        sort_keys=True,
    ).encode("utf-8")

    result = pdf.parse_hyphen_resolutions(
        raw,
        source_sha256=SOURCE_SHA256,
    )

    expected = pdf.HyphenResolutions(
        SOURCE_SHA256,
        ("self",),
        (
            ("selftesting", "restore_hyphen"),
            ("selftraining", "keep_joined"),
        ),
    )

    assert result == expected
    assert result.fingerprint == expected.fingerprint
