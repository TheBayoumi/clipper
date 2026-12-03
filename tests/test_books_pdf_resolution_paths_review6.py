"""Regression tests for private resolution path encoding failures."""

from __future__ import annotations

import errno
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


def _assert_detached_error(
    error: pdf.ExtractionError,
    expected_message: str,
) -> None:
    assert type(error) is pdf.ExtractionError
    assert str(error) == expected_message

    assert error.__cause__ is None
    assert error.__context__ is None

    rendered = "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )

    assert "UnicodeEncodeError" not in rendered
    assert "synthetic-private-path" not in rendered
    assert "embedded null byte" not in rendered


@requires_secure_open
def test_surrogate_path_encoding_failure_is_detached(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-private-path-\ud800.json"

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA256,
        )

    _assert_detached_error(
        excinfo.value,
        "private hyphen resolution file cannot be read",
    )


@requires_secure_open
def test_embedded_nul_path_failure_is_detached(
    tmp_path: Path,
) -> None:
    try:
        path = tmp_path / "synthetic-private-path-\x00.json"
    except ValueError:
        pytest.skip("platform rejects NUL during Path construction")

    with pytest.raises(pdf.ExtractionError) as excinfo:
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA256,
        )

    _assert_detached_error(
        excinfo.value,
        "private hyphen resolution file cannot be read",
    )


@requires_secure_open
def test_injected_unicode_encode_error_cannot_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-private-path.json"

    def fail_open(source: Path, flags: int) -> int:
        private_value = str(source)

        raise UnicodeEncodeError(
            "utf-8",
            private_value,
            0,
            1,
            "synthetic encoder failure",
        )

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", fail_open)

        with pytest.raises(pdf.ExtractionError) as excinfo:
            pdf.load_hyphen_resolutions(
                path,
                source_sha256=SOURCE_SHA256,
            )

    _assert_detached_error(
        excinfo.value,
        "private hyphen resolution file cannot be read",
    )


@requires_secure_open
def test_injected_value_error_cannot_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-private-path.json"

    def fail_open(source: Path, flags: int) -> int:
        raise ValueError(str(source))

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", fail_open)

        with pytest.raises(pdf.ExtractionError) as excinfo:
            pdf.load_hyphen_resolutions(
                path,
                source_sha256=SOURCE_SHA256,
            )

    _assert_detached_error(
        excinfo.value,
        "private hyphen resolution file cannot be read",
    )


@requires_secure_open
@pytest.mark.parametrize(
    ("error_number", "expected_message"),
    [
        (
            errno.ELOOP,
            "hyphen resolution file is a symlink",
        ),
        (
            errno.ENOENT,
            "private hyphen resolution file cannot be read",
        ),
        (
            errno.EACCES,
            "private hyphen resolution file cannot be read",
        ),
    ],
)
def test_existing_open_oserror_messages_are_preserved(
    error_number: int,
    expected_message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-private-path.json"

    def fail_open(source: Path, flags: int) -> int:
        raise OSError(
            error_number,
            "synthetic filesystem failure",
            str(source),
        )

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", fail_open)

        with pytest.raises(pdf.ExtractionError) as excinfo:
            pdf.load_hyphen_resolutions(
                path,
                source_sha256=SOURCE_SHA256,
            )

    _assert_detached_error(
        excinfo.value,
        expected_message,
    )


@requires_secure_open
def test_valid_resolution_file_retains_existing_identity(
    tmp_path: Path,
) -> None:
    raw = json.dumps(
        {
            "schema": pdf.RESOLUTION_SCHEMA,
            "source_sha256": SOURCE_SHA256,
            "prefixes": ["self"],
            "resolutions": {
                "selftesting": "restore_hyphen",
            },
        },
        sort_keys=True,
    ).encode("utf-8")

    path = tmp_path / "synthetic-resolutions.json"
    path.write_bytes(raw)

    expected = pdf.parse_hyphen_resolutions(
        raw,
        source_sha256=SOURCE_SHA256,
    )

    actual = pdf.load_hyphen_resolutions(
        path,
        source_sha256=SOURCE_SHA256,
    )

    assert actual == expected
    assert actual.fingerprint == expected.fingerprint
