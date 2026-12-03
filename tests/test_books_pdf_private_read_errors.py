"""Verify that private filesystem failures do not leak local filenames."""

from __future__ import annotations

import errno
import json
import os
import traceback
from pathlib import Path

import pytest
from test_books_pdf_acquisition import CANDIDATE, RAW

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapters as pdf

PRIVATE_FILENAME = "synthetic-private-title-not-for-logs.pdf"


def rendered_traceback(error: BaseException) -> str:
    return "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )


def test_pdf_read_permission_error_is_sanitized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / PRIVATE_FILENAME
    path.write_bytes(RAW)

    def fail_read(descriptor: int, count: int) -> bytes:
        raise PermissionError(
            errno.EACCES,
            "synthetic permission denied",
            str(path),
        )

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", fail_read)

        with pytest.raises(
            pdf_acquisition.PrivatePDFAcquisitionError,
            match=r"private PDF could not be read",
        ) as captured:
            pdf_acquisition._read_verified_pdf(
                path,
                CANDIDATE,
            )

    rendered = rendered_traceback(captured.value)

    assert PRIVATE_FILENAME not in rendered
    assert str(path) not in rendered
    assert "synthetic permission denied" not in rendered
    assert captured.value.__suppress_context__


def test_pdf_filesystem_inspection_error_is_sanitized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / PRIVATE_FILENAME
    path.write_bytes(RAW)

    def fail_inspection(descriptor: int) -> os.stat_result:
        raise OSError(
            errno.EIO,
            "synthetic inspection failure",
            str(path),
        )

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", fail_inspection)

        with pytest.raises(
            pdf_acquisition.PrivatePDFAcquisitionError,
            match=r"private PDF could not be read",
        ) as captured:
            pdf_acquisition._read_verified_pdf(
                path,
                CANDIDATE,
            )

    rendered = rendered_traceback(captured.value)

    assert PRIVATE_FILENAME not in rendered
    assert "synthetic inspection failure" not in rendered
    assert captured.value.__suppress_context__


def test_verified_pdf_read_preserves_exact_bytes(
    tmp_path: Path,
) -> None:
    path = tmp_path / PRIVATE_FILENAME
    path.write_bytes(RAW)

    assert (
        pdf_acquisition._read_verified_pdf(
            path,
            CANDIDATE,
        )
        == RAW
    )


def test_missing_pdf_error_does_not_contain_filename(
    tmp_path: Path,
) -> None:
    path = tmp_path / PRIVATE_FILENAME

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"private PDF could not be read",
    ) as captured:
        pdf_acquisition._read_verified_pdf(
            path,
            CANDIDATE,
        )

    assert PRIVATE_FILENAME not in rendered_traceback(captured.value)


def test_missing_resolution_traceback_is_sanitized(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-private-resolutions.json"

    with pytest.raises(
        pdf.ExtractionError,
        match=r"private hyphen resolution file cannot be read",
    ) as captured:
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=CANDIDATE.expected_sha256,
        )

    rendered = rendered_traceback(captured.value)

    assert str(path) not in rendered
    assert path.name not in rendered
    assert captured.value.__cause__ is None
    assert captured.value.__context__ is None


@pytest.mark.skipif(
    not hasattr(os, "O_NONBLOCK") or not hasattr(os, "O_NOFOLLOW"),
    reason="POSIX secure descriptor-open flags are unavailable",
)
def test_resolution_inspection_failure_is_sanitized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-private-resolutions.json"

    def fail_open(source: Path, flags: int) -> int:
        raise PermissionError(
            errno.EACCES,
            "synthetic inspection failure",
            str(source),
        )

    monkeypatch.setattr(os, "open", fail_open)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"private hyphen resolution file cannot be read",
    ) as captured:
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=CANDIDATE.expected_sha256,
        )

    rendered = rendered_traceback(captured.value)

    assert str(path) not in rendered
    assert "synthetic inspection failure" not in rendered
    assert captured.value.__cause__ is None
    assert captured.value.__context__ is None


def test_valid_private_resolution_read_is_unchanged(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-private-resolutions.json"

    path.write_text(
        json.dumps(
            {
                "schema": pdf.RESOLUTION_SCHEMA,
                "source_sha256": CANDIDATE.expected_sha256,
                "prefixes": ["self"],
                "resolutions": {
                    "selftesting": "restore_hyphen",
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = pdf.load_hyphen_resolutions(
        path,
        source_sha256=CANDIDATE.expected_sha256,
    )

    assert loaded.source_sha256 == CANDIDATE.expected_sha256

    assert dict(loaded.resolutions) == {
        "selftesting": "restore_hyphen",
    }
