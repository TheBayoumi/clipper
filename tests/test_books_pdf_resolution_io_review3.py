"""Regression tests for bounded, private resolution-file descriptor reads."""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
from test_books_pdf_chapters import SOURCE_SHA

from clipper.books import pdf_chapters as pdf

_SECURE_OPEN_AVAILABLE = hasattr(os, "O_NONBLOCK") and hasattr(os, "O_NOFOLLOW")

requires_secure_open = pytest.mark.skipif(
    not _SECURE_OPEN_AVAILABLE,
    reason="POSIX secure descriptor-open flags are unavailable",
)


def resolution_bytes() -> bytes:
    return json.dumps(
        {
            "schema": pdf.RESOLUTION_SCHEMA,
            "source_sha256": SOURCE_SHA,
            "prefixes": ["self"],
            "resolutions": {
                "selftesting": "restore_hyphen",
            },
        },
        sort_keys=True,
    ).encode("utf-8")


def render_error(error: BaseException) -> str:
    return "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )


@requires_secure_open
def test_regular_resolution_file_matches_existing_parser(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-resolutions.json"
    raw = resolution_bytes()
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


@requires_secure_open
def test_secure_open_uses_required_descriptor_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-resolutions.json"
    path.write_bytes(resolution_bytes())

    original_open = os.open
    observed_flags: list[int] = []

    def tracked_open(
        source: Path,
        flags: int,
    ) -> int:
        observed_flags.append(flags)
        return original_open(source, flags)

    monkeypatch.setattr(os, "open", tracked_open)

    result = pdf.load_hyphen_resolutions(
        path,
        source_sha256=SOURCE_SHA,
    )

    assert result.source_sha256 == SOURCE_SHA
    assert len(observed_flags) == 1

    flags = observed_flags[0]

    assert flags & os.O_NONBLOCK
    assert flags & os.O_NOFOLLOW
    assert flags & os.O_ACCMODE == os.O_RDONLY


@requires_secure_open
def test_resolution_directory_is_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"must be a regular file",
    ):
        pdf.load_hyphen_resolutions(
            tmp_path,
            source_sha256=SOURCE_SHA,
        )


@requires_secure_open
def test_symlink_is_rejected_without_disclosing_path(
    tmp_path: Path,
) -> None:
    original = tmp_path / "synthetic-resolutions.json"
    original.write_bytes(resolution_bytes())

    linked = tmp_path / "synthetic-private-title-link.json"
    linked.symlink_to(original)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"resolution file is a symlink",
    ) as captured:
        pdf.load_hyphen_resolutions(
            linked,
            source_sha256=SOURCE_SHA,
        )

    rendered = render_error(captured.value)

    assert linked.name not in rendered
    assert str(linked) not in rendered
    assert captured.value.__cause__ is None
    assert captured.value.__context__ is None


@requires_secure_open
def test_dangling_symlink_is_rejected(
    tmp_path: Path,
) -> None:
    linked = tmp_path / "synthetic-dangling-link.json"
    linked.symlink_to(tmp_path / "missing.json")

    with pytest.raises(
        pdf.ExtractionError,
        match=r"resolution file is a symlink",
    ):
        pdf.load_hyphen_resolutions(
            linked,
            source_sha256=SOURCE_SHA,
        )


@requires_secure_open
@pytest.mark.skipif(
    not hasattr(os, "mkfifo"),
    reason="filesystem FIFO creation is unavailable",
)
def test_fifo_without_writer_cannot_block_acquisition(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-private-fifo.json"
    os.mkfifo(path, mode=0o600)

    # Use a bounded child process so removing O_NONBLOCK in a future
    # regression cannot indefinitely hang the pytest worker.
    program = """
import sys
from pathlib import Path
from clipper.books import pdf_chapters as pdf

try:
    pdf.load_hyphen_resolutions(
        Path(sys.argv[1]),
        source_sha256=sys.argv[2],
    )
except pdf.ExtractionError as error:
    if str(error) != "private hyphen resolution must be a regular file":
        raise SystemExit(2)
    print("REJECTED_NONREGULAR")
else:
    raise SystemExit(3)
"""

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            program,
            str(path),
            SOURCE_SHA,
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert completed.returncode == 0
    assert completed.stdout.strip() == "REJECTED_NONREGULAR"
    assert path.name not in completed.stderr
    assert str(path) not in completed.stderr


@requires_secure_open
def test_oversized_regular_file_is_rejected_before_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "oversized.json"
    path.write_bytes(b"x" * 100)

    monkeypatch.setattr(pdf, "MAX_RESOLUTION_BYTES", 32)

    def unexpected_read(descriptor: int, count: int) -> bytes:
        pytest.fail("oversized resolution file must not be read")

    monkeypatch.setattr(os, "read", unexpected_read)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"exceeds byte bound",
    ):
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )


@requires_secure_open
def test_file_growth_after_fstat_remains_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-growing.json"
    path.write_bytes(b"x")

    limit = 32
    monkeypatch.setattr(pdf, "MAX_RESOLUTION_BYTES", limit)

    original_fstat = os.fstat
    original_read = os.read
    requests: list[int] = []

    def grow_after_stat(descriptor: int) -> os.stat_result:
        metadata = original_fstat(descriptor)

        # Simulate growth after the initial descriptor metadata check.
        path.write_bytes(b"x" * 100)

        return metadata

    def tracked_read(descriptor: int, count: int) -> bytes:
        requests.append(count)
        return original_read(descriptor, count)

    monkeypatch.setattr(os, "fstat", grow_after_stat)
    monkeypatch.setattr(os, "read", tracked_read)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"byte bound",
    ):
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )

    assert sum(requests) <= limit + 1


@requires_secure_open
def test_short_descriptor_reads_are_accumulated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-short-reads.json"
    raw = resolution_bytes()
    path.write_bytes(raw)

    original_read = os.read

    def short_read(descriptor: int, count: int) -> bytes:
        return original_read(descriptor, min(count, 7))

    monkeypatch.setattr(os, "read", short_read)

    assert pdf._read_private_resolution_bytes(path) == raw


@requires_secure_open
def test_empty_regular_file_reaches_existing_parser_validation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "empty.json"
    path.write_bytes(b"")

    with pytest.raises(pdf.ExtractionError):
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )


@requires_secure_open
def test_open_failure_does_not_expose_private_filename(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-private-missing-title.json"

    with pytest.raises(
        pdf.ExtractionError,
        match=r"private hyphen resolution file cannot be read",
    ) as captured:
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )

    rendered = render_error(captured.value)

    assert path.name not in rendered
    assert str(path) not in rendered
    assert captured.value.__cause__ is None
    assert captured.value.__context__ is None


@requires_secure_open
def test_fstat_failure_closes_descriptor_and_sanitizes_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-private-stat.json"
    path.write_bytes(resolution_bytes())

    original_open = os.open
    original_fstat = os.fstat
    original_close = os.close
    closed: list[int] = []
    resolution_descriptors: list[int] = []

    def tracked_open(*args: object, **kwargs: object) -> int:
        descriptor = original_open(*args, **kwargs)
        resolution_descriptors.append(descriptor)
        return descriptor

    def fail_fstat(descriptor: int) -> os.stat_result:
        if descriptor in resolution_descriptors:
            raise OSError(
                errno.EIO,
                "synthetic metadata error",
                str(path),
            )
        return original_fstat(descriptor)

    def tracked_close(descriptor: int) -> None:
        closed.append(descriptor)
        original_close(descriptor)

    monkeypatch.setattr(os, "open", tracked_open)
    monkeypatch.setattr(os, "fstat", fail_fstat)
    monkeypatch.setattr(os, "close", tracked_close)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"resolution file cannot be read",
    ) as captured:
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )

    assert resolution_descriptors

    assert len(closed) == 1
    assert closed == resolution_descriptors

    rendered = render_error(captured.value)

    assert path.name not in rendered
    assert "synthetic metadata error" not in rendered


@requires_secure_open
@pytest.mark.parametrize(
    "error_number",
    [errno.EIO, errno.EAGAIN, errno.EACCES],
)
def test_descriptor_read_failure_is_sanitized_and_closed(
    error_number: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-private-read.json"
    path.write_bytes(resolution_bytes())

    original_close = os.close
    closed: list[int] = []

    def fail_read(descriptor: int, count: int) -> bytes:
        raise OSError(
            error_number,
            "synthetic read error",
            str(path),
        )

    def tracked_close(descriptor: int) -> None:
        closed.append(descriptor)
        original_close(descriptor)

    monkeypatch.setattr(os, "read", fail_read)
    monkeypatch.setattr(os, "close", tracked_close)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"resolution file cannot be read",
    ) as captured:
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )

    assert len(closed) == 1

    rendered = render_error(captured.value)

    assert path.name not in rendered
    assert "synthetic read error" not in rendered


@requires_secure_open
def test_descriptor_close_failure_is_sanitized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-private-close.json"
    path.write_bytes(resolution_bytes())

    original_close = os.close

    def fail_close(descriptor: int) -> None:
        # Close the real descriptor first to avoid leaking test resources.
        original_close(descriptor)

        raise OSError(
            errno.EIO,
            "synthetic close error",
            str(path),
        )

    monkeypatch.setattr(os, "close", fail_close)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"resolution file cannot be closed",
    ) as captured:
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )

    rendered = render_error(captured.value)

    assert path.name not in rendered
    assert "synthetic close error" not in rendered


@requires_secure_open
def test_descriptor_metadata_rejects_nonregular_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-not-regular.json"
    path.write_bytes(resolution_bytes())

    original_fstat = os.fstat

    def nonregular_fstat(descriptor: int) -> os.stat_result:
        observed = original_fstat(descriptor)
        values = list(observed)
        values[0] = stat.S_IFCHR | 0o600

        return os.stat_result(values)

    monkeypatch.setattr(os, "fstat", nonregular_fstat)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"must be a regular file",
    ):
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )


@requires_secure_open
def test_successful_read_closes_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-resolutions.json"
    raw = resolution_bytes()
    path.write_bytes(raw)

    original_close = os.close
    closed: list[int] = []

    def tracked_close(descriptor: int) -> None:
        closed.append(descriptor)
        original_close(descriptor)

    monkeypatch.setattr(os, "close", tracked_close)

    assert pdf._read_private_resolution_bytes(path) == raw
    assert len(closed) == 1


@requires_secure_open
@pytest.mark.parametrize(
    "missing_flag",
    ["O_NONBLOCK", "O_NOFOLLOW"],
)
def test_unavailable_secure_open_flags_fail_closed(
    missing_flag: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "synthetic-resolutions.json"
    path.write_bytes(resolution_bytes())

    monkeypatch.delattr(os, missing_flag)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"secure file opening is unsupported",
    ):
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )


@requires_secure_open
def test_secure_read_preserves_source_binding_validation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-resolutions.json"
    path.write_bytes(resolution_bytes())

    with pytest.raises(
        pdf.ExtractionError,
        match=r"source binding",
    ):
        pdf.load_hyphen_resolutions(
            path,
            source_sha256="f" * 64,
        )


@requires_secure_open
def test_secure_read_preserves_schema_validation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-resolutions.json"
    path.write_bytes(b'{"schema":"invalid"}')

    with pytest.raises(pdf.ExtractionError):
        pdf.load_hyphen_resolutions(
            path,
            source_sha256=SOURCE_SHA,
        )
