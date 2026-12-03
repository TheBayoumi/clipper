"""Regression tests for secure private PDF snapshot acquisition."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
import subprocess
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import pytest
from test_books_pdf_acquisition import CANDIDATE, RAW

from clipper.books import pdf_acquisition as acquisition

SECURE_OPEN_AVAILABLE = hasattr(os, "O_NONBLOCK") and hasattr(os, "O_NOFOLLOW")

requires_secure_open = pytest.mark.skipif(
    not SECURE_OPEN_AVAILABLE,
    reason="POSIX secure descriptor-open flags are unavailable",
)


def rendered_traceback(error: BaseException) -> str:
    return "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )


@pytest.fixture
def private_source(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic-private-source.pdf"
    path.write_bytes(RAW)
    return path


@requires_secure_open
def test_regular_file_preserves_exact_verified_bytes(
    private_source: Path,
) -> None:
    assert (
        acquisition._read_verified_pdf(
            private_source,
            CANDIDATE,
        )
        == RAW
    )


@requires_secure_open
def test_source_is_opened_once_with_required_flags(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_open = os.open
    observed: list[int] = []

    def tracked_open(source: Path, flags: int) -> int:
        observed.append(flags)
        return original_open(source, flags)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", tracked_open)

        result = acquisition._read_verified_pdf(
            private_source,
            CANDIDATE,
        )

    assert result == RAW
    assert len(observed) == 1
    assert observed[0] & os.O_NONBLOCK
    assert observed[0] & os.O_NOFOLLOW
    assert observed[0] & os.O_ACCMODE == os.O_RDONLY


@requires_secure_open
def test_source_read_does_not_reopen_replaced_path(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_fstat = os.fstat
    replacement = private_source.with_suffix(".replacement")

    replacement.write_bytes(b"x" * len(RAW))

    def replace_after_open(descriptor: int) -> os.stat_result:
        metadata = original_fstat(descriptor)

        replacement.replace(private_source)

        return metadata

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", replace_after_open)

        observed = acquisition._read_verified_pdf(
            private_source,
            CANDIDATE,
        )

    # The verified descriptor still addresses the original snapshot.
    assert observed == RAW
    assert private_source.read_bytes() != RAW


@requires_secure_open
def test_symlink_source_is_rejected_without_path_leak(
    private_source: Path,
    tmp_path: Path,
) -> None:
    linked = tmp_path / "synthetic-private-link.pdf"
    linked.symlink_to(private_source)

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match=r"private PDF could not be read",
    ) as captured:
        acquisition._read_verified_pdf(linked, CANDIDATE)

    rendered = rendered_traceback(captured.value)

    assert linked.name not in rendered
    assert str(linked) not in rendered
    assert str(private_source) not in rendered


@requires_secure_open
def test_dangling_source_symlink_is_rejected(
    tmp_path: Path,
) -> None:
    linked = tmp_path / "dangling.pdf"
    linked.symlink_to(tmp_path / "missing.pdf")

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match=r"private PDF could not be read",
    ):
        acquisition._read_verified_pdf(linked, CANDIDATE)


@requires_secure_open
def test_directory_source_is_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match=r"regular local file",
    ):
        acquisition._read_verified_pdf(tmp_path, CANDIDATE)


@requires_secure_open
@pytest.mark.skipif(
    not hasattr(os, "mkfifo"),
    reason="filesystem FIFO creation is unavailable",
)
def test_fifo_source_without_writer_does_not_block(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic-private-fifo.pdf"
    os.mkfifo(path, mode=0o600)

    program = """
import sys
from pathlib import Path
from clipper.books import pdf_acquisition as acquisition

candidate = acquisition.PrivatePDFCandidate(
    book_id="synthetic-book",
    title="Synthetic Book",
    author="Synthetic Author",
    edition_identity="synthetic-edition",
    expected_sha256="a" * 64,
    expected_bytes=100,
    expected_pages=1,
)

try:
    acquisition._read_verified_pdf(Path(sys.argv[1]), candidate)
except acquisition.PrivatePDFAcquisitionError as error:
    if str(error) != "private PDF must be a regular local file":
        raise SystemExit(2)
    print("REJECTED_NONREGULAR")
else:
    raise SystemExit(3)
"""

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            program,
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == "REJECTED_NONREGULAR"
    assert path.name not in result.stderr


@requires_secure_open
def test_fifo_swapped_in_at_open_boundary_cannot_block(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("filesystem FIFO creation is unavailable")

    original_open = os.open
    observed: list[int] = []

    def swap_before_open(source: Path, flags: int) -> int:
        observed.append(flags)

        # Assert the safeguard before creating a potentially blocking
        # fixture, so this test cannot hang if the flag is removed.
        assert flags & os.O_NONBLOCK

        source.unlink()
        os.mkfifo(source, mode=0o600)

        return original_open(source, flags)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", swap_before_open)

        with pytest.raises(
            acquisition.PrivatePDFAcquisitionError,
            match=r"regular local file",
        ):
            acquisition._read_verified_pdf(
                private_source,
                CANDIDATE,
            )

    assert len(observed) == 1


@requires_secure_open
def test_wrong_initial_size_is_rejected_before_read(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_source.write_bytes(RAW + b"x")

    def unexpected_read(descriptor: int, count: int) -> bytes:
        pytest.fail("incorrect-size source must not be read")

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", unexpected_read)

        with pytest.raises(
            acquisition.PrivatePDFAcquisitionError,
            match=r"byte count mismatch",
        ):
            acquisition._read_verified_pdf(
                private_source,
                CANDIDATE,
            )


@requires_secure_open
def test_source_growth_after_fstat_remains_bounded(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_fstat = os.fstat
    original_read = os.read
    total_read = 0

    def grow_after_stat(descriptor: int) -> os.stat_result:
        metadata = original_fstat(descriptor)

        with private_source.open("ab") as handle:
            handle.write(b"x" * 100)

        return metadata

    def tracked_read(descriptor: int, count: int) -> bytes:
        nonlocal total_read

        result = original_read(descriptor, count)
        total_read += len(result)

        return result

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", grow_after_stat)
        patch.setattr(os, "read", tracked_read)

        with pytest.raises(
            acquisition.PrivatePDFAcquisitionError,
            match=r"byte count mismatch",
        ):
            acquisition._read_verified_pdf(
                private_source,
                CANDIDATE,
            )

    assert total_read == CANDIDATE.expected_bytes + 1


@requires_secure_open
def test_source_truncation_after_fstat_is_rejected(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_fstat = os.fstat

    def truncate_after_stat(descriptor: int) -> os.stat_result:
        metadata = original_fstat(descriptor)

        private_source.write_bytes(RAW[:-1])

        return metadata

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", truncate_after_stat)

        with pytest.raises(
            acquisition.PrivatePDFAcquisitionError,
            match=r"byte count mismatch",
        ):
            acquisition._read_verified_pdf(
                private_source,
                CANDIDATE,
            )


@requires_secure_open
def test_short_reads_preserve_exact_snapshot(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_read = os.read

    def short_read(descriptor: int, count: int) -> bytes:
        return original_read(
            descriptor,
            min(count, 7),
        )

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", short_read)

        result = acquisition._read_verified_pdf(
            private_source,
            CANDIDATE,
        )

    assert result == RAW


@requires_secure_open
def test_equal_length_content_substitution_fails_hash_verification(
    private_source: Path,
) -> None:
    private_source.write_bytes(RAW[:-1] + b"x")

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match=r"SHA-256 mismatch",
    ):
        acquisition._read_verified_pdf(
            private_source,
            CANDIDATE,
        )


@requires_secure_open
def test_matching_hash_does_not_bypass_pdf_signature(
    private_source: Path,
) -> None:
    raw = b"synthetic non-PDF fixture"
    private_source.write_bytes(raw)

    candidate = replace(
        CANDIDATE,
        expected_sha256=hashlib.sha256(raw).hexdigest(),
        expected_bytes=len(raw),
    )

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match=r"magic bytes",
    ):
        acquisition._read_verified_pdf(
            private_source,
            candidate,
        )


@requires_secure_open
def test_open_failure_is_sanitized(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_open(source: Path, flags: int) -> int:
        raise PermissionError(
            errno.EACCES,
            "synthetic open failure",
            str(source),
        )

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", fail_open)

        with pytest.raises(
            acquisition.PrivatePDFAcquisitionError,
            match=r"private PDF could not be read",
        ) as captured:
            acquisition._read_verified_pdf(
                private_source,
                CANDIDATE,
            )

    rendered = rendered_traceback(captured.value)

    assert str(private_source) not in rendered
    assert "synthetic open failure" not in rendered
    assert captured.value.__suppress_context__


@requires_secure_open
def test_fstat_failure_closes_descriptor(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_close = os.close
    closed: list[int] = []

    def fail_stat(descriptor: int) -> os.stat_result:
        raise OSError(
            errno.EIO,
            "synthetic stat failure",
            str(private_source),
        )

    def tracked_close(descriptor: int) -> None:
        closed.append(descriptor)
        original_close(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", fail_stat)
        patch.setattr(os, "close", tracked_close)

        with pytest.raises(
            acquisition.PrivatePDFAcquisitionError,
            match=r"private PDF could not be read",
        ) as captured:
            acquisition._read_verified_pdf(
                private_source,
                CANDIDATE,
            )

    assert len(closed) == 1
    assert str(private_source) not in rendered_traceback(captured.value)


@requires_secure_open
@pytest.mark.parametrize(
    "error_number",
    [errno.EIO, errno.EAGAIN, errno.EACCES],
)
def test_read_failure_closes_descriptor_without_path_leak(
    error_number: int,
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_close = os.close
    closed: list[int] = []

    def fail_read(descriptor: int, count: int) -> bytes:
        raise OSError(
            error_number,
            "synthetic descriptor read failure",
            str(private_source),
        )

    def tracked_close(descriptor: int) -> None:
        closed.append(descriptor)
        original_close(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", fail_read)
        patch.setattr(os, "close", tracked_close)

        with pytest.raises(
            acquisition.PrivatePDFAcquisitionError,
            match=r"private PDF could not be read",
        ) as captured:
            acquisition._read_verified_pdf(
                private_source,
                CANDIDATE,
            )

    assert len(closed) == 1

    rendered = rendered_traceback(captured.value)

    assert str(private_source) not in rendered
    assert "synthetic descriptor read failure" not in rendered


@requires_secure_open
def test_nonregular_descriptor_is_rejected(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_fstat = os.fstat

    def nonregular_stat(descriptor: int) -> os.stat_result:
        metadata = original_fstat(descriptor)
        values = list(metadata)
        values[0] = stat.S_IFCHR | 0o600

        return os.stat_result(values)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", nonregular_stat)

        with pytest.raises(
            acquisition.PrivatePDFAcquisitionError,
            match=r"regular local file",
        ):
            acquisition._read_verified_pdf(
                private_source,
                CANDIDATE,
            )


@requires_secure_open
def test_successful_snapshot_closes_descriptor(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_close = os.close
    closed: list[int] = []

    def tracked_close(descriptor: int) -> None:
        closed.append(descriptor)
        original_close(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(os, "close", tracked_close)

        observed = acquisition._read_verified_pdf(
            private_source,
            CANDIDATE,
        )

    assert observed == RAW
    assert len(closed) == 1


@requires_secure_open
def test_close_failure_is_sanitized(
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_close = os.close

    def fail_close(descriptor: int) -> None:
        original_close(descriptor)

        raise OSError(
            errno.EIO,
            "synthetic close failure",
            str(private_source),
        )

    with monkeypatch.context() as patch:
        patch.setattr(os, "close", fail_close)

        with pytest.raises(
            acquisition.PrivatePDFAcquisitionError,
            match=r"private PDF could not be closed",
        ) as captured:
            acquisition._read_verified_pdf(
                private_source,
                CANDIDATE,
            )

    rendered = rendered_traceback(captured.value)

    assert str(private_source) not in rendered
    assert "synthetic close failure" not in rendered


@requires_secure_open
@pytest.mark.parametrize(
    "missing_flag",
    ["O_NONBLOCK", "O_NOFOLLOW"],
)
def test_missing_secure_open_flag_fails_closed(
    missing_flag: str,
    private_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as patch:
        patch.delattr(os, missing_flag)

        with pytest.raises(
            acquisition.PrivatePDFAcquisitionError,
            match=r"secure file opening is unsupported",
        ):
            acquisition._read_verified_pdf(
                private_source,
                CANDIDATE,
            )
