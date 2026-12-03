"""Regression tests for bounded verifier workers and parser warnings."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any, cast

import pytest

from clipper.books import pdf_page_verification as verification

RAW = b"%PDF-synthetic"
MATCHING_TEXT = "All-American blue stones."

requires_posix_pipes = pytest.mark.skipif(
    sys.platform not in {"linux", "win32"},
    reason="worker transport is supported on Linux and Windows",
)


def _assert_fixed_error(error: BaseException) -> None:
    assert str(error) == verification.ERROR
    assert error.__cause__ is None
    assert error.__context__ is None


@pytest.fixture
def observed_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[subprocess.Popen[bytes]]]:
    """Observe actual worker processes without replacing their pipe behavior."""
    processes: list[subprocess.Popen[bytes]] = []
    original = subprocess.Popen

    def start(
        *args: Any,
        **kwargs: Any,
    ) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = original(
            *args,
            **kwargs,
        )
        processes.append(process)
        return process

    monkeypatch.setattr(
        verification.subprocess,
        "Popen",
        start,
    )

    try:
        yield processes

    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()

            process.wait(timeout=5.0)


def _install_worker(
    monkeypatch: pytest.MonkeyPatch,
    script: str,
) -> None:
    def command(
        page: int,
        expected_pages: int,
    ) -> list[str]:
        return [
            sys.executable,
            "-I",
            "-c",
            script,
            str(page),
            str(expected_pages),
        ]

    monkeypatch.setattr(
        verification,
        "_worker_command",
        command,
    )


def _matching_reply() -> bytes:
    words = verification.word_sequence(MATCHING_TEXT)

    return json.dumps(
        {
            "version": "6.1.3",
            "sha256": words.sha256,
            "word_count": words.word_count,
            "token_count": words.token_count,
        },
        separators=(",", ":"),
    ).encode("ascii")


@requires_posix_pipes
def test_exact_reply_limit_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
    observed_processes: list[subprocess.Popen[bytes]],
) -> None:
    payload = _matching_reply()
    padding = verification.MAX_WORKER_REPLY - len(payload)

    assert padding >= 0

    exact = payload + b" " * padding

    _install_worker(
        monkeypatch,
        (
            "import sys\n"
            "sys.stdin.buffer.read()\n"
            f"sys.stdout.buffer.write({exact!r})\n"
            "sys.stdout.buffer.flush()\n"
        ),
    )

    result = verification.read_secondary_words(
        RAW,
        page=1,
        expected_pages=1,
    )

    assert result.words == verification.word_sequence(MATCHING_TEXT)
    assert len(observed_processes) == 1
    assert observed_processes[0].poll() == 0


@requires_posix_pipes
@requires_posix_pipes
def test_oversized_stdout_is_terminated_before_worker_finishes(
    monkeypatch: pytest.MonkeyPatch,
    observed_processes: list[subprocess.Popen[bytes]],
) -> None:
    monkeypatch.setattr(
        verification,
        "SECONDARY_TIMEOUT_SECONDS",
        30,
    )

    _install_worker(
        monkeypatch,
        (
            "import sys, time\n"
            "sys.stdin.buffer.read()\n"
            "sys.stdout.buffer.write(b'x' * 4097)\n"
            "sys.stdout.buffer.flush()\n"
            "time.sleep(60)\n"
        ),
    )

    started = time.monotonic()

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            RAW,
            page=1,
            expected_pages=1,
        )

    elapsed = time.monotonic() - started

    _assert_fixed_error(excinfo.value)

    assert len(observed_processes) == 1
    assert observed_processes[0].poll() is not None

    # A generous bound distinguishes overflow rejection from waiting
    # for the operation's full timeout without relying on millisecond
    # timing assumptions.
    assert elapsed < 15.0


@requires_posix_pipes
def test_stdout_read_requests_never_exceed_remaining_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[int] = []
    delivered: list[int] = []

    _install_worker(
        monkeypatch,
        (
            "import sys\n"
            "sys.stdin.buffer.read()\n"
            "sys.stdout.buffer.write(b'x' * 65536)\n"
            "sys.stdout.buffer.flush()\n"
        ),
    )

    original_start = subprocess.Popen

    class ObservedOutput:
        def __init__(self, stream: IO[bytes]) -> None:
            self.stream = stream

        def read(self, count: int) -> bytes:
            requested.append(count)

            chunk = self.stream.read(count)
            delivered.append(len(chunk))

            return chunk

        def close(self) -> None:
            self.stream.close()

    def start(
        *args: Any,
        **kwargs: Any,
    ) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = original_start(
            *args,
            **kwargs,
        )

        stream = process.stdout

        assert stream is not None

        process.stdout = cast(
            IO[bytes],
            ObservedOutput(stream),
        )

        return process

    monkeypatch.setattr(
        verification.subprocess,
        "Popen",
        start,
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            RAW,
            page=1,
            expected_pages=1,
        )

    _assert_fixed_error(excinfo.value)

    assert requested

    assert all(0 < count <= verification.MAX_WORKER_REPLY + 1 for count in requested)

    assert sum(delivered) == (verification.MAX_WORKER_REPLY + 1)


@requires_posix_pipes
def test_worker_timeout_terminates_stalled_worker(
    monkeypatch: pytest.MonkeyPatch,
    observed_processes: list[subprocess.Popen[bytes]],
) -> None:
    monkeypatch.setattr(
        verification,
        "SECONDARY_TIMEOUT_SECONDS",
        1,
    )

    _install_worker(
        monkeypatch,
        ("import sys, time\nsys.stdin.buffer.read()\ntime.sleep(60)\n"),
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            RAW,
            page=1,
            expected_pages=1,
        )

    _assert_fixed_error(excinfo.value)

    assert len(observed_processes) == 1
    assert observed_processes[0].poll() is not None


@requires_posix_pipes
def test_worker_blocked_on_input_cannot_hang_parent(
    monkeypatch: pytest.MonkeyPatch,
    observed_processes: list[subprocess.Popen[bytes]],
) -> None:
    monkeypatch.setattr(
        verification,
        "SECONDARY_TIMEOUT_SECONDS",
        1,
    )

    _install_worker(
        monkeypatch,
        "import time; time.sleep(60)",
    )

    raw = b"x" * (1024 * 1024)

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            raw,
            page=1,
            expected_pages=1,
        )

    _assert_fixed_error(excinfo.value)

    assert len(observed_processes) == 1
    assert observed_processes[0].poll() is not None


@requires_posix_pipes
def test_worker_output_before_input_consumption_does_not_deadlock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = _matching_reply()

    _install_worker(
        monkeypatch,
        (
            "import sys\n"
            f"sys.stdout.buffer.write({reply!r})\n"
            "sys.stdout.buffer.flush()\n"
            "sys.stdin.buffer.read()\n"
        ),
    )

    result = verification.read_secondary_words(
        b"x" * (1024 * 1024),
        page=1,
        expected_pages=1,
    )

    assert result.words == verification.word_sequence(MATCHING_TEXT)


@requires_posix_pipes
def test_nonzero_worker_exit_cannot_authorize_matching_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = _matching_reply()

    _install_worker(
        monkeypatch,
        (
            "import sys\n"
            "sys.stdin.buffer.read()\n"
            f"sys.stdout.buffer.write({reply!r})\n"
            "sys.stdout.buffer.flush()\n"
            "raise SystemExit(1)\n"
        ),
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            RAW,
            page=1,
            expected_pages=1,
        )

    _assert_fixed_error(excinfo.value)


# R8-6: execute the real worker with a controlled independent engine.


def _instrumented_engine_script(channel: str) -> str:
    module_path = str(Path(verification.__file__).resolve())

    return f"""
import logging
import runpy
import sys
import types
import warnings

channel = {channel!r}
matching_text = {MATCHING_TEXT!r}

class Page:
    def extract_text(self):
        if channel == "python":
            warnings.warn(
                "synthetic-private-python-diagnostic",
                UserWarning,
            )
        elif channel == "logging":
            logging.getLogger("pypdf").warning(
                "synthetic-private-parser-diagnostic"
            )
        elif channel == "child-logging":
            logging.getLogger("pypdf.synthetic").warning(
                "synthetic-private-child-diagnostic"
            )

        return matching_text

class Reader:
    def __init__(self, raw, strict):
        assert strict is True
        self.is_encrypted = False
        self.pages = [Page()]

engine = types.ModuleType("pypdf")
engine.__version__ = "6.1.3"
engine.PdfReader = Reader
sys.modules["pypdf"] = engine

sys.argv = [{module_path!r}, *sys.argv[1:]]
runpy.run_path({module_path!r}, run_name="__main__")
"""


@requires_posix_pipes
def test_matching_warning_free_independent_worker_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_worker(
        monkeypatch,
        _instrumented_engine_script("none"),
    )

    result = verification.read_secondary_words(
        RAW,
        page=1,
        expected_pages=1,
    )

    assert result.version == "6.1.3"
    assert result.words == verification.word_sequence(MATCHING_TEXT)


@requires_posix_pipes
@pytest.mark.parametrize(
    "channel",
    ["python", "logging", "child-logging"],
)
def test_matching_independent_words_with_warning_are_rejected(
    channel: str,
    monkeypatch: pytest.MonkeyPatch,
    observed_processes: list[subprocess.Popen[bytes]],
) -> None:
    _install_worker(
        monkeypatch,
        _instrumented_engine_script(channel),
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            RAW,
            page=1,
            expected_pages=1,
        )

    _assert_fixed_error(excinfo.value)

    assert len(observed_processes) == 1
    assert observed_processes[0].returncode == 1


@requires_posix_pipes
def test_actual_worker_import_failure_is_fatal(
    monkeypatch: pytest.MonkeyPatch,
    observed_processes: list[subprocess.Popen[bytes]],
) -> None:
    module_path = str(Path(verification.__file__).resolve())

    script = f"""
import importlib
import runpy
import sys

original_import = importlib.import_module

def guarded_import(name, package=None):
    if name == "pypdf":
        raise ModuleNotFoundError(
            "synthetic-private-independent-engine-import"
        )
    return original_import(name, package)

importlib.import_module = guarded_import
sys.argv = [{module_path!r}, *sys.argv[1:]]
runpy.run_path({module_path!r}, run_name="__main__")
"""

    _install_worker(
        monkeypatch,
        script,
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            RAW,
            page=1,
            expected_pages=1,
        )

    _assert_fixed_error(excinfo.value)

    assert len(observed_processes) == 1
    assert observed_processes[0].returncode == 1


@requires_posix_pipes
def test_fragmented_stdout_cannot_bypass_total_reply_limit(
    monkeypatch: pytest.MonkeyPatch,
    observed_processes: list[subprocess.Popen[bytes]],
) -> None:
    _install_worker(
        monkeypatch,
        (
            "import sys, time\n"
            "sys.stdin.buffer.read()\n"
            "for _ in range(5):\n"
            "    sys.stdout.buffer.write(b'x' * 1024)\n"
            "    sys.stdout.buffer.flush()\n"
            "    time.sleep(0.02)\n"
            "time.sleep(60)\n"
        ),
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            RAW,
            page=1,
            expected_pages=1,
        )

    _assert_fixed_error(excinfo.value)

    assert len(observed_processes) == 1
    assert observed_processes[0].poll() is not None
