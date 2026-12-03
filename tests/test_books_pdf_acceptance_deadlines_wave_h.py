"""Independent regression tests for operational and cleanup deadlines."""

from __future__ import annotations

import subprocess
import threading
import time
from typing import Any

import pytest
from test_books_pdf_verification_budget_wave_g import _reply
from test_books_pdf_verification_worker_wave_e import (
    MATCHING_TEXT,
    RAW,
    _install_worker,
)

from clipper.books import pdf_page_verification as verification


def _assert_fixed_error(error: BaseException) -> None:
    assert str(error) == verification.ERROR
    assert error.__cause__ is None
    assert error.__context__ is None


def _install_successful_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = _reply(MATCHING_TEXT)

    _install_worker(
        monkeypatch,
        (
            "import sys\n"
            "sys.stdin.buffer.read()\n"
            f"sys.stdout.buffer.write({reply!r})\n"
            "sys.stdout.buffer.flush()\n"
        ),
    )


def test_operational_acceptance_guard_rejects_success_during_cleanup_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        verification,
        "SECONDARY_TIMEOUT_SECONDS",
        6.0,
    )

    monkeypatch.setattr(
        verification,
        "WORKER_CLEANUP_RESERVE_FRACTION",
        0.5,
    )

    _install_successful_worker(monkeypatch)

    actual_start = subprocess.Popen
    wait_returns: list[int] = []

    def start(
        *args: Any,
        **kwargs: Any,
    ) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = actual_start(
            *args,
            **kwargs,
        )

        actual_wait = process.wait
        first_wait = True

        def delayed_wait(
            timeout: float | None = None,
        ) -> int:
            nonlocal first_wait

            if first_wait:
                first_wait = False

                # Cross only the operational deadline, not the
                # absolute deadline reserved for cleanup.
                time.sleep(3.2)

                result = actual_wait(timeout=timeout)

                wait_returns.append(result)
                return result

            return actual_wait(timeout=timeout)

        monkeypatch.setattr(
            process,
            "wait",
            delayed_wait,
        )

        return process

    monkeypatch.setattr(
        verification.subprocess,
        "Popen",
        start,
    )

    started = time.monotonic()

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification._exchange_worker_bytes(
            verification._worker_command(1, 1),
            RAW,
        )

    elapsed = time.monotonic() - started

    _assert_fixed_error(excinfo.value)

    assert wait_returns == [0]

    # The final absolute-deadline guard must not be the reason for
    # this rejection.
    assert elapsed < 6.0


def test_final_acceptance_guard_rejects_expiry_after_successful_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        verification,
        "SECONDARY_TIMEOUT_SECONDS",
        4.0,
    )

    monkeypatch.setattr(
        verification,
        "WORKER_CLEANUP_RESERVE_FRACTION",
        0.5,
    )

    _install_successful_worker(monkeypatch)

    actual_close = verification._close_worker
    cleanup_completed: list[bool] = []

    def delayed_close(
        process: subprocess.Popen[bytes],
        threads: tuple[threading.Thread, ...],
        *,
        deadline: float,
    ) -> None:
        # Perform the real cleanup first.
        actual_close(
            process,
            threads,
            deadline=deadline,
        )

        assert process.returncode == 0

        cleanup_completed.append(True)

        # Simulate descheduling between cleanup completion and
        # the final acceptance check.
        remaining = max(
            0.0,
            deadline - time.monotonic(),
        )

        time.sleep(remaining + 0.1)

    monkeypatch.setattr(
        verification,
        "_close_worker",
        delayed_close,
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification._exchange_worker_bytes(
            verification._worker_command(1, 1),
            RAW,
        )

    _assert_fixed_error(excinfo.value)

    assert cleanup_completed == [True]
