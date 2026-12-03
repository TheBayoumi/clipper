"""The fixed launch cutoff is enforced at the shared subprocess boundary."""

from __future__ import annotations

import pytest

from clipper.books import pdf_page_verification as verification


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _install(monkeypatch: pytest.MonkeyPatch) -> tuple[_Clock, list[object]]:
    clock = _Clock()
    launched: list[object] = []

    monkeypatch.setattr(verification.time, "monotonic", clock)

    def forbidden_popen(*args: object, **kwargs: object) -> object:
        launched.append(args)
        raise AssertionError("worker launched")

    monkeypatch.setattr(verification.subprocess, "Popen", forbidden_popen)

    return clock, launched


def test_worker_launch_after_fixed_cutoff_is_rejected_before_popen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock, launched = _install(monkeypatch)

    with verification.verification_transaction() as deadline:
        cutoff = verification.launch_cutoff()

        assert cutoff is not None
        assert cutoff < deadline

        # After the cutoff, before the absolute deadline.
        clock.now = (cutoff + deadline) / 2

        with pytest.raises(verification.VerificationFailure):
            verification._exchange_worker_bytes(["unused"], b"")

    assert launched == []


def test_launch_cutoff_is_fixed_for_the_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock, _ = _install(monkeypatch)

    with verification.verification_transaction():
        first = verification.launch_cutoff()

        clock.now += 10.0

        assert verification.launch_cutoff() == first

    assert verification.launch_cutoff() is None


def test_running_worker_cannot_spend_cleanup_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()

    monkeypatch.setattr(verification.time, "monotonic", clock)

    class _Stop(Exception):
        pass

    seen: list[float] = []

    original = verification._remaining_worker_time

    def spy(deadline: float) -> float:
        seen.append(deadline)
        return original(deadline)

    monkeypatch.setattr(verification, "_remaining_worker_time", spy)

    def stop_popen(*args: object, **kwargs: object) -> object:
        raise _Stop

    monkeypatch.setattr(verification.subprocess, "Popen", stop_popen)

    with verification.verification_transaction():
        cutoff = verification.launch_cutoff()

        assert cutoff is not None

        # Launch just before the cutoff.
        clock.now = cutoff - 1.0

        with pytest.raises(_Stop):
            verification._exchange_worker_bytes(["unused"], b"")

    # No operating deadline derived for the worker exceeds the fixed cutoff.
    assert seen
    assert max(seen[-1:]) <= cutoff


def test_acceptance_deadline_is_the_cutoff_inside_a_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()

    monkeypatch.setattr(verification.time, "monotonic", clock)

    assert verification.acceptance_deadline(5000.0) == 5000.0

    with verification.verification_transaction() as deadline:
        cutoff = verification.launch_cutoff()

        assert cutoff is not None
        assert verification.acceptance_deadline(deadline) == cutoff

        # A reply finishing inside the cleanup reserve is not accepted.
        clock.now = (cutoff + deadline) / 2

        with pytest.raises(verification.VerificationFailure):
            verification._remaining_worker_time(
                verification.acceptance_deadline(deadline),
            )


def _reader_calls() -> list[tuple[str, object]]:
    return [
        (
            "primary",
            lambda: verification.read_primary_inventory(
                b"x",
                expected_pages=1,
                required=(1,),
            ),
        ),
        (
            "secondary",
            lambda: verification.read_secondary_words(
                b"x",
                page=1,
                expected_pages=1,
            ),
        ),
    ]


@pytest.mark.parametrize("reader", ["primary", "secondary"])
@pytest.mark.parametrize("crossing", ["during_exchange", "during_parse"])
def test_readers_reject_replies_finishing_inside_cleanup_reserve(
    monkeypatch: pytest.MonkeyPatch,
    reader: str,
    crossing: str,
) -> None:
    clock = _Clock()
    parsed: list[str] = []

    monkeypatch.setattr(verification.time, "monotonic", clock)

    def cross() -> None:
        cutoff = verification.launch_cutoff()
        assert cutoff is not None
        assert cutoff < clock.now + 1000
        # Past the fixed cutoff, still before the absolute deadline.
        clock.now = cutoff + 0.5

    def fake_exchange(command: list[str], raw: bytes) -> bytes:
        if crossing == "during_exchange":
            cross()
        return b"reply"

    def fake_parse(reply: bytes) -> object:
        parsed.append("parse")
        if crossing == "during_parse":
            cross()
        return object()

    monkeypatch.setattr(verification, "_exchange_worker_bytes", fake_exchange)
    monkeypatch.setattr(verification, "_parse_primary_worker_reply", fake_parse)
    monkeypatch.setattr(verification, "_parse_worker_reply", fake_parse)

    call = dict(_reader_calls())[reader]

    with pytest.raises(verification.VerificationFailure):
        call()  # type: ignore[operator]

    if crossing == "during_exchange":
        assert parsed == []
    else:
        assert parsed == ["parse"]


def test_live_worker_is_stopped_at_fixed_cutoff_and_reaped_by_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    import time
    from typing import Any

    from test_books_pdf_verification_worker_wave_e import _install_worker

    monkeypatch.setattr(verification, "VERIFICATION_TIMEOUT_SECONDS", 10.0)
    monkeypatch.setattr(verification, "WORKER_CLEANUP_RESERVE_FRACTION", 0.5)

    # A live worker that never replies and stays alive across the cutoff.
    _install_worker(
        monkeypatch,
        "import sys, time\nsys.stdin.buffer.read()\ntime.sleep(60)\n",
    )

    actual_start = subprocess.Popen
    processes: list[subprocess.Popen[bytes]] = []
    alive_at_cleanup: list[bool] = []
    reaped_after_cleanup: list[bool] = []

    def start(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = actual_start(*args, **kwargs)
        processes.append(process)
        return process

    original_close = verification._close_worker

    def spy_close(process: subprocess.Popen[bytes], *args: Any, **kwargs: Any) -> None:
        alive_at_cleanup.append(process.returncode is None)
        original_close(process, *args, **kwargs)
        reaped_after_cleanup.append(process.returncode is not None)

    monkeypatch.setattr(verification.subprocess, "Popen", start)
    monkeypatch.setattr(verification, "_close_worker", spy_close)

    with verification.verification_transaction():
        began = time.monotonic()

        assert verification.launch_cutoff() is not None
        time.sleep(2.0)

        # Fixed cutoff: 5s after the transaction began. A deadline recomputed
        # at launch (about 2s in) would only stop the worker near 6s.
        with pytest.raises(verification.VerificationFailure):
            verification._exchange_worker_bytes(
                verification._worker_command(1, 1),
                b"x",
            )

        elapsed = time.monotonic() - began

    assert 4.5 < elapsed < 5.75
    assert processes
    assert alive_at_cleanup == [True]
    assert reaped_after_cleanup == [True]


def test_worker_launched_after_absolute_deadline_is_reaped_and_pipes_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    import time
    from typing import Any

    from test_books_pdf_verification_worker_wave_e import _install_worker

    monkeypatch.setattr(verification, "VERIFICATION_TIMEOUT_SECONDS", 3.0)

    _install_worker(
        monkeypatch,
        "import sys, time\nsys.stdin.buffer.read()\ntime.sleep(60)\n",
    )

    actual_start = subprocess.Popen
    processes: list[subprocess.Popen[bytes]] = []
    closed_state: list[tuple[bool, bool, bool]] = []

    def slow_start(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = actual_start(*args, **kwargs)
        processes.append(process)
        # Launch returns after the absolute deadline.
        time.sleep(3.3)
        return process

    original_close = verification._close_worker

    def spy_close(process: subprocess.Popen[bytes], *args: Any, **kwargs: Any) -> None:
        try:
            original_close(process, *args, **kwargs)
        finally:
            assert process.stdin is not None
            assert process.stdout is not None
            closed_state.append(
                (
                    process.returncode is not None,
                    process.stdin.closed,
                    process.stdout.closed,
                ),
            )

    monkeypatch.setattr(verification.subprocess, "Popen", slow_start)
    monkeypatch.setattr(verification, "_close_worker", spy_close)

    with (
        verification.verification_transaction(),
        pytest.raises(verification.VerificationFailure),
    ):
        verification._exchange_worker_bytes(
            verification._worker_command(1, 1),
            b"x",
        )

    assert processes
    assert closed_state == [(True, True, True)]


def test_reap_timeout_transfers_killed_child_to_a_reaper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    import sys
    import time

    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )

    real_wait = process.wait
    calls: list[float | None] = []

    def flaky_wait(timeout: float | None = None) -> int:
        calls.append(timeout)

        if len(calls) == 1:
            raise subprocess.TimeoutExpired("sleep", timeout or 0.0)

        return real_wait(timeout=timeout)

    monkeypatch.setattr(process, "wait", flaky_wait)

    try:
        with pytest.raises(verification.VerificationFailure):
            verification._close_worker(
                process,
                (),
                deadline=time.monotonic() - 1.0,
            )

        assert process.stdin is not None
        assert process.stdout is not None
        assert process.stdin.closed
        assert process.stdout.closed

        for _ in range(100):
            if process.returncode is not None:
                break

            time.sleep(0.05)

        assert process.returncode is not None
        assert len(calls) >= 2
    finally:
        if process.poll() is None:
            process.kill()
            real_wait()


def test_reaper_thread_start_failure_falls_back_to_inline_reap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    import sys
    import threading
    import time

    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )

    real_wait = process.wait
    calls = 0

    def flaky_wait(timeout: float | None = None) -> int:
        nonlocal calls
        calls += 1

        if calls == 1:
            raise subprocess.TimeoutExpired("worker", timeout or 0.0)

        return real_wait(timeout=timeout)

    def failing_start(self: threading.Thread) -> None:
        raise RuntimeError("cannot start new thread")

    monkeypatch.setattr(process, "wait", flaky_wait)
    monkeypatch.setattr(verification.threading.Thread, "start", failing_start)

    try:
        with pytest.raises(verification.VerificationFailure):
            verification._close_worker(
                process,
                (),
                deadline=time.monotonic() - 1.0,
            )

        assert process.returncode is not None
        assert calls >= 2
    finally:
        monkeypatch.undo()

        if process.poll() is None:
            process.kill()
            real_wait()


def test_interrupt_during_reap_wait_hands_child_to_a_reaper() -> None:
    import subprocess
    import sys
    import time

    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )

    real_wait = process.wait
    calls = 0

    def interrupted_wait(timeout: float | None = None) -> int:
        nonlocal calls
        calls += 1

        if calls == 1:
            raise KeyboardInterrupt

        return real_wait(timeout=timeout)

    process.wait = interrupted_wait  # type: ignore[method-assign]

    try:
        with pytest.raises(KeyboardInterrupt):
            verification._close_worker(
                process,
                (),
                deadline=time.monotonic() + 5.0,
            )

        assert process.stdin is not None
        assert process.stdout is not None
        assert process.stdin.closed
        assert process.stdout.closed

        for _ in range(100):
            if process.returncode is not None:
                break

            time.sleep(0.05)

        assert process.returncode is not None
        assert calls >= 2
    finally:
        if process.poll() is None:
            process.kill()
            real_wait()


def _live_child() -> object:
    import subprocess
    import sys

    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )


def _wait_reaped(process: object) -> bool:
    import time

    for _ in range(100):
        if process.returncode is not None:  # type: ignore[attr-defined]
            return True

        time.sleep(0.05)

    return False


def test_interrupt_during_poll_still_kills_and_reaps_the_child() -> None:
    import time

    process = _live_child()
    real_poll = process.poll  # type: ignore[attr-defined]
    real_wait = process.wait  # type: ignore[attr-defined]
    calls = 0

    def interrupted_poll() -> int | None:
        nonlocal calls
        calls += 1

        if calls == 1:
            raise KeyboardInterrupt

        return real_poll()

    process.poll = interrupted_poll  # type: ignore[attr-defined]

    try:
        with pytest.raises(KeyboardInterrupt):
            verification._close_worker(
                process,  # type: ignore[arg-type]
                (),
                deadline=time.monotonic() + 5.0,
            )

        assert _wait_reaped(process)
    finally:
        if real_poll() is None:
            process.kill()  # type: ignore[attr-defined]
            real_wait()


def test_interrupt_during_reaper_startup_falls_back_to_inline_reap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    import threading
    import time

    process = _live_child()
    real_wait = process.wait  # type: ignore[attr-defined]
    calls = 0

    def flaky_wait(timeout: float | None = None) -> int:
        nonlocal calls
        calls += 1

        if calls == 1:
            raise subprocess.TimeoutExpired("worker", timeout or 0.0)

        return real_wait(timeout=timeout)

    def interrupted_start(self: threading.Thread) -> None:
        raise KeyboardInterrupt

    process.wait = flaky_wait  # type: ignore[attr-defined]
    monkeypatch.setattr(verification.threading.Thread, "start", interrupted_start)

    try:
        with pytest.raises(KeyboardInterrupt):
            verification._close_worker(
                process,  # type: ignore[arg-type]
                (),
                deadline=time.monotonic() - 1.0,
            )

        assert process.returncode is not None  # type: ignore[attr-defined]
        assert calls >= 2
    finally:
        monkeypatch.undo()

        if process.poll() is None:  # type: ignore[attr-defined]
            process.kill()  # type: ignore[attr-defined]
            real_wait()


def test_interrupt_right_after_launch_still_closes_the_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    from typing import Any

    from test_books_pdf_verification_worker_wave_e import _install_worker

    _install_worker(
        monkeypatch,
        "import sys, time\nsys.stdin.buffer.read()\ntime.sleep(60)\n",
    )

    actual_start = subprocess.Popen
    processes: list[subprocess.Popen[bytes]] = []
    first_check = True
    real_remaining = verification._remaining_worker_time

    def start(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = actual_start(*args, **kwargs)
        processes.append(process)
        return process

    def interrupting(deadline: float) -> float:
        nonlocal first_check

        # First call after launch: the guard at the top of the protected block.
        if processes and first_check:
            first_check = False
            raise KeyboardInterrupt

        return real_remaining(deadline)

    monkeypatch.setattr(verification.subprocess, "Popen", start)
    monkeypatch.setattr(verification, "_remaining_worker_time", interrupting)

    with pytest.raises(KeyboardInterrupt):
        verification._exchange_worker_bytes(
            verification._worker_command(1, 1),
            b"x",
        )

    assert processes
    assert processes[0].returncode is not None
    assert processes[0].stdin is not None
    assert processes[0].stdin.closed
