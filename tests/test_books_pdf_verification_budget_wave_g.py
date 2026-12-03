"""Real-process regressions for transaction and worker resource deadlines."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from test_books_pdf_verification_scope_wave_d import _fixture
from test_books_pdf_verification_worker_wave_e import (
    MATCHING_TEXT,
    _install_worker,
)
from test_books_pdf_verification_worker_wave_e import (
    RAW as WORKER_RAW,
)
from test_books_pdf_verification_worker_wave_e import (
    observed_processes as observed_processes,
)
from test_books_pdf_warning_verification_wave_d import (
    RAW,
    SOURCE_SHA,
    _install_primary,
)

from clipper.books import pdf_chapters as pdf
from clipper.books import pdf_page_verification as verification

requires_worker_platform = pytest.mark.skipif(
    sys.platform not in {"linux", "win32"},
    reason="verification workers require supported resource enforcement",
)


def _assert_fixed_error(error: BaseException) -> None:
    assert str(error) == verification.ERROR
    assert error.__cause__ is None
    assert error.__context__ is None


def _reply(text: str) -> bytes:
    words = verification.word_sequence(text)

    return json.dumps(
        {
            "version": "6.1.3",
            "sha256": words.sha256,
            "word_count": words.word_count,
            "token_count": words.token_count,
        },
        separators=(",", ":"),
    ).encode("ascii")


@requires_worker_platform
def test_independent_workers_share_absolute_transaction_deadline(
    monkeypatch: pytest.MonkeyPatch,
    observed_processes: list[subprocess.Popen[bytes]],
) -> None:
    monkeypatch.setattr(
        verification,
        "VERIFICATION_TIMEOUT_SECONDS",
        2.0,
    )

    monkeypatch.setattr(
        verification,
        "SECONDARY_TIMEOUT_SECONDS",
        10,
    )

    reply = _reply(MATCHING_TEXT)

    _install_worker(
        monkeypatch,
        (
            "import sys, time\n"
            "sys.stdin.buffer.read()\n"
            "time.sleep(1.2)\n"
            f"sys.stdout.buffer.write({reply!r})\n"
            "sys.stdout.buffer.flush()\n"
        ),
    )

    with verification.verification_transaction():
        first = verification.read_secondary_words(
            WORKER_RAW,
            page=1,
            expected_pages=2,
        )

        assert first.words == verification.word_sequence(MATCHING_TEXT)

        with pytest.raises(
            verification.VerificationFailure,
        ) as excinfo:
            verification.read_secondary_words(
                WORKER_RAW,
                page=2,
                expected_pages=2,
            )

    _assert_fixed_error(excinfo.value)

    assert len(observed_processes) == 2
    assert all(process.poll() is not None for process in observed_processes)


@requires_worker_platform
def test_executor_stops_launching_workers_after_shared_budget_expires(
    monkeypatch: pytest.MonkeyPatch,
    observed_processes: list[subprocess.Popen[bytes]],
) -> None:
    pages, evidence = _fixture()
    normalized = pdf.normalize_pages(pages)

    warned = (3, 5)

    primary_calls = _install_primary(
        monkeypatch,
        pages,
        warned_pages=warned,
    )

    monkeypatch.setattr(
        verification,
        "VERIFICATION_TIMEOUT_SECONDS",
        1.5,
    )

    monkeypatch.setattr(
        verification,
        "SECONDARY_TIMEOUT_SECONDS",
        10,
    )

    _install_worker(
        monkeypatch,
        ("import sys, time\nsys.stdin.buffer.read()\ntime.sleep(60)\n"),
    )

    provider = pdf.PageVerificationProvider(
        raw=RAW,
        expected_pages=len(pages),
        source_sha256=SOURCE_SHA,
        initial_warnings=warned,
    )

    with pytest.raises(
        pdf.WarnedStructuralPageError,
    ) as excinfo:
        pdf._verify_structural_pages(
            evidence,
            page_dicts=pages,
            pages=normalized,
            source_sha256=SOURCE_SHA,
            warned_pages=warned,
            provider=provider,
        )

    _assert_fixed_error(excinfo.value)

    assert primary_calls == [1, 2]
    assert len(observed_processes) == 1
    assert observed_processes[0].poll() is not None
    assert evidence.warned_page_verifications == ()


def test_verification_page_work_budget_is_checked_before_engines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, evidence = _fixture()
    normalized = pdf.normalize_pages(pages)

    warned = (3, 5)

    calls = _install_primary(
        monkeypatch,
        pages,
        warned_pages=warned,
    )

    monkeypatch.setattr(
        verification,
        "MAX_VERIFICATION_PAGES",
        1,
    )

    provider = pdf.PageVerificationProvider(
        raw=RAW,
        expected_pages=len(pages),
        source_sha256=SOURCE_SHA,
        initial_warnings=warned,
    )

    with pytest.raises(
        pdf.WarnedStructuralPageError,
    ) as excinfo:
        pdf._verify_structural_pages(
            evidence,
            page_dicts=pages,
            pages=normalized,
            source_sha256=SOURCE_SHA,
            warned_pages=warned,
            provider=provider,
        )

    _assert_fixed_error(excinfo.value)

    assert calls == []


# FINAL — supersedes both earlier versions in G22.


@requires_worker_platform
@pytest.mark.parametrize(
    "public_boundary",
    [False, True],
)
def test_clean_but_late_worker_exit_is_not_accepted(
    public_boundary: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        verification,
        "VERIFICATION_TIMEOUT_SECONDS",
        2.0,
    )

    monkeypatch.setattr(
        verification,
        "SECONDARY_TIMEOUT_SECONDS",
        2,
    )

    reply = _reply(MATCHING_TEXT)

    _install_worker(
        monkeypatch,
        (
            "import os, sys, time\n"
            "sys.stdin.buffer.read()\n"
            f"sys.stdout.buffer.write({reply!r})\n"
            "sys.stdout.buffer.flush()\n"
            "os.close(sys.stdout.fileno())\n"
            "time.sleep(2.5)\n"
            "os._exit(0)\n"
        ),
    )

    original_start = subprocess.Popen
    observed_wait_returns: list[int] = []

    def start(
        *args: Any,
        **kwargs: Any,
    ) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = original_start(
            *args,
            **kwargs,
        )

        original_wait = process.wait
        first_wait = True

        def delayed_wait(
            timeout: float | None = None,
        ) -> int:
            nonlocal first_wait

            if first_wait:
                first_wait = False
                time.sleep(3.0)

                result = original_wait(timeout=timeout)

                observed_wait_returns.append(result)

                return result

            return original_wait(timeout=timeout)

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

    with pytest.raises(
        verification.VerificationFailure,
    ) as excinfo:
        if public_boundary:
            verification.read_secondary_words(
                WORKER_RAW,
                page=1,
                expected_pages=1,
            )

        else:
            verification._exchange_worker_bytes(
                verification._worker_command(1, 1),
                WORKER_RAW,
            )

    _assert_fixed_error(excinfo.value)

    assert observed_wait_returns == [0]


def _cpu_worker_script(
    *,
    burn_cpu: bool,
) -> str:
    module_path = str(Path(verification.__file__).resolve())

    return f"""
import importlib.util
import sys
import types

name = "synthetic_cpu_limited_worker"
spec = importlib.util.spec_from_file_location(
    name,
    {module_path!r},
)
assert spec is not None
assert spec.loader is not None

worker = importlib.util.module_from_spec(spec)
sys.modules[name] = worker
spec.loader.exec_module(worker)

worker.MAX_WORKER_CPU_SECONDS = 1

class Page:
    def extract_text(self):
        if {burn_cpu!r}:
            while True:
                pass

        return {MATCHING_TEXT!r}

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
raise SystemExit(worker._worker_main())
"""


@requires_worker_platform
def test_kernel_cpu_limit_terminates_worker_before_wall_timeout(
    monkeypatch: pytest.MonkeyPatch,
    observed_processes: list[subprocess.Popen[bytes]],
) -> None:
    monkeypatch.setattr(
        verification,
        "VERIFICATION_TIMEOUT_SECONDS",
        15.0,
    )

    monkeypatch.setattr(
        verification,
        "SECONDARY_TIMEOUT_SECONDS",
        15,
    )

    _install_worker(
        monkeypatch,
        _cpu_worker_script(burn_cpu=True),
    )

    started = time.monotonic()

    with pytest.raises(
        verification.VerificationFailure,
    ) as excinfo:
        verification.read_secondary_words(
            WORKER_RAW,
            page=1,
            expected_pages=1,
        )

    elapsed = time.monotonic() - started

    _assert_fixed_error(excinfo.value)

    assert elapsed < 10.0
    assert len(observed_processes) == 1
    assert observed_processes[0].returncode not in (
        None,
        0,
    )


@requires_worker_platform
def test_worker_under_cpu_limit_can_still_succeed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_worker(
        monkeypatch,
        _cpu_worker_script(burn_cpu=False),
    )

    result = verification.read_secondary_words(
        WORKER_RAW,
        page=1,
        expected_pages=1,
    )

    assert result.words == verification.word_sequence(MATCHING_TEXT)
