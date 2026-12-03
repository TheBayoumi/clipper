"""Real-process regressions for worker memory and portable pipe limits."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_books_pdf_verification_worker_wave_e import (
    MATCHING_TEXT,
    RAW,
    _install_worker,
)
from test_books_pdf_verification_worker_wave_e import (
    observed_processes as observed_processes,
)

from clipper.books import pdf_page_verification as verification

SUPPORTED = sys.platform in {"linux", "win32"}

requires_worker_platform = pytest.mark.skipif(
    not SUPPORTED,
    reason="worker memory enforcement is qualified only on Linux and Windows",
)

TEST_MEMORY_LIMIT = 128 * 1024 * 1024
TEST_EXCESS_ALLOCATION = 160 * 1024 * 1024


def _assert_fixed_error(error: BaseException) -> None:
    assert type(error) is verification.VerificationFailure
    assert str(error) == verification.ERROR
    assert error.__cause__ is None
    assert error.__context__ is None


def _memory_worker_script(*, allocate_excess: bool) -> str:
    module_path = str(Path(verification.__file__).resolve())

    return f"""
import importlib.util
import sys
import types

module_name = "synthetic_pdf_verification_worker"
spec = importlib.util.spec_from_file_location(
    module_name,
    {module_path!r},
)
assert spec is not None
assert spec.loader is not None

worker = importlib.util.module_from_spec(spec)
sys.modules[module_name] = worker
spec.loader.exec_module(worker)

worker.MAX_WORKER_MEMORY_BYTES = {TEST_MEMORY_LIMIT}

class Page:
    def extract_text(self):
        if {allocate_excess!r}:
            allocation = bytearray({TEST_EXCESS_ALLOCATION})

            # Force commitment of allocated pages, rather than relying
            # on an untouched virtual allocation.
            for offset in range(0, len(allocation), 4096):
                allocation[offset] = 1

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
def test_real_worker_accepts_matching_engine_under_memory_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_worker(
        monkeypatch,
        _memory_worker_script(allocate_excess=False),
    )

    result = verification.read_secondary_words(
        RAW,
        page=1,
        expected_pages=1,
    )

    assert result.words == verification.word_sequence(MATCHING_TEXT)


@requires_worker_platform
def test_real_worker_exceeding_os_memory_budget_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    observed_processes: list[subprocess.Popen[bytes]],
) -> None:
    _install_worker(
        monkeypatch,
        _memory_worker_script(allocate_excess=True),
    )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_secondary_words(
            RAW,
            page=1,
            expected_pages=1,
        )

    _assert_fixed_error(excinfo.value)

    assert len(observed_processes) == 1
    assert observed_processes[0].returncode not in (None, 0)


@requires_worker_platform
def test_portable_pipe_exchange_accepts_real_subprocess_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    words = verification.word_sequence(MATCHING_TEXT)

    reply = json.dumps(
        {
            "version": "6.1.3",
            "sha256": words.sha256,
            "word_count": words.word_count,
            "token_count": words.token_count,
        },
        separators=(",", ":"),
    ).encode("ascii")

    script = (
        "import sys\n"
        "sys.stdin.buffer.read()\n"
        f"sys.stdout.buffer.write({reply!r})\n"
        "sys.stdout.buffer.flush()\n"
    )

    _install_worker(
        monkeypatch,
        script,
    )

    result = verification.read_secondary_words(
        RAW,
        page=1,
        expected_pages=1,
    )

    assert result.words == words


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows-specific subprocess verification regression",
)
def test_windows_warning_free_worker_passes_without_selector_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_worker(
        monkeypatch,
        _memory_worker_script(allocate_excess=False),
    )

    result = verification.read_secondary_words(
        RAW,
        page=1,
        expected_pages=1,
    )

    assert result.version == "6.1.3"
    assert result.words == verification.word_sequence(MATCHING_TEXT)
