"""Real-process regressions for isolated native PDF repeat extraction."""

from __future__ import annotations

import hashlib
import sys
import threading
import time
from pathlib import Path

import pytest

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapters as pdf
from clipper.books import pdf_page_verification as verification

requires_worker_platform = pytest.mark.skipif(
    sys.platform not in {"linux", "win32"},
    reason="native verification workers require supported resource enforcement",
)


def _synthetic_pdf() -> bytes:
    pymupdf = pytest.importorskip("pymupdf")

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text(
            (72.0, 72.0),
            "Synthetic native verification text.",
        )

        return document.tobytes()


@requires_worker_platform
def test_real_primary_worker_matches_native_inventory() -> None:
    raw = _synthetic_pdf()

    pages, warned = pdf_acquisition._page_dictionaries_with_diagnostics(
        raw,
        expected_pages=1,
    )

    expected = verification.primary_inventory_observation(
        pages,
        required=(1,),
        warned_pages=warned,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        version=pdf_acquisition._primary_engine_version(),
    )

    actual = verification.read_primary_inventory(
        raw,
        expected_pages=1,
        required=(1,),
    )

    assert verification.primary_observations_match(
        expected,
        actual,
    )


@requires_worker_platform
def test_parent_native_lock_cannot_block_isolated_primary_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _synthetic_pdf()

    # Allow real process initialization and native parser import.
    monkeypatch.setattr(
        verification,
        "VERIFICATION_TIMEOUT_SECONDS",
        10.0,
    )

    locked = threading.Event()
    release = threading.Event()

    def hold_native_lock() -> None:
        with pdf_acquisition._PDF_NATIVE_LOCK:
            locked.set()
            release.wait(timeout=30.0)

    holder = threading.Thread(
        target=hold_native_lock,
        daemon=True,
    )

    holder.start()

    try:
        assert locked.wait(timeout=5.0)

        observed = verification.read_primary_inventory(
            raw,
            expected_pages=1,
            required=(1,),
        )

        assert observed.valid
        assert not release.is_set()
        assert holder.is_alive()

    finally:
        release.set()
        holder.join(timeout=5.0)

    assert not holder.is_alive()


@requires_worker_platform
def test_owned_executor_does_not_reenter_parent_native_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _synthetic_pdf()

    pages, warned = pdf_acquisition._page_dictionaries_with_diagnostics(
        raw,
        expected_pages=1,
    )

    source = hashlib.sha256(raw).hexdigest()

    normalized = pdf.normalize_pages(pages)

    provider = pdf.PageVerificationProvider(
        raw=raw,
        expected_pages=1,
        source_sha256=source,
        initial_warnings=warned,
    )

    monkeypatch.setattr(
        verification,
        "VERIFICATION_TIMEOUT_SECONDS",
        10.0,
    )

    secondary_calls: list[int] = []

    def secondary(
        raw: bytes,
        *,
        page: int,
        expected_pages: int,
    ) -> verification.SecondaryWords:
        secondary_calls.append(page)

        return verification.SecondaryWords(
            version="6.1.3",
            words=verification.word_sequence("Synthetic native verification text."),
        )

    # Only the secondary engine is instrumented. Both primary repeat
    # passes must execute through their real production workers.
    monkeypatch.setattr(
        verification,
        "read_secondary_words",
        secondary,
    )

    locked = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with pdf_acquisition._PDF_NATIVE_LOCK:
            locked.set()
            release.wait(timeout=15.0)

    holder = threading.Thread(
        target=hold,
        daemon=True,
    )

    holder.start()

    try:
        assert locked.wait(timeout=5.0)

        started = time.monotonic()

        # Direct executor qualification deliberately schedules the
        # synthetic page even though the PDF itself is warning-free.
        receipts = pdf._execute_owned_page_verifications(
            provider,
            required=(1,),
            page_dicts=pages,
            pages=normalized,
            source_sha256=source,
            warned_pages=warned,
        )

        elapsed = time.monotonic() - started

        assert elapsed < 10.0
        assert holder.is_alive()
        assert secondary_calls == [1]

        assert tuple(receipt.page for receipt in receipts) == (1,)

    finally:
        release.set()
        holder.join(timeout=5.0)

    assert not holder.is_alive()


@requires_worker_platform
def test_child_native_lock_wait_is_cancelled_by_shared_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _synthetic_pdf()

    monkeypatch.setattr(
        verification,
        "VERIFICATION_TIMEOUT_SECONDS",
        5.0,
    )

    ready = tmp_path / "synthetic-native-call-entered"

    script = f"""
import threading
import sys
from pathlib import Path

from clipper.books import pdf_acquisition
from clipper.books import pdf_primary_verification_worker

locked = threading.Event()

def hold():
    with pdf_acquisition._PDF_NATIVE_LOCK:
        locked.set()
        threading.Event().wait()

threading.Thread(target=hold, daemon=True).start()

assert locked.wait(timeout=2.0)

actual_native = pdf_acquisition._page_dictionaries_with_diagnostics

def observed_native(raw, *, expected_pages):
    Path({str(ready)!r}).write_bytes(b"entered")
    return actual_native(raw, expected_pages=expected_pages)

pdf_acquisition._page_dictionaries_with_diagnostics = observed_native

sys.argv = [
    "pdf_primary_verification_worker",
    "1",
    "1",
]

raise SystemExit(pdf_primary_verification_worker.main())
"""

    def command(
        expected_pages: int,
        required: tuple[int, ...],
    ) -> list[str]:
        assert expected_pages == 1
        assert required == (1,)

        return [
            sys.executable,
            "-I",
            "-c",
            script,
        ]

    monkeypatch.setattr(
        verification,
        "_primary_worker_command",
        command,
    )

    started = time.monotonic()

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.read_primary_inventory(
            raw,
            expected_pages=1,
            required=(1,),
        )

    elapsed = time.monotonic() - started

    assert ready.read_bytes() == b"entered"

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None

    # An immediate import or initialization failure must not be
    # mistaken for successful deadline enforcement.
    assert 3.0 <= elapsed < 7.0
