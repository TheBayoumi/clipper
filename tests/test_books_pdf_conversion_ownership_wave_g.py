"""Regressions for owned conversion snapshots and bounded graph traversal."""

from __future__ import annotations

import multiprocessing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import pytest
from test_books_pdf_warning_verification_wave_d import (
    BODY_TEXT,
    _verified_acquisition,
)

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapter_text as conversion
from clipper.books import pdf_page_verification as verification

FORGED_TEXT = "Gold stones remain visible."


def _assert_fixed_error(error: BaseException) -> None:
    assert type(error) is conversion.PDFChapterTextError
    assert str(error) == verification.ERROR
    assert error.__cause__ is None
    assert error.__context__ is None


def _forge_acquisition(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
) -> pdf_acquisition.AcquiredPrivatePDF:
    chapter = acquired.extraction.chapters[0]

    changed_blocks = tuple(
        replace(block, text=FORGED_TEXT) if block.kind == "p" and block.text == BODY_TEXT else block
        for block in chapter.blocks
    )

    assert changed_blocks != chapter.blocks

    changed_chapter = replace(
        chapter,
        blocks=changed_blocks,
    )

    content_digest = conversion._chapter_content_sha256(changed_chapter)

    changed_chapter = replace(
        changed_chapter,
        diagnostics=replace(
            changed_chapter.diagnostics,
            content_sha256=content_digest,
        ),
    )

    receipt = acquired.extraction.evidence.warned_page_verifications[0]

    evidence = replace(
        acquired.extraction.evidence,
        warned_page_verifications=(
            replace(
                receipt,
                snapshot_sha256="f" * 64,
            ),
        ),
    )

    changed_extraction = replace(
        acquired.extraction,
        chapters=(changed_chapter,),
        evidence=evidence,
    )

    return replace(
        acquired,
        extraction=changed_extraction,
        provenance=replace(
            acquired.provenance,
            extraction_sha256=changed_extraction.fingerprint,
        ),
    )


def test_mutating_original_after_pin_checks_cannot_change_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    trusted_pin = acquired.fingerprint
    forged = _forge_acquisition(acquired)

    assert forged.fingerprint != trusted_pin

    original_pin_check = conversion._require_trusted_acquisition

    pin_checks: list[str] = []

    def checked(
        candidate: pdf_acquisition.AcquiredPrivatePDF,
        expected_acquisition_fingerprint: str,
    ) -> None:
        # Execute the actual security check first.
        original_pin_check(
            candidate,
            expected_acquisition_fingerprint,
        )

        pin_checks.append(expected_acquisition_fingerprint)

        if len(pin_checks) == 2:
            # Mutate the original caller-held object immediately
            # after the second successful trusted-pin check.
            object.__setattr__(
                acquired,
                "extraction",
                forged.extraction,
            )

            object.__setattr__(
                acquired,
                "provenance",
                forged.provenance,
            )

    monkeypatch.setattr(
        conversion,
        "_require_trusted_acquisition",
        checked,
    )

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=trusted_pin,
    )

    assert len(pin_checks) >= 2

    assert acquired.fingerprint == forged.fingerprint
    assert acquired.fingerprint != trusted_pin

    texts = tuple(block.text for block in book.blocks if block.kind == "p")

    assert BODY_TEXT in texts
    assert FORGED_TEXT not in texts


def test_nested_records_are_independently_owned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    owned = conversion._own_concrete_acquisition(acquired)

    original_receipt = acquired.extraction.evidence.warned_page_verifications[0]

    owned_receipt = owned.extraction.evidence.warned_page_verifications[0]

    assert owned is not acquired
    assert owned.provenance is not acquired.provenance
    assert owned.extraction is not acquired.extraction
    assert owned.extraction.evidence is not acquired.extraction.evidence

    assert owned_receipt is not original_receipt
    assert owned_receipt == original_receipt

    original_digest = owned_receipt.snapshot_sha256

    object.__setattr__(
        original_receipt,
        "snapshot_sha256",
        "f" * 64,
    )

    assert owned_receipt.snapshot_sha256 == original_digest


def test_rehashed_concrete_forgery_rejects_original_pin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(tmp_path, monkeypatch)

    trusted_pin = acquired.fingerprint
    forged = _forge_acquisition(acquired)

    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion.convert_private_pdf(
            forged,
            expected_acquisition_fingerprint=trusted_pin,
        )

    _assert_fixed_error(excinfo.value)


def _dag_bomb_child() -> None:
    """Exercise the real conversion boundary in a killable child."""
    with (
        TemporaryDirectory() as directory,
        pytest.MonkeyPatch.context() as patch,
    ):
        acquired = _verified_acquisition(
            Path(directory),
            patch,
        )

        trusted_pin = acquired.fingerprint

        malformed: object = (1,)

        for _ in range(30):
            malformed = (malformed, malformed)

        forged = replace(
            acquired,
            native_warning_pages=cast(
                tuple[int, ...],
                malformed,
            ),
        )

        try:
            conversion.convert_private_pdf(
                forged,
                expected_acquisition_fingerprint=trusted_pin,
            )

        except conversion.PDFChapterTextError as error:
            _assert_fixed_error(error)
            return

        raise AssertionError("malformed warning DAG was accepted")


def test_warning_tuple_dag_rejects_with_bounded_work() -> None:
    context = multiprocessing.get_context("spawn")

    process = context.Process(
        target=_dag_bomb_child,
    )

    process.start()

    try:
        process.join(timeout=20.0)

        assert not process.is_alive(), "conversion failed to bound malformed graph traversal"

        assert process.exitcode == 0

    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=5.0)

        process.close()


def test_snapshot_node_budget_rejects_without_unbounded_traversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    trusted_pin = acquired.fingerprint

    monkeypatch.setattr(
        conversion,
        "_MAX_CONVERSION_SNAPSHOT_NODES",
        1,
    )

    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion.convert_private_pdf(
            acquired,
            expected_acquisition_fingerprint=trusted_pin,
        )

    _assert_fixed_error(excinfo.value)


def test_concrete_snapshot_keeps_canonical_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    owned = conversion._own_concrete_acquisition(acquired)

    assert owned == acquired
    assert owned.fingerprint == acquired.fingerprint

    assert conversion._concrete_acquisition_fingerprint(owned) == acquired.fingerprint


def test_snapshot_rejects_wrong_type_inside_warning_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    forged = replace(
        acquired,
        native_warning_pages=cast(
            tuple[int, ...],
            (True,),
        ),
    )

    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion._own_concrete_acquisition(forged)

    _assert_fixed_error(excinfo.value)


def test_snapshot_rejects_record_in_scalar_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = _verified_acquisition(
        tmp_path,
        monkeypatch,
    )

    changed = replace(
        acquired,
        provenance=replace(
            acquired.provenance,
            source_sha256=cast(
                str,
                acquired.extraction.evidence,
            ),
        ),
    )

    with pytest.raises(conversion.PDFChapterTextError) as excinfo:
        conversion._own_concrete_acquisition(changed)

    _assert_fixed_error(excinfo.value)
