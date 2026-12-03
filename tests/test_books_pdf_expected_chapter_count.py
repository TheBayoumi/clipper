"""Synthetic regression tests for owner-pinned chapter count policy."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from test_books_pdf_complete_evidence import (
    RAW,
    SOURCE_SHA,
    evidence_document,
)
from test_books_pdf_warning_inputs import terminal_document

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapter_text as conversion
from clipper.books import pdf_chapters as pdf

EXPECTED_COUNT = 3


def extract_document(
    *,
    expected: int | None = None,
    warned: tuple[int, ...] = (),
    selected: tuple[int, ...] | None = None,
) -> pdf.ExtractionResult:
    pages, config = evidence_document()

    return pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=replace(
            config,
            expected_chapter_count=expected,
        ),
        chapter_numbers=selected,
        warned_pages=warned,
    )


def acquire_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    expected: int | None = None,
    warned: tuple[int, ...] = (),
    selected: tuple[int, ...] | None = None,
) -> pdf_acquisition.AcquiredPrivatePDF:
    pages, config = evidence_document()

    candidate = pdf_acquisition.PrivatePDFCandidate(
        book_id="synthetic-count",
        title="Synthetic Book",
        author="Synthetic Author",
        edition_identity="synthetic-edition",
        expected_sha256=SOURCE_SHA,
        expected_bytes=len(RAW),
        expected_pages=len(pages),
    )

    path = tmp_path / "synthetic.pdf"
    path.write_bytes(RAW)

    def native_boundary(
        raw: bytes,
        *,
        expected_pages: int,
    ) -> tuple[tuple[pdf.PageDict, ...], tuple[int, ...]]:
        assert raw == RAW
        assert expected_pages == len(pages)

        return tuple(pages), warned

    monkeypatch.setattr(
        pdf_acquisition,
        "_page_dictionaries_with_diagnostics",
        native_boundary,
    )

    return pdf_acquisition.acquire_private_pdf(
        path,
        candidate,
        config=replace(
            config,
            expected_chapter_count=expected,
        ),
        chapter_numbers=selected,
    )


def test_expected_count_defaults_to_strict_policy() -> None:
    _, config = evidence_document()

    assert config.expected_chapter_count is None


def test_warned_noncontributing_contents_with_correct_count_is_accepted() -> None:
    result = extract_document(
        expected=EXPECTED_COUNT,
        warned=(1,),
        selected=(1,),
    )

    assert len(result.chapters) == 1
    assert len(result.evidence.chapter_ranges) == EXPECTED_COUNT

    assert result.evidence.expected_chapter_count == EXPECTED_COUNT
    assert result.evidence.contents_entry_pages == (2,)
    assert result.evidence.contents_range_pages == (1, 2)

    assert 1 in result.evidence.used_pages


@pytest.mark.parametrize("expected", [1, 2, 4, 20])
def test_warned_contents_with_incorrect_count_is_rejected(
    expected: int,
) -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"PDF expected chapter count mismatch",
    ):
        extract_document(
            expected=expected,
            warned=(1,),
            selected=(1,),
        )


def test_warned_contents_without_expected_count_is_rejected() -> None:
    with pytest.raises(
        pdf.WarnedStructuralPageError,
        match=r"native diagnostics",
    ):
        extract_document(
            warned=(1,),
            selected=(1,),
        )


def test_explicit_none_preserves_default_warning_rejection() -> None:
    with pytest.raises(pdf.WarnedStructuralPageError):
        extract_document(
            expected=None,
            warned=(1,),
        )


def test_clean_book_is_accepted_in_both_modes() -> None:
    strict = extract_document()

    pinned = extract_document(
        expected=EXPECTED_COUNT,
    )

    assert strict.chapters == pinned.chapters
    assert strict.body_size == pinned.body_size

    assert strict.evidence.chapter_ranges == pinned.evidence.chapter_ranges

    assert strict.evidence.used_pages == pinned.evidence.used_pages


def test_clean_book_with_incorrect_expected_count_is_rejected() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"expected chapter count mismatch",
    ):
        extract_document(
            expected=EXPECTED_COUNT + 1,
        )


@pytest.mark.parametrize(
    "selected",
    [
        None,
        (1,),
        (2,),
        (1, 3),
        (1, 2, 3),
    ],
)
def test_expected_count_is_independent_of_selected_chapters(
    selected: tuple[int, ...] | None,
) -> None:
    result = extract_document(
        expected=EXPECTED_COUNT,
        warned=(1,),
        selected=selected,
    )

    assert len(result.evidence.chapter_ranges) == EXPECTED_COUNT

    expected_selected = (1, 2, 3) if selected is None else selected

    assert tuple(chapter.number for chapter in result.chapters) == expected_selected


@pytest.mark.parametrize(
    "expected",
    [
        0,
        -1,
        True,
        False,
        pdf.MAX_PAGES + 1,
    ],
)
def test_invalid_expected_count_configuration_is_rejected(
    expected: int,
) -> None:
    pages, config = evidence_document()

    invalid = replace(
        config,
        expected_chapter_count=expected,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"invalid expected PDF chapter count",
    ):
        invalid.validate(len(pages))


def test_default_config_hash_preserves_pre_amendment_record() -> None:
    _, config = evidence_document()

    legacy = asdict(config)
    legacy.pop("expected_chapter_count")

    encoded = json.dumps(
        legacy,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    expected = hashlib.sha256(encoded).hexdigest()

    assert pdf.layout_config_sha256(config) == expected


def test_pinned_count_participates_in_config_hash() -> None:
    _, config = evidence_document()

    first = replace(
        config,
        expected_chapter_count=EXPECTED_COUNT,
    )

    second = replace(
        config,
        expected_chapter_count=EXPECTED_COUNT + 1,
    )

    assert pdf.layout_config_sha256(first) != pdf.layout_config_sha256(second)


def test_default_evidence_serialization_preserves_previous_shape() -> None:
    result = extract_document()

    legacy = asdict(result.evidence)
    legacy.pop("expected_chapter_count")
    legacy.pop("warned_page_verifications")

    assert result.evidence.to_dict() == legacy
    assert result.diagnostics()["evidence"] == legacy


def test_default_extraction_fingerprint_preserves_previous_record() -> None:
    result = extract_document()

    legacy_evidence = asdict(result.evidence)
    legacy_evidence.pop("expected_chapter_count")
    legacy_evidence.pop("warned_page_verifications")

    legacy = {
        "schema": pdf.SCHEMA,
        "source_sha256": result.source_sha256,
        "config_sha256": result.config_sha256,
        "resolution_sha256": result.resolution_sha256,
        "body_size": result.body_size,
        "chapters": [chapter.diagnostics.to_dict() for chapter in result.chapters],
        "evidence": legacy_evidence,
    }

    encoded = json.dumps(
        legacy,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    assert result.fingerprint == hashlib.sha256(encoded).hexdigest()


def test_pinned_count_participates_in_extraction_evidence() -> None:
    result = extract_document(
        expected=EXPECTED_COUNT,
    )

    assert result.evidence.to_dict()["expected_chapter_count"] == (EXPECTED_COUNT)

    changed = replace(
        result,
        evidence=replace(
            result.evidence,
            expected_chapter_count=EXPECTED_COUNT + 1,
        ),
    )

    assert changed.fingerprint != result.fingerprint


@pytest.mark.parametrize(
    "warned",
    [
        (3,),
        (4,),
        (5,),
        (6,),
        (1, 3),
        (1, 5),
    ],
)
def test_expected_count_does_not_authorize_chapter_warnings(
    warned: tuple[int, ...],
) -> None:
    with pytest.raises(
        pdf.WarnedStructuralPageError,
        match=r"native diagnostics",
    ):
        extract_document(
            expected=EXPECTED_COUNT,
            warned=warned,
            selected=(1,),
        )


def test_expected_count_does_not_authorize_terminal_warning() -> None:
    pages, config = terminal_document()

    with pytest.raises(
        pdf.WarnedStructuralPageError,
        match=r"native diagnostics",
    ):
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=replace(
                config,
                expected_chapter_count=EXPECTED_COUNT,
            ),
            chapter_numbers=(1,),
            warned_pages=(len(pages),),
        )


def test_warned_contributing_contents_can_pass_pinned_count_policy() -> None:
    result = extract_document(
        expected=EXPECTED_COUNT,
        warned=(2,),
    )

    assert len(result.chapters) == EXPECTED_COUNT
    assert 2 in result.evidence.contents_entry_pages
    assert 2 in result.evidence.used_pages


def test_tolerated_contents_warning_remains_excluded_from_lexicon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = pdf.build_lexicon
    observed_pages: list[int] = []

    def tracked(
        pages: Sequence[pdf.Page],
    ) -> pdf.HyphenLexicon:
        observed_pages.extend(page.number for page in pages)

        return original(pages)

    monkeypatch.setattr(
        pdf,
        "build_lexicon",
        tracked,
    )

    result = extract_document(
        expected=EXPECTED_COUNT,
        warned=(1,),
    )

    assert 1 not in observed_pages
    assert 1 in result.evidence.used_pages
    assert 2 in observed_pages


def test_count_is_checked_before_chapter_drafting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(
        *args: object,
        **kwargs: object,
    ) -> list[pdf._DraftBlock]:
        pytest.fail("incorrect complete-map count must precede drafting")

    monkeypatch.setattr(
        pdf,
        "_draft_chapter",
        forbidden,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"expected chapter count mismatch",
    ):
        extract_document(
            expected=EXPECTED_COUNT + 1,
            warned=(1,),
        )


def test_strict_mode_still_rejects_contents_before_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(
        *args: object,
        **kwargs: object,
    ) -> tuple[
        tuple[pdf.ChapterTitle, ...],
        tuple[int, ...],
    ]:
        pytest.fail("strict warned contents must reject before parsing")

    monkeypatch.setattr(
        pdf,
        "_parse_contents_with_evidence",
        forbidden,
    )

    with pytest.raises(pdf.WarnedStructuralPageError):
        extract_document(warned=(1,))


def test_pinned_mode_validates_complete_map_before_warning_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = pdf.locate_chapters

    def invalid_map(
        pages: Sequence[pdf.Page],
        titles: Sequence[pdf.ChapterTitle],
        body_size: float,
        config: pdf.LayoutConfig,
    ) -> tuple[pdf.ChapterRange, ...]:
        ranges = original(
            pages,
            titles,
            body_size,
            config,
        )

        return (
            ranges[0],
            replace(
                ranges[1],
                first_page=ranges[1].first_page + 1,
            ),
            ranges[2],
        )

    monkeypatch.setattr(
        pdf,
        "locate_chapters",
        invalid_map,
    )

    with pytest.raises(pdf.ExtractionError):
        extract_document(
            expected=EXPECTED_COUNT,
            warned=(1,),
        )


def test_correct_count_does_not_override_noncontiguous_chapter_map() -> None:
    result = extract_document(expected=EXPECTED_COUNT)
    ranges = result.evidence.chapter_ranges

    changed = replace(
        result.evidence,
        chapter_ranges=(
            ranges[0],
            replace(
                ranges[1],
                first_page=5,
                last_page=5,
                excluded_pages=(),
            ),
            ranges[2],
        ),
    )

    assert len(changed.chapter_ranges) == EXPECTED_COUNT

    with pytest.raises(
        pdf.ExtractionError,
        match=r"unexplained page gap",
    ):
        pdf.validate_structural_warnings(
            changed,
            warned_pages=(1,),
            page_count=6,
        )


def test_correct_count_does_not_override_invalid_numbering() -> None:
    result = extract_document(expected=EXPECTED_COUNT)
    ranges = result.evidence.chapter_ranges

    changed = replace(
        result.evidence,
        chapter_ranges=(
            ranges[0],
            replace(
                ranges[1],
                chapter_number=9,
            ),
            ranges[2],
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"numbering is incomplete",
    ):
        pdf.validate_structural_warnings(
            changed,
            warned_pages=(1,),
            page_count=6,
        )


def test_correct_count_does_not_override_exclusion_consistency() -> None:
    result = extract_document(expected=EXPECTED_COUNT)
    ranges = result.evidence.chapter_ranges

    changed = replace(
        result.evidence,
        chapter_ranges=(
            ranges[0],
            replace(
                ranges[1],
                excluded_pages=(6,),
            ),
            ranges[2],
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"excluded evidence inventory is inconsistent",
    ):
        pdf.validate_structural_warnings(
            changed,
            warned_pages=(1,),
            page_count=6,
        )


def test_correct_count_does_not_override_terminal_boundary_validation() -> None:
    result = extract_document(expected=EXPECTED_COUNT)

    changed = replace(
        result.evidence,
        terminal_boundary_page=6,
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"terminal boundary evidence is invalid or nonadjacent",
    ):
        pdf.validate_structural_warnings(
            changed,
            warned_pages=(1,),
            page_count=7,
        )


def test_selected_chapter_validation_remains_active() -> None:
    result = extract_document(
        expected=EXPECTED_COUNT,
        warned=(1,),
        selected=(1,),
    )

    changed = replace(
        result,
        chapters=(
            replace(
                result.chapters[0],
                last_page=4,
            ),
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"selected chapter disagrees",
    ):
        pdf.validate_extraction_evidence(
            changed,
            page_count=6,
        )


def test_contents_interval_subset_validation_remains_active() -> None:
    result = extract_document(expected=EXPECTED_COUNT)

    changed = replace(
        result,
        evidence=replace(
            result.evidence,
            contents_range_pages=(1,),
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"PDF contents entry evidence lies outside configured interval",
    ):
        pdf.validate_extraction_evidence(
            changed,
            page_count=6,
        )


def test_acquisition_retains_tolerated_warning_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        expected=EXPECTED_COUNT,
        warned=(1,),
        selected=(1,),
    )

    assert acquired.native_warning_pages == (1,)

    assert acquired.extraction.evidence.contents_range_pages == (
        1,
        2,
    )

    assert acquired.extraction.evidence.expected_chapter_count == (EXPECTED_COUNT)

    assert 1 in acquired.extraction.evidence.used_pages

    assert tuple(number for number, _digest in acquired.excluded_text_digests) == (5,)

    assert acquired.provenance.page_inventory_sha256 == pdf_acquisition.inventory_fingerprint(
        acquired.excluded_text_digests,
        (1,),
    )


def test_tolerated_warning_survives_conversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        expected=EXPECTED_COUNT,
        warned=(1,),
        selected=(1,),
    )

    trusted_pin = acquired.fingerprint

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=trusted_pin,
    )

    assert len(book.sections) == 1
    assert book.sections[0].chapter_id == "pdf-chapter-0001"

    assert book.source.authorization_status == "unverified"
    assert book.excluded_pages == ()


def test_conversion_projects_selected_exclusions_with_tolerated_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        expected=EXPECTED_COUNT,
        warned=(1,),
        selected=(2,),
    )

    book = conversion.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=acquired.fingerprint,
    )

    assert len(book.sections) == 1

    assert tuple(item.page_number for item in book.excluded_pages) == (5,)


def test_acquisition_without_expected_count_still_rejects_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"native diagnostics",
    ):
        acquire_document(
            tmp_path,
            monkeypatch,
            warned=(1,),
        )


def test_acquisition_with_incorrect_expected_count_rejects_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"expected chapter count mismatch",
    ):
        acquire_document(
            tmp_path,
            monkeypatch,
            expected=EXPECTED_COUNT + 1,
            warned=(1,),
        )


def test_clean_booktext_content_is_unchanged_in_both_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strict = acquire_document(
        tmp_path,
        monkeypatch,
        selected=(1, 2),
    )

    pinned = acquire_document(
        tmp_path,
        monkeypatch,
        expected=EXPECTED_COUNT,
        selected=(1, 2),
    )

    first = conversion.convert_private_pdf(
        strict,
        expected_acquisition_fingerprint=strict.fingerprint,
    )

    second = conversion.convert_private_pdf(
        pinned,
        expected_acquisition_fingerprint=pinned.fingerprint,
    )

    assert first.blocks == second.blocks
    assert first.sections == second.sections
    assert first.images == second.images
    assert first.excluded_pages == second.excluded_pages
    assert first.total_word_count == second.total_word_count

    assert strict.fingerprint != pinned.fingerprint


def test_tolerated_warning_cannot_be_removed_and_rehashed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        expected=EXPECTED_COUNT,
        warned=(1,),
        selected=(1,),
    )

    trusted_pin = acquired.fingerprint

    changed = replace(
        acquired,
        native_warning_pages=(),
        provenance=replace(
            acquired.provenance,
            page_inventory_sha256=(
                pdf_acquisition.inventory_fingerprint(
                    acquired.excluded_text_digests,
                    (),
                )
            ),
        ),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=trusted_pin,
        )


def test_expected_count_exception_cannot_be_added_after_acquisition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        selected=(1,),
    )

    trusted_pin = acquired.fingerprint

    _, config = evidence_document()

    pinned_config = replace(
        config,
        expected_chapter_count=EXPECTED_COUNT,
    )

    extraction = replace(
        acquired.extraction,
        config_sha256=pdf.layout_config_sha256(pinned_config),
        evidence=replace(
            acquired.extraction.evidence,
            expected_chapter_count=EXPECTED_COUNT,
        ),
    )

    changed = replace(
        acquired,
        extraction=extraction,
        native_warning_pages=(1,),
        provenance=replace(
            acquired.provenance,
            config_sha256=extraction.config_sha256,
            extraction_sha256=extraction.fingerprint,
            page_inventory_sha256=(
                pdf_acquisition.inventory_fingerprint(
                    acquired.excluded_text_digests,
                    (1,),
                )
            ),
        ),
    )

    assert changed.fingerprint != trusted_pin

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=trusted_pin,
        )


def test_conversion_rejects_bound_warning_on_unselected_chapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        expected=EXPECTED_COUNT,
        warned=(1,),
        selected=(1,),
    )

    changed = replace(
        acquired,
        native_warning_pages=(1, 4),
        provenance=replace(
            acquired.provenance,
            page_inventory_sha256=(
                pdf_acquisition.inventory_fingerprint(
                    acquired.excluded_text_digests,
                    (1, 4),
                )
            ),
        ),
    )

    # Use an internally consistent synthetic pin here to exercise the
    # structural warning gate independently of trusted-pin rejection.
    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"private PDF parser emitted native diagnostics",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=changed.fingerprint,
        )


def test_conversion_rejects_invalid_expected_count_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquired = acquire_document(
        tmp_path,
        monkeypatch,
        expected=EXPECTED_COUNT,
        warned=(1,),
    )

    extraction = replace(
        acquired.extraction,
        evidence=replace(
            acquired.extraction.evidence,
            expected_chapter_count=EXPECTED_COUNT + 1,
        ),
    )

    changed = replace(
        acquired,
        extraction=extraction,
        provenance=replace(
            acquired.provenance,
            extraction_sha256=extraction.fingerprint,
        ),
    )

    with pytest.raises(
        conversion.PDFChapterTextError,
        match=r"structural evidence is invalid",
    ):
        conversion.convert_private_pdf(
            changed,
            expected_acquisition_fingerprint=changed.fingerprint,
        )


def test_acquisition_rejects_extraction_config_fingerprint_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = pdf.extract_chapters

    def changed_extraction(
        page_dicts: Sequence[pdf.PageDict],
        *,
        source_sha256: str,
        config: pdf.LayoutConfig,
        resolutions: pdf.HyphenResolutions | None = None,
        chapter_numbers: Sequence[int] | None = None,
        warned_pages: tuple[int, ...] = (),
        verification_provider: pdf.PageVerificationProvider | None = None,
    ) -> pdf.ExtractionResult:
        result = original(
            page_dicts,
            source_sha256=source_sha256,
            config=config,
            resolutions=resolutions,
            chapter_numbers=chapter_numbers,
            warned_pages=warned_pages,
            verification_provider=verification_provider,
        )

        return replace(
            result,
            config_sha256="f" * 64,
        )

    monkeypatch.setattr(
        pdf,
        "extract_chapters",
        changed_extraction,
    )

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"extraction provenance mismatch",
    ):
        acquire_document(
            tmp_path,
            monkeypatch,
            expected=EXPECTED_COUNT,
        )


def test_acquisition_rejects_independently_declared_count_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = pdf.extract_chapters

    def changed_extraction(
        page_dicts: Sequence[pdf.PageDict],
        *,
        source_sha256: str,
        config: pdf.LayoutConfig,
        resolutions: pdf.HyphenResolutions | None = None,
        chapter_numbers: Sequence[int] | None = None,
        warned_pages: tuple[int, ...] = (),
        verification_provider: pdf.PageVerificationProvider | None = None,
    ) -> pdf.ExtractionResult:
        result = original(
            page_dicts,
            source_sha256=source_sha256,
            config=config,
            resolutions=resolutions,
            chapter_numbers=chapter_numbers,
            warned_pages=warned_pages,
            verification_provider=verification_provider,
        )

        return replace(
            result,
            evidence=replace(
                result.evidence,
                expected_chapter_count=EXPECTED_COUNT,
            ),
        )

    monkeypatch.setattr(
        pdf,
        "extract_chapters",
        changed_extraction,
    )

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"chapter count evidence disagrees with configuration",
    ):
        acquire_document(
            tmp_path,
            monkeypatch,
            expected=None,
        )
