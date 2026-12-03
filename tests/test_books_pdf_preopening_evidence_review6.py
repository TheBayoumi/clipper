"""Regression tests for searched pre-opening structural page evidence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace

import pytest
from test_books_pdf_list_assembly_review5 import (
    CONFIG,
    SOURCE_SHA,
    body_line,
    chapter_page,
    contents_page,
    raw_page,
)

from clipper.books import pdf_chapters as pdf


def _document(
    *,
    gap_pages: int = 2,
    expected: int | None = None,
) -> tuple[tuple[pdf.PageDict, ...], pdf.LayoutConfig]:
    intervening = tuple(
        raw_page(
            [
                body_line(
                    "Synthetic introductory material.",
                    y=70.0,
                ),
                body_line(
                    "Additional clean introductory text.",
                    y=110.0,
                ),
            ]
        )
        for _ in range(gap_pages)
    )

    pages = (
        contents_page(),
        *intervening,
        chapter_page(
            [
                body_line(
                    "Additional synthetic chapter text.",
                    y=200.0,
                ),
            ]
        ),
    )

    config = replace(
        CONFIG,
        body_end_page_exclusive=len(pages) + 1,
        expected_chapter_count=expected,
    )

    return pages, config


def _extract(
    *,
    gap_pages: int = 2,
    expected: int | None = None,
    warned: tuple[int, ...] = (),
) -> pdf.ExtractionResult:
    pages, config = _document(
        gap_pages=gap_pages,
        expected=expected,
    )

    return pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
        chapter_numbers=(1,),
        warned_pages=warned,
    )


@pytest.mark.parametrize("expected", [None, 1])
def test_clean_preopening_interval_is_structural_evidence(
    expected: int | None,
) -> None:
    result = _extract(
        expected=expected,
    )

    evidence = result.evidence

    assert evidence.contents_range_pages == (1,)
    assert evidence.searched_pre_opening_pages == (2, 3)

    assert evidence.chapter_ranges[0].first_page == 4

    assert evidence.used_pages == frozenset({1, 2, 3, 4})

    assert (
        pdf.validate_extraction_evidence(
            result,
            page_count=4,
        )
        == evidence.used_pages
    )


@pytest.mark.parametrize(
    "warned",
    [
        (2,),
        (3,),
        (2, 3),
    ],
)
@pytest.mark.parametrize("expected", [None, 1])
def test_warned_preopening_page_is_fatal_in_both_modes(
    warned: tuple[int, ...],
    expected: int | None,
) -> None:
    with pytest.raises(
        pdf.WarnedStructuralPageError,
    ) as excinfo:
        _extract(
            expected=expected,
            warned=warned,
        )

    assert str(excinfo.value) == ("private PDF parser emitted native diagnostics")


def test_pinned_count_only_tolerates_configured_contents_warning() -> None:
    result = _extract(
        expected=1,
        warned=(1,),
    )

    assert result.evidence.expected_chapter_count == 1
    assert result.evidence.contents_range_pages == (1,)

    assert result.evidence.searched_pre_opening_pages == (
        2,
        3,
    )

    assert result.evidence.used_pages == frozenset({1, 2, 3, 4})


@pytest.mark.parametrize(
    "warned",
    [
        (1, 2),
        (1, 3),
        (1, 2, 3),
    ],
)
def test_tolerated_contents_warning_does_not_mask_preopening_warning(
    warned: tuple[int, ...],
) -> None:
    with pytest.raises(
        pdf.WarnedStructuralPageError,
    ) as excinfo:
        _extract(
            expected=1,
            warned=warned,
        )

    assert str(excinfo.value) == ("private PDF parser emitted native diagnostics")


def test_strict_contents_warning_behavior_remains_unchanged() -> None:
    with pytest.raises(pdf.WarnedStructuralPageError):
        _extract(
            expected=None,
            warned=(1,),
        )


def test_shared_warning_validator_rejects_preopening_warning() -> None:
    result = _extract(expected=1)

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf.validate_structural_warnings(
            result.evidence,
            warned_pages=(2,),
            page_count=4,
        )

    assert str(excinfo.value) == ("private PDF parser emitted native diagnostics")


def test_shared_warning_validator_preserves_contents_exception() -> None:
    result = _extract(expected=1)

    pdf.validate_structural_warnings(
        result.evidence,
        warned_pages=(1,),
        page_count=4,
    )


def test_searched_interval_does_not_depend_on_contributing_entry_page() -> None:
    evidence = pdf.ExtractionEvidence(
        contents_entry_pages=(1,),
        contents_range_pages=(1, 2),
        chapter_ranges=(
            pdf.ChapterMapEvidence(
                chapter_number=1,
                first_page=5,
                last_page=6,
                excluded_pages=(),
            ),
        ),
        expected_chapter_count=1,
    )

    assert evidence.searched_pre_opening_pages == (
        3,
        4,
    )

    assert evidence.used_pages == frozenset({1, 2, 3, 4, 5, 6})

    # Page 2 is configured contents despite contributing no entry.
    pdf.validate_structural_warnings(
        evidence,
        warned_pages=(2,),
        page_count=6,
    )

    # Page 3 is searched structural evidence, not configured contents.
    with pytest.raises(pdf.WarnedStructuralPageError):
        pdf.validate_structural_warnings(
            evidence,
            warned_pages=(3,),
            page_count=6,
        )


@pytest.mark.parametrize("expected", [None, 1])
def test_no_preopening_gap_preserves_existing_used_pages(
    expected: int | None,
) -> None:
    result = _extract(
        gap_pages=0,
        expected=expected,
    )

    evidence = result.evidence

    assert evidence.searched_pre_opening_pages == ()
    assert evidence.contents_range_pages == (1,)
    assert evidence.chapter_ranges[0].first_page == 2
    assert evidence.used_pages == frozenset({1, 2})


def test_single_preopening_page_is_included() -> None:
    result = _extract(
        gap_pages=1,
    )

    assert result.evidence.searched_pre_opening_pages == (2,)

    assert result.evidence.used_pages == frozenset({1, 2, 3})


def test_derived_interval_excludes_first_opening_page() -> None:
    result = _extract()

    evidence = result.evidence
    opening_page = evidence.chapter_ranges[0].first_page

    assert opening_page not in evidence.searched_pre_opening_pages
    assert opening_page in evidence.used_pages


def test_derived_interval_excludes_configured_contents_pages() -> None:
    result = _extract()

    evidence = result.evidence

    assert not set(evidence.searched_pre_opening_pages).intersection(evidence.contents_range_pages)


def test_incomplete_contents_evidence_cannot_authorize_warning() -> None:
    result = _extract(expected=1)

    malformed = replace(
        result.evidence,
        contents_range_pages=(),
    )

    assert malformed.searched_pre_opening_pages == ()

    with pytest.raises(pdf.ExtractionError):
        pdf.validate_structural_warnings(
            malformed,
            warned_pages=(2,),
            page_count=4,
        )


def test_incomplete_chapter_map_cannot_authorize_warning() -> None:
    result = _extract(expected=1)

    malformed = replace(
        result.evidence,
        chapter_ranges=(),
    )

    assert malformed.searched_pre_opening_pages == ()

    with pytest.raises(pdf.ExtractionError):
        pdf.validate_structural_warnings(
            malformed,
            warned_pages=(2,),
            page_count=4,
        )


def test_overlapping_first_opening_still_fails_map_validation() -> None:
    result = _extract(expected=1)

    malformed = replace(
        result.evidence,
        chapter_ranges=(
            replace(
                result.evidence.chapter_ranges[0],
                first_page=1,
            ),
        ),
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"range is invalid or overlapping",
    ):
        pdf.validate_structural_warnings(
            malformed,
            warned_pages=(1,),
            page_count=4,
        )


# Canonical identity compatibility.


def test_strict_evidence_to_dict_preserves_exact_legacy_record() -> None:
    result = _extract(
        expected=None,
    )

    evidence = result.evidence

    legacy = {
        "contents_entry_pages": evidence.contents_entry_pages,
        "chapter_ranges": tuple(asdict(chapter) for chapter in evidence.chapter_ranges),
        "contents_range_pages": evidence.contents_range_pages,
        "terminal_boundary_page": evidence.terminal_boundary_page,
    }

    assert evidence.to_dict() == legacy

    assert "expected_chapter_count" not in evidence.to_dict()
    assert "searched_pre_opening_pages" not in evidence.to_dict()


def test_strict_evidence_serialized_bytes_are_unchanged() -> None:
    result = _extract(
        expected=None,
    )

    evidence = result.evidence

    legacy = asdict(evidence)
    legacy.pop("expected_chapter_count")
    legacy.pop("warned_page_verifications")

    def encode(record: object) -> bytes:
        return json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

    assert encode(evidence.to_dict()) == encode(legacy)


def test_pinned_evidence_serialization_is_also_unchanged() -> None:
    result = _extract(expected=1)

    evidence = result.evidence

    legacy = asdict(evidence)
    legacy.pop("warned_page_verifications")
    assert evidence.to_dict() == legacy
    assert evidence.to_dict()["expected_chapter_count"] == 1

    assert "searched_pre_opening_pages" not in evidence.to_dict()


def test_strict_extraction_fingerprint_preserves_existing_record() -> None:
    result = _extract(
        expected=None,
    )

    legacy_evidence = asdict(result.evidence)
    legacy_evidence.pop("expected_chapter_count")
    legacy_evidence.pop("warned_page_verifications")

    legacy_record = result.diagnostics()
    legacy_record["evidence"] = legacy_evidence

    encoded = json.dumps(
        legacy_record,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    assert result.fingerprint == hashlib.sha256(encoded).hexdigest()


def test_derived_interval_endpoints_remain_fingerprint_bound() -> None:
    result = _extract(
        expected=1,
    )

    changed = replace(
        result,
        evidence=replace(
            result.evidence,
            chapter_ranges=(
                replace(
                    result.evidence.chapter_ranges[0],
                    first_page=3,
                ),
            ),
        ),
    )

    assert result.evidence.searched_pre_opening_pages == (2, 3)
    assert changed.evidence.searched_pre_opening_pages == (2,)

    assert changed.fingerprint != result.fingerprint


def test_clean_preopening_pages_do_not_change_chapter_content_by_mode() -> None:
    strict = _extract(
        expected=None,
    )

    pinned = _extract(
        expected=1,
    )

    assert strict.chapters == pinned.chapters
    assert strict.body_size == pinned.body_size

    assert strict.evidence.chapter_ranges == pinned.evidence.chapter_ranges

    assert strict.evidence.used_pages == pinned.evidence.used_pages
