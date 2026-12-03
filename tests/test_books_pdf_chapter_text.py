"""Synthetic private PDF to canonical BookText conversion tests."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import replace
from typing import Any

import pytest

from clipper.books import faithful, pdf_acquisition, pdf_chapter_text, pdf_chapters

SHA = hashlib.sha256(b"synthetic-source").hexdigest()
IMAGE_DATA = b"synthetic-image"
IMAGE_SHA = hashlib.sha256(IMAGE_DATA).hexdigest()
EXCLUDED_SHA = hashlib.sha256(b"Synthetic divider").hexdigest()

CANDIDATE = pdf_acquisition.PrivatePDFCandidate(
    book_id="synthetic-book",
    title="Synthetic Book",
    author="Synthetic Author",
    edition_identity="synthetic-edition",
    expected_sha256=SHA,
    expected_bytes=1000,
    expected_pages=10,
)


def text_block(
    ordinal: int,
    kind: pdf_chapters.BlockKind,
    text: str,
    *,
    number: int = 1,
    page: int = 2,
) -> pdf_chapters.ExtractedBlock:
    section_id = f"pdf-chapter-{number:04d}"

    return pdf_chapters.ExtractedBlock(
        anchor=f"{section_id}:b{ordinal:04d}",
        section_id=section_id,
        kind=kind,
        text=text,
        first_page=page,
        last_page=page,
    )


def image_block(
    ordinal: int,
    *,
    number: int = 1,
    page: int = 2,
) -> pdf_chapters.ExtractedBlock:
    return replace(
        text_block(
            ordinal,
            "image",
            "",
            number=number,
            page=page,
        ),
        image_sha256=IMAGE_SHA,
        image_data=IMAGE_DATA,
        image_extension="png",
    )


def content_digest(
    blocks: tuple[pdf_chapters.ExtractedBlock, ...],
) -> str:
    return pdf_chapters.chapter_content_sha256(blocks)


def chapter(
    *,
    number: int = 1,
    page: int = 2,
    blocks: tuple[pdf_chapters.ExtractedBlock, ...] | None = None,
    excluded: tuple[int, ...] = (),
) -> pdf_chapters.ExtractedChapter:
    section_id = f"pdf-chapter-{number:04d}"
    title = "Synthetic Chapter"

    if blocks is None:
        blocks = (
            text_block(
                1,
                "h1",
                str(number),
                number=number,
                page=page,
            ),
            text_block(
                2,
                "h1",
                title,
                number=number,
                page=page,
            ),
            text_block(
                3,
                "p",
                "Blue stones surround a garden.",
                number=number,
                page=page,
            ),
        )

    diagnostics = pdf_chapters.ChapterDiagnostics(
        section_id=section_id,
        chapter_number=number,
        first_page=page,
        last_page=page,
        block_counts=tuple(sorted(Counter(block.kind for block in blocks).items())),
        word_count=sum(len(block.text.split()) for block in blocks),
        source_sha256=SHA,
        title_sha256=hashlib.sha256(title.encode()).hexdigest(),
        content_sha256=content_digest(blocks),
        repairs=(),
        hyphen_resolutions=(),
        warnings=(),
        excluded_pages=excluded,
    )

    return pdf_chapters.ExtractedChapter(
        number=number,
        section_id=section_id,
        title=title,
        first_page=page,
        last_page=page,
        blocks=blocks,
        diagnostics=diagnostics,
    )


def acquisition(
    *chapters: pdf_chapters.ExtractedChapter,
    excluded_digests: tuple[tuple[int, str], ...] = (),
    warned: tuple[int, ...] = (),
    evidence_chapters: tuple[pdf_chapters.ExtractedChapter, ...] | None = None,
) -> pdf_acquisition.AcquiredPrivatePDF:
    # Structural evidence always covers the complete mapped chapter map;
    # extraction.chapters may hold a selected subset of it.
    mapped = evidence_chapters if evidence_chapters is not None else chapters
    extraction = pdf_chapters.ExtractionResult(
        source_sha256=SHA,
        config_sha256="a" * 64,
        resolution_sha256="b" * 64,
        body_size=14.0,
        chapters=chapters,
        evidence=pdf_chapters.ExtractionEvidence(
            contents_entry_pages=(1,),
            contents_range_pages=(1,),
            chapter_ranges=tuple(
                pdf_chapters.ChapterMapEvidence(
                    chapter_number=ch.number,
                    first_page=ch.first_page,
                    last_page=ch.last_page,
                    excluded_pages=ch.diagnostics.excluded_pages,
                )
                for ch in mapped
            ),
        ),
    )

    provenance = pdf_acquisition.PrivatePDFProvenance(
        candidate_fingerprint=CANDIDATE.fingerprint,
        source_sha256=SHA,
        observed_bytes=CANDIDATE.expected_bytes,
        observed_pages=CANDIDATE.expected_pages,
        config_sha256=extraction.config_sha256,
        resolution_sha256=extraction.resolution_sha256,
        extraction_sha256=extraction.fingerprint,
        page_inventory_sha256=pdf_acquisition.inventory_fingerprint(
            excluded_digests,
            warned,
        ),
    )

    return pdf_acquisition.AcquiredPrivatePDF(
        candidate=CANDIDATE,
        provenance=provenance,
        extraction=extraction,
        excluded_text_digests=excluded_digests,
        native_warning_pages=warned,
    )


def convert(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
    **kwargs: object,
) -> object:
    """Convert with the object's own pin; only legitimate consistent objects."""
    return pdf_chapter_text.convert_private_pdf(
        acquired,
        expected_acquisition_fingerprint=acquired.fingerprint,
        **kwargs,
    )


def test_pdf_conversion_preserves_canonical_block_kinds() -> None:
    blocks = (
        text_block(1, "h1", "1"),
        text_block(2, "h1", "Synthetic Chapter"),
        text_block(3, "p", "Synthetic paragraph."),
        text_block(4, "h2", "Synthetic heading"),
        text_block(5, "h3", "Synthetic subheading"),
        text_block(6, "caption", "Synthetic sidebar."),
        text_block(7, "figcaption", "Synthetic figure."),
        image_block(8),
    )

    acquired = acquisition(chapter(blocks=blocks))
    book = convert(acquired)

    assert book.source.source_kind == "private_user_supplied"
    assert book.source.authorization_status == "unverified"
    assert book.source.authorization_basis is None
    assert book.source.source_uri == f"urn:sha256:{SHA}"
    assert book.source.content_sha256 == SHA
    assert book.source_fingerprint == book.source.fingerprint
    assert book.content_sha256 == SHA

    assert book.parser_version == pdf_chapter_text.PARSER_VERSION
    assert book.recovery_status == "incomplete_recovery"

    assert len(book.sections) == 1

    section = book.sections[0]

    assert section.chapter_id == "pdf-chapter-0001"
    assert section.heading == "Synthetic Chapter"

    assert section.paragraphs == tuple(block.text for block in blocks if block.kind != "image")

    assert [block.kind for block in book.blocks] == [block.kind for block in blocks]

    assert [block.anchor for block in book.blocks] == [block.anchor for block in blocks]

    assert all(block.source_path == "pdf/page-0002" for block in book.blocks)

    assert book.total_word_count == sum(len(paragraph.split()) for paragraph in section.paragraphs)

    assert len(book.images) == 1

    asset = book.images[0]

    assert asset.asset_sha256 == IMAGE_SHA
    assert asset.media_type == "image/png"
    assert asset.byte_count == len(IMAGE_DATA)
    assert asset.review_status == "needs_review"
    assert asset.method == "none"

    assert len(asset.occurrences) == 1

    occurrence = asset.occurrences[0]

    assert occurrence.anchor == "pdf-chapter-0001:b0008"
    assert occurrence.source_path == "pdf/page-0002"
    assert occurrence.alt_text == ""


def test_existing_reading_projection_accepts_pdf_blocks() -> None:
    blocks = (
        text_block(1, "h1", "Synthetic Chapter"),
        text_block(2, "p", "Synthetic paragraph."),
        image_block(3),
    )

    book = convert(acquisition(chapter(blocks=blocks)))

    reading = tuple(faithful.reading_blocks(book))

    assert [block.anchor for block in reading] == [block.anchor for block in book.blocks]

    assert reading[0].origin == "source"
    assert reading[1].origin == "source"
    assert reading[2].origin == "unrecovered_image"
    assert reading[2].asset_sha256 == IMAGE_SHA


def test_identical_images_share_asset_but_preserve_occurrences() -> None:
    blocks = (
        text_block(1, "p", "Synthetic paragraph."),
        image_block(2),
        image_block(3),
    )

    book = convert(acquisition(chapter(blocks=blocks)))

    assert len(book.images) == 1

    assert [occurrence.anchor for occurrence in book.images[0].occurrences] == [
        "pdf-chapter-0001:b0002",
        "pdf-chapter-0001:b0003",
    ]


def test_selected_chapters_keep_original_numbers() -> None:
    full_map = tuple(chapter(number=n, page=n + 1) for n in range(1, 8))
    book = convert(
        acquisition(
            chapter(number=1, page=2),
            chapter(number=7, page=8),
            evidence_chapters=full_map,
        )
    )

    assert [section.chapter_id for section in book.sections] == [
        "pdf-chapter-0001",
        "pdf-chapter-0007",
    ]


def test_conversion_is_deterministic() -> None:
    acquired = acquisition(chapter())

    first = convert(acquired)
    second = convert(acquired)

    assert first == second
    assert first.fingerprint == second.fingerprint


@pytest.mark.parametrize(
    "changes",
    [
        {"source_kind": "archive_candidate"},
        {"authorization_status": "verified"},
        {"candidate_fingerprint": "c" * 64},
        {"source_sha256": "c" * 64},
        {"observed_bytes": 999},
        {"observed_pages": 9},
        {"config_sha256": "c" * 64},
        {"resolution_sha256": "c" * 64},
        {"extraction_sha256": "c" * 64},
    ],
)
def test_provenance_mismatch_is_rejected(
    changes: dict[str, Any],
) -> None:
    acquired = acquisition(chapter())

    invalid = replace(
        acquired,
        provenance=replace(acquired.provenance, **changes),
    )

    with pytest.raises(pdf_chapter_text.PDFChapterTextError):
        pdf_chapter_text.convert_private_pdf(
            invalid,
            expected_acquisition_fingerprint=acquired.fingerprint,
        )


@pytest.mark.parametrize(
    ("changes", "expected_message"),
    [
        ({"source_kind": "archive_candidate"}, "private PDF parser emitted native diagnostics"),
        ({"authorization_status": "verified"}, "private PDF parser emitted native diagnostics"),
        ({"candidate_fingerprint": "c" * 64}, "private PDF parser emitted native diagnostics"),
        ({"source_sha256": "c" * 64}, "private PDF acquisition provenance mismatch"),
        ({"observed_bytes": 999}, "private PDF acquisition provenance mismatch"),
        ({"observed_pages": 9}, "private PDF acquisition provenance mismatch"),
        ({"config_sha256": "c" * 64}, "private PDF acquisition provenance mismatch"),
        ({"resolution_sha256": "c" * 64}, "private PDF acquisition provenance mismatch"),
        ({"extraction_sha256": "c" * 64}, "private PDF parser emitted native diagnostics"),
    ],
)
def test_provenance_mismatch_with_matching_pin_reaches_semantic_check(
    changes: dict[str, Any],
    expected_message: str,
) -> None:
    acquired = acquisition(chapter())

    invalid = replace(
        acquired,
        provenance=replace(acquired.provenance, **changes),
    )

    with pytest.raises(
        pdf_chapter_text.PDFChapterTextError,
        match=expected_message,
    ):
        pdf_chapter_text.convert_private_pdf(
            invalid,
            expected_acquisition_fingerprint=invalid.fingerprint,
        )


def test_invalid_but_matching_provenance_digest_is_rejected() -> None:
    acquired = acquisition(chapter())

    extraction = replace(
        acquired.extraction,
        config_sha256="invalid",
    )

    provenance = replace(
        acquired.provenance,
        config_sha256="invalid",
        extraction_sha256=extraction.fingerprint,
    )

    invalid = replace(
        acquired,
        extraction=extraction,
        provenance=provenance,
    )

    with pytest.raises(
        pdf_chapter_text.PDFChapterTextError,
        match="private PDF parser emitted native diagnostics",
    ):
        pdf_chapter_text.convert_private_pdf(
            invalid,
            expected_acquisition_fingerprint=acquired.fingerprint,
        )


def test_empty_extraction_is_rejected() -> None:
    with pytest.raises(
        pdf_chapter_text.PDFChapterTextError,
        match="no chapters",
    ):
        convert(acquisition())


@pytest.mark.parametrize(
    "changes",
    [
        {"number": 0},
        {"number": True},
        {"section_id": "incorrect"},
        {"first_page": 0},
        {"last_page": 99},
        {"last_page": 1},
        {"title": ""},
        {"blocks": ()},
    ],
)
def test_invalid_chapter_identity(
    changes: dict[str, Any],
) -> None:
    invalid = replace(chapter(), **changes)

    with pytest.raises(pdf_chapter_text.PDFChapterTextError):
        convert(acquisition(invalid))


@pytest.mark.parametrize(
    "changes",
    [
        {"section_id": "incorrect"},
        {"chapter_number": 9},
        {"first_page": 1},
        {"last_page": 3},
        {"source_sha256": "c" * 64},
        {"title_sha256": "c" * 64},
        {"content_sha256": "c" * 64},
        {"block_counts": (("p", 99),)},
    ],
)
def test_inconsistent_chapter_diagnostics_are_rejected(
    changes: dict[str, Any],
) -> None:
    original = chapter()

    invalid = replace(
        original,
        diagnostics=replace(original.diagnostics, **changes),
    )

    with pytest.raises(pdf_chapter_text.PDFChapterTextError):
        convert(acquisition(invalid))


def test_chapter_order_cannot_be_reversed() -> None:
    with pytest.raises(pdf_chapter_text.PDFChapterTextError):
        convert(
            acquisition(
                chapter(number=2, page=5),
                chapter(number=1, page=7),
            )
        )


def test_chapters_cannot_overlap() -> None:
    with pytest.raises(pdf_chapter_text.PDFChapterTextError):
        convert(
            acquisition(
                chapter(number=1, page=5),
                chapter(number=2, page=5),
            )
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"anchor": "wrong-anchor"},
        {"section_id": "wrong-section"},
        {"kind": "pdf_text"},
        {"first_page": 1},
        {"last_page": 3},
        {"text": ""},
        {"image_sha256": IMAGE_SHA},
        {"image_data": IMAGE_DATA},
        {"image_extension": "png"},
    ],
)
def test_invalid_text_block(
    changes: dict[str, Any],
) -> None:
    invalid = replace(
        text_block(1, "p", "Synthetic paragraph."),
        **changes,
    )

    with pytest.raises(pdf_chapter_text.PDFChapterTextError):
        convert(acquisition(chapter(blocks=(invalid,))))


@pytest.mark.parametrize(
    "changes",
    [
        {"text": "Unexpected image text"},
        {"image_data": None},
        {"image_data": b""},
        {"image_sha256": "c" * 64},
        {"image_sha256": None},
        {"image_extension": None},
        {"image_extension": "unsupported"},
    ],
)
def test_invalid_image_payload(
    changes: dict[str, Any],
) -> None:
    invalid = replace(image_block(2), **changes)

    blocks = (
        text_block(1, "p", "Synthetic paragraph."),
        invalid,
    )

    with pytest.raises(pdf_chapter_text.PDFChapterTextError):
        convert(acquisition(chapter(blocks=blocks)))


def test_duplicate_image_metadata_conflict_is_rejected() -> None:
    blocks = (
        text_block(1, "p", "Synthetic paragraph."),
        image_block(2),
        replace(image_block(3), image_extension="jpeg"),
    )

    with pytest.raises(
        pdf_chapter_text.PDFChapterTextError,
        match="inconsistent asset metadata",
    ):
        convert(acquisition(chapter(blocks=blocks)))


def test_chapter_requires_body_paragraph() -> None:
    invalid = chapter(blocks=(text_block(1, "h1", "Synthetic Chapter"),))

    with pytest.raises(
        pdf_chapter_text.PDFChapterTextError,
        match="no body paragraphs",
    ):
        convert(acquisition(invalid))


def test_excluded_page_has_actual_observed_text_digest() -> None:
    acquired = acquisition(
        chapter(excluded=(3,)),
        excluded_digests=((3, EXCLUDED_SHA),),
    )

    book = convert(acquired)

    assert len(book.excluded_pages) == 1

    excluded = book.excluded_pages[0]

    assert excluded.page_number == 3
    assert excluded.reason == "trailing_part_divider"
    assert excluded.observed_text_sha256 == EXCLUDED_SHA


@pytest.mark.parametrize(
    "digests",
    [
        {},
        {3: "invalid"},
        {4: EXCLUDED_SHA},
    ],
)
def test_excluded_page_without_valid_evidence_fails(
    digests: dict[int, str],
) -> None:
    with pytest.raises(
        pdf_chapter_text.PDFChapterTextError,
        match=r"lacks observed text digest|differs from acquisition|complete excluded page evidence inventory mismatch",
    ):
        convert(
            acquisition(chapter(excluded=(3,))),
            excluded_text_digests=digests,
        )


def test_unexpected_excluded_page_evidence_is_rejected() -> None:
    with pytest.raises(
        pdf_chapter_text.PDFChapterTextError,
        match="differs from acquisition",
    ):
        convert(
            acquisition(chapter()),
            excluded_text_digests={3: EXCLUDED_SHA},
        )


@pytest.mark.parametrize(
    "excluded",
    [
        (3, 3),
        (4, 3),
        (2,),
        (1,),
        (99,),
        (True,),
    ],
)
def test_invalid_excluded_page_inventory(
    excluded: tuple[int, ...],
) -> None:
    with pytest.raises(pdf_chapter_text.PDFChapterTextError):
        convert(acquisition(chapter(excluded=excluded)))


def test_excluded_page_cannot_overlap_following_chapter() -> None:
    with pytest.raises(pdf_chapter_text.PDFChapterTextError):
        convert(
            acquisition(
                chapter(number=1, page=2, excluded=(3,)),
                chapter(number=2, page=3),
            ),
            excluded_text_digests={3: EXCLUDED_SHA},
        )


def test_resolution_identity_participates_in_parser_configuration() -> None:
    acquired = acquisition(chapter())

    first = convert(acquired)

    extraction = replace(
        acquired.extraction,
        resolution_sha256="d" * 64,
    )

    provenance = replace(
        acquired.provenance,
        resolution_sha256=extraction.resolution_sha256,
        extraction_sha256=extraction.fingerprint,
    )

    second = convert(
        replace(
            acquired,
            extraction=extraction,
            provenance=provenance,
        )
    )

    assert first.blocks == second.blocks
    assert first.parser_config_sha256 != second.parser_config_sha256
    assert first.fingerprint != second.fingerprint


def test_private_source_uri_does_not_include_local_path() -> None:
    book = convert(acquisition(chapter()))

    assert book.source.source_uri == f"urn:sha256:{SHA}"
    assert "/" not in book.source.source_uri
    assert book.source.declared_at == ""


def test_invalid_provenance_digest_with_matching_pin_reaches_semantic_check() -> None:
    acquired = acquisition(chapter())

    extraction = replace(acquired.extraction, config_sha256="invalid")

    invalid = replace(
        acquired,
        extraction=extraction,
        provenance=replace(
            acquired.provenance,
            config_sha256="invalid",
            extraction_sha256=extraction.fingerprint,
        ),
    )

    with pytest.raises(
        pdf_chapter_text.PDFChapterTextError,
        match="private PDF acquisition contains invalid digests",
    ):
        pdf_chapter_text.convert_private_pdf(
            invalid,
            expected_acquisition_fingerprint=invalid.fingerprint,
        )
