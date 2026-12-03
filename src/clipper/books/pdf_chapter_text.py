"""Convert pinned private PDF chapter extraction into canonical book contracts.

Private PDF acquisition does not establish publisher authenticity, source
authorization, editorial approval, or full-edition completeness.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
import types
from dataclasses import fields
from typing import (
    Any,
    Literal,
    NoReturn,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from clipper.stage_contracts import content_fingerprint

from . import pdf_acquisition, pdf_chapters
from . import pdf_page_verification as verification
from .contracts import (
    BookSection,
    BookSource,
    BookText,
    ExcludedPage,
    ImageEvidence,
    ImageOccurrence,
    SourceBlock,
)

PARSER_VERSION = "clipper-book-pdf-chapters-v1"

ALLOWED_BLOCK_KINDS = frozenset({"h1", "h2", "h3", "p", "image", "caption", "figcaption"})

IMAGE_MEDIA_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "tif": "image/tiff",
    "tiff": "image/tiff",
    "webp": "image/webp",
    "jp2": "image/jp2",
    "jpx": "image/jpx",
    "jbig2": "image/jbig2",
    "jb2": "image/jbig2",
    "pnm": "image/x-portable-anymap",
    "ppm": "image/x-portable-pixmap",
    "pgm": "image/x-portable-graymap",
    "pbm": "image/x-portable-bitmap",
}

_HEX = re.compile(r"[0-9a-f]{64}")

_MAX_CONVERSION_SNAPSHOT_NODES = 1_000_000
_MAX_CONVERSION_SNAPSHOT_DEPTH = 32
_MAX_CONVERSION_TUPLE_ITEMS = 100_000
_MAX_CONVERSION_STRING_CHARS = 20_000_000
_MAX_CONVERSION_BINARY_BYTES = 64 * 1024 * 1024
_MAX_CONVERSION_ENCODED_BYTES = 256 * 1024 * 1024
_MAX_CONVERSION_INTEGER_BITS = 128


class PDFChapterTextError(pdf_chapters.ExtractionError):
    """Private PDF conversion has invalid or inconsistent evidence."""


def _own_concrete_acquisition(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
) -> pdf_acquisition.AcquiredPrivatePDF:
    """Copy one concrete acquisition under shape and serialization budgets."""
    allowed_records: tuple[type[object], ...] = (
        pdf_acquisition.AcquiredPrivatePDF,
        pdf_acquisition.PrivatePDFCandidate,
        pdf_acquisition.PrivatePDFProvenance,
        pdf_chapters.ExtractionResult,
        pdf_chapters.ExtractionEvidence,
        pdf_chapters.ChapterMapEvidence,
        pdf_chapters.ExtractedChapter,
        pdf_chapters.ExtractedBlock,
        pdf_chapters.ChapterDiagnostics,
        pdf_chapters.RepairEvidence,
        pdf_chapters.HyphenEvidence,
        verification.PageVerification,
        verification.WordSequence,
    )

    primitive_types: tuple[type[object], ...] = (
        str,
        int,
        float,
        bool,
        bytes,
    )

    schemas: dict[type[object], dict[str, Any]] = {}
    active: set[int] = set()

    remaining_nodes = _MAX_CONVERSION_SNAPSHOT_NODES
    remaining_encoded = _MAX_CONVERSION_ENCODED_BYTES

    def fail() -> NoReturn:
        raise PDFChapterTextError(verification.ERROR)

    def charge_encoded(count: int) -> None:
        nonlocal remaining_encoded

        if count < 0 or count > remaining_encoded:
            fail()

        remaining_encoded -= count

    def charge_node(depth: int) -> None:
        nonlocal remaining_nodes

        remaining_nodes -= 1

        if remaining_nodes < 0 or depth > _MAX_CONVERSION_SNAPSHOT_DEPTH:
            fail()

        charge_encoded(32)

    def charge_scalar(value: object) -> None:
        if type(value) is str:
            count = len(value)

            if count > _MAX_CONVERSION_STRING_CHARS:
                fail()

            charge_encoded(count * (6 if value.isascii() else 12) + 2)

            return

        if type(value) is bytes:
            if len(value) > _MAX_CONVERSION_BINARY_BYTES:
                fail()

            charge_encoded(2 * len(value) + 2)
            return

        if type(value) is int:
            if value.bit_length() > _MAX_CONVERSION_INTEGER_BITS:
                fail()

            charge_encoded(48)
            return

        if type(value) is float:
            if not math.isfinite(value):
                fail()

            charge_encoded(64)
            return

        if value is None or type(value) is bool:
            charge_encoded(8)
            return

        fail()

    def matches_outer_type(value: object, schema: Any) -> bool:
        origin = get_origin(schema)

        if schema is type(None):
            return value is None

        if origin is Union or origin is types.UnionType:
            return any(matches_outer_type(value, option) for option in get_args(schema))

        if origin is Literal:
            return any(
                type(value) is type(option) and value == option for option in get_args(schema)
            )

        if origin is tuple:
            return type(value) is tuple

        if any(schema is allowed for allowed in (*primitive_types, *allowed_records)):
            return type(value) is schema

        return False

    def copy_value(
        value: object,
        schema: Any,
        depth: int,
    ) -> object:
        charge_node(depth)

        origin = get_origin(schema)

        if origin is Union or origin is types.UnionType:
            candidates = tuple(
                option for option in get_args(schema) if matches_outer_type(value, option)
            )

            if len(candidates) != 1:
                fail()

            return copy_value(
                value,
                candidates[0],
                depth + 1,
            )

        if origin is Literal:
            charge_scalar(value)

            if not matches_outer_type(value, schema):
                fail()

            return value

        if schema is type(None):
            if value is not None:
                fail()

            charge_scalar(value)
            return None

        if any(schema is item for item in primitive_types):
            if type(value) is not schema:
                fail()

            # Charge every occurrence, even if the immutable scalar
            # was already encountered at another field position.
            charge_scalar(value)
            return value

        if origin is tuple:
            if type(value) is not tuple:
                fail()

            count = len(value)

            if count > _MAX_CONVERSION_TUPLE_ITEMS or count > remaining_nodes:
                fail()

            charge_encoded(count + 2)

            arguments = get_args(schema)

            if not arguments:
                fail()

            identity = id(value)

            if identity in active:
                fail()

            active.add(identity)

            try:
                if len(arguments) == 2 and arguments[1] is Ellipsis:
                    return tuple(
                        copy_value(
                            item,
                            arguments[0],
                            depth + 1,
                        )
                        for item in value
                    )

                if len(arguments) != count:
                    fail()

                return tuple(
                    copy_value(
                        item,
                        item_schema,
                        depth + 1,
                    )
                    for item, item_schema in zip(
                        value,
                        arguments,
                        strict=True,
                    )
                )

            finally:
                active.remove(identity)

        if not any(schema is allowed for allowed in allowed_records):
            fail()

        if type(value) is not schema:
            fail()

        record_type: type[object] = schema
        identity = id(value)

        if identity in active:
            fail()

        active.add(identity)

        try:
            if record_type not in schemas:
                schemas[record_type] = get_type_hints(record_type)

            annotations = schemas[record_type]
            values: dict[str, object] = {}

            for record_field in fields(cast(Any, record_type)):
                name = record_field.name

                charge_encoded(12 * len(name) + 8)

                if name not in annotations:
                    fail()

                observed = object.__getattribute__(
                    value,
                    name,
                )

                values[name] = copy_value(
                    observed,
                    annotations[name],
                    depth + 1,
                )

            owned = object.__new__(record_type)

            for name, copied in values.items():
                object.__setattr__(
                    owned,
                    name,
                    copied,
                )

            return owned

        finally:
            active.remove(identity)

    owned: object = None
    failed = False

    try:
        owned = copy_value(
            acquired,
            pdf_acquisition.AcquiredPrivatePDF,
            0,
        )

    except Exception:
        failed = True

    if failed or type(owned) is not pdf_acquisition.AcquiredPrivatePDF:
        raise PDFChapterTextError(verification.ERROR)

    return owned


def _require_concrete_acquisition_graph(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
) -> None:
    """Validate a bounded acquisition graph against its field schemas."""
    _own_concrete_acquisition(acquired)


def _validate_acquisition(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
) -> None:
    candidate = acquired.candidate
    provenance = acquired.provenance
    extraction = acquired.extraction

    candidate.validate()

    if (
        provenance.source_kind != "private_user_supplied"
        or provenance.authorization_status != "unverified"
    ):
        raise PDFChapterTextError("private PDF acquisition cannot claim authorization")

    if (
        provenance.candidate_fingerprint != candidate.fingerprint
        or provenance.source_sha256 != candidate.expected_sha256
        or provenance.source_sha256 != extraction.source_sha256
        or provenance.observed_bytes != candidate.expected_bytes
        or provenance.observed_pages != candidate.expected_pages
        or provenance.config_sha256 != extraction.config_sha256
        or provenance.resolution_sha256 != extraction.resolution_sha256
        or provenance.extraction_sha256 != extraction.fingerprint
    ):
        raise PDFChapterTextError("private PDF acquisition provenance mismatch")

    digests = (
        provenance.candidate_fingerprint,
        provenance.source_sha256,
        provenance.config_sha256,
        provenance.resolution_sha256,
        provenance.extraction_sha256,
    )

    if any(_HEX.fullmatch(digest) is None for digest in digests):
        raise PDFChapterTextError("private PDF acquisition contains invalid digests")

    if not extraction.chapters:
        raise PDFChapterTextError("private PDF extraction contains no chapters")


def _source(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
) -> BookSource:
    candidate = acquired.candidate

    # Content-addressed URI deliberately excludes the original local
    # filename, directory, hostname and user account.
    return BookSource(
        title=candidate.title,
        author=candidate.author,
        edition_identity=candidate.edition_identity,
        source_uri=f"urn:sha256:{candidate.expected_sha256}",
        source_kind="private_user_supplied",
        declared_by="private_pdf_candidate",
        declared_at="",
        content_sha256=candidate.expected_sha256,
        format="pdf",
        authorization_status="unverified",
        authorization_basis=None,
    )


def _image_media_type(extension: str | None) -> str:
    if extension is None:
        raise PDFChapterTextError("PDF image extension is absent")

    media_type = IMAGE_MEDIA_TYPES.get(extension.casefold())

    if media_type is None:
        raise PDFChapterTextError("unsupported PDF image extension")

    return media_type


def _validate_chapter(
    chapter: pdf_chapters.ExtractedChapter,
    acquired: pdf_acquisition.AcquiredPrivatePDF,
    *,
    previous_number: int,
    previous_page: int,
) -> None:
    diagnostics = chapter.diagnostics

    if (
        type(chapter.number) is not int
        or chapter.number <= previous_number
        or chapter.section_id != f"pdf-chapter-{chapter.number:04d}"
        or chapter.first_page <= previous_page
        or not (1 <= chapter.first_page <= chapter.last_page <= acquired.candidate.expected_pages)
        or not chapter.title.strip()
        or not chapter.blocks
    ):
        raise PDFChapterTextError("private PDF chapter identity or range is invalid")

    if (
        diagnostics.section_id != chapter.section_id
        or diagnostics.chapter_number != chapter.number
        or diagnostics.first_page != chapter.first_page
        or diagnostics.last_page != chapter.last_page
        or diagnostics.source_sha256 != acquired.provenance.source_sha256
        or diagnostics.title_sha256 != hashlib.sha256(chapter.title.encode("utf-8")).hexdigest()
    ):
        raise PDFChapterTextError("private PDF chapter diagnostics disagree with extraction")

    excluded = diagnostics.excluded_pages

    if excluded != tuple(sorted(set(excluded))):
        raise PDFChapterTextError("private PDF excluded pages are duplicated or unordered")

    if any(
        type(number) is not int
        or not chapter.last_page < number <= acquired.candidate.expected_pages
        for number in excluded
    ):
        raise PDFChapterTextError("private PDF excluded page is outside its permitted range")


def _validate_block(
    block: pdf_chapters.ExtractedBlock,
    chapter: pdf_chapters.ExtractedChapter,
    *,
    ordinal: int,
    previous_page: int,
) -> None:
    if (
        block.section_id != chapter.section_id
        or block.anchor != f"{chapter.section_id}:b{ordinal:04d}"
        or block.kind not in ALLOWED_BLOCK_KINDS
        or not (chapter.first_page <= block.first_page <= block.last_page <= chapter.last_page)
        or block.first_page < previous_page
    ):
        raise PDFChapterTextError("private PDF block identity, ordering or kind is invalid")

    if block.kind == "image":
        if block.text or not block.image_data:
            raise PDFChapterTextError("private PDF image block has invalid payload")

        observed = hashlib.sha256(block.image_data).hexdigest()

        if block.image_sha256 != observed:
            raise PDFChapterTextError("private PDF image payload hash mismatch")

        _image_media_type(block.image_extension)

    elif (
        not block.text.strip()
        or block.image_sha256 is not None
        or block.image_data is not None
        or block.image_extension is not None
    ):
        raise PDFChapterTextError("private PDF text block has invalid payload")


def _chapter_content_sha256(
    chapter: pdf_chapters.ExtractedChapter,
) -> str:
    """Validate content identity using the extractor's canonical contract."""
    return pdf_chapters.chapter_content_sha256(chapter.blocks)


def _convert_image(
    block: pdf_chapters.ExtractedBlock,
    assets: dict[str, ImageEvidence],
) -> SourceBlock:
    from dataclasses import replace

    digest = block.image_sha256
    data = block.image_data

    if digest is None or data is None:
        raise PDFChapterTextError("private PDF image evidence is incomplete")

    media_type = _image_media_type(block.image_extension)

    occurrence = ImageOccurrence(
        anchor=block.anchor,
        source_path=block.source_path,
        alt_text="",
    )

    previous = assets.get(digest)

    if previous is None:
        assets[digest] = ImageEvidence(
            asset_sha256=digest,
            media_type=media_type,
            byte_count=len(data),
            occurrences=(occurrence,),
        )
    else:
        if previous.media_type != media_type or previous.byte_count != len(data):
            raise PDFChapterTextError("duplicate PDF image has inconsistent asset metadata")

        assets[digest] = replace(
            previous,
            occurrences=(*previous.occurrences, occurrence),
        )

    return SourceBlock(
        anchor=block.anchor,
        section_id=block.section_id,
        source_path=block.source_path,
        kind="image",
        text="",
        asset_sha256=digest,
    )


def _convert_excluded_pages(
    chapter: pdf_chapters.ExtractedChapter,
    excluded_text_digests: dict[int, str],
) -> tuple[ExcludedPage, ...]:
    """Require observed page-text hashes, never fabricated placeholders."""
    records: list[ExcludedPage] = []

    for number in chapter.diagnostics.excluded_pages:
        digest = excluded_text_digests.get(number)

        if digest is None or _HEX.fullmatch(digest) is None:
            raise PDFChapterTextError("excluded PDF page lacks observed text digest")

        records.append(
            ExcludedPage(
                page_number=number,
                reason="trailing_part_divider",
                evidence="two_centered_oversized_lines_no_image",
                observed_text_sha256=digest,
            )
        )

    return tuple(records)


def _resolve_exclusion_digests(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
    supplied: dict[int, str] | None,
) -> dict[int, str]:
    """Validate complete acquisition-bound structural page evidence."""
    inventory = acquired.excluded_text_digests
    warned_pages = acquired.native_warning_pages

    observed = dict(inventory)

    if len(observed) != len(inventory):
        raise PDFChapterTextError("acquired excluded page evidence contains duplicate pages")

    if any(
        type(number) is not int
        or not 1 <= number <= acquired.candidate.expected_pages
        or not isinstance(digest, str)
        or _HEX.fullmatch(digest) is None
        for number, digest in inventory
    ):
        raise PDFChapterTextError("acquired excluded page evidence is malformed")

    if tuple(observed) != tuple(sorted(observed)):
        raise PDFChapterTextError("acquired excluded page evidence is unordered")

    if any(
        type(number) is not int or not 1 <= number <= acquired.candidate.expected_pages
        for number in warned_pages
    ):
        raise PDFChapterTextError("acquired warning page inventory is malformed")

    if warned_pages != tuple(sorted(set(warned_pages))):
        raise PDFChapterTextError("acquired warning page inventory is duplicated or unordered")

    failure_message: str | None = None

    try:
        pdf_chapters.validate_extraction_evidence(
            acquired.extraction,
            page_count=acquired.candidate.expected_pages,
        )

        pdf_chapters.validate_structural_warnings(
            acquired.extraction.evidence,
            warned_pages=warned_pages,
            page_count=acquired.candidate.expected_pages,
            source_sha256=acquired.provenance.source_sha256,
        )

    except pdf_chapters.WarnedStructuralPageError:
        failure_message = verification.ERROR

    except pdf_chapters.ExtractionError:
        failure_message = "private PDF structural evidence is invalid"

    if failure_message is not None:
        raise PDFChapterTextError(failure_message)

    expected_inventory_sha256 = pdf_acquisition.inventory_fingerprint(
        inventory,
        warned_pages,
    )

    if expected_inventory_sha256 != acquired.provenance.page_inventory_sha256:
        raise PDFChapterTextError("private PDF page inventory fingerprint mismatch")

    expected_pages = pdf_chapters.mapped_excluded_pages(acquired.extraction.evidence)

    if tuple(observed) != expected_pages:
        raise PDFChapterTextError("private PDF complete excluded page evidence inventory mismatch")

    if supplied is not None and supplied != observed:
        raise PDFChapterTextError("supplied excluded page evidence differs from acquisition")

    return observed


def _concrete_acquisition_fingerprint(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
) -> str:
    """Calculate canonical acquisition identity from bounded concrete data."""
    owned = _own_concrete_acquisition(acquired)
    provenance = owned.provenance

    observed_inventory = pdf_acquisition.inventory_fingerprint(
        owned.excluded_text_digests,
        owned.native_warning_pages,
    )

    if observed_inventory != provenance.page_inventory_sha256:
        raise PDFChapterTextError("private PDF page inventory fingerprint mismatch")

    observed_candidate = owned.candidate.fingerprint
    observed_extraction = owned.extraction.fingerprint

    if (
        observed_candidate != provenance.candidate_fingerprint
        or observed_extraction != provenance.extraction_sha256
    ):
        raise PDFChapterTextError(verification.ERROR)

    return pdf_acquisition._fingerprint(pdf_acquisition.PrivatePDFProvenance.to_dict(provenance))


def _require_trusted_acquisition(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
    expected_acquisition_fingerprint: str,
) -> None:
    """Authenticate concrete evidence without pre-authentication diagnostics."""
    authenticated = False

    try:
        valid_pin = (
            type(expected_acquisition_fingerprint) is str
            and _HEX.fullmatch(expected_acquisition_fingerprint) is not None
        )

        if valid_pin:
            observed = _concrete_acquisition_fingerprint(acquired)

            authenticated = hmac.compare_digest(
                observed,
                expected_acquisition_fingerprint,
            )

    except Exception:
        authenticated = False

    if not authenticated:
        raise PDFChapterTextError(verification.ERROR)


def _convert_private_pdf_impl(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
    *,
    expected_acquisition_fingerprint: str,
    excluded_text_digests: dict[int, str] | None = None,
) -> BookText:
    """Convert independently pinned extraction into selected BookText.

    Acquisition retains exclusion evidence for the complete chapter map.
    BookText contains only the exclusions belonging to selected chapters.
    """
    from collections import Counter

    _validate_acquisition(acquired)

    source = _source(acquired)

    exclusion_digests = _resolve_exclusion_digests(
        acquired,
        excluded_text_digests,
    )

    _require_trusted_acquisition(
        acquired,
        expected_acquisition_fingerprint,
    )

    sections: list[BookSection] = []
    blocks: list[SourceBlock] = []
    assets: dict[str, ImageEvidence] = {}
    excluded: list[ExcludedPage] = []

    previous_number = 0
    previous_page = 0

    for chapter in acquired.extraction.chapters:
        _validate_chapter(
            chapter,
            acquired,
            previous_number=previous_number,
            previous_page=previous_page,
        )

        if _chapter_content_sha256(chapter) != chapter.diagnostics.content_sha256:
            raise PDFChapterTextError("private PDF chapter content fingerprint mismatch")

        counts = Counter(block.kind for block in chapter.blocks)

        if tuple(sorted(counts.items())) != chapter.diagnostics.block_counts:
            raise PDFChapterTextError("private PDF chapter block counts mismatch")

        paragraphs: list[str] = []
        prior_block_page = chapter.first_page

        for ordinal, block in enumerate(
            chapter.blocks,
            start=1,
        ):
            _validate_block(
                block,
                chapter,
                ordinal=ordinal,
                previous_page=prior_block_page,
            )

            prior_block_page = block.last_page

            if block.kind == "image":
                blocks.append(_convert_image(block, assets))
                continue

            blocks.append(
                SourceBlock(
                    anchor=block.anchor,
                    section_id=block.section_id,
                    source_path=block.source_path,
                    kind=block.kind,
                    text=block.text,
                )
            )

            paragraphs.append(block.text)

        if not any(block.kind == "p" and block.text.strip() for block in chapter.blocks):
            raise PDFChapterTextError("private PDF chapter has no body paragraphs")

        sections.append(
            BookSection(
                chapter_id=chapter.section_id,
                heading=chapter.title,
                paragraphs=tuple(paragraphs),
            )
        )

        excluded.extend(
            _convert_excluded_pages(
                chapter,
                exclusion_digests,
            )
        )

        previous_number = chapter.number

        previous_page = max(
            (
                chapter.last_page,
                *chapter.diagnostics.excluded_pages,
            )
        )

    expected_selected_exclusions = tuple(
        number
        for chapter in acquired.extraction.chapters
        for number in chapter.diagnostics.excluded_pages
    )

    if tuple(record.page_number for record in excluded) != expected_selected_exclusions:
        raise PDFChapterTextError("private PDF selected exclusion projection mismatch")

    warnings = [
        "PRIVATE_PDF_SOURCE_AUTHORIZATION_UNVERIFIED",
        "PDF_CHAPTER_SCOPE_FULL_EDITION_COMPLETENESS_UNVERIFIED",
    ]

    if assets:
        warnings.append(f"image transcription incomplete: {len(assets)} unique assets unreviewed")

    parser_config = {
        "parser": PARSER_VERSION,
        "candidate_fingerprint": acquired.candidate.fingerprint,
        "source_sha256": acquired.provenance.source_sha256,
        "layout_config_sha256": acquired.provenance.config_sha256,
        "resolution_sha256": acquired.provenance.resolution_sha256,
        "extraction_sha256": acquired.provenance.extraction_sha256,
        "acquisition_fingerprint": expected_acquisition_fingerprint,
        "selected_chapters": [chapter.number for chapter in acquired.extraction.chapters],
        "excluded_pages": [
            {
                "page": record.page_number,
                "observed_text_sha256": record.observed_text_sha256,
            }
            for record in excluded
        ],
    }

    return BookText(
        source=source,
        edition_identity=acquired.candidate.edition_identity,
        sections=tuple(sections),
        total_word_count=sum(
            len(paragraph.split()) for section in sections for paragraph in section.paragraphs
        ),
        content_sha256=acquired.provenance.source_sha256,
        source_fingerprint=source.fingerprint,
        blocks=tuple(blocks),
        images=tuple(assets.values()),
        excluded_pages=tuple(excluded),
        warnings=tuple(warnings),
        recovery_status="incomplete_recovery",
        parser_version=PARSER_VERSION,
        parser_config_sha256=content_fingerprint(parser_config),
    )


# FINAL — supersedes G05.


def convert_private_pdf(
    acquired: pdf_acquisition.AcquiredPrivatePDF,
    *,
    expected_acquisition_fingerprint: str,
    excluded_text_digests: dict[int, str] | None = None,
) -> BookText:
    """Authenticate a private owned snapshot before semantic conversion."""
    owned: pdf_acquisition.AcquiredPrivatePDF | None = None

    try:
        candidate = _own_concrete_acquisition(acquired)

        _require_trusted_acquisition(
            candidate,
            expected_acquisition_fingerprint,
        )

        owned = candidate

    except Exception:
        owned = None

    if owned is None:
        raise PDFChapterTextError(verification.ERROR)

    result: BookText | None = None

    try:
        owned_exclusions: dict[int, str] | None = None

        if excluded_text_digests is not None:
            if (
                type(excluded_text_digests) is not dict
                or len(excluded_text_digests) > owned.candidate.expected_pages
            ):
                raise PDFChapterTextError(
                    "supplied excluded page evidence differs from acquisition"
                )

            owned_exclusions = {}

            for number, digest in excluded_text_digests.items():
                if (
                    type(number) is not int
                    or type(digest) is not str
                    or _HEX.fullmatch(digest) is None
                ):
                    raise PDFChapterTextError(
                        "supplied excluded page evidence differs from acquisition"
                    )

                owned_exclusions[number] = digest

        result = _convert_private_pdf_impl(
            owned,
            expected_acquisition_fingerprint=expected_acquisition_fingerprint,
            excluded_text_digests=owned_exclusions,
        )

    except PDFChapterTextError:
        raise

    except Exception:
        result = None

    if result is None:
        raise PDFChapterTextError(verification.ERROR)

    return result
