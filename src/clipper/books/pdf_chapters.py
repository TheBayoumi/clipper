"""Deterministic chapter extraction from publisher-style text-layer PDFs.

This module consumes PyMuPDF-compatible page dictionaries without importing
PyMuPDF. It performs no network I/O, inference, or source acquisition.

The supported layout family is single-column prose with numbered chapter
openings, typographically distinct headings, and reviewed body boundaries.

Normalization decisions are explicit and reproducible. Diagnostics deliberately
exclude source text, chapter titles, and raw normalization tokens.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import stat
import unicodedata
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Literal, TypeAlias, cast

from . import pdf_page_verification as verification

BBox: TypeAlias = tuple[float, float, float, float]
PageDict: TypeAlias = Mapping[str, object]


@dataclass(frozen=True, slots=True)
class PageVerificationProvider:
    """Raw-byte-backed request for trusted internal page verification.

    This object supplies input data only. It cannot issue verification
    receipts or replace any engine execution boundary.
    """

    raw: bytes = field(repr=False)
    expected_pages: int
    source_sha256: str
    initial_warnings: tuple[int, ...]


Resolution: TypeAlias = Literal["restore_hyphen", "keep_joined"]
BlockKind: TypeAlias = Literal[
    "h1",
    "h2",
    "h3",
    "p",
    "figcaption",
    "caption",
    "image",
]

SCHEMA = "clipper-pdf-chapters-v1"
RESOLUTION_SCHEMA = "clipper-pdf-hyphen-resolutions-v1"

MAX_PAGES = 1200
MAX_LINES = 250_000
MAX_SPANS = 1_000_000
MAX_TEXT_CHARS = 20_000_000
MAX_IMAGE_BYTES = 20_000_000
MAX_TOTAL_IMAGE_BYTES = 100_000_000
MAX_RESOLUTION_BYTES = 1_000_000
MAX_RESOLUTIONS = 10_000

DEFAULT_PREFIXES = (
    "self",
    "re",
    "non",
    "co",
    "ex",
    "anti",
    "well",
    "all",
)

HEX = re.compile(r"[0-9a-f]{64}")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
TOKEN = re.compile(r"[^\W\d_]+(?:[-\u2010\u2011][^\W\d_]+)*", re.UNICODE)
CONTENTS_ENTRY = re.compile(r"^([0-9]+)[.)]?\s+(.+)$")
NUMBER_LINE = re.compile(r"^([0-9]+)[.)]?$")
PREFIX = re.compile(r"[a-z]{2,20}")
TERMINAL_HEADINGS = frozenset(
    {
        "notes",
        "endnotes",
        "references",
        "bibliography",
        "acknowledgments",
        "acknowledgements",
        "index",
        "about the author",
        "appendix",
        "appendices",
    }
)


class ExtractionError(ValueError):
    """A malformed, ambiguous, or unsupported extraction fails closed."""


class UnresolvedHyphenError(ExtractionError):
    """Private review is required before normalized extraction can succeed.

    The candidates attribute contains source-derived words and is exclusively
    for private local review. Never serialize it into public diagnostics,
    exception telemetry, provider logs, or CI artifacts.

    The exception message and arguments contain only a fixed status and count.
    """

    def __init__(self, tokens: Sequence[str]) -> None:
        self.candidates = tuple(sorted(set(tokens)))
        super().__init__(f"unreviewed hyphen candidates: count={len(self.candidates)}")

    @property
    def tokens(self) -> tuple[str, ...]:
        """Backward-compatible private alias for candidates."""
        return self.candidates


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _text_sha(text: str) -> str:
    return _sha(text.encode("utf-8"))


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _norm(text: str) -> str:
    value = unicodedata.normalize("NFC", text)
    return " ".join(value.casefold().split())


def _visible(text: str) -> str:
    return "".join(character for character in text if not character.isspace())


def _digest(value: str) -> None:
    if HEX.fullmatch(value) is None:
        raise ExtractionError("invalid source SHA-256")


def _number(value: object) -> float:
    if type(value) not in (int, float):
        raise ExtractionError("PDF geometry contains a nonnumeric value")
    try:
        result = float(value)  # type: ignore[arg-type]
    except (OverflowError, ValueError) as exc:
        raise ExtractionError("PDF geometry contains an invalid number") from exc
    if not math.isfinite(result):
        raise ExtractionError("PDF geometry contains a nonfinite value")
    return result


def _mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ExtractionError("PDF dictionary structure is malformed")
    if any(not isinstance(key, str) for key in value):
        raise ExtractionError("PDF dictionary keys must be strings")
    return dict(value)


def _array(value: object) -> list[object]:
    if not isinstance(value, (list, tuple)):
        raise ExtractionError("PDF array structure is malformed")
    return list(value)


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise ExtractionError("PDF text or font value is malformed")
    return value


def _bbox(value: object) -> BBox:
    values = _array(value)
    if len(values) != 4:
        raise ExtractionError("PDF bounding box must have four coordinates")
    x0, y0, x1, y1 = (_number(item) for item in values)
    if x1 <= x0 or y1 <= y0:
        raise ExtractionError("PDF bounding box is empty or inverted")
    return x0, y0, x1, y1


def _union(boxes: Sequence[BBox]) -> BBox:
    if not boxes:
        raise ExtractionError("cannot combine empty PDF geometry")
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _vertical_overlap(left: BBox, right: BBox) -> float:
    return max(
        0.0,
        min(left[3], right[3]) - max(left[1], right[1]),
    )


@dataclass(frozen=True, slots=True)
class LayoutConfig:
    """One-based physical page boundaries and dimensionless layout ratios."""

    contents_start_page: int
    contents_end_page: int
    body_end_page_exclusive: int | None = None
    expected_chapter_count: int | None = None

    opening_min_ratio: float = 1.45
    opening_max_ratio: float = 1.80
    summary_min_ratio: float = 1.20
    section_min_ratio: float = 0.85
    section_max_ratio: float = 1.15
    sidebar_max_ratio: float = 0.85
    caption_max_ratio: float = 0.60

    drop_cap_min_ratio: float = 1.75
    center_tolerance_em: float = 1.50
    indent_tolerance_em: float = 0.65
    paragraph_gap_em: float = 0.45
    drop_join_gap_em: float = 0.40

    def validate(self, page_count: int) -> None:
        if (
            type(self.contents_start_page) is not int
            or type(self.contents_end_page) is not int
            or not (1 <= self.contents_start_page <= self.contents_end_page < page_count)
        ):
            raise ExtractionError("invalid PDF contents-page range")

        end = self.body_end_page_exclusive
        if end is not None and (
            type(end) is not int or not self.contents_end_page + 1 < end <= page_count + 1
        ):
            raise ExtractionError("invalid exclusive PDF body boundary")

        ratios = (
            self.opening_min_ratio,
            self.opening_max_ratio,
            self.summary_min_ratio,
            self.section_min_ratio,
            self.section_max_ratio,
            self.sidebar_max_ratio,
            self.caption_max_ratio,
            self.drop_cap_min_ratio,
            self.center_tolerance_em,
            self.indent_tolerance_em,
            self.paragraph_gap_em,
            self.drop_join_gap_em,
        )

        if any(not math.isfinite(value) or value <= 0 for value in ratios):
            raise ExtractionError("invalid PDF layout ratio")

        if not (
            self.caption_max_ratio
            < self.sidebar_max_ratio
            <= self.section_min_ratio
            < 1.0
            < self.section_max_ratio
            < self.summary_min_ratio
            < self.opening_min_ratio
            < self.opening_max_ratio
        ):
            raise ExtractionError("inconsistent PDF typography thresholds")
        _validate_expected_chapter_count(self)


def _validate_expected_chapter_count(config: LayoutConfig) -> None:
    """Validate the optional owner-pinned complete chapter count."""
    expected = config.expected_chapter_count

    if expected is not None and (type(expected) is not int or not 1 <= expected <= MAX_PAGES):
        raise ExtractionError("invalid expected PDF chapter count")


def layout_config_sha256(config: LayoutConfig) -> str:
    """Bind configured chapter count without changing the default identity."""
    _validate_expected_chapter_count(config)

    record = asdict(config)

    if config.expected_chapter_count is None:
        record.pop("expected_chapter_count")

    return _sha(_canonical(record))


@dataclass(frozen=True, slots=True)
class Span:
    text: str
    size: float
    flags: int
    font: str
    bbox: BBox

    @property
    def bold(self) -> bool:
        # PyMuPDF span flag bit 4 represents bold.
        return bool(self.flags & 16) or "bold" in self.font.casefold()

    @property
    def characters(self) -> int:
        return len(_visible(self.text))


@dataclass(frozen=True, slots=True)
class Line:
    page: int
    block_index: int
    line_index: int
    spans: tuple[Span, ...]
    bbox: BBox
    list_item_x0: float | None = None

    @property
    def text(self) -> str:
        return "".join(span.text for span in self.spans).strip()

    @property
    def size(self) -> float:
        weights: Counter[float] = Counter()

        for span in self.spans:
            weights[round(span.size, 2)] += span.characters

        return max(weights, key=lambda size: (weights[size], -size))

    @property
    def bold(self) -> bool:
        total = sum(span.characters for span in self.spans)
        bold = sum(span.characters for span in self.spans if span.bold)

        return total > 0 and bold * 2 >= total


@dataclass(frozen=True, slots=True)
class ListContinuationEvidence:
    """Internal paragraph-assembly evidence for a list item.

    An absent item_x0 means a list marker was observed, but the item
    indentation could not be established from independent span geometry.
    """

    page: int
    marker_x0: float
    item_x0: float | None


@dataclass(frozen=True, slots=True)
class Image:
    page: int
    block_index: int
    bbox: BBox
    data: bytes = field(repr=False)
    extension: str = "image"

    @property
    def sha256(self) -> str:
        return _sha(self.data)


@dataclass(frozen=True, slots=True)
class Page:
    number: int
    width: float
    height: float
    lines: tuple[Line, ...]
    images: tuple[Image, ...]


@dataclass(frozen=True, slots=True)
class ChapterTitle:
    number: int
    title: str


def _join_title_lines(lines: Sequence[Line]) -> str:
    """Join wrapped title lines; an observed line-end hyphen is kept as is."""
    text = ""
    for line in lines:
        if text and not text.endswith(("-", "\u2010", "\u2011")):
            text += " "
        text += line.text
    return text


@dataclass(frozen=True, slots=True)
class ChapterOpening:
    chapter: ChapterTitle
    page: int
    number_line: Line
    title_lines: tuple[Line, ...]

    @property
    def title_text(self) -> str:
        return _join_title_lines(self.title_lines)


@dataclass(frozen=True, slots=True)
class ChapterRange:
    opening: ChapterOpening
    first_page: int
    last_page: int
    excluded_pages: tuple[int, ...] = ()

    @property
    def section_id(self) -> str:
        return f"pdf-chapter-{self.opening.chapter.number:04d}"


@dataclass(frozen=True, slots=True)
class ExtractedBlock:
    anchor: str
    section_id: str
    kind: BlockKind
    text: str = field(repr=False)
    first_page: int
    last_page: int
    image_sha256: str | None = None
    image_data: bytes | None = field(default=None, repr=False)
    image_extension: str | None = None

    @property
    def source_path(self) -> str:
        if self.first_page == self.last_page:
            return f"pdf/page-{self.first_page:04d}"
        return f"pdf/page-{self.first_page:04d}-{self.last_page:04d}"


@dataclass(frozen=True, slots=True)
class RepairEvidence:
    kind: str
    page: int
    anchor: str
    observed_sha256: str
    normalized_sha256: str
    glyph_count: int


@dataclass(frozen=True, slots=True)
class HyphenEvidence:
    page: int
    anchor: str
    token_sha256: str
    replacement_sha256: str
    decision: Resolution


@dataclass(frozen=True, slots=True)
class ChapterDiagnostics:
    section_id: str
    chapter_number: int
    first_page: int
    last_page: int
    block_counts: tuple[tuple[str, int], ...]
    word_count: int
    source_sha256: str
    title_sha256: str
    content_sha256: str
    repairs: tuple[RepairEvidence, ...]
    hyphen_resolutions: tuple[HyphenEvidence, ...]
    warnings: tuple[str, ...]
    excluded_pages: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExtractedChapter:
    number: int
    section_id: str
    title: str = field(repr=False)
    first_page: int
    last_page: int
    blocks: tuple[ExtractedBlock, ...]
    diagnostics: ChapterDiagnostics


@dataclass(frozen=True, slots=True)
class ChapterMapEvidence:
    """Structural evidence for one mapped chapter, including exclusions."""

    chapter_number: int
    first_page: int
    last_page: int
    excluded_pages: tuple[int, ...] = ()


def _checked_verification_records(
    records: object,
    *,
    source_sha256: str | None = None,
) -> tuple[verification.PageVerification, ...]:
    """Validate receipt shape, source binding and physical ordering."""
    if type(records) is not tuple:
        raise WarnedStructuralPageError(verification.ERROR)

    checked: list[verification.PageVerification] = []
    previous_page = 0

    for record in records:
        if type(record) is not verification.PageVerification:
            raise WarnedStructuralPageError(verification.ERROR)

        result: verification.PageVerification | None = None

        try:
            result = verification.validate_record(
                record,
                page=record.page,
                source_sha256=(record.source_sha256 if source_sha256 is None else source_sha256),
            )

        except verification.VerificationFailure:
            result = None

        if result is None or result.page <= previous_page:
            raise WarnedStructuralPageError(verification.ERROR)

        checked.append(result)
        previous_page = result.page

    return tuple(checked)


@dataclass(frozen=True, slots=True)
class ExtractionEvidence:
    """Complete structural evidence used before chapter selection."""

    contents_entry_pages: tuple[int, ...]
    chapter_ranges: tuple[ChapterMapEvidence, ...]
    contents_range_pages: tuple[int, ...]
    terminal_boundary_page: int | None = None
    expected_chapter_count: int | None = None
    warned_page_verifications: tuple[verification.PageVerification, ...] = ()

    @property
    def searched_pre_opening_pages(self) -> tuple[int, ...]:
        """Return searched physical pages before the first opening."""
        if not self.contents_range_pages or not self.chapter_ranges:
            return ()

        return tuple(
            range(
                self.contents_range_pages[-1] + 1,
                self.chapter_ranges[0].first_page,
            )
        )

    @property
    def used_pages(self) -> frozenset[int]:
        pages = set(self.contents_range_pages)
        pages.update(self.contents_entry_pages)
        pages.update(self.searched_pre_opening_pages)

        for chapter in self.chapter_ranges:
            pages.update(range(chapter.first_page, chapter.last_page + 1))
            pages.update(chapter.excluded_pages)

        if self.terminal_boundary_page is not None:
            pages.add(self.terminal_boundary_page)

        return frozenset(pages)

    def to_dict(self) -> dict[str, object]:
        """Serialize successful verification evidence only when present."""
        _checked_verification_records(
            self.warned_page_verifications,
        )

        record = asdict(self)

        if self.expected_chapter_count is None:
            record.pop("expected_chapter_count")

        if not self.warned_page_verifications:
            record.pop("warned_page_verifications")

        return record


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    source_sha256: str
    config_sha256: str
    resolution_sha256: str
    body_size: float
    chapters: tuple[ExtractedChapter, ...]
    evidence: ExtractionEvidence

    def diagnostics(self) -> dict[str, object]:
        return {
            "schema": SCHEMA,
            "source_sha256": self.source_sha256,
            "config_sha256": self.config_sha256,
            "resolution_sha256": self.resolution_sha256,
            "body_size": self.body_size,
            "chapters": [chapter.diagnostics.to_dict() for chapter in self.chapters],
            "evidence": self.evidence.to_dict(),
        }

    @property
    def fingerprint(self) -> str:
        return _sha(_canonical(self.diagnostics()))


class WarnedStructuralPageError(ExtractionError):
    """Native diagnostics affect required PDF structural evidence."""


def validate_warning_pages(
    warned_pages: tuple[int, ...],
    *,
    page_count: int,
) -> frozenset[int]:
    """Validate an ordered native diagnostic page inventory."""
    if any(type(number) is not int or not 1 <= number <= page_count for number in warned_pages):
        raise ExtractionError("PDF warning page inventory is malformed")

    if warned_pages != tuple(sorted(set(warned_pages))):
        raise ExtractionError("PDF warning page inventory is duplicated or unordered")

    return frozenset(warned_pages)


def _validate_complete_map(
    evidence: ExtractionEvidence,
    *,
    page_count: int,
) -> dict[int, ChapterMapEvidence]:
    """Validate complete physical chapter evidence before selection."""
    if type(page_count) is not int or page_count < 1:
        raise ExtractionError("invalid extraction evidence page bound")

    contents = evidence.contents_entry_pages
    contents_range = evidence.contents_range_pages
    ranges = evidence.chapter_ranges

    if not contents or not contents_range or not ranges:
        raise ExtractionError("complete PDF structural evidence is missing")

    if any(type(number) is not int or not 1 <= number <= page_count for number in contents_range):
        raise ExtractionError("PDF contents interval evidence is outside the document")

    if contents_range != tuple(range(contents_range[0], contents_range[-1] + 1)):
        raise ExtractionError("PDF contents interval evidence is not contiguous")

    if any(type(number) is not int or not 1 <= number <= page_count for number in contents):
        raise ExtractionError("PDF contents evidence page is outside the document")

    if contents != tuple(sorted(set(contents))):
        raise ExtractionError("PDF contents evidence pages are duplicated or unordered")

    if not set(contents).issubset(contents_range):
        raise ExtractionError("PDF contents entry evidence lies outside configured interval")

    previous_page = contents_range[-1]
    by_number: dict[int, ChapterMapEvidence] = {}

    for ordinal, chapter in enumerate(ranges, start=1):
        if type(chapter.chapter_number) is not int or chapter.chapter_number != ordinal:
            raise ExtractionError("PDF chapter evidence numbering is incomplete")

        if (
            type(chapter.first_page) is not int
            or type(chapter.last_page) is not int
            or not (previous_page < chapter.first_page <= chapter.last_page <= page_count)
        ):
            raise ExtractionError("PDF chapter evidence range is invalid or overlapping")

        excluded = chapter.excluded_pages

        if any(
            type(number) is not int or not chapter.last_page < number <= page_count
            for number in excluded
        ):
            raise ExtractionError("PDF excluded evidence page is outside its permitted range")

        if excluded not in ((), (chapter.last_page + 1,)):
            raise ExtractionError("PDF excluded evidence inventory is inconsistent")

        if ordinal > 1 and chapter.first_page != previous_page + 1:
            raise ExtractionError("PDF chapter evidence has an unexplained page gap")

        by_number[chapter.chapter_number] = chapter
        previous_page = excluded[-1] if excluded else chapter.last_page

    boundary = evidence.terminal_boundary_page

    if boundary is not None and (
        type(boundary) is not int
        or not 1 <= boundary <= page_count
        or boundary != previous_page + 1
    ):
        raise ExtractionError("PDF terminal boundary evidence is invalid or nonadjacent")

    # Apply the owner's expected-count constraint only after the complete
    # structural map has passed every preceding validation.
    expected = evidence.expected_chapter_count

    if expected is not None and (
        type(expected) is not int or not 1 <= expected <= MAX_PAGES or len(ranges) != expected
    ):
        raise ExtractionError("PDF expected chapter count mismatch")

    return by_number


def validate_extraction_evidence(
    extraction: ExtractionResult,
    *,
    page_count: int,
) -> frozenset[int]:
    """Validate complete structural evidence and selected projection."""
    evidence = extraction.evidence

    by_number = _validate_complete_map(
        evidence,
        page_count=page_count,
    )

    if not extraction.chapters:
        raise ExtractionError("PDF structural evidence has no selected chapters")

    previous_number = 0

    for selected in extraction.chapters:
        mapped = by_number.get(selected.number)

        if mapped is None or selected.number <= previous_number:
            raise ExtractionError("PDF selected chapter evidence is absent or unordered")

        if (
            selected.first_page != mapped.first_page
            or selected.last_page != mapped.last_page
            or selected.diagnostics.excluded_pages != mapped.excluded_pages
        ):
            raise ExtractionError("PDF selected chapter disagrees with complete map evidence")

        previous_number = selected.number

    used_pages = evidence.used_pages

    records = _checked_verification_records(
        evidence.warned_page_verifications,
        source_sha256=extraction.source_sha256,
    )

    if any(
        record.page not in used_pages or record.page in evidence.contents_range_pages
        for record in records
    ):
        raise WarnedStructuralPageError(verification.ERROR)

    return used_pages


def _required_warning_verifications(
    evidence: ExtractionEvidence,
    *,
    warned_pages: tuple[int, ...],
    page_count: int,
) -> tuple[int, ...]:
    """Determine verification scope after complete-map validation."""
    _validate_complete_map(
        evidence,
        page_count=page_count,
    )

    warned = validate_warning_pages(
        warned_pages,
        page_count=page_count,
    )

    conflicting = warned.intersection(evidence.used_pages)

    contents_conflicts = conflicting.intersection(evidence.contents_range_pages)

    if evidence.expected_chapter_count is None and contents_conflicts:
        # Strict contents behavior is explicitly unchanged.
        raise WarnedStructuralPageError(verification.ERROR)

    # Count-pinned contents warnings retain their existing exception.
    # No other structural page can enter that exception.
    required = conflicting.difference(evidence.contents_range_pages)

    return tuple(sorted(required))


def validate_structural_warnings(
    evidence: ExtractionEvidence,
    *,
    warned_pages: tuple[int, ...],
    page_count: int,
    source_sha256: str | None = None,
) -> None:
    """Require exact successful receipts for all conflicted structural pages."""
    required = _required_warning_verifications(
        evidence,
        warned_pages=warned_pages,
        page_count=page_count,
    )

    if required and source_sha256 is None:
        raise WarnedStructuralPageError(verification.ERROR)

    records = _checked_verification_records(
        evidence.warned_page_verifications,
        source_sha256=source_sha256,
    )

    if tuple(record.page for record in records) != required:
        raise WarnedStructuralPageError(verification.ERROR)


def mapped_excluded_pages(
    evidence: ExtractionEvidence,
) -> tuple[int, ...]:
    """Return the ordered exclusion inventory of the complete chapter map.

    The caller must first validate the complete structural evidence.
    """
    return tuple(number for chapter in evidence.chapter_ranges for number in chapter.excluded_pages)


@dataclass(frozen=True, slots=True)
class HyphenResolutions:
    source_sha256: str
    prefixes: tuple[str, ...]
    resolutions: tuple[tuple[str, Resolution], ...]

    @property
    def fingerprint(self) -> str:
        return _sha(
            _canonical(
                {
                    "schema": RESOLUTION_SCHEMA,
                    "source_sha256": self.source_sha256,
                    "prefixes": self.prefixes,
                    "resolutions": dict(self.resolutions),
                }
            )
        )


def _unique_object(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    """Reject duplicate JSON keys without exposing private key text."""
    result: dict[str, object] = {}

    for key, value in pairs:
        if key in result:
            raise ExtractionError("duplicate hyphen resolution JSON key")

        result[key] = value

    return result


def _decode_private_resolution_json(
    raw: bytes,
) -> object:
    """Decode private JSON without exposing decoder or parser details."""
    failed = object()

    try:
        payload: object = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
        )
    except (UnicodeError, ValueError, RecursionError):
        payload = failed

    # Raise after the decoder exception is no longer being handled, so
    # neither __cause__ nor __context__ retains the private payload.
    if payload is failed:
        raise ExtractionError("invalid hyphen resolution JSON")

    return payload


def parse_hyphen_resolutions(
    raw: bytes,
    *,
    source_sha256: str,
) -> HyphenResolutions:
    """Load strict, source-bound private normalization decisions."""
    _digest(source_sha256)

    if not 0 < len(raw) <= MAX_RESOLUTION_BYTES:
        raise ExtractionError("hyphen resolution file exceeds byte bound")

    payload = _decode_private_resolution_json(raw)

    data = _mapping(payload)

    if set(data) != {
        "schema",
        "source_sha256",
        "prefixes",
        "resolutions",
    }:
        raise ExtractionError("invalid hyphen resolution schema")

    if data["schema"] != RESOLUTION_SCHEMA or data["source_sha256"] != source_sha256:
        raise ExtractionError("hyphen resolution source binding mismatch")

    prefixes = tuple(_string(value) for value in _array(data["prefixes"]))

    if (
        not prefixes
        or len(prefixes) > 64
        or len(prefixes) != len(set(prefixes))
        or any(PREFIX.fullmatch(value) is None for value in prefixes)
    ):
        raise ExtractionError("invalid reviewed hyphen prefixes")

    entries = _mapping(data["resolutions"])

    if len(entries) > MAX_RESOLUTIONS:
        raise ExtractionError("too many hyphen resolutions")

    decisions: list[tuple[str, Resolution]] = []

    for token, decision in sorted(entries.items()):
        if (
            token != token.casefold()
            or not _is_letter_token(token)
            or len(token) > 128
            or not any(token.startswith(prefix) for prefix in prefixes)
        ):
            raise ExtractionError("invalid reviewed hyphen token")

        if decision == "restore_hyphen":
            decisions.append((token, "restore_hyphen"))

        elif decision == "keep_joined":
            decisions.append((token, "keep_joined"))

        else:
            raise ExtractionError("invalid reviewed hyphen decision")

    return HyphenResolutions(
        source_sha256,
        tuple(sorted(prefixes)),
        tuple(decisions),
    )


def _read_private_resolution_bytes(path: Path) -> bytes:
    """Read one bounded regular-file snapshot without following a symlink."""
    # Fail closed on platforms without the required descriptor semantics.
    if not hasattr(os, "O_NONBLOCK") or not hasattr(os, "O_NOFOLLOW"):
        raise ExtractionError("private hyphen resolution secure file opening is unsupported")

    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)

    descriptor: int | None = None
    open_error = "private hyphen resolution file cannot be read"

    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            open_error = "hyphen resolution file is a symlink"
    except ValueError:
        # UnicodeEncodeError (a ValueError subclass) and embedded-NUL
        # path failures both sanitize to the fixed read error.
        descriptor = None

    # Raise outside the exception handlers so the original filesystem
    # or encoding exception is not retained through __context__.
    if descriptor is None:
        raise ExtractionError(open_error)

    try:
        metadata = os.fstat(descriptor)

        if not stat.S_ISREG(metadata.st_mode):
            raise ExtractionError("private hyphen resolution must be a regular file")

        # Do not trust only st_size: the file could change after fstat.
        if metadata.st_size > MAX_RESOLUTION_BYTES:
            raise ExtractionError("private hyphen resolution file exceeds byte bound")

        remaining = MAX_RESOLUTION_BYTES + 1
        chunks: list[bytes] = []

        while remaining > 0:
            chunk = os.read(descriptor, min(65_536, remaining))

            if not chunk:
                break

            chunks.append(chunk)
            remaining -= len(chunk)

        return b"".join(chunks)

    except OSError:
        raise ExtractionError("private hyphen resolution file cannot be read") from None

    finally:
        try:
            os.close(descriptor)
        except OSError:
            raise ExtractionError("private hyphen resolution file cannot be closed") from None


def load_hyphen_resolutions(
    path: Path,
    *,
    source_sha256: str,
) -> HyphenResolutions:
    """Read bounded private resolution evidence with sanitized parsing."""
    raw = _read_private_resolution_bytes(path)

    return parse_hyphen_resolutions(
        raw,
        source_sha256=source_sha256,
    )


def empty_hyphen_resolutions(
    source_sha256: str,
) -> HyphenResolutions:
    _digest(source_sha256)
    return HyphenResolutions(
        source_sha256,
        tuple(sorted(DEFAULT_PREFIXES)),
        (),
    )


def _parse_span(value: object) -> Span | None:
    data = _mapping(value)
    text = _string(data.get("text"))

    if not text:
        return None

    if "\ufffd" in text or any(0xD800 <= ord(character) <= 0xDFFF for character in text):
        raise ExtractionError("PDF contains undecodable source glyphs")

    size = _number(data.get("size"))
    flags = data.get("flags")

    if size <= 0 or type(flags) is not int or flags < 0:
        raise ExtractionError("invalid PDF span typography")

    return Span(
        text=text,
        size=size,
        flags=flags,
        font=_string(data.get("font")),
        bbox=_bbox(data.get("bbox")),
    )


def normalize_pages(
    page_dicts: Sequence[PageDict],
) -> tuple[Page, ...]:
    """Validate bounded geometry without depending on PyMuPDF."""
    if not 1 <= len(page_dicts) <= MAX_PAGES:
        raise ExtractionError("PDF page count exceeds supported bound")

    pages: list[Page] = []
    total_lines = 0
    total_spans = 0
    total_chars = 0
    total_images = 0

    for number, data in enumerate(page_dicts, start=1):
        width = _number(data.get("width"))
        height = _number(data.get("height"))

        if width <= 0 or height <= 0:
            raise ExtractionError("invalid PDF page dimensions")

        lines: list[Line] = []
        images: list[Image] = []

        for block_index, value in enumerate(_array(data.get("blocks"))):
            block = _mapping(value)
            kind = block.get("type")

            if kind == 0:
                for line_index, raw_line in enumerate(_array(block.get("lines"))):
                    total_lines += 1
                    if total_lines > MAX_LINES:
                        raise ExtractionError("PDF line bound exceeded")

                    line = _mapping(raw_line)
                    direction = _array(line.get("dir", (1.0, 0.0)))
                    if (
                        len(direction) != 2
                        or abs(_number(direction[0]) - 1.0) > 0.01
                        or abs(_number(direction[1])) > 0.01
                    ):
                        raise ExtractionError("unsupported rotated PDF text")

                    if line.get("wmode", 0) != 0:
                        raise ExtractionError("unsupported vertical PDF writing mode")

                    spans: list[Span] = []
                    for raw_span in _array(line.get("spans")):
                        total_spans += 1
                        if total_spans > MAX_SPANS:
                            raise ExtractionError("PDF span bound exceeded")

                        span = _parse_span(raw_span)
                        if span is None:
                            continue

                        total_chars += len(span.text)
                        if total_chars > MAX_TEXT_CHARS:
                            raise ExtractionError("PDF text bound exceeded")
                        spans.append(span)

                    if spans and any(span.text.strip() for span in spans):
                        lines.append(
                            Line(
                                number,
                                block_index,
                                line_index,
                                tuple(spans),
                                _union([span.bbox for span in spans]),
                            )
                        )

            elif kind == 1:
                image = block.get("image")
                if not isinstance(image, bytes) or not image:
                    raise ExtractionError("PDF image payload is absent")

                total_images += len(image)
                if len(image) > MAX_IMAGE_BYTES or total_images > MAX_TOTAL_IMAGE_BYTES:
                    raise ExtractionError("PDF image bound exceeded")

                images.append(
                    Image(
                        number,
                        block_index,
                        _bbox(block.get("bbox")),
                        image,
                        _string(block.get("ext", "image")),
                    )
                )

            else:
                raise ExtractionError("unsupported PDF dictionary block kind")

        lines.sort(
            key=lambda line: (
                line.bbox[1],
                line.bbox[0],
                line.block_index,
                line.line_index,
            )
        )
        images.sort(
            key=lambda image: (
                image.bbox[1],
                image.bbox[0],
                image.block_index,
            )
        )

        pages.append(
            Page(
                number,
                width,
                height,
                tuple(lines),
                tuple(images),
            )
        )

    return tuple(pages)


def estimate_body_size(pages: Sequence[Page]) -> float:
    """Return the character-weighted modal font size, in PDF points.

    Quantization reduces incidental floating-point font-size differences.
    An equally weighted competing mode is treated as ambiguous.
    """
    counts: Counter[float] = Counter()

    for page in pages:
        for line in page.lines:
            for span in line.spans:
                size = round(span.size, 1)
                counts[size] += span.characters

    if not counts:
        raise ExtractionError("PDF has no usable text layer")

    ranked = counts.most_common(2)

    if len(ranked) == 2 and ranked[0][1] == ranked[1][1]:
        raise ExtractionError("ambiguous modal PDF body size")

    return ranked[0][0]


def _centered(
    line: Line,
    page: Page,
    body_size: float,
    config: LayoutConfig,
) -> bool:
    center = (line.bbox[0] + line.bbox[2]) / 2
    return abs(center - page.width / 2) <= config.center_tolerance_em * body_size


def _opening_line(
    line: Line,
    page: Page,
    body_size: float,
    config: LayoutConfig,
) -> bool:
    ratio = line.size / body_size
    return (
        not line.bold
        and config.opening_min_ratio <= ratio <= config.opening_max_ratio
        and _centered(line, page, body_size, config)
    )


def _parse_contents_with_evidence(
    pages: Sequence[Page],
    config: LayoutConfig,
) -> tuple[tuple[ChapterTitle, ...], tuple[int, ...]]:
    """Parse numbered entries and retain their contributing physical pages."""
    titles: list[ChapterTitle] = []
    normalized_titles: set[str] = set()
    contributing_pages: set[int] = set()

    for page in pages:
        if not (config.contents_start_page <= page.number <= config.contents_end_page):
            continue

        for line in page.lines:
            match = CONTENTS_ENTRY.fullmatch(line.text)

            if match is None:
                continue

            number = int(match.group(1))
            title = match.group(2).strip()
            normalized = _norm(title)

            if number != len(titles) + 1:
                raise ExtractionError("contents chapter numbering has a gap or duplicate")

            if not normalized or normalized in normalized_titles:
                raise ExtractionError("duplicate or empty contents chapter title")

            normalized_titles.add(normalized)
            titles.append(ChapterTitle(number, title))
            contributing_pages.add(page.number)

    if not titles:
        raise ExtractionError("no numbered chapters found in contents")

    return (
        tuple(titles),
        tuple(sorted(contributing_pages)),
    )


def parse_contents(
    pages: Sequence[Page],
    config: LayoutConfig,
) -> tuple[ChapterTitle, ...]:
    """Preserve the existing public contents-parser interface."""
    titles, _contributing_pages = _parse_contents_with_evidence(
        pages,
        config,
    )

    return titles


def _terminal_heading(
    line: Line,
    page: Page,
    body_size: float,
    config: LayoutConfig,
) -> bool:
    return (
        _norm(line.text) in TERMINAL_HEADINGS
        and _centered(line, page, body_size, config)
        and (line.size >= config.summary_min_ratio * body_size or line.bold)
    )


def _body_end(
    pages: Sequence[Page],
    config: LayoutConfig,
    body_size: float,
) -> int:
    """Find an unambiguous end boundary, or use reviewed configuration."""
    explicit = config.body_end_page_exclusive
    if explicit is not None:
        return explicit

    # Without an explicit boundary, require visible terminal evidence.
    # Multiple terminal sections are normal; use the first one.
    for page in pages[config.contents_end_page :]:
        terminal = [line for line in page.lines if _terminal_heading(line, page, body_size, config)]

        if terminal:
            if terminal[0] != page.lines[0]:
                raise ExtractionError(
                    "back matter shares a body page; page-level boundary is ambiguous"
                )
            return page.number

    raise ExtractionError("final chapter boundary requires reviewed exclusive end page")


def _is_part_divider(
    page: Page,
    body_size: float,
    config: LayoutConfig,
) -> bool:
    """Recognize the supported two-line divider typography."""
    if len(page.lines) != 2 or page.images:
        return False

    first, second = page.lines

    if not (
        _centered(first, page, body_size, config) and _centered(second, page, body_size, config)
    ):
        return False

    if not first.bold:
        return False

    if first.size < config.drop_cap_min_ratio * body_size:
        return False

    if not (config.opening_min_ratio <= second.size / body_size <= config.opening_max_ratio):
        return False

    minimum_size = config.summary_min_ratio * body_size

    return all(
        span.size >= minimum_size
        for line in page.lines
        for span in line.spans
        if span.characters > 0
    )


def _trim_trailing_divider(
    pages: Sequence[Page],
    chapter: ChapterRange,
    *,
    body_size: float,
    config: LayoutConfig,
    next_opening_page: int | None = None,
) -> ChapterRange:
    """Exclude one trailing divider only with adjacent chapter evidence."""
    if chapter.last_page < chapter.first_page:
        raise ExtractionError("chapter range contains zero pages")

    if not 1 <= chapter.first_page <= chapter.last_page <= len(pages):
        raise ExtractionError("chapter range is outside physical PDF pages")

    if chapter.first_page != chapter.opening.page:
        raise ExtractionError("chapter range disagrees with its opening page")

    if chapter.first_page == chapter.last_page:
        return chapter

    trailing = pages[chapter.last_page - 1]

    if trailing.number != chapter.last_page:
        raise ExtractionError("chapter range physical page identity mismatch")

    if next_opening_page is None:
        return chapter

    if next_opening_page != trailing.number + 1:
        raise ExtractionError("divider exclusion requires an adjacent chapter opening")

    if next_opening_page > len(pages):
        raise ExtractionError("following chapter opening is outside PDF pages")

    if not _is_part_divider(trailing, body_size, config):
        return chapter

    preceding = pages[chapter.last_page - 2]

    if preceding.number != trailing.number - 1:
        raise ExtractionError("divider preceding page identity mismatch")

    if not _has_body_size_text(preceding, body_size, config):
        return chapter

    return ChapterRange(
        opening=chapter.opening,
        first_page=chapter.first_page,
        last_page=chapter.last_page - 1,
        excluded_pages=(*chapter.excluded_pages, trailing.number),
    )


_TITLE_MAX_TOP_GAP_RATIO = 2.5


_TITLE_MAX_SIZE_DIFFERENCE = 0.05


def _adjacent_title_lines(previous: Line, current: Line) -> bool:
    """Require consecutive lines to share title typography and geometry."""
    if previous.page != current.page:
        return False

    top_gap = current.bbox[1] - previous.bbox[1]

    if not 0.0 < top_gap <= _TITLE_MAX_TOP_GAP_RATIO * previous.size:
        return False

    return abs(current.size - previous.size) <= _TITLE_MAX_SIZE_DIFFERENCE * previous.size


_MAX_TITLE_LINES = 3


def _collect_title_run(
    page: Page,
    start: int,
    *,
    body_size: float,
    config: LayoutConfig,
) -> tuple[Line, ...]:
    """Collect a complete geometrically coherent non-number title run.

    Typography alone does not establish that a run is a chapter opening.
    The chapter-opening line limit is enforced by the caller only after
    establishing the run's relationship to contents evidence.
    """
    collected: list[Line] = []

    for candidate in page.lines[start:]:
        if not _opening_line(candidate, page, body_size, config):
            break

        # An all-digit first row can be the chapter title itself when
        # the numbered opening geometry qualifies it. A numeric row
        # anywhere later in a run remains another chapter's number.
        if NUMBER_LINE.fullmatch(candidate.text) is not None and (
            collected
            or not _has_numbered_opening_geometry(
                page,
                start,
                (candidate,),
                body_size=body_size,
                config=config,
            )
        ):
            break

        if collected and not _adjacent_title_lines(collected[-1], candidate):
            break

        collected.append(candidate)

    return tuple(collected)


def _matching_title_prefixes(
    title_lines: tuple[Line, ...],
    by_title: Mapping[str, ChapterTitle],
) -> tuple[ChapterTitle, ...]:
    """Return contents records matching proper visual-title prefixes."""
    matched: list[ChapterTitle] = []

    limit = min(
        len(title_lines) - 1,
        _MAX_TITLE_LINES,
    )

    for stop in range(1, limit + 1):
        prefix = _join_title_lines(title_lines[:stop])
        title = by_title.get(_norm(prefix))

        if title is not None:
            matched.append(title)

    return tuple(matched)


def _title_prefix_matches_contents(
    title_lines: tuple[Line, ...],
    by_title: Mapping[str, ChapterTitle],
) -> bool:
    """Preserve the existing boolean prefix-query interface."""
    return bool(
        _matching_title_prefixes(
            title_lines,
            by_title,
        )
    )


_OPENING_MAX_ROW_OVERLAP_RATIO = 0.25


def _separate_opening_rows(
    number_line: Line,
    title_line: Line,
) -> bool:
    """Require a number row and title row with bounded font-box overlap."""
    if number_line.page != title_line.page:
        return False

    if title_line.bbox[1] <= number_line.bbox[1] or title_line.bbox[3] <= number_line.bbox[3]:
        return False

    number_height = number_line.bbox[3] - number_line.bbox[1]
    title_height = title_line.bbox[3] - title_line.bbox[1]

    maximum_overlap = _OPENING_MAX_ROW_OVERLAP_RATIO * min(number_height, title_height)

    return _vertical_overlap(number_line.bbox, title_line.bbox) <= maximum_overlap


def _qualified_title_prefix(
    page: Page,
    index: int,
    title_lines: tuple[Line, ...],
    by_title: Mapping[str, ChapterTitle],
    *,
    body_size: float,
    config: LayoutConfig,
) -> bool:
    """Require ordinal, position, typography and row evidence for a prefix."""
    if index != 1 or not title_lines:
        return False

    number_line = page.lines[0]
    number_match = NUMBER_LINE.fullmatch(number_line.text)

    if number_match is None:
        return False

    if not _opening_line(
        number_line,
        page,
        body_size,
        config,
    ):
        return False

    if not _separate_opening_rows(
        number_line,
        title_lines[0],
    ):
        return False

    ordinal = int(number_match.group(1))

    return any(
        title.number == ordinal
        for title in _matching_title_prefixes(
            title_lines,
            by_title,
        )
    )


_MAX_UNLISTED_OPENING_GAP_EM = 3.0


def _has_numbered_opening_geometry(
    page: Page,
    index: int,
    title_lines: tuple[Line, ...],
    *,
    body_size: float,
    config: LayoutConfig,
) -> bool:
    """Recognize complete nearby opening rows independently of contents."""
    if index != 1 or not title_lines:
        return False

    number_line = page.lines[0]

    if NUMBER_LINE.fullmatch(number_line.text) is None:
        return False

    if not _opening_line(number_line, page, body_size, config):
        return False

    first_title = title_lines[0]

    if not _opening_line(first_title, page, body_size, config):
        return False

    if not _separate_opening_rows(number_line, first_title):
        return False

    gap = first_title.bbox[1] - number_line.bbox[3]

    return gap <= _MAX_UNLISTED_OPENING_GAP_EM * body_size


def locate_chapters(
    pages: Sequence[Page],
    titles: Sequence[ChapterTitle],
    body_size: float,
    config: LayoutConfig,
) -> tuple[ChapterRange, ...]:
    """Match contents against complete, independently detected openings."""
    end = _body_end(pages, config, body_size)

    matches: dict[int, list[ChapterOpening]] = {title.number: [] for title in titles}
    by_title = {_norm(title.title): title for title in titles}

    for page in pages:
        if not config.contents_end_page < page.number < end:
            continue

        for index, line in enumerate(page.lines):
            if not _opening_line(line, page, body_size, config):
                continue

            numeric_row = NUMBER_LINE.fullmatch(line.text) is not None

            if numeric_row:
                if index != 1:
                    continue

                if NUMBER_LINE.fullmatch(page.lines[0].text) is None:
                    continue

            previous = page.lines[index - 1] if index > 0 else None

            if (
                previous is not None
                and NUMBER_LINE.fullmatch(previous.text) is None
                and _opening_line(previous, page, body_size, config)
                and _adjacent_title_lines(previous, line)
            ):
                continue

            # A numeric title is still part of a coherent title run.
            # Its later nonnumeric lines must not become independent
            # opening candidates.
            if (
                index > 1
                and previous is not None
                and index == 2
                and NUMBER_LINE.fullmatch(previous.text) is not None
                and _has_numbered_opening_geometry(
                    page,
                    1,
                    (previous,),
                    body_size=body_size,
                    config=config,
                )
                and _adjacent_title_lines(previous, line)
            ):
                continue

            title_lines = _collect_title_run(
                page,
                index,
                body_size=body_size,
                config=config,
            )

            joined = _join_title_lines(title_lines)
            title = by_title.get(_norm(joined))

            prefix_match = title is None and _qualified_title_prefix(
                page,
                index,
                title_lines,
                by_title,
                body_size=body_size,
                config=config,
            )

            number_match = NUMBER_LINE.fullmatch(previous.text) if previous is not None else None

            unlisted_opening = title is None and _has_numbered_opening_geometry(
                page,
                index,
                title_lines,
                body_size=body_size,
                config=config,
            )

            if len(title_lines) > _MAX_TITLE_LINES:
                if prefix_match or unlisted_opening:
                    raise ExtractionError("chapter opening title exceeds supported line bound")

                if title is None:
                    continue

                if (
                    index != 1
                    or previous is None
                    or number_match is None
                    or int(number_match.group(1)) != title.number
                    or not _opening_line(
                        previous,
                        page,
                        body_size,
                        config,
                    )
                ):
                    raise ExtractionError(
                        "overlong contents-related chapter title has no valid number line"
                    )

                if not _separate_opening_rows(
                    previous,
                    title_lines[0],
                ):
                    raise ExtractionError(f"chapter {title.number} number and title rows overlap")

                raise ExtractionError("chapter opening title exceeds supported line bound")

            if title is None:
                if prefix_match:
                    raise ExtractionError("chapter opening title only prefix-matches contents")

                if unlisted_opening:
                    raise ExtractionError("complete PDF body opening is absent from contents")

                continue

            if previous is None:
                raise ExtractionError(f"chapter {title.number} title has no number line")

            if (
                number_match is None
                or int(number_match.group(1)) != title.number
                or not _opening_line(previous, page, body_size, config)
            ):
                raise ExtractionError(f"chapter {title.number} opening number mismatch")

            if index != 1:
                raise ExtractionError(f"chapter {title.number} overlaps preceding page text")

            if not _separate_opening_rows(previous, title_lines[0]):
                raise ExtractionError(f"chapter {title.number} number and title rows overlap")

            matches[title.number].append(
                ChapterOpening(
                    title,
                    page.number,
                    previous,
                    title_lines,
                )
            )

    openings: list[ChapterOpening] = []

    for title in titles:
        found = matches[title.number]

        if not found:
            raise ExtractionError(f"chapter {title.number} opening not found")

        if len(found) != 1:
            raise ExtractionError(f"chapter {title.number} opening found more than once")

        openings.append(found[0])

    ranges: list[ChapterRange] = []

    for index, opening in enumerate(openings):
        following = openings[index + 1].page if index + 1 < len(openings) else None

        next_page = following if following is not None else end

        if next_page < opening.page:
            raise ExtractionError("chapter openings are out of order")

        if next_page == opening.page:
            raise ExtractionError("chapter page ranges overlap")

        chapter = ChapterRange(
            opening,
            opening.page,
            next_page - 1,
        )

        ranges.append(
            _trim_trailing_divider(
                pages,
                chapter,
                body_size=body_size,
                config=config,
                next_opening_page=following,
            )
        )

    return tuple(ranges)


def classify_line(
    line: Line,
    page: Page,
    body_size: float,
    config: LayoutConfig,
) -> BlockKind:
    """Classify structural typography, not individual emphasis runs."""
    ratio = line.size / body_size

    if ratio <= config.caption_max_ratio:
        return "figcaption"

    if ratio < config.sidebar_max_ratio:
        return "h3" if line.bold else "caption"

    if line.bold:
        if ratio >= config.summary_min_ratio:
            return "h2"

        if (
            config.section_min_ratio <= ratio <= config.section_max_ratio
            and line.text.isupper()
            and _centered(line, page, body_size, config)
        ):
            return "h2"

    return "p"


def _drop_span(span: Span, body_size: float, config: LayoutConfig) -> bool:
    return span.bold and span.size >= config.drop_cap_min_ratio * body_size


def _validate_horizontal_spans(
    spans: Sequence[Span],
    body_size: float,
) -> None:
    for left, right in pairwise(spans):
        if right.bbox[0] < left.bbox[2] - 0.12 * body_size:
            raise ExtractionError("overlapping PDF glyph geometry is ambiguous")


_LIST_MARKER = re.compile(r"(?:[0-9]+\.|[\u2022\u25cf\u25e6\u25aa\u2023\u2043])")


_LIST_MIN_VERTICAL_OVERLAP = 0.80


_LIST_MAX_GAP_EM = 4.0


_DROP_MIN_VERTICAL_OVERLAP = 0.50


_DROP_MAX_LINES = 4


_MAX_HORIZONTAL_OVERLAP_EM = 0.12


def _same_list_row(
    marker: Line,
    candidate: Line,
    body_size: float,
) -> bool:
    """Require strong vertical alignment and bounded horizontal separation."""
    if marker.page != candidate.page:
        return False

    marker_height = marker.bbox[3] - marker.bbox[1]
    candidate_height = candidate.bbox[3] - candidate.bbox[1]

    overlap = _vertical_overlap(marker.bbox, candidate.bbox)

    if overlap < _LIST_MIN_VERTICAL_OVERLAP * max(
        marker_height,
        candidate_height,
    ):
        return False

    gap = candidate.bbox[0] - marker.bbox[2]

    return 0.0 <= gap <= _LIST_MAX_GAP_EM * body_size


def _merge_list_pair(marker: Line, item: Line) -> Line:
    """Combine a previously validated marker and item without glyph loss."""
    marker_spans = list(marker.spans)
    final_span = marker_spans[-1]

    marker_spans[-1] = Span(
        text=final_span.text.rstrip() + " ",
        size=final_span.size,
        flags=final_span.flags,
        font=final_span.font,
        bbox=final_span.bbox,
    )

    item_spans = list(item.spans)
    first_span = item_spans[0]

    item_spans[0] = Span(
        text=first_span.text.lstrip(),
        size=first_span.size,
        flags=first_span.flags,
        font=first_span.font,
        bbox=first_span.bbox,
    )

    spans = (*marker_spans, *item_spans)

    combined = Line(
        page=marker.page,
        block_index=marker.block_index,
        line_index=marker.line_index,
        spans=spans,
        bbox=_union([span.bbox for span in spans]),
        list_item_x0=item.bbox[0],
    )

    if combined.text != f"{marker.text} {item.text}":
        raise ExtractionError("PDF list merge changed observed item text")

    return combined


def _inline_list_continuation(
    line: Line,
    *,
    body_size: float,
    images: Sequence[Image] = (),
) -> ListContinuationEvidence:
    """Recover inline list indentation only from a proven local corridor."""
    parts = line.text.split(maxsplit=1)

    if len(parts) != 2 or _LIST_MARKER.fullmatch(parts[0]) is None:
        raise ExtractionError("invalid PDF inline list marker")

    marker_text, item_text = parts

    unproven = ListContinuationEvidence(
        page=line.page,
        marker_x0=line.bbox[0],
        item_x0=None,
    )

    for boundary in range(1, len(line.spans)):
        marker_spans = line.spans[:boundary]
        item_spans = line.spans[boundary:]

        observed_marker = "".join(span.text for span in marker_spans)
        observed_item = "".join(span.text for span in item_spans)

        if observed_marker.strip() != marker_text:
            continue

        if observed_item.strip() != item_text:
            continue

        visible_marker = tuple(span for span in marker_spans if span.text.strip())
        visible_item = tuple(span for span in item_spans if span.text.strip())

        if not visible_marker or not visible_item:
            continue

        marker_bbox = _union([span.bbox for span in visible_marker])
        item_bbox = _union([span.bbox for span in visible_item])

        marker_x0 = marker_bbox[0]
        marker_x1 = marker_bbox[2]
        item_x0 = item_bbox[0]

        if visible_item[0].bbox[0] != item_x0:
            continue

        if not (line.bbox[0] <= marker_x0 < marker_x1 < item_x0 < line.bbox[2]):
            continue

        visible = (*visible_marker, *visible_item)

        if any(right.bbox[0] < left.bbox[2] for left, right in pairwise(visible)):
            continue

        # A decoded line may contain text from two independent columns.
        # Do not authorize a list connection across a large gutter.
        gap = item_x0 - marker_x1

        if gap > _LIST_MAX_GAP_EM * body_size:
            raise ExtractionError("inline PDF list marker exceeds supported item gap")

        if any(
            _image_interrupts_list_corridor(
                line.page,
                marker_bbox,
                item_bbox,
                image,
            )
            for image in images
        ):
            raise ExtractionError("image interrupts PDF list marker and item row")

        return ListContinuationEvidence(
            page=line.page,
            marker_x0=marker_x0,
            item_x0=item_x0,
        )

    return unproven


def _list_continuation_evidence(
    line: Line,
    *,
    body_size: float,
    images: Sequence[Image] = (),
) -> ListContinuationEvidence:
    """Establish measured list continuation evidence without guessing."""
    if line.list_item_x0 is None:
        return _inline_list_continuation(
            line,
            body_size=body_size,
            images=images,
        )

    if not (line.bbox[0] < line.list_item_x0 < line.bbox[2]):
        raise ExtractionError("merged PDF list item has invalid indentation evidence")

    return ListContinuationEvidence(
        page=line.page,
        marker_x0=line.bbox[0],
        item_x0=line.list_item_x0,
    )


def _competes_with_list_row(
    marker: Line,
    item: Line,
    other: Line,
) -> bool:
    """Detect competing text extending into either component's item row."""
    if other.page != marker.page:
        return False

    # A fragment can begin to the left of the marker and still extend
    # across the item region. Test its right edge, not its left edge.
    if other.bbox[2] <= marker.bbox[2]:
        return False

    other_height = other.bbox[3] - other.bbox[1]
    minimum_overlap = _LIST_MIN_VERTICAL_OVERLAP * other_height

    return (
        _vertical_overlap(marker.bbox, other.bbox) >= minimum_overlap
        or _vertical_overlap(item.bbox, other.bbox) >= minimum_overlap
    )


def _image_interrupts_list_corridor(
    page: int,
    marker_bbox: BBox,
    item_bbox: BBox,
    image: Image,
) -> bool:
    """Detect image geometry interrupting a proven marker/item connection."""
    if image.page != page:
        return False

    band_top = min(marker_bbox[1], item_bbox[1])
    band_bottom = max(marker_bbox[3], item_bbox[3])

    vertical_intersection = image.bbox[1] < band_bottom and image.bbox[3] > band_top

    horizontal_intersection = image.bbox[0] < item_bbox[0] and image.bbox[2] > marker_bbox[2]

    return vertical_intersection and horizontal_intersection


def _image_interrupts_list_pair(
    marker: Line,
    item: Line,
    image: Image,
) -> bool:
    """Detect an image interrupting a standalone marker/item pair."""
    return _image_interrupts_list_corridor(
        marker.page,
        marker.bbox,
        item.bbox,
        image,
    )


def _verified_list_column_split(
    lines: Sequence[Line],
    *,
    body_size: float,
    config: LayoutConfig,
) -> float | None:
    """Find a conservatively established independent right-column gutter."""
    proposed: set[float] = set()
    alignment_tolerance = config.indent_tolerance_em * body_size

    for marker in lines:
        if _LIST_MARKER.fullmatch(marker.text) is None:
            continue

        candidates = [
            candidate
            for candidate in lines
            if candidate is not marker and _same_list_row(marker, candidate, body_size)
        ]

        if len(candidates) != 1:
            continue

        item = candidates[0]

        if _LIST_MARKER.fullmatch(item.text) is not None:
            continue

        for other in lines:
            if other is marker or other is item:
                continue

            if not _competes_with_list_row(marker, item, other):
                continue

            if other.bbox[0] - item.bbox[2] < body_size:
                continue

            right_anchor = other.bbox[0]
            split = right_anchor - body_size / 2.0

            left = tuple(line for line in lines if line.bbox[2] <= split)
            right = tuple(line for line in lines if line.bbox[0] >= split)

            # No source line may cross the proposed gutter or belong
            # to both columns.
            if not left or len(right) < 2 or len(left) + len(right) != len(lines):
                continue

            left_edge = max(line.bbox[2] for line in left)
            right_edge = min(line.bbox[0] for line in right)

            if right_edge - left_edge < body_size:
                continue

            if any(abs(line.bbox[0] - right_anchor) >= alignment_tolerance for line in right):
                continue

            witnesses: list[Line] = []

            for right_line in right:
                right_height = right_line.bbox[3] - right_line.bbox[1]

                if any(
                    left_line.page == right_line.page
                    and _vertical_overlap(
                        left_line.bbox,
                        right_line.bbox,
                    )
                    >= _LIST_MIN_VERTICAL_OVERLAP
                    * max(
                        right_height,
                        left_line.bbox[3] - left_line.bbox[1],
                    )
                    for left_line in left
                ):
                    witnesses.append(right_line)

            independent_rows = any(
                first.bbox[3] <= second.bbox[1] or second.bbox[3] <= first.bbox[1]
                for index, first in enumerate(witnesses)
                for second in witnesses[index + 1 :]
            )

            if not independent_rows:
                continue

            # Use the actual clear gutter, not one candidate's estimated
            # left edge, to obtain a stable partition.
            proposed.add((left_edge + right_edge) / 2.0)

    if len(proposed) > 1:
        raise ExtractionError("ambiguous PDF list column geometry")

    if not proposed:
        return None

    return next(iter(proposed))


def _merge_list_markers(
    lines: Sequence[Line],
    *,
    body_size: float,
    images: Sequence[Image] = (),
) -> tuple[Line, ...]:
    """Establish exclusive same-row ownership before merging markers.

    Candidate and competing-line checks inspect the complete physical
    page. Images must not interrupt a marker-to-item connection.
    """
    markers = {
        index for index, item in enumerate(lines) if _LIST_MARKER.fullmatch(item.text) is not None
    }

    assignments: dict[int, int] = {}
    owners: dict[int, int] = {}

    for index in sorted(markers):
        marker = lines[index]

        candidates = [
            position
            for position, candidate in enumerate(lines)
            if position != index and _same_list_row(marker, candidate, body_size)
        ]

        if len(candidates) != 1:
            raise ExtractionError("isolated PDF list marker has missing or ambiguous item geometry")

        position = candidates[0]

        if position in markers:
            raise ExtractionError("isolated PDF list marker is followed by another marker")

        item = lines[position]

        for other_index, other in enumerate(lines):
            if other_index in (index, position):
                continue

            if _competes_with_list_row(marker, item, other):
                raise ExtractionError("isolated PDF list marker has competing same-row text")

        if any(_image_interrupts_list_pair(marker, item, image) for image in images):
            raise ExtractionError("image interrupts PDF list marker and item row")

        if position in owners:
            raise ExtractionError("PDF list item has multiple competing marker owners")

        assignments[index] = position
        owners[position] = index

    # No merge occurs before every assignment has been validated.
    merged: list[Line] = []

    for index, item in enumerate(lines):
        if index in owners:
            continue

        item_position = assignments.get(index)

        if item_position is None:
            merged.append(item)
            continue

        merged.append(
            _merge_list_pair(
                item,
                lines[item_position],
            )
        )

    merged.sort(
        key=lambda item: (
            item.page,
            item.bbox[1],
            item.bbox[0],
            item.block_index,
            item.line_index,
        )
    )

    return tuple(merged)


def _inside_drop_band(span: Span, initial: Span) -> bool:
    """Test overlap relative to the candidate span's own height."""
    height = span.bbox[3] - span.bbox[1]

    return _vertical_overlap(span.bbox, initial.bbox) >= _DROP_MIN_VERTICAL_OVERLAP * height


_DROP_WORD_JOIN_GAP_EM = 0.15


def _validate_initial_prefix(
    ordered: Sequence[Span],
    initial: Span,
    *,
    body_size: float,
    config: LayoutConfig,
) -> None:
    """Require the initial to start the row or have one proven prefix glyph."""
    initial_index = next(index for index, item in enumerate(ordered) if item is initial)

    if initial_index == 0:
        return

    preceding = ordered[:initial_index]

    # Do not accept complete preceding words, multiple glyph fragments,
    # or an explicit whitespace separator as part of the initial word.
    if len(preceding) != 1:
        raise ExtractionError("drop-cap initial has an unproven preceding fragment")

    prefix = preceding[0]

    if (
        len(prefix.text) != 1
        or not prefix.text.isalpha()
        or not (config.section_min_ratio <= prefix.size / body_size <= config.section_max_ratio)
    ):
        raise ExtractionError("drop-cap initial has an unproven preceding fragment")

    gap = initial.bbox[0] - prefix.bbox[2]

    if not (-_MAX_HORIZONTAL_OVERLAP_EM * body_size <= gap <= _DROP_WORD_JOIN_GAP_EM * body_size):
        raise ExtractionError("drop-cap preceding glyph lacks proven word adjacency")


def _validate_reconstructed_boundaries(
    ordered: Sequence[Span],
    lines: Sequence[Line],
    *,
    body_size: float,
) -> None:
    """Validate every newly introduced non-whitespace span boundary.

    Literal whitespace is preserved. Existing within-line adjacency is
    unchanged by reconstruction.

    Newly introduced adjacency requires tight geometric evidence even
    when either boundary character is punctuation, a symbol or a digit.
    """
    original_neighbors: set[tuple[int, int]] = set()

    for line in lines:
        original_neighbors.update((id(left), id(right)) for left, right in pairwise(line.spans))

    for left, right in pairwise(ordered):
        if not left.text or not right.text:
            raise ExtractionError("drop-cap boundary contains an empty source span")

        # A literal separator is retained by concatenation.
        if left.text[-1].isspace() or right.text[0].isspace():
            continue

        # This adjacency already existed in the observed extracted line.
        if (id(left), id(right)) in original_neighbors:
            continue

        gap = right.bbox[0] - left.bbox[2]

        if not (
            -_MAX_HORIZONTAL_OVERLAP_EM * body_size <= gap <= _DROP_WORD_JOIN_GAP_EM * body_size
        ):
            raise ExtractionError("drop-cap reconstructed word boundary lacks adjacency evidence")


def _repair_drop_cap(
    lines: Sequence[Line],
    *,
    body_size: float,
    config: LayoutConfig,
) -> tuple[str, int, RepairEvidence | None]:
    """Recover one geometrically proven opening row without inventing text."""
    if not lines:
        return "", 0, None

    first = lines[0]

    oversized = [
        span
        for line in lines[:_DROP_MAX_LINES]
        for span in line.spans
        if _drop_span(span, body_size, config)
        and (line is first or _vertical_overlap(span.bbox, first.bbox) > 0.0)
    ]

    if not oversized:
        return first.text, 1, None

    if len(oversized) != 1:
        raise ExtractionError("ambiguous oversized chapter opening")

    initial = oversized[0]
    fragment = initial.text.strip()

    if not fragment.isalpha() or len(fragment) > 3:
        raise ExtractionError("drop-cap initial fragment cannot be proven")

    cluster: list[Span] = []
    consumed = 0
    cluster_closed = False

    for index, line in enumerate(lines):
        if line.page != first.page:
            break

        participating = [span for span in line.spans if _inside_drop_band(span, initial)]

        if not participating:
            if any(span.bbox[1] < initial.bbox[3] for span in line.spans):
                raise ExtractionError("drop-cap span lies outside the opening row band")

            cluster_closed = True
            continue

        if cluster_closed:
            raise ExtractionError("drop-cap row has unconsumed nonconsecutive spans")

        if index >= _DROP_MAX_LINES:
            raise ExtractionError("drop-cap row exceeds the supported extracted-line bound")

        if len(participating) != len(line.spans):
            raise ExtractionError("drop-cap line mixes opening-row and outside-band spans")

        cluster.extend(participating)
        consumed = index + 1

    if not cluster or initial not in cluster:
        raise ExtractionError("drop-cap initial is absent from the proven opening row")

    if sum(_drop_span(span, body_size, config) for span in cluster) != 1:
        raise ExtractionError("ambiguous oversized chapter opening")

    if len(cluster) < 2:
        raise ExtractionError("drop-cap continuation is missing or ambiguous")

    ordered = sorted(
        cluster,
        key=lambda span: (span.bbox[0], span.bbox[1]),
    )

    for left, right in pairwise(ordered):
        gap = right.bbox[0] - left.bbox[2]

        if gap < -_MAX_HORIZONTAL_OVERLAP_EM * body_size:
            raise ExtractionError("drop-cap opening row has overlapping glyph geometry")

        if gap > config.drop_join_gap_em * body_size:
            raise ExtractionError("drop-cap opening row has disconnected glyph geometry")

    _validate_drop_baseline(cluster, initial, body_size)

    _validate_initial_prefix(
        ordered,
        initial,
        body_size=body_size,
        config=config,
    )

    _validate_reconstructed_boundaries(
        ordered,
        lines[:consumed],
        body_size=body_size,
    )

    rebuilt = "".join(span.text for span in ordered)

    if not rebuilt.strip():
        raise ExtractionError("drop-cap reconstruction is empty")

    observed = "".join(span.text for line in lines[:consumed] for span in line.spans)

    observed_inventory = Counter(_visible(observed))
    rebuilt_inventory = Counter(_visible(rebuilt))

    if observed_inventory != rebuilt_inventory:
        raise ExtractionError("drop-cap repair changes observed character inventory")

    if Counter(id(span) for line in lines[:consumed] for span in line.spans) != Counter(
        id(span) for span in ordered
    ):
        raise ExtractionError("drop-cap repair changes observed span inventory")

    # The visible-character check alone ignores literal separators.
    # Independently preserve the exact character inventory, including
    # whitespace and punctuation.
    if Counter(observed) != Counter(rebuilt):
        raise ExtractionError("drop-cap repair changes literal character inventory")

    first_word = WORD.search(rebuilt)

    if first_word is None:
        raise ExtractionError("drop-cap reconstruction has no observed word glyphs")

    evidence = RepairEvidence(
        kind="drop_cap_geometry",
        page=first.page,
        anchor="",
        observed_sha256=_text_sha(observed),
        normalized_sha256=_text_sha(rebuilt),
        glyph_count=len(_visible(first_word.group(0))),
    )

    return rebuilt, consumed, evidence


def _page_margin(
    page: Page,
    body_size: float,
    config: LayoutConfig,
) -> float:
    candidates = [
        line.bbox[0]
        for line in page.lines
        if classify_line(line, page, body_size, config) == "p"
        and config.section_min_ratio <= line.size / body_size <= config.section_max_ratio
        and not _centered(line, page, body_size, config)
    ]

    if not candidates:
        candidates = [
            line.bbox[0]
            for line in page.lines
            if classify_line(line, page, body_size, config) == "p"
        ]

    return min(candidates, default=0.0)


def _paragraph_break(
    previous: Line,
    current: Line,
    *,
    margin: float,
    body_size: float,
    config: LayoutConfig,
    list_continuation: ListContinuationEvidence | None = None,
) -> bool:
    """Determine paragraph boundaries using retained layout evidence."""
    if previous.page != current.page:
        # Preserve physical-page provenance rather than guessing whether
        # text continuing across a page boundary is the same paragraph.
        return True

    if list_continuation is not None:
        return (
            _classify_list_continuation(
                list_continuation,
                previous,
                current,
                margin=margin,
                body_size=body_size,
                config=config,
            )
            == "break"
        )

    gap = current.bbox[1] - previous.bbox[3]
    indent = current.bbox[0] - margin

    return (
        gap >= config.paragraph_gap_em * body_size
        or indent >= config.indent_tolerance_em * body_size
    )


@dataclass(slots=True)
class _DraftBlock:
    kind: BlockKind
    text: str
    first_page: int
    last_page: int
    image: Image | None = None
    repairs: list[RepairEvidence] = field(default_factory=list)


def _replace_anchor(
    evidence: RepairEvidence,
    anchor: str,
) -> RepairEvidence:
    return RepairEvidence(
        evidence.kind,
        evidence.page,
        anchor,
        evidence.observed_sha256,
        evidence.normalized_sha256,
        evidence.glyph_count,
    )


_LINE_END_HYPHENS = ("-", "\u2010", "\u2011")


def _join_paragraph_line(
    preceding: str,
    continuation: Line,
) -> str:
    """Join a proven paragraph continuation without losing source glyphs.

    Preserve the observed terminal hyphen and omit the inserted wrap
    space only when:

    - the preceding text ends with a supported literal hyphen;
    - the next raw span does not begin with whitespace;
    - the continuation begins with a lowercase alphabetic character.

    Capitalized, whitespace-led and nonalphabetic continuations retain
    the existing single-space joining behavior.
    """
    following = continuation.text

    if not following:
        raise ExtractionError("empty PDF paragraph continuation")

    if not continuation.spans:
        raise ExtractionError("PDF paragraph continuation has no spans")

    raw_start = continuation.spans[0].text

    if (
        preceding.endswith(_LINE_END_HYPHENS)
        and raw_start
        and not raw_start[0].isspace()
        and following[0].isalpha()
        and following[0].islower()
    ):
        return preceding + following

    # An em dash at the wrap needs no inserted space on either side.
    if preceding.endswith("\u2014") or following.startswith("\u2014"):
        return preceding + following

    return preceding + " " + following


def _bounded_list_alignment(
    position: float,
    column: float,
    *,
    columns: Sequence[float],
    tolerance: float,
) -> bool:
    """Match a column without crossing a neighboring column's midpoint."""
    nearest_separation = min(
        (abs(column - other) for other in columns if other != column),
        default=float("inf"),
    )

    effective_tolerance = min(
        tolerance,
        nearest_separation / 2.0,
    )

    return abs(position - column) < effective_tolerance


def _classify_list_continuation(
    evidence: ListContinuationEvidence,
    previous: Line,
    current: Line,
    *,
    margin: float,
    body_size: float,
    config: LayoutConfig,
) -> Literal["continue", "break"]:
    """Classify continuation only within independently bounded columns."""
    if current.page != evidence.page or previous.page != current.page:
        return "break"

    gap = current.bbox[1] - previous.bbox[3]

    if gap >= config.paragraph_gap_em * body_size:
        return "break"

    tolerance = config.indent_tolerance_em * body_size
    current_x0 = current.bbox[0]
    item_x0 = evidence.item_x0

    if item_x0 is None:
        # The item column is unknown, but a sufficiently separated
        # ordinary left margin can independently prove a paragraph break.
        if (
            abs(current_x0 - margin) < tolerance
            and evidence.marker_x0 - margin >= tolerance
            and evidence.marker_x0 - current_x0 >= tolerance
        ):
            return "break"

        raise ExtractionError("unproven PDF list continuation alignment")

    break_columns = (evidence.marker_x0, margin)
    columns = (item_x0, *break_columns)

    raw_item_aligned = abs(current_x0 - item_x0) < tolerance

    raw_break_aligned = any(abs(current_x0 - column) < tolerance for column in break_columns)

    # Preserve a proven ordinary paragraph break when no item-column
    # interpretation is supported.
    if raw_break_aligned and not raw_item_aligned:
        return "break"

    # Retain the existing rejection of positions between competing
    # columns rather than assigning them to the nearest column.
    if (
        raw_item_aligned
        and raw_break_aligned
        and current_x0 not in columns
        and any(
            abs(current_x0 - column) < tolerance
            and min(item_x0, column) < current_x0 < max(item_x0, column)
            for column in break_columns
        )
    ):
        raise ExtractionError("ambiguous PDF list continuation alignment")

    item_aligned = _bounded_list_alignment(
        current_x0,
        item_x0,
        columns=columns,
        tolerance=tolerance,
    )

    break_aligned = any(
        _bounded_list_alignment(
            current_x0,
            column,
            columns=columns,
            tolerance=tolerance,
        )
        for column in break_columns
    )

    if item_aligned and not break_aligned:
        return "continue"

    if break_aligned and not item_aligned:
        return "break"

    if raw_item_aligned and raw_break_aligned:
        raise ExtractionError("ambiguous PDF list continuation alignment")

    raise ExtractionError("unproven PDF list continuation alignment")


def _list_page_flows(
    page: Page,
    lines: Sequence[Line],
    *,
    body_size: float,
    config: LayoutConfig,
) -> tuple[tuple[tuple[Line, ...], tuple[Image, ...], float], ...]:
    """Return independently established text/image flows in reading order."""
    from dataclasses import replace

    split = _verified_list_column_split(
        lines,
        body_size=body_size,
        config=config,
    )

    if split is None:
        return (
            (
                tuple(lines),
                page.images,
                _page_margin(page, body_size, config),
            ),
        )

    # Do not isolate columns when opening reconstruction needs the
    # original full-page event inventory.
    if any(_drop_span(span, body_size, config) for line in lines for span in line.spans):
        raise ExtractionError("PDF list column geometry overlaps oversized text")

    left_lines = tuple(line for line in lines if line.bbox[2] <= split)
    right_lines = tuple(line for line in lines if line.bbox[0] >= split)

    if len(left_lines) + len(right_lines) != len(lines):
        raise ExtractionError("ambiguous PDF list column geometry")

    left_images: list[Image] = []
    right_images: list[Image] = []

    for image in page.images:
        if image.bbox[2] <= split:
            left_images.append(image)
        elif image.bbox[0] >= split:
            right_images.append(image)
        else:
            raise ExtractionError("image crosses PDF list column boundary")

    left_page = replace(
        page,
        lines=left_lines,
        images=tuple(left_images),
    )

    right_page = replace(
        page,
        lines=right_lines,
        images=tuple(right_images),
    )

    return (
        (
            left_lines,
            left_page.images,
            _page_margin(left_page, body_size, config),
        ),
        (
            right_lines,
            right_page.images,
            _page_margin(right_page, body_size, config),
        ),
    )


def _list_image_can_be_deferred(
    image: Image,
    previous: Line,
    following: Line,
    evidence: ListContinuationEvidence,
    *,
    list_bbox: BBox,
    margin: float,
    body_size: float,
    config: LayoutConfig,
) -> bool:
    """Preserve a proven list wrap across a horizontally disjoint image."""
    if image.page != previous.page or image.page != following.page:
        return False

    if _paragraph_break(
        previous,
        following,
        margin=margin,
        body_size=body_size,
        config=config,
        list_continuation=evidence,
    ):
        return False

    if evidence.item_x0 is None:
        raise ExtractionError("unproven PDF list continuation alignment")

    if _vertical_overlap(previous.bbox, following.bbox) > 0.35 * body_size:
        raise ExtractionError("ambiguous PDF paragraph reading order")

    text_right = max(
        list_bbox[2],
        following.bbox[2],
    )

    if image.bbox[0] < text_right:
        raise ExtractionError("ambiguous PDF list image reading order")

    return True


def _draft_chapter(
    pages: Sequence[Page],
    chapter: ChapterRange,
    *,
    body_size: float,
    config: LayoutConfig,
) -> list[_DraftBlock]:
    opening = chapter.opening

    drafts = [
        _DraftBlock(
            "h1",
            opening.number_line.text,
            opening.page,
            opening.page,
        ),
        _DraftBlock(
            "h1",
            opening.title_text,
            opening.page,
            opening.page,
        ),
    ]

    paragraph: _DraftBlock | None = None
    previous: Line | None = None
    list_continuation: ListContinuationEvidence | None = None
    list_bbox: BBox | None = None
    deferred_images: list[Image] = []
    first_paragraph_pending = True

    def append_image(image: Image) -> None:
        drafts.append(
            _DraftBlock(
                "image",
                "",
                image.page,
                image.page,
                image=image,
            )
        )

    def flush() -> None:
        nonlocal paragraph, previous, list_continuation, list_bbox

        if deferred_images:
            if paragraph is None or list_bbox is None:
                raise ExtractionError("invalid deferred PDF list image evidence")

            if any(image.bbox[0] < list_bbox[2] for image in deferred_images):
                raise ExtractionError("ambiguous PDF list image reading order")

        if paragraph is not None:
            drafts.append(paragraph)

        for image in deferred_images:
            append_image(image)

        deferred_images.clear()

        paragraph = None
        previous = None
        list_continuation = None
        list_bbox = None

    for page in pages[chapter.first_page - 1 : chapter.last_page]:
        original_lines = [
            line
            for line in page.lines
            if line != opening.number_line and line not in opening.title_lines
        ]

        flows = _list_page_flows(
            page,
            original_lines,
            body_size=body_size,
            config=config,
        )

        if not original_lines and not page.images:
            raise ExtractionError(f"empty physical page inside chapter: {page.number}")

        for flow_lines, flow_images, margin in flows:
            lines = _merge_list_markers(
                flow_lines,
                body_size=body_size,
                images=flow_images,
            )

            events: list[Line | Image] = [
                *lines,
                *flow_images,
            ]

            events.sort(
                key=lambda item: (
                    item.bbox[1],
                    item.bbox[0],
                    item.block_index,
                )
            )

            index = 0

            while index < len(events):
                event = events[index]

                if isinstance(event, Image):
                    if (
                        list_continuation is not None
                        and previous is not None
                        and paragraph is not None
                        and list_bbox is not None
                    ):
                        following = next(
                            (
                                candidate
                                for candidate in events[index + 1 :]
                                if isinstance(candidate, Line)
                            ),
                            None,
                        )

                        if following is not None:
                            following_kind = classify_line(
                                following,
                                page,
                                body_size,
                                config,
                            )

                            following_parts = following.text.split(maxsplit=1)

                            following_is_list = (
                                bool(following_parts)
                                and _LIST_MARKER.fullmatch(following_parts[0]) is not None
                            )

                            if (
                                following_kind == "p"
                                and not following_is_list
                                and _list_image_can_be_deferred(
                                    event,
                                    previous,
                                    following,
                                    list_continuation,
                                    list_bbox=list_bbox,
                                    margin=margin,
                                    body_size=body_size,
                                    config=config,
                                )
                            ):
                                deferred_images.append(event)
                                index += 1
                                continue

                    flush()
                    append_image(event)

                    index += 1
                    continue

                if _terminal_heading(
                    event,
                    page,
                    body_size,
                    config,
                ):
                    raise ExtractionError("back matter occurs inside selected chapter range")

                if first_paragraph_pending:
                    nearby: list[Line] = []

                    for candidate in events[index:]:
                        if not isinstance(candidate, Line):
                            break

                        nearby.append(candidate)

                    first_row = nearby[:_DROP_MAX_LINES]

                    has_drop_cap = any(
                        _drop_span(span, body_size, config)
                        and (
                            candidate is event
                            or _vertical_overlap(
                                span.bbox,
                                event.bbox,
                            )
                            > 0.0
                        )
                        for candidate in first_row
                        for span in candidate.spans
                    )

                    if has_drop_cap:
                        repaired, consumed, evidence = _repair_drop_cap(
                            nearby,
                            body_size=body_size,
                            config=config,
                        )

                        if evidence is None or not 1 <= consumed <= len(nearby):
                            raise ExtractionError("oversized opening lacks proven drop-cap repair")

                        initial = next(
                            span
                            for candidate in nearby[:consumed]
                            for span in candidate.spans
                            if _drop_span(span, body_size, config)
                        )

                        for remaining in events[index + consumed :]:
                            if isinstance(remaining, Image):
                                if (
                                    _vertical_overlap(
                                        remaining.bbox,
                                        initial.bbox,
                                    )
                                    > 0.0
                                ):
                                    raise ExtractionError("image interrupts drop-cap opening row")

                                continue

                            if any(_inside_drop_band(span, initial) for span in remaining.spans):
                                raise ExtractionError("drop-cap row has unconsumed spans")

                        consumed_lines = nearby[:consumed]

                        if any(candidate.list_item_x0 is not None for candidate in consumed_lines):
                            raise ExtractionError(
                                "drop-cap reconstruction overlaps a PDF list item"
                            )

                        flush()

                        paragraph = _DraftBlock(
                            "p",
                            repaired,
                            page.number,
                            page.number,
                            repairs=[evidence],
                        )

                        previous = Line(
                            page=event.page,
                            block_index=event.block_index,
                            line_index=event.line_index,
                            spans=tuple(
                                sorted(
                                    (
                                        span
                                        for candidate in consumed_lines
                                        for span in candidate.spans
                                    ),
                                    key=lambda span: (
                                        span.bbox[0],
                                        span.bbox[1],
                                    ),
                                )
                            ),
                            bbox=_union([candidate.bbox for candidate in consumed_lines]),
                        )

                        first_paragraph_pending = False
                        index += consumed
                        continue

                kind = classify_line(
                    event,
                    page,
                    body_size,
                    config,
                )

                _validate_horizontal_spans(
                    event.spans,
                    body_size,
                )

                is_list_item = (
                    kind == "p"
                    and bool(event.text.split())
                    and _LIST_MARKER.fullmatch(event.text.split(maxsplit=1)[0]) is not None
                )

                if event.list_item_x0 is not None and not is_list_item:
                    raise ExtractionError(
                        "merged PDF list item has invalid paragraph classification"
                    )

                if kind != "p":
                    flush()

                    drafts.append(
                        _DraftBlock(
                            kind,
                            event.text,
                            page.number,
                            page.number,
                        )
                    )

                    index += 1
                    continue

                if previous is not None and previous.page == event.page:
                    overlap = _vertical_overlap(
                        previous.bbox,
                        event.bbox,
                    )

                    if overlap > 0.35 * body_size:
                        raise ExtractionError("ambiguous PDF paragraph reading order")

                if (
                    is_list_item
                    or paragraph is None
                    or previous is None
                    or _paragraph_break(
                        previous,
                        event,
                        margin=margin,
                        body_size=body_size,
                        config=config,
                        list_continuation=list_continuation,
                    )
                ):
                    flush()

                    paragraph = _DraftBlock(
                        "p",
                        event.text,
                        page.number,
                        page.number,
                    )

                    if is_list_item:
                        list_continuation = _list_continuation_evidence(
                            event,
                            body_size=body_size,
                            images=flow_images,
                        )
                        list_bbox = event.bbox

                else:
                    if list_bbox is not None:
                        list_bbox = _union([list_bbox, event.bbox])

                        if any(image.bbox[0] < list_bbox[2] for image in deferred_images):
                            raise ExtractionError("ambiguous PDF list image reading order")

                    paragraph.text = _join_paragraph_line(
                        paragraph.text,
                        event,
                    )
                    paragraph.last_page = page.number

                first_paragraph_pending = False
                previous = event
                index += 1

            flush()

    if not any(draft.kind == "p" and WORD.search(draft.text) for draft in drafts):
        raise ExtractionError(f"chapter {opening.chapter.number} has zero body words")

    return drafts


@dataclass(frozen=True, slots=True)
class HyphenLexicon:
    words: frozenset[str]
    hyphenated: frozenset[str]


_TOKEN_HYPHENS = frozenset({"-", "\u2010", "\u2011"})


def _is_token_character(character: str) -> bool:
    """Recognize characters that can extend a complete Unicode token."""
    category = unicodedata.category(character)

    return category[0] in {"L", "M", "N"} or category == "Pc"


def _is_embedded_token_format(character: str) -> bool:
    """Recognize format controls without consuming genuine word separators."""
    if character == "\u200b":
        return False

    return unicodedata.category(character) == "Cf" or 0xE0001 <= ord(character) <= 0xE007F


def _iter_complete_tokens(text: str) -> Iterator[tuple[int, int]]:
    """Yield complete token ranges without exposing format-bearing fragments."""
    index = 0
    length = len(text)

    while index < length:
        character = text[index]

        if not (_is_token_character(character) or _is_embedded_token_format(character)):
            index += 1
            continue

        start = index
        index += 1

        while index < length:
            character = text[index]

            if _is_token_character(character) or _is_embedded_token_format(character):
                index += 1
                continue

            if character in _TOKEN_HYPHENS:
                following = index + 1

                # A format control cannot prove a legitimate compound,
                # but must not expose the fragment preceding the hyphen.
                while following < length and _is_embedded_token_format(text[following]):
                    following += 1

                if following < length and _is_token_character(text[following]):
                    # Consume the connector and intervening controls.
                    # The controls remain inside the original range.
                    index = following + 1
                    continue

                if following > index + 1:
                    # A trailing control sequence must also prevent the
                    # preceding fragment from becoming lexical evidence.
                    index = following

            break

        yield start, index


def _is_letter_token(token: str) -> bool:
    """Recognize a letter token with optional attached combining marks."""
    if not token:
        return False

    if unicodedata.category(token[0])[0] != "L":
        return False

    return all(unicodedata.category(character)[0] in {"L", "M"} for character in token)


def build_lexicon(pages: Sequence[Page]) -> HyphenLexicon:
    """Use complete observed book words only; no external dictionary."""
    words: set[str] = set()
    hyphenated: set[str] = set()

    for page in pages:
        for line in page.lines:
            text = line.text

            for start, end in _iter_complete_tokens(text):
                observed = text[start:end]

                token = observed.casefold().replace("\u2010", "-").replace("\u2011", "-")

                if "-" in token:
                    observed_parts = (
                        observed.replace("\u2010", "-").replace("\u2011", "-").split("-")
                    )

                    folded_parts = token.split("-")

                    if all(_is_letter_token(part) for part in observed_parts) and all(
                        _is_letter_token(part) for part in folded_parts
                    ):
                        hyphenated.add(token)

                elif _is_letter_token(observed) and _is_letter_token(token):
                    words.add(token)

    return HyphenLexicon(
        frozenset(words),
        frozenset(hyphenated),
    )


def hyphen_splits(
    token: str,
    *,
    prefixes: Sequence[str],
    lexicon: HyphenLexicon,
) -> tuple[str, ...]:
    """Return plausible complete-token splits supported by observed evidence."""
    if not _is_letter_token(token):
        return ()

    folded = token.casefold()

    if not _is_letter_token(folded):
        return ()

    splits: set[str] = set()

    for prefix in prefixes:
        if not folded.startswith(prefix):
            continue

        remainder = folded[len(prefix) :]

        if len(remainder) < 2:
            continue

        # A remainder beginning with a combining mark would separate
        # that mark from its preceding letter.
        if not _is_letter_token(remainder):
            continue

        hyphenated = f"{prefix}-{remainder}"

        if remainder in lexicon.words or hyphenated in lexicon.hyphenated:
            splits.add(hyphenated)

    return tuple(sorted(splits))


def _verified_hyphen_offset(
    original: str,
    folded_prefix: str,
) -> int:
    """Map a reviewed folded prefix to a proven original token boundary."""
    if not folded_prefix or not _is_letter_token(original):
        raise ExtractionError("private hyphen insertion offset is invalid")

    folded_parts = [character.casefold() for character in original]

    if any(len(part) != 1 for part in folded_parts):
        raise ExtractionError("private hyphen token has ambiguous casefold mapping")

    folded = "".join(folded_parts)

    if folded != original.casefold():
        raise ExtractionError("private hyphen token has inconsistent casefold mapping")

    offset = len(folded_prefix)

    if (
        not 0 < offset < len(original)
        or folded[:offset] != folded_prefix
        or original[:offset].casefold() != folded_prefix
    ):
        raise ExtractionError("private hyphen insertion offset is invalid")

    if unicodedata.category(original[offset])[0] == "M":
        raise ExtractionError("private hyphen insertion would split a combining sequence")

    return offset


def _insert_verified_hyphen(
    original: str,
    folded_prefix: str,
) -> str:
    """Insert exactly one authorized hyphen into the original code points."""
    offset = _verified_hyphen_offset(
        original,
        folded_prefix,
    )

    replacement = original[:offset] + "-" + original[offset:]

    if (
        len(replacement) != len(original) + 1
        or replacement[offset] != "-"
        or replacement[:offset] + replacement[offset + 1 :] != original
    ):
        raise ExtractionError("hyphen restoration changed observed glyphs")

    return replacement


def _normalize_hyphens(
    text: str,
    *,
    page: int,
    anchor: str,
    lexicon: HyphenLexicon,
    resolutions: HyphenResolutions,
    unresolved: set[str],
) -> tuple[str, tuple[HyphenEvidence, ...]]:
    """Apply reviewed decisions only to complete observed Unicode tokens."""
    decisions = dict(resolutions.resolutions)
    evidence: list[HyphenEvidence] = []
    output: list[str] = []
    cursor = 0

    for start, end in _iter_complete_tokens(text):
        # Preserve every character outside the complete token.
        output.append(text[cursor:start])

        observed = text[start:end]
        folded = observed.casefold()
        replacement = observed

        splits = hyphen_splits(
            observed,
            prefixes=resolutions.prefixes,
            lexicon=lexicon,
        )

        if len(splits) > 1:
            raise ExtractionError(
                f"multiple plausible hyphen splits: token_sha256={_text_sha(folded)}"
            )

        if splits:
            decision = decisions.get(folded)

            if decision is None:
                unresolved.add(folded)

            else:
                if decision == "restore_hyphen":
                    prefix, remainder = splits[0].split(
                        "-",
                        maxsplit=1,
                    )

                    if prefix + remainder != folded:
                        raise ExtractionError(
                            "hyphen restoration split does not match complete token"
                        )

                    # Retain the existing public validation message for
                    # ordinary length-changing casefold expansions.
                    if len(folded) != len(observed):
                        raise ExtractionError("hyphen restoration has ambiguous character mapping")

                    replacement = _insert_verified_hyphen(
                        observed,
                        prefix,
                    )

                elif decision != "keep_joined":
                    # The parser normally rejects this; also fail closed
                    # if a malformed resolution object reaches this helper.
                    raise ExtractionError("invalid reviewed hyphen decision")

                evidence.append(
                    HyphenEvidence(
                        page=page,
                        anchor=anchor,
                        token_sha256=_text_sha(observed),
                        replacement_sha256=_text_sha(replacement),
                        decision=decision,
                    )
                )

        output.append(replacement)
        cursor = end

    output.append(text[cursor:])

    return "".join(output), tuple(evidence)


def chapter_content_sha256(
    blocks: Sequence[ExtractedBlock],
) -> str:
    """Fingerprint ordered source blocks and their media identities.

    Image extension participates because it determines the downstream
    media type. Case differences do not change media interpretation.

    No source text or image bytes appear in the canonical identity record.
    """
    return _sha(
        _canonical(
            [
                {
                    "anchor": block.anchor,
                    "kind": block.kind,
                    "first_page": block.first_page,
                    "last_page": block.last_page,
                    "text_sha256": _text_sha(block.text),
                    "image_sha256": block.image_sha256,
                    "image_extension": (
                        block.image_extension.casefold()
                        if block.image_extension is not None
                        else None
                    ),
                }
                for block in blocks
            ]
        )
    )


def _finish_chapter(
    drafts: Sequence[_DraftBlock],
    chapter: ChapterRange,
    *,
    source_sha256: str,
    lexicon: HyphenLexicon,
    resolutions: HyphenResolutions,
    unresolved: set[str],
) -> ExtractedChapter:
    blocks: list[ExtractedBlock] = []
    repairs: list[RepairEvidence] = []
    hyphen_evidence: list[HyphenEvidence] = []

    section_id = chapter.section_id

    for index, draft in enumerate(drafts, start=1):
        anchor = f"{section_id}:b{index:04d}"
        text = draft.text

        if draft.kind != "image":
            text, normalized = _normalize_hyphens(
                text,
                page=draft.first_page,
                anchor=anchor,
                lexicon=lexicon,
                resolutions=resolutions,
                unresolved=unresolved,
            )
            hyphen_evidence.extend(normalized)

        repairs.extend(_replace_anchor(repair, anchor) for repair in draft.repairs)

        image = draft.image

        blocks.append(
            ExtractedBlock(
                anchor=anchor,
                section_id=section_id,
                kind=draft.kind,
                text=text,
                first_page=draft.first_page,
                last_page=draft.last_page,
                image_sha256=(image.sha256 if image is not None else None),
                image_data=(image.data if image is not None else None),
                image_extension=(image.extension if image is not None else None),
            )
        )

    block_counts = Counter(block.kind for block in blocks)

    word_count = sum(len(TOKEN.findall(block.text)) for block in blocks if block.kind != "image")

    content_sha256 = chapter_content_sha256(blocks)

    warnings = ("IMAGE_TEXT_REVIEW_REQUIRED",) if block_counts["image"] else ()

    diagnostics = ChapterDiagnostics(
        section_id=section_id,
        chapter_number=chapter.opening.chapter.number,
        first_page=chapter.first_page,
        last_page=chapter.last_page,
        block_counts=tuple(sorted(block_counts.items())),
        word_count=word_count,
        source_sha256=source_sha256,
        title_sha256=_text_sha(chapter.opening.title_text),
        content_sha256=content_sha256,
        repairs=tuple(repairs),
        hyphen_resolutions=tuple(hyphen_evidence),
        warnings=warnings,
        excluded_pages=chapter.excluded_pages,
    )

    return ExtractedChapter(
        number=chapter.opening.chapter.number,
        section_id=section_id,
        title=chapter.opening.title_text,
        first_page=chapter.first_page,
        last_page=chapter.last_page,
        blocks=tuple(blocks),
        diagnostics=diagnostics,
    )


def _terminal_boundary_evidence(
    pages: Sequence[Page],
    ranges: Sequence[ChapterRange],
    *,
    body_size: float,
    config: LayoutConfig,
) -> int | None:
    """Retain the actual terminal-heading page used by chapter mapping."""
    if config.body_end_page_exclusive is not None:
        return None

    if not ranges:
        raise ExtractionError("PDF terminal boundary lacks chapter map evidence")

    boundary = _body_end(pages, config, body_size)

    if not 1 <= boundary <= len(pages):
        raise ExtractionError("PDF inferred terminal boundary is outside physical pages")

    final = ranges[-1]
    final_physical_page = (
        max(
            final.last_page,
            *final.excluded_pages,
        )
        if final.excluded_pages
        else final.last_page
    )

    if boundary != final_physical_page + 1:
        raise ExtractionError("PDF inferred terminal boundary disagrees with chapter map")

    return boundary


def normalize_scoped_pages(
    page_dicts: Sequence[PageDict],
    *,
    config: LayoutConfig,
    warned_pages: tuple[int, ...],
) -> tuple[Page, ...]:
    """Normalize physical pages without inspecting irrelevant warned content.

    Only warned pages beyond an explicitly configured exclusive body
    boundary may be replaced with empty geometry placeholders.

    Physical page numbering and dimensions are preserved.

    No page is skipped when the terminal boundary must be inferred.
    """
    config.validate(len(page_dicts))

    warned = validate_warning_pages(
        warned_pages,
        page_count=len(page_dicts),
    )

    boundary = config.body_end_page_exclusive

    if boundary is None or not warned:
        return normalize_pages(page_dicts)

    prepared: list[PageDict] = []

    for number, raw_page in enumerate(page_dicts, start=1):
        if number >= boundary and number in warned:
            prepared.append(
                {
                    "width": raw_page.get("width"),
                    "height": raw_page.get("height"),
                    "blocks": [],
                }
            )
        else:
            prepared.append(raw_page)

    return normalize_pages(prepared)


_MAX_GLYPH_PREFLIGHT_CHARS = MAX_TEXT_CHARS


# FINAL — supersedes the helper in G24.


def _has_scoped_undecodable_glyphs(
    page_dicts: Sequence[PageDict],
    *,
    config: LayoutConfig,
    warned_pages: tuple[int, ...],
) -> bool:
    """Scan every applicable span using native normalizer container rules."""
    warned = frozenset(warned_pages)
    boundary = config.body_end_page_exclusive

    failed = False
    characters = 0
    counts = {"pages": 0, "lines": 0, "spans": 0}
    limits = {
        "pages": MAX_PAGES,
        "lines": MAX_LINES,
        "spans": MAX_SPANS,
    }

    def charge_record(kind: str) -> None:
        counts[kind] += 1

        # Same limits as normalize_pages (it has no block ceiling), so inputs the normalizer
        # supports are never rejected by the preflight.
        if counts[kind] > limits[kind]:
            raise WarnedStructuralPageError(verification.ERROR)

    for number, page in enumerate(page_dicts, start=1):
        charge_record("pages")

        if boundary is not None and number >= boundary and number in warned:
            continue

        blocks: object = page.get("blocks")

        if type(blocks) not in (list, tuple):
            continue

        for block in cast("tuple[object, ...]", blocks):
            if type(block) is not dict or block.get("type") != 0:
                continue

            lines: object = block.get("lines")

            if type(lines) not in (list, tuple):
                continue

            for line in cast("tuple[object, ...]", lines):
                charge_record("lines")

                if type(line) is not dict:
                    continue

                spans: object = line.get("spans")

                if type(spans) not in (list, tuple):
                    continue

                for span in cast("tuple[object, ...]", spans):
                    charge_record("spans")

                    if type(span) is not dict:
                        continue

                    text: object = span.get("text")

                    if type(text) is not str:
                        continue

                    characters += len(text)

                    if characters > _MAX_GLYPH_PREFLIGHT_CHARS:
                        raise WarnedStructuralPageError(verification.ERROR)

                    for character in text:
                        codepoint = ord(character)

                        if character == "\ufffd" or 0xD800 <= codepoint <= 0xDFFF:
                            failed = True

    return failed


# FINAL — supersedes G18.


def _normalize_for_warning_verification(
    page_dicts: Sequence[PageDict],
    *,
    config: LayoutConfig,
    warned_pages: tuple[int, ...],
) -> tuple[Page, ...]:
    """Apply a uniform glyph gate before existing geometric normalization."""
    if _has_scoped_undecodable_glyphs(
        page_dicts,
        config=config,
        warned_pages=warned_pages,
    ):
        raise WarnedStructuralPageError(verification.ERROR)

    result: tuple[Page, ...] | None = None
    glyph_failure = False

    try:
        result = normalize_scoped_pages(
            page_dicts,
            config=config,
            warned_pages=warned_pages,
        )

    except ExtractionError as exc:
        if str(exc) != "PDF contains undecodable source glyphs":
            raise

        glyph_failure = True

    if glyph_failure or result is None:
        raise WarnedStructuralPageError(verification.ERROR)

    return result


def _execute_owned_page_verifications(
    provider: PageVerificationProvider,
    *,
    required: tuple[int, ...],
    page_dicts: Sequence[PageDict],
    pages: Sequence[Page],
    source_sha256: str,
    warned_pages: tuple[int, ...],
) -> tuple[verification.PageVerification, ...]:
    """Execute isolated primary and secondary verification under one budget."""
    if (
        type(provider) is not PageVerificationProvider
        or type(provider.raw) is not bytes
        or not 0 < len(provider.raw) <= verification.MAX_RAW_BYTES
        or type(provider.expected_pages) is not int
        or provider.expected_pages != len(page_dicts)
        or provider.expected_pages != len(pages)
        or type(provider.source_sha256) is not str
        or provider.source_sha256 != source_sha256
        or type(provider.initial_warnings) is not tuple
        or any(type(number) is not int for number in provider.initial_warnings)
        or provider.initial_warnings != warned_pages
        or hashlib.sha256(provider.raw).hexdigest() != source_sha256
    ):
        raise verification.VerificationFailure(verification.ERROR)

    if (
        not required
        or len(required) > verification.MAX_VERIFICATION_PAGES
        or any(
            type(number) is not int or not 1 <= number <= provider.expected_pages
            for number in required
        )
        or required != tuple(sorted(set(required)))
    ):
        raise verification.VerificationFailure(verification.ERROR)

    with verification.verification_transaction():
        failed = False

        launch_deadline = verification.launch_cutoff()

        if launch_deadline is None:
            raise verification.VerificationFailure(verification.ERROR)

        observations: list[verification.PrimaryInventoryObservation | None] = []

        for _ in range(2):
            verification._remaining_worker_time(launch_deadline)

            observation: verification.PrimaryInventoryObservation | None = None

            try:
                observation = verification.read_primary_inventory(
                    provider.raw,
                    expected_pages=provider.expected_pages,
                    required=required,
                )

            except Exception:
                failed = True

            observations.append(observation)

        verification._remaining_worker_time(launch_deadline)

        first, second = observations

        version = first.version if first is not None else ""

        # Always observe the complete parent-owned inventory, including
        # when either independent primary process failed.
        consumed: verification.PrimaryInventoryObservation | None = None

        try:
            consumed = verification.primary_inventory_observation(
                page_dicts,
                required=required,
                warned_pages=warned_pages,
                source_sha256=source_sha256,
                version=version,
            )

        except Exception:
            failed = True

        invalid = verification.PrimaryInventoryObservation(
            source_sha256="0" * 64,
            version="",
            page_count=0,
            inventory_sha256="0" * 64,
            warnings_sha256="0" * 64,
            required_sha256="0" * 64,
            valid=False,
        )

        consumed_observation = consumed if consumed is not None else invalid
        first_observation = first if first is not None else invalid
        second_observation = second if second is not None else invalid

        # Compare both independent observations unconditionally.
        first_matches = verification.primary_observations_match(
            consumed_observation,
            first_observation,
        )

        second_matches = verification.primary_observations_match(
            consumed_observation,
            second_observation,
        )

        if not (
            consumed_observation.valid
            and first_observation.valid
            and second_observation.valid
            and first_matches
            and second_matches
        ):
            failed = True

        records: list[verification.PageVerification] = []

        for number in required:
            verification._remaining_worker_time(launch_deadline)

            native_page = page_dicts[number - 1]

            normalized_text = "\n".join(line.text for line in pages[number - 1].lines)

            receipt: verification.PageVerification | None = None

            try:
                # The independent native observations above establish
                # actual source-backed snapshot agreement. Reusing the
                # owned page here is safe only because aggregate success
                # also requires those independent observations to pass.
                receipt = verification.verify_page(
                    page=number,
                    source_sha256=source_sha256,
                    primary=native_page,
                    repeated=native_page,
                    consumed=native_page,
                    normalized_text=normalized_text,
                    primary_version=version,
                    secondary=partial(
                        verification.read_secondary_words,
                        provider.raw,
                        page=number,
                        expected_pages=provider.expected_pages,
                    ),
                )

            except Exception:
                failed = True

            verification._remaining_worker_time(launch_deadline)

            if receipt is None:
                failed = True

            else:
                records.append(receipt)

        verification._remaining_worker_time(launch_deadline)

        if failed or tuple(record.page for record in records) != required:
            raise verification.VerificationFailure(verification.ERROR)

        return tuple(records)


def _verify_structural_pages(
    evidence: ExtractionEvidence,
    *,
    page_dicts: Sequence[PageDict],
    pages: Sequence[Page],
    source_sha256: str,
    warned_pages: tuple[int, ...],
    provider: PageVerificationProvider | None,
) -> ExtractionEvidence:
    """Accept only internally executed, source-bound page verification."""
    required = _required_warning_verifications(
        evidence,
        warned_pages=warned_pages,
        page_count=len(pages),
    )

    if evidence.warned_page_verifications:
        raise WarnedStructuralPageError(verification.ERROR)

    if not required:
        return evidence

    # Reject arbitrary callbacks, subclasses and duck-typed receipt
    # issuers. A successful-looking result is not verification evidence.
    if type(provider) is not PageVerificationProvider:
        raise WarnedStructuralPageError(verification.ERROR)

    records: tuple[verification.PageVerification, ...] | None = None

    try:
        records = _execute_owned_page_verifications(
            provider,
            required=required,
            page_dicts=page_dicts,
            pages=pages,
            source_sha256=source_sha256,
            warned_pages=warned_pages,
        )

    except Exception:
        records = None

    if records is None:
        raise WarnedStructuralPageError(verification.ERROR)

    if tuple(record.page for record in records) != required:
        raise WarnedStructuralPageError(verification.ERROR)

    verified = replace(
        evidence,
        warned_page_verifications=records,
    )

    validate_structural_warnings(
        verified,
        warned_pages=warned_pages,
        page_count=len(pages),
        source_sha256=source_sha256,
    )

    return verified


def _own_extraction_pages(
    page_dicts: Sequence[PageDict],
) -> tuple[PageDict, ...]:
    """Take ownership of one concrete page inventory before interpretation."""
    result: tuple[PageDict, ...] | None = None

    try:
        # Accept the existing concrete tuple/list input forms only.
        # A custom Sequence could otherwise expose inconsistent views.
        if type(page_dicts) not in (tuple, list):
            raise verification.VerificationFailure(verification.ERROR)

        owned = verification.own_native_snapshot(tuple(page_dicts))

        if type(owned) is not tuple:
            raise verification.VerificationFailure(verification.ERROR)

        if any(type(page) is not dict for page in owned):
            raise verification.VerificationFailure(verification.ERROR)

        result = cast(tuple[PageDict, ...], owned)

    except Exception:
        result = None

    if result is None:
        raise WarnedStructuralPageError(verification.ERROR)

    return result


def extract_chapters(
    page_dicts: Sequence[PageDict],
    *,
    source_sha256: str,
    config: LayoutConfig,
    resolutions: HyphenResolutions | None = None,
    chapter_numbers: Sequence[int] | None = None,
    warned_pages: tuple[int, ...] = (),
    verification_provider: PageVerificationProvider | None = None,
) -> ExtractionResult:
    """Extract chapters from one owned, consistently interpreted page snapshot."""
    _digest(source_sha256)

    owned_page_dicts = _own_extraction_pages(page_dicts)

    config.validate(len(owned_page_dicts))

    warned = validate_warning_pages(
        warned_pages,
        page_count=len(owned_page_dicts),
    )

    contents_range = tuple(
        range(
            config.contents_start_page,
            config.contents_end_page + 1,
        )
    )

    if config.expected_chapter_count is None and warned.intersection(contents_range):
        raise WarnedStructuralPageError(verification.ERROR)

    reviewed = resolutions if resolutions is not None else empty_hyphen_resolutions(source_sha256)

    if reviewed.source_sha256 != source_sha256:
        raise ExtractionError("hyphen resolutions belong to another source")

    reviewed = parse_hyphen_resolutions(
        _canonical(
            {
                "schema": RESOLUTION_SCHEMA,
                "source_sha256": reviewed.source_sha256,
                "prefixes": reviewed.prefixes,
                "resolutions": dict(reviewed.resolutions),
            }
        ),
        source_sha256=source_sha256,
    )

    pages = _normalize_for_warning_verification(
        owned_page_dicts,
        config=config,
        warned_pages=warned_pages,
    )

    typography_pages = tuple(
        page for page in pages[config.contents_end_page :] if page.number not in warned
    )

    body_size = estimate_body_size(typography_pages)

    titles, contributing_pages = _parse_contents_with_evidence(
        pages,
        config,
    )

    ranges = locate_chapters(
        pages,
        titles,
        body_size,
        config,
    )

    evidence = ExtractionEvidence(
        contents_entry_pages=contributing_pages,
        contents_range_pages=contents_range,
        chapter_ranges=tuple(
            ChapterMapEvidence(
                chapter_number=chapter.opening.chapter.number,
                first_page=chapter.first_page,
                last_page=chapter.last_page,
                excluded_pages=chapter.excluded_pages,
            )
            for chapter in ranges
        ),
        terminal_boundary_page=_terminal_boundary_evidence(
            pages,
            ranges,
            body_size=body_size,
            config=config,
        ),
        expected_chapter_count=config.expected_chapter_count,
    )

    evidence = _verify_structural_pages(
        evidence,
        page_dicts=owned_page_dicts,
        pages=pages,
        source_sha256=source_sha256,
        warned_pages=warned_pages,
        provider=verification_provider,
    )

    validate_structural_warnings(
        evidence,
        warned_pages=warned_pages,
        page_count=len(pages),
        source_sha256=source_sha256,
    )

    available = {chapter.opening.chapter.number for chapter in ranges}

    if chapter_numbers is None:
        selected = available

    else:
        numbers = tuple(chapter_numbers)

        if (
            not numbers
            or any(type(number) is not int or number < 1 for number in numbers)
            or len(numbers) != len(set(numbers))
            or not set(numbers).issubset(available)
        ):
            raise ExtractionError("invalid PDF chapter selection")

        selected = set(numbers)

    lexicon = build_lexicon(tuple(page for page in pages if page.number not in warned))

    unresolved: set[str] = set()
    chapters: list[ExtractedChapter] = []

    for chapter in ranges:
        drafts = _draft_chapter(
            pages,
            chapter,
            body_size=body_size,
            config=config,
        )

        if chapter.opening.chapter.number not in selected:
            continue

        chapters.append(
            _finish_chapter(
                drafts,
                chapter,
                source_sha256=source_sha256,
                lexicon=lexicon,
                resolutions=reviewed,
                unresolved=unresolved,
            )
        )

    if unresolved:
        raise UnresolvedHyphenError(tuple(sorted(unresolved)))

    result = ExtractionResult(
        source_sha256=source_sha256,
        config_sha256=layout_config_sha256(config),
        resolution_sha256=reviewed.fingerprint,
        body_size=body_size,
        chapters=tuple(chapters),
        evidence=evidence,
    )

    validate_extraction_evidence(
        result,
        page_count=len(pages),
    )

    return result


def _has_body_size_text(
    page: Page,
    body_size: float,
    config: LayoutConfig,
) -> bool:
    """Require an actual alphabetic body-size run on the preceding page."""
    return any(
        config.section_min_ratio <= span.size / body_size <= config.section_max_ratio
        and WORD.search(span.text) is not None
        for line in page.lines
        for span in line.spans
    )


_DROP_BASELINE_TOLERANCE_EM = 0.25


def _validate_drop_baseline(
    cluster: Sequence[Span],
    initial: Span,
    body_size: float,
) -> None:
    """Reject opening clusters containing multiple continuation baselines."""
    bottoms = [span.bbox[3] for span in cluster if span is not initial and span.characters > 0]

    if not bottoms:
        raise ExtractionError("drop-cap continuation has no visible glyphs")

    if max(bottoms) - min(bottoms) > _DROP_BASELINE_TOLERANCE_EM * body_size:
        raise ExtractionError("drop-cap cluster contains multiple continuation baselines")
