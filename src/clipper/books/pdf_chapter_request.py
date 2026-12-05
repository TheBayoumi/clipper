"""Explicit owner request for chapter-level segmentation of one pinned private PDF.

The request names the pinned artifact, the contents/body layout, the chapter
selection and any reviewed hyphen resolutions. It carries no fetch, no model and
no credit: the ingest stage adopts the named bytes and segments them with the
book's own chapter structure instead of one section per physical page.

Private PDF segmentation does not establish publisher authenticity, source
authorization, edition completeness or editorial approval.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from . import acquisition, pdf_acquisition, pdf_chapter_text, pdf_chapters

SCHEMA = "clipper-pdf-chapter-extraction-v1"
MAX_REQUEST_BYTES = 65_536
_REQUIRED = {"schema", "artifact_path", "layout"}
_OPTIONAL = {"resolutions_path", "chapter_numbers"}
_LAYOUT_FIELDS = {item.name: item for item in fields(pdf_chapters.LayoutConfig)}


class PDFChapterRequestError(ValueError):
    """A chapter-level extraction request is malformed or names missing evidence."""


@dataclass(frozen=True, slots=True)
class PDFChapterRequest:
    """The owner's explicit chapter-level request, before edition resolution."""

    artifact_path: Path
    layout: pdf_chapters.LayoutConfig
    resolutions_path: Path | None = None
    chapter_numbers: tuple[int, ...] | None = None

    def validate_candidate(
        self, candidate: acquisition.ReviewedCandidate, *, observed_pages: int | None = None
    ) -> int:
        """Reject a request that cannot apply to the resolved edition.

        Runs before any adopted artifact or manifest is committed for the candidate,
        so a rejected request never leaves immutable state behind. Returns the pinned
        page count it verified.
        """
        if candidate.format != "pdf":
            raise PDFChapterRequestError("chapter-level extraction requires a pinned PDF candidate")
        pages = candidate.expected_pages
        if not isinstance(pages, int) or isinstance(pages, bool) or pages < 1:
            raise PDFChapterRequestError("chapter-level extraction requires a pinned page count")
        if pages > pdf_chapters.MAX_PAGES:
            raise PDFChapterRequestError("chapter-level extraction exceeds the PDF page budget")
        if observed_pages is not None:
            if not 1 <= observed_pages <= pdf_chapters.MAX_PAGES:
                raise PDFChapterRequestError("chapter-level extraction exceeds the PDF page budget")
            if observed_pages != pages:
                raise PDFChapterRequestError(
                    "chapter-level extraction physical page count disagrees with the pin"
                )
        # A layout that declares no chapter count cannot settle this; extraction decides.
        declared = self.layout.expected_chapter_count
        if (
            declared is not None
            and declared > 0
            and self.chapter_numbers is not None
            and any(number < 1 or number > declared for number in self.chapter_numbers)
        ):
            raise PDFChapterRequestError(
                "requested chapter is outside the edition's declared chapter count"
            )
        try:
            self.layout.validate(pages)
        except pdf_chapters.ExtractionError as exc:
            raise PDFChapterRequestError(
                f"chapter extraction layout does not fit the pinned edition: {exc}"
            ) from exc
        return pages

    def extraction(
        self,
        *,
        artifact_path: Path,
        candidate: acquisition.ReviewedCandidate,
    ) -> PDFChapterExtraction:
        """Bind the request to the resolved edition and its adopted raw artifact."""
        expected_pages = self.validate_candidate(candidate)
        private = pdf_acquisition.PrivatePDFCandidate(
            book_id=candidate.book_id,
            title=candidate.title,
            author=candidate.author,
            edition_identity=candidate.edition_identity,
            expected_sha256=candidate.expected_sha256,
            expected_bytes=candidate.expected_bytes,
            expected_pages=expected_pages,
        )
        private.validate()
        return PDFChapterExtraction(
            artifact_path=artifact_path,
            private_candidate=private,
            layout=self.layout,
            resolutions_path=self.resolutions_path,
            chapter_numbers=self.chapter_numbers,
        )


@dataclass(frozen=True, slots=True)
class PDFChapterExtraction:
    """The chapter-level extraction configuration an ingest stage runs under."""

    artifact_path: Path
    private_candidate: pdf_acquisition.PrivatePDFCandidate
    layout: pdf_chapters.LayoutConfig
    resolutions_path: Path | None = None
    chapter_numbers: tuple[int, ...] | None = None

    @property
    def parser_version(self) -> str:
        return pdf_chapter_text.PARSER_VERSION

    def load_resolutions(self) -> pdf_chapters.HyphenResolutions:
        """The reviewed resolutions, read once for both identity and extraction."""
        if self.resolutions_path is None:
            return pdf_chapters.empty_hyphen_resolutions(self.private_candidate.expected_sha256)
        if self.resolutions_path.is_symlink() or not self.resolutions_path.is_file():
            raise PDFChapterRequestError("reviewed hyphen resolution evidence is missing")
        return pdf_chapters.load_hyphen_resolutions(
            self.resolutions_path,
            source_sha256=self.private_candidate.expected_sha256,
        )

    @property
    def resolution_fingerprint(self) -> str:
        """The resolutions fingerprint this extraction must record, read now."""
        return self.load_resolutions().fingerprint

    @property
    def configuration(self) -> dict[str, object]:
        """Stage identity inputs; local paths and hostnames are never identity."""
        return self.configuration_for(self.resolution_fingerprint)

    def configuration_for(self, resolution_fingerprint: str) -> dict[str, object]:
        """Identity inputs bound to a fingerprint that was read exactly once."""
        return {
            "schema": SCHEMA,
            "private_candidate_fingerprint": self.private_candidate.fingerprint,
            "layout_config_sha256": pdf_chapters.layout_config_sha256(self.layout),
            "resolution_sha256": resolution_fingerprint,
            "chapter_numbers": (
                list(self.chapter_numbers) if self.chapter_numbers is not None else None
            ),
        }


def _path(value: object, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise PDFChapterRequestError(f"chapter extraction {label} path is missing")
    path = Path(value)
    if not path.is_absolute():
        raise PDFChapterRequestError(f"chapter extraction {label} path must be absolute")
    if path.is_symlink() or not path.is_file():
        raise PDFChapterRequestError(f"chapter extraction {label} path is not a regular file")
    return path


def _layout(value: object) -> pdf_chapters.LayoutConfig:
    if not isinstance(value, dict) or not value:
        raise PDFChapterRequestError("chapter extraction layout is missing")
    if not {"contents_start_page", "contents_end_page"}.issubset(value):
        raise PDFChapterRequestError("chapter extraction layout requires contents page bounds")
    unknown = set(value) - set(_LAYOUT_FIELDS)
    if unknown:
        raise PDFChapterRequestError("chapter extraction layout has unknown fields")
    for name, item in value.items():
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise PDFChapterRequestError(f"chapter extraction layout {name} is not numeric")
        if _LAYOUT_FIELDS[name].type in {"int", "int | None"} and not isinstance(item, int):
            raise PDFChapterRequestError(f"chapter extraction layout {name} must be an integer")
    try:
        return pdf_chapters.LayoutConfig(**value)
    except TypeError as exc:
        raise PDFChapterRequestError("chapter extraction layout is malformed") from exc


def _chapter_numbers(value: object) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise PDFChapterRequestError("chapter selection must be a non-empty array or null")
    numbers: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise PDFChapterRequestError("chapter selection must contain positive integers")
        numbers.append(item)
    if len(set(numbers)) != len(numbers) or numbers != sorted(numbers):
        raise PDFChapterRequestError("chapter selection must be unique and ascending")
    return tuple(numbers)


def load_request(path: Path) -> PDFChapterRequest:
    """Read one bounded, strictly-shaped chapter extraction request."""
    if path.is_symlink() or not path.is_file():
        raise PDFChapterRequestError("chapter extraction request path is not a regular file")
    payload = acquisition._read_bounded_file(path, MAX_REQUEST_BYTES + 1)
    if not payload or len(payload) > MAX_REQUEST_BYTES:
        raise PDFChapterRequestError("chapter extraction request is empty or oversized")
    try:
        document: Any = json.loads(payload)
    except ValueError as exc:
        raise PDFChapterRequestError("chapter extraction request is not valid JSON") from exc
    if not isinstance(document, dict):
        raise PDFChapterRequestError("chapter extraction request is not an object")
    if not _REQUIRED.issubset(document) or set(document) - _REQUIRED - _OPTIONAL:
        raise PDFChapterRequestError("chapter extraction request schema mismatch")
    if document["schema"] != SCHEMA:
        raise PDFChapterRequestError("chapter extraction request schema version mismatch")
    resolutions = document.get("resolutions_path")
    return PDFChapterRequest(
        artifact_path=_path(document["artifact_path"], "artifact"),
        layout=_layout(document["layout"]),
        resolutions_path=_path(resolutions, "resolution") if resolutions is not None else None,
        chapter_numbers=_chapter_numbers(document.get("chapter_numbers")),
    )
