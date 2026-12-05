"""Offline acquisition of explicitly pinned, user-supplied chapter PDFs.

This adapter does not establish publisher authenticity, copyright permission,
or publication eligibility. Private acquisition is not Archive acquisition.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Literal

from . import pdf_chapters
from .acquisition import MAX_ASSET_BYTES, AcquisitionError

SCHEMA = "clipper-private-pdf-acquisition-v1"
_HEX = re.compile(r"[0-9a-f]{64}")


class PrivatePDFAcquisitionError(AcquisitionError):
    """Private PDF acquisition or provenance validation failed."""


@dataclass(frozen=True, slots=True)
class PrivatePDFCandidate:
    """Explicit local-source identity, independent of ReviewedCandidate."""

    book_id: str
    title: str
    author: str
    edition_identity: str
    expected_sha256: str
    expected_bytes: int
    expected_pages: int

    def validate(self) -> None:
        if not re.fullmatch(
            r"[a-z0-9]+(?:-[a-z0-9]+)*",
            self.book_id,
        ):
            raise PrivatePDFAcquisitionError("invalid private PDF book id")

        if not all(
            isinstance(value, str) and value.strip()
            for value in (
                self.title,
                self.author,
                self.edition_identity,
            )
        ):
            raise PrivatePDFAcquisitionError("private PDF edition identity is incomplete")

        if _HEX.fullmatch(self.expected_sha256) is None:
            raise PrivatePDFAcquisitionError("invalid expected private PDF SHA-256")

        if type(self.expected_bytes) is not int or not 0 < self.expected_bytes <= MAX_ASSET_BYTES:
            raise PrivatePDFAcquisitionError(
                "private PDF expected byte count exceeds supported bounds"
            )

        if (
            type(self.expected_pages) is not int
            or not 1 <= self.expected_pages <= pdf_chapters.MAX_PAGES
        ):
            raise PrivatePDFAcquisitionError(
                "private PDF expected page count exceeds supported bounds"
            )

    @property
    def fingerprint(self) -> str:
        self.validate()
        return _fingerprint(asdict(self))


@dataclass(frozen=True, slots=True)
class PrivatePDFProvenance:
    """Hash-only provenance suitable for structural diagnostics."""

    candidate_fingerprint: str
    source_sha256: str
    observed_bytes: int
    observed_pages: int
    config_sha256: str
    resolution_sha256: str
    extraction_sha256: str

    source_kind: Literal["private_user_supplied"] = "private_user_supplied"
    authorization_status: Literal["unverified"] = "unverified"

    # Preserve construction compatibility for an acquisition that has
    # genuinely empty exclusion and warning inventories.
    page_inventory_sha256: str = field(default_factory=lambda: inventory_fingerprint((), ()))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": SCHEMA,
            **asdict(self),
        }

    @property
    def fingerprint(self) -> str:
        return _fingerprint(self.to_dict())


@dataclass(frozen=True, slots=True)
class AcquiredPrivatePDF:
    candidate: PrivatePDFCandidate
    provenance: PrivatePDFProvenance
    extraction: pdf_chapters.ExtractionResult
    excluded_text_digests: tuple[tuple[int, str], ...] = ()
    native_warning_pages: tuple[int, ...] = ()

    @property
    def fingerprint(self) -> str:
        """Reject inconsistent page evidence before exposing identity."""
        observed = inventory_fingerprint(
            self.excluded_text_digests,
            self.native_warning_pages,
        )

        if observed != self.provenance.page_inventory_sha256:
            raise PrivatePDFAcquisitionError("private PDF page inventory fingerprint mismatch")

        return self.provenance.fingerprint


def _fingerprint(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def inventory_fingerprint(
    excluded_text_digests: tuple[tuple[int, str], ...],
    native_warning_pages: tuple[int, ...],
) -> str:
    """Bind ordered page evidence without including source text."""
    return _fingerprint(
        {
            "schema": "clipper-private-pdf-page-inventory-v1",
            "excluded_text_digests": excluded_text_digests,
            "native_warning_pages": native_warning_pages,
        }
    )


def physical_page_count(raw: bytes) -> int:
    """The physical page count of verified bytes, before any structure extraction.

    Used to reject a stale or over-budget page pin before an adopted artifact or
    manifest is committed.
    """
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise PrivatePDFAcquisitionError(
            "chapter-level PDF extraction requires the optional book-pdf dependency"
        ) from exc
    try:
        document: Any = pymupdf.open(  # type: ignore[no-untyped-call]
            stream=raw,
            filetype="pdf",
        )
    except Exception:
        raise PrivatePDFAcquisitionError("private PDF cannot be opened") from None
    with document:
        if document.needs_pass:
            raise PrivatePDFAcquisitionError("encrypted private PDF is unsupported")
        return len(document)


def _read_verified_pdf(
    path: Path,
    candidate: PrivatePDFCandidate,
) -> bytes:
    """Read one bounded, descriptor-verified private PDF snapshot.

    Never reopen the path after validating the descriptor. Nonblocking
    opening prevents a substituted FIFO from hanging acquisition.

    The local filename is never included in rendered exceptions.
    """
    candidate.validate()

    if not hasattr(os, "O_NONBLOCK") or not hasattr(os, "O_NOFOLLOW"):
        raise PrivatePDFAcquisitionError("private PDF secure file opening is unsupported")

    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)

    try:
        descriptor = os.open(path, flags)
    except OSError:
        raise PrivatePDFAcquisitionError("private PDF could not be read") from None

    try:
        metadata = os.fstat(descriptor)

        if not stat.S_ISREG(metadata.st_mode):
            raise PrivatePDFAcquisitionError("private PDF must be a regular local file")

        if metadata.st_size != candidate.expected_bytes:
            raise PrivatePDFAcquisitionError("private PDF byte count mismatch")

        remaining = candidate.expected_bytes + 1
        chunks: list[bytes] = []

        while remaining > 0:
            chunk = os.read(
                descriptor,
                min(65_536, remaining),
            )

            if not chunk:
                break

            chunks.append(chunk)
            remaining -= len(chunk)

        raw = b"".join(chunks)

    except OSError:
        raise PrivatePDFAcquisitionError("private PDF could not be read") from None

    finally:
        try:
            os.close(descriptor)
        except OSError:
            raise PrivatePDFAcquisitionError("private PDF could not be closed") from None

    # fstat alone is insufficient because file contents or size may
    # change while the descriptor remains open.
    if len(raw) != candidate.expected_bytes:
        raise PrivatePDFAcquisitionError("private PDF byte count mismatch")

    observed_sha256 = hashlib.sha256(raw).hexdigest()

    if observed_sha256 != candidate.expected_sha256:
        raise PrivatePDFAcquisitionError("private PDF SHA-256 mismatch")

    if not raw.startswith(b"%PDF-"):
        raise PrivatePDFAcquisitionError("private source does not have PDF magic bytes")

    return raw


_PDF_NATIVE_LOCK = RLock()


_NATIVE_DIAGNOSTIC_ERROR = "private PDF parser emitted native diagnostics"


def _require_clean_native_diagnostics(tools: Any) -> None:
    """Consume native warnings without exposing their contents."""
    if tools.mupdf_warnings():
        raise PrivatePDFAcquisitionError(_NATIVE_DIAGNOSTIC_ERROR)


def _page_dictionaries(
    raw: bytes,
    *,
    expected_pages: int,
) -> tuple[pdf_chapters.PageDict, ...]:
    """Extract pages; any native diagnostic on any page fails closed."""
    pages, warned = _page_dictionaries_with_diagnostics(raw, expected_pages=expected_pages)

    if warned:
        raise PrivatePDFAcquisitionError(_NATIVE_DIAGNOSTIC_ERROR)

    return pages


def _page_dictionaries_with_diagnostics(
    raw: bytes,
    *,
    expected_pages: int,
) -> tuple[
    tuple[pdf_chapters.PageDict, ...],
    tuple[int, ...],
]:
    """Extract geometry without accepting silently substituted glyphs."""
    try:
        import pymupdf
    except ImportError:
        raise PrivatePDFAcquisitionError(
            "PDF chapter ingestion requires the optional book-pdf dependency"
        ) from None

    with _PDF_NATIVE_LOCK:
        tools: Any = pymupdf.TOOLS

        try:
            previous_errors = tools.mupdf_display_errors()
            previous_warnings = tools.mupdf_display_warnings()
        except Exception:
            raise PrivatePDFAcquisitionError(
                "private PDF diagnostic controls are unavailable"
            ) from None

        try:
            tools.mupdf_display_errors(False)
            tools.mupdf_display_warnings(False)

            # Discard stale diagnostics before processing this snapshot.
            tools.mupdf_warnings()

            # Preserve normal dictionary extraction options, including
            # image extraction. Disable only unknown-Unicode fallback.
            flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE

            try:
                document: Any = pymupdf.open(  # type: ignore[no-untyped-call]
                    stream=raw,
                    filetype="pdf",
                )
            except Exception:
                raise PrivatePDFAcquisitionError("private PDF cannot be opened") from None

            with document:
                _require_clean_native_diagnostics(tools)

                if document.needs_pass:
                    raise PrivatePDFAcquisitionError("encrypted private PDF is unsupported")

                count = len(document)

                if not 1 <= count <= pdf_chapters.MAX_PAGES:
                    raise PrivatePDFAcquisitionError(
                        "private PDF physical page count exceeds supported bounds"
                    )

                if count != expected_pages:
                    raise PrivatePDFAcquisitionError("private PDF physical page count mismatch")

                _require_clean_native_diagnostics(tools)

                output: list[pdf_chapters.PageDict] = []
                warned: set[int] = set()

                for index in range(count):
                    page: Any = document[index]

                    if tools.mupdf_warnings():
                        warned.add(index + 1)

                    extracted = page.get_text(
                        "dict",
                        sort=False,
                        flags=flags,
                    )

                    if tools.mupdf_warnings():
                        warned.add(index + 1)

                    if not isinstance(extracted, dict):
                        raise PrivatePDFAcquisitionError("private PDF page extraction is malformed")

                    output.append(extracted)

            # Document-close diagnostics cannot be assigned reliably
            # to one physical page, so they remain fatal.
            _require_clean_native_diagnostics(tools)

            return tuple(output), tuple(sorted(warned))

        except PrivatePDFAcquisitionError:
            raise
        except Exception:
            raise PrivatePDFAcquisitionError("private PDF page extraction failed") from None
        finally:
            try:
                tools.mupdf_warnings()
            finally:
                try:
                    tools.mupdf_display_errors(previous_errors)
                finally:
                    tools.mupdf_display_warnings(previous_warnings)


def _excluded_text_digests(
    pages: Sequence[pdf_chapters.PageDict],
    numbers: Sequence[int],
    *,
    config: pdf_chapters.LayoutConfig,
    warned_pages: tuple[int, ...],
    verified_pages: frozenset[int] = frozenset(),
) -> tuple[tuple[int, str], ...]:
    """Hash complete-map exclusions using validated warning evidence."""
    ordered = tuple(numbers)

    if not ordered:
        return ()

    if any(type(number) is not int or not 1 <= number <= len(pages) for number in ordered):
        raise PrivatePDFAcquisitionError("private PDF excluded page inventory is malformed")

    if ordered != tuple(sorted(set(ordered))):
        raise PrivatePDFAcquisitionError(
            "private PDF excluded page inventory is duplicated or unordered"
        )

    if not verified_pages.issubset(warned_pages):
        raise PrivatePDFAcquisitionError(_NATIVE_DIAGNOSTIC_ERROR)

    unverified = set(ordered).intersection(warned_pages).difference(verified_pages)

    if unverified:
        raise PrivatePDFAcquisitionError(_NATIVE_DIAGNOSTIC_ERROR)

    normalized = pdf_chapters.normalize_scoped_pages(
        pages,
        config=config,
        warned_pages=warned_pages,
    )

    return tuple(
        (
            number,
            hashlib.sha256(
                "\n".join(line.text for line in normalized[number - 1].lines).encode("utf-8")
            ).hexdigest(),
        )
        for number in ordered
    )


def _primary_engine_version() -> str:
    """Return the installed primary engine's package identity."""
    from importlib.metadata import version

    return version("PyMuPDF")


def _make_page_verification_provider(
    raw: bytes,
    *,
    expected_pages: int,
    source_sha256: str,
    initial_warnings: tuple[int, ...],
) -> pdf_chapters.PageVerificationProvider:
    """Bind verification input to the immutable acquired PDF snapshot."""
    return pdf_chapters.PageVerificationProvider(
        raw=raw,
        expected_pages=expected_pages,
        source_sha256=source_sha256,
        initial_warnings=initial_warnings,
    )


def acquire_private_pdf(
    path: Path,
    candidate: PrivatePDFCandidate,
    *,
    config: pdf_chapters.LayoutConfig,
    resolution_path: Path | None = None,
    chapter_numbers: Sequence[int] | None = None,
    resolutions: pdf_chapters.HyphenResolutions | None = None,
) -> AcquiredPrivatePDF:
    """Acquire a pinned PDF with complete verified structural evidence.

    Pass ``resolutions`` when the caller already loaded and fingerprinted them, so the
    reviewed sidecar is read exactly once for the whole stage.
    """
    raw = _read_verified_pdf(path, candidate)
    source_sha256 = hashlib.sha256(raw).hexdigest()

    if resolutions is None:
        resolutions = (
            pdf_chapters.load_hyphen_resolutions(
                resolution_path,
                source_sha256=source_sha256,
            )
            if resolution_path is not None
            else pdf_chapters.empty_hyphen_resolutions(source_sha256)
        )

    pages, warned_pages = _page_dictionaries_with_diagnostics(
        raw,
        expected_pages=candidate.expected_pages,
    )

    provider = _make_page_verification_provider(
        raw,
        expected_pages=candidate.expected_pages,
        source_sha256=source_sha256,
        initial_warnings=warned_pages,
    )

    extraction: pdf_chapters.ExtractionResult | None = None

    try:
        extraction = pdf_chapters.extract_chapters(
            pages,
            source_sha256=source_sha256,
            config=config,
            resolutions=resolutions,
            chapter_numbers=chapter_numbers,
            warned_pages=warned_pages,
            verification_provider=provider,
        )

    except pdf_chapters.WarnedStructuralPageError:
        extraction = None

    if extraction is None:
        raise PrivatePDFAcquisitionError(_NATIVE_DIAGNOSTIC_ERROR)

    if (
        extraction.source_sha256 != source_sha256
        or extraction.resolution_sha256 != resolutions.fingerprint
        or extraction.config_sha256 != pdf_chapters.layout_config_sha256(config)
        or not extraction.chapters
    ):
        raise PrivatePDFAcquisitionError("private PDF extraction provenance mismatch")

    expected_contents = tuple(
        range(
            config.contents_start_page,
            config.contents_end_page + 1,
        )
    )

    if extraction.evidence.contents_range_pages != expected_contents:
        raise PrivatePDFAcquisitionError(
            "private PDF contents evidence disagrees with configuration"
        )

    if extraction.evidence.expected_chapter_count != config.expected_chapter_count:
        raise PrivatePDFAcquisitionError(
            "private PDF chapter count evidence disagrees with configuration"
        )

    warning_validation_failed = False

    try:
        pdf_chapters.validate_extraction_evidence(
            extraction,
            page_count=len(pages),
        )

        pdf_chapters.validate_structural_warnings(
            extraction.evidence,
            warned_pages=warned_pages,
            page_count=len(pages),
            source_sha256=source_sha256,
        )

    except pdf_chapters.WarnedStructuralPageError:
        warning_validation_failed = True

    if warning_validation_failed:
        raise PrivatePDFAcquisitionError(_NATIVE_DIAGNOSTIC_ERROR)

    verified_pages = frozenset(
        record.page for record in extraction.evidence.warned_page_verifications
    )

    excluded_numbers = pdf_chapters.mapped_excluded_pages(extraction.evidence)

    digests = _excluded_text_digests(
        pages,
        excluded_numbers,
        config=config,
        warned_pages=warned_pages,
        verified_pages=verified_pages,
    )

    provenance = PrivatePDFProvenance(
        candidate_fingerprint=candidate.fingerprint,
        source_sha256=source_sha256,
        observed_bytes=len(raw),
        observed_pages=len(pages),
        config_sha256=extraction.config_sha256,
        resolution_sha256=extraction.resolution_sha256,
        extraction_sha256=extraction.fingerprint,
        page_inventory_sha256=inventory_fingerprint(
            digests,
            warned_pages,
        ),
    )

    return AcquiredPrivatePDF(
        candidate=candidate,
        provenance=provenance,
        extraction=extraction,
        excluded_text_digests=digests,
        native_warning_pages=warned_pages,
    )
