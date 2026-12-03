"""Synthetic tests for offline private PDF acquisition."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from clipper.books import pdf_acquisition as acquisition
from clipper.books import pdf_chapters as pdf
from clipper.books.acquisition import MAX_ASSET_BYTES

RAW = b"%PDF-1.7\nsynthetic private acquisition fixture\n"
DIGEST = hashlib.sha256(RAW).hexdigest()

CANDIDATE = acquisition.PrivatePDFCandidate(
    book_id="synthetic-gardens",
    title="Synthetic Gardens",
    author="Synthetic Author",
    edition_identity="synthetic-edition",
    expected_sha256=DIGEST,
    expected_bytes=len(RAW),
    expected_pages=2,
)

CONFIG = pdf.LayoutConfig(
    contents_start_page=1,
    contents_end_page=1,
    body_end_page_exclusive=3,
)


@pytest.fixture
def source_path(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.pdf"
    path.write_bytes(RAW)
    return path


def synthetic_result(
    *,
    source_sha256: str = DIGEST,
    resolution_sha256: str | None = None,
) -> pdf.ExtractionResult:
    diagnostics = pdf.ChapterDiagnostics(
        section_id="pdf-chapter-0001",
        chapter_number=1,
        first_page=2,
        last_page=2,
        block_counts=(("p", 1),),
        word_count=3,
        source_sha256=source_sha256,
        title_sha256="a" * 64,
        content_sha256="b" * 64,
        repairs=(),
        hyphen_resolutions=(),
        warnings=(),
    )

    block = pdf.ExtractedBlock(
        anchor="pdf-chapter-0001:b0001",
        section_id="pdf-chapter-0001",
        kind="p",
        text="Synthetic garden material.",
        first_page=2,
        last_page=2,
    )

    chapter = pdf.ExtractedChapter(
        number=1,
        section_id="pdf-chapter-0001",
        title="Synthetic Chapter",
        first_page=2,
        last_page=2,
        blocks=(block,),
        diagnostics=diagnostics,
    )

    return pdf.ExtractionResult(
        source_sha256=source_sha256,
        config_sha256=pdf.layout_config_sha256(CONFIG),
        resolution_sha256=(
            resolution_sha256
            if resolution_sha256 is not None
            else pdf.empty_hyphen_resolutions(DIGEST).fingerprint
        ),
        body_size=14.0,
        chapters=(chapter,),
        evidence=pdf.ExtractionEvidence(
            contents_entry_pages=(1,),
            contents_range_pages=(1,),
            chapter_ranges=(
                pdf.ChapterMapEvidence(
                    chapter_number=1,
                    first_page=2,
                    last_page=2,
                ),
            ),
        ),
    )


def install_extraction_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    warned: tuple[int, ...] = (),
    page_count: int = 2,
) -> None:
    def pages(
        raw: bytes,
        *,
        expected_pages: int,
    ) -> tuple[pdf.PageDict, ...]:
        assert raw == RAW
        assert expected_pages == page_count
        return ({},) * page_count

    def extract(
        page_dicts: Any,
        *,
        source_sha256: str,
        config: pdf.LayoutConfig,
        resolutions: pdf.HyphenResolutions,
        chapter_numbers: Any,
        warned_pages: tuple[int, ...] = (),
        verification_provider: pdf.PageVerificationProvider | None = None,
    ) -> pdf.ExtractionResult:
        assert warned_pages == warned
        assert len(page_dicts) == page_count
        assert config == CONFIG
        assert source_sha256 == DIGEST

        if chapter_numbers is not None:
            assert tuple(chapter_numbers) == (1,)

        return synthetic_result(
            source_sha256=source_sha256,
            resolution_sha256=resolutions.fingerprint,
        )

    def pages_with_diagnostics(raw: bytes, *, expected_pages: int) -> tuple[Any, tuple[int, ...]]:
        return pages(raw, expected_pages=expected_pages), warned

    monkeypatch.setattr(acquisition, "_page_dictionaries_with_diagnostics", pages_with_diagnostics)
    monkeypatch.setattr(pdf, "extract_chapters", extract)


def test_private_acquisition_preserves_unverified_authorization(
    source_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_extraction_boundaries(monkeypatch)

    result = acquisition.acquire_private_pdf(
        source_path,
        CANDIDATE,
        config=CONFIG,
        chapter_numbers=(1,),
    )

    provenance = result.provenance

    assert provenance.source_kind == "private_user_supplied"
    assert provenance.authorization_status == "unverified"
    assert provenance.source_sha256 == DIGEST
    assert provenance.observed_bytes == len(RAW)
    assert provenance.observed_pages == 2
    assert provenance.candidate_fingerprint == CANDIDATE.fingerprint
    assert provenance.config_sha256 == result.extraction.config_sha256
    assert provenance.resolution_sha256 == result.extraction.resolution_sha256
    assert provenance.extraction_sha256 == result.extraction.fingerprint


def test_private_acquisition_is_deterministic(
    source_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_extraction_boundaries(monkeypatch)

    first = acquisition.acquire_private_pdf(
        source_path,
        CANDIDATE,
        config=CONFIG,
    )

    second = acquisition.acquire_private_pdf(
        source_path,
        CANDIDATE,
        config=CONFIG,
    )

    assert first == second
    assert first.fingerprint == second.fingerprint


def test_private_provenance_excludes_source_text_and_paths(
    source_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_extraction_boundaries(monkeypatch)

    result = acquisition.acquire_private_pdf(
        source_path,
        CANDIDATE,
        config=CONFIG,
    )

    encoded = json.dumps(result.provenance.to_dict())

    assert CANDIDATE.title not in encoded
    assert CANDIDATE.author not in encoded
    assert "Synthetic garden material." not in encoded
    assert str(source_path) not in encoded
    assert RAW.decode().strip() not in encoded


@pytest.mark.parametrize(
    "changes",
    [
        {"book_id": ""},
        {"book_id": "../invalid"},
        {"title": ""},
        {"author": ""},
        {"edition_identity": ""},
        {"expected_sha256": "invalid"},
        {"expected_bytes": 0},
        {"expected_bytes": True},
        {"expected_bytes": MAX_ASSET_BYTES + 1},
        {"expected_pages": 0},
        {"expected_pages": True},
        {"expected_pages": pdf.MAX_PAGES + 1},
    ],
)
def test_invalid_private_candidate(
    changes: dict[str, Any],
) -> None:
    candidate = replace(CANDIDATE, **changes)

    with pytest.raises(acquisition.PrivatePDFAcquisitionError):
        candidate.validate()


def test_verified_pdf_bytes(source_path: Path) -> None:
    assert (
        acquisition._read_verified_pdf(
            source_path,
            CANDIDATE,
        )
        == RAW
    )


def test_missing_local_pdf(tmp_path: Path) -> None:
    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match=r"private PDF could not be read",
    ):
        acquisition._read_verified_pdf(
            tmp_path / "missing.pdf",
            CANDIDATE,
        )


def test_private_pdf_byte_count_mismatch(source_path: Path) -> None:
    candidate = replace(
        CANDIDATE,
        expected_bytes=len(RAW) - 1,
    )

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match="byte count mismatch",
    ):
        acquisition._read_verified_pdf(
            source_path,
            candidate,
        )


def test_private_pdf_sha256_mismatch(source_path: Path) -> None:
    candidate = replace(
        CANDIDATE,
        expected_sha256="a" * 64,
    )

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match="SHA-256 mismatch",
    ):
        acquisition._read_verified_pdf(
            source_path,
            candidate,
        )


def test_private_pdf_magic_mismatch(tmp_path: Path) -> None:
    raw = b"synthetic non-PDF material"
    path = tmp_path / "wrong.pdf"
    path.write_bytes(raw)

    candidate = replace(
        CANDIDATE,
        expected_sha256=hashlib.sha256(raw).hexdigest(),
        expected_bytes=len(raw),
    )

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match="magic bytes",
    ):
        acquisition._read_verified_pdf(path, candidate)


def test_private_pdf_read_failure(
    source_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_read(descriptor: int, count: int) -> bytes:
        raise OSError("synthetic failure")

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", fail_read)

        with pytest.raises(
            acquisition.PrivatePDFAcquisitionError,
            match=r"could not be read",
        ):
            acquisition._read_verified_pdf(
                source_path,
                CANDIDATE,
            )


def test_private_pdf_resolution_file_is_source_bound(
    source_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_extraction_boundaries(monkeypatch)

    resolution_path = tmp_path / "resolutions.json"

    resolution_path.write_text(
        json.dumps(
            {
                "schema": pdf.RESOLUTION_SCHEMA,
                "source_sha256": DIGEST,
                "prefixes": ["self"],
                "resolutions": {
                    "selftesting": "restore_hyphen",
                },
            }
        ),
        encoding="utf-8",
    )

    result = acquisition.acquire_private_pdf(
        source_path,
        CANDIDATE,
        config=CONFIG,
        resolution_path=resolution_path,
    )

    expected = pdf.load_hyphen_resolutions(
        resolution_path,
        source_sha256=DIGEST,
    )

    assert result.provenance.resolution_sha256 == expected.fingerprint


def test_private_pdf_rejects_wrong_resolution_source(
    source_path: Path,
    tmp_path: Path,
) -> None:
    resolution_path = tmp_path / "wrong.json"

    resolution_path.write_text(
        json.dumps(
            {
                "schema": pdf.RESOLUTION_SCHEMA,
                "source_sha256": "a" * 64,
                "prefixes": ["self"],
                "resolutions": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        pdf.ExtractionError,
        match="source binding",
    ):
        acquisition.acquire_private_pdf(
            source_path,
            CANDIDATE,
            config=CONFIG,
            resolution_path=resolution_path,
        )


def test_private_pdf_rejects_inconsistent_extraction_provenance(
    source_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_extraction_boundaries(monkeypatch)

    def wrong_extract(
        *args: Any,
        **kwargs: Any,
    ) -> pdf.ExtractionResult:
        return synthetic_result(source_sha256="a" * 64)

    monkeypatch.setattr(
        pdf,
        "extract_chapters",
        wrong_extract,
    )

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match="provenance mismatch",
    ):
        acquisition.acquire_private_pdf(
            source_path,
            CANDIDATE,
            config=CONFIG,
        )


def test_private_pdf_preserves_unresolved_hyphen_failure(
    source_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_extraction_boundaries(monkeypatch)

    def unresolved(
        *args: Any,
        **kwargs: Any,
    ) -> pdf.ExtractionResult:
        raise pdf.UnresolvedHyphenError(("selftesting",))

    monkeypatch.setattr(
        pdf,
        "extract_chapters",
        unresolved,
    )

    with pytest.raises(pdf.UnresolvedHyphenError) as captured:
        acquisition.acquire_private_pdf(
            source_path,
            CANDIDATE,
            config=CONFIG,
        )

    assert captured.value.tokens == ("selftesting",)


def test_native_warning_on_unused_page_is_recorded(
    source_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = synthetic_result(source_sha256=DIGEST, resolution_sha256="0" * 64)
    used = {
        n
        for c in probe.chapters
        for n in (*range(c.first_page, c.last_page + 1), *c.diagnostics.excluded_pages)
    }
    unused = max(used) + 1
    install_extraction_boundaries(monkeypatch, warned=(unused,), page_count=unused)

    result = acquisition.acquire_private_pdf(
        source_path,
        replace(CANDIDATE, expected_pages=unused),
        config=CONFIG,
        chapter_numbers=(1,),
    )

    assert result.native_warning_pages == (unused,)


def test_native_warning_on_used_page_fails_closed(
    source_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = synthetic_result(source_sha256=DIGEST, resolution_sha256="0" * 64)
    install_extraction_boundaries(monkeypatch, warned=(probe.chapters[0].first_page,))

    with pytest.raises(acquisition.PrivatePDFAcquisitionError):
        acquisition.acquire_private_pdf(source_path, CANDIDATE, config=CONFIG, chapter_numbers=(1,))
