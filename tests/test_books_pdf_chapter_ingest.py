"""Chapter-level PDF ingest through the standard ingest stage and analysis ref.

The chapter path must reach the same artifacts the page-level branch reaches, so a
bundle's refs resolve against a real ingest run and any tampering with the raw,
extracted, dossier or manifest evidence breaks that resolution.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
from test_books_pdf_complete_evidence import RAW, SOURCE_SHA, evidence_document

from clipper.books import (
    acquisition,
    faithful,
    mining,
    pdf_acquisition,
    pdf_chapter_text,
    selected_scope,
    selection,
    whole_book,
)
from clipper.books import pdf_chapter_request as chapter_request
from clipper.books import pdf_chapters as pdf
from clipper.books.contracts import BookSource, SourceUnresolved, private_pdf_source
from clipper.books.orchestrator import BookOrchestrator, BookRunError


def _candidate(pages: list[pdf.PageDict]) -> acquisition.ReviewedCandidate:
    return acquisition.ReviewedCandidate(
        book_id="synthetic-evidence",
        title="Synthetic Book",
        author="Synthetic Author",
        record_url="https://archive.org/metadata/synthetic-evidence",
        filename="synthetic-evidence.pdf",
        format="pdf",
        expected_bytes=len(RAW),
        expected_sha256=SOURCE_SHA,
        isbn="9780000000000",
        edition_identity="synthetic-edition",
        title_aliases=(),
        exclusions=(),
        expected_pages=len(pages),
    )


@pytest.fixture
def staged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest]:
    pages, config = evidence_document()

    def native_boundary(
        raw: bytes,
        *,
        expected_pages: int,
    ) -> tuple[tuple[pdf.PageDict, ...], tuple[int, ...]]:
        assert raw == RAW
        assert expected_pages == len(pages)
        return tuple(pages), ()

    monkeypatch.setattr(
        pdf_acquisition,
        "_page_dictionaries_with_diagnostics",
        native_boundary,
    )
    monkeypatch.setattr(pdf_acquisition, "physical_page_count", lambda raw: len(pages))

    artifact = tmp_path / "synthetic.pdf"
    artifact.write_bytes(RAW)
    return pages, chapter_request.PDFChapterRequest(
        artifact_path=artifact,
        layout=config,
        chapter_numbers=(1,),
    )


def _ingest(
    tmp_path: Path,
    pages: list[pdf.PageDict],
    request: chapter_request.PDFChapterRequest,
) -> tuple[BookOrchestrator, acquisition.ReviewedCandidate, Any]:
    candidate = _candidate(pages)
    runner = BookOrchestrator(tmp_path / "private")
    result = runner.ingest_candidate(
        candidate.title,
        registry=(candidate,),
        pdf_chapter=request,
    )
    assert not isinstance(result, SourceUnresolved)
    return runner, candidate, result


def test_chapter_ingest_ref_resolves_against_a_real_ingest_run(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    runner, candidate, result = _ingest(tmp_path, pages, request)

    assert result.book.parser_version == pdf_chapter_text.PARSER_VERSION
    assert [section.chapter_id for section in result.book.sections] == ["pdf-chapter-0001"]
    assert result.book.source.source_kind == "private_user_supplied"
    assert result.book.content_sha256 == candidate.expected_sha256
    assert result.book.total_word_count > 0

    ref, book = runner.load_candidate_for_analysis(result.analysis_ref_path)
    assert book == result.book
    assert ref.parser_version == pdf_chapter_text.PARSER_VERSION
    assert ref.raw_sha256 == candidate.expected_sha256
    assert ref.acquisition_fingerprint == result.acquired.fingerprint


def test_chapter_ingest_records_adoption_not_a_fetch(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    _, candidate, result = _ingest(tmp_path, pages, request)

    manifest = json.loads(
        (
            tmp_path / "private" / "book-candidates" / "manifests" / f"{candidate.fingerprint}.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["schema"] == acquisition.ACQUISITION_SCHEMA
    assert manifest["acquisition_method"] == acquisition.LOCAL_ARTIFACT_ADOPTION
    assert manifest["record_url"] == candidate.record_url
    assert manifest["http_status"] is None
    assert manifest["metadata_sha256"] is None
    assert manifest["asset_url"] is None
    assert manifest["observed_sha256"] == candidate.expected_sha256
    assert manifest["source"] == asdict(
        private_pdf_source(
            title=candidate.title,
            author=candidate.author,
            edition_identity=candidate.edition_identity,
            content_sha256=candidate.expected_sha256,
        )
    )

    dossier = json.loads(result.dossier_path.read_text(encoding="utf-8"))
    assert dossier["acquisition_method"] == acquisition.LOCAL_ARTIFACT_ADOPTION
    assert dossier["record_url"] == candidate.record_url
    assert dossier["http_status"] is None
    assert dossier["actual_asset_url"] is None


def test_adopted_artifact_is_never_reused_as_an_archive_acquisition(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    _, candidate, _ = _ingest(tmp_path, pages, request)

    store = acquisition.ArchiveAcquirer(tmp_path / "private" / "book-candidates")
    with pytest.raises(acquisition.AcquisitionError, match="adopted from local bytes"):
        store.acquire(candidate, offline=True)


def test_adoption_rejects_artifact_bytes_that_are_not_the_pinned_edition(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, _ = staged
    changed = tmp_path / "changed.pdf"
    changed.write_bytes(RAW + b"\n")
    store = acquisition.ArchiveAcquirer(tmp_path / "private" / "book-candidates")
    with pytest.raises(acquisition.AcquisitionError, match="differ from the pinned"):
        store.adopt_local_pdf_artifact(_candidate(pages), changed)


def test_adoption_is_idempotent_and_verifies_the_recorded_manifest(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    _, candidate, _ = _ingest(tmp_path, pages, request)
    store = acquisition.ArchiveAcquirer(tmp_path / "private" / "book-candidates")

    adopted = store.adopt_local_pdf_artifact(candidate, request.artifact_path)
    assert adopted.cache_hit is True
    assert adopted.acquisition_method == acquisition.LOCAL_ARTIFACT_ADOPTION


def test_adoption_reuse_still_verifies_the_supplied_artifact(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    _, candidate, _ = _ingest(tmp_path, pages, request)
    store = acquisition.ArchiveAcquirer(tmp_path / "private" / "book-candidates")
    other = tmp_path / "other.pdf"
    other.write_bytes(RAW + b"\n")

    with pytest.raises(acquisition.AcquisitionError, match="differ from the pinned"):
        store.adopt_local_pdf_artifact(candidate, other)


def test_tampered_raw_artifact_breaks_the_ref(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    runner, candidate, result = _ingest(tmp_path, pages, request)
    raw_path = (
        tmp_path
        / "private"
        / "book-candidates"
        / "raw"
        / candidate.expected_sha256[:2]
        / f"{candidate.expected_sha256}.pdf"
    )
    raw_path.write_bytes(RAW + b"\n")

    with pytest.raises(BookRunError):
        runner.load_candidate_for_analysis(result.analysis_ref_path)


def test_tampered_extracted_artifact_breaks_the_ref(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    runner, _, result = _ingest(tmp_path, pages, request)
    payload = json.loads(result.extracted_path.read_text(encoding="utf-8"))
    payload["total_word_count"] = payload["total_word_count"] + 1
    result.extracted_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )

    with pytest.raises(BookRunError):
        runner.load_candidate_for_analysis(result.analysis_ref_path)


def test_tampered_dossier_breaks_the_ref(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    runner, _, result = _ingest(tmp_path, pages, request)
    dossier = json.loads(result.dossier_path.read_text(encoding="utf-8"))
    dossier["sections"] = 7
    result.dossier_path.write_text(
        json.dumps(dossier, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )

    with pytest.raises(BookRunError):
        runner.load_candidate_for_analysis(result.analysis_ref_path)


def test_tampered_manifest_provenance_breaks_the_ref(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    runner, candidate, result = _ingest(tmp_path, pages, request)
    manifest_path = (
        tmp_path / "private" / "book-candidates" / "manifests" / f"{candidate.fingerprint}.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["record_url"] = "https://archive.org/metadata/some-other-record"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(BookRunError):
        runner.load_candidate_for_analysis(result.analysis_ref_path)


def test_chapter_extraction_rejects_overlay_evidence(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    extraction = request.extraction(artifact_path=request.artifact_path, candidate=candidate)
    source = private_pdf_source(
        title=candidate.title,
        author=candidate.author,
        edition_identity=candidate.edition_identity,
        content_sha256=candidate.expected_sha256,
    )

    with pytest.raises(faithful.ExtractionError, match="overlay, research or OCR"):
        faithful.extract_candidate(source, RAW, candidate, overlay=b"{}", pdf_chapter=extraction)


def test_chapter_extraction_requires_an_adopted_source(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    extraction = request.extraction(artifact_path=request.artifact_path, candidate=candidate)
    archive_source = BookSource(
        title=candidate.title,
        author=candidate.author,
        edition_identity=candidate.edition_identity,
        source_uri=candidate.record_url,
        source_kind="archive_candidate",
        declared_by="reviewed_registry",
        declared_at="2026-12-01T00:00:00+00:00",
        content_sha256=candidate.expected_sha256,
        format="pdf",
    )

    with pytest.raises(faithful.ExtractionError, match="adopted private PDF source"):
        faithful.extract_candidate(archive_source, RAW, candidate, pdf_chapter=extraction)


def test_chapter_extraction_rejects_a_mismatched_private_candidate(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    extraction = request.extraction(artifact_path=request.artifact_path, candidate=candidate)
    other = acquisition.ReviewedCandidate(**{**asdict(candidate), "expected_pages": 9})
    source = private_pdf_source(
        title=candidate.title,
        author=candidate.author,
        edition_identity=candidate.edition_identity,
        content_sha256=candidate.expected_sha256,
    )

    with pytest.raises(faithful.ExtractionError, match="disagrees with the pinned edition"):
        faithful.extract_candidate(source, RAW, other, pdf_chapter=extraction)


def test_ingest_rejects_refresh_with_a_chapter_request(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    runner = BookOrchestrator(tmp_path / "private")

    with pytest.raises(BookRunError, match="never re-fetched"):
        runner.ingest_candidate(
            candidate.title,
            registry=(candidate,),
            refresh=True,
            pdf_chapter=request,
        )


def _real_pdf() -> bytes:
    pymupdf = pytest.importorskip("pymupdf")
    document = pymupdf.open()
    first = document.new_page()
    first.insert_text((72, 100), "Synthetic Book")
    first.insert_text((72, 120), "Synthetic Author")
    second = document.new_page()
    second.insert_text((72, 100), "Second physical page text survives.")
    data: bytes = document.tobytes()
    document.close()
    return data


def test_page_level_pdf_branch_is_unchanged_without_the_option(tmp_path: Path) -> None:
    raw = _real_pdf()
    candidate = acquisition.ReviewedCandidate(
        book_id="synthetic-page-level",
        title="Synthetic Book",
        author="Synthetic Author",
        record_url="https://archive.org/metadata/synthetic-page-level",
        filename="synthetic-page-level.pdf",
        format="pdf",
        expected_bytes=len(raw),
        expected_sha256=hashlib.sha256(raw).hexdigest(),
        isbn="9780000000000",
        edition_identity="synthetic-page-edition",
        title_aliases=(),
        exclusions=(),
        expected_pages=2,
    )

    class FakeTransport:
        def get(self, url: str, *, limit: int) -> acquisition.HTTPResult:
            if "/metadata/" in url:
                body = json.dumps(
                    {
                        "metadata": {"identifier": url.rsplit("/", 1)[-1]},
                        "files": [
                            {"name": candidate.filename, "size": str(candidate.expected_bytes)}
                        ],
                    }
                ).encode()
                return acquisition.HTTPResult(url, url, 200, "application/json", body)
            return acquisition.HTTPResult(
                url,
                "https://ia801234.us.archive.org/synthetic/fixture.pdf",
                200,
                "application/pdf",
                raw,
            )

    runner = BookOrchestrator(tmp_path / "private")
    result = runner.ingest_candidate(
        candidate.title, registry=(candidate,), transport=FakeTransport()
    )
    assert not isinstance(result, SourceUnresolved)

    assert result.book.parser_version == faithful.PARSER_VERSION
    assert [section.chapter_id for section in result.book.sections] == [
        "page-0001",
        "page-0002",
    ]
    assert result.acquired.acquisition_method == acquisition.ARCHIVE_FETCH
    assert result.book.source.source_kind == "archive_candidate"

    ref, book = runner.load_candidate_for_analysis(result.analysis_ref_path)
    assert book == result.book
    assert ref.parser_version == faithful.PARSER_VERSION

    # An archive dossier keeps exactly the bytes and keys it had before adoption existed.
    dossier = json.loads(result.dossier_path.read_text(encoding="utf-8"))
    assert "acquisition_method" not in dossier


def _request_document(tmp_path: Path) -> dict[str, Any]:
    artifact = tmp_path / "synthetic.pdf"
    artifact.write_bytes(RAW)
    pages, config = evidence_document()
    assert pages
    return {
        "schema": chapter_request.SCHEMA,
        "artifact_path": str(artifact),
        "layout": {
            "contents_start_page": config.contents_start_page,
            "contents_end_page": config.contents_end_page,
            "body_end_page_exclusive": config.body_end_page_exclusive,
        },
        "chapter_numbers": [1],
    }


def _write_request(tmp_path: Path, document: object) -> Path:
    path = tmp_path / "request.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_request_loader_accepts_a_strict_document(tmp_path: Path) -> None:
    document = _request_document(tmp_path)
    request = chapter_request.load_request(_write_request(tmp_path, document))

    assert request.artifact_path == Path(document["artifact_path"])
    assert request.chapter_numbers == (1,)
    assert request.resolutions_path is None
    assert request.layout.contents_start_page == document["layout"]["contents_start_page"]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda d: {**d, "unexpected": True}, "schema mismatch"),
        (lambda d: {**d, "schema": "other"}, "schema version mismatch"),
        (lambda d: {**d, "artifact_path": "relative.pdf"}, "must be absolute"),
        (lambda d: {**d, "artifact_path": "/nonexistent/none.pdf"}, "not a regular file"),
        (lambda d: {**d, "layout": {"contents_start_page": 1}}, "contents page bounds"),
        (lambda d: {**d, "layout": {**d["layout"], "bogus": 1}}, "unknown fields"),
        (lambda d: {**d, "layout": {**d["layout"], "contents_end_page": "two"}}, "not numeric"),
        (lambda d: {**d, "chapter_numbers": []}, "non-empty array"),
        (lambda d: {**d, "chapter_numbers": [2, 1]}, "unique and ascending"),
    ],
)
def test_request_loader_rejects_malformed_requests(
    tmp_path: Path,
    mutation: Any,
    message: str,
) -> None:
    document = mutation(_request_document(tmp_path))
    with pytest.raises(chapter_request.PDFChapterRequestError, match=message):
        chapter_request.load_request(_write_request(tmp_path, document))


def test_request_loader_rejects_oversized_and_invalid_documents(tmp_path: Path) -> None:
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b"{" + b" " * chapter_request.MAX_REQUEST_BYTES + b"}")
    with pytest.raises(chapter_request.PDFChapterRequestError, match="oversized"):
        chapter_request.load_request(oversized)

    empty = tmp_path / "empty.json"
    empty.write_bytes(b"")
    with pytest.raises(chapter_request.PDFChapterRequestError, match="empty or oversized"):
        chapter_request.load_request(empty)

    invalid = tmp_path / "invalid.json"
    invalid.write_text("{", encoding="utf-8")
    with pytest.raises(chapter_request.PDFChapterRequestError, match="not valid JSON"):
        chapter_request.load_request(invalid)

    scalar = tmp_path / "scalar.json"
    scalar.write_text("3", encoding="utf-8")
    with pytest.raises(chapter_request.PDFChapterRequestError, match="not an object"):
        chapter_request.load_request(scalar)


def test_extraction_configuration_excludes_local_paths(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    extraction = request.extraction(artifact_path=request.artifact_path, candidate=candidate)
    configuration = extraction.configuration

    assert configuration["schema"] == chapter_request.SCHEMA
    assert configuration["chapter_numbers"] == [1]
    assert (
        configuration["resolution_sha256"]
        == pdf.empty_hyphen_resolutions(candidate.expected_sha256).fingerprint
    )
    assert str(tmp_path) not in json.dumps(configuration)
    assert extraction.parser_version == pdf_chapter_text.PARSER_VERSION


def test_reviewed_resolutions_are_bound_into_the_identity(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    resolutions_path = tmp_path / "resolutions.json"
    resolutions_path.write_text(
        json.dumps(
            {
                "schema": pdf.RESOLUTION_SCHEMA,
                "source_sha256": candidate.expected_sha256,
                "prefixes": ["co"],
                "resolutions": {},
            }
        ),
        encoding="utf-8",
    )
    request = chapter_request.PDFChapterRequest(
        artifact_path=request.artifact_path,
        layout=request.layout,
        resolutions_path=resolutions_path,
        chapter_numbers=(1,),
    )
    extraction = request.extraction(artifact_path=request.artifact_path, candidate=candidate)

    assert (
        extraction.resolution_fingerprint
        == pdf.load_hyphen_resolutions(
            resolutions_path, source_sha256=candidate.expected_sha256
        ).fingerprint
    )
    assert extraction.configuration["resolution_sha256"] == extraction.resolution_fingerprint

    runner = BookOrchestrator(tmp_path / "private")
    result = runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=request)
    assert not isinstance(result, SourceUnresolved)
    assert result.book.parser_version == pdf_chapter_text.PARSER_VERSION


def test_chapter_bundle_refs_resolve_against_a_real_ingest_run(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    runner, candidate, result = _ingest(tmp_path, pages, request)
    section_id = result.book.sections[0].chapter_id

    assert result.book.source.source_uri == f"urn:sha256:{candidate.expected_sha256}"
    exported, digest = selected_scope.export_chapter(
        runner,
        result.analysis_ref_path,
        chapter_number=1,
        chapter_section_ids=(section_id,),
    )
    bundle = json.loads(exported.read_text(encoding="utf-8"))

    assert hashlib.sha256(exported.read_bytes()).hexdigest() == digest
    assert bundle["parent_ref"]["ingest_stage_key"] == result.stage_key
    assert bundle["parent_ref"]["raw_sha256"] == candidate.expected_sha256
    assert bundle["parent_ref"]["acquisition_fingerprint"] == result.acquired.fingerprint
    assert bundle["chapter_section_ids"] == [section_id]
    assert bundle["reading_blocks"]
    assert bundle["source_identity"]["parser_version"] == pdf_chapter_text.PARSER_VERSION


def test_hash_citation_is_refused_for_a_public_source(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    """The urn:sha256: citation is a private-adoption exception and cannot be borrowed."""
    pages, request = staged
    _runner, _candidate, result = _ingest(tmp_path, pages, request)
    public = replace(result.book, source=replace(result.book.source, source_kind="public_domain"))

    with pytest.raises(mining.BookMiningError, match="citation URI"):
        whole_book.plan_for(public)
    with pytest.raises(mining.BookMiningError, match="citation URI"):
        whole_book.plan_for(
            replace(
                result.book,
                source=replace(result.book.source, source_kind="archive_candidate"),
            )
        )


def test_layout_outside_the_pinned_page_count_is_refused_before_adoption(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    beyond = replace(
        request,
        layout=replace(request.layout, contents_end_page=candidate.expected_pages + 5),
    )
    runner = BookOrchestrator(tmp_path / "private")

    with pytest.raises(chapter_request.PDFChapterRequestError, match="does not fit"):
        runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=beyond)

    candidates = runner.root / "book-candidates"
    assert not list(candidates.rglob("*.pdf"))
    assert not list((candidates / "manifests").rglob("*.json"))


def test_reviewed_resolutions_are_read_exactly_once_per_ingest(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    resolutions_path = tmp_path / "resolutions.json"
    resolutions_path.write_text(
        json.dumps(
            {
                "schema": pdf.RESOLUTION_SCHEMA,
                "source_sha256": candidate.expected_sha256,
                "prefixes": ["co"],
                "resolutions": {},
            }
        ),
        encoding="utf-8",
    )
    reads: list[Path] = []
    real = pdf.load_hyphen_resolutions

    def counting(path: Path, *, source_sha256: str) -> pdf.HyphenResolutions:
        reads.append(path)
        return real(path, source_sha256=source_sha256)

    monkeypatch.setattr(pdf, "load_hyphen_resolutions", counting)
    runner = BookOrchestrator(tmp_path / "private")
    result = runner.ingest_candidate(
        candidate.title,
        registry=(candidate,),
        pdf_chapter=replace(request, resolutions_path=resolutions_path),
    )

    assert not isinstance(result, SourceUnresolved)
    assert reads == [resolutions_path]


def test_request_is_validated_before_any_adoption_is_committed(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = replace(_candidate(pages), expected_pages=0)
    runner = BookOrchestrator(tmp_path / "private")

    with pytest.raises(chapter_request.PDFChapterRequestError):
        runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=request)

    candidates = runner.root / "book-candidates"
    assert not list(candidates.rglob("*.pdf"))
    assert not list((candidates / "manifests").rglob("*.json"))


def test_extraction_must_use_the_fingerprint_the_identity_recorded(
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    extraction = request.extraction(artifact_path=request.artifact_path, candidate=candidate)
    source = private_pdf_source(
        title=candidate.title,
        author=candidate.author,
        edition_identity=candidate.edition_identity,
        content_sha256=SOURCE_SHA,
    )

    with pytest.raises(faithful.ExtractionError, match="hyphen resolutions changed"):
        faithful.extract_candidate(
            source,
            RAW,
            candidate,
            pdf_chapter=extraction,
            pdf_chapter_resolution_fingerprint="0" * 64,
        )


def _catalog_for(source_kind: str, content_sha256: str) -> dict[str, object]:
    uri = f"urn:sha256:{content_sha256}"
    return {
        "schema": "clipper-book-editorial-catalog-v1",
        "books": [
            {
                "id": "synthetic-evidence",
                "title": "Synthetic Book",
                "author": "Synthetic Author",
                "pillar": "unreviewed",
                "source_url": uri,
                "status": "source_verified_candidate",
                "source_kind": source_kind,
                "content_sha256": content_sha256,
                "lessons": [
                    {
                        "id": "lesson-one",
                        "topic": "topic",
                        "claim": "claim",
                        "claim_source_url": f"{uri}#pdf-chapter-0001-p0001",
                        "visual_action": "action",
                        "hook_angle": "angle",
                    }
                ],
            }
        ],
    }


def test_catalog_accepts_a_hash_citation_only_for_a_private_source() -> None:
    sha = "a" * 64
    selection._validate_catalog(_catalog_for("private_user_supplied", sha))

    for kind in ("public_domain", "archive_candidate"):
        with pytest.raises(selection.BookSelectionError, match="must be HTTPS"):
            selection._validate_catalog(_catalog_for(kind, sha))


def test_catalog_refuses_a_hash_citation_for_a_different_content_hash() -> None:
    catalog = _catalog_for("private_user_supplied", "a" * 64)
    book = catalog["books"][0]
    assert isinstance(book, dict)
    book["content_sha256"] = "b" * 64

    with pytest.raises(selection.BookSelectionError, match="must be HTTPS"):
        selection._validate_catalog(catalog)


def test_catalog_refuses_a_malformed_digest_and_an_https_book_with_a_hash_lesson() -> None:
    empty = _catalog_for("private_user_supplied", "")
    with pytest.raises(selection.BookSelectionError):
        selection._validate_catalog(empty)

    catalog = _catalog_for("private_user_supplied", "a" * 64)
    book = catalog["books"][0]
    assert isinstance(book, dict)
    book["source_url"] = "https://archive.org/details/synthetic-evidence"
    lesson = book["lessons"][0]
    assert isinstance(lesson, dict)
    lesson["claim_source_url"] = f"urn:sha256:{'b' * 64}#pdf-chapter-0001-p0001"
    with pytest.raises(selection.BookSelectionError, match="must be HTTPS"):
        selection._validate_catalog(catalog)


def test_stale_physical_page_pin_is_refused_before_adoption(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = replace(_candidate(pages), expected_pages=len(pages) + 1)
    runner = BookOrchestrator(tmp_path / "private")

    with pytest.raises(chapter_request.PDFChapterRequestError, match="physical page count"):
        runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=request)

    candidates = runner.root / "book-candidates"
    assert not list(candidates.rglob("*.pdf"))
    assert not list((candidates / "manifests").rglob("*.json"))


def test_two_sidecar_revisions_produce_distinct_stage_keys(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    runner = BookOrchestrator(tmp_path / "private")
    keys: list[str] = []

    for index, prefixes in enumerate((["co"], ["zz"])):
        sidecar = tmp_path / f"resolutions-{index}.json"
        sidecar.write_text(
            json.dumps(
                {
                    "schema": pdf.RESOLUTION_SCHEMA,
                    "source_sha256": candidate.expected_sha256,
                    "prefixes": prefixes,
                    "resolutions": {},
                }
            ),
            encoding="utf-8",
        )
        result = runner.ingest_candidate(
            candidate.title,
            registry=(candidate,),
            pdf_chapter=replace(request, resolutions_path=sidecar),
        )
        assert not isinstance(result, SourceUnresolved)
        keys.append(result.stage_key)

    assert keys[0] != keys[1]


def _paged_pdf(page_count: int) -> bytes:
    pymupdf = pytest.importorskip("pymupdf")
    document = pymupdf.open()
    for _ in range(page_count):
        document.new_page()
    data: bytes = document.tobytes()
    document.close()
    return data


def test_physical_page_count_reads_real_pdf_bytes() -> None:
    assert pdf_acquisition.physical_page_count(_paged_pdf(3)) == 3


def test_real_pdf_with_a_disagreeing_pin_is_refused_before_adoption(tmp_path: Path) -> None:
    raw = _paged_pdf(3)
    artifact = tmp_path / "real.pdf"
    artifact.write_bytes(raw)
    candidate = replace(
        _candidate([]),
        expected_pages=2,
        expected_sha256=hashlib.sha256(raw).hexdigest(),
        expected_bytes=len(raw),
    )
    request = chapter_request.PDFChapterRequest(
        artifact_path=artifact,
        layout=pdf.LayoutConfig(contents_start_page=1, contents_end_page=1),
        chapter_numbers=(1,),
    )
    runner = BookOrchestrator(tmp_path / "private")

    with pytest.raises(chapter_request.PDFChapterRequestError, match="physical page count"):
        runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=request)

    candidates = runner.root / "book-candidates"
    assert not list(candidates.rglob("*.pdf"))
    assert not list((candidates / "manifests").rglob("*.json"))


def test_real_pdf_over_the_page_budget_is_refused_before_adoption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _paged_pdf(4)
    artifact = tmp_path / "real.pdf"
    artifact.write_bytes(raw)
    candidate = replace(
        _candidate([]),
        expected_pages=3,
        expected_sha256=hashlib.sha256(raw).hexdigest(),
        expected_bytes=len(raw),
    )
    request = chapter_request.PDFChapterRequest(
        artifact_path=artifact,
        layout=pdf.LayoutConfig(contents_start_page=1, contents_end_page=2),
        chapter_numbers=(1,),
    )
    # The pin is inside the budget; only the real page count exceeds it.
    monkeypatch.setattr(pdf, "MAX_PAGES", 3)
    runner = BookOrchestrator(tmp_path / "private")

    with pytest.raises(chapter_request.PDFChapterRequestError, match="page budget"):
        runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=request)

    candidates = runner.root / "book-candidates"
    assert not list(candidates.rglob("*.pdf"))
    assert not list((candidates / "manifests").rglob("*.json"))


def test_plan_for_refuses_a_private_source_with_a_malformed_or_mismatched_hash(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    _runner, _candidate, result = _ingest(tmp_path, pages, request)

    malformed = replace(
        result.book,
        source=replace(result.book.source, content_sha256="not-a-digest"),
    )
    with pytest.raises(mining.BookMiningError, match="citation URI"):
        whole_book.plan_for(malformed)

    mismatched = replace(
        result.book,
        source=replace(result.book.source, content_sha256="b" * 64),
    )
    with pytest.raises(mining.BookMiningError, match="citation URI"):
        whole_book.plan_for(mismatched)


def test_chapter_outside_a_declared_chapter_count_is_refused_before_adoption(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    declared = replace(
        request,
        layout=replace(request.layout, expected_chapter_count=1),
        chapter_numbers=(2,),
    )
    runner = BookOrchestrator(tmp_path / "private")

    with pytest.raises(chapter_request.PDFChapterRequestError, match="declared chapter count"):
        runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=declared)

    candidates = runner.root / "book-candidates"
    assert not list(candidates.rglob("*.pdf"))
    assert not list((candidates / "manifests").rglob("*.json"))


def test_undeclared_chapter_count_leaves_it_to_extraction_and_rolls_back(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    """With no declared count the guard cannot settle it, so extraction decides.

    The request is refused only after adoption has run, which is the case the atomic
    ingest exists for: nothing this run wrote may survive the failure.
    """
    pages, request = staged
    candidate = _candidate(pages)
    runner = BookOrchestrator(tmp_path / "private")
    candidates_root = runner.root / "book-candidates"
    undeclared = replace(
        request,
        layout=replace(request.layout, expected_chapter_count=None),
        chapter_numbers=(99,),
    )

    with pytest.raises(pdf.ExtractionError, match="chapter selection"):
        runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=undeclared)

    # The manifest this run published is withdrawn; the shared raw bytes are not.
    assert not list((candidates_root / "manifests").rglob("*.json"))

    good = runner.ingest_candidate(
        candidate.title,
        registry=(candidate,),
        pdf_chapter=replace(request, chapter_numbers=(1,)),
    )
    assert not isinstance(good, SourceUnresolved)
    assert [section.chapter_id for section in good.book.sections] == ["pdf-chapter-0001"]


def test_a_failing_ingest_leaves_a_successful_runs_adoption_intact(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
) -> None:
    """The race Codex described: a second run reuses an adoption and then fails.

    It published nothing, so it owns nothing: the successful run's manifest and raw
    artifact must both survive, and its ref must still resolve afterwards.
    """
    pages, request = staged
    candidate = _candidate(pages)
    runner = BookOrchestrator(tmp_path / "private")
    first = runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=request)
    assert not isinstance(first, SourceUnresolved)
    candidates_root = runner.root / "book-candidates"
    manifest = next((candidates_root / "manifests").rglob("*.json"))
    raw = next(candidates_root.rglob("*.pdf"))

    failing = replace(
        request,
        layout=replace(request.layout, expected_chapter_count=None),
        chapter_numbers=(99,),
    )
    with pytest.raises(pdf.ExtractionError, match="chapter selection"):
        runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=failing)

    assert manifest.is_file()
    assert raw.is_file()
    ref, book = runner.load_candidate_for_analysis(first.analysis_ref_path)
    assert book == first.book
    assert ref.raw_sha256 == candidate.expected_sha256


def test_an_interrupted_ingest_still_withdraws_the_manifest_it_published(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, request = staged
    candidate = _candidate(pages)
    runner = BookOrchestrator(tmp_path / "private")

    def interrupted(*args: object, **kwargs: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(faithful, "extract_candidate", interrupted)

    with pytest.raises(KeyboardInterrupt):
        runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=request)

    candidates_root = runner.root / "book-candidates"
    assert not list((candidates_root / "manifests").rglob("*.json"))


def test_a_corrupted_in_memory_manifest_is_caught_before_commit(
    tmp_path: Path,
    staged: tuple[list[pdf.PageDict], chapter_request.PDFChapterRequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fresh path must validate what it just serialised, not trust it.

    A reloaded manifest would fail these checks, so the in-memory one must too.
    """
    pages, request = staged
    candidate = _candidate(pages)
    runner = BookOrchestrator(tmp_path / "private")
    real = acquisition._adoption_manifest

    def corrupted(cand: acquisition.ReviewedCandidate, data: bytes) -> dict[str, object]:
        manifest = real(cand, data)
        manifest["observed_sha256"] = "0" * 64
        return manifest

    monkeypatch.setattr(acquisition, "_adoption_manifest", corrupted)

    with pytest.raises(acquisition.AcquisitionError, match="provenance mismatch"):
        runner.ingest_candidate(candidate.title, registry=(candidate,), pdf_chapter=request)

    candidates_root = runner.root / "book-candidates"
    assert not list((candidates_root / "manifests").rglob("*.json"))
