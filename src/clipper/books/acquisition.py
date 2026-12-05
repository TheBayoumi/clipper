"""Reviewed Archive candidate discovery and bounded anonymous HTTPS acquisition.

The registry identifies candidates, not copyright permission or publisher authenticity.
Network I/O is isolated in ArchiveHTTPTransport; tests supply recorded responses.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import socket
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from clipper.stage_contracts import content_fingerprint

from .contracts import BookSource, SourceUnresolved, private_pdf_source

REGISTRY = Path("niches/book-source-candidates-v1.json")
REGISTRY_SCHEMA = "clipper-reviewed-book-candidates-v1"
MAX_METADATA_BYTES = 2_000_000
MAX_ASSET_BYTES = 12_000_000
ACQUISITION_SCHEMA = "clipper-book-acquisition-v1"
ARCHIVE_FETCH = "archive_fetch"
LOCAL_ARTIFACT_ADOPTION = "local_artifact_adoption"
_HEX = re.compile(r"^[0-9a-f]{64}$")
_CDN = re.compile(r"^(?:ia[0-9]{2,7}\.(?:us|eu)|dn[0-9]{6}\.ca)\.archive\.org$")


class AcquisitionError(ValueError):
    """An unsupported, changed, restricted, or unsafe candidate fails closed."""


@dataclass(frozen=True, slots=True)
class ReviewedCandidate:
    book_id: str
    title: str
    author: str
    record_url: str
    filename: str
    format: str
    expected_bytes: int
    expected_sha256: str
    isbn: str
    edition_identity: str
    title_aliases: tuple[str, ...]
    exclusions: tuple[dict[str, Any], ...]
    expected_pages: int | None = None

    @property
    def fingerprint(self) -> str:
        return content_fingerprint(asdict(self))


@dataclass(frozen=True, slots=True)
class HTTPResult:
    requested_url: str
    final_url: str
    status: int
    content_type: str
    body: bytes


class BookTransport(Protocol):
    def get(self, url: str, *, limit: int) -> HTTPResult: ...


@dataclass(frozen=True, slots=True)
class AcquiredBook:
    """One immutable raw artifact, however it reached the private store.

    Archive acquisitions record a metadata digest, an asset URL and an HTTP status.
    A locally adopted artifact records none of those, because no request happened;
    its identity is the pinned hash and its provenance is the reviewed record URL.
    """

    source: BookSource
    candidate: ReviewedCandidate
    record_url: str
    asset_url: str | None
    fetched_at: str | None
    http_status: int | None
    raw_path: Path
    observed_bytes: int
    observed_sha256: str
    metadata_sha256: str | None
    cache_hit: bool
    warnings: tuple[str, ...]
    acquisition_method: str = ARCHIVE_FETCH

    @property
    def fingerprint(self) -> str:
        return content_fingerprint(
            {
                "candidate": asdict(self.candidate),
                "record_url": self.record_url,
                "source_kind": self.source.source_kind,
                "authorization_status": self.source.authorization_status,
                "metadata_sha256": self.metadata_sha256,
                "observed_bytes": self.observed_bytes,
                "observed_sha256": self.observed_sha256,
            }
        )


def _norm(value: str) -> str:
    return " ".join(value.casefold().split()).strip(" ,.;:")


def load_registry(path: Path = REGISTRY) -> tuple[ReviewedCandidate, ...]:
    try:
        payload: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AcquisitionError(f"reviewed source registry unreadable: {path}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != REGISTRY_SCHEMA:
        raise AcquisitionError("unknown reviewed source registry schema")
    books = payload.get("books")
    if not isinstance(books, list) or not books:
        raise AcquisitionError("reviewed source registry has no candidates")
    output: list[ReviewedCandidate] = []
    keys: set[tuple[str, str, str]] = set()
    for row in books:
        if not isinstance(row, dict):
            raise AcquisitionError("invalid reviewed candidate record")
        if not isinstance(row.get("title_aliases"), list) or not isinstance(
            row.get("exclusions"), list
        ):
            raise AcquisitionError("reviewed candidate aliases/exclusions must be arrays")
        try:
            candidate = ReviewedCandidate(
                **{
                    **row,
                    "title_aliases": tuple(row["title_aliases"]),
                    "exclusions": tuple(row["exclusions"]),
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise AcquisitionError("incomplete reviewed candidate record") from exc
        identity = (candidate.book_id, candidate.edition_identity, candidate.filename)
        expected_record = re.fullmatch(
            r"https://archive\.org/metadata/[a-zA-Z0-9_.-]+", candidate.record_url
        )
        if (
            identity in keys
            or not expected_record
            or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", candidate.book_id)
            or not all(
                isinstance(v, str) and v.strip()
                for v in (candidate.title, candidate.author, candidate.isbn)
            )
            or not isinstance(candidate.expected_bytes, int)
            or not 0 < candidate.expected_bytes <= MAX_ASSET_BYTES
            or not _HEX.fullmatch(candidate.expected_sha256)
            or candidate.format not in {"epub", "pdf"}
            or Path(candidate.filename).name != candidate.filename
            or "/" in candidate.filename
            or "\\" in candidate.filename
            or candidate.filename in {".", ".."}
            or not isinstance(candidate.title_aliases, tuple)
            or any(not isinstance(alias, str) for alias in candidate.title_aliases)
        ):
            raise AcquisitionError(f"invalid or duplicate reviewed candidate: {identity}")
        keys.add(identity)
        output.append(candidate)
    return tuple(output)


def discover(
    title: str,
    candidates: tuple[ReviewedCandidate, ...],
    *,
    author: str | None = None,
    edition: str | None = None,
) -> ReviewedCandidate | SourceUnresolved:
    matches = [
        item
        for item in candidates
        if _norm(title) in {_norm(item.title), *(_norm(x) for x in item.title_aliases)}
        and (author is None or _norm(author) == _norm(item.author))
        and (edition is None or edition == item.edition_identity)
    ]
    if len(matches) > 1:
        options = "; ".join(f"{x.title} / {x.author} / {x.edition_identity}" for x in matches)
        return SourceUnresolved(
            title, author or "", "select one reviewed author/edition", f"ambiguous: {options}"
        )
    if not matches:
        return SourceUnresolved(
            title,
            author or "",
            "review an exact source candidate or specify supported edition",
            "no exact reviewed registry match; no fuzzy or restricted-source fallback",
        )
    return matches[0]


def _validate_url(url: str, *, redirect: bool = False) -> str:
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    valid_host = host in {"archive.org", "www.archive.org"} or (
        redirect and bool(_CDN.fullmatch(host))
    )
    if (
        parts.scheme != "https"
        or not valid_host
        or parts.port not in {None, 443}
        or parts.username is not None
        or parts.password is not None
        or parts.fragment
        or "\\" in url
        or any(part in {".", ".."} for part in urllib.parse.unquote(parts.path).split("/"))
    ):
        raise AcquisitionError(f"unsafe Archive HTTPS URL or redirect host: {host}")
    return host


def _check_public_dns(host: str) -> None:
    try:
        records = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except OSError as exc:
        raise AcquisitionError(f"cannot resolve Archive host: {host}") from exc
    if not records or any(not ipaddress.ip_address(record[4][0]).is_global for record in records):
        raise AcquisitionError(f"Archive host resolves to unsafe/private address: {host}")


class _StrictRedirect(urllib.request.HTTPRedirectHandler):
    max_redirections = 3
    max_repeats = 1

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        host = _validate_url(newurl, redirect=True)
        _check_public_dns(host)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class ArchiveHTTPTransport:
    """Opt-in real transport; redirect and DNS policies are rechecked per hop."""

    def get(self, url: str, *, limit: int) -> HTTPResult:
        host = _validate_url(url)
        _check_public_dns(host)
        request = urllib.request.Request(  # noqa: S310 - host and scheme validated
            url, headers={"User-Agent": "ClipperBookIngest/1"}
        )
        opener = urllib.request.build_opener(_StrictRedirect())
        try:
            with opener.open(request, timeout=20) as response:
                final = response.geturl()
                _validate_url(final, redirect=True)
                status = int(response.status)
                kind = response.headers.get("Content-Type", "").split(";")[0].lower()
                length = response.headers.get("Content-Length")
                if length is not None and int(length) > limit:
                    raise AcquisitionError("Archive Content-Length exceeds bounded file limit")
                data: bytes = response.read(limit + 1)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            raise AcquisitionError(f"Archive HTTP transport failed: {exc}") from exc
        if len(data) > limit:
            raise AcquisitionError(f"Archive response exceeds {limit}-byte limit")
        return HTTPResult(url, final, status, kind, data)


def _response(result: HTTPResult, *, limit: int, kind: str) -> None:
    _validate_url(result.requested_url)
    _validate_url(result.final_url, redirect=True)
    if result.status != 200:
        raise AcquisitionError(f"Archive {kind} HTTP status {result.status}; no retry/fallback")
    if len(result.body) > limit:
        raise AcquisitionError(f"Archive {kind} response exceeds {limit}-byte limit")
    if "html" in result.content_type or result.body[:64].lstrip().lower().startswith(
        (b"<!doctype html", b"<html")
    ):
        raise AcquisitionError(f"Archive {kind} returned HTML rather than expected data")


def _private_directory(path: Path, *, private_root: Path | None = None) -> None:
    """Tighten owned directory chains without chmodding unrelated shared parents."""
    if private_root is None:
        # An explicitly supplied output path owns its final directory and any
        # missing parents, but not existing shared ancestors such as /tmp.
        missing: list[Path] = []
        current = path
        while not current.exists():
            if current.is_symlink():
                raise AcquisitionError("private artifact directory is a symlink")
            missing.append(current)
            current = current.parent
        if current.is_symlink():
            raise AcquisitionError("private artifact directory is a symlink")
        for directory in reversed(missing):
            directory.mkdir(mode=0o700)
            os.chmod(directory, 0o700)
        os.chmod(path, 0o700)
        return

    try:
        relative = path.relative_to(private_root)
    except ValueError as exc:
        raise AcquisitionError("private artifact parent outside owned root") from exc
    if ".." in relative.parts:
        raise AcquisitionError("private artifact parent escapes owned root")
    directories = (
        private_root,
        *(
            private_root.joinpath(*relative.parts[:index])
            for index in range(1, len(relative.parts) + 1)
        ),
    )
    for index, directory in enumerate(directories):
        if directory.is_symlink():
            raise AcquisitionError("private artifact directory is a symlink")
        directory.mkdir(parents=index == 0, exist_ok=True, mode=0o700)
        os.chmod(directory, 0o700)


def _read_bounded_file(path: Path, budget: int) -> bytes:
    """Read at most budget raw bytes; a short read is not necessarily EOF."""
    payload = bytearray()
    with path.open("rb", buffering=0) as handle:
        while len(payload) < budget:
            chunk = handle.read(budget - len(payload))
            if not chunk:
                break
            payload.extend(chunk)
    return bytes(payload)


def _matches_immutable_bytes(path: Path, data: bytes) -> bool:
    """Compare exact bytes, including EOF, without trusting destination size."""
    return _read_bounded_file(path, len(data) + 1) == data


def _adoption_manifest(candidate: ReviewedCandidate, data: bytes) -> dict[str, object]:
    """The adoption manifest for these exact bytes, before it is published."""
    source = private_pdf_source(
        title=candidate.title,
        author=candidate.author,
        edition_identity=candidate.edition_identity,
        content_sha256=candidate.expected_sha256,
    )
    return {
        "schema": ACQUISITION_SCHEMA,
        "acquisition_method": LOCAL_ARTIFACT_ADOPTION,
        "candidate_fingerprint": candidate.fingerprint,
        "record_url": candidate.record_url,
        "asset_url": None,
        "asset_requested_url": None,
        "http_status": None,
        "fetched_at": None,
        "metadata_sha256": None,
        "adopted_at": datetime.now(UTC).isoformat(),
        "observed_bytes": len(data),
        "observed_sha256": candidate.expected_sha256,
        "source": asdict(source),
        "authorization_status": "unverified",
        "edition_authenticated": False,
        "warnings": [
            "local artifact adoption: owner-supplied bytes, no network fetch performed",
            "community-uploaded candidate; publisher authenticity and permissions unverified",
        ],
    }


def _verify_adoption_manifest(
    saved: dict[str, object],
    candidate: ReviewedCandidate,
    raw_path: Path,
) -> AcquiredBook:
    """One validator for both a fresh in-memory manifest and a reloaded one."""
    if saved.get("schema") != ACQUISITION_SCHEMA:
        raise AcquisitionError("adopted artifact manifest schema mismatch")
    if saved.get("acquisition_method") != LOCAL_ARTIFACT_ADOPTION:
        raise AcquisitionError("candidate manifest is not a local artifact adoption")
    if (
        saved.get("candidate_fingerprint") != candidate.fingerprint
        or saved.get("record_url") != candidate.record_url
        or saved.get("observed_sha256") != candidate.expected_sha256
        or saved.get("observed_bytes") != candidate.expected_bytes
        or saved.get("http_status") is not None
        or saved.get("asset_url") is not None
        or saved.get("asset_requested_url") is not None
        or saved.get("metadata_sha256") is not None
        or saved.get("fetched_at") is not None
        or saved.get("authorization_status") != "unverified"
        or saved.get("edition_authenticated") is not False
        or not isinstance(saved.get("adopted_at"), str)
    ):
        raise AcquisitionError("adopted artifact manifest provenance mismatch")
    source_record = saved.get("source")
    if not isinstance(source_record, dict):
        raise AcquisitionError("adopted artifact source identity mismatch")
    source = BookSource(**source_record)
    if source != private_pdf_source(
        title=candidate.title,
        author=candidate.author,
        edition_identity=candidate.edition_identity,
        content_sha256=candidate.expected_sha256,
    ):
        raise AcquisitionError("adopted artifact source identity mismatch")
    warnings = saved.get("warnings")
    if not isinstance(warnings, list) or any(not isinstance(x, str) for x in warnings):
        raise AcquisitionError("adopted artifact warnings malformed")
    data = _read_bounded_file(raw_path, candidate.expected_bytes + 1)
    if len(data) != candidate.expected_bytes or (
        hashlib.sha256(data).hexdigest() != candidate.expected_sha256
    ):
        raise AcquisitionError("adopted raw artifact changed; review required")
    return AcquiredBook(
        source,
        candidate,
        candidate.record_url,
        None,
        None,
        None,
        raw_path,
        len(data),
        candidate.expected_sha256,
        None,
        True,
        tuple(warnings),
        LOCAL_ARTIFACT_ADOPTION,
    )


def _private_write(path: Path, data: bytes, *, private_root: Path | None = None) -> bool:
    """Publish complete immutable bytes with an exclusive atomic link, never replace.

    Returns True only when this call created the file, which is the only honest
    ownership signal: an existing identical file belongs to whoever linked it first.
    """
    _private_directory(path.parent, private_root=private_root)
    if path.is_symlink():
        raise AcquisitionError("private artifact path is a symlink")
    if path.exists():
        os.chmod(path, 0o600)
        if not _matches_immutable_bytes(path, data):
            raise AcquisitionError(f"immutable artifact conflicts with recorded bytes: {path.name}")
        return False
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    created = False
    try:
        try:
            os.link(temporary, path)
            created = True
        except FileExistsError as exc:
            if path.is_symlink() or not _matches_immutable_bytes(path, data):
                raise AcquisitionError(
                    f"immutable artifact conflicts with recorded bytes: {path.name}"
                ) from exc
        os.chmod(path, 0o600)
    finally:
        temporary.unlink(missing_ok=True)
    return created


def _private_stage(path: Path, data: bytes, *, private_root: Path | None = None) -> Path:
    """Write bytes to a uniquely named sibling temp file; the caller renames it into place.

    The name is unique to this call, so ownership is structural: a failed run may
    unlink only its own staged file, and nothing else can hold that name.
    """
    _private_directory(path.parent, private_root=private_root)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, prefix=f".{path.name}.", suffix=".staged"
    ) as handle:
        staged = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
    os.chmod(staged, 0o600)
    return staged


def _read_pinned_artifact(candidate: ReviewedCandidate, artifact_path: Path) -> bytes:
    """Read one local artifact, verified against the pinned edition before any use."""
    if artifact_path.is_symlink() or not artifact_path.is_file():
        raise AcquisitionError("local artifact path is not a regular file")
    data = _read_bounded_file(artifact_path, MAX_ASSET_BYTES + 1)
    if len(data) > MAX_ASSET_BYTES:
        raise AcquisitionError("local artifact exceeds the bounded asset size")
    if len(data) != candidate.expected_bytes or (
        hashlib.sha256(data).hexdigest() != candidate.expected_sha256
    ):
        raise AcquisitionError(
            "local artifact bytes/hash differ from the pinned reviewed edition: "
            f"expected {candidate.expected_bytes}/{candidate.expected_sha256}, "
            f"observed {len(data)}/{hashlib.sha256(data).hexdigest()}"
        )
    if not data.startswith(b"%PDF-"):
        raise AcquisitionError("local artifact is not the declared PDF format")
    return data


class ArchiveAcquirer:
    """Immutable first acquisition plus explicit, separately recorded refresh checks."""

    def __init__(self, root: Path, transport: BookTransport | None = None) -> None:
        self.root = root
        self.transport = transport if transport is not None else ArchiveHTTPTransport()

    def _paths(self, candidate: ReviewedCandidate) -> tuple[Path, Path]:
        key = candidate.fingerprint
        return (
            self.root / "manifests" / f"{key}.json",
            self.root
            / "raw"
            / candidate.expected_sha256[:2]
            / f"{candidate.expected_sha256}.{candidate.format}",
        )

    def _cached(self, candidate: ReviewedCandidate) -> AcquiredBook:
        manifest_path, raw_path = self._paths(candidate)
        if not manifest_path.is_file() or not raw_path.is_file():
            raise AcquisitionError("offline candidate cache is absent; no network allowed")
        try:
            saved: object = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(saved, dict) or saved.get("schema") != ACQUISITION_SCHEMA:
                raise AcquisitionError("offline acquisition manifest schema mismatch")
            if saved.get("acquisition_method") == LOCAL_ARTIFACT_ADOPTION:
                raise AcquisitionError(
                    "candidate raw artifact was adopted from local bytes; "
                    "no Archive acquisition exists to reuse"
                )
            if saved.get("candidate_fingerprint") != candidate.fingerprint:
                raise AcquisitionError("offline acquisition manifest identity mismatch")
            data = raw_path.read_bytes()
            if len(data) != candidate.expected_bytes or (
                hashlib.sha256(data).hexdigest() != candidate.expected_sha256
            ):
                raise AcquisitionError("offline candidate raw artifact changed; review required")
            source = BookSource(**saved["source"])
            if (
                saved.get("record_url") != candidate.record_url
                or saved.get("observed_sha256") != candidate.expected_sha256
                or saved.get("observed_bytes") != candidate.expected_bytes
                or saved.get("http_status") != 200
                or source.source_kind != "archive_candidate"
                or source.content_sha256 != candidate.expected_sha256
                or source.authorization_status != "unverified"
                or source.edition_identity != candidate.edition_identity
                or source.title != candidate.title
                or source.author != candidate.author
                or source.source_uri != saved.get("asset_url")
                or not isinstance(saved.get("metadata_sha256"), str)
                or not _HEX.fullmatch(saved["metadata_sha256"])
            ):
                raise AcquisitionError("offline acquisition manifest provenance mismatch")
            _validate_url(saved["asset_url"], redirect=True)
            return AcquiredBook(
                source,
                candidate,
                saved["record_url"],
                saved["asset_url"],
                saved["fetched_at"],
                saved["http_status"],
                raw_path,
                len(data),
                candidate.expected_sha256,
                saved["metadata_sha256"],
                True,
                tuple(saved["warnings"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, AcquisitionError):
                raise
            raise AcquisitionError("offline acquisition manifest malformed") from exc

    def adopt_local_pdf_artifact(
        self,
        candidate: ReviewedCandidate,
        artifact_path: Path,
    ) -> AcquiredBook:
        """Adopt already-present pinned bytes as the immutable raw artifact.

        Nothing is fetched. The identity of the bytes is their hash; ``record_url``
        records the reviewed provenance without claiming a request, so the manifest
        keeps ``http_status``, ``metadata_sha256`` and ``asset_url`` empty rather
        than inventing a response that never happened.
        """
        acquired, staged = self.adopt_local_pdf_artifact_staged(candidate, artifact_path)
        if staged is not None:
            os.replace(staged, self._paths(candidate)[0])
        return acquired

    def adopt_local_pdf_artifact_staged(
        self,
        candidate: ReviewedCandidate,
        artifact_path: Path,
    ) -> tuple[AcquiredBook, Path | None]:
        """Adopt bytes, returning the AcquiredBook and a staged manifest to commit.

        The manifest is written to a uniquely named sibling and renamed into place by
        the caller only after the whole ingest succeeds, so a failed ingest publishes
        nothing and owns nothing but its own staged file. Raw bytes are content
        addressed and shared, so they are written once and never withdrawn.
        """
        if candidate.format != "pdf":
            raise AcquisitionError("local artifact adoption requires a pinned PDF candidate")
        manifest_path, raw_path = self._paths(candidate)
        # The supplied file is verified even when the artifact is already adopted, so
        # a different file can never be silently replaced by the recorded bytes.
        data = _read_pinned_artifact(candidate, artifact_path)
        if manifest_path.is_file():
            return self._adopted(candidate), None
        _private_write(raw_path, data, private_root=self.root)
        manifest = _adoption_manifest(candidate, data)
        # The fresh path validates exactly what a reloaded manifest would have to pass.
        acquired = _verify_adoption_manifest(manifest, candidate, raw_path)
        staged = _private_stage(
            manifest_path,
            (json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode(),
            private_root=self.root,
        )
        return acquired, staged

    def _adopted(self, candidate: ReviewedCandidate) -> AcquiredBook:
        """Re-verify an adopted artifact and its manifest; never upgrade provenance."""
        manifest_path, raw_path = self._paths(candidate)
        try:
            saved: object = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(saved, dict):
                raise AcquisitionError("adopted artifact manifest schema mismatch")
            return _verify_adoption_manifest(saved, candidate, raw_path)
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, AcquisitionError):
                raise
            raise AcquisitionError("adopted artifact manifest malformed") from exc

    def acquire(
        self,
        candidate: ReviewedCandidate,
        *,
        offline: bool = False,
        refresh: bool = False,
    ) -> AcquiredBook:
        if offline and refresh:
            raise AcquisitionError("--offline and --refresh are mutually exclusive")
        manifest_path, raw_path = self._paths(candidate)
        if offline or (manifest_path.is_file() and not refresh):
            return self._cached(candidate)
        key = candidate.fingerprint
        try:
            metadata = self.transport.get(candidate.record_url, limit=MAX_METADATA_BYTES)
            _response(metadata, limit=MAX_METADATA_BYTES, kind="metadata")
            if "json" not in metadata.content_type:
                raise AcquisitionError("Archive metadata is not JSON")
            record: object = json.loads(metadata.body)
            if not isinstance(record, dict):
                raise AcquisitionError("Archive metadata object malformed")
            if record.get("is_dark") or record.get("is_restricted"):
                raise AcquisitionError("Archive item is restricted or unavailable")
            details = record.get("metadata")
            if not isinstance(details, dict):
                raise AcquisitionError("Archive metadata edition record is malformed")
            identifier = candidate.record_url.rsplit("/", 1)[-1]
            if details.get("is_restricted"):
                raise AcquisitionError("Archive record is restricted")
            if details.get("identifier") not in (None, identifier):
                raise AcquisitionError("Archive record identifier mismatch")
            files = record.get("files")
            if not isinstance(files, list):
                raise AcquisitionError("Archive file listing missing")
            matches = [
                x for x in files if isinstance(x, dict) and x.get("name") == candidate.filename
            ]
            if len(matches) != 1:
                raise AcquisitionError(
                    f"Archive selected asset missing or ambiguous: {candidate.filename}; "
                    f"matches={len(matches)}"
                )
            entry = matches[0]
            if entry.get("private") in (True, "true", "1") or entry.get("no_download"):
                raise AcquisitionError("Archive selected asset is private or restricted")
            if str(entry.get("size")) != str(candidate.expected_bytes):
                raise AcquisitionError(
                    f"Archive selected asset size changed: expected {candidate.expected_bytes}, "
                    f"listed {entry.get('size')}"
                )
            asset_url = f"https://archive.org/download/{identifier}/" + urllib.parse.quote(
                entry["name"], safe=""
            )
            download = self.transport.get(asset_url, limit=MAX_ASSET_BYTES)
            _response(download, limit=MAX_ASSET_BYTES, kind="asset")
            magic = b"PK\x03\x04" if candidate.format == "epub" else b"%PDF-"
            if not download.body.startswith(magic):
                raise AcquisitionError("downloaded candidate is not the declared EPUB/PDF format")
            actual_bytes = len(download.body)
            actual_hash = hashlib.sha256(download.body).hexdigest()
            if actual_bytes != candidate.expected_bytes or actual_hash != candidate.expected_sha256:
                raise AcquisitionError(
                    "selected candidate bytes/hash changed: "
                    f"expected {candidate.expected_bytes}/{candidate.expected_sha256}, "
                    f"observed {actual_bytes}/{actual_hash}"
                )
            timestamp = datetime.now(UTC).isoformat()
            metadata_digest = hashlib.sha256(metadata.body).hexdigest()
            source = BookSource(
                candidate.title,
                candidate.author,
                candidate.edition_identity,
                download.final_url,
                "archive_candidate",
                "reviewed_registry",
                timestamp,
                actual_hash,
                candidate.format,
            )
            warnings = (
                "community-uploaded candidate; publisher authenticity and permissions unverified",
            )
            manifest = {
                "schema": ACQUISITION_SCHEMA,
                "candidate_fingerprint": key,
                "record_url": candidate.record_url,
                "asset_url": download.final_url,
                "asset_requested_url": asset_url,
                "http_status": download.status,
                "fetched_at": timestamp,
                "metadata_sha256": metadata_digest,
                "observed_bytes": actual_bytes,
                "observed_sha256": actual_hash,
                "source": asdict(source),
                "authorization_status": "unverified",
                "edition_authenticated": False,
                "warnings": list(warnings),
            }
            _private_write(raw_path, download.body, private_root=self.root)
            if not manifest_path.is_file():
                try:
                    _private_write(
                        manifest_path,
                        (
                            json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2)
                            + "\n"
                        ).encode(),
                        private_root=self.root,
                    )
                except AcquisitionError:
                    # A concurrent identical fetch may have committed its own first timestamp.
                    if not manifest_path.is_file():
                        raise
            canonical = self._cached(candidate)
            if canonical.metadata_sha256 != metadata_digest:
                raise AcquisitionError(
                    "Archive metadata changed relative to immutable acquisition; review required"
                )
            if refresh or canonical.fetched_at != timestamp:
                event = {
                    "schema": "clipper-book-acquisition-refresh-v1",
                    "candidate_fingerprint": key,
                    "fetched_at": timestamp,
                    "record_url": metadata.final_url,
                    "asset_requested_url": asset_url,
                    "asset_url": download.final_url,
                    "metadata_sha256": metadata_digest,
                    "observed_bytes": actual_bytes,
                    "observed_sha256": actual_hash,
                    "http_status": download.status,
                }
                event_bytes = (
                    json.dumps(event, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
                ).encode()
                event_key = hashlib.sha256(event_bytes).hexdigest()
                _private_write(
                    self.root / "events" / key / f"{event_key}.json",
                    event_bytes,
                    private_root=self.root,
                )
            return AcquiredBook(
                canonical.source,
                candidate,
                canonical.record_url,
                canonical.asset_url,
                canonical.fetched_at,
                canonical.http_status,
                raw_path,
                actual_bytes,
                actual_hash,
                canonical.metadata_sha256,
                False,
                canonical.warnings,
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            report = (
                json.dumps(
                    {
                        "candidate": candidate.book_id,
                        "expected_sha256": candidate.expected_sha256,
                        "error_type": type(exc).__name__,
                        "reason": str(exc),
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode()
            incident = hashlib.sha256(report).hexdigest()
            _private_write(
                self.root / "errors" / f"{key}-{incident}.json",
                report,
                private_root=self.root,
            )
            if isinstance(exc, AcquisitionError):
                raise
            raise AcquisitionError(f"Archive candidate metadata/acquisition failed: {exc}") from exc
