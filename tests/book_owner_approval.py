"""GitHub-backed owner approval for the dormant CPU launcher (FP-45)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

REPO = "TheBayoumi/clipper"
OWNER_ID = 107598562
REPO_ID = 1326131305
REF = "refs/heads/review/unified-tts-cleanup"
WORKFLOW = f"{REPO}/.github/workflows/book-modal-cpu-approval.yml@{REF}"
NAMESPACE = "clipper-modal-approval-v1"


class ApprovalRejected(ValueError):
    """Independent approval could not be verified or consumed."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: object, code: int, msg: str, headers: object, newurl: str
    ) -> None:
        return None


def _github(path: str, *, token: str = "", create: dict[str, str] | None = None) -> object:
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None if create is None else json.dumps(create).encode()
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request("https://api.github.com/" + path, data=data, headers=headers)
    try:
        with build_opener(_NoRedirect()).open(request, timeout=4) as response:
            if response.status != (200 if data is None else 201):
                raise ApprovalRejected("GitHub did not confirm approval operation")
            raw = response.read(65537)
            if len(raw) > 65536 or response.headers.get("Link"):
                raise ApprovalRejected("oversized or paginated GitHub approval response")
            return json.loads(raw)
    except (OSError, URLError, ValueError) as exc:
        raise ApprovalRejected("GitHub approval operation failed") from exc


def _unique_members(pairs: Sequence[tuple[str, object]]) -> dict[str, object]:
    unique: dict[str, object] = {}
    for key, value in pairs:
        if key in unique:
            raise ApprovalRejected("duplicate approval JSON field")
        unique[key] = value
    return unique


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ApprovalRejected("invalid GitHub approval object")
    return value


def _sha(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{40}", value):
        raise ApprovalRejected("invalid Git object identity")
    return value


def _signed_by_owner(statement: dict[str, object], signature: str) -> None:
    owner = _object(_github("users/TheBayoumi"))
    if owner.get("id") != OWNER_ID or owner.get("login") != "TheBayoumi":
        raise ApprovalRejected("unexpected GitHub owner account")
    keys = _github("users/TheBayoumi/ssh_signing_keys?per_page=100")
    if not isinstance(keys, list) or not keys:
        raise ApprovalRejected("no GitHub-published owner signing keys")
    allowed = []
    for row in keys:
        key = _object(row).get("key")
        if not isinstance(key, str):
            raise ApprovalRejected("invalid GitHub signing key entry")
        parts = key.split()
        if len(parts) >= 2 and parts[0] == "ssh-ed25519":
            if not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", parts[1]):
                raise ApprovalRejected("malformed GitHub signing key")
            allowed.append(f"owner {parts[0]} {parts[1]}\n")
    if not allowed or not signature.isascii() or len(signature) > 4096:
        raise ApprovalRejected("invalid owner SSH signature or no supported signing key")
    with tempfile.TemporaryDirectory(prefix="clipper-approval-") as directory:
        signers, signed = Path(directory) / "signers", Path(directory) / "statement.sig"
        signers.write_text("".join(allowed), encoding="ascii")
        signed.write_text(signature, encoding="ascii")
        result = subprocess.run(
            [
                "/usr/bin/ssh-keygen",
                "-Y",
                "verify",
                "-f",
                str(signers),
                "-I",
                "owner",
                "-n",
                NAMESPACE,
                "-s",
                str(signed),
            ],
            input=json.dumps(statement, sort_keys=True, separators=(",", ":")).encode(),
            capture_output=True,
            check=False,
            timeout=4,
        )
    if result.returncode:
        raise ApprovalRejected("signature does not match an owner signing key")


def verify_and_consume(
    *,
    head: str,
    digest: str,
    operation: str,
    workspace: str,
    expiry: datetime,
) -> None:
    """Consume before reaching Modal. The execution path has no offline mode."""
    _sha(head)
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ApprovalRejected("invalid approval digest")
    if (
        os.environ.get("GITHUB_ACTIONS") != "true"
        or os.environ.get("GITHUB_REPOSITORY") != REPO
        or os.environ.get("GITHUB_WORKFLOW_REF") != WORKFLOW
        or os.environ.get("GITHUB_REF") != REF
        or os.environ.get("GITHUB_SHA") != head
    ):
        raise ApprovalRejected("unexpected repository, workflow, ref or head")
    repository = _object(_github(f"repos/{REPO}"))
    if repository.get("id") != REPO_ID or repository.get("full_name") != REPO:
        raise ApprovalRejected("unexpected GitHub repository identity")
    root = f"repos/{REPO}/git/"
    tag_ref = f"refs/tags/clipper-approvals/{digest}"
    ref = _object(_github(f"{root}ref/{tag_ref.removeprefix('refs/')}"))
    target = _object(ref.get("object"))
    if ref.get("ref") != tag_ref or target.get("type") != "tag":
        raise ApprovalRejected("approval ref does not name a tag")
    tag_sha = _sha(target.get("sha"))
    tag = _object(_github(f"{root}tags/{tag_sha}"))
    obj = _object(tag.get("object"))
    message = tag.get("message")
    if (
        tag.get("sha") != tag_sha
        or obj.get("type") != "commit"
        or obj.get("sha") != head
        or not isinstance(message, str)
    ):
        raise ApprovalRejected("approval tag does not match source commit")
    envelope = _object(json.loads(message, object_pairs_hook=_unique_members))
    if set(envelope) != {"statement", "signature"}:
        raise ApprovalRejected("invalid approval envelope")
    statement, signature = _object(envelope["statement"]), envelope["signature"]
    approval_id = statement.get("approval_id")
    if not isinstance(approval_id, str) or not re.fullmatch(r"[a-f0-9]{32}", approval_id):
        raise ApprovalRejected("invalid approval ID")
    expected = {
        "version": 1,
        "repo": REPO,
        "workflow": WORKFLOW,
        "ref": REF,
        "sha": head,
        "operation": operation,
        "workspace": workspace,
        "expires_at": expiry.isoformat(),
        "approval_id": approval_id,
        "manifest_sha256": digest,
    }
    if type(statement.get("version")) is not int or statement != expected:
        raise ApprovalRejected("approval statement does not match the launch scope")
    if datetime.now(UTC) >= expiry or not isinstance(signature, str):
        raise ApprovalRejected("approval expired or signature absent")
    _signed_by_owner(statement, signature)
    token = os.environ.get("GITHUB_TOKEN", "")
    # Not proof by itself: GitHub must also accept it at the installation endpoint.
    if not token.startswith("ghs_"):
        raise ApprovalRejected("repository installation token required")
    install = _object(_github("installation/repositories?per_page=2", token=token))
    repositories = install.get("repositories")
    if (
        install.get("total_count") != 1
        or not isinstance(repositories, list)
        or len(repositories) != 1
        or _object(repositories[0]).get("full_name") != REPO
        or _object(repositories[0]).get("id") != REPO_ID
    ):
        raise ApprovalRejected("installation token must be scoped to Clipper only")
    if datetime.now(UTC) >= expiry:
        raise ApprovalRejected("approval expired before consumption")
    marker = f"refs/tags/clipper-consumed/{approval_id}"
    claimed = _object(_github(f"{root}refs", token=token, create={"ref": marker, "sha": tag_sha}))
    obj = _object(claimed.get("object"))
    if claimed.get("ref") != marker or obj.get("sha") != tag_sha or obj.get("type") != "tag":
        raise ApprovalRejected("consumption was not confirmed")
