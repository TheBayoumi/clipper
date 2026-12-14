"""D-01: single-use identifiers backed by atomic, shared Git ref creation.

The injected repository adapter must use create-only refs and obtain evidence
from the independently selected minting run. No workflow is wired here.
"""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Protocol


class Purpose(StrEnum):
    DEPLOY_DISPATCH = "deploy-dispatch"
    CI_CORRELATION = "ci-correlation"
    PRODUCTION_REQUEST = "production-request"


class IdentityError(ValueError):
    """A request cannot be authorised."""


class Repository(Protocol):
    def create_tag(self, head: str, message: str) -> str: ...

    def create_ref(self, ref: str, tag_sha: str) -> None:
        """Create atomically; raise on duplicates or any uncertain result."""
        ...

    def read_ref(self, ref: str) -> str | None: ...

    def read_tag(self, tag_sha: str) -> tuple[str, str]:
        """Return the directly referenced commit and the annotated tag message."""
        ...


@dataclass(frozen=True)
class Mint:
    purpose: Purpose
    digest: str
    head: str
    nonce: str

    @property
    def ref(self) -> str:
        return f"refs/clipper-mints/{self.purpose}/{self.digest}"

    @property
    def consumption_ref(self) -> str:
        return f"refs/clipper-nonces/{self.purpose}/{self.head}/{self.nonce}"

    def message(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


class RunEvidence(Protocol):
    def read_mint(self, run_id: int) -> Mint:
        """Get verified mint evidence from that run, not the consumer's input."""
        ...


@dataclass(frozen=True)
class Consumption:
    mint_ref: str
    mint_tag_sha: str
    consumption_ref: str
    consumption_tag_sha: str


def _check(purpose: Purpose, digest: str, head: str) -> None:
    if not isinstance(purpose, Purpose):
        raise IdentityError("unknown purpose")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise IdentityError("expected a full SHA-256 request digest")
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise IdentityError("expected a full source commit SHA")


def mint(
    repo: Repository, purpose: Purpose, digest: str, head: str, *, run_id: int, now: int
) -> Mint:
    _check(purpose, digest, head)
    if run_id < 1 or now < 1:
        raise IdentityError("expected a minting run ID and Unix timestamp")
    result = Mint(purpose, digest, head, f"{run_id}.{now}.{secrets.token_hex(16)}")
    tag = repo.create_tag(head, result.message())
    repo.create_ref(result.ref, tag)
    return result


def consume(
    repo: Repository,
    evidence: RunEvidence,
    expected: Mint,
    *,
    consuming_run_id: int,
    now: int,
    max_age_seconds: int,
) -> Consumption:
    _check(expected.purpose, expected.digest, expected.head)
    parsed = re.fullmatch(r"([1-9][0-9]{0,19})\.([1-9][0-9]{0,11})\.[0-9a-f]{32}", expected.nonce)
    if parsed is None:
        raise IdentityError("invalid nonce format")
    if evidence.read_mint(int(parsed[1])) != expected:
        raise IdentityError("nonce does not match minting run evidence")
    if not 0 <= now - int(parsed[2]) <= max_age_seconds or max_age_seconds < 1:
        raise IdentityError("nonce expired or timestamp is in the future")
    mint_tag = repo.read_ref(expected.ref)
    if mint_tag is None or repo.read_tag(mint_tag) != (expected.head, expected.message()):
        raise IdentityError("nonce does not match the winning mint")
    if consuming_run_id < 1:
        raise IdentityError("expected a consuming run ID")
    tag = repo.create_tag(
        expected.head,
        json.dumps({"mint": mint_tag, "nonce": expected.nonce, "run_id": consuming_run_id}),
    )
    repo.create_ref(expected.consumption_ref, tag)
    return Consumption(expected.ref, mint_tag, expected.consumption_ref, tag)


def verify_recorded_consumption(repo: Repository, record: Consumption) -> None:
    """Audit against evidence retained outside the live ref lookup."""
    if repo.read_ref(record.mint_ref) != record.mint_tag_sha:
        raise IdentityError("recorded mint ref changed or disappeared")
    if repo.read_ref(record.consumption_ref) != record.consumption_tag_sha:
        raise IdentityError("recorded consumption ref changed or disappeared")
