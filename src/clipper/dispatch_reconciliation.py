"""Matching an uncertain dispatch against the runs that actually exist.

An uncertain dispatch is not a failure: the request may have created a run whose
response was lost. Reconciliation answers one question, which run is this dispatch,
and it answers it only from the pre-dispatch identity published before the dispatch
request. Nothing here looks at run timing, branch or title, because none of those is
evidence about which dispatch a run came from.

The identity is immutable and carries no post-dispatch field, which is what makes it
usable before a run exists.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_COMMIT = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_APPROVAL_ID = re.compile(r"[1-9][0-9]{0,19}")
_NONCE = re.compile(r"[0-9a-f]{32}")
_RESERVATION = re.compile(r"refs/clipper-mints/production-request/([1-9][0-9]{0,19})")

FIELDS = ("approval_id", "approved_sha", "request_sha256", "reservation_ref", "mint_nonce")


class ReconciliationError(ValueError):
    """The dispatch cannot be reconciled from the evidence available."""


@dataclass(frozen=True)
class PreDispatchIdentity:
    approval_id: str
    approved_sha: str
    request_sha256: str
    reservation_ref: str
    mint_nonce: str

    def __post_init__(self) -> None:
        if _APPROVAL_ID.fullmatch(self.approval_id) is None:
            raise ReconciliationError("the approval id is not canonical")
        if _COMMIT.fullmatch(self.approved_sha) is None:
            raise ReconciliationError("the approved commit is not a full SHA")
        if _DIGEST.fullmatch(self.request_sha256) is None:
            raise ReconciliationError("the request digest is not a SHA-256")
        match = _RESERVATION.fullmatch(self.reservation_ref)
        if match is None or match.group(1) != self.approval_id:
            raise ReconciliationError("the reservation ref does not belong to this approval")
        if _NONCE.fullmatch(self.mint_nonce) is None:
            raise ReconciliationError("the mint nonce is not 32 lowercase hex characters")


def matches(identity: PreDispatchIdentity, candidate: Mapping[str, object]) -> bool:
    """Whether a candidate run reproduces the whole pre-dispatch identity."""
    return all(candidate.get(name) == getattr(identity, name) for name in FIELDS)


def reconcile(identity: PreDispatchIdentity, candidates: Iterable[Mapping[str, object]]) -> str:
    """The run this dispatch produced, or a refusal.

    Exactly one match reconciles. None means the dispatch did not create a run, which
    is uncertain rather than absent. More than one means the identity is not unique,
    which refuses instead of picking one.
    """
    matched: list[int] = []
    for candidate in candidates:
        if matches(identity, candidate):
            run_id = candidate.get("id")
            if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id < 1:
                raise ReconciliationError("a matched run carries no numeric id")
            matched.append(run_id)
    if len(matched) > 1:
        raise ReconciliationError(f"{len(matched)} runs match this dispatch identity")
    if not matched:
        raise ReconciliationError(
            "no run matches this dispatch identity; the dispatch is uncertain"
        )
    return f"run {matched[0]}"
