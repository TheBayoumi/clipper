"""FP-11: a production request authorises a run only with a nonce bound to its head SHA.

The request file on its own authorises nothing. Authorisation needs a nonce
minted for the production-request purpose at the commit that is about to run,
on a ref that is allowed to start production, and it is spent once. The
ceilings are read and validated before the nonce is spent, so a request that
cannot be enforced does not burn its single use. No workflow is wired here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from clipper.budgets import Ceilings, read_ceilings
from clipper.identity_store import (
    Consumption,
    Mint,
    Purpose,
    Repository,
    RunEvidence,
    consume,
)

_COMMIT = re.compile(r"[0-9a-f]{40}")


class RequestError(ValueError):
    """The request cannot authorise a production run."""


@dataclass(frozen=True)
class AuthorizedRequest:
    head: str
    ref: str
    nonce: str
    ceilings: Ceilings
    consumption: Consumption


def authorize_production_request(
    request: Mapping[str, object],
    *,
    head: str,
    ref: str,
    allowed_refs: frozenset[str],
    record: Mint,
    repo: Repository,
    evidence: RunEvidence,
    consuming_run_id: int,
    now: int,
    max_age_seconds: int,
) -> AuthorizedRequest:
    """Authorise one production run at ``head``, or raise.

    ``allowed_refs`` is supplied by the caller: the reviewed entry restricts the
    push trigger to the refs allowed to start production but does not fix that
    set, so this module does not invent one. Raises ``CeilingError`` when the
    request declares no enforceable ceiling, before the nonce is spent.
    """
    if request.get("enabled") is not True:
        raise RequestError("the production request is not enabled")
    if request.get("confirm_production") is not True:
        raise RequestError("the production request is not confirmed")
    nonce = request.get("request_nonce")
    if not isinstance(nonce, str) or not nonce.strip():
        raise RequestError("the request file carries no nonce and authorises nothing")
    if not _COMMIT.fullmatch(head):
        raise RequestError("expected the checked-out head SHA")
    if ref not in allowed_refs:
        raise RequestError(f"{ref} is not allowed to start production")
    if record.purpose is not Purpose.PRODUCTION_REQUEST:
        raise RequestError("the nonce was minted for another purpose")
    if record.head != head:
        raise RequestError(f"the nonce is bound to another commit ({record.head})")
    if record.nonce != nonce:
        raise RequestError("the request nonce does not match the minted nonce")
    ceilings = read_ceilings(request)
    consumption = consume(
        repo,
        evidence,
        record,
        consuming_run_id=consuming_run_id,
        now=now,
        max_age_seconds=max_age_seconds,
    )
    return AuthorizedRequest(
        head=head, ref=ref, nonce=nonce, ceilings=ceilings, consumption=consumption
    )
