"""The durable record of invalidated approvals, kept as git refs.

An approval read from commit comments can be superseded or revoked, and both of
those records are comments: editable and deletable. A stateless reader that
re-reads the collection can therefore see an approval come back to life after
the comment that invalidated it is gone. This ledger is the durable answer. It
is append-only data under `refs/clipper-invalidations/<approval_id>`, written by
the privileged job that already writes the reservation, and consulted before any
authorisation: an approval id found here is refused whatever the comments say.

What it guarantees, and no more: resurrection is closed for every invalidation
the authoriser observed, which is every one it could have acted on. A
supersession or revoke created and deleted entirely between two reads leaves no
trace in the ledger, and no reader of the comment collection can see it either;
that window is covered by two other rules, not by this one: no dispatch can be
authorised from a comment the authoriser never read, and a reservation can only
be consumed once. This module does not claim to close that window.

Refs are never updated or deleted. A deleted ref is a lost guarantee, which is
why the namespace is treated as append-only and a namespace ref that is not a
canonical approval id refuses the evaluation instead of being skipped.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

NAMESPACE = "refs/clipper-invalidations/"

_REF = re.compile(r"refs/clipper-invalidations/([1-9][0-9]{0,19})")


class LedgerError(ValueError):
    """The ledger cannot be read as an authoritative record."""


def ledger_ref(approval_id: str) -> str:
    """The ref the authoriser creates to record an invalidation."""
    if _REF.fullmatch(NAMESPACE + approval_id) is None:
        raise LedgerError("an invalidated approval id must be the canonical numeric id")
    return NAMESPACE + approval_id


def invalidated(refs: Iterable[str]) -> frozenset[str]:
    """Every approval id the ledger records as invalidated.

    A ref outside the namespace is another system's and is ignored. A ref inside
    the namespace that does not carry a canonical approval id refuses the whole
    read, because the ledger can no longer be trusted to name what it recorded.
    """
    found: set[str] = set()
    for ref in refs:
        if not ref.startswith(NAMESPACE):
            continue
        match = _REF.fullmatch(ref)
        if match is None:
            raise LedgerError(f"the ledger carries a ref that is not an approval id: {ref}")
        found.add(match.group(1))
    return frozenset(found)
