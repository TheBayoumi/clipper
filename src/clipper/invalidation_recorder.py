"""The scheduled recorder that makes the invalidation ledger durable.

The approval path reads commit comments, and comments can be deleted. A revoke
written and deleted between two reads is invisible to every reader, so the
authoriser alone cannot make the history durable. This module is the contract for
the job that does: a second job in the same workflow file on main, triggered by
`schedule` every five minutes, with no other trigger.

What the inline job must do, in this order:

1. List every comment on every commit that carries an approval, paginating to the
   end of the collection.
2. Refuse the pass if any listing is incomplete. An unseen page is not evidence
   that nothing later was written, so a short read records nothing and fails.
3. For each commit, compute the invalidations the collection shows, whatever the
   approval's age or current status.
4. Create `refs/clipper-invalidations/<approval_id>` for each, tolerating a ref
   that already exists, and never updating or deleting one.
5. Write a liveness marker with the time of the last successful pass.
6. Fail loudly when the marker is older than the liveness window.

Residual window: five minutes of cron plus whatever delay GitHub adds under load,
which is five to twenty minutes in practice. Only a revoke created and deleted
inside that window is lost. Zero is not reachable inside GitHub Actions: no
workflow trigger fires on comment creation or deletion, so a job can only sample.
A zero window needs a receiver for the commit_comment webhook outside the
repository, which the workflow-file-only constraint excludes.

The owner has not yet answered whether this window is acceptable to him. Until he
does, it is recorded as open and no finding is closed on the strength of it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from clipper import approval, approval_ledger

WINDOW = timedelta(minutes=5)
LIVENESS = timedelta(minutes=60)


class RecorderError(ValueError):
    """The recorder cannot make a trustworthy pass."""


@dataclass(frozen=True)
class Listing:
    """One commit's comment collection as the recorder read it.

    `complete` has no default: a caller that has not established that every page
    was read must not look like one that has.
    """

    commit_sha: str
    comments: Sequence[Mapping[str, object]]
    complete: bool


@dataclass(frozen=True)
class Snapshot:
    """Every listing the pass read, and whether discovery itself finished.

    `discovery_complete` says the repository-wide enumeration finished, so no
    commit that carries an approval was left uninspected. Without it a pass can
    plan nothing at all and still look successful.
    """

    listings: tuple[Listing, ...]
    discovery_complete: bool


def plan(snapshot: Snapshot, *, owner_id: int) -> tuple[str, ...]:
    """The ledger refs this pass must create, sorted.

    Three refusals, all fail-closed: discovery that did not finish, a listing that
    did not finish, and a collection whose approval status cannot be established.
    """
    if not snapshot.discovery_complete:
        raise RecorderError(
            "the repository-wide comment discovery is incomplete; "
            "an uninspected commit is not evidence that it carries no revoke"
        )
    refs: set[str] = set()
    for listing in snapshot.listings:
        if not listing.complete:
            raise RecorderError(
                f"the comment listing for {listing.commit_sha} is incomplete; "
                "an unread page is not evidence that nothing was written"
            )
        observed = approval.observed_invalidations(
            listing.comments, owner_id=owner_id, approved_sha=listing.commit_sha
        )
        if observed.unverifiable:
            raise RecorderError(
                f"the approval evidence for {listing.commit_sha} cannot be established; "
                "an unreadable approval must not look like the absence of a revoke"
            )
        for approval_id in observed.ids:
            refs.add(approval_ledger.ledger_ref(approval_id))
    return tuple(sorted(refs))


def check_liveness(now: datetime, last_success: datetime, *, limit: timedelta = LIVENESS) -> None:
    """Refuse a pass whose predecessor is missing, stale or dated in the future.

    A recorder that stops without saying so is worse than the window it exists to
    narrow, because the ledger then looks complete while nothing is being written.
    """
    if now.tzinfo is None or last_success.tzinfo is None:
        raise RecorderError("the recorder's clocks must carry a timezone")
    if not timedelta(0) < limit <= LIVENESS:
        raise RecorderError("the liveness window is fixed at one hour and cannot be widened")
    if last_success > now:
        raise RecorderError("the recorder's last success is dated in the future")
    if now - last_success > limit:
        raise RecorderError(
            f"the recorder has not completed a pass in {now - last_success}; "
            "the invalidation ledger is stale"
        )
