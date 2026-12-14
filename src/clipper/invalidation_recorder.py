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

The owner accepted this window in writing on 2026-12-14, together with the
sixty-minute liveness window and the non-atomic interval between the last
approval re-read and the reservation write. It is a decided residual risk, not an
open question, and no finding stays open on its account.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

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

    discovered_commits: frozenset[str]
    discovered_commits: frozenset[str]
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
    inspected = [listing.commit_sha for listing in snapshot.listings]
    if len(inspected) != len(set(inspected)):
        raise RecorderError("a commit was listed twice in one snapshot")
    if frozenset(inspected) != snapshot.discovered_commits:
        missing = sorted(snapshot.discovered_commits - frozenset(inspected))
        extra = sorted(frozenset(inspected) - snapshot.discovered_commits)
        raise RecorderError(
            "the inspected commits do not match the discovered commits; "
            f"missing {missing}, unexpected {extra}"
        )
    inspected = [listing.commit_sha for listing in snapshot.listings]
    if len(inspected) != len(set(inspected)):
        raise RecorderError("a commit was listed twice in one snapshot")
    if frozenset(inspected) != snapshot.discovered_commits:
        missing = sorted(snapshot.discovered_commits - frozenset(inspected))
        extra = sorted(frozenset(inspected) - snapshot.discovered_commits)
        raise RecorderError(
            "the inspected commits do not match the discovered commits; "
            f"missing {missing}, unexpected {extra}"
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

    Accepted residual risk (owner, 2026-12-14, explicitly): the marker may be up
    to one hour old before authorisation refuses, so a recorder that stopped
    inside that hour still looks live. The owner accepted that window in writing;
    it is not an open question.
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


# Coverage, which is a different question from availability. The liveness marker
# says the recorder is running now. A gap record says there was a stretch during
# which it was not, and an approval that predates the newest recovery cannot be
# trusted however healthy the recorder looks today.

GAP_NAMESPACE = "refs/clipper-invalidation-gaps/"
_GAP = re.compile(r"refs/clipper-invalidation-gaps/(bootstrap-)?([0-9]{1,12})(?:-([0-9]{1,12}))?")


def gap_ref(last_success: datetime, recovered_at: datetime) -> str:
    """The immutable record of one outage, naming both ends of it."""
    if last_success.tzinfo is None or recovered_at.tzinfo is None:
        raise RecorderError("a gap record needs timezone-aware timestamps")
    if recovered_at <= last_success:
        raise RecorderError("a gap record must recover after it began")
    return f"{GAP_NAMESPACE}{int(last_success.timestamp())}-{int(recovered_at.timestamp())}"


def bootstrap_ref(at: datetime) -> str:
    """The record that the recorder existed from this moment on.

    Without it, approvals written before the recorder ever ran would look covered.
    """
    if at.tzinfo is None:
        raise RecorderError("a bootstrap record needs a timezone-aware timestamp")
    return f"{GAP_NAMESPACE}bootstrap-{int(at.timestamp())}"


def coverage_cutoff(refs: Iterable[str]) -> datetime:
    """The moment before which no approval can be trusted.

    The newest gap recovery, or the bootstrap moment when there has been no gap.
    A ledger with neither has no coverage at all and refuses.
    """
    newest: datetime | None = None
    bootstrapped: datetime | None = None
    for ref in refs:
        if not ref.startswith(GAP_NAMESPACE):
            continue
        match = _GAP.fullmatch(ref)
        if match is None:
            raise RecorderError(f"a coverage ref is malformed: {ref}")
        if match.group(1):
            bootstrapped = datetime.fromtimestamp(int(match.group(2)), tz=UTC)
        else:
            began = datetime.fromtimestamp(int(match.group(2)), tz=UTC)
            recovered = datetime.fromtimestamp(int(match.group(3)), tz=UTC)
            if recovered <= began:
                raise RecorderError(f"a coverage ref records a reversed interval: {ref}")
            newest = recovered if newest is None else max(newest, recovered)
    moments = [moment for moment in (newest, bootstrapped) if moment is not None]
    if moments:
        return max(moments)
    raise RecorderError("no coverage record exists; the invalidation history is not covered")


def require_covered(created_at: datetime, cutoff: datetime) -> None:
    """Refuse an approval that is not strictly newer than the coverage cutoff."""
    if created_at.tzinfo is None or cutoff.tzinfo is None:
        raise RecorderError("coverage checks need timezone-aware timestamps")
    if created_at <= cutoff:
        raise RecorderError(
            "the approval predates the newest coverage gap; a fresh owner approval is required"
        )


def pass_order(*, stale: bool) -> tuple[str, ...]:
    """What the job must do, in order, and it may not reorder these steps.

    A gap is published and verified before the marker is refreshed, so a later
    healthy marker can never erase the record of the outage that preceded it.
    """
    if stale:
        return ("publish_gap", "verify_gap", "refresh_marker")
    return ("refresh_marker",)


# Coverage, which is a different question from availability. The liveness marker
# says the recorder is running now. A gap record says there was a stretch during
# which it was not, and an approval that predates the newest recovery cannot be
# trusted however healthy the recorder looks today.

GAP_NAMESPACE = "refs/clipper-invalidation-gaps/"
_GAP = re.compile(r"refs/clipper-invalidation-gaps/(bootstrap-)?([0-9]{1,12})(?:-([0-9]{1,12}))?")


def gap_ref(last_success: datetime, recovered_at: datetime) -> str:
    """The immutable record of one outage, naming both ends of it."""
    if last_success.tzinfo is None or recovered_at.tzinfo is None:
        raise RecorderError("a gap record needs timezone-aware timestamps")
    if recovered_at <= last_success:
        raise RecorderError("a gap record must recover after it began")
    return f"{GAP_NAMESPACE}{int(last_success.timestamp())}-{int(recovered_at.timestamp())}"


def bootstrap_ref(at: datetime) -> str:
    """The record that the recorder existed from this moment on.

    Without it, approvals written before the recorder ever ran would look covered.
    """
    if at.tzinfo is None:
        raise RecorderError("a bootstrap record needs a timezone-aware timestamp")
    return f"{GAP_NAMESPACE}bootstrap-{int(at.timestamp())}"


def coverage_cutoff(refs: Iterable[str]) -> datetime:
    """The moment before which no approval can be trusted.

    The newest gap recovery, or the bootstrap moment when there has been no gap. A
    ledger with neither has no coverage at all and refuses.
    """
    newest: datetime | None = None
    bootstrapped: datetime | None = None
    for ref in refs:
        if not ref.startswith(GAP_NAMESPACE):
            continue
        match = _GAP.fullmatch(ref)
        if match is None:
            raise RecorderError(f"a coverage ref is malformed: {ref}")
        if match.group(1):
            bootstrapped = datetime.fromtimestamp(int(match.group(2)), tz=UTC)
        else:
            began = datetime.fromtimestamp(int(match.group(2)), tz=UTC)
            recovered = datetime.fromtimestamp(int(match.group(3)), tz=UTC)
            if recovered <= began:
                raise RecorderError(f"a coverage ref records a reversed interval: {ref}")
            newest = recovered if newest is None else max(newest, recovered)
    moments = [moment for moment in (newest, bootstrapped) if moment is not None]
    if moments:
        return max(moments)
    raise RecorderError("no coverage record exists; the invalidation history is not covered")


def require_covered(created_at: datetime, cutoff: datetime) -> None:
    """Refuse an approval that is not strictly newer than the coverage cutoff."""
    if created_at.tzinfo is None or cutoff.tzinfo is None:
        raise RecorderError("coverage checks need timezone-aware timestamps")
    if created_at <= cutoff:
        raise RecorderError(
            "the approval predates the newest coverage gap; a fresh owner approval is required"
        )


def pass_order(*, stale: bool) -> tuple[str, ...]:
    """What the job must do, in order; it may not reorder these steps.

    A gap is published and verified before the marker is refreshed, so a later
    healthy marker can never erase the record of the outage that preceded it.
    """
    if stale:
        return ("publish_gap", "verify_gap", "refresh_marker")
    return ("refresh_marker",)
