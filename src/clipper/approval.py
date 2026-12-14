"""The owner's approval of one exact commit, as a commit comment.

GitHub does not let a pull request author approve their own pull request, and
every pull request here is authored by the owner or by this agent for him, so
the approval record is an owner-authored commit comment instead:

    /clipper approve-production
    request_sha256=<64 hex digits>

This module reads the visible comment collection and nothing else, so it proves
what that collection says. Two things stay with the caller: reading every page
of the collection, and re-reading it immediately before the reservation.

Durability: an approval that has been superseded or revoked must not become
current again, and a collection that can be edited and deleted cannot show that
on its own. The authoriser therefore keeps the append-only ledger in
`approval_ledger`, passes the ids it holds as `invalidated`, and persists the ids
`evaluate_approval` reports as `newly_invalidated`. `invalidated` has no default:
a caller cannot omit the ledger and look like one that read an empty ledger.

Open residual risk, not yet accepted: an invalidation created and deleted
entirely between two reads is invisible to this module and to the ledger, so the
approval it revoked can still be consumed once, later, as if it had never been
revoked. Nothing here covers that window. Single consumption prevents a second
consumption of an approval, not the first consumption of one whose revocation was
never seen. The owner has not answered whether he accepts that window or wants an
event-driven ledger instead, so no finding is closed on the strength of it, and
the design note records it as open.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

APPROVE = "/clipper approve-production"
REVOKE = "/clipper revoke-production"

MAX_AGE = timedelta(hours=72)

_COMMIT = re.compile(r"[0-9a-f]{40}")
_APPROVE_BODY = re.compile(r"/clipper approve-production\nrequest_sha256=([0-9a-f]{64})\n?")
_REVOKE_BODY = re.compile(r"/clipper revoke-production approval_id=([1-9][0-9]{0,19})\n?")
_COMMAND = re.compile(r"/clipper (?:approve-production|revoke-production)")
_APPROVAL_ID = re.compile(r"[1-9][0-9]{0,19}")


class ApprovalError(ValueError):
    """No current owner approval for this commit."""


class UnverifiableEvidence(ApprovalError):
    """The provider's evidence about a comment cannot be established at all.

    Distinct from a comment that is definitely an edited approval or definitely
    not a command: those are known facts. This is the case where the record is
    missing the metadata needed to decide, and a reader that treats it as
    ordinary would turn unreadable evidence into a silent absence.
    """


@dataclass(frozen=True)
class Approval:
    approval_id: str
    approved_sha: str
    request_sha256: str
    created_at: datetime


@dataclass(frozen=True)
class ApprovalEvaluation:
    """What the comments say, and what the ledger must be told afterwards.

    `newly_invalidated` holds every approval this evaluation saw superseded,
    revoked or made unreadable by an ambiguous timestamp. The caller persists
    them before dispatching anything, whether or not an approval survives.
    """

    current: Approval | None
    newly_invalidated: frozenset[str]
    rejection_reason: str | None


@dataclass(frozen=True)
class ApprovalEvaluation:
    """What the comments say, and what the ledger must be told afterwards.

    `newly_invalidated` holds every approval this evaluation saw superseded,
    revoked or made unreadable by an ambiguous timestamp. The caller persists
    them before dispatching anything, whether or not an approval survives.
    """

    current: Approval | None
    newly_invalidated: frozenset[str]
    rejection_reason: str | None


def _author_id(comment: Mapping[str, object]) -> int:
    """The comment's author, or an error when the author cannot be established."""
    user = comment.get("user")
    if not isinstance(user, Mapping):
        raise UnverifiableEvidence("a comment carries no author metadata")
    value = user.get("id")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise UnverifiableEvidence("a comment's author has no numeric account id")
    return value


def _body(comment: Mapping[str, object]) -> str:
    value = comment.get("body")
    if not isinstance(value, str):
        raise ApprovalError("a comment carries no body")
    return value


def _time(comment: Mapping[str, object], name: str) -> datetime:
    """A comment timestamp, or unverifiable evidence when it cannot be read.

    A missing or unreadable timestamp is not a fact about the comment's status:
    the record cannot be interpreted at all, so it must never be treated as
    ordinary history by a reader that only looks for definite rejections.
    """
    value = comment.get(name)
    if not isinstance(value, str):
        raise UnverifiableEvidence(f"a comment carries no {name}")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise UnverifiableEvidence(f"a comment {name} is not ISO 8601") from None
    if parsed.tzinfo is None:
        raise UnverifiableEvidence(f"a comment {name} carries no timezone")
    return parsed


def _unedited(comment: Mapping[str, object]) -> bool:
    """Whether the comment provably carries the text it was created with."""
    if _time(comment, "updated_at") != _time(comment, "created_at"):
        return False
    verified = False
    if "user_content_edits" in comment:
        edits = comment["user_content_edits"]
        if not isinstance(edits, list):
            raise UnverifiableEvidence("the comment's edit history is malformed")
        if edits:
            return False
        verified = True
    if "last_edited_at" in comment:
        if comment["last_edited_at"] is not None:
            return False
        verified = True
    if not verified:
        raise UnverifiableEvidence("the comment's edit history cannot be established")
    return True


def _is_command_candidate(body: str) -> bool:
    """Whether a comment is an attempt at a command, however malformed."""
    return _COMMAND.match(body.lstrip()) is not None


def _check_identity(comment: Mapping[str, object], *, owner_id: int, approved_sha: str) -> None:
    if _author_id(comment) != owner_id:
        raise ApprovalError("the comment was not written by the owner")
    if comment.get("commit_id") != approved_sha:
        raise ApprovalError("the comment approves a different commit")
    if not _unedited(comment):
        raise ApprovalError("the approval comment has been edited")


def parse_approval(comment: Mapping[str, object], *, owner_id: int, approved_sha: str) -> Approval:
    """The approval a single comment expresses, or an error."""
    if not _COMMIT.fullmatch(approved_sha):
        raise ApprovalError("the approved commit is not a full SHA")
    _check_identity(comment, owner_id=owner_id, approved_sha=approved_sha)
    match = _APPROVE_BODY.fullmatch(_body(comment))
    if match is None:
        raise ApprovalError("the comment is not an approval command")
    comment_id = comment.get("id")
    if isinstance(comment_id, bool) or not isinstance(comment_id, int) or comment_id < 1:
        raise ApprovalError("the approval comment has no numeric id")
    approval_id = str(comment_id)
    if not _APPROVAL_ID.fullmatch(approval_id):
        raise ApprovalError("the approval id is not ref safe")
    return Approval(
        approval_id=approval_id,
        approved_sha=approved_sha,
        request_sha256=match.group(1),
        created_at=_time(comment, "created_at"),
    )


def _scoped(
    comments: Iterable[Mapping[str, object]], *, owner_id: int, approved_sha: str
) -> list[Mapping[str, object]]:
    """The owner's comments on this commit, oldest first.

    A comment on this commit whose author cannot be established refuses the
    whole evaluation, because it could be a revoke whose author was lost.
    """
    on_commit: list[Mapping[str, object]] = []
    for comment in comments:
        if not isinstance(comment, Mapping):
            raise UnverifiableEvidence("a comment record is structurally malformed")
        commit = comment.get("commit_id")
        if not isinstance(commit, str) or _COMMIT.fullmatch(commit) is None:
            raise UnverifiableEvidence("a comment carries no usable commit identity")
        if commit == approved_sha:
            on_commit.append(comment)
    owned = [comment for comment in on_commit if _author_id(comment) == owner_id]
    owned.sort(key=lambda comment: _time(comment, "created_at"))
    return owned


def _groups(owned: list[Mapping[str, object]]) -> list[list[Mapping[str, object]]]:
    """Comments sharing a timestamp, in order, because their order is unknown."""
    groups: list[list[Mapping[str, object]]] = []
    for comment in owned:
        stamp = _time(comment, "created_at")
        if groups and _time(groups[-1][0], "created_at") == stamp:
            groups[-1].append(comment)
        else:
            groups.append([comment])
    return groups


@dataclass(frozen=True)
class WalkResult:
    """The state the walk leaves, and how much of it rests on readable evidence.

    `blocked` is the authorisation state: a later valid approval clears it.
    `unverifiable_history` is evidence integrity: once the walk meets a record
    whose status cannot be established, nothing later makes that record readable,
    so the flag stays set for the whole evaluation.
    """

    current: Approval | None
    invalidations: frozenset[str]
    blocked: bool
    unverifiable_history: bool


def walk(owned: list[Mapping[str, object]], *, owner_id: int, approved_sha: str) -> WalkResult:
    """Walk the owner's ordered comments.

    Returns the live approval, every approval id the walk saw superseded,
    revoked or made untrustworthy, and whether the tail of the history could not
    be read. Freshness and the ledger are the caller's business.
    """
    chosen: Approval | None = None
    newly: set[str] = set()
    blocked = False
    unverifiable = False
    for group in _groups(owned):
        candidates = [c for c in group if _is_command_candidate(_body(c))]
        if len(candidates) > 1:
            # Two commands in the same second: their order, and so the state
            # they leave behind, cannot be established, and neither approval can
            # ever be trusted again.
            approving = [c for c in candidates if _APPROVE_BODY.fullmatch(_body(c)) is not None]
            newly.update(i for i in map(_comment_id, approving) if i is not None)
            if chosen is not None:
                # The approval this group replaced can never be trusted again.
                newly.add(chosen.approval_id)
            chosen = None
            blocked = True
            continue
        if not candidates:
            continue
        comment = candidates[0]
        body = _body(comment)
        if _APPROVE_BODY.fullmatch(body) is not None:
            try:
                approval = parse_approval(comment, owner_id=owner_id, approved_sha=approved_sha)
            except UnverifiableEvidence:
                unverifiable = True
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = None
                blocked = True
            except ApprovalError:
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = None
                blocked = True
            else:
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = approval
                blocked = False
            continue
        revoke = _REVOKE_BODY.fullmatch(body)
        if revoke is not None:
            if chosen is not None and revoke.group(1) == chosen.approval_id:
                newly.add(chosen.approval_id)
                chosen = None
                blocked = False
            continue
        if chosen is not None:
            newly.add(chosen.approval_id)
        chosen = None
        blocked = True
    return WalkResult(
        current=chosen,
        invalidations=frozenset(newly),
        blocked=blocked,
        unverifiable_history=unverifiable,
    )


def observed_invalidations(
    comments: Iterable[Mapping[str, object]], *, owner_id: int, approved_sha: str
) -> frozenset[str]:
    """Every approval id this collection shows as invalidated, whatever its age.

    The recorder uses this: it must not care whether the approval it is
    recording is still current or still inside the freshness window.
    """
    if not _COMMIT.fullmatch(approved_sha):
        raise ApprovalError("the approved commit is not a full SHA")
    owned = _scoped(comments, owner_id=owner_id, approved_sha=approved_sha)
    result = walk(owned, owner_id=owner_id, approved_sha=approved_sha)
    chosen, newly, blocked = result.current, result.invalidations, result.blocked
    if blocked:
        return ApprovalEvaluation(
            None, frozenset(newly), "a newer owner command is malformed or its order is unknown"
        )
    if chosen is None:
        return ApprovalEvaluation(
            None, frozenset(newly), "the owner has no current approval for this commit"
        )
    if chosen.approval_id in set(invalidated):
        return ApprovalEvaluation(None, frozenset(newly), "the approval is recorded as invalidated")
    age = now - chosen.created_at
    if age < timedelta(0):
        return ApprovalEvaluation(
            None, frozenset(newly), "the owner's approval is dated in the future"
        )
    if age > max_age:
        return ApprovalEvaluation(
            None, frozenset(newly), "the owner's approval is older than the freshness window"
        )
    return ApprovalEvaluation(chosen, frozenset(newly), None)


@dataclass(frozen=True)
class WalkResult:
    """The state the walk leaves, and how much of it rests on readable evidence.

    `blocked` is the authorisation state: a later valid approval clears it.
    `unverifiable_history` is evidence integrity: once the walk meets a record
    whose status cannot be established, nothing later makes that record readable,
    so the flag stays set for the whole evaluation.
    """

    current: Approval | None
    invalidations: frozenset[str]
    blocked: bool
    unverifiable_history: bool


def walk(owned: list[Mapping[str, object]], *, owner_id: int, approved_sha: str) -> WalkResult:
    """Walk the owner's ordered comments.

    Returns the live approval, every approval id the walk saw superseded,
    revoked or made untrustworthy, and whether the tail of the history could not
    be read. Freshness and the ledger are the caller's business.
    """
    chosen: Approval | None = None
    newly: set[str] = set()
    blocked = False
    unverifiable = False
    for group in _groups(owned):
        candidates = [c for c in group if _is_command_candidate(_body(c))]
        if len(candidates) > 1:
            # Two commands in the same second: their order, and so the state
            # they leave behind, cannot be established, and neither approval can
            # ever be trusted again.
            approving = [c for c in candidates if _APPROVE_BODY.fullmatch(_body(c)) is not None]
            newly.update(i for i in map(_comment_id, approving) if i is not None)
            if chosen is not None:
                # The approval this group replaced can never be trusted again.
                newly.add(chosen.approval_id)
            chosen = None
            blocked = True
            continue
        if not candidates:
            continue
        comment = candidates[0]
        body = _body(comment)
        if _APPROVE_BODY.fullmatch(body) is not None:
            try:
                approval = parse_approval(comment, owner_id=owner_id, approved_sha=approved_sha)
            except UnverifiableEvidence:
                unverifiable = True
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = None
                blocked = True
            except ApprovalError:
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = None
                blocked = True
            else:
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = approval
                blocked = False
            continue
        revoke = _REVOKE_BODY.fullmatch(body)
        if revoke is not None:
            if chosen is not None and revoke.group(1) == chosen.approval_id:
                newly.add(chosen.approval_id)
                chosen = None
                blocked = False
            continue
        if chosen is not None:
            newly.add(chosen.approval_id)
        chosen = None
        blocked = True
    return WalkResult(
        current=chosen,
        invalidations=frozenset(newly),
        blocked=blocked,
        unverifiable_history=unverifiable,
    )


def observed_invalidations(
    comments: Iterable[Mapping[str, object]], *, owner_id: int, approved_sha: str
) -> frozenset[str]:
    """Every approval id this collection shows as invalidated, whatever its age.

    The recorder uses this: it must not care whether the approval it is
    recording is still current or still inside the freshness window.
    """
    if not _COMMIT.fullmatch(approved_sha):
        raise ApprovalError("the approved commit is not a full SHA")
    owned = _scoped(comments, owner_id=owner_id, approved_sha=approved_sha)
    _, newly, _ = walk(owned, owner_id=owner_id, approved_sha=approved_sha)
    return newly


@dataclass(frozen=True)
class WalkResult:
    """The state the walk leaves, and how much of it rests on readable evidence.

    `blocked` is the authorisation state: a later valid approval clears it.
    `unverifiable_history` is evidence integrity: once the walk meets a record
    whose status cannot be established, nothing later makes that record readable,
    so the flag stays set for the whole evaluation.
    """

    current: Approval | None
    invalidations: frozenset[str]
    blocked: bool
    unverifiable_history: bool


def walk(owned: list[Mapping[str, object]], *, owner_id: int, approved_sha: str) -> WalkResult:
    """Walk the owner's ordered comments.

    Returns the live approval, every approval id the walk saw superseded,
    revoked or made untrustworthy, and whether the tail of the history could not
    be read. Freshness and the ledger are the caller's business.
    """
    chosen: Approval | None = None
    newly: set[str] = set()
    blocked = False
    unverifiable = False
    for group in _groups(owned):
        candidates = [c for c in group if _is_command_candidate(_body(c))]
        if len(candidates) > 1:
            approving = [c for c in candidates if _APPROVE_BODY.fullmatch(_body(c)) is not None]
            newly.update(i for i in map(_comment_id, approving) if i is not None)
            if chosen is not None:
                newly.add(chosen.approval_id)
            chosen = None
            blocked = True
            continue
        if not candidates:
            continue
        comment = candidates[0]
        body = _body(comment)
        if _APPROVE_BODY.fullmatch(body) is not None:
            try:
                approval = parse_approval(comment, owner_id=owner_id, approved_sha=approved_sha)
            except UnverifiableEvidence:
                unverifiable = True
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = None
                blocked = True
            except ApprovalError:
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = None
                blocked = True
            else:
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = approval
                blocked = False
            continue
        revoke = _REVOKE_BODY.fullmatch(body)
        if revoke is not None:
            if chosen is not None and revoke.group(1) == chosen.approval_id:
                newly.add(chosen.approval_id)
                chosen = None
                blocked = False
            continue
        if chosen is not None:
            newly.add(chosen.approval_id)
        chosen = None
        blocked = True
    return WalkResult(
        current=chosen,
        invalidations=frozenset(newly),
        blocked=blocked,
        unverifiable_history=unverifiable,
    )


@dataclass(frozen=True)
class ObservedInvalidations:
    """What one collection shows as invalidated, and whether it could be read.

    `unverifiable` is set when the collection contains an approval whose status
    cannot be established, such as an edited one. A reader that discards that
    flag can turn unverifiable evidence into a silent absence of a revoke.
    """

    ids: frozenset[str]
    unverifiable: bool


def observed_invalidations(
    comments: Iterable[Mapping[str, object]], *, owner_id: int, approved_sha: str
) -> ObservedInvalidations:
    """Every approval id this collection shows as invalidated, whatever its age.

    The recorder uses this: it must not care whether the approval it records is
    still current or still inside the freshness window.
    """
    if not _COMMIT.fullmatch(approved_sha):
        raise ApprovalError("the approved commit is not a full SHA")
    owned = _scoped(comments, owner_id=owner_id, approved_sha=approved_sha)
    result = walk(owned, owner_id=owner_id, approved_sha=approved_sha)
    return ObservedInvalidations(ids=result.invalidations, unverifiable=result.unverifiable_history)


def _comment_id(comment: Mapping[str, object]) -> str | None:
    value = comment.get("id")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    if _APPROVAL_ID.fullmatch(str(value)) is None:
        return None
    return str(value)


def evaluate_approval(
    comments: Iterable[Mapping[str, object]],
    *,
    owner_id: int,
    approved_sha: str,
    now: datetime,
    invalidated: Collection[str],
    max_age: timedelta = MAX_AGE,
) -> ApprovalEvaluation:
    """Read the comments, and report both the live approval and new invalidations."""
    if not _COMMIT.fullmatch(approved_sha):
        raise ApprovalError("the approved commit is not a full SHA")
    if isinstance(owner_id, bool) or not isinstance(owner_id, int) or owner_id < 1:
        raise ApprovalError("the owner id is not a numeric account id")
    if now.tzinfo is None:
        raise ApprovalError("the evaluation clock carries no timezone")
    if not timedelta(0) < max_age <= MAX_AGE:
        raise ApprovalError("the freshness window is fixed at 72 hours")

    owned = _scoped(comments, owner_id=owner_id, approved_sha=approved_sha)
    chosen: Approval | None = None
    newly: set[str] = set()
    blocked = False
    unverifiable = False
    for group in _groups(owned):
        candidates = [c for c in group if _is_command_candidate(_body(c))]
        if len(candidates) > 1:
            # Two commands in the same second: their order, and so the state
            # they leave behind, cannot be established, and neither approval can
            # ever be trusted again.
            # Only an approval has an approval id. A revoke's own comment id is
            # not an approval identity and must not be recorded as one.
            approving = [c for c in candidates if _APPROVE_BODY.fullmatch(_body(c)) is not None]
            newly.update(i for i in map(_comment_id, approving) if i is not None)
            if chosen is not None:
                # The approval this group replaced can never be trusted again.
                newly.add(chosen.approval_id)
            chosen = None
            blocked = True
            continue
        if not candidates:
            continue
        comment = candidates[0]
        body = _body(comment)
        if _APPROVE_BODY.fullmatch(body) is not None:
            try:
                approval = parse_approval(comment, owner_id=owner_id, approved_sha=approved_sha)
            except UnverifiableEvidence:
                unverifiable = True
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = None
                blocked = True
            except ApprovalError:
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = None
                blocked = True
            else:
                if chosen is not None:
                    newly.add(chosen.approval_id)
                chosen = approval
                blocked = False
            continue
        revoke = _REVOKE_BODY.fullmatch(body)
        if revoke is not None:
            if chosen is not None and revoke.group(1) == chosen.approval_id:
                newly.add(chosen.approval_id)
                chosen = None
                blocked = False
            continue
        if chosen is not None:
            newly.add(chosen.approval_id)
        chosen = None
        blocked = True
    if blocked:
        return ApprovalEvaluation(
            None, frozenset(newly), "a newer owner command is malformed or its order is unknown"
        )
    if chosen is None:
        return ApprovalEvaluation(
            None, frozenset(newly), "the owner has no current approval for this commit"
        )
    if chosen.approval_id in set(invalidated):
        return ApprovalEvaluation(None, frozenset(newly), "the approval is recorded as invalidated")
    age = now - chosen.created_at
    if age < timedelta(0):
        return ApprovalEvaluation(
            None, frozenset(newly), "the owner's approval is dated in the future"
        )
    if age > max_age:
        return ApprovalEvaluation(
            None, frozenset(newly), "the owner's approval is older than the freshness window"
        )
    return ApprovalEvaluation(chosen, frozenset(newly), None)


def current_approval(
    comments: Iterable[Mapping[str, object]],
    *,
    owner_id: int,
    approved_sha: str,
    now: datetime,
    invalidated: Collection[str],
    max_age: timedelta = MAX_AGE,
) -> Approval:
    """The one live owner approval for this commit, or an error.

    A thin wrapper over evaluate_approval for callers that only need the
    approval. It raises the rejection reason, and a caller that must record the
    invalidations uses evaluate_approval directly.
    """
    evaluation = evaluate_approval(
        comments,
        owner_id=owner_id,
        approved_sha=approved_sha,
        now=now,
        invalidated=invalidated,
        max_age=max_age,
    )
    if evaluation.current is None:
        raise ApprovalError(evaluation.rejection_reason or "no current approval")
    return evaluation.current
