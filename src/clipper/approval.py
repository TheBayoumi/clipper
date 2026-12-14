"""The owner's approval of one exact commit, as a commit comment.

GitHub does not let a pull request author approve their own pull request, and
every pull request here is authored by the owner or by this agent for him, so
the approval record is an owner-authored commit comment instead:

    /clipper approve-production
    request_sha256=<64 hex digits>

This module reads the visible comment collection and nothing else, so it proves
what that collection says. Two things stay with the caller: reading every page
of the collection, and re-reading it immediately before the reservation.

Conditional guarantee: an approval that has been superseded or revoked must not
become current again, and that cannot be established from a collection that can
be edited and deleted. Where the authoriser keeps a durable record of the
invalidations it has observed, it passes those approval ids as `invalidated` and
they are refused even after the comments that established them are gone. An
invalidating comment created and deleted entirely between two reads is invisible
to any reader of the collection, which is why the guarantee is conditional.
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
_REVOKE_BODY = re.compile(r"/clipper revoke-production approval_id=([0-9]{1,20})\n?")
_COMMAND = re.compile(r"/clipper (?:approve-production|revoke-production)")
_APPROVAL_ID = re.compile(r"[0-9]{1,20}")


class ApprovalError(ValueError):
    """No current owner approval for this commit."""


@dataclass(frozen=True)
class Approval:
    approval_id: str
    approved_sha: str
    request_sha256: str
    created_at: datetime


def _author_id(comment: Mapping[str, object]) -> int | None:
    user = comment.get("user")
    if not isinstance(user, Mapping):
        return None
    value = user.get("id")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def _body(comment: Mapping[str, object]) -> str:
    value = comment.get("body")
    if not isinstance(value, str):
        raise ApprovalError("a comment carries no body")
    return value


def _time(comment: Mapping[str, object], name: str) -> datetime:
    value = comment.get(name)
    if not isinstance(value, str):
        raise ApprovalError(f"a comment carries no {name}")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ApprovalError(f"a comment {name} is not ISO 8601") from None
    if parsed.tzinfo is None:
        raise ApprovalError(f"a comment {name} carries no timezone")
    return parsed


def _unedited(comment: Mapping[str, object]) -> bool:
    """Whether the comment provably carries the text it was created with."""
    if _time(comment, "updated_at") != _time(comment, "created_at"):
        return False
    edits = comment.get("user_content_edits")
    if isinstance(edits, list):
        return not edits
    if "last_edited_at" in comment:
        return comment["last_edited_at"] is None
    raise ApprovalError("the comment's edit history cannot be established")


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
    """The owner's comments on this commit, oldest first."""
    owned = [
        comment
        for comment in comments
        if isinstance(comment, Mapping)
        and _author_id(comment) == owner_id
        and comment.get("commit_id") == approved_sha
    ]
    owned.sort(key=lambda comment: _time(comment, "created_at"))
    return owned


def _refuse_ambiguous_order(owned: list[Mapping[str, object]]) -> None:
    """Refuse when two commands share a timestamp and their order is unknowable."""
    seen: set[datetime] = set()
    for comment in owned:
        body = _body(comment)
        if _COMMAND.match(body) is None:
            continue
        stamp = _time(comment, "created_at")
        if stamp in seen:
            raise ApprovalError("two owner commands share a timestamp, so their order is unknown")
        seen.add(stamp)


def current_approval(
    comments: Iterable[Mapping[str, object]],
    *,
    owner_id: int,
    approved_sha: str,
    now: datetime,
    max_age: timedelta = MAX_AGE,
    invalidated: Collection[str] = (),
) -> Approval:
    """The one live owner approval for this commit, or an error.

    Only the owner's commands on this commit change state. The newest approval
    is current; a revoke naming it cancels it; an ordinary comment does not
    touch it, and a malformed approval command written after a live approval
    fails closed instead of restoring the earlier one.
    """
    if not _COMMIT.fullmatch(approved_sha):
        raise ApprovalError("the approved commit is not a full SHA")
    if isinstance(owner_id, bool) or not isinstance(owner_id, int) or owner_id < 1:
        raise ApprovalError("the owner id is not a numeric account id")
    if now.tzinfo is None:
        raise ApprovalError("the evaluation clock carries no timezone")
    if not timedelta(0) < max_age <= MAX_AGE:
        raise ApprovalError("the freshness window is fixed at 72 hours")

    owned = _scoped(comments, owner_id=owner_id, approved_sha=approved_sha)
    _refuse_ambiguous_order(owned)

    chosen: Approval | None = None
    malformed_after: Approval | None = None
    for comment in owned:
        body = _body(comment)
        if _APPROVE_BODY.fullmatch(body) is not None:
            try:
                chosen = parse_approval(comment, owner_id=owner_id, approved_sha=approved_sha)
            except ApprovalError:
                malformed_after = chosen
                chosen = None
            else:
                malformed_after = None
            continue
        revoke = _REVOKE_BODY.fullmatch(body)
        if revoke is not None:
            if chosen is not None and revoke.group(1) == chosen.approval_id:
                chosen = None
                malformed_after = None
            continue
        if _COMMAND.match(body) is not None:
            malformed_after = chosen
            chosen = None
    if malformed_after is not None:
        raise ApprovalError("a newer approval command is malformed")
    if chosen is None:
        raise ApprovalError("the owner has no current approval for this commit")
    if chosen.approval_id in set(invalidated):
        raise ApprovalError("the approval is recorded as invalidated")
    age = now - chosen.created_at
    if age < timedelta(0):
        raise ApprovalError("the owner's approval is dated in the future")
    if age > max_age:
        raise ApprovalError("the owner's approval is older than the freshness window")
    return chosen
