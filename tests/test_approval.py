"""The owner's commit-comment approval: current, unedited, and supersedable."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from clipper import approval

SHA = "a" * 40
DIGEST = "b" * 64
OWNER = 107598562
STRANGER = 999
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


def comment(
    body: str = f"/clipper approve-production\nrequest_sha256={DIGEST}",
    *,
    comment_id: int = 3011223344,
    author: int = OWNER,
    commit: str = SHA,
    created: datetime | None = None,
    updated: datetime | None = None,
) -> dict[str, object]:
    created_at = (created or NOW - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    updated_at = (updated or created or NOW - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    return {
        "id": comment_id,
        "user": {"id": author, "login": "someone"},
        "commit_id": commit,
        "body": body,
        "created_at": created_at,
        "updated_at": updated_at,
    }


def current(comments: list[dict[str, object]]) -> approval.Approval:
    return approval.current_approval(comments, owner_id=OWNER, approved_sha=SHA, now=NOW)


def test_an_owner_approval_of_this_commit_is_current() -> None:
    result = current([comment()])

    assert result.approved_sha == SHA
    assert result.request_sha256 == DIGEST
    assert result.approval_id == "3011223344"


def test_a_strangers_approval_is_ignored() -> None:
    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([comment(author=STRANGER)])


def test_an_approval_of_another_commit_does_not_count() -> None:
    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([comment(commit="c" * 40)])


def test_an_edited_approval_is_not_an_approval() -> None:
    edited = comment(updated=NOW - timedelta(minutes=30))

    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([edited])


def test_a_later_owner_comment_supersedes_the_approval() -> None:
    later = comment("thanks, merging", comment_id=3011223345, created=NOW - timedelta(minutes=5))

    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([comment(), later])


def test_a_revoke_comment_cancels_the_approval() -> None:
    revoke = comment(
        "/clipper revoke-production approval_id=3011223344",
        comment_id=3011223346,
        created=NOW - timedelta(minutes=10),
    )

    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([comment(), revoke])


def test_a_revoke_for_another_approval_does_not_cancel_this_one() -> None:
    revoke = comment(
        "/clipper revoke-production approval_id=9999999999",
        comment_id=3011223347,
        created=NOW - timedelta(minutes=10),
    )

    result = current([comment(), revoke])

    assert result.approval_id == "3011223344"


def test_a_second_approval_replaces_the_first() -> None:
    second = comment(comment_id=3011223350, created=NOW - timedelta(minutes=2))

    assert current([comment(), second]).approval_id == "3011223350"


def test_an_approval_outside_the_freshness_window_is_refused() -> None:
    stale = comment(created=NOW - timedelta(hours=73), updated=NOW - timedelta(hours=73))

    with pytest.raises(approval.ApprovalError, match="freshness window"):
        current([stale])


def test_an_approval_dated_in_the_future_is_refused() -> None:
    future = comment(created=NOW + timedelta(hours=1), updated=NOW + timedelta(hours=1))

    with pytest.raises(approval.ApprovalError, match="future"):
        current([future])


@pytest.mark.parametrize(
    "body",
    [
        f"/clipper approve-production\nrequest_sha256={DIGEST}\nextra",
        f"/clipper approve-production request_sha256={DIGEST}",
        "/clipper approve-production\nrequest_sha256=short",
        "/clipper approve-production\n",
        "",
    ],
)
def test_a_malformed_approval_body_is_not_an_approval(body: str) -> None:
    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([comment(body)])


def test_a_comment_without_a_numeric_author_is_refused() -> None:
    bad = comment()
    bad["user"] = {"login": "someone"}

    with pytest.raises(approval.ApprovalError, match="numeric account id"):
        current([bad])
