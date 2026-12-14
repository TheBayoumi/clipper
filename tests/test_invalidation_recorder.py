"""The scheduled recorder: what it records, and when it refuses to."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from clipper import invalidation_recorder as recorder

SHA = "a" * 40
OTHER = "c" * 40
DIGEST = "b" * 64
OWNER = 107598562
STRANGER = 999
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
APPROVED = f"/clipper approve-production\nrequest_sha256={DIGEST}"


def listing(
    commit_sha: str, comments: list[dict[str, object]], *, complete: bool = True
) -> recorder.Listing:
    return listing(commit_sha=commit_sha, comments=comments, complete=complete)


def listing(
    commit_sha: str, comments: list[dict[str, object]], *, complete: bool = True
) -> recorder.Listing:
    return recorder.Listing(commit_sha=commit_sha, comments=comments, complete=complete)


def snapshot(*listings: object, discovery_complete: bool = True) -> recorder.Snapshot:
    return recorder.Snapshot(listings=tuple(listings), discovery_complete=discovery_complete)  # type: ignore[arg-type]


def listing(
    commit_sha: str, comments: list[dict[str, object]], *, complete: bool = True
) -> recorder.Listing:
    return listing(commit_sha=commit_sha, comments=comments, complete=complete)


def listing(
    commit_sha: str, comments: list[dict[str, object]], *, complete: bool = True
) -> recorder.Listing:
    return recorder.Listing(commit_sha=commit_sha, comments=comments, complete=complete)


def snapshot(*listings: object, discovery_complete: bool = True) -> recorder.Snapshot:
    return recorder.Snapshot(listings=tuple(listings), discovery_complete=discovery_complete)  # type: ignore[arg-type]


def comment(
    body: str = APPROVED,
    *,
    comment_id: int = 3011223344,
    author: int = OWNER,
    commit: str = SHA,
    created: datetime | None = None,
) -> dict[str, object]:
    stamp = (created or NOW - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    return {
        "id": comment_id,
        "user": {"id": author},
        "commit_id": commit,
        "body": body,
        "created_at": stamp,
        "updated_at": stamp,
        "user_content_edits": [],
    }


def test_a_revoke_is_recorded() -> None:
    revoke = comment(
        "/clipper revoke-production approval_id=3011223344",
        comment_id=3011223401,
        created=NOW - timedelta(minutes=10),
    )

    refs = recorder.plan(snapshot(listing(SHA, [comment(), revoke])), owner_id=OWNER)

    assert refs == ("refs/clipper-invalidations/3011223344",)


def test_a_superseded_approval_is_recorded() -> None:
    second = comment(comment_id=3011223402, created=NOW - timedelta(minutes=5))

    refs = recorder.plan(snapshot(listing(SHA, [comment(), second])), owner_id=OWNER)

    assert refs == ("refs/clipper-invalidations/3011223344",)


def test_a_clean_approval_records_nothing() -> None:
    assert recorder.plan(snapshot(listing(SHA, [comment()])), owner_id=OWNER) == ()


def test_an_edited_approval_refuses_the_pass() -> None:
    edited = comment()
    edited["updated_at"] = "2026-12-14T11:30:00Z"

    with pytest.raises(recorder.RecorderError, match="cannot be established"):
        recorder.plan(snapshot(listing(SHA, [edited])), owner_id=OWNER)


def test_a_strangers_command_records_nothing() -> None:
    stranger = comment(author=STRANGER)

    assert recorder.plan(snapshot(listing(SHA, [comment(), stranger])), owner_id=OWNER) == ()


def test_several_commits_are_recorded_together_in_order() -> None:
    revoke = comment(
        "/clipper revoke-production approval_id=3011223344",
        comment_id=3011223403,
        created=NOW - timedelta(minutes=10),
    )
    other = comment(comment_id=3011223404, commit=OTHER)
    other_revoke = comment(
        "/clipper revoke-production approval_id=3011223404",
        comment_id=3011223405,
        commit=OTHER,
        created=NOW - timedelta(minutes=10),
    )

    refs = recorder.plan(
        snapshot(
            listing(SHA, [comment(), revoke]),
            listing(OTHER, [other, other_revoke]),
        ),
        owner_id=OWNER,
    )

    assert refs == (
        "refs/clipper-invalidations/3011223344",
        "refs/clipper-invalidations/3011223404",
    )


def test_an_incomplete_listing_refuses_the_pass() -> None:
    revoke = comment(
        "/clipper revoke-production approval_id=3011223344",
        comment_id=3011223406,
        created=NOW - timedelta(minutes=10),
    )

    with pytest.raises(recorder.RecorderError, match="incomplete"):
        recorder.plan(snapshot(listing(SHA, [comment(), revoke], complete=False)), owner_id=OWNER)


def test_an_already_recorded_invalidation_plans_nothing_new() -> None:
    # The revoke has been deleted; the ledger already holds it. The pass must not
    # mistake the clean collection for a reason to un-record anything.
    assert recorder.plan(snapshot(listing(SHA, [comment()])), owner_id=OWNER) == ()


def test_a_fresh_recorder_is_live() -> None:
    recorder.check_liveness(NOW, NOW - timedelta(minutes=5))


def test_a_stale_recorder_fails_loudly() -> None:
    with pytest.raises(recorder.RecorderError, match="stale"):
        recorder.check_liveness(NOW, NOW - timedelta(hours=2))


def test_a_recorder_dated_in_the_future_is_refused() -> None:
    with pytest.raises(recorder.RecorderError, match="future"):
        recorder.check_liveness(NOW, NOW + timedelta(minutes=1))


def test_a_naive_clock_is_refused() -> None:
    with pytest.raises(recorder.RecorderError, match="timezone"):
        recorder.check_liveness(datetime(2026, 12, 14, 12, 0), NOW)


def test_discovery_that_did_not_finish_refuses_the_pass() -> None:
    with pytest.raises(recorder.RecorderError, match="discovery is incomplete"):
        recorder.plan(snapshot(listing(SHA, [comment()]), discovery_complete=False), owner_id=OWNER)


def test_an_empty_snapshot_without_discovery_evidence_refuses_the_pass() -> None:
    with pytest.raises(recorder.RecorderError, match="discovery is incomplete"):
        recorder.plan(snapshot(discovery_complete=False), owner_id=OWNER)


def test_an_unreadable_approval_does_not_read_as_an_absent_revoke() -> None:
    edited = comment()
    edited["updated_at"] = "2026-12-14T11:30:00Z"

    with pytest.raises(recorder.RecorderError, match="cannot be established"):
        recorder.plan(snapshot(listing(SHA, [edited])), owner_id=OWNER)


def test_the_liveness_window_cannot_be_widened() -> None:
    with pytest.raises(recorder.RecorderError, match="fixed at one hour"):
        recorder.check_liveness(NOW, NOW - timedelta(minutes=5), limit=timedelta(hours=5))


def test_discovery_that_did_not_finish_refuses_the_pass() -> None:
    with pytest.raises(recorder.RecorderError, match="discovery is incomplete"):
        recorder.plan(snapshot(listing(SHA, [comment()]), discovery_complete=False), owner_id=OWNER)


def test_an_empty_snapshot_without_discovery_evidence_refuses_the_pass() -> None:
    with pytest.raises(recorder.RecorderError, match="discovery is incomplete"):
        recorder.plan(snapshot(discovery_complete=False), owner_id=OWNER)


def test_an_unreadable_approval_does_not_read_as_an_absent_revoke() -> None:
    edited = comment()
    edited["updated_at"] = "2026-12-14T11:30:00Z"

    with pytest.raises(recorder.RecorderError, match="cannot be established"):
        recorder.plan(snapshot(listing(SHA, [edited])), owner_id=OWNER)


def test_the_liveness_window_cannot_be_widened() -> None:
    with pytest.raises(recorder.RecorderError, match="fixed at one hour"):
        recorder.check_liveness(NOW, NOW - timedelta(minutes=5), limit=timedelta(hours=5))
