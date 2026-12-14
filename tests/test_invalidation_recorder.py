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


def snapshot(*listings: recorder.Listing, discovery_complete: bool = True) -> recorder.Snapshot:
    return recorder.Snapshot(
        discovered_commits=frozenset(item.commit_sha for item in listings),
        listings=tuple(listings),
        discovery_complete=discovery_complete,
    )


def listing(
    commit_sha: str, comments: list[dict[str, object]], *, complete: bool = True
) -> recorder.Listing:
    return listing(commit_sha=commit_sha, comments=comments, complete=complete)


def listing(
    commit_sha: str, comments: list[dict[str, object]], *, complete: bool = True
) -> recorder.Listing:
    return recorder.Listing(commit_sha=commit_sha, comments=comments, complete=complete)


def snapshot(*listings: recorder.Listing, discovery_complete: bool = True) -> recorder.Snapshot:
    return recorder.Snapshot(
        discovered_commits=frozenset(item.commit_sha for item in listings),
        listings=tuple(listings),
        discovery_complete=discovery_complete,
    )


def snapshot(*listings: recorder.Listing, discovery_complete: bool = True) -> recorder.Snapshot:
    return recorder.Snapshot(
        discovered_commits=frozenset(item.commit_sha for item in listings),
        listings=tuple(listings),
        discovery_complete=discovery_complete,
    )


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


def test_a_known_edited_approval_records_nothing() -> None:
    # An edit is a definite fact, not unverifiable evidence: the comment simply
    # is not an approval, so nothing is recorded and the pass may proceed.
    edited = comment()
    edited["updated_at"] = "2026-12-14T11:30:00Z"

    assert recorder.plan(snapshot(listing(SHA, [edited])), owner_id=OWNER) == ()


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
    opaque = comment()
    del opaque["user_content_edits"]

    with pytest.raises(recorder.RecorderError, match="cannot be established"):
        recorder.plan(snapshot(listing(SHA, [opaque])), owner_id=OWNER)


def test_a_discovered_commit_with_no_listing_refuses_the_pass() -> None:
    snap = recorder.Snapshot(
        discovered_commits=frozenset({SHA, OTHER}),
        listings=(listing(SHA, [comment()]),),
        discovery_complete=True,
    )

    with pytest.raises(recorder.RecorderError, match="do not match the discovered"):
        recorder.plan(snap, owner_id=OWNER)


def test_a_duplicate_listing_refuses_the_pass() -> None:
    snap = recorder.Snapshot(
        discovered_commits=frozenset({SHA}),
        listings=(listing(SHA, [comment()]), listing(SHA, [comment()])),
        discovery_complete=True,
    )

    with pytest.raises(recorder.RecorderError, match="listed twice"):
        recorder.plan(snap, owner_id=OWNER)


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
    opaque = comment()
    del opaque["user_content_edits"]

    with pytest.raises(recorder.RecorderError, match="cannot be established"):
        recorder.plan(snapshot(listing(SHA, [opaque])), owner_id=OWNER)


def test_a_discovered_commit_with_no_listing_refuses_the_pass() -> None:
    snap = recorder.Snapshot(
        discovered_commits=frozenset({SHA, OTHER}),
        listings=(listing(SHA, [comment()]),),
        discovery_complete=True,
    )

    with pytest.raises(recorder.RecorderError, match="do not match the discovered"):
        recorder.plan(snap, owner_id=OWNER)


def test_a_duplicate_listing_refuses_the_pass() -> None:
    snap = recorder.Snapshot(
        discovered_commits=frozenset({SHA}),
        listings=(listing(SHA, [comment()]), listing(SHA, [comment()])),
        discovery_complete=True,
    )

    with pytest.raises(recorder.RecorderError, match="listed twice"):
        recorder.plan(snap, owner_id=OWNER)


def test_the_liveness_window_cannot_be_widened() -> None:
    with pytest.raises(recorder.RecorderError, match="fixed at one hour"):
        recorder.check_liveness(NOW, NOW - timedelta(minutes=5), limit=timedelta(hours=5))


def test_a_gap_record_names_both_ends() -> None:
    ref = recorder.gap_ref(NOW - timedelta(hours=2), NOW)

    assert ref.startswith("refs/clipper-invalidation-gaps/")
    assert recorder.coverage_cutoff([ref]) == NOW


def test_a_gap_record_must_recover_after_it_began() -> None:
    with pytest.raises(recorder.RecorderError, match="recover after"):
        recorder.gap_ref(NOW, NOW - timedelta(minutes=1))


def test_a_bootstrap_record_covers_the_history_from_that_moment() -> None:
    ref = recorder.bootstrap_ref(NOW - timedelta(days=1))

    assert recorder.coverage_cutoff([ref]) == NOW - timedelta(days=1)


def test_no_coverage_record_refuses() -> None:
    with pytest.raises(recorder.RecorderError, match="not covered"):
        recorder.coverage_cutoff(["refs/clipper-invalidations/3011223344"])


def test_a_malformed_coverage_ref_refuses() -> None:
    with pytest.raises(recorder.RecorderError, match="malformed"):
        recorder.coverage_cutoff(["refs/clipper-invalidation-gaps/not-a-time"])


def test_an_approval_after_the_cutoff_is_covered() -> None:
    recorder.require_covered(NOW, NOW - timedelta(minutes=1))


def test_an_approval_at_the_cutoff_is_refused() -> None:
    with pytest.raises(recorder.RecorderError, match="fresh owner approval"):
        recorder.require_covered(NOW, NOW)


def test_the_newest_gap_sets_the_cutoff() -> None:
    older = recorder.gap_ref(NOW - timedelta(hours=5), NOW - timedelta(hours=4))
    newer = recorder.gap_ref(NOW - timedelta(hours=2), NOW - timedelta(hours=1))

    assert recorder.coverage_cutoff([older, newer]) == NOW - timedelta(hours=1)


def test_a_gap_is_published_and_verified_before_the_marker_is_refreshed() -> None:
    assert recorder.pass_order(stale=True) == ("publish_gap", "verify_gap", "refresh_marker")
    assert recorder.pass_order(stale=False) == ("refresh_marker",)


def test_a_gap_record_names_both_ends() -> None:
    ref = recorder.gap_ref(NOW - timedelta(hours=2), NOW)

    assert ref.startswith("refs/clipper-invalidation-gaps/")
    assert recorder.coverage_cutoff([ref]) == NOW


def test_a_gap_record_must_recover_after_it_began() -> None:
    with pytest.raises(recorder.RecorderError, match="recover after"):
        recorder.gap_ref(NOW, NOW - timedelta(minutes=1))


def test_a_bootstrap_record_covers_the_history_from_that_moment() -> None:
    ref = recorder.bootstrap_ref(NOW - timedelta(days=1))

    assert recorder.coverage_cutoff([ref]) == NOW - timedelta(days=1)


def test_no_coverage_record_refuses() -> None:
    with pytest.raises(recorder.RecorderError, match="not covered"):
        recorder.coverage_cutoff(["refs/clipper-invalidations/3011223344"])


def test_a_malformed_coverage_ref_refuses() -> None:
    with pytest.raises(recorder.RecorderError, match="malformed"):
        recorder.coverage_cutoff(["refs/clipper-invalidation-gaps/not-a-time"])


def test_an_approval_after_the_cutoff_is_covered() -> None:
    recorder.require_covered(NOW, NOW - timedelta(minutes=1))


def test_an_approval_at_the_cutoff_is_refused() -> None:
    with pytest.raises(recorder.RecorderError, match="fresh owner approval"):
        recorder.require_covered(NOW, NOW)


def test_the_newest_gap_sets_the_cutoff() -> None:
    older = recorder.gap_ref(NOW - timedelta(hours=5), NOW - timedelta(hours=4))
    newer = recorder.gap_ref(NOW - timedelta(hours=2), NOW - timedelta(hours=1))

    assert recorder.coverage_cutoff([older, newer]) == NOW - timedelta(hours=1)


def test_a_gap_is_published_and_verified_before_the_marker_is_refreshed() -> None:
    assert recorder.pass_order(stale=True) == ("publish_gap", "verify_gap", "refresh_marker")
    assert recorder.pass_order(stale=False) == ("refresh_marker",)


def test_a_reversed_gap_interval_refuses_the_read() -> None:
    reversed_ref = "refs/clipper-invalidation-gaps/1765000000-1764000000"

    with pytest.raises(recorder.RecorderError, match="reversed interval"):
        recorder.coverage_cutoff([reversed_ref])


def test_the_cutoff_does_not_depend_on_ref_order() -> None:
    older = recorder.gap_ref(NOW - timedelta(hours=5), NOW - timedelta(hours=4))
    newer = recorder.gap_ref(NOW - timedelta(hours=2), NOW - timedelta(hours=1))

    assert recorder.coverage_cutoff([newer, older]) == recorder.coverage_cutoff([older, newer])


def test_a_bootstrap_after_a_gap_sets_the_cutoff() -> None:
    gap = recorder.gap_ref(NOW - timedelta(hours=5), NOW - timedelta(hours=4))
    boot = recorder.bootstrap_ref(NOW - timedelta(hours=1))

    assert recorder.coverage_cutoff([gap, boot]) == NOW - timedelta(hours=1)


def test_a_reversed_gap_interval_refuses_the_read() -> None:
    reversed_ref = "refs/clipper-invalidation-gaps/1765000000-1764000000"

    with pytest.raises(recorder.RecorderError, match="reversed interval"):
        recorder.coverage_cutoff([reversed_ref])


def test_the_cutoff_does_not_depend_on_ref_order() -> None:
    older = recorder.gap_ref(NOW - timedelta(hours=5), NOW - timedelta(hours=4))
    newer = recorder.gap_ref(NOW - timedelta(hours=2), NOW - timedelta(hours=1))

    assert recorder.coverage_cutoff([newer, older]) == recorder.coverage_cutoff([older, newer])


def test_a_bootstrap_after_a_gap_sets_the_cutoff() -> None:
    gap = recorder.gap_ref(NOW - timedelta(hours=5), NOW - timedelta(hours=4))
    boot = recorder.bootstrap_ref(NOW - timedelta(hours=1))

    assert recorder.coverage_cutoff([gap, boot]) == NOW - timedelta(hours=1)


def test_discovery_that_did_not_finish_refuses_the_pass() -> None:
    with pytest.raises(recorder.RecorderError, match="discovery is incomplete"):
        recorder.plan(
            snapshot(recorder.Listing(SHA, [comment()]), discovery_complete=False), owner_id=OWNER
        )


def test_an_empty_snapshot_without_discovery_evidence_refuses_the_pass() -> None:
    with pytest.raises(recorder.RecorderError, match="discovery is incomplete"):
        recorder.plan(snapshot(discovery_complete=False), owner_id=OWNER)


def test_an_unreadable_approval_does_not_read_as_an_absent_revoke() -> None:
    edited = comment()
    edited["updated_at"] = "2026-12-14T11:30:00Z"

    with pytest.raises(recorder.RecorderError, match="cannot be established"):
        recorder.plan(snapshot(recorder.Listing(SHA, [edited])), owner_id=OWNER)


def test_the_liveness_window_cannot_be_widened() -> None:
    with pytest.raises(recorder.RecorderError, match="fixed at one hour"):
        recorder.check_liveness(NOW, NOW - timedelta(minutes=5), limit=timedelta(hours=5))


def test_a_reversed_gap_interval_refuses_the_read() -> None:
    reversed_ref = "refs/clipper-invalidation-gaps/1765000000-1764000000"

    with pytest.raises(recorder.RecorderError, match="reversed interval"):
        recorder.coverage_cutoff([reversed_ref])


def test_the_cutoff_does_not_depend_on_ref_order() -> None:
    older = recorder.gap_ref(NOW - timedelta(hours=5), NOW - timedelta(hours=4))
    newer = recorder.gap_ref(NOW - timedelta(hours=2), NOW - timedelta(hours=1))

    assert recorder.coverage_cutoff([newer, older]) == recorder.coverage_cutoff([older, newer])


def test_a_bootstrap_after_a_gap_sets_the_cutoff() -> None:
    gap = recorder.gap_ref(NOW - timedelta(hours=5), NOW - timedelta(hours=4))
    boot = recorder.bootstrap_ref(NOW - timedelta(hours=1))

    assert recorder.coverage_cutoff([gap, boot]) == NOW - timedelta(hours=1)


def test_a_reversed_gap_interval_refuses_the_read() -> None:
    reversed_ref = "refs/clipper-invalidation-gaps/1765000000-1764000000"

    with pytest.raises(recorder.RecorderError, match="reversed interval"):
        recorder.coverage_cutoff([reversed_ref])


def test_the_cutoff_does_not_depend_on_ref_order() -> None:
    older = recorder.gap_ref(NOW - timedelta(hours=5), NOW - timedelta(hours=4))
    newer = recorder.gap_ref(NOW - timedelta(hours=2), NOW - timedelta(hours=1))

    assert recorder.coverage_cutoff([newer, older]) == recorder.coverage_cutoff([older, newer])


def test_a_bootstrap_after_a_gap_sets_the_cutoff() -> None:
    gap = recorder.gap_ref(NOW - timedelta(hours=5), NOW - timedelta(hours=4))
    boot = recorder.bootstrap_ref(NOW - timedelta(hours=1))

    assert recorder.coverage_cutoff([gap, boot]) == NOW - timedelta(hours=1)
