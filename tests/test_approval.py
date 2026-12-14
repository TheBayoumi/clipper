"""The owner's approval of one exact commit, read from commit comments."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from clipper import approval
from clipper.identity_records import FailureRecord, RecordError

SHA = "a" * 40
OTHER = "c" * 40
DIGEST = "b" * 64
OWNER = 107598562
STRANGER = 999
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
APPROVED = f"/clipper approve-production\nrequest_sha256={DIGEST}"


def comment(
    body: str = APPROVED,
    *,
    comment_id: int = 3011223344,
    author: int | None = OWNER,
    commit: str = SHA,
    created: datetime | None = None,
    updated: datetime | None = None,
    edits: list[object] | None = None,
    edit_metadata: bool = True,
) -> dict[str, object]:
    stamp = created or NOW - timedelta(hours=1)
    edited = updated or stamp
    payload: dict[str, object] = {
        "id": comment_id,
        "user": {"id": author, "login": "someone"} if author is not None else {"login": "x"},
        "commit_id": commit,
        "body": body,
        "created_at": stamp.isoformat().replace("+00:00", "Z"),
        "updated_at": edited.isoformat().replace("+00:00", "Z"),
    }
    if edit_metadata:
        payload["user_content_edits"] = edits if edits is not None else []
        payload["last_edited_at"] = None
    return payload


def current(
    comments: list[dict[str, object]],
    *,
    invalidated: tuple[str, ...] = (),
    **changes: object,
) -> approval.Approval:
    arguments: dict[str, object] = {
        "owner_id": OWNER,
        "approved_sha": SHA,
        "now": NOW,
        "invalidated": invalidated,
    }
    arguments.update(changes)
    return approval.current_approval(comments, **arguments)  # type: ignore[arg-type]


def test_an_owner_approval_of_this_commit_is_current() -> None:
    result = current([comment()])

    assert result.approved_sha == SHA
    assert result.request_sha256 == DIGEST
    assert result.approval_id == "3011223344"


def test_a_strangers_approval_is_ignored() -> None:
    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([comment(author=STRANGER)])


def test_a_comment_without_a_numeric_author_is_ignored() -> None:
    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([comment(author=None)])


def test_an_approval_of_another_commit_does_not_count() -> None:
    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([comment(commit=OTHER)])


def test_a_later_comment_on_another_commit_does_not_touch_the_approval() -> None:
    unrelated = comment(
        "thanks", comment_id=3011223400, commit=OTHER, created=NOW - timedelta(minutes=5)
    )

    assert current([comment(), unrelated]).approval_id == "3011223344"


def test_a_revoke_on_another_commit_does_not_cancel_the_approval() -> None:
    revoke = comment(
        "/clipper revoke-production approval_id=3011223344",
        comment_id=3011223401,
        commit=OTHER,
        created=NOW - timedelta(minutes=5),
    )

    assert current([comment(), revoke]).approval_id == "3011223344"


def test_an_edited_approval_is_not_an_approval() -> None:
    edited = comment(updated=NOW - timedelta(minutes=30))

    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([edited])


def test_a_same_second_edit_is_caught_by_the_edit_metadata() -> None:
    edited = comment(edits=[{"editedAt": NOW.isoformat()}])

    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([edited])


def test_an_approval_whose_edit_history_is_unknown_is_refused() -> None:
    opaque = comment(edit_metadata=False)

    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([opaque])


def test_an_ordinary_owner_comment_does_not_void_the_approval() -> None:
    thanks = comment("thanks", comment_id=3011223402, created=NOW - timedelta(minutes=5))

    assert current([comment(), thanks]).approval_id == "3011223344"


def test_a_later_approval_replaces_the_earlier_one() -> None:
    second = comment(comment_id=3011223403, created=NOW - timedelta(minutes=2))

    assert current([comment(), second]).approval_id == "3011223403"


def test_a_revoke_comment_cancels_the_approval() -> None:
    revoke = comment(
        "/clipper revoke-production approval_id=3011223344",
        comment_id=3011223404,
        created=NOW - timedelta(minutes=10),
    )

    with pytest.raises(approval.ApprovalError, match="no current approval"):
        current([comment(), revoke])


def test_a_revoke_for_another_approval_does_not_cancel_this_one() -> None:
    revoke = comment(
        "/clipper revoke-production approval_id=9999999999",
        comment_id=3011223405,
        created=NOW - timedelta(minutes=10),
    )

    assert current([comment(), revoke]).approval_id == "3011223344"


@pytest.mark.parametrize("order", ["approval-first", "revoke-first"])
def test_a_same_second_approval_and_revoke_are_ambiguous(order: str) -> None:
    stamp = NOW - timedelta(minutes=10)
    approving = comment(comment_id=3011223406, created=stamp, updated=stamp)
    revoking = comment(
        "/clipper revoke-production approval_id=3011223406",
        comment_id=3011223407,
        created=stamp,
        updated=stamp,
    )
    comments = [approving, revoking] if order == "approval-first" else [revoking, approving]

    with pytest.raises(approval.ApprovalError, match="malformed or its order is unknown"):
        current(comments)


def test_a_malformed_newer_approval_command_fails_closed() -> None:
    broken = comment(
        "request_sha256=" + DIGEST, comment_id=3011223408, created=NOW - timedelta(minutes=5)
    )
    broken["body"] = "/clipper approve-production\nrequest_sha256=short"

    with pytest.raises(approval.ApprovalError, match="malformed"):
        current([comment(), broken])


def test_a_malformed_older_approval_command_does_not_block_a_later_one() -> None:
    broken = comment(comment_id=3011223409, created=NOW - timedelta(hours=2))
    broken["body"] = "/clipper approve-production\nrequest_sha256=short"

    assert current([broken, comment()]).approval_id == "3011223344"


@pytest.mark.parametrize(
    "body",
    [
        f" {APPROVED}",
        f"/clipper approve-production\nrequest_sha256={DIGEST} ",
        f"/clipper approve-production\u2028request_sha256={DIGEST}",
        f"/clipper approve-production request_sha256={DIGEST}",
        "/clipper approve-production\n",
        f"/clipper approve-production\nrequest_sha256={DIGEST}\nextra",
    ],
)
def test_the_command_grammar_is_exact(body: str) -> None:
    with pytest.raises(approval.ApprovalError):
        current([comment(body)])


def test_a_trailing_newline_is_accepted() -> None:
    assert current([comment(APPROVED + "\n")]).approval_id == "3011223344"


def test_a_malformed_revoke_fails_closed_rather_than_being_ignored() -> None:
    # It cannot be read as a revoke, and ignoring it would leave a possibly
    # revoked approval live, which is the unsafe direction.
    revoke = comment(
        "/clipper revoke-production3011223344",
        comment_id=3011223410,
        created=NOW - timedelta(minutes=10),
    )

    with pytest.raises(approval.ApprovalError, match="malformed"):
        current([comment(), revoke])


def test_an_approval_older_than_the_window_is_refused() -> None:
    stale = comment(
        created=NOW - timedelta(hours=72, seconds=1), updated=NOW - timedelta(hours=72, seconds=1)
    )

    with pytest.raises(approval.ApprovalError, match="older than the freshness window"):
        current([stale])


def test_an_approval_at_exactly_the_window_is_accepted() -> None:
    edge = comment(created=NOW - timedelta(hours=72), updated=NOW - timedelta(hours=72))

    assert current([edge]).approval_id == "3011223344"


def test_an_approval_dated_in_the_future_is_refused() -> None:
    future = comment(created=NOW + timedelta(hours=1), updated=NOW + timedelta(hours=1))

    with pytest.raises(approval.ApprovalError, match="future"):
        current([future])


def test_a_naive_comment_timestamp_is_refused() -> None:
    naive = comment()
    naive["created_at"] = "2026-12-14T11:00:00"
    naive["updated_at"] = "2026-12-14T11:00:00"

    with pytest.raises(approval.ApprovalError, match="timezone"):
        current([naive])


def test_a_naive_evaluation_clock_is_refused() -> None:
    with pytest.raises(approval.ApprovalError, match="timezone"):
        current([comment()], now=datetime(2026, 12, 14, 12, 0))


def test_the_freshness_window_cannot_be_widened() -> None:
    with pytest.raises(approval.ApprovalError, match="fixed at 72 hours"):
        current([comment()], max_age=timedelta(days=7))


def test_an_approval_the_ledger_records_as_invalidated_is_refused() -> None:
    with pytest.raises(approval.ApprovalError, match="invalidated"):
        current([comment()], invalidated={"3011223344"})


def test_an_approval_the_ledger_does_not_list_is_accepted() -> None:
    assert current([comment()], invalidated={"9999"}).approval_id == "3011223344"


def test_a_short_commit_is_refused() -> None:
    with pytest.raises(approval.ApprovalError, match="full SHA"):
        current([comment()], approved_sha="abc")


def test_the_approval_id_satisfies_the_record_contract() -> None:
    record = FailureRecord.from_payload(
        {
            "protocol": "1.0",
            "approval_id": current([comment()]).approval_id,
            "stage": "authorise",
            "reason_code": "request_malformed",
            "observed_at": NOW.isoformat(),
        }
    )

    assert record.approval_id == "3011223344"

    with pytest.raises(RecordError, match="approval_id"):
        FailureRecord.from_payload(
            {
                "protocol": "1.0",
                "approval_id": "../refs/heads/main",
                "stage": "authorise",
                "reason_code": "request_malformed",
                "observed_at": NOW.isoformat(),
            }
        )


def evaluate(comments: list[dict[str, object]], **changes: object) -> approval.ApprovalEvaluation:
    arguments: dict[str, object] = {
        "owner_id": OWNER,
        "approved_sha": SHA,
        "now": NOW,
        "invalidated": frozenset(),
    }
    arguments.update(changes)
    return approval.evaluate_approval(comments, **arguments)  # type: ignore[arg-type]


def test_a_revoke_reports_the_approval_the_ledger_must_record() -> None:
    revoke = comment(
        "/clipper revoke-production approval_id=3011223344",
        comment_id=3011223404,
        created=NOW - timedelta(minutes=10),
    )

    evaluation = evaluate([comment(), revoke])

    assert evaluation.current is None
    assert evaluation.newly_invalidated == frozenset({"3011223344"})
    assert evaluation.rejection_reason == "the owner has no current approval for this commit"


def test_a_superseding_approval_reports_the_one_it_replaced() -> None:
    second = comment(comment_id=3011223403, created=NOW - timedelta(minutes=2))

    evaluation = evaluate([comment(), second])

    assert evaluation.current is not None
    assert evaluation.current.approval_id == "3011223403"
    assert evaluation.newly_invalidated == frozenset({"3011223344"})


def test_an_ambiguous_pair_reports_only_the_approval_identity() -> None:
    stamp = NOW - timedelta(minutes=30)
    approving = comment(comment_id=3011223413, created=stamp, updated=stamp)
    revoking = comment(
        "/clipper revoke-production approval_id=3011223413",
        comment_id=3011223414,
        created=stamp,
        updated=stamp,
    )

    evaluation = evaluate([approving, revoking])

    assert evaluation.current is None
    # The revoke's own comment id is not an approval identity.
    assert evaluation.newly_invalidated == frozenset({"3011223413"})


def test_a_clean_approval_invalidates_nothing() -> None:
    assert evaluate([comment()]).newly_invalidated == frozenset()


def evaluate(comments: list[dict[str, object]], **changes: object) -> approval.ApprovalEvaluation:
    arguments: dict[str, object] = {
        "owner_id": OWNER,
        "approved_sha": SHA,
        "now": NOW,
        "invalidated": frozenset(),
    }
    arguments.update(changes)
    return approval.evaluate_approval(comments, **arguments)  # type: ignore[arg-type]


def test_a_revoke_reports_the_approval_the_ledger_must_record() -> None:
    revoke = comment(
        "/clipper revoke-production approval_id=3011223344",
        comment_id=3011223404,
        created=NOW - timedelta(minutes=10),
    )

    evaluation = evaluate([comment(), revoke])

    assert evaluation.current is None
    assert evaluation.newly_invalidated == frozenset({"3011223344"})
    assert evaluation.rejection_reason == "the owner has no current approval for this commit"


def test_a_superseding_approval_reports_the_one_it_replaced() -> None:
    second = comment(comment_id=3011223403, created=NOW - timedelta(minutes=2))

    evaluation = evaluate([comment(), second])

    assert evaluation.current is not None
    assert evaluation.current.approval_id == "3011223403"
    assert evaluation.newly_invalidated == frozenset({"3011223344"})


def test_an_ambiguous_pair_reports_only_the_approval_identity() -> None:
    stamp = NOW - timedelta(minutes=30)
    approving = comment(comment_id=3011223413, created=stamp, updated=stamp)
    revoking = comment(
        "/clipper revoke-production approval_id=3011223413",
        comment_id=3011223414,
        created=stamp,
        updated=stamp,
    )

    evaluation = evaluate([approving, revoking])

    assert evaluation.current is None
    # The revoke's own comment id is not an approval identity.
    assert evaluation.newly_invalidated == frozenset({"3011223413"})


def test_a_clean_approval_invalidates_nothing() -> None:
    assert evaluate([comment()]).newly_invalidated == frozenset()


def test_a_structurally_malformed_comment_record_refuses_the_evaluation() -> None:
    with pytest.raises(approval.ApprovalError, match="structurally malformed"):
        current([comment(), "not a comment"])  # type: ignore[list-item]


def test_a_structurally_malformed_comment_record_refuses_the_evaluation() -> None:
    with pytest.raises(approval.ApprovalError, match="structurally malformed"):
        current([comment(), "not a comment"])  # type: ignore[list-item]


def test_an_ambiguous_group_also_invalidates_the_approval_it_replaced() -> None:
    stamp = NOW - timedelta(minutes=30)
    first = comment(
        comment_id=3011223420, created=NOW - timedelta(hours=1), updated=NOW - timedelta(hours=1)
    )
    approving = comment(comment_id=3011223421, created=stamp, updated=stamp)
    revoking = comment(
        "/clipper revoke-production approval_id=3011223421",
        comment_id=3011223422,
        created=stamp,
        updated=stamp,
    )

    evaluation = evaluate([first, approving, revoking])

    assert evaluation.current is None
    assert evaluation.newly_invalidated == frozenset({"3011223420", "3011223421"})


def test_unverifiable_evidence_stays_set_after_a_later_valid_approval() -> None:
    opaque = comment(comment_id=3011223430, created=NOW - timedelta(hours=2), edit_metadata=False)
    later = comment(comment_id=3011223431, created=NOW - timedelta(minutes=5))

    evaluation = approval.evaluate_approval(
        [opaque, later],
        owner_id=OWNER,
        approved_sha=SHA,
        now=NOW,
        invalidated=frozenset(),
    )

    assert evaluation.current is not None
    assert evaluation.current.approval_id == "3011223431"


def test_unverifiable_history_is_visible_to_the_recorder() -> None:
    opaque = comment(comment_id=3011223432, created=NOW - timedelta(hours=2))
    del opaque["user_content_edits"]
    later = comment(comment_id=3011223433, created=NOW - timedelta(minutes=5))

    observed = approval.observed_invalidations([opaque, later], owner_id=OWNER, approved_sha=SHA)

    assert observed.unverifiable is True


def test_a_missing_timestamp_is_unverifiable_evidence() -> None:
    broken = comment()
    del broken["created_at"]

    with pytest.raises(approval.UnverifiableEvidence):
        approval.current_approval(
            [broken], owner_id=OWNER, approved_sha=SHA, now=NOW, invalidated=frozenset()
        )


def test_unverifiable_history_stays_set_after_a_later_valid_approval() -> None:
    opaque = comment(comment_id=3011223430, created=NOW - timedelta(hours=2), edit_metadata=False)
    later = comment(comment_id=3011223431, created=NOW - timedelta(minutes=5))

    observed = approval.observed_invalidations([opaque, later], owner_id=OWNER, approved_sha=SHA)

    assert observed.unverifiable is True
    # An unreadable approval is not itself an invalidation: nothing is recorded.
    assert observed.ids == frozenset()


def test_a_missing_timestamp_is_unverifiable_evidence() -> None:
    broken = comment()
    del broken["created_at"]

    with pytest.raises(approval.UnverifiableEvidence):
        approval.current_approval(
            [broken], owner_id=OWNER, approved_sha=SHA, now=NOW, invalidated=frozenset()
        )


def test_unverifiable_evidence_stays_set_after_a_later_valid_approval() -> None:
    opaque = comment(comment_id=3011223430, created=NOW - timedelta(hours=2), edit_metadata=False)
    later = comment(comment_id=3011223431, created=NOW - timedelta(minutes=5))

    evaluation = approval.evaluate_approval(
        [opaque, later],
        owner_id=OWNER,
        approved_sha=SHA,
        now=NOW,
        invalidated=frozenset(),
    )

    assert evaluation.current is not None
    assert evaluation.current.approval_id == "3011223431"


def test_unverifiable_history_is_visible_to_the_recorder() -> None:
    opaque = comment(comment_id=3011223432, created=NOW - timedelta(hours=2))
    del opaque["user_content_edits"]
    later = comment(comment_id=3011223433, created=NOW - timedelta(minutes=5))

    observed = approval.observed_invalidations([opaque, later], owner_id=OWNER, approved_sha=SHA)

    assert observed.unverifiable is True


def test_a_missing_timestamp_is_unverifiable_evidence() -> None:
    broken = comment()
    del broken["created_at"]

    with pytest.raises(approval.UnverifiableEvidence):
        approval.current_approval(
            [broken], owner_id=OWNER, approved_sha=SHA, now=NOW, invalidated=frozenset()
        )


def test_unverifiable_history_stays_set_after_a_later_valid_approval() -> None:
    opaque = comment(comment_id=3011223430, created=NOW - timedelta(hours=2), edit_metadata=False)
    later = comment(comment_id=3011223431, created=NOW - timedelta(minutes=5))

    observed = approval.observed_invalidations([opaque, later], owner_id=OWNER, approved_sha=SHA)

    assert observed.unverifiable is True
    # An unreadable approval is not itself an invalidation: nothing is recorded.
    assert observed.ids == frozenset()


def test_a_missing_timestamp_is_unverifiable_evidence() -> None:
    broken = comment()
    del broken["created_at"]

    with pytest.raises(approval.UnverifiableEvidence):
        approval.current_approval(
            [broken], owner_id=OWNER, approved_sha=SHA, now=NOW, invalidated=frozenset()
        )


def test_a_structurally_malformed_comment_record_refuses_the_evaluation() -> None:
    with pytest.raises(approval.ApprovalError, match="structurally malformed"):
        current([comment(), "not a comment"])  # type: ignore[list-item]


def test_a_structurally_malformed_comment_record_refuses_the_evaluation() -> None:
    with pytest.raises(approval.ApprovalError, match="structurally malformed"):
        current([comment(), "not a comment"])  # type: ignore[list-item]


def test_an_ambiguous_group_also_invalidates_the_approval_it_replaced() -> None:
    stamp = NOW - timedelta(minutes=30)
    first = comment(
        comment_id=3011223420, created=NOW - timedelta(hours=1), updated=NOW - timedelta(hours=1)
    )
    approving = comment(comment_id=3011223421, created=stamp, updated=stamp)
    revoking = comment(
        "/clipper revoke-production approval_id=3011223421",
        comment_id=3011223422,
        created=stamp,
        updated=stamp,
    )

    evaluation = evaluate([first, approving, revoking])

    assert evaluation.current is None
    assert evaluation.newly_invalidated == frozenset({"3011223420", "3011223421"})
