"""The durable invalidation ledger: refs the authoriser appends and reads."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from clipper import approval, approval_ledger

SHA = "a" * 40
DIGEST = "b" * 64
OWNER = 107598562
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


def test_the_ledger_ref_carries_the_approval_id() -> None:
    assert approval_ledger.ledger_ref("3011223344") == "refs/clipper-invalidations/3011223344"


@pytest.mark.parametrize("bad", ["0", "03011223344", "42-123", "../main", ""])
def test_a_non_canonical_id_cannot_be_recorded(bad: str) -> None:
    with pytest.raises(approval_ledger.LedgerError, match="canonical"):
        approval_ledger.ledger_ref(bad)


def test_the_ledger_reports_what_it_records() -> None:
    refs = [
        "refs/clipper-invalidations/3011223344",
        "refs/clipper-mints/production-request/" + "d" * 64,
        "refs/heads/main",
    ]

    assert approval_ledger.invalidated(refs) == frozenset({"3011223344"})


def test_an_empty_ledger_records_nothing() -> None:
    assert approval_ledger.invalidated([]) == frozenset()


def test_a_ref_inside_the_namespace_that_is_not_an_id_refuses_the_read() -> None:
    with pytest.raises(approval_ledger.LedgerError, match="not an approval id"):
        approval_ledger.invalidated(["refs/clipper-invalidations/not-a-number"])


def test_the_ledger_refuses_an_approval_whose_invalidating_comment_was_deleted() -> None:
    recorded = approval_ledger.invalidated(["refs/clipper-invalidations/3011223344"])
    surviving = [
        {
            "id": 3011223344,
            "user": {"id": OWNER},
            "commit_id": SHA,
            "body": f"/clipper approve-production\nrequest_sha256={DIGEST}",
            "created_at": "2026-12-14T11:00:00Z",
            "updated_at": "2026-12-14T11:00:00Z",
            "user_content_edits": [],
        }
    ]

    with pytest.raises(approval.ApprovalError, match="invalidated"):
        approval.current_approval(
            surviving, owner_id=OWNER, approved_sha=SHA, now=NOW, invalidated=recorded
        )
