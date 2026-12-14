"""C4: the grant is written for the run that exists, and only that run."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from clipper.grant_publication import GrantError, grant_is_live, grant_payload

SHA = "a" * 40
DIGEST = "b" * 64
NONCE = "c" * 32
APPROVAL = "3011223344"
NOW = datetime(2026, 12, 14, 11, 0, tzinfo=UTC)

CONTROLS = {
    "protocol": "1.0",
    "approval_id": APPROVAL,
    "approved_sha": SHA,
    "request_sha256": DIGEST,
    "reservation_ref": f"refs/clipper-mints/production-request/{APPROVAL}",
    "dispatch_ref": f"refs/tags/clipper-dispatch/{APPROVAL}",
    "mint_nonce": NONCE,
    "authoriser_run_id": 42,
    "authoriser_run_attempt": 1,
    "target_workflow": "production-pipeline.yml",
    "expected_event": "workflow_dispatch",
}


def record(**changes: object) -> str:
    payload: dict[str, object] = dict(CONTROLS)
    payload.update(
        {
            "production_run_id": 9001,
            "production_run_attempt": 1,
            "workflow_identity": "test-owner/test-repo/production-pipeline.yml",
            "event_type": "workflow_dispatch",
            "dispatch_window_start": "2026-12-14T11:00:00Z",
            "dispatch_window_end": "2026-12-14T11:05:00Z",
        }
    )
    payload.update(changes)
    return json.dumps(payload)


def test_the_grant_carries_the_run_and_the_identity() -> None:
    grant = grant_payload(CONTROLS, record(), expected_run_id=9001, issued_at=NOW)

    assert grant["production_run_id"] == 9001
    assert grant["approval_id"] == APPROVAL
    assert grant["mint_nonce"] == NONCE
    assert grant["expires_at"] == (NOW + timedelta(minutes=60)).isoformat()


def test_a_record_for_another_run_is_refused() -> None:
    with pytest.raises(GrantError, match="does not describe the dispatched run"):
        grant_payload(CONTROLS, record(production_run_id=9002), expected_run_id=9001, issued_at=NOW)


def test_a_changed_digest_is_refused() -> None:
    with pytest.raises(GrantError, match="inherited identity differs"):
        grant_payload(
            CONTROLS, record(request_sha256="d" * 64), expected_run_id=9001, issued_at=NOW
        )


def test_a_scheduled_run_is_refused() -> None:
    with pytest.raises(GrantError, match="workflow_dispatch"):
        grant_payload(CONTROLS, record(event_type="schedule"), expected_run_id=9001, issued_at=NOW)


def test_a_second_production_attempt_is_refused() -> None:
    with pytest.raises(GrantError, match="must be 1"):
        grant_payload(
            CONTROLS, record(production_run_attempt=2), expected_run_id=9001, issued_at=NOW
        )


def test_a_naive_issue_time_is_refused() -> None:
    with pytest.raises(GrantError, match="timezone"):
        grant_payload(
            CONTROLS, record(), expected_run_id=9001, issued_at=datetime(2026, 12, 14, 11)
        )


def test_a_grant_inside_its_life_is_live() -> None:
    grant = grant_payload(CONTROLS, record(), expected_run_id=9001, issued_at=NOW)

    assert grant_is_live(grant, NOW + timedelta(minutes=59)) is True


def test_a_grant_past_its_life_is_not_live() -> None:
    grant = grant_payload(CONTROLS, record(), expected_run_id=9001, issued_at=NOW)

    assert grant_is_live(grant, NOW + timedelta(minutes=60)) is False


def test_a_grant_without_an_expiry_is_refused() -> None:
    with pytest.raises(GrantError, match="no expiry"):
        grant_is_live({"approval_id": APPROVAL}, NOW)
