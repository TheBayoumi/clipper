"""The envelope: request fields, controls, and the wall between them."""

from __future__ import annotations

import json

import pytest

from clipper.dispatch_envelope import (
    EnvelopeError,
    validate_post_dispatch,
    validate_pre_dispatch,
    validate_request,
)

SHA = "a" * 40
DIGEST = "b" * 64
NONCE = "c" * 32
APPROVAL = "3011223344"

REQUEST = {
    "enabled": True,
    "confirm_production": True,
    "campaign_brief": "brief",
    "target_video_id": "video",
    "fresh_inference": False,
    "resume_from_run_id": 0,
    "editorial_acceptance_only": True,
    "max_gpu_seconds": 3600,
    "max_estimated_usd": 10,
    "request_reason": "reason",
    "request_nonce": "req-1",
}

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


def post(**changes: object) -> dict[str, object]:
    record: dict[str, object] = dict(CONTROLS)
    record.update(
        {
            "production_run_id": 9001,
            "production_run_attempt": 1,
            "workflow_identity": "test-owner/test-repo/production-pipeline.yml",
            "event_type": "workflow_dispatch",
            "dispatch_window_start": "2026-12-14T11:00:00Z",
            "dispatch_window_end": "2026-12-14T11:05:00Z",
        }
    )
    record.update(changes)
    return record


def test_a_valid_envelope_is_accepted() -> None:
    parsed = validate_pre_dispatch(json.dumps(REQUEST), json.dumps(CONTROLS))

    assert parsed["controls"]["approval_id"] == APPROVAL


def test_a_duplicate_key_is_refused() -> None:
    raw = '{"enabled": true, "enabled": true, "confirm_production": true}'

    with pytest.raises(EnvelopeError, match="duplicate key"):
        validate_request(raw)


def test_a_digest_inside_the_request_is_refused() -> None:
    contaminated = {**REQUEST, "request_sha256": DIGEST}

    with pytest.raises(EnvelopeError, match="unknown fields"):
        validate_request(json.dumps(contaminated))


def test_an_approval_inside_the_request_is_refused() -> None:
    contaminated = {**REQUEST, "approval_id": APPROVAL}

    with pytest.raises(EnvelopeError, match="unknown fields"):
        validate_request(json.dumps(contaminated))


def test_a_missing_request_field_is_refused() -> None:
    incomplete = dict(REQUEST)
    del incomplete["request_nonce"]

    with pytest.raises(EnvelopeError, match="missing"):
        validate_request(json.dumps(incomplete))


def test_the_request_field_names_match_the_authoritative_schema() -> None:
    from clipper.dispatch_envelope import REQUEST_FIELDS

    assert set(REQUEST_FIELDS) == {
        "enabled",
        "confirm_production",
        "campaign_brief",
        "target_video_id",
        "fresh_inference",
        "resume_from_run_id",
        "editorial_acceptance_only",
        "max_gpu_seconds",
        "max_estimated_usd",
        "request_reason",
        "request_nonce",
    }


def test_a_null_resume_from_run_id_is_accepted() -> None:
    validate_request(json.dumps({**REQUEST, "resume_from_run_id": None}))


def test_a_negative_resume_from_run_id_is_refused() -> None:
    with pytest.raises(EnvelopeError, match="resume_from_run_id"):
        validate_request(json.dumps({**REQUEST, "resume_from_run_id": -1}))


def test_a_boolean_budget_is_refused() -> None:
    with pytest.raises(EnvelopeError, match="must be a number"):
        validate_request(json.dumps({**REQUEST, "max_gpu_seconds": True}))


def test_a_non_finite_budget_is_refused() -> None:
    with pytest.raises(EnvelopeError, match="finite"):
        validate_request(json.dumps({**REQUEST, "max_estimated_usd": float("inf")}))


def test_a_shared_key_is_refused() -> None:
    shared = {**CONTROLS, "request_nonce": "req-1"}

    # The field sets are disjoint, so a shared key is caught as an unknown control
    # before the explicit overlap check can see it. Either refusal is correct.
    with pytest.raises(EnvelopeError):
        validate_pre_dispatch(json.dumps(REQUEST), json.dumps(shared))


def test_a_second_attempt_is_not_admitted() -> None:
    with pytest.raises(EnvelopeError, match="must be 1"):
        validate_pre_dispatch(
            json.dumps(REQUEST), json.dumps({**CONTROLS, "authoriser_run_attempt": 2})
        )


def test_a_reservation_from_another_approval_is_refused() -> None:
    foreign = {**CONTROLS, "reservation_ref": "refs/clipper-mints/production-request/3011223345"}

    with pytest.raises(EnvelopeError, match="does not belong"):
        validate_pre_dispatch(json.dumps(REQUEST), json.dumps(foreign))


def test_a_post_dispatch_record_reproducing_the_identity_is_accepted() -> None:
    parsed = validate_pre_dispatch(json.dumps(REQUEST), json.dumps(CONTROLS))

    record = validate_post_dispatch(json.dumps(post()), parsed["controls"])

    assert record["production_run_id"] == 9001


def test_a_post_dispatch_record_that_changes_the_digest_is_refused() -> None:
    parsed = validate_pre_dispatch(json.dumps(REQUEST), json.dumps(CONTROLS))

    with pytest.raises(EnvelopeError, match="inherited identity differs"):
        validate_post_dispatch(json.dumps(post(request_sha256="d" * 64)), parsed["controls"])


def test_a_scheduled_production_run_is_not_admitted() -> None:
    parsed = validate_pre_dispatch(json.dumps(REQUEST), json.dumps(CONTROLS))

    with pytest.raises(EnvelopeError, match="workflow_dispatch"):
        validate_post_dispatch(json.dumps(post(event_type="schedule")), parsed["controls"])


def test_a_reversed_dispatch_window_is_refused() -> None:
    parsed = validate_pre_dispatch(json.dumps(REQUEST), json.dumps(CONTROLS))
    reversed_window = post(
        dispatch_window_start="2026-12-14T11:05:00Z", dispatch_window_end="2026-12-14T11:00:00Z"
    )

    with pytest.raises(EnvelopeError, match="ends before it starts"):
        validate_post_dispatch(json.dumps(reversed_window), parsed["controls"])
