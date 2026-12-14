"""The versioned record contract: strict on both sides, identical digest."""

from __future__ import annotations

import json

import pytest

from clipper import identity_records

SHA = "a" * 40
DIGEST = "b" * 64
TAG_OBJECT = "c" * 40


def reservation(**changes: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "protocol": "1.0",
        "approval_id": "3011223344",
        "approved_sha": SHA,
        "request_sha256": DIGEST,
        "dispatch_ref": "refs/tags/clipper-hilp-" + SHA,
        "tag_object_sha": TAG_OBJECT,
        "approved_at": "2026-12-14T09:00:00Z",
        "expires_at": "2026-12-14T10:00:00Z",
        "max_gpu_seconds": 21600,
        "max_estimated_usd": 10,
    }
    payload.update(changes)
    return payload


def grant(**changes: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "protocol": "1.0",
        "approval_id": "3011223344",
        "approved_sha": SHA,
        "request_sha256": DIGEST,
        "reservation_ref": "refs/clipper-mints/production-request/3011223344",
        "dispatch_ref": "refs/tags/clipper-hilp-" + SHA,
        "run_id": 123456,
        "run_attempt": 1,
        "issued_at": "2026-12-14T09:05:00Z",
        "expires_at": "2026-12-14T10:05:00Z",
        "max_gpu_seconds": 21600,
        "max_estimated_usd": 10,
    }
    payload.update(changes)
    return payload


def test_every_record_round_trips_through_its_payload() -> None:
    for record in (
        identity_records.ReservationRecord.from_payload(reservation()),
        identity_records.GrantRecord.from_payload(grant()),
        identity_records.FailureRecord.from_payload(
            {
                "protocol": "1.0",
                "approval_id": "3011223344",
                "stage": "grant-publish",
                "reason_code": "uncertain-write",
                "observed_at": "2026-12-14T09:06:00Z",
            }
        ),
    ):
        assert type(record).from_payload(record.to_payload()) == record


def test_an_unknown_field_is_rejected_in_every_record() -> None:
    with pytest.raises(identity_records.RecordError, match="unknown fields"):
        identity_records.ReservationRecord.from_payload(reservation(surprise="value"))
    with pytest.raises(identity_records.RecordError, match="unknown fields"):
        identity_records.GrantRecord.from_payload(grant(surprise="value"))
    with pytest.raises(identity_records.RecordError, match="unknown fields"):
        identity_records.FailureRecord.from_payload(
            {
                "protocol": "1.0",
                "approval_id": "3011223344",
                "stage": "grant-publish",
                "reason_code": "uncertain-write",
                "observed_at": "2026-12-14T09:06:00Z",
                "surprise": 1,
            }
        )


def test_a_missing_field_is_rejected() -> None:
    payload = grant()
    del payload["request_sha256"]

    with pytest.raises(identity_records.RecordError, match="missing"):
        identity_records.GrantRecord.from_payload(payload)


@pytest.mark.parametrize("protocol", ["2.0", "1", "", None])
def test_an_unsupported_protocol_is_rejected(protocol: object) -> None:
    with pytest.raises(identity_records.RecordError):
        identity_records.GrantRecord.from_payload(grant(protocol=protocol))


def test_a_newer_minor_version_is_accepted() -> None:
    record = identity_records.GrantRecord.from_payload(grant(protocol="1.7"))

    assert record.run_attempt == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("approval_id", "42:3011223344"),
        ("approved_sha", "abc"),
        ("request_sha256", "short"),
        ("run_id", 0),
        ("run_attempt", True),
        ("max_gpu_seconds", -1),
        ("max_estimated_usd", "10"),
        ("dispatch_ref", ""),
    ],
)
def test_a_field_that_breaks_the_contract_is_rejected(field: str, value: object) -> None:
    with pytest.raises(identity_records.RecordError):
        identity_records.GrantRecord.from_payload(grant(**{field: value}))


def test_the_canonical_digest_ignores_key_order_and_whitespace() -> None:
    one = b'{"b": 1, "a": {"y": 2, "x": 3}}'
    two = b'{\n  "a": {"x": 3, "y": 2},\n  "b": 1\n}'

    assert identity_records.canonical_request_digest(
        one
    ) == identity_records.canonical_request_digest(two)


def test_the_canonical_digest_changes_when_a_ceiling_changes() -> None:
    before = identity_records.canonical_request_digest(b'{"max_estimated_usd": 10}')
    after = identity_records.canonical_request_digest(b'{"max_estimated_usd": 999999}')

    assert before != after


@pytest.mark.parametrize("raw", [b"not json", b"[1, 2]", b"", b"null"])
def test_a_request_that_is_not_an_object_has_no_digest(raw: bytes) -> None:
    with pytest.raises(identity_records.RecordError):
        identity_records.canonical_request_digest(raw)


def test_the_digest_is_a_sha256_of_the_canonical_bytes() -> None:
    digest = identity_records.canonical_request_digest(b'{"a": 1}')

    assert digest == identity_records.canonical_request_digest(json.dumps({"a": 1}).encode())
    assert len(digest) == 64
