"""Reconciliation matches on the pre-dispatch identity and nothing else."""

from __future__ import annotations

import pytest

from clipper.dispatch_reconciliation import (
    PreDispatchIdentity,
    ReconciliationError,
    matches,
    reconcile,
)

SHA = "a" * 40
DIGEST = "b" * 64
NONCE = "c" * 32
IDENTITY = PreDispatchIdentity(
    approval_id="3011223344",
    approved_sha=SHA,
    request_sha256=DIGEST,
    reservation_ref="refs/clipper-mints/production-request/3011223344",
    mint_nonce=NONCE,
)


def run(**changes: object) -> dict[str, object]:
    candidate: dict[str, object] = {
        "id": 9001,
        "approval_id": IDENTITY.approval_id,
        "approved_sha": IDENTITY.approved_sha,
        "request_sha256": IDENTITY.request_sha256,
        "reservation_ref": IDENTITY.reservation_ref,
        "mint_nonce": IDENTITY.mint_nonce,
    }
    candidate.update(changes)
    return candidate


def test_a_full_identity_match_reconciles() -> None:
    assert reconcile(IDENTITY, [run()]) == "run 9001"


def test_a_candidate_missing_a_field_is_not_a_match() -> None:
    partial = run()
    del partial["mint_nonce"]

    assert matches(IDENTITY, partial) is False
    with pytest.raises(ReconciliationError, match="uncertain"):
        reconcile(IDENTITY, [partial])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("approval_id", "3011223345"),
        ("approved_sha", "d" * 40),
        ("request_sha256", "e" * 64),
        ("reservation_ref", "refs/clipper-mints/production-request/3011223345"),
        ("mint_nonce", "f" * 32),
    ],
)
def test_one_wrong_field_breaks_the_match(field: str, value: object) -> None:
    assert matches(IDENTITY, run(**{field: value})) is False


def test_no_candidate_is_uncertain_not_absent() -> None:
    with pytest.raises(ReconciliationError, match="uncertain"):
        reconcile(IDENTITY, [])


def test_two_matching_runs_refuse() -> None:
    with pytest.raises(ReconciliationError, match="2 runs match"):
        reconcile(IDENTITY, [run(), run(id=9002)])


def test_a_matched_run_without_an_id_refuses() -> None:
    with pytest.raises(ReconciliationError, match="no numeric id"):
        reconcile(IDENTITY, [run(id="9001")])


@pytest.mark.parametrize(
    "changes",
    [
        {"approval_id": "0"},
        {"approval_id": "03011223344"},
        {"approved_sha": "abc"},
        {"request_sha256": "short"},
        {"reservation_ref": "refs/clipper-mints/production-request/3011223345"},
        {"mint_nonce": "nothex"},
    ],
)
def test_an_invalid_identity_is_refused(changes: dict[str, object]) -> None:
    values: dict[str, object] = {
        "approval_id": IDENTITY.approval_id,
        "approved_sha": IDENTITY.approved_sha,
        "request_sha256": IDENTITY.request_sha256,
        "reservation_ref": IDENTITY.reservation_ref,
        "mint_nonce": IDENTITY.mint_nonce,
    }
    values.update(changes)

    with pytest.raises(ReconciliationError):
        PreDispatchIdentity(**values)  # type: ignore[arg-type]
