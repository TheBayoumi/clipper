"""C4: publish the grant for the run that actually exists.

The grant names a production run, so it can only be written after the run exists. This
module is the production side of that: it authenticates the post-dispatch record against
the pre-dispatch controls, refuses a run that is not the dispatched one, and produces the
grant payload with a sixty-minute life.

A grant is never republished for an approval whose create may have succeeded; the caller
checks the revocation namespace and the existing grant before writing.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta

from clipper.dispatch_envelope import EnvelopeError, validate_post_dispatch

GRANT_LIFETIME = timedelta(minutes=60)

GRANT_FIELDS = (
    "approval_id",
    "approved_sha",
    "request_sha256",
    "reservation_ref",
    "dispatch_ref",
    "mint_nonce",
    "production_run_id",
    "production_run_attempt",
    "issued_at",
    "expires_at",
)


class GrantError(ValueError):
    """The grant cannot be published from this evidence."""


def grant_payload(
    controls: Mapping[str, object],
    record_raw: str,
    *,
    expected_run_id: int,
    issued_at: datetime,
) -> dict[str, object]:
    """The grant for the authenticated run, or a refusal."""
    if issued_at.tzinfo is None:
        raise GrantError("the issue time must carry a timezone")
    try:
        record = validate_post_dispatch(record_raw, dict(controls))
    except EnvelopeError as exc:
        raise GrantError(str(exc)) from None

    run_id = record["production_run_id"]
    if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id != expected_run_id:
        raise GrantError("the record does not describe the dispatched run")

    return {
        "approval_id": controls["approval_id"],
        "approved_sha": controls["approved_sha"],
        "request_sha256": controls["request_sha256"],
        "reservation_ref": controls["reservation_ref"],
        "dispatch_ref": controls["dispatch_ref"],
        "mint_nonce": controls["mint_nonce"],
        "production_run_id": run_id,
        "production_run_attempt": record["production_run_attempt"],
        "issued_at": issued_at.isoformat(),
        "expires_at": (issued_at + GRANT_LIFETIME).isoformat(),
    }


def grant_is_live(grant: Mapping[str, object], now: datetime) -> bool:
    """Whether the grant is still inside its sixty-minute life at this checkpoint."""
    if now.tzinfo is None:
        raise GrantError("the checkpoint clock must carry a timezone")
    expires_at = grant.get("expires_at")
    if not isinstance(expires_at, str):
        raise GrantError("the grant carries no expiry")
    try:
        expiry = datetime.fromisoformat(expires_at)
    except ValueError:
        raise GrantError("the grant expiry is not ISO 8601") from None
    if expiry.tzinfo is None:
        raise GrantError("the grant expiry carries no timezone")
    return now < expiry
