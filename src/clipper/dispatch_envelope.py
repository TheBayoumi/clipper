"""The dispatch envelope: two components, each strictly validated.

The request-derived inputs are the request's own fields and nothing else. The
authoritative schema for those fields is acceptance/production-run-request.json in this
repository: its field names, its nullability and the canonical serialisation used for the
digest are the contract, and this module mirrors that file rather than inventing a list. Every
execution identity, including the approval, the digest and the run ids, is a
pre-dispatch control, so approving a request can never depend on the digest of a
document that contains that digest.

Parsing takes the raw text, because a duplicate key is only visible before the JSON is
reduced to a mapping.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from typing import Any

REQUEST_FIELDS = (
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
)

PREDISPATCH_CONTROL_FIELDS = (
    "protocol",
    "approval_id",
    "approved_sha",
    "request_sha256",
    "reservation_ref",
    "dispatch_ref",
    "mint_nonce",
    "authoriser_run_id",
    "authoriser_run_attempt",
    "target_workflow",
    "expected_event",
)

INHERITED_FIELDS = PREDISPATCH_CONTROL_FIELDS

POSTDISPATCH_CONTROL_FIELDS = (
    "production_run_id",
    "production_run_attempt",
    "workflow_identity",
    "event_type",
    "dispatch_window_start",
    "dispatch_window_end",
)

_COMMIT = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_APPROVAL_ID = re.compile(r"[1-9][0-9]{0,19}")
_NONCE = re.compile(r"[0-9a-f]{32}")
_RESERVATION = re.compile(r"refs/clipper-mints/production-request/([1-9][0-9]{0,19})")
_DISPATCH_REF = re.compile(r"refs/tags/clipper-dispatch/([1-9][0-9]{0,19})")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")


class EnvelopeError(ValueError):
    """The envelope does not satisfy the contract."""


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise EnvelopeError(f"duplicate key: {key}")
        seen[key] = value
    return seen


def _load(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw, object_pairs_hook=_no_duplicates)
    except EnvelopeError:
        raise
    except ValueError as exc:
        raise EnvelopeError(f"the envelope is not valid JSON: {exc}") from None
    if not isinstance(parsed, dict):
        raise EnvelopeError("the envelope is not an object")
    return parsed


def _exact(component: str, payload: dict[str, Any], fields: Iterable[str]) -> None:
    expected = set(fields)
    missing = sorted(expected - payload.keys())
    unknown = sorted(payload.keys() - expected)
    if missing:
        raise EnvelopeError(f"{component} is missing {', '.join(missing)}")
    if unknown:
        raise EnvelopeError(f"{component} carries unknown fields: {', '.join(unknown)}")


def _text(payload: dict[str, Any], name: str) -> str:
    value = payload.get(name)
    if not isinstance(value, str) or not value:
        raise EnvelopeError(f"{name} must be non-empty text")
    return value


def _integer(payload: dict[str, Any], name: str, *, exact: int | None = None) -> int:
    value = payload.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise EnvelopeError(f"{name} must be an integer")
    if exact is not None and value != exact:
        raise EnvelopeError(f"{name} must be {exact}")
    if value < 1:
        raise EnvelopeError(f"{name} must be positive")
    return value


def _number(payload: dict[str, Any], name: str) -> float:
    value = payload.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EnvelopeError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise EnvelopeError(f"{name} must be finite and positive")
    return number


def validate_request(raw: str) -> dict[str, Any]:
    """The committed request: its own fields, strictly, and nothing else."""
    payload = _load(raw)
    _exact("request-derived inputs", payload, REQUEST_FIELDS)
    _number(payload, "max_gpu_seconds")
    _number(payload, "max_estimated_usd")
    _text(payload, "request_nonce")
    resume = payload["resume_from_run_id"]
    if resume is not None and (
        isinstance(resume, bool) or not isinstance(resume, int) or resume < 0
    ):
        raise EnvelopeError("resume_from_run_id must be null or a non-negative integer")
    for name in ("enabled", "confirm_production", "fresh_inference", "editorial_acceptance_only"):
        if not isinstance(payload[name], bool):
            raise EnvelopeError(f"{name} must be a boolean")
    return payload


def validate_pre_dispatch(request_raw: str, controls_raw: str) -> dict[str, Any]:
    """Both components, and no key in both."""
    request = validate_request(request_raw)
    controls = _load(controls_raw)
    _exact("pre-dispatch controls", controls, PREDISPATCH_CONTROL_FIELDS)
    overlap = sorted(set(request) & set(controls))
    if overlap:
        raise EnvelopeError(f"a key appears in both components: {', '.join(overlap)}")
    if _text(controls, "protocol") != "1.0":
        raise EnvelopeError("the protocol must be 1.0")
    approval_id = _text(controls, "approval_id")
    if _APPROVAL_ID.fullmatch(approval_id) is None:
        raise EnvelopeError("approval_id must be canonical numeric")
    if _COMMIT.fullmatch(_text(controls, "approved_sha")) is None:
        raise EnvelopeError("approved_sha must be a full lowercase commit SHA")
    if _DIGEST.fullmatch(_text(controls, "request_sha256")) is None:
        raise EnvelopeError("request_sha256 must be a lowercase SHA-256")
    reservation = _RESERVATION.fullmatch(_text(controls, "reservation_ref"))
    if reservation is None or reservation.group(1) != approval_id:
        raise EnvelopeError("reservation_ref does not belong to this approval")
    dispatch = _DISPATCH_REF.fullmatch(_text(controls, "dispatch_ref"))
    if dispatch is None or dispatch.group(1) != approval_id:
        raise EnvelopeError("dispatch_ref does not belong to this approval")
    if _NONCE.fullmatch(_text(controls, "mint_nonce")) is None:
        raise EnvelopeError("mint_nonce must be 32 lowercase hex characters")
    _integer(controls, "authoriser_run_id")
    _integer(controls, "authoriser_run_attempt", exact=1)
    _text(controls, "target_workflow")
    if _text(controls, "expected_event") != "workflow_dispatch":
        raise EnvelopeError("expected_event must be workflow_dispatch")
    return {"request": request, "controls": controls}


def validate_post_dispatch(record_raw: str, controls: dict[str, Any]) -> dict[str, Any]:
    """The production record: the inherited identity exactly, plus its own controls."""
    record = _load(record_raw)
    _exact("post-dispatch record", record, (*INHERITED_FIELDS, *POSTDISPATCH_CONTROL_FIELDS))
    for name in INHERITED_FIELDS:
        if record[name] != controls[name]:
            raise EnvelopeError(f"the inherited identity differs at {name}")
    _integer(record, "production_run_id")
    _integer(record, "production_run_attempt", exact=1)
    _text(record, "workflow_identity")
    if _text(record, "event_type") != "workflow_dispatch":
        raise EnvelopeError("event_type must be workflow_dispatch")
    start = _text(record, "dispatch_window_start")
    end = _text(record, "dispatch_window_end")
    if _TIMESTAMP.fullmatch(start) is None or _TIMESTAMP.fullmatch(end) is None:
        raise EnvelopeError("the dispatch window must be ISO 8601 with a timezone")
    if end <= start:
        raise EnvelopeError("the dispatch window ends before it starts")
    return record
