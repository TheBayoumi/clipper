"""The versioned record contract between the authoriser and the pipeline.

The authoriser lives on main as one workflow file and implements this contract
inline; the pipeline implements it here. Both sides reject an unknown field, a
missing field, a wrong type and an unknown major version, so an incompatible
change is detected instead of being silently tolerated.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

PROTOCOL = "1.0"
_COMMIT = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_APPROVAL = re.compile(r"[1-9][0-9]{0,19}")


class RecordError(ValueError):
    """A record does not satisfy the contract."""


def canonical_request_digest(raw: bytes) -> str:
    """The digest both sides must compute for the same request bytes."""
    try:
        request = json.loads(raw)
    except ValueError as exc:
        raise RecordError(f"the request is not valid JSON: {exc}") from exc
    if not isinstance(request, Mapping):
        raise RecordError("the request is not an object")
    canonical = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check_protocol(payload: Mapping[str, object]) -> None:
    value = payload.get("protocol")
    if not isinstance(value, str):
        raise RecordError("a record must carry a protocol version")
    major = value.split(".", 1)[0]
    if major != PROTOCOL.split(".", 1)[0]:
        raise RecordError(f"unsupported protocol {value!r}; this build implements {PROTOCOL}")


def _fields(payload: Mapping[str, object], required: tuple[str, ...]) -> None:
    missing = [name for name in required if name not in payload]
    if missing:
        raise RecordError(f"record is missing {', '.join(missing)}")
    unknown = [name for name in payload if name not in required]
    if unknown:
        raise RecordError(f"record carries unknown fields: {', '.join(sorted(unknown))}")


def _text(payload: Mapping[str, object], name: str) -> str:
    value = payload.get(name)
    if not isinstance(value, str) or not value.strip():
        raise RecordError(f"{name} must be non-empty text")
    return value


def _commit(payload: Mapping[str, object], name: str) -> str:
    value = _text(payload, name)
    if not _COMMIT.fullmatch(value):
        raise RecordError(f"{name} must be a full commit SHA")
    return value


def _digest(payload: Mapping[str, object], name: str) -> str:
    value = _text(payload, name)
    if not _DIGEST.fullmatch(value):
        raise RecordError(f"{name} must be a SHA-256 digest")
    return value


def _approval(payload: Mapping[str, object]) -> str:
    value = _text(payload, "approval_id")
    if not _APPROVAL.fullmatch(value):
        raise RecordError("approval_id must be the comment id the authoriser publishes")
    return value


def reservation_ref(approval_id: str) -> str:
    """The one reservation ref that belongs to an approval."""
    _approval({"approval_id": approval_id})
    return f"refs/clipper-mints/production-request/{approval_id}"


def reservation_ref(approval_id: str) -> str:
    """The one reservation ref that belongs to an approval."""
    _approval({"approval_id": approval_id})
    return f"refs/clipper-mints/production-request/{approval_id}"


def _count(payload: Mapping[str, object], name: str) -> int:
    value = payload.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RecordError(f"{name} must be a positive integer")
    return value


def _limit(payload: Mapping[str, object], name: str) -> float:
    value = payload.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RecordError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise RecordError(f"{name} must be finite and positive")
    return number


@dataclass(frozen=True)
class ReservationRecord:
    approval_id: str
    approved_sha: str
    request_sha256: str
    dispatch_ref: str
    tag_object_sha: str
    approved_at: str
    expires_at: str
    max_gpu_seconds: float
    max_estimated_usd: float

    FIELDS = (
        "protocol",
        "approval_id",
        "approved_sha",
        "request_sha256",
        "dispatch_ref",
        "tag_object_sha",
        "approved_at",
        "expires_at",
        "max_gpu_seconds",
        "max_estimated_usd",
    )

    def to_payload(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "approval_id": self.approval_id,
            "approved_sha": self.approved_sha,
            "request_sha256": self.request_sha256,
            "dispatch_ref": self.dispatch_ref,
            "tag_object_sha": self.tag_object_sha,
            "approved_at": self.approved_at,
            "expires_at": self.expires_at,
            "max_gpu_seconds": self.max_gpu_seconds,
            "max_estimated_usd": self.max_estimated_usd,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> ReservationRecord:
        _check_protocol(payload)
        _fields(payload, cls.FIELDS)
        return cls(
            approval_id=_approval(payload),
            approved_sha=_commit(payload, "approved_sha"),
            request_sha256=_digest(payload, "request_sha256"),
            dispatch_ref=_text(payload, "dispatch_ref"),
            tag_object_sha=_commit(payload, "tag_object_sha"),
            approved_at=_text(payload, "approved_at"),
            expires_at=_text(payload, "expires_at"),
            max_gpu_seconds=_limit(payload, "max_gpu_seconds"),
            max_estimated_usd=_limit(payload, "max_estimated_usd"),
        )


@dataclass(frozen=True)
class GrantRecord:
    approval_id: str
    approved_sha: str
    request_sha256: str
    reservation_ref: str
    dispatch_ref: str
    run_id: int
    run_attempt: int
    issued_at: str
    expires_at: str
    max_gpu_seconds: float
    max_estimated_usd: float

    FIELDS = (
        "protocol",
        "approval_id",
        "approved_sha",
        "request_sha256",
        "reservation_ref",
        "dispatch_ref",
        "run_id",
        "run_attempt",
        "issued_at",
        "expires_at",
        "max_gpu_seconds",
        "max_estimated_usd",
    )

    def to_payload(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "approval_id": self.approval_id,
            "approved_sha": self.approved_sha,
            "request_sha256": self.request_sha256,
            "reservation_ref": self.reservation_ref,
            "dispatch_ref": self.dispatch_ref,
            "run_id": self.run_id,
            "run_attempt": self.run_attempt,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "max_gpu_seconds": self.max_gpu_seconds,
            "max_estimated_usd": self.max_estimated_usd,
        }

    def reservation_belongs_to_approval(self) -> bool:
        """Whether the grant names the reservation of its own approval."""
        return self.reservation_ref == reservation_ref(self.approval_id)

    def check_binding(self) -> None:
        """Refuse a grant that names another approval's reservation."""
        if not self.reservation_belongs_to_approval():
            raise RecordError("the grant does not name the reservation of its own approval")

    def check_binding(self) -> None:
        """Refuse a grant that names another approval's reservation."""
        if not self.reservation_belongs_to_approval():
            raise RecordError("the grant does not name the reservation of its own approval")

    def checked(self) -> GrantRecord:
        self.check_binding()
        return self

    def checked(self) -> GrantRecord:
        self.check_binding()
        return self

    def check_binding(self) -> None:
        """Refuse a grant that names another approval's reservation."""
        if not self.reservation_belongs_to_approval():
            raise RecordError("the grant does not name the reservation of its own approval")

    def checked(self) -> GrantRecord:
        self.check_binding()
        return self

    def checked(self) -> GrantRecord:
        self.check_binding()
        return self

    def check_binding(self) -> None:
        """Refuse a grant that names another approval's reservation."""
        if not self.reservation_belongs_to_approval():
            raise RecordError("the grant does not name the reservation of its own approval")

    def reservation_belongs_to_approval(self) -> bool:
        """Whether the grant names the reservation of its own approval."""
        return self.reservation_ref == reservation_ref(self.approval_id)

    def check_binding(self) -> None:
        """Refuse a grant that names another approval's reservation."""
        if not self.reservation_belongs_to_approval():
            raise RecordError("the grant does not name the reservation of its own approval")

    def check_binding(self) -> None:
        """Refuse a grant that names another approval's reservation."""
        if not self.reservation_belongs_to_approval():
            raise RecordError("the grant does not name the reservation of its own approval")

    def checked(self) -> GrantRecord:
        self.check_binding()
        return self

    def checked(self) -> GrantRecord:
        self.check_binding()
        return self

    def check_binding(self) -> None:
        """Refuse a grant that names another approval's reservation."""
        if not self.reservation_belongs_to_approval():
            raise RecordError("the grant does not name the reservation of its own approval")

    def checked(self) -> GrantRecord:
        self.check_binding()
        return self

    def checked(self) -> GrantRecord:
        self.check_binding()
        return self

    def check_binding(self) -> None:
        """Refuse a grant that names another approval's reservation."""
        if not self.reservation_belongs_to_approval():
            raise RecordError("the grant does not name the reservation of its own approval")

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> GrantRecord:
        _check_protocol(payload)
        _fields(payload, cls.FIELDS)
        return (
            cls(
                approval_id=_approval(payload),
                approved_sha=_commit(payload, "approved_sha"),
                request_sha256=_digest(payload, "request_sha256"),
                reservation_ref=_text(payload, "reservation_ref"),
                dispatch_ref=_text(payload, "dispatch_ref"),
                run_id=_count(payload, "run_id"),
                run_attempt=_count(payload, "run_attempt"),
                issued_at=_text(payload, "issued_at"),
                expires_at=_text(payload, "expires_at"),
                max_gpu_seconds=_limit(payload, "max_gpu_seconds"),
                max_estimated_usd=_limit(payload, "max_estimated_usd"),
            )
            .checked()
            .checked()
            .checked()
        )


@dataclass(frozen=True)
class FailureRecord:
    approval_id: str
    stage: str
    reason_code: str
    observed_at: str

    FIELDS = ("protocol", "approval_id", "stage", "reason_code", "observed_at")

    def to_payload(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "approval_id": self.approval_id,
            "stage": self.stage,
            "reason_code": self.reason_code,
            "observed_at": self.observed_at,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> FailureRecord:
        _check_protocol(payload)
        _fields(payload, cls.FIELDS)
        return cls(
            approval_id=_approval(payload),
            stage=_text(payload, "stage"),
            reason_code=_text(payload, "reason_code"),
            observed_at=_text(payload, "observed_at"),
        )
