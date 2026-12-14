"""Run-scoped inventory of producer invocations (FP-30).

The execution barrier needs to know which producers it is waiting for. A balanced
set of the events a watcher happened to observe is not that knowledge: it cannot
account for an invocation whose start has not arrived yet.

So the dispatch path registers every producer invocation here before the work is
submitted, the pipeline closes admission when no further invocation can be
created, and the sealed inventory travels with the run's own evidence. The
inventory is what the barrier reconciles against.

Absent and empty are different answers and must stay different: `sealed` returns
None when no closure was ever recorded, and a closed inventory with no
invocations when the run genuinely had no producers.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any


class ProducerAdmissionClosed(RuntimeError):
    """Raised when an invocation is registered after the producer set closed."""


class ProducerInventoryError(RuntimeError):
    """Raised when an inventory is malformed or names another execution."""


_LOCK = threading.Lock()
_INVENTORIES: dict[str, dict[str, Any]] = {}


def _key(execution_id: str) -> str:
    key = execution_id.strip().lower()
    if not key:
        raise ValueError("producer inventory needs an execution id")
    return key


def register(execution_id: str, invocation_id: str, task: str) -> None:
    """Record one producer invocation before its work is submitted."""
    key = _key(execution_id)
    invocation = invocation_id.strip()
    if not invocation:
        raise ValueError("producer invocation needs an identity")
    with _LOCK:
        record = _INVENTORIES.setdefault(key, {"closed": False, "invocations": {}})
        if record["closed"]:
            raise ProducerAdmissionClosed(
                f"producer admission is closed for execution {key}: {invocation}"
            )
        record["invocations"].setdefault(
            invocation,
            {"invocation_id": invocation, "task": task},
        )


def close_admission(execution_id: str) -> dict[str, Any]:
    """Close the producer set for this execution and return the sealed inventory."""
    key = _key(execution_id)
    with _LOCK:
        record = _INVENTORIES.setdefault(key, {"closed": False, "invocations": {}})
        record["closed"] = True
        return _sealed(key, record)


def sealed(execution_id: str) -> dict[str, Any] | None:
    """The sealed inventory, or None when no closure was ever recorded.

    None means absent. A closed inventory with an empty `invocations` list means
    the run positively had no producers, and callers must not conflate the two.
    """
    key = _key(execution_id)
    with _LOCK:
        record = _INVENTORIES.get(key)
        if record is None or not record["closed"]:
            return None
        return _sealed(key, record)


def verify(payload: object, *, execution_id: str) -> dict[str, Any]:
    """Check a sealed inventory that arrived from another process."""
    key = _key(execution_id)
    if not isinstance(payload, dict):
        raise ProducerInventoryError("producer inventory is not an object")
    if payload.get("execution_id") != key:
        raise ProducerInventoryError(
            f"producer inventory names execution {payload.get('execution_id')!r}, not {key!r}"
        )
    if payload.get("closed") is not True:
        raise ProducerInventoryError("producer inventory does not record a closed set")
    invocations = payload.get("invocations")
    if not isinstance(invocations, list):
        raise ProducerInventoryError("producer inventory has no invocation list")
    identities: list[str] = []
    for item in invocations:
        if not isinstance(item, dict):
            raise ProducerInventoryError("producer inventory entry is not an object")
        invocation = item.get("invocation_id")
        if not isinstance(invocation, str) or not invocation.strip():
            raise ProducerInventoryError("producer inventory entry has no identity")
        identities.append(invocation.strip())
    if len(set(identities)) != len(identities):
        raise ProducerInventoryError("producer inventory repeats an invocation identity")
    expected = payload.get("digest")
    if expected != _digest(key, identities):
        raise ProducerInventoryError("producer inventory digest does not match its contents")
    return payload


def _digest(key: str, identities: list[str]) -> str:
    rendered = json.dumps(
        {"execution_id": key, "invocations": sorted(identities)},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(rendered).hexdigest()


def _sealed(key: str, record: dict[str, Any]) -> dict[str, Any]:
    invocations = [dict(item) for _, item in sorted(record["invocations"].items())]
    identities = [str(item["invocation_id"]) for item in invocations]
    return {
        "execution_id": key,
        "closed": True,
        "invocations": invocations,
        "digest": _digest(key, identities),
    }


def reset(execution_id: str) -> None:
    """Forget one execution's inventory. Used by tests and by a fresh process."""
    with _LOCK:
        _INVENTORIES.pop(_key(execution_id), None)
