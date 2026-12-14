"""FP-02/FP-04/FP-05: bind a workflow run to the dispatch that asked for it.

The dispatch response names the run it created. Selecting a run from a snapshot
taken before the dispatch, or by the newest ``created_at``, accepts another
dispatch for the same commit. A gate that trusts the identities its caller hands
it proves only that the caller is self-consistent. Every function here takes the
receipt or the dispatch response as the authority and the candidate runs as
data; none of them calls GitHub, and no workflow is wired to this module yet.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

_COMMIT = re.compile(r"[0-9a-f]{40}")
_REPOSITORY = re.compile(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+")
_WORKFLOW = re.compile(r"[A-Za-z0-9_.-]+\.ya?ml")
_EVENT = re.compile(r"[a-z][a-z_]*")
_API_ORIGIN = "https://api.github.com"


class RunIdentityError(ValueError):
    """A run cannot be bound to the dispatch that asked for it."""


@dataclass(frozen=True)
class RunKey:
    """One repository, one workflow, one event, one ref, one commit."""

    repository: str
    workflow: str
    event: str
    ref: str
    head: str

    def __post_init__(self) -> None:
        if not _REPOSITORY.fullmatch(self.repository):
            raise RunIdentityError(f"invalid repository {self.repository!r}")
        if not _WORKFLOW.fullmatch(self.workflow):
            raise RunIdentityError(f"expected a workflow file name, got {self.workflow!r}")
        if not _EVENT.fullmatch(self.event):
            raise RunIdentityError(f"invalid event {self.event!r}")
        if (
            not self.ref
            or self.ref.startswith(("-", "/"))
            or ".." in self.ref
            or any(character.isspace() for character in self.ref)
        ):
            raise RunIdentityError(f"invalid ref {self.ref!r}")
        if not _COMMIT.fullmatch(self.head):
            raise RunIdentityError("expected a full source commit SHA")


@dataclass(frozen=True)
class RunIdentity:
    """A run that the dispatch response and the run list agree on."""

    key: RunKey
    run_id: int
    run_number: int | None
    status: str
    conclusion: str | None
    html_url: str | None
    attempt: int | None = None


@dataclass(frozen=True)
class GateReceipt:
    """The authorisation a gate correlates against, not the caller's identities."""

    repository: str
    deploy_workflow: str
    smoke_workflow: str
    event: str
    ref: str
    head: str
    correlation: str
    deploy_run_id: int
    smoke_run_id: int

    def __post_init__(self) -> None:
        if not _REPOSITORY.fullmatch(self.repository):
            raise RunIdentityError(f"invalid repository {self.repository!r}")
        for workflow in (self.deploy_workflow, self.smoke_workflow):
            if not _WORKFLOW.fullmatch(workflow):
                raise RunIdentityError(f"expected a workflow file name, got {workflow!r}")
        if self.deploy_workflow == self.smoke_workflow:
            raise RunIdentityError("a gate receipt needs two different workflows")
        if not _EVENT.fullmatch(self.event):
            raise RunIdentityError(f"invalid event {self.event!r}")
        if not self.ref or any(character.isspace() for character in self.ref):
            raise RunIdentityError(f"invalid ref {self.ref!r}")
        if not _COMMIT.fullmatch(self.head):
            raise RunIdentityError("expected a full source commit SHA")
        if not self.correlation.strip():
            raise RunIdentityError("a gate receipt needs a correlation identifier")
        for name, run_id in (
            ("deploy", self.deploy_run_id),
            ("smoke", self.smoke_run_id),
        ):
            if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id < 1:
                raise RunIdentityError(f"the {name} run ID is not a run ID")
        if self.deploy_run_id == self.smoke_run_id:
            raise RunIdentityError("the gate receipt names one run as both of its runs")


@dataclass(frozen=True)
class GateEvidence:
    """The two runs a receipt authorised, and nothing else."""

    receipt: GateReceipt
    deploy: RunIdentity
    smoke: RunIdentity


def read_dispatch_response(response: Mapping[str, object], *, repository: str) -> int:
    """The run ID the dispatch created, read from the dispatch response itself."""
    if not _REPOSITORY.fullmatch(repository):
        raise RunIdentityError(f"invalid repository {repository!r}")
    run_id = response.get("workflow_run_id")
    if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id < 1:
        raise RunIdentityError("the dispatch response carries no workflow run ID")
    expected = f"{_API_ORIGIN}/repos/{repository}/actions/runs/{run_id}"
    if response.get("run_url") != expected:
        raise RunIdentityError(
            "the dispatch response does not name the run it created in this repository"
        )
    return run_id


def _run_id(payload: Mapping[str, object]) -> int:
    value = payload.get("id")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RunIdentityError("a workflow run payload has no run ID")
    return value


def _optional_int(payload: Mapping[str, object], name: str) -> int | None:
    value = payload.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RunIdentityError(f"run field {name} is not a count")
    return value


def _optional_str(payload: Mapping[str, object], name: str) -> str | None:
    value = payload.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise RunIdentityError(f"run field {name} is not text")
    return value


def _created_at(payload: Mapping[str, object]) -> datetime:
    value = payload.get("created_at")
    if not isinstance(value, str):
        raise RunIdentityError("a workflow run payload has no creation time")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise RunIdentityError("a workflow run creation time is not ISO 8601") from None


def _matches(payload: Mapping[str, object], key: RunKey) -> bool:
    repository = payload.get("repository")
    full_name = repository.get("full_name") if isinstance(repository, Mapping) else None
    if full_name != key.repository:
        return False
    path = payload.get("path")
    expected = f".github/workflows/{key.workflow}"
    if path != expected and path != f"{expected}@{key.ref}":
        return False
    return (
        payload.get("event") == key.event
        and payload.get("head_branch") == key.ref
        and payload.get("head_sha") == key.head
    )


def bind(
    runs: Sequence[Mapping[str, object]],
    key: RunKey,
    run_id: int,
    *,
    created_after: datetime | None = None,
) -> RunIdentity:
    """The one run this dispatch created, or nothing.

    ``created_after`` is the dispatch's own start time: only runs created at or
    after it can belong to this dispatch, so a completed run from an earlier
    attempt does not block a new one. Two runs inside that window still fail
    closed rather than one of them being picked.
    """
    candidates = [
        payload
        for payload in runs
        if _matches(payload, key)
        and (created_after is None or _created_at(payload) >= created_after)
    ]
    if not any(_run_id(payload) == run_id for payload in candidates):
        raise RunIdentityError(
            f"the dispatched run {run_id} is not a {key.workflow} run for {key.ref} at {key.head}"
        )
    if len(candidates) > 1:
        ids = ", ".join(str(_run_id(payload)) for payload in sorted(candidates, key=_run_id))
        raise RunIdentityError(
            f"{len(candidates)} {key.workflow} runs match {key.ref} at {key.head} "
            f"({ids}); refusing to select one"
        )
    payload = candidates[0]
    return RunIdentity(
        key=key,
        run_id=run_id,
        run_number=_optional_int(payload, "run_number"),
        status=_optional_str(payload, "status") or "",
        conclusion=_optional_str(payload, "conclusion"),
        html_url=_optional_str(payload, "html_url"),
        attempt=_optional_int(payload, "run_attempt"),
    )


def _require_completed_success(identity: RunIdentity, what: str) -> None:
    if identity.status != "completed" or identity.conclusion != "success":
        raise RunIdentityError(
            f"the {what} run {identity.run_id} is not a completed success "
            f"(status={identity.status!r}, conclusion={identity.conclusion!r})"
        )


def deploy_evidence(identity: RunIdentity) -> dict[str, object]:
    """FP-04: the record names the run, the event and the ref that produced it."""
    if identity.key.event != "workflow_dispatch":
        raise RunIdentityError("deployment evidence requires a dispatched run")
    _require_completed_success(identity, "deployment")
    return {
        "status": "PASS",
        "workflow": identity.key.workflow,
        "event": identity.key.event,
        "ref": identity.key.ref,
        "head_sha": identity.key.head,
        "run_id": identity.run_id,
        "run_number": identity.run_number,
        "attempt": identity.attempt,
        "html_url": identity.html_url,
    }


def correlate_gate(
    deploy_runs: Sequence[Mapping[str, object]],
    smoke_runs: Sequence[Mapping[str, object]],
    receipt: GateReceipt,
    *,
    created_after: datetime | None = None,
) -> GateEvidence:
    """FP-05: the gate accepts exactly the two runs its receipt names, both successful."""
    deploy = bind(
        deploy_runs,
        RunKey(
            receipt.repository, receipt.deploy_workflow, receipt.event, receipt.ref, receipt.head
        ),
        receipt.deploy_run_id,
        created_after=created_after,
    )
    smoke = bind(
        smoke_runs,
        RunKey(
            receipt.repository, receipt.smoke_workflow, receipt.event, receipt.ref, receipt.head
        ),
        receipt.smoke_run_id,
        created_after=created_after,
    )
    _require_completed_success(deploy, "deployment")
    _require_completed_success(smoke, "smoke")
    return GateEvidence(receipt=receipt, deploy=deploy, smoke=smoke)


def gate_record(evidence: GateEvidence) -> dict[str, object]:
    """The gate's own record: both accepted runs, named by ID and event."""
    return {
        "status": "PASS",
        "head_sha": evidence.receipt.head,
        "ref": evidence.receipt.ref,
        "correlation": evidence.receipt.correlation,
        "accepted_runs": [
            {
                "workflow": run.key.workflow,
                "event": run.key.event,
                "run_id": run.run_id,
                "attempt": run.attempt,
                "conclusion": run.conclusion,
            }
            for run in (evidence.deploy, evidence.smoke)
        ],
    }
