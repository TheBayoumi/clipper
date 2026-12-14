"""FP-02/FP-04/FP-05: a run is bound to its dispatch and a gate to its receipt."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from clipper import run_identity

REPOSITORY = "TheBayoumi/clipper"
HEAD = "a" * 40
DEPLOY = "modal-workers-deploy.yml"
SMOKE = "deploy-and-smoke.yml"
TAG = "clipper-hilp-20261213"
DISPATCHED = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)


def key(
    workflow: str = DEPLOY,
    *,
    event: str = "workflow_dispatch",
    ref: str = TAG,
    head: str = HEAD,
) -> run_identity.RunKey:
    return run_identity.RunKey(REPOSITORY, workflow, event, ref, head)


def run(
    run_id: int,
    *,
    workflow: str = DEPLOY,
    event: str = "workflow_dispatch",
    ref: str = TAG,
    head: str = HEAD,
    conclusion: str | None = "success",
    status: str = "completed",
    repository: str = REPOSITORY,
    created_at: str = "2026-12-14T09:05:00Z",
    attempt: int = 1,
    qualified: bool = False,
) -> dict[str, object]:
    path = f".github/workflows/{workflow}"
    return {
        "id": run_id,
        "run_number": run_id,
        "run_attempt": attempt,
        "path": f"{path}@{ref}" if qualified else path,
        "event": event,
        "head_branch": ref,
        "head_sha": head,
        "status": status,
        "conclusion": conclusion,
        "created_at": created_at,
        "html_url": f"https://github.com/{repository}/actions/runs/{run_id}",
        "repository": {"full_name": repository},
    }


def dispatch(run_id: int = 11, *, repository: str = REPOSITORY) -> dict[str, object]:
    return {
        "workflow_run_id": run_id,
        "run_url": f"https://api.github.com/repos/{repository}/actions/runs/{run_id}",
        "html_url": f"https://github.com/{repository}/actions/runs/{run_id}",
    }


def receipt(deploy_run: int = 11, smoke_run: int = 21) -> run_identity.GateReceipt:
    return run_identity.GateReceipt(
        repository=REPOSITORY,
        deploy_workflow=DEPLOY,
        smoke_workflow=SMOKE,
        event="workflow_dispatch",
        ref=TAG,
        head=HEAD,
        correlation="pr-42-comment-9",
        deploy_run_id=deploy_run,
        smoke_run_id=smoke_run,
    )


def test_the_dispatch_response_names_the_run_it_created() -> None:
    assert run_identity.read_dispatch_response(dispatch(11), repository=REPOSITORY) == 11


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"workflow_run_id": 0},
        {"workflow_run_id": True},
        {"workflow_run_id": "11"},
        {"workflow_run_id": 11},
        {
            "workflow_run_id": 11,
            "run_url": "https://api.github.com/repos/someone/fork/actions/runs/11",
        },
        {
            "workflow_run_id": 11,
            "run_url": "https://example.invalid/repos/TheBayoumi/clipper/actions/runs/11",
        },
        {
            "workflow_run_id": 11,
            "run_url": "http://api.github.com/repos/TheBayoumi/clipper/actions/runs/11",
        },
        {
            "workflow_run_id": 11,
            "run_url": "https://api.github.com/repos/TheBayoumi/clipper/actions/runs/12",
        },
    ],
)
def test_a_dispatch_response_that_does_not_name_the_run_fails_closed(
    response: dict[str, object],
) -> None:
    with pytest.raises(run_identity.RunIdentityError):
        run_identity.read_dispatch_response(response, repository=REPOSITORY)


def test_the_dispatched_run_binds_to_its_own_identity() -> None:
    identity = run_identity.bind([run(11)], key(), 11, created_after=DISPATCHED)

    assert identity.run_id == 11
    assert identity.conclusion == "success"
    assert identity.attempt == 1


def test_the_newest_fresh_run_is_never_accepted_instead() -> None:
    fresh = [run(11), run(12)]

    for claimed in (11, 12):
        with pytest.raises(run_identity.RunIdentityError, match="refusing to select one") as caught:
            run_identity.bind(fresh, key(), claimed, created_after=DISPATCHED)
        assert "11" in str(caught.value)
        assert "12" in str(caught.value)


def test_a_completed_run_from_before_the_dispatch_does_not_block_a_new_one() -> None:
    historical = run(9, created_at="2026-12-13T08:00:00Z")

    identity = run_identity.bind([historical, run(11)], key(), 11, created_after=DISPATCHED)

    assert identity.run_id == 11


def test_two_runs_inside_the_dispatch_window_still_fail_closed() -> None:
    with pytest.raises(run_identity.RunIdentityError, match="refusing to select one"):
        run_identity.bind([run(11), run(12)], key(), 11, created_after=DISPATCHED)


def test_a_run_the_dispatch_did_not_create_is_refused() -> None:
    with pytest.raises(run_identity.RunIdentityError, match="is not a modal-workers-deploy"):
        run_identity.bind([run(12)], key(), 11, created_after=DISPATCHED)


@pytest.mark.parametrize(
    "payload",
    [
        run(11, event="push"),
        run(11, head="b" * 40),
        run(11, ref="main"),
        run(11, workflow=SMOKE),
        run(11, repository="someone/fork"),
        {"id": 11},
        run(11, qualified=True).copy(),
    ],
)
def test_a_run_that_drifted_from_the_dispatch_is_refused(payload: dict[str, object]) -> None:
    if payload.get("path") == f".github/workflows/{DEPLOY}@{TAG}":
        # A ref-qualified path is the documented shape; it must bind, not be rejected.
        assert run_identity.bind([payload], key(), 11).run_id == 11
        return
    with pytest.raises(run_identity.RunIdentityError):
        run_identity.bind([payload], key(), 11)


def test_a_ref_qualified_path_binds_when_it_names_the_expected_ref() -> None:
    identity = run_identity.bind([run(11, qualified=True)], key(), 11)

    assert identity.run_id == 11


def test_a_ref_qualified_path_naming_another_ref_is_refused() -> None:
    payload = run(11, qualified=True)
    payload["path"] = f".github/workflows/{DEPLOY}@refs/heads/other"

    with pytest.raises(run_identity.RunIdentityError, match="is not a modal-workers-deploy"):
        run_identity.bind([payload], key(), 11)


def test_a_run_without_a_usable_creation_time_fails_closed() -> None:
    payload = run(11)
    del payload["created_at"]

    with pytest.raises(run_identity.RunIdentityError, match="creation time"):
        run_identity.bind([payload], key(), 11, created_after=DISPATCHED)


def test_deploy_evidence_names_the_run_the_event_and_the_attempt() -> None:
    evidence = run_identity.deploy_evidence(run_identity.bind([run(11)], key(), 11))

    assert evidence["run_id"] == 11
    assert evidence["event"] == "workflow_dispatch"
    assert evidence["attempt"] == 1
    assert evidence["status"] == "PASS"
    assert json.loads(json.dumps(evidence))["run_id"] == 11


@pytest.mark.parametrize(
    ("status", "conclusion"),
    [
        ("completed", "failure"),
        ("completed", None),
        ("in_progress", None),
        ("queued", None),
        ("completed", "cancelled"),
        ("completed", "skipped"),
    ],
)
def test_deploy_evidence_refuses_an_unfinished_or_unsuccessful_run(
    status: str, conclusion: str | None
) -> None:
    identity = run_identity.bind([run(11, status=status, conclusion=conclusion)], key(), 11)

    with pytest.raises(run_identity.RunIdentityError, match="completed success"):
        run_identity.deploy_evidence(identity)


def test_deploy_evidence_refuses_a_push_run() -> None:
    identity = run_identity.bind([run(11, event="push")], key(event="push"), 11)

    with pytest.raises(run_identity.RunIdentityError, match="dispatched run"):
        run_identity.deploy_evidence(identity)


def test_the_gate_accepts_the_two_runs_its_receipt_names() -> None:
    evidence = run_identity.correlate_gate(
        [run(11)], [run(21, workflow=SMOKE)], receipt()
    )
    record = run_identity.gate_record(evidence)

    assert record["status"] == "PASS"
    assert record["correlation"] == "pr-42-comment-9"
    accepted = record["accepted_runs"]
    assert isinstance(accepted, list)
    assert [entry["run_id"] for entry in accepted] == [11, 21]
    assert [entry["workflow"] for entry in accepted] == [DEPLOY, SMOKE]


def test_the_gate_refuses_a_substituted_smoke_run() -> None:
    # The receipt authorised run 21; a different run for the same commit is offered.
    with pytest.raises(run_identity.RunIdentityError, match="is not a deploy-and-smoke"):
        run_identity.correlate_gate([run(11)], [run(22, workflow=SMOKE)], receipt())


def test_the_gate_refuses_an_unrelated_run_alongside_the_authorised_one() -> None:
    with pytest.raises(run_identity.RunIdentityError, match="refusing to select one"):
        run_identity.correlate_gate(
            [run(11)], [run(21, workflow=SMOKE), run(22, workflow=SMOKE)], receipt()
        )


@pytest.mark.parametrize(
    ("status", "conclusion"),
    [("completed", "failure"), ("completed", None), ("in_progress", None)],
)
def test_the_gate_refuses_an_unsuccessful_participant(
    status: str, conclusion: str | None
) -> None:
    with pytest.raises(run_identity.RunIdentityError, match="completed success"):
        run_identity.correlate_gate(
            [run(11, status=status, conclusion=conclusion)],
            [run(21, workflow=SMOKE)],
            receipt(),
        )
    with pytest.raises(run_identity.RunIdentityError, match="completed success"):
        run_identity.correlate_gate(
            [run(11)],
            [run(21, workflow=SMOKE, status=status, conclusion=conclusion)],
            receipt(),
        )


def test_a_receipt_cannot_name_one_run_as_both_of_its_runs() -> None:
    with pytest.raises(run_identity.RunIdentityError, match="one run as both"):
        receipt(deploy_run=11, smoke_run=11)


def test_a_receipt_cannot_name_one_workflow_twice() -> None:
    with pytest.raises(run_identity.RunIdentityError, match="two different workflows"):
        run_identity.GateReceipt(
            repository=REPOSITORY,
            deploy_workflow=DEPLOY,
            smoke_workflow=DEPLOY,
            event="workflow_dispatch",
            ref=TAG,
            head=HEAD,
            correlation="pr-42-comment-9",
            deploy_run_id=11,
            smoke_run_id=21,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("repository", "clipper"),
        ("deploy_workflow", "../evil.yml"),
        ("event", "Workflow_Dispatch"),
        ("ref", "feature branch"),
        ("head", "abc"),
        ("correlation", "  "),
        ("deploy_run_id", 0),
        ("smoke_run_id", "21"),
    ],
)
def test_a_receipt_that_cannot_be_matched_exactly_is_refused(field: str, value: object) -> None:
    fields = {
        "repository": REPOSITORY,
        "deploy_workflow": DEPLOY,
        "smoke_workflow": SMOKE,
        "event": "workflow_dispatch",
        "ref": TAG,
        "head": HEAD,
        "correlation": "pr-42-comment-9",
        "deploy_run_id": 11,
        "smoke_run_id": 21,
    }
    fields[field] = value

    with pytest.raises(run_identity.RunIdentityError):
        run_identity.GateReceipt(**fields)  # type: ignore[arg-type]
