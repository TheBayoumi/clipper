"""The workflow file's structure, asserted rather than assumed."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import yaml

WORKFLOW = (
    Path(__file__).resolve().parents[1] / ".github" / "workflows" / "production-authorisation.yml"
)
DOCUMENT: dict[str, Any] = yaml.safe_load(WORKFLOW.read_text())


def test_it_is_one_file_with_the_three_jobs() -> None:
    assert sorted(DOCUMENT["jobs"]) == ["authorise", "dispatch-production", "record-invalidations"]


def test_the_file_is_read_only_by_default() -> None:
    assert DOCUMENT["permissions"] == {"contents": "read"}


def test_the_recorder_runs_on_a_five_minute_schedule_and_nothing_else() -> None:
    triggers = DOCUMENT[True] if True in DOCUMENT else DOCUMENT["on"]
    assert triggers["schedule"] == [{"cron": "*/5 * * * *"}]
    assert set(triggers) == {"schedule", "workflow_dispatch"}


def test_the_recorder_is_serialised() -> None:
    assert DOCUMENT["concurrency"]["group"] == "production-authorisation-recorder"
    assert DOCUMENT["concurrency"]["cancel-in-progress"] is False


def test_each_job_scopes_its_own_permissions_and_timeout() -> None:
    jobs = DOCUMENT["jobs"]
    assert jobs["record-invalidations"]["permissions"] == {"contents": "write"}
    assert jobs["authorise"]["permissions"] == {"contents": "write"}
    assert jobs["dispatch-production"]["permissions"] == {"contents": "write", "actions": "write"}
    for job in jobs.values():
        assert job["timeout-minutes"] == 10


def test_only_the_dispatch_job_may_dispatch() -> None:
    jobs = DOCUMENT["jobs"]
    assert "actions" in jobs["dispatch-production"]["permissions"]
    assert "actions" not in jobs["authorise"]["permissions"]
    assert "actions" not in jobs["record-invalidations"]["permissions"]


def test_the_dispatch_job_requires_the_first_attempt_and_a_successful_authorisation() -> None:
    condition = DOCUMENT["jobs"]["dispatch-production"]["if"]
    assert "github.run_attempt == '1'" in condition
    assert "needs.authorise.result == 'success'" in condition
    assert DOCUMENT["jobs"]["dispatch-production"]["needs"] == [
        "record-invalidations",
        "authorise",
    ]


def test_the_authorise_job_runs_only_on_dispatch() -> None:
    assert DOCUMENT["jobs"]["authorise"]["if"] == "github.event_name == 'workflow_dispatch'"


def test_no_job_imports_the_review_branch() -> None:
    for name, job in DOCUMENT["jobs"].items():
        for step in job["steps"]:
            assert "import clipper" not in step["run"], name
            assert "from clipper" not in step["run"], name


def test_the_recorder_writes_no_marker_before_it_refuses() -> None:
    script = DOCUMENT["jobs"]["record-invalidations"]["steps"][0]["run"]
    refusal = script.index("except Refuse as failure:")
    marker = script.index("create(f\"{MARKERS}")
    assert marker < refusal


PIPELINE = (
    Path(__file__).resolve().parents[1] / ".github" / "workflows" / "production-pipeline.yml"
)
GUARDED_STEPS = (
    "Prepare budget-accounted source acquisition",
    "Run current-model pipeline with cancellable Modal spy",
    "Materialize exact production run from Modal volume",
)


def guarded_bodies() -> dict[str, str]:
    document = yaml.safe_load(PIPELINE.read_text())
    job = document["jobs"]["production-render-evidence"]
    return {
        step["name"]: step["run"]
        for step in job["steps"]
        if step.get("name") in GUARDED_STEPS
    }


def test_every_guarded_step_is_present() -> None:
    assert sorted(guarded_bodies()) == sorted(GUARDED_STEPS)


def test_each_guarded_step_fails_closed_when_the_guard_refuses(tmp_path: Path) -> None:
    """C4-F03: a guard refusal stops the privileged command in the same step."""
    for name, body in guarded_bodies().items():
        work = tmp_path / name.replace(" ", "-")
        runner = work / "runner"
        bin_dir = work / "bin"
        runner.mkdir(parents=True)
        bin_dir.mkdir()
        marker = work / "privileged-ran"
        # The guard refuses, exactly as the real one does when it says no.
        (runner / "clipper-grant-guard.py").write_text(
            "import json, sys\nprint(json.dumps({'refused': 'not this run'}))\nsys.exit(1)\n"
        )
        # Every command after the guard is stubbed, including python: otherwise the
        # watchdog would fail for its own reasons and the exit assertion would pass
        # even with fail-fast removed.
        for command in ("rm", "modal", "python"):
            stub = bin_dir / command
            stub.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
            stub.chmod(0o755)
        result = subprocess.run(
            ["bash", "-c", body],
            cwd=work,
            env={"PATH": f"{bin_dir}:/usr/bin:/bin", "RUNNER_TEMP": str(runner)},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode != 0, name
        assert not marker.exists(), f"{name} ran a privileged command after a refusal"
