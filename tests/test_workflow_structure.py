"""The workflow file's structure, asserted rather than assumed."""

from __future__ import annotations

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
    marker = script.index('create(f"{MARKERS}')
    assert marker < refusal
