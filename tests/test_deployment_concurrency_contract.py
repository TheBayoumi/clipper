"""FP-03: the application names are the shared resource, so every writer is serialised.

A deployment writes named Modal applications. Two deployments from different refs
into the same names must not interleave, and none may be cancelled halfway, which
would leave one application on one commit and the next on another.
"""

from __future__ import annotations

import re
from pathlib import Path

WORKFLOWS = Path(".github/workflows")
_APP_NAME = re.compile(r'APP_NAME\s*=\s*(?:os\.getenv\(\s*[^,]+,\s*)?"([^"]+)"')
_DEPLOY = re.compile(r"modal\s+deploy\s+(scripts/[\w./-]+\.py)")


def _deployed_apps(script: Path) -> set[str]:
    match = _APP_NAME.search(script.read_text(encoding="utf-8"))
    assert match, f"{script} declares no application name"
    return {match.group(1)}


def _writers() -> dict[str, set[str]]:
    """Workflow name to the application names it deploys."""
    writers: dict[str, set[str]] = {}
    for workflow in sorted(WORKFLOWS.glob("*.yml")):
        text = workflow.read_text(encoding="utf-8")
        apps: set[str] = set()
        for target in _DEPLOY.findall(text):
            apps |= _deployed_apps(Path(target))
        if apps:
            writers[workflow.name] = apps
    return writers


def _concurrency(text: str) -> tuple[str, bool]:
    block = text.split("concurrency:", 1)[1].split("\njobs:", 1)[0]
    group = re.search(r"group:\s*(\S+)", block)
    cancel = re.search(r"cancel-in-progress:\s*(\S+)", block)
    assert group, "workflow declares no concurrency group"
    assert cancel, "workflow does not state cancel-in-progress"
    return group.group(1), cancel.group(1).lower() == "true"


def test_every_application_name_has_exactly_one_writer() -> None:
    """Two workflows deploying the same name would interleave whatever their groups say."""
    seen: dict[str, str] = {}
    for workflow, apps in _writers().items():
        for app in apps:
            assert app not in seen, f"{app} is deployed by both {seen[app]} and {workflow}"
            seen[app] = workflow
    assert seen, "no workflow deploys a Modal application"


def test_no_writer_serialises_on_the_ref_or_cancels_a_deployment() -> None:
    """The ref is not the shared resource: the application name is."""
    for workflow in _writers():
        text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
        group, cancels = _concurrency(text)
        assert "${{" not in group, f"{workflow} serialises on an expression: {group}"
        assert not cancels, f"{workflow} can cancel a deployment in progress"


def test_the_pipeline_and_model_applications_deploy_under_one_group() -> None:
    """Both clipper applications are written by one workflow and must move together."""
    writers = _writers()
    owner = [name for name, apps in writers.items() if "clipper-open-editor" in apps]
    assert len(owner) == 1, owner
    assert "clipper-production-pipeline" in writers[owner[0]]
    group, cancels = _concurrency((WORKFLOWS / owner[0]).read_text(encoding="utf-8"))
    assert group == "clipper-modal-workers-deployment"
    assert not cancels
