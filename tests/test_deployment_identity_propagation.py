"""FP-07: a call authenticated against one deployment must not be answered by another.

This reproduces the defect rather than asserting that a field is present: the run
authenticates deployment M1 through the real provider, the provider builds the
class call it would really make, and the real model-worker check from
scripts/modal_open_models.py then answers that call as deployment M2 would.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from clipper.providers.base import ModelIdentity
from clipper.providers.modal import ModalEditorialProvider

M1 = {
    "app": "clipper-open-editor",
    "deployed_git_sha": "a" * 40,
    "deployment_run_id": "1111",
    "deployment_attempt": "1",
}
# The same run, rerun: GitHub keeps the run id and increments the attempt, so this
# is a different deployment of the same application.
M2 = dict(M1, deployment_attempt="2")
# A different run of the same commit.
M3 = dict(M1, deployment_run_id="2222")


def _model_worker_check(live: dict[str, str]):
    """The real receiving-side check, loaded from the model script with a given identity."""
    source = Path("scripts/modal_open_models.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    names = {"_deployment_identity_record", "deployment_identity", "require_carried_identity"}
    functions = [
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions} == names
    errors = [
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "DeploymentIdentityError"
    ]
    assert len(errors) == 1
    for node in functions:
        node.decorator_list = []
    tree = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *errors,
            *functions,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(tree)
    namespace: dict[str, object] = {
        "Any": object,
        "json": json,
        "APP_NAME": live["app"],
        "DEPLOYED_GIT_SHA": live["deployed_git_sha"],
        "DEPLOYMENT_RUN_ID": live["deployment_run_id"],
        "DEPLOYMENT_ATTEMPT": live["deployment_attempt"],
    }
    exec(compile(tree, "scripts/modal_open_models.py", "exec"), namespace)  # noqa: S102
    return namespace["require_carried_identity"]


def _identity() -> ModelIdentity:
    return ModelIdentity("editor", "requested", "none", "modal-transformers", "prompt", "schema")


def _call_as_the_provider_would() -> dict[str, object]:
    """Run the provider against a fake Modal client and return the class parameters it built."""
    complete = SimpleNamespace(
        remote=Mock(
            return_value={
                "value": {"ok": True},
                "model": _identity().to_dict(),
                "deployment_identity": json.loads(
                    os.environ["CLIPPER_MODEL_DEPLOYMENT_IDENTITY"]
                ),
                "usage": {},
                "runtime": {"worker_lifecycle_id": "w", "model_load_count": 1},
            }
        )
    )
    class_handle = Mock(return_value=SimpleNamespace(complete=complete))
    modal = SimpleNamespace(Cls=SimpleNamespace(from_name=Mock(return_value=class_handle)))
    provider = ModalEditorialProvider(
        app_name="clipper-open-editor",
        class_name="EditorialModel",
        method_name="complete",
        identity=_identity(),
    )
    with patch("clipper.providers.modal.importlib.import_module", return_value=modal):
        provider.complete_json(task="task", payload={})
    parameters = dict(class_handle.call_args.kwargs)
    return {"parameters": parameters, "provider": provider}


def test_a_call_authenticated_against_one_deployment_is_refused_by_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Authenticated M1, answered by M2: the worker refuses before doing the work."""
    monkeypatch.setenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", json.dumps(M1, sort_keys=True))
    built = _call_as_the_provider_would()
    carried = built["parameters"]["deployment_identity"]
    assert json.loads(carried) == M1

    # The same commit deployed again answers the call.
    require_as_m2 = _model_worker_check(M2)
    with pytest.raises(RuntimeError, match="at deployment_attempt: carried='1' live='2'"):
        require_as_m2({"deployment_identity": carried})

    # and a different run of the same commit is refused at the run id
    require_as_m3 = _model_worker_check(M3)
    with pytest.raises(RuntimeError, match="at deployment_run_id: carried='1111' live='2222'"):
        require_as_m3({"deployment_identity": carried})


def test_the_deployment_that_was_authenticated_answers_normally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The matching deployment accepts the same call, so the check is not a blanket refusal."""
    monkeypatch.setenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", json.dumps(M1, sort_keys=True))
    built = _call_as_the_provider_would()
    carried = built["parameters"]["deployment_identity"]

    require_as_m1 = _model_worker_check(M1)
    require_as_m1({"deployment_identity": carried})


def test_a_redeployment_with_a_different_commit_is_refused_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", json.dumps(M1, sort_keys=True))
    built = _call_as_the_provider_would()
    carried = built["parameters"]["deployment_identity"]

    other_commit = dict(M3, deployed_git_sha="b" * 40)
    require_as_other = _model_worker_check(other_commit)
    with pytest.raises(RuntimeError, match="not the one the request was verified against"):
        require_as_other({"deployment_identity": carried})


def _editorial_model(load_weights: object, *, live: dict[str, str]):
    """The real EditorialModel class, with its weight loader replaced."""
    import uuid

    source = Path("scripts/modal_open_models.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    classes = [
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "EditorialModel"
    ]
    assert len(classes) == 1
    model_class = classes[0]
    model_class.decorator_list = []
    for node in ast.walk(model_class):
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    helpers = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {"_deployment_identity_record", "deployment_identity", "require_carried_identity"}
    ]
    for node in helpers:
        node.decorator_list = []
    errors = [
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "DeploymentIdentityError"
    ]
    tree = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *errors,
            *helpers,
            model_class,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(tree)
    namespace: dict[str, object] = {
        "Any": object,
        "json": json,
        "uuid": uuid,
        "APP_NAME": live["app"],
        "DEPLOYED_GIT_SHA": live["deployed_git_sha"],
        "DEPLOYMENT_RUN_ID": live["deployment_run_id"],
        "DEPLOYMENT_ATTEMPT": live["deployment_attempt"],
        "_load_editorial_model": load_weights,
        "_verify_editorial_generation_runtime_contract": lambda: {},
        "_editorial_device_distribution": lambda model: {},
        "_editorial_model_evidence": lambda *a, **k: {},
    }
    exec(compile(tree, "scripts/modal_open_models.py", "exec"), namespace)  # noqa: S102
    return namespace["EditorialModel"]


def test_a_foreign_worker_refuses_before_it_loads_weights() -> None:
    """FP-07: the guard has to run before the expensive work, not after it."""
    load_weights = Mock()
    model_class = _editorial_model(load_weights, live=M2)
    worker = model_class(deployment_identity=json.dumps(M1, sort_keys=True))

    with pytest.raises(RuntimeError, match="deployment_attempt"):
        worker.load_model()

    load_weights.assert_not_called()


def test_the_matching_worker_reaches_weight_loading() -> None:
    """The positive control: the guard lets the same call through to the loader."""

    class ReachedLoader(Exception):
        pass

    def load_weights() -> None:
        raise ReachedLoader

    model_class = _editorial_model(load_weights, live=M1)
    worker = model_class(deployment_identity=json.dumps(M1, sort_keys=True))

    with pytest.raises(ReachedLoader):
        worker.load_model()


def test_a_provider_keeps_the_identity_it_was_built_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP-07/T3: a later change to the process environment cannot re-point a provider."""
    monkeypatch.setenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", json.dumps(M1, sort_keys=True))

    complete = SimpleNamespace(
        remote=Mock(
            return_value={
                "value": {"ok": True},
                "model": _identity().to_dict(),
                "deployment_identity": json.loads(
                    os.environ["CLIPPER_MODEL_DEPLOYMENT_IDENTITY"]
                ),
                "usage": {},
                "runtime": {"worker_lifecycle_id": "w", "model_load_count": 1},
            }
        )
    )
    class_handle = Mock(return_value=SimpleNamespace(complete=complete))
    modal = SimpleNamespace(Cls=SimpleNamespace(from_name=Mock(return_value=class_handle)))
    provider = ModalEditorialProvider(
        app_name="clipper-open-editor",
        class_name="EditorialModel",
        method_name="complete",
        identity=_identity(),
    )
    with patch("clipper.providers.modal.importlib.import_module", return_value=modal):
        provider.complete_json(task="task", payload={})
        built_for = json.loads(class_handle.call_args.kwargs["deployment_identity"])
        assert built_for == M1

        # another execution in the same process authenticates a different deployment
        monkeypatch.setenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", json.dumps(M2, sort_keys=True))
        provider.complete_json(task="task", payload={})

    # the first provider still constructs and calls as the deployment it was built for
    assert json.loads(class_handle.call_args.kwargs["deployment_identity"]) == M1
    assert complete.remote.call_args.args[0]["deployment_identity"] == M1
