from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, AsyncMock, Mock, patch
from unittest.mock import call as mock_call

import pytest

from clipper import modal_execution
from clipper.modal_execution import (
    ProductionCallNotTerminated,
    ProductionCallSubmissionFailed,
    _acquire_remote_source,
    _authenticated_deployment_identities,
    _cancel_confirmation_seconds,
    _cancel_remote_call,
    _cancellation_confirmation_is_terminal,
    _class,
    _deploy,
    _explicit_candidates,
    _function,
    _invoke_remote_tracked,
    _load_reviewed_resume_provenance,
    _local_git_sha,
    _materialize_remote_run,
    _runtime_source_sha,
    _UsageLedger,
    _validate_model_access,
    _verify_deployed_runtime_sha,
    ensure_modal_runtime,
    run_modal_pipeline,
)
from clipper.modal_execution import (
    _spawn_recoverable_modal_call as _real_spawn_recoverable_modal_call,
)
from clipper.models import VideoCandidate

AUTHENTICATED_IDENTITIES = {
    "model": {
        "app": "clipper-open-editor",
        "deployed_git_sha": "a" * 40,
        "deployment_run_id": "1234",
        "deployment_attempt": "1",
    },
    "pipeline": {
        "app": "clipper-production-pipeline",
        "deployed_git_sha": "a" * 40,
        "deployment_run_id": "1234",
        "deployment_attempt": "1",
    },
}


@pytest.fixture(autouse=True)
def _stub_authenticated_identities(monkeypatch: pytest.MonkeyPatch) -> None:
    """FP-07: a run carries the identities it verified; the record reader has its own tests."""
    monkeypatch.setattr(
        "clipper.modal_execution._authenticated_deployment_identities",
        lambda **_: AUTHENTICATED_IDENTITIES,
    )


class NotFoundError(RuntimeError):
    pass


class ServiceError(RuntimeError):
    pass


class InputCancellation(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _synthetic_recoverable_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    def spawn(
        function: Any,
        request: dict[str, Any],
        **_kwargs: object,
    ) -> tuple[Any, float, None]:
        started = __import__("time").monotonic()
        return function.spawn(request), started, None

    monkeypatch.setattr("clipper.modal_execution._spawn_recoverable_modal_call", spawn)


def _fake_modal_submission_modules(
    *,
    map_response: object,
    put_response: object | None = None,
    put_error: Exception | None = None,
) -> tuple[object, object, object, object, object, list[str]]:
    events: list[str] = []
    stub = SimpleNamespace(
        FunctionMap=AsyncMock(return_value=map_response),
        FunctionPutInputs=AsyncMock(),
    )
    if put_error is not None:
        stub.FunctionPutInputs.side_effect = put_error
    else:
        stub.FunctionPutInputs.return_value = put_response
    internal_function = SimpleNamespace(
        object_id="fu-recoverable",
        client=SimpleNamespace(stub=stub),
        hydrate=AsyncMock(),
    )

    class Synchronizer:
        def _translate_in(self, _function: object) -> object:
            return internal_function

        def create_blocking(self, async_function: Any) -> Any:
            return lambda: asyncio.run(async_function())

    synchronizer = Synchronizer()
    async_utils = SimpleNamespace(synchronizer=synchronizer)
    function_utils = SimpleNamespace(_create_input=AsyncMock(return_value="serialized-input"))

    def map_request(**kwargs: object) -> object:
        return SimpleNamespace(**kwargs)

    def put_request(**kwargs: object) -> object:
        events.append("put-input")
        return SimpleNamespace(**kwargs)

    api_pb2 = SimpleNamespace(
        FUNCTION_CALL_TYPE_UNARY=1,
        FUNCTION_CALL_INVOCATION_TYPE_ASYNC=2,
        FunctionMapRequest=map_request,
        FunctionPutInputsRequest=put_request,
    )
    call = Mock()
    call.object_id = "fc-recoverable"

    def from_id(call_id: str) -> object:
        events.append("from-id")
        assert call_id == "fc-recoverable"
        return call

    modal = SimpleNamespace(FunctionCall=SimpleNamespace(from_id=from_id))
    return modal, async_utils, function_utils, api_pb2, stub, events


def test_recoverable_modal_submission_allocates_handle_before_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    map_response = SimpleNamespace(
        function_call_id="fc-recoverable",
        pipelined_inputs=[],
    )
    put_response = SimpleNamespace(inputs=[SimpleNamespace(input_id="in-1")])
    modal, async_utils, function_utils, api_pb2, stub, events = _fake_modal_submission_modules(
        map_response=map_response,
        put_response=put_response,
    )
    modules = {
        "modal": modal,
        "modal._utils.async_utils": async_utils,
        "modal._utils.function_utils": function_utils,
        "modal_proto.api_pb2": api_pb2,
    }
    monkeypatch.setattr("clipper.modal_execution.time.monotonic", lambda: 12.5)
    monkeypatch.setattr(
        "clipper.modal_execution.importlib.import_module",
        lambda name: modules[name],
    )

    call, started, error = _real_spawn_recoverable_modal_call(
        object(),
        {"request": True},
        budget=_UsageLedger(),
        gpu_count=1.0,
        estimated_usd_per_second=0.01,
    )

    assert call.object_id == "fc-recoverable"
    assert started == pytest.approx(12.5)
    assert error is None
    assert events == ["from-id", "put-input"]
    function_utils._create_input.assert_awaited_once()
    map_request = stub.FunctionMap.await_args.args[0]
    assert map_request.function_id == "fu-recoverable"
    assert not hasattr(map_request, "pipelined_inputs")
    put_request = stub.FunctionPutInputs.await_args.args[0]
    assert put_request.function_call_id == "fc-recoverable"
    assert put_request.function_id == "fu-recoverable"
    assert put_request.inputs == ["serialized-input"]


@pytest.mark.parametrize(
    ("map_response", "error_match"),
    [
        (
            SimpleNamespace(function_call_id="", pipelined_inputs=[]),
            "did not allocate a recoverable function_call_id",
        ),
        (
            SimpleNamespace(
                function_call_id="fc-recoverable",
                pipelined_inputs=[SimpleNamespace(input_id="unexpected")],
            ),
            "unexpectedly attached producer inputs",
        ),
    ],
)
def test_recoverable_modal_submission_rejects_unsafe_call_allocation(
    monkeypatch: pytest.MonkeyPatch,
    map_response: object,
    error_match: str,
) -> None:
    modal, async_utils, function_utils, api_pb2, stub, events = _fake_modal_submission_modules(
        map_response=map_response,
        put_response=SimpleNamespace(inputs=[SimpleNamespace(input_id="in-1")]),
    )
    modules = {
        "modal": modal,
        "modal._utils.async_utils": async_utils,
        "modal._utils.function_utils": function_utils,
        "modal_proto.api_pb2": api_pb2,
    }
    monkeypatch.setattr(
        "clipper.modal_execution.importlib.import_module",
        lambda name: modules[name],
    )

    with pytest.raises(RuntimeError, match=error_match):
        _real_spawn_recoverable_modal_call(
            object(),
            {"request": True},
            budget=_UsageLedger(),
            gpu_count=1.0,
            estimated_usd_per_second=0.01,
        )

    stub.FunctionPutInputs.assert_not_awaited()
    function_utils._create_input.assert_not_awaited()
    assert events == []


def test_recoverable_modal_submission_reconciles_missing_input_ack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    map_response = SimpleNamespace(
        function_call_id="fc-recoverable",
        pipelined_inputs=[],
    )
    modal, async_utils, function_utils, api_pb2, _stub, events = _fake_modal_submission_modules(
        map_response=map_response,
        put_response=SimpleNamespace(inputs=[]),
    )
    modules = {
        "modal": modal,
        "modal._utils.async_utils": async_utils,
        "modal._utils.function_utils": function_utils,
        "modal_proto.api_pb2": api_pb2,
    }
    monkeypatch.setattr("clipper.modal_execution.time.monotonic", lambda: 3.0)
    monkeypatch.setattr(
        "clipper.modal_execution.importlib.import_module",
        lambda name: modules[name],
    )

    call, started, error = _real_spawn_recoverable_modal_call(
        object(),
        {"request": True},
        budget=_UsageLedger(),
        gpu_count=1.0,
        estimated_usd_per_second=0.01,
    )

    assert call.object_id == "fc-recoverable"
    assert started == pytest.approx(3.0)
    assert isinstance(error, ProductionCallSubmissionFailed)
    assert error.call_id == "fc-recoverable"
    assert "did not acknowledge exactly one producer input" in error.error
    assert events == ["from-id", "put-input"]


def test_recoverable_modal_submission_reconciles_serialization_failure_before_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 0.0}
    map_response = SimpleNamespace(
        function_call_id="fc-recoverable",
        pipelined_inputs=[],
    )
    modal, async_utils, function_utils, api_pb2, stub, events = _fake_modal_submission_modules(
        map_response=map_response,
        put_response=SimpleNamespace(inputs=[SimpleNamespace(input_id="in-1")]),
    )

    async def fail_serialize(*_args: object, **_kwargs: object) -> object:
        clock["now"] = 0.5
        raise ServiceError("serialization failed")

    function_utils._create_input.side_effect = fail_serialize
    modules = {
        "modal": modal,
        "modal._utils.async_utils": async_utils,
        "modal._utils.function_utils": function_utils,
        "modal_proto.api_pb2": api_pb2,
    }
    monkeypatch.setattr("clipper.modal_execution.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        "clipper.modal_execution.importlib.import_module",
        lambda name: modules[name],
    )
    budget = _UsageLedger()

    call, started, error = _real_spawn_recoverable_modal_call(
        object(),
        {"request": True},
        budget=budget,
        gpu_count=1.0,
        estimated_usd_per_second=0.01,
    )

    assert call.object_id == "fc-recoverable"
    assert started == pytest.approx(0.5)
    assert isinstance(error, ProductionCallSubmissionFailed)
    assert error.call_id == "fc-recoverable"
    assert error.error_type == "ServiceError"
    assert "serialization failed" in error.error
    stub.FunctionPutInputs.assert_not_awaited()
    assert events == ["from-id"]
    assert budget.gpu_seconds == pytest.approx(0.5)
    assert budget.estimated_usd == pytest.approx(0.005)


def test_recoverable_modal_submission_keeps_exact_call_on_lost_ack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    map_response = SimpleNamespace(
        function_call_id="fc-recoverable",
        pipelined_inputs=[],
    )
    modal, async_utils, function_utils, api_pb2, _stub, events = _fake_modal_submission_modules(
        map_response=map_response,
        put_error=ServiceError("input acknowledgement lost"),
    )
    modules = {
        "modal": modal,
        "modal._utils.async_utils": async_utils,
        "modal._utils.function_utils": function_utils,
        "modal_proto.api_pb2": api_pb2,
    }
    monkeypatch.setattr("clipper.modal_execution.time.monotonic", lambda: 4.0)
    monkeypatch.setattr(
        "clipper.modal_execution.importlib.import_module",
        lambda name: modules[name],
    )

    call, started, error = _real_spawn_recoverable_modal_call(
        object(),
        {"request": True},
        budget=_UsageLedger(),
        gpu_count=1.0,
        estimated_usd_per_second=0.01,
    )

    assert call.object_id == "fc-recoverable"
    assert started == pytest.approx(4.0)
    assert isinstance(error, ProductionCallSubmissionFailed)
    assert error.call_id == "fc-recoverable"
    assert error.error_type == "ServiceError"
    assert "acknowledgement lost" in error.error
    assert events == ["from-id", "put-input"]


def _write_brief(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "campaign_id": "campaign",
                "title": "Podcast",
                "objective": "Find worthwhile complete clips",
                "targets": {
                    "mode": "explicit",
                    "videos": [
                        {
                            "video_id": "v1",
                            "url": "https://www.youtube.com/watch?v=v1",
                            "channel_id": "UC1",
                        }
                    ],
                },
                "rights": {"confirmed": True, "authorized_channels": ["UC1"]},
                "content_constraints": {"min_clip_seconds": 20, "max_clip_seconds": 45},
            }
        ),
        encoding="utf-8",
    )


def test_function_hydrates_deployed_handle() -> None:
    handle = Mock()
    from_name = Mock(return_value=handle)
    modal = SimpleNamespace(Function=SimpleNamespace(from_name=from_name))
    with patch("clipper.modal_execution.importlib.import_module", return_value=modal):
        assert _function("app", "worker") is handle
    from_name.assert_called_once_with("app", "worker")
    handle.hydrate.assert_called_once_with()


def test_class_hydrates_deployed_handle() -> None:
    handle = Mock()
    from_name = Mock(return_value=handle)
    modal = SimpleNamespace(Cls=SimpleNamespace(from_name=from_name))
    with patch("clipper.modal_execution.importlib.import_module", return_value=modal):
        assert _class("app", "Worker") is handle
    from_name.assert_called_once_with("app", "Worker")
    handle.hydrate.assert_called_once_with()


def test_function_retries_transient_service_errors() -> None:
    handle = Mock()
    handle.hydrate.side_effect = [ServiceError("unavailable"), ServiceError("unavailable"), None]
    from_name = Mock(return_value=handle)
    modal = SimpleNamespace(Function=SimpleNamespace(from_name=from_name))
    with (
        patch("clipper.modal_execution.time.sleep") as sleep,
        patch("clipper.modal_execution.importlib.import_module", return_value=modal),
    ):
        assert _function("app", "worker") is handle
    assert from_name.call_count == 3
    assert [item.args[0] for item in sleep.call_args_list] == [2.0, 5.0]


def test_function_does_not_retry_nontransient_hydration_failure() -> None:
    handle = Mock()
    handle.hydrate.side_effect = ValueError("bad handle")
    from_name = Mock(return_value=handle)
    modal = SimpleNamespace(Function=SimpleNamespace(from_name=from_name))
    with (
        patch("clipper.modal_execution.importlib.import_module", return_value=modal),
        pytest.raises(ValueError, match="bad handle"),
    ):
        _function("app", "worker")
    from_name.assert_called_once_with("app", "worker")


def test_deploy_requires_modal_cli_and_existing_source(tmp_path: Path) -> None:
    script = tmp_path / "worker.py"
    with (
        patch("clipper.modal_execution.shutil.which", return_value=None),
        pytest.raises(RuntimeError, match="Modal CLI"),
    ):
        _deploy(script)

    with (
        patch("clipper.modal_execution.shutil.which", return_value="modal"),
        pytest.raises(RuntimeError, match="deployment source"),
    ):
        _deploy(script)

    script.write_text("# worker\n", encoding="utf-8")
    with (
        patch("clipper.modal_execution.shutil.which", return_value="modal"),
        patch("clipper.modal_execution._repo_root", return_value=tmp_path),
        patch("clipper.modal_execution._local_git_sha", return_value="a" * 40),
        patch("clipper.modal_execution.subprocess.run") as run,
    ):
        _deploy(script)
    run.assert_called_once_with(
        ["modal", "deploy", str(script)],
        check=True,
        timeout=1800,
        cwd=tmp_path,
        env=run.call_args.kwargs["env"],
    )
    assert run.call_args.kwargs["env"]["CLIPPER_DEPLOYED_GIT_SHA"] == "a" * 40


def test_deploy_retries_cli_failure(tmp_path: Path) -> None:
    script = tmp_path / "worker.py"
    script.write_text("# worker\n", encoding="utf-8")
    failure = subprocess.CalledProcessError(1, ["modal", "deploy", str(script)])
    with (
        patch("clipper.modal_execution.shutil.which", return_value="modal"),
        patch("clipper.modal_execution._repo_root", return_value=tmp_path),
        patch("clipper.modal_execution._local_git_sha", return_value="a" * 40),
        patch("clipper.modal_execution.subprocess.run", side_effect=[failure, None]) as run,
        patch("clipper.modal_execution.time.sleep") as sleep,
    ):
        _deploy(script)
    assert run.call_count == 2
    sleep.assert_called_once_with(2.0)


def test_deploy_raises_after_final_cli_failure(tmp_path: Path) -> None:
    script = tmp_path / "worker.py"
    script.write_text("# worker\n", encoding="utf-8")
    failure = subprocess.CalledProcessError(1, ["modal", "deploy", str(script)])
    with (
        patch("clipper.modal_execution.shutil.which", return_value="modal"),
        patch("clipper.modal_execution._repo_root", return_value=tmp_path),
        patch("clipper.modal_execution._local_git_sha", return_value="a" * 40),
        patch("clipper.modal_execution.subprocess.run", side_effect=failure) as run,
        patch("clipper.modal_execution.time.sleep"),
        pytest.raises(subprocess.CalledProcessError),
    ):
        _deploy(script)
    assert run.call_count == 3


def test_ensure_modal_runtime_attaches_without_deploying_when_apps_exist() -> None:
    with (
        patch("clipper.modal_execution._function", return_value=Mock()) as function,
        patch("clipper.modal_execution._class", return_value=Mock()) as cls,
        patch("clipper.modal_execution._deploy") as deploy,
        patch("clipper.modal_execution._repo_script", side_effect=lambda name: Path(name)),
        patch("clipper.modal_execution._validate_model_access") as validate,
    ):
        ensure_modal_runtime()
    assert function.call_count == 9
    assert cls.call_count == 3
    deploy.assert_not_called()
    validate.assert_called_once_with("clipper-open-editor")


def test_ensure_modal_runtime_repairs_missing_model_without_redeploying_pipeline() -> None:
    calls: list[tuple[str, str]] = []
    model_failed = False

    def fake_function(app: str, name: str) -> Mock:
        nonlocal model_failed
        calls.append((app, name))
        if name == "transcribe" and not model_failed:
            model_failed = True
            raise NotFoundError("missing model")
        return Mock()

    with (
        patch("clipper.modal_execution._function", side_effect=fake_function),
        patch("clipper.modal_execution._class", return_value=Mock()),
        patch("clipper.modal_execution._deploy") as deploy,
        patch("clipper.modal_execution._repo_script", side_effect=lambda name: Path(name)),
        patch("clipper.modal_execution._validate_model_access") as validate,
    ):
        ensure_modal_runtime()

    assert model_failed is True
    assert [call.args[0].name for call in deploy.call_args_list] == ["modal_open_models.py"]
    assert ("clipper-open-editor", "transcribe") in calls
    assert ("clipper-open-editor", "hf_access_smoke") in calls
    assert ("clipper-production-pipeline", "run_full_cycle") in calls
    validate.assert_called_once_with("clipper-open-editor")


def test_ensure_modal_runtime_repairs_missing_pipeline_only() -> None:
    calls: list[tuple[str, str]] = []
    pipeline_failed = False

    def fake_function(app: str, name: str) -> Mock:
        nonlocal pipeline_failed
        calls.append((app, name))
        if (
            app == "clipper-production-pipeline"
            and name == "acquire_source"
            and not pipeline_failed
        ):
            pipeline_failed = True
            raise NotFoundError("missing pipeline")
        return Mock()

    with (
        patch("clipper.modal_execution._function", side_effect=fake_function),
        patch("clipper.modal_execution._class", return_value=Mock()),
        patch("clipper.modal_execution._deploy") as deploy,
        patch("clipper.modal_execution._repo_script", side_effect=lambda name: Path(name)),
        patch("clipper.modal_execution._validate_model_access") as validate,
    ):
        ensure_modal_runtime()

    assert pipeline_failed is True
    deploy.assert_called_once_with(Path("modal_pipeline.py"))
    assert ("clipper-open-editor", "editorial_schema_smoke") in calls
    assert ("clipper-production-pipeline", "run_full_cycle") in calls
    validate.assert_called_once_with("clipper-open-editor")


def test_ensure_modal_runtime_does_not_redeploy_on_connectivity_failure() -> None:
    with (
        patch("clipper.modal_execution._function", side_effect=ServiceError("unavailable")),
        patch("clipper.modal_execution._class", return_value=Mock()),
        patch("clipper.modal_execution._deploy") as deploy,
        pytest.raises(RuntimeError, match="control-plane validation failed"),
    ):
        ensure_modal_runtime()
    deploy.assert_not_called()


def test_ensure_modal_runtime_fails_closed_after_unsuccessful_redeploy() -> None:
    with (
        patch(
            "clipper.modal_execution._function",
            side_effect=[NotFoundError("missing"), RuntimeError("still missing")],
        ),
        patch("clipper.modal_execution._class", return_value=Mock()),
        patch("clipper.modal_execution._deploy"),
        pytest.raises(RuntimeError, match="unavailable after runtime repair"),
    ):
        ensure_modal_runtime()


def test_validate_model_access_requires_successful_remote_smoke() -> None:
    smoke = Mock()
    smoke.remote.return_value = {
        "ok": True,
        "model_id": "pyannote/speaker-diarization-community-1",
        "revision": "revision",
    }
    with patch("clipper.modal_execution._function", return_value=smoke) as function:
        _validate_model_access("clipper-open-editor")
    function.assert_called_once_with("clipper-open-editor", "hf_access_smoke")

    smoke.remote.return_value = {"ok": False}
    with (
        patch("clipper.modal_execution._function", return_value=smoke),
        pytest.raises(RuntimeError, match="invalid result"),
    ):
        _validate_model_access("clipper-open-editor")

    smoke.remote.side_effect = RuntimeError("denied")
    with (
        patch("clipper.modal_execution._function", return_value=smoke),
        pytest.raises(RuntimeError, match="Hugging Face access preflight failed"),
    ):
        _validate_model_access("clipper-open-editor")


def test_explicit_candidates_resolve_only_campaign_targets(tmp_path: Path) -> None:
    brief_path = tmp_path / "brief.json"
    _write_brief(brief_path)
    candidates = _explicit_candidates(brief_path)
    assert [item.video_id for item in candidates] == ["v1"]
    assert candidates[0].url == "https://www.youtube.com/watch?v=v1"
    assert candidates[0].channel_id == "UC1"


def test_explicit_candidate_keeps_youtube_url_when_supplemental_media_url_exists(
    tmp_path: Path,
) -> None:
    brief_path = tmp_path / "brief.json"
    _write_brief(brief_path)
    payload = json.loads(brief_path.read_text(encoding="utf-8"))
    payload["targets"]["videos"][0]["media_url"] = (
        "https://drive.google.com/file/d/supplemental/view"
    )
    brief_path.write_text(json.dumps(payload), encoding="utf-8")

    candidates = _explicit_candidates(brief_path)
    assert candidates[0].url == "https://www.youtube.com/watch?v=v1"


def test_acquire_remote_source_uses_modal_egress_and_validates_quality() -> None:
    function = Mock()
    call = Mock()
    call.get.return_value = {
        "video_id": "v1",
        "channel_id": "UC1",
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "quality_policy": "highest_available_no_transcode",
        "bytes": 123,
        "sha256": "abc",
    }
    function.with_options.return_value.spawn.return_value = call
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    result = _acquire_remote_source(
        function, candidate, expected_git_sha="a" * 40, budget=_UsageLedger()
    )
    assert result["sha256"] == "abc"
    function.with_options.assert_called_once_with(cloud="gcp", timeout=1800)
    function.with_options.return_value.spawn.assert_called_once_with(
        {
            "video_id": "v1",
            "channel_id": "UC1",
            "video_url": "https://youtu.be/v1",
            "expected_git_sha": "a" * 40,
        }
    )


def test_acquire_remote_source_exhausts_invalid_and_failed_egress() -> None:
    """Every egress failing in a way it can prove exhausts the acquisition.

    A returned result is a proven failure: the call finished and answered the
    wrong thing, so the next egress may be tried. An exception that leaves the
    call's termination unproven is a different case, and it stops the
    acquisition instead - see the regression below.
    """

    class ProvenFailure:
        def with_options(self, **_kwargs: object) -> ProvenFailure:
            return self

        def spawn(self, _payload: dict[str, object]) -> Mock:
            call = Mock()
            call.get.return_value = {"video_id": "other", "channel_id": "UC1"}
            return call

    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    with pytest.raises(RuntimeError, match="source acquisition failed"):
        _acquire_remote_source(
            ProvenFailure(),
            candidate,
            expected_git_sha="a" * 40,
            budget=_UsageLedger(),
        )

    function = Mock()
    call = Mock()
    call.get.return_value = {
        "video_id": "v1",
        "channel_id": "UC1",
        "quality_policy": "downgraded",
    }
    function.with_options.return_value.spawn.return_value = call
    with pytest.raises(RuntimeError, match="source acquisition failed"):
        _acquire_remote_source(
            function,
            candidate,
            expected_git_sha="a" * 40,
            budget=_UsageLedger(),
        )


def test_a_cancelled_call_that_is_not_proven_terminated_stops_the_acquisition() -> None:
    """FP-33: requesting cancellation is not proving termination.

    The reviewer's ruling: a bounded cancellation attempt is not, by itself,
    proof that the remote call has ended, so no later egress may start and the
    failure is escalated as unproven termination.
    """

    class UnprovenCall:
        def __init__(self) -> None:
            self.cancelled = False

        def hydrate(self) -> None:
            return None

        def get(self, *, timeout: float) -> object:
            assert timeout > 0
            if self.cancelled:
                raise InputCancellation("cancelled")
            raise RuntimeError("blocked")

        def cancel(self, *, terminate_containers: bool) -> None:
            assert terminate_containers is False
            self.cancelled = True

    calls: list[UnprovenCall] = []

    class AlwaysBad:
        def __init__(self) -> None:
            self.spawned = 0

        def with_options(self, **_kwargs: object) -> AlwaysBad:
            return self

        def spawn(self, _payload: dict[str, object]) -> UnprovenCall:
            self.spawned += 1
            call = UnprovenCall()
            calls.append(call)
            return call

    function = AlwaysBad()
    attempts: list[dict[str, object]] = []
    with pytest.raises(ProductionCallNotTerminated):
        _acquire_remote_source(
            function,
            VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1"),
            expected_git_sha="a" * 40,
            budget=_UsageLedger(),
            attempt_evidence=attempts,
            execution_id="e" * 32,
        )

    assert [item["status"] for item in attempts] == ["FAIL"]
    assert attempts[0]["error_type"] == "RuntimeError"
    assert calls[0].cancelled is True, "cancellation was requested before giving up"
    assert function.spawned == 1, "no later egress may start on unproven termination"


def test_acquire_remote_source_skips_invalid_response_and_uses_default_budget() -> None:
    invalid_call = Mock()
    invalid_call.get.return_value = "invalid"
    success_call = Mock()
    success_call.get.return_value = {
        "video_id": "v1",
        "channel_id": "UC1",
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "quality_policy": "highest_available_no_transcode",
        "bytes": 123,
        "sha256": "a" * 64,
    }
    first_variant = SimpleNamespace(spawn=Mock(return_value=invalid_call))
    second_variant = SimpleNamespace(spawn=Mock(return_value=success_call))
    function = Mock()
    function.with_options.side_effect = [first_variant, second_variant]

    result = _acquire_remote_source(
        function,
        VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1"),
        expected_git_sha="a" * 40,
    )

    assert result["sha256"] == "a" * 64
    assert function.with_options.call_args_list == [
        mock_call(cloud="gcp", timeout=1800),
        mock_call(cloud="aws", timeout=1800),
    ]


def test_acquire_remote_source_rejects_wrong_resolved_identity() -> None:
    function = Mock()
    call = Mock()
    call.get.return_value = {
        "video_id": "v1",
        "channel_id": "UC-other",
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "quality_policy": "highest_available_no_transcode",
    }
    function.with_options.return_value.spawn.return_value = call
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    with pytest.raises(RuntimeError, match="source acquisition failed"):
        _acquire_remote_source(
            function,
            candidate,
            expected_git_sha="a" * 40,
            budget=_UsageLedger(),
        )


def test_source_acquisition_cost_is_recorded_in_the_usage_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 0.0}
    monkeypatch.setattr("clipper.modal_execution.time.monotonic", lambda: clock["now"])

    class Call:
        def hydrate(self) -> None:
            return None

        def get(self, *, timeout: float) -> object:
            assert timeout > 0
            clock["now"] = 10.0
            return {
                "video_id": "v1",
                "channel_id": "UC1",
                "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
                "quality_policy": "highest_available_no_transcode",
                "bytes": 123,
                "sha256": "a" * 64,
            }

        def cancel(self, *, terminate_containers: bool) -> None:
            raise AssertionError(terminate_containers)

    function = Mock()
    function.with_options.return_value.spawn.return_value = Call()
    budget = _UsageLedger()
    _acquire_remote_source(
        function,
        VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1"),
        expected_git_sha="a" * 40,
        budget=budget,
    )
    assert budget.gpu_seconds == 0.0
    assert budget.estimated_usd > 0.0


def test_runtime_source_sha_fails_closed_without_or_with_conflicting_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("clipper.modal_execution._repo_root", lambda: tmp_path)
    monkeypatch.delenv("CLIPPER_SOURCE_SHA", raising=False)
    with (
        patch(
            "clipper.modal_execution.subprocess.run", side_effect=FileNotFoundError("git missing")
        ),
        pytest.raises(RuntimeError, match="runtime source SHA is unavailable"),
    ):
        _runtime_source_sha()

    monkeypatch.setenv("CLIPPER_SOURCE_SHA", "not-a-sha")
    with pytest.raises(RuntimeError, match="full immutable source SHA"):
        _runtime_source_sha()

    monkeypatch.setenv("CLIPPER_SOURCE_SHA", "a" * 40)
    with (
        patch("clipper.modal_execution._local_git_sha", return_value="b" * 40),
        pytest.raises(RuntimeError, match="runtime source SHA mismatch"),
    ):
        _runtime_source_sha()


def test_remote_invocation_charges_terminal_usage_before_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timestamps = iter((0.0, 0.49, 0.49, 0.51))
    monkeypatch.setattr("clipper.modal_execution.time.monotonic", lambda: next(timestamps))
    monkeypatch.setenv("CLIPPER_MODAL_SPY_POLL_SECONDS", "5")
    call = Mock()
    call.get.return_value = {"status": "PASS"}
    function = SimpleNamespace(spawn=Mock(return_value=call))
    budget = _UsageLedger()

    result = _invoke_remote_tracked(
        function,
        {},
        budget=budget,
        gpu_count=2.0,
        estimated_usd_per_second=0.0,
    )

    assert result == {"status": "PASS"}
    assert budget.gpu_seconds == pytest.approx(0.98)
    call.cancel.assert_not_called()


def test_source_acquisition_evidences_configuration_and_semantic_failures() -> None:
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    invalid_call = Mock()
    invalid_call.get.return_value = "invalid"
    identity_call = Mock()
    identity_call.get.return_value = {
        "video_id": "v1",
        "channel_id": "wrong",
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "quality_policy": "highest_available_no_transcode",
    }
    quality_call = Mock()
    quality_call.get.return_value = {
        "video_id": "v1",
        "channel_id": "UC1",
        "quality_policy": "downgraded",
    }
    success_call = Mock()
    success_call.get.return_value = {
        "video_id": "v1",
        "channel_id": "UC1",
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "quality_policy": "highest_available_no_transcode",
        "sha256": "a" * 64,
    }
    function = Mock()
    function.with_options.side_effect = [
        RuntimeError("gcp option unavailable"),
        SimpleNamespace(spawn=Mock(return_value=invalid_call)),
        SimpleNamespace(spawn=Mock(return_value=identity_call)),
        SimpleNamespace(spawn=Mock(return_value=quality_call)),
        SimpleNamespace(spawn=Mock(return_value=success_call)),
    ]
    attempts: list[dict[str, object]] = []

    result = _acquire_remote_source(
        function,
        candidate,
        expected_git_sha="a" * 40,
        budget=_UsageLedger(),
        attempt_evidence=attempts,
    )

    assert result["sha256"] == "a" * 64
    assert [attempt["status"] for attempt in attempts] == [
        "FAIL",
        "FAIL",
        "FAIL",
        "FAIL",
        "PASS",
    ]
    assert [attempt.get("phase") for attempt in attempts] == [
        "configuration",
        "validation",
        "validation",
        "validation",
        "complete",
    ]
    assert [attempt.get("error_type") for attempt in attempts[:-1]] == [
        "RuntimeError",
        "InvalidResponse",
        "SourceIdentityError",
        "QualityPolicyError",
    ]
    assert attempts[0]["estimated_usd"] == pytest.approx(0.0)
    assert attempts[0]["gpu_seconds"] == pytest.approx(0.0)


def test_source_acquisition_records_failed_clouds_before_region_success() -> None:
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    failed_calls = []
    variants = []
    for label in ("gcp", "aws", "oci"):
        # A cloud that answers the wrong source has failed provably, so the next
        # egress may be tried; only an unproven termination would stop the pass.
        call = Mock()
        call.get.return_value = {"video_id": f"other-{label}", "channel_id": "UC1"}
        failed_calls.append(call)
        variants.append(SimpleNamespace(spawn=Mock(return_value=call)))
    success_call = Mock()
    success_call.get.return_value = {
        "video_id": "v1",
        "channel_id": "UC1",
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "quality_policy": "highest_available_no_transcode",
        "bytes": 123,
        "sha256": "a" * 64,
    }
    variants.append(SimpleNamespace(spawn=Mock(return_value=success_call)))
    function = Mock()
    function.with_options.side_effect = variants
    attempts: list[dict[str, object]] = []

    result = _acquire_remote_source(
        function,
        candidate,
        expected_git_sha="a" * 40,
        budget=_UsageLedger(),
        attempt_evidence=attempts,
        execution_id="e" * 32,
    )

    assert result["sha256"] == "a" * 64
    assert [item["status"] for item in attempts] == ["FAIL", "FAIL", "FAIL", "PASS"]
    assert function.with_options.call_args_list == [
        mock_call(cloud="gcp", timeout=1800),
        mock_call(cloud="aws", timeout=1800),
        mock_call(cloud="oci", timeout=1800),
        mock_call(region="eu", timeout=1800),
    ]
    for call in failed_calls:
        call.cancel.assert_not_called()
    payload = variants[-1].spawn.call_args.args[0]
    assert payload["execution_id"] == "e" * 32


def test_materialize_remote_run_downloads_only_artifact_directory(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"

    def fake_run(command: list[str], **_kwargs: object) -> None:
        staging = Path(command[-1])
        downloaded = staging / "campaign-run"
        downloaded.mkdir(parents=True)
        (downloaded / "manifest.json").write_text("{}", encoding="utf-8")
        (downloaded / "clip.mp4").write_bytes(b"clip")

    with (
        patch("clipper.modal_execution.shutil.which", return_value="modal"),
        patch("clipper.modal_execution.subprocess.run", side_effect=fake_run) as run,
    ):
        result = _materialize_remote_run(
            artifact_root=artifact_root,
            volume_name="artifacts-volume",
            remote_run_path="/campaign-run",
        )

    assert result == artifact_root / "campaign-run"
    assert (result / "manifest.json").is_file()
    assert (result / "clip.mp4").read_bytes() == b"clip"
    command = run.call_args.args[0]
    assert command[:5] == ["modal", "volume", "get", "--force", "artifacts-volume"]
    child_env = run.call_args.kwargs["env"]
    assert child_env["PYTHONUTF8"] == "1"
    assert child_env["PYTHONIOENCODING"] == "utf-8"


def test_materialize_remote_run_handles_flat_download_and_bad_targets(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    with (
        patch("clipper.modal_execution.shutil.which", return_value=None),
        pytest.raises(RuntimeError, match="Modal CLI"),
    ):
        _materialize_remote_run(
            artifact_root=artifact_root,
            volume_name="volume",
            remote_run_path="/run",
        )

    with (
        patch("clipper.modal_execution.shutil.which", return_value="modal"),
        pytest.raises(RuntimeError, match="invalid remote run path"),
    ):
        _materialize_remote_run(
            artifact_root=artifact_root,
            volume_name="volume",
            remote_run_path="/",
        )

    (artifact_root / "run").mkdir(parents=True)
    with (
        patch("clipper.modal_execution.shutil.which", return_value="modal"),
        pytest.raises(RuntimeError, match="overwrite"),
    ):
        _materialize_remote_run(
            artifact_root=artifact_root,
            volume_name="volume",
            remote_run_path="/run",
        )

    flat_root = tmp_path / "flat-artifacts"

    def flat_run(command: list[str], **_kwargs: object) -> None:
        staging = Path(command[-1])
        (staging / "manifest.json").write_text("{}", encoding="utf-8")
        (staging / "evidence.json").write_text("{}", encoding="utf-8")

    with (
        patch("clipper.modal_execution.shutil.which", return_value="modal"),
        patch("clipper.modal_execution.subprocess.run", side_effect=flat_run),
    ):
        result = _materialize_remote_run(
            artifact_root=flat_root,
            volume_name="volume",
            remote_run_path="/flat-run",
        )
    assert (result / "manifest.json").is_file()
    assert (result / "evidence.json").is_file()


def test_materialize_remote_run_rejects_ambiguous_download(tmp_path: Path) -> None:
    def fake_run(command: list[str], **_kwargs: object) -> None:
        staging = Path(command[-1])
        (staging / "a").mkdir()
        (staging / "b").mkdir()
        (staging / "a" / "manifest.json").write_text("{}", encoding="utf-8")
        (staging / "b" / "manifest.json").write_text("{}", encoding="utf-8")

    with (
        patch("clipper.modal_execution.shutil.which", return_value="modal"),
        patch("clipper.modal_execution.subprocess.run", side_effect=fake_run),
        pytest.raises(RuntimeError, match="expected one manifest"),
    ):
        _materialize_remote_run(
            artifact_root=tmp_path / "artifacts",
            volume_name="volume",
            remote_run_path="/run",
        )


def test_run_modal_pipeline_acquires_in_modal_runs_remote_and_materializes(tmp_path: Path) -> None:
    brief_path = tmp_path / "brief.json"
    _write_brief(brief_path)
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    acquire = Mock()
    runner = Mock()
    remote_result = {
        "execution_id": "e" * 32,
        "deployed_git_sha": "a" * 40,
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "run_path": "/campaign-run",
        "run_volume": "clipper-production-artifacts",
    }
    materialized = tmp_path / "artifacts" / "campaign-run"

    def fake_function(_app: str, name: str) -> Mock:
        return acquire if name == "acquire_source" else runner

    with (
        patch("clipper.modal_execution.ensure_modal_runtime") as ensure,
        patch("clipper.modal_execution._explicit_candidates", return_value=[candidate]),
        patch("clipper.modal_execution._verify_deployed_runtime_sha", return_value="a" * 40),
        patch("clipper.modal_execution.uuid.uuid4", return_value=SimpleNamespace(hex="e" * 32)),
        patch("clipper.modal_execution._function", side_effect=fake_function),
        patch(
            "clipper.modal_execution._acquire_remote_source",
            return_value={
                "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
                "quality_policy": "highest_available_no_transcode",
                "sha256": "abc",
            },
        ) as acquire_remote,
        patch(
            "clipper.modal_execution._invoke_remote_tracked",
            return_value=remote_result,
        ) as invoke,
        patch(
            "clipper.modal_execution._materialize_remote_run",
            return_value=materialized,
        ) as download,
    ):
        result = run_modal_pipeline(
            brief_path,
            artifact_root=tmp_path / "artifacts",
            resume_from_run_id=None,
            render=True,
            fresh_inference=False,
        )

    assert result == materialized
    ensure.assert_called_once_with()
    acquire_remote.assert_called_once_with(
        acquire,
        candidate,
        expected_git_sha="a" * 40,
        budget=ANY,
        execution_id="e" * 32,
        deployment_identity=AUTHENTICATED_IDENTITIES["pipeline"],
    )
    assert invoke.call_args.args[0] is runner
    payload = invoke.call_args.args[1]
    ledger = invoke.call_args.kwargs["budget"]
    assert isinstance(ledger, _UsageLedger)
    assert payload["resume_from_run_id"] is None
    assert payload["resume_provenance"] is None
    assert payload["render"] is True
    assert payload["fresh_inference"] is False
    assert payload["git_sha"] == "a" * 40
    assert payload["execution_id"] == "e" * 32
    assert "max_gpu_seconds" not in payload
    assert "max_estimated_usd" not in payload
    download.assert_called_once_with(
        artifact_root=tmp_path / "artifacts",
        volume_name="clipper-production-artifacts",
        remote_run_path="/campaign-run",
    )


def test_run_modal_pipeline_fails_closed_for_runtime_empty_targets_and_bad_runner(
    tmp_path: Path,
) -> None:
    brief_path = tmp_path / "brief.json"
    _write_brief(brief_path)
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")

    with (
        patch(
            "clipper.modal_execution.ensure_modal_runtime",
            side_effect=RuntimeError("model access denied"),
        ),
        patch("clipper.modal_execution._function") as function,
        pytest.raises(RuntimeError, match="model access denied"),
    ):
        run_modal_pipeline(
            brief_path,
            artifact_root=tmp_path / "artifacts",
            resume_from_run_id=None,
            render=True,
            fresh_inference=False,
        )
    function.assert_not_called()

    with (
        patch("clipper.modal_execution.ensure_modal_runtime"),
        patch("clipper.modal_execution._function", return_value=Mock()),
        patch("clipper.modal_execution._explicit_candidates", return_value=[]),
        pytest.raises(RuntimeError, match="no explicit authorized targets"),
    ):
        run_modal_pipeline(
            brief_path,
            artifact_root=tmp_path / "artifacts-empty",
            resume_from_run_id=None,
            render=True,
            fresh_inference=False,
        )

    acquire = Mock()
    runner = Mock()
    with (
        patch("clipper.modal_execution.ensure_modal_runtime"),
        patch("clipper.modal_execution._explicit_candidates", return_value=[candidate]),
        patch("clipper.modal_execution._verify_deployed_runtime_sha", return_value="a" * 40),
        patch("clipper.modal_execution.uuid.uuid4", return_value=SimpleNamespace(hex="e" * 32)),
        patch(
            "clipper.modal_execution._function",
            side_effect=lambda _app, name: acquire if name == "acquire_source" else runner,
        ),
        patch(
            "clipper.modal_execution._acquire_remote_source",
            return_value={
                "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
                "quality_policy": "highest_available_no_transcode",
            },
        ),
        patch("clipper.modal_execution._invoke_remote_tracked", return_value="invalid"),
        pytest.raises(RuntimeError, match="invalid response"),
    ):
        run_modal_pipeline(
            brief_path,
            artifact_root=tmp_path / "artifacts-invalid",
            resume_from_run_id=None,
            render=True,
            fresh_inference=False,
        )

    no_path_result = {
        "execution_id": "e" * 32,
        "deployed_git_sha": "a" * 40,
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "run_path": "",
    }
    with (
        patch("clipper.modal_execution.ensure_modal_runtime"),
        patch("clipper.modal_execution._explicit_candidates", return_value=[candidate]),
        patch("clipper.modal_execution._verify_deployed_runtime_sha", return_value="a" * 40),
        patch("clipper.modal_execution.uuid.uuid4", return_value=SimpleNamespace(hex="e" * 32)),
        patch(
            "clipper.modal_execution._function",
            side_effect=lambda _app, name: acquire if name == "acquire_source" else runner,
        ),
        patch(
            "clipper.modal_execution._acquire_remote_source",
            return_value={
                "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
                "quality_policy": "highest_available_no_transcode",
            },
        ),
        patch("clipper.modal_execution._invoke_remote_tracked", return_value=no_path_result),
        pytest.raises(RuntimeError, match="no run path"),
    ):
        run_modal_pipeline(
            brief_path,
            artifact_root=tmp_path / "artifacts-no-path",
            resume_from_run_id=None,
            render=True,
            fresh_inference=False,
        )


def test_verify_deployed_runtime_sha_requires_both_apps_match_local_checkout() -> None:
    expected = "a" * 40
    model = Mock()
    model.remote.return_value = {"deployed_git_sha": expected}
    pipeline = Mock()
    pipeline.remote.return_value = {"deployed_git_sha": expected}

    def function(app: str, name: str) -> Mock:
        assert name == "deployment_identity"
        return model if app == "model-app" else pipeline

    with (
        patch("clipper.modal_execution._local_git_sha", return_value=expected),
        patch("clipper.modal_execution._function", side_effect=function),
    ):
        assert (
            _verify_deployed_runtime_sha(model_app="model-app", pipeline_app="pipeline-app")
            == expected
        )

    pipeline.remote.return_value = {"deployed_git_sha": "b" * 40}
    with (
        patch("clipper.modal_execution._local_git_sha", return_value=expected),
        patch("clipper.modal_execution._function", side_effect=function),
        pytest.raises(RuntimeError, match="pipeline deployed SHA mismatch"),
    ):
        _verify_deployed_runtime_sha(model_app="model-app", pipeline_app="pipeline-app")


def test_source_acquisition_rejects_missing_exact_sha_before_remote() -> None:
    function = Mock()
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    with pytest.raises(ValueError, match="full expected_git_sha"):
        _acquire_remote_source(function, candidate, expected_git_sha="")
    function.with_options.assert_not_called()
    function.remote.assert_not_called()


def test_local_git_sha_requires_full_hex_checkout() -> None:
    completed = SimpleNamespace(stdout="A" * 40 + "\n")
    with (
        patch("clipper.modal_execution._repo_root", return_value=Path("/repo")),
        patch("clipper.modal_execution.subprocess.run", return_value=completed) as run,
    ):
        assert _local_git_sha() == "a" * 40
    run.assert_called_once_with(
        ["git", "rev-parse", "HEAD"],
        cwd=Path("/repo"),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    with (
        patch("clipper.modal_execution._repo_root", return_value=Path("/repo")),
        patch(
            "clipper.modal_execution.subprocess.run",
            return_value=SimpleNamespace(stdout="not-a-sha\n"),
        ),
        pytest.raises(RuntimeError, match="full git SHA"),
    ):
        _local_git_sha()


def test_verify_deployed_runtime_sha_rejects_invalid_identity_object() -> None:
    handle = Mock()
    handle.remote.return_value = "invalid"
    with (
        patch("clipper.modal_execution._local_git_sha", return_value="a" * 40),
        patch("clipper.modal_execution._function", return_value=handle),
        pytest.raises(RuntimeError, match="deployment identity is not an object"),
    ):
        _verify_deployed_runtime_sha(model_app="model-app", pipeline_app="pipeline-app")


def test_run_modal_pipeline_rejects_mismatched_execution_or_sha_before_download(
    tmp_path: Path,
) -> None:
    brief_path = tmp_path / "brief.json"
    _write_brief(brief_path)
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    acquire = Mock()
    runner = Mock()

    def fake_function(_app: str, name: str) -> Mock:
        return acquire if name == "acquire_source" else runner

    wrong_execution_result = {
        "execution_id": "f" * 32,
        "deployed_git_sha": "a" * 40,
        "run_path": "/run",
    }
    with (
        patch("clipper.modal_execution.ensure_modal_runtime"),
        patch("clipper.modal_execution._explicit_candidates", return_value=[candidate]),
        patch("clipper.modal_execution._verify_deployed_runtime_sha", return_value="a" * 40),
        patch("clipper.modal_execution.uuid.uuid4", return_value=SimpleNamespace(hex="e" * 32)),
        patch("clipper.modal_execution._function", side_effect=fake_function),
        patch(
            "clipper.modal_execution._acquire_remote_source",
            return_value={
                "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
                "quality_policy": "highest_available_no_transcode",
                "sha256": "abc",
            },
        ),
        patch(
            "clipper.modal_execution._invoke_remote_tracked",
            return_value=wrong_execution_result,
        ),
        patch("clipper.modal_execution._materialize_remote_run") as download,
        pytest.raises(RuntimeError, match="mismatched execution ID"),
    ):
        run_modal_pipeline(
            brief_path,
            artifact_root=tmp_path / "artifacts-execution",
            resume_from_run_id=None,
            render=True,
            fresh_inference=False,
        )
    download.assert_not_called()

    wrong_sha_result = {
        "execution_id": "e" * 32,
        "deployed_git_sha": "b" * 40,
        "run_path": "/run",
    }
    with (
        patch("clipper.modal_execution.ensure_modal_runtime"),
        patch("clipper.modal_execution._explicit_candidates", return_value=[candidate]),
        patch("clipper.modal_execution._verify_deployed_runtime_sha", return_value="a" * 40),
        patch("clipper.modal_execution.uuid.uuid4", return_value=SimpleNamespace(hex="e" * 32)),
        patch("clipper.modal_execution._function", side_effect=fake_function),
        patch(
            "clipper.modal_execution._acquire_remote_source",
            return_value={
                "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
                "quality_policy": "highest_available_no_transcode",
                "sha256": "abc",
            },
        ),
        patch(
            "clipper.modal_execution._invoke_remote_tracked",
            return_value=wrong_sha_result,
        ),
        patch("clipper.modal_execution._materialize_remote_run") as download,
        pytest.raises(RuntimeError, match="mismatched deployed SHA"),
    ):
        run_modal_pipeline(
            brief_path,
            artifact_root=tmp_path / "artifacts-sha",
            resume_from_run_id=None,
            render=True,
            fresh_inference=False,
        )
    download.assert_not_called()


def test_invoke_remote_tracked_cancels_if_hydration_fails() -> None:
    call = Mock()
    call.hydrate.side_effect = ServiceError("hydrate failed")
    function = SimpleNamespace(spawn=Mock(return_value=call))

    with pytest.raises(ServiceError, match="hydrate failed"):
        _invoke_remote_tracked(
            function,
            {},
        )

    call.cancel.assert_called_once_with(terminate_containers=False)


def test_invoke_remote_tracked_cancels_non_timeout_poll_failure() -> None:
    call = Mock()
    call.get.side_effect = [ServiceError("poll failed"), InputCancellation("cancelled")]
    function = SimpleNamespace(spawn=Mock(return_value=call))

    with pytest.raises(ServiceError, match="poll failed"):
        _invoke_remote_tracked(
            function,
            {},
        )

    call.cancel.assert_called_once_with(terminate_containers=False)


def test_invoke_remote_tracked_retries_cancellation_then_preserves_poll_failure() -> None:
    call_handle = Mock()
    call_handle.object_id = "fc-retry"
    call_handle.get.side_effect = [ServiceError("poll failed"), InputCancellation("cancelled")]
    call_handle.cancel.side_effect = [RuntimeError("cancel unavailable"), None]
    function = SimpleNamespace(spawn=Mock(return_value=call_handle))

    with (
        patch("clipper.modal_execution.time.sleep") as sleep,
        pytest.raises(ServiceError, match="poll failed"),
    ):
        _invoke_remote_tracked(
            function,
            {},
        )

    assert call_handle.cancel.call_count == 2
    sleep.assert_called_once_with(2.0)


def test_invoke_remote_tracked_reconciles_lost_input_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 0.0}
    monkeypatch.setattr("clipper.modal_execution.time.monotonic", lambda: clock["now"])

    call = Mock()
    call.object_id = "fc-recovered"
    function = Mock()
    budget = _UsageLedger()

    def recovered_spawn(
        _function: Any,
        _request: dict[str, Any],
        **_kwargs: object,
    ) -> tuple[Any, float, ProductionCallSubmissionFailed]:
        clock["now"] = 0.25
        return (
            call,
            0.0,
            ProductionCallSubmissionFailed(
                "fc-recovered",
                "ServiceError",
                "input acknowledgement lost after acceptance",
            ),
        )

    monkeypatch.setattr(
        "clipper.modal_execution._spawn_recoverable_modal_call",
        recovered_spawn,
    )

    with pytest.raises(ProductionCallSubmissionFailed, match="fc-recovered"):
        _invoke_remote_tracked(
            function,
            {"request": True},
            budget=budget,
            gpu_count=1.0,
            estimated_usd_per_second=0.01,
        )

    call.cancel.assert_called_once_with(terminate_containers=False)
    assert budget.gpu_seconds == pytest.approx(0.25)
    assert budget.estimated_usd == pytest.approx(0.0025)


def test_invoke_remote_tracked_charges_until_cancellation_acknowledgement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 0.0}
    monkeypatch.setattr("clipper.modal_execution.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        "clipper.modal_execution.time.sleep",
        lambda seconds: clock.__setitem__("now", clock["now"] + seconds),
    )

    call_handle = Mock()
    call_handle.object_id = "fc-budget-retry"

    def fail_poll(*, timeout: float) -> object:
        assert timeout > 0
        if call_handle.cancel.call_count:
            raise InputCancellation("cancelled")
        clock["now"] = 0.1
        raise ServiceError("poll failed")

    call_handle.get.side_effect = fail_poll
    call_handle.cancel.side_effect = [RuntimeError("cancel unavailable"), None]
    function = SimpleNamespace(spawn=Mock(return_value=call_handle))
    budget = _UsageLedger()

    with pytest.raises(ServiceError, match="poll failed"):
        _invoke_remote_tracked(
            function,
            {},
            budget=budget,
            gpu_count=1.0,
            estimated_usd_per_second=0.0,
        )

    assert call_handle.cancel.call_count == 2
    assert budget.gpu_seconds == pytest.approx(2.1)


def test_invoke_remote_tracked_fails_closed_when_cancellation_is_unconfirmed() -> None:
    call_handle = Mock()
    call_handle.object_id = "fc-stuck"
    call_handle.get.side_effect = ServiceError("poll failed")
    call_handle.cancel.side_effect = RuntimeError("cancel unavailable")
    function = SimpleNamespace(spawn=Mock(return_value=call_handle))

    with (
        patch("clipper.modal_execution.time.sleep") as sleep,
        pytest.raises(ProductionCallNotTerminated, match="fc-stuck") as caught,
    ):
        _invoke_remote_tracked(
            function,
            {},
        )

    assert caught.value.call_id == "fc-stuck"
    assert call_handle.cancel.call_count == 3
    assert sleep.call_args_list == [mock_call(2.0), mock_call(5.0)]


def test_source_acquisition_does_not_fallback_when_cancellation_is_unconfirmed() -> None:
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    stuck = Mock()
    stuck.object_id = "fc-acquire-stuck"
    stuck.get.side_effect = ServiceError("poll failed")
    stuck.cancel.side_effect = RuntimeError("cancel unavailable")
    function = Mock()
    function.with_options.return_value.spawn.return_value = stuck
    attempts: list[dict[str, object]] = []

    with (
        patch("clipper.modal_execution.time.sleep"),
        pytest.raises(ProductionCallNotTerminated, match="fc-acquire-stuck"),
    ):
        _acquire_remote_source(
            function,
            candidate,
            expected_git_sha="a" * 40,
            budget=_UsageLedger(),
            attempt_evidence=attempts,
        )

    function.with_options.assert_called_once_with(cloud="gcp", timeout=1800)
    assert attempts == [
        {
            "egress": "cloud:gcp",
            "status": "NONTERMINAL_CALL",
            "phase": "invoke",
            "error_type": "ProductionCallNotTerminated",
            "error": attempts[0]["error"],
            "call_id": "fc-acquire-stuck",
            "estimated_usd": attempts[0]["estimated_usd"],
            "gpu_seconds": attempts[0]["gpu_seconds"],
        }
    ]


def test_invoke_remote_tracked_rejects_nonfinite_poll_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    function = SimpleNamespace(spawn=Mock())
    monkeypatch.setenv("CLIPPER_MODAL_SPY_POLL_SECONDS", "nan")
    with pytest.raises(ValueError, match="finite and positive"):
        _invoke_remote_tracked(
            function,
            {},
        )
    function.spawn.assert_not_called()


def test_failed_runner_response_is_authenticated_and_materialized(
    tmp_path: Path,
) -> None:
    brief_path = tmp_path / "brief.json"
    _write_brief(brief_path)
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    acquire = Mock()
    runner = Mock()
    failed_local = tmp_path / "artifacts" / "failed-run"
    failed_result = {
        "status": "FAIL",
        "execution_mode": "content-addressed-resume",
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "execution_id": "e" * 32,
        "deployed_git_sha": "a" * 40,
        "run_path": "/failed-run",
        "run_volume": "clipper-production-artifacts",
    }

    def fake_function(_app: str, name: str) -> Mock:
        return acquire if name == "acquire_source" else runner

    with (
        patch("clipper.modal_execution.ensure_modal_runtime"),
        patch("clipper.modal_execution._explicit_candidates", return_value=[candidate]),
        patch("clipper.modal_execution._verify_deployed_runtime_sha", return_value="a" * 40),
        patch("clipper.modal_execution.uuid.uuid4", return_value=SimpleNamespace(hex="e" * 32)),
        patch("clipper.modal_execution._function", side_effect=fake_function),
        patch(
            "clipper.modal_execution._acquire_remote_source",
            return_value={
                "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
                "quality_policy": "highest_available_no_transcode",
                "sha256": "abc",
            },
        ),
        patch(
            "clipper.modal_execution._invoke_remote_tracked",
            return_value=failed_result,
        ),
        patch(
            "clipper.modal_execution._materialize_remote_run",
            return_value=failed_local,
        ) as materialize,
    ):
        result = run_modal_pipeline(
            brief_path,
            artifact_root=tmp_path / "artifacts",
            resume_from_run_id=None,
            render=True,
            fresh_inference=False,
        )

    assert result == failed_local
    materialize.assert_called_once_with(
        artifact_root=tmp_path / "artifacts",
        volume_name="clipper-production-artifacts",
        remote_run_path="/failed-run",
    )


def test_runtime_source_sha_uses_embedded_image_identity_without_git(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLIPPER_SOURCE_SHA", "a" * 40)
    monkeypatch.setattr("clipper.modal_execution._repo_root", lambda: tmp_path)
    with patch(
        "clipper.modal_execution.subprocess.run",
        side_effect=FileNotFoundError("git missing"),
    ):
        assert _runtime_source_sha() == "a" * 40

    (tmp_path / ".clipper-source-sha").write_text("b" * 40 + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="disagrees"):
        _runtime_source_sha()


def _write_reviewed_resume_registry(root: Path, brief_path: Path) -> dict[str, object]:
    record: dict[str, object] = {
        "schema_version": "clipper-resume-provenance-v1",
        "workflow_run_id": "123",
        "artifact_run_path": "/prior-run",
        "artifact_origin_workflow_run_id": "122",
        "artifact_origin_head_sha": "a" * 40,
        "campaign_id": "campaign",
        "campaign_brief_sha256": __import__("hashlib").sha256(brief_path.read_bytes()).hexdigest(),
        "target_video_id": "v1",
        "source_hashes": {"v1": "b" * 64},
        "cache_root": "/artifacts/_cache",
    }
    acceptance = root / "acceptance"
    acceptance.mkdir(parents=True, exist_ok=True)
    (acceptance / "resume-provenance.json").write_text(
        json.dumps(
            {
                "schema_version": "clipper-resume-provenance-registry-v1",
                "records": {"123": record},
            }
        ),
        encoding="utf-8",
    )
    return record


def test_run_modal_pipeline_forwards_reviewed_resume_provenance(tmp_path: Path) -> None:
    brief_path = tmp_path / "brief.json"
    _write_brief(brief_path)
    repo_root = tmp_path / "repo"
    record = _write_reviewed_resume_registry(repo_root, brief_path)
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    acquire = Mock()
    runner = Mock()
    materialized = tmp_path / "artifacts" / "campaign-run"
    remote_result = {
        "execution_id": "e" * 32,
        "deployed_git_sha": "a" * 40,
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "run_path": "/campaign-run",
        "run_volume": "clipper-production-artifacts",
    }

    def fake_function(_app: str, name: str) -> Mock:
        return acquire if name == "acquire_source" else runner

    with (
        patch("clipper.modal_execution._repo_root", return_value=repo_root),
        patch("clipper.modal_execution.ensure_modal_runtime") as ensure,
        patch("clipper.modal_execution._explicit_candidates", return_value=[candidate]),
        patch("clipper.modal_execution._verify_deployed_runtime_sha", return_value="a" * 40),
        patch("clipper.modal_execution.uuid.uuid4", return_value=SimpleNamespace(hex="e" * 32)),
        patch("clipper.modal_execution._function", side_effect=fake_function),
        patch(
            "clipper.modal_execution._acquire_remote_source",
            return_value={
                "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
                "quality_policy": "highest_available_no_transcode",
                "sha256": "b" * 64,
            },
        ),
        patch(
            "clipper.modal_execution._invoke_remote_tracked",
            return_value=remote_result,
        ) as invoke,
        patch(
            "clipper.modal_execution._materialize_remote_run",
            return_value=materialized,
        ),
    ):
        result = run_modal_pipeline(
            brief_path,
            artifact_root=tmp_path / "artifacts",
            resume_from_run_id="123",
            render=True,
            fresh_inference=False,
        )

    assert result == materialized
    ensure.assert_called_once_with()
    payload = invoke.call_args.args[1]
    assert payload["resume_from_run_id"] == "123"
    assert payload["resume_provenance"] == record


def test_run_modal_pipeline_rejects_missing_resume_provenance_before_modal_work(
    tmp_path: Path,
) -> None:
    brief_path = tmp_path / "brief.json"
    _write_brief(brief_path)
    repo_root = tmp_path / "repo"
    acceptance = repo_root / "acceptance"
    acceptance.mkdir(parents=True)
    (acceptance / "resume-provenance.json").write_text(
        json.dumps(
            {
                "schema_version": "clipper-resume-provenance-registry-v1",
                "records": {},
            }
        ),
        encoding="utf-8",
    )
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    with (
        patch("clipper.modal_execution._repo_root", return_value=repo_root),
        patch("clipper.modal_execution._explicit_candidates", return_value=[candidate]),
        patch("clipper.modal_execution.ensure_modal_runtime") as ensure,
        patch("clipper.modal_execution._function") as function,
        pytest.raises(RuntimeError, match="no reviewed compatible artifact provenance"),
    ):
        run_modal_pipeline(
            brief_path,
            artifact_root=tmp_path / "artifacts",
            resume_from_run_id="missing",
            render=True,
            fresh_inference=False,
        )
    ensure.assert_not_called()
    function.assert_not_called()


def test_cancel_remote_call_requires_exact_terminal_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLIPPER_MODAL_CANCEL_CONFIRM_SECONDS", "7")
    call = Mock()
    call.object_id = "fc-confirmed"
    call.get.side_effect = InputCancellation("cancelled")
    _cancel_remote_call(call)
    call.cancel.assert_called_once_with(terminate_containers=False)
    call.get.assert_called_once_with(timeout=7.0)


def test_cancel_remote_call_rejects_timeout_and_transport_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLIPPER_MODAL_CANCEL_CONFIRM_SECONDS", "2")
    for error in (TimeoutError(), ServiceError("control plane unavailable")):
        call = Mock()
        call.object_id = "fc-unconfirmed"
        call.get.side_effect = error
        with pytest.raises(ProductionCallNotTerminated, match="remained nonterminal"):
            _cancel_remote_call(call)
        call.cancel.assert_called_once_with(terminate_containers=False)


def test_cancel_remote_call_retries_cancel_request_and_validates_confirmation_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLIPPER_MODAL_CANCEL_CONFIRM_SECONDS", "3")
    call = Mock()
    call.object_id = "fc-retry"
    call.cancel.side_effect = [ServiceError("retry"), None]
    call.get.side_effect = InputCancellation("cancelled")
    with patch("clipper.modal_execution.time.sleep") as sleep:
        _cancel_remote_call(call)
    assert call.cancel.call_count == 2
    sleep.assert_called_once_with(2.0)
    monkeypatch.setenv("CLIPPER_MODAL_CANCEL_CONFIRM_SECONDS", "nan")
    with pytest.raises(ValueError, match="finite and positive"):
        _cancel_confirmation_seconds()


def _valid_resume_registry(tmp_path: Path) -> tuple[Path, dict[str, object], list[VideoCandidate]]:
    brief_path = tmp_path / "brief.yaml"
    brief_path.write_text("campaign: reviewed\n", encoding="utf-8")
    digest = __import__("hashlib").sha256(brief_path.read_bytes()).hexdigest()
    record: dict[str, object] = {
        "schema_version": "clipper-resume-provenance-v1",
        "workflow_run_id": "123",
        "campaign_id": "campaign",
        "campaign_brief_sha256": digest,
        "artifact_run_path": "/run-123",
        "artifact_origin_workflow_run_id": "122",
        "artifact_origin_head_sha": "a" * 40,
        "cache_root": "/artifacts/_cache",
        "source_hashes": {"v1": "B" * 64},
        "target_video_id": "v1",
    }
    registry: dict[str, object] = {
        "schema_version": "clipper-resume-provenance-registry-v1",
        "records": {"123": record},
    }
    acceptance = tmp_path / "acceptance"
    acceptance.mkdir()
    (acceptance / "resume-provenance.json").write_text(json.dumps(registry), encoding="utf-8")
    candidates = [VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")]
    return brief_path, registry, candidates


def _write_resume_registry(tmp_path: Path, registry: dict[str, object]) -> None:
    (tmp_path / "acceptance" / "resume-provenance.json").write_text(
        json.dumps(registry), encoding="utf-8"
    )


def test_reviewed_resume_provenance_normalizes_source_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brief_path, _registry, candidates = _valid_resume_registry(tmp_path)
    monkeypatch.setattr("clipper.modal_execution._repo_root", lambda: tmp_path)
    result = _load_reviewed_resume_provenance(
        requested_run_id="123", brief_path=brief_path, campaign_id="campaign", candidates=candidates
    )
    assert result is not None
    assert result["source_hashes"] == {"v1": "b" * 64}


def test_reviewed_resume_provenance_rejects_missing_or_malformed_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brief_path = tmp_path / "brief.yaml"
    brief_path.write_text("campaign: reviewed\n", encoding="utf-8")
    candidates = [VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")]
    monkeypatch.setattr("clipper.modal_execution._repo_root", lambda: tmp_path)
    with pytest.raises(RuntimeError, match="valid reviewed provenance registry"):
        _load_reviewed_resume_provenance(
            requested_run_id="123",
            brief_path=brief_path,
            campaign_id="campaign",
            candidates=candidates,
        )
    acceptance = tmp_path / "acceptance"
    acceptance.mkdir()
    (acceptance / "resume-provenance.json").write_text("{bad-json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="valid reviewed provenance registry"):
        _load_reviewed_resume_provenance(
            requested_run_id="123",
            brief_path=brief_path,
            campaign_id="campaign",
            candidates=candidates,
        )


def test_reviewed_resume_provenance_rejects_identity_and_compatibility_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brief_path, base, candidates = _valid_resume_registry(tmp_path)
    monkeypatch.setattr("clipper.modal_execution._repo_root", lambda: tmp_path)
    cases = [
        (("schema_version",), "bad", "registry schema"),
        (("records",), [], "records must be an object"),
        (("records",), {}, "no reviewed compatible"),
        (("record", "schema_version"), "bad", "record schema"),
        (("record", "workflow_run_id"), "other", "does not match workflow run ID"),
        (("record", "campaign_id"), "other", "campaign does not match"),
        (("record", "campaign_brief_sha256"), "0" * 64, "brief digest"),
        (("record", "artifact_run_path"), "run-123", "artifact path"),
        (("record", "artifact_origin_workflow_run_id"), "", "origin workflow run ID"),
        (("record", "artifact_origin_head_sha"), "bad", "origin SHA"),
        (("record", "cache_root"), "/wrong", "cache root"),
        (("record", "source_hashes"), [], "source hashes must be an object"),
        (("record", "source_hashes"), {"other": "b" * 64}, "source identities"),
        (("record", "source_hashes"), {"v1": "bad"}, "invalid source hash"),
        (("record", "target_video_id"), "other", "target does not match"),
    ]
    for path, value, message in cases:
        registry = __import__("json").loads(__import__("json").dumps(base))
        if path[0] == "record":
            registry["records"]["123"][path[1]] = value
        else:
            registry[path[0]] = value
        _write_resume_registry(tmp_path, registry)
        with pytest.raises(RuntimeError, match=message):
            _load_reviewed_resume_provenance(
                requested_run_id="123",
                brief_path=brief_path,
                campaign_id="campaign",
                candidates=candidates,
            )


def test_cancellation_confirmation_unknown_error_is_not_terminal() -> None:
    assert _cancellation_confirmation_is_terminal(RuntimeError("unknown")) is False


def test_the_identity_record_must_be_complete_before_it_is_carried() -> None:
    """FP-07: a partial identity would compare equal to another partial one."""
    complete = {
        "app": "clipper-open-editor",
        "deployed_git_sha": "a" * 40,
        "deployment_run_id": "1234",
    }

    def function(app: str, name: str) -> Mock:
        assert name == "deployment_identity"
        handle = Mock()
        handle.remote.return_value = complete if app == "model-app" else dict(complete, app="p")
        return handle

    with patch("clipper.modal_execution._function", side_effect=function):
        identities = _authenticated_deployment_identities(
            model_app="model-app", pipeline_app="pipeline-app"
        )
    assert identities["model"] == complete
    assert identities["pipeline"]["app"] == "p"

    for field in ("app", "deployed_git_sha", "deployment_run_id"):
        partial = {k: v for k, v in complete.items() if k != field}

        def function_partial(app: str, name: str, partial=partial) -> Mock:
            handle = Mock()
            handle.remote.return_value = dict(partial)
            return handle

        with (
            patch("clipper.modal_execution._function", side_effect=function_partial),
            pytest.raises(RuntimeError, match=f"carries no {field}"),
        ):
            _authenticated_deployment_identities(model_app="model-app", pipeline_app="pipeline-app")


def test_polling_retries_are_charged_and_capped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP-42: the poll loop charges in-flight time and stops at a ceiling."""
    from clipper import modal_execution

    monkeypatch.setenv("CLIPPER_MODAL_SPY_MAX_POLL_SECONDS", "25")
    monkeypatch.setenv("CLIPPER_MODAL_SPY_POLL_SECONDS", "5")
    clock = {"now": 1000.0}

    def monotonic() -> float:
        clock["now"] += 10.0
        return clock["now"]

    call = Mock()
    call.get.side_effect = TimeoutError
    call.cancel = Mock()
    budget = _UsageLedger()

    with (
        patch.object(modal_execution.time, "monotonic", side_effect=monotonic),
        patch.object(
            modal_execution,
            "_spawn_recoverable_modal_call",
            return_value=(call, clock["now"], None),
        ),
        patch.object(modal_execution, "_cancel_remote_call") as cancel_remote,
        pytest.raises(modal_execution.ProductionCallNotTerminated, match="did not return"),
    ):
        modal_execution._invoke_remote_tracked(Mock(), {"execution_id": "e" * 32}, budget=budget)

    assert call.get.call_count >= 2
    # in-flight time is charged rather than being free
    assert budget.gpu_seconds > 0
    # the exact-call cancellation barrier still runs on the way out
    cancel_remote.assert_called_once()
    assert cancel_remote.call_args.args[0] is call
    assert callable(cancel_remote.call_args.kwargs["charge"])


def test_aggregate_usage_over_a_ceiling_fails_before_the_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FP-34: acquisition plus execution usage over one ceiling fails closed."""
    from clipper import modal_execution

    request = tmp_path / "production-run-request.json"
    request.write_text(
        json.dumps({"max_gpu_seconds": 100.0, "max_estimated_usd": 1.0}), encoding="utf-8"
    )
    budget = _UsageLedger()
    # each side is under its own ceiling, the aggregate is not
    budget.gpu_seconds = 80.0
    budget.estimated_usd = 0.6
    modal_execution._enforce_aggregate_ceilings(budget, request)
    budget.estimated_usd = 1.4
    with pytest.raises(RuntimeError, match="max_estimated_usd"):
        modal_execution._enforce_aggregate_ceilings(budget, request)


def test_absent_accounting_fails_closed(tmp_path: Path) -> None:
    from clipper import modal_execution

    with pytest.raises(RuntimeError, match="ceilings cannot be enforced"):
        modal_execution._enforce_aggregate_ceilings(_UsageLedger(), tmp_path / "absent.json")
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps({"max_gpu_seconds": 10.0}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="declares no max_estimated_usd"):
        modal_execution._enforce_aggregate_ceilings(_UsageLedger(), partial)


def test_a_ceiling_passed_mid_execution_stops_the_call_through_the_barrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP-42: crossing a ceiling during a call cancels it and confirms termination."""
    from clipper import modal_execution
    from clipper.budgets import Ceilings

    monkeypatch.setenv("CLIPPER_MODAL_SPY_POLL_SECONDS", "1")
    budget = _UsageLedger(Ceilings(max_gpu_seconds=1.0, max_estimated_usd=100.0))
    clock = {"now": 1000.0}

    def monotonic() -> float:
        clock["now"] += 5.0
        return clock["now"]

    call = Mock()
    call.get.side_effect = TimeoutError
    call.cancel = Mock()

    with (
        patch.object(modal_execution.time, "monotonic", side_effect=monotonic),
        patch.object(
            modal_execution,
            "_spawn_recoverable_modal_call",
            return_value=(call, clock["now"], None),
        ),
        patch.object(modal_execution, "_cancel_remote_call") as cancel_remote,
        pytest.raises(modal_execution.UsageCeilingExceeded, match="max_gpu_seconds"),
    ):
        modal_execution._invoke_remote_tracked(
            Mock(),
            {"execution_id": "e" * 32},
            budget=budget,
            gpu_count=1.0,
            estimated_usd_per_second=0.0,
        )

    # the refusal is not a clean stop: the exact-call cancellation barrier ran
    cancel_remote.assert_called_once()
    assert cancel_remote.call_args.args[0] is call
    assert callable(cancel_remote.call_args.kwargs["charge"])


def test_an_unconfirmed_cancel_after_a_ceiling_wins_over_the_ceiling_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP-33 and FP-42 together: unproven termination is reported as unproven."""
    from clipper import modal_execution
    from clipper.budgets import Ceilings

    monkeypatch.setenv("CLIPPER_MODAL_SPY_POLL_SECONDS", "1")
    budget = _UsageLedger(Ceilings(max_gpu_seconds=1.0, max_estimated_usd=100.0))
    clock = {"now": 1000.0}

    def monotonic() -> float:
        clock["now"] += 5.0
        return clock["now"]

    call = Mock()
    call.get.side_effect = TimeoutError

    with (
        patch.object(modal_execution.time, "monotonic", side_effect=monotonic),
        patch.object(
            modal_execution,
            "_spawn_recoverable_modal_call",
            return_value=(call, clock["now"], None),
        ),
        patch.object(
            modal_execution,
            "_cancel_remote_call",
            side_effect=modal_execution.ProductionCallNotTerminated("", ["cancel failed"]),
        ),
        pytest.raises(modal_execution.ProductionCallNotTerminated),
    ):
        modal_execution._invoke_remote_tracked(
            Mock(),
            {"execution_id": "e" * 32},
            budget=budget,
            gpu_count=1.0,
            estimated_usd_per_second=0.0,
        )


def test_the_aggregate_covers_both_dimensions_and_both_accounting_sources(
    tmp_path: Path,
) -> None:
    """FP-34: acquisition and execution land in one ledger, in both dimensions."""
    from clipper import modal_execution
    from clipper.budgets import Ceilings

    request = tmp_path / "production-run-request.json"
    request.write_text(
        json.dumps({"max_gpu_seconds": 10.0, "max_estimated_usd": 1.0}), encoding="utf-8"
    )
    budget = _UsageLedger(modal_execution._load_ceilings(request))
    # acquisition
    budget.charge(2.0, gpu_count=1.0, estimated_usd_per_second=0.1)
    # execution
    budget.charge(4.0, gpu_count=1.0, estimated_usd_per_second=0.1)
    totals = budget.to_dict()
    assert set(totals) == {"gpu_seconds", "estimated_usd"}
    assert totals["gpu_seconds"] == pytest.approx(6.0)
    assert totals["estimated_usd"] == pytest.approx(0.6)
    # both dimensions are checked, and the money ceiling binds on its own
    assert Ceilings(10.0, 1.0).exceeded_by(totals["gpu_seconds"], totals["estimated_usd"]) == ()
    # FP-42: the ledger refuses at the charge that crosses a ceiling, naming both
    # dimensions, rather than deferring the refusal to the next egress.
    with pytest.raises(modal_execution.UsageCeilingExceeded) as raised:
        budget.charge(5.0, gpu_count=1.0, estimated_usd_per_second=0.1)
    assert "max_gpu_seconds" in str(raised.value)
    assert "max_estimated_usd" in str(raised.value)
    assert "11.000" in str(raised.value)


def test_a_budget_refusal_is_not_retried_on_the_next_egress() -> None:
    """FP-34: an exhausted budget must not be spent again by the next variant."""
    from clipper import modal_execution
    from clipper.budgets import Ceilings

    budget = _UsageLedger(Ceilings(max_gpu_seconds=1.0, max_estimated_usd=1.0))
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    function = Mock()
    function.with_options.return_value = function
    attempts: list[dict[str, object]] = []

    with (
        patch.object(
            modal_execution,
            "_invoke_remote_tracked",
            side_effect=modal_execution.UsageCeilingExceeded("over the ceiling"),
        ) as invoke,
        pytest.raises(modal_execution.UsageCeilingExceeded),
    ):
        modal_execution._acquire_remote_source(
            function,
            candidate,
            expected_git_sha="a" * 40,
            budget=budget,
            attempt_evidence=attempts,
            execution_id="e" * 32,
        )

    # one attempt, not one per egress variant
    assert invoke.call_count == 1


def test_an_in_budget_answer_is_materialized(tmp_path: Path) -> None:
    """Positive control: the refusal test must not pass because nothing materializes.

    With a ledger inside the committed ceiling the same path must materialize the
    run and return its path. Without this, a completion function that never
    materialized anything would satisfy the refusal test for the wrong reason.
    """
    budget = modal_execution._UsageLedger()
    budget.gpu_seconds = 1.0
    budget.estimated_usd = 0.1
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps({"max_gpu_seconds": 10, "max_estimated_usd": 1}), encoding="utf-8"
    )
    response = {
        "execution_id": "e" * 32,
        "deployed_git_sha": "a" * 40,
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "run_path": "runs/one",
        "run_volume": "clipper-artifacts",
    }

    with patch.object(
        modal_execution, "_materialize_remote_run", return_value=tmp_path / "artifact"
    ) as materialize:
        result = modal_execution._complete_remote_run(
            response,
            execution_id="e" * 32,
            verified_git_sha="a" * 40,
            identity=AUTHENTICATED_IDENTITIES["pipeline"],
            budget=budget,
            ceilings_path=request,
            artifact_root=tmp_path,
        )

    assert result == tmp_path / "artifact"
    materialize.assert_called_once()
    assert materialize.call_args.kwargs["remote_run_path"] == "runs/one"


def test_the_runner_completes_the_run_through_the_proven_function() -> None:
    """The ordering guard: the runner must use the function the tests prove.

    The behavioural tests above drive _complete_remote_run directly. If the runner
    stopped calling it, or materialized on its own path, every one of them would
    still pass while the enforcement was gone.
    """
    source = Path("src/clipper/modal_execution.py").read_text(encoding="utf-8")
    runner = source[source.index("def run_modal_pipeline(") :]
    assert "_complete_remote_run(" in runner
    # and it materializes nothing on a path of its own
    assert "_materialize_remote_run(" not in runner
    assert runner.count("_materialize_remote_run(") == 0


def test_an_over_budget_answer_is_refused_before_the_run_is_materialized(
    tmp_path: Path,
) -> None:
    """FP-34: the aggregate is enforced before the verdict, proved behaviourally.

    The unit tests prove what the check computes. This drives the runner's own
    completion path with an answer valid in every other respect and a ledger over
    the committed ceiling, and asserts no artifact is produced and no verdict
    returned. A structural assertion would still pass if the check were made and
    its refusal swallowed; this one does not.
    """
    budget = modal_execution._UsageLedger()
    budget.gpu_seconds = 100.0
    budget.estimated_usd = 100.0
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps({"max_gpu_seconds": 10, "max_estimated_usd": 1}), encoding="utf-8"
    )
    response = {
        "execution_id": "e" * 32,
        "deployed_git_sha": "a" * 40,
        "deployment_identity": AUTHENTICATED_IDENTITIES["pipeline"],
        "run_path": "runs/one",
        "run_volume": "clipper-artifacts",
    }

    with patch.object(modal_execution, "_materialize_remote_run") as materialize:
        with pytest.raises(RuntimeError, match="aggregate usage exceeds"):
            modal_execution._complete_remote_run(
                response,
                execution_id="e" * 32,
                verified_git_sha="a" * 40,
                identity=AUTHENTICATED_IDENTITIES["pipeline"],
                budget=budget,
                ceilings_path=request,
                artifact_root=tmp_path,
            )
    materialize.assert_not_called()
