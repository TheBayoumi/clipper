from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from clipper.modal_execution import ProductionCallSubmissionFailed


@pytest.fixture(autouse=True)
def _deployment_identity_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FP-07: the watchdog carries the identities the deployment was verified as."""
    record = {
        "pipeline": {
            "app": "clipper-production-pipeline",
            "deployed_git_sha": "a" * 40,
            "deployment_run_id": "1234",
            "deployment_attempt": "1",
        },
        "model": {
            "app": "clipper-open-editor",
            "deployed_git_sha": "a" * 40,
            "deployment_run_id": "1234",
            "deployment_attempt": "1",
        },
    }
    path = tmp_path / "identities.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setenv("CLIPPER_DEPLOYMENT_IDENTITY_FILE", str(path))


def _module():
    scripts = str(Path("scripts").resolve())
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    path = Path("scripts/modal_hilp_watchdog.py")
    spec = importlib.util.spec_from_file_location("modal_hilp_watchdog", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load modal HILP watchdog")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def synthetic_recoverable_call(function, request, *, budget, **_kwargs):
        call = function._test_call
        return call, module.time.monotonic(), None

    module._spawn_recoverable_modal_call = synthetic_recoverable_call
    return module


def _environment(tmp_path: Path, monkeypatch) -> None:
    # FP-42: the watchdog enforces the committed request's ceilings, so the fixture
    # supplies one with room to run.
    request = tmp_path / "acceptance" / "production-run-request.json"
    request.parent.mkdir(parents=True, exist_ok=True)
    request.write_text(
        json.dumps({"max_gpu_seconds": 21600, "max_estimated_usd": 1000}) + "\n",
        encoding="utf-8",
    )
    evidence = tmp_path / "source-master.json"
    evidence.write_text(
        json.dumps(
            {
                "video_id": "video",
                "channel_id": "channel",
                "canonical_url": "https://www.youtube.com/watch?v=video",
                "quality_policy": "highest_available_no_transcode",
                "sha256": "s" * 64,
                "volume_path": "/inputs/source.mkv",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    brief = tmp_path / "brief.yaml"
    brief.write_text(
        "campaign_id: test\n"
        "title: Test\n"
        "objective: Test production target\n"
        "targets:\n"
        "  mode: explicit\n"
        "  videos:\n"
        "    - video_id: video\n"
        "      channel_id: channel\n"
        "      url: https://www.youtube.com/watch?v=video\n"
        "rights:\n"
        "  confirmed: true\n"
        "  authorized_channels: [channel]\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "open-evidence").mkdir(exist_ok=True)
    (tmp_path / "open-evidence" / "source-master.json").write_text(
        evidence.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.setenv("CLIPPER_TARGET_VIDEO_ID", "video")
    monkeypatch.setenv("CLIPPER_TARGET_CHANNEL_ID", "channel")
    monkeypatch.setenv("CLIPPER_TARGET_VIDEO_URL", "https://www.youtube.com/watch?v=video")
    monkeypatch.setenv("CLIPPER_CAMPAIGN_BRIEF", str(brief))
    monkeypatch.setenv("CLIPPER_FRESH_INFERENCE", "false")
    monkeypatch.setenv("CLIPPER_RESUME_FROM_RUN_ID", "prior-run")
    provenance = tmp_path / "resume-provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "schema_version": "clipper-resume-provenance-v1",
                "workflow_run_id": "prior-run",
                "artifact_run_path": "/prior-artifact",
                "source_hashes": {"video": "s" * 64},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CLIPPER_RESUME_PROVENANCE_PATH", str(provenance))
    monkeypatch.setenv("CLIPPER_ACCEPTANCE_SHA", "a" * 40)
    monkeypatch.setenv("CLIPPER_EXECUTION_MODE", "resume")
    monkeypatch.setenv("CLIPPER_MODAL_APP", "models")
    monkeypatch.setenv("CLIPPER_MODAL_PIPELINE_APP", "pipeline")
    monkeypatch.setenv("CLIPPER_MODAL_SPY_POLL_SECONDS", "0.001")
    monkeypatch.setenv("CLIPPER_MODAL_ROOT_CANCEL_CONFIRM_SECONDS", "0.01")


def test_scoped_brief_keeps_only_selected_authorized_target(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    brief_path = Path(str(module.os.environ["CLIPPER_CAMPAIGN_BRIEF"]))
    payload = yaml.safe_load(brief_path.read_text(encoding="utf-8"))
    payload["targets"]["videos"].append(
        {
            "video_id": "other",
            "channel_id": "channel",
            "url": "https://www.youtube.com/watch?v=other",
        }
    )
    brief_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    scoped = yaml.safe_load(module._scoped_brief_yaml())
    assert [item["video_id"] for item in scoped["targets"]["videos"]] == ["video"]
    assert scoped["rights"]["authorized_channels"] == ["channel"]


def _inventory_for(execution_id: str) -> dict[str, object]:
    """The sealed producer inventory the root result carries (FP-30)."""
    from clipper import producer_inventory

    producer_inventory.reset(execution_id)
    return producer_inventory.close_admission(execution_id)


class _Spy:
    instance = None

    def __init__(self, apps, output, **kwargs) -> None:
        self.apps = apps
        self.output = output
        self.abort_reason = None
        self.stopped = False
        self.root_function_call_id = kwargs.get("root_function_call_id")
        self.execution_id = kwargs.get("execution_id")
        _Spy.instance = self

    def run(self) -> int:
        while not self.stopped:
            time.sleep(0.001)
        return 0

    def attach_producer_inventory(self, payload: dict[str, object]) -> None:
        self.producer_inventory = payload

    def request_stop(self, *_args) -> None:
        self.stopped = True

    def wait_for_producer_barrier(self, **_kwargs) -> bool:
        return self.abort_reason is None

    def summary(self) -> dict[str, object]:
        return {
            "status": "ABORT" if self.abort_reason else "PASS",
            "abort_reason": self.abort_reason,
            "events_seen": 1,
            "event_counts": {"production_cycle_terminal": 1},
            "terminal_seen": True,
            "terminal_event": {
                "status": "PASS",
                "execution_id": self.execution_id,
                "pipeline_status": "SUCCESS",
                "review_status": "NOT_RENDERED",
            },
            "active_editorial_calls": [],
        }


class InputCancellation(RuntimeError):
    pass


class ServiceError(RuntimeError):
    pass


class _Call:
    object_id = "fc-test"

    def __init__(self, result: dict[str, object], *, abort_spy: bool = False) -> None:
        self.result = result
        self.abort_spy = abort_spy
        self.cancel_args: list[bool] = []
        self.cancel_requested = False
        self.polls = 0

    def hydrate(self) -> None:
        return None

    def get(self, *, timeout: float):
        assert timeout > 0
        self.polls += 1
        if self.cancel_requested:
            raise InputCancellation("synthetic terminal cancellation")
        if self.abort_spy and _Spy.instance is not None:
            _Spy.instance.abort_reason = "synthetic bad telemetry"
            raise TimeoutError
        return self.result

    def cancel(self, *, terminate_containers: bool) -> None:
        self.cancel_args.append(terminate_containers)
        self.cancel_requested = True


def _modal(call: _Call):
    class _Function:
        @staticmethod
        def from_name(app: str, function: str):
            assert app == "pipeline"
            assert function in {"run_full_cycle", "acquire_source"}
            return SimpleNamespace(_test_call=call)

    # The real SDK exposes its exception types on modal.exception; the watchdog
    # accepts a terminal confirmation only from those, so the fake needs them.
    exception_namespace = SimpleNamespace(
        InputCancellation=InputCancellation,
        ExecutionError=type("ExecutionError", (RuntimeError,), {}),
        FunctionTimeoutError=type("FunctionTimeoutError", (RuntimeError,), {}),
        Error=type("Error", (Exception,), {}),
    )
    return SimpleNamespace(Function=_Function, exception=exception_namespace)


def test_source_payload_persists_failed_attempt_and_budget_evidence(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    (tmp_path / "open-evidence" / "source-master.json").unlink()

    class _Function:
        @staticmethod
        def from_name(app: str, function: str):
            assert app == "pipeline"
            assert function == "acquire_source"
            return object()

    def fail_acquisition(
        _function,
        _candidate,
        *,
        budget,
        attempt_evidence,
        **_kwargs,
    ):
        attempt_evidence.append(
            {
                "egress": "cloud:gcp",
                "status": "FAIL",
                "phase": "invoke",
                "error_type": "RuntimeError",
            }
        )
        budget.charge(2.0, gpu_count=0.0, estimated_usd_per_second=0.01)
        raise RuntimeError("synthetic acquisition failure")

    monkeypatch.setattr(module, "_acquire_remote_source", fail_acquisition)
    budget = module._UsageLedger()

    with pytest.raises(RuntimeError, match="synthetic acquisition failure"):
        module._source_payload(
            SimpleNamespace(Function=_Function),
            budget,
            execution_id="e" * 32,
        )

    attempts = json.loads(
        (tmp_path / "open-evidence" / "source-egress-attempts.json").read_text(encoding="utf-8")
    )
    budget_evidence = json.loads(
        (tmp_path / "open-evidence" / "source-budget.json").read_text(encoding="utf-8")
    )
    assert attempts["reused_evidence"] is False
    assert attempts["attempts"][0]["status"] == "FAIL"
    assert budget_evidence["estimated_usd"] == pytest.approx(0.02)


def test_watchdog_resume_provenance_must_match_source_hash(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    provenance_path = Path(os.environ["CLIPPER_RESUME_PROVENANCE_PATH"])
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["source_hashes"]["video"] = "x" * 64
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")

    source_payload = {
        "video_id": "video",
        "evidence": {"sha256": "s" * 64},
    }
    with pytest.raises(RuntimeError, match="source hash"):
        module._validated_resume_provenance(source_payload)


def test_watchdog_marks_pre_root_failure_as_abort(tmp_path: Path, monkeypatch) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(
        module,
        "_source_payload",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("synthetic pre-root failure")),
    )
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace())

    with pytest.raises(RuntimeError, match="synthetic pre-root failure"):
        module.run(render=False)

    summary = json.loads(
        (tmp_path / "open-evidence" / "modal-spy-summary.json").read_text(encoding="utf-8")
    )
    assert summary["status"] == "ABORT"
    assert "synthetic pre-root failure" in summary["abort_reason"]
    assert summary["function_call_id"] == ""


def test_watchdog_reconciles_root_submission_with_lost_ack(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))
    call = _Call({})

    def lost_ack(function, request, *, budget, **_kwargs):
        assert function._test_call is call
        assert request["resume_from_run_id"] == "prior-run"
        return (
            call,
            module.time.monotonic(),
            ProductionCallSubmissionFailed(
                "fc-test",
                "ServiceError",
                "root input acknowledgement lost",
            ),
        )

    monkeypatch.setattr(module, "_spawn_recoverable_modal_call", lost_ack)
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    with pytest.raises(ProductionCallSubmissionFailed, match="fc-test"):
        module.run(render=False)

    assert call.cancel_args == [False]
    summary = json.loads(
        (tmp_path / "open-evidence" / "modal-spy-summary.json").read_text(encoding="utf-8")
    )
    assert summary["status"] == "ABORT"
    assert summary["function_call_id"] == "fc-test"
    assert summary["call_cancelled"] is True
    assert summary["root_call_terminal_confirmed"] is True


def test_watchdog_returns_successful_editorial_only_result(tmp_path: Path, monkeypatch) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))

    call = _Call(
        {
            "status": "PASS",
            "execution_mode": "resume",
            "execution_id": "e" * 32,
            "deployed_git_sha": "a" * 40,
            "pipeline_status": "SUCCESS",
            "review_status": "NOT_RENDERED",
            "run_volume": "volume",
            "run_path": "/run",
            "producer_inventory": _inventory_for("e" * 32),
        }
    )
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    result = module.run(render=False)
    assert result["status"] == "PASS"
    metadata = json.loads(
        (tmp_path / "open-evidence" / "modal-function-call.json").read_text(encoding="utf-8")
    )
    assert metadata["function_call_id"] == "fc-test"
    assert metadata["resume_from_run_id"] == "prior-run"
    assert metadata["fresh_inference"] is False
    assert metadata["render"] is False
    assert metadata["editorial_acceptance_probe"] is True
    assert call.cancel_args == []


def test_watchdog_rejects_terminal_evidence_drift(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)

    class DriftSpy(_Spy):
        def summary(self) -> dict[str, object]:
            value = super().summary()
            terminal = dict(value["terminal_event"])
            terminal["execution_id"] = "wrong-execution"
            value["terminal_event"] = terminal
            return value

    monkeypatch.setattr(module, "ModalExecutionSpy", DriftSpy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))
    call = _Call(
        {
            "status": "PASS",
            "execution_mode": "resume",
            "execution_id": "e" * 32,
            "deployed_git_sha": "a" * 40,
            "pipeline_status": "SUCCESS",
            "review_status": "NOT_RENDERED",
            "run_volume": "volume",
            "run_path": "/run",
            "producer_inventory": _inventory_for("e" * 32),
        }
    )
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    with pytest.raises(RuntimeError, match="terminal evidence does not match"):
        module.run(render=False)

    summary = json.loads(
        (tmp_path / "open-evidence" / "modal-spy-summary.json").read_text(encoding="utf-8")
    )
    assert summary["status"] == "ABORT"
    assert "field=execution_id" in summary["abort_reason"]


def test_watchdog_cancels_exact_call_without_terminating_containers_on_spy_abort(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))

    call = _Call({}, abort_spy=True)
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    try:
        module.run(render=False)
    except RuntimeError as exc:
        assert "Modal spy aborted production early" in str(exc)
    else:
        raise AssertionError("watchdog should abort")

    assert call.cancel_args == [False]
    summary = json.loads(
        (tmp_path / "open-evidence" / "modal-spy-summary.json").read_text(encoding="utf-8")
    )
    assert summary["call_cancelled"] is True
    assert summary["root_call_terminal_confirmed"] is True
    assert summary["root_call_cancellation_failure"] is None
    assert summary["function_call_id"] == "fc-test"


def test_watchdog_escalates_unconfirmed_root_cancellation_to_exact_hard_stop(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))
    clock = {"now": 0.1}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])

    class NonTerminalCall(_Call):
        def __init__(self) -> None:
            super().__init__({})
            self.hard_terminated = False

        def cancel(self, *, terminate_containers: bool) -> None:
            self.cancel_args.append(terminate_containers)
            self.cancel_requested = True
            if terminate_containers:
                self.hard_terminated = True

        def get(self, *, timeout: float):
            assert timeout > 0
            self.polls += 1
            if self.hard_terminated:
                clock["now"] = 2.6
                raise InputCancellation("hard cancellation reached terminal state")
            if self.cancel_requested:
                clock["now"] = 2.1
                raise TimeoutError("root producer still active")
            clock["now"] = 1.1
            if _Spy.instance is not None:
                _Spy.instance.abort_reason = "synthetic bad telemetry"
            raise TimeoutError

    call = NonTerminalCall()
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    with pytest.raises(RuntimeError, match="Modal spy aborted production early"):
        module.run(render=False)

    assert call.cancel_args == [False, True]
    summary = json.loads(
        (tmp_path / "open-evidence" / "modal-spy-summary.json").read_text(encoding="utf-8")
    )
    assert summary["status"] == "ABORT"
    assert summary["call_cancelled"] is True
    assert summary["root_call_terminal_confirmed"] is True
    assert summary["root_call_hard_termination_succeeded"] is True
    assert summary["root_call_stopped"] is True
    assert summary["root_call_cancellation_failure"] is None
    # FP-42: the poll interval that timed out is charged too, not only the call's
    # completion, so the ledger covers the whole time the call was active.
    assert summary["budget"]["gpu_seconds"] >= 5.0


def test_watchdog_uses_hard_cancel_ack_when_terminal_confirmation_transport_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))

    class TransportFailureCall(_Call):
        def get(self, *, timeout: float):
            assert timeout > 0
            self.polls += 1
            if self.cancel_requested:
                raise ServiceError("control plane unavailable")
            if _Spy.instance is not None:
                _Spy.instance.abort_reason = "synthetic bad telemetry"
            raise TimeoutError

    call = TransportFailureCall({})
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    with pytest.raises(RuntimeError, match="Modal spy aborted production early"):
        module.run(render=False)

    assert call.cancel_args == [False, True]
    summary = json.loads(
        (tmp_path / "open-evidence" / "modal-spy-summary.json").read_text(encoding="utf-8")
    )
    assert summary["call_cancelled"] is True
    assert summary["root_call_terminal_confirmed"] is False
    assert summary["root_call_hard_termination_succeeded"] is True
    assert summary["root_call_stopped"] is True
    assert summary["root_call_cancellation_failure"] is None


def test_watchdog_poll_timeout_is_the_configured_cadence(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))
    monkeypatch.setenv("CLIPPER_MODAL_SPY_POLL_SECONDS", "5")
    clock = {"now": 0.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])

    class AccountingPollCall(_Call):
        def __init__(self) -> None:
            super().__init__({})
            self.timeouts: list[float] = []

        def get(self, *, timeout: float):
            self.timeouts.append(timeout)
            if len(self.timeouts) == 1:
                clock["now"] = 3.0
                raise TimeoutError
            return {
                "status": "PASS",
                "execution_mode": "resume",
                "execution_id": "e" * 32,
                "deployed_git_sha": "a" * 40,
                "pipeline_status": "SUCCESS",
                "review_status": "NOT_RENDERED",
                "run_volume": "volume",
                "run_path": "/run",
                "producer_inventory": _inventory_for("e" * 32),
            }

    call = AccountingPollCall()
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    result = module.run(render=False)

    assert result["status"] == "PASS"
    assert call.timeouts == [pytest.approx(5.0), pytest.approx(5.0)]
    assert call.cancel_args == []
    summary = json.loads(
        (tmp_path / "open-evidence" / "modal-spy-summary.json").read_text(encoding="utf-8")
    )
    assert summary["budget"]["gpu_seconds"] == pytest.approx(6.0)


def test_watchdog_retries_exact_call_cancellation_before_marking_cancelled(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))

    class RetryCancelCall(_Call):
        def __init__(self) -> None:
            super().__init__({}, abort_spy=True)
            self.cancel_attempts = 0

        def cancel(self, *, terminate_containers: bool) -> None:
            assert terminate_containers is False
            self.cancel_attempts += 1
            if self.cancel_attempts == 1:
                raise RuntimeError("transient cancel failure")
            self.cancel_args.append(terminate_containers)
            self.cancel_requested = True

    call = RetryCancelCall()
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    with pytest.raises(RuntimeError, match="Modal spy aborted production early"):
        module.run(render=False)

    assert call.cancel_attempts == 2
    assert call.cancel_args == [False]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CLIPPER_MODAL_SPY_POLL_SECONDS", "nan"),
        ("CLIPPER_MODAL_SPY_POLL_SECONDS", "inf"),
        ("CLIPPER_MODAL_SPY_POLL_SECONDS", "-inf"),
        ("CLIPPER_MODAL_SPY_POLL_SECONDS", "0"),
        ("CLIPPER_MODAL_SPY_POLL_SECONDS", "-1"),
        ("CLIPPER_MODAL_SPY_POLL_SECONDS", "not-a-number"),
        ("CLIPPER_MODAL_SPY_BARRIER_TIMEOUT_SECONDS", "nan"),
        ("CLIPPER_MODAL_SPY_BARRIER_TIMEOUT_SECONDS", "inf"),
        ("CLIPPER_MODAL_SPY_BARRIER_TIMEOUT_SECONDS", "-inf"),
        ("CLIPPER_MODAL_SPY_BARRIER_TIMEOUT_SECONDS", "0"),
        ("CLIPPER_MODAL_SPY_BARRIER_TIMEOUT_SECONDS", "-1"),
        ("CLIPPER_MODAL_SPY_BARRIER_TIMEOUT_SECONDS", "not-a-number"),
        ("CLIPPER_MODAL_ROOT_CANCEL_CONFIRM_SECONDS", "nan"),
        ("CLIPPER_MODAL_ROOT_CANCEL_CONFIRM_SECONDS", "inf"),
        ("CLIPPER_MODAL_ROOT_CANCEL_CONFIRM_SECONDS", "-inf"),
        ("CLIPPER_MODAL_ROOT_CANCEL_CONFIRM_SECONDS", "0"),
        ("CLIPPER_MODAL_ROOT_CANCEL_CONFIRM_SECONDS", "-1"),
        ("CLIPPER_MODAL_ROOT_CANCEL_CONFIRM_SECONDS", "not-a-number"),
    ],
)
def test_watchdog_rejects_invalid_timing_before_spawning(
    tmp_path: Path,
    monkeypatch,
    name: str,
    value: str,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setenv(name, value)

    class _ForbiddenFunction:
        @staticmethod
        def from_name(*_args, **_kwargs):
            raise AssertionError("Modal function lookup must not occur before timing validation")

    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(Function=_ForbiddenFunction))

    with pytest.raises(ValueError, match="finite and positive"):
        module.run(render=False)


def test_watchdog_cancels_spawned_call_if_hydration_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))

    class HydrationFailureCall(_Call):
        def hydrate(self) -> None:
            raise RuntimeError("synthetic hydration failure")

    call = HydrationFailureCall({})
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    with pytest.raises(RuntimeError, match="synthetic hydration failure"):
        module.run(render=False)

    assert call.cancel_args == [False]


def test_watchdog_cancels_exact_call_if_spy_thread_dies(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))

    class DeadSpy(_Spy):
        def run(self) -> int:
            raise RuntimeError("synthetic spy thread crash")

    class PollingCall(_Call):
        def get(self, *, timeout: float):
            assert timeout > 0
            if self.cancel_requested:
                raise InputCancellation("cancelled")
            time.sleep(0.01)
            raise TimeoutError

    call = PollingCall({})
    monkeypatch.setattr(module, "ModalExecutionSpy", DeadSpy)
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    with pytest.raises(RuntimeError, match="spy thread exited unexpectedly"):
        module.run(render=False)

    assert call.cancel_args == [False]


def test_a_local_exception_does_not_confirm_termination(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """FP-33: an unexpected local exception proves nothing about the remote call."""
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))

    call = _Call({}, abort_spy=True)
    # the poll aborts the spy, and the confirmation then raises a local AttributeError
    polls = {"count": 0}

    def get(*, timeout: float):
        polls["count"] += 1
        if polls["count"] == 1:
            _Spy.instance.abort_reason = "synthetic bad telemetry"
            raise TimeoutError
        raise AttributeError("local bug")

    call.get = get
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    with pytest.raises(RuntimeError):
        module.run(render=False)

    # an unconfirmed stop escalates to a hard cancel instead of being reported clean
    assert call.cancel_args == [False, True]
    summary = json.loads(
        (tmp_path / "open-evidence" / "modal-spy-summary.json").read_text(encoding="utf-8")
    )
    assert summary["root_call_terminal_confirmed"] is False


def test_the_polling_loop_charges_and_stops_at_a_ceiling(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """FP-42: the watchdog's own loop charges each interval and refuses at a ceiling."""
    module = _module()
    _environment(tmp_path, monkeypatch)
    # a ceiling that one poll interval crosses
    request = tmp_path / "acceptance" / "production-run-request.json"
    request.write_text(
        json.dumps({"max_gpu_seconds": 0.5, "max_estimated_usd": 1000}) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))

    call = _Call({})
    call.get = lambda *, timeout: (_ for _ in ()).throw(TimeoutError)
    monkeypatch.setitem(sys.modules, "modal", _modal(call))

    with pytest.raises(module.UsageCeilingExceeded):
        module.run(render=False)

    # the refusal went through the cancellation barrier, not a clean stop
    assert call.cancel_args, "the call was not cancelled"


class _DegradedSpy(_Spy):
    """A spy whose evidence never reached the pull request."""

    def summary(self) -> dict[str, object]:
        summary = super().summary()
        summary["degraded"] = True
        summary["publication_errors"] = [
            {
                "operation": "update",
                "error_type": "RuntimeError",
                "message": "502 from api.github.com",
            }
        ]
        return summary


def test_watchdog_surfaces_a_degraded_publication(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """FP-27: the watchdog is the consumer that reports the degradation."""
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _DegradedSpy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))

    passing = {
        "status": "PASS",
        "execution_mode": "resume",
        "execution_id": "e" * 32,
        "deployed_git_sha": "a" * 40,
        "pipeline_status": "SUCCESS",
        "review_status": "NOT_RENDERED",
        "run_volume": "volume",
        "run_path": "/run",
        "producer_inventory": _inventory_for("e" * 32),
    }

    class PassingCall(_Call):
        def get(self, *, timeout: float):
            return passing

    monkeypatch.setitem(sys.modules, "modal", _modal(PassingCall(passing)))

    result = module.run(render=False)

    assert result["status"] == "DEGRADED"
    assert result["degraded"] is True
    summary = json.loads(
        (tmp_path / "open-evidence" / "modal-spy-summary.json").read_text(encoding="utf-8")
    )
    assert summary["status"] == "DEGRADED"
    assert summary["publication_errors"][0]["error_type"] == "RuntimeError"


def test_the_watchdog_hands_the_sealed_inventory_to_the_spy(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """FP-30: closure evidence reaches the barrier, it does not stop at the watchdog."""
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))
    passing = {
        "status": "PASS",
        "execution_mode": "resume",
        "execution_id": "e" * 32,
        "deployed_git_sha": "a" * 40,
        "pipeline_status": "SUCCESS",
        "review_status": "NOT_RENDERED",
        "run_volume": "volume",
        "run_path": "/run",
        "producer_inventory": _inventory_for("e" * 32),
    }

    class PassingCall(_Call):
        def get(self, *, timeout: float):
            return passing

    monkeypatch.setitem(sys.modules, "modal", _modal(PassingCall(passing)))

    module.run(render=False)

    attached = getattr(_Spy.instance, "producer_inventory", None)
    assert isinstance(attached, dict)
    assert attached["execution_id"] == "e" * 32
    assert attached["closed"] is True


def test_the_watchdog_refuses_a_result_without_producer_inventory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Absent closure evidence is refused, not read as an empty producer set."""
    module = _module()
    _environment(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "ModalExecutionSpy", _Spy)
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="e" * 32))
    without = {
        "status": "PASS",
        "execution_mode": "resume",
        "execution_id": "e" * 32,
        "deployed_git_sha": "a" * 40,
        "pipeline_status": "SUCCESS",
        "review_status": "NOT_RENDERED",
        "run_volume": "volume",
        "run_path": "/run",
    }

    class MissingCall(_Call):
        def get(self, *, timeout: float):
            return without

    monkeypatch.setitem(sys.modules, "modal", _modal(MissingCall(without)))

    with pytest.raises(RuntimeError, match="producer inventory evidence is not usable"):
        module.run(render=False)


def test_poll_allowance_shrinks_with_each_committed_ceiling():
    from clipper.budgets import Ceilings

    module = _module()
    ledger = module._UsageLedger(Ceilings(max_gpu_seconds=10, max_estimated_usd=1))
    assert module.enforce_budget(ledger, 10) == 5
    ledger.charge(3, gpu_count=2, estimated_usd_per_second=0)
    assert module.enforce_budget(ledger, 10) == 2
    assert module.enforce_budget(ledger, 1) == 1
    ledger.charge(1, gpu_count=0, estimated_usd_per_second=1 - 0.000222)
    assert module.enforce_budget(ledger, 10) == pytest.approx(0.5)
    for remaining in (0, -1, float("nan")):
        with pytest.raises(module.UsageCeilingExceeded):
            module.enforce_budget(ledger, remaining)
