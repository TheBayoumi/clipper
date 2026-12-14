from __future__ import annotations

import importlib.util
import threading
import time
from pathlib import Path

import pytest


def _module():
    path = Path("scripts/modal_execution_spy.py")
    spec = importlib.util.spec_from_file_location("modal_execution_spy", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load modal execution spy")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sealed_inventory(execution_id: str, *invocations: str) -> dict:
    """A sealed producer inventory, the closure evidence the barrier reconciles."""
    from clipper import producer_inventory

    producer_inventory.reset(execution_id)
    for invocation in invocations:
        producer_inventory.register(execution_id, invocation, "source_policy_visual_scout")
    return producer_inventory.close_admission(execution_id)


def test_spy_parses_prefixed_modal_structured_events(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor",),
        tmp_path / "spy.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    payload = spy._parse_json(
        "2026-08-28T02:21:28Z fc-123 ta-456 "
        '{"event":"editorial_request_plan","task":"source_hazards:x","input_tokens":100}'
    )
    assert payload == {
        "event": "editorial_request_plan",
        "task": "source_hazards:x",
        "input_tokens": 100,
    }


def test_spy_summary_surfaces_projection_repartition_and_oom(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "spy.ndjson",
    )
    spy.events_seen = 3
    spy.event_counts = {
        "editorial_evidence_projection": 1,
        "editorial_repartition": 1,
        "editorial_oom": 1,
    }
    spy.latest = {
        "editorial_evidence_projection": {
            "stage": "source_hazards:x",
            "raw_event_count": 400,
            "projected_event_count": 20,
            "raw_serialized_bytes": 400_000,
            "projected_serialized_bytes": 20_000,
        },
        "editorial_repartition": {
            "stage": "source_hazards:x",
            "reason": "context_exhausted",
            "observed_input_tokens": 4_000_000,
            "target_input_tokens": 250_000,
            "partition_count": 16,
        },
        "editorial_oom": {
            "task": "source_hazards:y",
            "cache_implementation": "dynamic",
            "input_tokens": 150_000,
        },
    }
    body = spy._comment_body()
    assert module.MARKER in body
    assert "Evidence projection" in body
    assert "Token-aware repartition" in body
    assert "Last OOM" in body
    assert "400000" in body
    assert "20000" in body


def test_spy_tracks_only_known_structured_fields(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",), tmp_path / "spy.ndjson", execution_id="exec-123", root_function_call_id="fc-ROOT"
    )
    compact = spy._compact_event(
        {
            "event": "editorial_repartition",
            "stage": "source_hazards:x",
            "observed_input_tokens": 1000,
            "target_input_tokens": 500,
            "partition_count": 2,
            "secret_payload": "must-not-be-exposed",
        }
    )
    assert compact["event"] == "editorial_repartition"
    assert "secret_payload" not in compact


def test_spy_treats_capacity_rejection_as_recoverable(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",), tmp_path / "spy.ndjson", execution_id="exec-123", root_function_call_id="fc-ROOT"
    )
    spy._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"application_result","application_status":"CAPACITY_REJECTED",'
        '"recovery_action":"REPARTITION"}',
    )
    assert spy.abort_reason is None


def test_spy_aborts_nonrecoverable_application_failure(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",), tmp_path / "spy.ndjson", execution_id="exec-123", root_function_call_id="fc-ROOT"
    )
    spy._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"application_result","application_status":"FAILED","error_type":"ValueError"}',
    )
    assert spy.abort_reason is not None
    assert "non-recoverable" in spy.abort_reason


def test_spy_aborts_underpartitioned_measured_request(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",), tmp_path / "spy.ndjson", execution_id="exec-123", root_function_call_id="fc-ROOT"
    )
    spy._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_repartition","observed_input_tokens":1000000,'
        '"target_input_tokens":250000,"partition_count":2,'
        '"ranges":[[0,50],[50,100]]}',
    )
    assert spy.abort_reason is not None
    assert "under-partitioned" in spy.abort_reason


def test_spy_accepts_valid_multiway_repartition(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",), tmp_path / "spy.ndjson", execution_id="exec-123", root_function_call_id="fc-ROOT"
    )
    spy._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_repartition","observed_input_tokens":1000000,'
        '"target_input_tokens":250000,"partition_count":4,'
        '"ranges":[[0,25],[25,50],[50,75],[75,100]]}',
    )
    assert spy.abort_reason is None


def test_spy_aborts_projection_expansion_and_nonshrinking_context(tmp_path: Path) -> None:
    module = _module()
    projection = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "projection.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    projection._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_evidence_projection","raw_event_count":10,'
        '"projected_event_count":11,"raw_serialized_bytes":100,'
        '"projected_serialized_bytes":101}',
    )
    assert projection.abort_reason is not None

    context = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "context.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    context._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_context_repartition","previous_range":[0,100],"next_range":[0,100]}',
    )
    assert context.abort_reason is not None


def test_spy_aborts_repeated_identical_request_plan_without_progress(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "repeat.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    plan = (
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_request_plan","task":"source_hazards:w0-w9",'
        '"input_tokens":1000,"context_limit_tokens":2000,'
        '"available_output_tokens":1000,"generation_budget_tokens":100,'
        '"serialized_request_bytes":5000}'
    )
    spy._record("app", "fc-ROOT " + plan)
    assert spy.abort_reason is None
    spy._record("app", "fc-ROOT " + plan)
    assert spy.abort_reason is not None
    assert "without forward progress" in spy.abort_reason


def test_spy_allows_same_plan_after_producer_terminal_progress(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "progress.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    plan = (
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_request_plan","task":"semantic_cores:w0-w9",'
        '"input_tokens":1000,"context_limit_tokens":2000,'
        '"available_output_tokens":1000,"generation_budget_tokens":100,'
        '"serialized_request_bytes":5000}'
    )
    spy._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_start","invocation_id":"inv-1",'
        '"task":"semantic_cores:w0-w9"}',
    )
    spy._record("app", "fc-ROOT " + plan)
    spy._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_terminal","invocation_id":"inv-1",'
        '"task":"semantic_cores:w0-w9","status":"COMPLETE"}',
    )
    spy._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_start","invocation_id":"inv-2",'
        '"task":"semantic_cores:w0-w9"}',
    )
    spy._record("app", "fc-ROOT " + plan)
    assert spy.abort_reason is None


def test_spy_aborts_invalid_generation_plan(tmp_path: Path) -> None:
    module = _module()
    context = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "context-plan.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    context._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_request_plan","task":"x","input_tokens":100,'
        '"context_limit_tokens":100,"available_output_tokens":1,'
        '"generation_budget_tokens":1,"serialized_request_bytes":100}',
    )
    assert context.abort_reason is not None

    output = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "output-plan.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    output._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_request_plan","task":"x","input_tokens":50,'
        '"context_limit_tokens":100,"available_output_tokens":20,'
        '"generation_budget_tokens":21,"serialized_request_bytes":100}',
    )
    assert output.abort_reason is not None


def test_spy_log_follow_uses_live_stream_without_historical_range(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",), tmp_path / "spy.ndjson", execution_id="exec-123", root_function_call_id="fc-ROOT"
    )

    class _Process:
        stdout = iter(())
        returncode = 0

        def wait(self) -> int:
            return 0

        def poll(self) -> int:
            return 0

        def terminate(self) -> None:
            raise AssertionError("completed process should not be terminated")

    observed: list[list[str]] = []

    def popen(command, **_kwargs):
        observed.append(command)
        return _Process()

    monkeypatch.setattr(module.subprocess, "Popen", popen)
    spy.request_stop()
    spy._follow("app")
    assert observed
    command = observed[0]
    assert "--follow" in command
    assert "--since" not in command
    assert "--until" not in command
    assert "--show-function-call-id" in command


def test_spy_aborts_if_active_log_follower_reaches_clean_eof(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "spy-eof.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )

    class _Process:
        stdout = iter(())
        returncode = 0

        def wait(self) -> int:
            return 0

        def poll(self) -> int:
            return 0

        def terminate(self) -> None:
            raise AssertionError("completed process should not be terminated")

    monkeypatch.setattr(module.subprocess, "Popen", lambda *_args, **_kwargs: _Process())

    spy._follow("app")

    assert spy.abort_reason is not None
    assert "exited before explicit stop" in spy.abort_reason
    assert "returncode=0" in spy.abort_reason
    assert spy.stop.is_set()


def test_spy_accepts_measured_capacity_probe(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "probe.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_capacity_probe","status":"CAPACITY_REJECTED",'
        '"task":"source_hazards:acceptance_probe:video","input_tokens":4239373,'
        '"context_limit_tokens":262144,"serialized_request_bytes":10000000}',
    )
    assert spy.abort_reason is None
    assert spy.event_counts["editorial_capacity_probe"] == 1


def test_spy_rejects_capacity_probe_without_measured_context(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "bad-probe.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_capacity_probe","status":"CAPACITY_REJECTED","input_tokens":4239373}',
    )
    assert spy.abort_reason is not None
    assert "omitted measured token/context" in spy.abort_reason


def test_spy_scopes_pipeline_and_model_events_to_one_execution(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "scoped.ndjson",
        root_function_call_id="fc-ABC123",
        execution_id="exec-123",
    )

    spy._record(
        "clipper-production-pipeline",
        "2026-08-28T12:00:00Z fc-OTHER "
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_evidence_projection","raw_event_count":10,'
        '"projected_event_count":1,"raw_serialized_bytes":100,'
        '"projected_serialized_bytes":10}',
    )
    spy._record(
        "clipper-production-pipeline",
        "2026-08-28T12:00:01Z fc-ABC123 "
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_evidence_projection","raw_event_count":10,'
        '"projected_event_count":1,"raw_serialized_bytes":100,'
        '"projected_serialized_bytes":10}',
    )
    spy._record(
        "clipper-open-editor",
        "2026-08-28T12:00:02Z fc-CHILD1 "
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_generation_complete","execution_id":"other",'
        '"task":"source_hazards:x","duration_seconds":1}',
    )
    spy._record(
        "clipper-open-editor",
        "2026-08-28T12:00:03Z fc-CHILD2 "
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_generation_complete","execution_id":"exec-123",'
        '"task":"source_hazards:x","duration_seconds":1}',
    )

    assert spy.event_counts == {
        "editorial_evidence_projection": 1,
        "editorial_generation_complete": 1,
    }


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_spy_rejects_non_finite_generation_stall_timeout(
    tmp_path: Path,
    monkeypatch,
    value: str,
) -> None:
    module = _module()
    monkeypatch.setenv("CLIPPER_MODAL_GENERATION_STALL_SECONDS", value)
    with pytest.raises(ValueError, match="finite and positive"):
        module.ModalExecutionSpy(
            ("app",),
            tmp_path / "bad-stall.ndjson",
            execution_id="exec-123",
            root_function_call_id="fc-ROOT",
        )


def test_spy_aborts_editorial_remote_call_that_exceeds_progress_deadline(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "stall.ndjson",
        generation_stall_seconds=10,
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    clock = {"now": 100.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_start","execution_id":"exec-123",'
        '"invocation_id":"inv-1","task":"source_hazards:x"}',
    )
    assert spy.abort_reason is None
    clock["now"] = 111.0
    spy._check_stalled_editorial_calls()
    assert spy.abort_reason is not None
    assert "no terminal progress" in spy.abort_reason
    assert spy.abort_event["invocation_id"] == "inv-1"


def test_spy_aborts_explicit_editorial_execution_timeout(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "timeout.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy._record(
        "app",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_execution_timeout","task":"source_hazards:x",'
        '"timeout_seconds":900,"recovery_action":"REPARTITION"}',
    )
    assert spy.abort_reason is not None
    assert "runtime timeout" in spy.abort_reason


def test_spy_requires_closed_pipeline_editorial_calls_before_terminal_barrier(
    tmp_path: Path,
) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "terminal.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy.attach_producer_inventory(_sealed_inventory("exec-123"))

    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_start","execution_id":"exec-123",'
        '"invocation_id":"inv-1","task":"source_hazards:x"}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_terminal","execution_id":"exec-123",'
        '"invocation_id":"inv-1","task":"source_hazards:x","status":"COMPLETE"}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","execution_id":"exec-123",'
        '"status":"PASS","pipeline_status":"SUCCESS","review_status":"NOT_RENDERED"}',
    )

    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is True
    summary = spy.summary()
    assert summary["terminal_seen"] is True
    assert summary["terminal_event"]["status"] == "PASS"
    assert summary["active_editorial_calls"] == []


def test_spy_rejects_production_terminal_while_editorial_call_is_active(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "active-at-terminal.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_start","execution_id":"exec-123",'
        '"invocation_id":"inv-1","task":"quality_windows:x"}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","execution_id":"exec-123","status":"PASS"}',
    )

    assert spy.abort_reason is not None
    assert "active editorial calls" in spy.abort_reason
    assert spy.summary()["terminal_seen"] is False


def test_late_model_diagnostic_cannot_invalidate_closed_pipeline_barrier(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "late-diagnostic.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy.attach_producer_inventory(_sealed_inventory("exec-123"))

    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_start","execution_id":"exec-123",'
        '"invocation_id":"inv-1","task":"quality_windows:x"}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_terminal","execution_id":"exec-123",'
        '"invocation_id":"inv-1","task":"quality_windows:x","status":"COMPLETE"}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","execution_id":"exec-123","status":"PASS"}',
    )
    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is True

    spy._record(
        "clipper-open-editor",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_execution_timeout","execution_id":"exec-123",'
        '"task":"quality_windows:x","timeout_seconds":900,"recovery_action":"REPARTITION"}',
    )

    assert spy.abort_reason is None
    assert spy.summary()["diagnostic_event_counts"]["editorial_execution_timeout"] == 1
    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is True


def test_spy_cannot_pass_terminal_drain_without_terminal_event(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    clock = {"now": 10.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        module.time,
        "sleep",
        lambda seconds: clock.__setitem__("now", clock["now"] + seconds),
    )
    spy = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "missing-terminal.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )

    assert spy.wait_for_producer_barrier(timeout_seconds=0.5) is False


def test_spy_retains_execution_scoped_editorial_runtime_metadata(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "runtime-metadata.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy._record(
        "clipper-open-editor",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_request_plan","execution_id":"exec-123",'
        '"invocation_id":"inv-runtime","task":"source_hazards:x",'
        '"input_tokens":12345,"context_limit_tokens":262144,'
        '"available_output_tokens":249799,"generation_budget_tokens":512,'
        '"runtime_safe_input_tokens":32768,"capacity_repartitionable":true,'
        '"serialized_request_bytes":50000,"outlines_version":"1.3.0",'
        '"transformers_version":"4.57.3","generation_deadline_seconds":300,'
        '"execution_timeout_seconds":900}',
    )

    summary = spy.summary()
    latest = summary["latest"]["editorial_request_plan"]
    assert latest["outlines_version"] == "1.3.0"
    assert latest["transformers_version"] == "4.57.3"
    assert latest["runtime_safe_input_tokens"] == 32768
    assert latest["generation_deadline_seconds"] == 300
    assert latest["execution_timeout_seconds"] == 900
    assert summary["diagnostic_event_counts"]["editorial_request_plan"] == 1


def test_spy_stall_snapshot_is_safe_during_concurrent_terminal_record(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-production-pipeline",),
        tmp_path / "concurrent-stall.ndjson",
        generation_stall_seconds=999,
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_start","execution_id":"exec-123",'
        '"invocation_id":"inv-1","task":"source_hazards:x"}',
    )

    started = threading.Event()
    finished = threading.Event()

    class SlowItemsDict(dict):
        def items(self):
            started.set()
            time.sleep(0.02)
            return super().items()

    with spy.lock:
        spy._active_editorial_calls = SlowItemsDict(spy._active_editorial_calls)

    def terminal() -> None:
        started.wait(timeout=1)
        spy._record(
            "clipper-production-pipeline",
            'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_terminal","execution_id":"exec-123",'
            '"invocation_id":"inv-1","task":"source_hazards:x","status":"COMPLETE"}',
        )
        finished.set()

    worker = threading.Thread(target=terminal)
    worker.start()
    spy._check_stalled_editorial_calls()
    worker.join(timeout=1)

    assert finished.is_set()
    assert spy.abort_reason is None
    assert spy.summary()["active_editorial_calls"] == []


def test_spy_accepts_complete_authoritative_deadline_rejection(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "deadline-terminal.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_start","execution_id":"exec-123",'
        '"invocation_id":"inv-deadline","task":"source_hazards:deadline_probe:video"}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_terminal","execution_id":"exec-123",'
        '"invocation_id":"inv-deadline","task":"source_hazards:deadline_probe:video",'
        '"status":"CAPACITY_REJECTED","reason":"generation_runtime_deadline",'
        '"generation_deadline_seconds":300.0,"elapsed_seconds":300.2,'
        '"deadline_probe":true,"late_candidate_parseable":false,'
        '"late_candidate_rejected":true,"forced_min_new_tokens":65536,'
        '"output_tokens":123}',
    )

    assert spy.abort_reason is None
    assert spy.summary()["active_editorial_calls"] == []


@pytest.mark.parametrize(
    "terminal_suffix",
    [
        '"deadline_probe":true,"late_candidate_parseable":true,'
        '"late_candidate_rejected":false,"forced_min_new_tokens":65536,"output_tokens":123',
        '"deadline_probe":true,"late_candidate_rejected":true,'
        '"forced_min_new_tokens":65536,"output_tokens":65536',
        '"deadline_probe":true,"late_candidate_rejected":true,'
        '"forced_min_new_tokens":65536,"output_tokens":123,"elapsed_seconds":299.9',
    ],
)
def test_spy_rejects_incomplete_authoritative_deadline_evidence(
    tmp_path: Path,
    terminal_suffix: str,
) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "bad-deadline-terminal.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_start","execution_id":"exec-123",'
        '"invocation_id":"inv-deadline","task":"source_hazards:deadline_probe:video"}',
    )
    elapsed = "" if "elapsed_seconds" in terminal_suffix else ',"elapsed_seconds":300.2'
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_remote_call_terminal","execution_id":"exec-123",'
        '"invocation_id":"inv-deadline","task":"source_hazards:deadline_probe:video",'
        '"status":"CAPACITY_REJECTED","reason":"generation_runtime_deadline",'
        '"generation_deadline_seconds":300.0' + elapsed + "," + terminal_suffix + "}",
    )

    assert spy.abort_reason is not None


def test_spy_terminal_barrier_waits_for_active_vision_generation(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "vision-terminal-barrier.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy.attach_producer_inventory(_sealed_inventory("exec-123", "fc-VISION1"))

    spy._record(
        "clipper-open-editor",
        "2026-09-11T13:00:00Z fc-VISION1 "
        'fc-ROOT {"execution_id":"exec-123","event":"vision_generation_start","execution_id":"exec-123",'
        '"worker_lifecycle_id":"vision-1","task":"source_policy_visual_scout",'
        '"attempt":1,"frames":8}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","execution_id":"exec-123",'
        '"status":"PASS","pipeline_status":"SUCCESS","review_status":"NOT_RENDERED"}',
    )

    assert spy.wait_for_producer_barrier(timeout_seconds=0.05) is False
    assert len(spy.summary()["active_vision_generations"]) == 1

    spy._record(
        "clipper-open-editor",
        "2026-09-11T13:00:01Z fc-VISION1 "
        'fc-ROOT {"execution_id":"exec-123","event":"vision_inference_error","execution_id":"exec-123",'
        '"worker_lifecycle_id":"vision-1","task":"source_policy_visual_scout",'
        '"error_type":"InputCancellation"}',
    )
    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is True


def test_spy_keeps_parallel_generations_from_one_warm_container_distinct(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "vision-call-identity.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    for call_id in ("fc-VISIONA", "fc-VISIONB"):
        spy._record(
            "clipper-open-editor",
            f"2026-09-11T13:00:00Z {call_id} "
            'fc-ROOT {"execution_id":"exec-123","event":"vision_generation_start","execution_id":"exec-123",'
            '"worker_lifecycle_id":"same-container","task":"source_policy_visual_scout",'
            '"attempt":1,"frames":8}',
        )
    active = spy.summary()["active_vision_generations"]
    assert [item["invocation_id"] for item in active] == ["fc-VISIONA", "fc-VISIONB"]
    spy._record(
        "clipper-open-editor",
        "2026-09-11T13:00:01Z fc-VISIONA "
        'fc-ROOT {"execution_id":"exec-123","event":"vision_generation_complete","execution_id":"exec-123",'
        '"worker_lifecycle_id":"same-container","task":"source_policy_visual_scout"}',
    )
    assert [item["invocation_id"] for item in spy.summary()["active_vision_generations"]] == [
        "fc-VISIONB"
    ]


def test_spy_rejects_duplicate_or_unmatched_vision_lifecycle(tmp_path: Path) -> None:
    module = _module()
    duplicate = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "vision-duplicate.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    line = (
        "2026-09-11T13:00:00Z fc-VISION1 "
        'fc-ROOT {"execution_id":"exec-123","event":"vision_generation_start","execution_id":"exec-123",'
        '"worker_lifecycle_id":"container","task":"source_policy_visual_scout",'
        '"attempt":1,"frames":8}'
    )
    duplicate._record("clipper-open-editor", line)
    duplicate._record("clipper-open-editor", line)
    assert duplicate.abort_reason is not None
    assert "repeated active invocation" in duplicate.abort_reason
    unmatched = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "vision-unmatched.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    unmatched._record(
        "clipper-open-editor",
        "2026-09-11T13:00:01Z fc-VISION2 "
        'fc-ROOT {"execution_id":"exec-123","event":"vision_inference_error","execution_id":"exec-123",'
        '"worker_lifecycle_id":"container","task":"source_policy_visual_scout",'
        '"error_type":"InputCancellation"}',
    )
    assert unmatched.abort_reason is not None
    assert "no matching start" in unmatched.abort_reason


def test_spy_refuses_a_line_it_cannot_attribute_to_any_run(tmp_path: Path) -> None:
    """FP-28: with neither identity, a line is refused rather than attributed."""
    module = _module()
    spy = module.ModalExecutionSpy(("clipper-production-pipeline",), tmp_path / "unscoped.ndjson")

    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","status":"PASS"}',
    )

    assert spy.event_counts == {}
    assert spy._terminal_event is None


def test_spy_refuses_a_pipeline_line_from_another_call_of_the_same_execution(
    tmp_path: Path,
) -> None:
    """FP-28: the root call id is the pipeline's authority, not the execution id."""
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-production-pipeline",),
        tmp_path / "wrong-call.ndjson",
        root_function_call_id="fc-ROOT",
        execution_id="exec-123",
    )

    spy._record(
        "clipper-production-pipeline",
        "2026-08-28T12:00:00Z fc-OTHER "
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","status":"PASS"}',
    )

    assert spy.event_counts == {}
    assert spy._terminal_event is None

    # FP-30 makes a bare terminal a cycle that never started, so this test gives
    # the execution one authoritative line first and keeps testing attribution.
    spy._record(
        "clipper-production-pipeline",
        "2026-08-28T12:00:01Z fc-ROOT "
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_model_ready",'
        '"placement_policy":"local"}',
    )
    spy._record(
        "clipper-production-pipeline",
        "2026-08-28T12:00:02Z fc-ROOT "
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","status":"PASS"}',
    )

    assert spy.event_counts["production_cycle_terminal"] == 1
    assert spy._terminal_event is not None


def test_the_standalone_cli_refuses_to_start_without_an_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FP-28: the CLI path refuses as well, rather than observing everything."""
    module = _module()
    monkeypatch.setattr(
        "sys.argv",
        ["modal_execution_spy", "--app", "app", "--output", str(tmp_path / "cli.ndjson")],
    )

    with pytest.raises(SystemExit) as raised:
        module.main()

    assert raised.value.code == 2


def test_a_pipeline_line_without_the_root_call_id_cannot_start_an_editorial_call(
    tmp_path: Path,
) -> None:
    """FP-28: belonging to the execution does not confer authority; the root call does.

    A line from the pipeline application that carries the execution id but not the
    root function call id - or a different call id - is a diagnostic. It cannot set
    producer state, which is what makes an unattributable line unable to hide an
    unclosed editorial call behind a plausible one.
    """
    module = _module()
    for index, extra in enumerate(('"function_call_id":"fc-OTHER",', "")):
        spy = module.ModalExecutionSpy(
            ("clipper-production-pipeline",),
            tmp_path / f"unattributed-{index}.ndjson",
            execution_id="exec-123",
            root_function_call_id="fc-ROOT",
        )
        spy._record(
            "clipper-production-pipeline",
            '{"event":"editorial_remote_call_start","execution_id":"exec-123",'
            + extra
            + '"invocation_id":"inv-1","producer_lifecycle_id":"producer-a",'
            '"task":"source_hazards:x"}',
        )

        assert spy.summary()["active_editorial_calls"] == []
        assert spy.abort_reason is None


def test_a_pipeline_line_before_the_root_call_is_known_is_not_attributed(
    tmp_path: Path,
) -> None:
    """FP-28: before the root call id is known there is no authority to attribute to.

    A pre-root pipeline line that carries this run's execution id and no call id
    used to be attributed to the run. A matching execution id says which run a
    line belongs to, never which call, so the window before the root call is known
    must not be a window in which unattributable lines are accepted.
    """
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-production-pipeline",),
        tmp_path / "pre-root.ndjson",
        execution_id="exec-123",
    )

    spy._record(
        "clipper-production-pipeline",
        '{"event":"editorial_remote_call_start","execution_id":"exec-123",'
        '"invocation_id":"inv-1","producer_lifecycle_id":"producer-a",'
        '"task":"source_hazards:x"}',
    )

    summary = spy.summary()
    assert summary["active_editorial_calls"] == []
    assert spy.abort_reason is None
    # refused, not merely non-authoritative: the line is not seen or counted at all
    assert summary["events_seen"] == 0
    assert summary["diagnostic_event_counts"] == {}


def _spy_with_a_pull_request(tmp_path: Path, module: object) -> object:
    spy = module.ModalExecutionSpy(
        ("app",),
        tmp_path / "spy.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy.pr_number = 4242
    return spy


def test_a_failed_publication_is_a_degraded_state_the_spy_records(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """FP-27: evidence that never reached the pull request is not a clean pass."""
    module = _module()
    spy = _spy_with_a_pull_request(tmp_path, module)
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("502 from api.github.com")

    monkeypatch.setattr(spy, "_github_request", refuse)

    spy._publish_comment()

    assert spy.publication_errors, "the failed publication left no record"
    recorded = spy.publication_errors[0]
    assert recorded["error_type"] == "RuntimeError"
    assert "502" in recorded["message"]
    summary = spy.summary()
    assert summary["degraded"] is True
    assert summary["publication_errors"] == spy.publication_errors


def test_the_degraded_state_reaches_the_status_row_and_the_exit_code(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """FP-27: a record the status row does not carry is the same defect one layer up."""
    module = _module()
    spy = _spy_with_a_pull_request(tmp_path, module)

    def refuse(method: str, path: str, _payload: object = None) -> object:
        if method in {"POST", "PATCH"} and "/comments" in path:
            raise RuntimeError("502 from api.github.com")
        return None

    def quiet_follower(_app: str) -> None:
        spy.stop.set()

    monkeypatch.setattr(spy, "_github_request", refuse)
    monkeypatch.setattr(spy, "_follow", quiet_follower)

    exit_code = spy.run()

    assert exit_code == 3, "a watchdog whose evidence did not publish cannot exit clean"
    assert "DEGRADED" in spy._comment_body()
    written = (tmp_path / "spy.summary.json").read_text(encoding="utf-8")
    assert '"degraded": true' in written
    assert "publication_errors" in written


def test_a_publication_that_succeeded_is_not_degraded(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """The positive control: the degraded state is not simply always set."""
    module = _module()
    spy = _spy_with_a_pull_request(tmp_path, module)
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    calls: list[tuple[str, str]] = []

    def accept(method: str, path: str, _payload: object = None) -> object:
        calls.append((method, path))
        return {"id": 77}

    monkeypatch.setattr(spy, "_github_request", accept)

    spy._publish_comment()

    assert calls, "the publisher was never called"
    assert spy.publication_errors == []
    assert spy.summary()["degraded"] is False
    assert "DEGRADED" not in spy._comment_body()


def test_a_terminal_seen_before_its_start_does_not_let_the_barrier_pass(tmp_path: Path) -> None:
    """FP-30: a cycle that never started cannot be reported as one that finished."""
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "terminal-before-start.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )

    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","execution_id":"exec-123",'
        '"status":"PASS","pipeline_status":"SUCCESS"}',
    )

    assert spy.abort_reason is not None
    assert "before its start" in spy.abort_reason
    assert spy.summary()["terminal_seen"] is False
    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is False


def test_a_terminal_after_its_start_still_satisfies_the_barrier(tmp_path: Path) -> None:
    """The positive control: the ordering rule does not block a normal cycle."""
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "terminal-after-start.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )

    spy.attach_producer_inventory(_sealed_inventory("exec-123"))

    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_model_ready","execution_id":"exec-123",'
        '"placement_policy":"local"}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","execution_id":"exec-123",'
        '"status":"PASS","pipeline_status":"SUCCESS"}',
    )

    assert spy.abort_reason is None
    assert spy.summary()["terminal_seen"] is True
    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is True


def test_missing_credentials_are_a_recorded_degradation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """FP-27: no token is not a silent no-op when there is a pull request to report to."""
    module = _module()
    spy = _spy_with_a_pull_request(tmp_path, module)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)

    spy._publish_comment()

    assert spy.degraded is True
    assert spy.publication_errors[0]["error_type"] == "MissingCredentials"


def test_a_stalled_publication_does_not_hold_up_the_safety_path(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """FP-27: reporting is optional; abort signalling and stream startup are not."""
    module = _module()
    spy = _spy_with_a_pull_request(tmp_path, module)
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    release = threading.Event()
    started = threading.Event()

    def stall(method: str, path: str, _payload: object = None) -> object:
        if method in {"POST", "PATCH"} and "/comments" in path:
            started.set()
            release.wait(10)
            raise RuntimeError("stalled then failed")
        return None

    followers: list[str] = []

    def follower(app: str) -> None:
        followers.append(app)
        spy.stop.set()

    monkeypatch.setattr(spy, "_github_request", stall)
    monkeypatch.setattr(spy, "_follow", follower)

    begin = time.monotonic()
    exit_code = spy.run()
    elapsed = time.monotonic() - begin
    release.set()

    assert started.is_set(), "the publisher never attempted the comment"
    assert followers, "the log followers never started"
    assert elapsed < 8.0, f"run() waited on the stalled publication for {elapsed:.1f}s"
    assert exit_code == 3


def test_a_vision_generation_that_starts_after_the_pipeline_terminal_reopens_the_barrier(
    tmp_path: Path,
) -> None:
    """FP-30: the producer set is not complete while another stream can still start work."""
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "late-vision.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy.attach_producer_inventory(_sealed_inventory("exec-123", "fc-VISION2"))

    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_model_ready","execution_id":"exec-123",'
        '"placement_policy":"local"}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","execution_id":"exec-123",'
        '"status":"PASS","pipeline_status":"SUCCESS"}',
    )
    # FP-30 step four: the sealed inventory names V2, whose start has not arrived.
    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is False

    spy._record(
        "clipper-open-editor",
        "2026-09-11T13:00:02Z fc-VISION2 "
        'fc-ROOT {"execution_id":"exec-123","event":"vision_generation_start","execution_id":"exec-123",'
        '"worker_lifecycle_id":"vision-2","task":"source_policy_visual_scout",'
        '"attempt":1,"frames":8}',
    )

    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is False
    assert len(spy.summary()["active_vision_generations"]) == 1

    spy._record(
        "clipper-open-editor",
        "2026-09-11T13:00:03Z fc-VISION2 "
        'fc-ROOT {"execution_id":"exec-123","event":"vision_inference_error","execution_id":"exec-123",'
        '"worker_lifecycle_id":"vision-2","task":"source_policy_visual_scout",'
        '"error_type":"InputCancellation"}',
    )
    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is True


def test_the_barrier_can_see_whether_each_stream_completed(tmp_path: Path, monkeypatch) -> None:
    """FP-30: stream completion is evidence the barrier reads, not a follower secret."""
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor",),
        tmp_path / "streams.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )

    class _Process:
        stdout = iter(())
        returncode = 0

        def wait(self) -> int:
            return 0

        def poll(self) -> int:
            return 0

        def terminate(self) -> None:
            return None

    monkeypatch.setattr(module.subprocess, "Popen", lambda *_a, **_k: _Process())
    spy.stop.set()
    spy._follow("clipper-open-editor")

    assert spy.summary()["stream_state"] == {"clipper-open-editor": "completed"}

    spy2 = module.ModalExecutionSpy(
        ("clipper-open-editor",),
        tmp_path / "streams2.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    monkeypatch.setattr(module.subprocess, "Popen", lambda *_a, **_k: _Process())
    spy2._follow("clipper-open-editor")

    assert spy2.summary()["stream_state"] == {"clipper-open-editor": "aborted"}


def test_the_barrier_refuses_without_closure_evidence(tmp_path: Path) -> None:
    """FP-30: absent inventory is not an empty one."""
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-production-pipeline",),
        tmp_path / "no-inventory.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_model_ready","execution_id":"exec-123",'
        '"placement_policy":"local"}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","execution_id":"exec-123",'
        '"status":"PASS","pipeline_status":"SUCCESS"}',
    )

    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is False
    assert spy.summary()["producer_inventory_present"] is False


def test_an_empty_sealed_inventory_is_accepted(tmp_path: Path) -> None:
    """The positive control: a vision-free execution must not deadlock."""
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-production-pipeline",),
        tmp_path / "empty-inventory.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy.attach_producer_inventory(_sealed_inventory("exec-123"))
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_model_ready","execution_id":"exec-123",'
        '"placement_policy":"local"}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","execution_id":"exec-123",'
        '"status":"PASS","pipeline_status":"SUCCESS"}',
    )

    assert spy.summary()["expected_invocations"] == []
    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is True


def test_a_vision_start_without_its_terminal_keeps_the_barrier_closed(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "open-vision.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy.attach_producer_inventory(_sealed_inventory("exec-123", "fc-VISION9"))
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"editorial_model_ready","execution_id":"exec-123",'
        '"placement_policy":"local"}',
    )
    spy._record(
        "clipper-open-editor",
        "2026-09-11T13:00:00Z fc-VISION9 "
        'fc-ROOT {"execution_id":"exec-123","event":"vision_generation_start","execution_id":"exec-123",'
        '"worker_lifecycle_id":"vision-9","task":"source_policy_visual_scout","attempt":1,"frames":8}',
    )
    spy._record(
        "clipper-production-pipeline",
        'fc-ROOT {"execution_id":"exec-123","event":"production_cycle_terminal","execution_id":"exec-123",'
        '"status":"PASS","pipeline_status":"SUCCESS"}',
    )

    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is False
    assert spy.summary()["observed_vision_terminals"] == []


def test_a_vision_invocation_outside_the_sealed_inventory_is_a_violation(tmp_path: Path) -> None:
    module = _module()
    spy = module.ModalExecutionSpy(
        ("clipper-open-editor", "clipper-production-pipeline"),
        tmp_path / "unsealed-vision.ndjson",
        execution_id="exec-123",
        root_function_call_id="fc-ROOT",
    )
    spy.attach_producer_inventory(_sealed_inventory("exec-123", "fc-KNOWN"))
    spy._record(
        "clipper-open-editor",
        "2026-09-11T13:00:00Z fc-STRANGER "
        'fc-ROOT {"execution_id":"exec-123","event":"vision_generation_start","execution_id":"exec-123",'
        '"worker_lifecycle_id":"vision-x","task":"source_policy_visual_scout","attempt":1,"frames":8}',
    )

    assert spy.abort_reason is not None
    assert "outside the sealed producer inventory" in spy.abort_reason
    assert spy.wait_for_producer_barrier(timeout_seconds=0.1) is False
