from pathlib import Path

import pytest
import yaml


def _workflow() -> str:
    return Path(".github/workflows/production-pipeline.yml").read_text(encoding="utf-8")


def _watchdog() -> str:
    return Path("scripts/modal_hilp_watchdog.py").read_text(encoding="utf-8")


def _bootstrap_workflow() -> str:
    return Path(".github/workflows/lovable-production-bootstrap.yml").read_text(encoding="utf-8")


def _modal_deploy_workflow() -> str:
    return Path(".github/workflows/modal-workers-deploy.yml").read_text(encoding="utf-8")


def test_production_workflow_is_single_pass_resumable_and_exact_head() -> None:
    workflow = _workflow()
    watchdog = _watchdog()

    deployment_gate = workflow.index("Wait for successful exact-head Modal deployment")
    execution = workflow.index("Run current-model pipeline with cancellable Modal spy")
    validation = workflow.index(
        "Validate dynamic yield, resumable inference, cost bounds, and actual media"
    )

    assert deployment_gate < execution < validation
    assert "python scripts/modal_hilp_watchdog.py" in workflow
    assert "editorial_acceptance_only:" in workflow
    assert "CLIPPER_RENDER" in workflow
    assert "fresh_inference:" in workflow
    assert '"fresh_inference": True' not in workflow
    assert '"fresh_inference": os.environ["CLIPPER_FRESH_INFERENCE"] == "true"' in watchdog
    assert '"resume_from_run_id": os.environ.get("CLIPPER_RESUME_FROM_RUN_ID") or None' in watchdog
    assert '"sources": [source_payload]' in watchdog
    assert "scoped_brief_yaml = _scoped_brief_yaml()" in watchdog
    assert '"brief_yaml": scoped_brief_yaml' in watchdog
    assert '"videos"] = [dict(matches[0])]' in watchdog
    assert '"git_sha": os.environ["CLIPPER_ACCEPTANCE_SHA"]' in watchdog
    assert "_spawn_recoverable_modal_call(" in watchdog
    assert "function.spawn(request)" not in watchdog
    assert "call, call_started, submission_error = _spawn_recoverable_modal_call(" in watchdog
    assert "call.get(timeout=poll_seconds)" in watchdog
    # FP-55: the ceiling belongs in the watchdog, so these three names are
    # required here rather than forbidden. The enforcement itself is FP-34; see
    # test_watchdog_enforces_the_budget_ceiling below, which stays red until it
    # lands.
    assert "production_call_cancel_retry" in watchdog
    assert "production_call_cancel_requested" in watchdog
    assert "production_call_cancel_unconfirmed" in watchdog
    assert "cancelled.set()" in watchdog
    assert "call.cancel(terminate_containers=terminate_containers)" in watchdog
    assert "terminate_containers=False" in watchdog
    assert "terminate_containers=True" in watchdog
    assert "call.get(timeout=cancel_confirmation_seconds)" in watchdog
    assert '"root_call_terminal_confirmed": (' in watchdog
    assert '"root_call_hard_termination_succeeded": root_hard_termination_succeeded' in watchdog
    assert '"root_call_stopped": (' in watchdog
    assert "modal-function-call.json" in watchdog
    assert "content-addressed-resume" in workflow
    assert "content-addressed-stage-resume" in workflow
    assert "PENDING_ACTUAL_MP4_REVIEW" in watchdog
    assert "READY_FOR_HUMAN_REVIEW" in workflow
    assert "READY_TO_PUBLISH" in workflow
    assert "cycle-evidence" in workflow
    assert "hilp-review" in workflow


def test_lovable_bootstrap_pins_modal_deployment_to_triggering_sha() -> None:
    bootstrap = _bootstrap_workflow()
    deploy = _modal_deploy_workflow()

    assert 'tag="clipper-hilp-${EXPECTED_SHA}"' in bootstrap
    assert '{"ref": sys.argv[1], "inputs": {"deployment_sha": sys.argv[2]}}' in bootstrap
    assert "modal-workers-deploy.yml/dispatches" in bootstrap
    assert "production-pipeline.yml/dispatches" in bootstrap
    assert "pinned to ${EXPECTED_SHA}" in bootstrap
    assert "deployment_sha:" in deploy
    assert "run-name: Deploy Modal workers ${{ inputs.deployment_sha || github.sha }}" in deploy
    assert (
        "CLIPPER_DEPLOYED_GIT_SHA: ${{ inputs.deployment_sha || "
        "github.event.pull_request.head.sha || github.sha }}" in deploy
    )
    assert (
        "ref: ${{ inputs.deployment_sha || github.event.pull_request.head.sha || github.sha }}"
        in deploy
    )
    assert '[[ "$CLIPPER_DEPLOYED_GIT_SHA" =~ ^[0-9a-f]{40}$ ]]' in deploy
    assert 'test "$(git rev-parse HEAD)" = "$CLIPPER_DEPLOYED_GIT_SHA"' in deploy


def test_production_workflow_resolves_campaign_and_target_from_request_data() -> None:
    workflow = _workflow()

    assert "campaign_brief:" in workflow
    assert "target_video_id:" in workflow
    assert '"acceptance/production-run-request.json"' in workflow
    assert 'marker.get("campaign_brief")' in workflow
    assert 'marker.get("target_video_id")' in workflow
    assert 'targets.get("videos")' in workflow
    assert 'rights.get("authorized_channels")' in workflow
    watchdog = _watchdog()
    assert 'os.environ["CLIPPER_TARGET_VIDEO_ID"]' in watchdog
    assert 'os.environ["CLIPPER_TARGET_VIDEO_URL"]' in watchdog
    assert 'os.environ["CLIPPER_TARGET_CHANNEL_ID"]' in watchdog
    assert 'brief_path = Path(os.environ["CLIPPER_CAMPAIGN_BRIEF"])' in watchdog
    assert 'text = brief_path.read_text(encoding="utf-8")' in watchdog
    assert "scoped_brief_yaml = _scoped_brief_yaml()" in watchdog


def test_production_acceptance_contains_no_campaign_specific_identity() -> None:
    workflow = _workflow()

    forbidden = (
        "reach-double-coverage",
        "Double Coverage",
        "2Y4LP85PTak",
        "UCf1q6dhccWr6eQEcFFnJSbA",
        "#DoubleCoverage",
    )
    assert all(value not in workflow for value in forbidden)


def test_production_workflow_is_dynamic_yield_and_human_review_gated() -> None:
    workflow = _workflow()

    assert 'int(result["rendered_finalists"]) >= 6' not in workflow
    assert 'int(result["initial_shortlist"]) >= 3' not in workflow
    assert "eligible_quality_moments" in workflow
    watchdog = _watchdog()
    assert 'rendered = int(normalized.get("rendered") or 0)' in watchdog
    assert 'reviewable = int(normalized.get("reviewable") or 0)' in watchdog
    assert "if reviewable != rendered:" in watchdog
    assert "contract permits zero quality yield" in workflow
    assert "PENDING_ACTUAL_MP4_REVIEW" in watchdog
    assert '"human_review": "PENDING_ACTUAL_REVIEW"' in workflow
    assert "Wait for successful exact-head Modal deployment" in workflow
    assert "modal-workers-deploy.yml" in workflow
    assert '"head_sha": sha' in workflow
    assert 'item.get("status") == "completed"' in workflow
    assert 'item.get("conclusion") == "success"' in workflow
    assert "time.sleep(15)" in workflow
    assert "modal-deployment-prerequisite.json" in workflow
    assert "modal app stop" not in workflow
    assert "modal deploy scripts/modal_open_models.py" not in workflow
    assert "modal deploy scripts/modal_pipeline.py" not in workflow


def test_production_workflow_enforces_current_model_and_budget_evidence() -> None:
    workflow = _workflow()

    assert 'int(schema.get("task_families", 0)) != 4' in workflow
    assert 'os.environ["CLIPPER_EXECUTION_MODE"] == "fresh-inference" and hits != 0' in workflow
    assert (
        'os.environ["CLIPPER_EXECUTION_MODE"] == "fresh-inference"'
        " and stage_cache_hits != 0" in workflow
    )
    assert 'editorial.get("model_invocations")' in workflow
    assert '"semantic_cores", "narrative_envelope", "quality_windows"' in workflow
    assert (
        'gpu_seconds = sum(float(item.get("gpu_seconds") or 0) for item in usage_records)'
        in workflow
    )
    assert (
        'estimated_usd = sum(float(item.get("estimated_cost_usd") or 0) for item in usage_records)'
        in workflow
    )
    # FP-46: the ceilings are read from the committed request and enforced on the
    # totals before any passing record is written, and this test fails if any of
    # those pieces is removed.
    assert 'ceilings_path = Path("acceptance/production-run-request.json")' in workflow
    assert 'for limit_name in ("max_gpu_seconds", "max_estimated_usd"):' in workflow
    assert 'if gpu_seconds > float(ceilings["max_gpu_seconds"]):' in workflow
    assert 'if estimated_usd > float(ceilings["max_estimated_usd"]):' in workflow
    assert "GPU budget exceeded" in workflow
    assert "estimated cost budget exceeded" in workflow
    assert "recorded {usage_name} usage is not finite and nonnegative" in workflow
    assert "the committed request is absent, so its ceilings cannot be enforced" in workflow


def test_production_workflow_requires_exact_head_modal_deployment_without_mutation() -> None:
    workflow = _workflow()
    parsed = yaml.safe_load(workflow)
    assert isinstance(parsed, dict)
    assert "jobs" in parsed
    assert "actions: read" in workflow
    assert "Wait for successful exact-head Modal deployment" in workflow
    assert 'workflow = "modal-workers-deploy.yml"' in workflow
    assert '"head_sha": sha' in workflow
    assert 'item.get("head_sha") == sha' in workflow
    assert 'item.get("conclusion") == "success"' in workflow
    assert "exact-head Deploy Modal workers completed unsuccessfully" in workflow
    assert "timed out waiting for successful exact-head Deploy Modal workers run" in workflow
    assert "modal app stop" not in workflow
    assert "modal deploy " not in workflow


def test_production_workflow_has_cancellable_modal_spy_and_editorial_acceptance() -> None:
    workflow = _workflow()
    watchdog = _watchdog()
    spy = Path("scripts/modal_execution_spy.py").read_text(encoding="utf-8")
    parsed = yaml.safe_load(workflow)
    assert isinstance(parsed, dict)

    assert "issues: write" in workflow
    assert "pull-requests: read" in workflow
    assert "editorial_acceptance_only:" in workflow
    assert "REQUEST_EDITORIAL_ACCEPTANCE_ONLY" in workflow
    assert 'os.environ.get("REQUEST_EDITORIAL_ACCEPTANCE_ONLY", "").lower() == "true"' in workflow
    assert "Run current-model pipeline with cancellable Modal spy" in workflow
    assert "python scripts/modal_hilp_watchdog.py" in workflow
    assert "Validate live editorial projection and token-aware repartition" in workflow
    assert "editorial_evidence_projection" in workflow
    assert "editorial_capacity_probe" in workflow
    assert "editorial_acceptance_probe_result" in workflow
    assert "maximum_partition_count" in workflow
    assert "legacy raw negative-control payload unexpectedly fit model context" in workflow
    assert "token-aware repartitioner did not produce measured multi-way recovery" in workflow
    assert "if: env.CLIPPER_RENDER == 'false'" in workflow
    assert "if: env.CLIPPER_RENDER == 'true'" in workflow

    assert "_spawn_recoverable_modal_call(" in watchdog
    assert "function.spawn(request)" not in watchdog
    assert '"editorial_acceptance_probe": not render' in watchdog
    assert "call.cancel(terminate_containers=terminate_containers)" in watchdog
    assert "terminate_containers=False" in watchdog
    assert "terminate_containers=True" in watchdog
    assert "production_call_spawned" in watchdog
    assert "production_call_cancel" in watchdog
    assert "SIGTERM" in watchdog
    assert "SIGINT" in watchdog
    assert "modal-spy-summary.json" in watchdog

    assert '"editorial_context_repartition"' in spy
    assert "under-partitioned measured input" in spy
    assert "repeated without forward progress" in spy
    assert "projection expanded serialized evidence" in spy
    assert "--show-function-call-id" in spy
    assert '"--follow"' in spy
    assert '"--since"' not in spy


def test_modal_editorial_capacity_probe_is_non_generating() -> None:
    worker = Path("scripts/modal_open_models.py").read_text(encoding="utf-8")
    pipeline = Path("scripts/modal_pipeline.py").read_text(encoding="utf-8")
    assert "def _editorial_capacity_probe(" in worker
    assert "def capacity_probe(" in worker
    probe_start = worker.index("def _editorial_capacity_probe(")
    probe_end = worker.index("@app.cls(", probe_start)
    probe = worker[probe_start:probe_end]
    assert "_editorial_generation_plan(" in probe
    assert "structured_model(" not in probe
    assert "model.generate(" not in probe
    assert '"event": "editorial_capacity_probe"' in probe

    assert "def _editorial_acceptance_probe(" in pipeline
    assert "invoke_editorial_capacity_probe(" in pipeline
    assert "worker.capacity_probe.remote" in pipeline
    assert "token_aware_repartition(" in pipeline
    assert '"event": "editorial_acceptance_probe_result"' in pipeline
    assert "editorial-acceptance-probe.json" in pipeline


def test_editorial_deadline_acceptance_forces_and_correlates_real_generation() -> None:
    worker = Path("scripts/modal_open_models.py").read_text(encoding="utf-8")
    provider = Path("src/clipper/providers/modal.py").read_text(encoding="utf-8")
    pipeline = Path("scripts/modal_pipeline.py").read_text(encoding="utf-8")
    spy = Path("scripts/modal_execution_spy.py").read_text(encoding="utf-8")
    workflow = _workflow()

    assert "EDITORIAL_DEADLINE_PROBE_MIN_NEW_TOKENS = 65_536" in worker
    assert "def _editorial_deadline_probe(" in worker
    assert "def deadline_probe(self, payload:" in worker
    deadline_start = worker.index("def _editorial_deadline_probe(")
    deadline_end = worker.index("def _editorial_capacity_probe(", deadline_start)
    deadline_probe = worker[deadline_start:deadline_end]
    assert "structured_model(" in deadline_probe
    assert "rendered,\n            None," in deadline_probe
    assert "min_new_tokens=output_budget" in deadline_probe
    assert "max_time=EDITORIAL_GENERATION_DEADLINE_SECONDS" in deadline_probe
    assert "elapsed_seconds < EDITORIAL_GENERATION_DEADLINE_SECONDS" in deadline_probe
    assert "elapsed_seconds > maximum_deadline_elapsed" in deadline_probe
    assert "output_units is None or output_units >= output_budget" in deadline_probe
    assert "_editorial_generation_deadline_error(" in deadline_probe

    production_infer_start = worker.index("def _editorial_infer(")
    production_infer_end = worker.index("def _editorial_deadline_probe(", production_infer_start)
    production_infer = worker[production_infer_start:production_infer_end]
    assert "late_candidate_parseable = True" in production_infer
    deadline_rejection = production_infer.index(
        'message="editorial generation reached the runtime latency boundary"'
    )
    candidate_acceptance = production_infer.index("generated_text = candidate")
    assert deadline_rejection < candidate_acceptance

    assert "def invoke_editorial_deadline_probe(" in provider
    assert 'application_status != "CAPACITY_REJECTED"' in provider
    assert 'error_type != "EditorialCapacityError"' in provider
    assert 'reason != "generation_runtime_deadline"' in provider

    assert "invoke_editorial_deadline_probe(" in pipeline
    assert "worker.deadline_probe.remote" in pipeline
    assert "deadline_probe_min_new_tokens = 65_536" in pipeline
    assert "deadline_seconds != 300.0" in pipeline
    assert "deadline_target_tokens >= deadline_input_tokens" in pipeline
    assert '"generation_deadline_probe": deadline_evidence' in pipeline
    assert '"invocation_id": str(deadline_result.get("invocation_id") or "")' in pipeline

    assert '"editorial_generation_deadline"' in spy
    assert '"elapsed_seconds"' in spy
    assert '"forced_min_new_tokens"' in spy
    assert 'counts.get("editorial_generation_deadline")' in workflow
    assert 'event.get("reason") == "generation_runtime_deadline"' in workflow
    assert "len(deadline_terminals) != 1" in workflow
    assert "len(matching_deadlines) != 1 or len(matching_repartitions) != 1" in workflow
    assert "elapsed_seconds > deadline_seconds + deadline_tolerance_seconds" in workflow


BUDGET_ENFORCEMENT_SYMBOLS = (
    "enforce_budget",
    "max_gpu_seconds",
    "remaining_wall_seconds",
)


def budget_enforcement_missing(source: str) -> list[str]:
    """Return the enforcement symbols absent from a watchdog source text."""
    return [symbol for symbol in BUDGET_ENFORCEMENT_SYMBOLS if symbol not in source]


@pytest.mark.xfail(
    strict=True,
    reason="FP-34 has not wired the watchdog ceiling symbols; this checks structure only",
)
def test_watchdog_exposes_budget_contract_symbols() -> None:
    """FP-55 structural placeholder; does not prove the runtime stops over budget."""
    watchdog = _watchdog()
    assert budget_enforcement_missing(watchdog) == []
    assert "ABORT" in watchdog


@pytest.mark.parametrize("removed", BUDGET_ENFORCEMENT_SYMBOLS)
def test_budget_enforcement_checker_catches_a_mutation(removed: str) -> None:
    positive = "enforce_budget\nmax_gpu_seconds\nremaining_wall_seconds\n"
    assert budget_enforcement_missing(positive) == []
    mutated = positive.replace(removed, "renamed_symbol")
    assert mutated != positive
    assert budget_enforcement_missing(mutated) == [removed]


def test_the_ceiling_names_stay_out_of_the_bootstrap_workflow() -> None:
    """The absence assertion FP-55 leaves alone, which stays true. The Modal
    payload half is already owned by tests/test_modal_execution.py:1128-1129."""
    assert "max_gpu_seconds" not in _bootstrap_workflow()


def test_deployments_to_the_same_apps_cannot_interleave() -> None:
    """FP-03: the app names are the shared resource, so the ref cannot key it."""
    document = yaml.safe_load(_modal_deploy_workflow())

    concurrency = document["concurrency"]
    assert "github.ref" not in concurrency["group"]
    # A cancelled deployment could leave one app on one SHA and the other on another.
    assert concurrency["cancel-in-progress"] is False


def test_the_deployed_identity_is_reverified_immediately_before_invocation() -> None:
    """FP-03, FP-53, FP-57, FP-07: the record is checked again at the invocation."""
    workflow = _workflow()

    verified = workflow.index("Verify immutable deployed Modal SHA identities")
    reverified = workflow.index("Re-verify deployed Modal identities before invocation")
    invoked = workflow.index("Run current-model pipeline with cancellable Modal spy")

    assert verified < reverified < invoked
    body = workflow[reverified:invoked]
    # An absent record fails closed.
    assert "the deployment identity record is absent" in body
    # A different deployed SHA than the recorded evidence is refused.
    assert "was redeployed after the identity check" in body
    assert "no longer answers as it did when verified" in body


def test_the_verified_identity_is_carried_into_the_invocation() -> None:
    """FP-03, FP-07: the callee checks the identity the caller carried."""
    watchdog = _watchdog()
    pipeline = Path("scripts/modal_pipeline.py").read_text(encoding="utf-8")
    workflow = _workflow()

    # The caller carries it, and refuses when there is no record to carry.
    assert '"deployment_identity": _carried_deployment_identity()' in watchdog
    assert "the deployment identity record is absent" in watchdog
    assert "CLIPPER_DEPLOYMENT_IDENTITY_FILE" in workflow

    # The callee compares what it was told to expect with what it is.
    assert "def require_carried_identity(" in pipeline
    assert "require_carried_identity(payload)" in pipeline
    assert "the request carries no deployment identity" in pipeline
    assert "this deployment is not the one the request was verified against" in pipeline
    assert "this deployment was produced by a different run than the one verified" in pipeline


def test_the_identity_carries_the_deployment_run_that_produced_it() -> None:
    """FP-57: deployment-origin evidence, compared at the preflight."""
    deploy = _modal_deploy_workflow()
    pipeline = Path("scripts/modal_pipeline.py").read_text(encoding="utf-8")
    workflow = _workflow()

    assert "CLIPPER_DEPLOYMENT_RUN_ID: ${{ github.run_id }}" in deploy
    assert '"deployment_run_id": DEPLOYMENT_RUN_ID' in pipeline
    assert 'os.getenv("CLIPPER_DEPLOYMENT_RUN_ID", "")' in pipeline
    # The preflight refuses an application deployed by another run.
    assert "the deployment prerequisite names no run" in workflow
    assert "was deployed by run" in workflow


def test_the_deployment_artifact_is_selected_by_the_run_that_produced_it() -> None:
    """FP-57: an artifact name and SHA alone do not authenticate its origin."""
    workflow = _workflow()

    selected = workflow.index("Select the deployment artifact of the exact run")
    verified = workflow.index("Verify immutable deployed Modal SHA identities")
    assert selected < verified

    body = workflow[selected:verified]
    # The expected run is captured before anything is selected.
    assert "the deployment prerequisite names no run" in body
    # The artifact is fetched from that run alone.
    assert 'f"modal-workers-{sha}"' in body
    assert "/actions/runs/" in body and "/artifacts" in body
    # Its producing run is authenticated against the captured one.
    assert "was produced by run" in body
    assert "workflow_run" in body
    # And it must carry the identity record.
    assert "the deployment artifact carries no identity record" in body


def test_the_artifact_identity_is_compared_with_the_live_application() -> None:
    """FP-57: what the deployment recorded must agree with what answers now."""
    workflow = _workflow()

    assert "the deployment artifact's identity record is absent" in workflow
    assert "the deployment artifact records no {name} identity" in workflow
    assert "does not answer as the deployment recorded it" in workflow
    # The authenticated record is what execution carries.
    assert 'Path("open-evidence/modal-deployed-sha-identities.json").write_text' in workflow
    assert (
        "CLIPPER_DEPLOYMENT_IDENTITY_FILE: open-evidence/modal-deployed-sha-identities.json"
        in workflow
    )


def test_the_model_identity_reaches_every_provider_call() -> None:
    """FP-07: the authenticated model deployment travels into the call graph."""
    watchdog = _watchdog()
    pipeline = Path("scripts/modal_pipeline.py").read_text(encoding="utf-8")
    modal_provider = Path("src/clipper/providers/modal.py").read_text(encoding="utf-8")
    speech_provider = Path("src/clipper/providers/modal_speech.py").read_text(encoding="utf-8")

    # Both identities are carried, and a record missing either one is refused.
    assert '"deployment_identities": _authenticated_deployment_identities()' in watchdog
    assert "the deployment identity record names no {name} application" in watchdog

    # The root refuses a request without the model identity and exports it.
    assert "the request carries no model deployment identity" in pipeline
    assert 'os.environ["CLIPPER_MODEL_DEPLOYMENT_IDENTITY"] = json.dumps(' in pipeline

    # Every provider call carries it.
    assert (
        'request.setdefault("deployment_identity", self._authenticated_deployment_identity())'
        in modal_provider
    )
    assert 'context["deployment_identity"] = model_identity' in speech_provider


def test_the_model_worker_refuses_a_call_for_another_deployment() -> None:
    """FP-07: the receiving worker checks the identity it was told to expect."""
    models = Path("scripts/modal_open_models.py").read_text(encoding="utf-8")

    assert "def require_carried_identity(payload: dict[str, Any]) -> None:" in models
    assert "the request carries no model deployment identity" in models
    assert "this model deployment is not the one the request was verified" in models
    for entry in (
        "transcribe",
        "align",
        "diarize",
        "editorial_capacity_state_writer",
        "acquire_source",
    ):
        start = models.index(f"def {entry}(payload: dict[str, Any]) -> dict[str, Any]:")
        body = models[start : start + 900]
        assert "require_carried_identity(payload)" in body, entry


def test_a_missing_identity_field_fails_closed() -> None:
    """FP-07: equal-but-absent is not identity; both sides must establish it."""
    models = Path("scripts/modal_open_models.py").read_text(encoding="utf-8")

    assert "class DeploymentIdentityError(RuntimeError):" in models
    assert (
        "the request carries no {field} for the model deployment it was verified against" in models
    )
    assert "this model deployment does not know its own {field}" in models
    # the internal capacity-state writer carries the executing deployment's identity
    assert '"deployment_identity": _deployment_identity_record(),' in models
    # and an identity refusal is not swallowed by the persist handler
    assert "    except DeploymentIdentityError:\n" in models


def test_the_model_classes_check_identity_before_loading_weights() -> None:
    """FP-07: a foreign deployment must refuse before its GPU is spent."""
    models = Path("scripts/modal_open_models.py").read_text(encoding="utf-8")
    provider = Path("src/clipper/providers/modal.py").read_text(encoding="utf-8")

    for cls in ("EditorialModel", "VisionModel", "VisionModelLarge"):
        start = models.index(f"class {cls}:")
        body = models[start : start + 900]
        assert "def __init__(self, deployment_identity:" in body, cls
        load = body.index("def load_model(self) -> None:")
        assert body.index("require_carried_identity(") > load, cls
        # the check precedes the weight load
        assert body.index("require_carried_identity(") < body.index("_load_", load), cls

    # and the identity reaches construction, not the first call, assigned rather
    # than defaulted: the reviewer ruled authenticated-identity precedence, so a
    # caller-supplied class parameter cannot substitute a different deployment.
    assert 'parameters["deployment_identity"] = json.dumps(' in provider
    assert 'parameters.setdefault("deployment_identity"' not in provider
    assert "cls(**parameters)" in provider


def _pipeline_identity_functions() -> dict[str, object]:
    """Load the deployment-identity helpers from the real script, without Modal."""
    import ast

    source = Path("scripts/modal_pipeline.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    names = {"_deployment_identity_record", "deployment_identity", "require_carried_identity"}
    functions = [
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions} == names
    for node in functions:
        node.decorator_list = []
    tree = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *functions,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(tree)
    namespace: dict[str, object] = {
        "Any": object,
        "APP_NAME": "clipper-pipeline",
        "DEPLOYED_GIT_SHA": "a" * 40,
        "DEPLOYMENT_RUN_ID": "1234",
        "DEPLOYMENT_ATTEMPT": "1",
    }
    exec(compile(tree, "scripts/modal_pipeline.py", "exec"), namespace)  # noqa: S102
    return namespace


def test_the_pipeline_identity_check_needs_every_field_established() -> None:
    """FP-07: a field absent on both sides is not a match."""
    namespace = _pipeline_identity_functions()
    require = namespace["require_carried_identity"]
    good = {
        "app": "clipper-pipeline",
        "deployed_git_sha": "a" * 40,
        "deployment_run_id": "1234",
        "deployment_attempt": "1",
    }
    require({"deployment_identity": good})  # the matching identity is accepted

    import pytest

    for field in ("app", "deployed_git_sha", "deployment_run_id", "deployment_attempt"):
        empty = dict(good, **{field: ""})
        with pytest.raises(RuntimeError, match="carries no"):
            require({"deployment_identity": empty})
        missing = {k: v for k, v in good.items() if k != field}
        with pytest.raises(RuntimeError, match="carries no"):
            require({"deployment_identity": missing})
    with pytest.raises(RuntimeError, match="carries no deployment identity"):
        require({})
    with pytest.raises(RuntimeError, match="different run"):
        require({"deployment_identity": dict(good, deployment_run_id="9999")})


def test_the_deployment_smoke_states_the_deployment_it_verifies() -> None:
    """FP-07: the smoke constructs the model class, which now refuses without one."""
    workflow = Path(".github/workflows/modal-workers-deploy.yml").read_text(encoding="utf-8")

    assert ")(deployment_identity=json.dumps(identity, sort_keys=True))" in workflow
    assert '"deployed_git_sha": os.environ["CLIPPER_DEPLOYED_GIT_SHA"].strip().lower()' in workflow
    assert '"deployment_run_id": os.environ["CLIPPER_DEPLOYMENT_RUN_ID"].strip()' in workflow
    # no bare construction of a model class that would refuse at container start
    assert '"EditorialModel"\n          )()' not in workflow


def test_the_identity_a_check_compares_against_is_read_locally() -> None:
    """FP-53: asking another container what deployment this is would be answerable by it."""
    for path in ("scripts/modal_open_models.py", "scripts/modal_pipeline.py"):
        source = Path(path).read_text(encoding="utf-8")
        assert "def _deployment_identity_record() -> dict[str, Any]:" in source, path
        check = source.split("def require_carried_identity(", 1)[1].split("\ndef ", 1)[0]
        assert "live = _deployment_identity_record()" in check, path
        # the decorated remote function is not what a local check compares against
        assert "live = deployment_identity()" not in check, path


def test_the_workflow_validator_itself_enforces_the_ceiling(tmp_path: Path) -> None:
    """FP-46: the enforcement is proved by running the workflow's own text."""
    import json as _json
    import textwrap

    workflow = _workflow()
    start = workflow.index("          usage_records = []")
    end = workflow.index('          review_root = Path("hilp-review")', start)
    fragment = textwrap.dedent(workflow[start:end])

    request = tmp_path / "acceptance" / "production-run-request.json"
    request.parent.mkdir(parents=True, exist_ok=True)
    request.write_text(
        _json.dumps({"max_gpu_seconds": 100.0, "max_estimated_usd": 5.0}), encoding="utf-8"
    )

    def run(records: list[dict[str, object]], *, mode: str = "resume") -> None:
        namespace: dict[str, object] = {
            "math": __import__("math"),
            "json": _json,
            "os": __import__("os"),
            "Path": Path,
            "metadata": {"usage": records},
        }
        namespace["os"].environ["CLIPPER_EXECUTION_MODE"] = mode
        exec(compile(fragment, "production-pipeline.yml", "exec"), namespace)  # noqa: S102

    monkeypatched = Path.cwd()
    try:
        import os

        os.chdir(tmp_path)
        # at the ceiling: accepted
        run(
            [
                {
                    "provider": "modal",
                    "gpu_seconds": 100.0,
                    "estimated_cost_usd": 5.0,
                    "duration_seconds": 1.0,
                }
            ]
        )
        # over the GPU ceiling: refused
        with pytest.raises(RuntimeError, match="GPU budget exceeded"):
            run(
                [
                    {
                        "provider": "modal",
                        "gpu_seconds": 100.5,
                        "estimated_cost_usd": 1.0,
                        "duration_seconds": 1.0,
                    }
                ]
            )
        # over the cost ceiling: refused
        with pytest.raises(RuntimeError, match="estimated cost budget exceeded"):
            run(
                [
                    {
                        "provider": "modal",
                        "gpu_seconds": 1.0,
                        "estimated_cost_usd": 5.5,
                        "duration_seconds": 1.0,
                    }
                ]
            )
        # a record that is not finite: refused before aggregation
        with pytest.raises(RuntimeError, match="not a finite number"):
            run(
                [
                    {
                        "provider": "modal",
                        "gpu_seconds": float("nan"),
                        "estimated_cost_usd": 1.0,
                        "duration_seconds": 1.0,
                    }
                ]
            )
        # a negative record: refused before aggregation
        with pytest.raises(RuntimeError, match="is negative"):
            run(
                [
                    {
                        "provider": "modal",
                        "gpu_seconds": -1.0,
                        "estimated_cost_usd": 1.0,
                        "duration_seconds": 1.0,
                    }
                ]
            )
        # a record that looks like usage but is missing a field: refused, not skipped
        with pytest.raises(RuntimeError, match="usage record is missing"):
            run(
                [
                    {
                        "provider": "modal",
                        "gpu_seconds": 1.0,
                        "estimated_cost_usd": 1.0,
                    }
                ]
            )
        # a boolean standing in for a number: refused, because bool is an int subclass
        with pytest.raises(RuntimeError, match="not a finite number"):
            run(
                [
                    {
                        "provider": "modal",
                        "gpu_seconds": True,
                        "estimated_cost_usd": 1.0,
                        "duration_seconds": 1.0,
                    }
                ]
            )
        # text standing in for a number: not collected, so no record and no passing total
        with pytest.raises(RuntimeError, match="fresh inference persisted no current-model usage"):
            run(
                [
                    {
                        "provider": "modal",
                        "gpu_seconds": "1.0",
                        "estimated_cost_usd": 1.0,
                        "duration_seconds": 1.0,
                    }
                ],
                mode="fresh-inference",
            )
    finally:
        import os

        os.chdir(monkeypatched)


def test_the_acquisition_carries_the_same_identity() -> None:
    """FP-53: every resolution of the application re-establishes its identity."""
    watchdog = _watchdog()
    pipeline = Path("scripts/modal_pipeline.py").read_text(encoding="utf-8")
    execution = Path("src/clipper/modal_execution.py").read_text(encoding="utf-8")

    assert "deployment_identity=_carried_deployment_identity()" in watchdog
    assert 'payload["deployment_identity"] = deployment_identity' in execution
    # The acquisition function checks it before it does any work.
    acquire = pipeline.index("def acquire_source(")
    body = pipeline[acquire : acquire + 600]
    assert "require_carried_identity(payload)" in body
