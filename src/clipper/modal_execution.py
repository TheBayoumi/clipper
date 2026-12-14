from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import logging
import math
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from .brief import load_brief, load_explicit_targets
from .deployment_identity import require_matching_identity
from .models import VideoCandidate
from .rights import assert_campaign_authorized, assert_video_allowed

LOGGER = logging.getLogger("clipper")
DEFAULT_MODEL_APP = "clipper-open-editor"
DEFAULT_PIPELINE_APP = "clipper-production-pipeline"
DEFAULT_ARTIFACT_VOLUME = "clipper-production-artifacts"
_REQUIRED_MODEL_FUNCTIONS = (
    "transcribe",
    "align",
    "diarize",
    "editorial_schema_smoke",
    "hf_access_smoke",
    "deployment_identity",
)
_REQUIRED_MODEL_CLASSES = ("EditorialModel", "VisionModel", "VisionModelLarge")
_REQUIRED_PIPELINE_FUNCTIONS = ("acquire_source", "run_full_cycle", "deployment_identity")
_MODAL_ROOT_GPU_COUNT = 2.0
_MODAL_ROOT_ESTIMATED_USD_PER_SECOND = 0.000444
# Conservative 4-GiB CPU acquisition rate, including the highest configured
# regional premium. GPU cost is zero because acquire_source has no GPU request.
_MODAL_ACQUISITION_ESTIMATED_USD_PER_SECOND = 0.000019
_CONTROL_PLANE_ATTEMPTS = 3
_DEPLOY_ATTEMPTS = 3
_RETRY_DELAYS_SECONDS = (2.0, 5.0)
_CANCEL_CONFIRM_TERMINAL_MODAL_ERRORS = frozenset(
    {
        "DeserializationError",
        "ExecutionError",
        "FunctionTimeoutError",
        "InputCancellation",
        "InternalFailure",
        "OutputExpiredError",
        "RemoteError",
    }
)
_CANCEL_CONFIRM_UNCONFIRMED_MODAL_ERRORS = frozenset(
    {
        "AuthError",
        "ClientClosed",
        "ConflictError",
        "ConnectionError",
        "DataLossError",
        "InternalError",
        "InvalidError",
        "NotFoundError",
        "PermissionDeniedError",
        "RequestSizeError",
        "ResourceExhaustedError",
        "ServiceError",
        "UnimplementedError",
        "VersionError",
    }
)


def _exception_class_names(exc: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(exc).__mro__}


def _is_modal_not_found(exc: BaseException) -> bool:
    return "NotFoundError" in _exception_class_names(exc)


def _is_retryable_modal_control_plane_error(exc: BaseException) -> bool:
    names = _exception_class_names(exc)
    return bool(names & {"ServiceError", "InternalFailure", "TimeoutError"})


def _retry_delay(attempt: int) -> float:
    index = max(0, min(attempt - 1, len(_RETRY_DELAYS_SECONDS) - 1))
    return _RETRY_DELAYS_SECONDS[index]


def _cancel_confirmation_seconds() -> float:
    timeout = float(os.getenv("CLIPPER_MODAL_CANCEL_CONFIRM_SECONDS", "30"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Modal cancellation confirmation timeout must be finite and positive")
    return timeout


def _cancellation_confirmation_is_terminal(exc: BaseException) -> bool:
    names = _exception_class_names(exc)
    if names & _CANCEL_CONFIRM_TERMINAL_MODAL_ERRORS:
        return True
    if names & _CANCEL_CONFIRM_UNCONFIRMED_MODAL_ERRORS:
        return False
    return False


def _hydrate_named_handle(app_name: str, handle_name: str, *, kind: str) -> Any:
    """Hydrate a deployed Modal Function or Cls with bounded control-plane retries."""
    modal = importlib.import_module("modal")
    namespace = modal.Function if kind == "function" else modal.Cls
    for attempt in range(1, _CONTROL_PLANE_ATTEMPTS + 1):
        handle = namespace.from_name(app_name, handle_name)
        try:
            handle.hydrate()
        except Exception as exc:
            if _is_retryable_modal_control_plane_error(exc) and attempt < _CONTROL_PLANE_ATTEMPTS:
                delay = _retry_delay(attempt)
                LOGGER.warning(
                    "Modal control-plane request failed while hydrating %s %s/%s "
                    "(%s: %s); retrying in %.1fs (%d/%d)",
                    kind,
                    app_name,
                    handle_name,
                    type(exc).__name__,
                    str(exc),
                    delay,
                    attempt + 1,
                    _CONTROL_PLANE_ATTEMPTS,
                )
                time.sleep(delay)
                continue
            raise
        return handle
    raise RuntimeError(f"failed to hydrate Modal {kind} {app_name}/{handle_name}")


def _function(app_name: str, function_name: str) -> Any:
    return _hydrate_named_handle(app_name, function_name, kind="function")


def _class(app_name: str, class_name: str) -> Any:
    return _hydrate_named_handle(app_name, class_name, kind="class")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _repo_script(name: str) -> Path:
    return _repo_root() / "scripts" / name


def _local_git_sha() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=_repo_root(),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    sha = completed.stdout.strip().lower()
    if len(sha) != 40 or any(character not in "0123456789abcdef" for character in sha):
        raise RuntimeError(f"local checkout did not resolve to a full git SHA: {sha!r}")
    return sha


def _validated_source_sha(value: object, *, origin: str) -> str:
    sha = str(value or "").strip().lower()
    if len(sha) != 40 or any(character not in "0123456789abcdef" for character in sha):
        raise RuntimeError(f"{origin} did not provide a full immutable source SHA: {sha!r}")
    return sha


def _embedded_source_sha() -> str | None:
    candidates: list[tuple[str, str]] = []
    environment_sha = os.getenv("CLIPPER_SOURCE_SHA", "").strip()
    if environment_sha:
        candidates.append(
            (
                "CLIPPER_SOURCE_SHA",
                _validated_source_sha(environment_sha, origin="CLIPPER_SOURCE_SHA"),
            )
        )
    embedded_path = _repo_root() / ".clipper-source-sha"
    if embedded_path.is_file():
        candidates.append(
            (
                str(embedded_path),
                _validated_source_sha(
                    embedded_path.read_text(encoding="utf-8"), origin=str(embedded_path)
                ),
            )
        )
    if not candidates:
        return None
    values = {value for _origin, value in candidates}
    if len(values) != 1:
        raise RuntimeError(f"embedded source SHA evidence disagrees: {candidates!r}")
    return candidates[0][1]


def _runtime_source_sha() -> str:
    embedded = _embedded_source_sha()
    try:
        checkout = _local_git_sha()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        if embedded is not None:
            return embedded
        raise RuntimeError(
            "runtime source SHA is unavailable: no embedded image SHA and no Git checkout"
        ) from exc
    if embedded is not None and embedded != checkout:
        raise RuntimeError(f"runtime source SHA mismatch: embedded={embedded} checkout={checkout}")
    return checkout


def _verify_deployed_runtime_sha(*, model_app: str, pipeline_app: str) -> str:
    expected = _runtime_source_sha()
    for label, app_name in (("model", model_app), ("pipeline", pipeline_app)):
        identity = _function(app_name, "deployment_identity").remote()
        if not isinstance(identity, dict):
            raise RuntimeError(f"{label} deployment identity is not an object: {identity!r}")
        deployed = str(identity.get("deployed_git_sha") or "").strip().lower()
        if deployed != expected:
            raise RuntimeError(
                f"{label} deployed SHA mismatch: expected={expected} "
                f"deployed={deployed or '<missing>'}"
            )
    return expected


def _authenticated_deployment_identities(
    *, model_app: str, pipeline_app: str
) -> dict[str, dict[str, str]]:
    """The identity records the live applications answer with, checked for completeness.

    FP-07: these are what execution carries. A record missing a field is refused
    here rather than travelling as a partial identity that compares equal to
    another partial one.
    """
    identities: dict[str, dict[str, str]] = {}
    for label, app_name in (("model", model_app), ("pipeline", pipeline_app)):
        record = _function(app_name, "deployment_identity").remote()
        if not isinstance(record, dict):
            raise RuntimeError(f"{label} deployment identity is not an object: {record!r}")
        for field in ("app", "deployed_git_sha", "deployment_run_id"):
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise RuntimeError(f"{label} deployment identity carries no {field}")
        identities[label] = {str(k): str(v) for k, v in record.items()}
    return identities


def _authenticated_deployment_identities(
    *, model_app: str, pipeline_app: str
) -> dict[str, dict[str, str]]:
    """The identity records the live applications answer with, checked for completeness.

    FP-07: these are what execution carries. A record missing a field is refused
    here rather than travelling as a partial identity that compares equal to
    another partial one.
    """
    identities: dict[str, dict[str, str]] = {}
    for label, app_name in (("model", model_app), ("pipeline", pipeline_app)):
        record = _function(app_name, "deployment_identity").remote()
        if not isinstance(record, dict):
            raise RuntimeError(f"{label} deployment identity is not an object: {record!r}")
        for field in ("app", "deployed_git_sha", "deployment_run_id"):
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise RuntimeError(f"{label} deployment identity carries no {field}")
        identities[label] = {str(k): str(v) for k, v in record.items()}
    return identities


class ProductionCallNotTerminated(RuntimeError):
    """Cancellation could not be confirmed for an exact spawned Modal call."""

    def __init__(self, call_id: str, errors: list[str]) -> None:
        self.call_id = call_id
        self.errors = tuple(errors)
        detail = "; ".join(errors) if errors else "no cancellation acknowledgement"
        super().__init__(
            "Modal production call remained nonterminal after bounded cancellation: "
            f"call_id={call_id or '<unknown>'} errors={detail}"
        )


class ProductionCallSubmissionFailed(RuntimeError):
    """Input submission failed after an exact recoverable Modal call ID was allocated."""

    def __init__(self, call_id: str, error_type: str, error: str) -> None:
        self.call_id = call_id
        self.error_type = error_type
        self.error = error
        super().__init__(
            "Modal producer input submission failed after recoverable call allocation: "
            f"call_id={call_id} error_type={error_type} error={error}"
        )


class UsageCeilingExceeded(RuntimeError):
    """A run spent past one of the ceilings the committed request declares."""


class _UsageLedger:
    """Records GPU seconds and estimated cost, and stops a run that passes its ceilings.

    FP-42: a ceiling checked only at the verdict lets an active run keep spending
    until it finishes. With ceilings attached, every charge is checked, so the run
    stops as it crosses one rather than afterwards.
    """

    gpu_seconds: float = 0.0
    estimated_usd: float = 0.0

    def __init__(self, ceilings: Any | None = None) -> None:
        self.ceilings = ceilings

    @staticmethod
    def _rate(value: float, *, name: str) -> float:
        resolved = float(value)
        if not math.isfinite(resolved) or resolved < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
        return resolved

    def charge(
        self, elapsed_seconds: float, *, gpu_count: float, estimated_usd_per_second: float
    ) -> None:
        elapsed = max(0.0, float(elapsed_seconds))
        self.gpu_seconds += elapsed * self._rate(gpu_count, name="gpu_count")
        self.estimated_usd += elapsed * self._rate(
            estimated_usd_per_second, name="estimated_usd_per_second"
        )
        ceilings = getattr(self, "ceilings", None)
        if ceilings is not None:
            broken = ceilings.exceeded_by(self.gpu_seconds, self.estimated_usd)
            if broken:
                raise UsageCeilingExceeded(
                    "the run passed the committed request's "
                    f"{', '.join(broken)} during execution: "
                    f"gpu_seconds={self.gpu_seconds:.3f} estimated_usd={self.estimated_usd:.2f}"
                )
        ceilings = getattr(self, "ceilings", None)
        if ceilings is not None:
            broken = ceilings.exceeded_by(self.gpu_seconds, self.estimated_usd)
            if broken:
                raise UsageCeilingExceeded(
                    "the run passed the committed request's "
                    f"{', '.join(broken)} during execution: "
                    f"gpu_seconds={self.gpu_seconds:.3f} estimated_usd={self.estimated_usd:.2f}"
                )

    def to_dict(self) -> dict[str, float]:
        return {"gpu_seconds": self.gpu_seconds, "estimated_usd": self.estimated_usd}


def _cancel_remote_call(call: Any, *, charge: Any | None = None) -> None:
    """Cancel one exact Modal call and return only after terminal state is confirmed.

    FP-34: the producer can still be running while cancellation is confirmed, so that
    period is charged too. A ceiling crossing there must not replace the termination
    outcome, so the charge is suppressed and the cancellation result stands.
    """
    call_id = str(getattr(call, "object_id", "") or getattr(call, "id", "") or "")
    errors: list[str] = []
    requested = False
    for attempt in range(1, _CONTROL_PLANE_ATTEMPTS + 1):
        try:
            call.cancel(terminate_containers=False)
        except Exception as exc:
            errors.append(f"cancel {type(exc).__name__}: {exc}")
            if attempt < _CONTROL_PLANE_ATTEMPTS:
                time.sleep(_retry_delay(attempt))
                continue
            raise ProductionCallNotTerminated(call_id, errors) from exc
        requested = True
        break
    if not requested:
        raise ProductionCallNotTerminated(call_id, errors)

    confirmation_seconds = _cancel_confirmation_seconds()
    confirmation_started = time.monotonic()
    try:
        call.get(timeout=confirmation_seconds)
    except TimeoutError as exc:
        errors.append(f"terminal confirmation timed out after {confirmation_seconds:.3f}s")
        raise ProductionCallNotTerminated(call_id, errors) from exc
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
            raise
        if not _cancellation_confirmation_is_terminal(exc):
            errors.append(f"confirmation {type(exc).__name__}: {exc}")
            raise ProductionCallNotTerminated(call_id, errors) from exc
    finally:
        if charge is not None:
            # the producer may have been alive for the whole confirmation window
            with contextlib.suppress(UsageCeilingExceeded):
                charge(max(0.0, time.monotonic() - confirmation_started))


def _spawn_recoverable_modal_call(
    function: Any,
    request: dict[str, Any],
    *,
    budget: _UsageLedger,
    gpu_count: float,
    estimated_usd_per_second: float,
) -> tuple[Any, float, RuntimeError | None]:
    """Allocate a Modal call ID before attaching the producer input.

    FunctionMap is intentionally issued with zero pipelined inputs. A failed or lost
    FunctionMap response therefore cannot have started producer work. Once the exact
    function_call_id is known, a recoverable FunctionCall handle is created locally,
    the budget clock starts, and only then is FunctionPutInputs allowed to submit work.
    """
    modal = importlib.import_module("modal")
    async_utils = importlib.import_module("modal._utils.async_utils")
    function_utils = importlib.import_module("modal._utils.function_utils")
    api_pb2 = importlib.import_module("modal_proto.api_pb2")
    synchronizer = async_utils.synchronizer
    internal_function = synchronizer._translate_in(function)

    async def allocate_call() -> tuple[str, str]:
        await internal_function.hydrate()
        function_id = str(internal_function.object_id)
        response = await internal_function.client.stub.FunctionMap(
            api_pb2.FunctionMapRequest(
                function_id=function_id,
                parent_input_id="",
                function_call_type=api_pb2.FUNCTION_CALL_TYPE_UNARY,
                function_call_invocation_type=api_pb2.FUNCTION_CALL_INVOCATION_TYPE_ASYNC,
            )
        )
        call_id = str(response.function_call_id or "")
        if not call_id:
            raise RuntimeError("Modal FunctionMap did not allocate a recoverable function_call_id")
        if response.pipelined_inputs:
            raise RuntimeError(
                "Modal FunctionMap unexpectedly attached producer inputs during call allocation"
            )
        return function_id, call_id

    allocate = synchronizer.create_blocking(allocate_call)
    function_id, call_id = allocate()
    call = modal.FunctionCall.from_id(call_id)

    async def serialize_input() -> Any:
        return await function_utils._create_input(
            (request,),
            {},
            internal_function.client.stub,
            function=internal_function,
            function_call_invocation_type=api_pb2.FUNCTION_CALL_INVOCATION_TYPE_ASYNC,
        )

    serialization_started = time.monotonic()
    serialize = synchronizer.create_blocking(serialize_input)
    try:
        item = serialize()
    except Exception as exc:
        elapsed = max(0.0, time.monotonic() - serialization_started)
        budget.charge(
            elapsed,
            gpu_count=gpu_count,
            estimated_usd_per_second=estimated_usd_per_second,
        )
        return (
            call,
            time.monotonic(),
            ProductionCallSubmissionFailed(
                call_id,
                type(exc).__name__,
                str(exc)[-2000:],
            ),
        )

    elapsed = max(0.0, time.monotonic() - serialization_started)
    budget.charge(
        elapsed,
        gpu_count=gpu_count,
        estimated_usd_per_second=estimated_usd_per_second,
    )
    started = time.monotonic()

    async def submit_input() -> None:
        nonlocal started
        attachment_boundary = time.monotonic()
        budget.charge(
            max(0.0, attachment_boundary - started),
            gpu_count=gpu_count,
            estimated_usd_per_second=estimated_usd_per_second,
        )
        started = attachment_boundary
        response = await internal_function.client.stub.FunctionPutInputs(
            api_pb2.FunctionPutInputsRequest(
                function_id=function_id,
                function_call_id=call_id,
                inputs=[item],
            )
        )
        if len(response.inputs) != 1:
            raise RuntimeError(
                "Modal FunctionPutInputs did not acknowledge exactly one producer input"
            )

    submit = synchronizer.create_blocking(submit_input)
    try:
        submit()
    except Exception as exc:
        return (
            call,
            started,
            ProductionCallSubmissionFailed(
                call_id,
                type(exc).__name__,
                str(exc)[-2000:],
            ),
        )
    return call, started, None


def _invoke_remote_tracked(
    function: Any,
    request: dict[str, Any],
    *,
    budget: _UsageLedger | None = None,
    gpu_count: float = _MODAL_ROOT_GPU_COUNT,
    estimated_usd_per_second: float = _MODAL_ROOT_ESTIMATED_USD_PER_SECOND,
) -> object:
    if budget is None:
        budget = _UsageLedger()
    poll_seconds = float(os.getenv("CLIPPER_MODAL_SPY_POLL_SECONDS", "5"))
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("CLIPPER_MODAL_SPY_POLL_SECONDS must be finite and positive")
    # FP-42: the poll loop retried timeouts for ever, and it charged nothing while
    # waiting. Both are bounded here: in-flight time is charged on every timeout,
    # and the retries stop at a ceiling instead of running until the wall clock
    # ends the job.
    max_poll_seconds = float(os.getenv("CLIPPER_MODAL_SPY_MAX_POLL_SECONDS", "21600"))
    if not math.isfinite(max_poll_seconds) or max_poll_seconds <= 0:
        raise ValueError("CLIPPER_MODAL_SPY_MAX_POLL_SECONDS must be finite and positive")
    # FP-42: the poll loop retried timeouts for ever, and it charged nothing while
    # waiting. Both are bounded here: in-flight time is charged on every timeout,
    # and the retries stop at a ceiling instead of running until the wall clock
    # ends the job.
    max_poll_seconds = float(os.getenv("CLIPPER_MODAL_SPY_MAX_POLL_SECONDS", "21600"))
    if not math.isfinite(max_poll_seconds) or max_poll_seconds <= 0:
        raise ValueError("CLIPPER_MODAL_SPY_MAX_POLL_SECONDS must be finite and positive")
    budget._rate(gpu_count, name="gpu_count")
    budget._rate(estimated_usd_per_second, name="estimated_usd_per_second")
    call, started, submission_error = _spawn_recoverable_modal_call(
        function,
        request,
        budget=budget,
        gpu_count=gpu_count,
        estimated_usd_per_second=estimated_usd_per_second,
    )
    terminal_result = False
    charged_elapsed_seconds = 0.0

    def charge_cancel_period(seconds: float) -> None:
        """Charge the time the producer spent alive while cancellation was confirmed."""
        nonlocal charged_elapsed_seconds
        delta = max(0.0, seconds)
        if delta <= 0:
            return
        budget.charge(delta, gpu_count=gpu_count, estimated_usd_per_second=estimated_usd_per_second)
        charged_elapsed_seconds += delta

    def charge_elapsed() -> None:
        nonlocal charged_elapsed_seconds
        elapsed = max(0.0, time.monotonic() - started)
        delta = max(0.0, elapsed - charged_elapsed_seconds)
        if delta <= 0:
            return
        budget.charge(
            delta,
            gpu_count=gpu_count,
            estimated_usd_per_second=estimated_usd_per_second,
        )
        charged_elapsed_seconds = elapsed

    try:
        if submission_error is not None:
            raise submission_error
        call.hydrate()
        while True:
            try:
                result = call.get(timeout=poll_seconds)
            except TimeoutError:
                charge_elapsed()
                if time.monotonic() - started > max_poll_seconds:
                    raise ProductionCallNotTerminated(
                        "",
                        [
                            "the remote call did not return within "
                            f"{max_poll_seconds:.0f}s of polling; its terminal state is unproven"
                        ],
                    ) from None
                continue
            terminal_result = True
            charge_elapsed()
            return result
    finally:
        if not terminal_result:
            try:
                _cancel_remote_call(call, charge=charge_cancel_period)
            finally:
                # FP-42 with FP-33: once the run is already stopping, a further
                # ceiling charge must not replace the termination outcome. If the
                # cancel could not be confirmed, that is what the caller must see.
                with contextlib.suppress(UsageCeilingExceeded):
                    charge_elapsed()


def _deploy(script: Path) -> None:
    executable = shutil.which("modal")
    if executable is None:
        raise RuntimeError("Modal CLI is required to deploy a missing production runtime")
    if not script.is_file():
        raise RuntimeError(
            f"Modal runtime is not deployed and deployment source is unavailable: {script}"
        )
    command = [executable, "deploy", str(script)]
    deploy_env = os.environ.copy()
    deploy_env["CLIPPER_DEPLOYED_GIT_SHA"] = _local_git_sha()
    for attempt in range(1, _DEPLOY_ATTEMPTS + 1):
        LOGGER.info(
            "deploying missing Modal runtime from %s (attempt %d/%d)",
            script,
            attempt,
            _DEPLOY_ATTEMPTS,
        )
        try:
            subprocess.run(
                command,
                check=True,
                timeout=1800,
                cwd=_repo_root(),
                env=deploy_env,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            if attempt >= _DEPLOY_ATTEMPTS:
                raise
            delay = _retry_delay(attempt)
            LOGGER.warning(
                "Modal deployment command failed (%s); retrying in %.1fs (%d/%d)",
                type(exc).__name__,
                delay,
                attempt + 1,
                _DEPLOY_ATTEMPTS,
            )
            time.sleep(delay)
            continue
        return


def _hydrate_required(
    app_name: str,
    functions: tuple[str, ...],
    classes: tuple[str, ...] = (),
) -> None:
    for kind, names, resolver in (
        ("function", functions, _function),
        ("class", classes, _class),
    ):
        for handle_name in names:
            try:
                resolver(app_name, handle_name)
            except Exception as exc:
                raise RuntimeError(
                    f"required Modal {kind} {app_name}/{handle_name} is unavailable after "
                    f"runtime repair ({type(exc).__name__}: {exc})"
                ) from exc


def _ensure_deployed_runtime(
    *,
    app_name: str,
    functions: tuple[str, ...],
    classes: tuple[str, ...] = (),
    deployment_script: str,
) -> None:
    missing_handle: str | None = None
    for kind, names, resolver in (
        ("function", functions, _function),
        ("class", classes, _class),
    ):
        for handle_name in names:
            try:
                resolver(app_name, handle_name)
            except Exception as exc:
                if _is_modal_not_found(exc):
                    missing_handle = f"{kind}:{handle_name}"
                    break
                raise RuntimeError(
                    "Modal control-plane validation failed while checking "
                    f"{kind} {app_name}/{handle_name} ({type(exc).__name__}: {exc}); "
                    "refusing to misclassify this as a missing deployment"
                ) from exc
        if missing_handle is not None:
            break
    if missing_handle is None:
        LOGGER.info("attached to deployed Modal runtime %s", app_name)
        return
    LOGGER.info(
        "Modal runtime %s/%s is not deployed; repairing from local checkout",
        app_name,
        missing_handle,
    )
    _deploy(_repo_script(deployment_script))
    _hydrate_required(app_name, functions, classes)


def _validate_model_access(app_name: str) -> None:
    smoke = _function(app_name, "hf_access_smoke")
    try:
        result = smoke.remote()
    except Exception as exc:
        raise RuntimeError(
            "Modal Hugging Face access preflight failed for "
            f"{app_name}/hf_access_smoke ({type(exc).__name__}: {exc})"
        ) from exc
    if not isinstance(result, dict) or result.get("ok") is not True:
        raise RuntimeError(
            f"Modal Hugging Face access preflight returned an invalid result: {result!r}"
        )
    LOGGER.info(
        "Modal Hugging Face access verified for %s at revision %s",
        result.get("model_id", "pyannote/speaker-diarization-community-1"),
        result.get("revision", "unknown"),
    )


def ensure_modal_runtime() -> None:
    """Attach to deployed runtimes; redeploy only genuinely missing functions."""
    model_app = os.getenv("CLIPPER_MODAL_APP", DEFAULT_MODEL_APP)
    pipeline_app = os.getenv("CLIPPER_MODAL_PIPELINE_APP", DEFAULT_PIPELINE_APP)
    _ensure_deployed_runtime(
        app_name=model_app,
        functions=_REQUIRED_MODEL_FUNCTIONS,
        classes=_REQUIRED_MODEL_CLASSES,
        deployment_script="modal_open_models.py",
    )
    _ensure_deployed_runtime(
        app_name=pipeline_app,
        functions=_REQUIRED_PIPELINE_FUNCTIONS,
        deployment_script="modal_pipeline.py",
    )
    _validate_model_access(model_app)


def _explicit_candidates(brief_path: Path) -> list[VideoCandidate]:
    """Resolve exactly the campaign's explicit targets; production never performs discovery."""
    brief = load_brief(brief_path)
    specs = load_explicit_targets(brief_path)
    candidates = [
        VideoCandidate(
            video_id=spec.video_id,
            title=f"{brief.title} explicit target",
            channel_id=spec.channel_id,
            channel_title="Authorized explicit target",
            url=spec.url,
        )
        for spec in specs
    ]
    for candidate in candidates:
        assert_video_allowed(brief, candidate)
    return candidates


def _acquire_remote_source(
    function: Any,
    candidate: VideoCandidate,
    *,
    expected_git_sha: str,
    budget: _UsageLedger | None = None,
    attempt_evidence: list[dict[str, object]] | None = None,
    execution_id: str | None = None,
    deployment_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if len(expected_git_sha) != 40 or any(
        character not in "0123456789abcdef" for character in expected_git_sha.lower()
    ):
        raise ValueError("source acquisition requires a full expected_git_sha")
    if budget is None:
        budget = _UsageLedger()
    payload: dict[str, Any] = {
        "video_id": candidate.video_id,
        "channel_id": candidate.channel_id,
        "video_url": candidate.url,
        "expected_git_sha": expected_git_sha.lower(),
    }
    if execution_id:
        payload["execution_id"] = execution_id
    if deployment_identity is not None:
        # FP-03, FP-53: the identity the deployment was verified as travels with
        # the request, so the callee can refuse to answer as a different one.
        payload["deployment_identity"] = deployment_identity
    if deployment_identity is not None:
        # FP-03, FP-53: the identity the deployment was verified as travels with
        # the request, so the callee can refuse to answer as a different one.
        payload["deployment_identity"] = deployment_identity
    variants = (
        ("cloud:gcp", "cloud", "gcp"),
        ("cloud:aws", "cloud", "aws"),
        ("cloud:oci", "cloud", "oci"),
        ("region:eu", "region", "eu"),
        ("region:ap", "region", "ap"),
        ("region:sa", "region", "sa"),
        ("region:af", "region", "af"),
        ("default", "default", "auto"),
    )
    failures: list[dict[str, str]] = []

    def record_failure(
        *,
        label: str,
        error_type: str,
        error: object,
        phase: str,
        before_gpu: float,
        before_cost: float,
    ) -> None:
        rendered_error = str(error)[-2000:]
        failures.append(
            {
                "egress": label,
                "error_type": error_type,
                "error": rendered_error,
            }
        )
        if attempt_evidence is not None:
            attempt_evidence.append(
                {
                    "egress": label,
                    "status": "FAIL",
                    "phase": phase,
                    "error_type": error_type,
                    "error": rendered_error,
                    "estimated_usd": budget.estimated_usd - before_cost,
                    "gpu_seconds": budget.gpu_seconds - before_gpu,
                }
            )

    for label, kind, value in variants:
        before_gpu, before_cost = budget.gpu_seconds, budget.estimated_usd
        try:
            if kind == "cloud":
                variant = function.with_options(cloud=value, timeout=1800)
            elif kind == "region":
                variant = function.with_options(region=value, timeout=1800)
            else:
                variant = function.with_options(timeout=1800)
        except Exception as exc:
            record_failure(
                label=label,
                error_type=type(exc).__name__,
                error=exc,
                phase="configuration",
                before_gpu=before_gpu,
                before_cost=before_cost,
            )
            continue

        try:
            result = _invoke_remote_tracked(
                variant,
                payload,
                budget=budget,
                gpu_count=0.0,
                estimated_usd_per_second=_MODAL_ACQUISITION_ESTIMATED_USD_PER_SECOND,
            )
        except ProductionCallNotTerminated as exc:
            if attempt_evidence is not None:
                attempt_evidence.append(
                    {
                        "egress": label,
                        "status": "NONTERMINAL_CALL",
                        "phase": "invoke",
                        "error_type": type(exc).__name__,
                        "error": str(exc)[-2000:],
                        "call_id": exc.call_id,
                        "estimated_usd": budget.estimated_usd - before_cost,
                        "gpu_seconds": budget.gpu_seconds - before_gpu,
                    }
                )
            raise
        except UsageCeilingExceeded:
            # FP-34: a budget refusal is not a failed egress. Trying the next variant
            # would spend again against a budget that is already exhausted.
            raise
        except UsageCeilingExceeded:
            # FP-34: a budget refusal is not a failed egress. Trying the next variant
            # would spend again against a budget that is already exhausted.
            raise
        except ProductionCallSubmissionFailed as exc:
            record_failure(
                label=label,
                error_type=type(exc).__name__,
                error=exc,
                phase="invoke",
                before_gpu=before_gpu,
                before_cost=before_cost,
            )
            continue
        except Exception as exc:
            # FP-33: an unexpected local exception says nothing about the remote
            # call. Moving on to the next egress would treat it as proof that this
            # one is over, so it is escalated as unproven termination instead.
            record_failure(
                label=label,
                error_type=type(exc).__name__,
                error=exc,
                phase="invoke",
                before_gpu=before_gpu,
                before_cost=before_cost,
            )
            raise ProductionCallNotTerminated("", [f"{type(exc).__name__}: {exc}"]) from exc

        if not isinstance(result, dict):
            record_failure(
                label=label,
                error_type="InvalidResponse",
                error=repr(result),
                phase="validation",
                before_gpu=before_gpu,
                before_cost=before_cost,
            )
            continue
        if (
            str(result.get("video_id") or "") != candidate.video_id
            or str(result.get("channel_id") or "") != candidate.channel_id
        ):
            record_failure(
                label=label,
                error_type="SourceIdentityError",
                error=(
                    f"expected={candidate.video_id}/{candidate.channel_id} "
                    f"actual={result.get('video_id')}/{result.get('channel_id')}"
                ),
                phase="validation",
                before_gpu=before_gpu,
                before_cost=before_cost,
            )
            continue
        if deployment_identity is not None:
            # FP-07/T8: the source the acquisition returned has to come from the
            # deployment this run verified, not merely from one that accepted it.
            require_matching_identity(result, deployment_identity, consumer="source acquisition")
        if deployment_identity is not None:
            # FP-07/T8: the source the acquisition returned has to come from the
            # deployment this run verified, not merely from one that accepted it.
            require_matching_identity(result, deployment_identity, consumer="source acquisition")
        if str(result.get("quality_policy")) != "highest_available_no_transcode":
            record_failure(
                label=label,
                error_type="QualityPolicyError",
                error=result.get("quality_policy"),
                phase="validation",
                before_gpu=before_gpu,
                before_cost=before_cost,
            )
            continue
        if attempt_evidence is not None:
            attempt_evidence.append(
                {
                    "egress": label,
                    "status": "PASS",
                    "phase": "complete",
                    "estimated_usd": budget.estimated_usd - before_cost,
                    "gpu_seconds": budget.gpu_seconds - before_gpu,
                }
            )
        LOGGER.info(
            "Modal acquired source %s through %s: %s bytes sha256=%s",
            candidate.video_id,
            label,
            result.get("bytes"),
            result.get("sha256"),
        )
        return result
    raise RuntimeError(
        f"Modal source acquisition failed for {candidate.video_id}: "
        + json.dumps(failures, ensure_ascii=False)
    )


def _materialize_remote_run(*, artifact_root: Path, volume_name: str, remote_run_path: str) -> Path:
    executable = shutil.which("modal")
    if executable is None:
        raise RuntimeError("Modal CLI is required to download final production artifacts")
    run_name = Path(remote_run_path.rstrip("/")).name
    if not run_name:
        raise RuntimeError(f"invalid remote run path: {remote_run_path}")
    artifact_root.mkdir(parents=True, exist_ok=True)
    target = artifact_root / run_name
    if target.exists():
        raise RuntimeError(f"refusing to overwrite existing local run: {target}")

    staging = artifact_root / f"._modal-transfer-{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        modal_env = os.environ.copy()
        modal_env["PYTHONUTF8"] = "1"
        modal_env["PYTHONIOENCODING"] = "utf-8"
        subprocess.run(
            [
                executable,
                "volume",
                "get",
                "--force",
                volume_name,
                remote_run_path,
                str(staging),
            ],
            check=True,
            env=modal_env,
            timeout=7200,
        )
        manifests = list(staging.rglob("manifest.json"))
        if len(manifests) != 1:
            raise RuntimeError(
                f"expected one manifest after Modal artifact download, found {len(manifests)}"
            )
        downloaded_run = manifests[0].parent
        if downloaded_run == staging:
            target.mkdir(parents=True)
            for child in list(staging.iterdir()):
                shutil.move(str(child), target / child.name)
        else:
            shutil.move(str(downloaded_run), target)
        return target
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _load_reviewed_resume_provenance(
    *,
    requested_run_id: str | None,
    brief_path: Path,
    campaign_id: str,
    candidates: list[VideoCandidate],
) -> dict[str, Any] | None:
    requested = str(requested_run_id or "").strip()
    if not requested:
        return None
    registry_path = _repo_root() / "acceptance" / "resume-provenance.json"
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "resume execution is missing a valid reviewed provenance registry"
        ) from exc
    if not isinstance(registry, dict) or registry.get("schema_version") != (
        "clipper-resume-provenance-registry-v1"
    ):
        raise RuntimeError("resume provenance registry schema is unsupported")
    records = registry.get("records")
    if not isinstance(records, dict):
        raise RuntimeError("resume provenance registry records must be an object")
    raw_record = records.get(requested)
    if not isinstance(raw_record, dict):
        raise RuntimeError("resume_from_run_id has no reviewed compatible artifact provenance")
    record = {str(key): value for key, value in raw_record.items()}
    if record.get("schema_version") != "clipper-resume-provenance-v1":
        raise RuntimeError("resume provenance record schema is unsupported")
    if str(record.get("workflow_run_id") or "") != requested:
        raise RuntimeError("resume provenance registry key does not match workflow run ID")
    if str(record.get("campaign_id") or "") != campaign_id:
        raise RuntimeError("resume provenance campaign does not match selected campaign")
    brief_digest = hashlib.sha256(brief_path.read_bytes()).hexdigest()
    if str(record.get("campaign_brief_sha256") or "") != brief_digest:
        raise RuntimeError("resume provenance campaign brief digest does not match")

    artifact_path = str(record.get("artifact_run_path") or "").strip()
    relative = Path(artifact_path.lstrip("/"))
    if (
        not artifact_path.startswith("/")
        or relative.is_absolute()
        or len(relative.parts) != 1
        or relative.parts[0] in {"", ".", ".."}
    ):
        raise RuntimeError("resume artifact path must identify one direct artifact run directory")
    origin_run_id = str(record.get("artifact_origin_workflow_run_id") or "").strip()
    origin_sha = str(record.get("artifact_origin_head_sha") or "").strip().lower()
    if not origin_run_id:
        raise RuntimeError("resume provenance is missing artifact origin workflow run ID")
    if len(origin_sha) != 40 or any(ch not in "0123456789abcdef" for ch in origin_sha):
        raise RuntimeError("resume provenance artifact origin SHA is invalid")
    if str(record.get("cache_root") or "") != "/artifacts/_cache":
        raise RuntimeError("resume provenance cache root is incompatible")

    source_hashes = record.get("source_hashes")
    if not isinstance(source_hashes, dict):
        raise RuntimeError("resume provenance source hashes must be an object")
    normalized_hashes = {str(key): str(value).lower() for key, value in source_hashes.items()}
    candidate_ids = {candidate.video_id for candidate in candidates}
    if set(normalized_hashes) != candidate_ids:
        raise RuntimeError("resume provenance source identities do not match explicit targets")
    if any(
        len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value)
        for value in normalized_hashes.values()
    ):
        raise RuntimeError("resume provenance contains an invalid source hash")
    target_video_id = str(record.get("target_video_id") or "").strip()
    if target_video_id and (len(candidates) != 1 or target_video_id != candidates[0].video_id):
        raise RuntimeError("resume provenance target does not match explicit targets")
    record["source_hashes"] = normalized_hashes
    return record


def _load_ceilings(ceilings_path: Path) -> Any:
    """The validated ceilings the committed request declares. Absent means refuse."""
    from .budgets import Ceilings

    if not ceilings_path.is_file():
        raise RuntimeError("the committed request is absent, so its ceilings cannot be enforced")
    payload = json.loads(ceilings_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("the committed request is not an object")
    missing = [name for name in ("max_gpu_seconds", "max_estimated_usd") if name not in payload]
    if missing:
        raise RuntimeError(
            "the committed request declares no " + ", ".join(missing) + ", so nothing is enforced"
        )
    return Ceilings(
        max_gpu_seconds=float(payload["max_gpu_seconds"]),
        max_estimated_usd=float(payload["max_estimated_usd"]),
    )


def _load_ceilings(ceilings_path: Path) -> Any:
    """The validated ceilings the committed request declares. Absent means refuse."""
    from .budgets import Ceilings

    if not ceilings_path.is_file():
        raise RuntimeError("the committed request is absent, so its ceilings cannot be enforced")
    payload = json.loads(ceilings_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("the committed request is not an object")
    missing = [name for name in ("max_gpu_seconds", "max_estimated_usd") if name not in payload]
    if missing:
        raise RuntimeError(
            "the committed request declares no " + ", ".join(missing) + ", so nothing is enforced"
        )
    return Ceilings(
        max_gpu_seconds=float(payload["max_gpu_seconds"]),
        max_estimated_usd=float(payload["max_estimated_usd"]),
    )


def _enforce_aggregate_ceilings(budget: _UsageLedger, ceilings_path: Path) -> None:
    """FP-34: acquisition and execution usage together must fit the declared ceilings.

    The two share one ledger, so the aggregate is what the run actually spent. A run
    whose total is over either ceiling must fail here, before its verdict is returned,
    and a run that cannot say what its ceilings are must fail rather than pass.
    """
    ceilings = _load_ceilings(ceilings_path)
    broken = ceilings.exceeded_by(budget.gpu_seconds, budget.estimated_usd)
    if broken:
        raise RuntimeError(
            "aggregate usage exceeds the committed request's "
            f"{', '.join(broken)}: gpu_seconds={budget.gpu_seconds:.3f} "
            f"estimated_usd={budget.estimated_usd:.2f}"
        )


def run_modal_pipeline(
    brief_path: Path,
    *,
    artifact_root: Path,
    resume_from_run_id: str | None,
    render: bool,
    fresh_inference: bool,
    ceilings_path: Path = Path("acceptance/production-run-request.json"),
) -> Path:
    """Execute every explicit campaign target inside one content-addressed Modal run."""
    brief = load_brief(brief_path)
    assert_campaign_authorized(brief)
    if fresh_inference and resume_from_run_id is not None:
        raise ValueError("fresh inference cannot be combined with resume_from_run_id")
    candidates = _explicit_candidates(brief_path)
    if not candidates:
        raise RuntimeError("campaign contains no explicit authorized targets")
    resume_provenance = _load_reviewed_resume_provenance(
        requested_run_id=resume_from_run_id,
        brief_path=brief_path,
        campaign_id=brief.campaign_id,
        candidates=candidates,
    )
    ensure_modal_runtime()

    model_app = os.getenv("CLIPPER_MODAL_APP", DEFAULT_MODEL_APP)
    pipeline_app = os.getenv("CLIPPER_MODAL_PIPELINE_APP", DEFAULT_PIPELINE_APP)
    verified_git_sha = _verify_deployed_runtime_sha(
        model_app=model_app,
        pipeline_app=pipeline_app,
    )
    identities = _authenticated_deployment_identities(
        model_app=model_app, pipeline_app=pipeline_app
    )
    execution_id = uuid.uuid4().hex
    # FP-42: the ceilings travel with the ledger, so the run stops as it crosses one
    # rather than only being refused a verdict afterwards.
    budget = _UsageLedger(_load_ceilings(ceilings_path))
    acquire = _function(pipeline_app, "acquire_source")
    runner = _function(pipeline_app, "run_full_cycle")

    sources = [
        _acquire_remote_source(
            acquire,
            candidate,
            expected_git_sha=verified_git_sha,
            budget=budget,
            execution_id=execution_id,
            deployment_identity=identities["pipeline"],
        )
        for candidate in candidates
    ]
    source_payloads = [
        {
            "evidence": evidence,
            "video_id": candidate.video_id,
            "channel_id": candidate.channel_id,
            "canonical_url": candidate.url,
        }
        for candidate, evidence in zip(candidates, sources, strict=True)
    ]
    if resume_provenance is not None:
        expected_hashes = {
            str(key): str(value).lower()
            for key, value in dict(resume_provenance["source_hashes"]).items()
        }
        actual_hashes = {
            candidate.video_id: str(evidence.get("sha256") or "").lower()
            for candidate, evidence in zip(candidates, sources, strict=True)
        }
        if actual_hashes != expected_hashes:
            raise RuntimeError(
                "resume provenance source hashes do not match acquired source masters"
            )
    request = {
        "sources": source_payloads,
        "brief_yaml": brief_path.read_text(encoding="utf-8"),
        "render": render,
        "fresh_inference": fresh_inference,
        "resume_from_run_id": resume_from_run_id,
        "resume_provenance": resume_provenance,
        "git_sha": verified_git_sha,
        "execution_id": execution_id,
        # FP-07: the pipeline checks the identity it is called with, and passes the
        # model identity on to every inference this run makes.
        "deployment_identity": identities["pipeline"],
        "deployment_identities": identities,
    }
    response = _invoke_remote_tracked(
        runner,
        request,
        budget=budget,
    )
    if not isinstance(response, dict):
        raise RuntimeError("Modal production runner returned an invalid response")
    if response.get("execution_id") != execution_id:
        raise RuntimeError(
            "Modal production runner returned a mismatched execution ID: "
            f"{response.get('execution_id')!r}"
        )
    if str(response.get("deployed_git_sha") or "").lower() != verified_git_sha:
        raise RuntimeError(
            "Modal production runner returned a mismatched deployed SHA: "
            f"{response.get('deployed_git_sha')!r}"
        )
    # FP-07/T8: the SHA alone does not say which deployment answered, because a
    # rerun of the same commit keeps it. The answer names the deployment that
    # produced it, and it must be the one this run verified.
    require_matching_identity(response, identities["pipeline"], consumer="production runner")
    # FP-07/T8: the SHA alone does not say which deployment answered, because a
    # rerun of the same commit keeps it. The answer names the deployment that
    # produced it, and it must be the one this run verified.
    require_matching_identity(response, identities["pipeline"], consumer="production runner")
    remote_run_path = str(response.get("run_path") or "")
    volume_name = str(response.get("run_volume") or DEFAULT_ARTIFACT_VOLUME)
    if not remote_run_path:
        raise RuntimeError(f"Modal production runner returned no run path: {response}")
    # FP-34: the aggregate ceiling is checked before the run is materialized, so an
    # over-budget run produces no artifact and no verdict.
    _enforce_aggregate_ceilings(budget, ceilings_path)
    # FP-34: the aggregate ceiling is checked before the run is materialized, so an
    # over-budget run produces no artifact and no verdict.
    _enforce_aggregate_ceilings(budget, ceilings_path)
    return _materialize_remote_run(
        artifact_root=artifact_root,
        volume_name=volume_name,
        remote_run_path=remote_run_path,
    )
