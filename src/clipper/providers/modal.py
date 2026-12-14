from __future__ import annotations

import base64
import importlib
import json
import math
import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from .. import producer_inventory
from ..deployment_identity import require_matching_identity
from .base import EditorialCapacityError, InferenceUsage, ModelIdentity, ProviderResult
from .local import ProviderUnavailable

_EDITORIAL_PRODUCER_LIFECYCLE_ID = uuid.uuid4().hex


class ModalRemoteError(RuntimeError):
    """Structured error returned by a remote Modal inference function."""

    def __init__(
        self,
        *,
        function_name: str,
        error_type: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.function_name = function_name
        self.error_type = error_type
        self.remote_message = message
        self.details = dict(details or {})
        super().__init__(f"Modal {function_name} failed: {error_type}: {message}")


class EditorialInvocation:
    """Authoritative producer-side lifecycle for one editorial Modal attempt."""

    _TERMINAL_STATUSES: ClassVar[frozenset[str]] = frozenset(
        {
            "COMPLETE",
            "CAPACITY_REJECTED",
            "OUTPUT_RETRY",
            "TIMEOUT",
            "ERROR",
        }
    )
    _DETAIL_FIELDS = (
        "input_tokens",
        "context_limit_tokens",
        "available_output_tokens",
        "generation_budget_tokens",
        "runtime_safe_input_tokens",
        "capacity_repartitionable",
        "serialized_request_bytes",
        "output_tokens",
        "generation_deadline_seconds",
        "elapsed_seconds",
        "cache_implementation",
        "late_candidate_parseable",
        "late_candidate_rejected",
        "forced_min_new_tokens",
        "deadline_probe",
    )

    def __init__(
        self,
        *,
        task: str,
        execution_id: str,
        invocation_id: str,
        producer_lifecycle_id: str,
        started: float,
    ) -> None:
        self.task = task
        self.execution_id = execution_id
        self.invocation_id = invocation_id
        self.producer_lifecycle_id = producer_lifecycle_id
        self.started = started
        self.closed = False

    @classmethod
    def start(
        cls,
        *,
        task: str,
        execution_id: str | None = None,
    ) -> EditorialInvocation:
        resolved_execution_id = (
            os.getenv("CLIPPER_EXECUTION_ID", "").strip()
            if execution_id is None
            else execution_id.strip()
        )
        producer_lifecycle_id = (
            os.getenv("CLIPPER_EDITORIAL_PRODUCER_LIFECYCLE_ID", "").strip()
            or _EDITORIAL_PRODUCER_LIFECYCLE_ID
        )
        invocation = cls(
            task=task,
            execution_id=resolved_execution_id,
            invocation_id=uuid.uuid4().hex,
            producer_lifecycle_id=producer_lifecycle_id,
            started=time.monotonic(),
        )
        print(
            json.dumps(
                {
                    "event": "editorial_remote_call_start",
                    "execution_id": invocation.execution_id,
                    "invocation_id": invocation.invocation_id,
                    "producer_lifecycle_id": invocation.producer_lifecycle_id,
                    "task": invocation.task,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return invocation

    def request_fields(self) -> dict[str, str]:
        return {
            "execution_id": self.execution_id,
            "editorial_invocation_id": self.invocation_id,
        }

    def terminal(
        self,
        status: str,
        *,
        error_type: str | None = None,
        reason: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        if status not in self._TERMINAL_STATUSES:
            raise ValueError(f"invalid editorial invocation terminal status: {status}")
        if self.closed:
            raise RuntimeError(
                f"editorial invocation {self.invocation_id} already emitted a terminal event"
            )
        event: dict[str, object] = {
            "event": "editorial_remote_call_terminal",
            "execution_id": self.execution_id,
            "invocation_id": self.invocation_id,
            "producer_lifecycle_id": self.producer_lifecycle_id,
            "task": self.task,
            "status": status,
            "duration_seconds": max(0.0, time.monotonic() - self.started),
        }
        if error_type:
            event["error_type"] = error_type
        if reason:
            event["reason"] = reason
        source = details if isinstance(details, dict) else {}
        for key in self._DETAIL_FIELDS:
            if key in source:
                event[key] = source[key]
        self.closed = True
        print(json.dumps(event, sort_keys=True), flush=True)


def invoke_editorial_capacity_probe(
    remote: Callable[[dict[str, Any]], Any],
    *,
    task: str,
    payload: dict[str, Any],
    expected_git_sha: str,
    execution_id: str | None = None,
) -> dict[str, Any]:
    """Invoke the live capacity probe inside the authoritative producer lifecycle."""

    invocation = EditorialInvocation.start(task=task, execution_id=execution_id)
    request: dict[str, Any] = {
        "task": task,
        "payload": payload,
        "expected_git_sha": expected_git_sha,
        **invocation.request_fields(),
    }
    try:
        response = remote(request)
    except Exception as exc:
        status = "TIMEOUT" if type(exc).__name__ == "FunctionTimeoutError" else "ERROR"
        invocation.terminal(
            status,
            error_type=type(exc).__name__,
            reason="capacity_probe_remote_exception",
        )
        raise

    if not isinstance(response, dict):
        invocation.terminal(
            "ERROR",
            error_type=type(response).__name__,
            reason="capacity_probe_non_object_response",
        )
        raise RuntimeError("EditorialModel.capacity_probe returned a non-object response")

    raw_error = response.get("error")
    if raw_error:
        error = raw_error if isinstance(raw_error, dict) else {}
        details_raw = error.get("details")
        details = dict(details_raw) if isinstance(details_raw, dict) else {}
        application_status = str(
            response.get("application_status") or details.get("application_status") or ""
        )
        status = "CAPACITY_REJECTED" if application_status == "CAPACITY_REJECTED" else "ERROR"
        invocation.terminal(
            status,
            error_type=str(error.get("type") or "RemoteError"),
            reason="capacity_probe_remote_error",
            details=details,
        )
        raise RuntimeError(f"EditorialModel.capacity_probe failed: {raw_error}")

    probe = response.get("value")
    if not isinstance(probe, dict):
        invocation.terminal(
            "ERROR",
            reason="capacity_probe_missing_measurement",
        )
        raise RuntimeError("EditorialModel.capacity_probe did not return measured capacity")

    probe_status = str(probe.get("status") or "")
    if probe_status == "CAPACITY_REJECTED":
        invocation.terminal("CAPACITY_REJECTED", details=probe)
    elif probe_status == "FIT":
        invocation.terminal("COMPLETE", details=probe)
    else:
        invocation.terminal(
            "ERROR",
            reason="capacity_probe_invalid_status",
            details=probe,
        )
        raise RuntimeError(
            f"EditorialModel.capacity_probe returned invalid status: {probe_status!r}"
        )
    return response


def invoke_editorial_deadline_probe(
    remote: Callable[[dict[str, Any]], Any],
    *,
    task: str,
    payload: dict[str, Any],
    expected_git_sha: str,
    execution_id: str | None = None,
) -> dict[str, Any]:
    """Require the acceptance-only generation probe to close as a deadline capacity rejection."""

    invocation = EditorialInvocation.start(task=task, execution_id=execution_id)
    request: dict[str, Any] = {
        "task": task,
        "payload": payload,
        "expected_git_sha": expected_git_sha,
        **invocation.request_fields(),
    }
    try:
        response = remote(request)
    except Exception as exc:
        status = "TIMEOUT" if type(exc).__name__ == "FunctionTimeoutError" else "ERROR"
        invocation.terminal(
            status,
            error_type=type(exc).__name__,
            reason="deadline_probe_remote_exception",
        )
        raise

    if not isinstance(response, dict):
        invocation.terminal(
            "ERROR",
            error_type=type(response).__name__,
            reason="deadline_probe_non_object_response",
        )
        raise RuntimeError("EditorialModel.deadline_probe returned a non-object response")

    raw_error = response.get("error")
    error = raw_error if isinstance(raw_error, dict) else {}
    raw_details = error.get("details")
    details = dict(raw_details) if isinstance(raw_details, dict) else {}
    application_status = str(
        response.get("application_status") or details.get("application_status") or ""
    )
    reason = str(details.get("reason") or "")
    error_type = str(error.get("type") or "")
    if (
        application_status != "CAPACITY_REJECTED"
        or error_type != "EditorialCapacityError"
        or reason != "generation_runtime_deadline"
    ):
        invocation.terminal(
            "ERROR",
            error_type=error_type or type(raw_error).__name__,
            reason="deadline_probe_unexpected_result",
            details=details,
        )
        raise RuntimeError(
            "EditorialModel.deadline_probe did not prove the generation deadline: "
            f"application_status={application_status!r} "
            f"error_type={error_type!r} reason={reason!r}"
        )

    invocation.terminal(
        "CAPACITY_REJECTED",
        error_type=error_type,
        reason=reason,
        details=details,
    )
    return {
        "invocation_id": invocation.invocation_id,
        "terminal_status": "CAPACITY_REJECTED",
        "application_status": application_status,
        "error_type": error_type,
        "details": details,
    }


class ModalJSONProvider:
    def __init__(
        self,
        *,
        app_name: str,
        identity: ModelIdentity,
        function_name: str | None = None,
        class_name: str | None = None,
        method_name: str | None = None,
        class_parameters: dict[str, Any] | None = None,
    ) -> None:
        if (function_name is None) == (class_name is None):
            raise ValueError("Modal provider requires exactly one function_name or class_name")
        if class_name is not None and not method_name:
            raise ValueError("class-backed Modal provider requires method_name")
        self.app_name = app_name
        self.class_name = class_name
        self.method_name = method_name
        self.class_parameters = dict(class_parameters or {})
        self.function_name = function_name or f"{class_name}.{method_name}"
        self.identity = identity
        self._instance_handle: Any | None = None
        # FP-07: the deployment this provider was built for, read once. A later
        # change to the process environment cannot re-point this provider at
        # another execution's deployment.
        self._deployment_identity: dict[str, Any] | None = None

    def _authenticated_deployment_identity(self) -> dict[str, Any]:
        if self._deployment_identity is None:
            model_identity = os.getenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", "").strip()
            if not model_identity:
                raise RuntimeError(
                    "the provider has no authenticated model deployment identity to construct"
                )
            record = json.loads(model_identity)
            if not isinstance(record, dict):
                raise RuntimeError("the authenticated model deployment identity is not a record")
            self._deployment_identity = record
        return self._deployment_identity

    def _resolved_identity(self, response: dict[str, Any]) -> ModelIdentity:
        raw = response.get("model")
        if not isinstance(raw, dict):
            return self.identity
        return ModelIdentity(
            str(raw.get("model_id") or self.identity.model_id),
            str(raw.get("revision") or self.identity.revision),
            self.identity.quantization,
            self.identity.inference_engine,
            self.identity.prompt_version,
            self.identity.schema_version,
        )

    def _response_identity(self, response: dict[str, Any]) -> ModelIdentity:
        return self._resolved_identity(response)

    def _modal(self) -> Any:
        try:
            return importlib.import_module("modal")
        except ImportError as exc:
            raise ProviderUnavailable("install clipper[modal]") from exc

    def _class_instance(self) -> Any:
        if self.class_name is None:
            raise RuntimeError("function-backed provider has no class instance")
        if self._instance_handle is None:
            cls = self._modal().Cls.from_name(self.app_name, self.class_name)
            parameters = dict(self.class_parameters)
            # FP-07: the container checks this before it loads weights, so the
            # identity has to arrive at construction, not with the first call.
            # Assigned, not defaulted: a caller-supplied class parameter must not
            # be able to substitute a different identity for this one.
            parameters["deployment_identity"] = json.dumps(
                self._authenticated_deployment_identity(), sort_keys=True, separators=(",", ":")
            )
            self._instance_handle = cls(**parameters)
        return self._instance_handle

    def _function(self) -> Any:
        if self.class_name is None:
            return self._modal().Function.from_name(self.app_name, self.function_name)
        return getattr(self._class_instance(), str(self.method_name))

    def warm(self) -> dict[str, Any]:
        if self.class_name is None:
            return {}
        ready = getattr(self._class_instance(), "ready", None)
        if ready is None:
            return {}
        response = ready.remote()
        if not isinstance(response, dict):
            raise ValueError("Modal class warmup returned an invalid response")
        self._raise_remote_error(response)
        require_matching_identity(
            response, self._authenticated_deployment_identity(), consumer="warmup"
        )
        self.identity = self._response_identity(response)
        raw_runtime = response.get("runtime")
        return dict(raw_runtime) if isinstance(raw_runtime, dict) else {}

    def _raise_remote_error(self, response: dict[str, Any]) -> None:
        raw_error = response.get("error")
        if not isinstance(raw_error, dict):
            return
        error_type = str(raw_error.get("type") or "RemoteError")
        message = str(raw_error.get("message") or "remote inference failed")
        raw_details = raw_error.get("details")
        details = dict(raw_details) if isinstance(raw_details, dict) else {}
        raise ModalRemoteError(
            function_name=self.function_name,
            error_type=error_type,
            message=message,
            details=details,
        )

    def _prepare_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = dict(payload)
        execution_id = os.getenv("CLIPPER_EXECUTION_ID", "").strip()
        expected_git_sha = (
            os.getenv("CLIPPER_ACCEPTANCE_SHA", "").strip() or os.getenv("GITHUB_SHA", "").strip()
        )
        if execution_id:
            request.setdefault("execution_id", execution_id)
        if expected_git_sha:
            request.setdefault("expected_git_sha", expected_git_sha.lower())
        # FP-07: the model deployment this run authenticated travels with the call,
        # and it is the one this provider was built for rather than whatever the
        # process environment says now.
        request.setdefault("deployment_identity", self._authenticated_deployment_identity())
        return request

    def _result_from_response(self, response: object) -> ProviderResult[dict[str, Any]]:
        if not isinstance(response, dict):
            raise ValueError("Modal provider returned an invalid response")
        self._raise_remote_error(response)
        if not isinstance(response.get("value"), dict):
            raise ValueError("Modal provider returned an invalid response")
        # FP-07/T8: the answer has to come from the deployment this provider was
        # built for, not merely from a worker that accepted the request.
        require_matching_identity(
            response, self._authenticated_deployment_identity(), consumer="model"
        )
        raw_usage = response.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        raw_runtime = response.get("runtime")
        runtime: dict[str, Any] = dict(raw_runtime) if isinstance(raw_runtime, dict) else {}
        peak_by_device = usage.get("peak_vram_mb_by_device")
        if isinstance(peak_by_device, dict):
            runtime["peak_vram_mb_by_device"] = dict(peak_by_device)
        return ProviderResult(
            response["value"],
            self._response_identity(response),
            InferenceUsage(
                provider="modal",
                started_at=str(usage.get("started_at") or "unknown"),
                duration_seconds=float(usage.get("duration_seconds") or 0.0),
                gpu_type=str(usage["gpu_type"]) if usage.get("gpu_type") else None,
                gpu_seconds=float(usage.get("gpu_seconds") or 0.0),
                peak_vram_mb=float(usage["peak_vram_mb"])
                if usage.get("peak_vram_mb") is not None
                else None,
                input_units=int(usage.get("input_units") or 0),
                output_units=int(usage.get("output_units") or 0),
                estimated_cost_usd=float(usage.get("estimated_cost_usd") or 0.0),
                runtime=runtime,
            ),
        )

    def invoke(self, payload: dict[str, Any]) -> ProviderResult[dict[str, Any]]:
        request = self._prepare_request(payload)
        response = self._function().remote(request)
        return self._result_from_response(response)


class ModalEditorialProvider(ModalJSONProvider):
    def _response_identity(self, response: dict[str, Any]) -> ModelIdentity:
        raw = response.get("model")
        if not isinstance(raw, dict):
            raise ValueError("Modal editorial provider returned no model identity")
        observed = ModelIdentity(
            str(raw.get("model_id") or ""),
            str(raw.get("revision") or ""),
            str(raw.get("quantization") or ""),
            str(raw.get("inference_engine") or ""),
            str(raw.get("prompt_version") or ""),
            str(raw.get("schema_version") or ""),
        )
        if observed != self.identity:
            raise ValueError(
                "Modal editorial model identity mismatch: "
                f"expected={self.identity.to_dict()!r} observed={observed.to_dict()!r}"
            )
        return observed

    @staticmethod
    def _is_output_contract_error(exc: ModalRemoteError) -> bool:
        if exc.error_type in {
            "JSONDecodeError",
            "EditorialOutputTruncated",
            "EditorialOutputInvalid",
        }:
            return True
        return (
            exc.error_type == "ValueError"
            and "model output must be a JSON object" in exc.remote_message
        )

    @staticmethod
    def _is_capacity_error(exc: ModalRemoteError) -> bool:
        return exc.error_type in {"OutOfMemoryError", "EditorialCapacityError"}

    def _invoke_with_timeout_capacity(
        self,
        request: dict[str, Any],
    ) -> ProviderResult[dict[str, Any]]:
        task = str(request.get("task") or "")
        invocation = EditorialInvocation.start(task=task)
        scoped_request = {**request, **invocation.request_fields()}

        try:
            result = self.invoke(scoped_request)
        except Exception as exc:
            if isinstance(exc, ModalRemoteError):
                if self._is_capacity_error(exc):
                    invocation.terminal(
                        "CAPACITY_REJECTED",
                        error_type=exc.error_type,
                        reason=str(exc.details.get("reason") or "remote_capacity"),
                        details=exc.details,
                    )
                elif self._is_output_contract_error(exc):
                    invocation.terminal(
                        "OUTPUT_RETRY",
                        error_type=exc.error_type,
                        reason="bounded_output_recovery",
                        details=exc.details,
                    )
                else:
                    invocation.terminal("ERROR", error_type=exc.error_type, reason="remote_error")
                raise

            try:
                modal_module = self._modal()
            except ProviderUnavailable:
                invocation.terminal(
                    "ERROR",
                    error_type=type(exc).__name__,
                    reason="local_provider_error",
                )
                raise exc from None
            exception_namespace = getattr(modal_module, "exception", None)
            timeout_type = getattr(exception_namespace, "FunctionTimeoutError", None)
            if not isinstance(timeout_type, type) or not isinstance(exc, timeout_type):
                invocation.terminal("ERROR", error_type=type(exc).__name__, reason="provider_error")
                raise

            self._instance_handle = None
            timeout_seconds = int(os.getenv("CLIPPER_EDITORIAL_EXECUTION_TIMEOUT_SECONDS", "900"))
            runtime_safe_input_tokens = int(
                os.getenv("CLIPPER_EDITORIAL_RUNTIME_SAFE_INPUT_TOKENS", "32768")
            )
            invocation.terminal(
                "TIMEOUT",
                error_type=type(exc).__name__,
                reason="execution_timeout",
                details={
                    "runtime_safe_input_tokens": runtime_safe_input_tokens,
                    "timeout_seconds": timeout_seconds,
                },
            )
            event = {
                "event": "editorial_execution_timeout",
                "task": task,
                "execution_id": invocation.execution_id,
                "invocation_id": invocation.invocation_id,
                "timeout_seconds": timeout_seconds,
                "recovery_action": "REPARTITION",
            }
            print(json.dumps(event, sort_keys=True), flush=True)
            raise EditorialCapacityError(
                f"Modal {self.function_name} exceeded its execution timeout",
                details={
                    "reason": "execution_timeout",
                    "function_name": self.function_name,
                    "remote_error_type": type(exc).__name__,
                    "runtime_safe_input_tokens": runtime_safe_input_tokens,
                    "timeout_seconds": timeout_seconds,
                    "recovery_action": "REPARTITION",
                    "editorial_invocation_id": invocation.invocation_id,
                },
            ) from exc

        capacity = result.usage.runtime.get("editorial_capacity")
        invocation.terminal(
            "COMPLETE",
            details=capacity if isinstance(capacity, dict) else None,
        )
        return result

    def complete_json(
        self, *, task: str, payload: dict[str, Any]
    ) -> ProviderResult[dict[str, Any]]:
        request: dict[str, Any] = {"task": task, "payload": payload}
        seen_recovery_signatures: set[tuple[object, ...]] = set()
        invalid_output_retries = 0
        while True:
            try:
                return self._invoke_with_timeout_capacity(request)
            except ModalRemoteError as exc:
                if self._is_capacity_error(exc):
                    raise EditorialCapacityError(
                        str(exc),
                        details={
                            "function_name": exc.function_name,
                            "remote_error_type": exc.error_type,
                            **exc.details,
                        },
                    ) from exc
                if not self._is_output_contract_error(exc):
                    raise

                if invalid_output_retries > 0:
                    raise
                if exc.error_type == "EditorialOutputInvalid":
                    invalid_output_retries += 1

                next_budget = exc.details.get("next_output_budget_tokens")
                current_budget = exc.details.get("generation_budget_tokens")
                signature = (
                    exc.error_type,
                    exc.details.get("generated_sha256"),
                    current_budget,
                    next_budget,
                )
                if signature in seen_recovery_signatures:
                    raise
                seen_recovery_signatures.add(signature)
                if (
                    not isinstance(next_budget, int)
                    or isinstance(next_budget, bool)
                    or next_budget <= 0
                    or (
                        isinstance(current_budget, int)
                        and not isinstance(current_budget, bool)
                        and next_budget <= current_budget
                    )
                ):
                    raise
                request = {
                    "task": task,
                    "payload": payload,
                    "generation_minimum_output_tokens": next_budget,
                    "generation_recovery_instruction": (
                        "Regenerate the complete strict JSON object from the original source "
                        "evidence using the expanded runtime-derived output capacity. Do not add "
                        "Markdown or prose outside the object."
                    ),
                }


class ModalVisionProvider(ModalJSONProvider):
    def _response_identity(self, response: dict[str, Any]) -> ModelIdentity:
        raw = response.get("model")
        if not isinstance(raw, dict):
            raise ValueError("Modal vision provider returned no model identity")
        observed = {
            "model_id": str(raw.get("model_id") or ""),
            "revision": str(raw.get("revision") or ""),
            "quantization": str(raw.get("quantization") or ""),
        }
        expected = {
            "model_id": self.identity.model_id,
            "revision": self.identity.revision,
            "quantization": self.identity.quantization,
        }
        if observed != expected:
            raise ValueError(
                f"Modal vision model identity mismatch: expected={expected!r} observed={observed!r}"
            )
        return self.identity

    @staticmethod
    def _call_deadline_seconds() -> float:
        deadline = float(os.getenv("CLIPPER_VISION_CALL_DEADLINE_SECONDS", "360"))
        if not math.isfinite(deadline) or deadline <= 0:
            raise ValueError("vision call deadline must be finite and positive")
        return deadline

    _CANCEL_CONFIRM_TERMINAL_MODAL_ERRORS: ClassVar[frozenset[str]] = frozenset(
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

    @staticmethod
    def _cancel_confirmation_seconds() -> float:
        timeout = float(os.getenv("CLIPPER_VISION_CANCEL_CONFIRM_SECONDS", "30"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("vision cancellation confirmation timeout must be finite and positive")
        return timeout

    def _cancellation_confirmation_is_terminal(self, exc: BaseException) -> bool:
        """Whether this exception proves the remote call reached a terminal state.

        FP-33: only the SDK's own terminal error types prove it. A local exception,
        an unavailable SDK or an unknown error type proves nothing, so the default is
        unconfirmed and the caller escalates instead of reporting a clean stop.
        """
        try:
            modal_module = self._modal()
        except ProviderUnavailable:
            return False

        exception_namespace = getattr(modal_module, "exception", None)
        if exception_namespace is None:
            return False

        terminal_types = tuple(
            error_type
            for name in self._CANCEL_CONFIRM_TERMINAL_MODAL_ERRORS
            if isinstance((error_type := getattr(exception_namespace, name, None)), type)
        )
        return bool(terminal_types) and isinstance(exc, terminal_types)

    def inspect(
        self, *, task: str, frames: list[Path], context: dict[str, Any]
    ) -> ProviderResult[dict[str, Any]]:
        encoded_frames = [base64.b64encode(frame.read_bytes()).decode("ascii") for frame in frames]
        request = self._prepare_request(
            {"task": task, "frames_base64": encoded_frames, "context": context}
        )
        deadline = self._call_deadline_seconds()
        call = self._function().spawn(request)
        # FP-30: the dispatch path is where a producer invocation becomes real, so
        # it is registered here. The barrier reconciles against this inventory
        # rather than against whichever log lines it happened to observe.
        execution_id = os.getenv("CLIPPER_EXECUTION_ID", "").strip()
        invocation_id = str(getattr(call, "object_id", "") or "").strip()
        if execution_id and invocation_id:
            producer_inventory.register(execution_id, invocation_id, task)
        try:
            response = call.get(timeout=deadline)
        except TimeoutError as exc:
            confirmation_timeout = self._cancel_confirmation_seconds()
            try:
                call.cancel()
            except Exception as cancel_exc:
                self._instance_handle = None
                raise ModalRemoteError(
                    function_name=self.function_name,
                    error_type="VisionCancellationUnconfirmedError",
                    message=(
                        "vision call cancellation failed before terminal state could be confirmed"
                    ),
                    details={
                        "reason": "vision_cancellation_unconfirmed",
                        "timeout_seconds": deadline,
                        "confirmation_timeout_seconds": confirmation_timeout,
                        "frames": len(frames),
                        "cancellation_error_type": type(cancel_exc).__name__,
                    },
                ) from cancel_exc
            try:
                call.get(timeout=confirmation_timeout)
            except TimeoutError as confirm_exc:
                self._instance_handle = None
                raise ModalRemoteError(
                    function_name=self.function_name,
                    error_type="VisionCancellationUnconfirmedError",
                    message="vision call did not reach a terminal state after cancellation",
                    details={
                        "reason": "vision_cancellation_unconfirmed",
                        "timeout_seconds": deadline,
                        "confirmation_timeout_seconds": confirmation_timeout,
                        "frames": len(frames),
                    },
                ) from confirm_exc
            except BaseException as confirm_exc:
                self._instance_handle = None
                if isinstance(confirm_exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
                    raise
                if not self._cancellation_confirmation_is_terminal(confirm_exc):
                    raise ModalRemoteError(
                        function_name=self.function_name,
                        error_type="VisionCancellationUnconfirmedError",
                        message=(
                            "vision cancellation confirmation failed through the Modal "
                            "control plane; terminal producer state is unconfirmed"
                        ),
                        details={
                            "reason": "vision_cancellation_unconfirmed",
                            "timeout_seconds": deadline,
                            "confirmation_timeout_seconds": confirmation_timeout,
                            "frames": len(frames),
                            "confirmation_error_type": type(confirm_exc).__name__,
                        },
                    ) from confirm_exc
            else:
                self._instance_handle = None
            raise ModalRemoteError(
                function_name=self.function_name,
                error_type="VisionGenerationDeadlineError",
                message=(
                    "vision generation exceeded the bounded client deadline; "
                    "the timed-out call reached terminal state and may be repartitioned "
                    f"after {deadline:.3f}s"
                ),
                details={
                    "reason": "generation_runtime_deadline",
                    "timeout_seconds": deadline,
                    "confirmation_timeout_seconds": confirmation_timeout,
                    "frames": len(frames),
                    "cancellation_confirmed": True,
                    "recovery_action": "REPARTITION",
                },
            ) from exc
        return self._result_from_response(response)
