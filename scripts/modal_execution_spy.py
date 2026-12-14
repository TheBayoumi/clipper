from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MARKER = "<!-- clipper-modal-spy -->"
RECOGNIZED_EVENTS = {
    "editorial_model_ready",
    "editorial_evidence_projection",
    "editorial_repartition",
    "editorial_context_repartition",
    "editorial_capacity_probe",
    "editorial_acceptance_probe_result",
    "editorial_request_plan",
    "editorial_remote_call_start",
    "editorial_remote_call_terminal",
    "editorial_generation_start",
    "editorial_generation_deadline",
    "editorial_generation_complete",
    "editorial_execution_timeout",
    "editorial_oom",
    "editorial_capacity_fallback",
    "application_result",
    "vision_generation_start",
    "vision_generation_complete",
    "vision_json_validation",
    "vision_generation_capacity_expand",
    "vision_inference_error",
    "production_cycle_terminal",
}


class ModalExecutionSpy:
    """Stream Modal telemetry, publish compact evidence, and flag unsafe execution."""

    _CALL_ID_RE = re.compile(r"\b(fc-[A-Z0-9]+)\b")

    def __init__(
        self,
        apps: tuple[str, ...],
        output: Path,
        *,
        root_function_call_id: str | None = None,
        execution_id: str | None = None,
        generation_stall_seconds: float | None = None,
        vision_stall_seconds: float | None = None,
    ) -> None:
        self.apps = apps
        self.pipeline_app = apps[-1] if apps else ""
        self.root_function_call_id = root_function_call_id
        self.execution_id = execution_id
        self.output = output
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.processes: list[subprocess.Popen[str]] = []
        self.events_seen = 0
        self.event_counts: dict[str, int] = {}
        self.authoritative_event_counts: dict[str, int] = {}
        self.latest: dict[str, dict[str, Any]] = {}
        self.pr_number: int | None = None
        self.comment_id: int | None = None
        self.abort_reason: str | None = None
        self.abort_event: dict[str, Any] | None = None
        self.stream_errors: list[str] = []
        # FP-27: a publication that failed is evidence the watchdog did not
        # deliver, so it is recorded here rather than printed and dropped.
        self.publication_errors: list[dict[str, str]] = []
        self._publication_lock = threading.Lock()
        # FP-27: reporting is optional work, so it runs on its own thread and the
        # safety path never waits for GitHub.
        self._publish_requested = threading.Event()
        self._publisher_stop = threading.Event()
        self._publisher: threading.Thread | None = None
        # FP-30: stream state is evidence the barrier can read, not something
        # only the follower knows.
        self._stream_state: dict[str, str] = {app: "open" for app in apps}
        # FP-30: the sealed producer inventory the barrier reconciles against, and
        # the lifecycle identities actually observed. None means no closure
        # evidence arrived, which is not the same as an empty producer set.
        self._producer_inventory: dict[str, Any] | None = None
        self._observed_vision_starts: set[str] = set()
        self._observed_vision_terminals: set[str] = set()
        self.started_at = datetime.now(UTC).isoformat()
        self._last_request_plan_signature: tuple[object, ...] | None = None
        self._active_editorial_calls: dict[str, tuple[str, str, float]] = {}
        self._recoverable_editorial_results: dict[str, dict[str, str]] = {}
        self._reconciled_editorial_calls: list[dict[str, Any]] = []
        # FP-54: reconciled but not yet terminated. These keep the barrier closed
        # without aborting the run, because a delayed original terminal is legal.
        self._reconciled_unresolved: set[str] = set()
        self._current_editorial_producer_lifecycle_id: str | None = None
        self._active_vision_generations: dict[str, tuple[str, int | None, int | None, float]] = {}
        self._diagnostic_event_counts: dict[str, int] = {}
        self._terminal_event: dict[str, Any] | None = None
        # FP-30: a terminal only means something once the cycle it terminates has
        # started. This is set by the first authoritative pipeline event that is
        # not the terminal itself.
        self._pipeline_cycle_started = False
        self._terminal_seen_at: float | None = None
        self._last_scoped_event_at: float | None = None
        self.generation_stall_seconds = (
            float(generation_stall_seconds)
            if generation_stall_seconds is not None
            else float(os.getenv("CLIPPER_MODAL_GENERATION_STALL_SECONDS", "720"))
        )
        if not math.isfinite(self.generation_stall_seconds) or self.generation_stall_seconds <= 0:
            raise ValueError("generation stall timeout must be finite and positive")
        self.vision_stall_seconds = (
            float(vision_stall_seconds)
            if vision_stall_seconds is not None
            else float(os.getenv("CLIPPER_MODAL_VISION_STALL_SECONDS", "420"))
        )
        if not math.isfinite(self.vision_stall_seconds) or self.vision_stall_seconds <= 0:
            raise ValueError("vision stall timeout must be finite and positive")

    @staticmethod
    def _positive_int(value: object) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value if value > 0 else None

    @staticmethod
    def _github_request(
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        repository = os.environ.get("GITHUB_REPOSITORY", "").strip()
        if not token or not repository:
            return None
        url = f"https://api.github.com/repos/{repository}{path}"
        if not url.startswith("https://api.github.com/"):
            raise ValueError(f"refusing non-GitHub API URL: {url}")
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            url,
            data=body,
            method=method,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            raw = response.read()
        return json.loads(raw) if raw else None

    def _resolve_pr(self) -> None:
        repository = os.environ.get("GITHUB_REPOSITORY", "")
        branch = os.environ.get("GITHUB_HEAD_REF", "") or os.environ.get("GITHUB_REF_NAME", "")
        if not repository or not branch:
            return
        owner = repository.split("/", 1)[0]
        query = urllib.parse.urlencode(
            {"state": "open", "head": f"{owner}:{branch}", "per_page": 20}
        )
        pulls = self._github_request("GET", f"/pulls?{query}")
        if isinstance(pulls, list) and pulls:
            number = pulls[0].get("number")
            if isinstance(number, int) and not isinstance(number, bool):
                self.pr_number = number

    def _resolve_comment(self) -> None:
        if self.pr_number is None:
            return
        comments = self._github_request(
            "GET",
            f"/issues/{self.pr_number}/comments?per_page=100",
        )
        if not isinstance(comments, list):
            return
        for comment in comments:
            if not isinstance(comment, dict):
                continue
            body = comment.get("body")
            comment_id = comment.get("id")
            if (
                isinstance(body, str)
                and MARKER in body
                and isinstance(comment_id, int)
                and not isinstance(comment_id, bool)
            ):
                self.comment_id = comment_id
                return

    @classmethod
    def _function_call_id(cls, line: str) -> str | None:
        match = cls._CALL_ID_RE.search(line)
        return match.group(1) if match else None

    def _belongs_to_execution(
        self,
        app: str,
        line: str,
        payload: dict[str, Any],
    ) -> bool:
        # FP-28: a line that carries neither a root call id nor an execution id
        # cannot be shown to belong to this run, so it is refused rather than
        # attributed. On the pipeline app the root call id is what confers
        # authority: a matching execution id on a different call is another call in
        # the same run, not the root call, so it is refused too.
        if app == self.pipeline_app:
            line_call_id = self._function_call_id(line)
            if self.root_function_call_id is not None:
                return line_call_id == self.root_function_call_id
            # FP-28: before the root call id is known there is no authority to
            # attribute anything to. A matching execution id says which run a line
            # belongs to, never which call, so a pre-root pipeline line is refused
            # rather than attributed - otherwise the window before the root call is
            # known is a window in which unattributable lines are accepted.
            return False
        if self.execution_id is None:
            return False
        return str(payload.get("execution_id") or "") == self.execution_id

    @staticmethod
    def _parse_json(line: str) -> dict[str, Any] | None:
        marker = line.find("{")
        if marker < 0:
            return None
        try:
            value = json.loads(line[marker:])
        except json.JSONDecodeError:
            return None
        if not isinstance(value, dict):
            return None
        return {str(key): item for key, item in value.items()}

    @staticmethod
    def _compact_event(event: dict[str, Any]) -> dict[str, Any]:
        allowed = {
            "event",
            "execution_id",
            "invocation_id",
            "error_type",
            "stage",
            "task",
            "application_status",
            "recovery_action",
            "reason",
            "worker_lifecycle_id",
            "producer_lifecycle_id",
            "attempt",
            "frames",
            "generated_tokens",
            "saturated",
            "valid",
            "cache_implementation",
            "from_cache_implementation",
            "to_cache_implementation",
            "input_tokens",
            "context_limit_tokens",
            "available_output_tokens",
            "target_input_tokens",
            "observed_input_tokens",
            "generation_budget_tokens",
            "runtime_safe_input_tokens",
            "capacity_repartitionable",
            "timeout_seconds",
            "serialized_request_bytes",
            "output_tokens",
            "duration_seconds",
            "partition_count",
            "ranges",
            "status",
            "video_id",
            "previous_range",
            "next_range",
            "raw_event_count",
            "projected_event_count",
            "raw_serialized_bytes",
            "projected_serialized_bytes",
            "model_gpu_indices",
            "model_bytes_by_device",
            "placement_policy",
            "outlines_version",
            "transformers_version",
            "generation_deadline_seconds",
            "elapsed_seconds",
            "late_candidate_parseable",
            "late_candidate_rejected",
            "forced_min_new_tokens",
            "deadline_probe",
            "execution_timeout_seconds",
            "pipeline_status",
            "review_status",
        }
        return {key: value for key, value in event.items() if key in allowed}

    def _reconcile_recoverable_editorial_calls(self, replacement_lifecycle_id: str) -> None:
        if not replacement_lifecycle_id:
            return
        for invocation_id, (task, producer_lifecycle_id, _started) in list(
            self._active_editorial_calls.items()
        ):
            if not producer_lifecycle_id or producer_lifecycle_id == replacement_lifecycle_id:
                continue
            remote_result = self._recoverable_editorial_results.get(invocation_id)
            if remote_result is None:
                continue
            application_status = str(remote_result.get("application_status") or "")
            if application_status not in {"CAPACITY_REJECTED", "OUTPUT_RETRY"}:
                continue
            event = {
                "event": "editorial_remote_call_reconciled",
                "execution_id": self.execution_id or "",
                "invocation_id": invocation_id,
                "task": task,
                "application_status": application_status,
                "error_type": str(remote_result.get("error_type") or ""),
                "recovery_action": str(remote_result.get("recovery_action") or ""),
                "producer_lifecycle_id": producer_lifecycle_id,
                "replacement_producer_lifecycle_id": replacement_lifecycle_id,
                "reason": "producer_lifecycle_replaced_after_recoverable_remote_result",
            }
            # FP-54: the reconciliation records how the two lifecycles relate; it
            # does not terminate the original. The original stays unresolved until
            # its own authoritative terminal arrives, so the barrier cannot pass
            # on replacement success alone and a delayed terminal is still matched.
            self._reconciled_editorial_calls.append(event)
            self._reconciled_unresolved.add(invocation_id)
            self._diagnostic_event_counts["editorial_remote_call_reconciled"] = (
                self._diagnostic_event_counts.get("editorial_remote_call_reconciled", 0) + 1
            )
            with self.output.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {"app": "modal-spy", "authoritative": False, **event},
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
            print(
                "[modal-spy:reconcile] " + json.dumps(event, ensure_ascii=False, sort_keys=True),
                flush=True,
            )

    def _set_abort(self, reason: str, event: dict[str, Any] | None = None) -> None:
        if self.abort_reason is not None:
            return
        self.abort_reason = reason
        self.abort_event = dict(event or {})
        self.stop.set()
        print(
            "[modal-spy:abort] "
            + json.dumps(
                {"reason": reason, "event": self.abort_event},
                ensure_ascii=False,
                sort_keys=True,
            ),
            flush=True,
        )

    def _validate_event(self, event: dict[str, Any]) -> str | None:
        name = str(event.get("event") or "")

        if name == "editorial_remote_call_start":
            invocation_id = str(event.get("invocation_id") or "")
            task = str(event.get("task") or "")
            if not invocation_id or not task:
                return f"editorial producer start omitted invocation identity: {event}"
            return None

        if name == "editorial_remote_call_terminal":
            invocation_id = str(event.get("invocation_id") or "")
            task = str(event.get("task") or "")
            status = str(event.get("status") or "")
            if not invocation_id or not task:
                return f"editorial producer terminal omitted invocation identity: {event}"
            if status not in {
                "COMPLETE",
                "CAPACITY_REJECTED",
                "OUTPUT_RETRY",
                "TIMEOUT",
                "ERROR",
            }:
                return f"editorial producer terminal emitted invalid status: {event}"
            if status == "TIMEOUT":
                return f"editorial remote call hit its runtime timeout: {event}"
            if status == "ERROR":
                return f"editorial remote call failed non-recoverably: {event}"
            if (
                status == "CAPACITY_REJECTED"
                and event.get("reason") == "generation_runtime_deadline"
            ):
                deadline = event.get("generation_deadline_seconds")
                elapsed = event.get("elapsed_seconds")
                if (
                    isinstance(deadline, bool)
                    or not isinstance(deadline, int | float)
                    or not math.isfinite(float(deadline))
                    or float(deadline) <= 0
                    or isinstance(elapsed, bool)
                    or not isinstance(elapsed, int | float)
                    or not math.isfinite(float(elapsed))
                    or float(elapsed) < float(deadline)
                ):
                    return f"deadline rejection omitted valid timing evidence: {event}"
                if (
                    event.get("late_candidate_parseable") is not None
                    and event.get("late_candidate_rejected") is not True
                ):
                    return f"deadline rejection did not reject its late candidate: {event}"
                if event.get("deadline_probe") is True:
                    forced = event.get("forced_min_new_tokens")
                    output = event.get("output_tokens")
                    if not math.isclose(float(deadline), 300.0, rel_tol=0.0, abs_tol=1e-9):
                        return f"acceptance deadline probe did not exercise 300 seconds: {event}"
                    if event.get("late_candidate_rejected") is not True:
                        return (
                            f"acceptance deadline probe omitted late-candidate rejection: {event}"
                        )
                    if (
                        isinstance(forced, bool)
                        or not isinstance(forced, int)
                        or forced <= 0
                        or isinstance(output, bool)
                        or not isinstance(output, int)
                        or output < 0
                        or output >= forced
                    ):
                        return (
                            f"acceptance deadline probe omitted forced-interruption proof: {event}"
                        )
            return None

        if name == "editorial_execution_timeout":
            return f"editorial execution hit its runtime timeout: {event}"

        if name == "production_cycle_terminal":
            status = str(event.get("status") or "")
            if status not in {"PASS", "FAIL"}:
                return f"production terminal event emitted invalid status: {event}"
            if self._terminal_event is not None:
                return f"production terminal event repeated for one execution: {event}"
            return None

        if name == "application_result":
            if str(event.get("application_status") or "") == "FAILED":
                return f"non-recoverable Modal application failure: {event}"
            return None

        if name == "editorial_evidence_projection":
            raw_count = self._positive_int(event.get("raw_event_count"))
            projected_count = event.get("projected_event_count")
            raw_bytes = self._positive_int(event.get("raw_serialized_bytes"))
            projected_bytes = event.get("projected_serialized_bytes")
            if not isinstance(projected_count, int) or isinstance(projected_count, bool):
                return f"projection emitted invalid projected_event_count: {event}"
            if projected_count < 0:
                return f"projection emitted negative event count: {event}"
            if raw_count is not None and projected_count > raw_count:
                return f"projection expanded event cardinality: {event}"
            if not isinstance(projected_bytes, int) or isinstance(projected_bytes, bool):
                return f"projection emitted invalid projected byte count: {event}"
            if projected_bytes < 0:
                return f"projection emitted negative byte count: {event}"
            if (
                raw_count is not None
                and raw_count > 0
                and raw_bytes is not None
                and projected_bytes > raw_bytes
            ):
                return f"projection expanded serialized evidence: {event}"
            return None

        if name == "editorial_repartition":
            partition_count = self._positive_int(event.get("partition_count"))
            ranges = event.get("ranges")
            if partition_count is None or not isinstance(ranges, list):
                return f"repartition telemetry is malformed: {event}"
            if partition_count < 2 or len(ranges) != partition_count:
                return f"repartition cardinality is inconsistent: {event}"
            normalized: list[tuple[int, int]] = []
            for item in ranges:
                if (
                    not isinstance(item, list)
                    or len(item) != 2
                    or not all(
                        isinstance(value, int) and not isinstance(value, bool) for value in item
                    )
                ):
                    return f"repartition range is malformed: {event}"
                left, right = item
                if right <= left:
                    return f"repartition range is empty or reversed: {event}"
                normalized.append((left, right))
            if any(
                normalized[index][1] != normalized[index + 1][0]
                for index in range(len(normalized) - 1)
            ):
                return f"repartition ranges are not contiguous: {event}"

            observed = self._positive_int(event.get("observed_input_tokens"))
            target = self._positive_int(event.get("target_input_tokens"))
            if observed is not None and target is not None and target < observed:
                required = math.ceil(observed / target)
                if partition_count < required:
                    return (
                        "token-aware repartition under-partitioned measured input: "
                        f"required={required} event={event}"
                    )
            return None

        if name == "editorial_context_repartition":
            previous = event.get("previous_range")
            next_range = event.get("next_range")
            if (
                not isinstance(previous, list)
                or not isinstance(next_range, list)
                or len(previous) != 2
                or len(next_range) != 2
                or not all(
                    isinstance(value, int) and not isinstance(value, bool)
                    for value in (*previous, *next_range)
                )
            ):
                return f"context repartition telemetry is malformed: {event}"
            previous_size = previous[1] - previous[0]
            next_size = next_range[1] - next_range[0]
            if previous_size <= 0 or next_size <= 0 or next_size >= previous_size:
                return f"context repartition did not reduce evidence: {event}"
            return None

        if name == "editorial_capacity_probe":
            status = str(event.get("status") or "")
            input_tokens = self._positive_int(event.get("input_tokens"))
            context_limit = self._positive_int(event.get("context_limit_tokens"))
            if status not in {"FIT", "CAPACITY_REJECTED"}:
                return f"capacity probe emitted invalid status: {event}"
            if input_tokens is None or context_limit is None:
                return f"capacity probe omitted measured token/context evidence: {event}"
            return None

        if name == "editorial_acceptance_probe_result":
            return None

        if name == "editorial_request_plan":
            input_tokens = self._positive_int(event.get("input_tokens"))
            context_limit = self._positive_int(event.get("context_limit_tokens"))
            available_output = self._positive_int(event.get("available_output_tokens"))
            budget = self._positive_int(event.get("generation_budget_tokens"))
            signature = (
                event.get("task"),
                input_tokens,
                budget,
                self._positive_int(event.get("serialized_request_bytes")),
            )
            if signature == self._last_request_plan_signature:
                return f"editorial request plan repeated without forward progress: {event}"
            self._last_request_plan_signature = signature
            if (
                input_tokens is not None
                and context_limit is not None
                and input_tokens >= context_limit
            ):
                return f"generation plan exceeded model context: {event}"
            if available_output is not None and budget is not None and budget > available_output:
                return f"generation plan exceeded available output capacity: {event}"
            return None

        return None

    def _comment_body(self) -> str:
        run_id = os.environ.get("GITHUB_RUN_ID", "unknown")
        sha = os.environ.get("CLIPPER_ACCEPTANCE_SHA") or os.environ.get("GITHUB_SHA", "unknown")
        lines = [
            MARKER,
            "### Modal execution spy",
            f"<code>run={run_id}</code> · <code>sha={sha}</code> · "
            f"structured events <code>{self.events_seen}</code>",
            "",
            "| Signal | Latest evidence |",
            "|---|---|",
        ]

        def row(label: str, value: object) -> None:
            rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
            lines.append(f"| {label} | <code>{rendered}</code> |")

        model = self.latest.get("editorial_model_ready")
        if model:
            row(
                "Editorial placement",
                {
                    "policy": model.get("placement_policy"),
                    "gpu_indices": model.get("model_gpu_indices"),
                    "model_bytes": model.get("model_bytes_by_device"),
                },
            )
        projection = self.latest.get("editorial_evidence_projection")
        if projection:
            row(
                "Evidence projection",
                {
                    "stage": projection.get("stage"),
                    "events": [
                        projection.get("raw_event_count"),
                        projection.get("projected_event_count"),
                    ],
                    "bytes": [
                        projection.get("raw_serialized_bytes"),
                        projection.get("projected_serialized_bytes"),
                    ],
                },
            )
        repartition = self.latest.get("editorial_repartition")
        if repartition:
            row(
                "Token-aware repartition",
                {
                    "stage": repartition.get("stage"),
                    "reason": repartition.get("reason"),
                    "observed_tokens": repartition.get("observed_input_tokens"),
                    "target_tokens": repartition.get("target_input_tokens"),
                    "partitions": repartition.get("partition_count"),
                },
            )
        request = self.latest.get("editorial_request_plan")
        if request:
            row(
                "Current request",
                {
                    "task": request.get("task"),
                    "input_tokens": request.get("input_tokens"),
                    "context_limit": request.get("context_limit_tokens"),
                    "generation_budget": request.get("generation_budget_tokens"),
                },
            )
        generation = self.latest.get("editorial_generation_complete")
        if generation:
            row(
                "Last generation",
                {
                    "task": generation.get("task"),
                    "cache": generation.get("cache_implementation"),
                    "input_tokens": generation.get("input_tokens"),
                    "output_tokens": generation.get("output_tokens"),
                    "duration_seconds": generation.get("duration_seconds"),
                },
            )
        vision = self.latest.get("vision_generation_complete") or self.latest.get(
            "vision_generation_start"
        )
        if vision:
            row(
                "Vision progress",
                {
                    "active": len(self._active_vision_generations),
                    "frames": vision.get("frames"),
                    "attempt": vision.get("attempt"),
                    "generated_tokens": vision.get("generated_tokens"),
                    "duration_seconds": vision.get("duration_seconds"),
                },
            )
        oom = self.latest.get("editorial_oom")
        if oom:
            row(
                "Last OOM",
                {
                    "task": oom.get("task"),
                    "cache": oom.get("cache_implementation"),
                    "input_tokens": oom.get("input_tokens"),
                },
            )
        application = self.latest.get("application_result")
        if application:
            row(
                "Application result",
                {
                    "status": application.get("application_status"),
                    "recovery": application.get("recovery_action"),
                },
            )
        status = "ABORT" if self.abort_reason else ("DEGRADED" if self.degraded else "PASS")
        row(
            "Watchdog",
            {
                "status": status,
                "reason": self.abort_reason,
                "unpublished_evidence": len(self.publication_errors),
            },
        )
        row("Event counts", self.event_counts)
        return "\n".join(lines)

    @property
    def degraded(self) -> bool:
        """True when the watchdog could not deliver its own evidence."""
        return bool(self.publication_errors)

    def _record_publication_error(self, operation: str, exc: BaseException) -> None:
        record = {
            "operation": operation,
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        with self._publication_lock:
            self.publication_errors.append(record)
        print(
            f"[modal-spy] GitHub comment {operation} failed: {type(exc).__name__}: {exc}",
            flush=True,
        )

    def _publisher_loop(self) -> None:
        while not self._publisher_stop.is_set():
            if self._publish_requested.wait(0.2):
                self._publish_requested.clear()
                self._publish_comment()
        if self._publish_requested.is_set():
            self._publish_requested.clear()
            self._publish_comment()

    def _publish_comment(self) -> None:
        if self.pr_number is None:
            return
        operation = "update" if self.comment_id is not None else "create"
        if not (
            os.environ.get("GITHUB_TOKEN", "").strip()
            and os.environ.get("GITHUB_REPOSITORY", "").strip()
        ):
            self._record_publication_error(
                operation,
                type("MissingCredentials", (Exception,), {})(
                    "GITHUB_TOKEN or GITHUB_REPOSITORY is unset"
                ),
            )
            return
        try:
            body = self._comment_body()
            if self.comment_id is None:
                response = self._github_request(
                    "POST",
                    f"/issues/{self.pr_number}/comments",
                    {"body": body},
                )
                if isinstance(response, dict):
                    comment_id = response.get("id")
                    if isinstance(comment_id, int) and not isinstance(comment_id, bool):
                        self.comment_id = comment_id
            else:
                self._github_request(
                    "PATCH",
                    f"/issues/comments/{self.comment_id}",
                    {"body": body},
                )
        except Exception as exc:
            self._record_publication_error(operation, exc)

    def _record(self, app: str, line: str) -> None:
        payload = self._parse_json(line)
        if payload is None or not self._belongs_to_execution(app, line, payload):
            return
        name = payload.get("event")
        if not isinstance(name, str) or name not in RECOGNIZED_EVENTS:
            return
        compact = self._compact_event(payload)
        if app != self.pipeline_app and str(compact.get("event") or "").startswith("vision_"):
            function_call_id = self._function_call_id(line)
            if function_call_id:
                compact["invocation_id"] = function_call_id
        with self.lock:
            observed_at = time.monotonic()
            # FP-28: execution membership is not root-call authority. A pipeline
            # line is authoritative only when it names the root call; before the
            # root call id is known, or on any other call, it is a diagnostic that
            # cannot set producer state, terminal state or satisfy the barrier.
            authoritative = (
                app == self.pipeline_app
                and self.root_function_call_id is not None
                and self._function_call_id(line) == self.root_function_call_id
            )
            task = str(compact.get("task") or "")
            violation: str | None = None
            if name != "production_cycle_terminal":
                # FP-30: any evidence of this execution that is not the terminal
                # itself is what makes the terminal's own start observable.
                self._pipeline_cycle_started = True

            if authoritative:
                self._last_scoped_event_at = observed_at
                if name == "editorial_remote_call_start":
                    invocation_id = str(compact.get("invocation_id") or "")
                    producer_lifecycle_id = str(compact.get("producer_lifecycle_id") or "")
                    if producer_lifecycle_id:
                        self._current_editorial_producer_lifecycle_id = producer_lifecycle_id
                        self._reconcile_recoverable_editorial_calls(producer_lifecycle_id)
                    if self._terminal_event is not None:
                        violation = (
                            f"editorial producer started work after production terminal: {compact}"
                        )
                    elif invocation_id in self._active_editorial_calls:
                        violation = f"editorial producer repeated active invocation ID: {compact}"
                    else:
                        violation = self._validate_event(compact)
                        if violation is None:
                            self._active_editorial_calls[invocation_id] = (
                                task,
                                producer_lifecycle_id,
                                observed_at,
                            )
                elif name == "editorial_remote_call_terminal":
                    invocation_id = str(compact.get("invocation_id") or "")
                    producer_lifecycle_id = str(compact.get("producer_lifecycle_id") or "")
                    active = self._active_editorial_calls.get(invocation_id)
                    if active is None:
                        violation = f"editorial producer terminal has no matching start: {compact}"
                    elif active[0] != task:
                        violation = (
                            "editorial producer terminal task does not match start: "
                            f"started={active[0]!r} event={compact}"
                        )
                    elif active[1] and producer_lifecycle_id != active[1]:
                        violation = (
                            "editorial producer terminal lifecycle does not match start: "
                            f"started={active[1]!r} event={compact}"
                        )
                    else:
                        violation = self._validate_event(compact)
                        self._active_editorial_calls.pop(invocation_id, None)
                        self._recoverable_editorial_results.pop(invocation_id, None)
                        self._reconciled_unresolved.discard(invocation_id)
                elif name == "production_cycle_terminal":
                    unresolved_editorial = set(self._active_editorial_calls) - (
                        self._reconciled_unresolved
                    )
                    if not self._pipeline_cycle_started:
                        # FP-30: a terminal that arrives before any other
                        # authoritative line of this execution is a cycle that
                        # never started, so it cannot satisfy the barrier.
                        violation = f"production terminal seen before its start: {compact}"
                    elif unresolved_editorial:
                        violation = (
                            "production terminal arrived with active editorial calls: "
                            f"{sorted(unresolved_editorial)}"
                        )
                    else:
                        violation = self._validate_event(compact)
                    if violation is None:
                        self._terminal_event = dict(compact)
                        self._terminal_seen_at = observed_at
                else:
                    violation = self._validate_event(compact)
            else:
                self._diagnostic_event_counts[name] = self._diagnostic_event_counts.get(name, 0) + 1
                invocation_id = str(compact.get("invocation_id") or "")
                if name == "application_result" and invocation_id:
                    application_status = str(compact.get("application_status") or "")
                    if application_status in {"CAPACITY_REJECTED", "OUTPUT_RETRY"}:
                        self._recoverable_editorial_results[invocation_id] = {
                            "application_status": application_status,
                            "error_type": str(compact.get("error_type") or ""),
                            "recovery_action": str(compact.get("recovery_action") or ""),
                        }
                        if self._current_editorial_producer_lifecycle_id:
                            self._reconcile_recoverable_editorial_calls(
                                self._current_editorial_producer_lifecycle_id
                            )
                # FP-30: a generation that starts after the pipeline terminal is
                # still a producer with work outstanding, so it is tracked and
                # keeps the barrier closed until its own terminal arrives.
                if name == "vision_generation_start":
                    if not invocation_id:
                        violation = (
                            f"vision producer start omitted function-call identity: {compact}"
                        )
                    elif invocation_id in self._active_vision_generations:
                        violation = f"vision producer repeated active invocation ID: {compact}"
                    else:
                        self._observed_vision_starts.add(invocation_id)
                        self._active_vision_generations[invocation_id] = (
                            task,
                            self._positive_int(compact.get("attempt")),
                            self._positive_int(compact.get("frames")),
                            observed_at,
                        )
                elif name in {"vision_generation_complete", "vision_inference_error"}:
                    if not invocation_id:
                        violation = (
                            f"vision producer terminal omitted function-call identity: {compact}"
                        )
                    else:
                        active = self._active_vision_generations.get(invocation_id)
                        if active is None:
                            violation = f"vision producer terminal has no matching start: {compact}"
                        elif active[0] != task:
                            violation = (
                                "vision producer terminal task does not match start: "
                                f"started={active[0]!r} event={compact}"
                            )
                        else:
                            self._observed_vision_terminals.add(invocation_id)
                            self._active_vision_generations.pop(invocation_id, None)

            if name.startswith("vision_"):
                self._reconcile_producer_inventory()

            if authoritative and name in {
                "editorial_remote_call_terminal",
                "editorial_repartition",
                "editorial_context_repartition",
            }:
                self._last_request_plan_signature = None
            self.events_seen += 1
            self.event_counts[name] = self.event_counts.get(name, 0) + 1
            if authoritative:
                self.authoritative_event_counts[name] = (
                    self.authoritative_event_counts.get(name, 0) + 1
                )
            self.latest[name] = compact
            record = {"app": app, "authoritative": authoritative, **compact}
            with self.output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            print(
                f"[modal-spy:{app}] {json.dumps(compact, ensure_ascii=False, sort_keys=True)}",
                flush=True,
            )
            self._publish_requested.set()
            if violation is not None:
                self._set_abort(violation, compact)

    def _follow(self, app: str) -> None:
        command = [
            "modal",
            "app",
            "logs",
            app,
            "--follow",
            "--timestamps",
            "--show-function-id",
            "--show-function-call-id",
            "--show-container-id",
        ]
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with self.lock:
            self.processes.append(process)
        if process.stdout is None:
            self._set_abort(f"Modal log follower for {app} has no stdout pipe")
            return
        try:
            for line in process.stdout:
                if self.stop.is_set():
                    break
                self._record(app, line.rstrip("\n"))
            process.wait()
            if not self.stop.is_set():
                self._stream_state[app] = "aborted"
                self._set_abort(
                    f"Modal log follower exited before explicit stop: app={app} "
                    f"returncode={process.returncode}"
                )
            else:
                self._stream_state[app] = "completed"
        except BaseException as exc:
            if not self.stop.is_set():
                self._stream_state[app] = "aborted"
                rendered = f"{app}: {type(exc).__name__}: {exc}"
                with self.lock:
                    self.stream_errors.append(rendered)
                self._set_abort(f"Modal log follower failed: {rendered}")
        finally:
            if process.poll() is None:
                process.terminate()

    def _check_stalled_editorial_calls(self) -> None:
        with self.lock:
            if self.abort_reason is not None or not self._active_editorial_calls:
                return
            active_calls = list(self._active_editorial_calls.items())
        now = time.monotonic()
        stalled = [
            (invocation_id, task, now - started)
            for invocation_id, (task, _producer_lifecycle_id, started) in active_calls
            if now - started >= self.generation_stall_seconds
        ]
        if stalled:
            invocation_id, task, elapsed = max(stalled, key=lambda item: item[2])
            self._set_abort(
                "editorial remote call made no terminal progress before watchdog deadline",
                {
                    "event": "editorial_remote_call_stall",
                    "invocation_id": invocation_id,
                    "task": task,
                    "elapsed_seconds": round(elapsed, 3),
                    "stall_limit_seconds": self.generation_stall_seconds,
                    "execution_id": self.execution_id,
                },
            )

    def _check_stalled_vision_generations(self) -> None:
        with self.lock:
            if self.abort_reason is not None or not self._active_vision_generations:
                return
            active = list(self._active_vision_generations.items())
        now = time.monotonic()
        stalled = [
            (invocation_id, task, attempt, frames, now - started)
            for invocation_id, (task, attempt, frames, started) in active
            if now - started >= self.vision_stall_seconds
        ]
        if stalled:
            invocation_id, task, attempt, frames, elapsed = max(stalled, key=lambda item: item[4])
            self._set_abort(
                "vision generation made no terminal progress before watchdog deadline",
                {
                    "event": "vision_generation_stall",
                    "invocation_id": invocation_id,
                    "task": task,
                    "attempt": attempt,
                    "frames": frames,
                    "elapsed_seconds": round(elapsed, 3),
                    "stall_limit_seconds": self.vision_stall_seconds,
                    "execution_id": self.execution_id,
                },
            )

    def attach_producer_inventory(self, payload: dict[str, Any]) -> None:
        """Take the sealed producer inventory the run's own evidence carries."""
        with self.lock:
            self._producer_inventory = payload
            self._reconcile_producer_inventory()

    def _expected_invocations(self) -> set[str] | None:
        if self._producer_inventory is None:
            return None
        return {
            str(item.get("invocation_id") or "").strip()
            for item in self._producer_inventory.get("invocations") or []
            if isinstance(item, dict)
        }

    def _reconcile_producer_inventory(self) -> None:
        """An invocation the sealed set does not name is an evidence violation."""
        expected = self._expected_invocations()
        if expected is None:
            return
        unexpected = (self._observed_vision_starts | self._observed_vision_terminals) - expected
        if unexpected:
            self.abort_reason = self.abort_reason or (
                "vision lifecycle named an invocation outside the sealed producer inventory: "
                f"{sorted(unexpected)}"
            )

    def wait_for_producer_barrier(
        self,
        *,
        timeout_seconds: float,
    ) -> bool:
        if timeout_seconds <= 0:
            raise ValueError("producer barrier timeout must be positive")
        deadline = time.monotonic() + timeout_seconds
        while True:
            with self.lock:
                terminal_seen = self._terminal_event is not None
                active_editorial_calls = bool(self._active_editorial_calls)
                active_vision_generations = bool(self._active_vision_generations)
                aborted = self.abort_reason is not None
                expected = self._expected_invocations()
                started = set(self._observed_vision_starts)
                terminated = set(self._observed_vision_terminals)
            if aborted:
                return False
            # FP-30: without closure evidence there is nothing to reconcile against,
            # so the barrier refuses rather than assuming the producer set is empty.
            if expected is None:
                return False
            reconciled = expected == started == terminated
            if (
                terminal_seen
                and reconciled
                and not active_editorial_calls
                and not active_vision_generations
            ):
                return True
            now = time.monotonic()
            if now >= deadline:
                return False
            time.sleep(min(0.1, max(0.01, deadline - now)))

    def summary(self) -> dict[str, object]:
        with self.lock:
            active_vision = [
                {
                    "invocation_id": invocation_id,
                    "task": task,
                    "attempt": attempt,
                    "frames": frames,
                }
                for invocation_id, (task, attempt, frames, _started) in sorted(
                    self._active_vision_generations.items()
                )
            ]
        return {
            "status": "ABORT" if self.abort_reason else "PASS",
            "abort_reason": self.abort_reason,
            "abort_event": self.abort_event,
            "started_at": self.started_at,
            "root_function_call_id": self.root_function_call_id,
            "execution_id": self.execution_id,
            "generation_stall_seconds": self.generation_stall_seconds,
            "vision_stall_seconds": self.vision_stall_seconds,
            "active_editorial_calls": sorted(self._active_editorial_calls),
            "reconciled_editorial_calls": list(self._reconciled_editorial_calls),
            "active_vision_generations": active_vision,
            "diagnostic_event_counts": self._diagnostic_event_counts,
            "pipeline_cycle_started": self._pipeline_cycle_started,
            "stream_state": dict(self._stream_state),
            "producer_inventory_present": self._producer_inventory is not None,
            "expected_invocations": sorted(self._expected_invocations() or []),
            "observed_vision_starts": sorted(self._observed_vision_starts),
            "observed_vision_terminals": sorted(self._observed_vision_terminals),
            "terminal_seen": self._terminal_event is not None,
            "terminal_event": self._terminal_event,
            "terminal_seen_at_monotonic": self._terminal_seen_at,
            "last_scoped_event_at_monotonic": self._last_scoped_event_at,
            "events_seen": self.events_seen,
            "event_counts": self.event_counts,
            "authoritative_event_counts": self.authoritative_event_counts,
            "latest": self.latest,
            "stream_errors": self.stream_errors,
            "pr_number": self.pr_number,
            "comment_id": self.comment_id,
            "degraded": self.degraded,
            "publication_errors": list(self.publication_errors),
        }

    def run(self) -> int:
        self._resolve_pr()
        self._resolve_comment()
        self._publisher = threading.Thread(target=self._publisher_loop, daemon=True)
        self._publisher.start()
        self._publish_requested.set()
        threads = [
            threading.Thread(target=self._follow, args=(app,), daemon=True) for app in self.apps
        ]
        for thread in threads:
            thread.start()
        while not self.stop.wait(1):
            self._check_stalled_editorial_calls()
            self._check_stalled_vision_generations()
            if self.abort_reason is not None:
                break
            if all(not thread.is_alive() for thread in threads):
                if self.abort_reason is None:
                    self._set_abort("all Modal log streams ended unexpectedly")
                break
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
        for thread in threads:
            thread.join(timeout=10)
        self._publish_requested.set()
        self._publisher_stop.set()
        if self._publisher is not None:
            self._publisher.join(timeout=5.0)
            if self._publisher.is_alive():
                self._record_publication_error(
                    "update",
                    TimeoutError("publication did not finish within the join window"),
                )
        self.output.with_suffix(".summary.json").write_text(
            json.dumps(self.summary(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if self.abort_reason:
            return 2
        # FP-27: a run whose evidence never reached the pull request is not a
        # clean pass, and the exit code is what the caller reads.
        return 3 if self.degraded else 0

    def request_stop(self, _signum: int | None = None, _frame: object = None) -> None:
        self.stop.set()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root-function-call-id", default=None)
    parser.add_argument("--execution-id", default=None)
    args = parser.parse_args()
    if not args.root_function_call_id and not args.execution_id:
        # FP-28: a standalone spy with no identity cannot attribute anything, so it
        # refuses to start instead of attributing every line it sees.
        parser.error("the spy needs --root-function-call-id or --execution-id")

    spy = ModalExecutionSpy(
        tuple(dict.fromkeys(args.app)),
        args.output,
        root_function_call_id=args.root_function_call_id,
        execution_id=args.execution_id,
    )
    signal.signal(signal.SIGTERM, spy.request_stop)
    signal.signal(signal.SIGINT, spy.request_stop)
    return spy.run()


if __name__ == "__main__":
    raise SystemExit(main())
