"""Private native replay and explicit local chapter execution with human checkpoints."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout, suppress
from pathlib import Path
from typing import Any

from clipper.stage_contracts import content_fingerprint

from . import (
    acquisition,
    chapter,
    chapter_host,
    evaluation,
    narration,
    pipeline_plan,
    scripting,
    selected_scope,
)
from .orchestrator import BookOrchestrator


def replay_configured(
    *,
    config_path: Path,
    selected_source: Path,
    section_manifest: Path,
    artifact_root: Path,
    review_file: Path | None = None,
    expected_brief_identity: str | None = None,
) -> dict[str, object]:
    """Bind actual configured evaluator to retained actual-Qwen provenance only.

    CPU permissions stay false and every computational stage must be disabled.
    The real producer function is an identity binding, not permission to call it.
    Missing, corrupt or different-origin native caches fail closed.
    """
    raw = pipeline_plan.strict_json(pipeline_plan._read(config_path, pipeline_plan.MAX_JSON))
    with pipeline_plan.profile_scope(raw):
        config = pipeline_plan.validate_config(raw, pipeline_plan.registry())
    if config["targets"] not in (["brief"], ["script"]):
        raise chapter.ChapterStop("configured replay supports brief or script only")
    for name, entry in config["stages"].items():
        if name not in {"source", "human_review"} and entry["enabled"]:
            raise chapter.ChapterStop("configured replay forbids enabled computational stages")
    result = chapter.evaluate_hybrid_chapter(
        BookOrchestrator(artifact_root),
        selected_source,
        section_manifest,
        pipeline_config=config,
        plan=chapter.ChapterPlan(),
        review_file=review_file,
        expected_brief_identity=expected_brief_identity,
        argument_completion=scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION,
        audit_completion=scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION,
        reconcile_completion=scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION,
        adaptation_completion=scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION,
        script_completion=scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION,
    )
    return {
        "schema": "clipper-configured-native-replay-cli-v1",
        "mode": "NATIVE_CACHE_REPLAY_ONLY",
        "status": result["status"],
        "configured_execution_receipt_identity": result["configured_execution_receipt_identity"],
        "configured_stage_results": result["configured_stage_results"],
        "inference_calls": 0,
        "publish_eligible": False,
    }


def _job_file(root: Path, relative: object) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise chapter.ChapterStop("job input must be relative")
    path = root / relative
    if path.is_symlink() or path.resolve() != path or not path.is_relative_to(root):
        raise chapter.ChapterStop("job input escaped private root")
    return path


def _transfer(
    root: Path,
    row: dict[str, Any],
    config: dict[str, Any],
    selected: Path,
    section: Path,
    review: Path | None,
    controller: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path | None]:
    """Build a packet. Only a pinned managed phase may dispatch and verify it here."""
    from . import private_modal, private_phase

    descriptor = row["transfer"]
    if not isinstance(descriptor, dict) or set(descriptor) != {
        "manifest",
        "manifest_sha256",
        "previous",
        "report",
        "checkpoint",
    }:
        raise chapter.ChapterStop("invalid private transfer descriptor")

    def read(name: str, limit: int) -> bytes:
        return evaluation._read(_job_file(root, descriptor[name]), limit)

    manifest = private_phase.validate_manifest(pipeline_plan.strict_json(read("manifest", 16384)))
    digest = content_fingerprint(manifest)
    target = "script" if review is not None else "brief"
    if (
        manifest["phase"] != target
        or digest != descriptor["manifest_sha256"]
        or manifest["expected_brief_identity"] != row["brief_identity"]
        or (descriptor["report"] is None) != (descriptor["checkpoint"] is None)
        or (descriptor["previous"] is None) != (target == "brief")
    ):
        raise chapter.ChapterStop("private phase does not match chapter request")
    request = copy.deepcopy(config)
    request["targets"] = [target]
    for name, entry in request["stages"].items():
        if name != "source" and (
            name
            not in (
                {"argument", "audits", "reconcile"}
                if target == "brief"
                else {"adaptation", "script"}
            )
        ):
            entry["enabled"] = False
    inputs = {
        "config.json": evaluation._json_bytes(request),
        "selected.json": evaluation._read(selected, selected_scope.MAX_BUNDLE_BYTES),
        "section.json": evaluation._read(section, 16384),
    }
    previous = None
    if review is not None:
        inputs["review.json"] = evaluation._read(review, 250000)
        previous = read("previous", private_phase.MAX_PACKET)
    packet = private_phase.pack(inputs)
    _, _, prior = private_phase.preflight(manifest, packet, previous)
    base = root / "book-candidates"
    key = private_phase.sha(packet)
    acquisition._private_write(base / "private-host" / f"{key}.packet", packet, private_root=base)
    managed = controller is not None and digest in controller["policy"]["manifests"]
    if managed:
        from . import private_modal_detached

        if controller is None or descriptor["report"] is not None:
            raise chapter.ChapterStop("managed phase requires its own private worker evidence")
        journal_root = base / "managed-workers"
        acquisition._private_directory(journal_root, private_root=base)
        report, raw = private_modal_detached.manage(
            manifest,
            packet,
            previous,
            pin=digest,
            journal_root=journal_root,
            deadline=controller["deadline"],
            poll_seconds=controller["policy"]["poll_seconds"],
        )
    elif descriptor["report"] is None:
        return {
            "status": f"AWAITING_PRIVATE_{target.upper()}",
            "manifest_sha256": digest,
            "input_sha256": key,
            "accelerator": manifest["accelerator"],
        }, None
    else:
        raw = read("checkpoint", private_phase.MAX_PACKET)
        report = private_modal.response(
            pipeline_plan.strict_json(read("report", 16384)), raw, manifest, digest
        )
    if report["retention"] != "COMPLETE":
        raise chapter.ChapterStop("incomplete private phase cannot advance")
    files = private_phase.unpack(raw)
    if any(files.get(name) != data for name, data in prior.items()):
        raise chapter.ChapterStop("private phase changed earlier evidence")
    # Isolate all members, even unused extras, from the local provider cache.
    work = base / "private-imports" / report["checkpoint_sha256"]
    for name, data in files.items():
        acquisition._private_write(work / name, data, private_root=base)
    report["device"] = "cpu" if manifest["accelerator"] == "none" else "cuda"
    return report, work


def _media(
    board: Path, root: Path, target: str, *, controller: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Pass the private policy over stdin, never in a command line or log."""
    draft = None
    if controller is not None:
        if controller["policy"]["media"] is None:
            return {
                "status": "REVIEW_REQUIRED",
                "reason": "MEDIA_AUTHORIZATION_REQUIRED",
                "publish_eligible": False,
                "storyboard_identity": root.name,
            }
        draft = evaluation._json_bytes({k: controller[k] for k in ("policy", "policy_sha256")})
    checkout = Path(__file__).resolve().parents[3]
    driver = checkout / "scripts" / "book_episode_two_assemble.py"
    if (
        target not in {"visuals", "video", "render"}
        or not driver.is_file()
        or driver.resolve() != driver
    ):
        raise chapter.ChapterStop("chapter media requires a source checkout")
    try:
        output = subprocess.run(
            [
                sys.executable,
                str(driver),
                "--root",
                str(root),
                "--chapter-board",
                str(board),
                "--target",
                target,
                *(["--draft"] if draft is not None else []),
            ],
            input=draft,
            cwd=checkout,
            env={**os.environ, "PYTHONPATH": str(checkout / "src")},
            capture_output=True,
            check=True,
            timeout=3600 if controller is None else max(1, controller["deadline"] - time.time()),
        )
        report = pipeline_plan.strict_json(output.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise chapter.ChapterStop("private chapter media verification failed") from None
    if (
        report.get("publish_eligible") is not False
        or (controller is not None and report.get("policy_sha256") != controller["policy_sha256"])
        or report.get("storyboard_identity") != root.name
        or not isinstance(report.get("status"), str)
        or report["status"]
        not in (
            "AWAITING_VISUAL_REFERENCE",
            "AWAITING_KEYFRAMES",
            "AWAITING_STORY_REVIEW",
            "AWAITING_WAN_OUTPUTS",
            "AWAITING_SHOT_REVIEW",
            "AWAITING_MASTER_REVIEW",
            "VISUALS_VERIFIED",
            "VIDEO_VERIFIED",
            *(
                ("PRIVATE_MASTER_ACCEPTED",)
                if draft is None
                else ("DRAFT_MASTER_READY", "REVIEW_REQUIRED")
            ),
        )
    ):
        raise chapter.ChapterStop("unbound media status")
    return report


def run_sequence(
    job_path: Path,
    artifact_root: Path,
    *,
    allow_local_inference: bool = False,
    allow_preproduction: bool = False,
    allow_private_media: bool = False,
    controller: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Advance in source order. Replay approved results with all text producers off."""
    if (
        type(allow_local_inference) is not bool
        or type(allow_preproduction) is not bool
        or type(allow_private_media) is not bool
        or (allow_private_media and not allow_preproduction)
        or (allow_preproduction and not allow_local_inference)
        or scripting._qwen_device() != "cpu"
        or os.environ.get("CODESPACES") == "true"
        or os.environ.get("GITHUB_ACTIONS") == "true"
    ):
        raise chapter.ChapterHostBlocked("sequence requires a private local CPU host")
    if controller is not None:
        _validate_policy(controller["policy"], controller["policy_sha256"])
        _require(
            (not controller["policy"]["draft"] or allow_local_inference)
            and (not controller["policy"]["manifests"] or controller.get("private_workers") is True)
            and (controller["policy"]["media"] is None or controller.get("local_gpu") is True),
            "missing controller permissions",
        )
        job = _snapshot(job_path, artifact_root, controller["policy"])
        _require(content_fingerprint(job) == controller["job"], "job changed before launch")
    else:
        job = pipeline_plan.strict_json(pipeline_plan._read(job_path, pipeline_plan.MAX_JSON))
    rows = job.get("chapters")
    if (
        set(job) != {"schema", "chapters"}
        or job["schema"] != "clipper-private-sequence-v1"
        or not isinstance(rows, list)
        or not 1 <= len(rows) <= 64
    ):
        raise chapter.ChapterStop("invalid private sequence")
    root = artifact_root.resolve(strict=True)
    runner = BookOrchestrator(root)
    base = root / "book-candidates"
    completed: list[dict[str, Any]] = []
    previous = 0
    parent = None
    producer = scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) - {"transfer"} != {
            "config",
            "review",
            "brief_identity",
            "approval",
        }:
            raise chapter.ChapterStop("invalid chapter job")
        raw = pipeline_plan.strict_json(
            pipeline_plan._read(_job_file(root, row["config"]), pipeline_plan.MAX_JSON)
        )
        if controller is not None:
            _require(
                content_fingerprint(raw) == controller["policy"]["configurations"][index],
                "configuration changed during execution",
            )
        with pipeline_plan.profile_scope(raw):
            config = pipeline_plan.validate_config(raw, pipeline_plan.registry())
        requested = config["targets"]
        if (
            len(requested) != 1
            or requested[0] not in {"script", "preproduction", "visuals", "video", "render"}
            or any(v["input"] is not None for v in config["stages"].values())
        ):
            raise chapter.ChapterStop("sequence requires a native chapter configuration")
        target = requested[0]
        media_target = target in {"visuals", "video", "render"}
        if (target != "script" and not allow_preproduction) or (
            media_target and not allow_private_media
        ):
            raise chapter.ChapterHostBlocked("requested chapter target lacks explicit permission")
        if target != "script":
            required = ["narration", "direction"]
            if media_target:
                downstream = ["visuals", "video", "render"]
                required.extend(downstream[: downstream.index(target) + 1])
            if any(not config["stages"][name]["enabled"] for name in required):
                raise chapter.ChapterStop("disabled downstream chapter stage")
        selected = base / "selected-scopes" / f"{config['source_sha256']}.json"
        source = selected_scope.import_chapter(root, selected)
        number = source.chapter_number
        if number <= previous or (parent is not None and source.book.fingerprint != parent):
            raise chapter.ChapterStop(
                "sequence must follow one edition in increasing chapter order"
            )
        previous, parent = number, source.book.fingerprint
        section = base / "section-scopes" / f"{source.section_manifest_sha256}.json"
        evaluation._store(
            base, section, selected_scope._section_manifest(source.ref, source.book, source.work)
        )
        brief_id = row["brief_identity"]
        review = None if row["review"] is None else _job_file(root, row["review"])
        if (review is None and (brief_id is not None or row["approval"] is not None)) or (
            review is not None and not pipeline_plan.is_digest(brief_id)
        ):
            raise chapter.ChapterReviewPending("review requires exact brief identity")

        progress = {"chapter": number, "completed": completed, "publish_eligible": False}
        report: dict[str, Any] = {}
        chapter_runner = runner
        if "transfer" in row:
            report, work = _transfer(root, row, config, selected, section, review, controller)
            if work is None:
                return {**progress, **report}
            chapter_runner = BookOrchestrator(work)
            selected = work / selected.relative_to(root)
            section = work / section.relative_to(root)

        draft: dict[str, Any] | None = None
        if (
            controller is not None
            and controller["policy"]["draft"]
            and review is None
            and not report
        ):
            draft = {
                "policy": controller["policy_sha256"],
                "nli_revision": controller["policy"]["nli_revision"],
            }

        def advance(
            target: str,
            *,
            replay: bool,
            approval: dict[str, Any] | None = None,
            settings: dict[str, Any] = config,
            bundle: Path = selected,
            scope: Path = section,
            review_path: Path | None = review,
            expected: str | None = brief_id,
            worker: BookOrchestrator = chapter_runner,
            device: str | None = report.get("device"),
            assessment: dict[str, Any] | None = draft,
        ) -> dict[str, Any]:
            request = copy.deepcopy(settings)
            request["targets"] = [target]
            media = target == "preproduction"
            for name, stage in request["stages"].items():
                if name in {"visuals", "video", "render", "publish"}:
                    stage["enabled"] = False
                elif name in {"narration", "direction"}:
                    stage["enabled"] = media
                elif name != "source" and (
                    replay
                    or media
                    or (
                        (review_path is not None or (assessment is not None and target != "brief"))
                        and name in {"argument", "audits", "reconcile", "human_review"}
                    )
                    or (target == "brief" and name not in {"argument", "audits", "reconcile"})
                ):
                    stage["enabled"] = False
            return chapter.evaluate_hybrid_chapter(
                worker,
                bundle,
                scope,
                pipeline_config=request,
                review_file=review_path,
                expected_brief_identity=assessment["brief"]
                if assessment and target != "brief"
                else expected,
                draft=assessment if target != "brief" else None,
                script_approval=approval,
                replay_device=device,
                argument_completion=producer,
                audit_completion=producer,
                reconcile_completion=producer,
                adaptation_completion=producer,
                script_completion=producer,
                direction_completion=producer if media else None,
                narration_producer=narration._kokoro_wav if media else None,
                plan=chapter.ChapterPlan(
                    brief_cpu=not replay and target == "brief",
                    adaptation_cpu=not replay and target == "script",
                    script_cpu=not replay and target == "script",
                    direction_cpu=media,
                    kokoro_cpu=media,
                ),
            )

        if review is None:
            waiting = advance("brief", replay=bool(report) or not allow_local_inference)
            if report and report["brief_identity"] != waiting["brief_identity"]:
                raise chapter.ChapterStop("transferred brief replay differs")
            if waiting.get("brief_acceptance_failures"):
                raise chapter.ChapterStop("chapter failed mandatory brief acceptance criteria")
            chapter_host._hybrid_review_packet(chapter_runner, number, waiting)
            hold = {
                **progress,
                "status": "AWAITING_BRIEF_REVIEW",
                "brief_identity": waiting["brief_identity"],
                **({"checkpoint_sha256": report["checkpoint_sha256"]} if report else {}),
            }
            if draft is None:
                return hold
            draft["brief"] = waiting["brief_identity"]
            try:
                generated = advance("script", replay=False)
                draft["script_result_identity"] = generated["final_result_identity"]
                result = advance("script", replay=True)
            except chapter.ChapterReviewPending:
                return {**hold, "reason": "DRAFT_SUPPORT_UNCERTAIN"}
            _require(
                result["final_result_identity"] == draft["script_result_identity"]
                and result["status"] == "PRIVATE_DRAFT_SCRIPT"
                and result["semantic_intervention"] == "AUTOMATED_DRAFT_ONLY",
                "draft replay mismatch",
            )
        else:
            result = advance(
                "script",
                replay=bool(report) or not allow_local_inference or row["approval"] is not None,
            )
        result_id = result["final_result_identity"]
        if report and (
            report["final_result_identity"] != result_id or report["brief_identity"] != brief_id
        ):
            raise chapter.ChapterStop("transferred script replay differs")
        approval = None
        summary: dict[str, Any]
        if draft is not None:
            _require(
                all(
                    result["configured_stage_results"][name] == "REUSED"
                    for name in ("argument", "audits", "reconcile", "adaptation", "script")
                ),
                "draft text was not fully replayed",
            )
            summary = {
                "chapter": number,
                "review": "AUTOMATED_DRAFT_ONLY",
                "result_identity": result_id,
                "draft_review_sha256": result["draft_review_sha256"],
                "replay_receipt": result["configured_execution_receipt_identity"],
            }
        else:
            if row["approval"] is None:
                return {
                    **progress,
                    "status": "AWAITING_SCRIPT_REVIEW",
                    "brief_identity": brief_id,
                    "script_identity": result["script_identity"],
                    "result_identity": result_id,
                }
            approval = pipeline_plan.strict_json(
                pipeline_plan._read(_job_file(root, row["approval"]), 4096)
            )
            approval_key = chapter.verify_script_approval(approval, result_id)
            if result["status"] != "CHAPTER_SCRIPT_READY_UNREVIEWED" or not all(
                result["configured_stage_results"][name] == "REUSED"
                for name in ("argument", "audits", "reconcile", "adaptation", "script")
            ):
                raise chapter.ChapterStop("acceptance requires verified real model replay")
            acceptance = {
                "chapter": number,
                "result_identity": result_id,
                "approval": approval,
                "approval_sha256": approval_key,
                "publish_eligible": False,
                "replay_receipt": result["configured_execution_receipt_identity"],
            }
            key = content_fingerprint(acceptance)
            evaluation._store(base, base / "private-host" / f"accepted-{key}.json", acceptance)
            summary = {"chapter": number, "acceptance_identity": key}
        if allow_preproduction and (controller is None or target != "script"):
            stage_result = advance("preproduction", replay=True, approval=approval)
            if stage_result["status"] != "CHAPTER_PREPRODUCTION_READY_UNREVIEWED":
                raise chapter.ChapterStop("private preproduction requires verified providers")
            summary["preproduction_identity"] = stage_result["final_result_identity"]
            summary["storyboard_identity"] = stage_result["storyboard_identity"]
            if media_target:
                key = stage_result["storyboard_identity"]
                scope = stage_result["chapter_scope_identity"]
                if not pipeline_plan.is_digest(key) or not pipeline_plan.is_digest(scope):
                    raise chapter.ChapterStop("invalid storyboard location")
                board = (
                    chapter_runner.root
                    / "book-candidates"
                    / "chapter-evaluations"
                    / scope
                    / f"storyboard-{key}.json"
                )
                media_root = base / "private-media" / key
                acquisition._private_directory(media_root, private_root=base)
                current = (
                    _media(board, media_root, target, controller=controller)
                    if draft
                    else _media(board, media_root, target)
                )
                expected = {
                    "visuals": "VISUALS_VERIFIED",
                    "video": "VIDEO_VERIFIED",
                    "render": "DRAFT_MASTER_READY" if draft else "PRIVATE_MASTER_ACCEPTED",
                }[target]
                if current["status"] != expected:
                    return {**progress, **current}
                summary["media"] = current
        completed.append(summary)
    return {
        "status": "PRIVATE_DRAFT_READY"
        if any(entry.get("review") == "AUTOMATED_DRAFT_ONLY" for entry in completed)
        else "PRIVATE_MEDIA_COMPLETE"
        if all("media" in entry for entry in completed)
        else "AWAITING_STORY_REVIEW"
        if any("preproduction_identity" in x and "media" not in x for x in completed)
        else "SCRIPTS_ACCEPTED",
        "completed": completed,
        "publish_eligible": False,
    }


def _require(ok: bool, message: str = "invalid autonomous policy") -> None:
    if not ok:
        raise chapter.ChapterStop(message)


def _policy(path: Path, pin: str) -> dict[str, Any]:
    return _validate_policy(pipeline_plan.strict_json(evaluation._read(path, 65536)), pin)


def _validate_policy(policy: dict[str, Any], pin: str) -> dict[str, Any]:
    _require(
        content_fingerprint(policy) == pin
        and set(policy)
        == {
            "schema",
            "configurations",
            "source_rights_confirmed",
            "draft",
            "budget_seconds",
            "max_steps",
            "poll_seconds",
            "max_attempts",
            "manifests",
            "nli_revision",
            "media",
        }
        and policy["schema"] == "clipper-private-controller-v1"
        and policy["source_rights_confirmed"] is True
        and type(policy["draft"]) is bool
    )
    for field, maximum in (
        ("max_steps", 2048),
        ("poll_seconds", 300),
        ("max_attempts", 3),
        ("budget_seconds", 86400),
    ):
        _require(type(policy[field]) is int and 1 <= policy[field] <= maximum)
    for field, maximum in (("manifests", 128), ("configurations", 64)):
        values = policy[field]
        _require(
            isinstance(values, list)
            and len(values) <= maximum
            and all(pipeline_plan.is_digest(x) for x in values)
            and len(values) == len(set(values))
        )
    _require(bool(policy["configurations"]))

    def revision(value: object) -> bool:
        return isinstance(value, str) and re.fullmatch("[a-f0-9]{40}", value) is not None

    _require(
        policy["nli_revision"] is None or (policy["draft"] and revision(policy["nli_revision"]))
    )
    media = policy["media"]
    if media is not None:
        _require(
            policy["draft"]
            and isinstance(media, dict)
            and set(media)
            == {
                "reference",
                "reference_sha256",
                "rights_confirmed",
                "local_gpu",
                "vision_revision",
                "asr_revision",
                "max_generations",
            }
            and isinstance(media["reference"], str)
            and bool(media["reference"])
            and media["rights_confirmed"] is True
            and media["local_gpu"] is True
            and pipeline_plan.is_digest(media["reference_sha256"])
            and revision(media["vision_revision"])
            and revision(media["asr_revision"])
            and type(media["max_generations"]) is int
            and 1 <= media["max_generations"] <= 960
        )
    return policy


def _snapshot(job_path: Path, root: Path, policy: dict[str, Any]) -> dict[str, Any]:
    job = pipeline_plan.strict_json(evaluation._read(job_path, pipeline_plan.MAX_JSON))
    rows = job.get("chapters")
    _require(
        set(job) == {"schema", "chapters"}
        and job["schema"] == "clipper-private-sequence-v1"
        and isinstance(rows, list)
        and len(rows) == len(policy["configurations"]),
        "chapter inventory changed",
    )
    for row, wanted in zip(job["chapters"], policy["configurations"], strict=True):
        _require(isinstance(row, dict))
        raw = pipeline_plan.strict_json(
            evaluation._read(_job_file(root, row.get("config")), pipeline_plan.MAX_JSON)
        )
        _require(content_fingerprint(raw) == wanted, "configuration differs from policy")
        with pipeline_plan.profile_scope(raw):
            pipeline_plan.validate_config(raw, pipeline_plan.registry())
    return job


def _invoke(request: dict[str, Any], seconds: float) -> dict[str, Any]:
    """One private worker in its own process group. No shell or inherited console."""
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    with subprocess.Popen(
        [sys.executable, "-m", "clipper.books.configured_replay"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=env,
        pass_fds=(request["lock"],),
    ) as worker:
        try:
            output, _ = worker.communicate(evaluation._json_bytes(request), timeout=seconds)
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(worker.pid, signal.SIGKILL)
            worker.wait()
            raise
        _require(
            worker.returncode == 0 and len(output) <= pipeline_plan.MAX_JSON,
            "private worker stopped without a verified outcome",
        )
        return pipeline_plan.strict_json(output)


def _watch(job: Path, root: Path, report: dict[str, Any]) -> str:
    # Watch only the input side of a gate. Never poll the model or dump private data.
    changes: list[object] = [evaluation._sha(evaluation._read(job, pipeline_plan.MAX_JSON))]
    board = report.get("storyboard_identity")
    if isinstance(board, str) and pipeline_plan.is_digest(board):
        folder = root / "book-candidates" / "private-media" / board
        for p in sorted(folder.glob("**/*")):
            _require(len(changes) < 4096 and not p.is_symlink(), "unsafe media inventory")
            stat = p.stat()
            changes.append(
                [str(p.relative_to(folder)), stat.st_size, stat.st_mtime_ns, stat.st_ino]
            )
    return content_fingerprint(changes)


def _history(folder: Path, pin: str, scope: str) -> tuple[int, str, float]:
    parent = scope
    number = 0
    started = 0.0
    last = 0.0
    paths = sorted(folder.glob("*.json"))
    _require(len(paths) <= 4096, "controller history exceeds limit")
    for index, path in enumerate(paths):
        kind = "result" if index % 2 else "claim"
        number = index // 2 + 1
        row = pipeline_plan.strict_json(evaluation._read(path, 512000))
        _require(
            path.name == f"{number:04d}-{kind}.json"
            and row.get("parent") == parent
            and row.get("policy") == pin
            and row.get("sequence") == number
            and row.get("event") == kind
            and type(row.get("at")) in (float, int)
            and math.isfinite(row["at"])
            and last <= row["at"] <= time.time()
            and row.get("digest")
            == content_fingerprint({k: v for k, v in row.items() if k != "digest"}),
            "invalid controller journal",
        )
        last = row["at"]
        if not index:
            started = last
        if kind == "result":
            _require(row["outcome"].get("publish_eligible") is False, "invalid controller outcome")
        parent = row["digest"]
    _require(len(paths) % 2 == 0, "unresolved worker claim requires reconciliation")
    head = folder / "HEAD"
    _require(
        (not paths and not head.exists() and not head.is_symlink())
        or (bool(paths) and head.is_file() and evaluation._read(head, 64) == parent.encode()),
        "controller history truncated",
    )
    return number, parent, started


def supervise(
    job_path: Path,
    artifact_root: Path,
    policy_path: Path,
    policy_sha256: str,
    *,
    allow_local_inference: bool = False,
    allow_preproduction: bool = False,
    allow_private_media: bool = False,
    allow_private_workers: bool = False,
    allow_local_gpu: bool = False,
) -> dict[str, Any]:
    """One finite, restartable private sequence with a single writer and durable dispatch claims."""
    import fcntl

    from . import private_modal

    policy = _policy(policy_path, policy_sha256)
    _require(
        type(allow_private_workers) is bool and (not policy["manifests"] or allow_private_workers),
        "managed worker authorization required",
    )
    root = artifact_root.resolve(strict=True)
    flags = {
        "allow_local_inference": allow_local_inference,
        "allow_preproduction": allow_preproduction,
        "allow_private_media": allow_private_media,
    }
    _require(
        all(type(value) is bool for value in flags.values())
        and (not allow_preproduction or allow_local_inference)
        and (not allow_private_media or allow_preproduction)
        and type(allow_local_gpu) is bool
        and (not policy["media"] or (allow_private_media and allow_local_gpu))
        and (not policy["draft"] or allow_local_inference)
        and not any(os.getenv(key) == "true" for key in ("GITHUB_ACTIONS", "CODESPACES"))
        and scripting._qwen_device() == "cpu",
        "private execution permissions required",
    )
    scope = content_fingerprint(
        {
            "policy": policy_sha256,
            "flags": flags,
            "local_gpu": allow_local_gpu,
            "private_workers": allow_private_workers,
        }
    )
    base = root / "book-candidates"
    folder = base / "controllers" / policy_sha256
    acquisition._private_directory(folder, private_root=base)
    with chapter_host._phase_lock_fd(root, 0) as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise chapter.ChapterHostBlocked("another private controller is active") from None
        count, parent, started = _history(folder, policy_sha256, scope)
        deadline = (started or time.time()) + int(policy["budget_seconds"])
        stop = time.monotonic() + deadline - time.time()

        def remaining() -> float:
            left = min(deadline - time.time(), stop - time.monotonic())
            _require(left > 0, "controller time budget exhausted")
            return left

        def record(kind: str, **payload: object) -> None:
            nonlocal parent
            row = {
                "event": kind,
                "at": time.time(),
                "sequence": count,
                "parent": parent,
                "policy": policy_sha256,
                **payload,
            }
            parent = content_fingerprint(row)
            evaluation._store(base, folder / f"{count:04d}-{kind}.json", {**row, "digest": parent})
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as marker:
                marker.write(parent.encode())
                marker.flush()
                os.fsync(marker.fileno())
            os.replace(marker.name, folder / "HEAD")
            private_modal.Journal.sync(folder)

        while True:
            remaining()
            _require(count < policy["max_steps"], "controller step budget exhausted")
            job = _snapshot(job_path, root, policy)
            job_id = content_fingerprint(job)
            count += 1
            record("claim", job=job_id)
            request = {
                "lock": fd,
                "job_path": str(job_path.resolve(strict=True)),
                "root": str(root),
                "policy": policy,
                "policy_sha256": policy_sha256,
                "job": job_id,
                "flags": flags,
                "deadline": deadline,
                "local_gpu": allow_local_gpu,
                "private_workers": allow_private_workers,
            }
            result = _invoke(request, remaining())
            remaining()
            status = result.get("status")
            if (
                status == "AWAITING_BRIEF_REVIEW"
                and result.get("reason") == "DRAFT_SUPPORT_UNCERTAIN"
            ):
                status = "REVIEW_REQUIRED"
                result["status"] = status
            _require(
                isinstance(status, str)
                and result.get("publish_eligible") is False
                and (
                    status.startswith("AWAITING_")
                    or status
                    in {
                        "SCRIPTS_ACCEPTED",
                        "PRIVATE_MEDIA_COMPLETE",
                        "PRIVATE_DRAFT_READY",
                        "REVIEW_REQUIRED",
                    }
                ),
                "unexpected private worker outcome",
            )
            record("result", outcome=result)
            if status in {
                "SCRIPTS_ACCEPTED",
                "PRIVATE_MEDIA_COMPLETE",
                "PRIVATE_DRAFT_READY",
                "REVIEW_REQUIRED",
            } or (status == "AWAITING_STORY_REVIEW" and "storyboard_identity" not in result):
                _require(
                    content_fingerprint(_snapshot(job_path, root, policy)) == job_id,
                    "job changed during final verification",
                )
                return {**result, "steps": count, "policy_sha256": policy_sha256}
            stamp = _watch(job_path, root, result)
            while content_fingerprint(_snapshot(job_path, root, policy)) == job_id and (
                _watch(job_path, root, result) == stamp
            ):
                time.sleep(min(remaining(), policy["poll_seconds"]))
                remaining()


def _child() -> None:
    request = pipeline_plan.strict_json(sys.stdin.buffer.read(131072))
    policy = _validate_policy(request["policy"], request["policy_sha256"])
    _require(
        (not policy["media"] or request["local_gpu"] is True)
        and (not policy["manifests"] or request["private_workers"] is True)
    )
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        report = run_sequence(
            Path(request["job_path"]), Path(request["root"]), controller=request, **request["flags"]
        )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    _child()
