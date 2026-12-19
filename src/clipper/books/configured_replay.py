"""Private native replay and explicit local chapter execution with human checkpoints."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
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
) -> tuple[dict[str, Any], Path | None]:
    """Build CPU/L4 phase inputs or verify their returned checkpoint. Never dispatch."""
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
    if descriptor["report"] is None:
        return {
            "status": f"AWAITING_PRIVATE_{target.upper()}",
            "manifest_sha256": digest,
            "input_sha256": key,
            "accelerator": manifest["accelerator"],
        }, None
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


def _media(board: Path, root: Path, target: str) -> dict[str, Any]:
    """Invoke only the checked-in CPU bridge. Keep private diagnostics off the console."""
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
            ],
            cwd=checkout,
            env={**os.environ, "PYTHONPATH": str(checkout / "src")},
            capture_output=True,
            check=True,
            timeout=3600,
        )
        report = pipeline_plan.strict_json(output.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise chapter.ChapterStop("private chapter media verification failed") from None
    if (
        report.get("publish_eligible") is not False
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
            "PRIVATE_MASTER_ACCEPTED",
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
    for row in rows:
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
            report, work = _transfer(root, row, config, selected, section, review)
            if work is None:
                return {**progress, **report}
            chapter_runner = BookOrchestrator(work)
            selected = work / selected.relative_to(root)
            section = work / section.relative_to(root)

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
                        review_path is not None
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
                expected_brief_identity=expected,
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
            return {
                **progress,
                "status": "AWAITING_BRIEF_REVIEW",
                "brief_identity": waiting["brief_identity"],
                **({"checkpoint_sha256": report["checkpoint_sha256"]} if report else {}),
            }
        result = advance(
            "script",
            replay=bool(report) or not allow_local_inference or row["approval"] is not None,
        )
        result_id = result["final_result_identity"]
        if report and (
            report["final_result_identity"] != result_id or report["brief_identity"] != brief_id
        ):
            raise chapter.ChapterStop("transferred script replay differs")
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
        if allow_preproduction:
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
                current = _media(board, media_root, target)
                expected = {
                    "visuals": "VISUALS_VERIFIED",
                    "video": "VIDEO_VERIFIED",
                    "render": "PRIVATE_MASTER_ACCEPTED",
                }[target]
                if current["status"] != expected:
                    return {**progress, **current}
                summary["media"] = current
        completed.append(summary)
    return {
        "status": "PRIVATE_MEDIA_COMPLETE"
        if all("media" in entry for entry in completed)
        else "AWAITING_STORY_REVIEW"
        if allow_preproduction
        else "SCRIPTS_ACCEPTED",
        "completed": completed,
        "publish_eligible": False,
    }
