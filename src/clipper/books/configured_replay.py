"""Private native replay and explicit local chapter execution with human checkpoints."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

from clipper.stage_contracts import content_fingerprint

from . import chapter, chapter_host, evaluation, narration, pipeline_plan, scripting, selected_scope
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


def run_sequence(
    job_path: Path,
    artifact_root: Path,
    *,
    allow_local_inference: bool = False,
    allow_preproduction: bool = False,
) -> dict[str, Any]:
    """Advance in source order. Replay approved results with all text producers off."""
    if (
        type(allow_local_inference) is not bool
        or type(allow_preproduction) is not bool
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
        if not isinstance(row, dict) or set(row) != {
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
        if config["targets"] != ["script"] or any(
            v["input"] is not None for v in config["stages"].values()
        ):
            raise chapter.ChapterStop("sequence requires a native script configuration")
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
        ) -> dict[str, Any]:
            request = copy.deepcopy(settings)
            request["targets"] = [target]
            media = target == "preproduction"
            for name, stage in request["stages"].items():
                if name in {"narration", "direction"}:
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
                runner,
                bundle,
                scope,
                pipeline_config=request,
                review_file=review_path,
                expected_brief_identity=expected,
                script_approval=approval,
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

        progress = {"chapter": number, "completed": completed, "publish_eligible": False}
        if review is None:
            waiting = advance("brief", replay=not allow_local_inference)
            chapter_host._hybrid_review_packet(runner, number, waiting)
            return {
                **progress,
                "status": "AWAITING_BRIEF_REVIEW",
                "brief_identity": waiting["brief_identity"],
            }
        result = advance("script", replay=not allow_local_inference or row["approval"] is not None)
        result_id = result["final_result_identity"]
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
        completed.append(summary)
    return {
        "status": "AWAITING_STORY_REVIEW" if allow_preproduction else "SCRIPTS_ACCEPTED",
        "completed": completed,
        "publish_eligible": False,
    }
