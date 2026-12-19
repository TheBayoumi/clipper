"""Build episode-two clean master exclusively from source-bound cached Wan shots."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Any

import book_audio_timeline as timeline
import book_timeline_assemble as editor
from wan_shared_shot_cache import verified_wan_output


def build_assets(root: Path) -> dict[str, Any]:
    source = root / "source"
    edl = json.loads((source / "audio-locked-edl.json").read_text(encoding="utf-8"))
    renders = json.loads((source / "render-jobs.json").read_text(encoding="utf-8"))
    if renders["edl_fingerprint"] != edl["fingerprint"]:
        raise editor.AssemblyError("episode-two video requests belong to a different EDL")
    if len(edl["shots"]) != len(renders["jobs"]):
        raise editor.AssemblyError("partial video render cannot be assembled")
    # FP-18: the render jobs were built from an approved brief. Refuse a job list
    # whose brief identity is missing, or no longer the one the brief carries.
    brief = json.loads((source / "brief.json").read_text(encoding="utf-8"))
    recorded = brief.get("brief_sha256")
    if not isinstance(recorded, str) or not recorded:
        raise editor.AssemblyError("approved director briefs carry no contract-time identity")
    if renders.get("brief_sha256") != recorded:
        raise editor.AssemblyError("video requests were built from a different brief")
    plan = json.loads((source / "director-plan.json").read_text(encoding="utf-8"))
    # FP-18: the render matrix names the validated plan, and every render-driving
    # input in it is the plan's own, so a job list cannot carry edited prompts.
    plan_fingerprint = plan.get("fingerprint")
    if not isinstance(plan_fingerprint, str) or not plan_fingerprint:
        raise editor.AssemblyError("validated plan carries no fingerprint")
    if renders.get("plan_sha256") != plan_fingerprint:
        raise editor.AssemblyError("video requests were built from a different plan")
    if plan.get("brief_sha256") != recorded:
        raise editor.AssemblyError("validated plan belongs to a different approved brief")
    chapter = edl.get("schema") == timeline.CHAPTER_SCHEMA
    if chapter != ("storyboard_identity" in brief):
        raise editor.AssemblyError("chapter storyboard and timeline type disagree")
    if chapter and (
        recorded != timeline.digest({k: v for k, v in brief.items() if k != "brief_sha256"})
        or plan_fingerprint
        != timeline.digest({k: v for k, v in plan.items() if k != "fingerprint"})
        or edl.get("episode_id") != brief["storyboard_identity"]
        or edl.get("plan_sha256") != plan_fingerprint
        or edl["shots"] != plan["shots"]
        or renders["jobs"] != plan["render_inputs"]
    ):
        raise editor.AssemblyError("chapter storyboard no longer matches approved inputs")
    inputs = plan.get("render_inputs")
    if not isinstance(inputs, list) or len(inputs) != len(renders["jobs"]):
        raise editor.AssemblyError("validated plan carries no matching render inputs")
    for job, entry in zip(renders["jobs"], inputs, strict=True):
        if (
            job.get("id") != entry.get("id")
            or job.get("frame") != entry.get("frame")
            or job.get("prompt") != entry.get("prompt")
        ):
            raise editor.AssemblyError("render job is not the plan's own input")
    results: list[dict[str, Any]] = []
    for shot, job in zip(edl["shots"], renders["jobs"], strict=True):
        if shot["id"] != job["id"]:
            raise editor.AssemblyError("render source and audio lock disagree")
        index = job["index"]
        if type(index) is not int or index < 0:
            raise editor.AssemblyError("render index must be a nonnegative integer")
        folder = root / "rendered" / f"shot-{index:02d}"
        video = folder / "wan-s2v-candidate.mp4"
        evidence = folder / "model-evidence.json"
        frame = source / "frames" / job["frame"]
        audio = source / job["audio"]
        if chapter:
            sid = shot["source_shot_id"]
            if (
                not re.fullmatch(r"shot-[0-9]{3}", sid)
                or job["frame"] != f"{sid}.png"
                or job["audio"] != f"shot-{index:02d}.wav"
                or index != len(results)
                or job["seed"] != 1842 + index
                or timeline.file_sha(frame) != brief["approval"]["reference_sha256"][sid]
            ):
                raise editor.AssemblyError("chapter render inputs differ from approved references")
        if (
            not frame.is_file()
            or not audio.is_file()
            or job["audio_sha256"] != timeline.file_sha(audio)
            or not verified_wan_output(
                video,
                evidence,
                timeline.file_sha(frame),
                timeline.file_sha(audio),
                job["prompt"],
                job["seed"],
            )
        ):
            raise editor.AssemblyError(
                f"shot {shot['id']} is not a verified current-input Wan asset"
            )
        review_path = folder / "creative-review.json"
        results.append(
            {
                "shot_id": shot["id"],
                "path": str(video),
                "sha256": timeline.file_sha(video),
                "source_start_frame": 0,
                "evidence_path": str(evidence),
                "evidence_sha256": timeline.file_sha(evidence),
                "reference_sha256": timeline.file_sha(frame),
                "review_path": str(review_path),
                "review_sha256": timeline.file_sha(review_path) if review_path.is_file() else "",
            }
        )
    return {
        "schema": editor.ASSETS_SCHEMA,
        "edl_fingerprint": edl["fingerprint"],
        "assets": results,
    }


def _evidence(path: Path, maximum: int = 256000) -> dict[str, Any]:
    from clipper.books import evaluation, pipeline_plan

    return pipeline_plan.strict_json(evaluation._read(path, maximum))


def _seal_sources(board: Path, approval: Path, source: Path) -> dict[str, Any]:
    """Rebuild from the approved audio and references before accepting a cached matrix."""
    from book_episode_two_prepare import chapter_jobs

    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        fresh = Path(tmp) / "locked"
        chapter_jobs(board, approval, fresh)
        if not source.exists():
            fresh.rename(source)
        else:
            for entry in fresh.rglob("*"):
                if entry.is_file():
                    existing = source / entry.relative_to(fresh)
                    if (
                        not existing.is_file()
                        or existing.stat().st_size != entry.stat().st_size
                        or timeline.file_sha(entry) != timeline.file_sha(existing)
                    ):
                        raise editor.AssemblyError("cached media inputs changed")
    return _evidence(source / "audio-locked-edl.json", 16_000_000)


def _finish(root: Path, edl: dict[str, Any], assets: dict[str, Any]) -> dict[str, Any]:
    """Verify each shot approval again on resume and bind final review to immutable bytes."""
    from clipper.books import evaluation

    out = root / "final"
    audio = root / "source" / "full-kokoro.wav"
    master = out / "clean-master.mp4"
    receipt = out / "clean-master-evidence.json"
    asset_key = timeline.digest(assets)
    if out.exists():
        prior = _evidence(out / "verified-shot-assets.json", 4_000_000)
        result = _evidence(receipt)
        if (
            prior != assets
            or result.get("edl_fingerprint") != edl["fingerprint"]
            or result.get("original_audio_sha256") != timeline.file_sha(audio)
            or result.get("video_sha256") != timeline.file_sha(master)
            or result.get("publish_eligible") is not False
        ):
            raise editor.AssemblyError("stale private master")
        editor._prepare(edl, audio, assets)
        duration = editor.verify_master(master, edl)
        if result != editor.master_evidence(edl, audio, master, duration):
            raise editor.AssemblyError("stale private master evidence")
    else:
        with tempfile.TemporaryDirectory(dir=root) as temp:
            staging = Path(temp) / "final"
            evaluation._store(root, staging / "verified-shot-assets.json", assets)
            result = editor.assemble(edl, audio, assets, staging)
            staging.rename(out)
    binding = {
        "storyboard_identity": edl["episode_id"],
        "edl_fingerprint": edl["fingerprint"],
        "assets_sha256": asset_key,
        "video_sha256": result["video_sha256"],
    }
    review = root / "final-review.json"
    if not review.exists():
        return {**binding, "status": "AWAITING_MASTER_REVIEW"}
    approval = _evidence(review)
    if (
        approval.get("schema") != "clipper-private-master-review-v1"
        or approval.get("decision") != "ACCEPT_PRIVATE_MASTER"
        or not isinstance(approval.get("reviewer"), str)
        or not approval["reviewer"].strip()
        or any(approval.get(k) != v for k, v in binding.items())
        or approval.get("publish_eligible") is not False
    ):
        raise editor.AssemblyError("exact final master review required")
    return {
        **binding,
        "status": "PRIVATE_MASTER_ACCEPTED",
        "review_sha256": timeline.digest(approval),
    }


def advance_media(board_path: Path, root: Path, target: str) -> dict[str, Any]:
    """Advance local media only. No dispatch, inferred approvals, or publication."""
    from wan_keyframe_contract import chapter_requests, verified_local_keyframe

    from clipper.books import evaluation

    if (
        target not in {"visuals", "video", "render"}
        or root.resolve() != root
        or not root.is_dir()
        or board_path.resolve() != board_path
        or any(x.is_symlink() for x in root.rglob("*"))
    ):
        raise editor.AssemblyError("invalid private media location or target")
    board = _evidence(board_path, 4_000_000)
    key = timeline.digest(board)
    if (
        board_path.name != f"storyboard-{key}.json"
        or board.get("schema") != "clipper-private-chapter-storyboard-v1"
        or board.get("publish_eligible") is not False
        or board["result"].get("publish_eligible") is not False
        or board["preproduction_identity"] != timeline.digest(board["result"])
        or not 1 <= len(board["shots"]) <= 80
    ):
        raise editor.AssemblyError("invalid private storyboard")
    common = {"storyboard_identity": key, "publish_eligible": False}
    approval = root / "story-approval.json"
    reference = root / "reference-approval.json"
    requests = root / "keyframe-requests.json"
    frames = root / "frames"
    if reference.exists() or requests.exists():
        jobs = chapter_requests(root / "reference.png", board, _evidence(reference))
        evaluation._store(
            root, requests, {"schema": "clipper-chapter-visuals-v1", "jobs": jobs, **common}
        )
        missing = 0
        for job in jobs:
            pic = frames / (job["shot_id"] + ".png")
            manifest = pic.with_suffix(".json")
            if not pic.exists() and not manifest.exists():
                missing += 1
            elif not verified_local_keyframe(pic, manifest, job):
                raise editor.AssemblyError("unverified keyframe")
        if missing:
            return {
                **common,
                "status": "AWAITING_KEYFRAMES",
                "remaining": missing,
                "jobs": len(jobs),
            }
    elif not approval.exists():
        return {**common, "status": "AWAITING_VISUAL_REFERENCE"}
    if not approval.exists():
        return {**common, "status": "AWAITING_STORY_REVIEW"}
    source = root / "source"
    if target == "visuals":
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            _seal_sources(board_path, approval, Path(tmp) / "source")
        return {**common, "status": "VISUALS_VERIFIED", "frames": len(board["shots"])}
    edl = _seal_sources(board_path, approval, source)
    count = len(edl["shots"])
    common.update(jobs=count, edl_fingerprint=edl["fingerprint"])
    locations = [root / "rendered" / f"shot-{i:02d}" for i in range(count)]
    for folder in locations:
        if (folder / "model-evidence.json").exists() != (folder / "wan-s2v-candidate.mp4").exists():
            raise editor.AssemblyError("incomplete provider submission requires reconciliation")
    missing = sum(not (folder / "model-evidence.json").exists() for folder in locations)
    if missing:
        return {**common, "status": "AWAITING_WAN_OUTPUTS", "remaining": missing}
    assets = build_assets(root)
    if any(not entry["review_sha256"] for entry in assets["assets"]):
        return {**common, "status": "AWAITING_SHOT_REVIEW"}
    if target == "video":
        editor._prepare(edl, source / "full-kokoro.wav", assets)
        return {**common, "status": "VIDEO_VERIFIED", "assets_sha256": timeline.digest(assets)}
    return {**common, **_finish(root, edl, assets)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--chapter-board", type=Path)
    parser.add_argument("--target", choices=("visuals", "video", "render"))
    args = parser.parse_args()
    if args.chapter_board is not None or args.target is not None:
        if args.chapter_board is None or args.target is None:
            parser.error("chapter board and target must be supplied together")
        try:
            print(json.dumps(advance_media(args.chapter_board, args.root, args.target)))
        except Exception:
            parser.exit(2, "private media verification stopped\n")
        return
    source = args.root / "source"
    edl = json.loads((source / "audio-locked-edl.json").read_text(encoding="utf-8"))
    assets = build_assets(args.root)
    out = args.root / "final"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "verified-shot-assets.json"
    manifest.write_text(json.dumps(assets, indent=2) + "\n", encoding="utf-8")
    result = editor.assemble(edl, source / "full-kokoro.wav", assets, out)
    print(
        json.dumps(
            {
                "episode_id": result["episode_id"],
                "mp4": str(out / "clean-master.mp4"),
                "duration_seconds": result["duration_seconds"],
                "shot_count": result["shot_count"],
                "sha256": result["video_sha256"],
                "publish_eligible": False,
            }
        )
    )


if __name__ == "__main__":
    main()
