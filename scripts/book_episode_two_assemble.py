"""Build episode-two clean master exclusively from source-bound cached Wan shots."""

from __future__ import annotations

import argparse
import json
import re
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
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
