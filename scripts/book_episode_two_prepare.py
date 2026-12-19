"""Source-backed Atomic Habits episode-two CPU preparation (no Modal inference).

Contract -> cached Kokoro baritone -> Whisper timestamps -> immutable dynamic EDL.
GPU render is a separate workflow job gated by these artifacts.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import tempfile
import wave
from pathlib import Path
from typing import Any

import book_ai_director as director
import book_audio_timeline as timeline
import book_episode_selection as chooser
from book_shot_review import intro_text_from_book_metadata

MODEL = "hexgrad/Kokoro-82M"
REVISION = "v1.0"
VOICE = "am_adam"
SPEED = 0.98
PAUSE = 0.14
FPS = 24


class EpisodeTwoError(ValueError):
    """Refuse unsupported narration, mismatched evidence or guessed timestamps."""


def write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise EpisodeTwoError(f"expected a JSON object: {path}")
    return result


def build_contract(
    brief: dict[str, Any], catalog: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if (
        brief.get("schema") != "clipper-episode-brief-v1"
        or brief.get("publish_eligible") is not False
    ):
        raise EpisodeTwoError("unsupported editorial brief or publication gate")
    selection = chooser.choose_lesson(
        catalog,
        book_id=brief["book_id"],
        lesson_id=brief["lesson_id"],
        angle_id=brief["angle_id"],
    )
    if selection["episode_id"] != brief.get("episode_id"):
        raise EpisodeTwoError("lesson identity is not catalog-verified")
    if selection["lesson"]["claim_source_url"] != brief["source_url"]:
        raise EpisodeTwoError("source reference is not authoritative")
    script = brief["script"]
    request = director.build_request(selection, script)
    specs = brief.get("shot_briefs")
    if not isinstance(specs, list):
        raise EpisodeTwoError("no AI director shot briefs")
    words = [w for section in request["narrative_sections"] for w in section["narration"].split()]
    shots: list[dict[str, Any]] = []
    cursor = 0
    for index, spec in enumerate(specs):
        section_index = spec["scene_index"]
        if type(section_index) is not int or section_index not in range(
            len(request["narrative_sections"])
        ):
            raise EpisodeTwoError("unknown narrative section")
        section = request["narrative_sections"][section_index]
        if cursor < section["start_word"] or cursor >= section["end_word"]:
            raise EpisodeTwoError("shot briefs skip or duplicate narrative sections")
        split = spec.get("cut_after_words")
        if split is not None and (type(split) is not int or split < 3):
            raise EpisodeTwoError("split marker must be at least three words")
        end = cursor + split if split is not None else section["end_word"]
        if end > section["end_word"] or end <= cursor:
            raise EpisodeTwoError("director split is beyond narration section")
        role = spec["role"]
        frame = spec["reference_name"]
        if not isinstance(frame, str) or not re.fullmatch(r"[a-z_]+", frame):
            raise EpisodeTwoError("invalid verified character-reference name")
        shots.append(
            {
                "id": f"shot-{index:02d}",
                "role": role,
                "scene_index": section_index,
                "start_word": cursor,
                "end_word": end,
                "narration_text": " ".join(words[cursor:end]),
                "renderer": "s2v",
                "character_action": spec["character_action"],
                "camera": spec["camera"],
                "setting": spec["setting"],
                "emotion": spec["emotion"],
                "required_objects": spec["required_objects"],
                "source_evidence": request["approved_claims"] if section_index == 1 else [],
                "qa_criteria": spec["qa_criteria"],
            }
        )
        cursor = end
    candidate = {
        "schema": director.PLAN_SCHEMA,
        "request_fingerprint": request["fingerprint"],
        "shots": shots,
    }
    plan = director.validate_plan(request, candidate)
    return selection, request, plan


BRIEF_DIGEST_FIELD = "brief_sha256"


def brief_identity(brief: dict[str, Any]) -> str:
    """The identity of the approved shot briefs, from their own content (FP-18).

    The brief is the artifact a human approved. The render matrix and the cache
    key are derived from it, so the digest is taken here, at contract time, over
    every field the render reads, and the seal refuses a brief that no longer
    matches it.
    """
    return timeline.digest(
        {key: value for key, value in brief.items() if key != BRIEF_DIGEST_FIELD}
    )


PROMPT_TEMPLATE = (
    "Same exact stylized dark curly-haired host wearing black rectangular "
    "glasses and charcoal hoodie as reference image. Cinematic natural "
    "physical actions and synchronized narration; never change identity, "
    "outfit, or the warm studio layout. {character_action}. Camera: {camera}. "
    "Set: {setting}. Emotion: {emotion}. No added captions, floating text, "
    "overlays or new characters."
)


def render_inputs(plan: dict[str, Any], brief: dict[str, Any]) -> list[dict[str, Any]]:
    """The plan's own render-driving inputs (FP-18).

    The prompt is derived from the validated plan's shots, not from the mutable
    brief, so the render matrix reads only fields the plan's fingerprint covers.
    The brief supplies the approved reference frame, and the plan carries the
    brief's contract-time identity, so the frame name is bound too.
    """
    specs = brief["shot_briefs"]
    shots = plan["shots"]
    if len(specs) != len(shots):
        raise EpisodeTwoError("plan shots differ from approved director briefs")
    return [
        {
            "id": shot["id"],
            "frame": spec["reference_name"] + ".png",
            "prompt": PROMPT_TEMPLATE.format(
                character_action=shot["character_action"],
                camera=shot["camera"],
                setting=shot["setting"],
                emotion=shot["emotion"],
            ),
        }
        for shot, spec in zip(shots, specs, strict=True)
    ]


def bind_plan(plan: dict[str, Any], brief: dict[str, Any]) -> dict[str, Any]:
    """Bind the approved brief and its render inputs into the validated plan."""
    bound = dict(plan)
    bound[BRIEF_DIGEST_FIELD] = brief[BRIEF_DIGEST_FIELD]
    bound["render_inputs"] = render_inputs(plan, brief)
    bound["fingerprint"] = timeline.digest(
        {key: value for key, value in bound.items() if key != "fingerprint"}
    )
    return bound


def contract(brief: Path, catalog: Path, target: Path) -> None:
    root = load(brief)
    root[BRIEF_DIGEST_FIELD] = brief_identity(root)
    selection, request, plan = build_contract(root, load(catalog))
    plan = bind_plan(plan, root)
    write(target / "selection.json", selection)
    write(target / "director-request.json", request)
    write(target / "director-plan.json", plan)
    write(target / "script.json", root["script"])
    write(target / "brief.json", root)
    print(
        json.dumps(
            {
                "episode_id": selection["episode_id"],
                "shot_count": plan["shot_count"],
                "words": request["total_words"],
                "script_sha256": request["script_sha256"],
                "no_gpu": True,
            }
        )
    )


def synthesize(target: Path, cache: Path) -> None:
    import numpy as np
    import soundfile as sf

    script = load(target / "script.json")
    request = load(target / "director-request.json")
    scenes = script["scenes"]
    if timeline.digest(script) != request["script_sha256"]:
        raise EpisodeTwoError("script was changed after director review")
    from wan_full_book_voice import make_wav, pcm

    cache.mkdir(parents=True, exist_ok=True)
    pipeline = None
    frames = bytearray()
    for index, scene in enumerate(scenes):
        text = scene["narration"]
        identity = {
            "text": text,
            "model": MODEL,
            "revision": REVISION,
            "voice_id": VOICE,
            "style": "original_warm_low_cinematic_baritone",
            "speed": SPEED,
        }
        key = timeline.digest(identity)
        cached = cache / f"{key}.wav"
        if cached.is_file():
            samples = pcm(cached.read_bytes())
            print(f"KOKORO_CACHE_VERIFIED scene={index}")
        else:
            if pipeline is None:
                from kokoro import KPipeline

                pipeline = KPipeline(lang_code="a", repo_id=MODEL)
            segments = [
                np.asarray(audio, dtype=np.float32)
                for _, _, audio in pipeline(text, voice=VOICE, speed=SPEED)
            ]
            if not segments:
                raise EpisodeTwoError("Kokoro produced no narration")
            arr = np.concatenate(segments)
            if arr.ndim != 1 or not np.isfinite(arr).all():
                raise EpisodeTwoError("Kokoro produced invalid samples")
            import io

            buffer = io.BytesIO()
            sf.write(buffer, np.clip(arr, -1, 1), timeline.RATE, format="WAV", subtype="PCM_16")
            samples = pcm(buffer.getvalue())
            cached.write_bytes(make_wav(samples))
            print(f"KOKORO_GENERATED scene={index}")
        frames.extend(samples)
        if index < len(scenes) - 1:
            frames.extend(b"\0\0" * round(PAUSE * timeline.RATE))
    audio_path = target / "full-kokoro.wav"
    audio_path.write_bytes(make_wav(bytes(frames)))
    duration_frames, wav_sha = timeline.inspect_audio(audio_path)
    words = [
        word for section in request["narrative_sections"] for word in section["narration"].split()
    ]
    voice = {
        "model": MODEL,
        "revision": REVISION,
        "voice_id": VOICE,
        "style": "original_warm_low_cinematic_baritone",
        "speed": SPEED,
        "text_sha256": timeline.digest(" ".join(words)),
        "wav_sha256": wav_sha,
    }
    write(target / "voice.json", voice)
    print(
        json.dumps(
            {"audio_locked": True, "seconds": duration_frames / timeline.RATE, "sha256": wav_sha}
        )
    )


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def align(target: Path) -> None:
    """Use real Whisper timestamps, never text-length or silence heuristics."""
    from faster_whisper import WhisperModel

    request = load(target / "director-request.json")
    audio_path = target / "full-kokoro.wav"
    frames, wav_sha = timeline.inspect_audio(audio_path)
    model = WhisperModel("small.en", device="cpu", compute_type="int8")
    script_words = [
        word for section in request["narrative_sections"] for word in section["narration"].split()
    ]
    segments, info = model.transcribe(
        str(audio_path),
        language="en",
        beam_size=4,
        word_timestamps=True,
        vad_filter=False,
        initial_prompt=" ".join(script_words),
        condition_on_previous_text=False,
    )
    recognized = [
        word
        for segment in segments
        for word in segment.words or ()
        if word.start is not None and word.end is not None and normalize(word.word)
    ]
    if len(recognized) != len(script_words):
        raise EpisodeTwoError(
            f"word alignment is not one-to-one: original={len(script_words)}, "
            f"transcribed={len(recognized)}, "
            f"probability={getattr(info, 'language_probability', None)}"
        )
    stamps = []
    previous = 0
    for index, (expected, found) in enumerate(zip(script_words, recognized, strict=True)):
        if normalize(expected) != normalize(found.word):
            raise EpisodeTwoError(
                f"Whisper word mismatch at index {index}: script={expected!r}, "
                f"recognized={found.word!r}"
            )
        start = round(float(found.start) * timeline.RATE)
        end = round(float(found.end) * timeline.RATE)
        if previous > start or not 0 <= start < end <= frames:
            raise EpisodeTwoError(f"non-monotonic acoustic alignment at word {index}")
        stamps.append({"text": expected, "start_sample": start, "end_sample": end})
        previous = end
    output = {
        "audio_sha256": wav_sha,
        "script_sha256": request["script_sha256"],
        "aligner_model": "faster-whisper-small.en",
        "aligner_revision": "faster-whisper-1.2.1",
        "words": stamps,
    }
    write(target / "alignment.json", output)
    print(json.dumps({"whisper_word_matches": len(stamps), "strict": True}))


def verified_brief(target: Path) -> dict[str, Any]:
    """The approved brief, proven unchanged since contract time (FP-18)."""
    brief = load(target / "brief.json")
    recorded = brief.get(BRIEF_DIGEST_FIELD)
    if not isinstance(recorded, str) or not recorded:
        raise EpisodeTwoError("approved director briefs carry no contract-time identity")
    if brief_identity(brief) != recorded:
        raise EpisodeTwoError("approved director briefs changed after the contract was sealed")
    return brief


def render_jobs_payload(
    jobs: list[dict[str, Any]], edl_fingerprint: str, brief_sha256: str, plan_sha256: str
) -> dict[str, Any]:
    """The render matrix the workflow renders and keys its cache on (FP-18)."""
    return {
        "jobs": jobs,
        "edl_fingerprint": edl_fingerprint,
        "brief_sha256": brief_sha256,
        "plan_sha256": plan_sha256,
    }


def verified_master_pcm(audio: Path, locked_sha256: str) -> bytes:
    """The master PCM, proven to be the bytes the audio lock measured (FP-16).

    A WAV header's declared frame count is not evidence that those samples
    exist. The same read is measured and then sliced, so validation and
    consumption cannot disagree about which bytes are the master.
    """
    with wave.open(str(audio), "rb") as recording:
        declared = recording.getnframes()
        pcm = recording.readframes(declared)
    if len(pcm) != declared * 2:
        raise EpisodeTwoError("master narration is shorter than its declared frame count")
    measured, measured_sha = timeline.inspect_audio(audio)
    if measured != declared or measured_sha != locked_sha256:
        raise EpisodeTwoError("master narration changed after the audio lock")
    return pcm


def seal(target: Path) -> None:
    brief = verified_brief(target)
    request = load(target / "director-request.json")
    plan = load(target / "director-plan.json")
    if plan.get(BRIEF_DIGEST_FIELD) != brief[BRIEF_DIGEST_FIELD]:
        raise EpisodeTwoError("validated plan belongs to a different approved brief")
    if timeline.digest(
        {key: value for key, value in plan.items() if key != "fingerprint"}
    ) != plan.get("fingerprint"):
        raise EpisodeTwoError("validated plan no longer matches its own fingerprint")
    audio = target / "full-kokoro.wav"
    edl = timeline.build_timeline(
        request,
        plan,
        audio,
        load(target / "voice.json"),
        load(target / "alignment.json"),
    )
    briefs = brief["shot_briefs"]
    if len(briefs) != len(edl["shots"]):
        raise EpisodeTwoError("sealed shot count differs from approved director briefs")
    for shot, spec in zip(edl["shots"], briefs, strict=True):
        if spec["reference_name"] == "book_intro":
            shot["keyframe_name"] = "book_intro"
            shot["required_on_screen_text"] = intro_text_from_book_metadata(
                {"title": request["book_title"], "author": request["book_author"]}
            )
    edl["fingerprint"] = timeline.digest(
        {key: value for key, value in edl.items() if key != "fingerprint"}
    )
    write(target / "audio-locked-edl.json", edl)
    pcm = verified_master_pcm(audio, edl["audio"]["sha256"])
    render_jobs: list[dict[str, Any]] = []
    inputs = plan["render_inputs"]
    if len(inputs) != len(edl["shots"]):
        raise EpisodeTwoError("plan render inputs differ from the locked EDL")
    for index, (shot, entry) in enumerate(zip(edl["shots"], inputs, strict=True)):
        start, end = shot["start_sample"], shot["end_sample"]
        shot_audio = target / f"shot-{index:02d}.wav"
        with wave.open(str(shot_audio), "wb") as recording:
            recording.setnchannels(1)
            recording.setsampwidth(2)
            recording.setframerate(timeline.RATE)
            recording.writeframes(pcm[start * 2 : end * 2])
        render_jobs.append(
            {
                "id": shot["id"],
                "index": index,
                "frame": entry["frame"],
                "audio": shot_audio.name,
                "prompt": entry["prompt"],
                "seed": 1842 + index,
                "audio_sha256": timeline.file_sha(shot_audio),
                "duration_seconds": round((end - start) / timeline.RATE, 6),
            }
        )
    write(
        target / "render-jobs.json",
        render_jobs_payload(
            render_jobs,
            edl["fingerprint"],
            brief[BRIEF_DIGEST_FIELD],
            plan["fingerprint"],
        ),
    )
    print(
        json.dumps(
            {
                "episode_id": edl["episode_id"],
                "shots": len(render_jobs),
                "source_audio_sha256": edl["audio"]["sha256"],
                "ready_for_cached_or_paid_visual_render": True,
            }
        )
    )


def _pcm(output: Path, samples: bytes) -> None:
    with wave.open(str(output), "wb") as wav:
        wav.setparams((1, 2, timeline.RATE, 0, "NONE", "not compressed"))
        wav.writeframes(samples)


def chapter_jobs(
    board_path: Path, approval_path: Path, target: Path, *, draft_pin: str | None = None
) -> str:
    """Prepare private, audio-locked Wan inputs from approved configured preproduction."""
    from wan_shot_contract import MAX_AUDIO_SECONDS, inspect_image

    from clipper.books import evaluation, narration, pipeline_plan

    board = pipeline_plan.strict_json(evaluation._read(board_path, 4_000_000))
    approval = pipeline_plan.strict_json(evaluation._read(approval_path, 100_000))
    board_id = timeline.digest(board)
    result = board["result"]
    refs = approval.get("reference_sha256")
    if draft_pin is None:
        if (
            not pipeline_plan.is_digest(result.get("script_approval_sha256"))
            or "draft_policy_sha256" in result
            or approval.get("schema") != "clipper-private-story-approval-v1"
            or approval.get("decision") != "APPROVE_PRIVATE_RENDER_INPUTS"
            or not isinstance(approval.get("reviewer"), str)
            or not approval["reviewer"].strip()
            or approval.get("rights_confirmed") is not True
        ):
            raise EpisodeTwoError(
                "approved, unpublished private storyboard and fresh target required"
            )
    elif (
        not pipeline_plan.is_digest(draft_pin)
        or result.get("schema") != "clipper-chapter-draft-preproduction-v1"
        or result.get("draft_policy_sha256") != draft_pin
        or result.get("semantic_intervention") != "AUTOMATED_DRAFT_ONLY"
        or not pipeline_plan.is_digest(result.get("script_result_identity"))
        or "script_approval_sha256" in result
        or "human_review_sha256" in result
        or approval.get("schema") != "clipper-draft-frames-v1"
        or approval.get("policy_sha256") != draft_pin
        or approval.get("publish_eligible") is not False
    ):
        raise EpisodeTwoError("draft evidence does not belong to this private policy")
    if (
        board.get("schema") != "clipper-private-chapter-storyboard-v1"
        or board.get("publish_eligible") is not False
        or result.get("publish_eligible") is not False
        or board.get("preproduction_identity") != timeline.digest(result)
        or result.get("text_provenances")
        not in (["ACTUAL_CPU_QWEN"] * 5, ["ACTUAL_CUDA_QWEN"] * 4 + ["ACTUAL_CPU_QWEN"])
        or result.get("audio_provenance") != "ACTUAL_CPU_KOKORO"
        or approval.get("storyboard_identity") != board_id
        or not isinstance(refs, dict)
        or set(refs) != {shot["shot_id"] for shot in board["shots"]}
        or board_path.name != f"storyboard-{board_id}.json"
        or not 1 <= len(board["shots"]) <= 80
        or target.exists()
    ):
        raise EpisodeTwoError("approved, unpublished private storyboard and fresh target required")
    base = board_path.resolve().parents[2]
    if (
        base.name != "book-candidates"
        or board_path.parent.name != result["chapter_scope_identity"]
        or board_path.parent.parent.name != "chapter-evaluations"
    ):
        raise EpisodeTwoError("storyboard is outside its chapter scope")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as sandbox:
        out = Path(sandbox) / "source"
        out.mkdir(mode=0o700)
        (out / "frames").mkdir(mode=0o700)
        audio = bytearray()
        boundaries = {}
        for scene, item in zip(board["scenes"], result["audio_records"], strict=True):
            source = base / item["wav_relative_path"]
            if (
                not source.resolve().is_relative_to(base)
                or source.resolve() != source
                or item["scene_id"] != scene["scene_id"]
                or scene["dialogue"]
                or item["start_sample"] * 2 != len(audio)
                or item["provenance"] != "ACTUAL_CPU_KOKORO"
                or item["end_sample"] > timeline.RATE * 900
            ):
                raise EpisodeTwoError("chapter audio source or order mismatch")
            payload = evaluation._read(source, narration.MAX_WAV_BYTES)
            _, rate, frames = narration.validated_wav(payload, cached=True)
            if (
                evaluation._sha(payload) != item["sha256"]
                or rate != timeline.RATE
                or item["end_sample"] != item["start_sample"] + frames
            ):
                raise EpisodeTwoError("chapter audio changed")
            with wave.open(io.BytesIO(payload), "rb") as wav:
                audio.extend(wav.readframes(frames))
            boundaries[scene["scene_id"]] = (item["start_sample"], item["end_sample"], scene)
        master = out / "full-kokoro.wav"
        _pcm(master, bytes(audio))
        count, master_sha = timeline.inspect_audio(master, chapter=True)
        total_frames = math.ceil(count * FPS / timeline.RATE)
        shots, jobs, inputs = [], [], []
        cursor = 0
        for i, shot in enumerate(board["shots"], 1):
            sid = shot["shot_id"]
            start, end = (round(shot[k] * timeline.RATE) for k in ("start_seconds", "end_seconds"))
            low, high, scene = boundaries[shot["scene_id"]]
            if sid != f"shot-{i:03d}" or start != cursor or not low <= start < end <= high:
                raise EpisodeTwoError("directed shot is outside measured scene audio")
            name = f"{sid}.png"
            image = approval_path.parent / "frames" / name
            if image.is_symlink() or image.parent.is_symlink():
                raise EpisodeTwoError("redirected chapter reference")
            frame = out / "frames" / name
            frame.write_bytes(evaluation._read(image, 20_000_000))
            if inspect_image(frame)["sha256"] != refs[sid]:
                raise EpisodeTwoError("reviewed chapter reference changed")
            prompt = (
                f"Maintain reference identity and setting. {shot['action']} "
                f"Camera: {shot['camera']}. No overlays or captions."
            )
            if draft_pin is not None:
                prompt += " Offscreen voiceover only. No visible speech or lip movement."
            if len(prompt) > 800:
                raise EpisodeTwoError("chapter shot prompt exceeds the provider limit")
            pieces = math.ceil((end - start) / (timeline.RATE * MAX_AUDIO_SECONDS))
            if (end - start) < pieces * timeline.RATE or len(jobs) + pieces > 240:
                raise EpisodeTwoError("chapter exceeds bounded shot count or duration")
            for part in range(1, pieces + 1):
                stop = start + (end - start) * part // pieces
                index = len(jobs)
                key = f"{sid}-{part:03d}"
                file = out / f"shot-{index:02d}.wav"
                _pcm(file, bytes(audio[cursor * 2 : stop * 2]))
                visual = {"id": key, "frame": name, "prompt": prompt}
                jobs.append(
                    {
                        **visual,
                        "index": index,
                        "audio": file.name,
                        "seed": 1842 + index,
                        "audio_sha256": timeline.file_sha(file),
                        "duration_seconds": round((stop - cursor) / timeline.RATE, 6),
                    }
                )
                inputs.append(jobs[-1])
                shots.append(
                    {
                        "id": key,
                        "scene_id": shot["scene_id"],
                        "source_shot_id": sid,
                        "character_action": shot["action"],
                        "setting": scene["environment_id"],
                        "narration_text": scene["narration"],
                        "prompt": prompt,
                        "start_sample": cursor,
                        "end_sample": stop,
                        "start_frame": math.ceil(cursor * FPS / timeline.RATE),
                        "end_frame": math.ceil(stop * FPS / timeline.RATE),
                    }
                )
                cursor = stop
        if count != cursor:
            raise EpisodeTwoError("chapter shots do not cover the audio")
        brief = {"storyboard_identity": board_id, "approval": approval, "publish_eligible": False}
        brief["brief_sha256"] = brief_identity(brief)
        plan = {"brief_sha256": brief["brief_sha256"], "render_inputs": inputs, "shots": shots}
        plan["fingerprint"] = timeline.digest(plan)
        edl = {
            "schema": timeline.CHAPTER_SCHEMA,
            "episode_id": board_id,
            "publish_eligible": False,
            "audio": {"samples": count, "sample_rate": timeline.RATE, "sha256": master_sha},
            "output": {"width": 1080, "height": 1920, "fps": FPS, "frames": total_frames},
            "shots": shots,
            "plan_sha256": plan["fingerprint"],
        }
        if draft_pin is not None:
            edl["draft_policy_sha256"] = draft_pin
        edl["fingerprint"] = timeline.digest(edl)
        write(out / "brief.json", brief)
        write(out / "director-plan.json", plan)
        write(out / "audio-locked-edl.json", edl)
        write(
            out / "render-jobs.json",
            render_jobs_payload(
                jobs, edl["fingerprint"], brief["brief_sha256"], plan["fingerprint"]
            ),
        )
        out.rename(target)
    return str(edl["fingerprint"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["contract", "voice", "align", "seal", "chapter"])
    parser.add_argument("--brief", type=Path, default=Path("niches/atomic-habits-episode-02.json"))
    parser.add_argument("--catalog", type=Path, default=chooser.CATALOG_PATH)
    parser.add_argument("--output", type=Path, default=Path("artifacts/episode-two/source"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/episode-two/voice-cache"))
    parser.add_argument("--storyboard", type=Path)
    parser.add_argument("--story-approval", type=Path)
    args = parser.parse_args()
    if args.mode == "chapter":
        try:
            key = chapter_jobs(args.storyboard, args.story_approval, args.output)
        except Exception:
            raise SystemExit("private chapter inputs refused") from None
        print(json.dumps({"edl_fingerprint": key, "publish_eligible": False, "provider_calls": 0}))
    elif args.mode == "contract":
        contract(args.brief, args.catalog, args.output)
    elif args.mode == "voice":
        synthesize(args.output, args.cache)
    elif args.mode == "align":
        align(args.output)
    else:
        seal(args.output)


if __name__ == "__main__":
    main()
