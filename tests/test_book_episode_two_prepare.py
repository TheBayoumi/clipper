"""Episode 02 must differ from the established Atomic Habits pilot."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import book_episode_two_assemble as assemble  # noqa: E402
import book_episode_two_prepare as pilot  # noqa: E402
import book_timeline_assemble as editor  # noqa: E402
import niche_video  # noqa: E402

BRIEF = json.loads((ROOT / "niches/atomic-habits-episode-02.json").read_text())
CATALOG = json.loads((ROOT / "niches/book-editorial-catalog.json").read_text())


def test_second_lesson_is_verified_and_has_distinct_cinematic_shots() -> None:
    selected, request, plan = pilot.build_contract(BRIEF, CATALOG)
    assert selected["lesson_id"] == "two-minute-rule"
    assert selected["episode_id"] == "atomic-habits--two-minute-rule--primary"
    assert plan["shot_count"] == 5
    assert len(BRIEF["script"]["scenes"]) == 4
    assert 85 <= request["total_words"] <= 125
    assert selected["lesson"]["claim_source_url"] == BRIEF["source_url"]
    assert plan["shots"][0]["role"] == "hook"
    assert plan["shots"][-1]["role"] == "payoff"
    assert [item["scene_index"] for item in plan["shots"]] == [0, 1, 2, 2, 3]
    assert all(shot["renderer"] == "s2v" for shot in plan["shots"])
    assert all(shot["publish_eligible"] is False for shot in [plan])
    assert (
        sum(len(x.narration.split()) for x in niche_video.Episode.from_json(BRIEF["script"]).scenes)
        == 105
    )


@pytest.mark.parametrize("change", ["lesson", "source", "duplicate", "skip", "bad_voice"])
def test_refuse_identity_or_timeline_mutation(change: str) -> None:
    edited = copy.deepcopy(BRIEF)
    if change == "lesson":
        edited["lesson_id"] = "make-it-easy"
    elif change == "source":
        edited["source_url"] = "https://example.org/unsupported"
    elif change == "duplicate":
        edited["shot_briefs"].insert(2, copy.deepcopy(edited["shot_briefs"][1]))
    elif change == "skip":
        edited["shot_briefs"].pop(3)
        edited["shot_briefs"][2]["cut_after_words"] = 12
    else:
        edited["shot_briefs"][-1]["scene_index"] = 2
    with pytest.raises((pilot.EpisodeTwoError, ValueError)):
        pilot.build_contract(edited, CATALOG)


def test_contract_creates_immutable_identified_artifacts(tmp_path: Path) -> None:
    pilot.contract(
        ROOT / "niches/atomic-habits-episode-02.json",
        ROOT / "niches/book-editorial-catalog.json",
        tmp_path,
    )
    assert (tmp_path / "selection.json").is_file()
    assert (tmp_path / "director-request.json").is_file()
    assert (tmp_path / "director-plan.json").is_file()
    selection = pilot.load(tmp_path / "selection.json")
    assert selection["publish_eligible"] is False
    assert selection["lesson"]["id"] == "two-minute-rule"
    assert pilot.load(tmp_path / "director-plan.json")["shot_count"] == 5


def test_word_normalization_only_ignores_punctuation_not_content() -> None:
    assert pilot.normalize("two-minute") == "twominute"
    assert pilot.normalize("Two minute") == "twominute"
    assert pilot.normalize("thirty") != pilot.normalize("twenty")


def _sealed_brief(tmp_path: Path) -> dict:
    pilot.contract(
        ROOT / "niches/atomic-habits-episode-02.json",
        ROOT / "niches/book-editorial-catalog.json",
        tmp_path,
    )
    return pilot.load(tmp_path / "brief.json")


def test_a_brief_field_edited_after_the_contract_is_refused_by_the_seal(
    tmp_path: Path,
) -> None:
    """FP-18: the count matching is not the approval; the content is."""
    brief = _sealed_brief(tmp_path)
    brief["shot_briefs"][0]["character_action"] = "a different approved action"
    (tmp_path / "brief.json").write_text(json.dumps(brief), encoding="utf-8")

    with pytest.raises(pilot.EpisodeTwoError, match="changed after the contract was sealed"):
        pilot.verified_brief(tmp_path)


def test_the_render_matrix_identity_changes_when_a_bound_field_changes() -> None:
    """FP-18: the cache key is derived from the brief, so a brief edit moves it."""
    first = copy.deepcopy(BRIEF)
    second = copy.deepcopy(BRIEF)
    second["shot_briefs"][1]["camera"] = "a different camera move"
    assert len(first["shot_briefs"]) == len(second["shot_briefs"])

    first_payload = pilot.render_jobs_payload([], "edl", pilot.brief_identity(first), "plan")
    second_payload = pilot.render_jobs_payload([], "edl", pilot.brief_identity(second), "plan")

    def key(payload: dict) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    assert key(first_payload) != key(second_payload)


def _sealed_source(tmp_path: Path) -> tuple[Path, dict, dict]:
    source = tmp_path / "source"
    source.mkdir()
    pilot.contract(
        ROOT / "niches/atomic-habits-episode-02.json",
        ROOT / "niches/book-editorial-catalog.json",
        source,
    )
    return source, pilot.load(source / "brief.json"), pilot.load(source / "director-plan.json")


def _matrix(source: Path, brief: dict, plan: dict, jobs: list | None = None, **overrides) -> dict:
    edl = {"fingerprint": "e" * 64, "shots": [{"id": i["id"]} for i in plan["render_inputs"]]}
    (source / "audio-locked-edl.json").write_text(json.dumps(edl), encoding="utf-8")
    if jobs is None:
        jobs = [
            {"id": entry["id"], "index": index, "frame": entry["frame"], "prompt": entry["prompt"]}
            for index, entry in enumerate(plan["render_inputs"])
        ]
    payload = pilot.render_jobs_payload(
        jobs, edl["fingerprint"], brief["brief_sha256"], plan["fingerprint"]
    )
    payload.update(overrides)
    (source / "render-jobs.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def test_the_assembler_refuses_a_matrix_naming_a_different_plan(tmp_path: Path) -> None:
    source, brief, plan = _sealed_source(tmp_path)
    _matrix(source, brief, plan, plan_sha256="0" * 64)

    with pytest.raises(editor.AssemblyError, match="built from a different plan"):
        assemble.build_assets(tmp_path)


def test_the_assembler_refuses_a_matrix_with_no_plan_identity(tmp_path: Path) -> None:
    source, brief, plan = _sealed_source(tmp_path)
    payload = _matrix(source, brief, plan)
    payload.pop("plan_sha256")
    (source / "render-jobs.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(editor.AssemblyError, match="built from a different plan"):
        assemble.build_assets(tmp_path)


def test_the_assembler_refuses_a_job_that_is_not_the_plans_own_input(
    tmp_path: Path,
) -> None:
    source, brief, plan = _sealed_source(tmp_path)
    jobs = [
        {"id": entry["id"], "index": index, "frame": entry["frame"], "prompt": entry["prompt"]}
        for index, entry in enumerate(plan["render_inputs"])
    ]
    jobs[2]["prompt"] = jobs[2]["prompt"] + " An unapproved extra instruction."
    _matrix(source, brief, plan, jobs=jobs)

    with pytest.raises(editor.AssemblyError, match="not the plan's own input"):
        assemble.build_assets(tmp_path)


def test_render_jobs_carry_the_plans_exact_render_driving_inputs(tmp_path: Path) -> None:
    _source, brief, plan = _sealed_source(tmp_path)
    shots = plan["shots"]
    inputs = plan["render_inputs"]
    assert [entry["id"] for entry in inputs] == [shot["id"] for shot in shots]
    for entry, shot in zip(inputs, shots, strict=True):
        assert entry["prompt"] == pilot.PROMPT_TEMPLATE.format(
            character_action=shot["character_action"],
            camera=shot["camera"],
            setting=shot["setting"],
            emotion=shot["emotion"],
        )
        assert entry["frame"].endswith(".png")

    moved = copy.deepcopy(plan)
    moved["shots"][0]["camera"] = "a camera move nobody approved"
    assert pilot.bind_plan(moved, brief)["fingerprint"] != plan["fingerprint"]


def test_a_master_shorter_than_its_declared_frames_is_refused(tmp_path: Path) -> None:
    """FP-16 blast radius: the seal measures the bytes it slices."""
    audio = tmp_path / "master.wav"
    frames = 36 * 24000
    with wave.open(str(audio), "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(24000)
        recording.writeframes(b"\x01\x00" * frames)
    locked = pilot.timeline.file_sha(audio)
    assert len(pilot.verified_master_pcm(audio, locked)) == frames * 2

    # A header that still declares every frame, over a payload that lost some:
    # the case a header-trusting reader cannot see.
    whole = audio.read_bytes()
    audio.write_bytes(whole[: len(whole) - 100_000])
    with pytest.raises(pilot.EpisodeTwoError, match="shorter than its declared frame count"):
        pilot.verified_master_pcm(audio, locked)


def test_a_plan_bound_to_another_brief_is_refused_by_the_seal(tmp_path: Path) -> None:
    source, _brief, plan = _sealed_source(tmp_path)
    plan["brief_sha256"] = "f" * 64
    plan["fingerprint"] = pilot.timeline.digest(
        {key: value for key, value in plan.items() if key != "fingerprint"}
    )
    (source / "director-plan.json").write_text(json.dumps(plan), encoding="utf-8")

    with pytest.raises(pilot.EpisodeTwoError, match="different approved brief"):
        pilot.seal(source)


def test_a_plan_that_no_longer_matches_its_fingerprint_is_refused(tmp_path: Path) -> None:
    source, _brief, plan = _sealed_source(tmp_path)
    plan["shots"][0]["camera"] = "an unapproved camera move"
    (source / "director-plan.json").write_text(json.dumps(plan), encoding="utf-8")

    with pytest.raises(pilot.EpisodeTwoError, match="no longer matches its own fingerprint"):
        pilot.seal(source)


def _synthetic_chapter(tmp_path):
    from PIL import Image

    base = tmp_path / "book-candidates"
    scope = "a" * 64
    folder = base / "chapter-evaluations" / scope
    folder.mkdir(parents=True)
    rate = 24000
    source = base / "line.wav"
    samples = b"\x04\x00" * (8 * rate)
    pilot._pcm(source, samples)
    voice = {
        "scene_id": "scene-01",
        "wav_relative_path": "line.wav",
        "provenance": "ACTUAL_CPU_KOKORO",
        "sha256": pilot.timeline.file_sha(source),
        "start_sample": 0,
        "end_sample": 8 * rate,
    }
    result = {
        "audio_provenance": "ACTUAL_CPU_KOKORO",
        "audio_records": [voice],
        "chapter_scope_identity": scope,
        "publish_eligible": False,
        "script_approval_sha256": "a" * 64,
        "text_provenances": ["ACTUAL_CPU_QWEN"] * 5,
    }
    board = {
        "schema": "clipper-private-chapter-storyboard-v1",
        "result": result,
        "preproduction_identity": pilot.timeline.digest(result),
        "publish_eligible": False,
        "scenes": [
            {
                "scene_id": "scene-01",
                "narration": "A synthetic example.",
                "environment_id": "bench",
                "dialogue": [],
            }
        ],
        "shots": [
            {
                "shot_id": "shot-001",
                "scene_id": "scene-01",
                "action": "Move the latch.",
                "camera": "fixed",
                "start_seconds": 0,
                "end_seconds": 8,
            }
        ],
    }
    key = pilot.timeline.digest(board)
    path = folder / f"storyboard-{key}.json"
    pilot.write(path, board)
    frames = tmp_path / "frames"
    frames.mkdir()
    image = frames / "shot-001.png"
    Image.new("RGB", (1024, 1200), "navy").save(image)
    approval = tmp_path / "approve.json"
    review = {
        "schema": "clipper-private-story-approval-v1",
        "storyboard_identity": key,
        "rights_confirmed": True,
        "decision": "APPROVE_PRIVATE_RENDER_INPUTS",
        "reviewer": "Synthetic test reviewer",
        "reference_sha256": {"shot-001": pilot.timeline.file_sha(image)},
    }
    return path, approval, review, source, samples, rate


def test_approved_chapter_locks_master_and_contiguous_wan_jobs(tmp_path):
    path, approval, review, source, samples, rate = _synthetic_chapter(tmp_path)
    target = tmp_path / "job" / "source"
    pilot.write(approval, {**review, "rights_confirmed": False})
    with pytest.raises(pilot.EpisodeTwoError):
        pilot.chapter_jobs(path, approval, target)
    pilot.write(approval, review)
    fingerprint = pilot.chapter_jobs(path, approval, target)
    edl = pilot.load(target / "audio-locked-edl.json")
    assert edl["fingerprint"] == fingerprint
    assert edl["output"]["frames"] == 192 and edl["publish_eligible"] is False

    def pcm(wav, expected):
        assert pilot.timeline.file_sha(wav) == expected
        with wave.open(str(wav), "rb") as stream:
            return stream.readframes(stream.getnframes())

    assert pcm(target / "full-kokoro.wav", edl["audio"]["sha256"]) == samples
    assert edl["schema"] == pilot.timeline.CHAPTER_SCHEMA
    with pytest.raises(pilot.timeline.AudioTimelineError, match="30-60"):
        pilot.timeline.inspect_audio(target / "full-kokoro.wav")
    matrix = pilot.load(target / "render-jobs.json")
    assert [j["duration_seconds"] for j in matrix["jobs"]] == [4, 4]
    assert [s["end_frame"] for s in edl["shots"]] == [96, 192]
    assert b"".join(pcm(target / j["audio"], j["audio_sha256"]) for j in matrix["jobs"]) == samples
    with pytest.raises(editor.AssemblyError, match="verified current-input"):
        assemble.build_assets(target.parent)
    brief = pilot.load(target / "brief.json")
    pilot.write(
        target / "brief.json", {k: v for k, v in brief.items() if k != "storyboard_identity"}
    )
    with pytest.raises(editor.AssemblyError, match="timeline type"):
        assemble.build_assets(target.parent)
    pilot.write(target / "brief.json", brief)
    matrix["jobs"][0]["seed"] += 1
    pilot.write(target / "render-jobs.json", matrix)
    with pytest.raises(editor.AssemblyError, match="storyboard"):
        assemble.build_assets(target.parent)
    pilot._pcm(source, b"\x01\x00" * (8 * rate))
    with pytest.raises(pilot.EpisodeTwoError, match="audio changed"):
        pilot.chapter_jobs(path, approval, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_private_render_requests_require_approvals_and_exact_inputs(tmp_path):
    path, _, review, *_ = _synthetic_chapter(tmp_path)
    folder = tmp_path / "private"
    folder.mkdir()
    assert assemble.advance_media(path, folder, "render")["status"] == "AWAITING_VISUAL_REFERENCE"
    (tmp_path / "frames").rename(folder / "frames")
    pilot.write(folder / "story-approval.json", review)
    assert assemble.advance_media(path, folder, "visuals")["status"] == "VISUALS_VERIFIED"
    assert not (folder / "source").exists()
    status = assemble.advance_media(path, folder, "render")
    assert status["status"] == "AWAITING_WAN_OUTPUTS" and status["jobs"] == 2
    assert assemble.advance_media(path, folder, "render") == status
    original = folder / "source" / "shot-00.wav"
    original.write_bytes(b"stale")
    with pytest.raises(editor.AssemblyError):
        assemble.advance_media(path, folder, "render")
    assert not (folder / "final").exists()


def test_chapter_visual_requests_bound_to_approved_story_and_reference(tmp_path):
    import shutil

    path, _, review, *_ = _synthetic_chapter(tmp_path)
    folder = tmp_path / "private"
    folder.mkdir()
    shutil.copyfile(tmp_path / "frames" / "shot-001.png", folder / "reference.png")
    approval = {
        "schema": "clipper-chapter-reference-approval-v1",
        "storyboard_identity": review["storyboard_identity"],
        "rights_confirmed": True,
        "reviewer": "Test",
        "reference_sha256": review["reference_sha256"]["shot-001"],
        "decision": "APPROVE_KEYFRAME_INPUT",
    }
    pilot.write(folder / "reference-approval.json", approval)
    status = assemble.advance_media(path, folder, "visuals")
    assert status["status"] == "AWAITING_KEYFRAMES"
    requests = pilot.load(folder / "keyframe-requests.json")
    assert len(requests["jobs"]) == 1
    req = requests["jobs"][0]
    assert "Move the latch." in req["prompt"] and req["shot_id"] == "shot-001"
    assert req["storyboard_plan_sha256"] == review["storyboard_identity"]
    assert req["publish_eligible"] is False
    assert assemble.advance_media(path, folder, "visuals") == status
    # A copied digest on contradictory per-shot evidence cannot authorize the frame.
    from PIL import Image

    frames = folder / "frames"
    frames.mkdir()
    image = frames / "shot-001.png"
    Image.effect_noise((832, 1472), 60).convert("RGB").save(image)
    manifest = {
        **req,
        "stage": "KEYFRAME_AWAITING_VISUAL_REVIEW",
        "status": "FRAME_GENERATED_TECHNICAL_CANDIDATE",
        "image_sha256": pilot.timeline.file_sha(image),
    }
    pilot.write(image.with_suffix(".json"), dict(manifest, prompt="another shot"))
    with pytest.raises(editor.AssemblyError, match="unverified"):
        assemble.advance_media(path, folder, "visuals")
    pilot.write(image.with_suffix(".json"), manifest)
    assert assemble.advance_media(path, folder, "visuals")["status"] == "AWAITING_STORY_REVIEW"
    review["reference_sha256"]["shot-001"] = manifest["image_sha256"]
    pilot.write(folder / "story-approval.json", review)
    assert assemble.advance_media(path, folder, "visuals")["status"] == "VISUALS_VERIFIED"
    pilot.write(folder / "reference-approval.json", {**approval, "rights_confirmed": False})
    with pytest.raises(ValueError):
        assemble.advance_media(path, folder, "visuals")


def _backtest_chapter_shots(tmp_path, make_clip):
    """Offline fixture for the reviewed private assembly path. Synthetic inputs only."""
    from test_book_assembly_trust_boundary import _write_approvals
    from wan_shared_shot_cache import WAN_MODEL_ID, WAN_REVISION

    path, _, review, *_ = _synthetic_chapter(tmp_path)
    folder = tmp_path / "private"
    folder.mkdir()
    (tmp_path / "frames").rename(folder / "frames")
    pilot.write(folder / "story-approval.json", review)
    assert assemble.advance_media(path, folder, "render")["status"] == "AWAITING_WAN_OUTPUTS"
    source = folder / "source"
    edl = pilot.load(source / "audio-locked-edl.json")
    requests = pilot.load(source / "render-jobs.json")
    folders = []
    for job in requests["jobs"]:
        index = job["index"]
        target = folder / "rendered" / f"shot-{index:02d}"
        target.mkdir(parents=True)
        folders.append(target)
        clip = target / "wan-s2v-candidate.mp4"
        make_clip(clip, index)
        assert clip.stat().st_size >= 300000
        pilot.write(
            target / "model-evidence.json",
            {
                "schema": "clipper-wan-s2v-modal-v1",
                "model_id": WAN_MODEL_ID,
                "model_revision": WAN_REVISION,
                "image_sha256": pilot.timeline.file_sha(source / "frames" / job["frame"]),
                "audio_sha256": job["audio_sha256"],
                "video_sha256": pilot.timeline.file_sha(clip),
                "seed": job["seed"],
                "prompt_sha256": hashlib.sha256(job["prompt"].encode()).hexdigest(),
                "creative_review": "PENDING",
                "publish_eligible": False,
                "status": "CANDIDATE_GENERATED_NOT_VISUALLY_APPROVED",
            },
        )
    assert assemble.advance_media(path, folder, "render")["status"] == "AWAITING_SHOT_REVIEW"
    assert not (folder / "final").exists()
    assert all(s["narration_text"] == "A synthetic example." for s in edl["shots"])
    _write_approvals(
        edl["shots"],
        edl["fingerprint"],
        folders,
        source / "frames",
        frame_names=[s["source_shot_id"] for s in edl["shots"]],
    )
    return path, folder


def test_chapter_master_requires_bound_review_and_checks_every_resume(tmp_path, monkeypatch):
    def media(command):
        if command[0] == "ffprobe":
            if "clean-master" in command[-1]:
                return json.dumps(
                    {
                        "format": {"duration": "8.0"},
                        "streams": [
                            {
                                "codec_type": "video",
                                "width": 1080,
                                "height": 1920,
                                "r_frame_rate": "24/1",
                                "nb_frames": "192",
                                "duration": "8",
                            },
                            {"codec_type": "audio", "duration": "8"},
                        ],
                    }
                )
            return json.dumps({"format": {"duration": "4.0"}, "streams": [{"codec_type": "video"}]})
        if "-filter_complex" in command:
            Path(command[-1]).write_bytes(b"synthetic container")
        return ""

    monkeypatch.setattr(editor, "run", media)
    path, folder = _backtest_chapter_shots(
        tmp_path, lambda f, i: f.write_bytes(bytes([i]) * 310000)
    )

    def advance(target="render"):
        return assemble.advance_media(path, folder, target)

    assert advance("video")["status"] == "VIDEO_VERIFIED"
    assert not (folder / "final").exists()
    pending = advance()
    assert pending["status"] == "AWAITING_MASTER_REVIEW" and pending["publish_eligible"] is False
    approved = {k: v for k, v in pending.items() if k not in ("jobs", "status")}
    approved.update(
        schema="clipper-private-master-review-v1",
        decision="ACCEPT_PRIVATE_MASTER",
        reviewer="Synthetic fixture",
    )
    review = folder / "final-review.json"
    pilot.write(review, {**approved, "assets_sha256": "0" * 64})
    with pytest.raises(editor.AssemblyError, match="exact final"):
        advance()
    pilot.write(review, approved)
    accepted = advance()
    assert accepted["status"] == "PRIVATE_MASTER_ACCEPTED" and accepted["publish_eligible"] is False
    receipt = folder / "final" / "clean-master-evidence.json"
    prior = pilot.load(receipt)
    pilot.write(receipt, {**prior, "shot_count": 1})
    with pytest.raises(editor.AssemblyError, match="stale"):
        advance()
    pilot.write(receipt, prior)
    (folder / "final" / "clean-master.mp4").write_bytes(b"altered")
    with pytest.raises(editor.AssemblyError, match="stale"):
        advance()


@pytest.mark.parametrize("durations", [("8", "2"), ("3", "8"), ("8", None), ("8", "N/A")])
def test_chapter_master_detects_truncated_stream_even_with_valid_container(
    tmp_path, monkeypatch, durations
):
    probe = {
        "format": {"duration": "8"},
        "streams": [
            {
                "codec_type": "video",
                "width": 1080,
                "height": 1920,
                "r_frame_rate": "24/1",
                "nb_frames": "192",
                "duration": durations[0],
            },
            {"codec_type": "audio", "duration": durations[1]},
        ],
    }
    plan = {
        "schema": pilot.timeline.CHAPTER_SCHEMA,
        "audio": {"samples": 8 * 24000},
        "output": {"frames": 192},
    }
    monkeypatch.setattr(editor, "run", lambda cmd: json.dumps(probe))
    with pytest.raises(editor.AssemblyError):
        editor.verify_master(tmp_path / "invalid.mp4", plan)


def _draft_chapter(tmp_path, limit=6):
    board_path, _, _, _, _, _ = _synthetic_chapter(tmp_path)
    board = json.loads(board_path.read_bytes())
    ref = tmp_path / "frames/shot-001.png"
    policy = {
        "schema": "clipper-private-controller-v1",
        "configurations": ["1" * 64],
        "source_rights_confirmed": True,
        "draft": True,
        "budget_seconds": 500,
        "poll_seconds": 2,
        "max_steps": 10,
        "max_attempts": 2,
        "manifests": [],
        "nli_revision": None,
        "media": {
            "reference": "frames/shot-001.png",
            "reference_sha256": pilot.timeline.file_sha(ref),
            "local_gpu": True,
            "rights_confirmed": True,
            "vision_revision": "e" * 40,
            "asr_revision": "f" * 40,
            "max_generations": limit,
        },
    }
    pin = pilot.timeline.digest(policy)
    result = board["result"]
    del result["script_approval_sha256"]
    result.update(
        schema="clipper-chapter-draft-preproduction-v1",
        draft_policy_sha256=pin,
        script_result_identity="b" * 64,
        semantic_intervention="AUTOMATED_DRAFT_ONLY",
    )
    board["preproduction_identity"] = pilot.timeline.digest(result)
    key = pilot.timeline.digest(board)
    path = board_path.with_name(f"storyboard-{key}.json")
    pilot.write(path, board)
    folder = tmp_path / "book-candidates" / "private-media" / key
    folder.mkdir(parents=True)
    return path, folder, dict(policy=policy, policy_sha256=pin)


def test_draft_checks_narration_before_generation_and_holds_uncertainty(tmp_path, monkeypatch):
    path, root, draft = _draft_chapter(tmp_path)

    def attempt():
        return assemble.advance_media(path, root, "render", draft=draft)

    calls = []

    def fake(request, reference, audio, output):
        calls.append(request["seed"])
        output.write_bytes(reference.read_bytes())

    monkeypatch.setattr(assemble, "_local_generate", fake)
    monkeypatch.setattr(assemble, "_transcribe", lambda *a: "Different sentence")
    assert attempt()["status"] == "REVIEW_REQUIRED" and not calls
    monkeypatch.setattr(assemble, "_transcribe", lambda *a: "A synthetic example")
    monkeypatch.setattr(assemble, "_inspect_draft", lambda *a: "HOLD")
    assert attempt()["status"] == attempt()["status"] == "REVIEW_REQUIRED"
    assert calls == [725] and not (root / "source").exists()
    assert not list(root.rglob("*approval*"))
    draft["policy"]["media"]["local_gpu"] = False
    with pytest.raises(ValueError):
        attempt()


def test_draft_budget_and_unfinished_claim_cannot_be_retried(tmp_path, monkeypatch):
    path, root, draft = _draft_chapter(tmp_path, 1)
    monkeypatch.setattr(assemble, "_transcribe", lambda *a: "A synthetic example")
    monkeypatch.setattr(assemble, "_inspect_draft", lambda *a: "FAIL")
    calls = []

    def fake(request, reference, audio, output):
        calls.append(request)
        output.write_bytes(reference.read_bytes())

    monkeypatch.setattr(assemble, "_local_generate", fake)

    def attempt():
        return assemble.advance_media(path, root, "visuals", draft=draft)

    assert attempt()["status"] == "REVIEW_REQUIRED"
    assert attempt()["reason"] == "GENERATION_BUDGET" and len(calls) == 1
    next(root.rglob("decision.json")).unlink()
    assert attempt()["reason"] == "UNRESOLVED_GENERATION" and len(calls) == 1


def test_private_draft_real_assembly_selective_retry_and_tamper(tmp_path, monkeypatch):
    import shutil
    import subprocess

    if not all(shutil.which(name) for name in ("ffprobe", "ffmpeg")):
        pytest.skip("requires local FFmpeg tools for the real encode")
    path, root, draft = _draft_chapter(tmp_path)
    monkeypatch.setattr(assemble, "_transcribe", lambda *a: "A synthetic example")
    calls = []

    def fake(request, reference, audio, output):
        seed = request["seed"]
        calls.append(seed)
        if audio is None:
            output.write_bytes(reference.read_bytes())
            return
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=540x960:rate=24:duration=4",
                "-vf",
                f"hue=h={seed}",
                "-threads",
                "2",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "14",
                str(output),
            ],
            check=True,
            timeout=60,
        )

    def inspect(request, *a):
        return "FAIL" if request["seed"] == 1843 else "PASS"

    monkeypatch.setattr(assemble, "_local_generate", fake)
    monkeypatch.setattr(assemble, "_inspect_draft", inspect)

    def attempt(target):
        return assemble.advance_media(path, root, target, draft=draft)

    assert attempt("visuals")["status"] == "VISUALS_VERIFIED" and calls == [725]
    assert attempt("video")["status"] == "VIDEO_VERIFIED"
    done = attempt("render")
    assert done["status"] == "DRAFT_MASTER_READY" and done["publish_eligible"] is False
    assert done["video_sha256"] == pilot.timeline.file_sha(root / "final/clean-master.mp4")
    assert not list(root.rglob("*approval*")) and not list(root.rglob("*review.json"))
    monkeypatch.setattr(assemble, "_transcribe", lambda *a: pytest.fail("unexpected ASR"))
    assert attempt("render") == done and calls == [725, 1842, 1843, 2843]
    edl = json.loads((root / "source/audio-locked-edl.json").read_bytes())
    assets = json.loads((root / "final/verified-shot-assets.json").read_bytes())
    with pytest.raises(editor.AssemblyError):
        editor._prepare(edl, root / "source/full-kokoro.wav", assets)
    video = Path(assets["assets"][0]["path"])
    video.write_bytes(b"edited")
    with pytest.raises(editor.AssemblyError):
        attempt("render")
    assert len(calls) == 4


def test_synthetic_selected_source_to_private_master_and_replay(tmp_path, monkeypatch):
    """Exercise the full decision chain with local synthetic producers and real FFmpeg."""
    import shutil
    import subprocess
    from types import SimpleNamespace

    from _integration_fixtures import PROFILE, Model, chapter_texts, selected_source
    from PIL import Image
    from public_book_fixture_support import _hybrid_wav
    from test_books_private_phase import _inject_model

    from clipper.books import (
        brief_acceptance,
        configured_replay,
        model_profile,
        narration,
        pipeline_plan,
    )
    from clipper.providers import local

    if not all(shutil.which(name) for name in ("ffprobe", "ffmpeg")):
        pytest.skip("requires local FFmpeg tools for the real encode")
    for name in ("GITHUB_ACTIONS", "CODESPACES", "CLIPPER_QWEN_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    with model_profile.use(PROFILE):
        texts = chapter_texts()
        runner, selected, _ = selected_source(tmp_path, texts)
        model = Model(texts)
        _inject_model(monkeypatch, model)
        monkeypatch.setattr(brief_acceptance, "_entailment", lambda *args: 0.999)
        voice = []

        def narrate(text, voice_id):
            voice.append(text)
            return _hybrid_wav(text, voice_id)

        monkeypatch.setattr(narration, "_kokoro_wav", narrate)
        root = runner.root
        ref = root / "ref.png"
        Image.new("RGB", (832, 1472), "navy").save(ref)
        config = pipeline_plan.template(selected.stem, "render", PROFILE)
        policy = {
            "schema": "clipper-private-controller-v1",
            "configurations": [pilot.timeline.digest(config)],
            "source_rights_confirmed": True,
            "draft": True,
            "budget_seconds": 300,
            "max_steps": 3,
            "poll_seconds": 1,
            "max_attempts": 2,
            "manifests": [],
            "nli_revision": "e" * 40,
            "media": {
                "reference": "ref.png",
                "reference_sha256": pilot.timeline.file_sha(ref),
                "rights_confirmed": True,
                "local_gpu": True,
                "vision_revision": "a" * 40,
                "asr_revision": "d" * 40,
                "max_generations": 6,
            },
        }
        pilot.write(root / "config.json", config)
        pilot.write(root / "policy.json", policy)
        pilot.write(
            root / "job.json",
            {
                "schema": "clipper-private-sequence-v1",
                "chapters": [
                    {
                        "config": "config.json",
                        "review": None,
                        "approval": None,
                        "brief_identity": None,
                    }
                ],
            },
        )

        def launch(request, seconds):
            return configured_replay.run_sequence(
                root / "job.json", root, controller=request, **request["flags"]
            )

        def media(board, output, target, *, controller):
            return assemble.advance_media(board, output, target, draft=controller)

        generated = []

        def generate(request, reference, audio, output):
            generated.append(request["seed"])
            if audio is None:
                output.write_bytes(reference.read_bytes())
                return
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=540x960:rate=24:duration=1",
                    "-threads",
                    "2",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "14",
                    str(output),
                ],
                check=True,
                timeout=60,
            )

        checks = []

        def inspect(self, *, task, frames, context):
            assert all(frame.is_file() for frame in frames)
            checks.append(len(frames))
            values = dict.fromkeys(context["criteria"], "PASS")
            return SimpleNamespace(
                model=self.identity, degraded=False, value={**values, "confidence": 0.99}
            )

        monkeypatch.setattr(configured_replay, "_invoke", launch)
        monkeypatch.setattr(configured_replay, "_media", media)
        monkeypatch.setattr(assemble, "_local_generate", generate)
        monkeypatch.setattr(assemble, "_transcribe", lambda *args: voice.pop(0))
        monkeypatch.setattr(local.LocalVisionProvider, "inspect", inspect)

        def run():
            return configured_replay.supervise(
                root / "job.json",
                root,
                root / "policy.json",
                pilot.timeline.digest(policy),
                allow_local_inference=True,
                allow_preproduction=True,
                allow_private_media=True,
                allow_local_gpu=True,
            )

        final = run()
        assert final["status"] == "PRIVATE_DRAFT_READY" and not final["publish_eligible"]
        assert final["completed"][0]["media"]["status"] == "DRAFT_MASTER_READY"
        count = len(model.calls)
        assert run()["completed"] == final["completed"] and len(model.calls) == count
        assert checks == [2, 3, 3, 6, 7, 7] and generated == [725, 726, 727, 1842, 1843, 1844]
        assert not list(root.rglob("accepted-*.json")) and not voice


@pytest.mark.parametrize(
    ("confidence", "criterion", "decision"),
    [
        (0.94, "PASS", "HOLD"),
        (True, "PASS", "HOLD"),
        (1, "UNKNOWN", "HOLD"),
        (0.99, "FAIL", "FAIL"),
        (0.99, "PASS", "PASS"),
    ],
)
def test_visual_judgment_requires_explicit_high_confidence(
    monkeypatch, tmp_path, confidence, criterion, decision
):
    from types import SimpleNamespace

    from clipper.providers import local

    _, _, draft = _draft_chapter(tmp_path)
    ref = tmp_path / "frames/shot-001.png"

    def inspect(self, *, task, frames, context):
        value = {
            **dict.fromkeys(context["criteria"], "PASS"),
            "action": criterion,
            "confidence": confidence,
        }
        return SimpleNamespace(model=self.identity, degraded=False, value=value)

    monkeypatch.setattr(local.LocalVisionProvider, "inspect", inspect)
    request = {"vision_revision": draft["policy"]["media"]["vision_revision"], "prompt": "test"}
    assert assemble._inspect_draft(request, ref, None, ref) == decision


def test_media_workers_use_only_pinned_local_snapshots_and_fixed_seeds(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    from PIL import Image
    from wan_keyframe_contract import MODEL_ID, MODEL_REVISION
    from wan_shared_shot_cache import WAN_MODEL_ID, WAN_REVISION

    _draft_chapter(tmp_path)
    ref = tmp_path / "frames/shot-001.png"
    snapshot = Mock(return_value="local-snapshot")
    cuda = Mock()
    cuda.is_available.return_value = True
    cuda.device_count.return_value = 1
    gpu = cuda.get_device_properties.return_value
    gpu.total_memory = 24 * 1024**3
    torch_stub = Mock(cuda=cuda, inference_mode=nullcontext)
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot))
    pipe = Mock()
    pipe.return_value.images = [Image.new("RGB", (832, 1472), "green")]
    factory = Mock()
    factory.from_pretrained.return_value = pipe
    monkeypatch.setitem(
        sys.modules, "diffusers", SimpleNamespace(QwenImageEditPlusPipeline=factory)
    )
    request = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "seed": 725,
        "prompt": "frame",
    }
    frame = tmp_path / "frame.png"
    with pytest.raises(assemble._Hold, match="LOCAL_GPU_UNAVAILABLE"):
        assemble._local_generate(request, ref, None, frame)
    snapshot.assert_not_called()
    gpu.total_memory = 80 * 1024**3
    assemble._local_generate(request, ref, None, frame)
    assert frame.is_file()
    snapshot.assert_called_with(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    torch_stub.Generator.return_value.manual_seed.assert_called_once_with(725)
    request.update(model_id=WAN_MODEL_ID, model_revision=WAN_REVISION, seed=1842)
    monkeypatch.setattr(
        editor, "run", Mock(side_effect=["wrong", "1ea34ff48f87168174e12956e200b1d908b1c5ff", ""])
    )
    run = Mock()
    monkeypatch.setattr(assemble.subprocess, "run", run)
    for attempt in (0, 1):
        with (
            pytest.raises(assemble._Hold, match="WAN_RUNTIME_UNVERIFIED")
            if not attempt
            else nullcontext()
        ):
            assemble._local_generate(request, frame, tmp_path / "voice.wav", tmp_path / "movie.mp4")
    snapshot.assert_called_with(WAN_MODEL_ID, revision=WAN_REVISION, local_files_only=True)
    assert run.call_count == 1
    argv = run.call_args.args[0]
    assert argv[argv.index("--base_seed") + 1] == "1842" and run.call_args.kwargs["check"]
