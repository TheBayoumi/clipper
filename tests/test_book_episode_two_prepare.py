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
