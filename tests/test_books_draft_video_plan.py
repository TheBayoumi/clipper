from __future__ import annotations

import json

import pytest

from clipper.books import draft_video_plan as plan

COST = plan.CostModel(
    shot_usd_low=1.69, shot_usd_high=5.29, shot_minutes_low=30, shot_minutes_high=94
)


def scenes(*seconds: float) -> list[plan.SceneAudio]:
    return [plan.SceneAudio(f"scene-{i + 1:03d}", s) for i, s in enumerate(seconds)]


def test_scene_audio_is_split_into_shots_of_at_most_the_wan_limit() -> None:
    manifest = plan.build(scenes(13.0, 6.5, 2.0), COST)
    counts = [sum(s.scene_id == f"scene-{i:03d}" for s in manifest.shots) for i in (1, 2, 3)]
    assert counts == [2, 1, 1]
    assert all(0 < s.audio_seconds <= plan.MAX_SHOT_SECONDS for s in manifest.shots)
    assert sum(s.audio_seconds for s in manifest.shots) == pytest.approx(21.5)
    assert [s.shot_id for s in manifest.shots] == [
        "scene-001-shot-01",
        "scene-001-shot-02",
        "scene-002-shot-01",
        "scene-003-shot-01",
    ]


def test_estimate_is_shots_times_cost_model_and_states_it_is_an_assumption() -> None:
    manifest = plan.build(scenes(6.5, 6.5, 6.5), COST)
    assert manifest.estimate.usd_low == pytest.approx(3 * 1.69)
    assert manifest.estimate.usd_high == pytest.approx(3 * 5.29)
    assert manifest.estimate.gpu_hours_low == pytest.approx(3 * 30 / 60)
    assert manifest.estimate.gpu_hours_high == pytest.approx(3 * 94 / 60)
    assert manifest.estimate.basis == "assumed per-shot cost model, not a measured bill"


def test_caps_refuse_a_plan_that_could_exceed_them() -> None:
    manifest = plan.build(scenes(*[6.5] * 10), COST)
    caps = plan.Caps(max_usd=15.0, max_gpu_hours=3.0, max_shots=10)
    problems = plan.check_caps(manifest, caps)
    assert any("usd" in p for p in problems)
    assert any("gpu hours" in p for p in problems)
    assert not any("shots" in p for p in problems)
    ok = plan.build(scenes(6.5, 6.5), COST)
    assert plan.check_caps(ok, plan.Caps(max_usd=11.0, max_gpu_hours=3.2, max_shots=2)) == []
    with pytest.raises(plan.PlanError, match="usd"):
        plan.require_within(manifest, caps)


def test_sample_picks_evenly_spaced_shots_and_keeps_order() -> None:
    manifest = plan.build(scenes(*[6.5] * 12), COST)
    sample = plan.sample(manifest, 3, COST)
    assert [s.shot_id for s in sample.shots] == [
        "scene-001-shot-01",
        "scene-005-shot-01",
        "scene-009-shot-01",
    ]
    assert sample.estimate.usd_high == pytest.approx(3 * 5.29)
    assert plan.sample(manifest, 99, COST).shots == manifest.shots
    with pytest.raises(plan.PlanError):
        plan.sample(manifest, 0, COST)


def test_seconds_from_words_and_text_free_json() -> None:
    assert plan.seconds_from_words(150) == pytest.approx(60.0)
    manifest = plan.build(scenes(7.0), COST)
    text = json.dumps(manifest.to_dict())
    assert "shots" in text and "narration" not in text


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_rejects_invalid_audio_seconds(bad: float) -> None:
    with pytest.raises(plan.PlanError):
        plan.build(scenes(bad), COST)


def test_rejects_empty_and_duplicate_scenes() -> None:
    with pytest.raises(plan.PlanError):
        plan.build([], COST)
    with pytest.raises(plan.PlanError):
        plan.build([plan.SceneAudio("a", 3.0), plan.SceneAudio("a", 3.0)], COST)


def test_manifest_fingerprint_changes_with_any_input() -> None:
    a = plan.build(scenes(6.5, 3.0), COST)
    b = plan.build(scenes(6.5, 3.1), COST)
    assert a.fingerprint == plan.build(scenes(6.5, 3.0), COST).fingerprint
    assert a.fingerprint != b.fingerprint
