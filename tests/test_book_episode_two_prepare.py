"""Episode 02 must differ from the established Atomic Habits pilot."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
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

    first_payload = pilot.render_jobs_payload([], "edl", pilot.brief_identity(first))
    second_payload = pilot.render_jobs_payload([], "edl", pilot.brief_identity(second))

    def key(payload: dict) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    assert key(first_payload) != key(second_payload)


def test_the_assembler_refuses_render_jobs_built_from_a_different_brief(
    tmp_path: Path,
) -> None:
    """FP-18: the assembler holds the render matrix to the approved brief."""
    source = tmp_path / "source"
    source.mkdir()
    brief = _sealed_brief(source)
    edl = {"fingerprint": "e" * 64, "shots": [{"id": "shot-00"}]}
    jobs = [{"id": "shot-00", "index": 0}]

    (source / "audio-locked-edl.json").write_text(json.dumps(edl), encoding="utf-8")
    (source / "render-jobs.json").write_text(
        json.dumps(pilot.render_jobs_payload(jobs, edl["fingerprint"], "0" * 64)),
        encoding="utf-8",
    )

    with pytest.raises(editor.AssemblyError, match="built from a different brief"):
        assemble.build_assets(tmp_path)

    assert brief["brief_sha256"] != "0" * 64
