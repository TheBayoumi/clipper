from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import wan_full_book_episode as episode  # noqa: E402
import wan_shared_shot_cache as shot_cache  # noqa: E402


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _shot_tree(tmp_path: Path) -> tuple[dict[str, Any], list[Path], Path, Path]:
    """A plan, its shot folder and the source artefacts prepare_concat reads."""
    frames = tmp_path / "artifacts" / "full-book" / "frames"
    source = tmp_path / "artifacts" / "full-book" / "source"
    frames.mkdir(parents=True)
    source.mkdir(parents=True)
    frame = frames / "shot-1.png"
    frame.write_bytes(b"f" * 512)
    voice = source / "shot-1.wav"
    voice.write_bytes(b"a" * 4096)
    shot_dir = tmp_path / "shot-1"
    shot_dir.mkdir()
    video = shot_dir / "wan-s2v-candidate.mp4"
    video.write_bytes(b"v" * 400_000)
    manifest = shot_dir / "model-evidence.json"
    plan_shot = {
        "id": "shot-1",
        "keyframe_name": "shot-1",
        "audio": "shot-1.wav",
        "audio_sha256": _sha(voice.read_bytes()),
        "prompt": "a calm wide shot",
        "seed": 724,
        "duration_seconds": 8.0,
    }
    manifest.write_text(
        json.dumps(
            {
                "schema": "clipper-wan-s2v-modal-v1",
                "model_id": shot_cache.WAN_MODEL_ID,
                "model_revision": shot_cache.WAN_REVISION,
                "image_sha256": _sha(frame.read_bytes()),
                "audio_sha256": plan_shot["audio_sha256"],
                "prompt_sha256": _sha(plan_shot["prompt"].encode("utf-8")),
                "seed": plan_shot["seed"],
                "status": "CANDIDATE_GENERATED_NOT_VISUALLY_APPROVED",
                "publish_eligible": False,
                "creative_review": "PENDING",
                "video_sha256": _sha(video.read_bytes()),
            }
        ),
        encoding="utf-8",
    )
    plan = {"schema": episode.SCHEMA, "seconds": 37.0, "shots": [plan_shot], "fingerprint": "x"}
    return plan, [shot_dir], frame, voice


def test_a_substituted_narration_is_refused_even_with_matching_render_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP-25: the plan's audio digest is the anchor, not the current file's."""
    plan, paths, _frame, voice = _shot_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    voice.write_bytes(b"b" * 4096)
    # The attacker also rewrites the manifest so the render evidence matches the
    # substituted narration. Only the plan's own digest can still catch it.
    manifest = paths[0] / "model-evidence.json"
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["audio_sha256"] = _sha(voice.read_bytes())
    manifest.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(episode.EpisodeError, match="narration does not match the plan"):
        episode.prepare_concat(plan, paths, tmp_path / "out", None)


def test_a_substituted_render_is_refused_when_the_narration_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, paths, _frame, _voice = _shot_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    (paths[0] / "wan-s2v-candidate.mp4").write_bytes(b"z" * 400_000)

    with pytest.raises(episode.EpisodeError, match="invalid or missing current-audio Wan shot"):
        episode.prepare_concat(plan, paths, tmp_path / "out", None)
