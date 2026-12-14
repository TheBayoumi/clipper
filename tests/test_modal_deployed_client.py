from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load(monkeypatch: pytest.MonkeyPatch, response: dict[str, Any]) -> Any:
    """Load the client with a fake modal module whose one function answers with response."""
    scripts = str(Path("scripts").resolve())
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    calls: list[dict[str, Any]] = []

    class _Function:
        @staticmethod
        def from_name(*_args: object, **_kwargs: object) -> object:
            class _Bound:
                def remote(self, *args: object, **kwargs: object) -> dict[str, Any]:
                    calls.append({"args": args, "kwargs": kwargs})
                    return dict(response)

            return _Bound()

    fake = types.ModuleType("modal")
    fake.Function = _Function  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake)

    path = Path("scripts/modal_deployed_client.py")
    spec = importlib.util.spec_from_file_location("modal_deployed_client_fp26", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load the deployed client")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.remote_calls = calls
    return module


def _speaking_inputs(tmp_path: Path) -> tuple[SimpleNamespace, bytes, bytes]:
    reference = tmp_path / "reference.png"
    narration = tmp_path / "narration.wav"
    reference.write_bytes(b"reference-bytes" * 100)
    narration.write_bytes(b"narration-bytes" * 4_000)
    output = tmp_path / "shot"
    args = SimpleNamespace(
        app="clipper-wan",
        reference=str(reference),
        audio=str(narration),
        output=str(output),
        prompt="a calm wide shot",
        seed=724,
    )
    return args, reference.read_bytes(), narration.read_bytes()


def _video() -> bytes:
    return b"v" * 400_000


def _passing_response(video: bytes) -> dict[str, Any]:
    return {
        "video": video,
        "video_sha256": _sha(video),
        "model_id": "Wan-AI/Wan2.2-S2V-14B",
        "model_revision": "dab4e9c55bbe4c8c4d03db1c2c98c7f0ac9c454b",
    }


def test_a_passing_response_writes_every_field_its_consumers_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _video()
    module = _load(monkeypatch, _passing_response(video))
    args, _reference, _narration = _speaking_inputs(tmp_path)

    module.render_speaking(args)

    manifest = json.loads((tmp_path / "shot" / "model-evidence.json").read_text(encoding="utf-8"))
    from wan_shared_shot_cache import verified_wan_output

    assert verified_wan_output(
        tmp_path / "shot" / "wan-s2v-candidate.mp4",
        tmp_path / "shot" / "model-evidence.json",
        _sha(Path(args.reference).read_bytes()),
        _sha(Path(args.audio).read_bytes()),
        args.prompt,
        args.seed,
    )
    for field in (
        "schema",
        "model_id",
        "model_revision",
        "image_sha256",
        "audio_sha256",
        "prompt_sha256",
        "seed",
        "status",
        "publish_eligible",
        "creative_review",
        "video_sha256",
    ):
        assert field in manifest, field


@pytest.mark.parametrize(
    ("field", "hostile"),
    [
        ("schema", "clipper-evil-v9"),
        ("creative_review", "APPROVED"),
        ("publish_eligible", True),
        ("status", "PASS"),
        ("image_sha256", "f" * 64),
        ("audio_sha256", "f" * 64),
        ("prompt_sha256", "f" * 64),
        ("seed", 999),
    ],
)
def test_a_remote_response_cannot_overwrite_a_locally_established_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    hostile: object,
) -> None:
    """FP-26: identity and review state come from validated local inputs."""
    video = _video()
    response = _passing_response(video)
    response[field] = hostile
    module = _load(monkeypatch, response)
    args, _reference, _narration = _speaking_inputs(tmp_path)

    module.render_speaking(args)

    manifest = json.loads((tmp_path / "shot" / "model-evidence.json").read_text(encoding="utf-8"))
    assert manifest[field] != hostile, f"the response overwrote {field}"


def test_an_unexpected_remote_field_is_excluded_from_the_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _video()
    response = _passing_response(video)
    response["grant_publish"] = True
    response["approved_by"] = "remote"
    module = _load(monkeypatch, response)
    args, _reference, _narration = _speaking_inputs(tmp_path)

    module.render_speaking(args)

    manifest = json.loads((tmp_path / "shot" / "model-evidence.json").read_text(encoding="utf-8"))
    assert "grant_publish" not in manifest
    assert "approved_by" not in manifest


def test_a_response_whose_digest_does_not_match_its_bytes_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _video()
    response = _passing_response(video)
    response["video_sha256"] = "a" * 64
    module = _load(monkeypatch, response)
    args, _reference, _narration = _speaking_inputs(tmp_path)

    with pytest.raises(RuntimeError, match="SHA mismatch"):
        module.render_speaking(args)

    manifest = json.loads((tmp_path / "shot" / "model-evidence.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "GENERATION_FAILED"
    assert manifest["publish_eligible"] is False


@pytest.mark.parametrize(
    ("field", "hostile"),
    [("model_id", "evil/model"), ("model_revision", "0" * 40)],
)
def test_a_response_claiming_another_model_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    hostile: object,
) -> None:
    """FP-26: provenance is compared, not adopted, so a lie is a refusal."""
    video = _video()
    response = _passing_response(video)
    response[field] = hostile
    module = _load(monkeypatch, response)
    args, _reference, _narration = _speaking_inputs(tmp_path)

    with pytest.raises(RuntimeError, match="provenance"):
        module.render_speaking(args)

    manifest = json.loads((tmp_path / "shot" / "model-evidence.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "GENERATION_FAILED"
    assert manifest[field] != hostile


def test_a_keyframe_response_cannot_overwrite_local_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP-26 is blast-complete: the keyframe manifest has the same boundary."""
    png = b"p" * 2048
    module = _load(
        monkeypatch,
        {
            "png": png,
            "image_sha256": _sha(png),
            "shot": "evil-shot",
            "status": "PASS",
            "publish_eligible": True,
            "creative_review": "APPROVED",
            "grant_publish": True,
        },
    )
    request = {"shot": "shot-1", "prompt": "a still", "image_sha256": "local"}
    monkeypatch.setattr(module, "prepare", lambda *_a, **_k: dict(request))
    monkeypatch.setattr(module, "verified_local_keyframe", lambda *_a, **_k: False)
    reference = tmp_path / "reference.png"
    reference.write_bytes(b"r" * 100)
    storyboard = tmp_path / "storyboard.json"
    storyboard.write_text("{}", encoding="utf-8")
    output = tmp_path / "keyframes"
    args = SimpleNamespace(
        app="clipper-qwen",
        reference=str(reference),
        storyboard=str(storyboard),
        shot_ids="shot-1",
        output=str(output),
    )

    module.render_keyframes(args)

    manifest = json.loads((output / "shot-1.json").read_text(encoding="utf-8"))
    assert manifest["shot"] == "shot-1"
    assert manifest["publish_eligible"] is False
    assert manifest["creative_review"] == "PENDING"
    assert manifest["status"] == "FRAME_GENERATED_TECHNICAL_CANDIDATE"
    assert manifest["image_sha256"] == _sha(png)
    assert "grant_publish" not in manifest


def test_the_response_digest_is_computed_here_and_not_taken_from_the_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FP-26: a digest the answer asserts about itself proves nothing."""
    video = _video()
    response = _passing_response(video)
    response["response_sha256"] = "f" * 64
    module = _load(monkeypatch, response)
    args, _reference, _narration = _speaking_inputs(tmp_path)

    module.render_speaking(args)

    manifest = json.loads((tmp_path / "shot" / "model-evidence.json").read_text(encoding="utf-8"))
    received = {key: value for key, value in response.items() if key != "video"}
    received["video"] = video
    assert manifest["response_sha256"] == module.response_digest(video, received)
    assert manifest["response_sha256"] != "f" * 64


def test_the_keyframe_response_digest_is_computed_here(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    png = b"p" * 2048
    response = {
        "png": png,
        "image_sha256": _sha(png),
        "response_sha256": "e" * 64,
    }
    module = _load(monkeypatch, response)
    request = {"shot": "shot-1", "prompt": "a still", "image_sha256": "local"}
    monkeypatch.setattr(module, "prepare", lambda *_a, **_k: dict(request))
    monkeypatch.setattr(module, "verified_local_keyframe", lambda *_a, **_k: False)
    reference = tmp_path / "reference.png"
    reference.write_bytes(b"r" * 100)
    storyboard = tmp_path / "storyboard.json"
    storyboard.write_text("{}", encoding="utf-8")
    output = tmp_path / "keyframes"
    args = SimpleNamespace(
        app="clipper-qwen",
        reference=str(reference),
        storyboard=str(storyboard),
        shot_ids="shot-1",
        output=str(output),
    )

    module.render_keyframes(args)

    manifest = json.loads((output / "shot-1.json").read_text(encoding="utf-8"))
    received = {key: value for key, value in response.items() if key != "png"}
    received["png"] = png
    assert manifest["response_sha256"] == module.response_digest(png, received)
    assert manifest["response_sha256"] != "e" * 64
    for key, value in request.items():
        if key == "image_sha256":
            # The digest is the locally computed one, never the request's claim.
            assert manifest[key] == _sha(png)
            continue
        assert manifest[key] == value, key
