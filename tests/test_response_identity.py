"""FP-07/T8: the caller authenticates the identity attached to the answer.

A worker that checks the request proves the request was meant for it. It does not
prove the answer came from it, so the answer carries the producing deployment's
identity and the caller compares it before using the result.
"""

from __future__ import annotations

from pathlib import Path
import pytest

from clipper.deployment_identity import ResponseIdentityError, require_matching_identity

GOOD = {
    "app": "clipper-open-editor",
    "deployed_git_sha": "a" * 40,
    "deployment_run_id": "1234",
    "deployment_attempt": "1",
}


def test_a_matching_answer_is_accepted() -> None:
    returned = require_matching_identity({"deployment_identity": dict(GOOD)}, GOOD)
    assert returned == GOOD


def test_an_answer_without_an_identity_is_refused() -> None:
    with pytest.raises(ResponseIdentityError, match="carries no deployment identity"):
        require_matching_identity({"value": {}}, GOOD)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("app", "clipper-other-app", "different application"),
        ("deployed_git_sha", "b" * 40, "different commit"),
        ("deployment_run_id", "9999", "different run"),
        ("deployment_attempt", "2", "same run, different attempt"),
    ],
)
def test_an_answer_from_another_deployment_is_refused(field: str, value: str, reason: str) -> None:
    foreign = dict(GOOD, **{field: value})
    with pytest.raises(ResponseIdentityError, match=f"at {field}"):
        require_matching_identity({"deployment_identity": foreign}, GOOD)


@pytest.mark.parametrize(
    "field", ["app", "deployed_git_sha", "deployment_run_id", "deployment_attempt"]
)
def test_an_answer_missing_a_field_is_refused(field: str) -> None:
    partial = {k: v for k, v in GOOD.items() if k != field}
    with pytest.raises(ResponseIdentityError, match=f"carries no {field}"):
        require_matching_identity({"deployment_identity": partial}, GOOD)


def test_the_expected_identity_must_be_established_too() -> None:
    """An expected record missing a field is not a match, it is an unknown."""
    with pytest.raises(ResponseIdentityError, match="expected identity"):
        require_matching_identity(
            {"deployment_identity": dict(GOOD)}, {"app": "clipper-open-editor"}
        )


def test_the_editorial_provider_refuses_a_substituted_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The consumer path: a valid result from another deployment is not used."""
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    from clipper.providers.base import ModelIdentity
    from clipper.providers.modal import ModalEditorialProvider

    identity = ModelIdentity(
        "editor", "requested", "none", "modal-transformers", "prompt", "schema"
    )
    monkeypatch.setenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", json.dumps(GOOD, sort_keys=True))
    response = {
        "value": {"ok": True},
        "model": identity.to_dict(),
        "usage": {},
        "runtime": {"worker_lifecycle_id": "w", "model_load_count": 1},
        "deployment_identity": dict(GOOD, deployment_attempt="2"),
    }
    complete = SimpleNamespace(remote=Mock(return_value=response))
    class_handle = Mock(return_value=SimpleNamespace(complete=complete))
    modal = SimpleNamespace(Cls=SimpleNamespace(from_name=Mock(return_value=class_handle)))
    provider = ModalEditorialProvider(
        app_name="clipper-open-editor",
        class_name="EditorialModel",
        method_name="complete",
        identity=identity,
    )
    with (
        patch("clipper.providers.modal.importlib.import_module", return_value=modal),
        pytest.raises(ResponseIdentityError, match="deployment_attempt"),
    ):
        provider.complete_json(task="task", payload={})


def _vision_identity_response(identity: dict[str, str]) -> dict[str, object]:
    return {
        "value": {"observations": []},
        "model": {"model_id": "vision-model", "revision": "rev", "quantization": "none"},
        "usage": {},
        "runtime": {},
        "deployment_identity": identity,
    }


@pytest.mark.parametrize(
    ("returned", "refused"),
    [
        (dict(GOOD, app="clipper-open-editor"), False),
        ({}, True),
        (dict(GOOD, app="other-app"), True),
        (dict(GOOD, deployed_git_sha="b" * 40), True),
        (dict(GOOD, deployment_run_id="9999"), True),
        (dict(GOOD, deployment_attempt="2"), True),
    ],
)
def test_vision_inference_authenticates_the_returned_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returned: dict[str, str],
    refused: bool,
) -> None:
    """FP-07/T8: the spawned vision call returns through the same check as the rest."""
    import json as _json
    from unittest.mock import Mock, patch

    from clipper.providers.base import ModelIdentity
    from clipper.providers.modal import ModalVisionProvider

    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"frame")
    monkeypatch.setenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", _json.dumps(GOOD, sort_keys=True))
    provider = ModalVisionProvider(
        app_name="clipper-open-editor",
        identity=ModelIdentity("vision-model", "rev", "none", "test", "prompt", "schema"),
        function_name="vision",
    )
    call = Mock()
    call.get.return_value = _vision_identity_response(returned)
    function = Mock()
    function.spawn.return_value = call

    with patch.object(provider, "_function", return_value=function):
        if refused:
            with pytest.raises(ResponseIdentityError):
                provider.inspect(task="source_policy_visual_scout", frames=[frame], context={})
        else:
            result = provider.inspect(task="source_policy_visual_scout", frames=[frame], context={})
            assert result.value == {"observations": []}


def test_the_production_root_refuses_a_substituted_cycle_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FP-07/T8/T9: a well-formed cycle result from another deployment is not used."""
    import json as _json
    from unittest.mock import Mock, patch

    from clipper import modal_execution
    from clipper.models import VideoCandidate

    identity = {
        "app": "clipper-production-pipeline",
        "deployed_git_sha": "a" * 40,
        "deployment_run_id": "1234",
        "deployment_attempt": "1",
    }
    monkeypatch.setenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", _json.dumps(identity, sort_keys=True))
    import sys
    import types

    from unittest.mock import MagicMock

    fake_modal = MagicMock()
    fake_modal.exception.NotFoundError = FileNotFoundError
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    brief = tmp_path / "brief.json"
    brief.write_text(
        _json.dumps(
            {
                "campaign_id": "campaign",
                "title": "Podcast",
                "objective": "Find worthwhile complete clips",
                "targets": {
                    "mode": "explicit",
                    "videos": [
                        {
                            "video_id": "v1",
                            "url": "https://www.youtube.com/watch?v=v1",
                            "channel_id": "UC1",
                        }
                    ],
                },
                "rights": {"confirmed": True, "authorized_channels": ["UC1"]},
                "content_constraints": {"min_clip_seconds": 20, "max_clip_seconds": 45},
            }
        ),
        encoding="utf-8",
    )
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    evidence = {"video_id": "v1", "channel_id": "UC1", "sha256": "a" * 64}
    substituted = {
        "status": "PASS",
        "execution_mode": "content-addressed-resume",
        "execution_id": "e" * 32,
        "deployed_git_sha": "a" * 40,
        "deployment_identity": dict(identity, deployment_attempt="2"),
        "run_path": "/campaign-run",
        "run_volume": "clipper-production-artifacts",
    }
    with (
        patch.object(modal_execution, "ensure_modal_runtime"),
        patch.object(modal_execution, "_explicit_candidates", return_value=[candidate]),
        patch.object(modal_execution, "_verify_deployed_runtime_sha", return_value="a" * 40),
        patch.object(
            modal_execution,
            "_authenticated_deployment_identities",
            return_value={"pipeline": identity, "model": dict(identity, app="clipper-open-editor")},
        ),
        patch.object(modal_execution, "_acquire_remote_source", return_value=evidence),
        patch.object(modal_execution, "_materialize_remote_run") as materialize,
        patch.object(
            modal_execution,
            "_invoke_remote_tracked",
            side_effect=lambda *args, **kwargs: dict(
                substituted, execution_id=str(args[1]["execution_id"])
            ),
        ),
        pytest.raises(ResponseIdentityError, match="deployment_attempt"),
    ):
        modal_execution.run_modal_pipeline(
            brief,
            artifact_root=tmp_path / "artifacts",
            resume_from_run_id=None,
            render=True,
            fresh_inference=False,
        )
    # nothing was published: the refusal happens before the run is materialized
    materialize.assert_not_called()
    published = (
        list((tmp_path / "artifacts").rglob("*")) if (tmp_path / "artifacts").exists() else []
    )
    assert published == []


def test_the_production_root_accepts_the_cycle_result_it_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The positive control: the same run accepts an answer from the verified deployment."""
    import json as _json
    import sys
    import types
    from unittest.mock import MagicMock, patch

    from clipper import modal_execution
    from clipper.models import VideoCandidate

    identity = {
        "app": "clipper-production-pipeline",
        "deployed_git_sha": "a" * 40,
        "deployment_run_id": "1234",
        "deployment_attempt": "1",
    }
    monkeypatch.setenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", _json.dumps(identity, sort_keys=True))
    fake_modal = MagicMock()
    fake_modal.exception.NotFoundError = FileNotFoundError
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    brief = tmp_path / "brief.json"
    brief.write_text(
        _json.dumps(
            {
                "campaign_id": "campaign",
                "title": "Podcast",
                "objective": "Find worthwhile complete clips",
                "targets": {
                    "mode": "explicit",
                    "videos": [
                        {
                            "video_id": "v1",
                            "url": "https://www.youtube.com/watch?v=v1",
                            "channel_id": "UC1",
                        }
                    ],
                },
                "rights": {"confirmed": True, "authorized_channels": ["UC1"]},
                "content_constraints": {"min_clip_seconds": 20, "max_clip_seconds": 45},
            }
        ),
        encoding="utf-8",
    )
    candidate = VideoCandidate("v1", "Title", "UC1", "Channel", "https://youtu.be/v1")
    evidence = {"video_id": "v1", "channel_id": "UC1", "sha256": "a" * 64}
    matching = {
        "status": "PASS",
        "execution_mode": "content-addressed-resume",
        "deployed_git_sha": "a" * 40,
        "deployment_identity": identity,
        "run_path": "/campaign-run",
        "run_volume": "clipper-production-artifacts",
    }
    published = {"status": "PASS", "run_path": "/campaign-run"}
    with (
        patch.object(modal_execution, "ensure_modal_runtime"),
        patch.object(modal_execution, "_explicit_candidates", return_value=[candidate]),
        patch.object(modal_execution, "_verify_deployed_runtime_sha", return_value="a" * 40),
        patch.object(
            modal_execution,
            "_authenticated_deployment_identities",
            return_value={"pipeline": identity, "model": dict(identity, app="clipper-open-editor")},
        ),
        patch.object(modal_execution, "_acquire_remote_source", return_value=evidence),
        patch.object(
            modal_execution,
            "_invoke_remote_tracked",
            side_effect=lambda *args, **kwargs: dict(
                matching, execution_id=str(args[1]["execution_id"])
            ),
        ),
        patch.object(
            modal_execution, "_materialize_remote_run", return_value=published
        ) as materialize,
    ):
        result = modal_execution.run_modal_pipeline(
            brief,
            artifact_root=tmp_path / "artifacts",
            resume_from_run_id=None,
            render=True,
            fresh_inference=False,
        )
    assert result == published
    materialize.assert_called_once()
