"""Shadow-experiment profile: two-GPU FP8 placement facts and unchanged existing profiles."""

from typing import Any

import pytest

from clipper.books import model_profile, private_phase, scripting

SHADOW = "qwen3.6-35b-a3b-fp8-constrained-audit"


def test_shadow_profile_pins_official_fp8_revision_and_two_gpus() -> None:
    profile = model_profile.get(SHADOW)
    assert profile.model == "Qwen/Qwen3.6-35B-A3B-FP8"
    assert profile.revision == "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"
    assert profile.load_device_map == "auto"
    assert profile.gpu_count == 2
    assert profile.constrain_audit_json is True


def test_existing_profiles_keep_single_device_placement_and_fingerprint_shape() -> None:
    base = model_profile.get("qwen3.5-4b-constrained-audit")
    assert (base.load_device_map, base.gpu_count) == ("", 1)
    assert model_profile.get(SHADOW).fingerprint != base.fingerprint


def test_two_gpu_accelerator_needs_the_l4_approval_string() -> None:
    assert ("L4:2", "EXPLICIT_PRIVATE_L4_PHASE") in private_phase.RESOURCE_APPROVALS
    assert ("L4:2", "EXPLICIT_PRIVATE_CPU_PHASE") not in private_phase.RESOURCE_APPROVALS


def test_thinking_profile_renders_thinking_on_and_keeps_json_unconstrained() -> None:
    profile = model_profile.get("qwen3.6-35b-a3b-fp8-thinking-constrained-audit")
    assert profile.template_kwargs == {"enable_thinking": True}
    assert profile.constrain_audit_json is False
    assert profile.sampling["temperature"] == 0.7
    assert profile.model == model_profile.get("qwen3.6-35b-a3b-fp8-constrained-audit").model


class _Tok:
    unk_token_id = 0

    def __init__(self, close: int = 9) -> None:
        self.close = close

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.close


def test_split_reasoning_uses_the_first_close_token_id() -> None:
    from clipper.books import scripting

    count, reply = scripting._split_reasoning(_Tok(), [5, 6, 9, 7, 9, 8])
    assert count == 3
    assert list(reply) == [7, 9, 8]


def test_split_reasoning_fails_without_close_or_without_a_single_close_token() -> None:
    import pytest

    from clipper.books import scripting

    with pytest.raises(scripting.ThinkingBoundaryFailure) as missing:
        scripting._split_reasoning(_Tok(), [5, 6, 7])
    assert (missing.value.status, missing.value.total_tokens) == ("NO_CLOSE", 3)
    assert missing.value.raw == ""
    with pytest.raises(scripting.ThinkingBoundaryFailure) as unknown:
        scripting._split_reasoning(_Tok(close=0), [5, 9])
    assert unknown.value.status == "NO_CLOSE_TOKEN"


def test_hybrid_receipts_follow_the_profile_thinking_switch() -> None:
    from clipper.books import chapter_hybrid

    with model_profile.use(model_profile.get("qwen3.6-35b-a3b-fp8-constrained-audit")):
        assert chapter_hybrid._thinking_enabled() is False
        assert chapter_hybrid._template_contract() == chapter_hybrid.CHAT_TEMPLATE_CONTRACT
    with model_profile.use(model_profile.get("qwen3.6-35b-a3b-fp8-thinking-constrained-audit")):
        assert chapter_hybrid._thinking_enabled() is True
        assert chapter_hybrid._template_contract() == chapter_hybrid.CHAT_TEMPLATE_CONTRACT_THINKING


def test_progress_criteria_prints_counts_only(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    import importlib
    import types

    class _Base:
        pass

    fake = types.SimpleNamespace(StoppingCriteria=_Base, StoppingCriteriaList=list)
    real = importlib.import_module
    monkeypatch.setattr(
        scripting.importlib,
        "import_module",
        lambda name: fake if name == "transformers" else real(name),
    )

    class _Torch:
        bool = "bool"

        @staticmethod
        def zeros(n: int, dtype: object, device: object) -> tuple[int, object]:
            return (n, dtype)

    class _Ids:
        def __init__(self, n: int) -> None:
            self.shape = (1, n)
            self.device = "cpu"

    wrapped = scripting._progress_criteria(_Torch, 10, every=5)
    assert isinstance(wrapped, list) and len(wrapped) == 1
    crit = wrapped[0]
    assert crit(_Ids(12), None) == (1, "bool")
    assert crit(_Ids(16), None) == (1, "bool")
    out = capsys.readouterr().out
    assert "GEN_START prompt_tokens=10" in out
    assert "GEN_PROGRESS new_tokens=6" in out
    assert out.count("GEN_PROGRESS") == 1
