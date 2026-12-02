"""Shadow-experiment profile: two-GPU FP8 placement facts and unchanged existing profiles."""

from clipper.books import model_profile, private_phase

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
