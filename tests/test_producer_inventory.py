from __future__ import annotations

import pytest

from clipper import producer_inventory


@pytest.fixture(autouse=True)
def _clean() -> None:
    producer_inventory.reset("exec-1")
    producer_inventory.reset("exec-2")


def test_a_closed_inventory_names_every_registered_invocation() -> None:
    producer_inventory.register("exec-1", "fc-A", "source_policy_visual_scout")
    producer_inventory.register("exec-1", "fc-B", "rendered_clip_review")

    sealed = producer_inventory.close_admission("exec-1")

    assert sealed["closed"] is True
    assert [item["invocation_id"] for item in sealed["invocations"]] == ["fc-A", "fc-B"]
    assert producer_inventory.sealed("exec-1") == sealed


def test_an_absent_inventory_is_not_an_empty_one() -> None:
    """FP-30: missing closure evidence and a genuinely empty producer set differ."""
    assert producer_inventory.sealed("exec-1") is None

    sealed = producer_inventory.close_admission("exec-1")

    assert sealed["invocations"] == []
    assert sealed["closed"] is True
    assert producer_inventory.sealed("exec-1") is not None


def test_registration_after_closure_is_refused() -> None:
    producer_inventory.close_admission("exec-1")

    with pytest.raises(producer_inventory.ProducerAdmissionClosed):
        producer_inventory.register("exec-1", "fc-LATE", "source_policy_visual_scout")


def test_the_digest_changes_with_the_contents() -> None:
    producer_inventory.register("exec-1", "fc-A", "source_policy_visual_scout")
    first = producer_inventory.close_admission("exec-1")
    producer_inventory.reset("exec-1")
    producer_inventory.register("exec-1", "fc-A", "source_policy_visual_scout")
    producer_inventory.register("exec-1", "fc-B", "source_policy_visual_scout")
    second = producer_inventory.close_admission("exec-1")

    assert first["digest"] != second["digest"]


def test_verify_accepts_a_sealed_inventory_and_refuses_a_tampered_one() -> None:
    producer_inventory.register("exec-1", "fc-A", "source_policy_visual_scout")
    sealed = producer_inventory.close_admission("exec-1")

    assert producer_inventory.verify(sealed, execution_id="exec-1") is sealed

    tampered = dict(sealed, invocations=[{"invocation_id": "fc-Z", "task": "x"}])
    with pytest.raises(producer_inventory.ProducerInventoryError, match="digest"):
        producer_inventory.verify(tampered, execution_id="exec-1")


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (None, "not an object"),
        ({"execution_id": "exec-2", "closed": True, "invocations": []}, "names execution"),
        ({"execution_id": "exec-1", "closed": False, "invocations": []}, "closed set"),
        ({"execution_id": "exec-1", "closed": True}, "no invocation list"),
        (
            {
                "execution_id": "exec-1",
                "closed": True,
                "invocations": [{"invocation_id": "fc-A"}, {"invocation_id": "fc-A"}],
            },
            "repeats",
        ),
    ],
)
def test_verify_refuses_a_malformed_inventory(payload: object, reason: str) -> None:
    with pytest.raises(producer_inventory.ProducerInventoryError, match=reason):
        producer_inventory.verify(payload, execution_id="exec-1")
