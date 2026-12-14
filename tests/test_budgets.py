

@pytest.mark.parametrize(
    ("gpu", "money"),
    [
        (float("nan"), 1),
        (1, float("nan")),
        (-1, 1),
        (1, 0),
        (float("inf"), 1),
        (True, 1),
        ("10", 1),
        (None, 1),
    ],
)
def test_a_ceiling_object_cannot_be_constructed_unenforceable(gpu: object, money: object) -> None:
    with pytest.raises(budgets.CeilingError):
        budgets.Ceilings(max_gpu_seconds=gpu, max_estimated_usd=money)  # type: ignore[arg-type]


def test_a_validated_ceiling_object_still_enforces_both_limits() -> None:
    ceilings = budgets.Ceilings(max_gpu_seconds=5, max_estimated_usd=2)

    assert ceilings.exceeded_by(5, 2) == ()
    assert ceilings.exceeded_by(6, 2) == ("max_gpu_seconds",)


def test_a_total_exactly_at_the_ceiling_is_accepted_and_one_unit_over_is_not() -> None:
    """FP-11: the boundary is inclusive, and each ceiling is enforced on its own."""
    import pytest as _pytest

    ceilings = budgets.Ceilings(max_gpu_seconds=100.0, max_estimated_usd=5.0)
    assert ceilings.exceeded_by(100.0, 5.0) == ()
    assert ceilings.exceeded_by(100.001, 0.0) == ("max_gpu_seconds",)
    assert ceilings.exceeded_by(0.0, 5.001) == ("max_estimated_usd",)
    # the ceilings move independently
    wider_money = budgets.Ceilings(max_gpu_seconds=100.0, max_estimated_usd=50.0)
    assert wider_money.exceeded_by(100.0, 5.001) == ()
    assert wider_money.exceeded_by(100.001, 5.001) == ("max_gpu_seconds",)
    tighter_gpu = budgets.Ceilings(max_gpu_seconds=1.0, max_estimated_usd=5.0)
    assert tighter_gpu.exceeded_by(1.001, 5.0) == ("max_gpu_seconds",)
    with _pytest.raises(budgets.CeilingError, match="max_gpu_seconds"):
        budgets.Ceilings(max_gpu_seconds=0.0, max_estimated_usd=5.0)
