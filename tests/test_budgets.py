"""FP-56: the ceilings are read, and a request that cannot be enforced fails closed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clipper import budgets

REQUEST = Path("acceptance/production-run-request.json")


def test_the_repository_request_declares_both_ceilings() -> None:
    ceilings = budgets.read_ceilings_file(REQUEST)

    assert ceilings.max_gpu_seconds == 21600
    assert ceilings.max_estimated_usd == 10


def test_the_two_ceilings_vary_independently() -> None:
    wide_gpu = budgets.read_ceilings({"max_gpu_seconds": 1, "max_estimated_usd": 10})
    wide_money = budgets.read_ceilings({"max_gpu_seconds": 21600, "max_estimated_usd": 1})

    assert wide_gpu.exceeded_by(2, 0) == ("max_gpu_seconds",)
    assert wide_gpu.exceeded_by(0, 11) == ("max_estimated_usd",)
    assert wide_money.exceeded_by(2, 0) == ()
    assert wide_money.exceeded_by(0, 2) == ("max_estimated_usd",)


def test_a_usage_at_the_ceiling_is_not_over_it() -> None:
    ceilings = budgets.read_ceilings({"max_gpu_seconds": 10, "max_estimated_usd": 5})

    assert ceilings.exceeded_by(10, 5) == ()


@pytest.mark.parametrize(
    ("declared", "field"),
    [
        ({"max_estimated_usd": 10}, "max_gpu_seconds"),
        ({"max_gpu_seconds": 10}, "max_estimated_usd"),
        ({"max_gpu_seconds": -1, "max_estimated_usd": 10}, "max_gpu_seconds"),
        ({"max_gpu_seconds": 10, "max_estimated_usd": 0}, "max_estimated_usd"),
        ({"max_gpu_seconds": float("nan"), "max_estimated_usd": 10}, "max_gpu_seconds"),
        ({"max_gpu_seconds": 10, "max_estimated_usd": float("inf")}, "max_estimated_usd"),
        ({"max_gpu_seconds": "10", "max_estimated_usd": 10}, "max_gpu_seconds"),
        ({"max_gpu_seconds": True, "max_estimated_usd": 10}, "max_gpu_seconds"),
        ({"max_gpu_seconds": None, "max_estimated_usd": 10}, "max_gpu_seconds"),
    ],
)
def test_an_unenforceable_ceiling_fails_closed(declared: dict[str, object], field: str) -> None:
    with pytest.raises(budgets.CeilingError, match=field):
        budgets.read_ceilings(declared)


def test_a_request_file_that_cannot_be_read_fails_closed(tmp_path: Path) -> None:
    broken = tmp_path / "request.json"
    broken.write_text("{not json", encoding="utf-8")

    with pytest.raises(budgets.CeilingError, match="cannot read"):
        budgets.read_ceilings_file(broken)


def test_a_request_file_that_is_not_an_object_fails_closed(tmp_path: Path) -> None:
    listing = tmp_path / "request.json"
    listing.write_text(json.dumps([1, 2]), encoding="utf-8")

    with pytest.raises(budgets.CeilingError, match="not an object"):
        budgets.read_ceilings_file(listing)


@pytest.mark.parametrize("usage", [-1, float("nan"), float("inf")])
def test_invalid_usage_fails_closed(usage: float) -> None:
    ceilings = budgets.read_ceilings({"max_gpu_seconds": 10, "max_estimated_usd": 5})
    with pytest.raises(budgets.CeilingError, match="gpu_seconds"):
        ceilings.exceeded_by(usage, 0)


@pytest.mark.parametrize(
    ("declared", "error"),
    [
        ({"max_gpu_seconds": 5, "max_estimated_usd": 2}, None),
        ({"max_gpu_seconds": 4, "max_estimated_usd": 2}, "max_gpu_seconds"),
        ({"max_gpu_seconds": 5, "max_estimated_usd": 1}, "max_estimated_usd"),
        ({"max_gpu_seconds": 4, "max_estimated_usd": 1}, "max_gpu_seconds, max_estimated_usd"),
    ],
)
def test_production_totals_count_all_rows_and_enforce_each_ceiling(
    declared: dict[str, object], error: str | None
) -> None:
    ceilings = budgets.read_ceilings(declared)
    evidence = [
        {"gpu_seconds": 2, "estimated_cost_usd": 0.5},
        {"gpu_seconds": 3, "estimated_cost_usd": 1.5},
    ]
    if error is not None:
        with pytest.raises(budgets.CeilingError, match=error):
            budgets.require_usage_within_ceilings(ceilings, evidence, require_evidence=True)
    else:
        assert budgets.require_usage_within_ceilings(
            ceilings, evidence, require_evidence=True
        ) == budgets.UsageTotals(5, 2)


@pytest.mark.parametrize("field", ["gpu_seconds", "estimated_cost_usd"])
@pytest.mark.parametrize("invalid", [-1, float("nan"), float("inf"), True, None, "1", 10**400])
def test_invalid_usage_row_cannot_be_hidden_by_a_valid_total(field: str, invalid: object) -> None:
    ceilings = budgets.read_ceilings({"max_gpu_seconds": 10, "max_estimated_usd": 10})
    valid = {"gpu_seconds": 5, "estimated_cost_usd": 5}
    with pytest.raises(budgets.CeilingError, match=field):
        budgets.require_usage_within_ceilings(
            ceilings, [valid, {**valid, field: invalid}], require_evidence=True
        )


def test_usage_evidence_cannot_silently_disappear_when_required() -> None:
    ceilings = budgets.read_ceilings({"max_gpu_seconds": 10, "max_estimated_usd": 10})
    with pytest.raises(budgets.CeilingError, match="no usage accounting"):
        budgets.require_usage_within_ceilings(ceilings, [], require_evidence=True)
    assert budgets.require_usage_within_ceilings(
        ceilings, [], require_evidence=False
    ) == budgets.UsageTotals(0, 0)


def test_overflow_of_valid_rows_fails_closed() -> None:
    ceilings = budgets.read_ceilings({"max_gpu_seconds": 10, "max_estimated_usd": 10})
    records = [{"gpu_seconds": 1e308, "estimated_cost_usd": 0}] * 2
    with pytest.raises(budgets.CeilingError, match="aggregate usage"):
        budgets.require_usage_within_ceilings(ceilings, records, require_evidence=True)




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