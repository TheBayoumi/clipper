from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest


def _load_lifecycle_validator():
    path = Path("scripts/validate_editorial_lifecycle.py")
    spec = importlib.util.spec_from_file_location("validate_editorial_lifecycle_hilp129", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load editorial lifecycle validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_editorial_call_closure


validate_editorial_call_closure = _load_lifecycle_validator()


def _start(invocation: str, lifecycle: str, task: str = "source_hazards:x") -> dict:
    return {
        "app": "clipper-production-pipeline",
        "authoritative": True,
        "event": "editorial_remote_call_start",
        "execution_id": "exec-129",
        "invocation_id": invocation,
        "producer_lifecycle_id": lifecycle,
        "task": task,
    }


def _terminal(invocation: str, lifecycle: str, task: str = "source_hazards:x") -> dict:
    return {
        "app": "clipper-production-pipeline",
        "authoritative": True,
        "event": "editorial_remote_call_terminal",
        "execution_id": "exec-129",
        "invocation_id": invocation,
        "producer_lifecycle_id": lifecycle,
        "task": task,
        "status": "COMPLETE",
    }


def _application_result(invocation: str) -> dict:
    return {
        "app": "clipper-open-editor",
        "authoritative": False,
        "event": "application_result",
        "execution_id": "exec-129",
        "invocation_id": invocation,
        "application_status": "CAPACITY_REJECTED",
        "error_type": "EditorialCapacityError",
        "recovery_action": "REPARTITION",
    }


def _reconciliation(
    invocation: str,
    old_lifecycle: str,
    replacement_lifecycle: str,
    task: str = "source_hazards:x",
) -> dict:
    return {
        "app": "modal-spy",
        "authoritative": False,
        "event": "editorial_remote_call_reconciled",
        "execution_id": "exec-129",
        "invocation_id": invocation,
        "task": task,
        "application_status": "CAPACITY_REJECTED",
        "error_type": "EditorialCapacityError",
        "recovery_action": "REPARTITION",
        "producer_lifecycle_id": old_lifecycle,
        "replacement_producer_lifecycle_id": replacement_lifecycle,
        "reason": "producer_lifecycle_replaced_after_recoverable_remote_result",
    }


def _summary(*, starts: int, terminals: int, reconciliations: list[dict]) -> dict:
    return {
        "authoritative_event_counts": {
            "editorial_remote_call_start": starts,
            "editorial_remote_call_terminal": terminals,
        },
        "reconciled_editorial_calls": reconciliations,
    }


def _hilp129_records() -> tuple[list[dict], dict]:
    reconciliation = _reconciliation("inv-old", "producer-a", "producer-b")
    return (
        [
            _start("inv-old", "producer-a"),
            _application_result("inv-old"),
            reconciliation,
            _terminal("inv-old", "producer-a"),
            _start("inv-new", "producer-b"),
            _terminal("inv-new", "producer-b"),
        ],
        reconciliation,
    )


def test_lifecycle_gate_accepts_normal_one_to_one_terminal_closure() -> None:
    records = [_start("inv-1", "producer-a"), _terminal("inv-1", "producer-a")]
    result = validate_editorial_call_closure(
        summary=_summary(starts=1, terminals=1, reconciliations=[]),
        records=records,
    )
    assert result == {
        "starts": 1,
        "terminals": 1,
        "reconciled": 0,
        "reconciled_invocation_ids": [],
    }


def test_lifecycle_gate_accepts_exact_hilp129_recoverable_restart_closure() -> None:
    records, reconciliation = _hilp129_records()
    result = validate_editorial_call_closure(
        summary=_summary(starts=2, terminals=2, reconciliations=[reconciliation]),
        records=records,
    )
    assert result["reconciled_invocation_ids"] == ["inv-old"]
    # FP-54: closure is terminality by identity; the reconciliation does not add to it.
    assert result["starts"] == result["terminals"]


def test_lifecycle_gate_accepts_output_retry_regeneration_restart_closure() -> None:
    records, reconciliation = _hilp129_records()
    for event in records:
        if event.get("event") in {
            "application_result",
            "editorial_remote_call_reconciled",
        }:
            event["application_status"] = "OUTPUT_RETRY"
            event["error_type"] = "EditorialOutputInvalid"
            event["recovery_action"] = "REGENERATE"
    result = validate_editorial_call_closure(
        summary=_summary(starts=2, terminals=2, reconciliations=[reconciliation]),
        records=records,
    )
    assert result["reconciled_invocation_ids"] == ["inv-old"]
    assert result["reconciled"] == 1


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (
            lambda records: [item for item in records if item.get("event") != "application_result"],
            "lacks model-side application_result",
        ),
        (
            lambda records: [
                {
                    **item,
                    "replacement_producer_lifecycle_id": "producer-a",
                }
                if item.get("event") == "editorial_remote_call_reconciled"
                else item
                for item in records
            ],
            "distinct producer replacement",
        ),
        (
            lambda records: [
                {
                    **item,
                    "producer_lifecycle_id": "producer-c",
                }
                if (
                    item.get("event") == "editorial_remote_call_start"
                    and item.get("producer_lifecycle_id") == "producer-b"
                )
                else item
                for item in records
            ],
            "editorial producer terminal identity does not match its start: "
            "field=producer_lifecycle_id",
        ),
        (
            lambda records: [
                {
                    **item,
                    "application_status": "FAILED",
                    "recovery_action": "NONE",
                }
                if item.get("event") == "editorial_remote_call_reconciled"
                else item
                for item in records
            ],
            "not a permitted recoverable result",
        ),
    ],
)
def test_lifecycle_gate_rejects_unsafe_reconciliation(mutator, message: str) -> None:
    records, _reconciliation = _hilp129_records()
    mutated = mutator(copy.deepcopy(records))
    mutated_reconciliations = [
        event for event in mutated if event.get("event") == "editorial_remote_call_reconciled"
    ]
    with pytest.raises(RuntimeError, match=message):
        validate_editorial_call_closure(
            summary=_summary(
                starts=2,
                terminals=2,
                reconciliations=mutated_reconciliations,
            ),
            records=mutated,
        )


def test_lifecycle_gate_rejects_unknown_unmatched_start() -> None:
    records = [
        _start("inv-old", "producer-a"),
        _start("inv-new", "producer-b"),
        _terminal("inv-new", "producer-b"),
    ]
    with pytest.raises(RuntimeError, match="no authoritative terminal for the original producer"):
        validate_editorial_call_closure(
            summary=_summary(starts=2, terminals=1, reconciliations=[]),
            records=records,
        )


def test_lifecycle_gate_accepts_a_terminal_alongside_a_reconciliation() -> None:
    """FP-54: terminality and reconciliation are separate facts and may coexist."""
    reconciliation = _reconciliation("inv-old", "producer-a", "producer-b")
    records = [
        _start("inv-old", "producer-a"),
        _application_result("inv-old"),
        reconciliation,
        _terminal("inv-old", "producer-a"),
        _start("inv-new", "producer-b"),
        _terminal("inv-new", "producer-b"),
    ]

    result = validate_editorial_call_closure(
        summary=_summary(starts=2, terminals=2, reconciliations=[reconciliation]),
        records=records,
    )

    assert result["reconciled_invocation_ids"] == ["inv-old"]
    assert result["starts"] == result["terminals"]


def test_production_workflow_uses_reconciliation_aware_lifecycle_gate() -> None:
    workflow = Path(".github/workflows/production-pipeline.yml").read_text(encoding="utf-8")
    assert workflow.count("validate_editorial_call_closure(summary=summary, records=records)") == 1
    assert "call_terminals != call_starts" not in workflow


def test_lifecycle_gate_refuses_a_reconciliation_with_no_terminal_for_the_original() -> None:
    """FP-54: a recoverable result and a replacement start do not close the original."""
    reconciliation = _reconciliation("inv-old", "producer-a", "producer-b")
    records = [
        _start("inv-old", "producer-a"),
        _application_result("inv-old"),
        reconciliation,
        _start("inv-new", "producer-b"),
        _terminal("inv-new", "producer-b"),
    ]

    with pytest.raises(RuntimeError, match="no authoritative terminal for the original"):
        validate_editorial_call_closure(
            summary=_summary(starts=2, terminals=1, reconciliations=[reconciliation]),
            records=records,
        )


def test_lifecycle_gate_still_validates_the_replacement_relationship() -> None:
    """Reconciliation keeps its own job: the two lifecycles must relate correctly."""
    reconciliation = _reconciliation("inv-old", "producer-a", "producer-b")
    records = [
        _start("inv-old", "producer-a"),
        _application_result("inv-old"),
        reconciliation,
        _terminal("inv-old", "producer-a"),
        _start("inv-new", "producer-b"),
        _terminal("inv-new", "producer-b"),
    ]
    wrong_task = [dict(event) for event in records]
    for event in wrong_task:
        if event.get("event") == "editorial_remote_call_reconciled":
            event["task"] = "source_hazards:y"

    with pytest.raises(RuntimeError, match="task does not match"):
        validate_editorial_call_closure(
            summary=_summary(starts=2, terminals=2, reconciliations=[wrong_task[2]]),
            records=wrong_task,
        )


def _chain(*pairs: tuple[str, str]) -> list[dict]:
    return [_reconciliation(inv, old, new) for inv, old, new in pairs]


def test_lifecycle_gate_refuses_a_reconciliation_chain_that_names_itself() -> None:
    """FP-22: cycle detection, not only pairwise identity checks."""
    reconciliations = _chain(
        ("inv-a", "producer-a", "producer-b"), ("inv-b", "producer-b", "producer-a")
    )
    records = [
        _start("inv-a", "producer-a"),
        _start("inv-b", "producer-b"),
        _application_result("inv-a"),
        _application_result("inv-b"),
        _terminal("inv-a", "producer-a"),
        _terminal("inv-b", "producer-b"),
        *reconciliations,
    ]

    with pytest.raises(RuntimeError, match="names itself"):
        validate_editorial_call_closure(
            summary=_summary(starts=2, terminals=2, reconciliations=reconciliations),
            records=records,
        )


def test_lifecycle_gate_refuses_a_chain_whose_last_replacement_never_terminates() -> None:
    """FP-22: an acyclic chain is not closure if its end has no producer terminal."""
    reconciliations = _chain(("inv-a", "producer-a", "producer-b"))
    records = [
        _start("inv-a", "producer-a"),
        _start("inv-b", "producer-b"),
        _application_result("inv-a"),
        _terminal("inv-a", "producer-a"),
        *reconciliations,
    ]

    with pytest.raises(RuntimeError, match="no authoritative terminal"):
        validate_editorial_call_closure(
            summary=_summary(starts=2, terminals=1, reconciliations=reconciliations),
            records=records,
        )


def test_lifecycle_gate_accepts_a_forward_ordered_chain_that_terminates() -> None:
    """The positive control: a unique forward chain ending in a terminal."""
    reconciliations = _chain(("inv-a", "producer-a", "producer-b"))
    records = [
        _start("inv-a", "producer-a"),
        _start("inv-b", "producer-b"),
        _application_result("inv-a"),
        _terminal("inv-a", "producer-a"),
        _terminal("inv-b", "producer-b"),
        *reconciliations,
    ]

    result = validate_editorial_call_closure(
        summary=_summary(starts=2, terminals=2, reconciliations=reconciliations),
        records=records,
    )

    assert result["reconciled_invocation_ids"] == ["inv-a"]


def test_lifecycle_gate_refuses_a_longer_reconciliation_cycle() -> None:
    """FP-22: A -> B -> C -> A, not only the reciprocal pair."""
    reconciliations = _chain(
        ("inv-a", "producer-a", "producer-b"),
        ("inv-b", "producer-b", "producer-c"),
        ("inv-c", "producer-c", "producer-a"),
    )
    records = [
        _start("inv-a", "producer-a"),
        _start("inv-b", "producer-b"),
        _start("inv-c", "producer-c"),
        _application_result("inv-a"),
        _application_result("inv-b"),
        _application_result("inv-c"),
        _terminal("inv-a", "producer-a"),
        _terminal("inv-b", "producer-b"),
        _terminal("inv-c", "producer-c"),
        *reconciliations,
    ]

    with pytest.raises(RuntimeError, match="names itself"):
        validate_editorial_call_closure(
            summary=_summary(starts=3, terminals=3, reconciliations=reconciliations),
            records=records,
        )


def test_lifecycle_gate_refuses_a_second_replacement_for_one_lifecycle() -> None:
    """FP-22: a lifecycle cannot be replaced twice.

    The refusal arrives from the pairwise identity check - a reconciliation whose
    named producer lifecycle is not its own invocation's start - because producer
    lifecycles are unique per start. The branch check behind it is defensive and
    not independently reachable through this validator.
    """
    reconciliations = _chain(
        ("inv-a", "producer-a", "producer-b"),
        ("inv-b", "producer-a", "producer-c"),
    )
    records = [
        _start("inv-a", "producer-a"),
        _start("inv-b", "producer-b"),
        _start("inv-c", "producer-c"),
        _application_result("inv-a"),
        _application_result("inv-b"),
        _terminal("inv-a", "producer-a"),
        _terminal("inv-b", "producer-b"),
        _terminal("inv-c", "producer-c"),
        *reconciliations,
    ]

    with pytest.raises(RuntimeError, match="lifecycle does not match its producer start"):
        validate_editorial_call_closure(
            summary=_summary(starts=3, terminals=3, reconciliations=reconciliations),
            records=records,
        )


def test_lifecycle_gate_refuses_a_lifecycle_that_resolves_to_no_invocation() -> None:
    """FP-22: endpoint identities must bind to validated invocations."""
    reconciliations = _chain(("inv-a", "producer-a", "producer-ghost"))
    records = [
        _start("inv-a", "producer-a"),
        _application_result("inv-a"),
        _terminal("inv-a", "producer-a"),
        *reconciliations,
    ]

    with pytest.raises(RuntimeError, match="no authoritative producer start"):
        validate_editorial_call_closure(
            summary=_summary(starts=1, terminals=1, reconciliations=reconciliations),
            records=records,
        )
