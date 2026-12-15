"""FP-20: the comparison uses one attempt's audit windows, in the ledger's order."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location(
    "compare_variants_fp20", ROOT / "scripts/compare_variants.py"
)
assert spec and spec.loader
variants = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = variants
spec.loader.exec_module(variants)


def _write(base: Path, ident: str, rows: list[dict]) -> None:
    folder = base / "hybrid_audit" / ident
    folder.mkdir(parents=True)
    (folder / "validated.json").write_text(
        json.dumps({"payload": {"decisions": rows}}), encoding="utf-8"
    )


def _ledger(monkeypatch, ids: list[str]) -> dict:
    monkeypatch.setattr(
        variants.hybrid, "audit_windows", lambda _ledger: [{"audit_id": i} for i in ids]
    )
    return {"synthetic": True}


def test_every_window_is_used_in_the_ledgers_order(tmp_path: Path, monkeypatch) -> None:
    # The ledger's order is deliberately not alphabetical, so a glob or a sort
    # would pick a different winner.
    ledger = _ledger(monkeypatch, ["b002", "a001"])
    _write(tmp_path, "b002", [{"id": "u1", "decision": "from-b"}])
    _write(tmp_path, "a001", [{"id": "u1", "decision": "from-a"}, {"id": "u2", "decision": "x"}])

    decisions = variants.ordered_audit_rows(tmp_path, ledger)
    assert decisions["u1"]["decision"] == "from-a"
    assert decisions["u2"]["decision"] == "x"


def test_rows_from_another_attempt_are_refused(tmp_path: Path, monkeypatch) -> None:
    ledger = _ledger(monkeypatch, ["a001"])
    _write(tmp_path, "a001", [{"id": "u1", "decision": "first"}])
    _write(tmp_path, "a009", [{"id": "u1", "decision": "from another attempt"}])

    with pytest.raises(SystemExit, match="another attempt"):
        variants.ordered_audit_rows(tmp_path, ledger)


def test_a_missing_window_is_refused(tmp_path: Path, monkeypatch) -> None:
    ledger = _ledger(monkeypatch, ["a001", "a002"])
    _write(tmp_path, "a001", [{"id": "u1", "decision": "first"}])

    with pytest.raises(SystemExit, match="missing audit windows"):
        variants.ordered_audit_rows(tmp_path, ledger)


def test_the_report_names_the_attempt_it_used(tmp_path: Path, monkeypatch) -> None:
    ledger = _ledger(monkeypatch, ["b002", "a001"])
    _write(tmp_path, "b002", [{"id": "u1", "decision": "from-b"}])
    _write(tmp_path, "a001", [{"id": "u1", "decision": "from-a"}])
    rows = variants.ordered_audit_rows(tmp_path, ledger)
    expected = [str(window["audit_id"]) for window in variants.hybrid.audit_windows(ledger)]
    assert expected == ["b002", "a001"]
    assert set(rows) == {"u1"}


def test_a_ledger_paired_with_another_attempts_complete_windows_is_refused(
    tmp_path: Path, monkeypatch
) -> None:
    """FP-20: a complete set of windows from a different attempt is still foreign."""
    ledger = _ledger(monkeypatch, ["a001", "a002"])
    _write(tmp_path, "b001", [{"id": "u1", "decision": "attempt-b"}])
    _write(tmp_path, "b002", [{"id": "u2", "decision": "attempt-b"}])

    with pytest.raises(SystemExit, match="another attempt"):
        variants.ordered_audit_rows(tmp_path, ledger)


def test_two_complete_attempts_select_only_the_ledgers_own_windows(
    tmp_path: Path, monkeypatch
) -> None:
    ledger = _ledger(monkeypatch, ["a001", "a002"])
    _write(tmp_path, "a001", [{"id": "u1", "decision": "attempt-a"}])
    _write(tmp_path, "a002", [{"id": "u2", "decision": "attempt-a"}])
    _write(tmp_path, "b001", [{"id": "u1", "decision": "attempt-b"}])
    _write(tmp_path, "b002", [{"id": "u2", "decision": "attempt-b"}])

    with pytest.raises(SystemExit, match="another attempt"):
        variants.ordered_audit_rows(tmp_path, ledger)
