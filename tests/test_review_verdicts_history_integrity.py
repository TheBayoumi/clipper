"""Damaged verdict histories must never be interpreted as absent reviews."""

import json
from pathlib import Path

import pytest

from scripts import review_verdicts as rv

SHA = "a" * 40


def _current_store(entry: dict) -> dict:
    return {
        "schema": rv.SCHEMA,
        "verdicts": {SHA: entry},
        "observations": {"generations": []},
    }


@pytest.mark.parametrize("entry", [{"sha": SHA}, {"sha": SHA, "verdicts": None}])
def test_current_store_refuses_damaged_history(tmp_path: Path, entry: dict) -> None:
    store = tmp_path / "store.json"
    data = _current_store(entry.copy())
    original = json.dumps(data)
    store.write_text(original)

    with pytest.raises(rv.Refusal, match="verdicts") as refusal:
        rv.require_clear(store, SHA)
    assert "no CLEAR" not in str(refusal.value)
    with pytest.raises(rv.Refusal, match="verdicts"):
        rv.validate(store, data)
    assert json.dumps(data) == original
    assert store.read_text() == original


@pytest.mark.parametrize("entry", [{"sha": SHA}, {"sha": SHA, "verdicts": None}])
@pytest.mark.parametrize("legacy", [False, True])
def test_migration_refuses_damaged_history(tmp_path: Path, entry: dict, legacy: bool) -> None:
    store = tmp_path / "store.json"
    data = {SHA: entry} if legacy else _current_store(entry)
    original = json.dumps(data)
    store.write_text(original)

    with pytest.raises(rv.Refusal, match="verdicts"):
        rv.migrate(store)
    assert store.read_text() == original


@pytest.mark.parametrize("legacy", [False, True])
def test_explicit_empty_history_is_valid_but_not_clear(tmp_path: Path, legacy: bool) -> None:
    store = tmp_path / "store.json"
    entry = {"sha": SHA, "verdicts": {}}
    data = {SHA: entry} if legacy else _current_store(entry)
    store.write_text(json.dumps(data))

    rv.migrate(store)
    assert rv.load(store) == _current_store(entry)
    with pytest.raises(rv.Refusal, match="no CLEAR"):
        rv.require_clear(store, SHA)
