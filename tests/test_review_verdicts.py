"""The verdict record must refuse a push for a reason, and name the reason."""

from __future__ import annotations

import json

import pytest

from scripts.review_verdicts import REVIEWERS, Refusal, main, missing, record, require_clear

SHA = "a" * 40
OTHER = "b" * 40


def _clear_all(store):
    for reviewer in REVIEWERS:
        record(
            store, SHA, reviewer, "CLEAR", source="review thread", model="GPT-6.2", effort="High"
        )


def test_all_three_clear_permits_the_push(tmp_path):
    store = tmp_path / "verdicts.json"
    _clear_all(store)
    assert missing(store, SHA) == []
    require_clear(store, SHA)


def test_absent_reviewer_is_named_in_the_refusal(tmp_path):
    store = tmp_path / "verdicts.json"
    record(store, SHA, "chatgpt_web", "CLEAR", source="thread")
    record(store, SHA, "codex", "CLEAR", source="run")
    assert missing(store, SHA) == ["open_code_review"]
    with pytest.raises(Refusal) as excinfo:
        require_clear(store, SHA)
    assert "open-code-review" in str(excinfo.value)
    assert "chatgpt_web" not in str(excinfo.value)


def test_not_clear_blocks_even_when_the_others_are_clear(tmp_path):
    store = tmp_path / "verdicts.json"
    _clear_all(store)
    record(store, SHA, "codex", "NOT CLEAR", source="second round")
    assert missing(store, SHA) == ["codex"]
    with pytest.raises(Refusal):
        require_clear(store, SHA)


def test_the_latest_verdict_for_a_reviewer_wins(tmp_path):
    store = tmp_path / "verdicts.json"
    record(store, SHA, "chatgpt_web", "NOT CLEAR", source="round 1")
    record(store, SHA, "chatgpt_web", "CLEAR", source="round 2")
    record(store, SHA, "codex", "CLEAR", source="run")
    record(store, SHA, "open_code_review", "CLEAR", source="run")
    require_clear(store, SHA)
    record(store, SHA, "chatgpt_web", "NOT CLEAR", source="round 3 on the same SHA")
    assert missing(store, SHA) == ["chatgpt_web"]


def test_a_verdict_for_one_commit_does_not_authorise_another(tmp_path):
    store = tmp_path / "verdicts.json"
    _clear_all(store)
    assert missing(store, OTHER) == list(REVIEWERS)
    with pytest.raises(Refusal):
        require_clear(store, OTHER)


def test_abbreviated_sha_is_refused(tmp_path):
    store = tmp_path / "verdicts.json"
    with pytest.raises(Refusal) as excinfo:
        record(store, "a" * 8, "codex", "CLEAR", source="run")
    assert "40-character" in str(excinfo.value)
    with pytest.raises(Refusal):
        missing(store, "a" * 8)


def test_unknown_reviewer_is_refused(tmp_path):
    store = tmp_path / "verdicts.json"
    with pytest.raises(Refusal) as excinfo:
        record(store, SHA, "a_colleague", "CLEAR", source="slack")
    assert "not one of the required reviewers" in str(excinfo.value)


def test_a_verdict_needs_a_source(tmp_path):
    store = tmp_path / "verdicts.json"
    with pytest.raises(Refusal):
        record(store, SHA, "codex", "CLEAR", source="  ")


def test_history_is_kept_not_overwritten(tmp_path):
    store = tmp_path / "verdicts.json"
    record(store, SHA, "codex", "NOT CLEAR", source="round 1")
    record(store, SHA, "codex", "CLEAR", source="round 2")
    history = json.loads(store.read_text())[SHA]["verdicts"]["codex"]
    assert [row["verdict"] for row in history] == ["NOT CLEAR", "CLEAR"]


def test_cli_check_exits_nonzero_and_names_the_missing_reviewer(tmp_path, capsys):
    store = tmp_path / "verdicts.json"
    record(store, SHA, "chatgpt_web", "CLEAR", source="thread")
    assert main(["--store", str(store), "check", "--sha", SHA]) == 1
    err = capsys.readouterr().err
    assert "Codex" in err and "open-code-review" in err
    record(store, SHA, "codex", "CLEAR", source="run")
    record(store, SHA, "open_code_review", "CLEAR", source="run")
    assert main(["--store", str(store), "check", "--sha", SHA]) == 0
    assert "CLEAR pre_push verdict from all three reviewers" in capsys.readouterr().out
