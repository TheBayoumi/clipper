"""A freeze refuses by state, not by who is pushing."""

from __future__ import annotations

import subprocess

import pytest

from scripts.pre_push_check import main as pre_push_main
from scripts.review_freeze import (
    Refusal,
    branch_base,
    close_freeze,
    load,
    open_freeze,
    require_not_frozen,
)
from scripts.review_verdicts import REVIEWERS, record

BRANCH = "review/unified-tts-cleanup"


def _head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def _clear(store, sha: str) -> None:
    for reviewer in REVIEWERS:
        record(store, sha, reviewer, "CLEAR", source="review thread")


def test_an_open_freeze_refuses_and_names_the_review(tmp_path):
    path = tmp_path / "freeze.json"
    open_freeze(path, "open-code-review reading the whole branch", BRANCH)
    with pytest.raises(Refusal) as excinfo:
        require_not_frozen(path, BRANCH)
    message = str(excinfo.value)
    assert "frozen" in message
    assert "open-code-review reading the whole branch" in message
    assert BRANCH in message


def test_a_freeze_covers_only_the_branch_it_names(tmp_path):
    path = tmp_path / "freeze.json"
    open_freeze(path, "overall review", BRANCH)
    require_not_frozen(path, "some-other-branch")


def test_a_closed_freeze_does_not_refuse(tmp_path):
    path = tmp_path / "freeze.json"
    open_freeze(path, "overall review", BRANCH)
    close_freeze(path, "the overall review cleared")
    require_not_frozen(path, BRANCH)
    assert load(path)["open"] is False


def test_no_freeze_file_does_not_refuse(tmp_path):
    require_not_frozen(tmp_path / "absent.json", BRANCH)


def test_a_freeze_needs_a_reason(tmp_path):
    with pytest.raises(Refusal):
        open_freeze(tmp_path / "freeze.json", "  ", BRANCH)


def test_the_pre_push_gate_no_longer_reads_a_freeze(tmp_path, capsys):
    """The cut of 15 December 2026: the gate is the verdict record, nothing else.

    The module still refuses on its own, which the tests above cover. This one
    records the other half: nothing in the push path calls it, so an open freeze
    does not change a push through the gate, and the gate no longer accepts a
    freeze path to read.
    """
    sha = _head()
    store = tmp_path / "verdicts.json"
    freeze = tmp_path / "freeze.json"
    _clear(store, sha)
    open_freeze(freeze, "open-code-review reading the whole branch", BRANCH)
    with pytest.raises(Refusal):
        require_not_frozen(freeze, BRANCH)
    assert pre_push_main(["--store", str(store), "--sha", sha]) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit):
        pre_push_main(["--store", str(store), "--sha", sha, "--freeze", str(freeze)])


def test_the_branch_base_is_where_the_branch_forked():
    # origin/main is not fetched in a single-branch clone, so the fork point is
    # read against the branch's own remote ref, which must resolve to HEAD here.
    base = branch_base("origin/review/unified-tts-cleanup")
    assert len(base) == 40
    merged = subprocess.run(
        ["git", "merge-base", "origin/review/unified-tts-cleanup", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert base == merged
