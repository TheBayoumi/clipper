"""Regressions for the open-code-review findings F01 to F15.

Each test drives the real function against real files or real git repositories.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from scripts import post_push_check, review_freeze, review_verdicts
from scripts.review_freeze import Refusal as FreezeRefusal
from scripts.review_verdicts import Refusal as VerdictRefusal

SHA = "a" * 40


def _git(repo, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def _commit(repo, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


# F11: a trailing newline must not become part of the SHA.
def test_a_sha_with_a_trailing_newline_is_refused(tmp_path):
    with pytest.raises(VerdictRefusal):
        review_verdicts.record(tmp_path / "v.json", SHA + "\n", "chatgpt_web", "CLEAR", "x")


# F12: a malformed store is a refusal, not a traceback.
def test_invalid_json_is_a_refusal(tmp_path):
    store = tmp_path / "v.json"
    store.write_text("{not json")
    with pytest.raises(VerdictRefusal):
        review_verdicts.missing(store, SHA)


def test_a_row_without_a_verdict_is_a_refusal(tmp_path):
    store = tmp_path / "v.json"
    store.write_text(
        json.dumps({SHA: {"sha": SHA, "verdicts": {"chatgpt_web": [{"phase": "pre_push"}]}}})
    )
    with pytest.raises(VerdictRefusal):
        review_verdicts.missing(store, SHA)


# F08: a row with no phase belongs to no gate.
def test_a_row_with_no_phase_is_a_refusal(tmp_path):
    store = tmp_path / "v.json"
    store.write_text(
        json.dumps({SHA: {"sha": SHA, "verdicts": {"chatgpt_web": [{"verdict": "CLEAR"}]}}})
    )
    with pytest.raises(VerdictRefusal):
        review_verdicts.missing(store, SHA)


# F06: a null file is not an absent freeze.
def test_a_null_freeze_file_is_a_refusal(tmp_path):
    path = tmp_path / "freeze.json"
    path.write_text("null")
    with pytest.raises(FreezeRefusal):
        review_freeze.load(path)


def test_a_freeze_without_a_boolean_open_is_a_refusal(tmp_path):
    path = tmp_path / "freeze.json"
    path.write_text(json.dumps({"reason": "x"}))
    with pytest.raises(FreezeRefusal):
        review_freeze.load(path)


# F07: a second freeze must not replace the first.
def test_a_second_freeze_is_refused_while_one_is_open(tmp_path):
    path = tmp_path / "freeze.json"
    review_freeze.open_freeze(path, "A", "branch-a")
    with pytest.raises(FreezeRefusal):
        review_freeze.open_freeze(path, "B", "branch-b")
    assert review_freeze.load(path)["branch"] == "branch-a"


# F10: closing twice is refused.
def test_closing_a_closed_freeze_is_refused(tmp_path):
    path = tmp_path / "freeze.json"
    review_freeze.open_freeze(path, "A", "branch-a")
    review_freeze.close_freeze(path, "done")
    with pytest.raises(FreezeRefusal):
        review_freeze.close_freeze(path, "again")


# F09: an annotated tag is not a commit.
def test_an_annotated_tag_does_not_pass_as_a_commit(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / "a").write_text("a\n")
    head = _commit(repo, "one")
    _git(repo, "tag", "-a", "v1", "-m", "annotated")
    tag_sha = _git(repo, "rev-parse", "v1")
    assert tag_sha != head
    from scripts.pre_push_check import is_commit

    cwd = subprocess.run(["pwd"], capture_output=True, text=True, cwd=repo).stdout.strip()
    assert cwd == str(repo)
    # is_commit runs in the current process directory; run the check there.
    import os

    old = os.getcwd()
    os.chdir(repo)
    try:
        assert is_commit(head) is True
        assert is_commit(tag_sha) is False
    finally:
        os.chdir(old)


# F02: a ref whose tail matches must not be mistaken for the branch.
def test_a_ref_tail_match_is_not_the_branch(tmp_path):
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / "a").write_text("a\n")
    head = _commit(repo, "one")
    subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "push",
            "-q",
            str(bare),
            f"{head}:refs/heads/archive/refs/heads/main",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    assert post_push_check.remote_tip(str(bare), "main") is None


# F01: the push URL is the destination, not the fetch URL.
def test_the_push_url_is_the_destination(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    fetch = tmp_path / "fetch.git"
    push = tmp_path / "push.git"
    subprocess.run(["git", "init", "--bare", "-q", str(fetch)], check=True)
    subprocess.run(["git", "init", "--bare", "-q", str(push)], check=True)
    _git(repo, "remote", "add", "origin", str(fetch))
    _git(repo, "remote", "set-url", "--push", "origin", str(push))
    assert post_push_check.push_destination("origin", str(repo)) == str(push)


# F03: verdicts recorded before the push was observed cannot clear it.
def test_post_push_verdicts_before_observation_do_not_clear(tmp_path):
    store = tmp_path / "v.json"
    for reviewer in ("chatgpt_web", "open_code_review"):
        review_verdicts.record(store, SHA, reviewer, "CLEAR", "before the push", phase="post_push")
    row = post_push_check.confirmation(store, SHA, "b" * 40)
    observed = str(row["observed_at"])
    with pytest.raises(VerdictRefusal):
        review_verdicts.require_clear_after(store, SHA, "post_push", observed)
