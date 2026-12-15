"""The post-push check must attach to what the remote actually has."""

from __future__ import annotations

import subprocess

import pytest

from scripts.post_push_check import check, main, remote_tip
from scripts.review_verdicts import REVIEWERS, Refusal, record

BRANCH = "review/unified-tts-cleanup"


@pytest.fixture
def remote(tmp_path) -> tuple[str, str]:
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "push",
            "-q",
            str(bare),
            f"{head}:refs/heads/{BRANCH}",
        ],
        check=True,
        capture_output=True,
    )
    return str(bare), head


def _clear(store, sha: str, phase: str) -> None:
    for reviewer in REVIEWERS:
        record(store, sha, reviewer, "CLEAR", source="review thread", phase=phase)


def test_remote_tip_is_read_from_the_remote(tmp_path, remote):
    path, head = remote
    assert remote_tip(path, BRANCH) == head
    assert remote_tip(path, "no-such-branch") is None


def test_post_push_clear_on_the_pushed_sha_permits_continuing(tmp_path, remote):
    path, head = remote
    store = tmp_path / "verdicts.json"
    # The first observation of the pushed tip is what starts the post-push window,
    # and by design it refuses until a review is recorded after it.
    with pytest.raises(Refusal):
        check(store, head, path, BRANCH)
    _clear(store, head, "post_push")
    check(store, head, path, BRANCH)


def test_pre_push_verdicts_do_not_satisfy_the_post_push_check(tmp_path, remote):
    path, head = remote
    store = tmp_path / "verdicts.json"
    _clear(store, head, "pre_push")
    with pytest.raises(Refusal) as excinfo:
        check(store, head, path, BRANCH)
    message = str(excinfo.value)
    assert "post_push" in message
    assert "open-code-review" in message


def test_a_commit_the_remote_does_not_have_is_refused(tmp_path, remote):
    path, head = remote
    other = subprocess.run(
        ["git", "rev-parse", "HEAD~1"], capture_output=True, text=True, check=True
    ).stdout.strip()
    store = tmp_path / "verdicts.json"
    _clear(store, other, "post_push")
    with pytest.raises(Refusal) as excinfo:
        check(store, other, path, BRANCH)
    message = str(excinfo.value)
    assert head in message and other in message
    assert "wrong commit" in message


def test_a_branch_the_remote_does_not_have_is_refused(tmp_path, remote):
    path, head = remote
    store = tmp_path / "verdicts.json"
    _clear(store, head, "post_push")
    with pytest.raises(Refusal) as excinfo:
        check(store, head, path, "some-other-branch")
    assert "never landed" in str(excinfo.value)


def test_cli_refuses_and_permits(tmp_path, remote, capsys):
    path, head = remote
    store = tmp_path / "verdicts.json"
    argv = ["--store", str(store), "--sha", head, "--remote", path, "--branch", BRANCH]
    assert main(argv) == 1
    assert "continuing is refused" in capsys.readouterr().err
    _clear(store, head, "post_push")
    assert main(argv) == 0
    assert "cleared its post-push review" in capsys.readouterr().out
