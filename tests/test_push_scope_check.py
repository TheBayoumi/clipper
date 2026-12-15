"""A push to main is refused by path, including what a merge drags in."""

from __future__ import annotations

import subprocess

import pytest

from scripts.push_scope_check import DEFAULT_ALLOWED, Refusal, check, main

WORKFLOW = DEFAULT_ALLOWED[0]


def _git(repo, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def _commit(repo, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.email", "t@example.invalid")
    _git(path, "config", "user.name", "t")
    (path / "README.md").write_text("start\n")
    base = _commit(path, "base")
    return path, base


def test_a_workflow_only_change_is_allowed(repo):
    path, base = repo
    wf = path / WORKFLOW
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: authorisation\n")
    head = _commit(path, "workflow")
    check(head, "main", base, DEFAULT_ALLOWED, str(path))


def test_another_path_on_main_is_refused_and_named(repo):
    path, base = repo
    wf = path / WORKFLOW
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: authorisation\n")
    (path / "src").mkdir()
    (path / "src" / "code.py").write_text("x = 1\n")
    head = _commit(path, "workflow plus code")
    with pytest.raises(Refusal) as excinfo:
        check(head, "main", base, DEFAULT_ALLOWED, str(path))
    message = str(excinfo.value)
    assert "src/code.py" in message
    assert WORKFLOW not in message.split("carries")[1]


def test_a_merge_that_brings_other_files_is_refused(repo):
    path, base = repo
    _git(path, "checkout", "-q", "-b", "side")
    (path / "notes.md").write_text("side work\n")
    _commit(path, "side")
    _git(path, "checkout", "-q", "main")
    (path / "README.md").write_text("start\nmain line\n")
    _commit(path, "main line")
    _git(path, "merge", "-q", "--no-ff", "side", "-m", "merge side")
    merged = _git(path, "rev-parse", "HEAD")
    with pytest.raises(Refusal) as excinfo:
        check(merged, "main", base, DEFAULT_ALLOWED, str(path))
    assert "notes.md" in str(excinfo.value)


def test_a_rename_away_from_the_workflow_is_refused(repo):
    path, base = repo
    wf = path / WORKFLOW
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: authorisation\n")
    _commit(path, "workflow")
    _git(path, "mv", WORKFLOW, ".github/workflows/renamed.yml")
    head = _commit(path, "rename")
    with pytest.raises(Refusal) as excinfo:
        check(head, "main", base, DEFAULT_ALLOWED, str(path))
    assert ".github/workflows/renamed.yml" in str(excinfo.value)


def test_an_unreadable_base_is_refused(repo):
    path, _ = repo
    head = _git(path, "rev-parse", "HEAD")
    with pytest.raises(Refusal) as excinfo:
        check(head, "main", None, DEFAULT_ALLOWED, str(path))
    assert "cannot be established" in str(excinfo.value)


def test_a_non_main_branch_is_out_of_this_check_scope(repo, capsys):
    path, _ = repo
    head = _git(path, "rev-parse", "HEAD")
    assert main(["--sha", head, "--branch", "review/unified-tts-cleanup", "--repo", str(path)]) == 0
    assert "does not apply" in capsys.readouterr().out


def test_cli_refuses_a_main_push_that_carries_another_path(repo, capsys):
    path, base = repo
    (path / "src").mkdir()
    (path / "src" / "code.py").write_text("x = 1\n")
    head = _commit(path, "code")
    assert main(["--sha", head, "--branch", "main", "--base", base, "--repo", str(path)]) == 1
    assert "src/code.py" in capsys.readouterr().err


def test_a_whitespace_only_path_is_refused(repo):
    """A filename that is entirely whitespace is a path, not a blank line."""
    path, base = repo
    wf = path / WORKFLOW
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: authorisation\n")
    (path / " ").write_text("outside scope\n")
    head = _commit(path, "workflow plus whitespace path")
    with pytest.raises(Refusal) as excinfo:
        check(head, "main", base, DEFAULT_ALLOWED, str(path))
    assert "carries 1 other path" in str(excinfo.value)
