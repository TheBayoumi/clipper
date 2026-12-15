"""Regression coverage for the gate's child-only lazy-fetch guard."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts import push_gate


@pytest.mark.parametrize("previous", [None, "0"])
def test_gate_git_children_disable_lazy_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: str | None
) -> None:
    if previous is None:
        monkeypatch.delenv("GIT_NO_LAZY_FETCH", raising=False)
    else:
        monkeypatch.setenv("GIT_NO_LAZY_FETCH", previous)
    monkeypatch.setenv("CLIPPER_TEST_GIT_ENV", "preserved")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    real_run = subprocess.run

    def git(*args: str) -> str:
        return real_run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "store.json").write_bytes(b"\xff")
    git("add", "store.json")
    git(
        "-c",
        "user.name=Gate",
        "-c",
        "user.email=gate@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "fixture",
    )
    sha = git("rev-parse", "HEAD")

    def checked_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        # Inspect the actual environment of a child with the same env as git.
        probe = real_run(
            [
                sys.executable,
                "-c",
                "import os; print(os.getenv('GIT_NO_LAZY_FETCH')); "
                "print(os.getenv('CLIPPER_TEST_GIT_ENV'))",
            ],
            env=kwargs.get("env"),
            capture_output=True,
            text=True,
            check=True,
        )
        assert probe.stdout.splitlines() == ["1", "preserved"]
        return real_run(argv, **kwargs)

    monkeypatch.setattr(push_gate.subprocess, "run", checked_run)
    repo = str(tmp_path)
    push_gate.prove_ancestry(repo)
    assert push_gate.is_ancestor(sha, sha, repo)
    assert push_gate.changed_paths(sha, sha, repo) == []
    # Reach the byte-mode `git show` call without depending on store schema.
    with pytest.raises(push_gate.Refusal, match="not UTF-8 text"):
        push_gate._store_clears_parent(sha, "store.json", sha, repo)
    assert os.environ.get("GIT_NO_LAZY_FETCH") == previous
