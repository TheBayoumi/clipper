"""The hook itself must pass git's own ref lines to the checks.

The direct checks cannot catch a shell-level defect in the hook: what this
exercises is the executable, against a real bare remote and a real verdict store.
From 15 December 2026 the gate is the verdict record plus the checkpoint rule;
the freeze and the main path scope are not read here, and the tests below assert
that gap rather than a coverage it no longer has.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "tools" / "hooks" / "pre-push"
WORKFLOW = ".github/workflows/production-authorisation.yml"
BRANCH = "review/unified-tts-cleanup"
ZERO = "0" * 40


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _hook(repo: Path, stdin: str, store: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(HOOK), str(repo.parent / "remote.git"), str(repo.parent / "remote.git")],
        cwd=repo,
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
        env={
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "CLIPPER_PYTHON": sys.executable,
            "CLIPPER_VERDICT_STORE": str(store),
        },
    )


def _clear(store: Path, sha: str, phase: str = "pre_push") -> None:
    for reviewer in ("chatgpt_web", "open_code_review"):
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "review_verdicts.py"),
                "--store",
                str(store),
                "record",
                "--sha",
                sha,
                "--reviewer",
                reviewer,
                "--verdict",
                "CLEAR",
                "--source",
                "hook test",
                "--phase",
                phase,
            ],
            check=True,
            capture_output=True,
        )


def _repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    # The hook resolves its scripts from the repository it runs in, so the
    # fixture repository carries them as symlinks to the real ones.
    (repo / "scripts").symlink_to(ROOT / "scripts")
    (repo / "tools").symlink_to(ROOT / "tools")
    (repo / "README.md").write_text("start\n")
    base = _commit(repo, "base")
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "push",
            "-q",
            str(bare),
            f"{base}:refs/heads/main",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    return repo, base


def test_a_workflow_only_main_push_passes_the_real_base(tmp_path):
    repo, base = _repo(tmp_path)
    wf = repo / WORKFLOW
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: authorisation\n")
    head = _commit(repo, "workflow")
    store = tmp_path / "verdicts.json"
    _clear(store, head)
    from scripts.post_push_check import confirmation

    confirmation(store, base, base, ref="refs/heads/main")
    import time

    time.sleep(0.01)
    _clear(store, base, phase="post_push")
    result = _hook(repo, f"refs/heads/main {head} refs/heads/main {base}\n", store)
    assert result.returncode == 0, result.stderr
    assert "1 ref(s) checked" in result.stdout


def test_a_permitted_main_push_still_refuses_an_uncleared_checkpoint(tmp_path):
    repo, base = _repo(tmp_path)
    wf = repo / WORKFLOW
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: authorisation\n")
    head = _commit(repo, "workflow")
    store = tmp_path / "verdicts.json"
    _clear(store, head)  # the new commit is clear; the checkpoint behind it is not
    result = _hook(repo, f"refs/heads/main {head} refs/heads/main {base}\n", store)
    assert result.returncode == 1
    assert "post_push" in result.stderr


def test_a_main_push_carrying_another_path_is_not_path_checked(tmp_path):
    """The cut of 15 December 2026: push_scope_check is not in the gate.

    A main push carrying an unrelated path is no longer refused here and the path
    is not named. The checkpoint rule still applies, so the checkpoint is cleared
    first to isolate the thing this test is about.
    """
    import time

    from scripts.post_push_check import confirmation

    repo, base = _repo(tmp_path)
    (repo / "src").mkdir()
    (repo / "src" / "code.py").write_text("x = 1\n")
    head = _commit(repo, "code")
    store = tmp_path / "verdicts.json"
    _clear(store, head)
    confirmation(store, base, base, ref="refs/heads/main")
    time.sleep(0.01)
    _clear(store, base, phase="post_push")
    result = _hook(repo, f"refs/heads/main {head} refs/heads/main {base}\n", store)
    assert result.returncode == 0, result.stderr
    assert "src/code.py" not in result.stderr


def test_an_all_zero_remote_sha_is_not_treated_as_a_checkpoint(tmp_path):
    """A new ref has no checkpoint, so the all-zero SHA is skipped, not looked up.

    The refusal this used to assert came from the main scope check, which is no
    longer in the gate. What remains is that the zero SHA is never used as a prior
    SHA, so a clear commit on a new ref passes.
    """
    repo, _ = _repo(tmp_path)
    wf = repo / WORKFLOW
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: authorisation\n")
    head = _commit(repo, "workflow")
    store = tmp_path / "verdicts.json"
    _clear(store, head)
    result = _hook(repo, f"refs/heads/main {head} refs/heads/main {ZERO}\n", store)
    assert result.returncode == 0, result.stderr


def test_a_second_ref_cannot_lend_its_sha_to_the_checkpoint_check(tmp_path):
    """The multi-ref counterexample: one ref's SHA must not stand in for another's.

    The review branch's own checkpoint A has not cleared post-push. Another ref in
    the same push proposes A as its tip. If the hook evaluated the whole push's SHA
    list, A would appear there and the review branch's push would be allowed to
    overtake it.
    """
    repo, base = _repo(tmp_path)
    wf = repo / WORKFLOW
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: authorisation\n")
    head = _commit(repo, "workflow")
    store = tmp_path / "verdicts.json"
    _clear(store, head)
    _clear(store, base)  # pre-push clear, but never post-push cleared
    stdin = (
        f"refs/heads/main {head} refs/heads/main {base}\n"
        f"refs/heads/other {base} refs/heads/other {'0' * 40}\n"
    )
    result = _hook(repo, stdin, store)
    assert result.returncode == 1
    assert base in result.stderr
    assert "post_push" in result.stderr


def test_the_hook_refuses_a_checkpoint_cleared_only_before_observation(tmp_path):
    """The regression the review asked for: a phase label is not a fact.

    Both reviewers can record post-push CLEARs for the preceding checkpoint while
    it is still local. The hook must refuse until the checkpoint has actually been
    observed on the remote and the verdicts postdate that observation.
    """
    import time

    from scripts.post_push_check import confirmation
    from scripts.review_verdicts import record

    repo, base = _repo(tmp_path)
    wf = repo / WORKFLOW
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: authorisation\n")
    head = _commit(repo, "workflow")
    store = tmp_path / "verdicts.json"
    _clear(store, head)
    for reviewer in ("chatgpt_web", "open_code_review"):
        record(store, base, reviewer, "CLEAR", "recorded before any push", phase="post_push")

    refused = _hook(repo, f"refs/heads/main {head} refs/heads/main {base}\n", store)
    assert refused.returncode == 1
    assert "observed" in refused.stderr or "post_push" in refused.stderr

    # Now the checkpoint is observed on the remote, and both reviewers record
    # again after that moment.
    confirmation(store, base, base, ref="refs/heads/main")
    time.sleep(0.01)
    for reviewer in ("chatgpt_web", "open_code_review"):
        record(store, base, reviewer, "CLEAR", "recorded after the push", phase="post_push")

    allowed = _hook(repo, f"refs/heads/main {head} refs/heads/main {base}\n", store)
    assert allowed.returncode == 0, allowed.stderr


def test_deleting_a_branch_whose_checkpoint_has_not_cleared_is_refused(tmp_path):
    """B02, 15 December 2026: delete-and-recreate must not shed a checkpoint.

    A non-main branch could be deleted while its tip still owed a post-push
    review, and recreating it arrived with an all-zero remote SHA, which is no
    checkpoint at all. The deletion itself is now what has to be cleared.
    """
    repo, base = _repo(tmp_path)
    store = tmp_path / "verdicts.json"
    _clear(store, base)  # pre-push clear, never post-push cleared
    result = _hook(repo, f"(delete) {ZERO} refs/heads/{BRANCH} {base}\n", store)
    assert result.returncode == 1
    assert "post-push" in result.stderr
