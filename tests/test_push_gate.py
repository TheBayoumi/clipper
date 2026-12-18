"""The gate: one path, five promises, and the records git actually supplies.

Each test is written against the design at `ff9fb25`. The hook is exercised as an
executable, with git's own records, because a unit test that calls the decision
function directly cannot catch a shell-level defect in the hook.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.push_gate import (
    destination_identifier,
    parse_records,
)
from scripts.review_verdicts import (
    PROVENANCE_FIELDS,
    REVIEWERS,
    Refusal,
    load,
    observe,
    receipt_time,
)
from scripts.review_verdicts import record as record_verdict

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "tools" / "hooks" / "pre-push"
WORKFLOW = ".github/workflows/production-authorisation.yml"
ZERO = "0" * 40
BRANCH = "refs/heads/review/unified-tts-cleanup"


# ---------------------------------------------------------------- fixtures


# A clearance has to say where it came from, so the fixture says where it came from. A
# refusal may still be recorded thinly, which is what the gate allows.
_CLEAR_PROVENANCE = {
    "mode": "chatgpt",
    "model": "gpt-6.2",
    "effort": "high",
    "thread": "test-thread",
    "reply_digest": "unknown",
    "captured_at": "2026-12-16T09:00:00+00:00",
    "capture": "test capture",
}


def _provenance_for(verdict: str) -> dict[str, str]:
    if verdict == "CLEAR":
        return dict(_CLEAR_PROVENANCE)
    return dict.fromkeys(PROVENANCE_FIELDS, "unknown")


def record(*args, **kwargs):
    verdict = args[3] if len(args) > 3 else kwargs.get("verdict", "")
    return record_verdict(*args, provenance=_provenance_for(verdict), **kwargs)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


def _repo(tmp_path: Path, name: str = "repo") -> tuple[Path, str]:
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    # The hook resolves its scripts from the repository it runs in, so the fixture
    # repository carries them as symlinks to the real ones.
    (repo / "scripts").symlink_to(ROOT / "scripts")
    (repo / "tools").symlink_to(ROOT / "tools")
    (repo / ".gitignore").write_text("scripts/\ntools/\n")
    (repo / "README.md").write_text("start\n")
    base = _commit(repo, "base")
    return repo, base


def _hook(
    repo: Path,
    stdin: str,
    store: Path,
    destination: str = "https://example.invalid/r.git",
    label: str = "origin",
):
    return subprocess.run(
        ["bash", str(HOOK), label, destination],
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


def _clear(store: Path, shas, phase: str = "pre_push") -> None:
    if isinstance(shas, str):
        shas = [shas]
    for sha in shas:
        for reviewer in REVIEWERS:
            record(store, sha, reviewer, "CLEAR", source="test", phase=phase)


def _cleared_checkpoint(store: Path, sha: str, destination: str, ref: str) -> None:
    """Observe a commit as a ref's tip, then clear its post-push review after that."""
    import time

    observe(store, destination, ref, sha)
    time.sleep(0.01)
    _clear(store, sha, phase="post_push")


# ---------------------------------------------------------------- grammar


def test_a_malformed_record_is_refused():
    with pytest.raises(Refusal, match="40 hex characters"):
        parse_records(f"HEAD {ZERO[:39]}x refs/heads/a {ZERO}")
    with pytest.raises(Refusal, match="4 non-empty fields"):
        parse_records(f"HEAD {'a' * 40} refs/heads/a  {ZERO}")


def test_a_deletion_must_be_marked_and_marked_ones_must_be_zero():
    with pytest.raises(Refusal, match="must carry an all-zero local sha"):
        parse_records(f"(delete) {'a' * 40} refs/heads/a {ZERO}")
    with pytest.raises(Refusal, match="must be marked"):
        parse_records(f"HEAD {ZERO} refs/heads/a {ZERO}")


def test_two_records_for_one_ref_are_refused():
    with pytest.raises(Refusal, match="two records name"):
        parse_records(
            f"HEAD {'a' * 40} refs/heads/x {'b' * 40}\n(delete) {ZERO} refs/heads/x {'b' * 40}"
        )


def test_gits_real_source_descriptors_are_accepted():
    """HEAD, a revision expression, a tag ref and (delete) are all legitimate."""
    for local_ref in ("HEAD", "HEAD~1", "a" * 40, "refs/heads/x", "refs/tags/v1"):
        records = parse_records(f"{local_ref} {'a' * 40} refs/heads/x {'b' * 40}")
        assert records[0].local_ref == local_ref
    assert parse_records(f"(delete) {ZERO} refs/heads/x {'b' * 40}")[0].local_sha == ZERO


def test_an_empty_stream_is_a_no_op_push_not_a_malformed_record(tmp_path):
    repo, _ = _repo(tmp_path)
    result = _hook(repo, "", tmp_path / "v.json")
    assert result.returncode == 0
    assert "moves no ref" in result.stdout


# ---------------------------------------------------------------- destination identity


def test_userinfo_is_part_of_the_identity():
    """Two accounts on one host can be two repositories."""
    alice = destination_identifier("ssh://alice@host/~/repository.git")
    bob = destination_identifier("ssh://bob@host/~/repository.git")
    assert alice != bob


def test_the_same_local_destination_resolves_to_one_identity(tmp_path):
    repo, _ = _repo(tmp_path)
    assert destination_identifier("../repo", str(repo)) == destination_identifier(
        str(repo.resolve()), str(repo)
    )


def test_local_file_aliases_share_identity_but_ssh_is_distinct():
    path = destination_identifier("/srv/repo.git")
    url = destination_identifier("file:///srv/repo.git")
    ssh = destination_identifier("host:/srv/repo.git")
    assert path == url != ssh
    assert destination_identifier("file:///srv/a%20b") == destination_identifier("/srv/a b")
    assert destination_identifier("https://host/repo") != destination_identifier(
        "https://host/repo.git"
    )


def test_a_short_form_without_a_user_is_not_a_local_path(tmp_path):
    """`host:repo.git` is a remote. Read as a path it would collide with ./host:repo.git."""
    repo, _ = _repo(tmp_path)
    assert destination_identifier("host:repo.git", str(repo)) != destination_identifier(
        "./host:repo.git", str(repo)
    )


def test_a_short_form_with_and_without_a_user_stay_apart(tmp_path):
    repo, _ = _repo(tmp_path)
    assert destination_identifier("git@host:repo.git", str(repo)) != destination_identifier(
        "host:repo.git", str(repo)
    )


def test_a_fragment_is_part_of_a_file_url_identity():
    """Git's file transport reads `#` as part of the path, so it selects a repository."""
    one = destination_identifier("file:///srv/repo#one.git")
    two = destination_identifier("file:///srv/repo#two.git")
    plain = destination_identifier("file:///srv/repo")
    assert len({one, two, plain}) == 3


def test_a_destination_is_never_trimmed():
    """A trailing space is part of the string, so it is part of the identity."""
    assert destination_identifier("https://host/r.git ") != destination_identifier(
        "https://host/r.git"
    )


def test_a_port_and_a_query_stay_in_the_identity():
    base = destination_identifier("https://host/r.git")
    assert destination_identifier("https://host:8443/r.git") != base
    assert destination_identifier("https://host/r.git?x=1") != base
    assert destination_identifier("https://host/r.git?x=1") != destination_identifier(
        "https://host/r.git?x=2"
    )


def test_the_hooks_destination_is_never_rewritten(tmp_path):
    """Git has already applied insteadOf to `$2`; a second rewrite records the wrong repo."""
    repo, _ = _repo(tmp_path)
    _git(repo, "config", "url.git@github.com:.insteadOf", "gh:")
    as_given = destination_identifier("gh:owner/repo.git", str(repo))
    expanded = destination_identifier("git@github.com:owner/repo.git", str(repo))
    assert as_given != expanded
    # A caller holding a raw spec may ask for the expansion, which is the same
    # destination git would resolve to.
    assert destination_identifier("gh:owner/repo.git", str(repo), expand_aliases=True) == expanded


def test_a_two_step_alias_chain_cannot_merge_two_destinations(tmp_path):
    """A to B and B to C: a push to A must never be recorded as C."""
    repo, _ = _repo(tmp_path)
    _git(repo, "config", "url.B:.insteadOf", "A:")
    _git(repo, "config", "url.C:.insteadOf", "B:")
    a = destination_identifier("A:owner/repo.git", str(repo))
    b = destination_identifier("B:owner/repo.git", str(repo))
    c = destination_identifier("C:owner/repo.git", str(repo))
    assert len({a, b, c}) == 3
    # Git resolves A to B before the hook is called. Expanding that again would map
    # it to C, which is the collision: the hook's argument must be taken as given.
    assert destination_identifier("A:owner/repo.git", str(repo), expand_aliases=True) == b
    assert b != c


def test_an_empty_fragment_still_separates_two_file_urls():
    """`file:///srv/repo#` and `file:///srv/repo` are two paths to git's file transport."""
    assert destination_identifier("file:///srv/repo#") != destination_identifier("file:///srv/repo")
    assert destination_identifier("file:///srv/repo?") != destination_identifier("file:///srv/repo")


def test_a_relative_path_from_two_repositories_is_two_destinations(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, _ = _repo(tmp_path / "a")
    second, _ = _repo(tmp_path / "b")
    assert destination_identifier("../remote.git", str(first)) != destination_identifier(
        "../remote.git", str(second)
    )


def test_an_unreadable_destination_is_refused_without_being_printed():
    spec = "https://[::1/r.git"
    with pytest.raises(Refusal) as refused:
        destination_identifier(spec)
    assert str(refused.value).startswith("push refused: the push destination cannot be read")
    assert spec not in str(refused.value)


def test_the_hook_refuses_an_unreadable_destination_without_a_traceback(tmp_path):
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    _clear(store, [head])
    refused = _hook(
        repo,
        f"HEAD {head} {BRANCH} {base}\n",
        store,
        destination="https://[::1/r.git",
    )
    assert refused.returncode == 1
    assert "cannot be read as a repository" in refused.stderr
    assert "Traceback" not in refused.stderr


def test_a_rejected_destination_never_prints_its_credential(tmp_path):
    repo, base = _repo(tmp_path)
    secret = "PW_DIGEST_ONLY_7a9c4e"  # noqa: S105 - a test token, not a credential
    destination = f"https://user:{secret}@host:bad/repo.git"
    result = _hook(
        repo, f"HEAD {base} {BRANCH} {ZERO}\n", tmp_path / "v.json", destination=destination
    )
    assert result.returncode == 1
    assert "cannot be read as a repository" in result.stderr
    assert "Traceback" not in result.stderr
    assert secret not in result.stdout
    assert secret not in result.stderr


def test_digest_helper_never_returns_rejected_text():
    from scripts.push_gate import _digest

    secret = "PW_DIGEST_ONLY_7a9c4e"  # noqa: S105 - a test token, not a credential
    # _digest currently has no callers; this pins the helper, not the hook.
    # The hook test above separately pins the actual refusal output.
    assert secret not in _digest(secret)


def test_an_empty_destination_is_refused():
    """Section 4's table has no row for nothing: a missing destination refuses."""
    with pytest.raises(Refusal):
        destination_identifier("")


def test_no_git_command_ever_receives_the_destination(tmp_path, monkeypatch):
    """The destination is hashed, never handed to a program that could resolve or print it."""
    from scripts import push_gate

    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    _clear(store, [head])
    seen: list[list[str]] = []
    real = push_gate.subprocess.run

    def record(argv, *args, **kwargs):
        seen.append([str(part) for part in argv])
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(push_gate.subprocess, "run", record)
    destination = "gh:owner/secret-repo.git"
    push_gate.hook(store, "origin", destination, f"HEAD {head} {BRANCH} {base}\n")
    assert seen, "the hook ran no command at all, so this test would prove nothing"
    for argv in seen:
        for part in argv:
            assert "secret-repo" not in part


def test_a_worktree_directory_ending_in_a_space_is_not_trimmed(tmp_path):
    """The repository is named by git's own answer, minus its newline and nothing else."""
    repo, base = _repo(tmp_path, name="repo ")
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _clear(store, [head])
    _cleared_checkpoint(store, base, identity, BRANCH)
    result = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store)
    assert result.returncode == 0, result.stderr


def test_a_remote_label_that_starts_with_a_dash_is_data(tmp_path):
    """git names the remote; a name beginning with a dash is still a name."""
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _clear(store, [head])
    _cleared_checkpoint(store, base, identity, BRANCH)
    result = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store, label="-backup")
    assert result.returncode == 0, result.stderr


def test_a_created_ref_beside_an_update_checks_only_what_it_introduces(tmp_path):
    """I05: the destination's other reported tips are what a created ref is measured against."""
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _clear(store, [head])
    # The update's checkpoint: base was seen at the destination and cleared after.
    _cleared_checkpoint(store, base, identity, "refs/heads/other")
    result = _hook(
        repo,
        f"HEAD {head} refs/heads/other {base}\nHEAD {head} refs/heads/new {ZERO}\n",
        store,
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------- P1


def test_an_unreviewed_commit_in_the_range_is_refused_then_allowed(tmp_path):
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    _cleared_checkpoint(
        store, base, destination_identifier("https://example.invalid/r.git", str(repo)), BRANCH
    )

    refused = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store)
    assert refused.returncode == 1
    assert "not clear" in refused.stderr

    _clear(store, [head])
    allowed = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store)
    assert allowed.returncode == 0, allowed.stderr
    assert "P1 1 commit(s)" in allowed.stdout


def test_the_success_line_names_only_the_checks_that_ran(tmp_path):
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _cleared_checkpoint(store, base, identity, BRANCH)
    _clear(store, [head])
    result = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store)
    assert result.returncode == 0, result.stderr
    assert "P4" not in result.stdout  # this push is not to main
    assert "and nothing else" in result.stdout


# ---------------------------------------------------------------- P2


def test_advancing_past_an_unobserved_checkpoint_is_refused(tmp_path):
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    _clear(store, [head, base])
    result = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store)
    assert result.returncode == 1
    # The gate observes the checkpoint as it decides, so its first sight of it is a
    # receipt with no clearance after it: the bootstrap refusal, which is the same
    # refusal as an unobserved checkpoint and just as fail-closed.
    assert "nothing clear since that observation" in result.stderr


def test_a_checkpoint_cleared_only_before_its_observation_is_refused(tmp_path):
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _clear(store, [head, base])
    _clear(store, base, phase="post_push")  # cleared while nothing had observed it
    observe(store, identity, BRANCH, base)
    result = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store)
    assert result.returncode == 1
    assert "post_push" in result.stderr or "post-push" in result.stderr


def test_a_retry_after_a_refusal_keeps_the_checkpoint_observation(tmp_path):
    """The refused push must not reset the clock and invalidate the reviews just obtained."""
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _clear(store, [head])
    first = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store)
    assert first.returncode == 1
    data = load(store)
    before = receipt_time(data, identity, BRANCH, base)
    _clear(store, base, phase="post_push")
    second = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store)
    assert second.returncode == 0, second.stderr
    assert receipt_time(load(store), identity, BRANCH, base) == before


# ---------------------------------------------------------------- P3


def test_a_frozen_ref_is_refused_and_another_ref_is_not(tmp_path):
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _cleared_checkpoint(store, base, identity, BRANCH)
    _clear(store, [head])
    from scripts.review_verdicts import open_freeze

    open_freeze(store, "overall review", BRANCH)
    frozen = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store)
    assert frozen.returncode == 1
    assert "frozen" in frozen.stderr
    other = _hook(repo, f"HEAD {head} refs/heads/other {base}\n", store)
    assert "frozen" not in other.stderr


# ---------------------------------------------------------------- P4


def _main_push(repo: Path, store: Path, base: str, head: str):
    return _hook(repo, f"HEAD {head} refs/heads/main {base}\n", store)


def test_a_workflow_only_fast_forward_to_main_is_allowed(tmp_path):
    repo, base = _repo(tmp_path)
    wf = repo / WORKFLOW
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: authorisation\n")
    head = _commit(repo, "workflow")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _cleared_checkpoint(store, base, identity, "refs/heads/main")
    _clear(store, [head])
    result = _main_push(repo, store, base, head)
    assert result.returncode == 0, result.stderr
    assert "P4 main scope" in result.stdout


def test_creating_main_is_refused_even_with_a_stale_tracking_ref(tmp_path):
    """P4: a local tracking ref cannot supply the comparison base git did not report."""
    repo, base = _repo(tmp_path)
    _git(repo, "remote", "add", "origin", "https://example.invalid/r.git")
    _git(repo, "update-ref", "refs/remotes/origin/main", base)
    _git(repo, "checkout", "-q", "-b", BRANCH.removeprefix("refs/heads/"), base)
    wf = repo / WORKFLOW
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: authorisation\n")
    head = _commit(repo, "workflow")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _clear(store, [base, head])
    # Even the stale base has cleared its checkpoint, so it cannot mask a fallback.
    _cleared_checkpoint(store, base, identity, "refs/heads/main")
    result = _hook(repo, f"HEAD {head} refs/heads/main {ZERO}\n", store)
    assert result.returncode == 1
    assert (
        "push refused: a push that creates main has no comparison base, "
        "so what it carries cannot be established" in result.stderr
    )


def test_another_path_on_main_is_refused_and_named(tmp_path):
    repo, base = _repo(tmp_path)
    (repo / "src").mkdir()
    (repo / "src" / "code.py").write_text("x = 1\n")
    head = _commit(repo, "code")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _cleared_checkpoint(store, base, identity, "refs/heads/main")
    _clear(store, [head])
    result = _main_push(repo, store, base, head)
    assert result.returncode == 1
    assert "src/code.py" in result.stderr


def test_a_non_fast_forward_to_main_is_refused(tmp_path):
    """The destination holds a commit that is not in the pushed history."""
    repo, base = _repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "side", base)
    (repo / "README.md").write_text("side\n")
    side = _commit(repo, "side")
    _git(repo, "checkout", "-q", "main")
    (repo / "README.md").write_text("main moves on\n")
    remote_tip = _commit(repo, "main moves on")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _cleared_checkpoint(store, remote_tip, identity, "refs/heads/main")
    _clear(store, [side])
    result = _main_push(repo, store, remote_tip, side)
    assert result.returncode == 1
    assert "not a fast-forward" in result.stderr


def test_a_merge_commit_on_main_is_refused(tmp_path):
    repo, base = _repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "side", base)
    (repo / WORKFLOW).parent.mkdir(parents=True, exist_ok=True)
    (repo / WORKFLOW).write_text("name: authorisation\n")
    _commit(repo, "workflow on side")
    _git(repo, "checkout", "-q", "main")
    (repo / "README.md").write_text("main\n")
    _commit(repo, "main moves on")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    head = _git(repo, "rev-parse", "HEAD")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _cleared_checkpoint(store, base, identity, "refs/heads/main")

    commits = _git(repo, "rev-list", f"{base}..{head}").split()
    _clear(store, commits)
    result = _main_push(repo, store, base, head)
    assert result.returncode == 1
    assert "merge commit" in result.stderr


# ---------------------------------------------------------------- deletion


def test_deleting_main_is_refused(tmp_path):
    repo, base = _repo(tmp_path)
    store = tmp_path / "v.json"
    result = _hook(repo, f"(delete) {ZERO} refs/heads/main {base}\n", store)
    assert result.returncode == 1
    assert "may not be deleted" in result.stderr


def test_deleting_a_branch_whose_tip_has_not_cleared_is_refused(tmp_path):
    repo, base = _repo(tmp_path)
    store = tmp_path / "v.json"
    result = _hook(repo, f"(delete) {ZERO} {BRANCH} {base}\n", store)
    assert result.returncode == 1
    assert "nothing clear since that observation" in result.stderr


def test_deleting_a_branch_whose_tip_has_cleared_is_allowed(tmp_path):
    repo, base = _repo(tmp_path)
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _cleared_checkpoint(store, base, identity, BRANCH)
    result = _hook(repo, f"(delete) {ZERO} {BRANCH} {base}\n", store)
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------- generations


def test_a_returning_tip_opens_a_new_generation_and_needs_fresh_reviews(tmp_path):
    store = tmp_path / "v.json"
    identity = "a" * 64
    observe(store, identity, BRANCH, "a" * 40)
    observe(store, identity, BRANCH, "b" * 40)
    observe(store, identity, BRANCH, "a" * 40)
    generations = load(store)["observations"]["generations"]
    assert [g["ordinal"] for g in generations] == [1, 2, 3]
    assert [g["closed"] for g in generations] == [True, True, False]
    current = generations[-1]
    assert current["tip"] == "a" * 40
    assert receipt_time(load(store), identity, BRANCH, "a" * 40) == current["observed_at"]


def test_the_same_tip_repeated_keeps_the_generation_and_its_timestamp(tmp_path):
    store = tmp_path / "v.json"
    first = observe(store, "a" * 64, BRANCH, "a" * 40)
    second = observe(store, "a" * 64, BRANCH, "a" * 40)
    assert first["ordinal"] == second["ordinal"] == 1
    assert first["observed_at"] == second["observed_at"]


# ---------------------------------------------------------------- review findings I01-I05


def test_git_diagnostics_are_never_forwarded(tmp_path):
    """I01, P5: a refusal names the range, never git's own stderr."""
    repo, _base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    # A remote tip that is not an object here makes rev-list fail.
    missing_tip = "c" * 40
    _clear(store, [head])
    result = _hook(repo, f"HEAD {head} {BRANCH} {missing_tip}\n", store)
    assert result.returncode == 1
    assert "fatal" not in result.stderr
    assert "cannot enumerate" in result.stderr


def test_a_frozen_ref_still_records_what_git_reported(tmp_path):
    """I02: the observation is written whatever the decision is."""
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    from scripts.review_verdicts import open_freeze

    open_freeze(store, "overall review", BRANCH)
    result = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store)
    assert result.returncode == 1
    assert "frozen" in result.stderr
    data = load(store)
    generations = [g for g in data["observations"]["generations"] if g["ref"] == BRANCH]
    assert generations and generations[-1]["tip"] == base
    assert receipt_time(data, identity, BRANCH, base) is not None


def test_a_whitespace_only_record_is_malformed_not_skipped(tmp_path):
    """I03: only an entirely empty stream is a legitimate no-op push."""
    repo, _ = _repo(tmp_path)
    result = _hook(repo, "   \n", tmp_path / "v.json")
    assert result.returncode == 1
    assert "4 non-empty fields" in result.stderr


def test_an_invalid_destination_ref_is_refused(tmp_path):
    """I04: a refs/ prefix is not proof that git accepts the ref."""
    repo, _base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    result = _hook(repo, f"HEAD {head} refs/heads/bad..ref {'b' * 40}\n", tmp_path / "v.json")
    assert result.returncode == 1
    assert "not a valid ref" in result.stderr


def test_creating_a_ref_subtracts_the_other_reported_tips(tmp_path):
    """I05: a created ref introduces what the destination's other tips cannot reach."""
    from scripts.push_gate import introduced_commits

    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    assert introduced_commits(None, head, str(repo), other_tips=[base]) == [head]
    assert set(introduced_commits(None, head, str(repo), other_tips=[])) == {base, head}
    # A tip equal to this one still subtracts: the destination already holds it.
    assert introduced_commits(None, head, str(repo), other_tips=[head]) == [head]


def test_a_blank_line_between_records_is_malformed(tmp_path):
    """I03: an empty stream is a no-op push; a blank line in a stream is a bad record."""
    repo, _base = _repo(tmp_path)
    result = _hook(repo, "\n", tmp_path / "v.json")
    assert result.returncode == 1
    assert "4 non-empty fields" in result.stderr


def test_an_observation_survives_a_refusal_raised_while_deciding(tmp_path):
    """I02/I12: the record of what git reported must not be lost with the refusal."""
    repo, _base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    _clear(store, [head])
    # A remote tip that is not an object here makes rev-list refuse mid-decision.
    result = _hook(repo, f"HEAD {head} {BRANCH} {'c' * 40}\n", store)
    assert result.returncode == 1
    data = load(store)
    generations = [g for g in data["observations"]["generations"] if g["ref"] == BRANCH]
    assert generations and generations[-1]["tip"] == "c" * 40
    assert receipt_time(data, identity, BRANCH, "c" * 40) is not None


# ---------------------------------------------------------------- ancestry: five ways of not knowing


def _assert_ancestry_refused(result):
    assert result.returncode == 1
    assert "ancestry this push needs cannot be proved" in result.stderr


def test_a_shallow_clone_is_refused(tmp_path):
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    shallow = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow)], check=True
    )
    store = tmp_path / "v.json"
    _clear(store, [head])
    _assert_ancestry_refused(_hook(shallow, f"HEAD {head} {BRANCH} {base}\n", store))


def test_grafts_are_refused(tmp_path):
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    (repo / ".git" / "info" / "grafts").write_text(f"{head} {base}\n")
    store = tmp_path / "v.json"
    _clear(store, [head])
    _assert_ancestry_refused(_hook(repo, f"HEAD {head} {BRANCH} {base}\n", store))


def test_replacement_refs_are_refused(tmp_path):
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    _git(repo, "replace", head, base)
    store = tmp_path / "v.json"
    _clear(store, [head])
    _assert_ancestry_refused(_hook(repo, f"HEAD {head} {BRANCH} {base}\n", store))


def test_a_partial_clone_is_refused_before_anything_is_fetched(tmp_path):
    """The refusal names the promisor config, and the remote is unreachable: a gate that
    fetched first would fail on the fetch instead, and say so."""
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    _git(repo, "config", "remote.origin.promisor", "true")
    _git(repo, "config", "extensions.partialClone", "origin")
    _git(repo, "config", "remote.origin.url", f"file://{tmp_path / 'nowhere.git'}")
    store = tmp_path / "v.json"
    _clear(store, [head])
    refused = _hook(repo, f"HEAD {head} {BRANCH} {base}\n", store)
    _assert_ancestry_refused(refused)
    assert "promisor remote" in refused.stderr
    assert "nowhere.git" not in refused.stderr


def test_a_git_that_will_not_report_shallowness_refuses(tmp_path, monkeypatch):
    """The probe needs an answer; a git that will not give one is refused, not assumed clean."""
    from scripts import push_gate

    real = push_gate._git

    def fake(repo, *args):
        if args[:2] == ("rev-parse", "--is-shallow-repository"):
            return subprocess.CompletedProcess(["git"], 128, "", "fatal: not a git repository")
        return real(repo, *args)

    monkeypatch.setattr(push_gate, "_git", fake)
    repo, _ = _repo(tmp_path)
    with pytest.raises(Refusal, match="would not report whether it is shallow"):
        push_gate.prove_ancestry(str(repo))


def test_a_failed_merge_probe_refuses_rather_than_guessing(tmp_path):
    """A git that cannot answer is not a git that answered no."""
    from scripts.push_gate import is_ancestor

    repo, base = _repo(tmp_path)
    with pytest.raises(Refusal, match="cannot be proved"):
        is_ancestor(base, "c" * 40, str(repo))


def test_a_shallow_refusal_still_records_what_git_reported(tmp_path):
    """Section 2: the tip git reported is recorded even when ancestry cannot be proved."""
    repo, base = _repo(tmp_path)
    (repo / "README.md").write_text("one\n")
    head = _commit(repo, "one")
    shallow = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow)], check=True
    )
    store = tmp_path / "v.json"
    identity = destination_identifier("https://example.invalid/r.git", str(shallow))
    refused = _hook(shallow, f"HEAD {head} {BRANCH} {base}\n", store)
    _assert_ancestry_refused(refused)
    data = load(store)
    tips = [g["tip"] for g in data["observations"]["generations"] if g["destination"] == identity]
    assert base in tips


def test_a_failed_clone_settings_probe_refuses(tmp_path, monkeypatch):
    """A probe that failed is not a confirmed no-match: nothing may be inspected after it."""
    from scripts import push_gate

    real = push_gate._git

    def fake(repo, *args):
        if args[:2] == ("config", "--get-regexp"):
            return subprocess.CompletedProcess(["git"], 128, "", "fatal: bad config")
        return real(repo, *args)

    monkeypatch.setattr(push_gate, "_git", fake)
    repo, _ = _repo(tmp_path)
    with pytest.raises(Refusal, match="would not report this repository's clone settings"):
        push_gate.prove_ancestry(str(repo))


def test_a_graft_path_git_will_not_name_refuses(tmp_path, monkeypatch):
    """Skipping the graft check because git would not name the file is a way of not knowing."""
    from scripts import push_gate

    real = push_gate._git

    def fake(repo, *args):
        if args[:2] == ("rev-parse", "--git-path"):
            return subprocess.CompletedProcess(["git"], 0, "\n", "")
        return real(repo, *args)

    monkeypatch.setattr(push_gate, "_git", fake)
    repo, _ = _repo(tmp_path)
    with pytest.raises(Refusal, match="would not name this repository's graft file"):
        push_gate.prove_ancestry(str(repo))


def test_a_bracketed_ipv6_destination_is_read(tmp_path):
    """`ssh://git@[::1]:2222/repo.git` has colons of its own and is not a bad port."""
    with_port = destination_identifier("ssh://git@[::1]:2222/repo.git")
    without_port = destination_identifier("ssh://git@[::1]/repo.git")
    assert with_port != without_port


def test_a_promisor_setting_that_is_off_does_not_block_a_push(tmp_path):
    """`remote.origin.promisor false` is a setting that is switched off, not a promisor."""
    from scripts.push_gate import prove_ancestry

    repo, _ = _repo(tmp_path)
    _git(repo, "config", "remote.origin.promisor", "false")
    prove_ancestry(str(repo))
    _git(repo, "config", "remote.origin.promisor", "true")
    with pytest.raises(Refusal, match="promisor remote"):
        prove_ancestry(str(repo))


def test_a_bare_promisor_key_is_an_enabled_promisor(tmp_path):
    """git reads a valueless `promisor` as true, and --get-regexp prints no value for it."""
    from scripts.push_gate import prove_ancestry

    repo, _ = _repo(tmp_path)
    with open(repo / ".git" / "config", "a") as handle:
        handle.write('[remote "origin"]\n\tpromisor\n\turl = /nowhere.git\n')
    with pytest.raises(Refusal, match="promisor remote"):
        prove_ancestry(str(repo))


def test_a_pathless_url_keeps_its_query_case():
    """The authority ends at the first /, ? or #, so a query is never part of the host."""
    upper = destination_identifier("https://host?repo=A")
    lower = destination_identifier("https://host?repo=a")
    assert upper != lower


def test_an_ipv6_zone_identifier_keeps_its_case():
    """Interface names are case-sensitive, so the zone is not lowercased with the address."""
    upper = destination_identifier("ssh://[fe80::1%LAN]/repo")
    lower = destination_identifier("ssh://[fe80::1%lan]/repo")
    assert upper != lower


def test_an_explicitly_empty_promisor_is_off(tmp_path):
    """`promisor =` is false in git; only a bare key with no separator is true."""
    from scripts.push_gate import prove_ancestry

    repo, _ = _repo(tmp_path)
    with open(repo / ".git" / "config", "a") as handle:
        handle.write('[remote "origin"]\n\tpromisor =\n\turl = /nowhere.git\n')
    prove_ancestry(str(repo))


# ---------------------------------------------------------------- store commits


def _store_repo(tmp_path: Path):
    """A repository whose verdict store is a tracked file, as it is in the real one."""
    repo, base = _repo(tmp_path)
    store = repo / "docs" / "review-verdicts.json"
    store.parent.mkdir()
    identity = destination_identifier("https://example.invalid/r.git", str(repo))
    return repo, base, store, identity


def test_a_commit_that_only_records_a_verdict_moves_without_its_own(tmp_path):
    """The commit is the record of the verdict on its parent, so it needs none itself."""
    from scripts.review_verdicts import REQUIRED_REVIEWERS

    repo, base, store, identity = _parent_only_store_repo(tmp_path)
    for reviewer in REQUIRED_REVIEWERS:
        record(store, base, reviewer, "CLEAR", source="test")
    store.with_name(store.name + ".lock").unlink(missing_ok=True)
    store_commit = _commit(repo, "record the verdict on base")

    working = _working_store(tmp_path, base, identity)
    result = _hook(repo, f"HEAD {store_commit} {BRANCH} {base}\n", working)
    assert result.returncode == 0, result.stderr
    assert "P1 0 commit(s)" in result.stdout
    assert "1 store commit(s)" in result.stdout


def test_a_commit_that_records_a_verdict_and_changes_code_is_refused(tmp_path):
    """Otherwise the exemption is a way to smuggle a change past the reviewers."""
    repo, base, store, identity = _store_repo(tmp_path)
    _clear(store, [base])
    _cleared_checkpoint(store, base, identity, BRANCH)
    (repo / "src").mkdir()
    (repo / "src" / "x.py").write_text("x = 1\n")
    (store.parent / (store.name + ".lock")).unlink(missing_ok=True)
    mixed = _commit(repo, "record the verdict and change a module")

    result = _hook(repo, f"HEAD {mixed} {BRANCH} {base}\n", store)
    assert result.returncode == 1
    assert "not clear" in result.stderr


def test_a_store_commit_whose_store_does_not_clear_its_parent_is_refused(tmp_path):
    """A store commit may not record a verdict for anything but the commit it sits on."""
    repo, base, store, identity = _store_repo(tmp_path)
    record(store, "b" * 40, "chatgpt_web", "CLEAR", source="test")
    _cleared_checkpoint(store, base, identity, BRANCH)  # post_push only, so it cannot count
    (store.parent / (store.name + ".lock")).unlink(missing_ok=True)
    store_commit = _commit(repo, "record something else")

    result = _hook(repo, f"HEAD {store_commit} {BRANCH} {base}\n", store)
    assert result.returncode == 1
    assert "carries no CLEAR for" in result.stderr


def _working_store(tmp_path: Path, base: str, identity: str) -> Path:
    """A valid store for the hook to read, so P2 is satisfied and P1 is the question."""
    working = tmp_path / "v.json"
    _cleared_checkpoint(working, base, identity, BRANCH)
    return working


def _store_text(tmp_path: Path, base: str) -> str:
    scratch = tmp_path / "scratch-store.json"
    record(scratch, base, "chatgpt_web", "CLEAR", source="test")
    return scratch.read_text()


def _parent_only_store_repo(tmp_path: Path, *, legacy_history: bool = False):
    """Both committed blobs exist; the parent's store has no entry for itself."""
    import json

    from scripts.review_verdicts import PROVENANCE_FIELDS, save

    repo, initial, store, identity = _store_repo(tmp_path)
    store.write_text(json.dumps(load(store)))
    record(store, initial, "chatgpt_web", "NOT CLEAR", source="historical review")
    if legacy_history:
        # What the migration produces: a historical row with the marker and no
        # provenance, committed before the commit under test, so it is genuinely part
        # of the parent's store rather than something the working tree invented.
        data = load(store)
        row = data["verdicts"][initial]["verdicts"]["chatgpt_web"][0]
        row["provenance"] = dict.fromkeys(PROVENANCE_FIELDS, "unknown")
        row["legacy"] = True
        save(store, data)
    observe(store, identity, BRANCH, initial)
    store.with_name(store.name + ".lock").unlink(missing_ok=True)
    (repo / "README.md").write_text("parent with an existing verdict store\n")
    parent = _commit(repo, "parent")
    return repo, parent, store, identity


def _parent_only_push(tmp_path, case):
    import json

    from scripts.review_verdicts import PROVENANCE_FIELDS, REQUIRED_REVIEWERS, save

    repo, parent, store, identity = _parent_only_store_repo(
        tmp_path, legacy_history=case == "legacy_preserved"
    )
    old = load(store)
    unrelated = "b" * 40
    historical = next(iter(old["verdicts"]))
    assert unrelated not in (parent, historical)
    for reviewer in REQUIRED_REVIEWERS:
        record(store, parent, reviewer, "CLEAR", source="parent review")
    if case == "unrelated_clear":
        record(store, unrelated, REQUIRED_REVIEWERS[0], "CLEAR", source="unrelated review")
    elif case == "parent_and_unrelated":
        record(store, historical, REQUIRED_REVIEWERS[0], "CLEAR", source="unrelated review")
    elif case == "two_parent_rows":
        record(store, parent, REQUIRED_REVIEWERS[0], "CLEAR", source="second parent review")
    elif case == "observation":
        observe(store, identity, BRANCH, parent)
    elif case == "unrelated_removed":
        data = load(store)
        del data["verdicts"][historical]
        save(store, data)
    elif case == "unrelated_rewritten":
        data = load(store)
        row = data["verdicts"][historical]["verdicts"]["chatgpt_web"][0]
        row["verdict"] = "CLEAR"
        # Give it the provenance a clearance has to carry, so the refusal this case is
        # about is the one that fires rather than the provenance rule.
        row["provenance"] = dict(_CLEAR_PROVENANCE)
        save(store, data)
    elif case == "wrong_parent":
        data = load(store)
        data["verdicts"][parent]["sha"] = unrelated
        store.write_text(json.dumps(data))  # deliberately violates the schema relation
    elif case == "freeze":
        from scripts.review_verdicts import open_freeze

        open_freeze(store, "test freeze", BRANCH)
    elif case == "empty_reviewer":
        data = load(store)
        other = next(reviewer for reviewer in REVIEWERS if reviewer not in REQUIRED_REVIEWERS)
        data["verdicts"][parent]["verdicts"][other] = []
        save(store, data)
    elif case == "nonrequired_reviewer":
        other = next(reviewer for reviewer in REVIEWERS if reviewer not in REQUIRED_REVIEWERS)
        record(store, parent, other, "CLEAR", source="not required")
    elif case == "appended_legacy":
        # A hand-edited store that appends a row claiming to predate the rule. The
        # validator accepts it, because a legacy row with all seven fields unknown is
        # what migration produces; only the transition knows it was appended.
        data = load(store)
        legacy_row = {
            "verdict": "CLEAR",
            "phase": "pre_push",
            "source": "fabricated history",
            "recorded_at": "2026-01-01T00:00:00+00:00",
            "provenance": dict.fromkeys(PROVENANCE_FIELDS, "unknown"),
            "legacy": True,
        }
        data["verdicts"][parent]["verdicts"][REQUIRED_REVIEWERS[0]].append(legacy_row)
        save(store, data)
    store.with_name(store.name + ".lock").unlink(missing_ok=True)
    head = _commit(repo, case)
    working = _working_store(tmp_path, parent, identity)
    result = _hook(repo, f"HEAD {head} {BRANCH} {parent}\n", working)
    return result, head, unrelated, historical


def test_a_store_only_commit_adding_unrelated_clear_is_refused(tmp_path):
    import hashlib

    result, head, unrelated, _ = _parent_only_push(tmp_path, "unrelated_clear")
    assert result.returncode == 1, result.stdout
    digest = hashlib.sha256(unrelated.encode()).hexdigest()[:12]
    assert f"push refused: {head} changes only the verdict store" in result.stderr
    assert (
        f"also adds a verdict for a commit other than its parent (digest {digest})" in result.stderr
    )
    assert unrelated not in result.stderr


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("unrelated_removed", "also removes a verdict for"),
        ("unrelated_rewritten", "also removes a verdict for"),
        ("observation", "also rewrites the observation history"),
        ("parent_and_unrelated", "also adds a verdict for a commit other than its parent"),
        ("wrong_parent", "claims to be commit"),
        ("freeze", "also rewrites a store field"),
        ("empty_reviewer", "carries an empty reviewer entry"),
        ("nonrequired_reviewer", "also adds a verdict by a reviewer who is not required"),
        ("appended_legacy", "also appends a verdict that claims to predate the rule"),
    ],
)
def test_a_store_only_commit_refuses_other_changes(tmp_path, case, message):
    result, head, unrelated, historical = _parent_only_push(tmp_path, case)
    assert result.returncode == 1, result.stdout
    assert message in result.stderr
    if case != "wrong_parent":  # existing decoder diagnostic, not the delta checker
        assert head in result.stderr
        assert unrelated not in result.stderr
        assert historical not in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("case", ["first_parent_row", "two_parent_rows", "legacy_preserved"])
def test_a_store_only_commit_accepts_parent_rows(tmp_path, case):
    result, _, _, _ = _parent_only_push(tmp_path, case)
    assert result.returncode == 0, result.stderr
    assert "P1 1 store commit(s)" in result.stdout
    assert "P1 0 commit(s)" in result.stdout


def test_a_store_only_commit_without_a_parent_blob_is_refused(tmp_path):
    from scripts.review_verdicts import REQUIRED_REVIEWERS

    repo, parent, store, identity = _store_repo(tmp_path)
    for reviewer in REQUIRED_REVIEWERS:
        record(store, parent, reviewer, "CLEAR", source="test")
    store.with_name(store.name + ".lock").unlink(missing_ok=True)
    head = _commit(repo, "first store file")
    working = _working_store(tmp_path, parent, identity)
    result = _hook(repo, f"HEAD {head} {BRANCH} {parent}\n", working)
    assert result.returncode == 1, result.stdout
    assert head in result.stderr
    assert "store cannot be compared" in result.stderr


@pytest.mark.parametrize("change", ["append", "rewrite", "remove", "no_append"])
def test_parent_history_must_be_append_only(tmp_path, change):
    """Synthetic decoded stores isolate the prefix rule from Git's self-SHA constraint."""
    from scripts.push_gate import _require_parent_only_delta
    from scripts.review_verdicts import REQUIRED_REVIEWERS

    parent, head = "a" * 40, "c" * 40
    store = tmp_path / "prefix.json"
    reviewer = REQUIRED_REVIEWERS[0]
    record(store, parent, reviewer, "NOT CLEAR", source="original")
    before = load(store)
    if change != "no_append":
        record(store, parent, reviewer, "CLEAR", source="later")
    after = load(store)
    rows = after["verdicts"][parent]["verdicts"][reviewer]
    if change == "rewrite":
        rows[0]["source"] = "rewritten"
    elif change == "remove":
        del rows[0]
    if change == "append":
        _require_parent_only_delta(head, parent, before, after)
    else:
        message = "adds no verdict" if change == "no_append" else "also removes a verdict"
        with pytest.raises(Refusal, match=message):
            _require_parent_only_delta(head, parent, before, after)


def test_a_committed_store_with_a_duplicate_key_does_not_qualify(tmp_path):
    """The committed blob is decoded by the same reader the working tree is."""
    repo, base, store, identity = _store_repo(tmp_path)
    working = _working_store(tmp_path, base, identity)
    text = _store_text(tmp_path, base)
    needle = '"chatgpt_web": ['
    at = text.index(needle)
    text = text[:at] + '"chatgpt_web": [],\n        ' + text[at:]
    store.write_text(text)
    (store.parent / (store.name + ".lock")).unlink(missing_ok=True)
    store_commit = _commit(repo, "record a verdict with a duplicate key")

    result = _hook(repo, f"HEAD {store_commit} {BRANCH} {base}\n", working)
    assert result.returncode == 1
    assert "repeats a key" in result.stderr


def test_a_committed_store_whose_entry_disagrees_with_its_key_does_not_qualify(tmp_path):
    repo, base, store, identity = _store_repo(tmp_path)
    working = _working_store(tmp_path, base, identity)
    text = _store_text(tmp_path, base).replace(f'"sha": "{base}"', f'"sha": "{"c" * 40}"', 1)
    store.write_text(text)
    (store.parent / (store.name + ".lock")).unlink(missing_ok=True)
    store_commit = _commit(repo, "record a verdict under the wrong key")

    result = _hook(repo, f"HEAD {store_commit} {BRANCH} {base}\n", working)
    assert result.returncode == 1


def test_a_committed_store_that_is_a_symlink_does_not_qualify(tmp_path):
    """A symbolic link is a blob too, so its contents are not a verdict store."""
    repo, base, store, identity = _store_repo(tmp_path)
    working = _working_store(tmp_path, base, identity)
    target = tmp_path / "elsewhere.json"
    target.write_text(_store_text(tmp_path, base))
    store.unlink(missing_ok=True)
    store.symlink_to(target)
    store_commit = _commit(repo, "record a verdict through a link")

    result = _hook(repo, f"HEAD {store_commit} {BRANCH} {base}\n", working)
    assert result.returncode == 1
    assert "not a regular file" in result.stderr


def test_a_committed_store_that_is_not_utf8_text_is_refused(tmp_path):
    """A text-mode read raises before the decoder is reached; that must be a refusal."""
    repo, base, store, identity = _store_repo(tmp_path)
    working = _working_store(tmp_path, base, identity)
    store.write_bytes(b"\xff" + _store_text(tmp_path, base).encode("utf-8"))
    (store.parent / (store.name + ".lock")).unlink(missing_ok=True)
    store_commit = _commit(repo, "record a verdict in a blob that is not text")

    result = _hook(repo, f"HEAD {store_commit} {BRANCH} {base}\n", working)
    assert result.returncode == 1
    assert "not UTF-8 text" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("other", ["file:///srv/demo", "https://elsewhere.invalid/repo"])
def test_checkpoint_excursion_via_alias_or_other_destination_needs_fresh_review(tmp_path, other):
    repo, base = _repo(tmp_path)
    store = tmp_path / "v.json"
    dest = "/srv/demo"
    _cleared_checkpoint(store, base, destination_identifier(dest), BRANCH)
    observe(store, destination_identifier(other), BRANCH, "b" * 40)
    attempt = _hook(repo, f"(delete) {ZERO} {BRANCH} {base}\n", store, dest)
    assert attempt.returncode == 1 and "post-push" in attempt.stderr
    _clear(store, base, phase="post_push")
    assert _hook(repo, f"(delete) {ZERO} {BRANCH} {base}\n", store, dest).returncode == 0


def test_checkpoint_verdict_cannot_clear_two_refs_with_the_same_commit(tmp_path):
    repo, base = _repo(tmp_path)
    store = tmp_path / "v.json"
    dest = destination_identifier("/srv/demo")
    for ref in (BRANCH, "refs/heads/other"):
        observe(store, dest, ref, base)
    _clear(store, base, phase="post_push")
    result = _hook(repo, f"(delete) {ZERO} {BRANCH} {base}\n", store, "/srv/demo")
    assert result.returncode == 1 and "post-push" in result.stderr


def test_explicit_post_push_binding_is_scoped_and_expires(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from scripts import review_verdicts as rv

    store = tmp_path / "v.json"
    dest, tip = destination_identifier("/srv/demo"), "b" * 40
    other = "refs/heads/other"
    t = datetime.now(UTC) - timedelta(hours=5)
    monkeypatch.setattr(rv, "_now", lambda: t.isoformat())
    first = observe(store, dest, BRANCH, tip)
    second = observe(store, dest, other, tip)

    def check(ref, generation):
        rv.require_clear_after_in(
            load(store), tip, "post_push", generation["observed_at"], destination=dest, ref=ref
        )

    def clear():
        for reviewer in rv.REQUIRED_REVIEWERS:
            record(
                store,
                tip,
                reviewer,
                "CLEAR",
                "fixture",
                phase="post_push",
                checkpoint_destination=dest,
                checkpoint_ref=BRANCH,
            )

    t += timedelta(minutes=1)
    clear()
    with pytest.raises(Refusal):
        check(BRANCH, first)
    t = datetime.now(UTC) - timedelta(seconds=1)
    clear()
    check(BRANCH, first)
    with pytest.raises(Refusal):
        check(other, second)
    before = store.read_bytes()
    for ref in (None, "refs/heads/unknown"):
        with pytest.raises(Refusal):
            record(
                store,
                tip,
                next(iter(rv.REQUIRED_REVIEWERS)),
                "CLEAR",
                "fixture",
                phase="post_push",
                checkpoint_destination=dest,
                checkpoint_ref=ref,
            )
    assert before == store.read_bytes()
    with pytest.raises(Refusal):
        destination_identifier("file:///tmp/repo%00bad")
