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


# 15 December 2026: a token in a push URL must never reach a message. This file
# is in a public repository, so a diagnostic that repeats the URL repeats the
# secret into a log.

# A fake credential, in a test, that must never reach a message.
TOKEN_URL = "https://x-access-token:SEKRET-TOKEN@127.0.0.1:1/org/repo.git"  # noqa: S105


def _repo_with_push_urls(tmp_path, urls: list[str]):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "https://example.invalid/fetch.git"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "remote", "set-url", "--push", "origin", urls[0]],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    for url in urls[1:]:
        subprocess.run(
            ["git", "remote", "set-url", "--add", "--push", "origin", url],
            cwd=repo,
            check=True,
            capture_output=True,
        )
    return repo


def test_an_ambiguous_push_url_does_not_print_the_urls(tmp_path):
    """The refusal used to list every push URL, and one of them can carry a token."""
    from scripts.post_push_check import push_destination

    repo = _repo_with_push_urls(tmp_path, [TOKEN_URL, "https://example.invalid/other.git"])
    with pytest.raises(Refusal) as refused:
        push_destination("origin", str(repo))
    message = str(refused.value)
    assert "SEKRET-TOKEN" not in message
    assert "2 push URLs" in message


def test_an_unreadable_destination_does_not_print_the_token(tmp_path):
    from scripts.post_push_check import remote_tip

    repo = _repo_with_push_urls(tmp_path, [TOKEN_URL])
    with pytest.raises(Refusal) as refused:
        remote_tip("origin", BRANCH, str(repo))
    assert "SEKRET-TOKEN" not in str(refused.value)


def test_scrub_removes_userinfo_and_token_parameters():
    from scripts.post_push_check import scrub

    assert "SEKRET" not in scrub(f"fatal: unable to access '{TOKEN_URL}/': refused")
    assert scrub(f"'{TOKEN_URL}/'") == "'https://***@127.0.0.1:1/org/repo.git/'"
    assert "abc123" not in scrub("https://host/x.git?private_token=abc123&ref=main")
    assert scrub("nothing to hide here") == "nothing to hide here"


# The four remaining highs from the fourth pass, 15 December 2026.


def test_a_clearance_earned_on_one_ref_does_not_clear_another(tmp_path):
    """An observation is one push: where it landed, which ref, which commit.

    Keyed by SHA alone, a commit that cleared on the review branch passed on main
    the moment it was pushed there, on verdicts that predate that push.
    """
    import time

    from scripts.post_push_check import confirmation, require_post_push_clearance

    sha = "a" * 40
    store = tmp_path / "verdicts.json"
    _clear(store, sha, "pre_push")
    confirmation(store, sha, sha, ref="refs/heads/review/unified-tts-cleanup")
    time.sleep(0.01)
    _clear(store, sha, "post_push")
    require_post_push_clearance(
        store, sha, sha, ref="refs/heads/review/unified-tts-cleanup", record=False
    )
    with pytest.raises(Refusal):
        require_post_push_clearance(store, sha, sha, ref="refs/heads/main", record=False)


def test_a_clearance_earned_at_one_destination_does_not_clear_another(tmp_path):
    import time

    from scripts.post_push_check import confirmation, require_post_push_clearance

    sha = "a" * 40
    store = tmp_path / "verdicts.json"
    _clear(store, sha, "pre_push")
    confirmation(store, sha, sha, ref="refs/heads/main", destination="https://one.invalid/r.git")
    time.sleep(0.01)
    _clear(store, sha, "post_push")
    with pytest.raises(Refusal):
        require_post_push_clearance(
            store,
            sha,
            sha,
            ref="refs/heads/main",
            destination="https://two.invalid/r.git",
            record=False,
        )


def test_scrub_strips_credential_query_parameters():
    from scripts.post_push_check import scrub

    assert "SEKRET" not in scrub("https://host/x.git?api_key=SEKRET&ref=main")
    assert "SEKRET" not in scrub("https://host/x.git?sig=SEKRET")
    assert "SEKRET" not in scrub("https://host/x.git?private_token=SEKRET")
    assert "ref=main" in scrub("https://host/x.git?api_key=SEKRET&ref=main")


def test_a_literal_remote_is_not_printed_as_given(tmp_path):
    from scripts.post_push_check import check

    store = tmp_path / "verdicts.json"
    with pytest.raises(Refusal) as refused:
        check(store, "a" * 40, TOKEN_URL, BRANCH)
    message = str(refused.value)
    assert "SEKRET-TOKEN" not in message
    assert "x-access-token" not in message
    assert "the push destination" in message


def test_a_literal_url_is_read_through_push_instead_of(tmp_path):
    """git push rewrites the URL through pushInsteadOf; ls-remote does not.

    Reading the literal would verify a repository the push never writes to.
    """
    from scripts.post_push_check import push_destination

    repo = _repo_with_push_urls(tmp_path, [TOKEN_URL])
    subprocess.run(
        ["git", "config", "url.https://rewritten.invalid/r.git.pushInsteadOf", TOKEN_URL],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    assert push_destination(TOKEN_URL, str(repo)) == "https://rewritten.invalid/r.git"


def test_an_observation_without_its_moment_is_a_refusal(tmp_path):
    """A row carrying only a tip must refuse, not raise KeyError."""
    import json

    from scripts.post_push_check import require_post_push_clearance

    sha = "a" * 40
    store = tmp_path / "verdicts.json"
    store.write_text(json.dumps({"push_confirmations": {"\n".join(["", "", sha]): {"tip": sha}}}))
    with pytest.raises(Refusal, match="no observed_at"):
        require_post_push_clearance(store, sha, sha, record=False)


def test_a_branch_containing_a_unicode_separator_is_one_ref(tmp_path):
    """splitlines() also splits on U+2028, which git permits in a ref name."""
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    subprocess.run(
        ["git", "push", "-q", str(bare), f"{head}:refs/heads/base"], check=True, capture_output=True
    )
    branch = "a\u2028b"
    subprocess.run(["git", "update-ref", f"refs/heads/{branch}", head], cwd=str(bare), check=True)
    assert remote_tip(str(bare), branch) == head


def test_ssh_short_form_and_relative_paths_are_destinations(tmp_path):
    """git accepts both directly, so they are not remote names to look up."""
    from scripts.post_push_check import push_destination

    repo = _repo_with_push_urls(tmp_path, [TOKEN_URL])
    assert push_destination("git@host:org/repo.git", str(repo)) == "git@host:org/repo.git"
    assert push_destination("backups/repo.git", str(repo)) == "backups/repo.git"


def test_the_store_never_carries_the_destination_url(tmp_path):
    """The store is tracked, and a push URL can carry a token.

    Storing the resolved URL verbatim put a credential into a committed file; the
    identity is a digest instead.
    """
    from scripts.post_push_check import confirmation

    sha = "a" * 40
    store = tmp_path / "verdicts.json"
    confirmation(store, sha, sha, ref="refs/heads/main", destination=TOKEN_URL)
    written = store.read_text()
    assert "SEKRET-TOKEN" not in written
    assert "x-access-token" not in written
    assert "destination_sha256" in written
