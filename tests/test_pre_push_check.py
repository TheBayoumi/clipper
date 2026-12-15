"""The pre-push check must verify the commit that moves, not the one checked out."""

from __future__ import annotations

import json
import subprocess

import pytest

from scripts.pre_push_check import main, parse_hook_stdin, shas_from_hook_stdin
from scripts.review_verdicts import REVIEWERS, Refusal, record

ZERO = "0" * 40


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def head_and_parent() -> tuple[str, str]:
    head = _git("rev-parse", "HEAD")
    parent = _git("rev-parse", "HEAD~1")
    assert head != parent
    return head, parent


def _clear(store, sha: str, phase: str = "pre_push") -> None:
    for reviewer in REVIEWERS:
        record(store, sha, reviewer, "CLEAR", source="review thread", phase=phase)


def test_hook_checks_the_pushed_sha_not_head(tmp_path, head_and_parent, capsys):
    head, parent = head_and_parent
    store = tmp_path / "verdicts.json"
    _clear(store, head)
    code = main(
        ["--store", str(store)],
        stdin_lines=[f"refs/heads/topic {parent} refs/heads/topic {ZERO}"],
    )
    assert code == 1
    err = capsys.readouterr().err
    assert parent in err
    assert head not in err


def test_a_deletion_only_push_is_allowed(tmp_path, capsys):
    """A deletion puts no unreviewed code anywhere - but it may not drop an
    uncleared checkpoint, which is what B02 closed. So the tip it removes is
    cleared here first."""
    import time

    from scripts.post_push_check import confirmation

    tip = "c" * 40
    store = tmp_path / "verdicts.json"
    _clear(store, tip)
    confirmation(store, tip, tip, ref="refs/heads/old")
    time.sleep(0.01)
    _clear(store, tip, phase="post_push")
    code = main(
        ["--store", str(store)],
        stdin_lines=[f"(delete) {ZERO} refs/heads/old {tip}"],
    )
    assert code == 0
    assert "ref(s) checked" in capsys.readouterr().out


def test_each_unreviewed_commit_in_a_multi_ref_push_is_refused(tmp_path, head_and_parent, capsys):
    head, parent = head_and_parent
    store = tmp_path / "verdicts.json"
    _clear(store, head)
    code = main(
        ["--store", str(store)],
        stdin_lines=[
            f"refs/heads/a {head} refs/heads/a {ZERO}",
            f"refs/heads/b {parent} refs/heads/b {ZERO}",
        ],
    )
    assert code == 1
    assert parent in capsys.readouterr().err


def test_a_sha_that_is_not_a_commit_here_is_refused(tmp_path, capsys):
    store = tmp_path / "verdicts.json"
    absent = "c" * 40
    code = main(["--store", str(store), "--sha", absent])
    assert code == 1
    assert "no such commit in this repository" in capsys.readouterr().err


def test_no_input_at_all_is_an_error(tmp_path, capsys):
    store = tmp_path / "verdicts.json"
    assert main(["--store", str(store)], stdin_lines=[]) == 1
    assert "no commit to check" in capsys.readouterr().err


def test_a_clear_commit_is_allowed_by_sha(tmp_path, head_and_parent, capsys):
    head, _ = head_and_parent
    store = tmp_path / "verdicts.json"
    _clear(store, head)
    assert main(["--store", str(store), "--sha", head]) == 0
    out = capsys.readouterr().out
    assert "CLEAR verdict from the reviewers" in out
    for display in REVIEWERS.values():
        assert display in out


def test_hook_stdin_deduplicates_and_skips_deletions():
    sha = "d" * 40
    records = parse_hook_stdin(
        "\n".join(
            [
                f"refs/heads/a {sha} refs/heads/a {ZERO}",
                f"refs/heads/b {sha} refs/heads/b {ZERO}",
                f"(delete) {ZERO} refs/heads/c {ZERO}",
            ]
        )
    )
    assert shas_from_hook_stdin(records) == [sha]


def test_a_ref_name_containing_a_unicode_separator_is_one_record():
    """Git permits U+2028 in ref names; splitlines() would cut the record in two."""
    sha = "d" * 40
    record = f"refs/heads/a\u2028b {sha} refs/heads/a\u2028b {ZERO}"
    records = parse_hook_stdin(record)
    assert len(records) == 1
    assert records[0][1] == sha


def test_a_malformed_record_is_refused_rather_than_skipped():
    with pytest.raises(Refusal):
        parse_hook_stdin("refs/heads/a only-two-fields")


def test_an_empty_field_inside_a_four_field_record_is_refused():
    """A trailing space leaves four fields, the last one empty.

    The double-space form yields five fields and is already refused by the count
    check, so it cannot detect a rollback of the empty-field rule. This one does.
    """
    sha = "d" * 40
    with pytest.raises(Refusal, match="malformed pre-push record"):
        parse_hook_stdin(f"refs/heads/a {sha} refs/heads/a ")


def test_the_gate_no_longer_reads_a_freeze(tmp_path, capsys):
    """The cut of 15 December 2026, asserted rather than assumed.

    The gate is the verdict record plus this check. A frozen branch does not stop
    a push through it, and the check no longer takes a freeze path at all.
    scripts/review_freeze.py keeps its own refusal (tests/test_review_freeze.py);
    nothing in the push path calls it.
    """
    import time

    from scripts.post_push_check import confirmation
    from scripts.review_freeze import open_freeze

    tip = "c" * 40
    store = tmp_path / "verdicts.json"
    freeze = tmp_path / "freeze.json"
    _clear(store, tip)
    confirmation(store, tip, tip, ref="refs/heads/old")
    time.sleep(0.01)
    _clear(store, tip, phase="post_push")
    open_freeze(freeze, "open-code-review reading the whole branch", "review/unified-tts-cleanup")
    code = main(
        ["--store", str(store)],
        stdin_lines=[f"(delete) {ZERO} refs/heads/old {tip}"],
    )
    assert code == 0
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(
            ["--store", str(store), "--freeze", str(freeze)],
            stdin_lines=[f"(delete) {ZERO} refs/heads/old {tip}"],
        )


def test_deleting_main_is_refused(tmp_path, capsys):
    store = tmp_path / "verdicts.json"
    code = main(
        ["--store", str(store)],
        stdin_lines=[f"(delete) {ZERO} refs/heads/main abc123"],
    )
    assert code == 1
    assert "may not be deleted" in capsys.readouterr().err


def test_a_new_push_cannot_overtake_the_post_push_review_of_the_checkpoint(
    tmp_path, head_and_parent, capsys
):
    head, parent = head_and_parent
    store = tmp_path / "verdicts.json"
    _clear(store, head)  # the new commit is clear, the checkpoint behind it is not
    code = main(["--store", str(store), "--sha", head, "--prior-sha", parent])
    assert code == 1
    err = capsys.readouterr().err
    assert parent in err and "post-push" in err


def test_the_checkpoint_comes_from_the_destination_sha_git_supplies(
    tmp_path, head_and_parent, capsys
):
    """A remote name can resolve to a different repository than the push target.

    The prior SHA is therefore taken from the ref line git supplies, never looked
    up by remote name: two refs in one push must not borrow each other's value.
    """
    head, parent = head_and_parent
    store = tmp_path / "verdicts.json"
    _clear(store, head)
    from scripts.post_push_check import confirmation

    confirmation(store, parent, parent)
    import time

    time.sleep(0.01)
    _clear(store, parent, phase="post_push")
    assert main(["--store", str(store), "--sha", head, "--prior-sha", parent]) == 0
    capsys.readouterr()
    # The other ref in the same push names a checkpoint that has not cleared.
    assert main(["--store", str(store), "--sha", head, "--prior-sha", "e" * 40]) == 1
    assert "post-push" in capsys.readouterr().err


def test_a_standalone_prior_sha_cannot_manufacture_an_observation(
    tmp_path, head_and_parent, capsys
):
    """B01, 15 December 2026: a typed prior SHA is a claim, not evidence.

    The CLI used to create a push confirmation for whatever --prior-sha named,
    even for a commit that had never landed anywhere. Post-push verdicts recorded
    while that commit was still local then counted as reviews of a push that had
    not happened, and the next push advanced past it. The observation may only be
    created by a path that actually read the remote, so this one refuses and
    writes nothing.
    """
    head, parent = head_and_parent
    store = tmp_path / "verdicts.json"
    _clear(store, head)
    code = main(["--store", str(store), "--sha", head, "--prior-sha", parent])
    assert code == 1
    assert "not been seen landing" in capsys.readouterr().err
    data = json.loads(store.read_text())
    assert parent not in data.get("push_confirmations", {})


def test_the_stdin_path_keeps_each_records_remote_sha(tmp_path, head_and_parent, capsys):
    """[14], 15 December 2026: a record's fourth field is the destination's SHA.

    Without --hook-mode the stdin path used to drop it, so an advancing ref was
    approved on its pre-push verdicts even though the tip it replaces had never
    cleared its post-push review.
    """
    head, parent = head_and_parent
    store = tmp_path / "verdicts.json"
    _clear(store, head)
    code = main(
        ["--store", str(store)],
        stdin_lines=[f"refs/heads/main {head} refs/heads/main {parent}"],
    )
    assert code == 1
    assert "checkpoint" in capsys.readouterr().err
