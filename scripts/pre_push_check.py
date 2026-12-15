"""Refuse a push whose commit carries no CLEAR verdict from the reviewers.

Stage 7's second shape, and a wrapper on purpose: the verdict record decides
whether a commit may move; this refuses the push when it may not and names the
reviewer that is missing.

As a pre-push hook git feeds it one line per ref, `<local ref> <local sha>
<remote ref> <remote sha>`. The SHA checked is the one git says it is about to
push, never `HEAD`: those are the same commit only when the tree is clean and the
push is a plain fast-forward. A deletion-only push is allowed, because removing a
ref puts no unreviewed code anywhere - but it still may never delete main.

WHAT THIS GATE IS, from 15 December 2026: the verdict record plus this check, and
nothing else. `scripts/review_freeze.py` and `scripts/push_scope_check.py` are no
longer invoked here. They are kept, they keep their own tests, and their own CLIs
still work, but nothing in the hook path enforces them: a freeze does not stop a
push through this gate and a push to main is not path-checked by it. The owner's
call, so that the branch moves on the gate that exists rather than waiting for the
two that do not; both are the next stage's work. Do not read their absence as
coverage.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.post_push_check import require_post_push_clearance
from scripts.review_verdicts import (
    REVIEWERS,
    STORE_DEFAULT,
    Refusal,
    require_clear,
)

ZERO_SHA = "0" * 40


def parse_hook_stdin(text: str) -> list[tuple[str, str, str, str]]:
    """Split git's pre-push records on LF and each record on ASCII spaces only.

    str.splitlines() also splits on U+2028 and friends, which Git permits in ref
    names: a ref containing one would be cut into fragments with fewer than four
    fields and silently skipped. A malformed record is a refusal, not a skip.
    """
    records: list[tuple[str, str, str, str]] = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        parts = line.split(" ")
        if len(parts) != 4 or any(not field for field in parts):
            # An empty field inside an otherwise four-field record is malformed
            # too: it can only come from a repeated space, which means the record
            # is not the one git wrote.
            raise Refusal(f"malformed pre-push record, expected 4 non-empty fields: {line!r}")
        records.append((parts[0], parts[1], parts[2], parts[3]))
    return records


def deletions_from_hook_stdin(records: list[tuple[str, str, str, str]]) -> list[str]:
    """Remote refs this push would delete, in order."""
    out: list[str] = []
    for _local_ref, local_sha, remote_ref, _remote_sha in records:
        if local_sha == ZERO_SHA and remote_ref not in out:
            out.append(remote_ref)
    return out


def shas_from_hook_stdin(records: list[tuple[str, str, str, str]]) -> list[str]:
    """The local SHAs a hook invocation would push, in order, deduplicated."""
    out: list[str] = []
    for _local_ref, local_sha, _remote_ref, _remote_sha in records:
        if local_sha == ZERO_SHA:
            continue
        if local_sha not in out:
            out.append(local_sha)
    return out


def is_commit(sha: str) -> bool:
    # `^{commit}` peels annotated tags, so a tag object would pass as a commit
    # and its verdicts would be looked up under the tag's SHA. The object itself
    # has to be a commit.
    result = subprocess.run(
        ["git", "cat-file", "-t", sha],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and result.stdout.strip() == "commit"


def check(
    store: Path,
    shas: list[str],
    deletions: list[str] | None = None,
    prior_sha: str | None = None,
    prior_from_git: bool = True,
    prior_ref: str | None = None,
) -> list[str]:
    """Refusal texts for every commit that may not move; empty means allowed."""
    refusals: list[str] = []

    # Main is never deleted, by anyone, with or without verdicts. This is the one
    # destination rule left in this gate; the path scope check is not enforced
    # here (see the module docstring).
    for ref in deletions or []:
        if ref == "refs/heads/main":
            refusals.append(f"push refused: {ref} may not be deleted")

    # A new push may not overtake the post-push review of the checkpoint before
    # it. The checkpoint is the SHA git says this ref is replacing, which is the
    # destination's own value: looking the remote up by name can read a different
    # repository when a remote has a separate push URL.
    if prior_sha and prior_sha != ZERO_SHA:
        if len(shas) > 1 and any(sha != prior_sha for sha in shas):
            # One checkpoint cannot describe several advancing commits: skipping
            # the check because the checkpoint happens to be among them would let
            # a push advance past it on the strength of its own clearance.
            refusals.append(
                "push refused: --prior-sha names one checkpoint but this request carries "
                f"{len(shas)} commits, so which one it is replacing is ambiguous"
            )
        elif not all(sha == prior_sha for sha in shas):
            # The same observation-aware test the standalone post-push checker uses.
            # A phase-only lookup here would let the hook advance past a checkpoint
            # that the checker itself refuses.
            try:
                require_post_push_clearance(
                    store, prior_sha, prior_sha, ref=prior_ref, record=prior_from_git
                )
            except Refusal as refusal:
                refusals.append(f"push refused: the checkpoint before this one. {refusal}")

    for sha in shas:
        if not is_commit(sha):
            refusals.append(f"push refused for {sha}: no such commit in this repository")
            continue
        try:
            require_clear(store, sha)
        except Refusal as refusal:
            refusals.append(str(refusal))
    return refusals


def hook_mode_refusals(
    args: argparse.Namespace, records: list[tuple[str, str, str, str]]
) -> list[str]:
    """Every refusal for the refs git is about to push, from the raw records.

    The records here are the ones git wrote: nothing was split, rebuilt or
    normalised in shell, so a malformed line is a refusal rather than a silent
    skip, and a repeated space cannot turn three fields into four.

    What is checked per ref: the verdict record for the exact commit, the rule
    that main is never deleted, and the checkpoint rule. The freeze and the main
    path scope are not read here (see the module docstring).
    """
    refusals: list[str] = []
    for _local_ref, local_sha, remote_ref, remote_sha in records:
        if local_sha == ZERO_SHA:
            if remote_ref == "refs/heads/main":
                refusals.append(f"push refused: {remote_ref} may not be deleted")
                continue
            # Deleting a branch must not drop a checkpoint that has not cleared its
            # own post-push review. Otherwise delete-and-recreate bypasses it: the
            # recreated ref arrives with an all-zero remote SHA, which is no
            # checkpoint at all, and the review the old tip owed is never asked for.
            if remote_sha and remote_sha != ZERO_SHA:
                try:
                    require_post_push_clearance(args.store, remote_sha, remote_sha, ref=remote_ref)
                except Refusal as refusal:
                    refusals.append(
                        f"push refused: deleting {remote_ref} would drop a checkpoint whose "
                        f"post-push review has not cleared. {refusal}"
                    )
            continue
        refusals.extend(
            check(
                args.store,
                [local_sha],
                [],
                None if remote_sha == ZERO_SHA else remote_sha,
                True,
                remote_ref,
            )
        )
    return refusals


def main(argv: list[str] | None = None, stdin_lines: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=str(STORE_DEFAULT), type=Path)
    parser.add_argument("--sha", action="append", default=None)
    parser.add_argument(
        "--prior-sha",
        default=None,
        help="the SHA this ref is replacing, which must have cleared its post-push review",
    )
    parser.add_argument(
        "--hook-mode",
        action="store_true",
        help="read raw pre-push stdin and check every ref in it, as git supplied it",
    )
    args = parser.parse_args(argv)

    deletions: list[str] = []
    if args.hook_mode:
        raw = "".join(stdin_lines) if stdin_lines is not None else sys.stdin.read()
        try:
            records = parse_hook_stdin(raw)
        except Refusal as refusal:
            print(str(refusal), file=sys.stderr)
            return 1
        refusals = hook_mode_refusals(args, records)
        if refusals:
            for refusal in refusals:
                print(refusal, file=sys.stderr)
            print(
                "\nthe push is refused. record the verdicts for the exact commit, then push again.",
                file=sys.stderr,
            )
            return 1
        print(f"{len(records)} ref(s) checked: verdicts, main deletion and the checkpoint")
        return 0

    if args.sha:
        shas = list(dict.fromkeys(args.sha))
    else:
        text = "\n".join(stdin_lines) if stdin_lines is not None else sys.stdin.read()
        if not text.strip():
            print("no commit to check: pass --sha or run as a pre-push hook", file=sys.stderr)
            return 1
        try:
            records = parse_hook_stdin(text)
        except Refusal as refusal:
            print(str(refusal), file=sys.stderr)
            return 1
        # The same per-ref reading the hook uses, because a record's fourth field
        # is the destination's own SHA: dropping it would approve an advancing ref
        # with no checkpoint check at all.
        refusals = hook_mode_refusals(args, records)
        if refusals:
            for refusal in refusals:
                print(refusal, file=sys.stderr)
            print(
                "\nthe push is refused. record the verdicts for the exact commit, then push again.",
                file=sys.stderr,
            )
            return 1
        print(f"{len(records)} ref(s) checked: verdicts, main deletion and the checkpoint")
        return 0

    # A prior SHA typed into this CLI is not evidence from git, so this path may
    # read an observation but never create one.
    refusals = check(args.store, shas, deletions, args.prior_sha, False)
    if refusals:
        for refusal in refusals:
            print(refusal, file=sys.stderr)
        print(
            "\nthe push is refused. record the verdicts for the exact commit, then push again.",
            file=sys.stderr,
        )
        return 1
    print(
        f"{len(shas)} commit(s) carry a CLEAR verdict from the reviewers: "
        + ", ".join(REVIEWERS.values())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
