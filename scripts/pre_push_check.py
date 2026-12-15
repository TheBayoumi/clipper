"""Refuse a push whose commit carries no CLEAR verdict from the reviewers.

Stage 7's second shape, and a wrapper on purpose: the verdict record decides
whether a commit may move; this refuses the push when it may not and names the
reviewer that is missing.

As a pre-push hook git feeds it one line per ref, `<local ref> <local sha>
<remote ref> <remote sha>`. The SHA checked is the one git says it is about to
push, never `HEAD`: those are the same commit only when the tree is clean and the
push is a plain fast-forward. A deletion-only push is allowed, because removing a
ref puts no unreviewed code anywhere - but it still passes the freeze and may
never delete main.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.post_push_check import remote_tip  # noqa: E402
from scripts.review_freeze import FREEZE_DEFAULT, require_not_frozen  # noqa: E402
from scripts.review_freeze import Refusal as FreezeRefusal  # noqa: E402
from scripts.review_verdicts import (  # noqa: E402
    REVIEWERS,
    STORE_DEFAULT,
    Refusal,
    missing,
    require_clear,
)

ZERO_SHA = "0" * 40


def deletions_from_hook_stdin(lines: list[str]) -> list[str]:
    """Remote refs this push would delete, in order."""
    out: list[str] = []
    for line in lines:
        parts = line.split()
        if len(parts) < 4:
            continue
        if parts[1] == ZERO_SHA and parts[2] not in out:
            out.append(parts[2])
    return out


def shas_from_hook_stdin(lines: list[str]) -> list[str]:
    """The local SHAs a hook invocation would push, in order, deduplicated."""
    out: list[str] = []
    for line in lines:
        parts = line.split()
        if len(parts) < 4:
            continue
        local_sha = parts[1]
        if local_sha == ZERO_SHA:
            continue
        if local_sha not in out:
            out.append(local_sha)
    return out


def is_commit(sha: str) -> bool:
    result = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def check(
    store: Path,
    shas: list[str],
    freeze: Path | None = None,
    branch: str | None = None,
    deletions: list[str] | None = None,
    prior: tuple[str, str] | None = None,
) -> list[str]:
    """Refusal texts for every commit that may not move; empty means allowed."""
    refusals: list[str] = []

    # The freeze comes first and covers deletions too: a frozen branch does not
    # move, and removing a ref is a move.
    if freeze is not None:
        try:
            require_not_frozen(freeze, branch)
        except FreezeRefusal as refusal:
            return [str(refusal)]

    # Main is never deleted, by anyone, with or without verdicts.
    for ref in deletions or []:
        if ref == "refs/heads/main":
            refusals.append(f"push refused: {ref} may not be deleted")

    # A new push may not overtake the post-push review of the checkpoint before it.
    if prior is not None:
        remote, prior_branch = prior
        try:
            tip = remote_tip(remote, prior_branch)
        except Exception as refusal:  # noqa: BLE001 - a refusal either way
            refusals.append(str(refusal))
            tip = None
        if tip and tip not in shas:
            absent = missing(store, tip, phase="post_push")
            if absent:
                refusals.append(
                    f"push refused: the checkpoint before this one ({tip}) has no CLEAR "
                    "post_push verdict from " + str(len(absent)) + " reviewer(s): "
                    + ", ".join(REVIEWERS[r] for r in absent)
                )

    for sha in shas:
        if not is_commit(sha):
            refusals.append(f"push refused for {sha}: no such commit in this repository")
            continue
        try:
            require_clear(store, sha)
        except Refusal as refusal:
            refusals.append(str(refusal))
    return refusals


def main(argv: list[str] | None = None, stdin_lines: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=str(STORE_DEFAULT), type=Path)
    parser.add_argument("--sha", action="append", default=None)
    parser.add_argument("--freeze", default=str(FREEZE_DEFAULT), type=Path)
    parser.add_argument("--branch", default=None)
    parser.add_argument(
        "--prior",
        default=None,
        help="REMOTE:BRANCH whose current tip must have cleared its post-push review",
    )
    args = parser.parse_args(argv)

    deletions: list[str] = []
    if args.sha:
        shas = list(dict.fromkeys(args.sha))
    else:
        lines = stdin_lines if stdin_lines is not None else sys.stdin.read().splitlines()
        if not lines:
            print("no commit to check: pass --sha or run as a pre-push hook", file=sys.stderr)
            return 1
        shas = shas_from_hook_stdin(lines)
        deletions = deletions_from_hook_stdin(lines)
        if not shas:
            # A deletion-only push still passes the freeze and the main rule.
            refusals = check(args.store, [], args.freeze, args.branch, deletions, None)
            if refusals:
                for refusal in refusals:
                    print(refusal, file=sys.stderr)
                return 1
            print("nothing to check: every ref in this push is a deletion")
            return 0

    prior = None
    if args.prior:
        remote, _, prior_branch = args.prior.partition(":")
        prior = (remote, prior_branch)
    refusals = check(args.store, shas, args.freeze, args.branch, deletions, prior)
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
