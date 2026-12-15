"""Refuse to continue until the pushed commit carries its own review.

The owner's rule is both halves: "first we review then push and another review
happens kn the pushed code". A pre-push verdict authorises a push; it says
nothing about the commit that landed. This reads the remote's own answer for the
branch and refuses unless that exact SHA carries a CLEAR `post_push` verdict.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.review_verdicts import (  # noqa: E402
    STORE_DEFAULT,
    Refusal,
    require_clear,
)


def remote_tip(remote: str, branch: str) -> str | None:
    """The SHA the remote reports for `refs/heads/<branch>`, or None if absent."""
    result = subprocess.run(
        ["git", "ls-remote", remote, f"refs/heads/{branch}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise Refusal(f"cannot read {remote} for {branch}: {result.stderr.strip()}")
    line = result.stdout.strip()
    if not line:
        return None
    return line.split()[0]


def check(store: Path, sha: str, remote: str, branch: str) -> None:
    tip = remote_tip(remote, branch)
    if tip is None:
        raise Refusal(f"{remote} has no branch {branch}, so {sha} never landed there")
    if tip != sha:
        raise Refusal(
            f"review would attach to the wrong commit: {remote} has {tip} on {branch}, not {sha}"
        )
    require_clear(store, sha, phase="post_push")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=str(STORE_DEFAULT), type=Path)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--branch", default="review/unified-tts-cleanup")
    args = parser.parse_args(argv)

    try:
        check(args.store, args.sha, args.remote, args.branch)
    except Refusal as refusal:
        print(str(refusal), file=sys.stderr)
        print("\ncontinuing is refused until the pushed commit clears on its own.", file=sys.stderr)
        return 1
    print(f"{args.sha} is the tip of {args.branch} and cleared its post-push review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
