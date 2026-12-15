"""Refuse to continue until the pushed commit carries its own review.

The owner's rule is both halves: "first we review then push and another review
happens kn the pushed code". A pre-push verdict authorises a push; it says
nothing about the commit that landed. This reads the remote's own answer for the
branch and refuses unless that exact SHA carries a CLEAR `post_push` verdict.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datetime import UTC, datetime

from scripts.review_verdicts import (
    STORE_DEFAULT,
    Refusal,
    load,
    require_clear_after,
    save,
)


def scrub(text: str) -> str:
    """Strip anything credential-shaped out of text that is about to be printed.

    A push URL can carry a token - `https://x-access-token:<token>@host/...` is
    the usual shape - and git quotes the URL it failed on in its own stderr. This
    file lives in a public repository, so a diagnostic that repeats a URL repeats
    a secret into a log. Diagnostics name the remote and the ref; the URL never
    reaches a message.
    """
    text = re.sub(r"(?i)\b([a-z][a-z0-9+.\-]*://)[^/@\s]+@", r"\1***@", text)
    return re.sub(
        r"(?i)([?&](?:token|access_token|private_token|auth|password)=)[^&\s]+", r"\1***", text
    )


def push_destination(remote: str, repo: str | None = None) -> str:
    """The URL or path a push to `remote` actually lands on.

    A named remote can have a fetch URL and a push URL that differ. Reading the
    fetch URL would let the gate verify a repository the push never touched, so
    the push URL is resolved explicitly and an ambiguous one is refused.
    """
    if "://" in remote or remote.startswith("/") or remote.startswith("."):
        return remote
    result = subprocess.run(
        ["git", "remote", "get-url", "--push", "--all", remote],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo,
    )
    urls = [line for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or not urls:
        raise Refusal(
            f"cannot resolve the push URL of remote {scrub(remote)!r}: "
            f"{scrub(result.stderr.strip())}"
        )
    if len(urls) > 1:
        raise Refusal(
            f"remote {scrub(remote)!r} has {len(urls)} push URLs, so the destination is "
            "ambiguous; the URLs are not printed here because one of them may carry a token"
        )
    return urls[0]


def remote_tip(remote: str, branch: str, repo: str | None = None) -> str | None:
    """The SHA the destination reports for exactly `refs/heads/<branch>`."""
    destination = push_destination(remote, repo)
    ref = f"refs/heads/{branch}"
    result = subprocess.run(
        ["git", "ls-remote", destination, ref],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo,
    )
    if result.returncode != 0:
        raise Refusal(
            f"cannot read the destination of remote {scrub(remote)!r} for {branch}: "
            f"{scrub(result.stderr.strip())}"
        )
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 2 and parts[1] == ref:
            return parts[0]
    return None


def confirmation(store: Path, sha: str, tip: str, *, record: bool = True) -> dict[str, object]:
    """When this exact tip was first observed as pushed, recorded once.

    A `post_push` verdict is only evidence if it was given after the commit was
    already on the remote. The phase label alone cannot show that, because the
    store accepts a post_push row while the commit is still local. So the moment
    of observation is recorded here, the first time the remote is seen holding
    the tip, and only verdicts recorded at or after that moment count.
    """
    data = load(store)
    confirmations = data.setdefault("push_confirmations", {})
    if not isinstance(confirmations, dict):
        raise Refusal(f"{store}: push_confirmations is not an object")
    existing = confirmations.get(sha)
    if isinstance(existing, dict) and existing.get("tip") == tip:
        return existing
    if not record:
        # A caller that has not read the remote must not be able to manufacture
        # the observation its own clearance is measured against. A prior SHA typed
        # into a CLI is a claim, not evidence that the commit ever landed, and an
        # observation made from it would let post-push verdicts recorded while the
        # commit was still local count as reviews of a push that had not happened.
        raise Refusal(
            f"no observation of {sha} with tip {tip}: this tip has not been seen landing on "
            "any remote, so a post-push review cannot be shown to follow its push"
        )
    row = {
        "tip": tip,
        "observed_at": datetime.now(UTC).isoformat(timespec="microseconds"),
    }
    confirmations[sha] = row
    save(store, data)
    return row


def require_post_push_clearance(store: Path, sha: str, tip: str, *, record: bool = True) -> None:
    """The one post-push test both enforcement paths use.

    `tip` is the SHA the remote holds for this commit. The observation is
    recorded once, the first time that tip is seen, and only verdicts recorded
    after it count. An absent observation therefore refuses: a review cannot be
    shown to have happened after a push nobody saw.
    """
    row = confirmation(store, sha, tip, record=record)
    require_clear_after(store, sha, "post_push", str(row["observed_at"]))


def check(store: Path, sha: str, remote: str, branch: str) -> None:
    tip = remote_tip(remote, branch)
    if tip is None:
        raise Refusal(f"{scrub(remote)} has no branch {branch}, so {sha} never landed there")
    if tip != sha:
        raise Refusal(
            f"review would attach to the wrong commit: {scrub(remote)} has {tip} on {branch}, "
            f"not {sha}"
        )
    require_post_push_clearance(store, sha, tip)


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
