"""Refuse to continue until the pushed commit carries its own review.

The owner's rule is both halves: "first we review then push and another review
happens kn the pushed code". A pre-push verdict authorises a push; it says
nothing about the commit that landed. This reads the remote's own answer for the
branch and refuses unless that exact SHA carries a CLEAR `post_push` verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datetime import UTC, datetime

from scripts.review_verdicts import (
    STORE_DEFAULT,
    Refusal,
    instant,
    load,
    require_clear_after,
    save,
)

# A destination git accepts without a remote name: an SSH short form, an absolute
# or relative path, or anything with a scheme.
SCP_STYLE = re.compile(r"^[^/@\s]+@[^/:\s]+:")
DESTINATION_LABEL = "the push destination"


def scrub(text: str) -> str:
    """Strip anything credential-shaped out of text that is about to be printed.

    A push URL can carry a token, either as userinfo - the shape
    `https://x-access-token:<token>@host/...` - or as a query parameter such as
    `api_key`, `sig` or `private_token`. Git quotes the URL it failed on in its own
    stderr. This file lives in a public repository, so a diagnostic that repeats a
    URL repeats a secret into a log. Diagnostics name the remote and the ref; the
    URL itself never reaches a message.
    """
    text = re.sub(r"(?i)\b([a-z][a-z0-9+.\-]*://)[^/@\s]+@", r"\1***@", text)
    return re.sub(
        r"(?i)([?&][a-z0-9_\-]*(?:token|key|secret|sig|signature|password|credential)"
        r"[a-z0-9_\-]*=)[^&\s]+",
        r"\1***",
        text,
    )


def is_literal_destination(spec: str) -> bool:
    """True when git would take this as a destination rather than a remote name."""
    return bool(
        "://" in spec
        or spec.startswith(("/", ".", "~"))
        or SCP_STYLE.match(spec)
        or "/" in spec
        or spec.endswith(".git")
    )


def label(spec: str) -> str:
    """How a destination is named in a message: a remote name, never a literal URL."""
    return DESTINATION_LABEL if is_literal_destination(spec) else spec


def _push_instead_of(spec: str, repo: str | None) -> str:
    """Apply git's own `url.<base>.pushInsteadOf` rewriting to a literal destination.

    `git push <url>` rewrites the URL through `pushInsteadOf`; `git ls-remote <url>`
    does not. Reading the literal therefore reads a different repository from the
    one the push writes whenever a rewrite is configured. Git's rule is the longest
    matching prefix, so that is what this applies.
    """
    result = subprocess.run(
        ["git", "config", "--get-regexp", r"^url\..*\.pushinsteadof$"],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo,
    )
    if result.returncode != 0:
        return spec
    best_prefix = ""
    best_base = ""
    for line in result.stdout.split("\n"):
        if not line.strip():
            continue
        key, _, value = line.partition(" ")
        base = key[len("url.") : -len(".pushinsteadof")]
        if spec.startswith(value) and len(value) > len(best_prefix):
            best_prefix = value
            best_base = base
    if not best_prefix:
        return spec
    return best_base + spec[len(best_prefix) :]


def _resolved_push_urls(spec: str, repo: str | None) -> list[str]:
    if is_literal_destination(spec):
        # The literal is already a destination; only the rewrite rule can change
        # which repository it names.
        rewritten = _push_instead_of(spec, repo)
        return [rewritten] if rewritten else []
    result = subprocess.run(
        ["git", "remote", "get-url", "--push", "--all", spec],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo,
    )
    if result.returncode != 0:
        raise Refusal(
            f"cannot resolve the push destination {label(spec)!r}: {scrub(result.stderr.strip())}"
        )
    return [line for line in result.stdout.split("\n") if line.strip()]


def push_destination(spec: str, repo: str | None = None) -> str:
    """The URL or path a push to `spec` actually lands on.

    A named remote can have a fetch URL and a push URL that differ, and a literal
    URL can be rewritten by `pushInsteadOf`. Reading either the fetch URL or the
    unrewritten literal would let the gate verify a repository the push never
    touched, so the push destination is resolved explicitly and an ambiguous one is
    refused.
    """
    urls = _resolved_push_urls(spec, repo)
    if not urls:
        raise Refusal(f"cannot resolve the push destination {label(spec)!r}")
    if len(urls) > 1:
        raise Refusal(
            f"{label(spec)!r} has {len(urls)} push URLs, so the destination is ambiguous; "
            "the URLs are not printed here because one of them may carry a token"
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
            f"cannot read the destination of {label(remote)!r} for {branch}: "
            f"{scrub(result.stderr.strip())}"
        )
    # Split on LF only: str.splitlines() also splits on U+2028 and friends, which
    # git permits in ref names, so a valid ref would be cut into fragments and
    # reported missing.
    for line in result.stdout.split("\n"):
        parts = line.split("\t")
        if len(parts) == 2 and parts[1] == ref:
            return parts[0]
    return None


def _destination_digest(destination: str | None) -> str:
    """A stable name for a destination that does not carry its URL.

    The store is a tracked file, and a push URL can carry a token in its userinfo
    or its query. The identity has to survive the difference between two
    destinations without the URL itself reaching a file that gets committed, so the
    digest is what is stored and what the key is built from.
    """
    if not destination:
        return ""
    return hashlib.sha256(destination.encode("utf-8")).hexdigest()


def _observation_key(sha: str, ref: str | None, destination: str | None) -> str:
    """The identity of one push: where it landed, which ref, which commit.

    Keying on the SHA alone let a clearance earned on one ref or one repository be
    reused at another: a commit that cleared on the review branch could pass on
    main the moment it was pushed there, on verdicts that predate that push.
    """
    return "\n".join([_destination_digest(destination), ref or "", sha])


def confirmation(
    store: Path,
    sha: str,
    tip: str,
    *,
    ref: str | None = None,
    destination: str | None = None,
    record: bool = True,
) -> dict[str, object]:
    """When this exact tip was first observed as pushed, recorded once.

    A `post_push` verdict is only evidence if it was given after the commit was
    already on the remote. The phase label alone cannot show that, because the
    store accepts a post_push row while the commit is still local. So the moment
    of observation is recorded here, the first time the remote is seen holding
    the tip, and only verdicts recorded at or after that moment count.
    """
    key = _observation_key(sha, ref, destination)
    data = load(store)
    confirmations = data.setdefault("push_confirmations", {})
    if not isinstance(confirmations, dict):
        raise Refusal(f"{store}: push_confirmations is not an object")
    existing = confirmations.get(key)
    if isinstance(existing, dict) and existing.get("tip") == tip:
        return existing
    if not record:
        # A caller that has not read the remote must not be able to manufacture
        # the observation its own clearance is measured against. A prior SHA typed
        # into a CLI is a claim, not evidence that the commit ever landed, and an
        # observation made from it would let post-push verdicts recorded while the
        # commit was still local count as reviews of a push that had not happened.
        raise Refusal(
            f"no observation of {sha} at {ref or 'this ref'} with tip {tip}: this tip has not "
            "been seen landing there, so a post-push review cannot be shown to follow its push"
        )
    row = {
        "sha": sha,
        "ref": ref,
        "destination_sha256": _destination_digest(destination) or None,
        "tip": tip,
        "observed_at": datetime.now(UTC).isoformat(timespec="microseconds"),
    }
    confirmations[key] = row
    save(store, data)
    return row


def require_post_push_clearance(
    store: Path,
    sha: str,
    tip: str,
    *,
    ref: str | None = None,
    destination: str | None = None,
    record: bool = True,
) -> None:
    """The one post-push test both enforcement paths use.

    `tip` is the SHA the remote holds for this commit. The observation is
    recorded once, the first time that tip is seen at this destination and ref,
    and only verdicts recorded after it count. An absent observation therefore
    refuses: a review cannot be shown to have happened after a push nobody saw.
    """
    row = confirmation(store, sha, tip, ref=ref, destination=destination, record=record)
    observed_at = row.get("observed_at")
    if not isinstance(observed_at, str) or not observed_at.strip():
        # A row without its moment cannot be compared against, and letting the
        # comparison fail as a KeyError would be a crash rather than a refusal.
        raise Refusal(
            f"{store}: the observation of {sha} carries no observed_at, so its post-push "
            "review cannot be ordered against the push"
        )
    instant(observed_at, where=f"{store}: the observation of {sha}")
    require_clear_after(store, sha, "post_push", observed_at)


def check(store: Path, sha: str, remote: str, branch: str) -> None:
    destination = push_destination(remote)
    ref = f"refs/heads/{branch}"
    tip = remote_tip(remote, branch)
    if tip is None:
        raise Refusal(f"{label(remote)} has no branch {branch}, so {sha} never landed there")
    if tip != sha:
        raise Refusal(
            f"review would attach to the wrong commit: {label(remote)} has {tip} on {branch}, "
            f"not {sha}"
        )
    require_post_push_clearance(store, sha, tip, ref=ref, destination=destination)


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
