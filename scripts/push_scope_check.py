"""A push to main may carry the authorisation workflow and nothing else.

NOT ENFORCED IN THE PUSH GATE, from 15 December 2026. The pre-push hook no longer
calls this module: `scripts/pre_push_check.py` does not import it, so a push to
main is not path-checked by the gate. The module, its CLI and its tests are kept
because it is the next stage's work, not because it guards anything today. Read
the absence as a gap, not as coverage.

The owner's rule: main stays out of scope except for the workflow file. This
refuses everything else by path. It compares trees, not commits, so a merge that
carries other files is refused even though the merge commit changes nothing, and
rename detection is off, so a rename arrives as a delete plus an add.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

DEFAULT_ALLOWED: tuple[str, ...] = (".github/workflows/production-authorisation.yml",)


class Refusal(Exception):
    """A refusal that names what is out of scope."""


def _git(repo: str | None, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False, cwd=repo)


def _git_bytes(repo: str | None, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], capture_output=True, check=False, cwd=repo)


def changed_paths(base: str, sha: str, repo: str | None = None) -> list[str]:
    # NUL-delimited, so a path that is entirely whitespace is a path and not a
    # blank line. Filtering on strip() would silently drop it from the scope
    # decision, which is a path nobody checked.
    # --no-replace-objects: `git diff` honours replacement refs while a push
    # transfers the original objects, so a local replacement could hide an
    # unrelated change behind a workflow-only diff. --ignore-submodules=none
    # keeps changed gitlinks visible when a local setting would drop them.
    result = _git_bytes(
        repo,
        "--no-replace-objects",
        "diff",
        "--name-only",
        "--no-renames",
        "--ignore-submodules=none",
        "-z",
        base,
        sha,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", "replace").strip()
        raise Refusal(f"cannot read the range {base}..{sha}: {stderr}")
    return [os.fsdecode(part) for part in result.stdout.split(b"\0") if part]


def check(
    sha: str,
    branch: str,
    base: str | None,
    allowed: tuple[str, ...],
    repo: str | None = None,
) -> None:
    if branch != "main":
        return
    if not base:
        raise Refusal(
            "push refused: main has no readable base here, so the scope of this push "
            "cannot be established"
        )
    paths = changed_paths(base, sha, repo)
    outside = [path for path in paths if path not in allowed]
    if outside:
        raise Refusal(
            "push refused: a push to main may carry only "
            + ", ".join(allowed)
            + f", and this one carries {len(outside)} other path(s): "
            + ", ".join(outside[:20])
            + (" ..." if len(outside) > 20 else "")
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--base", default=None, help="the remote main this push builds on")
    parser.add_argument("--allow", action="append", default=None)
    parser.add_argument("--repo", default=None, help="the repository to read; default is the cwd")
    args = parser.parse_args(argv)
    allowed = tuple(args.allow) if args.allow else DEFAULT_ALLOWED
    try:
        check(args.sha, args.branch, args.base, allowed, args.repo)
    except Refusal as refusal:
        print(str(refusal), file=sys.stderr)
        return 1
    if args.branch != "main":
        print(f"{args.branch} is not main, so the main scope check does not apply")
        return 0
    print(f"{args.sha} carries only {', '.join(allowed)} for main")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
