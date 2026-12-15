"""Hold the branch still while an overall review reads it.

NOT ENFORCED IN THE PUSH GATE, from 15 December 2026. The pre-push hook no longer
calls this module: `scripts/pre_push_check.py` does not import it, and the
`--freeze` argument is gone, so an open freeze does not stop a push through the
gate. The module, its CLI and its tests are kept because it is the next stage's
work, not because it guards anything today. Read the absence as a gap, not as
coverage.

From the owner's words on 12 December: "Dont change the normal gate, for this
open code review one treat as overall as we need to freeze". A freeze is a state,
not a habit: while one is open the pre-push check refuses every push and says
when the freeze opened and why.

The same file answers the other half of that instruction: an overall review reads
the whole branch, so `base` prints the commit the branch forked from.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

FREEZE_DEFAULT = Path("docs/review-freeze.json")


class Refusal(Exception):
    """A refusal that names what is missing."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def load(path: Path) -> dict[str, object] | None:
    """The recorded freeze, or None when no freeze file exists at all.

    A file that exists but cannot be read as a freeze is an error, never an
    absence: treating null or a missing `open` as "no freeze" would let a push
    through on an indeterminate state.
    """
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise Refusal(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(state, dict):
        raise Refusal(f"{path} does not hold a freeze object")
    if not isinstance(state.get("open"), bool):
        raise Refusal(f"{path} has no boolean 'open' field, so its state is indeterminate")
    return state


def current_branch() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "*"


def open_freeze(path: Path, reason: str, branch: str | None = None) -> dict[str, object]:
    if not reason.strip():
        raise Refusal("a freeze needs a reason: what overall review is reading the branch")
    existing = load(path)
    if existing is not None and existing.get("open"):
        raise Refusal(
            f"{path} already holds an open freeze on {existing.get('branch')} since "
            f"{existing.get('opened_at')} - {existing.get('reason')}. "
            "close it before opening another."
        )
    state = {
        "open": True,
        "reason": reason,
        "branch": branch or current_branch(),
        "opened_at": _now(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    return state


def close_freeze(path: Path, note: str) -> dict[str, object]:
    state = load(path)
    if state is None:
        raise Refusal(f"no freeze is open at {path}")
    if not state.get("open"):
        raise Refusal(
            f"{path} was already closed at {state.get('closed_at')} - {state.get('closed_because')}"
        )
    state["open"] = False
    state["closed_at"] = _now()
    state["closed_because"] = note
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    return state


def require_not_frozen(path: Path, branch: str | None = None) -> None:
    """Refuse while a freeze covering this branch is open, whoever is pushing."""
    state = load(path)
    if state is None or not state.get("open"):
        return
    covered = str(state.get("branch", "*"))
    if branch is not None and covered not in ("*", branch):
        return
    raise Refusal(
        f"push refused: {covered} is frozen since {state.get('opened_at')} for an overall "
        f"review - {state.get('reason')}. close the freeze when that review finishes."
    )


def branch_base(base: str = "origin/main") -> str:
    """The commit the branch forked from, which is the range an overall review reads."""
    result = subprocess.run(
        ["git", "merge-base", base, "HEAD"], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise Refusal(f"cannot find the merge base with {base}: {result.stderr.strip()}")
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", default=str(FREEZE_DEFAULT), type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    op = sub.add_parser("open", help="freeze the branch for an overall review")
    op.add_argument("--reason", required=True)
    op.add_argument("--branch", default=None, help="the branch this freeze covers; default is HEAD")
    cl = sub.add_parser("close", help="close the freeze")
    cl.add_argument("--note", required=True)
    sub.add_parser("status", help="print the freeze state")
    bp = sub.add_parser("base", help="print the commit an overall review should read from")
    bp.add_argument("--base", default="origin/main")

    args = parser.parse_args(argv)
    try:
        if args.command == "open":
            state = open_freeze(args.path, args.reason, args.branch)
            print(f"frozen {state['branch']} since {state['opened_at']}: {state['reason']}")
            return 0
        if args.command == "close":
            state = close_freeze(args.path, args.note)
            print(f"freeze closed at {state['closed_at']}")
            return 0
        if args.command == "status":
            state = load(args.path)
            if state is None:
                print("no freeze has been recorded")
            else:
                print(json.dumps(state, indent=2, sort_keys=True))
            return 0
        print(branch_base(args.base))
        return 0
    except Refusal as refusal:
        print(str(refusal), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
