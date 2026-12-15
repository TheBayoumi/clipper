"""Record review verdicts per commit, and refuse a push that lacks one.

The owner's rule, 11 December 2026: "We need it to be both, first we review then
push and another review happens kn the pushed code."

The reviewer set is two, hardcoded at his instruction: open-code-review and
ChatGPT web. His words, 15 December 2026, message
phonemsg-01M9W3ZMZ8S6HMNSR4EM6XJZZW: "So update the hardcoded rule for 2
reviewer instead of 3, and no exceptions". Codex is no longer in the required
set. Two reviewers is a smaller set, not a weaker gate: both verdicts, on the
exact pushed SHA, in both phases, with the no-overtaking rule unchanged.

From 15 December 2026 the push gate is this record plus
`scripts/pre_push_check.py`, and nothing else: the freeze
(`scripts/review_freeze.py`) and the main path scope
(`scripts/push_scope_check.py`) are no longer enforced by it. Both are kept for
the next stage. docs/stage7-review-gate.md carries the decision.

A verdict is stored against the full 40-character commit SHA. An abbreviated SHA
is refused: the owner's objection was that no verdict pointed at a commit that
still existed, and a prefix is exactly how that happens.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STORE_DEFAULT = Path("docs/review-verdicts.json")

# Two, hardcoded at his instruction - "update the hardcoded rule for 2 reviewer
# instead of 3, and no exceptions", phonemsg-01M9W3ZMZ8S6HMNSR4EM6XJZZW.
REVIEWERS: dict[str, str] = {
    "chatgpt_web": "ChatGPT web",
    "open_code_review": "open-code-review",
}

VERDICTS = ("CLEAR", "NOT CLEAR")

PHASES = ("pre_push", "post_push")

SHA_RE = re.compile(r"[0-9a-f]{40}")

# The one key in the store that is not a commit entry. It holds the moments a
# pushed tip was first observed, and it is read by post_push_check, not by the
# verdict lookup.
CONFIRMATIONS_KEY = "push_confirmations"


class Refusal(Exception):
    """A refusal that names what is missing."""


def instant(value: object, *, where: str) -> datetime:
    """One stored timestamp, read as an instant on a real timeline.

    The store is a JSON file a person can edit, which is exactly the store this
    gate has to survive. A missing timestamp becomes the string "None", and
    "None" sorts after every ISO date, so an unvalidated comparison treats a row
    with no time at all as the freshest one in the file. A timestamp with no UTC
    offset is refused for the same reason: it would be compared as though its
    offset were zero, and 10:00+02:00 would look later than 09:00+00:00 when it
    is an hour earlier.
    """
    if not isinstance(value, str) or not value.strip():
        raise Refusal(f"{where}: recorded_at is missing, so its instant is unknown")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise Refusal(f"{where}: recorded_at {value!r} is not an ISO 8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise Refusal(f"{where}: recorded_at {value!r} carries no UTC offset")
    return parsed


def load(store: Path) -> dict[str, Any]:
    if not store.exists():
        return {}
    try:
        data = json.loads(store.read_text())
    except json.JSONDecodeError as exc:
        raise Refusal(f"{store} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise Refusal(f"{store} is not a JSON object keyed by commit SHA")
    for sha, entry in data.items():
        if sha == CONFIRMATIONS_KEY:
            continue
        # Full SHA validation, both halves: the key is a full 40-character SHA,
        # and the entry agrees with the key it is filed under. Both gates look an
        # entry up by its key, so an entry whose own sha names a different commit
        # would credit the wrong commit with the other one's verdicts.
        if not SHA_RE.fullmatch(sha):
            raise Refusal(
                f"{store}: {sha!r} is not a full 40-character commit SHA, so no verdict "
                "can be filed under it"
            )
        if not isinstance(entry, dict):
            raise Refusal(f"{store}: entry {sha} is not an object")
        filed_as = entry.get("sha")
        if not isinstance(filed_as, str) or not SHA_RE.fullmatch(filed_as):
            raise Refusal(f"{store}: entry {sha} does not carry its own full commit SHA")
        if filed_as != sha:
            raise Refusal(
                f"{store}: entry {sha} claims to be commit {filed_as}; a verdict belongs to "
                "the commit it is filed under, and both gates look the entry up by its key"
            )
        verdicts = entry.get("verdicts")
        if verdicts is None:
            # An absent or null verdicts field is an empty history, not a reason
            # to crash: record() writes into it and both checks read from it, and
            # a KeyError or AttributeError is not a refusal.
            verdicts = {}
            entry["verdicts"] = verdicts
        if not isinstance(verdicts, dict):
            raise Refusal(f"{store}: entry {sha} has a non-object verdicts field")
        for reviewer, history in verdicts.items():
            if not isinstance(history, list):
                raise Refusal(f"{store}: {sha}/{reviewer} history is not a list")
            for row in history:
                if not isinstance(row, dict):
                    raise Refusal(f"{store}: {sha}/{reviewer} has a non-object row")
                if "verdict" not in row:
                    raise Refusal(f"{store}: {sha}/{reviewer} has a row with no verdict")
                source = row.get("source")
                if not isinstance(source, str) or not source.strip():
                    # record() refuses a verdict with no provenance; a hand-edited
                    # row must not be able to count without it.
                    raise Refusal(f"{store}: {sha}/{reviewer} has a row with no review source")
                if row["verdict"] not in VERDICTS:
                    raise Refusal(f"{store}: {sha}/{reviewer} has verdict {row['verdict']!r}")
                # F08: a row with no phase, or an unknown one, belongs to no gate.
                if row.get("phase") not in PHASES:
                    raise Refusal(
                        f"{store}: {sha}/{reviewer} has a row whose phase is "
                        f"{row.get('phase')!r}, which is not one of {', '.join(PHASES)}"
                    )
                instant(row.get("recorded_at"), where=f"{store}: {sha}/{reviewer} row")
    return data


def save(store: Path, data: dict[str, Any]) -> None:
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def record(
    store: Path,
    sha: str,
    reviewer: str,
    verdict: str,
    source: str,
    model: str | None = None,
    effort: str | None = None,
    phase: str = "pre_push",
) -> dict[str, Any]:
    if not SHA_RE.fullmatch(sha):
        raise Refusal(f"{sha!r} is not a full 40-character commit SHA")
    if reviewer not in REVIEWERS:
        raise Refusal(
            f"{reviewer!r} is not one of the required reviewers: "
            + ", ".join(f"{k} ({v})" for k, v in REVIEWERS.items())
        )
    if verdict not in VERDICTS:
        raise Refusal(f"verdict {verdict!r} is not one of {', '.join(VERDICTS)}")
    if phase not in PHASES:
        raise Refusal(f"phase {phase!r} is not one of {', '.join(PHASES)}")
    if not source.strip():
        raise Refusal("a verdict needs a source: the thread, run or review it came from")

    data = load(store)
    entry = data.setdefault(sha, {"sha": sha, "verdicts": {}})
    history = entry["verdicts"].setdefault(reviewer, [])
    record_row: dict[str, Any] = {
        "phase": phase,
        "verdict": verdict,
        "source": source,
        "recorded_at": datetime.now(UTC).isoformat(timespec="microseconds"),
    }
    if model:
        record_row["model"] = model
    if effort:
        record_row["effort"] = effort
    history.append(record_row)
    save(store, data)
    return record_row


def missing(store: Path, sha: str, phase: str = "pre_push") -> list[str]:
    """Reviewers with no CLEAR verdict in this phase for this exact commit."""
    if not SHA_RE.fullmatch(sha):
        raise Refusal(f"{sha!r} is not a full 40-character commit SHA")
    data = load(store)
    entry = data.get(sha, {})
    verdicts = entry.get("verdicts", {})
    out: list[str] = []
    for reviewer in REVIEWERS:
        history = [
            row for row in (verdicts.get(reviewer) or []) if row.get("phase", "pre_push") == phase
        ]
        # The latest verdict is the latest by its own instant, not by its position
        # in the list: a history is a JSON array anyone can reorder, and reading it
        # by position lets an earlier CLEAR outrank a later NOT CLEAR.
        latest = (
            max(history, key=lambda row: instant(row.get("recorded_at"), where=f"{reviewer} row"))[
                "verdict"
            ]
            if history
            else None
        )
        if latest != "CLEAR":
            out.append(reviewer)
    return out


def require_clear(store: Path, sha: str, phase: str = "pre_push") -> None:
    absent = missing(store, sha, phase)
    if not absent:
        return
    what = "push refused" if phase == "pre_push" else "continuing refused"
    lines = [
        f"{what} for {sha}: no CLEAR {phase} verdict from "
        + str(len(absent))
        + " required reviewer(s)"
    ]
    for reviewer in absent:
        lines.append(f"  missing or not clear: {REVIEWERS[reviewer]} ({reviewer})")
    raise Refusal("\n".join(lines))


def require_clear_after(store: Path, sha: str, phase: str, not_before: str) -> None:
    """Like require_clear, but only verdicts recorded after `not_before` count."""
    if not SHA_RE.fullmatch(sha):
        raise Refusal(f"{sha!r} is not a full 40-character commit SHA")
    threshold = instant(not_before, where=f"the moment {sha} was observed on the remote")
    data = load(store)
    entry = data.get(sha, {})
    verdicts = entry.get("verdicts", {}) if isinstance(entry, dict) else {}
    now = datetime.now(UTC)
    absent: list[str] = []
    for reviewer in REVIEWERS:
        rows = [
            row
            for row in (verdicts.get(reviewer) or [])
            if row["phase"] == phase
            and instant(row.get("recorded_at"), where=f"{store}: {sha}/{reviewer} row") > threshold
        ]
        # A verdict stamped after this instant is not evidence that the review
        # happened before it: it is a clock that disagrees with this one, and a
        # fast clock would otherwise let a review approve a push before the review
        # was given. It does not count.
        rows = [
            row
            for row in rows
            if instant(row.get("recorded_at"), where=f"{store}: {sha}/{reviewer} row") <= now
        ]
        latest = (
            max(rows, key=lambda row: instant(row.get("recorded_at"), where=f"{reviewer} row"))
            if rows
            else None
        )
        if latest is None or latest["verdict"] != "CLEAR":
            absent.append(reviewer)
    if not absent:
        return
    lines = [
        f"continuing refused for {sha}: no CLEAR {phase} verdict recorded after "
        f"{not_before} from {len(absent)} required reviewer(s)"
    ]
    for reviewer in absent:
        lines.append(f"  missing or not clear since the push was observed: {REVIEWERS[reviewer]}")
    raise Refusal("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=str(STORE_DEFAULT), type=Path)
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="record one reviewer's verdict for one commit")
    rec.add_argument("--sha", required=True)
    rec.add_argument("--reviewer", required=True, choices=sorted(REVIEWERS))
    rec.add_argument("--verdict", required=True, choices=VERDICTS)
    rec.add_argument("--source", required=True)
    rec.add_argument("--model")
    rec.add_argument("--effort")
    rec.add_argument("--phase", default="pre_push", choices=PHASES)

    chk = sub.add_parser("check", help="exit non-zero unless every required reviewer is CLEAR")
    chk.add_argument("--sha", required=True)
    chk.add_argument("--phase", default="pre_push", choices=PHASES)

    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            row = record(
                args.store,
                args.sha,
                args.reviewer,
                args.verdict,
                args.source,
                args.model,
                args.effort,
                args.phase,
            )
            print(f"recorded {args.reviewer}={row['verdict']} for {args.sha}")
            return 0
        require_clear(args.store, args.sha, args.phase)
        print(f"{args.sha} carries a CLEAR {args.phase} verdict from every required reviewer")
        return 0
    except Refusal as refusal:
        print(str(refusal), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
