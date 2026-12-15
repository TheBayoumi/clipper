"""Record review verdicts per commit, and refuse a push that lacks one.

The owner's rule, 11 December 2026: "We need it to be both, first we review then
push and another review happens kn the pushed code."

The reviewer set is two, hardcoded at his instruction: open-code-review and
ChatGPT web. His words, 15 December 2026, message
phonemsg-01M9W3ZMZ8S6HMNSR4EM6XJZZW: "So update the hardcoded rule for 2
reviewer instead of 3, and no exceptions". Codex is no longer in the required
set. Two reviewers is a smaller set, not a weaker gate: both verdicts, on the
exact pushed SHA, in both phases, with the freeze, the scope check and the
no-overtaking rule unchanged.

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


class Refusal(Exception):
    """A refusal that names what is missing."""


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
        if not isinstance(entry, dict):
            raise Refusal(f"{store}: entry {sha} is not an object")
        verdicts = entry.get("verdicts")
        if verdicts is None:
            continue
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
                if row["verdict"] not in VERDICTS:
                    raise Refusal(f"{store}: {sha}/{reviewer} has verdict {row['verdict']!r}")
                # F08: a row with no phase, or an unknown one, belongs to no gate.
                if row.get("phase") not in PHASES:
                    raise Refusal(
                        f"{store}: {sha}/{reviewer} has a row whose phase is "
                        f"{row.get('phase')!r}, which is not one of {', '.join(PHASES)}"
                    )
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
        latest = history[-1]["verdict"] if history else None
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
    """Like require_clear, but only verdicts recorded at or after `not_before` count."""
    if not SHA_RE.fullmatch(sha):
        raise Refusal(f"{sha!r} is not a full 40-character commit SHA")
    data = load(store)
    entry = data.get(sha, {})
    verdicts = entry.get("verdicts", {}) if isinstance(entry, dict) else {}
    absent: list[str] = []
    for reviewer in REVIEWERS:
        rows = [
            row
            for row in (verdicts.get(reviewer) or [])
            if row["phase"] == phase and str(row.get("recorded_at", "")) > not_before
        ]
        if not rows or rows[-1]["verdict"] != "CLEAR":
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
