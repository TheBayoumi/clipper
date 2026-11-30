"""Structure-only A/B comparison of beat grouping variants over one frozen ledger.

Each variant turns the host's grouping into its own grouping and every variant gets the
same text-free metrics, so options can be compared offline without a model, without
Modal and without printing source text. Prose checks stay in brief_acceptance.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from clipper.books import chapter_hybrid as hybrid

Groups = list[dict[str, Any]]
Variant = Callable[[Groups, dict[str, dict[str, Any]]], Groups]


def host_default(groups: Groups, by_id: dict[str, dict[str, Any]]) -> Groups:
    """The host grouping unchanged; narrative_complete keeps its current meaning."""
    return [dict(group) for group in groups]


def structure_open_close(groups: Groups, by_id: dict[str, dict[str, Any]]) -> Groups:
    """Opening beat is the hook and closing beat the payoff by position, not model label."""
    out = [dict(group) for group in groups]
    if len(out) >= 2:
        out[0]["role"] = "hook"
        out[-1]["role"] = "payoff"
    return out


def loop_last_question(groups: Groups, by_id: dict[str, dict[str, Any]]) -> Groups:
    """Loop goes on the last beat with a question unit in the final third (two beats minimum)."""
    out = [dict(group, loop_ending=False) for group in groups]
    start = len(out) - max(2, len(out) // 3)
    for index in range(len(out) - 1, start - 1, -1):
        if any(by_id[u]["text"].strip().endswith("?") for u in out[index]["unit_ids"]):
            out[index]["loop_ending"] = True
            break
    return out


VARIANTS: dict[str, Variant] = {
    "host_default": host_default,
    "structure_open_close": structure_open_close,
    "loop_last_question": loop_last_question,
}


@dataclass(frozen=True)
class Metrics:
    variant: str
    beats: int
    heading_ended: int
    parallel_cuts: int
    host_narrative_complete: bool
    loop_beats_from_end: int | None
    loop_unit_is_question: bool | None


def measure(name: str, groups: Groups, by_id: dict[str, dict[str, Any]]) -> Metrics:
    heading_ended = sum(hybrid._heading_like(by_id[g["unit_ids"][-1]]["text"]) for g in groups[:-1])
    parallel = sum(
        hybrid._parallel_openers(
            by_id[groups[i]["unit_ids"][-1]]["text"], by_id[groups[i + 1]["unit_ids"][0]]["text"]
        )
        for i in range(len(groups) - 1)
    )
    loops = [i for i, g in enumerate(groups) if g["loop_ending"]]
    loop_unit_is_question = (
        any(by_id[u]["text"].strip().endswith("?") for u in groups[loops[-1]]["unit_ids"])
        if loops
        else None
    )
    return Metrics(
        variant=name,
        beats=len(groups),
        heading_ended=heading_ended,
        parallel_cuts=parallel,
        host_narrative_complete=(
            groups[0]["role"] == "hook" and groups[-1]["role"] == "payoff" and bool(loops)
        )
        if loops and loops[-1] == len(groups) - 1
        else False,
        loop_beats_from_end=len(groups) - 1 - loops[-1] if loops else None,
        loop_unit_is_question=loop_unit_is_question,
    )


def compare(
    groups: Groups, entries: list[dict[str, Any]], variants: dict[str, Variant] | None = None
) -> list[Metrics]:
    by_id = {entry["id"]: entry for entry in entries}
    return [
        measure(name, build(groups, by_id), by_id) for name, build in (variants or VARIANTS).items()
    ]


def table(rows: list[Metrics]) -> str:
    head = (
        "variant | beats | heading_ended | parallel_cuts | complete(hook+payoff+loop) "
        "| loop_beats_from_end | loop_is_question"
    )
    lines = [head]
    lines += [
        f"{r.variant} | {r.beats} | {r.heading_ended} | {r.parallel_cuts} | "
        f"{r.host_narrative_complete} | {r.loop_beats_from_end} | {r.loop_unit_is_question}"
        for r in rows
    ]
    return "\n".join(lines)
