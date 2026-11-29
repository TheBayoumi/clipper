"""Mechanical product-spec acceptance checks for a constrained chapter brief.

These checks read only the brief and the frozen source ledger. They never call a
model and never need a person. Each criterion returns pass/fail plus a short
detail made of counts and ids, never source text, so results are safe to log.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from clipper.books import chapter_hybrid as hybrid

MIN_SPAN_CHARS = 8
MIN_FRAGMENT_SPAN_CHARS = 3
MIN_BEAT_UNITS = 3
MIN_PROSE_CHARS = 15
MIN_OVERLAP_WORD_CHARS = 5
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
_PROSE_FIELDS = ("meaning", "qualification", "causal_link")
_BANNED_NARRATOR = ("host", "speaker")


@dataclass(frozen=True)
class Criterion:
    name: str
    passed: bool
    detail: str
    advisory: bool = False


def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text) if len(w) >= MIN_OVERLAP_WORD_CHARS}


def check_brief(brief: dict[str, Any], ledger: dict[str, Any]) -> list[Criterion]:
    entries = hybrid.validate_ledger(ledger)
    by_id = {e["id"]: e for e in entries}
    order = {e["id"]: i for i, e in enumerate(entries)}
    by_source = {e["source_id"]: e["id"] for e in entries}

    def uid(span: dict[str, Any]) -> str:
        return str(span["id"] if span["id"] in by_id else by_source[span["original_source_id"]])

    main_spine = Counter(hybrid._anchor_spine(e) for e in entries).most_common(1)[0][0]
    beats = brief["beats"]
    coverage = brief["coverage"]
    out: list[Criterion] = []

    def add(name: str, bad: list[str], advisory: bool = False) -> None:
        out.append(Criterion(name, not bad, "ok" if not bad else "; ".join(bad[:6]), advisory))

    add(
        "coverage_complete",
        []
        if [c["id"] for c in coverage] == [e["id"] for e in entries]
        else [f"coverage rows {len(coverage)} vs ledger {len(entries)} or order differs"],
    )
    span_units: dict[str, list[str]] = {}
    for beat in beats:
        for span in beat["spans"]:
            span_units.setdefault(uid(span), []).append(beat["beat_id"])
    kept = {c["id"] for c in coverage if c["decision"] != "omit"}
    bad = [
        f"{u} in {len(span_units.get(u, []))} beats"
        for u in sorted(kept)
        if len(set(span_units.get(u, []))) != 1
    ]
    bad += [f"omitted {u} has spans" for u in span_units if u not in kept]
    add("kept_units_in_exactly_one_beat", bad)

    firsts = [min(order[uid(s)] for s in b["spans"]) for b in beats]
    bad = [
        f"beat {i + 1} starts before beat {i}"
        for i in range(1, len(firsts))
        if firsts[i] < firsts[i - 1]
    ]
    for b in beats:
        ords = [order[uid(s)] for s in b["spans"]]
        if ords != sorted(ords):
            bad.append(f"{b['beat_id']} spans out of order")
    add("chronological_order", bad)

    bad = [
        f"{u} ({hybrid._non_narratable(by_id[u], main_spine)})"
        for u in sorted(span_units)
        if u in by_id and hybrid._non_narratable(by_id[u], main_spine)
    ]
    add("no_non_narratable_evidence", bad)

    bad = [
        f"{s['id']} {len(s['quote'])} chars"
        for b in beats
        for s in b["spans"]
        if len(s["quote"].strip())
        < (
            MIN_FRAGMENT_SPAN_CHARS
            if hybrid._is_fragment(by_id[uid(s)]["text"])
            else MIN_SPAN_CHARS
        )
    ]
    add("span_min_length", bad)

    bad = []
    for b in beats:
        for s in b["spans"]:
            text = by_id[uid(s)]["text"]
            if text[s["start"] : s["end"]] != s["quote"]:
                bad.append(f"{s['id']} quote differs from source slice")
    add("quotes_match_source_slice", bad)

    bad = []
    for b in beats:
        n = len({uid(s) for s in b["spans"]})
        if n < MIN_BEAT_UNITS and len(beats) > 2:
            bad.append(f"{b['beat_id']} has {n} units")
        if len(b["spans"]) > hybrid.MAX_SPANS_PER_BEAT:
            bad.append(f"{b['beat_id']} has {len(b['spans'])} spans")
    add("beat_size_bounds", bad)

    final = beats[-1]
    last_unit = max(final["spans"], key=lambda s: order[uid(s)])["id"]
    bad = []
    if hybrid._anchor_spine(by_id[last_unit]) != main_spine:
        bad.append("final beat ends on a unit outside the main text")
    if hybrid._non_narratable(by_id[last_unit], main_spine):
        bad.append("final beat ends on a non-narratable unit")
    add("final_beat_ends_on_narrative_unit", bad)

    bad = []
    if "loop_in_final" not in brief:
        bad.append("brief predates the narrative flags (legacy schema)")
    elif brief["loop_in_final"] != bool(final["loop_ending"]):
        bad.append("loop_in_final disagrees with final beat")
    if "loop_in_final" not in brief:
        pass
    elif any(b.get("loop_ending") for b in beats[:-1]):
        bad.append("loop_ending set on a non-final beat")
    if "loop_in_final" in brief and brief["loop_in_final"] and not brief["loop_present"]:
        bad.append("loop_in_final without loop_present")
    if any(b.get("narrative_role") == "hook" for b in beats[1:]):
        bad.append("hook role on a later beat")
    if beats[0].get("narrative_role") == "hook" and not brief.get("hook_present"):
        bad.append("beat 1 is a hook but hook_present is false")
    if brief.get("narrative_complete") and not (
        beats[0].get("narrative_role") == "hook"
        and final.get("narrative_role") == "payoff"
        and brief.get("loop_in_final")
    ):
        bad.append("narrative_complete without hook first, payoff last and loop in final")
    if brief.get("grouping_fallback") and brief.get("narrative_complete"):
        bad.append("narrative_complete under grouping fallback")
    if brief.get("publish_eligible"):
        bad.append("publish_eligible must stay false before review")
    add("narrative_flags_consistent", bad)

    bad = []
    seen: Counter[tuple[str, str]] = Counter()
    for b in beats:
        for f in _PROSE_FIELDS:
            v = b[f].strip()
            if len(v) < MIN_PROSE_CHARS:
                bad.append(f"{b['beat_id']}.{f} too short")
            seen[(f, v.lower())] += 1
    bad += [f"{k[0]} repeated {n}x" for k, n in seen.items() if n > 1]
    add("prose_present_and_distinct", bad)

    source_text = " ".join(e["text"] for e in entries).lower()
    bad = []
    for b in beats:
        blob = " ".join(b[f] for f in _PROSE_FIELDS).lower()
        for banned in _BANNED_NARRATOR:
            if re.search(rf"\b{banned}\b", blob) and not re.search(rf"\b{banned}\b", source_text):
                bad.append(f"{b['beat_id']} uses '{banned}' for the narrator")
    add("narrator_is_author", bad)

    own = []
    for b in beats:
        units = {uid(s) for s in b["spans"]}

        def text_of(us: set[str]) -> set[str]:
            return _words(" ".join(by_id[u]["text"] for u in us))

        mine = text_of(units)
        for f in ("meaning", "qualification"):
            w = _words(b[f])
            if not w:
                continue
            mine_share = len(w & mine) / len(w)
            best_other = max(
                (
                    len(w & text_of({uid(s) for s in o["spans"]})) / len(w)
                    for o in beats
                    if o is not b
                ),
                default=0.0,
            )
            if mine_share < best_other:
                own.append(f"{b['beat_id']}.{f}")
    add("prose_overlaps_own_spans_most (heuristic)", own, advisory=True)
    return out


def report(criteria: list[Criterion]) -> str:
    return "\n".join(
        f"{'PASS' if c.passed else 'FAIL'}{' (advisory)' if c.advisory else ''} "
        f"{c.name}: {c.detail}"
        for c in criteria
    )
