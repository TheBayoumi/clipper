"""Mechanical product-spec acceptance checks for a configured chapter brief.

The mechanical checks read only the brief and the frozen source ledger. An optional
private draft assessment separately checks claims with a pinned local classifier.
Each criterion returns pass/fail plus a short
detail made of counts and ids, never source text, so results are safe to log.
"""

from __future__ import annotations

import functools
import importlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clipper.books import chapter_hybrid as hybrid
from clipper.books import prose_grounding

MIN_SPAN_CHARS = 8
MIN_FRAGMENT_SPAN_CHARS = 3
MIN_BEAT_UNITS = 3
MIN_PROSE_CHARS = 15
MIN_OVERLAP_WORD_CHARS = 5
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
_PROSE_FIELDS = ("meaning", "qualification", "causal_link")
_BANNED_NARRATOR = ("host", "speaker")
_BEAT_ID = re.compile(r"beat-\d+")
_NUMBER = re.compile(r"\d[\d,.]*\d|\d")
_CAPITALISED = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}\b")
_QUOTED = re.compile(r'"([^"]{3,60})"|\u201c([^\u201d]{3,60})\u201d')
_LONG_WORD = re.compile(r"[A-Za-z][A-Za-z'-]{6,}")
_COMMON = frozenset(
    [
        "because",
        "between",
        "through",
        "another",
        "without",
        "something",
        "someone",
        "against",
        "around",
        "before",
        "should",
        "rather",
        "within",
        "toward",
        "towards",
        "itself",
        "himself",
        "themselves",
        "therefore",
        "however",
        "whether",
        "becomes",
        "become",
        "making",
        "makes",
        "among",
        "during",
        "after",
        "about",
        "being",
        "their",
        "there",
        "which",
        "while",
        "would",
        "could",
        "other",
        "these",
        "those",
        "where",
        "really",
        "often",
        "always",
        "never",
    ]
)


@dataclass(frozen=True)
class Criterion:
    name: str
    passed: bool
    detail: str
    advisory: bool = False


def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text) if len(w) >= MIN_OVERLAP_WORD_CHARS}


_CONTINUATION = re.compile(
    r"^(and|or|but|also|then|second|third|next|another|finally|similarly|likewise)\b",
    re.IGNORECASE,
)


def _stem(word: str) -> str:
    return word.lower().rstrip("s")[:7]


LOOP_POLICIES = ("advisory", "required")
# Hard criteria that together say the chapter's frame is intact. Position alone never
# passes: each rule can fail on a bad grouping, whatever the model labelled.
STRUCTURAL_CRITERIA = (
    "coverage_complete",
    "kept_units_in_exactly_one_beat",
    "chronological_order",
    "boundary_beats_distinct",
    "boundary_content_present",
    "boundary_source_anchored",
)


BOUNDARY_MIN_RATIO = 0.25
BOUNDARY_MAX_RATIO = 3.0


def boundary_length_problems(unit_counts: list[int]) -> list[str]:
    """First or last beat far smaller or larger than the median beat, by unit count."""
    if len(unit_counts) < 3:
        return []
    ordered = sorted(unit_counts)
    median = ordered[len(ordered) // 2]
    out = []
    for label, n in (("first", unit_counts[0]), ("last", unit_counts[-1])):
        if not BOUNDARY_MIN_RATIO * median <= n <= BOUNDARY_MAX_RATIO * median:
            out.append(f"{label} beat has {n} units vs median {median}")
    return out


def structural_boundary_valid(criteria: list[Criterion]) -> bool:
    """Model-free flag: coverage, order and the first and last beat are sound.

    It is separate from the brief's narrative_complete, which keeps its meaning of the
    model's own hook, payoff and loop labels.
    """
    by_name = {c.name: c for c in criteria}
    return all(name in by_name and by_name[name].passed for name in STRUCTURAL_CRITERIA)


def _rationale_failures(
    rows: object, source: dict[str, dict[str, Any]], *, resolutions: bool = False
) -> list[str]:
    """Recheck even old stored prose. Only positions and fixed codes leave the packet."""
    if not isinstance(rows, list):
        return ["INVALID_ROWS"]
    bad = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            bad.append(f"{index} INVALID_ROW")
            continue
        if not resolutions and row.get("decision") == "omit" and not row.get("evidence"):
            continue
        action = row.get("resolution") if resolutions else ""
        reason, links = row.get("reason"), row.get("evidence")
        if (
            not isinstance(reason, str)
            or not reason.strip()
            or not isinstance(links, list)
            or not links
            or not isinstance(action, str)
            or (resolutions and action not in hybrid.RESOLUTIONS)
        ):
            bad.append(f"{index} INVALID_REASON")
            continue
        try:
            cited = [hybrid._span(span, source)["quote"] for span in links]
        except hybrid.HybridStop:
            bad.append(f"{index} INVALID_EVIDENCE")
            continue
        bad.extend(
            f"{index} {code}"
            for code in prose_grounding.evidence_issues(reason, cited, resolution=action)
        )
    return bad


def check_brief(
    brief: dict[str, Any],
    ledger: dict[str, Any],
    loop_policy: str = "advisory",
    *,
    require_narrative_flags: bool = True,
) -> list[Criterion]:
    if loop_policy not in LOOP_POLICIES:
        raise ValueError(f"loop_policy must be one of {LOOP_POLICIES}, got {loop_policy!r}")
    entries = hybrid.validate_ledger(ledger)
    by_id = {e["id"]: e for e in entries}
    order = {e["id"]: i for i, e in enumerate(entries)}
    by_source = {e["source_id"]: e["id"] for e in entries}

    def uid(span: dict[str, Any]) -> str:
        return str(span["id"] if span["id"] in by_id else by_source[span["original_source_id"]])

    main_spine = hybrid._main_spine(entries)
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

    kept_order = [c["id"] for c in coverage if c["decision"] != "omit"]
    first_ids = {uid(s) for s in beats[0]["spans"]}
    final_ids = {uid(s) for s in beats[-1]["spans"]}
    add(
        "boundary_beats_distinct",
        [] if len(beats) >= 2 and not (first_ids & final_ids) else ["first and last beat overlap"],
    )
    bad = [
        f"{beats[i]['beat_id']} holds only heading-like units"
        for i in (0, len(beats) - 1)
        if all(hybrid._heading_like(by_id[u]["text"]) for u in {uid(s) for s in beats[i]["spans"]})
    ]
    add("boundary_content_present", bad)
    bad = []
    if kept_order:
        if kept_order[0] not in first_ids:
            bad.append("earliest kept unit is not in the first beat")
        if kept_order[-1] not in final_ids:
            bad.append("latest kept unit is not in the last beat")
    add("boundary_source_anchored", bad)
    add(
        "boundary_length_balanced",
        boundary_length_problems([len({uid(s) for s in b["spans"]}) for b in beats]),
        advisory=True,
    )

    final = beats[-1]
    last_unit = uid(max(final["spans"], key=lambda s: order[uid(s)]))
    bad = []
    if hybrid._anchor_spine(by_id[last_unit]) != main_spine:
        bad.append("final beat ends on a unit outside the main text")
    if hybrid._non_narratable(by_id[last_unit], main_spine):
        bad.append("final beat ends on a non-narratable unit")
    add("final_beat_ends_on_narrative_unit", bad)

    bad = []
    # Free-form profiles have no role/loop fields in their exact reply contract.
    # Never infer that exemption from a field missing in a constrained reply.
    if "loop_in_final" not in brief:
        if require_narrative_flags:
            bad.append("brief predates the narrative flags (legacy schema)")
        elif any(key in brief for key in hybrid.NARRATIVE_FLAGS):
            bad.append("unexpected narrative flags")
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

    # Recompute on the final packet, including historical briefs that predate generation
    # guards. A source hash proves which text was cited, not what the prose claims.
    argument = brief.get("argument")
    if (
        argument is not None
        or brief.get("schema") == hybrid.BRIEF_SCHEMA
        or ("reconciliation_proposal_identity" in brief)
    ):
        argument_issues = (
            prose_grounding.claim_issues(argument, [by_id[u]["text"] for u in kept_order])
            if isinstance(argument, str) and argument.strip()
            else ["MISSING_ARGUMENT"]
        )
        add("argument_integrity", argument_issues)
    if "reconciliation_proposal_identity" in brief:
        add("audit_reason_integrity", _rationale_failures(coverage, by_id))
        add(
            "resolution_integrity",
            _rationale_failures(brief.get("resolutions"), by_id, resolutions=True),
        )
    conflicts = []
    for b in beats:
        cited = [by_id[uid(span)]["text"] for span in b["spans"]]
        for field in _PROSE_FIELDS:
            for issue in prose_grounding.claim_issues(b[field], cited):
                conflicts.append(f"{b['beat_id']}.{field} {issue}")
    add("beat_claim_consistency", conflicts)

    source_text = " ".join(e["text"] for e in entries).lower()
    bad = []
    for b in beats:
        blob = " ".join(b[f] for f in _PROSE_FIELDS).lower()
        for banned in _BANNED_NARRATOR:
            if re.search(rf"\b{banned}\b", blob) and not re.search(rf"\b{banned}\b", source_text):
                bad.append(f"{b['beat_id']} uses '{banned}' for the narrator")
    add("narrator_is_author", bad)

    ends = []
    starts = []
    for b in beats:
        in_order: list[str] = []
        for span in b["spans"]:
            if not in_order or in_order[-1] != uid(span):
                in_order.append(uid(span))
        starts.append(in_order[0])
        ends.append(in_order[-1])
    bad = [
        f"{beats[i]['beat_id']} ends on a heading-like unit"
        for i in range(len(beats) - 1)
        if hybrid._heading_like(by_id[ends[i]]["text"])
    ]
    add("no_dangling_heading_at_beat_end", bad)

    bad = []
    soft = []
    for i in range(len(beats) - 1):
        a, c = by_id[ends[i]]["text"].strip(), by_id[starts[i + 1]]["text"].strip()
        label = f"{beats[i]['beat_id']}/{beats[i + 1]['beat_id']}"
        parallel = hybrid._parallel_openers(a, c)
        if a[-1:] in ",;:" or c[:1].islower() or parallel:
            bad.append(f"{label} boundary cuts a sequence")
        elif _CONTINUATION.match(c):
            soft.append(f"{label} next beat opens with a continuation word")
    add("no_boundary_inside_enumeration", bad)
    add("boundary_continuation_word (heuristic)", soft, advisory=True)

    bad = []
    loop_units = [c["id"] for c in coverage if c.get("beat_role") == "loop" and c["id"] in kept]
    if loop_policy == "required" and not (brief.get("loop_in_final") and loop_units):
        bad.append("required ending has no retained final loop")
    if brief.get("loop_in_final") and loop_units:
        final_units = {uid(s) for s in final["spans"]}
        loop_here = [u for u in loop_units if u in final_units]
        text = by_id[loop_here[-1]]["text"].strip() if loop_here else ""
        if not loop_here or (
            text[-1:] not in {"?", "\u061f", "\u2026"} and not text.endswith("...")
        ):
            bad.append("final beat's loop unit is not a question or open ending")
    add("loop_ending_is_open", bad, advisory=loop_policy == "advisory")

    # Hard check: numbers, capitalised terms and quoted terms in a beat's prose must be
    # present in that beat's own source units. Prose that borrows them from another beat
    # or from an omitted unit would narrate something the beat's evidence does not show.
    bad = []
    for b in beats:
        own_text = " ".join(by_id[u]["text"] for u in {uid(s) for s in b["spans"]}).lower()
        for f in _PROSE_FIELDS:
            prose = _BEAT_ID.sub("", b[f])
            found = [("number", n) for n in _NUMBER.findall(prose)]
            found += [("term", w) for w in _CAPITALISED.findall(prose)]
            found += [("quote", a or c) for a, c in _QUOTED.findall(prose)]
            for kind, value in found:
                if value.lower() not in own_text:
                    where = "elsewhere in chapter" if value.lower() in source_text else "nowhere"
                    bad.append(f"{b['beat_id']}.{f} {kind} not in own spans ({where})")
    add("prose_terms_grounded_in_own_spans", bad)

    # Advisory: a rare word (one source unit in the whole chapter) that sits in another
    # beat or an omitted unit. Rare words are only a hint, paraphrase can share them.
    unit_words: dict[str, set[str]] = {}
    for e in entries:
        for w in _LONG_WORD.findall(e["text"]):
            unit_words.setdefault(_stem(w), set()).add(e["id"])
    rare = []
    for b in beats:
        units = {uid(s) for s in b["spans"]}
        mine = {_stem(w) for u in units for w in _LONG_WORD.findall(by_id[u]["text"])}
        for f in _PROSE_FIELDS:
            for w in set(_LONG_WORD.findall(b[f])):
                stem = _stem(w)
                if w.lower() in _COMMON or stem in mine or len(unit_words.get(stem, ())) != 1:
                    continue
                rare.append(f"{b['beat_id']}.{f}")
    add("prose_rare_words_from_other_beats (heuristic)", rare, advisory=True)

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


_NLI = "cross-encoder/nli-deberta-v3-base"
_MIN_SUPPORT = 0.98


@functools.lru_cache(maxsize=1)
def _classifier(revision: str) -> tuple[Any, Any, int, int]:
    transformers = importlib.import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        _NLI, revision=revision, local_files_only=True
    )
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        _NLI, revision=revision, local_files_only=True
    ).eval()
    labels = {name.lower(): int(i) for i, name in model.config.id2label.items()}
    if (
        set(labels) != {"entailment", "neutral", "contradiction"}
        or set(labels.values()) != {0, 1, 2}
        or model.config._commit_hash != revision
    ):
        raise ValueError("unverified entailment classifier")
    return tokenizer, model, labels["entailment"], labels["contradiction"]


def _entailment(units: list[str], claim: str, revision: str) -> float:
    """Keep whole units. Reject overlong qualifiers and contradictory windows."""
    tokenizer, model, positive, negative = _classifier(revision)
    limit = min(512, model.config.max_position_embeddings)
    best = 0.0
    cursor = 0
    with importlib.import_module("torch").inference_mode():
        while cursor < len(units):
            # Find a complete prefix that fits without re-tokenizing the entire chapter.
            end = min(len(units), cursor + 16)
            while True:
                premise = " ".join(units[cursor:end])
                encoded = tokenizer(premise, claim, truncation=False, return_tensors="pt")
                if encoded["input_ids"].shape[-1] <= limit:
                    break
                if end == cursor + 1:
                    return 0.0
                end = cursor + (end - cursor) // 2
            scores = model(**encoded).logits.softmax(dim=-1)[0].tolist()
            if (
                len(scores) != 3
                or any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores)
                or scores[negative] > 1 - _MIN_SUPPORT
            ):
                return 0.0
            best = max(best, scores[positive])
            cursor = end
    return best


def assess_draft(
    brief: dict[str, Any], ledger: dict[str, Any], revision: str | None, base: Path
) -> dict[str, Any]:
    """Assess every claim only against its own cited source. No human attestation."""
    from clipper.stage_contracts import content_fingerprint

    from . import evaluation, pipeline_plan

    entries = ledger["entries"]
    by_source = {e["source_id"]: e for e in entries}
    by_id = {e["id"]: e for e in entries}
    omitted = hybrid._host_omissions(entries)
    identity = {
        "schema": "clipper-draft-support-v2",
        "model": _NLI if revision else None,
        "revision": revision,
        "minimum": _MIN_SUPPORT,
        "brief": content_fingerprint(brief),
        "ledger": content_fingerprint(ledger),
        "publish_eligible": False,
    }
    hold = {**identity, "decision": "REVIEW_REQUIRED"}
    if (
        (revision is not None and re.fullmatch("[a-f0-9]{40}", revision) is None)
        or any(row["decision"] == "omit" and row["id"] not in omitted for row in brief["coverage"])
        or any(not entry["text"].strip() for entry in entries)
    ):
        return hold
    claims: list[tuple[list[str], str]] = []
    sources = []
    for beat in brief["beats"]:
        units = []
        for span in beat["spans"]:
            entry = by_id.get(span["id"]) or by_source[span["original_source_id"]]
            if span["quote"] not in entry["text"]:
                return hold
            if entry["text"] not in units:
                units.append(entry["text"])
        sources.extend(units)
        claims.extend((units, beat[key]) for key in _PROSE_FIELDS)
    claims.append((list(dict.fromkeys(sources)), brief["argument"]))
    records: list[dict[str, Any]] = []
    # A strong score for a paragraph can conceal one reversed sentence. Bind the cache
    # to each individual claim and keep all cited units as context for every sentence.
    sentences = []
    for units, claim in claims:
        if prose_grounding.claim_issues(claim, units):
            return hold
        if claim.strip() in units:
            sentences.append((units, claim))
        else:
            sentences.extend((units, part) for part in prose_grounding.sentences(claim))
    for units, claim in sentences:
        # Use whole source units. Never silently cut a qualifier to fit a token budget.
        prose = " ".join(units)
        normalized = _BEAT_ID.sub("", claim)
        if (
            not units
            or not claim.strip()
            or set(_NUMBER.findall(normalized)) - set(_NUMBER.findall(prose))
            or prose_grounding.ungrounded_terms({"meaning": claim}, prose)
        ):
            return hold
        key = content_fingerprint([identity, units, claim])
        if any(claim.strip() == text.strip() for text in units):
            records.append({"key": key, "support": "VERBATIM"})
            continue
        if revision is None:
            return hold
        path = base / "draft-assessments" / f"{key}.json"
        if path.exists():
            cached = pipeline_plan.strict_json(evaluation._read(path, 2048))
            score = cached.get("score")
            if cached != {"key": key, "score": score, "digest": content_fingerprint([key, score])}:
                return hold
        else:
            try:
                score = _entailment(units, claim, revision)
            except (
                ImportError,
                RuntimeError,
                ValueError,
                OSError,
                AttributeError,
                TypeError,
                KeyError,
            ):
                return hold
            if type(score) is not float or not math.isfinite(score):
                return hold
            evaluation._store(
                base,
                path,
                {"key": key, "score": score, "digest": content_fingerprint([key, score])},
            )
        if type(score) is not float or not _MIN_SUPPORT <= score <= 1.0:
            return hold
        records.append({"key": key, "support": score})
    return {**identity, "decision": "SUPPORTED_DRAFT", "claims": records}
