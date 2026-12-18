"""Source-bound editorial rewrite: plan, compose and check a listener-facing script.

A chapter brief is an evidence document. Per beat it carries the author's meaning, the
author's qualification and the causal link, and both reviewers of the chapter-1 brief found
the same two defects in it: the prose describes the argument instead of telling it, and beats
import conclusions that belong to later beats. This module is the rewrite stage between a
reviewed brief and narration.

``plan`` decides, per beat, which function the beat performs, which of its own spans it may
use, and how many words it may spend. ``extractive`` is the offline adapter: it composes
narration out of the beat's own source sentences, ordered by that function, so every spoken
claim is a verbatim source claim. ``validate`` checks any script, from either adapter, against
the plan and the brief: source binding, own spans only, a hook that opens on source material,
a closed loop, word budgets and the authored-glue allowance.

A model adapter replaces ``extractive`` later under the same plan and the same checks.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

NARRATION_SCHEMA = "clipper-chapter-narration-script-v1"
PLAN_SCHEMA = "clipper-chapter-editorial-plan-v1"
REPORT_SCHEMA = "clipper-chapter-narration-report-v1"

TOTAL_WORDS = 900
MIN_TOTAL_WORDS = 600
MAX_TOTAL_WORDS = 1200
BUDGET_FLOOR = 45
HOOK_BUDGET = 90
MIN_BEAT_WORDS = 30
MAX_BEAT_WORDS = 130
MAX_GLUE_RATIO = 0.12

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[\"'\u201d\u2019]?\s+")
_HEADING = re.compile(r"^(chapter\s+\d+|chapter summary)\b", re.IGNORECASE)
_DIGIT = re.compile(r"\d")
_FOOTNOTE = re.compile(r"\s*\*+\s*$")
_PROBLEM = re.compile(r"^problem\s*#?\d+\s*[:.]\s*", re.IGNORECASE)
_EQUATION = re.compile(r"[=<>]")
_QUOTES = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2014": " ",
        "\u2013": " ",
    }
)
_LEAD_INS = ("in fact, ", "but ", "and ", "so ", "then, ", "similarly, ", "yet ", "however, ")
_STAKES = (
    "refused",
    "afraid",
    "never",
    "underwhelming",
    "mediocrity",
    "worst",
    "single gold",
    "no british",
    "failed",
    "gave up",
)
_FUNCTIONS = ("hook", "setup", "lesson", "payoff")


class EditorialStop(ValueError):
    """The brief, the plan or the script cannot be used for narration."""


def _sha256(payload: object) -> str:
    body = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _text(value: object, limit: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise EditorialStop("editorial text is missing or too long")
    return value.strip()


def _normalise(text: str) -> str:
    return " ".join(text.translate(_QUOTES).split()).lower()


def _sentences(text: str) -> list[str]:
    """Split a span quote into speakable sentences, dropping headings and fragments."""
    found: list[str] = []
    for raw in _SENTENCE_SPLIT.split(" ".join(text.split())):
        sentence = raw.strip()
        if len(sentence.split()) < 4 or _HEADING.match(sentence):
            continue
        found.append(sentence)
    return found


def _clean(text: str) -> str:
    """Drop footnote and list markers; the spoken words stay verbatim."""
    body = " ".join(text.split())
    body = _FOOTNOTE.sub("", body)
    if body.startswith("* "):
        body = body[2:]
    return _PROBLEM.sub("", body).strip()


def _speakable(text: str) -> bool:
    """A paragraph a narrator can read: prose, not an equation or a page fragment."""
    tokens = text.split()
    if len(tokens) < 8:
        return False
    if _EQUATION.search(text):
        return False
    numeric = sum(1 for token in tokens if any(character.isdigit() for character in token))
    return numeric / len(tokens) <= 0.3


def _trim_lead(sentence: str) -> str:
    """Drop a leading connective when the sentence still opens with a capital letter."""
    lowered = sentence.lower()
    for lead in _LEAD_INS:
        if lowered.startswith(lead):
            rest = sentence[len(lead) :].lstrip()
            if rest[:1].isupper():
                return rest
    return sentence


def _stake(sentence: str) -> int:
    lowered = sentence.lower()
    return len(_DIGIT.findall(lowered)) + sum(1 for marker in _STAKES if marker in lowered)


def _beats(brief: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = brief.get("beats")
    if not isinstance(raw, list) or not raw:
        raise EditorialStop("editorial rewrite needs brief beats")
    beats: list[dict[str, Any]] = []
    for value in raw:
        if not isinstance(value, Mapping):
            raise EditorialStop("editorial beat is not an object")
        beat_id = _text(value.get("beat_id"), 40)
        spans = value.get("spans")
        if not isinstance(spans, list) or not spans:
            raise EditorialStop("editorial beat has no source spans")
        clean: list[dict[str, str]] = []
        for span in spans:
            if not isinstance(span, Mapping):
                raise EditorialStop("editorial span is not an object")
            clean.append({"id": _text(span.get("id"), 40), "quote": _text(span.get("quote"), 4000)})
        role = value.get("narrative_role")
        beats.append(
            {
                "beat_id": beat_id,
                "spans": clean,
                "role": role if role in _FUNCTIONS else "setup",
                "loop": value.get("loop_ending") is True,
            }
        )
    return beats


def plan(
    brief: Mapping[str, Any],
    *,
    loop_question: str | None,
    total_words: int = TOTAL_WORDS,
    source_limit: int | None = None,
) -> dict[str, Any]:
    """Assign each beat its narrative function, its own spans and a word budget."""
    beats = _beats(brief)
    question = _text(loop_question, 200) if loop_question is not None else None
    if question is not None and not question.endswith(("?", "؟")):
        raise EditorialStop("the loop question must be a question")
    if not MIN_TOTAL_WORDS <= total_words <= MAX_TOTAL_WORDS:
        raise EditorialStop("editorial word budget is outside the narration range")
    if source_limit is not None:
        total_words = min(total_words, source_limit)
    sizes = [sum(len(span["quote"].split()) for span in beat["spans"]) for beat in beats]
    # The plan is a ceiling, not a quota. Reserve a feasible minimum for
    # every beat before spending a single extra word. Never pad a short chapter.
    floors = [BUDGET_FLOOR] * len(beats)
    floors[0] = HOOK_BUDGET
    floors[-1] = max(floors[-1], len((question or "").split()) + 1)
    if sum(floors) > total_words:
        floors = [MIN_BEAT_WORDS] * len(beats)
        floors[-1] = max(floors[-1], len((question or "").split()) + 1)
    if sum(floors) > total_words or max(floors) > MAX_BEAT_WORDS:
        raise EditorialStop("editorial budget cannot fit the beat inventory")
    # Allocate words in proportion to span sizes, redistributing capped shares.
    for _ in range(total_words - sum(floors)):
        eligible = [i for i, used in enumerate(floors) if used < MAX_BEAT_WORDS]
        if not eligible:
            break
        chosen = max(eligible, key=lambda i: sizes[i] / (floors[i] + 1))
        floors[chosen] += 1
    rows: list[dict[str, Any]] = []
    for index, beat in enumerate(beats):
        if index == 0:
            function = "hook"
        elif index == len(beats) - 1:
            function = "payoff"
        else:
            function = "lesson" if beat["role"] == "lesson" else "setup"
        budget = floors[index]
        rows.append(
            {
                "beat_id": beat["beat_id"],
                "function": function,
                "loop": beat["loop"],
                "span_ids": [span["id"] for span in beat["spans"]],
                "word_budget": budget,
            }
        )
    return {
        "schema": PLAN_SCHEMA,
        "brief_sha256": str(brief.get("brief_sha256") or _sha256(brief)),
        "loop_question": question,
        "total_word_budget": total_words,
        "beats": rows,
    }


def _candidates(beat: Mapping[str, Any], function: str) -> list[dict[str, Any]]:
    """Every source paragraph of the beat's own spans, with a function priority.

    Whole paragraphs, never cut sentences: a sentence splitter tears quotations and list
    headings apart, and the narrator then reads a fragment that the author never wrote.
    """
    rows: list[dict[str, Any]] = []
    for span_index, span in enumerate(beat["spans"]):
        text = _clean(span["quote"])
        if not _speakable(text):
            continue
        rows.append(
            {
                "text": text,
                "span_id": span["id"],
                "order": span_index,
                "span_index": span_index,
            }
        )
    for row in rows:
        if function == "hook":
            row["priority"] = _stake(row["text"])
        elif function == "payoff":
            row["priority"] = row["order"]
        else:
            row["priority"] = -row["order"]
    return rows


def _sentence_candidates(beat: Mapping[str, Any], function: str) -> list[dict[str, Any]]:
    """Fallback for a paragraph longer than a beat may speak: whole sentences only."""
    rows: list[dict[str, Any]] = []
    for span_index, span in enumerate(beat["spans"]):
        for offset, sentence in enumerate(_sentences(_clean(span["quote"]))):
            rows.append(
                {
                    "text": sentence,
                    "span_id": span["id"],
                    "order": span_index * 1000 + offset,
                    "span_index": span_index,
                }
            )
    for row in rows:
        if function == "hook":
            row["priority"] = _stake(row["text"])
        elif function == "payoff":
            row["priority"] = row["order"]
        else:
            row["priority"] = -row["order"]
    return rows


def _select(rows: Sequence[Mapping[str, Any]], budget: int) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    used = 0
    for row in sorted(rows, key=lambda item: (-int(item["priority"]), int(item["order"]))):
        words = len(str(row["text"]).split())
        if used + words > budget:
            continue
        chosen.append(dict(row))
        used += words
        if used >= budget:
            break
    return chosen


def _emit(chosen: Sequence[Mapping[str, Any]], function: str) -> list[dict[str, Any]]:
    """Speak selected sentences in source order; a hook opens on its strongest stake."""
    rows = sorted((dict(row) for row in chosen), key=lambda item: int(item["order"]))
    if function == "hook" and rows:
        best = max(rows, key=lambda item: (int(item["priority"]), -int(item["order"])))
        rows = [best, *(row for row in rows if row is not best)]
    return rows


def extractive(brief: Mapping[str, Any], plan_record: Mapping[str, Any]) -> dict[str, Any]:
    """Offline adapter: compose the script out of the beats' own source sentences."""
    beats = {beat["beat_id"]: beat for beat in _beats(brief)}
    question = plan_record.get("loop_question")
    if question is not None:
        question = _text(question, 200)
    rows = plan_record.get("beats")
    if not isinstance(rows, list) or not rows:
        raise EditorialStop("editorial plan has no beats")
    script_beats: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise EditorialStop("editorial plan beat is not an object")
        beat = beats.get(_text(row.get("beat_id"), 40))
        if beat is None:
            raise EditorialStop("editorial plan names a beat the brief does not have")
        function = row.get("function") if row.get("function") in _FUNCTIONS else "setup"
        budget = int(row.get("word_budget") or BUDGET_FLOOR)
        if question and index == len(rows) - 1:
            budget -= len(question.split())
        chosen = _emit(_select(_candidates(beat, str(function)), budget), str(function))
        if not chosen or sum(len(item["text"].split()) for item in chosen) < MIN_BEAT_WORDS:
            fallback = _sentence_candidates(beat, str(function))
            chosen = _emit(_select(fallback, budget), str(function))
        if not chosen:
            raise EditorialStop("editorial beat has no speakable source paragraph")
        segments: list[dict[str, Any]] = []
        for position, item in enumerate(chosen):
            text = _trim_lead(str(item["text"])) if position == 0 else str(item["text"])
            segments.append({"text": text, "kind": "source", "span_id": item["span_id"]})
        if question and index == len(rows) - 1:
            segments.append({"text": question, "kind": "glue"})
        script_beats.append(
            {
                "beat_id": beat["beat_id"],
                "function": function,
                "segments": segments,
            }
        )
    script: dict[str, Any] = {
        "schema": NARRATION_SCHEMA,
        "brief_sha256": str(plan_record.get("brief_sha256") or _sha256(brief)),
        "beats": script_beats,
    }
    script["word_count"] = sum(len(item["text"].split()) for item in _spoken(script))
    return script


def _spoken(script: Mapping[str, Any]) -> list[dict[str, Any]]:
    beats = script.get("beats")
    if not isinstance(beats, list):
        raise EditorialStop("editorial script has no beats")
    spoken: list[dict[str, Any]] = []
    for beat in beats:
        if not isinstance(beat, Mapping) or not isinstance(beat.get("segments"), list):
            raise EditorialStop("editorial script beat is malformed")
        spoken.extend(dict(item) for item in beat["segments"] if isinstance(item, Mapping))
    return spoken


def render(script: Mapping[str, Any]) -> str:
    """Plain narration text, one paragraph per beat."""
    blocks: list[str] = []
    for beat in script["beats"]:
        blocks.append(" ".join(str(item["text"]) for item in beat["segments"]))
    return "\n\n".join(blocks) + "\n"


def validate(
    script: Mapping[str, Any],
    brief: Mapping[str, Any],
    plan_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Check a script against the brief and the plan. Findings, never exceptions."""
    beats = {beat["beat_id"]: beat for beat in _beats(brief)}
    findings: list[dict[str, str]] = []

    def flag(code: str, beat_id: str, detail: str) -> None:
        findings.append({"code": code, "beat_id": beat_id, "detail": detail})

    script_beats = script.get("beats")
    if not isinstance(script_beats, list):
        raise EditorialStop("editorial script has no beats")
    by_id = {
        str(beat.get("beat_id")): beat
        for beat in script_beats
        if isinstance(beat, Mapping) and isinstance(beat.get("segments"), list)
    }
    plan_beats = plan_record.get("beats")
    if not isinstance(plan_beats, list) or not plan_beats:
        raise EditorialStop("editorial plan has no beats")

    # A passing report must mean the script carries exactly the plan's beats, in order:
    # no extra, missing, duplicated or reordered rows.
    expected_ids = [str(row.get("beat_id")) for row in plan_beats if isinstance(row, Mapping)]
    actual_ids = [str(beat.get("beat_id")) for beat in script_beats if isinstance(beat, Mapping)]
    if actual_ids != expected_ids:
        findings.append(
            {
                "code": "beat_inventory",
                "beat_id": "",
                "detail": "script beat inventory differs from the plan",
            }
        )
    reviewed_question = str(plan_record.get("loop_question") or "")

    glue_words = 0
    total_words = 0
    summary: list[dict[str, Any]] = []
    for index, row in enumerate(plan_beats):
        if not isinstance(row, Mapping):
            raise EditorialStop("editorial plan beat is not an object")
        beat_id = _text(row.get("beat_id"), 40)
        beat = beats.get(beat_id)
        script_beat = by_id.get(beat_id)
        if beat is None:
            raise EditorialStop("editorial plan names a beat the brief does not have")
        if script_beat is None:
            flag("beat_missing", beat_id, "the plan has a beat the script does not")
            continue
        own = {span["id"]: _normalise(span["quote"]) for span in beat["spans"]}
        segments = [item for item in script_beat["segments"] if isinstance(item, Mapping)]
        words = 0
        for position, item in enumerate(segments):
            text = str(item.get("text") or "")
            kind = str(item.get("kind") or "")
            count = len(text.split())
            words += count
            if kind == "source":
                span_id = str(item.get("span_id") or "")
                if span_id not in own:
                    flag("span_not_own", beat_id, f"segment {position} cites {span_id}")
                    continue
                if _normalise(text) not in own[span_id]:
                    flag("source_unbound", beat_id, f"segment {position} is not in {span_id}")
            elif kind == "glue":
                glue_words += count
                if not reviewed_question or not text.rstrip().endswith(("?", "؟")):
                    flag("glue_not_question", beat_id, f"segment {position} is not a question")
                if not (index == len(plan_beats) - 1 and position == len(segments) - 1):
                    flag(
                        "glue_misplaced",
                        beat_id,
                        f"segment {position} is glue outside the closing question's slot",
                    )
            else:
                flag("sentence_kind", beat_id, f"segment {position} has kind {kind!r}")
        total_words += words
        if words < MIN_BEAT_WORDS:
            flag("beat_too_short", beat_id, f"{words} words")
        if words > int(row["word_budget"]):
            flag("beat_over_budget", beat_id, f"{words} words")
        if words > MAX_BEAT_WORDS:
            flag("beat_too_long", beat_id, f"{words} words")
        if index == 0:
            first = segments[0] if segments else {}
            if row.get("function") != "hook" or str(first.get("kind")) != "source":
                flag("hook_not_source", beat_id, "the chapter must open on its own source")
        if reviewed_question and index == len(plan_beats) - 1:
            last = segments[-1] if segments else {}
            if str(last.get("kind")) != "glue" or not str(last.get("text") or "").endswith(
                ("?", "؟")
            ):
                flag("loop_not_closed", beat_id, "the final beat must end on a question")
            elif str(last.get("text") or "") != reviewed_question:
                flag(
                    "loop_question_differs",
                    beat_id,
                    "the closing question is not the reviewed one",
                )
        summary.append({"beat_id": beat_id, "function": row.get("function"), "words": words})

    if total_words > min(MAX_TOTAL_WORDS, int(plan_record["total_word_budget"])):
        flag("chapter_over_budget", "", f"{total_words} words")
    ratio = round(glue_words / total_words, 4) if total_words else 0.0
    if ratio > MAX_GLUE_RATIO:
        findings.append(
            {"code": "glue_over_budget", "beat_id": "", "detail": f"glue ratio {ratio}"}
        )
    return {
        "schema": REPORT_SCHEMA,
        "brief_sha256": str(plan_record.get("brief_sha256") or ""),
        "passed": not findings,
        "word_count": total_words,
        "glue_words": glue_words,
        "glue_ratio": ratio,
        "beats": summary,
        "findings": findings,
    }
