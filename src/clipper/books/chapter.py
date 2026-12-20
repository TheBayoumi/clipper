"""Private, source-pinned chapter preproduction; never short Episode or visual rendering."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import math
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from clipper.stage_contracts import content_fingerprint

from . import (
    acquisition,
    chapter_hybrid,
    evaluation,
    model_profile,
    narration,
    pipeline_plan,
    prose_grounding,
    scripting,
    selected_scope,
    whole_book,
)

if TYPE_CHECKING:
    from .orchestrator import BookOrchestrator

PLAN_SCHEMA = "clipper-chapter-preproduction-run-v2"
BRIEF_SCHEMA = "clipper-chapter-brief-v2"
REVIEW_SCHEMA = "clipper-chapter-human-beat-review-v2"
ADAPT_SCHEMA = "clipper-chapter-adaptation-v1"
SCRIPT_SCHEMA = "clipper-chapter-script-graph-v1"
DIRECTION_SCHEMA = "clipper-chapter-continuity-shots-v2"
MAX_RAW_BYTES = 100_000
CHAT_TOKEN_RESERVE = 512
# Byte ceiling bounds retained private source metadata, not the model context.
# Real Qwen requests receive an independent exact pinned-tokenizer preflight.
MAX_SOURCE_BYTES = 163_840
MAX_SOURCE_UNITS = 64
ENTITY_ID = re.compile(r"[a-z][a-z0-9-]{1,60}\Z")
TEXT_STAGES = ("brief", "adaptation", "chapter_script", "chapter_direction")
TEXT_ARTIFACT_CONTRACT = "clipper-chapter-validated-text-artifact-v4"
LEGACY_REJECTION_EVIDENCE_CONTRACT = "clipper-chapter-original-validator-rejection-v1"
REJECTION_EVIDENCE_CONTRACT = "clipper-chapter-original-validator-rejection-v2"


class ChapterStop(ValueError):
    """Fail closed without exposing source or model output in public errors."""


STALE_AUDIT_REASON = "The existing human review cannot be reused with the current audit contract."
STALE_AUDIT_ACTION = "Run a fresh audit and obtain new human beat review."


class StaleReviewedAudit(ChapterStop):
    """The current audit cannot be verified for a previously reviewed brief."""


PHASE_DIAGNOSTICS: dict[type[Exception] | str, dict[str, str]] = {
    StaleReviewedAudit: {"reason": STALE_AUDIT_REASON, "next_action": STALE_AUDIT_ACTION},
    chapter_hybrid.OVERSIZED_AUDIT_SOURCE: {
        "reason": chapter_hybrid.OVERSIZED_AUDIT_SOURCE,
        "next_action": (
            "Start a fresh brief with an authorized unconstrained audit profile "
            "and obtain new human beat review."
        ),
    },
}


def phase_diagnostic(error: Exception) -> dict[str, object]:
    key: type[Exception] | str = type(error)
    if isinstance(error, chapter_hybrid.HybridStop) and str(error) == (
        chapter_hybrid.OVERSIZED_AUDIT_SOURCE
    ):
        key = chapter_hybrid.OVERSIZED_AUDIT_SOURCE
        if error.diagnostics:
            detail = error.diagnostics[0]
            return {
                **PHASE_DIAGNOSTICS[key],
                "source_id": detail["source_id"],
                "character_count": detail["character_count"],
            }
    return {**PHASE_DIAGNOSTICS.get(key, {})}


class ChapterHostBlocked(ChapterStop):
    """Known unavailable bounded private host; CLI may report a fixed status."""


class ChapterReviewPending(ChapterStop):
    """Missing, invalid, or insufficient human attestation; review stays open."""


@dataclass(frozen=True)
class ChapterPlan:
    brief_cpu: bool = False
    adaptation_cpu: bool = False
    script_cpu: bool = False
    direction_cpu: bool = False
    kokoro_cpu: bool = False
    max_scenes: int = 8
    max_words: int = 1000
    max_beats: int = 20
    max_shots_per_scene: int = 3
    max_new_tokens: int = 4096
    max_attempts_per_stage: int = 2
    max_runtime_seconds: int = 900
    voice: str = "af_heart"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Apply identical finite limits to manifest and direct Python plans."""
        flags = ("brief_cpu", "adaptation_cpu", "script_cpu", "direction_cpu", "kokoro_cpu")
        if any(type(getattr(self, name)) is not bool for name in flags):
            raise ChapterStop("chapter permissions must be explicit booleans")
        ranges = {
            "max_scenes": (2, 20),
            "max_words": (130, 2400),
            "max_beats": (2, 24),
            "max_shots_per_scene": (1, 4),
            "max_new_tokens": model_profile.output_bounds(),
            "max_attempts_per_stage": (1, 2),
            "max_runtime_seconds": (60, 900),
        }
        if any(
            type(getattr(self, name)) is not int or not low <= getattr(self, name) <= high
            for name, (low, high) in ranges.items()
        ):
            raise ChapterStop("chapter plan exceeds explicit finite limits")
        if type(self.voice) is not str or self.voice not in scripting.VOICES:
            raise ChapterStop("chapter plan voice is unsupported")

    @classmethod
    def from_manifest(cls, raw: object) -> ChapterPlan:
        defaults = cls()
        expected = {"schema", *defaults.__dataclass_fields__}
        if not isinstance(raw, dict) or set(raw) != expected or raw["schema"] != PLAN_SCHEMA:
            raise ChapterStop("invalid chapter plan schema")
        return cls(**{key: raw[key] for key in defaults.__dataclass_fields__})

    @property
    def fingerprint(self) -> str:
        return content_fingerprint(
            {
                "contract": PLAN_SCHEMA,
                **{key: getattr(self, key) for key in self.__dataclass_fields__},
                "model": scripting.SCRIPT_MODEL,
                "revision": scripting.SCRIPT_REVISION,
            }
        )


def _shape(obj: object, fields: set[str], code: str) -> dict[str, Any]:
    if not isinstance(obj, dict) or set(obj) != fields:
        raise ChapterStop(code)
    return cast(dict[str, Any], obj)


def _words(value: object, code: str, maximum: int = 1500) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ChapterStop(code)
    return value


def _items(value: object, maximum: int, code: str) -> list[Any]:
    if not isinstance(value, list) or len(value) > maximum:
        raise ChapterStop(code)
    return value


def _identity(value: object, code: str) -> str:
    if not isinstance(value, str) or ENTITY_ID.fullmatch(value) is None:
        raise ChapterStop(code)
    return value


def _unique(values: list[str], code: str) -> None:
    if len(set(values)) != len(values):
        raise ChapterStop(code)


def _full_source_scope(
    book: Any,
    scoped: whole_book.WorkPlan,
    ledger: dict[str, Any] | None,
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Retain every original canonical work unit, including zero-candidate units.

    Skipped/unrecovered reading blocks are interleaved as explicit gap markers,
    not treated as source-authenticated passages or silently eliminated.
    """
    by_unit: dict[tuple[str, int, str], list[str]] = {}
    for candidate in candidates:
        anchor = candidate["evidence_anchor"]
        key = (anchor["anchor"], anchor["word_offset"], anchor["text_sha256"])
        by_unit.setdefault(key, []).append(candidate["id"])
    units: list[dict[str, Any]] = []
    progress = (
        ledger["progress"]
        if ledger is not None
        else [{"status": "DIRECT_SOURCE_NO_MINING", "candidate_count": 0} for _ in scoped.units]
    )
    for work, record in zip(scoped.units, progress, strict=True):
        source_id = f"unit-{work.fingerprint}"
        ids = by_unit.pop((work.anchor, work.word_offset, work.text_sha256), [])
        units.append(
            {
                "source_id": source_id,
                "kind": "CANONICAL_WORK_UNIT",
                "original_parent_ordinal": work.ordinal,
                "unit_fingerprint": work.fingerprint,
                "anchor": work.anchor,
                "section_id": work.section_id,
                "source_path": work.source_path,
                "unit_word_offset": work.word_offset,
                "evidence_field": work.evidence_field,
                "origin": work.origin,
                "review_status": work.review_status,
                "research_link_status": work.research_link_status,
                "asset_sha256": work.asset_sha256,
                "text_sha256": work.text_sha256,
                "text": work.text,
                "candidate_ids": ids,
                "mining_status": record["status"],
                "mined_candidate_count": record["candidate_count"],
            }
        )
    if by_unit:
        raise ChapterStop("candidate annotation is not bound to an included source unit")
    gaps: list[dict[str, Any]] = []
    for offset, skipped in enumerate(scoped.skipped):
        gaps.append(
            {
                "source_id": "gap-"
                + content_fingerprint(
                    {
                        "parent_plan": scoped.parent_plan_fingerprint,
                        "skip_position": offset,
                        "metadata": skipped,
                    }
                ),
                "kind": "UNRECOVERED_OR_EMPTY_SOURCE_MARKER",
                **skipped,
                "text": "",
                "candidate_ids": [],
                "mining_status": "SKIPPED_UNRESOLVED",
            }
        )
    # Use the actual faithful block traversal, not a guessed ordinal for gaps.
    grouped: dict[tuple[str, str, str], list[str]] = {}
    for unit in units:
        key = (unit["section_id"], unit["anchor"], unit["source_path"])
        grouped.setdefault(key, []).append(unit["source_id"])
    skipped_grouped: dict[tuple[str, str, str], list[str]] = {}
    for gap in gaps:
        key = (gap["section_id"], gap["anchor"], gap["source_path"])
        skipped_grouped.setdefault(key, []).append(gap["source_id"])
    reading_order: list[str] = []
    for block in selected_scope.reading_blocks(book):
        if block.section_id not in scoped.section_ids:
            continue
        key = (block.section_id, block.anchor, block.source_path)
        if grouped.get(key):
            reading_order.extend(grouped.pop(key))
        elif skipped_grouped.get(key):
            reading_order.append(skipped_grouped[key].pop(0))
        else:
            raise ChapterStop("chapter faithful reading order has an unaccounted source block")
    if (
        grouped
        or any(skipped_grouped.values())
        or len(reading_order) != len(units) + len(gaps)
        or len(set(reading_order)) != len(reading_order)
    ):
        raise ChapterStop("chapter section has missing/duplicated faithful reading units")
    return units, gaps, reading_order


def _brief_validate(
    raw: object,
    units: list[dict[str, Any]],
    gaps: list[dict[str, Any]],
    plan: ChapterPlan,
) -> dict[str, Any]:
    obj = _shape(raw, {"argument", "beats", "coverage"}, "chapter brief schema")
    _words(obj["argument"], "chapter argument missing")
    source_by_id = {item["source_id"]: item for item in [*units, *gaps]}
    coverage = _items(obj["coverage"], len(source_by_id), "chapter unit coverage budget")
    decisions: dict[str, str] = {}
    for entry in coverage:
        item = _shape(
            entry, {"source_id", "decision", "reason"}, "chapter source unit coverage schema"
        )
        source_id = item["source_id"]
        if (
            source_id not in source_by_id
            or source_id in decisions
            or item["decision"] not in {"keep", "compress", "omit"}
        ):
            raise ChapterStop("chapter source unit coverage identity mismatch")
        if source_id.startswith("gap-") and item["decision"] != "omit":
            raise ChapterStop("unrecovered chapter source cannot be silently retained as text")
        _words(item["reason"], "chapter unit retention/omission needs a reason", 500)
        decisions[source_id] = item["decision"]
    if set(decisions) != set(source_by_id):
        raise ChapterStop("chapter brief silently omitted original source units or gaps")
    beats = _items(obj["beats"], plan.max_beats, "chapter beat limit")
    if len(beats) < 2:
        raise ChapterStop("chapter requires multiple source-bound beats")
    unit_index = {unit["source_id"]: unit for unit in units}
    included: set[str] = set()
    seen_spans: set[tuple[str, int, int]] = set()
    for index, entry in enumerate(beats, 1):
        beat = _shape(
            entry,
            {
                "beat_id",
                "unit_id",
                "span_start",
                "span_end",
                "quote",
                "candidate_id",
                "meaning",
                "qualification",
                "essential",
                "source_role",
            },
            "chapter source-span beat schema",
        )
        unit_id = beat["unit_id"]
        unit = unit_index.get(unit_id)
        if (
            beat["beat_id"] != f"beat-{index:02d}"
            or unit is None
            or decisions.get(unit_id) not in {"keep", "compress"}
        ):
            raise ChapterStop("chapter beat does not refer to a retained original source unit")
        start, stop = beat["span_start"], beat["span_end"]
        if (
            type(start) is not int
            or type(stop) is not int
            or not 0 <= start < stop <= len(unit["text"])
            or not 20 <= stop - start <= 700
            or beat["quote"] != unit["text"][start:stop]
            or (unit_id, start, stop) in seen_spans
        ):
            raise ChapterStop("chapter beat quote is not an exact canonical source span")
        candidate_id = beat["candidate_id"]
        if candidate_id is not None and candidate_id not in unit["candidate_ids"]:
            raise ChapterStop("chapter beat candidate annotation not bound to original unit")
        if type(beat["essential"]) is not bool or beat["source_role"] not in {
            "BOOK_ASSERTION",
            "AUTHOR_EXAMPLE",
        }:
            raise ChapterStop("chapter beat source role or essential flag invalid")
        _words(beat["meaning"], "chapter beat meaning missing", 500)
        if not isinstance(beat["qualification"], str) or len(beat["qualification"]) > 500:
            raise ChapterStop("chapter beat qualification malformed")
        included.add(unit_id)
        seen_spans.add((unit_id, start, stop))
    if included != {sid for sid, decision in decisions.items() if decision != "omit"}:
        raise ChapterStop("chapter retained a unit without an explicit source-span beat")
    return obj


def _review_validate(
    raw: object,
    brief: dict[str, Any],
    brief_identity: str,
    units: list[dict[str, Any]],
    gaps: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    doc = _shape(
        raw,
        {"schema", "brief_sha256", "reviewer", "decisions", "unit_decisions"},
        "chapter human review schema",
    )
    if doc["schema"] != REVIEW_SCHEMA or doc["brief_sha256"] != brief_identity:
        raise ChapterStop("chapter human review does not match generated brief")
    _words(doc["reviewer"], "chapter reviewer identifier required", 80)
    sources = {entry["source_id"]: entry for entry in [*units, *gaps]}
    covered = {entry["source_id"]: entry["decision"] for entry in brief["coverage"]}
    checked: set[str] = set()
    for entry in _items(doc["unit_decisions"], len(covered), "human source coverage limit"):
        decision = _shape(
            entry,
            {"source_id", "review", "decision", "reason", "qualifier_quote"},
            "human original-source unit review schema",
        )
        sid = decision["source_id"]
        if (
            sid not in covered
            or sid in checked
            or decision["decision"] != covered[sid]
            or decision["review"] not in {"accept_coverage", "reject_coverage"}
        ):
            raise ChapterStop("human source coverage decision identity mismatch")
        _words(decision["reason"], "human source coverage explanation required", 600)
        quote = decision["qualifier_quote"]
        if (
            not isinstance(quote, str)
            or len(quote) > 400
            or (quote and quote not in sources[sid]["text"])
        ):
            raise ChapterStop("human source coverage qualifier is not original text")
        if decision["decision"] == "omit" and quote and quote not in decision["reason"]:
            raise ChapterStop("omitted qualified source unit needs explicit reviewer disposition")
        if decision["review"] != "accept_coverage":
            raise ChapterStop("human rejected chapter unit coverage; revised brief required")
        checked.add(sid)
    if checked != set(covered):
        raise ChapterStop("human review did not assess all original and skipped source units")
    beats = {entry["beat_id"]: entry for entry in brief["beats"]}
    decisions: dict[str, dict[str, Any]] = {}
    for item in _items(doc["decisions"], len(beats), "chapter beat review size mismatch"):
        choice = _shape(
            item,
            {"beat_id", "decision", "reason", "qualifier_quote"},
            "chapter human beat review schema",
        )
        bid = choice["beat_id"]
        if (
            bid not in beats
            or bid in decisions
            or choice["decision"] not in {"support_attested", "reject"}
        ):
            raise ChapterStop("chapter human review has duplicate or unknown beat decisions")
        _words(choice["reason"], "human beat support reason required", 600)
        qualifier = choice["qualifier_quote"]
        context = sources[beats[bid]["unit_id"]]["text"]
        if (
            not isinstance(qualifier, str)
            or len(qualifier) > 400
            or (qualifier and qualifier not in context)
        ):
            raise ChapterStop("human beat qualifier must quote original source unit")
        decisions[bid] = choice
    if set(decisions) != set(beats):
        raise ChapterStop("chapter requires a human decision for every sourced beat")
    return doc, decisions


def _adapt_validate(
    raw: object,
    brief: dict[str, Any],
    decisions: dict[str, dict[str, Any]],
    plan: ChapterPlan,
    human_review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    obj = _shape(
        raw,
        {
            "throughline",
            "narrative_form",
            "choice_reason",
            "beats",
            "characters",
            "locations",
            "props",
        },
        "chapter adaptation schema",
    )
    for key in ("throughline", "choice_reason"):
        _words(obj[key], "chapter throughline/creative rationale missing")
    if obj["narrative_form"] not in {
        "DRAMATIZED_ILLUSTRATION",
        "DOCUMENTARY_OBSERVATION",
        "CONCEPTUAL_SEQUENCE",
    }:
        raise ChapterStop("chapter narrative form must be explicit")
    source_beats = {x["beat_id"]: x for x in brief["beats"]}
    coverage: dict[str, str] = {}
    for entry in _items(obj["beats"], plan.max_beats, "chapter adaptation beat limit"):
        beat = _shape(
            entry,
            {"beat_id", "decision", "reason", "qualification", "illustration"},
            "chapter adaptation coverage schema",
        )
        bid = beat["beat_id"]
        if (
            bid not in source_beats
            or bid in coverage
            or beat["decision"] not in {"keep", "compress", "omit"}
        ):
            raise ChapterStop("chapter adaptation has unknown/duplicate beat")
        _words(beat["reason"], "chapter adaptation needs a retention/omission reason", 500)
        if beat["illustration"] not in {"BOOK_GROUNDED", "INVENTED_ILLUSTRATION"}:
            raise ChapterStop("chapter adaptation fiction label missing")
        qualifier = decisions[bid]["qualifier_quote"]
        original_qualification = source_beats[bid]["qualification"]
        if (
            not isinstance(beat["qualification"], str)
            or (qualifier and qualifier not in beat["qualification"])
            or (original_qualification and original_qualification not in beat["qualification"])
            or len(beat["qualification"]) > 600
        ):
            raise ChapterStop("chapter adaptation lost reviewer-attested qualification")
        if (
            decisions[bid]["decision"] == "support_attested"
            and beat["decision"] == "omit"
            and (qualifier or original_qualification)
        ):
            raise ChapterStop(
                "qualified supported beat requires narrated preservation or new review"
            )
        if decisions[bid]["decision"] == "reject" and beat["decision"] != "omit":
            raise ChapterStop("human-rejected chapter beat cannot become a scene")
        if source_beats[bid]["essential"] and (
            decisions[bid]["decision"] == "support_attested" and beat["decision"] == "omit"
        ):
            raise ChapterStop("essential source beat cannot be omitted without new review")
        coverage[bid] = beat["decision"]
    if (
        set(coverage) != set(source_beats)
        or sum(decision in {"keep", "compress"} for decision in coverage.values()) < 2
    ):
        raise ChapterStop("chapter adaptation silently omitted its source throughline")
    # A reviewed KEEP/COMPRESS source unit may not vanish when its last
    # nonessential beat is dropped. That needs a revised brief and new review.
    if "coverage" in brief:
        if human_review is None:
            raise ChapterStop("chapter adaptation requires reviewed original-unit coverage")
        unit_reviews = _items(
            human_review["unit_decisions"],
            len(brief["coverage"]),
            "chapter adaptation review missing original source units",
        )
        by_unit: dict[str, dict[str, Any]] = {}
        for item in unit_reviews:
            sid = item["source_id"]
            if sid in by_unit:
                raise ChapterStop("chapter adaptation duplicated original-unit review")
            by_unit[sid] = item
        for entry in brief["coverage"]:
            sid = entry["source_id"]
            decision = by_unit.get(sid)
            if (
                decision is None
                or decision["review"] != "accept_coverage"
                or decision["decision"] != entry["decision"]
            ):
                raise ChapterStop("chapter adaptation contradicts reviewed source-unit treatment")
            source_beats_for_unit = [
                beat["beat_id"] for beat in brief["beats"] if beat["unit_id"] == sid
            ]
            retained = any(coverage[bid] in {"keep", "compress"} for bid in source_beats_for_unit)
            if entry["decision"] in {"keep", "compress"} and not retained:
                raise ChapterStop(
                    "chapter adaptation dropped last beat of human-retained source unit"
                )
            if entry["decision"] == "omit" and retained:
                raise ChapterStop("chapter adaptation revived omitted source unit")
        if set(by_unit) != {entry["source_id"] for entry in brief["coverage"]}:
            raise ChapterStop("chapter adaptation review omitted original source units")
    identities: set[str] = set()
    for key, ceiling in (("characters", 12), ("locations", 12), ("props", 16)):
        entries = _items(obj[key], ceiling, "chapter continuity registry size exceeded")
        for entry in entries:
            person = _shape(entry, {"id", "name", "initial_state"}, "chapter entity schema")
            entity_id = _identity(person["id"], "chapter entity identifier invalid")
            if entity_id in identities:
                raise ChapterStop("chapter entity identities must be globally unique")
            identities.add(entity_id)
            _words(person["name"], "chapter entity name missing", 120)
            _words(person["initial_state"], "chapter entity initial state missing", 220)
    if not obj["locations"] or not (obj["characters"] or obj["props"]):
        raise ChapterStop("chapter direction requires a location and a visible actor/prop")
    return obj


def _script_validate(
    raw: object,
    adaptation: dict[str, Any],
    decisions: dict[str, dict[str, Any]],
    plan: ChapterPlan,
    *,
    brief: dict[str, Any] | None = None,
    human_review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    obj = _shape(raw, {"title", "scenes"}, "chapter script schema")
    _words(obj["title"], "chapter title missing", 140)
    scenes = _items(obj["scenes"], plan.max_scenes, "chapter scene budget")
    if len(scenes) < 2:
        raise ChapterStop("chapter needs a connected multi-scene argument")
    adapted = {x["beat_id"]: x for x in adaptation["beats"]}
    allowed = {bid for bid, x in adapted.items() if x["decision"] in {"keep", "compress"}}
    original = {x["beat_id"]: x for x in brief["beats"]} if brief is not None else {}
    reviewed_units = (
        {x["source_id"]: x for x in human_review["unit_decisions"]}
        if human_review is not None
        else {}
    )
    characters = {x["id"] for x in adaptation["characters"]}
    locations = {x["id"] for x in adaptation["locations"]}
    observed: set[str] = set()
    words = 0
    for i, entry in enumerate(scenes):
        scene = _shape(
            entry,
            {
                "scene_id",
                "previous_id",
                "next_id",
                "purpose",
                "action",
                "environment_id",
                "narration",
                "dialogue",
                "beat_ids",
                "illustration_label",
                "transition",
                "consequence",
            },
            "chapter scene schema",
        )
        if (
            not isinstance(scene["environment_id"], str)
            or scene["scene_id"] != f"scene-{i + 1:02d}"
            or scene["previous_id"] != (f"scene-{i:02d}" if i else None)
            or scene["next_id"] != (f"scene-{i + 2:02d}" if i + 1 < len(scenes) else None)
            or scene["environment_id"] not in locations
        ):
            raise ChapterStop("chapter scene graph has broken links or locations")
        for key in ("purpose", "action", "narration", "transition", "consequence"):
            _words(scene[key], "chapter scene needs causal narrative content", 3200)
        if not isinstance(scene["illustration_label"], str) or scene["illustration_label"] not in {
            "SOURCE_ACCOUNT",
            "INVENTED_ILLUSTRATION",
        }:
            raise ChapterStop("chapter illustration factual/fiction label missing")
        beat_ids = _items(scene["beat_ids"], len(allowed), "chapter scene source coverage")
        if (
            not beat_ids
            or not all(isinstance(bid, str) for bid in beat_ids)
            or len(set(beat_ids)) != len(beat_ids)
            or any(bid not in allowed for bid in beat_ids)
        ):
            raise ChapterStop("chapter scene cites omitted/unknown source beats")
        observed.update(beat_ids)
        if scene["illustration_label"] == "SOURCE_ACCOUNT" and any(
            adapted[bid]["illustration"] == "INVENTED_ILLUSTRATION" for bid in beat_ids
        ):
            raise ChapterStop("chapter scene cannot relabel invented adaptation as source account")
        for bid in beat_ids:
            qualifiers = [
                decisions[bid]["qualifier_quote"],
                adapted[bid]["qualification"],
            ]
            if bid in original:
                qualifiers.append(original[bid]["qualification"])
                parent_unit = original[bid]["unit_id"]
                if parent_unit in reviewed_units:
                    qualifiers.append(reviewed_units[parent_unit]["qualifier_quote"])
            if any(qualifier and qualifier not in scene["narration"] for qualifier in qualifiers):
                raise ChapterStop("chapter narration lost source/adaptation/review qualification")
        dialogue = _items(scene["dialogue"], 2, "chapter dialogue budget")
        if dialogue and scene["illustration_label"] != "INVENTED_ILLUSTRATION":
            raise ChapterStop("invented chapter dialogue cannot be framed as author fact")
        for spoken in dialogue:
            utterance = _shape(
                spoken, {"speaker_id", "text", "fiction_label"}, "chapter dialogue schema"
            )
            if (
                not isinstance(utterance["speaker_id"], str)
                or (utterance["speaker_id"] not in characters)
                or (utterance["fiction_label"] != "INVENTED_DIALOGUE")
            ):
                raise ChapterStop("chapter dialogue has unknown voice/fiction authority")
            _words(utterance["text"], "chapter dialogue must be substantive", 800)
        words += len(scene["narration"].split())
        words += sum(len(x["text"].split()) for x in dialogue)
    if observed != allowed or words < 130 or words > plan.max_words:
        raise ChapterStop("chapter script misses source beats or violates chapter word budget")
    return obj


def _timings(
    script: dict[str, Any], plan: ChapterPlan, audio: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Audio timing retains integer PCM offsets; seconds are 6-digit projections."""
    output: list[dict[str, Any]] = []
    start = 0.0
    sample_cursor = 0
    for scene in script["scenes"]:
        if audio is None:
            word_count = len(scene["narration"].split()) + sum(
                len(v["text"].split()) for v in scene["dialogue"]
            )
            duration = max(1.0, word_count * 60.0 / 140.0)
            end = round(start + duration, 6)
            scene_start = round(start, 6)
            scene_duration = round(end - scene_start, 6)
        else:
            utterances = [x for x in audio if x["scene_id"] == scene["scene_id"]]
            if not utterances:
                raise ChapterStop("chapter audio track missing an utterance duration")
            scene_start_sample = sample_cursor
            for utterance in utterances:
                if (
                    utterance["sample_rate"] != 24000
                    or type(utterance["samples"]) is not int
                    or utterance["samples"] <= 0
                    or utterance["start_sample"] != sample_cursor
                    or utterance["end_sample"] != sample_cursor + utterance["samples"]
                ):
                    raise ChapterStop("chapter audio sample offsets are discontinuous")
                sample_cursor = utterance["end_sample"]
            scene_start = round(scene_start_sample / 24000, 6)
            end = round(sample_cursor / 24000, 6)
            scene_duration = round((sample_cursor - scene_start_sample) / 24000, 6)
        output.append(
            {
                "scene_id": scene["scene_id"],
                "start_seconds": scene_start,
                "end_seconds": end,
                "duration_seconds": scene_duration,
                "basis": "MEASURED_WAV" if audio is not None else "NO_AUDIO_ESTIMATE",
                "start_sample": scene_start_sample if audio is not None else None,
                "end_sample": sample_cursor if audio is not None else None,
                "sample_rate": 24000 if audio is not None else None,
            }
        )
        start = end
    if start > plan.max_runtime_seconds:
        raise ChapterStop("chapter exceeds finite narrative runtime allowance")
    return output


def _direction_validate(
    raw: object,
    script: dict[str, Any],
    adaptation: dict[str, Any],
    timings: list[dict[str, Any]],
    plan: ChapterPlan,
) -> dict[str, Any]:
    obj = _shape(raw, {"shots"}, "chapter shot schema")
    shots = _items(
        obj["shots"], plan.max_scenes * plan.max_shots_per_scene, "chapter shot budget exceeded"
    )
    characters = {x["id"]: x["initial_state"] for x in adaptation["characters"]}
    props = {x["id"]: x["initial_state"] for x in adaptation["props"]}
    locations = {x["id"] for x in adaptation["locations"]}
    current = {**characters, **props}
    if not shots:
        raise ChapterStop("chapter direction returned no shots")
    index = 0
    previous_end = 0.0
    for i, scene in enumerate(script["scenes"]):
        scene_timing = timings[i]
        scene_shots = [
            shot
            for shot in shots
            if isinstance(shot, dict) and shot.get("scene_id") == scene["scene_id"]
        ]
        if not 1 <= len(scene_shots) <= plan.max_shots_per_scene:
            raise ChapterStop("chapter scene missing bounded visual action shots")
        changed = False
        for shot in scene_shots:
            index += 1
            shot = _shape(
                shot,
                {
                    "shot_id",
                    "scene_id",
                    "purpose",
                    "action",
                    "environment_id",
                    "camera",
                    "transition",
                    "entity_ids",
                    "state_before",
                    "state_after",
                    "start_seconds",
                    "end_seconds",
                },
                "chapter shot fields malformed",
            )
            if (
                shot["shot_id"] != f"shot-{index:03d}"
                or shot["scene_id"] != scene["scene_id"]
                or shot["environment_id"] not in locations
                or shot["environment_id"] != scene["environment_id"]
            ):
                raise ChapterStop("chapter shot has orphan ID or unknown location")
            for key in ("purpose", "action", "camera", "transition"):
                _words(shot[key], "chapter shot lacks concrete action/camera", 400)
            entities = _items(shot["entity_ids"], 16, "chapter shot entity budget")
            if (
                not entities
                or len(set(entities)) != len(entities)
                or any(entity not in current for entity in entities)
            ):
                raise ChapterStop("chapter shot refers to unknown or duplicated entity")
            before = shot["state_before"]
            after = shot["state_after"]
            if (
                not isinstance(before, dict)
                or not isinstance(after, dict)
                or (set(before) != set(entities) or set(after) != set(entities))
            ):
                raise ChapterStop("chapter continuity state ledger keys mismatch")
            for entity in entities:
                if before[entity] != current[entity]:
                    raise ChapterStop("chapter shot continuity prior state impossible")
                _words(after[entity], "chapter shot post-action state missing", 220)
                changed |= after[entity] != current[entity]
                current[entity] = after[entity]
            start, end = shot["start_seconds"], shot["end_seconds"]
            if (
                type(start) not in (int, float)
                or type(end) not in (int, float)
                or not math.isfinite(start)
                or not math.isfinite(end)
                or round(start, 6) != start
                or round(end, 6) != end
                or start != previous_end
                or not start < end
                or end > scene_timing["end_seconds"]
                or start < scene_timing["start_seconds"]
            ):
                raise ChapterStop("chapter shot timing gap, overlap or scene boundary error")
            previous_end = end
        if not changed or previous_end != scene_timing["end_seconds"]:
            raise ChapterStop("chapter scene has no state-changing action or incomplete timing")
    if index != len(shots) or previous_end != timings[-1]["end_seconds"]:
        raise ChapterStop("chapter direction includes orphan shots or incomplete timeline")
    canonical = [
        shot
        for scene in script["scenes"]
        for shot in shots
        if shot["scene_id"] == scene["scene_id"]
    ]
    if any(a is not b for a, b in zip(shots, canonical, strict=True)):
        raise ChapterStop("chapter shot output is not in canonical source scene order")
    return obj


def _request(
    stage: str, payload: dict[str, Any], plan: ChapterPlan, *, exact_context: bool = False
) -> dict[str, object]:
    descriptions = {
        "brief": "Produce a source-bound argument with candidate coverage and grounded beats. "
        "Keep uncertainty; OMIT means explicit loss, not approval.",
        "adaptation": "Create a connected causal adaptation, preserving essential beats "
        "and qualifiers. Label invented illustration as fiction, never author fact.",
        "chapter_script": "Write ordered linked action scenes with substantive narration. "
        "Do NOT use short-form Episode, presenter slides or sentence compaction.",
        "chapter_direction": "Generate contiguous timed shots and explicit entity state "
        "transitions that enact the scene mechanisms; no video assets.",
    }
    contract_shapes: dict[str, object] = {
        "brief": {
            "argument": "one narrow defensible chapter argument",
            "beats": [
                {
                    "beat_id": "beat-01",
                    "unit_id": "<exact canonical unit-... source_id>",
                    "span_start": 0,
                    "span_end": 70,
                    "quote": "<exact original unit text substring>",
                    "candidate_id": "<optional mined candidate ID or null>",
                    "meaning": "<narrow source-grounded argument/example/contrast>",
                    "qualification": "<limitations or empty if no stated qualifier>",
                    "essential": True,
                    "source_role": "BOOK_ASSERTION or AUTHOR_EXAMPLE",
                }
            ],
            "coverage": [
                {
                    "source_id": "<every scoped original source unit or gap ID>",
                    "decision": "keep or compress or omit",
                    "reason": "<source-grounded reason, including zero-candidate units>",
                }
            ],
        },
        "adaptation": {
            "throughline": "<one causal story through all supported beats>",
            "narrative_form": "DRAMATIZED_ILLUSTRATION or DOCUMENTARY_OBSERVATION "
            "or CONCEPTUAL_SEQUENCE",
            "choice_reason": "<why this form honestly serves the chapter>",
            "beats": [
                {
                    "beat_id": "<each source beat>",
                    "decision": "keep or compress or omit",
                    "reason": "<specific omission/retention reason>",
                    "qualification": "<full attested qualifier, if present>",
                    "illustration": "BOOK_GROUNDED or INVENTED_ILLUSTRATION",
                }
            ],
            "characters": [
                {"id": "worker-one", "name": "Worker", "initial_state": "standing at the bench"}
            ],
            "locations": [
                {"id": "workshop", "name": "Workshop", "initial_state": "well-lit workbench"}
            ],
            "props": [{"id": "checklist", "name": "Paper checklist", "initial_state": "unmarked"}],
        },
        "chapter_script": {
            "title": "<chapter film title>",
            "scenes": [
                {
                    "scene_id": "scene-01",
                    "previous_id": None,
                    "next_id": "scene-02",
                    "purpose": "<specific dramatic purpose>",
                    "action": "<visible physical action with consequence>",
                    "environment_id": "<registered location id>",
                    "narration": "<complete original narration, not a short clip>",
                    "dialogue": [
                        {
                            "speaker_id": "<registered character ID>",
                            "text": "<invented dialogue>",
                            "fiction_label": "INVENTED_DIALOGUE",
                        }
                    ],
                    "beat_ids": ["beat-01"],
                    "illustration_label": "INVENTED_ILLUSTRATION",
                    "transition": "<causal link from previous/to next>",
                    "consequence": "<what changed due to this action>",
                }
            ],
        },
        "chapter_direction": {
            "shots": [
                {
                    "shot_id": "shot-001",
                    "scene_id": "scene-01",
                    "purpose": "<how this shot explains the mechanism>",
                    "action": "<concrete visible action>",
                    "environment_id": "<registered scene location>",
                    "camera": "<framing and motion>",
                    "transition": "<reason for transition>",
                    "entity_ids": ["checklist"],
                    "state_before": {"checklist": "unmarked"},
                    "state_after": {"checklist": "marked with missing tool"},
                    "start_seconds": 0.0,
                    "end_seconds": 6.0,
                }
            ],
        },
    }
    # Every stage must fit the complete prompt plus its full output reservation.
    # UTF-8 bytes upper-bound byte-level BPE token counts; no tokenizer/model
    # initialization, network or truncation occurs during this conservative test.
    system_message = (
        descriptions[stage]
        + " Return one strict JSON object only; obey the response_contract schema. "
        "Examples describe structure, not book facts to copy. "
        + (
            "Cover every original source unit and gap with explicit reasons; "
            "tie each sourced beat to exact original unit offsets and quote bytes. "
            if stage == "brief"
            else ""
        )
        + "Never convert invented illustrations into author history. "
        "Human semantic review and permission checks remain mandatory."
    )
    user_message = json.dumps(
        {"input": payload, "response_contract": contract_shapes[stage]},
        ensure_ascii=False,
        sort_keys=True,
    )
    bound = (
        len(system_message.encode("utf-8")) + len(user_message.encode("utf-8")) + CHAT_TOKEN_RESERVE
    )
    if not exact_context and bound + plan.max_new_tokens > model_profile.active().context_window:
        raise ChapterStop(
            "complete chapter source+context+reserved output exceeds conservative "
            "pinned model context; freeze a narrower exact canonical section"
        )
    return {
        "model": scripting.SCRIPT_MODEL,
        "revision": scripting.SCRIPT_REVISION,
        "seed": 42,
        "max_new_tokens": plan.max_new_tokens,
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
    }


def _claim(root: Path, marker: Path, request_key: str, attempt: int) -> str:
    """Exclusive local-filesystem reservation; a partial write stays unresolved.

    O_EXCL chooses a single process/thread on a filesystem honoring exclusive
    creation. This is not a distributed lease or an execution timeout.
    """
    acquisition._private_directory(marker.parent, private_root=root)
    owner = uuid4().hex
    record = evaluation._json_bytes(
        {
            "request_key": request_key,
            "attempt": attempt,
            "owner": owner,
            "status": "STARTED_UNRESOLVED",
        }
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(marker, flags, 0o600)
    except FileExistsError:
        raise ChapterStop("chapter attempt has prior unresolved reservation") from None
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(record)
        handle.flush()
        os.fsync(handle.fileno())
    return owner


def _verified_owner(root: Path, marker: Path, key: str, attempt: int, owner: str) -> None:
    try:
        claim_bytes = evaluation._read(marker, 2048)
        started = whole_book.load_strict_reply(claim_bytes)
        if claim_bytes != evaluation._json_bytes(started):
            raise ChapterStop("chapter attempt reservation is noncanonical")
    except (ValueError, TypeError, OSError):
        raise ChapterStop("chapter cached attempt has ambiguous reservation") from None
    expected = {
        "request_key": key,
        "attempt": attempt,
        "owner": owner,
        "status": "STARTED_UNRESOLVED",
    }
    if (
        type(attempt) is not int
        or attempt < 1
        or not isinstance(started, dict)
        or type(started.get("attempt")) is not int
        or started != expected
    ):
        raise ChapterStop("chapter cached attempt owner mismatch")


def _validator_rejection_digest(error: BaseException, *, legacy: bool = False) -> str:
    """Commit only a digest of the original source-bound validation failure."""
    error_type = f"{type(error).__module__}.{type(error).__qualname__}"
    message = str(error)[:4096]
    if legacy:
        return hashlib.sha256(f"{error_type}:{message}".encode()).hexdigest()
    material = {"contract_version": 2, "error_type": error_type, "message": message}
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf-8")).hexdigest()


def _rejection_evidence(
    directory: Path,
    request_key: str,
    attempt: int,
    owner: str,
    raw_sha256: str,
    error: BaseException,
) -> dict[str, object]:
    """Bind the real rejection to the exact claim, request and private raw bytes."""
    claim_digest = hashlib.sha256(
        evaluation._read(directory / f"started-{attempt}.json", 2048)
    ).hexdigest()
    return {
        "contract": REJECTION_EVIDENCE_CONTRACT,
        "request_key": request_key,
        "attempt": attempt,
        "owner": owner,
        "raw_sha256": raw_sha256,
        "claim_sha256": claim_digest,
        "failure_type": type(error).__name__,
        "failure_sha256": _validator_rejection_digest(error),
    }


def _verified_rejected_attempt(
    root: Path,
    directory: Path,
    key: str,
    attempt: int,
    max_attempts: int,
    validate: Callable[[object], dict[str, Any]],
    expected_owner: str | None = None,
    *,
    recovery_evidence_only: bool = False,
) -> None:
    """Verify original rejection, or its immutable source-bound runtime receipt."""
    try:
        if (
            type(attempt) is not int
            or type(max_attempts) is not int
            or not 1 <= attempt < max_attempts
        ):
            raise ChapterStop("chapter prior attempt outside active retry budget")
        claim_path = directory / f"started-{attempt}.json"
        claim_bytes = evaluation._read(claim_path, 2048)
        claim = _shape(
            whole_book.load_strict_reply(claim_bytes),
            {"request_key", "attempt", "owner", "status"},
            "chapter prior attempt claim schema",
        )
        owner = claim["owner"]
        if (
            claim_bytes != evaluation._json_bytes(claim)
            or type(claim["attempt"]) is not int
            or claim["attempt"] != attempt
            or claim["request_key"] != key
            or claim["status"] != "STARTED_UNRESOLVED"
            or not isinstance(owner, str)
            or re.fullmatch(r"[0-9a-f]{32}", owner) is None
            or (expected_owner is not None and owner != expected_owner)
        ):
            raise ChapterStop("chapter prior attempt claim identity mismatch")
        _verified_owner(root, claim_path, key, attempt, owner)

        raw_bytes = evaluation._read(directory / f"raw-{attempt}.json", MAX_RAW_BYTES * 6 + 2048)
        raw_record = _shape(
            whole_book.load_strict_reply(raw_bytes),
            {"attempt", "owner", "raw", "sha256"},
            "chapter prior raw record schema",
        )
        response = raw_record["raw"]
        raw_digest = raw_record["sha256"]
        if (
            raw_bytes != evaluation._json_bytes(raw_record)
            or type(raw_record["attempt"]) is not int
            or raw_record["attempt"] != attempt
            or raw_record["owner"] != owner
            or not isinstance(response, str)
            or len(response.encode("utf-8")) > MAX_RAW_BYTES
            or not isinstance(raw_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", raw_digest) is None
            or hashlib.sha256(response.encode("utf-8")).hexdigest() != raw_digest
        ):
            raise ChapterStop("chapter prior raw attempt identity mismatch")

        failed_bytes = evaluation._read(directory / f"failed-{attempt}.json", 2048)
        failed = whole_book.load_strict_reply(failed_bytes)
        fields = {"attempt", "owner", "status"}
        has_evidence = isinstance(failed, dict) and set(failed) == fields | {"validation_evidence"}
        if (
            not isinstance(failed, dict)
            or (set(failed) != fields and not has_evidence)
            or failed_bytes != evaluation._json_bytes(failed)
            or type(failed["attempt"]) is not int
            or failed["attempt"] != attempt
            or failed["owner"] != owner
            or failed["status"] != "SCHEMA_OR_SOURCE_REJECTED"
        ):
            raise ChapterStop("chapter prior attempt was not a retry-eligible rejection")
        if has_evidence:
            evidence = _shape(
                failed["validation_evidence"],
                {
                    "contract",
                    "request_key",
                    "attempt",
                    "owner",
                    "raw_sha256",
                    "claim_sha256",
                    "failure_type",
                    "failure_sha256",
                },
                "chapter original-validator rejection receipt invalid",
            )
            if (
                evidence["contract"]
                not in (REJECTION_EVIDENCE_CONTRACT, LEGACY_REJECTION_EVIDENCE_CONTRACT)
                or evidence["request_key"] != key
                or type(evidence["attempt"]) is not int
                or evidence["attempt"] != attempt
                or evidence["owner"] != owner
                or evidence["raw_sha256"] != raw_digest
                or evidence["claim_sha256"] != hashlib.sha256(claim_bytes).hexdigest()
                or evidence["failure_type"]
                not in {
                    "ValueError",
                    "JSONDecodeError",
                    "UnicodeDecodeError",
                    # load_strict_reply raises this ValueError subclass for duplicate keys.
                    "BookMiningError",
                    "TypeError",
                    "KeyError",
                    "RecursionError",
                    "ChapterStop",
                    # Hybrid validators raise HybridStop (a ValueError subclass); without
                    # it a first rejection could never be followed by the second attempt.
                    "HybridStop",
                    "ClaimConflict",
                }
                or not isinstance(evidence["failure_sha256"], str)
                or re.fullmatch(r"[0-9a-f]{64}", evidence["failure_sha256"]) is None
            ):
                raise ChapterStop("chapter prior original rejection evidence changed")
        elif recovery_evidence_only:
            # Old status-only failures remain replayable by the real validator,
            # but cannot be independently attested by offline recovery.
            raise ChapterStop("chapter original rejection proof unavailable for recovery")

        if not recovery_evidence_only:
            # Production replay must still independently rerun the ORIGINAL
            # source-bound validator; a receipt never replaces this check.
            try:
                validate(whole_book.load_strict_reply(response))
            except (ValueError, TypeError, KeyError, RecursionError) as error:
                if has_evidence and (
                    evidence["failure_type"] != type(error).__name__
                    or evidence["failure_sha256"]
                    != _validator_rejection_digest(
                        error, legacy=evidence["contract"] == LEGACY_REJECTION_EVIDENCE_CONTRACT
                    )
                ):
                    raise ChapterStop("chapter rejection differs from original validator") from None
            else:
                raise ChapterStop("chapter prior recorded rejection is not reproducible")
    except (ValueError, TypeError, KeyError, OSError, RecursionError, OverflowError):
        raise ChapterStop("chapter prior attempt history cannot be verified") from None


def _text_artifact_identity(
    stage: str,
    request_key: str,
    provenance: str,
    raw_sha256: str,
    payload_sha256: str,
    token_receipt: dict[str, object] | None = None,
    prior_rejection_sha256: str | None = None,
    attempt_request: dict[str, object] | None = None,
) -> str:
    return content_fingerprint(
        {
            "validator_contract": TEXT_ARTIFACT_CONTRACT,
            "stage": stage,
            "request_key": request_key,
            "provenance": provenance,
            "raw_sha256": raw_sha256,
            "payload_sha256": payload_sha256,
            "token_receipt": token_receipt,
            **(
                {"prior_rejection_sha256": prior_rejection_sha256}
                if prior_rejection_sha256 is not None
                else {}
            ),
            **({"attempt_request": attempt_request} if attempt_request is not None else {}),
        }
    )


def _valid_token_receipt(receipt: object, budget: int) -> bool:
    return (
        isinstance(receipt, dict)
        and set(receipt)
        == {"raw_sha256", "generated_token_count", "terminal_token_id", "eos_decision"}
        and isinstance(receipt["raw_sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", receipt["raw_sha256"]) is not None
        and type(receipt["generated_token_count"]) is int
        and 1 <= receipt["generated_token_count"] <= budget
        and type(receipt["terminal_token_id"]) is int
        and receipt["terminal_token_id"] >= 0
        and receipt["eos_decision"] == "EOS_VERIFIED"
    )


def _merged_token_receipt_valid(
    receipt: dict[str, object], stage: str, result: dict[str, Any], budget: int
) -> bool:
    chunks = receipt.get("chunks")
    beats = result.get("beats")
    size = chapter_hybrid.RECONCILE_CHUNK_SIZE
    return (
        stage == "hybrid_reconcile"
        and "reconciliation_proposal_identity" in result
        and set(receipt) == {"raw_sha256", "chunks"}
        and isinstance(beats, list)
        and isinstance(chunks, list)
        and len(chunks) == (len(beats) + size - 1) // size > 0
        and all(
            isinstance(chunk, dict)
            and set(chunk) == {"attempts", "token_receipt"}
            and type(chunk["attempts"]) is int
            and 1 <= chunk["attempts"] <= chapter_hybrid.RECONCILE_CHUNK_ATTEMPTS
            and _valid_token_receipt(chunk["token_receipt"], budget)
            for chunk in chunks
        )
    )


def _token_receipt(response: scripting.PinnedQwenRawReceipt) -> dict[str, object]:
    return {
        "raw_sha256": response.raw_sha256,
        "generated_token_count": response.generated_token_count,
        "terminal_token_id": response.terminal_token_id,
        "eos_decision": response.eos_decision,
    }


def _verified_text_artifact(
    root: Path,
    directory: Path,
    stage: str,
    request_key: str,
    provenance: str,
    validate: Callable[[object], dict[str, Any]],
    max_attempts: int,
    max_new_tokens: int,
    *,
    recovery_evidence_only: bool = False,
    retry_builder: Callable[[dict[str, object]], tuple[dict[str, object], str]] | None = None,
) -> tuple[dict[str, Any], str]:
    """Require exact raw, validated bytes, schema and exclusive owner on replay."""
    try:
        validated_bytes = evaluation._read(directory / "validated.json")
        raw_envelope = whole_book.load_strict_reply(validated_bytes)
        envelope_fields = {
            "request_key",
            "provenance",
            "contract",
            "validator_contract",
            "payload",
            "owner",
            "attempt",
            "raw_sha256",
            "payload_sha256",
            "token_receipt",
            "artifact_identity",
        }
        if isinstance(raw_envelope, dict) and "prior_rejection_sha256" in raw_envelope:
            envelope_fields.add("prior_rejection_sha256")
        if isinstance(raw_envelope, dict) and "attempt_request" in raw_envelope:
            envelope_fields.add("attempt_request")
        saved = _shape(
            raw_envelope, envelope_fields, "chapter cached text artifact schema mismatch"
        )
        if validated_bytes != evaluation._json_bytes(saved):
            raise ChapterStop("chapter validated artifact has noncanonical envelope bytes")
        attempt = saved["attempt"]
        if (
            saved["request_key"] != request_key
            or saved["contract"] != stage
            or saved["validator_contract"] != TEXT_ARTIFACT_CONTRACT
            or saved["provenance"] != provenance
            or type(attempt) is not int
            or not 1 <= attempt <= max_attempts
            or not isinstance(saved["owner"], str)
            or re.fullmatch(r"[0-9a-f]{32}", saved["owner"]) is None
            or not isinstance(saved["raw_sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", saved["raw_sha256"]) is None
            or not isinstance(saved["payload_sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", saved["payload_sha256"]) is None
        ):
            raise ChapterStop("chapter cached text artifact identity mismatch")
        prior_digest = saved.get("prior_rejection_sha256")
        if (
            prior_digest is not None
            and (
                attempt != 2
                or not isinstance(prior_digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", prior_digest) is None
            )
        ) or (recovery_evidence_only and attempt > 1 and prior_digest is None):
            raise ChapterStop("chapter winning attempt missing bound original rejection")
        attempt_request = saved.get("attempt_request")
        resolved_budget = max_new_tokens
        if "attempt_request" in saved and attempt_request is None:
            raise ChapterStop("chapter retry request receipt is malformed")
        if (
            attempt_request is None
            and retry_builder is not None
            and attempt > 1
            and not recovery_evidence_only
        ):
            # Under feedback-enabled execution a winning retry must carry its receipt.
            raise ChapterStop("chapter winning retry lacks its request receipt")
        if attempt_request is not None:
            if (
                attempt != 2
                or prior_digest is None
                or not isinstance(attempt_request, dict)
                or set(attempt_request)
                != {"request_sha256", "feedback_sha256", "resolved_max_new_tokens"}
                or any(
                    not isinstance(attempt_request[key], str)
                    or re.fullmatch(r"[0-9a-f]{64}", attempt_request[key]) is None
                    for key in ("request_sha256", "feedback_sha256")
                )
                or type(attempt_request["resolved_max_new_tokens"]) is not int
                or not model_profile.output_bounds()[0]
                <= attempt_request["resolved_max_new_tokens"]
                <= model_profile.output_bounds()[1]
            ):
                raise ChapterStop("chapter retry request receipt is malformed")
            resolved_budget = attempt_request["resolved_max_new_tokens"]
            if not recovery_evidence_only:
                # Independently rebuild the feedback from the exact rejected raw response.
                prior_raw = _shape(
                    whole_book.load_strict_reply(
                        evaluation._read(directory / "raw-1.json", MAX_RAW_BYTES * 6 + 2048)
                    ),
                    {"attempt", "owner", "raw", "sha256"},
                    "chapter raw attempt schema mismatch",
                )
                try:
                    validate(whole_book.load_strict_reply(prior_raw["raw"]))
                except (ValueError, TypeError, KeyError, RecursionError) as rejection:
                    expected = chapter_hybrid.retry_feedback(rejection)
                else:
                    expected = None
                if (
                    expected is not None
                    and hashlib.sha256(evaluation._json_bytes(expected)).hexdigest()
                    != attempt_request["feedback_sha256"]
                ):
                    # Receipts written before key names were added to wrong-key feedback.
                    expected = chapter_hybrid.legacy_retry_feedback(expected)
                if (
                    expected is None
                    or hashlib.sha256(evaluation._json_bytes(expected)).hexdigest()
                    != attempt_request["feedback_sha256"]
                ):
                    raise ChapterStop("chapter retry feedback differs from the original rejection")
                if retry_builder is not None:
                    rebuilt, rebuilt_key = retry_builder(expected)
                    if (
                        rebuilt_key != attempt_request["request_sha256"]
                        or rebuilt["max_new_tokens"] != attempt_request["resolved_max_new_tokens"]
                    ):
                        raise ChapterStop(
                            "chapter retry request differs from reconstructed request"
                        )
        for prior in range(1, attempt):
            _verified_rejected_attempt(
                root,
                directory,
                request_key,
                prior,
                max_attempts,
                validate,
                recovery_evidence_only=recovery_evidence_only,
            )
            if (
                prior_digest is not None
                and hashlib.sha256(
                    evaluation._read(directory / f"failed-{prior}.json", 2048)
                ).hexdigest()
                != prior_digest
            ):
                raise ChapterStop("chapter prior rejection differs from winning identity")
        _verified_owner(
            root,
            directory / f"started-{attempt}.json",
            request_key,
            attempt,
            saved["owner"],
        )
        raw_bytes = evaluation._read(directory / f"raw-{attempt}.json")
        raw_record = _shape(
            whole_book.load_strict_reply(raw_bytes),
            {"attempt", "owner", "raw", "sha256"},
            "chapter raw attempt schema mismatch",
        )
        if raw_bytes != evaluation._json_bytes(raw_record):
            raise ChapterStop("chapter raw attempt has noncanonical envelope bytes")
        response = raw_record["raw"]
        if (
            type(raw_record["attempt"]) is not int
            or raw_record["attempt"] != attempt
            or raw_record["owner"] != saved["owner"]
            or not isinstance(response, str)
            or len(response.encode("utf-8")) > MAX_RAW_BYTES
            or raw_record["sha256"] != saved["raw_sha256"]
            or hashlib.sha256(response.encode("utf-8")).hexdigest() != saved["raw_sha256"]
        ):
            raise ChapterStop("chapter raw attempt differs from validated artifact")
        result = validate(whole_book.load_strict_reply(response))
        payload_bytes = evaluation._json_bytes(result)
        if (
            evaluation._json_bytes(saved["payload"]) != payload_bytes
            or hashlib.sha256(payload_bytes).hexdigest() != saved["payload_sha256"]
        ):
            raise ChapterStop("chapter validated payload differs from exact raw response")
        receipt = saved["token_receipt"]
        if provenance in {"ACTUAL_CPU_QWEN", "ACTUAL_CUDA_QWEN"}:
            if (
                not isinstance(receipt, dict)
                or receipt.get("raw_sha256") != saved["raw_sha256"]
                or not (
                    _valid_token_receipt(receipt, resolved_budget)
                    or _merged_token_receipt_valid(receipt, stage, result, resolved_budget)
                )
            ):
                raise ChapterStop("real chapter model token/EOS receipt invalid")
        elif receipt is not None:
            raise ChapterStop("injected chapter producer cannot attest real token IDs")
        identity = _text_artifact_identity(
            stage,
            request_key,
            provenance,
            saved["raw_sha256"],
            saved["payload_sha256"],
            receipt,
            prior_digest,
            attempt_request,
        )
        if saved["artifact_identity"] != identity:
            raise ChapterStop("chapter cached text artifact digest mismatch")
        return result, identity
    except (TypeError, ValueError, KeyError, OSError, RecursionError, OverflowError):
        raise ChapterStop(
            "chapter text artifact cannot be verified; manual review required"
        ) from None


def _storable_raw(response: object) -> str | None:
    """The reply text when it is valid UTF-8 within the raw limit, else None (fixed omission)."""
    if not isinstance(response, str):
        return None
    try:
        encoded = response.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return response if len(encoded) <= MAX_RAW_BYTES else None


def _complete_reconcile_chunks(
    groups: list[dict[str, Any]],
    argument: str,
    source_text: dict[str, str],
    beat_contract: object,
    request: dict[str, object],
    completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt],
    token_count: Callable[[list[dict[str, str]]], int | dict[str, object]],
    producer: dict[str, object],
    *,
    real_qwen: bool,
    verify_owner: Callable[[], None],
    failure_sink: list[dict[str, object]] | None = None,
) -> tuple[str, list[dict[str, object]], int]:
    # The caller owns the sink, so a failed chunk's replies reach the private evidence writer
    # through stage state: nothing here reads or writes the exception object.
    failures: list[dict[str, object]] = [] if failure_sink is None else failure_sink
    return _reconcile_chunk_loop(
        groups,
        argument,
        source_text,
        beat_contract,
        request,
        completion,
        token_count,
        producer,
        real_qwen=real_qwen,
        verify_owner=verify_owner,
        failures=failures,
    )


def _chunk_reply_rows(failures: object) -> list[dict[str, object]]:
    """Copy only the reconcile loop's own bounded reply rows; anything else is dropped."""
    if type(failures) is not list or not failures:
        return []
    rows: list[dict[str, object]] = []
    for row in failures[: chapter_hybrid.RECONCILE_CHUNK_ATTEMPTS]:
        if type(row) is not dict:
            continue
        raw = row.get("raw")
        if type(raw) is not str or _storable_raw(raw) is None:
            continue
        chunk = row.get("chunk")
        attempt = row.get("attempt")
        if type(chunk) is not int or type(attempt) is not int or chunk < 1 or attempt < 1:
            continue
        error_type = row.get("error_type")
        message = row.get("validator_message")
        rows.append(
            {
                "chunk": chunk,
                "attempt": attempt,
                "error_type": error_type if type(error_type) is str else None,
                "validator_message": message[:300] if type(message) is str else None,
                "raw": raw,
            }
        )
    return rows


def _store_chunk_replies(
    root: Path,
    directory: Path,
    stage_name: str,
    index: int,
    owner: str,
    failures: object,
) -> None:
    """Keep the failed reconcile chunk's raw replies in the private stage directory only.

    The rows come from the loop's own sink and are bounded like the other raw evidence. Every
    error here is dropped: a diagnostic must never replace the failure it describes.
    """
    if stage_name != "hybrid_reconcile":
        return
    with contextlib.suppress(Exception):
        rows = _chunk_reply_rows(failures)
        if not rows:
            return
        evaluation._store(
            root,
            directory / f"chunk-replies-{index}.json",
            {"attempt": index, "owner": owner, "replies": rows},
        )


def _chunk_prose_issues(
    rows: list[dict[str, Any]], prior: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """Match the final prose check, reporting only host IDs, fields and fixed codes."""
    from . import brief_acceptance

    seen = {
        (field, beat[field].strip().lower())
        for beat in prior
        for field in prose_grounding.PROSE_FIELDS
    }
    issues = []
    for beat in rows:
        for field in prose_grounding.PROSE_FIELDS:
            value = beat[field].strip()
            key = (field, value.lower())
            if len(value) < brief_acceptance.MIN_PROSE_CHARS or key in seen:
                code = "TOO_SHORT" if len(value) < brief_acceptance.MIN_PROSE_CHARS else "REPEATED"
                issues.append({"beat_id": beat["beat_id"], "field": field, "code": code})
            seen.add(key)
    return issues


def _reconcile_chunk_loop(
    groups: list[dict[str, Any]],
    argument: str,
    source_text: dict[str, str],
    beat_contract: object,
    request: dict[str, object],
    completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt],
    token_count: Callable[[list[dict[str, str]]], int | dict[str, object]],
    producer: dict[str, object],
    *,
    real_qwen: bool,
    verify_owner: Callable[[], None],
    failures: list[dict[str, object]],
) -> tuple[str, list[dict[str, object]], int]:
    size = chapter_hybrid.RECONCILE_CHUNK_SIZE
    budget = cast(int, request["max_new_tokens"])
    merged: list[dict[str, Any]] = []
    receipts: list[dict[str, object]] = []
    model_calls = 0
    for offset in range(0, len(groups), size):
        failures.clear()
        chunk = groups[offset : offset + size]
        ids = [group["beat_id"] for group in chunk]
        evidence = {
            group["beat_id"]: [source_text[sid] for sid in group["unit_ids"]] for group in chunk
        }
        chunk_text = " ".join(text for units in evidence.values() for text in units)
        payload: dict[str, object] = {
            "argument": prose_grounding.chunk_argument(argument, chunk_text),
            "host_beats": [
                {
                    **group,
                    "source_units": {sid: source_text[sid] for sid in group["unit_ids"]},
                }
                for group in chunk
            ],
            "response_contract": {"beats": beat_contract},
        }
        for attempt in range(1, chapter_hybrid.RECONCILE_CHUNK_ATTEMPTS + 1):
            chunk_request, _, _ = chapter_hybrid.request(
                "reconcile",
                payload,
                reconcile_schema=(
                    chapter_hybrid.beat_chunk_schema(ids)
                    if model_profile.active().constrain_reconcile_json
                    else None
                ),
                output_tokens=budget,
                token_count=token_count,
                producer_identity=producer,
                seed=(
                    chapter_hybrid.FIRST_ATTEMPT_SEED
                    if attempt == 1
                    else chapter_hybrid.RETRY_ATTEMPT_SEED
                ),
            )
            verify_owner()
            model_calls += 1
            try:
                response = completion(chunk_request)
            except chapter_hybrid.HybridStop:
                # Only this loop's fixed diagnostics may reach the stop reason; a producer's own
                # message is replaced so no model or source text can travel there.
                raise chapter_hybrid.HybridStop("reconcile producer raised its own stop") from None
            receipt = None
            if not real_qwen and type(response) is not str:
                # Exact type only: a subclass could run code inside the validator's encode().
                raise chapter_hybrid.HybridStop("reconcile producer returned an unexpected reply")
            if real_qwen:
                if not isinstance(response, scripting.PinnedQwenRawReceipt):
                    raise ChapterStop("actual chapter chunk token/EOS receipt unavailable")
                if type(response.raw) is not str:
                    raise ChapterStop("actual chapter chunk receipt carries an unexpected reply")
                receipt = _token_receipt(response)
                if (
                    not _valid_token_receipt(receipt, budget)
                    or response.raw_sha256
                    != hashlib.sha256(response.raw.encode("utf-8")).hexdigest()
                ):
                    raise ChapterStop("actual chapter chunk token/EOS receipt invalid")
                response = response.raw
            missing = list(ids)
            extras = 0
            extra_ids: set[str] = set()
            issues: list[dict[str, str]] = []
            try:
                if not isinstance(response, str) or len(response.encode("utf-8")) > MAX_RAW_BYTES:
                    raise chapter_hybrid.HybridStop("chapter chunk output is invalid or oversized")
                reply = chapter_hybrid._object(whole_book.load_strict_reply(response), {"beats"})
                rows = reply["beats"]
                if not isinstance(rows, list):
                    raise chapter_hybrid.HybridStop("hybrid reconcile beats must be a list")
                selected: dict[str, dict[str, Any]] = {}
                duplicate = False
                for row in rows:
                    sid = row.get("beat_id") if isinstance(row, dict) else None
                    if isinstance(sid, str) and sid in ids:
                        if sid in selected:
                            duplicate = True
                            extras += 1
                        selected[sid] = row
                    else:
                        extras += 1
                        if (
                            isinstance(sid, str)
                            and re.fullmatch(r"beat-[0-9]{3}", sid)
                            and len(extra_ids) < size
                        ):
                            extra_ids.add(sid)
                missing = [sid for sid in ids if sid not in selected]
                if duplicate:
                    raise chapter_hybrid.HybridStop("hybrid reconcile chunk duplicate beat")
                if missing:
                    raise chapter_hybrid.HybridStop("hybrid reconcile chunk omitted expected beats")
                if extras:
                    raise chapter_hybrid.HybridStop("hybrid reconcile chunk has unexpected beats")
                normalized = chapter_hybrid._beat_prose([selected[sid] for sid in ids], chunk)
                chapter_hybrid._reject_unencodable_text(normalized)
                ungrounded = prose_grounding.ungrounded_by_beat(
                    normalized,
                    {
                        group["beat_id"]: " ".join(source_text[sid] for sid in group["unit_ids"])
                        for group in chunk
                    },
                )
                if ungrounded:
                    raise chapter_hybrid.HybridStop(
                        "hybrid beat prose names terms outside its own units",
                        ungrounded=ungrounded,
                    )
                if model_profile.active().constrain_reconcile_json:
                    # Source conflicts must never survive the last attempt. Only retry
                    # this chunk. The previous accepted chunks and proposal stay frozen.
                    for beat in normalized:
                        bid = beat["beat_id"]
                        for field in prose_grounding.PROSE_FIELDS:
                            for code in prose_grounding.claim_issues(beat[field], evidence[bid]):
                                issues.append({"beat_id": bid, "field": field, "code": code})
                    if issues:
                        raise chapter_hybrid.ClaimConflict(issues[0]["code"])
                    if attempt < chapter_hybrid.RECONCILE_CHUNK_ATTEMPTS:
                        issues = _chunk_prose_issues(normalized, merged)
                        if issues:
                            raise chapter_hybrid.HybridStop(
                                "hybrid beat prose is short or repeated"
                            )
            except (ValueError, RecursionError) as error:
                feedback = chapter_hybrid.retry_feedback(error) or {
                    "message": "The reply was invalid."
                }
                if issues:
                    feedback = {"reason": "PROSE_QUALITY", "issues": issues}
                    if isinstance(error, chapter_hybrid.ClaimConflict):
                        feedback["message"] = str(error)
                failures.append(
                    {
                        "chunk": offset // size + 1,
                        "attempt": attempt,
                        "error_type": type(error).__name__,
                        "validator_message": (
                            str(error)[:300]
                            if isinstance(error, chapter_hybrid.HybridStop)
                            else None
                        ),
                        "raw": _storable_raw(response),
                    }
                )
                if attempt == chapter_hybrid.RECONCILE_CHUNK_ATTEMPTS:
                    # The message is retry_feedback output: a fixed, code-authored validator
                    # diagnostic, so it is safe to carry as the stop reason.
                    reason = str(feedback.get("message", "The reply was invalid."))
                    message = (
                        "hybrid reconcile chunk exhausted all attempts: "
                        f"{reason} ({type(error).__name__}, chunk {offset // size + 1})"
                    )
                    raise chapter_hybrid.HybridStop(message, expected_ids=ids) from None
                payload["retry_feedback"] = {
                    **feedback,
                    "expected_ids": ids,
                    "expected_count": len(ids),
                    "missing_ids": missing,
                    "extra_entries": extras,
                    "extra_ids": sorted(extra_ids),
                    "next_attempt": attempt + 1,
                }
                continue
            merged.extend(normalized)
            if receipt is not None:
                receipts.append({"attempts": attempt, "token_receipt": receipt})
            break
    return chapter_hybrid._json({"argument": argument, "beats": merged}), receipts, model_calls


def _stage(
    root: Path,
    stage: str,
    payload: dict[str, Any],
    plan: ChapterPlan,
    validate: Callable[[object], dict[str, Any]],
    completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt] | None,
    *,
    replay_only: bool = False,
    replay_device: str | None = None,
    prepared_request: dict[str, object] | None = None,
    contract_version: str | None = None,
    safe_context_tokens: int | None = None,
    hybrid_request_identity: str | None = None,
    configured_stage_limits: dict[str, object] | None = None,
    tokenizer_context: tuple[Any, int] | None = None,
    retry_builder: Callable[[dict[str, object]], tuple[dict[str, object], str]] | None = None,
    merged_completion: Callable[
        [dict[str, object], bool, Callable[[], None]], tuple[str, list[dict[str, object]], int]
    ]
    | None = None,
    failure_sink: list[dict[str, object]] | None = None,
) -> tuple[dict[str, Any], str, str, int]:
    """Reserve each irreversible provider attempt before calling any producer."""
    plan.validate()
    if completion is None:
        raise ChapterHostBlocked(
            "actual chapter CPU route blocked pending a verified bounded private host"
        )
    real_qwen = (
        completion is scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
        and scripting._local_chapter_completion is scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
    )
    if (prepared_request is None) != (contract_version is None) or (prepared_request is None) != (
        hybrid_request_identity is None
    ):
        raise ChapterStop("hybrid stage requires a complete bound request identity")
    if (
        hybrid_request_identity is not None
        and re.fullmatch(r"[0-9a-f]{64}", hybrid_request_identity) is None
    ):
        raise ChapterStop("hybrid source/producer request identity malformed")
    request = (
        prepared_request
        if prepared_request is not None
        else _request(stage, payload, plan, exact_context=real_qwen)
    )
    if request["max_new_tokens"] != plan.max_new_tokens:
        raise ChapterStop("chapter stage reservation differs from plan output budget")
    if real_qwen and hybrid_request_identity is not None:
        encoding = request.get("verified_input_encoding")
        if (
            not isinstance(encoding, dict)
            or set(encoding)
            != {
                "input_token_ids_sha256",
                "tokenizer_config_sha256",
                "chat_template_sha256",
                "tokenizer_json_sha256",
            }
            or any(
                not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                for value in encoding.values()
            )
        ):
            raise ChapterStop("real hybrid producer requires a complete rendered-token identity")
    if real_qwen:
        # Public tokenizer only, before the first irreversible owner reservation.
        try:
            prompt_tokens = (
                scripting._chapter_context_tokens(request)
                if tokenizer_context is None
                else scripting._chapter_context_tokens(request, tokenizer_context=tokenizer_context)
            )
        except scripting.NicheVideoError:
            raise ChapterStop(
                "full real chapter request does not fit pinned token context"
            ) from None
        if safe_context_tokens is not None and (
            prompt_tokens + plan.max_new_tokens > safe_context_tokens
        ):
            raise ChapterStop("hybrid complete prompt and reserved output exceed safe context")
    if replay_device is not None and (
        not replay_only or not real_qwen or replay_device not in {"cpu", "cuda"}
    ):
        raise ChapterStop("device binding requires a cache-only original provider")
    device = replay_device or scripting._qwen_device()
    provenance = f"ACTUAL_{device.upper()}_QWEN" if real_qwen else "INJECTED_TEST_PRODUCER"
    stage_key = content_fingerprint(
        {
            "contract": stage,
            "stage_version": contract_version
            if contract_version is not None
            else {
                "brief": BRIEF_SCHEMA,
                "adaptation": ADAPT_SCHEMA,
                "chapter_script": SCRIPT_SCHEMA,
                "chapter_direction": DIRECTION_SCHEMA,
            }[stage],
            "request": request,
            "stage_limits": configured_stage_limits
            if configured_stage_limits is not None
            else {
                "max_scenes": plan.max_scenes,
                "max_words": plan.max_words,
                "max_beats": plan.max_beats,
                "max_shots_per_scene": plan.max_shots_per_scene,
                "max_attempts_per_stage": plan.max_attempts_per_stage,
                "max_runtime_seconds": plan.max_runtime_seconds,
                "max_new_tokens": plan.max_new_tokens,
                "voice": plan.voice,
            },
            "provenance": provenance,
            **(
                {
                    "hybrid_safe_context": safe_context_tokens,
                    "hybrid_request_sha256": hybrid_request_identity,
                }
                if contract_version is not None
                else {}
            ),
        }
    )
    directory = root / stage / stage_key
    complete = directory / "validated.json"
    if complete.is_file():
        validated, artifact_key = _verified_text_artifact(
            root,
            directory,
            stage,
            stage_key,
            provenance,
            validate,
            plan.max_attempts_per_stage,
            plan.max_new_tokens,
            retry_builder=retry_builder,
        )
        return validated, artifact_key, provenance, 0
    if replay_only:
        audit_contract = chapter_hybrid.audit_contract(model_profile.active().constrain_audit_json)
        if contract_version is not None and contract_version.rsplit("/", 1)[-1] == audit_contract:
            raise StaleReviewedAudit(
                "Cannot resume the reviewed chapter because the audit contract changed "
                "or the current audit artifact is unavailable. "
                "Run a fresh audit and obtain new human beat review."
            )
        raise ChapterStop("previously reviewed chapter brief cache missing or changed")
    if directory.is_dir() and any(directory.iterdir()):
        raise ChapterStop("chapter stage has prior unresolved/failed attempts")
    previous_owner: str | None = None
    feedback: dict[str, object] | None = None
    attempt_request = request
    for index in range(1, plan.max_attempts_per_stage + 1):
        # Reverify the exact rejected claim, raw and failure before the next call.
        if previous_owner is not None:
            _verified_rejected_attempt(
                root,
                directory,
                stage_key,
                index - 1,
                plan.max_attempts_per_stage,
                validate,
                previous_owner,
            )
        attempt_receipt: dict[str, object] | None = None
        if retry_builder is not None and index > 1:
            if feedback is None:
                # An unchanged greedy retry reproduces the same answer; do not spend it.
                raise ChapterStop(
                    "chapter rejection has no actionable feedback; no identical retry"
                )
            # A different, bounded request: rebuilt, re-tokenized and re-preflighted
            # like the first one, with its own resolved output budget.
            attempt_request, retry_key = retry_builder(feedback)
            resolved = attempt_request["max_new_tokens"]
            if (
                type(resolved) is not int
                or not model_profile.output_bounds()[0]
                <= resolved
                <= (model_profile.output_bounds()[1])
            ):
                raise ChapterStop("chapter retry output budget is outside the model profile")
            if real_qwen:
                try:
                    retry_tokens = (
                        scripting._chapter_context_tokens(attempt_request)
                        if tokenizer_context is None
                        else scripting._chapter_context_tokens(
                            attempt_request, tokenizer_context=tokenizer_context
                        )
                    )
                except scripting.NicheVideoError:
                    raise ChapterStop(
                        "chapter retry request does not fit pinned token context"
                    ) from None
                if safe_context_tokens is not None and (
                    retry_tokens + resolved > safe_context_tokens
                ):
                    raise ChapterStop(
                        "chapter retry prompt and reserved output exceed safe context"
                    )
            attempt_receipt = {
                "request_sha256": retry_key,
                "feedback_sha256": hashlib.sha256(evaluation._json_bytes(feedback)).hexdigest(),
                "resolved_max_new_tokens": resolved,
            }
        marker = directory / f"started-{index}.json"
        owner = _claim(root, marker, stage_key, index)
        # The merged refresh keeps one artifact attempt and one raw response.
        # Its completion accounts for the bounded model calls inside that reservation.
        chunk_receipts: list[dict[str, object]] = []
        model_calls = index
        try:
            if merged_completion is None:
                response = evaluation._capture_private_generator(
                    root, directory, functools.partial(completion, attempt_request)
                )
            else:
                response, chunk_receipts, model_calls = evaluation._capture_private_generator(
                    root,
                    directory,
                    functools.partial(
                        merged_completion,
                        attempt_request,
                        real_qwen,
                        functools.partial(_verified_owner, root, marker, stage_key, index, owner),
                    ),
                )
        except scripting.IncompleteConstrainedResponse as exc:
            if isinstance(exc.raw, str) and len(exc.raw.encode("utf-8")) <= MAX_RAW_BYTES:
                evaluation._store(
                    root,
                    directory / f"raw-{index}.json",
                    {
                        "attempt": index,
                        "owner": owner,
                        "raw": exc.raw,
                        "sha256": hashlib.sha256(exc.raw.encode("utf-8")).hexdigest(),
                    },
                )
            evaluation._store(
                root,
                directory / f"failed-{index}.json",
                {
                    "attempt": index,
                    "owner": owner,
                    "status": "MISSING_EOS",
                    **({"attempt_request": attempt_receipt} if attempt_receipt else {}),
                },
            )
            _store_chunk_replies(root, directory, stage, index, owner, failure_sink)
            _verified_owner(root, marker, stage_key, index, owner)
            raise ChapterStop("chapter generation ended without EOS; no retry") from None
        except Exception as error:
            evaluation._store(
                root,
                directory / f"failed-{index}.json",
                {
                    "attempt": index,
                    "owner": owner,
                    "status": "PRODUCER_FAILURE",
                    # HybridStop messages are fixed, code-authored diagnostics (no model or
                    # source text); keep them so a failed private run can be diagnosed.
                    **(
                        {"stop_reason": str(error)[:300]}
                        if isinstance(error, chapter_hybrid.HybridStop)
                        else {"error_type": type(error).__name__}
                    ),
                    **({"attempt_request": attempt_receipt} if attempt_receipt else {}),
                },
            )
            _store_chunk_replies(root, directory, stage, index, owner, failure_sink)
            _verified_owner(root, marker, stage_key, index, owner)
            if merged_completion is not None and isinstance(error, chapter_hybrid.HybridStop):
                raise
            raise ChapterStop("private chapter producer failed; no automatic retry") from None
        token_receipt: dict[str, object] | None = None
        if real_qwen and isinstance(response, scripting.PinnedQwenRawReceipt):
            token_receipt = _token_receipt(response)
            response = response.raw
        elif real_qwen and merged_completion is not None and isinstance(response, str):
            token_receipt = {
                "raw_sha256": hashlib.sha256(response.encode("utf-8")).hexdigest(),
                "chunks": chunk_receipts,
            }
        if not isinstance(response, str) or len(response.encode("utf-8")) > MAX_RAW_BYTES:
            evaluation._store(
                root,
                directory / f"failed-{index}.json",
                {
                    "attempt": index,
                    "owner": owner,
                    "status": "NON_TEXT_OR_OVERSIZE",
                    **({"attempt_request": attempt_receipt} if attempt_receipt else {}),
                },
            )
            _verified_owner(root, marker, stage_key, index, owner)
            raise ChapterStop("chapter producer returned invalid bounded raw output")
        evaluation._store(
            root,
            directory / f"raw-{index}.json",
            {
                "attempt": index,
                "owner": owner,
                "raw": response,
                "sha256": hashlib.sha256(response.encode("utf-8")).hexdigest(),
            },
        )
        # Rejected raw evidence is already durable; a missing, replaced or
        # partial claim must not authorize any additional provider invocation.
        _verified_owner(root, marker, stage_key, index, owner)
        if real_qwen and (
            not isinstance(token_receipt, dict)
            or token_receipt["raw_sha256"] != hashlib.sha256(response.encode("utf-8")).hexdigest()
            or (
                merged_completion is None
                and not _valid_token_receipt(
                    token_receipt, cast(int, attempt_request["max_new_tokens"])
                )
            )
        ):
            evaluation._store(
                root,
                directory / f"failed-{index}.json",
                {
                    "attempt": index,
                    "owner": owner,
                    "status": "INVALID_ACTUAL_TOKEN_RECEIPT",
                    **({"attempt_request": attempt_receipt} if attempt_receipt else {}),
                },
            )
            raise ChapterStop("actual chapter generation token/EOS receipt unavailable")
        try:
            result = validate(whole_book.load_strict_reply(response))
            if (
                real_qwen
                and merged_completion is not None
                and (
                    token_receipt is None
                    or not _merged_token_receipt_valid(
                        token_receipt, stage, result, cast(int, attempt_request["max_new_tokens"])
                    )
                )
            ):
                raise ChapterStop("merged chapter generation token/EOS receipts unavailable")
        except (ValueError, TypeError, KeyError, RecursionError) as error:
            evaluation._store(
                root,
                directory / f"failed-{index}.json",
                {
                    "attempt": index,
                    "owner": owner,
                    "status": "SCHEMA_OR_SOURCE_REJECTED",
                    "validation_evidence": _rejection_evidence(
                        directory,
                        stage_key,
                        index,
                        owner,
                        hashlib.sha256(response.encode("utf-8")).hexdigest(),
                        error,
                    ),
                },
            )
            _verified_owner(root, marker, stage_key, index, owner)
            if merged_completion is not None or index == plan.max_attempts_per_stage:
                if hybrid_request_identity is not None:
                    diagnostic = chapter_hybrid.retry_feedback(error) or {}
                    message = diagnostic.get("message")
                    if isinstance(message, str):
                        raise ChapterStop(
                            f"chapter stage exhausted all recorded attempts ({stage}): {message}"
                        ) from None
                raise ChapterStop("chapter stage exhausted all recorded attempts") from None
            previous_owner = owner
            if retry_builder is not None:
                feedback = chapter_hybrid.retry_feedback(error)
            continue
        _verified_owner(root, marker, stage_key, index, owner)
        raw_sha256 = hashlib.sha256(response.encode("utf-8")).hexdigest()
        payload_sha256 = hashlib.sha256(evaluation._json_bytes(result)).hexdigest()
        prior_rejection_sha256 = (
            hashlib.sha256(
                evaluation._read(directory / f"failed-{index - 1}.json", 2048)
            ).hexdigest()
            if index > 1
            else None
        )
        artifact_key = _text_artifact_identity(
            stage,
            stage_key,
            provenance,
            raw_sha256,
            payload_sha256,
            token_receipt,
            prior_rejection_sha256,
            attempt_receipt,
        )
        evaluation._store(
            root,
            complete,
            {
                "request_key": stage_key,
                "provenance": provenance,
                "contract": stage,
                "validator_contract": TEXT_ARTIFACT_CONTRACT,
                "owner": owner,
                "attempt": index,
                "raw_sha256": raw_sha256,
                "payload_sha256": payload_sha256,
                "token_receipt": token_receipt,
                "artifact_identity": artifact_key,
                "payload": result,
                **(
                    {"prior_rejection_sha256": prior_rejection_sha256}
                    if prior_rejection_sha256 is not None
                    else {}
                ),
                **({"attempt_request": attempt_receipt} if attempt_receipt is not None else {}),
            },
        )
        verified, verified_key = _verified_text_artifact(
            root,
            directory,
            stage,
            stage_key,
            provenance,
            validate,
            plan.max_attempts_per_stage,
            plan.max_new_tokens,
            retry_builder=retry_builder,
        )
        return verified, verified_key, provenance, model_calls
    raise ChapterStop("chapter stage exhausted bounded attempts")


def _narrate(
    root: Path,
    script: dict[str, Any],
    plan: ChapterPlan,
    producer: Callable[[str, str], bytes] | None,
) -> tuple[list[dict[str, Any]], str, str]:
    """One exclusive audio owner; record reproducible sample-accurate utterance offsets."""
    from .scripting import NicheConfig, Scene

    plan.validate()
    if producer is None:
        raise ChapterHostBlocked(
            "actual chapter Kokoro route blocked pending a verified bounded private host"
        )
    real_kokoro = producer is narration._kokoro_wav
    if real_kokoro:
        # Script weights must be released before CPU TTS model initialization.
        import gc

        scripting._script_pipeline.cache_clear()  # type: ignore[attr-defined]
        gc.collect()
    config = NicheConfig(
        niche="private_chapter_preproduction",
        audience="private",
        brand="CLIPPER",
        voice=plan.voice,
        facts=(),
        topic="private chapter",
        format="general",
    )
    provenance = "ACTUAL_CPU_KOKORO" if real_kokoro else "INJECTED_TEST_WAV"
    audio_root = root / f"chapter-audio-{provenance.lower()}"
    records: list[dict[str, Any]] = []
    position = 0
    for scene in script["scenes"]:
        utterances = [("narration", scene["narration"], "narrator")]
        utterances += [
            ("invented_dialogue", line["text"], line["speaker_id"]) for line in scene["dialogue"]
        ]
        for index, (kind, text, speaker_id) in enumerate(utterances):
            item = Scene(headline=scene["scene_id"], narration=text)
            path = narration.tts_cache_path(item, config, audio_root)
            request = narration.tts_request(item, config)
            marker_key = content_fingerprint({"request": request, "provenance": provenance})
            marker = audio_root / "attempts" / f"{marker_key}.json"
            complete = audio_root / "attempts" / f"completed-{marker_key}.json"
            if complete.is_file():
                try:
                    saved = _shape(
                        whole_book.load_strict_reply(evaluation._read(complete, 2048)),
                        {"request_key", "owner", "attempt", "status", "sha256", "bytes"},
                        "chapter audio completion ownership schema",
                    )
                except (ValueError, OSError, TypeError):
                    raise ChapterStop("chapter audio completion record invalid") from None
                if (
                    not path.is_file()
                    or saved["request_key"] != marker_key
                    or saved["attempt"] != 1
                    or saved["status"] != "VALIDATED_WAV"
                    or not isinstance(saved["owner"], str)
                ):
                    raise ChapterStop("chapter audio has incomplete or conflicting publication")
                _verified_owner(root, marker, marker_key, 1, saved["owner"])
                data = evaluation._read(path, narration.MAX_WAV_BYTES)
                if (
                    len(data) != saved["bytes"]
                    or hashlib.sha256(data).hexdigest() != saved["sha256"]
                ):
                    raise ChapterStop("chapter audio cache changed after owner publication")
                channels, sample_rate, frames = narration.validated_wav(data, cached=True)
            else:
                if marker.exists() or path.exists():
                    raise ChapterStop("prior Kokoro utterance is unresolved; no retry")
                owner = _claim(root, marker, marker_key, 1)
                try:

                    def make_utterance(utterance: Scene = item) -> Path:
                        return narration.synthesize_scene(
                            utterance, config, audio_root, producer=producer
                        )

                    wave_path = evaluation._capture_private_generator(
                        root, audio_root, make_utterance
                    )
                    data = evaluation._read(wave_path, narration.MAX_WAV_BYTES)
                    channels, sample_rate, frames = narration.validated_wav(data, cached=True)
                    _verified_owner(root, marker, marker_key, 1, owner)
                    evaluation._store(
                        root,
                        complete,
                        {
                            "request_key": marker_key,
                            "attempt": 1,
                            "owner": owner,
                            "status": "VALIDATED_WAV",
                            "sha256": hashlib.sha256(data).hexdigest(),
                            "bytes": len(data),
                        },
                    )
                except Exception:
                    raise ChapterStop(
                        "chapter narration failed; private attempt retained"
                    ) from None
            start_sample = position
            position += frames
            records.append(
                {
                    "scene_id": scene["scene_id"],
                    "utterance": index,
                    "kind": kind,
                    "speaker_id": speaker_id,
                    "tts_request_sha256": content_fingerprint(request),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "wav_relative_path": str(path.relative_to(root)),
                    "voice": plan.voice,
                    "sample_rate": sample_rate,
                    "channels": channels,
                    "samples": frames,
                    "start_sample": start_sample,
                    "end_sample": position,
                    "start_seconds": round(start_sample / sample_rate, 6),
                    "end_seconds": round(position / sample_rate, 6),
                    "duration_seconds": round(frames / sample_rate, 6),
                    "provenance": provenance,
                }
            )
    report = {
        "schema": "clipper-chapter-narration-v2",
        "records": records,
        "voice_model": scripting.VOICE_MODEL,
        "voice_revision_label": scripting.VOICE_REVISION,
        "resolved_model_commit": None,
        "resolved_commit_verified": False,
        "provenance": provenance,
        "publish_eligible": False,
    }
    report_key = content_fingerprint(report)
    evaluation._store(root, root / f"narration-report-{report_key}.json", report)
    return records, provenance, report_key


def evaluate_chapter(
    runner: BookOrchestrator,
    ref_path: Path,
    progress_path: Path,
    section_manifest: Path,
    *,
    review_file: Path | None = None,
    plan: ChapterPlan | None = None,
    brief_completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt]
    | None = None,
    adaptation_completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt]
    | None = None,
    script_completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt]
    | None = None,
    direction_completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt]
    | None = None,
    narration_producer: Callable[[str, str], bytes] | None = None,
    selected_scope_path: Path | None = None,
    expected_brief_identity: str | None = None,
    on_resume_verified: Callable[[], None] | None = None,
    on_stage_progress: Callable[[str, str | None], None] | None = None,
) -> dict[str, object]:
    """Finite, source-bound chapter preproduction; no legacy catalog, short or render."""
    limits = plan if plan is not None else ChapterPlan()
    if type(limits) is not ChapterPlan:
        raise ChapterStop("chapter plan must use the validated ChapterPlan type")
    limits.validate()
    scoped, manifest_sha = evaluation._section_scope(
        runner, ref_path, section_manifest, selected_scope_path=selected_scope_path
    )
    ledger, candidates, book = evaluation._mined_export(
        runner,
        ref_path,
        progress_path,
        section_plan=scoped,
        section_manifest_sha256=manifest_sha,
        selected_scope_path=selected_scope_path,
    )
    if len(scoped.units) + len(scoped.skipped) > MAX_SOURCE_UNITS:
        raise ChapterStop(
            "full chapter scope exceeds finite original source-unit review budget; "
            "never omit source text to fit"
        )
    units, gaps, reading_order = _full_source_scope(book, scoped, ledger, candidates)
    root = runner.root / "book-candidates"
    chapter_key = content_fingerprint(
        {
            "contract": PLAN_SCHEMA,
            "plan_fingerprint": scoped.fingerprint,
            "progress_sha256": evaluation._sha(evaluation._read(progress_path, 20_000_000)),
            "section_manifest_sha256": manifest_sha,
            "run_plan": limits.fingerprint,
            **(
                {"selected_source_bundle_sha256": selected_scope_path.stem}
                if selected_scope_path is not None
                else {}
            ),
        }
    )
    base = root / "chapter-evaluations" / chapter_key
    candidate_to_unit = {
        candidate_id: unit["source_id"] for unit in units for candidate_id in unit["candidate_ids"]
    }
    evidence = [
        {
            "candidate_id": item["id"],
            "unit_id": candidate_to_unit[item["id"]],
            "proposed_id": item["proposed_id"],
            "claim": item["claim"],
            "quote": item["evidence_anchor"]["quote"],
            "anchor": item["evidence_anchor"]["anchor"],
            "section_id": item["_evaluation_context"]["section_id"],
            "source_path": item["_evaluation_context"]["source_path"],
            "unit_word_offset": item["_evaluation_context"]["unit_word_offset"],
            "source_context": item["_evaluation_context"]["source_context"],
            "evidence_field": item["_evaluation_context"]["evidence_field"],
            "review_status": item["review_status"],
        }
        for item in candidates
    ]
    source = {
        "schema": "clipper-chapter-source-ledger-v2",
        "parent_book_fingerprint": book.fingerprint,
        "source_fingerprint": book.source_fingerprint,
        "source_sha256": book.content_sha256,
        "edition_identity": book.edition_identity,
        "scope": scoped.section_scope,
        "section_manifest_sha256": manifest_sha,
        "recovery_status": book.recovery_status,
        "authorization_status": book.source.authorization_status,
        "warnings": list(book.warnings),
        "excluded_source_pages": [
            {"page_number": x.page_number, "reason": x.reason} for x in book.excluded_pages
        ],
        "scope_skipped": list(scoped.skipped),
        "zero_candidate_units": ledger["counts"]["zero_candidate"],
        "progress_sha256": evaluation._sha(evaluation._read(progress_path, 20_000_000)),
        "source_review": "MINED_UNREVIEWED",
        "mining_provenance": (
            ledger["execution_provenance"]
            if ledger.get("execution_provenance")
            in {"ACTUAL_CPU_QWEN", "INJECTED_TEST_PRODUCER", "RECORDED_RESPONSE_UNVERIFIED"}
            else "LEGACY_LOCAL_CPU_UNKNOWN"
            if ledger.get("completion_mode") == "local_cpu"
            else "RECORDED_RESPONSE_UNVERIFIED"
            if ledger.get("response_file_sha256")
            else "LEGACY_UNKNOWN"
        ),
        "mining_producer_fingerprint": ledger.get("producer_fingerprint"),
        "parent_full_book_complete": False,
        "source_boundary": (
            "HOST_VERIFIED_SELECTED_BUNDLE_EXPORTER_ATTESTED_PARENT"
            if selected_scope_path is not None
            else "LOCALLY_VERIFIED_RETAINED_PARENT"
        ),
        "selected_source_bundle_sha256": (
            selected_scope_path.stem if selected_scope_path is not None else None
        ),
        "linked_section_completeness": (
            "UNVERIFIED_REQUIRES_SOURCE_REVIEW"
            if selected_scope_path is not None
            else "NOT_ATTESTED"
        ),
        "parent_original_reverified_on_host": selected_scope_path is None,
        "parent_excluded_pages_not_transferred": (
            book.parent_excluded_page_count if selected_scope_path is not None else 0
        ),
        "publish_eligible": False,
        "units": units,
        "gaps": gaps,
        "reading_order": reading_order,
        "evidence": evidence,
    }
    if len(evaluation._json_bytes(source)) > MAX_SOURCE_BYTES:
        raise ChapterStop(
            "complete original chapter source exceeds private source preflight budget; "
            "freeze a smaller canonical section, never truncate to candidate quotes"
        )
    evaluation._store(root, base / "source-ledger.json", source)
    summary: dict[str, object] = {
        "schema": PLAN_SCHEMA,
        "status": "AWAITING_EXPLICIT_CPU_CHAPTER_BRIEF",
        "section_scope_sha256": manifest_sha,
        "parent_full_book_complete": False,
        "source_boundary": source["source_boundary"],
        "selected_source_bundle_sha256": source["selected_source_bundle_sha256"],
        "parent_original_reverified_on_host": source["parent_original_reverified_on_host"],
        "included_units": len(scoped.units),
        "excluded_units": scoped.excluded_units,
        "candidate_count": len(candidates),
        "source_review": "MINED_UNREVIEWED",
        "mining_provenance": source["mining_provenance"],
        "recovery_status": book.recovery_status,
        "authorization_status": book.source.authorization_status,
        "publish_eligible": False,
        "visual_calls": 0,
        "max_text_attempts": limits.max_attempts_per_stage * len(TEXT_STAGES),
        "max_kokoro_utterances": limits.max_scenes * 3 if limits.kokoro_cpu else 0,
        "max_runtime_seconds_meaning": "OUTPUT_TIMELINE_BUDGET_NOT_EXECUTION_DEADLINE",
        "actual_audio": False,
        "automation_claim": "NOT_YET_GENERATED",
    }
    if not limits.brief_cpu:
        return summary
    brief, brief_key, brief_origin, brief_attempts = _stage(
        root,
        "brief",
        {"schema": BRIEF_SCHEMA, "source": source},
        limits,
        lambda x: _brief_validate(x, units, gaps, limits),
        brief_completion,
        replay_only=expected_brief_identity is not None,
    )
    if expected_brief_identity is not None and brief_key != expected_brief_identity:
        raise ChapterStop("journaled chapter brief identity changed on replay")
    summary.update(
        {
            "brief_identity": brief_key,
            "brief_provenance": brief_origin,
            "brief_attempts": brief_attempts,
            "status": "AWAITING_HUMAN_CHAPTER_BEAT_REVIEW",
            "automation_claim": (
                brief_origin.removesuffix("_QWEN")
                if brief_origin in {"ACTUAL_CPU_QWEN", "ACTUAL_CUDA_QWEN"}
                else "INJECTED_TEST"
            ),
        }
    )
    if review_file is None:
        return summary
    try:
        review_bytes = evaluation._read(review_file)
        reviewer, decisions = _review_validate(
            whole_book.load_strict_reply(review_bytes), brief, brief_key, units, gaps
        )
    except (ValueError, TypeError, OSError, KeyError, RecursionError):
        if expected_brief_identity is not None:
            raise ChapterReviewPending("chapter human review missing or invalid") from None
        raise
    supported = {
        bid for bid, decision in decisions.items() if decision["decision"] == "support_attested"
    }
    review_sha = hashlib.sha256(review_bytes).hexdigest()
    evaluation._store(
        root,
        base / f"human-review-{review_sha}.json",
        {
            "schema": REVIEW_SCHEMA,
            "review": reviewer,
            "review_bytes": review_bytes.decode("utf-8", "strict"),
            "semantic_intervention": "HUMAN_ATTESTED_NOT_INDEPENDENTLY_PROVEN",
            "review_sha256": review_sha,
            "publish_eligible": False,
        },
    )
    summary["human_review_sha256"] = review_sha
    summary["human_attested_beat_count"] = len(supported)
    if len(supported) < 2:
        if expected_brief_identity is not None:
            raise ChapterReviewPending("chapter human review has insufficient attested beats")
        return {**summary, "status": "ABSTAINED_INSUFFICIENT_ATTESTED_CHAPTER_BEATS"}
    if on_resume_verified is not None:
        if expected_brief_identity is None:
            raise ChapterStop("resume claim requires exact journaled brief identity")
        on_resume_verified()
    if not limits.adaptation_cpu:
        return {**summary, "status": "AWAITING_EXPLICIT_CPU_CHAPTER_ADAPTATION"}
    if on_stage_progress is not None:
        on_stage_progress("ADAPTATION_IN_FLIGHT", None)
    treatment, adapt_key, adapt_origin, adapt_attempts = _stage(
        root,
        "adaptation",
        {
            "schema": ADAPT_SCHEMA,
            "brief": brief,
            "source": source,
            "human_review": reviewer,
        },
        limits,
        lambda x: _adapt_validate(x, brief, decisions, limits, human_review=reviewer),
        adaptation_completion,
    )
    summary.update({"adaptation_identity": adapt_key, "adaptation_attempts": adapt_attempts})
    if on_stage_progress is not None:
        on_stage_progress("ADAPTATION_VERIFIED", adapt_key)
    if not limits.script_cpu:
        return {**summary, "status": "AWAITING_EXPLICIT_CPU_CHAPTER_SCRIPT"}
    if on_stage_progress is not None:
        on_stage_progress("SCRIPT_IN_FLIGHT", None)
    script, script_key, script_origin, script_attempts = _stage(
        root,
        "chapter_script",
        {
            "schema": SCRIPT_SCHEMA,
            "brief": brief,
            "adaptation": treatment,
            "source": source,
            "human_review": reviewer,
        },
        limits,
        lambda x: _script_validate(
            x, treatment, decisions, limits, brief=brief, human_review=reviewer
        ),
        script_completion,
    )
    summary.update(
        {
            "script_identity": script_key,
            "script_scene_count": len(script["scenes"]),
            "script_words": sum(
                len(s["narration"].split()) + sum(len(v["text"].split()) for v in s["dialogue"])
                for s in script["scenes"]
            ),
            "script_attempts": script_attempts,
        }
    )
    if on_stage_progress is not None:
        on_stage_progress("SCRIPT_VERIFIED", script_key)
    audio: list[dict[str, Any]] | None = None
    audio_origin = "NO_AUDIO"
    narration_report_key: str | None = None
    if limits.kokoro_cpu:
        if on_stage_progress is not None:
            on_stage_progress("NARRATION_IN_FLIGHT", None)
        audio, audio_origin, narration_report_key = _narrate(
            root, script, limits, narration_producer
        )
        if on_stage_progress is not None:
            on_stage_progress("NARRATION_VERIFIED", narration_report_key)
    times = _timings(script, limits, audio)
    summary.update(
        {
            "actual_audio": audio_origin == "ACTUAL_CPU_KOKORO",
            "audio_provenance": audio_origin,
            "narration_report_identity": narration_report_key,
            "duration_seconds": times[-1]["end_seconds"],
            "timing_basis": times[0]["basis"],
        }
    )
    if not limits.direction_cpu:
        return {**summary, "status": "AWAITING_EXPLICIT_CPU_CHAPTER_DIRECTION"}
    if on_stage_progress is not None:
        on_stage_progress("DIRECTION_IN_FLIGHT", None)
    shots, direction_key, direction_origin, direction_attempts = _stage(
        root,
        "chapter_direction",
        {
            "schema": DIRECTION_SCHEMA,
            "scenes": script["scenes"],
            "adaptation": treatment,
            "timings": times,
            "source": source,
            "human_review": reviewer,
        },
        limits,
        lambda x: _direction_validate(x, script, treatment, times, limits),
        direction_completion,
    )
    if on_stage_progress is not None:
        on_stage_progress("DIRECTION_VERIFIED", direction_key)
    synthetic = (
        any(
            v == "INJECTED_TEST_PRODUCER"
            for v in (brief_origin, adapt_origin, script_origin, direction_origin)
        )
        or audio_origin == "INJECTED_TEST_WAV"
        or source["mining_provenance"] != "ACTUAL_CPU_QWEN"
    )
    final_status = (
        "TEST_DOUBLE_CHAPTER_TEXT_READY_UNREVIEWED"
        if synthetic
        else "CHAPTER_PREPRODUCTION_READY_UNREVIEWED"
        if audio is not None
        else "CHAPTER_TEXT_PLAN_READY_NO_AUDIO_UNREVIEWED"
    )
    result_record = {
        "schema": "clipper-chapter-private-preproduction-result-v2",
        "chapter_scope_identity": chapter_key,
        "source_ledger_sha256": hashlib.sha256(evaluation._json_bytes(source)).hexdigest(),
        "source_boundary": source["source_boundary"],
        "selected_source_bundle_sha256": source["selected_source_bundle_sha256"],
        "parent_original_reverified_on_host": source["parent_original_reverified_on_host"],
        "linked_section_completeness": source["linked_section_completeness"],
        "source_mining_provenance": source["mining_provenance"],
        "source_mining_producer_fingerprint": source["mining_producer_fingerprint"],
        "progress_sha256": source["progress_sha256"],
        "brief_key": brief_key,
        "human_review_sha256": review_sha,
        "adaptation_key": adapt_key,
        "script_key": script_key,
        "direction_key": direction_key,
        "shot_count": len(shots["shots"]),
        "scene_count": len(script["scenes"]),
        "timings": times,
        "narration_report_key": narration_report_key,
        "narration_report_relative_path": (
            f"narration-report-{narration_report_key}.json"
            if narration_report_key is not None
            else None
        ),
        "audio_records": audio,
        "audio_provenance": audio_origin,
        "text_provenances": [brief_origin, adapt_origin, script_origin, direction_origin],
        "story_review": "PENDING_INDEPENDENT_REVIEW",
        "visual_identity_enforced": False,
        "visual_calls": 0,
        "source_authenticity": book.source.authorization_status,
        "source_recovery": book.recovery_status,
        "publish_eligible": False,
    }
    result_identity = content_fingerprint(result_record)
    evaluation._store(root, base / f"chapter-result-{result_identity}.json", result_record)
    return {
        **summary,
        "status": final_status,
        "direction_identity": direction_key,
        "final_result_identity": result_identity,
        "direction_attempts": direction_attempts,
        "shot_count": len(shots["shots"]),
        "automation_claim": "INJECTED_TEST" if synthetic else "ACTUAL_CPU",
        "visual_calls": 0,
    }


def verify_script_approval(approval: object, result_identity: str) -> str:
    """Check explicit human acceptance of the exact replayed script result."""
    row = _shape(
        approval,
        {"schema", "result_identity", "reviewer", "decision"},
        "final script approval fields invalid",
    )
    if (
        row["schema"] != "clipper-private-script-approval-v1"
        or not pipeline_plan.is_digest(result_identity)
        or row["result_identity"] != result_identity
        or row["decision"] != "ACCEPT_FAITHFUL_SCRIPT"
    ):
        raise ChapterReviewPending("final script requires exact human acceptance")
    _words(row["reviewer"], "final script reviewer required", 200)
    return content_fingerprint(row)


def evaluate_hybrid_chapter(*args: Any, **kwargs: Any) -> dict[str, object]:
    """Run the hybrid chapter evaluation under the model profile its configuration selects."""
    with pipeline_plan.profile_scope(kwargs.get("pipeline_config")):
        return _evaluate_hybrid_chapter(*args, **kwargs)


def _evaluate_hybrid_chapter(
    runner: BookOrchestrator,
    selected_scope_path: Path,
    section_manifest: Path,
    *,
    review_file: Path | None = None,
    plan: ChapterPlan | None = None,
    argument_completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt]
    | None = None,
    audit_completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt]
    | None = None,
    reconcile_completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt]
    | None = None,
    adaptation_completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt]
    | None = None,
    script_completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt]
    | None = None,
    direction_completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt]
    | None = None,
    narration_producer: Callable[[str, str], bytes] | None = None,
    expected_brief_identity: str | None = None,
    on_resume_verified: Callable[[], None] | None = None,
    on_stage_progress: Callable[[str, str | None], None] | None = None,
    token_counter: Callable[[list[dict[str, str]]], int] | None = None,
    script_only: bool = False,
    pipeline_config: object | None = None,
    script_approval: object | None = None,
    replay_device: str | None = None,
    draft: dict[str, Any] | None = None,
) -> dict[str, object]:
    """One exact-source chapter argument, disjoint audits, reconciliation and human gate.

    No per-unit lesson mining is invoked. Every irreversible text attempt uses
    the existing strict raw/EOS/owner/replay implementation. Calling with all
    CPU flags disabled only freezes the selected-source ledger.
    """
    limits = plan if plan is not None else ChapterPlan()
    if type(limits) is not ChapterPlan:
        raise ChapterStop("hybrid run plan must be the exact validated ChapterPlan")
    limits.validate()
    configured = (
        pipeline_plan.validate_config(pipeline_config, pipeline_plan.registry())
        if pipeline_config is not None
        else None
    )
    if draft is not None and (
        configured is None
        or review_file is not None
        or script_approval is not None
        or not pipeline_plan.is_digest(draft.get("policy"))
    ):
        raise ChapterStop("draft decisions cannot be mixed with human approval")
    configured_lineage: dict[str, str] = {}
    downstream = False
    configured_stages: list[str] = []
    configured_replay: set[str] = set()
    configured_results: dict[str, str] = {}
    if configured is not None:
        if script_only is not False:
            raise ChapterStop("configured targets cannot be combined with legacy script_only")
        targets = configured["targets"]
        downstream = targets in (["narration"], ["direction"], ["preproduction"])
        if downstream:
            audio_needed = targets != ["direction"]
            shots_needed = targets != ["narration"]
            if (
                (draft is None and (script_approval is None or review_file is None))
                or expected_brief_identity is None
                or (limits.kokoro_cpu, limits.direction_cpu) != (audio_needed, shots_needed)
                or (
                    audio_needed
                    and (
                        narration_producer is None
                        or not configured["stages"]["narration"]["enabled"]
                    )
                )
                or (shots_needed and not configured["stages"]["direction"]["enabled"])
                or any(
                    configured["stages"][s]["enabled"]
                    for s in (
                        "argument",
                        "audits",
                        "reconcile",
                        "human_review",
                        "adaptation",
                        "script",
                    )
                )
            ):
                raise ChapterStop("configured execution target unsupported without approved replay")
        elif targets not in (["brief"], ["script"]):
            raise ChapterStop("configured execution target unsupported")
        elif limits.direction_cpu or limits.kokoro_cpu or script_approval is not None:
            raise ChapterStop("configured text execution cannot authorize downstream work")
        specs = pipeline_plan.registry()
        closure: set[str] = set()

        def include(name: str) -> None:
            if name not in closure:
                closure.add(name)
                for dependency in specs[name].dependencies:
                    include(dependency)

        for target in targets:
            for name in pipeline_plan.TARGETS[target]:
                include(name)
        configured_stages = [
            name
            for name in pipeline_plan.ordered_stages(specs)
            if name in closure and name != "source"
        ]
        configured_lineage = pipeline_plan.semantic_lineage(configured, pipeline_plan.registry())
        entries = configured["stages"]
        if not entries["source"]["enabled"]:
            raise ChapterStop("configured native execution requires source validation enabled")
        # Only canonical native cache replay is supported in this slice. Never
        # treat a planner descriptor as a native validated Qwen artifact.
        if any(entries[name]["input"] is not None for name in entries if name != "source"):
            raise ChapterStop("configured native replay does not accept external text descriptors")
        if entries["source"]["input"] is not None:
            raise ChapterStop("configured execution requires canonical selected-source path")
        new_work_seen = False
        for name in configured_stages:
            if name == "narration":
                continue
            if name == "human_review":
                if not entries[name]["enabled"] and review_file is None and draft is None:
                    raise ChapterReviewPending(
                        "disabled human review requires existing attestation"
                    )
                continue
            replay_stage = not entries[name]["enabled"] or (
                expected_brief_identity is not None and name in {"argument", "audits", "reconcile"}
            )
            if replay_stage:
                if new_work_seen:
                    raise ChapterStop("configured disabled stage requires replay-only prefix")
                configured_replay.add(name)
            else:
                new_work_seen = True
                permission = (
                    limits.brief_cpu
                    if name in {"argument", "audits", "reconcile"}
                    else limits.adaptation_cpu
                    if name == "adaptation"
                    else limits.direction_cpu
                    if name == "direction"
                    else limits.script_cpu
                )
                if not permission:
                    raise ChapterHostBlocked("configured stage lacks explicit CPU permission")
        if targets == ["brief"] and (
            review_file is not None or expected_brief_identity is not None
        ):
            raise ChapterStop("configured brief target does not consume human review")
        callbacks = {
            "argument": argument_completion,
            "audits": audit_completion,
            "reconcile": reconcile_completion,
            "adaptation": adaptation_completion,
            "script": script_completion,
            "direction": direction_completion,
        }
        expected_actual = (
            argument_completion is scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
            and scripting._local_chapter_completion is scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
        )
        for name in configured_stages:
            if name in {"human_review", "narration"}:
                continue
            callback = callbacks[name]
            if callback is None:
                raise ChapterHostBlocked("configured stage requires explicit producer binding")
            actual = (
                callback is scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
                and scripting._local_chapter_completion
                is scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
            )
            if actual != expected_actual:
                raise ChapterStop("configured stage producer provenance differs from argument")
        if review_file is not None and expected_brief_identity is None:
            raise ChapterStop("configured resume requires frozen brief identity")
        if expected_brief_identity is not None and review_file is None and draft is None:
            raise ChapterReviewPending("configured resume requires explicit human review")
    if type(script_only) is not bool or (
        script_only
        and (
            not all((limits.brief_cpu, limits.adaptation_cpu, limits.script_cpu))
            or limits.direction_cpu
            or limits.kokoro_cpu
            or direction_completion is not None
            or narration_producer is not None
        )
    ):
        raise ChapterStop("script-only route requires exact text stages and no downstream work")
    verified = selected_scope.import_chapter(runner.root, selected_scope_path)
    if configured is not None and configured["source_sha256"] != verified.bundle_sha256:
        raise ChapterStop("configured selected source digest mismatch")
    scoped, manifest_sha = evaluation._section_scope(
        runner,
        selected_scope_path,
        section_manifest,
        selected_scope_path=selected_scope_path,
    )
    if scoped.fingerprint != verified.work.fingerprint:
        raise ChapterStop("hybrid selected work plan does not match verified import")
    if script_only and review_file is not None and expected_brief_identity is None:
        raise ChapterStop("script-only resume requires frozen brief identity")
    units, gaps, order = _full_source_scope(verified.book, scoped, None, [])
    if len(order) > chapter_hybrid.MAX_ENTRIES:
        raise ChapterStop("hybrid selected chapter exceeds finite original source cap")
    root = runner.root / "book-candidates"
    ledger_identity: dict[str, object] = {
        "chapter": verified.chapter_number,
        "parent_book_fingerprint": verified.book.fingerprint,
        "parent_source_fingerprint": verified.book.source_fingerprint,
        "parent_raw_sha256": verified.ref.raw_sha256,
        "parent_ingest_stage_key": verified.ref.ingest_stage_key,
        "work_plan_fingerprint": scoped.fingerprint,
        "section_manifest_sha256": manifest_sha,
        "selected_bundle_sha256": verified.bundle_sha256,
        "source_boundary": verified.book.source_boundary,
        "recovery_status": verified.book.recovery_status,
        "linked_sections": list(verified.linked_section_ids),
        "run_plan": (limits.fingerprint if configured is None else "CONFIGURED_HYBRID_SOURCE_V1"),
    }
    if script_only:
        ledger_identity["terminal_contract"] = "SCRIPT_ONLY_V1"
    try:
        ledger = chapter_hybrid.freeze(units, gaps, order, ledger_identity)
    except chapter_hybrid.HybridStop as exc:
        raise ChapterStop("hybrid immutable source scope preflight refused") from exc
    chapter_key = content_fingerprint(
        {
            "contract": chapter_hybrid.BRIEF_SCHEMA,
            "source": ledger["ledger_sha256"],
            "scope": scoped.fingerprint,
            "plan": (limits.fingerprint if configured is None else "CONFIGURED_HYBRID_SOURCE_V1"),
        }
    )
    base = root / "chapter-evaluations" / chapter_key
    stored = base / "source-ledger.json"
    source_bytes = evaluation._json_bytes(ledger)
    if stored.exists() or stored.is_symlink():
        if evaluation._read(stored, chapter_hybrid.MAX_SOURCE_BYTES + 1024) != source_bytes:
            raise ChapterStop("hybrid original source ledger changed on replay")
    else:
        evaluation._store(root, stored, ledger)
    summary: dict[str, object] = {
        "schema": "clipper-chapter-hybrid-preproduction-v1",
        "status": "AWAITING_EXPLICIT_CPU_HYBRID_CHAPTER_ARGUMENT",
        "chapter_scope_identity": chapter_key,
        "section_scope_sha256": manifest_sha,
        "included_units": len(units),
        "skipped_units": len(gaps),
        "parent_full_book_complete": False,
        "source_review": "DIRECT_SOURCE_UNREVIEWED",
        "mining_provenance": "DIRECT_SOURCE_NO_MINING",
        "source_boundary": verified.book.source_boundary,
        "selected_source_bundle_sha256": verified.bundle_sha256,
        "parent_original_reverified_on_host": False,
        "source_ledger_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "publish_eligible": False,
        "visual_calls": 0,
        "automation_claim": "NOT_YET_GENERATED",
    }
    if configured is not None:
        configured_results.update(
            {
                name: "NOT_REQUESTED" if entry["enabled"] else "DISABLED"
                for name, entry in configured["stages"].items()
                if name not in configured_stages
            }
        )
        # Source is an immutable supplied input, not an acquisition permission.
        configured_results["source"] = "REUSED"
        configured_results["human_review"] = "REQUIRED_NEXT"
        summary["configured_source_policy"] = "STRICT_SELECTED_INPUT_ONLY_NO_ACQUISITION"
        if "human_review" in configured_stages:
            configured_results["human_review"] = "AWAITING_HUMAN_REVIEW"
            configured_results["adaptation"] = "BLOCKED_HUMAN_REVIEW"
            configured_results["script"] = "BLOCKED_HUMAN_REVIEW"
        summary.update(
            {
                "configured_targets": configured["targets"],
                "configured_stage_results": configured_results,
            }
        )

    def retain_configured_receipt() -> None:
        if configured is None:
            return
        receipt = {
            "schema": "clipper-configured-chapter-execution-receipt-v1",
            "configuration_sha256": content_fingerprint(configured),
            "configuration": configured,
            "chapter_scope_identity": chapter_key,
            "selected_source_bundle_sha256": verified.bundle_sha256,
            "source_ledger_sha256": summary["source_ledger_sha256"],
            "source_policy": "STRICT_SELECTED_INPUT_ONLY_NO_ACQUISITION",
            "configured_lineage": configured_lineage,
            "stage_results": dict(configured_results),
            "status": summary["status"],
            "artifacts": {
                key: value
                for key, value in summary.items()
                if key.endswith(("_identity", "_identities", "_sha256"))
                and key != "configured_execution_receipt_identity"
            },
            "publish_eligible": False,
        }
        receipt_key = content_fingerprint(receipt)
        evaluation._store(root, base / f"configured-execution-{receipt_key}.json", receipt)
        summary["configured_execution_receipt_identity"] = receipt_key

    if configured is None and not limits.brief_cpu:
        return summary

    ledger_entries = chapter_hybrid.validate_ledger(ledger)
    if model_profile.active().constrain_audit_json:
        chapter_hybrid.preflight_narratable_source(ledger_entries)

    # A test callback never replaces pinned tokenizer proof for the actual CPU producer.
    authentic = (
        argument_completion is scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
        and scripting._local_chapter_completion is scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
    )
    retained_context: tuple[Any, int] | None = None
    tokens: Callable[[list[dict[str, str]]], int | dict[str, object]]
    if authentic:
        # Resolve actual pinned public tokenizer/config BEFORE producer hashing:
        # the source journal and recovery must never depend on whether a
        # snapshot happened to be downloaded by a later stage.
        if configured is not None and configured_replay:
            retained_context = scripting._public_book_context(local_files_only=True)
            tokens = partial(scripting._chapter_prompt_encoding, tokenizer=retained_context[0])
        else:
            scripting._public_book_context()
            tokens = scripting._chapter_prompt_encoding
    elif token_counter is not None:
        tokens = token_counter
    else:
        raise ChapterStop("hybrid injected-test tokenizer counter is required")

    material = whole_book.hybrid_chapter_producer_material()
    if replay_device is not None:
        # Rebuild a transferred cache key only. Never change the process device
        # or let a producer run under the recorded device of a different worker.
        if (
            not authentic
            or configured is None
            or replay_device not in {"cpu", "cuda"}
            or not (set(configured_stages) - {"source", "human_review", "narration", "direction"})
            <= configured_replay
        ):
            raise ChapterStop("transferred text requires disabled generation stages")
        material = {
            **material,
            "generation": {
                **cast(dict[str, object], material["generation"]),
                "device": replay_device,
            },
        }
    producer = chapter_hybrid.producer_identity(
        ledger_sha256=ledger["ledger_sha256"],
        chapter_scope_sha256=manifest_sha,
        selected_bundle_sha256=verified.bundle_sha256,
        plan_fingerprint=(
            limits.fingerprint
            if configured is None
            else content_fingerprint({"contract": "CONFIGURED_HYBRID_SOURCE_V1"})
        ),
        model_producer=material,
    )
    producer_sha256 = chapter_hybrid.digest(producer)
    summary["producer_identity_sha256"] = producer_sha256

    def stage_plan(name: str) -> ChapterPlan:
        if configured is None:
            return limits
        semantic = configured["stages"][name]["semantic"]
        overrides: dict[str, Any] = {
            ("max_attempts_per_stage" if key == "max_attempts" else key): (
                # "auto" plans carry the profile ceiling; the request resolves the budget.
                model_profile.active().max_output_tokens
                if value == pipeline_plan.AUTO_OUTPUT
                else value
            )
            for key, value in semantic.items()
            if key not in pipeline_plan.OPTIONAL_OFF_ZERO
        }
        return replace(limits, **overrides)

    def stage(
        name: str,
        request_stage: str,
        payload: dict[str, object],
        validate: Callable[[object], dict[str, Any]],
        completion: Callable[[dict[str, object]], str | scripting.PinnedQwenRawReceipt] | None,
        *,
        replay_only: bool = False,
        reconcile_schema: dict[str, Any] | None = None,
        merged_completion: Callable[
            [dict[str, object], bool, Callable[[], None]], tuple[str, list[dict[str, object]], int]
        ]
        | None = None,
        failure_sink: list[dict[str, object]] | None = None,
    ) -> tuple[dict[str, Any], str, str, int]:
        config_name = {
            "audit": "audits",
            "chapter_script": "script",
            "chapter_direction": "direction",
            "argument_batch": "argument",
        }.get(request_stage, request_stage)
        effective = stage_plan(config_name)
        stage_producer = producer
        local_limits: dict[str, object] | None = None
        if configured is not None:
            local_limits = pipeline_plan.canonical_semantic(
                configured["stages"][config_name]["semantic"]
            )
            stage_producer = {
                **producer,
                "configured_stage_lineage": configured_lineage[config_name],
                "configured_stage_contract": "CONFIGURED_HYBRID_STAGE_V1",
            }
            replay_only = replay_only or config_name in configured_replay
            if replay_device is not None and config_name == "direction":
                stage_producer = {
                    **stage_producer,
                    "model_producer": whole_book.hybrid_chapter_producer_material(),
                }
        try:
            prepared, request_key, _count = chapter_hybrid.request(
                request_stage,
                payload,
                reconcile_schema=reconcile_schema,
                output_tokens=effective.max_new_tokens,
                token_count=tokens,
                producer_identity=stage_producer,
                auto_output=(
                    local_limits is not None
                    and local_limits.get("max_new_tokens") == pipeline_plan.AUTO_OUTPUT
                ),
            )
        except chapter_hybrid.HybridStop as error:
            raise ChapterStop("hybrid pinned-token request preflight refused") from error
        # The resolved request budget is the stage budget: receipts and replay check against it.
        # The pre-resolution profile ceiling and the auto/fixed policy are kept so a retry
        # resolves its own output budget against its own (larger) prompt.
        output_ceiling = effective.max_new_tokens
        auto_policy = (
            local_limits is not None
            and local_limits.get("max_new_tokens") == pipeline_plan.AUTO_OUTPUT
        )
        effective = replace(effective, max_new_tokens=cast(int, prepared["max_new_tokens"]))

        def retry_builder(
            feedback: dict[str, object],
            *,
            _payload: dict[str, object] = payload,
            _stage: str = request_stage,
            _producer: dict[str, object] = stage_producer,
            _ceiling: int = output_ceiling,
            _auto: bool = auto_policy,
        ) -> tuple[dict[str, object], str]:
            try:
                retry, key, _n = chapter_hybrid.request(
                    _stage,
                    {**_payload, "retry_feedback": feedback},
                    reconcile_schema=reconcile_schema,
                    output_tokens=_ceiling,
                    token_count=tokens,
                    producer_identity=_producer,
                    auto_output=_auto,
                    seed=chapter_hybrid.RETRY_ATTEMPT_SEED,
                )
            except chapter_hybrid.HybridStop as error:
                raise ChapterStop("hybrid retry request preflight refused") from error
            return retry, key

        contract_version = f"clipper-hybrid-{request_stage}-v1"
        audit_contract = chapter_hybrid.audit_contract(model_profile.active().constrain_audit_json)
        if request_stage == "audit":
            contract_version = audit_contract
        elif request_stage == "reconcile":
            if model_profile.active().constrain_reconcile_json:
                contract_version = (
                    "clipper-hybrid-reconcile-structured-v4"
                    if merged_completion is not None
                    else "clipper-hybrid-reconcile-structured-v3"
                )
            contract_version += f"/{audit_contract}"
        result = _stage(
            root,
            name,
            payload,
            effective,
            validate,
            completion,
            replay_only=replay_only,
            replay_device=None if config_name == "direction" else replay_device,
            prepared_request=prepared,
            contract_version=contract_version,
            safe_context_tokens=chapter_hybrid.SAFE_CONTEXT_TOKENS,
            hybrid_request_identity=request_key,
            configured_stage_limits=local_limits,
            tokenizer_context=retained_context,
            retry_builder=retry_builder,
            merged_completion=merged_completion,
            failure_sink=failure_sink,
        )
        if configured is not None:
            if result[3] or configured_results.get(config_name) == "RAN":
                configured_results[config_name] = "RAN"
            else:
                configured_results[config_name] = "REUSED"
        return result

    replay = expected_brief_identity is not None
    projection = chapter_hybrid.projection(ledger_entries)
    argument_projection = projection
    argument_extra: dict[str, object] = {}
    batch_origins: list[str] = []
    batch_attempts: list[int] = []
    batch_keys: list[str] = []
    batch_tokens = (
        configured["stages"]["argument"]["semantic"].get("argument_batch_tokens", 0)
        if configured is not None
        else 0
    )
    batch_sections = bool(
        configured["stages"]["argument"]["semantic"].get("argument_batch_sections", 0)
        if configured is not None
        else 0
    )
    if batch_tokens:
        # Dynamic batches: window edges come from the exact pinned-tokenizer size of each
        # rendered request, so they follow the active profile and the configured budget.
        batch_contract = {
            "points": [chapter_hybrid.POINT_PLACEHOLDER],
            "source_links": [
                {
                    "id": "<an id from original_source>",
                    "role": "<one of ASSERTION, AUTHOR_EXAMPLE, COUNTEREXAMPLE, QUALIFICATION>",
                }
            ],
        }

        def batch_payload(window: list[dict[str, Any]], quota: int) -> dict[str, object]:
            return {
                "schema": chapter_hybrid.ARGUMENT_BATCH_SCHEMA,
                "ledger_sha256": ledger["ledger_sha256"],
                "original_source": chapter_hybrid.projection(window),
                "max_source_links": quota,
                "response_contract": batch_contract,
            }

        def batch_size(window: list[dict[str, Any]]) -> int:
            counted = tokens(
                chapter_hybrid._messages(
                    "argument_batch", batch_payload(window, chapter_hybrid.MAX_ARGUMENT_LINKS)
                )
            )
            return len(counted["token_ids"]) if isinstance(counted, dict) else int(counted)  # type: ignore[arg-type]

        try:
            batch_windows = chapter_hybrid.argument_batches(
                ledger_entries,
                budget=batch_tokens,
                count=batch_size,
                by_section=batch_sections,
            )
        except chapter_hybrid.HybridStop as error:
            raise ChapterStop("hybrid argument batching refused") from error
        quota = chapter_hybrid.argument_batch_quota(len(batch_windows))
        batch_results: list[dict[str, Any]] = []

        def validate_batch(raw: object, ids: list[str]) -> dict[str, Any]:
            return chapter_hybrid.validate_argument_batch(raw, ledger, ids)

        for batch_window in batch_windows:
            window_ids = [entry["id"] for entry in batch_window]
            result_batch, batch_key, origin_batch, tries = stage(
                "hybrid_argument_batch",
                "argument_batch",
                batch_payload(batch_window, quota),
                partial(validate_batch, ids=window_ids),
                argument_completion,
                replay_only=replay,
            )
            batch_results.append(result_batch)
            batch_origins.append(origin_batch)
            batch_attempts.append(tries)
            batch_keys.append(str(batch_key))
        try:
            merged = chapter_hybrid.merge_argument_batches(batch_results, quota=quota)
        except chapter_hybrid.HybridStop as error:
            raise ChapterStop("hybrid argument batches produced no source links") from error
        chosen = set(merged["candidate_ids"])
        argument_projection = chapter_hybrid.projection(
            [entry for entry in ledger_entries if entry["id"] in chosen]
        )
        argument_extra = {
            "batch_points": merged["points"],
            # Binds the exact batch artifacts (including links and roles the notes drop).
            "batch_receipt": hashlib.sha256("\n".join(batch_keys).encode()).hexdigest(),
        }
    argument, argument_key, argument_origin, argument_attempts = stage(
        "hybrid_argument",
        "argument",
        {
            "schema": chapter_hybrid.ARGUMENT_SCHEMA,
            "ledger_sha256": ledger["ledger_sha256"],
            "original_source": argument_projection,
            **argument_extra,
            "response_contract": {
                "hypothesis": chapter_hybrid.HYPOTHESIS_PLACEHOLDER,
                "questions": [chapter_hybrid.QUESTION_PLACEHOLDER],
                "source_links": [
                    {
                        "id": "<an id from original_source>",
                        "role": "<one of ASSERTION, AUTHOR_EXAMPLE, COUNTEREXAMPLE, QUALIFICATION>",
                    }
                ],
            },
        },
        lambda raw: (
            chapter_hybrid.validate_argument(
                raw, ledger, allowed=[str(entry[0]) for entry in argument_projection] or None
            )
            if batch_tokens
            else chapter_hybrid.validate_argument(raw, ledger)
        ),
        argument_completion,
        replay_only=replay,
    )
    if any(origin != argument_origin for origin in batch_origins):
        raise ChapterStop("argument batch provenance differs from argument")
    audits: list[dict[str, Any]] = []
    audit_keys: list[str] = []
    audit_attempts = 0
    constrain_audit_json = model_profile.active().constrain_audit_json
    windows = chapter_hybrid.audit_windows(ledger)
    for window in windows:

        def validate_local(raw: object, scoped: dict[str, object] = window) -> dict[str, Any]:
            return chapter_hybrid.validate_audit(
                raw, ledger, scoped, constrained_json=constrain_audit_json
            )

        audit, identity, origin, attempts = stage(
            "hybrid_audit",
            "audit",
            {
                "schema": chapter_hybrid.AUDIT_SCHEMA,
                "ledger_sha256": ledger["ledger_sha256"],
                "initial_hypothesis": argument,
                "window": window,
                **({"last_audit_id": windows[-1]["audit_id"]} if constrain_audit_json else {}),
                "response_contract": {
                    "audit_id": window["audit_id"],
                    "core_ids": window["core_ids"],
                    "decisions": chapter_hybrid.audit_decision_rows(ledger, window),
                    "disagreements": [
                        {
                            "id": f"{window['audit_id']}-d01",
                            "issue": "missing/contradictory arguments requiring revision",
                            "proposed_change": "What should change and why",
                            "evidence": [{"id": "core ID", "role": "ASSERTION"}],
                        }
                    ],
                },
            },
            validate_local,
            audit_completion,
            replay_only=replay,
        )
        audits.append(audit)
        audit_keys.append(identity)
        audit_attempts += attempts
        if origin != argument_origin:
            raise ChapterStop("hybrid argument/audit producer provenance changed")

    beat_limit = stage_plan("reconcile").max_beats

    def validated_brief(raw: object) -> dict[str, Any]:
        if constrain_audit_json:
            chapter_hybrid._object(raw, {"argument", "amendments", "resolutions"}, report_keys=True)
        result = chapter_hybrid.reconcile(
            raw,
            ledger,
            argument,
            audits,
            max_beats=beat_limit,
            defer_regrouped_prose=constrain_audit_json,
        )
        if not constrain_audit_json and len(result["beats"]) > beat_limit:
            raise ChapterStop("hybrid coherent argument exceeds bounded grouped-beat capacity")
        return result

    reconcile_payload: dict[str, Any] = {
        "schema": chapter_hybrid.BRIEF_SCHEMA,
        "ledger_sha256": ledger["ledger_sha256"],
        "complete_original_source": projection,
        "initial_argument": argument,
        "local_audits": audits,
        "response_contract": {
            "argument": "one reconciled connected argument covering original chapter",
            "amendments": [
                {
                    "id": "source ID",
                    "from": "keep/compress/omit",
                    "to": "keep/compress/omit",
                    "reason": "explicit source-grounded change",
                    "evidence": [{"id": "source ID", "role": "ASSERTION"}],
                }
            ],
            "resolutions": [
                {
                    "id": "audit-d01",
                    "resolution": "accepted/rejected/qualified",
                    "reason": "source-grounded disagreement resolution",
                    "evidence": [{"id": "source ID", "role": "ASSERTION"}],
                }
            ],
            "beats": [
                {
                    "beat_id": "beat-001",
                    "spans": [{"id": "source ID", "role": "ASSERTION"}],
                    "meaning": "source-grounded meaning",
                    "qualification": "qualified paraphrase",
                    "causal_link": "relation to neighboring argument",
                    "essential": True,
                }
            ],
        },
    }
    refresh_contract: dict[str, object] = {}
    if constrain_audit_json:
        contract = reconcile_payload["response_contract"]
        contract["argument"] = f"<{contract['argument']}>"
        beat_contract = contract.pop("beats")
        for field in ("spans", "essential"):
            del beat_contract[0][field]
        for field in ("meaning", "qualification", "causal_link"):
            beat_contract[0][field] = f"<{beat_contract[0][field]}>"
        refresh_contract = {"argument": contract["argument"], "beats": beat_contract}
    proposal_schema = None
    if model_profile.active().constrain_reconcile_json:
        proposal_schema = chapter_hybrid.proposal_schema(ledger_entries, audits)
        if not any(audit["disagreements"] for audit in audits):
            reconcile_payload["response_contract"]["resolutions"] = []
    brief, brief_key, brief_origin, brief_attempts = stage(
        "hybrid_reconcile",
        "reconcile",
        reconcile_payload,
        validated_brief,
        reconcile_completion,
        reconcile_schema=proposal_schema,
        replay_only=replay,
    )
    if "revised_host_beats" in brief:
        if brief_origin != argument_origin:
            raise ChapterStop("hybrid reconciliation proposal producer provenance changed")
        proposal = brief["proposal"]
        proposal_key = brief_key
        refresh_payload = {
            **reconcile_payload,
            "host_beats": brief["revised_host_beats"],
            "accepted_amendments": proposal["amendments"],
            "reconciliation_proposal_identity": proposal_key,
            "response_contract": refresh_contract,
        }
        if reconcile_completion is None:
            raise ChapterHostBlocked("chapter reconciliation completion unavailable")
        chunk_failures: list[dict[str, object]] = []
        complete_chunks = functools.partial(
            _complete_reconcile_chunks,
            brief["revised_host_beats"],
            proposal["argument"],
            {entry["id"]: entry["text"] for entry in ledger_entries},
            refresh_contract["beats"],
            completion=reconcile_completion,
            token_count=tokens,
            producer=producer,
            failure_sink=chunk_failures,
        )

        def merged_completion(
            request: dict[str, object], real_qwen: bool, verify_owner: Callable[[], None]
        ) -> tuple[str, list[dict[str, object]], int]:
            return complete_chunks(request, real_qwen=real_qwen, verify_owner=verify_owner)

        brief, brief_key, brief_origin, refresh_attempts = stage(
            "hybrid_reconcile",
            "reconcile",
            refresh_payload,
            lambda raw: chapter_hybrid.reconcile(
                proposal,
                ledger,
                argument,
                audits,
                max_beats=beat_limit,
                revised_prose=raw,
                proposal_identity=proposal_key,
            ),
            reconcile_completion,
            replay_only=replay,
            merged_completion=merged_completion,
            failure_sink=chunk_failures,
        )
        brief_attempts += refresh_attempts
        summary["reconciliation_proposal_identity"] = proposal_key
    if brief_origin != argument_origin:
        raise ChapterStop("hybrid final reconciliation producer provenance changed")
    if expected_brief_identity is not None and brief_key != expected_brief_identity:
        raise StaleReviewedAudit(STALE_AUDIT_REASON)
    summary.update(
        {
            "status": "AWAITING_HUMAN_CHAPTER_BEAT_REVIEW",
            "brief_identity": brief_key,
            "brief_payload_sha256": brief["brief_sha256"],
            "argument_identity": argument_key,
            "audit_identities": audit_keys,
            "audit_contract": chapter_hybrid.audit_contract(
                model_profile.active().constrain_audit_json
            ),
            "argument_attempts": argument_attempts,
            **(
                {
                    "argument_batch_attempts": sum(batch_attempts),
                    "argument_batch_identities": batch_keys,
                }
                if batch_tokens
                else {}
            ),
            "audit_attempts": audit_attempts,
            "brief_attempts": brief_attempts,
            "brief_provenance": brief_origin,
            "automation_claim": (
                brief_origin.removesuffix("_QWEN")
                if brief_origin in {"ACTUAL_CPU_QWEN", "ACTUAL_CUDA_QWEN"}
                else "INJECTED_TEST"
            ),
        }
    )
    if configured is not None:
        from . import brief_acceptance

        checks = brief_acceptance.check_brief(
            brief, ledger, require_narrative_flags=constrain_audit_json
        )
        failures = [item.name for item in checks if not item.passed and not item.advisory]
        summary["brief_acceptance_sha256"] = content_fingerprint([asdict(item) for item in checks])
        summary["brief_acceptance_failures"] = failures
        if (not checks or failures) and (review_file is not None or draft is not None):
            raise ChapterStop(
                "reviewed chapter failed mandatory brief acceptance criteria: "
                + ", ".join(failures)
            )
    if configured is not None and configured["targets"] == ["brief"]:
        summary["status"] = "BRIEF_READY_UNREVIEWED"
        retain_configured_receipt()
        return summary
    if draft is not None:
        if not replay or configured is None:
            raise ChapterStop("automated draft needs a replayed brief")
        assessment = brief_acceptance.assess_draft(brief, ledger, draft["nli_revision"], root)
        if assessment["decision"] != "SUPPORTED_DRAFT":
            raise ChapterReviewPending("draft evidence needs independent review")
        human = {
            "schema": "clipper-machine-draft-v1",
            "policy": draft["policy"],
            "brief_artifact_identity": brief_key,
            "assessment": content_fingerprint(assessment),
        }
        review_sha = content_fingerprint(human)
        evaluation._store(
            root,
            base / f"draft-review-{review_sha}.json",
            {"binding": human, "assessment": assessment, "publish_eligible": False},
        )
        configured_results["human_review"] = "NOT_HUMAN_REVIEWED"
        summary["draft_review_sha256"] = review_sha
    else:
        if review_file is None:
            retain_configured_receipt()
            return summary
        try:
            review_bytes = evaluation._read(review_file, 250_000)
            review: object = whole_book.load_strict_reply(review_bytes)
            if not isinstance(review, dict) or review.get("brief_artifact_identity") != brief_key:
                raise ChapterStop("hybrid human review artifact identity differs from frozen brief")
            human = chapter_hybrid.validate_human_review(
                {key: value for key, value in review.items() if key != "brief_artifact_identity"},
                brief,
                ledger,
            )
        except (ValueError, OSError, KeyError, TypeError, RecursionError):
            if replay:
                raise ChapterReviewPending(
                    "hybrid human semantic review absent or invalid"
                ) from None
            raise
        review_sha = hashlib.sha256(review_bytes).hexdigest()
        evaluation._store(
            root,
            base / f"human-review-{review_sha}.json",
            {
                "schema": chapter_hybrid.REVIEW_SCHEMA,
                "review": review,
                # FP-39: the bytes the identity was taken from travel with the
                # record, so a reader can recompute the digest instead of trusting
                # the copy of it.
                "review_bytes": review_bytes.decode("utf-8", "strict"),
                "semantic_intervention": "HUMAN_ATTESTED_NOT_INDEPENDENTLY_PROVEN",
                "review_sha256": review_sha,
                "publish_eligible": False,
            },
        )
        if configured is not None:
            configured_results["human_review"] = "HUMAN_ATTESTED"
        summary["human_review_sha256"] = review_sha
        summary["human_attested_beat_count"] = len(human["beat_decisions"])
    review_field = "human_review_sha256" if draft is None else "draft_review_sha256"
    review_label = (
        "HUMAN_ATTESTED_NOT_INDEPENDENTLY_PROVEN" if draft is None else "AUTOMATED_DRAFT_ONLY"
    )
    review_input = "human_semantic_review" if draft is None else "machine_draft_assessment"
    if on_resume_verified is not None:
        if not replay:
            raise ChapterStop("hybrid resume claim requires exact journaled brief")
        on_resume_verified()
    if configured is None and not limits.adaptation_cpu:
        return {**summary, "status": "AWAITING_EXPLICIT_CPU_CHAPTER_ADAPTATION"}
    if on_stage_progress is not None:
        on_stage_progress("ADAPTATION_IN_FLIGHT", None)
    # The human-approved narration script feeds adaptation on the hybrid route, the path the
    # real chapter runs take. It is built only from the exact reviewed question and the frozen
    # brief's own spans, and it fails closed: a script that cannot pass its source-binding
    # checks stops the run before adaptation instead of reaching it.
    narration = chapter_hybrid.narration_script(
        brief,
        chapter_hybrid.reviewed_loop_question(human),
        max_words=stage_plan("script").max_words if configured is not None else None,
    )
    spoken = chapter_hybrid.narration_text(narration, brief)
    summary["narration_status"] = (
        "APPLIED" if spoken is not None else "SKIPPED_NO_REVIEWED_QUESTION"
    )
    adapt_request: dict[str, Any] = {
        "schema": ADAPT_SCHEMA,
        "brief": brief,
        review_input: human,
        "response_contract": (
            "Existing chapter adaptation JSON with exactly these top-level keys: throughline, "
            "narrative_form, choice_reason, beats, characters, locations, props. "
            "Each beat has exactly: beat_id, decision (keep, compress or omit), reason, "
            "qualification, illustration (BOOK_GROUNDED or INVENTED_ILLUSTRATION). "
            "Copy each reviewed qualification exactly. Keep or compress every beat. "
            "Each character, location and prop has exactly: id, name, initial_state."
        ),
    }
    if spoken is not None:
        adapt_request["narration"] = spoken
    treatment, adapt_key, adapt_origin, adapt_attempts = stage(
        "adaptation",
        "adaptation",
        adapt_request,
        lambda raw: chapter_hybrid.validate_adaptation(raw, brief, stage_plan("adaptation")),
        adaptation_completion,
    )
    summary.update({"adaptation_identity": adapt_key, "adaptation_attempts": adapt_attempts})
    if on_stage_progress is not None:
        on_stage_progress("ADAPTATION_VERIFIED", adapt_key)
    if configured is None and not limits.script_cpu:
        return {**summary, "status": "AWAITING_EXPLICIT_CPU_CHAPTER_SCRIPT"}
    if on_stage_progress is not None:
        on_stage_progress("SCRIPT_IN_FLIGHT", None)
    script, script_key, script_origin, script_attempts = stage(
        "chapter_script",
        "chapter_script",
        {
            "schema": SCRIPT_SCHEMA,
            "brief": brief,
            review_input: human,
            "adaptation": treatment,
            **({"reviewed_narration": spoken} if spoken is not None else {}),
            "response_contract": (
                "Existing chapter connected multi-scene script JSON with top-level keys title "
                "and scenes. Each scene has exactly: scene_id (scene-01, scene-02, ... in "
                "order), previous_id (null for the first scene, else the prior scene_id), "
                "next_id (null for the last scene, else the next scene_id), purpose, action, "
                "environment_id (a location id from the adaptation), narration, dialogue "
                "(a list of at most 2 objects with exactly speaker_id, text, fiction_label "
                "INVENTED_DIALOGUE; empty unless illustration_label is INVENTED_ILLUSTRATION), "
                "beat_ids (kept or compressed beat ids), illustration_label (SOURCE_ACCOUNT or "
                "INVENTED_ILLUSTRATION), transition, consequence. "
                + (
                    "Use every beat once in order. Set narration to FROM_REVIEWED_BEATS "
                    "and dialogue to []. The host inserts reviewed_narration verbatim."
                    if spoken is not None
                    else "Preserve every cited qualification verbatim in the scene narration."
                )
            ),
        },
        lambda raw: chapter_hybrid.validate_script(
            raw, treatment, brief, stage_plan("script"), spoken=spoken
        ),
        script_completion,
    )
    if draft is not None and (
        not spoken
        or any(s["dialogue"] for s in script["scenes"])
        or " ".join(s["narration"] for s in script["scenes"]) != " ".join(r["text"] for r in spoken)
    ):
        raise ChapterReviewPending("draft narration no longer matches supported beats")
    summary.update(
        {
            "script_identity": script_key,
            "script_scene_count": len(script["scenes"]),
            "script_attempts": script_attempts,
        }
    )
    if (script_only or configured is not None) and any(
        origin != argument_origin for origin in (adapt_origin, script_origin)
    ):
        raise ChapterStop("hybrid script-only text stages have mismatched producer provenance")
    if on_stage_progress is not None:
        on_stage_progress("SCRIPT_VERIFIED", script_key)
    if script_only or configured is not None:
        record = {
            "schema": (
                "clipper-chapter-private-script-result-v1"
                if draft is None
                else "clipper-chapter-draft-script-v1"
            ),
            **(
                {"brief_acceptance_sha256": summary["brief_acceptance_sha256"]}
                if configured is not None
                else {}
            ),
            "chapter_scope_identity": chapter_key,
            "source_ledger_sha256": summary["source_ledger_sha256"],
            "selected_source_bundle_sha256": verified.bundle_sha256,
            "source_boundary": verified.book.source_boundary,
            "parent_original_reverified_on_host": False,
            "source_mining_provenance": "DIRECT_SOURCE_NO_MINING",
            "producer_identity_sha256": producer_sha256,
            "argument_key": argument_key,
            "audit_keys": audit_keys,
            "brief_key": brief_key,
            review_field: review_sha,
            "semantic_intervention": review_label,
            "adaptation_key": adapt_key,
            "script_key": script_key,
            "scene_count": len(script["scenes"]),
            "text_provenances": [argument_origin, brief_origin, adapt_origin, script_origin],
            "source_recovery": verified.book.recovery_status,
            "script_review": "UNREVIEWED",
            "publish_eligible": False,
        }
        result_key = content_fingerprint(record)
        evaluation._store(root, base / f"chapter-result-{result_key}.json", record)
        summary.update(
            {
                "status": (
                    ("CHAPTER_SCRIPT_READY_UNREVIEWED" if draft is None else "PRIVATE_DRAFT_SCRIPT")
                    if argument_origin in {"ACTUAL_CPU_QWEN", "ACTUAL_CUDA_QWEN"}
                    else "TEST_DOUBLE_CHAPTER_SCRIPT_READY_UNREVIEWED"
                ),
                "final_result_identity": result_key,
                "semantic_intervention": review_label,
                "script_review": "UNREVIEWED",
            }
        )
        if not downstream:
            retain_configured_receipt()
            return summary
        if draft is not None:
            if draft.get("script_result_identity") != result_key:
                raise ChapterStop("private draft changed before narration")
            summary.update(script_result_identity=result_key, script_review="AUTOMATED_DRAFT_ONLY")
        else:
            approval_key = verify_script_approval(script_approval, result_key)
            evaluation._store(root, base / f"script-approval-{approval_key}.json", script_approval)
            summary.update(
                {
                    "script_approval_sha256": approval_key,
                    "script_result_identity": result_key,
                    "script_review": "HUMAN_ATTESTED",
                }
            )
    audio: list[dict[str, Any]] | None = None
    audio_origin = "NO_AUDIO"
    narration_report_key: str | None = None
    if limits.kokoro_cpu:
        if on_stage_progress is not None:
            on_stage_progress("NARRATION_IN_FLIGHT", None)
        audio, audio_origin, narration_report_key = _narrate(
            root, script, stage_plan("narration"), narration_producer
        )
        if downstream:
            configured_results["narration"] = "VERIFIED"
        if on_stage_progress is not None:
            on_stage_progress("NARRATION_VERIFIED", narration_report_key)
    summary["narration_report_identity"] = narration_report_key
    direction_plan = stage_plan("direction") if limits.direction_cpu else stage_plan("script")
    times = _timings(script, direction_plan, audio)
    if not limits.direction_cpu:
        if downstream:
            summary.update(
                {
                    "status": "CHAPTER_NARRATION_READY_UNREVIEWED"
                    if audio_origin == "ACTUAL_CPU_KOKORO" and argument_origin.startswith("ACTUAL_")
                    else "TEST_DOUBLE_CHAPTER_NARRATION_READY_UNREVIEWED",
                    "audio_provenance": audio_origin,
                    "final_result_identity": narration_report_key,
                }
            )
            retain_configured_receipt()
            return summary
        return {**summary, "status": "AWAITING_EXPLICIT_CPU_CHAPTER_DIRECTION"}
    if on_stage_progress is not None:
        on_stage_progress("DIRECTION_IN_FLIGHT", None)
    shots, direction_key, direction_origin, direction_attempts = stage(
        "chapter_direction",
        "chapter_direction",
        {
            "schema": DIRECTION_SCHEMA,
            "scenes": script["scenes"],
            "adaptation": treatment,
            "timings": times,
            "source": {"ledger_sha256": ledger["ledger_sha256"], "brief": brief_key},
            "response_contract": (
                "Return only shots, a list in scene order. Each shot has exactly shot_id "
                "(shot-001, shot-002, ...), scene_id, purpose, action, environment_id, "
                "camera, transition, entity_ids, state_before and state_after (maps keyed "
                "by those entity IDs), start_seconds and end_seconds. Cover every timing "
                "contiguously. Start with each entity's initial_state and carry its state "
                "forward. Show a concrete change in every scene."
            ),
        },
        lambda raw: _direction_validate(raw, script, treatment, times, direction_plan),
        direction_completion,
    )
    if on_stage_progress is not None:
        on_stage_progress("DIRECTION_VERIFIED", direction_key)
    expected_direction = argument_origin
    if (
        downstream
        and replay_device == "cuda"
        and scripting._qwen_device() == "cpu"
        and argument_origin == "ACTUAL_CUDA_QWEN"
    ):
        # Only the already verified, fully replayed script may pass to a local director.
        expected_direction = "ACTUAL_CPU_QWEN"
    if (
        adapt_origin != argument_origin
        or script_origin != argument_origin
        or direction_origin != expected_direction
    ):
        raise ChapterStop("hybrid chapter text stages have mismatched producer provenance")
    synthetic = (
        argument_origin not in {"ACTUAL_CPU_QWEN", "ACTUAL_CUDA_QWEN"}
        or audio_origin == "INJECTED_TEST_WAV"
    )
    final_status = (
        "TEST_DOUBLE_HYBRID_CHAPTER_TEXT_READY_UNREVIEWED"
        if synthetic
        else "CHAPTER_PREPRODUCTION_READY_UNREVIEWED"
        if audio is not None
        else "CHAPTER_TEXT_PLAN_READY_NO_AUDIO_UNREVIEWED"
    )
    record = {
        "schema": (
            "clipper-chapter-private-preproduction-result-v2"
            if draft is None
            else "clipper-chapter-draft-preproduction-v1"
        ),
        **(
            {
                **(
                    {"script_approval_sha256": summary["script_approval_sha256"]}
                    if draft is None
                    else {
                        "semantic_intervention": review_label,
                        "draft_policy_sha256": draft["policy"],
                    }
                ),
                "script_result_identity": summary["script_result_identity"],
            }
            if downstream
            else {}
        ),
        "chapter_scope_identity": chapter_key,
        "source_ledger_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_boundary": verified.book.source_boundary,
        "selected_source_bundle_sha256": verified.bundle_sha256,
        "parent_original_reverified_on_host": False,
        "linked_section_completeness": "UNVERIFIED_REQUIRES_SOURCE_REVIEW",
        "source_mining_provenance": "DIRECT_SOURCE_NO_MINING",
        "source_mining_producer_fingerprint": None,
        "producer_identity_sha256": producer_sha256,
        "progress_sha256": None,
        "brief_key": brief_key,
        "argument_key": argument_key,
        "audit_keys": audit_keys,
        review_field: review_sha,
        "adaptation_key": adapt_key,
        "script_key": script_key,
        "direction_key": direction_key,
        "shot_count": len(shots["shots"]),
        "scene_count": len(script["scenes"]),
        "timings": times,
        "narration_report_key": narration_report_key,
        "narration_report_relative_path": (
            f"narration-report-{narration_report_key}.json"
            if narration_report_key is not None
            else None
        ),
        "audio_records": audio,
        "audio_provenance": audio_origin,
        "text_provenances": [
            argument_origin,
            brief_origin,
            adapt_origin,
            script_origin,
            direction_origin,
        ],
        "story_review": "PENDING_INDEPENDENT_REVIEW",
        "visual_identity_enforced": False,
        "visual_calls": 0,
        "source_authenticity": verified.book.source.authorization_status,
        "source_recovery": verified.book.recovery_status,
        "publish_eligible": False,
    }
    result_key = content_fingerprint(record)
    evaluation._store(root, base / f"chapter-result-{result_key}.json", record)
    summary.update(
        {
            "status": final_status,
            "final_result_identity": result_key,
            "direction_identity": direction_key,
            "direction_attempts": direction_attempts,
            "audio_provenance": audio_origin,
            "narration_report_identity": narration_report_key,
            "publish_eligible": False,
        }
    )
    if downstream:
        if audio is not None:
            storyboard = {
                "schema": "clipper-private-chapter-storyboard-v1",
                "preproduction_identity": result_key,
                "result": record,
                "shots": shots["shots"],
                "scenes": script["scenes"],
                "publish_eligible": False,
            }
            board_key = content_fingerprint(storyboard)
            evaluation._store(root, base / f"storyboard-{board_key}.json", storyboard)
            summary["storyboard_identity"] = board_key
        retain_configured_receipt()
    return summary
