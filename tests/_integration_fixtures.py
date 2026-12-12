"""Generated source and request-driven model doubles for chapter integration."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from public_book_fixture_support import (
    _hybrid_creative_output,
    _injected_hybrid_response,
    _selected_hybrid_source,
)

from clipper.books import chapter, pipeline_plan
from clipper.books import chapter_hybrid as hybrid
from clipper.books.orchestrator import BookOrchestrator

PROFILE = "qwen3.5-4b-constrained-audit"
HEADINGS = ["Copper Lantern Trials", "VIOLET HINGE RESULTS"]
LABELS = ["X", "7"]
CAPTION = "Figure 1. A violet hinge beside a paper vane."
FRAGMENTS = ["Copper.", "Velvet.", "Violet.", "Wicker.", "Marble.", "Silver."]
NOTES = ["* The invented vane was dry.", "* The spare hinge remained in its box."]
OMITTED = {*HEADINGS, *LABELS, CAPTION, *NOTES}


def chapter_texts(size: int = 100, shape: str = "mixed") -> list[str]:
    """Size includes the two appended notes."""
    ordinary = [
        f"Trial {index} moved a violet hinge until the paper vane tipped toward the basin."
        for index in range(size - 2)
    ]
    if shape == "mixed":
        ordinary[:12] = [
            HEADINGS[0],
            ordinary[0],
            LABELS[0],
            HEADINGS[1],
            CAPTION,
            *FRAGMENTS,
            LABELS[1],
        ]
        ordinary[18] = "Would the paper vane tip if the copper latch stayed shut?"
    elif shape == "structural":
        ordinary = [f"Violet Hinge Trial {index}" for index in range(size - 2)]
    elif shape == "fragments":
        ordinary = (FRAGMENTS * size)[: size - 2]
    return [*ordinary, *NOTES]


def selected_source(root: Path, texts: list[str]) -> tuple[BookOrchestrator, Path, Path]:
    return _selected_hybrid_source(
        root,
        chapter_blocks=(texts[:-2], texts[-2:], ["An unrelated invented windmill stood idle."]),
    )


def payload(request: dict[str, object]) -> dict[str, Any]:
    return hybrid.input_payload(cast(list[dict[str, str]], request["messages"]))


@dataclass
class Model:
    texts: list[str]
    roles: str = "noisy"
    fault: Callable[[str, dict[str, Any], dict[str, Any]], str | None] | None = None
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)

    def complete(self, stage: str, request: dict[str, object]) -> str:
        data = payload(request)
        if stage == "reconcile":
            stage = "chunk" if "host_beats" in data else "proposal"
        self.calls.append((stage, data))
        self.prompts.append(cast(list[dict[str, str]], request["messages"])[-1]["content"])
        if stage == "argument":
            eligible = [row for row in data["original_source"] if len(row[-1]) > 2]
            preferred = [row for row in eligible if row[-1] not in OMITTED]
            reply = {
                "hypothesis": "The vane moves only when the copper hinge clears the latch.",
                "questions": ["Does keeping the latch shut prevent the vane from tipping?"],
                "source_links": [{"id": (preferred or eligible)[0][0], "role": "ASSERTION"}],
            }
        elif stage == "audit":
            window = data["window"]
            reply = {
                "audit_id": window["audit_id"],
                "core_ids": window["core_ids"],
                "disagreements": [],
                "decisions": [self.decision(row) for row in window["core"]],
            }
        elif stage in {"proposal", "chunk"}:
            reply = json.loads(_injected_hybrid_response("reconcile", request))
            for row in reply.get("beats", []):
                for beat_key in ("meaning", "qualification", "causal_link"):
                    if isinstance(row.get(beat_key), str):
                        row[beat_key] = f"{row[beat_key]} Detail for {row['beat_id']}."
            if stage == "proposal" and self.fault is None and self.roles == "noisy":
                sid = next(
                    row[0] for row in data["complete_original_source"] if row[-1] not in OMITTED
                )
                reply["amendments"] = [
                    {
                        "id": sid,
                        "from": "keep",
                        "to": "compress",
                        "reason": "Keep the trial result while condensing the setup.",
                        "evidence": [{"id": sid, "role": "ASSERTION"}],
                    }
                ]
        else:
            reply = json.loads(_hybrid_creative_output(stage, request))
            if stage == "chapter_script":
                ids = [beat["beat_id"] for beat in data["adaptation"]["beats"]]
                for index, scene in enumerate(reply["scenes"]):
                    start, end = index * len(ids) // 3, (index + 1) * len(ids) // 3
                    scene["beat_ids"] = ids[start:end] or ids[:1]
        if self.fault is not None:
            raw = self.fault(stage, data, reply)
            if raw is not None:
                return raw
        return json.dumps(reply)

    def decision(self, row: list[str]) -> dict[str, Any]:
        sid, text = row[0], row[-1]
        if text in LABELS:
            return {"id": sid, "decision": "omit", "reason": hybrid.OMIT_REASON, "evidence": []}
        index = self.texts.index(text)
        first = next(i for i, value in enumerate(self.texts) if value not in OMITTED)
        last = len(self.texts) - 3
        role = "setup"
        if self.roles == "noisy":
            role = {
                first: "hook",
                23: "payoff",
                38: "loop",
                59: "hook",
                last - 1: "payoff",
                last: "loop",
            }.get(index, role)
        elif self.roles == "all_hook":
            role = "hook"
        elif self.roles == "first_loop" and index == first:
            role = "loop"
        elif self.roles == "middle_payoff" and index == last // 2:
            role = "payoff"
        elif self.roles == "incomplete":
            role = {first: "hook", first + 1: "loop"}.get(index, role)
        return {
            "id": sid,
            "decision": "keep",
            "reason": hybrid.CONSTRAINED_REASONS[0],
            "beat_role": role,
            "evidence": [{"id": sid, "role": "ASSERTION"}],
        }

    def run(
        self, source: tuple[BookOrchestrator, Path, Path], *, max_beats: int = 20, **kwargs: Any
    ) -> dict[str, object]:
        reviewed = "review_file" in kwargs
        config = pipeline_plan.template(source[1].stem, "script" if reviewed else "brief", PROFILE)
        for stage in ("reconcile", "adaptation", "script"):
            config["stages"][stage]["semantic"]["max_beats"] = max_beats
        if reviewed:
            for stage in ("argument", "audits", "reconcile", "human_review"):
                config["stages"][stage]["enabled"] = False
        return chapter.evaluate_hybrid_chapter(
            *source,
            plan=chapter.ChapterPlan(
                brief_cpu=not reviewed,
                adaptation_cpu=reviewed,
                script_cpu=reviewed,
                max_beats=max_beats,
            ),
            pipeline_config=config,
            argument_completion=lambda req: self.complete("argument", req),
            audit_completion=lambda req: self.complete("audit", req),
            reconcile_completion=lambda req: self.complete("reconcile", req),
            adaptation_completion=lambda req: self.complete("adaptation", req),
            script_completion=lambda req: self.complete("chapter_script", req),
            token_counter=lambda _messages: 1200,
            **kwargs,
        )
