"""Model-free adversarial checks for hybrid chapter source/decision contracts."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from public_book_fixture_support import (
    _bundle,
    _hybrid_creative_output,
    _hybrid_wav,
    _injected_hybrid_response,
    _selected_hybrid_source,
    ingested,
)
from test_books_chapter_host import _call, _legacy_approval, _locked, _private_setup

from clipper.books import (
    chapter,
    chapter_host,
    constrained,
    evaluation,
    model_profile,
    scripting,
    selected_scope,
    whole_book,
)
from clipper.books import chapter_hybrid as hybrid
from clipper.books.orchestrator import BookOrchestrator


def _original(
    count: int = 101,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str]]:
    units: list[dict[str, object]] = []
    for index in range(count):
        text = f"Unit {index}: an example and an assertion about choices."
        if index == 2:
            text = "She chose it. But this claim only holds under a narrow condition."
        if index == 3:
            text = "That condition was not universal; a contrary example disproves it."
        if index == 5:
            text = "A repeated term, term, can mean something different in context."
        if index == 6:
            text = "العربية: تُفسَّر الدلالة هنا، و naïve — 🧭 demonstrates Unicode offsets."
        units.append(
            {
                "source_id": f"unit-parent-{index:04d}",
                "kind": "CANONICAL_WORK_UNIT",
                "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "unit_fingerprint": "f" * 64,
                "anchor": f"section-{index // 20}",
                "origin": "source",
                "review_status": "unreviewed",
                "research_link_status": "none",
                "section_id": f"s-{index // 20}",
                "source_path": f"section-{index // 20}.html",
                "original_parent_ordinal": index,
            }
        )
    gaps: list[dict[str, object]] = [
        {
            "source_id": "gap-unresolved",
            "kind": "UNRECOVERED_OR_EMPTY_SOURCE_MARKER",
            "text": "",
            "anchor": "unrecovered",
            "origin": "unrecovered_image",
        }
    ]
    return units, gaps, [str(u["source_id"]) for u in units] + ["gap-unresolved"]


def _ledger(count: int = 101) -> dict[str, object]:
    units, gaps, ordered = _original(count)
    return hybrid.freeze(units, gaps, ordered, {"chapter": 1, "parent": "a" * 64})


def _audit_outputs(ledger: dict[str, object]) -> list[dict[str, object]]:
    outputs: list[dict[str, object]] = []
    for window in hybrid.audit_windows(ledger):
        decisions = []
        for sid in window["core_ids"]:
            source = {entry["id"]: entry for entry in hybrid.validate_ledger(ledger)}[sid]
            if source["kind"] == "CANONICAL_WORK_UNIT":
                evidence = [
                    {
                        "id": sid,
                        "start": 0,
                        "end": len(source["text"]),
                        "role": "ASSERTION",
                    }
                ]
                decision = "keep"
            else:
                evidence = []
                decision = "omit"
            decisions.append(
                {
                    "id": sid,
                    "decision": decision,
                    "reason": "Original argument or explicit unresolved source marker",
                    "evidence": evidence,
                }
            )
        outputs.append(
            {
                "audit_id": window["audit_id"],
                "core_ids": window["core_ids"],
                "decisions": decisions,
                "disagreements": [],
            }
        )
    return outputs


def _reconciliation(ledger: dict[str, object]) -> dict[str, object]:
    entries = [e for e in hybrid.validate_ledger(ledger) if e["text"]]
    beats = []
    for offset in range(0, len(entries), 20):
        chunk = entries[offset : offset + 20]
        beats.append(
            {
                "beat_id": f"beat-{len(beats) + 1:03d}",
                "spans": [
                    {
                        "id": entry["id"],
                        "start": 0,
                        "end": len(entry["text"]),
                        "role": "ASSERTION",
                    }
                    for entry in chunk
                ],
                "meaning": "A connected argument which remains subject to review.",
                "qualification": "Scope and counterexamples need human attestation.",
                "causal_link": "The following cases narrow the opening hypothesis.",
                "essential": True,
            }
        )
    return {
        "argument": "A revisable, grounded throughline with a counterexample.",
        "amendments": [],
        "resolutions": [],
        "beats": beats,
    }


def _argument(ledger: dict[str, object]) -> dict[str, object]:
    return {
        "hypothesis": "Provisional interpretation, not a settled claim.",
        "questions": ["Does the middle qualifier contradict this interpretation?"],
        "source_links": [{"id": "s0003", "start": 0, "end": 13, "role": "ASSERTION"}],
    }


def test_101_units_and_gap_preserve_bytes_order_reversible_ids() -> None:
    original, gap, ordered = _original()
    ledger = _ledger()
    entries = hybrid.validate_ledger(ledger)
    assert len(entries) == 102
    assert [e["source_id"] for e in entries] == ordered
    assert [e["text"].encode() for e in entries] == [u["text"].encode() for u in [*original, *gap]]
    assert entries[0]["id"] == "s0001"
    assert entries[-1]["id"] == "s0102"
    assert ledger["identity"]["parent"] == "a" * 64
    assert len(hybrid.audit_windows(ledger)) == 13
    assert [sid for window in hybrid.audit_windows(ledger) for sid in window["core_ids"]] == [
        entry["id"] for entry in entries
    ]


def test_real_unicode_offsets_and_many_to_one_beats_without_forced_omissions() -> None:
    ledger = _ledger()
    audits = _audit_outputs(ledger)
    initial = hybrid.validate_argument(_argument(ledger), ledger)
    brief = hybrid.reconcile(_reconciliation(ledger), ledger, initial, audits)
    assert len(brief["beats"]) == 6
    assert sum(x["decision"] != "omit" for x in brief["coverage"]) == 101
    assert brief["coverage"][-1]["decision"] == "omit"
    unicode_span = brief["beats"][0]["spans"][6]
    assert unicode_span["quote"] == hybrid.validate_ledger(ledger)[6]["text"]
    assert unicode_span["quote"].startswith("العربية:")
    packet = hybrid.human_review_packet(brief, ledger)
    assert packet["units"][2]["next_text"].startswith("That condition")
    assert packet["review_status"] == "PENDING_ACTUAL_HUMAN_ATTESTATION"


def test_middle_qualifier_and_contrary_example_are_not_auto_reconciled() -> None:
    ledger = _ledger()
    audits = _audit_outputs(ledger)
    audits[0]["disagreements"] = [
        {
            "id": "a001-d01",
            "issue": "Counterexample changes the opening claim.",
            "proposed_change": "Qualify the initial chapter argument.",
            "evidence": [{"id": "s0004", "start": 0, "end": 20, "role": "COUNTEREXAMPLE"}],
        }
    ]
    with pytest.raises(hybrid.HybridStop, match="unresolved"):
        hybrid.reconcile(_reconciliation(ledger), ledger, _argument(ledger), audits)
    response = _reconciliation(ledger)
    response["resolutions"] = [
        {
            "id": "a001-d01",
            "resolution": "qualified",
            "reason": "A narrower argument survives the contrary example.",
            "evidence": [{"id": "s0004", "start": 0, "end": 20, "role": "COUNTEREXAMPLE"}],
        }
    ]
    assert len(hybrid.reconcile(response, ledger, _argument(ledger), audits)["resolutions"]) == 1


def _minimal_audit(ledger: dict[str, object], window: dict[str, object]) -> dict[str, Any]:
    return {
        "audit_id": window["audit_id"],
        "core_ids": window["core_ids"],
        "decisions": [
            {
                **row,
                "reason": hybrid.CONSTRAINED_REASONS[0] if row["evidence"] else hybrid.GAP_REASON,
                "decision": "keep" if row["evidence"] else "omit",
                "evidence": [{"id": row["id"], "role": "ASSERTION"}] if row["evidence"] else [],
                **({"beat_role": "setup"} if row["evidence"] else {}),
            }
            for row in hybrid.audit_decision_rows(ledger, window)
        ],
        "disagreements": [],
    }


def _audit_parser_accepts(schema: dict[str, Any], reply: dict[str, Any]) -> bool:
    decoder = pytest.importorskip("lmformatenforcer")
    parser = constrained.audit_parser(schema, decoder)
    for char in json.dumps(reply, indent=2):
        if char not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(char)
    return bool(parser.can_end())


@pytest.mark.parametrize("count", [0, 2, 9])
def test_audit_schema_tracks_each_window_and_gap(count: int) -> None:
    ledger = _ledger(count)
    for window in hybrid.audit_windows(ledger):
        reply = _minimal_audit(ledger, window)
        schema = hybrid.audit_reply_schema(window)
        properties = schema["properties"]
        assert list(properties) == ["audit_id", "core_ids", "decisions", "disagreements"]
        assert properties["disagreements"] == {"type": "array", "maxItems": 0}
        assert properties["core_ids"]["maxItems"] == len(reply["core_ids"])
        for row, decision_schema in zip(
            reply["decisions"], properties["decisions"]["items"], strict=True
        ):
            variants = decision_schema.get("anyOf", [decision_schema])
            for variant in variants:
                fields = ["id", "decision", "reason", "evidence"]
                if variant["properties"]["decision"]["enum"] != ["omit"]:
                    fields.append("beat_role")
                assert list(variant["properties"]) == fields
                assert variant["properties"]["id"]["enum"] == [row["id"]]
            if row["decision"] == "omit":
                row_properties = decision_schema["properties"]
                assert row_properties["decision"]["enum"] == ["omit"]
                assert row_properties["reason"]["enum"] == [hybrid.GAP_REASON]
                assert row_properties["evidence"]["maxItems"] == 0
        assert _audit_parser_accepts(schema, reply)
        hybrid.validate_audit(copy.deepcopy(reply), ledger, window, constrained_json=True)


def test_audit_wrong_keys_give_source_free_feedback_and_preserve_old_receipts() -> None:
    ledger = _ledger(2)
    (window,) = hybrid.audit_windows(ledger)
    reply = _audit_outputs(ledger)[0]
    reply["decisionz"] = reply.pop("decisions")
    reply["private-label"] = "private text"
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid.validate_audit(reply, ledger, window)
    feedback = hybrid.retry_feedback(caught.value)
    assert feedback is not None
    assert feedback["missing_keys"] == feedback["misspelled_allowed_keys"] == ["decisions"]
    assert feedback["unexpected_key_count"] == 2
    prompt = hybrid._messages("audit", {"window": window, "retry_feedback": feedback})[1]
    assert "private" not in prompt["content"] and "decisionz" not in prompt["content"]
    assert hybrid.legacy_retry_feedback(feedback) == {
        "reason": "STRUCTURE_INVALID",
        "message": "hybrid response has unexpected fields",
    }


@pytest.mark.parametrize("level", ["reply", "decision", "link"])
@pytest.mark.parametrize("fault", ["extra", "missing"])
def test_qwen_17b_audit_blocks_shape_errors_at_decode_and_validation(
    level: str, fault: str
) -> None:
    ledger = _ledger(2)
    (window,) = hybrid.audit_windows(ledger)
    reply = _minimal_audit(ledger, window)
    with model_profile.use("qwen3-1.7b-constrained-audit"):
        request, _, _ = hybrid.request(
            "audit",
            {"window": window},
            output_tokens=4096,
            token_count=lambda _: 100,
            producer_identity={"test": True},
        )
    schema = cast(dict[str, Any], request["audit_json_schema"])
    assert _audit_parser_accepts(schema, reply)
    hybrid.validate_audit(copy.deepcopy(reply), ledger, window, constrained_json=True)
    row = reply["decisions"][0]
    target = {"reply": reply, "decision": row, "link": row["evidence"][0]}[level]
    if fault == "extra":
        target["private-label"] = "private text"
    else:
        del target[{"reply": "disagreements", "decision": "reason", "link": "role"}[level]]
    assert not _audit_parser_accepts(schema, reply)
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid.validate_audit(reply, ledger, window, constrained_json=True)
    # Same failure class as both attempts of the synthetic L4 trial. Its raw reply is private.
    assert chapter._validator_rejection_digest(caught.value) == (
        "4f039f54ea4f2324f228f46e481d23fc14cfea75a20a0cc6bf5efc83103b58e0"
    )
    assert "private" not in json.dumps(hybrid.retry_feedback(caught.value))
    if level != "reply":
        assert caught.value.key_detail is None


def test_audit_parser_rejects_free_text_reason_and_single_disagreement() -> None:
    ledger = _ledger(2)
    (window,) = hybrid.audit_windows(ledger)
    schema = hybrid.audit_reply_schema(window)
    reply = _minimal_audit(ledger, window)
    reply["decisions"][0]["reason"] = "This is a different reason."
    assert not _audit_parser_accepts(schema, reply)
    reply = _minimal_audit(ledger, window)
    reply["disagreements"] = [
        {
            "id": "a001-d01",
            "issue": "Issue",
            "proposed_change": "Change",
            "evidence": reply["decisions"][0]["evidence"],
        }
    ]
    assert not _audit_parser_accepts(schema, reply)


@pytest.mark.parametrize("omit", [False, True])
def test_audit_parser_requires_row_key_order_for_both_variants(omit: bool) -> None:
    ledger = _ledger(2)
    (window,) = hybrid.audit_windows(ledger)
    reply = _minimal_audit(ledger, window)
    row = reply["decisions"][0]
    if omit:
        row.pop("beat_role")
        row.update(decision="omit", reason=hybrid.OMIT_REASON, evidence=[])
    schema = hybrid.audit_reply_schema(window)
    assert _audit_parser_accepts(schema, reply)
    hybrid.validate_audit(copy.deepcopy(reply), ledger, window, constrained_json=True)
    row["reason"] = row.pop("reason")
    assert not _audit_parser_accepts(schema, reply)

    reply = _minimal_audit(ledger, window)
    link = reply["decisions"][0]["evidence"][0]
    reply["decisions"][0]["evidence"] = [{"role": link["role"], "id": link["id"]}]
    assert not _audit_parser_accepts(schema, reply)


@pytest.mark.parametrize(
    "defect",
    [
        "missing_id",
        "missing_reason",
        "missing_beat_role",
        "invalid_beat_role",
        "omit_with_beat_role",
        "missing_row",
        "row_order",
        "core_order",
        "gap_keep",
        "gap_evidence",
        "extra_field",
        "oversized_reason",
        "oversized_evidence",
        "oversized_disagreements",
        "bad_role",
        "empty_keep_evidence",
        "omit_with_evidence",
        "omit_with_supportive_reason",
        "keep_with_omit_reason",
    ],
)
def test_audit_parser_and_validator_reject_off_schema_replies(defect: str) -> None:
    ledger = _ledger(2)
    (window,) = hybrid.audit_windows(ledger)
    reply = _minimal_audit(ledger, window)
    first, second, gap = reply["decisions"]
    if defect == "missing_id":
        del first["id"]
    elif defect == "missing_reason":
        del first["reason"]
    elif defect == "missing_beat_role":
        del first["beat_role"]
    elif defect == "invalid_beat_role":
        first["beat_role"] = "free text"
    elif defect == "omit_with_beat_role":
        first.update(decision="omit", reason=hybrid.OMIT_REASON, evidence=[])
    elif defect == "missing_row":
        reply["decisions"].pop()
    elif defect == "row_order":
        reply["decisions"][:2] = [second, first]
    elif defect == "core_order":
        reply["core_ids"] = list(reversed(reply["core_ids"]))
    elif defect == "gap_keep":
        gap["decision"] = "keep"
    elif defect == "gap_evidence":
        gap["evidence"] = first["evidence"]
    elif defect == "extra_field":
        first["extra"] = True
    elif defect == "oversized_reason":
        first["reason"] = "x" * 801
    elif defect == "oversized_evidence":
        first["evidence"] *= hybrid.CONSTRAINED_MAX_LINKS + 1
    elif defect == "empty_keep_evidence":
        first["evidence"] = []
    elif defect == "omit_with_evidence":
        first.update(decision="omit", reason=hybrid.OMIT_REASON)
    elif defect == "omit_with_supportive_reason":
        first.update(decision="omit", evidence=[])
    elif defect == "keep_with_omit_reason":
        first["reason"] = hybrid.OMIT_REASON
    elif defect == "oversized_disagreements":
        reply["disagreements"] = [
            {
                "id": f"{reply['audit_id']}-d{index:02d}",
                "issue": "Issue",
                "proposed_change": "Change",
                "evidence": first["evidence"],
            }
            for index in range(1, 26)
        ]
    else:
        first["evidence"][0]["role"] = "OTHER"
    assert not _audit_parser_accepts(hybrid.audit_reply_schema(window), reply)
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(reply, ledger, window, constrained_json=True)


def test_audit_constrained_request_is_opt_in_and_retry_identity_is_stable() -> None:
    (window,) = hybrid.audit_windows(_ledger(2))

    def request(
        stage: str, seed: int = hybrid.FIRST_ATTEMPT_SEED
    ) -> tuple[dict[str, object], str, int]:
        return hybrid.request(
            stage,
            {"window": window},
            output_tokens=4096,
            token_count=lambda _: 100,
            producer_identity={"test": True},
            seed=seed,
        )

    default = model_profile.active()
    assert default.constrain_audit_json is False
    baseline = request("audit")
    argument = request("argument")
    assert "audit_json_schema" not in baseline[0]
    with model_profile.use(replace(default, constrain_audit_json=True)):
        enabled = request("audit")
        assert enabled[0]["audit_json_schema"] == hybrid.audit_reply_schema(window)
        assert "Set disagreements to []." in str(enabled[0]["messages"])
        assert all(reason in str(enabled[0]["messages"]) for reason in hybrid.CONSTRAINED_REASONS)
        assert enabled[1] != baseline[1]
        assert enabled == request("audit")
        retry = request("audit", hybrid.RETRY_ATTEMPT_SEED)
        assert retry[0]["audit_json_schema"] == enabled[0]["audit_json_schema"]
        assert retry[1] != enabled[1]
        assert retry == request("audit", hybrid.RETRY_ATTEMPT_SEED)
        assert request("argument") == argument
    assert request("audit") == baseline


@pytest.mark.parametrize("retry", [False, True])
def test_constrained_reconcile_prompt_guides_changes_without_a_schema(retry: bool) -> None:
    payload: dict[str, object] = {}
    if retry:
        payload["retry_feedback"] = hybrid.retry_feedback(
            hybrid.HybridStop("hybrid amendment not an explicit grounded change")
        )
    with model_profile.use(replace(model_profile.active(), constrain_audit_json=True)):
        request, _, _ = hybrid.request(
            "reconcile",
            payload,
            output_tokens=4096,
            token_count=lambda _: 100,
            producer_identity={"test": True},
        )
    assert "audit_json_schema" not in request
    prompt = str(request["messages"])
    assert "The local audit decisions are final unless changed" in prompt
    assert "Propose only amendments that change a row" in prompt
    assert "Do not list rows you leave as they are" in prompt
    assert "An empty amendments list is correct when nothing changes" in prompt
    assert ("Your previous answer contained an invalid amendment" in prompt) is retry


@pytest.mark.parametrize("schema_key", [None, "audit_json_schema", "reconcile_json_schema"])
@pytest.mark.parametrize("terminal", [7, 8])
def test_local_chapter_audit_prefix_preserves_eos_check(
    monkeypatch: pytest.MonkeyPatch, schema_key: str | None, terminal: int
) -> None:
    tokenizer = Mock(eos_token_id=7)
    tokenizer.apply_chat_template.return_value = {"input_ids": SimpleNamespace(shape=(1, 1))}
    tokenizer.decode.return_value = "{}"
    model = SimpleNamespace(
        device="cpu",
        generate=Mock(return_value=[[1, terminal]]),
        generation_config=SimpleNamespace(eos_token_id=[7, 9]),
    )
    fake_torch = SimpleNamespace(manual_seed=Mock(), inference_mode=nullcontext)
    original_import = scripting.importlib.import_module
    monkeypatch.setattr(
        scripting.importlib,
        "import_module",
        lambda name: fake_torch if name == "torch" else original_import(name),
    )
    monkeypatch.setattr(scripting, "_chapter_context_tokens", lambda _: 1)
    monkeypatch.setattr(scripting, "_script_pipeline", lambda: (model, tokenizer))
    monkeypatch.setattr(scripting, "_qwen_device", lambda: "cpu")
    prefix = Mock()
    make_prefix = Mock(return_value=prefix)
    monkeypatch.setattr(constrained, "audit_prefix_for", make_prefix)
    request: dict[str, object] = {"seed": 42, "messages": [], "max_new_tokens": 4096}
    if schema_key == "audit_json_schema":
        (window,) = hybrid.audit_windows(_ledger(2))
        request[schema_key] = hybrid.audit_reply_schema(window)
    elif schema_key:
        request[schema_key] = hybrid.beat_chunk_schema(["beat-001"])

    if terminal == 7:
        receipt = scripting._local_chapter_completion(request)
        assert receipt.eos_decision == "EOS_VERIFIED"
        assert receipt.terminal_token_id == terminal
    else:
        with pytest.raises(scripting.IncompleteConstrainedResponse):
            scripting._local_chapter_completion(request)
    used_kwargs = model.generate.call_args.kwargs
    if schema_key:
        make_prefix.assert_called_once_with(
            request[schema_key], tokenizer, model_profile.active().revision, (7, 9)
        )
        assert used_kwargs["prefix_allowed_tokens_fn"] is prefix
    else:
        make_prefix.assert_not_called()
        assert "prefix_allowed_tokens_fn" not in used_kwargs
    with pytest.raises(scripting.NicheVideoError, match="ambiguous or malformed"):
        scripting._local_chapter_completion(
            {**request, "audit_json_schema": {}, "reconcile_json_schema": {}}
        )
    model.generate.assert_called_once()


def test_missing_duplicate_and_conflicting_decisions_fail_closed() -> None:
    ledger = _ledger()
    audits = _audit_outputs(ledger)
    audits[0]["decisions"].pop()
    with pytest.raises(hybrid.HybridStop, match="omitted"):
        hybrid.reconcile(_reconciliation(ledger), ledger, _argument(ledger), audits)
    audits = _audit_outputs(ledger)
    audits[0]["decisions"][0]["id"] = audits[0]["decisions"][1]["id"]
    with pytest.raises(hybrid.HybridStop, match="duplicated"):
        hybrid.reconcile(_reconciliation(ledger), ledger, _argument(ledger), audits)


def test_explicit_amendment_requires_spans_and_final_beat_reconciliation() -> None:
    ledger = _ledger()
    audits = _audit_outputs(ledger)
    response = _reconciliation(ledger)
    response["amendments"] = [
        {
            "id": "s0002",
            "from": "keep",
            "to": "omit",
            "reason": "Superseded by an explicit counterexample.",
            "evidence": [{"id": "s0004", "start": 0, "end": 20, "role": "COUNTEREXAMPLE"}],
        }
    ]
    with pytest.raises(hybrid.HybridStop, match="omitted source"):
        hybrid.reconcile(response, ledger, _argument(ledger), audits)
    response["beats"][0]["spans"] = [
        span for span in response["beats"][0]["spans"] if span["id"] != "s0002"
    ]
    brief = hybrid.reconcile(response, ledger, _argument(ledger), audits)
    assert brief["coverage"][1]["decision"] == "omit"
    assert brief["coverage"][1]["reason"] == "Superseded by an explicit counterexample."


def _prose(groups: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "argument": "Early examples establish the pattern that the conclusion revisits.",
        "beats": [
            {
                "beat_id": group["beat_id"],
                "meaning": "The examples establish the context for the change.",
                "qualification": "The claim applies only to the situations described.",
                "causal_link": "The next passage explains the consequence.",
            }
            for group in groups
        ],
    }


def _constrained_ledger(count: int, texts: list[str] | None = None) -> dict[str, Any]:
    units, gaps, ordered = _original(count)
    for index, unit in enumerate(units):
        unit["anchor"] = f"chapter:block-{index}"
        if texts is not None:
            unit["text"] = texts[index]
            unit["text_sha256"] = hashlib.sha256(texts[index].encode()).hexdigest()
    return hybrid.freeze(units, gaps, ordered, {"chapter": 1, "parent": "a" * 64})


def _stored_audits(
    ledger: dict[str, Any],
    roles: dict[str, str],
    omitted: set[str],
    compressed: set[str] | None = None,
) -> list[dict[str, Any]]:
    audits = []
    for window in hybrid.audit_windows(ledger):
        audit = _minimal_audit(ledger, window)
        for row in audit["decisions"]:
            sid = row["id"]
            if sid in omitted:
                del row["beat_role"]
                row.update(decision="omit", evidence=[], reason=hybrid.OMIT_REASON)
            elif row["decision"] != "omit":
                row["beat_role"] = roles.get(sid, "setup")
                if compressed and sid in compressed:
                    row["decision"] = "compress"
        assert _audit_parser_accepts(hybrid.audit_reply_schema(window), audit)
        audits.append(hybrid.validate_audit(audit, ledger, window, constrained_json=True))
    return audits


def test_structured_proposal_preserves_valid_edits_and_excludes_omissions() -> None:
    ledger = _constrained_ledger(5)
    entries = hybrid.validate_ledger(ledger)
    audits = _stored_audits(ledger, {}, {"s0002"})
    schema = hybrid.proposal_schema(entries, audits)
    proposal = {"argument": "Only the narrow claim survived.", "amendments": [], "resolutions": []}
    assert _audit_parser_accepts(schema, proposal)
    change = {
        "id": "s0001",
        "from": "keep",
        "to": "compress",
        "reason": "An adjacent row also establishes this.",
        "evidence": [{"id": "s0003", "role": "ASSERTION"}],
    }
    edited = {**proposal, "amendments": [change]}
    assert _audit_parser_accepts(schema, edited)
    with model_profile.use("qwen3-1.7b-constrained-brief"):
        pending = hybrid.reconcile(copy.deepcopy(edited), ledger, _argument(ledger), audits)
        assert pending["proposal"]["amendments"][0]["to"] == "compress"
        with pytest.raises(hybrid.HybridStop, match="placeholder"):
            hybrid.reconcile(
                {**proposal, "argument": "<argument>"}, ledger, _argument(ledger), audits
            )
    for broken in (
        {**proposal, "beats": []},
        {"argument": "Incomplete", "amendments": []},
        {**proposal, "resolutions": [{}]},
        {**proposal, "amendments": [{**change, "id": "s0002"}]},
        {**proposal, "amendments": [{**change, "extra": 1}]},
        {**proposal, "amendments": [{**change, "evidence": []}]},
        {
            **proposal,
            "amendments": [{**change, "evidence": [{"id": "s0006", "role": "ASSERTION"}]}],
        },
    ):
        assert not _audit_parser_accepts(schema, broken)
    with pytest.raises(hybrid.HybridStop, match="disagreements"):
        hybrid.proposal_schema(entries, [{**audits[0], "disagreements": [{"id": "a001-d01"}]}])
    with pytest.raises(hybrid.HybridStop, match="ALL_TEXT_OMITTED"):
        hybrid.proposal_schema(
            entries,
            [
                {
                    **audits[0],
                    "decisions": [{**row, "decision": "omit"} for row in audits[0]["decisions"]],
                }
            ],
        )


def test_structured_chunks_enforce_host_order_and_bounded_prose() -> None:
    ids = ["beat-004", "beat-005"]
    reply = {"beats": _prose([{"beat_id": bid} for bid in ids])["beats"]}
    schema = hybrid.beat_chunk_schema(ids)
    assert _audit_parser_accepts(schema, reply)
    first, second = reply["beats"]
    for broken in ([first], [second, first], [first, {**second, "spans": []}]):
        assert not _audit_parser_accepts(schema, {"beats": broken})
    for bad_ids in ([], ids * 2, [ids[0], ids[0]]):
        with pytest.raises(hybrid.HybridStop, match="invalid reconciliation chunk"):
            hybrid.beat_chunk_schema(bad_ids)


def test_structured_brief_retries_the_same_proposal_then_replays(tmp_path: Path) -> None:
    from _integration_fixtures import Model, chapter_texts, selected_source

    from clipper.books import pipeline_plan

    texts = chapter_texts(24, shape="plain")
    source = selected_source(tmp_path, texts)
    profile = "qwen3-1.7b-constrained-brief"
    simulator = Model(texts, roles="incomplete")
    proposals = []
    chunks = []

    def respond(request: dict[str, Any]) -> str:
        schema = request["reconcile_json_schema"]
        assert "audit_json_schema" not in request
        reply = json.loads(simulator.complete("reconcile", request))
        assert _audit_parser_accepts(schema, reply)
        if "argument" in reply:
            proposals.append(schema)
            if len(proposals) == 1:
                # Exercise the independent host validator even if a producer ignores the mask.
                assert request["seed"] == hybrid.FIRST_ATTEMPT_SEED
                reply["private-label"] = "private text"
                assert not _audit_parser_accepts(schema, reply)
            else:
                assert request["seed"] == hybrid.RETRY_ATTEMPT_SEED
                assert "private-label" not in str(request["messages"])
                assert "unexpected_key_count" in str(request["messages"])
        else:
            chunks.append(schema)
        return json.dumps(reply)

    def evaluate() -> dict[str, Any]:
        return chapter.evaluate_hybrid_chapter(
            *source,
            plan=chapter.ChapterPlan(brief_cpu=True),
            pipeline_config=pipeline_plan.template(source[1].stem, "brief", profile),
            argument_completion=lambda req: simulator.complete("argument", req),
            audit_completion=lambda req: simulator.complete("audit", req),
            reconcile_completion=respond,
            token_counter=lambda _: 1000,
        )

    first = evaluate()
    assert len(proposals) == 2 and proposals[0] == proposals[1] and chunks
    assert first["reconciliation_proposal_identity"] != first["brief_identity"]
    before = len(simulator.calls)
    assert evaluate()["brief_identity"] == first["brief_identity"]
    assert len(simulator.calls) == before


@pytest.mark.parametrize("indent", [None, 2])
def test_structured_audit_caches_only_free_text_in_nested_choices(indent: int | None) -> None:
    decoder = pytest.importorskip("lmformatenforcer")
    ledger = _constrained_ledger(4)
    (window,) = hybrid.audit_windows(ledger)
    reply = _minimal_audit(ledger, window)
    rows = reply["decisions"]
    rows[0] = {"id": "s0001", "decision": "omit", "reason": hybrid.OMIT_REASON, "evidence": []}
    rows[1]["reason"] = "observed change"
    rows[2].update(decision="compress", reason="short comparison")
    reply["disagreements"] = [
        {
            "id": "a001-d01",
            "issue": "missing condition",
            "proposed_change": "restore the caveat",
            "evidence": [{"id": "s0002", "role": "QUALIFICATION"}],
        }
    ]
    with model_profile.use("qwen3-1.7b-constrained-brief"):
        parser = constrained.audit_parser(hybrid.audit_reply_schema(window), decoder)

    wire = json.dumps(reply, indent=indent, separators=(",", ":") if indent is None else None)
    fields = ("observed change", "short comparison", "missing condition", "restore the caveat")
    starts = {wire.index(text) for text in fields}
    ends = {wire.index(text) + len(text) for text in fields}
    fixed = {wire.index(hybrid.OMIT_REASON), wire.index("QUALIFICATION")}
    for i, char in enumerate(wire):
        if i in starts:
            assert parser.shortcut_key() == ("json_freetext", 0, 8, sys.maxsize)
        if i in fixed:
            assert parser.shortcut_key() is None
        assert char in parser.get_allowed_characters()
        parser = parser.add_character(char)
        if i in ends:
            assert char == '"' and parser.shortcut_key() is None
    assert parser.can_end()


def test_structured_audit_cache_preserves_minimum_and_continues_past_former_caps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoder = pytest.importorskip("lmformatenforcer")
    ledger = _constrained_ledger(3)
    (window,) = hybrid.audit_windows(ledger)
    reply = _minimal_audit(ledger, window)
    reply["decisions"][0]["reason"] = "start of free text"
    with model_profile.use("qwen3-1.7b-constrained-brief"):
        parser = constrained.audit_parser(hybrid.audit_reply_schema(window), decoder)
    for char in json.dumps(reply).split("start of free text")[0]:
        parser = parser.add_character(char)

    tokens = ["a", "aa", "aaa", "word", " ", '"', 'a"', 'aa"', '","', '",', '"x', 'a"b']
    data = decoder.TokenEnforcerTokenizerData(
        [(i, token, False) for i, token in enumerate(tokens)],
        lambda ids: "".join(tokens[i] for i in ids),
        len(tokens),
        False,
        len(tokens) + 1,
    )

    def options() -> set[int]:
        enforcer = decoder.TokenEnforcer(data, parser)
        return set(enforcer.get_allowed_tokens([0]).allowed_tokens)

    for n in range(1002):
        if n in {0, 6, 7, 8, 9, 138, 139, 140, 141, 900, 1001}:
            assert parser.shortcut_key() == ("json_freetext", n, 8, sys.maxsize)
            cached = options()
            with monkeypatch.context() as patch:
                patch.setattr(type(parser), "shortcut_key", lambda self: None)
                assert options() == cached, n
            assert (tokens.index('"') in cached) == (n >= 8)
            assert tokens.index("a") in cached
        parser = parser.add_character("a")


def test_structured_audit_adapter_checks_merged_quote_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoder = pytest.importorskip("lmformatenforcer")
    ledger = _constrained_ledger(2)
    (window,) = hybrid.audit_windows(ledger)
    reply = _minimal_audit(ledger, window)
    reply["decisions"][0]["reason"] = "aaaaaaa."
    before, after = json.dumps(reply, separators=(",", ":")).split('aaaaaaa.","', 1)
    vocab = [chr(i) for i in range(128)] + ['.","', '.","wrong', '."]', '..","', '!","']
    end = len(vocab)

    def decode(ids: list[int]) -> str:
        # The apparent punctuation of the last token changes in context.
        return "".join(vocab[token] for token in ids).replace('!","', '!"]')

    data = decoder.TokenEnforcerTokenizerData(
        [(i, wire, False) for i, wire in enumerate(vocab)], decode, end, False, end + 1
    )

    def adapter(tokenizer_data: Any, parser: Any) -> Any:
        enforcer = decoder.TokenEnforcer(tokenizer_data, parser)
        return lambda batch, ids: enforcer.get_allowed_tokens(ids).allowed_tokens

    integration = SimpleNamespace(build_transformers_prefix_allowed_tokens_fn=adapter)
    monkeypatch.setattr(constrained, "_decoder", lambda: (decoder, integration))
    monkeypatch.setattr(constrained, "_tokenizer_data", lambda *_: data)
    with model_profile.use("qwen3-1.7b-constrained-brief"):
        schema = hybrid.audit_reply_schema(window)
        allowed = constrained.audit_prefix_for(schema, SimpleNamespace(eos_token_id=end), "pinned")
    prefix = [end]
    for char in before + "aaaaaa":
        assert ord(char) in allowed(0, prefix)
        prefix.append(ord(char))
    merged = vocab.index('.","')
    assert merged not in allowed(0, prefix)
    assert vocab.index('..","') in allowed(0, prefix)
    prefix.append(ord("a"))
    choices = allowed(0, prefix)
    assert choices.count(merged) == 1
    for invalid in ['.","wrong', '."]', '!","']:
        assert vocab.index(invalid) not in choices
    prefix.append(merged)
    for char in after:
        choices = allowed(0, prefix)
        assert ord(char) in choices and end not in choices
        prefix.append(ord(char))
    assert allowed(0, prefix) == [end]


def test_structured_reconcile_requires_its_decoder_and_uses_the_text_shortcut() -> None:
    decoder = pytest.importorskip("lmformatenforcer")
    schema = hybrid.beat_chunk_schema(["beat-001"])
    parser = constrained.audit_parser(schema, decoder)
    for char in '{"beats":[{"beat_id":"beat-001","meaning":"The':
        assert char in parser.get_allowed_characters()
        parser = parser.add_character(char)
    assert parser.shortcut_key()[0] == "json_freetext"
    assert not parser.can_end()
    parser = parser.add_character('"')
    assert parser.shortcut_key() is None
    with (
        model_profile.use("qwen3-1.7b-constrained-brief"),
        pytest.raises(hybrid.HybridStop, match="decoder does not match"),
    ):
        hybrid.request(
            "reconcile",
            {},
            output_tokens=4096,
            token_count=lambda _: 100,
            producer_identity={"test": True},
        )


@pytest.mark.parametrize(
    "case", ["observed", "duplicate", "unknown", "no_evidence", "restore", "contradictory"]
)
def test_constrained_reconcile_normalizes_amendments(case: str) -> None:
    ledger = _constrained_ledger(25)
    audits = _stored_audits(ledger, {}, {"s0002"})
    groups = hybrid.constrained_beat_plan(ledger, audits, 20)
    response = {**_prose(groups), "amendments": [], "resolutions": []}
    change = {
        "id": "s0004" if case != "restore" else "s0002",
        "from": "omit" if case != "restore" else "keep",
        "to": "omit" if case != "restore" else "keep",
        "reason": "Revise the retained scope based on the counterexample.",
        "evidence": [{"id": "s0004", "start": 0, "end": 20, "role": "COUNTEREXAMPLE"}],
    }
    # Even an incorrect from field on a no-op is ignored.
    response["amendments"] = [{**change, "id": "s0003", "to": "keep"}, change]
    if case == "duplicate":
        response["amendments"].extend([dict(change), {**change, "to": "keep"}])
    elif case == "contradictory":
        response["amendments"].append({**change, "to": "compress"})
    elif case == "unknown":
        change["id"] = "s9999"
    elif case == "no_evidence":
        change["evidence"] = []
    argument = _argument(ledger)
    with model_profile.use(replace(model_profile.active(), constrain_audit_json=True)):
        if case in {"unknown", "no_evidence", "restore", "contradictory"}:
            message = (
                "no exact supporting spans" if case == "no_evidence" else "explicit grounded change"
            )
            with pytest.raises(hybrid.HybridStop, match=message) as rejected:
                hybrid.reconcile(response, ledger, argument, audits)
            assert hybrid.retry_feedback(rejected.value) == {
                "reason": "STRUCTURE_INVALID",
                "message": str(rejected.value),
            }
            return
        pending = hybrid.reconcile(response, ledger, argument, audits, defer_regrouped_prose=True)
        revised = pending["revised_host_beats"]
        assert revised != groups
        assert pending["proposal"]["amendments"] == [{**change, "from": "keep"}]
        with pytest.raises(hybrid.HybridStop):
            hybrid.reconcile(pending["proposal"], ledger, argument, audits)
        brief = hybrid.reconcile(
            pending["proposal"], ledger, argument, audits, revised_prose=_prose(revised)
        )
    row = next(row for row in brief["coverage"] if row["id"] == change["id"])
    assert row["decision"] == change["to"]
    assert row["beat_ids"] == []
    assert "beat_role" not in row


def test_constrained_reconcile_groups_run_16_shape_in_source_order() -> None:
    ledger = _constrained_ledger(101)
    omitted = {f"s{index:04d}" for index in range(6, 96, 9)}
    compressed = {f"s{index:04d}" for index in range(20, 60) if f"s{index:04d}" not in omitted}
    compressed = set(sorted(compressed)[:16])
    roles = {
        "s0001": "hook",
        **{f"s{index:04d}": "example" for index in range(11, 26)},
        **{f"s{index:04d}": "turn" if index < 50 else "lesson" for index in range(37, 71)},
        **{f"s{index:04d}": "payoff" for index in range(92, 101)},
        "s0101": "loop",
    }
    audits = _stored_audits(ledger, roles, omitted, compressed)
    rows = [row for audit in audits for row in audit["decisions"]]
    assert len(rows) == 102
    assert sum(row["decision"] == "omit" for row in rows) == 11
    assert sum(row["decision"] == "keep" for row in rows) == 75
    assert sum(row["decision"] == "compress" for row in rows) == 16
    assert rows[-1]["reason"] == hybrid.GAP_REASON
    rows[0]["evidence"][0]["role"] = "QUALIFICATION"
    # The example only cites another unit, so its own span role uses the audit-role fallback.
    rows[10]["evidence"] = copy.deepcopy(rows[11]["evidence"])
    groups = hybrid.constrained_beat_plan(ledger, audits, 20)
    assert 2 <= len(groups) <= 20
    assert groups == hybrid.constrained_beat_plan(ledger, copy.deepcopy(audits), 20)
    assert groups[0]["role"] == "hook"
    assert groups[0]["unit_ids"][0] == "s0001"
    assert groups[-1]["loop_ending"]
    expected = [row["id"] for row in rows if row["decision"] != "omit"]
    assert [sid for group in groups for sid in group["unit_ids"]] == expected
    assert all(len(group["unit_ids"]) <= 8 for group in groups)

    response = {**_prose(groups), "amendments": [], "resolutions": []}
    with model_profile.use(replace(model_profile.active(), constrain_audit_json=True)):
        brief = hybrid.reconcile(response, ledger, _argument(ledger), audits, max_beats=20)
        for defect in ("regroup", "reorder", "drop", "placeholder"):
            invalid = copy.deepcopy(response)
            if defect == "regroup":
                invalid["beats"][0]["spans"] = [{"id": "s0101", "role": "ASSERTION"}]
            elif defect == "reorder":
                invalid["beats"].reverse()
            elif defect == "drop":
                invalid["beats"].pop()
            else:
                invalid["beats"][0]["qualification"] = "<copy the template>"
            with pytest.raises(hybrid.HybridStop):
                hybrid.reconcile(invalid, ledger, _argument(ledger), audits)
    assert [span["id"] for beat in brief["beats"] for span in beat["spans"]] == expected
    assert brief["beats"][0]["spans"][0]["role"] == "QUALIFICATION"
    assert (
        next(
            span["role"]
            for beat in brief["beats"]
            for span in beat["spans"]
            if span["id"] == "s0011"
        )
        == "AUTHOR_EXAMPLE"
    )
    assert [beat["essential"] for beat in brief["beats"]] == [
        any(roles.get(sid) in {"hook", "turn", "lesson", "payoff"} for sid in group["unit_ids"])
        for group in groups
    ]
    assert brief["beats"][-1]["loop_ending"] is True
    assert brief["beats"][-1]["qualification"] == response["beats"][-1]["qualification"]
    assert brief["narrative_complete"] is True
    assert all(len(row["beat_ids"]) == int(row["decision"] != "omit") for row in brief["coverage"])


def test_constrained_scattered_roles_keep_source_order() -> None:
    ledger = _constrained_ledger(101)
    shuffled = (
        ["hook"] * 6 + ["loop"] * 6 + ["payoff"] * 9 + ["setup", "example", "lesson", "turn"] * 19
    )
    random.Random(42).shuffle(shuffled)  # noqa: S311 - deterministic test data
    omitted = {"s0003", "s0022", "s0044", "s0066"}
    kept = [f"s{index:04d}" for index in range(1, 102) if f"s{index:04d}" not in omitted]
    roles = dict(zip(kept, shuffled, strict=True))
    audits = _stored_audits(ledger, roles, omitted)
    entries = hybrid.validate_ledger(ledger)
    decisions = hybrid._indexed_decisions(audits)
    groups = hybrid.constrained_beat_plan(ledger, audits, 20)

    assert len(entries) == 102
    assert sum(row["decision"] == "omit" for row in decisions.values()) == 5
    assert 2 <= len(groups) <= 20
    assert all(0 < len(group["unit_ids"]) <= hybrid.CONSTRAINED_BEAT_SIZE for group in groups)
    assert [sid for group in groups for sid in group["unit_ids"]] == kept
    report = hybrid.beat_grouping_report(entries, decisions, 20)
    assert report["beats"] == len(groups)
    assert report["role_boundaries"] + report["size_boundaries"] == len(groups) - 1


@pytest.mark.parametrize(("count", "max_beats"), [(0, 20), (1, 20), (40, 3), (2, 1)])
def test_constrained_retained_unit_count_outside_capacity_raises(
    count: int, max_beats: int
) -> None:
    entries = hybrid.validate_ledger(_constrained_ledger(40))
    decisions = {
        entry["id"]: {"decision": "keep" if index < count else "omit", "beat_role": "setup"}
        for index, entry in enumerate(entries)
    }
    with pytest.raises(hybrid.HybridStop, match="planned beat capacity"):
        hybrid.beat_grouping_report(entries, decisions, max_beats)


@pytest.mark.parametrize(
    ("roles", "max_beats", "sizes", "boundaries", "fallback"),
    [
        (
            ["setup"] * 8 + ["lesson"] * 8 + ["payoff"] * 8,
            3,
            [8, 8, 8],
            ["start", "role", "role"],
            False,
        ),
        (
            ["hook"] + ["setup"] * 6 + ["lesson"] * 9 + ["payoff"] * 6,
            3,
            [8, 7, 7],
            ["start", "size", "size"],
            True,
        ),
        (["setup"] * 8, 20, [4, 4], ["start", "size"], True),
        (["hook", "payoff"], 20, [1, 1], ["start", "size"], True),
    ],
)
def test_constrained_beat_grouping_normalizes_to_capacity(
    roles: list[str], max_beats: int, sizes: list[int], boundaries: list[str], fallback: bool
) -> None:
    ledger = _constrained_ledger(max(3, len(roles)))
    omitted = {"s0003"} if len(roles) == 2 else set()
    audits = _stored_audits(
        ledger, {f"s{index:04d}": role for index, role in enumerate(roles, 1)}, omitted
    )
    entries = hybrid.validate_ledger(ledger)
    decisions = hybrid._indexed_decisions(audits)
    groups = hybrid.constrained_beat_plan(ledger, audits, max_beats)
    assert [len(group["unit_ids"]) for group in groups] == sizes
    assert [group["boundary"] for group in groups] == boundaries
    assert hybrid.beat_grouping_report(entries, decisions, max_beats) == {
        "beats": len(sizes),
        "opening": 1,
        "role_boundaries": boundaries.count("role"),
        "size_boundaries": boundaries.count("size"),
        "fallback": fallback,
    }
    if max_beats == 3 and fallback:
        assert hybrid.beat_grouping_report(entries, decisions, 20)["beats"] == 4
    response = {**_prose(groups), "amendments": [], "resolutions": []}
    with model_profile.use(replace(model_profile.active(), constrain_audit_json=True)):
        brief = hybrid.reconcile(response, ledger, _argument(ledger), audits, max_beats=max_beats)
        packet = hybrid.human_review_packet(brief, ledger)
        assert brief["grouping_fallback"] is packet["grouping_fallback"] is fallback
        assert brief["narrative_complete"] is packet["narrative_complete"] is False
        assert brief["publish_eligible"] is packet["publish_eligible"] is False
        if fallback:
            forged = {**brief, "narrative_complete": True}
            forged["brief_sha256"] = hybrid.digest(
                {key: value for key, value in forged.items() if key != "brief_sha256"}
            )
            with pytest.raises(hybrid.HybridStop, match="narrative flags invalid"):
                hybrid.human_review_packet(forged, ledger)


@pytest.mark.parametrize(
    ("roles", "group_roles", "loop_in_final", "narrative_complete"),
    [
        (["setup"] * 90, ["setup"] * 12, False, False),
        (
            ["hook"] + ["setup"] * 7 + ["loop"] + ["setup"] * 9,
            ["hook", "setup", "setup"],
            False,
            False,
        ),
        (["hook"] + ["setup"] * 14 + ["loop"], ["hook", "setup"], True, False),
        (["hook"] + ["setup"] * 14 + ["payoff"], ["hook", "payoff"], False, False),
        (["hook"] + ["setup"] * 13 + ["payoff", "loop"], ["hook", "payoff"], True, True),
        (["hook"] * 16, ["hook", "setup"], False, False),
        (["setup"] * 8 + ["loop"] * 8, ["setup", "setup"], True, False),
        (
            [
                "example",
                "setup",
                "turn",
                "lesson",
                "hook",
                "lesson",
                "example",
                "setup",
                "lesson",
                "turn",
                "payoff",
                "loop",
                "example",
                "setup",
                "turn",
                "lesson",
                "hook",
                "hook",
            ],
            ["lesson", "setup", "setup"],
            False,
            False,
        ),
        (["setup"] * 8 + ["hook"] + ["setup"] * 6 + ["loop"], ["setup", "setup"], True, False),
    ],
)
def test_constrained_narrative_flags_follow_chronological_roles(
    roles: list[str], group_roles: list[str], loop_in_final: bool, narrative_complete: bool
) -> None:
    ledger = _constrained_ledger(len(roles))
    audits = _stored_audits(
        ledger, {f"s{index:04d}": role for index, role in enumerate(roles, 1)}, set()
    )
    groups = hybrid.constrained_beat_plan(ledger, audits, 20)
    response = {**_prose(groups), "amendments": [], "resolutions": []}
    with model_profile.use(replace(model_profile.active(), constrain_audit_json=True)):
        brief = hybrid.reconcile(response, ledger, _argument(ledger), audits)
        packet = hybrid.human_review_packet(brief, ledger)
        forged = copy.deepcopy(brief)
        forged["beats"][0]["unknown"] = True
        forged["brief_sha256"] = hybrid.digest(
            {key: value for key, value in forged.items() if key != "brief_sha256"}
        )
        with pytest.raises(hybrid.HybridStop, match="unexpected fields"):
            hybrid.human_review_packet(forged, ledger)
    assert [beat["narrative_role"] for beat in brief["beats"]] == group_roles
    assert [beat["loop_ending"] for beat in brief["beats"]] == (
        [False] * (len(groups) - 1) + [loop_in_final]
    )
    assert [span["id"] for beat in brief["beats"] for span in beat["spans"]] == [
        f"s{index:04d}" for index in range(1, len(roles) + 1)
    ]
    expected = {
        "hook_present": "hook" in roles,
        "payoff_present": "payoff" in roles,
        "loop_present": "loop" in roles,
        "loop_in_final": loop_in_final,
        "narrative_complete": narrative_complete,
        "grouping_fallback": False,
        "publish_eligible": False,
    }
    assert {key: brief[key] for key in expected} == expected
    assert {key: packet[key] for key in expected} == expected
    assert packet["beats"] == brief["beats"]


@pytest.mark.parametrize("defect", ["early_loop", "loop_mismatch", "late_hook", "all_setup"])
def test_constrained_review_rejects_rehashed_narrative_inconsistency(defect: str) -> None:
    ledger = _constrained_ledger(16)
    audits = _stored_audits(ledger, {"s0001": "hook", "s0015": "payoff", "s0016": "loop"}, set())
    groups = hybrid.constrained_beat_plan(ledger, audits, 20)
    response = {**_prose(groups), "amendments": [], "resolutions": []}
    with model_profile.use(replace(model_profile.active(), constrain_audit_json=True)):
        brief = hybrid.reconcile(response, ledger, _argument(ledger), audits)
        assert brief["narrative_complete"] is True
        if defect == "early_loop":
            brief["beats"][0]["loop_ending"] = True
            brief["beats"][-1]["loop_ending"] = False
            brief["loop_in_final"] = False
            brief["narrative_complete"] = False
        elif defect == "loop_mismatch":
            brief["loop_in_final"] = False
            brief["narrative_complete"] = False
        elif defect == "late_hook":
            brief["beats"][-1]["narrative_role"] = "hook"
            brief["narrative_complete"] = False
        else:
            for beat in brief["beats"]:
                beat["narrative_role"] = "setup"
        del brief["brief_sha256"]
        brief["brief_sha256"] = hybrid.digest(brief)
        with pytest.raises(hybrid.HybridStop, match="narrative flags invalid"):
            hybrid.human_review_packet(brief, ledger)


@pytest.mark.parametrize("own_amendment_link", [True, False])
def test_constrained_materialized_span_prefers_amended_then_audit_evidence(
    own_amendment_link: bool,
) -> None:
    ledger = _constrained_ledger(25)
    audits = _stored_audits(ledger, {"s0001": "hook"}, set())
    groups = hybrid.constrained_beat_plan(ledger, audits, 20)
    original = audits[0]["decisions"][0]["evidence"][0]
    link = {
        "id": "s0001" if own_amendment_link else "s0002",
        "start": 1,
        "end": 21,
        "role": "COUNTEREXAMPLE",
    }
    response = {
        **_prose(groups),
        "amendments": [
            {
                "id": "s0001",
                "from": "keep",
                "to": "compress",
                "reason": "Focus on the strongest counterexample.",
                "evidence": [link],
            }
        ],
        "resolutions": [],
    }
    with model_profile.use(replace(model_profile.active(), constrain_audit_json=True)):
        brief = hybrid.reconcile(response, ledger, _argument(ledger), audits)
    assert brief["coverage"][0]["decision"] == "compress"
    assert brief["coverage"][0]["evidence"] == [link]
    span = brief["beats"][0]["spans"][0]
    expected = link if own_amendment_link else original
    assert {key: span[key] for key in expected} == expected


@pytest.mark.parametrize(
    ("text", "anchor", "classification"),
    [
        (" A ", "chapter:start", "label"),
        (" A7 ", "chapter:start", "label"),
        (" 123 — ", "chapter:start", "label"),
        ("Figure 12 shows an axle.", "chapter:start", "caption"),
        ("FIG.7 Rivets", "chapter:start", "caption"),
        ("Chart 3 — Cycle Time", "chapter:start", "caption"),
        ("Sources: Fabrication log", "chapter:start", "caption"),
        ("Credits. The print shop", "chapter:start", "caption"),
        ("* A print annotation.", "chapter:start", "note"),
        ("† A print annotation.", "chapter:start", "note"),
        ("‡ A print annotation.", "chapter:start", "note"),
        ("The bolt was tightened.", "notes:print", "note"),
        ("A SHORT TITLE for a SHOP MANUAL", "chapter:start", "heading"),
        ("The Fabrication Log", "chapter:start", "heading"),
        ("The jig needed a second clamp.", "chapter:start", None),
        ("Could The Latch Move?", "chapter:start", None),
        ("The Latch Closed.", "chapter:start", None),
        ("The Latch Closed!", "chapter:start", None),
    ],
)
def test_host_classifies_non_narratable_units(
    text: str, anchor: str, classification: str | None
) -> None:
    assert hybrid._non_narratable({"text": text, "anchor": anchor}, "chapter") == classification


def test_constrained_omissions_and_last_narratable_span_replay() -> None:
    texts = [
        "The Fabrication Log",
        "The jig needed a second clamp.",
        "Figure 2 shows the original jig.",
        "The workers recorded the change.",
        "Could The Latch Move?",
        "A",
        "The new clamp received a mark.",
        "The batch passed the later check.",
        "The crew repeated the earlier measurement.",
        "The records agreed across both tests.",
        "The clamp stayed on the jig.",
        "† The editor inserted this print annotation.",
        "A later reprint used the old diagram.",
    ]
    ledger = _constrained_ledger(len(texts), texts)
    ledger["entries"].pop()  # This fixture ends with two appended notes.
    ledger["entries"][-1]["anchor"] = "notes:reprint"
    ledger["ledger_sha256"] = hybrid.digest(
        {key: value for key, value in ledger.items() if key != "ledger_sha256"}
    )
    audits = _stored_audits(ledger, {"s0010": "payoff", "s0011": "loop"}, set())
    audits[0]["decisions"][1]["evidence"] = audits[0]["decisions"][2]["evidence"][:]
    before = copy.deepcopy(audits)
    proposal = {
        "argument": _prose([])["argument"],
        "amendments": [
            {
                "id": "s0001",
                "from": "keep",
                "to": "compress",
                "reason": "The draft tries to preserve the heading.",
                "evidence": [{"id": "s0001", "role": "ASSERTION"}],
            }
        ],
        "resolutions": [],
    }
    with model_profile.use(replace(model_profile.active(), constrain_audit_json=True)):
        groups = hybrid.constrained_beat_plan(ledger, audits, 20)
        with pytest.raises(hybrid.HybridStop, match="host-omitted unit"):
            hybrid.reconcile(copy.deepcopy(proposal), ledger, _argument(ledger), audits)
        proposal["amendments"] = []
        pending = hybrid.reconcile(copy.deepcopy(proposal), ledger, _argument(ledger), audits)
        assert pending["revised_host_beats"] == groups
        assert pending["proposal"]["amendments"] == []
        prose = _prose(groups)
        brief = hybrid.reconcile(
            pending["proposal"],
            ledger,
            _argument(ledger),
            audits,
            revised_prose=prose,
            proposal_identity="a" * 64,
        )
        replay = hybrid.reconcile(
            json.loads(json.dumps(proposal)),
            ledger,
            _argument(ledger),
            copy.deepcopy(before),
            revised_prose=json.loads(json.dumps(prose)),
            proposal_identity="a" * 64,
        )
        packet = hybrid.human_review_packet(brief, ledger)
    assert brief == replay
    assert audits == before
    reasons = {
        "s0001": "heading",
        "s0003": "caption",
        "s0006": "label",
        "s0012": "note",
        "s0013": "note",
    }
    spans = [span["id"] for beat in brief["beats"] for span in beat["spans"]]
    assert spans == ["s0002", "s0004", "s0005", "s0007", "s0008", "s0009", "s0010", "s0011"]
    assert spans[-1] == "s0011"
    for unit, row in zip(packet["units"], brief["coverage"], strict=True):
        assert unit["decision"] == row
        assert len(row["beat_ids"]) == int(row["id"] in spans)
        assert all(link["id"] not in reasons for link in row["evidence"])
        if row["id"] in reasons:
            assert row["decision"] == "omit"
            assert row["reason"] == f"host: non-narratable {reasons[row['id']]}"
            assert "beat_role" not in row


def test_constrained_tiny_beat_uses_weight_and_smaller_neighbor() -> None:
    texts = (
        ["The crew measures a full-length board."] * 6
        + ["Oak.", "Pine.", "Birch.", "Beech.", "Ash.", "Elm.", "Maple.", "Cedar.", "Fir."]
        + ["The boards must pass a separate check."] * 2
        + ["The finished shelf held the books."] * 8
    )
    ledger = _constrained_ledger(len(texts), texts)
    roles = ["setup"] * 6 + ["lesson"] * 11 + ["payoff"] * 8
    audits = _stored_audits(
        ledger, {f"s{index:04d}": role for index, role in enumerate(roles, 1)}, set()
    )
    groups = hybrid.constrained_beat_plan(ledger, audits, 3)
    assert [len(group["unit_ids"]) for group in groups] == [5, 12, 8]
    assert [group["boundary"] for group in groups] == ["start", "size", "role"]
    response = {**_prose(groups), "amendments": [], "resolutions": []}
    with model_profile.use(replace(model_profile.active(), constrain_audit_json=True)):
        brief = hybrid.reconcile(response, ledger, _argument(ledger), audits, max_beats=3)
    assert brief["grouping_fallback"] is False
    assert [span["id"] for beat in brief["beats"] for span in beat["spans"]] == [
        f"s{index:04d}" for index in range(1, len(texts) + 1)
    ]


@pytest.mark.parametrize(
    ("texts", "expected_sizes"),
    [
        (["The crew measures another board."] * 7, [4, 3]),
        (["Oak.", "Pine.", "Birch.", "Beech.", "Ash."], [3, 2]),
    ],
)
def test_constrained_short_chapter_keeps_two_nonempty_beats(
    texts: list[str], expected_sizes: list[int]
) -> None:
    ledger = _constrained_ledger(len(texts), texts)
    audits = _stored_audits(ledger, {}, set())
    groups = hybrid.constrained_beat_plan(ledger, audits, 2)
    assert [len(group["unit_ids"]) for group in groups] == expected_sizes
    report = hybrid.beat_grouping_report(
        hybrid.validate_ledger(ledger), hybrid._indexed_decisions(audits), 2
    )
    assert report["fallback"] is True


def test_gap_cannot_be_cited_or_retained() -> None:
    ledger = _ledger()
    audits = _audit_outputs(ledger)
    # Code decides a gap: a model "keep" (or cited evidence) on it is settled to omit.
    window = hybrid.audit_windows(ledger)[-1]
    audits[-1]["decisions"][-1]["decision"] = "keep"
    audits[-1]["decisions"][-1]["evidence"] = [{"id": "s0001", "role": "ASSERTION"}]
    settled = hybrid.validate_audit(audits[-1], ledger, window)
    assert settled["decisions"][-1]["decision"] == "omit"
    assert settled["decisions"][-1]["evidence"] == []
    audits = _audit_outputs(ledger)
    audits = _audit_outputs(ledger)
    response = _reconciliation(ledger)
    response["beats"][0]["spans"][0]["id"] = "s0102"
    with pytest.raises(hybrid.HybridStop, match="character span"):
        hybrid.reconcile(response, ledger, _argument(ledger), audits)


def test_immutable_source_change_map_and_reordering_invalidate() -> None:
    ledger = _ledger()
    for field, value in (
        ("text", "forged text"),
        ("id", "s0002"),
        ("source_id", "unit-forged"),
    ):
        forged = copy.deepcopy(ledger)
        forged["entries"][0][field] = value
        with pytest.raises(hybrid.HybridStop):
            hybrid.validate_ledger(forged)
    swapped = copy.deepcopy(ledger)
    swapped["entries"][0], swapped["entries"][1] = (
        swapped["entries"][1],
        swapped["entries"][0],
    )
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_ledger(swapped)


def test_pinned_context_capacity_and_cache_identity_changes() -> None:
    payload = {"source": hybrid.projection(hybrid.validate_ledger(_ledger()))}
    identity = {"schema": "runtime-v1", "runtime": "CPU", "producer": "a" * 64}
    req, key, count = hybrid.request(
        "argument",
        payload,
        output_tokens=4096,
        token_count=lambda _messages: 7968,
        producer_identity=identity,
    )
    assert count == 7968
    assert req["revision"] == hybrid.scripting.SCRIPT_REVISION
    changed = {**identity, "producer": "b" * 64}
    assert (
        hybrid.request(
            "argument",
            payload,
            output_tokens=4096,
            token_count=lambda _messages: 7968,
            producer_identity=changed,
        )[1]
        != key
    )
    assert (
        hybrid.request(
            "argument",
            {"source": [*payload["source"], ["new"]]},
            output_tokens=4096,
            token_count=lambda _messages: 7968,
            producer_identity=identity,
        )[1]
        != key
    )
    with pytest.raises(hybrid.HybridStop, match="safe context"):
        hybrid.request(
            "argument",
            payload,
            output_tokens=4096,
            token_count=lambda _messages: 28700,
            producer_identity=identity,
        )
    with pytest.raises(hybrid.HybridStop, match="unavailable"):
        hybrid.request(
            "argument",
            payload,
            output_tokens=4096,
            token_count=lambda _messages: (_ for _ in ()).throw(RuntimeError()),
            producer_identity=identity,
        )


def test_actual_pinned_public_tokenizer_template_and_same_count_tokens_bind_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public-only CPU preflight: no tokenizer downloads or model weights."""
    from clipper.books import constrained

    home = tmp_path / "local-huggingface"
    snapshot = home / "hub" / "models--Qwen--Qwen3-1.7B" / "snapshots" / scripting.SCRIPT_REVISION
    snapshot.mkdir(parents=True)
    tokenizer_json = b"synthetic pinned public tokenizer JSON (not production weights)"
    (snapshot / "tokenizer.json").write_bytes(tokenizer_json)
    config = snapshot / "tokenizer_config.json"
    config.write_bytes(b'{"chat_template":"synthetic template A"}')
    monkeypatch.setattr(
        constrained,
        "PINNED_TOKENIZER_SHA256",
        hashlib.sha256(tokenizer_json).hexdigest(),
    )
    monkeypatch.setenv("HF_HOME", str(home))

    class PublicTokenizer:
        name_or_path = str(snapshot)
        chat_template = "synthetic template A"

        def __init__(self) -> None:
            self.ids = [71, 72, 73, 74]

        def apply_chat_template(self, *_args: object, **kwargs: object) -> list[int]:
            assert kwargs["enable_thinking"] is False
            assert kwargs["tokenize"] is True
            return list(self.ids)

    fake = PublicTokenizer()
    monkeypatch.setattr(scripting, "_public_book_context", lambda: (fake, 40960))
    legacy_a = whole_book.local_producer_material()
    producer_a = hybrid.producer_identity(
        ledger_sha256="a" * 64,
        chapter_scope_sha256="b" * 64,
        selected_bundle_sha256="c" * 64,
        plan_fingerprint="d" * 64,
        model_producer=whole_book.hybrid_chapter_producer_material(),
    )
    material_a = scripting._cached_chapter_tokenizer_material()
    assert material_a["status"] == "PINNED_PUBLIC_TOKENIZER"
    assert material_a["tokenizer_config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    payload = {"source": hybrid.projection(hybrid.validate_ledger(_ledger(1)))}
    identity = {"schema": "synthetic", "runtime": producer_a}
    request_a, key_a, count = hybrid.request(
        "argument",
        payload,
        output_tokens=1024,
        token_count=scripting._chapter_prompt_encoding,
        producer_identity=identity,
    )
    assert count == 4
    assert request_a["verified_input_encoding"] == scripting._chapter_encoding_receipt(
        scripting._chapter_prompt_encoding(request_a["messages"])
    )
    assert scripting._chapter_context_tokens(request_a) == 4
    assert (
        hybrid.request(
            "argument",
            payload,
            output_tokens=1024,
            token_count=scripting._chapter_prompt_encoding,
            producer_identity=identity,
        )[1]
        == key_a
    )

    for change in ("tokens_same_count", "effective_template", "tokenizer_config"):
        if change == "tokens_same_count":
            fake.ids = [71, 72, 73, 75]
        elif change == "effective_template":
            fake.chat_template = "synthetic template B"
        else:
            config.write_bytes(b'{"chat_template":"synthetic template B"}')
        request_b, key_b, next_count = hybrid.request(
            "argument",
            payload,
            output_tokens=1024,
            token_count=scripting._chapter_prompt_encoding,
            producer_identity=identity,
        )
        assert next_count == count
        assert key_b != key_a
        assert request_b["verified_input_encoding"] != request_a["verified_input_encoding"]
        with pytest.raises(scripting.NicheVideoError, match="tokens or template"):
            scripting._chapter_context_tokens(request_a)
        if change == "tokenizer_config":
            assert whole_book.local_producer_material() == legacy_a
            producer_b = hybrid.producer_identity(
                ledger_sha256="a" * 64,
                chapter_scope_sha256="b" * 64,
                selected_bundle_sha256="c" * 64,
                plan_fingerprint="d" * 64,
                model_producer=whole_book.hybrid_chapter_producer_material(),
            )
            assert producer_b != producer_a
            assert material_a != scripting._cached_chapter_tokenizer_material()
        request_a, key_a = request_b, key_b

    (snapshot / "tokenizer.json").write_bytes(b"wrong pinned tokenizer")
    assert scripting._cached_chapter_tokenizer_material()["status"] == "TOKENIZER_JSON_UNVERIFIED"
    with pytest.raises(scripting.PinnedQwenSnapshotError, match="tokenizer JSON"):
        scripting._chapter_prompt_encoding(request_a["messages"])


def test_effective_public_tokenizer_provenance_and_input_guards_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No weights: actual provenance rejects missing, altered and oversized files."""
    from clipper.books import constrained

    snapshot = (
        tmp_path / "hub" / "models--Qwen--Qwen3-1.7B" / "snapshots" / scripting.SCRIPT_REVISION
    )
    snapshot.mkdir(parents=True)
    config = snapshot / "tokenizer_config.json"
    token_file = snapshot / "tokenizer.json"
    token_file.write_bytes(b"public-synthetic-tokenizer")
    config.write_bytes(b'{"chat_template":"synthetic valid"}')
    monkeypatch.setattr(
        constrained, "PINNED_TOKENIZER_SHA256", hashlib.sha256(token_file.read_bytes()).hexdigest()
    )

    class FakeTokenizer:
        name_or_path = str(snapshot)
        chat_template: object = "synthetic valid"

        def __init__(self) -> None:
            self.ids: object = [13, 14, 15]

        def apply_chat_template(self, *_args: object, **_kwargs: object) -> object:
            return self.ids

    fake = FakeTokenizer()
    messages = [{"role": "user", "content": "synthetic, no book contents"}]
    original = scripting._chapter_prompt_encoding(messages, tokenizer=fake)
    assert original["token_ids"] == [13, 14, 15]
    assert scripting._chapter_tokenizer_material(fake)["tokenizer_config_sha256"]

    fake.name_or_path = str(tmp_path)
    with pytest.raises(scripting.PinnedQwenSnapshotError, match="snapshot identity"):
        scripting._chapter_tokenizer_material(fake)
    fake.name_or_path = str(snapshot)
    config.unlink()
    with pytest.raises(scripting.PinnedQwenSnapshotError, match="provenance unavailable"):
        scripting._chapter_tokenizer_material(fake)
    config.write_bytes(b"")
    with pytest.raises(scripting.PinnedQwenSnapshotError, match="config absent or oversized"):
        scripting._chapter_tokenizer_material(fake)
    config.write_bytes(b"{" + b"x" * 1_000_001 + b"}")
    with pytest.raises(scripting.PinnedQwenSnapshotError, match="config absent or oversized"):
        scripting._chapter_tokenizer_material(fake)
    config.write_bytes(b'{"chat_template":"synthetic valid"}')
    token_file.write_bytes(b"wrong token bytes")
    with pytest.raises(scripting.PinnedQwenSnapshotError, match="tokenizer JSON"):
        scripting._chapter_tokenizer_material(fake)
    token_file.write_bytes(b"public-synthetic-tokenizer")
    fake.chat_template = None
    with pytest.raises(scripting.PinnedQwenSnapshotError, match="chat template absent"):
        scripting._chapter_tokenizer_material(fake)
    fake.chat_template = "synthetic valid"

    for ids in (None, [], [0, -2], [True, 2], [1] * (scripting.MAX_CHAPTER_CONTEXT + 1)):
        fake.ids = ids
        with pytest.raises(scripting.PinnedQwenSnapshotError, match="rendered input"):
            scripting._chapter_prompt_encoding(messages, tokenizer=fake)
    fake.ids = [13, 14, 15]
    for ids in ([], [False], ["invalid"], [-1]):
        with pytest.raises(scripting.PinnedQwenSnapshotError, match="verified token"):
            scripting._chapter_encoding_receipt({"token_ids": ids})
    assert scripting._chapter_encoding_receipt(original)["input_token_ids_sha256"]


def test_effective_tokenizer_cache_status_and_cpu_context_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify missing/mutated public tokenizer config cannot masquerade as pinned."""
    from clipper.books import constrained

    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert scripting._cached_chapter_tokenizer_material()["status"] == "TOKENIZER_NOT_CACHED"
    snapshot = (
        tmp_path / "hub" / "models--Qwen--Qwen3-1.7B" / "snapshots" / scripting.SCRIPT_REVISION
    )
    snapshot.mkdir(parents=True)
    config = snapshot / "tokenizer_config.json"
    tokenizer = snapshot / "tokenizer.json"
    tokenizer.write_bytes(b"synthetic-public")
    config.write_bytes(b"")
    assert scripting._cached_chapter_tokenizer_material()["status"] == "TOKENIZER_CONFIG_UNVERIFIED"
    config.write_bytes(b'{"chat_template":"pinned"}')
    assert scripting._cached_chapter_tokenizer_material()["status"] == "TOKENIZER_JSON_UNVERIFIED"
    monkeypatch.setattr(
        constrained, "PINNED_TOKENIZER_SHA256", hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    )
    assert scripting._cached_chapter_tokenizer_material()["status"] == "PINNED_PUBLIC_TOKENIZER"
    read = Path.read_bytes

    def unreadable(path: Path) -> bytes:
        if path == config:
            raise OSError("private synthetic permission error")
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    assert scripting._cached_chapter_tokenizer_material()["status"] == "TOKENIZER_CONFIG_UNVERIFIED"
    monkeypatch.setattr(Path, "read_bytes", read)

    class FakePublicTokenizer:
        def __init__(self) -> None:
            self.ids: list[int] = [7]

        def apply_chat_template(self, *_args: object, **_kwargs: object) -> list[int]:
            return self.ids

    public = FakePublicTokenizer()
    monkeypatch.setattr(scripting, "_public_book_context", lambda: (public, 1500))
    request = {
        "model": scripting.SCRIPT_MODEL,
        "revision": scripting.SCRIPT_REVISION,
        "seed": 42,
        "max_new_tokens": 1024,
        "messages": [{"role": "user", "content": "synthetic only"}],
    }
    assert scripting._chapter_context_tokens(request) == 1
    public.ids = []
    with pytest.raises(scripting.NicheVideoError, match="token context"):
        scripting._chapter_context_tokens(request)
    public.ids = [8] * 600
    with pytest.raises(scripting.NicheVideoError, match="token context"):
        scripting._chapter_context_tokens(request)
    with pytest.raises(scripting.NicheVideoError, match="output budget mismatch"):
        scripting._chapter_context_tokens({**request, "max_new_tokens": 16385})
    request["verified_input_encoding"] = {"incorrect": "reserved digest"}
    # An absent actual tokenizer identity fails before CPU invocation or raw claim.
    with pytest.raises(scripting.NicheVideoError, match="snapshot identity"):
        scripting._chapter_context_tokens(request)
    request.pop("verified_input_encoding")
    fake_encoder = Mock(side_effect=ValueError("model-free synthetic tokenizer malfunction"))
    monkeypatch.setattr(public, "apply_chat_template", fake_encoder)
    with pytest.raises(scripting.NicheVideoError, match="pinned tokenizer preflight failed"):
        scripting._chapter_context_tokens(request)
    fake_encoder.assert_called_once()


@pytest.mark.parametrize(
    "bad_encoding",
    [
        {"token_ids": "not-a-list"},
        {"token_ids": []},
        {"token_ids": [-1]},
        {"token_ids": [True]},
        {"token_ids": [1], "chat_template_sha256": "g" * 64},
        {"token_ids": [1], "tokenizer_config_sha256": "1" * 63},
        {"token_ids": [1], "tokenizer_json_sha256": "0" * 64},
    ],
)
def test_hybrid_request_rejects_unverifiable_effective_input_tokens(
    bad_encoding: dict[str, object],
) -> None:
    good: dict[str, object] = {
        "token_ids": [1, 2],
        "tokenizer_config_sha256": "a" * 64,
        "chat_template_sha256": "b" * 64,
        "tokenizer_json_sha256": hybrid.constrained.PINNED_TOKENIZER_SHA256,
    }
    candidate = {**good, **bad_encoding}
    with pytest.raises(hybrid.HybridStop, match="effective token encoding"):
        hybrid.request(
            "argument",
            {"source": hybrid.projection(hybrid.validate_ledger(_ledger(1)))},
            output_tokens=1024,
            token_count=lambda _messages: candidate,
            producer_identity={"schema": "synthetic-producer"},
        )


def test_exact_quotes_cannot_prove_meaning_or_keyword_faithfulness() -> None:
    ledger = _ledger()
    audits = _audit_outputs(ledger)
    response = _reconciliation(ledger)
    response["beats"][0]["meaning"] = "Untrue semantic inversion despite exact quotes"
    response["beats"][0]["qualification"] = "A faithful paraphrase without a source keyword"
    brief = hybrid.reconcile(response, ledger, _argument(ledger), audits)
    assert "Untrue semantic inversion" in brief["beats"][0]["meaning"]
    assert "faithful paraphrase" in brief["beats"][0]["qualification"]
    with pytest.raises(hybrid.HybridStop, match="not individually reviewed"):
        hybrid.validate_human_review(
            {
                "schema": hybrid.REVIEW_SCHEMA,
                "brief_sha256": brief["brief_sha256"],
                "reviewer": "Human",
                "unit_decisions": [],
                "beat_decisions": [],
            },
            brief,
            ledger,
        )


def test_human_review_requires_exact_brief_and_each_unit_and_beat() -> None:
    ledger = _ledger(25)
    audits = _audit_outputs(ledger)
    response = _reconciliation(ledger)
    brief = hybrid.reconcile(response, ledger, _argument(ledger), audits)
    approval = {
        "schema": hybrid.REVIEW_SCHEMA,
        "brief_sha256": brief["brief_sha256"],
        "reviewer": "Independent human",
        "unit_decisions": [
            {"id": e["id"], "review": "accept", "reason": "Read original context"}
            for e in hybrid.validate_ledger(ledger)
        ],
        "beat_decisions": [
            {
                "beat_id": b["beat_id"],
                "review": "support_attested",
                "reason": "Compared against original argument and qualifiers",
            }
            for b in brief["beats"]
        ],
    }
    assert hybrid.validate_human_review(approval, brief, ledger) == approval
    approval["brief_sha256"] = "f" * 64
    with pytest.raises(hybrid.HybridStop, match="exact coherent brief"):
        hybrid.validate_human_review(approval, brief, ledger)


def test_direct_hybrid_mode_freezes_source_without_mining_or_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, selected, section = _selected_hybrid_source(tmp_path)
    miner = Mock(side_effect=AssertionError("source-driven chapter never mines lessons"))
    monkeypatch.setattr(BookOrchestrator, "mine_candidate", miner)
    result = chapter.evaluate_hybrid_chapter(runner, selected, section)
    assert result["status"] == "AWAITING_EXPLICIT_CPU_HYBRID_CHAPTER_ARGUMENT"
    assert result["mining_provenance"] == "DIRECT_SOURCE_NO_MINING"
    assert result["parent_original_reverified_on_host"] is False
    miner.assert_not_called()
    base = runner.root / "book-candidates" / "chapter-evaluations"
    stored = list(base.glob("*/source-ledger.json"))
    assert len(stored) == 1
    ledger = json.loads(stored[0].read_bytes())
    assert len(hybrid.validate_ledger(ledger)) == (
        result["included_units"] + result["skipped_units"]
    )
    assert all(item["source_id"].startswith(("unit-", "gap-")) for item in ledger["entries"])


def test_model_free_hybrid_argument_audits_reconciliation_review_gate_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, selected, section = _selected_hybrid_source(tmp_path)
    miner = Mock(side_effect=AssertionError("never mine in direct chapter mode"))
    monkeypatch.setattr(BookOrchestrator, "mine_candidate", miner)
    call_counts = {"argument": 0, "audit": 0, "reconcile": 0}

    def completion(kind: str):
        def run(request: dict[str, object]) -> str:
            call_counts[kind] += 1
            return _injected_hybrid_response(kind, request)

        return run

    plan = chapter.ChapterPlan(brief_cpu=True)
    args = {
        "plan": plan,
        "argument_completion": completion("argument"),
        "audit_completion": completion("audit"),
        "reconcile_completion": completion("reconcile"),
        "token_counter": lambda _messages: 1000,
    }
    pending = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    assert pending["status"] == "AWAITING_HUMAN_CHAPTER_BEAT_REVIEW"
    assert pending["argument_attempts"] == 1
    assert pending["brief_attempts"] == 1
    assert pending["audit_attempts"] >= 1
    miner.assert_not_called()
    assert pending["automation_claim"] == "INJECTED_TEST"
    assert not pending["publish_eligible"]
    root = runner.root / "book-candidates"
    ledger_path = next((root / "chapter-evaluations").glob("*/source-ledger.json"))
    ledger = json.loads(ledger_path.read_bytes())
    brief_path = next((root / "hybrid_reconcile").glob("*/validated.json"))
    brief = json.loads(brief_path.read_bytes())["payload"]
    assert len(brief["coverage"]) == len(ledger["entries"])
    assert len(brief["beats"]) == 2
    packet = hybrid.human_review_packet(brief, ledger)
    assert packet["review_status"] == "PENDING_ACTUAL_HUMAN_ATTESTATION"

    frozen = dict(call_counts)
    replayed = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        expected_brief_identity=pending["brief_identity"],
        **args,
    )
    assert replayed["status"] == "AWAITING_HUMAN_CHAPTER_BEAT_REVIEW"
    assert call_counts == frozen
    review = {
        "schema": hybrid.REVIEW_SCHEMA,
        "brief_sha256": brief["brief_sha256"],
        "brief_artifact_identity": pending["brief_identity"],
        "reviewer": "Synthetic test human (not production approval)",
        "unit_decisions": [
            {"id": item["id"], "review": "accept", "reason": "Compared source and gap"}
            for item in ledger["entries"]
        ],
        "beat_decisions": [
            {
                "beat_id": item["beat_id"],
                "review": "support_attested",
                "reason": "Synthetic test meaning and qualifier check",
            }
            for item in brief["beats"]
        ],
    }
    review_path = tmp_path / "synthetic-review.json"
    review_path.write_text(json.dumps(review), encoding="utf-8")
    after_review = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        review_file=review_path,
        expected_brief_identity=pending["brief_identity"],
        **args,
    )
    assert after_review["status"] == "AWAITING_EXPLICIT_CPU_CHAPTER_ADAPTATION"
    assert after_review["human_attested_beat_count"] == 2
    assert call_counts == frozen
    miner.assert_not_called()


@pytest.mark.parametrize("with_amendment", [False, True])
def test_constrained_audit_receipt_replays_only_under_matching_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_amendment: bool
) -> None:
    runner, selected, section = _selected_hybrid_source(tmp_path, paragraphs=30)
    completions = Mock()

    def audit_completion(request: dict[str, object]) -> str:
        completions(request)
        reply = json.loads(_injected_hybrid_response("audit", request))
        for row in reply["decisions"]:
            row["evidence"] = [{"id": link["id"], "role": link["role"]} for link in row["evidence"]]
            if "audit_json_schema" in request:
                row["reason"] = (
                    hybrid.CONSTRAINED_REASONS[0] if row["evidence"] else hybrid.GAP_REASON
                )
                if row["evidence"]:
                    row["beat_role"] = {"s0001": "hook", "s0003": "lesson"}.get(row["id"], "setup")
        return json.dumps(reply)

    reconcile_calls = Mock()

    def reconcile_completion(request: dict[str, Any]) -> str:
        context = hybrid.input_payload(request["messages"])
        reply = json.loads(_injected_hybrid_response("reconcile", request))
        reconcile_calls(context)
        if with_amendment and model_profile.active().constrain_audit_json and "amendments" in reply:
            reply["amendments"] = [
                {
                    "id": "s0002",
                    "from": "keep",
                    "to": "omit",
                    "reason": "The adjacent passage already establishes the point.",
                    "evidence": [{"id": "s0001", "role": "ASSERTION"}],
                }
            ]
        return json.dumps(reply)

    args = {
        "plan": chapter.ChapterPlan(brief_cpu=True),
        "argument_completion": lambda request: _injected_hybrid_response("argument", request),
        "audit_completion": audit_completion,
        "reconcile_completion": reconcile_completion,
        "token_counter": lambda _messages: 1000,
    }
    audit_root = runner.root / "book-candidates" / "hybrid_audit"
    baseline = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    baseline_paths = set(audit_root.glob("*/validated.json"))
    assert baseline_paths
    assert all("audit_json_schema" not in call.args[0] for call in completions.call_args_list)
    completions.reset_mock()

    baseline_bytes = {path: path.read_bytes() for path in baseline_paths}
    reconcile_calls.reset_mock()
    enabled = replace(model_profile.active(), constrain_audit_json=True)
    monkeypatch.setitem(model_profile._PROFILES, enabled.name, enabled)
    constrained_run = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    assert reconcile_calls.call_count >= 2
    assert constrained_run["brief_attempts"] == reconcile_calls.call_count
    assert "reconciliation_proposal_identity" in constrained_run
    if with_amendment:
        refresh = reconcile_calls.call_args.args[0]
        assert all("s0002" not in group["unit_ids"] for group in refresh["host_beats"])
    reconcile_calls.reset_mock()
    constrained_paths = set(audit_root.glob("*/validated.json")) - baseline_paths
    assert constrained_run["audit_identities"] != baseline["audit_identities"]
    assert len(constrained_paths) == len(baseline_paths) == completions.call_count
    assert all("audit_json_schema" in call.args[0] for call in completions.call_args_list)
    for receipt in constrained_paths:
        assert json.loads(receipt.read_bytes())["request_key"] == receipt.parent.name
    completions.reset_mock()
    replayed = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        expected_brief_identity=constrained_run["brief_identity"],
        **args,
    )
    assert replayed["brief_identity"] == constrained_run["brief_identity"]
    completions.assert_not_called()
    reconcile_calls.assert_not_called()
    with monkeypatch.context() as updated:
        updated.setattr(hybrid, "CONSTRAINED_AUDIT_CONTRACT", "future-constrained-audit-contract")
        with pytest.raises(chapter.ChapterStop, match=r"audit contract changed.*fresh audit"):
            chapter.evaluate_hybrid_chapter(
                runner,
                selected,
                section,
                expected_brief_identity=constrained_run["brief_identity"],
                **args,
            )
        completions.assert_not_called()
        reconcile_calls.assert_not_called()
        fresh = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
        assert completions.called
        assert fresh["audit_identities"] != constrained_run["audit_identities"]
        assert fresh["brief_identity"] != constrained_run["brief_identity"]
    completions.reset_mock()
    reconcile_calls.reset_mock()
    monkeypatch.undo()
    baseline_replayed = chapter.evaluate_hybrid_chapter(
        runner, selected, section, expected_brief_identity=baseline["brief_identity"], **args
    )
    assert baseline_replayed["brief_payload_sha256"] == baseline["brief_payload_sha256"]
    assert {path: path.read_bytes() for path in baseline_paths} == baseline_bytes
    completions.assert_not_called()
    reconcile_calls.assert_not_called()

    monkeypatch.setattr(hybrid, "audit_contract", lambda _: "future-unconstrained-audit-contract")
    with pytest.raises(chapter.StaleReviewedAudit, match=r"audit contract changed.*fresh audit"):
        chapter.evaluate_hybrid_chapter(
            runner, selected, section, expected_brief_identity=baseline["brief_identity"], **args
        )
    completions.assert_not_called()
    reconcile_calls.assert_not_called()
    fresh = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    assert fresh["brief_payload_sha256"] == baseline["brief_payload_sha256"]
    assert fresh["audit_identities"] != baseline["audit_identities"]
    assert fresh["brief_identity"] != baseline["brief_identity"]
    fresh_paths = [
        path
        for path in audit_root.glob("*/validated.json")
        if json.loads(path.read_bytes())["artifact_identity"] in fresh["audit_identities"]
    ]
    assert sorted(json.loads(path.read_bytes())["raw_sha256"] for path in fresh_paths) == sorted(
        json.loads(path.read_bytes())["raw_sha256"] for path in baseline_paths
    )
    completions.reset_mock()
    reconcile_calls.reset_mock()
    with pytest.raises(chapter.StaleReviewedAudit, match=chapter.STALE_AUDIT_REASON):
        chapter.evaluate_hybrid_chapter(
            runner, selected, section, expected_brief_identity=baseline["brief_identity"], **args
        )
    completions.assert_not_called()
    reconcile_calls.assert_not_called()


@pytest.mark.parametrize("scenario", ["clean", "normalize_and_retry", "invalid_field", "exhaust"])
def test_constrained_reconcile_refreshes_fourteen_beats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    runner, selected, section = _selected_hybrid_source(tmp_path, paragraphs=315)
    proposal_calls = Mock()
    chunk_calls: list[list[str]] = []
    expected = [f"beat-{index:03d}" for index in range(1, 15)]

    def audit_completion(request: dict[str, object]) -> str:
        reply = json.loads(_injected_hybrid_response("audit", request))
        for row in reply["decisions"]:
            if row["decision"] == "omit":
                row["reason"] = hybrid.GAP_REASON
            else:
                row["reason"] = hybrid.CONSTRAINED_REASONS[0]
                row["beat_role"] = "setup"
                row["evidence"] = [{"id": row["id"], "role": "ASSERTION"}]
        return json.dumps(reply)

    def reconcile_completion(request: dict[str, Any]) -> str:
        messages = request["messages"]
        payload = hybrid.input_payload(messages)
        reply = json.loads(_injected_hybrid_response("reconcile", request))
        if "host_beats" not in payload:
            proposal_calls()
            assert "exactly: amendments, argument, resolutions." in messages[-1]["content"]
            assert set(reply) == {"argument", "amendments", "resolutions"}
            assert reply["amendments"] == []
            return json.dumps(reply)
        ids = [group["beat_id"] for group in payload["host_beats"]]
        chunk_calls.append(ids)
        prompt = messages[-1]["content"]
        if len(ids) == 14:
            # The observed 4B failure shape had valid keys and eleven entries.
            full_reply = _prose(payload["host_beats"][:11])
            if "local_audits" in payload:
                full_reply.update(amendments=[], resolutions=[])
            return json.dumps(full_reply)
        assert set(payload) == {"argument", "host_beats"}
        assert len(ids) <= 3
        assert f"Write exactly {len(ids)} beat prose entries" in prompt
        assert f"Expected beat_ids in order: {hybrid._json(ids)}" in prompt
        assert "The narrator of the source is the author." in prompt
        assert "the same listed source units" in prompt
        occurrence = chunk_calls.count(ids)
        if ids[0] == expected[0] and scenario == "invalid_field":
            if occurrence == 1:
                reply["beats"][0]["meaning"] = ""
            else:
                assert '"missing_ids":[]' in prompt
                assert "missing or oversized editorial text" in prompt
        if ids[0] == expected[0] and scenario in {"normalize_and_retry", "exhaust"}:
            rows = reply["beats"]
            if occurrence == 3 and scenario == "normalize_and_retry":
                assert "duplicate beat" in prompt
                assert '"next_attempt":3' in prompt
            elif occurrence > 1:
                assert f'"expected_ids":{hybrid._json(ids)}' in prompt
                assert f'"expected_count":{len(ids)}' in prompt
                assert f'"missing_ids":["{ids[0]}"]' in prompt
                assert '"extra_entries":1' in prompt
                assert '"extra_ids":["beat-099"]' in prompt
                assert f'"next_attempt":{occurrence}' in prompt
            if occurrence == 1 or scenario == "exhaust":
                reply["beats"] = [*rows[1:], {"beat_id": "beat-099"}]
            elif occurrence == 2:
                reply["beats"] = [
                    *reversed(rows),
                    {**rows[0], "meaning": "This later duplicate must be rejected."},
                    {"beat_id": "beat-099"},
                ]
            else:
                reply["beats"] = list(reversed(rows))
        return json.dumps(reply)

    args = {
        "plan": chapter.ChapterPlan(brief_cpu=True),
        "argument_completion": lambda req: _injected_hybrid_response("argument", req),
        "audit_completion": audit_completion,
        "reconcile_completion": reconcile_completion,
        "token_counter": lambda _messages: 1000,
    }
    enabled = replace(model_profile.active(), constrain_audit_json=True)
    monkeypatch.setitem(model_profile._PROFILES, enabled.name, enabled)
    if scenario == "exhaust":
        with pytest.raises(hybrid.HybridStop, match="chunk exhausted") as caught:
            chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
        assert chunk_calls == [expected[:3]] * 3
        assert hybrid.retry_feedback(caught.value)["expected_ids"] == expected[:3]
        reconcile_root = runner.root / "book-candidates" / "hybrid_reconcile"
        assert len(list(reconcile_root.glob("*/validated.json"))) == 1
        assert len(list(reconcile_root.glob("*/raw-*.json"))) == 1
        return

    summary = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    proposal_calls.assert_called_once()
    chunks = [expected[i : i + 3] for i in range(0, len(expected), 3)]
    retries = {"normalize_and_retry": 2, "invalid_field": 1}.get(scenario, 0)
    assert chunk_calls == [chunks[0]] * retries + chunks
    assert summary["brief_attempts"] == 1 + len(chunk_calls)
    directory = next(
        result.parent
        for result in (runner.root / "book-candidates" / "hybrid_reconcile").glob(
            "*/validated.json"
        )
        if json.loads(result.read_bytes())["artifact_identity"] == summary["brief_identity"]
    )
    raw = json.loads(json.loads((directory / "raw-1.json").read_bytes())["raw"])
    assert [row["beat_id"] for row in raw["beats"]] == expected
    assert "later duplicate" not in json.dumps(raw)
    with pytest.raises(hybrid.HybridStop, match="exactly the host beats") as wrong_count:
        hybrid._beat_prose(raw["beats"][:11], [{"beat_id": sid} for sid in expected])
    assert hybrid.retry_feedback(wrong_count.value) == {
        "reason": "STRUCTURE_INVALID",
        "message": "hybrid reconcile must describe exactly the host beats",
        "expected_count": 14,
        "expected_ids": expected,
    }
    no_model = Mock(side_effect=AssertionError("stored merged raw must replay without inference"))
    replay = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        expected_brief_identity=summary["brief_identity"],
        **{
            **args,
            "argument_completion": no_model,
            "audit_completion": no_model,
            "reconcile_completion": no_model,
        },
    )
    assert replay["brief_attempts"] == 0
    assert replay["brief_identity"] == summary["brief_identity"]
    no_model.assert_not_called()


@pytest.mark.parametrize("script_only,configured", [(False, False), (True, False), (True, True)])
def test_full_hybrid_model_free_creative_path_keeps_spans_and_review_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script_only: bool, configured: bool
) -> None:
    from public_book_fixture_support import _configured_reconcile

    from clipper.books import pipeline_plan

    runner, selected, section = _selected_hybrid_source(tmp_path, paragraphs=48)
    fake_miner = Mock(side_effect=AssertionError("no mandatory per-unit mining"))
    monkeypatch.setattr(BookOrchestrator, "mine_candidate", fake_miner)
    plan = chapter.ChapterPlan(
        brief_cpu=True,
        adaptation_cpu=True,
        script_cpu=True,
        direction_cpu=not script_only,
        kokoro_cpu=not script_only,
    )
    calls: list[str] = []

    def producer(kind: str):
        def run(req: dict[str, object]) -> str:
            calls.append(kind)
            if configured and kind == "reconcile":
                return _configured_reconcile(req)
            if kind in {"argument", "audit", "reconcile"}:
                return _injected_hybrid_response(kind, req)
            return _hybrid_creative_output(kind, req)

        return run

    args = {
        "plan": plan,
        "argument_completion": producer("argument"),
        "audit_completion": producer("audit"),
        "reconcile_completion": producer("reconcile"),
        "adaptation_completion": producer("adaptation"),
        "script_completion": producer("chapter_script"),
        "direction_completion": None if script_only else producer("chapter_direction"),
        "narration_producer": None if script_only else _hybrid_wav,
        "script_only": script_only and not configured,
        "token_counter": lambda _messages: 1200,
    }
    if configured:
        args["pipeline_config"] = pipeline_plan.template(selected.stem, "brief")
    waiting = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    assert waiting["status"] == (
        "BRIEF_READY_UNREVIEWED" if configured else "AWAITING_HUMAN_CHAPTER_BEAT_REVIEW"
    )
    if configured:
        assert waiting["configured_stage_results"]["human_review"] == "REQUIRED_NEXT"
        assert waiting["configured_execution_receipt_identity"]
    base = runner.root / "book-candidates"
    ledger = json.loads(
        next((base / "chapter-evaluations").glob("*/source-ledger.json")).read_bytes()
    )
    brief = json.loads(next((base / "hybrid_reconcile").glob("*/validated.json")).read_bytes())[
        "payload"
    ]
    review = {
        "schema": hybrid.REVIEW_SCHEMA,
        "brief_sha256": brief["brief_sha256"],
        "brief_artifact_identity": waiting["brief_identity"],
        "reviewer": "Synthetic test human",
        "unit_decisions": [
            {"id": entry["id"], "review": "accept", "reason": "Original source considered"}
            for entry in ledger["entries"]
        ],
        "beat_decisions": [
            {
                "beat_id": beat["beat_id"],
                "review": "support_attested",
                "reason": "Synthetic source-support check only",
            }
            for beat in brief["beats"]
        ],
    }
    review_file = tmp_path / "hybrid-human-test.json"
    review_file.write_text(json.dumps(review), encoding="utf-8")
    downstream = Mock(side_effect=AssertionError("script-only downstream work"))
    if script_only:
        monkeypatch.setattr(chapter, "_timings", downstream)
        monkeypatch.setattr(chapter, "_narrate", downstream)
    if configured:
        config = pipeline_plan.template(selected.stem, "script")
        for name in ("argument", "audits", "reconcile", "human_review"):
            config["stages"][name]["enabled"] = False
        config["stages"]["narration"]["semantic"]["voice"] = "af_bella"
        args["pipeline_config"] = config
        args["plan"] = chapter.ChapterPlan(adaptation_cpu=True, script_cpu=True, voice="af_bella")
        from clipper.books import brief_acceptance

        before = list(calls)
        with monkeypatch.context() as local:
            local.setattr(
                brief_acceptance,
                "check_brief",
                lambda *a, **kw: [
                    brief_acceptance.Criterion("coverage_complete", False, "test failure", False)
                ],
            )
            with pytest.raises(chapter.ChapterStop, match="mandatory brief acceptance"):
                chapter.evaluate_hybrid_chapter(
                    runner,
                    selected,
                    section,
                    review_file=review_file,
                    expected_brief_identity=waiting["brief_identity"],
                    **args,
                )
        assert calls == before
    checkpoint = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        review_file=review_file,
        expected_brief_identity=waiting["brief_identity"],
        **args,
    )
    if configured:
        assert checkpoint["brief_acceptance_sha256"] == waiting["brief_acceptance_sha256"]
        assert checkpoint["chapter_scope_identity"] == waiting["chapter_scope_identity"]
        assert checkpoint["brief_identity"] == waiting["brief_identity"]
        results = checkpoint["configured_stage_results"]
        assert results["argument"] == "REUSED"
        assert results["audits"] == "REUSED"
        assert results["reconcile"] == "REUSED"
        assert results["adaptation"] == "RAN"
        assert results["script"] == "RAN"
        assert results["narration"] == "DISABLED"
        assert results["direction"] == "DISABLED"
        for name in ("adaptation", "script"):
            config["stages"][name]["enabled"] = False
        args["plan"] = chapter.ChapterPlan()
        before = list(calls)
        cached = chapter.evaluate_hybrid_chapter(
            runner,
            selected,
            section,
            review_file=review_file,
            expected_brief_identity=waiting["brief_identity"],
            **args,
        )
        assert cached["final_result_identity"] == checkpoint["final_result_identity"]
        assert cached["configured_stage_results"]["script"] == "REUSED"
        assert (
            cached["configured_execution_receipt_identity"]
            != (checkpoint["configured_execution_receipt_identity"])
        )
        receipt_key = cached["configured_execution_receipt_identity"]
        receipt_path = (
            base
            / "chapter-evaluations"
            / cached["chapter_scope_identity"]
            / f"configured-execution-{receipt_key}.json"
        )
        receipt = json.loads(receipt_path.read_bytes())
        assert chapter.content_fingerprint(receipt) == receipt_key
        assert receipt["stage_results"]["script"] == "REUSED"
        assert receipt["configuration_sha256"] == chapter.content_fingerprint(config)
        assert receipt["configured_lineage"] == pipeline_plan.semantic_lineage(
            config, pipeline_plan.registry()
        )
        assert receipt["source_policy"] == "STRICT_SELECTED_INPUT_ONLY_NO_ACQUISITION"
        assert receipt["artifacts"]["final_result_identity"] == cached["final_result_identity"]
        assert calls == before
    if script_only:
        assert checkpoint["status"] == "TEST_DOUBLE_CHAPTER_SCRIPT_READY_UNREVIEWED"
        assert checkpoint["script_review"] == "UNREVIEWED"
        assert checkpoint["semantic_intervention"] == "HUMAN_ATTESTED_NOT_INDEPENDENTLY_PROVEN"
        assert checkpoint["final_result_identity"]
        assert "narration_report_identity" not in checkpoint
        assert "direction_identity" not in checkpoint
        assert calls[-2:] == ["adaptation", "chapter_script"]
        downstream.assert_not_called()
    else:
        assert checkpoint["status"] == "TEST_DOUBLE_HYBRID_CHAPTER_TEXT_READY_UNREVIEWED"
        assert checkpoint["direction_attempts"] == 1
        assert checkpoint["narration_report_identity"]
    assert checkpoint["script_scene_count"] == (2 if configured else 3)
    script_path = next((base / "chapter_script").glob("*/validated.json"))
    script = json.loads(script_path.read_bytes())["payload"]
    assert all(scene["source_spans"] for scene in script["scenes"])
    assert all(scene["reviewed_qualifications"] for scene in script["scenes"])
    assert all(
        scene["semantic_review"] == "NO_AUTOMATIC_SEMANTIC_CERTIFICATION"
        for scene in script["scenes"]
    )
    assert len([name for name in calls if name == "argument"]) == 1
    assert len([name for name in calls if name == "reconcile"]) == 1
    fake_miner.assert_not_called()
    assert not checkpoint["publish_eligible"]


def test_hybrid_reconciliation_raw_tampering_refuses_fresh_replay(
    tmp_path: Path,
) -> None:
    runner, selected, section = _selected_hybrid_source(tmp_path)
    args = {
        "plan": chapter.ChapterPlan(brief_cpu=True),
        "argument_completion": lambda req: _injected_hybrid_response("argument", req),
        "audit_completion": lambda req: _injected_hybrid_response("audit", req),
        "reconcile_completion": lambda req: _injected_hybrid_response("reconcile", req),
        "token_counter": lambda _messages: 1000,
    }
    waiting = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    root = runner.root / "book-candidates" / "hybrid_reconcile"
    record_path = next(root.glob("*/raw-1.json"))
    raw_record = json.loads(record_path.read_bytes())
    raw_record["raw"] = raw_record["raw"].replace("revisable", "altered")
    record_path.write_text(json.dumps(raw_record), encoding="utf-8")
    with pytest.raises(chapter.ChapterStop, match="cannot be verified"):
        chapter.evaluate_hybrid_chapter(
            runner,
            selected,
            section,
            expected_brief_identity=waiting["brief_identity"],
            **args,
        )


def test_export_import_101_plus_unresolved_gap_preserves_original_scoped_source(
    tmp_path: Path,
) -> None:
    original = tmp_path / "synthetic-source"
    original.mkdir()
    runner, acquired, _transport = ingested(original, paragraphs=300, with_image=True)
    section_id = acquired.book.sections[1].chapter_id
    expected = whole_book.plan_for(acquired.book, section_ids=(section_id,))
    assert len(expected.units) == 101
    assert len(expected.skipped) == 1
    selected_path, selected_sha = selected_scope.export_chapter(
        runner,
        acquired.analysis_ref_path,
        chapter_number=1,
        chapter_section_ids=(section_id,),
    )
    assert selected_sha == hashlib.sha256(selected_path.read_bytes()).hexdigest()
    host_root = tmp_path / "synthetic-host"
    copied = host_root / "book-candidates" / "selected-scopes" / f"{selected_sha}.json"
    copied.parent.mkdir(parents=True)
    copied.write_bytes(selected_path.read_bytes())
    verified = selected_scope.import_chapter(host_root, copied)
    assert verified.work == expected
    units, gaps, ordered = chapter._full_source_scope(verified.book, verified.work, None, [])
    assert (len(units), len(gaps), len(ordered)) == (101, 1, 102)
    ledger = hybrid.freeze(
        units,
        gaps,
        ordered,
        {"chapter": 1, "selected_bundle_sha256": selected_sha},
    )
    assert len(hybrid.validate_ledger(ledger)) == 102
    assert [item["source_id"] for item in ledger["entries"]] == ordered
    assert all(item["kind"] == "CANONICAL_WORK_UNIT" for item in ledger["entries"][:-1])
    assert (
        sum(item["kind"] == "UNRECOVERED_OR_EMPTY_SOURCE_MARKER" for item in ledger["entries"]) == 1
    )
    assert not list(host_root.rglob("*.epub"))
    assert not list(host_root.rglob("analysis-refs"))


def test_selected_chapter_rejects_overcap_export_and_rehashed_reading_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = tmp_path / "overcap-source"
    owner.mkdir()
    runner, acquired, _transport = ingested(owner, paragraphs=384, with_image=True)
    section_id = acquired.book.sections[1].chapter_id
    plan = whole_book.plan_for(acquired.book, section_ids=(section_id,))
    assert len(plan.units) + len(plan.skipped) > selected_scope.MAX_CHAPTER_ENTRIES
    with pytest.raises(selected_scope.SelectedSourceStop, match="original-unit budget"):
        selected_scope.export_chapter(
            runner,
            acquired.analysis_ref_path,
            chapter_number=1,
            chapter_section_ids=(section_id,),
        )

    host, valid_path, data = _bundle(tmp_path)
    baseline = selected_scope.import_chapter(host.root, valid_path)
    assert baseline.book.selected_reading_blocks
    base = data["reading_blocks"]
    assert 0 < len(base) < selected_scope.MAX_CHAPTER_ENTRIES
    count = selected_scope.MAX_CHAPTER_ENTRIES + 1
    forged = {**data, "reading_blocks": (base * count)[:count]}
    assert len(forged["reading_blocks"]) == 129
    encoded = selected_scope._json(forged)
    digest = hashlib.sha256(encoded).hexdigest()
    path = host.root / "book-candidates" / "selected-scopes" / f"{digest}.json"
    path.write_bytes(encoded)

    # The public exception must stay sanitized. Inspect the exception event in
    # the original importer frame to prove WHICH guard refused the validly
    # rehashed 129-block bundle, before any reading-block consumer constructs it.
    raised_inside: list[str] = []

    def guard_trace(frame: object, event: str, arg: object) -> object:
        if (
            event == "exception"
            and getattr(frame, "f_code", None) is selected_scope.import_chapter.__code__
            and isinstance(arg, tuple)
            and arg[0] is selected_scope.SelectedSourceStop
        ):
            raised_inside.append(str(arg[1]))
        return guard_trace

    constructor = Mock(side_effect=AssertionError("never construct over-cap original blocks"))
    previous = sys.gettrace()
    try:
        with monkeypatch.context() as patched:
            patched.setattr(selected_scope, "ReadingBlock", constructor)
            sys.settrace(guard_trace)
            with pytest.raises(
                selected_scope.SelectedSourceStop,
                match=r"^selected chapter evidence cannot be verified$",
            ):
                selected_scope.import_chapter(host.root, path)
    finally:
        sys.settrace(previous)
    assert raised_inside[0] == "selected original reading blocks absent/oversized"
    assert raised_inside[-1] == "selected chapter evidence cannot be verified"
    constructor.assert_not_called()


def test_45_units_plus_gap_shards_have_single_core_owner() -> None:
    ledger = _ledger(45)
    windows = hybrid.audit_windows(ledger)
    assert len(ledger["entries"]) == 46
    assert len(windows) == 6
    cores = [sid for window in windows for sid in window["core_ids"]]
    assert cores == [item["id"] for item in ledger["entries"]]
    assert len(cores) == len(set(cores))
    for window in windows:
        assert not set(window["core_ids"]) & {item[0] for item in window["halo_context_only"]}


def test_runtime_only_change_invalidates_actual_hybrid_stage_artifacts_and_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, selected, section = _selected_hybrid_source(tmp_path)
    original = whole_book.local_producer_material()
    runtime = {"probe": "runtime-A"}
    encoding = {
        "token_ids": [11] * 1200,
        "tokenizer_config_sha256": "c" * 64,
        "chat_template_sha256": "d" * 64,
        "tokenizer_json_sha256": hybrid.constrained.PINNED_TOKENIZER_SHA256,
    }
    monkeypatch.setattr(
        whole_book,
        "local_producer_material",
        lambda: {**original, "synthetic_runtime_probe": runtime["probe"]},
    )
    calls = {
        name: 0
        for name in (
            "argument",
            "audit",
            "reconcile",
            "adaptation",
            "chapter_script",
            "chapter_direction",
        )
    }

    def completion(name: str):
        def execute(req: dict[str, object]) -> str:
            calls[name] += 1
            if name in {"argument", "audit", "reconcile"}:
                return _injected_hybrid_response(name, req)
            return _hybrid_creative_output(name, req)

        return execute

    args = {
        "plan": chapter.ChapterPlan(
            brief_cpu=True,
            adaptation_cpu=True,
            script_cpu=True,
            direction_cpu=True,
            kokoro_cpu=True,
        ),
        "argument_completion": completion("argument"),
        "audit_completion": completion("audit"),
        "reconcile_completion": completion("reconcile"),
        "adaptation_completion": completion("adaptation"),
        "script_completion": completion("chapter_script"),
        "direction_completion": completion("chapter_direction"),
        "narration_producer": _hybrid_wav,
        "token_counter": lambda _messages: {**encoding, "token_ids": list(encoding["token_ids"])},
    }
    base = runner.root / "book-candidates"
    ledger: dict[str, object] | None = None

    def approve(pending: dict[str, object], label: str) -> Path:
        nonlocal ledger
        if ledger is None:
            ledger = json.loads(
                next((base / "chapter-evaluations").glob("*/source-ledger.json")).read_bytes()
            )
        candidates = [
            json.loads(path.read_bytes())
            for path in (base / "hybrid_reconcile").glob("*/validated.json")
        ]
        matches = [
            candidate
            for candidate in candidates
            if candidate["artifact_identity"] == pending["brief_identity"]
        ]
        assert len(matches) == 1
        brief = matches[0]["payload"]
        review = {
            "schema": hybrid.REVIEW_SCHEMA,
            "brief_sha256": brief["brief_sha256"],
            "brief_artifact_identity": pending["brief_identity"],
            "reviewer": "Synthetic human for isolated cache test",
            "unit_decisions": [
                {"id": unit["id"], "review": "accept", "reason": "Source checked by fixture"}
                for unit in ledger["entries"]
            ],
            "beat_decisions": [
                {
                    "beat_id": beat["beat_id"],
                    "review": "support_attested",
                    "reason": "Explicit synthetic approval of context",
                }
                for beat in brief["beats"]
            ],
        }
        review_path = tmp_path / f"review-{label}.json"
        review_path.write_text(json.dumps(review), encoding="utf-8")
        return review_path

    pending_a = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    approval_a = approve(pending_a, "runtime-a")
    result_a = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        review_file=approval_a,
        expected_brief_identity=pending_a["brief_identity"],
        **args,
    )
    assert result_a["status"] == "TEST_DOUBLE_HYBRID_CHAPTER_TEXT_READY_UNREVIEWED"
    frozen = dict(calls)
    repeated_a = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        review_file=approval_a,
        expected_brief_identity=pending_a["brief_identity"],
        **args,
    )
    assert repeated_a["final_result_identity"] == result_a["final_result_identity"]
    assert calls == frozen, "same runtime must recover exact cached raw stages without calls"

    runtime["probe"] = "runtime-B"
    with pytest.raises(chapter.ChapterStop, match="cache missing or changed"):
        chapter.evaluate_hybrid_chapter(
            runner,
            selected,
            section,
            review_file=approval_a,
            expected_brief_identity=pending_a["brief_identity"],
            **args,
        )
    assert calls == frozen, "old approved identity must fail before a new producer call"
    pending_b = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    assert pending_b["producer_identity_sha256"] != pending_a["producer_identity_sha256"]
    for key in ("argument_identity", "brief_identity"):
        assert pending_b[key] != pending_a[key]
    assert pending_b["audit_identities"] != pending_a["audit_identities"]
    assert calls["argument"] == frozen["argument"] + 1
    assert calls["reconcile"] == frozen["reconcile"] + 1
    assert calls["audit"] > frozen["audit"]

    with pytest.raises(chapter.ChapterReviewPending):
        chapter.evaluate_hybrid_chapter(
            runner,
            selected,
            section,
            review_file=approval_a,
            expected_brief_identity=pending_b["brief_identity"],
            **args,
        )
    approval_b = approve(pending_b, "runtime-b")
    result_b = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        review_file=approval_b,
        expected_brief_identity=pending_b["brief_identity"],
        **args,
    )
    for key in ("adaptation_identity", "script_identity", "direction_identity"):
        assert result_b[key] != result_a[key]
    assert result_b["final_result_identity"] != result_a["final_result_identity"]
    for name in ("adaptation", "chapter_script", "chapter_direction"):
        assert calls[name] == frozen[name] + 1
    source_ledger = next((base / "chapter-evaluations").glob("*/source-ledger.json"))
    source = json.loads(source_ledger.read_bytes())
    assert (
        chapter_host._hybrid_producer_sha256(
            source,
            pending_b["section_scope_sha256"],
            pending_b["selected_source_bundle_sha256"],
            args["plan"],
        )
        == pending_b["producer_identity_sha256"]
    )
    runtime["probe"] = "runtime-A"
    assert (
        chapter_host._hybrid_producer_sha256(
            source,
            pending_a["section_scope_sha256"],
            pending_a["selected_source_bundle_sha256"],
            args["plan"],
        )
        == pending_a["producer_identity_sha256"]
    )

    # Same effective encoding is a zero-producer-call replay. Neither the same
    # count with different IDs nor a changed effective template/config can
    # authorize the prior raw, approval, or post-review creative artifacts.
    before_encoding_change = dict(calls)
    same_encoding = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        review_file=approval_a,
        expected_brief_identity=pending_a["brief_identity"],
        **args,
    )
    assert same_encoding["final_result_identity"] == result_a["final_result_identity"]
    assert calls == before_encoding_change
    former = pending_a
    for mutated_field, mutated_value in (
        ("token_ids", [12] * 1200),
        ("chat_template_sha256", "e" * 64),
        ("tokenizer_config_sha256", "f" * 64),
    ):
        encoding[mutated_field] = mutated_value
        with pytest.raises(chapter.ChapterStop, match="cache missing or changed"):
            chapter.evaluate_hybrid_chapter(
                runner,
                selected,
                section,
                review_file=approval_a,
                expected_brief_identity=former["brief_identity"],
                **args,
            )
        assert calls == before_encoding_change
        pending_next = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
        assert pending_next["brief_identity"] != former["brief_identity"]
        assert pending_next["argument_identity"] != former["argument_identity"]
        assert pending_next["audit_identities"] != former["audit_identities"]
        former = pending_next
        before_encoding_change = dict(calls)


@pytest.mark.parametrize("constrained_json", [False, True])
def test_hybrid_private_host_journal_recovery_is_runtime_bound_and_mining_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    constrained_json: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner, manifest, inputs = _private_setup(
        tmp_path, monkeypatch, paragraphs=30 if constrained_json else 12
    )
    _locked(runner, manifest, inputs)
    if constrained_json:
        enabled = replace(model_profile.active(), constrain_audit_json=True)
        monkeypatch.setitem(model_profile._PROFILES, enabled.name, enabled)
    original = whole_book.local_producer_material()
    runtime = {"probe": "A"}
    monkeypatch.setattr(
        whole_book,
        "local_producer_material",
        lambda: {**original, "synthetic_probe": runtime["probe"]},
    )
    miner = Mock(side_effect=AssertionError("direct source must not call the miner"))
    monkeypatch.setattr(BookOrchestrator, "mine_candidate", miner)
    evaluate = chapter.evaluate_hybrid_chapter
    calls = {"argument": 0, "audit": 0, "reconcile": 0}

    def fake(name: str):
        def call(request: dict[str, object]) -> str:
            calls[name] += 1
            response = _injected_hybrid_response(name, request)
            if not constrained_json or name == "argument":
                return response
            reply = json.loads(response)
            if name == "audit":
                for row in reply["decisions"]:
                    if row["decision"] == "omit":
                        row["reason"] = hybrid.GAP_REASON
                    else:
                        for link in row["evidence"]:
                            del link["start"], link["end"]
                        row["reason"] = hybrid.CONSTRAINED_REASONS[0]
                        row["beat_role"] = {
                            "s0001": "hook",
                            "s0003": "lesson",
                            "s0004": "lesson",
                            "s0005": "loop",
                        }.get(row["id"], "setup")
            elif "amendments" in reply:
                reply["amendments"] = [
                    {
                        "id": "s0002",
                        "from": "keep",
                        "to": "omit",
                        "reason": "The opening already establishes the point.",
                        "evidence": [{"id": "s0001", "role": "ASSERTION"}],
                    }
                ]
            return json.dumps(reply)

        return call

    def synthetic_token_producer(request: dict[str, object]) -> scripting.PinnedQwenRawReceipt:
        messages = request["messages"]
        stage = messages[0]["content"].split("This request is for the ")[1].split(" step.")[0]
        raw = fake(stage)(request) if stage in calls else _hybrid_creative_output(stage, request)
        if stage == "adaptation":
            context = hybrid.input_payload(messages)
            assert context["brief"]["hook_present"] is True
            assert context["brief"]["loop_present"] is True
            assert context["brief"]["narrative_complete"] is False
            adaptation = json.loads(raw)
            adaptation["beats"].reverse()
            raw = json.dumps(adaptation)
        elif stage == "chapter_script":
            context = hybrid.input_payload(messages)
            brief_order = [beat["beat_id"] for beat in context["brief"]["beats"]]
            adapted_order = [beat["beat_id"] for beat in context["adaptation"]["beats"]]
            assert adapted_order == brief_order[::-1]
            assert json.loads(raw)["scenes"][0]["beat_ids"] == [brief_order[-1]]
        return scripting.PinnedQwenRawReceipt(
            raw, hashlib.sha256(raw.encode("utf-8")).hexdigest(), 50, 7, "EOS_VERIFIED"
        )

    if constrained_json:
        monkeypatch.setattr(scripting, "_local_chapter_completion", synthetic_token_producer)
        monkeypatch.setattr(
            scripting, "_ORIGINAL_LOCAL_CHAPTER_COMPLETION", synthetic_token_producer
        )
        monkeypatch.setattr(scripting, "_public_book_context", lambda **_: (None, 10000))
        monkeypatch.setattr(scripting, "_chapter_context_tokens", lambda *_a, **_kw: 1000)
        monkeypatch.setattr(
            scripting,
            "_chapter_prompt_encoding",
            lambda *_a, **_kw: {
                "token_ids": [1, 2, 3],
                "tokenizer_config_sha256": "a" * 64,
                "chat_template_sha256": "b" * 64,
                "tokenizer_json_sha256": constrained.PINNED_TOKENIZER_SHA256,
            },
        )

    def injected(*args: object, **kwargs: object) -> dict[str, object]:
        kwargs.update(
            argument_completion=fake("argument"),
            audit_completion=fake("audit"),
            reconcile_completion=fake("reconcile"),
            adaptation_completion=lambda req: _hybrid_creative_output("adaptation", req),
            script_completion=lambda req: _hybrid_creative_output("chapter_script", req),
            direction_completion=lambda req: _hybrid_creative_output("chapter_direction", req),
            narration_producer=_hybrid_wav,
            token_counter=lambda _messages: 1000,
        )
        if constrained_json:
            for name in ("argument", "audit", "reconcile", "adaptation", "script", "direction"):
                kwargs[f"{name}_completion"] = synthetic_token_producer
        outcome = evaluate(*args, **kwargs)
        if kwargs.get("review_file") is not None:
            assert outcome["status"] == "TEST_DOUBLE_HYBRID_CHAPTER_TEXT_READY_UNREVIEWED"
            return {**outcome, "status": "CHAPTER_PREPRODUCTION_READY_UNREVIEWED"}
        return outcome

    monkeypatch.setattr(chapter, "evaluate_hybrid_chapter", injected)
    monkeypatch.setattr(chapter_host, "_release_models", lambda: None)
    report = _call(runner, manifest, "hybrid-brief")
    assert report["status"] == "PRIVATE_TWO_CHAPTER_HYBRID_CHECKPOINT"
    assert set(report["chapters"]) == {"1", "7"}
    assert all(
        record["status"] == "AWAITING_HUMAN_CHAPTER_BEAT_REVIEW"
        for record in report["chapters"].values()
    )
    assert calls["argument"] == 2
    assert calls["reconcile"] == (4 if constrained_json else 2)
    assert calls["audit"] >= 2
    miner.assert_not_called()

    for number in (1, 7):
        block = inputs[f"chapter_{number}"]
        inventory = chapter_host._hybrid_output_manifest(
            runner.root,
            number,
            block["bundle_sha256"],
            block["scope_sha256"],
        )
        assert inventory["source_mode"] == "DIRECT_SOURCE_HYBRID"
        assert inventory["publish_eligible"] is False
        assert inventory["verified_artifact_identities"]["producer_identity_sha256"]
        kinds = {record["kind"] for record in inventory["files"]}
        assert "source_ledger" in kinds
        assert "text" in kinds
        assert "review" in kinds
        reconcile_artifacts = [
            row
            for row in inventory["files"]
            if "/hybrid_reconcile/" in row["relative_path"]
            and row["relative_path"].endswith("/validated.json")
        ]
        assert len(reconcile_artifacts) == (2 if constrained_json else 1)
        if constrained_json:
            final_identity = inventory["verified_artifact_identities"]["brief_identity"]
            stage_records = [
                json.loads((runner.root / row["relative_path"]).read_bytes())
                for row in reconcile_artifacts
            ]
            final = next(row for row in stage_records if row["artifact_identity"] == final_identity)
            assert final["provenance"] == "ACTUAL_CPU_QWEN"
            assert final["token_receipt"]["raw_sha256"] == final["raw_sha256"]
            (chunk,) = final["token_receipt"]["chunks"]
            assert chunk["attempts"] == 1
            assert chunk["token_receipt"]["raw_sha256"] != final["raw_sha256"]

    frozen = dict(calls)
    stale_members = None
    if constrained_json:
        with monkeypatch.context() as updated:
            updated.setattr(hybrid, "CONSTRAINED_AUDIT_CONTRACT", "future-audit-contract")
            blocked = _call(runner, manifest, "hybrid-resume")
            for outcome in blocked["chapters"].values():
                assert outcome["review_status"] == "RESUME_PREFLIGHT_BLOCKED"
                assert "existing human review cannot be reused" in outcome["reason"]
                assert (
                    outcome["next_action"] == "Run a fresh audit and obtain new human beat review."
                )
            assert (
                chapter_host.main(
                    [
                        "hybrid-resume",
                        "--artifact-root",
                        str(runner.root),
                        "--manifest",
                        str(manifest),
                        "--codespace-created-at",
                        (datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
                    ]
                )
                == 2
            )
            assert json.loads(capsys.readouterr().out)["chapters"] == blocked["chapters"]
            chapter_host.private_recovery_archive(runner.root)
            archive = runner.root / "book-candidates/private-host/chapter-recovery.tar"
            with tarfile.open(archive) as recovered:
                index = recovered.extractfile("private-recovery-manifest.json")
                assert index is not None
                listing = json.load(index)
                stale_members = {
                    name: recovered.extractfile(name).read() for name in recovered.getnames()
                }
            for inventory in listing["chapters"]:
                assert inventory["inventory_status"] == "INCOMPLETE"
                assert inventory["files"] == []
                assert "current audit contract" in inventory["reason"]
            assert calls == frozen
    awaiting_review = _call(runner, manifest, "hybrid-resume")
    assert all(
        outcome["review_status"] == "REVIEW_REQUIRED"
        for outcome in awaiting_review["chapters"].values()
    )
    assert calls == frozen, "resume without a semantic review must not call any producer"
    runtime["probe"] = "B"
    for number in (1, 7):
        block = inputs[f"chapter_{number}"]
        with pytest.raises(chapter_host.PrivateHostStop, match="producer/runtime"):
            chapter_host._hybrid_output_manifest(
                runner.root,
                number,
                block["bundle_sha256"],
                block["scope_sha256"],
            )
    blocked = _call(runner, manifest, "hybrid-resume")
    assert all(
        record["review_status"] == "RESUME_PREFLIGHT_BLOCKED"
        for record in blocked["chapters"].values()
    )
    assert calls == frozen
    miner.assert_not_called()

    # Explicit synthetic human review of both complete, independently frozen briefs.
    runtime["probe"] = "A"
    private = runner.root / "book-candidates"
    for number in (1, 7):
        packet_path = private / "private-host" / f"chapter-{number}-review-packet.json"
        packet = json.loads(packet_path.read_bytes())
        if constrained_json:
            assert packet["narrative_complete"] is False
            assert packet["hook_present"] is True
            assert packet["loop_present"] is True
            original_packet = packet_path.read_bytes()
            for change_units in (False, True):
                forged = copy.deepcopy(packet)
                if change_units:
                    forged["units"][0]["decision"]["reason"] = "A different review decision."
                else:
                    forged["grouping_fallback"] = not forged["grouping_fallback"]
                packet_path.write_bytes(evaluation._json_bytes(forged))
                try:
                    block = inputs[f"chapter_{number}"]
                    with pytest.raises(chapter_host.PrivateHostStop, match="review packet changed"):
                        chapter_host._hybrid_output_manifest(
                            runner.root, number, block["bundle_sha256"], block["scope_sha256"]
                        )
                finally:
                    packet_path.write_bytes(original_packet)
        else:
            assert hybrid.NARRATIVE_FLAGS.isdisjoint(packet)
            assert all("narrative_role" not in beat for beat in packet["beats"])
        approval = packet["review_template"]
        approval["reviewer"] = "Synthetic human (test fixture only)"
        for unit in approval["unit_decisions"]:
            unit.update(review="accept", reason="Inspected original synthetic unit and gap")
        for beat in approval["beat_decisions"]:
            beat.update(
                review="support_attested",
                reason="Synthetic meaning and qualification review",
            )
        review_path = private / "private-host" / f"chapter-{number}-synthetic-approval.json"
        evaluation._store(private, review_path, approval)
        inputs[f"chapter_{number}"]["review_file"] = str(review_path)
    manifest.write_bytes(evaluation._json_bytes(inputs))
    resumed = _call(runner, manifest, "hybrid-resume")
    assert all(
        chapter_result["status"] == "CHAPTER_PREPRODUCTION_READY_UNREVIEWED"
        for chapter_result in resumed["chapters"].values()
    )
    assert calls == frozen, "unchanged producer must reuse argument/audit/reconciliation"
    for number in (1, 7):
        block = inputs[f"chapter_{number}"]
        inventory = chapter_host._hybrid_output_manifest(
            runner.root,
            number,
            block["bundle_sha256"],
            block["scope_sha256"],
        )
        assert inventory["source_mode"] == "DIRECT_SOURCE_HYBRID"
        kinds = {file["kind"] for file in inventory["files"]}
        assert {"human_review", "final_result", "wav", "source_ledger", "text"} <= kinds
    recovery = chapter_host.recovery_report(runner.root)
    assert {
        chapter_result["recovery_state"] for chapter_result in recovery["chapters"].values()
    } == {"READY"}
    archive = chapter_host.private_recovery_archive(runner.root)
    assert archive["file_count"] >= 20
    assert archive["files_retrieved"] is False
    assert archive["host_cleanup_verified"] is False

    # ACTUAL OWNER CONSUMER: feed both fully host-produced hybrid chapter
    # archives (including synthetic WAV) through the Python verifier
    # embedded in the owner watchdog, not a surrogate manifest-only validator.
    owner_script = (
        Path(__file__).resolve().parents[1] / "scripts/private_chapter_external_supervisor.sh"
    )
    owner_shell = owner_script.read_text(encoding="utf-8")
    owner_verifier = owner_shell.split("if critical archive_verification python3 -c '\n", 1)[
        1
    ].split('\n\' "$session/recovery-created.json"', 1)[0]
    archive_path = private / "private-host/chapter-recovery.tar"
    with tarfile.open(archive_path, "r:") as recovered_tar:
        original_members = {
            member.name: recovered_tar.extractfile(member).read()
            for member in recovered_tar.getmembers()
        }

    def owner_accepts(payloads: dict[str, bytes]) -> tuple[int, dict[str, object] | None]:
        test_archive = tmp_path / "actual-hybrid-owner-verifier.tar"
        with tarfile.open(test_archive, "w") as output_tar:
            for name, payload in payloads.items():
                member = tarfile.TarInfo(name)
                member.size = len(payload)
                member.mode = 0o600
                output_tar.addfile(member, io.BytesIO(payload))
        receipt = {
            "schema": "clipper-private-chapter-recovery-created-v1",
            "archive_sha256": hashlib.sha256(test_archive.read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256(
                payloads["private-recovery-manifest.json"]
            ).hexdigest(),
        }
        receipt_path = tmp_path / "actual-hybrid-owner-receipt.json"
        report_path = tmp_path / "actual-hybrid-owner-result.json"
        status_path = tmp_path / "actual-hybrid-owner-safe.json"
        receipt_path.write_bytes(evaluation._json_bytes(receipt))
        report_path.unlink(missing_ok=True)
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                owner_verifier,
                str(receipt_path),
                str(test_archive),
                str(report_path),
                str(status_path),
            ],
            env={
                **os.environ,
                "PRIVATE_CHAPTER_ROOT": str(runner.root),
                "SUPERVISED_CODESPACE_ID": "12",
                "SUPERVISED_CREATED_AT": "2026-01-01T00:00:00Z",
            },
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return (
            process.returncode,
            json.loads(report_path.read_bytes()) if report_path.exists() else None,
        )

    if stale_members is not None:
        exit_code, stale_owner = owner_accepts(stale_members)
        assert exit_code == 0 and stale_owner is not None
        assert stale_owner["chapters"] == {"1": "INCOMPLETE", "7": "INCOMPLETE"}

    status, verified_owner = owner_accepts(original_members)
    assert status == 0, "owner must accept ACTUAL two-chapter hybrid host archive"
    assert verified_owner is not None
    assert verified_owner["chapters"] == {
        "1": "READY_OUTPUTS_VERIFIED",
        "7": "READY_OUTPUTS_VERIFIED",
    }
    assert verified_owner["output_scope"] == "COMPLETE"
    assert verified_owner["recovered_file_count"] == archive["file_count"]
    original_listing = json.loads(original_members["private-recovery-manifest.json"])
    for chapter_number in (1, 7):
        inventory = original_listing["chapters"][chapter_number == 7]
        assert inventory["chapter"] == chapter_number
        assert inventory["source_mode"] == "DIRECT_SOURCE_HYBRID"
        assert {"review_record", "human_review", "final_result", "wav", "source_ledger"} <= {
            item["kind"] for item in inventory["files"]
        }
        reports = [item for item in inventory["files"] if item["kind"] == "narration_report"]
        assert len(reports) == 1
        narration = json.loads(original_members[reports[0]["relative_path"]])
        assert narration["records"]
        for record in narration["records"]:
            wav_path = "book-candidates/" + record["wav_relative_path"]
            assert hashlib.sha256(original_members[wav_path]).hexdigest() == record["sha256"]

    def fully_rebind_metadata(changed: dict[str, bytes]) -> dict[str, bytes]:
        """Rehash hostile TAR/manifest/status/receipt, leaving semantic links untrusted."""
        listing = json.loads(changed["private-recovery-manifest.json"])
        safe = json.loads(changed["safe-recovery-status.json"])
        for row in listing["files"]:
            content = changed[row["relative_path"]]
            row["sha256"] = hashlib.sha256(content).hexdigest()
            row["bytes"] = len(content)
        for scope in listing["chapters"]:
            for row in scope["files"]:
                content = changed[row["relative_path"]]
                row["sha256"] = hashlib.sha256(content).hexdigest()
                row["bytes"] = len(content)
            manuscript = {k: v for k, v in scope.items() if k != "inventory_status"}
            safe["chapters"][str(scope["chapter"])]["output_manifest_sha256"] = hashlib.sha256(
                evaluation._json_bytes(manuscript)
            ).hexdigest()
        changed["safe-recovery-status.json"] = evaluation._json_bytes(safe)
        listing["runtime_status_sha256"] = hashlib.sha256(
            changed["safe-recovery-status.json"]
        ).hexdigest()
        changed["private-recovery-manifest.json"] = evaluation._json_bytes(listing)
        return changed

    if constrained_json:
        changed = dict(original_members)
        identity = original_listing["chapters"][0]["verified_artifact_identities"]["brief_identity"]
        validated_path = next(
            path
            for path, content in original_members.items()
            if "/hybrid_reconcile/" in path
            and path.endswith("/validated.json")
            and json.loads(content)["artifact_identity"] == identity
        )
        raw_path = validated_path.replace("/validated.json", "/raw-1.json")
        raw_envelope = json.loads(changed[raw_path])
        raw_envelope["raw"] = raw_envelope["raw"].replace("faithful paraphrase", "altered prose")
        changed[raw_path] = evaluation._json_bytes(raw_envelope)
        exit_code, rejected = owner_accepts(fully_rebind_metadata(changed))
        assert exit_code == 0 and rejected is not None
        assert rejected["output_scope"] == "PARTIAL"
        assert rejected["chapters"] == {
            "1": "INCOMPLETE",
            "7": "READY_OUTPUTS_VERIFIED",
        }

    missing = dict(original_members)
    missing.pop("book-candidates/private-host/chapter-1-brief-record.json")
    assert owner_accepts(missing)[0] != 0
    for attack in (
        "wrong_mode",
        "review_record",
        "source_ledger",
        "reconcile_ledger",
        "argument_payload",
        "audit_payload",
        "reconcile_payload",
        "adaptation_payload",
        "adaptation_payload_sha256",
        "adaptation_artifact_identity",
        "adaptation_rebound_payload_sha256",
        "chapter_script_payload",
        "chapter_direction_payload",
        "final_result",
        "human_review",
        *(("review_narrative",) if constrained_json else ()),
        "wav",
    ):
        forged = dict(original_members)
        listing = json.loads(forged["private-recovery-manifest.json"])
        if attack == "wrong_mode":
            listing["chapters"][0]["source_mode"] = "LEGACY_MINED_CHAPTER"
            forged["private-recovery-manifest.json"] = evaluation._json_bytes(listing)
        else:
            stage_attack = {
                "reconcile_ledger": "hybrid_reconcile",
                "argument_payload": "hybrid_argument",
                "audit_payload": "hybrid_audit",
                "reconcile_payload": "hybrid_reconcile",
                "adaptation_payload": "adaptation",
                "adaptation_payload_sha256": "adaptation",
                "adaptation_artifact_identity": "adaptation",
                "adaptation_rebound_payload_sha256": "adaptation",
                "chapter_script_payload": "chapter_script",
                "chapter_direction_payload": "chapter_direction",
            }.get(attack)
            kind = "text" if stage_attack else "review" if attack == "review_narrative" else attack
            item = next(
                row
                for row in listing["chapters"][0]["files"]
                if row["kind"] == kind
                and (
                    stage_attack is None
                    or (
                        row["relative_path"].startswith(f"book-candidates/{stage_attack}/")
                        and row["relative_path"].endswith("/validated.json")
                    )
                )
            )
            path = item["relative_path"]
            if attack == "wav":
                forged[path] += b"tampered-real-narration-reference"
            else:
                evidence = json.loads(forged[path])
                if attack == "review_narrative":
                    evidence["grouping_fallback"] = not evidence["grouping_fallback"]
                elif attack == "human_review":
                    evidence["review"]["reviewer"] = "Unauthorized archive-side editor"
                elif attack == "source_ledger":
                    evidence["identity"]["selected_bundle_sha256"] = "0" * 64
                elif attack == "reconcile_ledger":
                    evidence["payload"]["ledger_sha256"] = "0" * 64
                elif stage_attack is not None:
                    if attack == "adaptation_payload_sha256":
                        evidence["payload_sha256"] = "0" * 64
                    elif attack == "adaptation_artifact_identity":
                        evidence["artifact_identity"] = "0" * 64
                    else:
                        # Forge actual host-produced, originally validated
                        # chapter text while preserving its terminal identity.
                        evidence["payload"]["unauthorized_editorial_change"] = attack
                        if attack == "adaptation_rebound_payload_sha256":
                            # Even rehashing the inner payload is insufficient:
                            # exact _text_artifact_identity must also match
                            # the committed downstream final result.
                            evidence["payload_sha256"] = hashlib.sha256(
                                evaluation._json_bytes(evidence["payload"])
                            ).hexdigest()
                else:
                    evidence["producer_identity_sha256"] = "0" * 64
                forged[path] = evaluation._json_bytes(evidence)
        fully_rebind_metadata(forged)
        exit_code, rejected = owner_accepts(forged)
        # The verifier intentionally preserves the other independently
        # recoverable chapter: per-chapter INCOMPLETE with a PARTIAL report is
        # fail-closed, even when the outer TAR is checksum-valid (exit 0).
        assert exit_code == 0 and rejected is not None, attack
        assert rejected["chapters"] == {
            "1": "INCOMPLETE",
            # Synthetic WAV assets can be deduplicated between chapters.
            # Tampering a shared RIFF asset must invalidate BOTH consumers.
            "7": "INCOMPLETE" if attack == "wav" else "READY_OUTPUTS_VERIFIED",
        }, attack
        assert rejected["output_scope"] == "PARTIAL", attack
        assert rejected["retrieval_status"] == "VERIFIED_PRIVATE_ARCHIVE_PARTIAL"

    # Corrupted plan records must not become recoverable post-review phases,
    # even if a caller presents the historical valid stage identifiers.
    journal = private / "private-host" / "chapter-1-brief-record.json"
    journal_bytes = journal.read_bytes()
    for field in ("plan", "plan_fingerprint"):
        mutated = json.loads(journal_bytes)
        if field == "plan":
            mutated["plan"]["max_attempts_per_stage"] = True
        else:
            mutated["plan_fingerprint"] = "0" * 64
        try:
            journal.write_bytes(evaluation._json_bytes(mutated))
            with pytest.raises(chapter_host.PrivateHostStop, match="CPU plan"):
                chapter_host._hybrid_output_manifest(
                    runner.root,
                    1,
                    inputs["chapter_1"]["bundle_sha256"],
                    inputs["chapter_1"]["scope_sha256"],
                )
        finally:
            journal.write_bytes(journal_bytes)

    # Every original byte is restored after the intentionally corrupted private artifact.
    # Recovery must reject exact-source, producer, reviewer, raw, and WAV tampering.
    first = inputs["chapter_1"]

    def checked_inventory() -> dict[str, object]:
        return chapter_host._hybrid_output_manifest(
            runner.root, 1, first["bundle_sha256"], first["scope_sha256"]
        )

    def artifacts(kind: str, stage: str | None = None) -> list[Path]:
        matches = [
            file
            for file in checked_inventory()["files"]
            if file["kind"] == kind
            and (stage is None or f"/{stage}/" in file["relative_path"])
            and (stage is None or file["relative_path"].endswith("/raw-1.json"))
        ]
        if kind == "wav":
            assert matches, "at least one recorded synthetic WAV is required"
            matches = matches[:1]
        else:
            assert len(matches) == (
                2 if constrained_json and stage in {"hybrid_audit", "hybrid_reconcile"} else 1
            )
        return [runner.root / row["relative_path"] for row in matches]

    for kind, stage, field in (
        ("source_ledger", None, "ledger_sha256"),
        ("review_record", None, "producer_identity_sha256"),
        ("review", None, "producer_identity_sha256"),
        ("final_result", None, "producer_identity_sha256"),
        ("human_review", None, "review_sha256"),
        ("narration_report", None, "provenance"),
        ("wav", None, None),
        ("text", "hybrid_argument", "raw"),
        ("text", "hybrid_audit", "raw"),
        ("text", "hybrid_reconcile", "raw"),
        ("text", "adaptation", "raw"),
        ("text", "chapter_script", "raw"),
        ("text", "chapter_direction", "raw"),
    ):
        for path in artifacts(kind, stage):
            unchanged = path.read_bytes()
            try:
                if kind == "wav":
                    path.write_bytes(unchanged + b"synthetic-tamper")
                else:
                    forged = json.loads(unchanged)
                    forged[field] = (
                        "untrusted-test-text" if field in {"raw", "provenance"} else "0" * 64
                    )
                    path.write_bytes(evaluation._json_bytes(forged))
                with pytest.raises((chapter_host.PrivateHostStop, ValueError, OSError)):
                    chapter_host._hybrid_output_manifest(
                        runner.root,
                        1,
                        first["bundle_sha256"],
                        first["scope_sha256"],
                    )
            finally:
                path.write_bytes(unchanged)
    assert checked_inventory()["source_mode"] == "DIRECT_SOURCE_HYBRID"
    miner.assert_not_called()


def test_hybrid_producer_binding_reacts_to_tokenizer_template_and_generation_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = {
        "ledger_sha256": "a" * 64,
        "chapter_scope_sha256": "b" * 64,
        "selected_bundle_sha256": "c" * 64,
        "plan_fingerprint": "d" * 64,
        "model_producer": {"runtime": "synthetic"},
    }

    def bound() -> str:
        return hybrid.digest(hybrid.producer_identity(**identity))

    original = bound()
    with monkeypatch.context() as patch:
        patch.setattr(hybrid.constrained, "PINNED_TOKENIZER_SHA256", "0" * 64)
        assert bound() != original
    with monkeypatch.context() as patch:
        patch.setattr(hybrid, "CHAT_TEMPLATE_CONTRACT", "synthetic-new-template")
        assert bound() != original
    with monkeypatch.context() as patch:
        patch.setattr(
            hybrid.scripting,
            "QWEN_GENERATION_SETTINGS",
            {**hybrid.scripting.QWEN_GENERATION_SETTINGS, "temperature": 0.123},
        )
        assert bound() != original
    with monkeypatch.context() as patch:
        patch.setattr(hybrid.scripting, "SCRIPT_REVISION", "synthetic-new-revision")
        assert bound() != original


@pytest.mark.parametrize(
    "case",
    (
        "empty",
        "overcap",
        "duplicate_id",
        "bad_text",
        "wrong_hash",
        "unknown_kind",
        "gap_claims_text",
        "missing_order",
        "oversize_ledger",
    ),
)
def test_hybrid_source_ledger_rejects_forged_metadata_and_unbounded_input(
    case: str,
) -> None:
    units, gaps, original_order = _original(3)
    if case == "empty":
        units, gaps, original_order = [], [], []
    elif case == "overcap":
        units, gaps, original_order = _original(129)
    elif case == "duplicate_id":
        units[1]["source_id"] = units[0]["source_id"]
    elif case == "bad_text":
        units[0]["text"] = None
    elif case == "wrong_hash":
        units[0]["text"] = "changed without digest"
    elif case == "unknown_kind":
        units[0]["kind"] = "UNSUPPORTED"
    elif case == "gap_claims_text":
        gaps[0]["text"] = "invented original"
    elif case == "missing_order":
        original_order.pop()
    elif case == "oversize_ledger":
        units[0]["text"] = "x" * hybrid.MAX_SOURCE_BYTES
        units[0]["text_sha256"] = hashlib.sha256(units[0]["text"].encode()).hexdigest()
    with pytest.raises(hybrid.HybridStop):
        hybrid.freeze(units, gaps, original_order, {"chapter": 1})


@pytest.mark.parametrize(
    "case",
    ("bad_schema", "empty_units", "wrong_recomputed_order", "bad_identity"),
)
def test_hybrid_replay_fails_even_with_canonical_attacker_rehash(case: str) -> None:
    forged = copy.deepcopy(_ledger(3))
    if case == "bad_schema":
        forged["schema"] = "synthetic-other-schema"
    elif case == "empty_units":
        forged["entries"] = []
    elif case == "wrong_recomputed_order":
        forged["entries"][0]["order"] = 2
    elif case == "bad_identity":
        forged["identity"] = None
    forged["ledger_sha256"] = hybrid.digest(
        {key: value for key, value in forged.items() if key != "ledger_sha256"}
    )
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_ledger(forged)


@pytest.mark.parametrize(
    "case",
    ("no_hybrid_key", "invalid_hybrid_key", "mismatched_stage_contract"),
)
def test_stage_rejects_unbound_hybrid_attempt_before_any_generator(
    tmp_path: Path,
    case: str,
) -> None:
    callback = Mock(side_effect=AssertionError("no generator may be called"))
    args: dict[str, object] = {
        "prepared_request": {"max_new_tokens": 4096},
        "contract_version": "clipper-hybrid-argument-v1",
        "hybrid_request_identity": "a" * 64,
        "safe_context_tokens": hybrid.SAFE_CONTEXT_TOKENS,
    }
    if case == "no_hybrid_key":
        args.pop("hybrid_request_identity")
    elif case == "invalid_hybrid_key":
        args["hybrid_request_identity"] = "not-a-sha"
    else:
        args.pop("contract_version")
    with pytest.raises(chapter.ChapterStop, match="hybrid"):
        chapter._stage(
            tmp_path / "book-candidates",
            "hybrid_argument",
            {},
            chapter.ChapterPlan(),
            lambda raw: raw,
            callback,
            **args,
        )
    callback.assert_not_called()


@pytest.mark.parametrize("case", ("reject_unit", "missing_beat", "reject_beat"))
def test_human_semantic_review_rejects_omission_or_unattested_meaning(
    case: str,
) -> None:
    ledger = _ledger(25)
    brief = hybrid.reconcile(
        _reconciliation(ledger), ledger, _argument(ledger), _audit_outputs(ledger)
    )
    review = {
        "schema": hybrid.REVIEW_SCHEMA,
        "brief_sha256": brief["brief_sha256"],
        "reviewer": "Synthetic semantic reviewer",
        "unit_decisions": [
            {"id": unit["id"], "review": "accept", "reason": "Read complete original"}
            for unit in ledger["entries"]
        ],
        "beat_decisions": [
            {
                "beat_id": beat["beat_id"],
                "review": "support_attested",
                "reason": "Compared meaning, contradiction and qualification",
            }
            for beat in brief["beats"]
        ],
    }
    if case == "reject_unit":
        review["unit_decisions"][0]["review"] = "reject"
    elif case == "missing_beat":
        review["beat_decisions"].pop()
    else:
        review["beat_decisions"][0]["review"] = "reject"
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_human_review(review, brief, ledger)


@pytest.mark.parametrize(
    "case",
    (
        "missing_argument",
        "missing_audit",
        "amend_same_decision",
        "amend_no_evidence",
        "unknown_resolution",
        "no_beats",
        "wrong_beat_id",
        "bad_beat_qualification",
        "empty_beat_evidence",
        "single_beat",
        "missing_source_link",
    ),
)
def test_reconciliation_refuses_nonexistent_decisions_and_broken_grounding(
    case: str,
) -> None:
    ledger = _ledger(25)
    audits = _audit_outputs(ledger)
    argument: object = _argument(ledger)
    raw = _reconciliation(ledger)
    if case == "missing_argument":
        argument = None
    elif case == "missing_audit":
        audits.pop()
    elif case.startswith("amend_"):
        raw["amendments"] = [
            {
                "id": "s0001",
                "from": "keep",
                "to": "keep" if case == "amend_same_decision" else "omit",
                "reason": "Human must assess a grounded editorial change",
                "evidence": []
                if case == "amend_no_evidence"
                else [{"id": "s0001", "start": 0, "end": 10, "role": "ASSERTION"}],
            }
        ]
    elif case == "unknown_resolution":
        raw["resolutions"] = [
            {
                "id": "a001-d01",
                "resolution": "qualified",
                "reason": "No matching local disagreement exists",
                "evidence": [{"id": "s0001", "start": 0, "end": 10, "role": "ASSERTION"}],
            }
        ]
    elif case == "no_beats":
        raw["beats"] = []
    elif case == "wrong_beat_id":
        raw["beats"][0]["beat_id"] = "invented"
    elif case == "bad_beat_qualification":
        raw["beats"][0]["qualification"] = None
    elif case == "empty_beat_evidence":
        raw["beats"][0]["spans"] = []
    elif case == "single_beat":
        raw["beats"] = [raw["beats"][0]]
    else:
        raw["beats"][0]["spans"].pop(0)
    with pytest.raises(hybrid.HybridStop):
        hybrid.reconcile(raw, ledger, argument, audits)


@pytest.mark.parametrize(
    "case",
    (
        "malformed_core",
        "wrong_audit_identity",
        "outside_core",
        "wrong_disagreement_id",
        "unsupported_disagreement",
        "empty_argument_links",
    ),
)
def test_audits_refuse_unlinked_qualifications_and_invalid_core(
    case: str,
) -> None:
    ledger = _ledger(25)
    window = copy.deepcopy(hybrid.audit_windows(ledger)[0])
    audit = copy.deepcopy(_audit_outputs(ledger)[0])
    if case == "malformed_core":
        window["core_ids"] = None
    elif case == "wrong_audit_identity":
        audit["audit_id"] = "a999"
    elif case == "outside_core":
        audit["decisions"][0]["evidence"][0]["id"] = "s0013"
    elif case.startswith("wrong_disagreement") or case == "unsupported_disagreement":
        audit["disagreements"] = [
            {
                "id": "wrong" if case == "wrong_disagreement_id" else "a001-d01",
                "issue": "A contrary case must qualify the main claim",
                "proposed_change": "Change the interpretation before final synthesis",
                "evidence": []
                if case == "unsupported_disagreement"
                else [{"id": "s0001", "start": 0, "end": 10, "role": "COUNTEREXAMPLE"}],
            }
        ]
    elif case == "empty_argument_links":
        argument = _argument(ledger)
        argument["source_links"] = []
        with pytest.raises(hybrid.HybridStop, match="no source-linked"):
            hybrid.validate_argument(argument, ledger)
        return
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(audit, ledger, window)


def test_invalid_creative_replies_still_fail_despite_source_span_metadata() -> None:
    ledger = _ledger(25)
    brief = hybrid.reconcile(
        _reconciliation(ledger), ledger, _argument(ledger), _audit_outputs(ledger)
    )
    plan = chapter.ChapterPlan()
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_adaptation({}, brief, plan)
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_adaptation({}, {"beats": []}, plan)
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_script({}, {"beats": []}, brief, plan)


@pytest.mark.parametrize(
    "case",
    (
        "wrong_stage",
        "low_output",
        "high_output",
        "missing_producer",
        "zero_tokens",
        "noninteger_tokens",
        "over_context",
        "oversize_request",
    ),
)
def test_hybrid_real_request_preflight_refuses_bad_context_and_contract(
    case: str,
) -> None:
    stage = "argument"
    output_tokens = 4096
    producer = {"runtime": "synthetic"}
    payload: dict[str, object] = {"original_source": [["s0001", "text", "source"]]}
    count: object = 1200
    if case == "wrong_stage":
        stage = "unknown"
    elif case == "low_output":
        output_tokens = 900
    elif case == "high_output":
        output_tokens = 16385
    elif case == "missing_producer":
        producer = {}
    elif case == "zero_tokens":
        count = 0
    elif case == "noninteger_tokens":
        count = True
    elif case == "over_context":
        count = 32000
    elif case == "oversize_request":
        payload = {"exact_original_source": "x" * hybrid.MAX_REQUEST_BYTES}
    with pytest.raises(hybrid.HybridStop):
        hybrid.request(
            stage,
            payload,
            output_tokens=output_tokens,
            token_count=lambda _messages: count,
            producer_identity=producer,
        )


def test_hybrid_window_finite_output_call_cap_is_not_silently_reduced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _ledger(45)
    monkeypatch.setattr(hybrid, "MAX_CORE_UNITS", 1)
    with pytest.raises(hybrid.HybridStop, match="audit count"):
        hybrid.audit_windows(ledger)


@pytest.mark.parametrize(
    "case",
    (
        "bad_question",
        "bad_links",
        "unknown_source",
        "negative_offset",
        "boolean_offset",
        "end_after_source",
        "invalid_role",
        "invalid_quote_range",
    ),
)
def test_argument_original_spans_reject_forged_unicode_and_source_boundaries(
    case: str,
) -> None:
    ledger = _ledger(25)
    argument = _argument(ledger)
    if case == "bad_question":
        argument["questions"] = [None]
    elif case == "bad_links":
        argument["source_links"] = "not-a-list"
    else:
        link = argument["source_links"][0]
        if case == "unknown_source":
            link["id"] = "s9999"
        elif case == "negative_offset":
            link["start"] = -1
        elif case == "boolean_offset":
            link["start"] = True
        elif case == "end_after_source":
            link["end"] = 99999
        elif case == "invalid_role":
            link["role"] = "INVENTED_AUTHOR_ACCOUNT"
        elif case == "invalid_quote_range":
            link["start"] = link["end"]
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_argument(argument, ledger)


@pytest.mark.parametrize(
    "case",
    (
        "wrong_core",
        "unknown_core_id",
        "missing_decision",
        "duplicated_decision",
        "bad_decision",
        "nontext_reason",
        "oversize_reason",
        "evidence_in_halo",
        "bad_disagreement_change",
        "bad_disagreement_evidence",
    ),
)
def test_hybrid_local_audit_requires_complete_core_grounding(
    case: str,
) -> None:
    ledger = _ledger(25)
    windows = hybrid.audit_windows(ledger)
    window = windows[0]
    raw = copy.deepcopy(_audit_outputs(ledger)[0])
    if case == "wrong_core":
        raw["core_ids"] = list(reversed(raw["core_ids"]))
    elif case == "unknown_core_id":
        raw["decisions"][0]["id"] = "s9999"
    elif case == "missing_decision":
        raw["decisions"].pop()
    elif case == "duplicated_decision":
        raw["decisions"][1]["id"] = raw["decisions"][0]["id"]
    elif case == "bad_decision":
        raw["decisions"][0]["decision"] = "silently_omit"
    elif case == "nontext_reason":
        raw["decisions"][0]["reason"] = None
    elif case == "oversize_reason":
        raw["decisions"][0]["reason"] = "x" * 801
    elif case == "evidence_in_halo":
        raw["decisions"][0]["evidence"][0]["id"] = "s0013"
    else:
        raw["disagreements"] = [
            {
                "id": "a001-d01",
                "issue": "Reconsider contrary text",
                "proposed_change": None
                if case == "bad_disagreement_change"
                else "Qualify the argument",
                "evidence": []
                if case == "bad_disagreement_evidence"
                else [{"id": "s0001", "start": 0, "end": 10, "role": "ASSERTION"}],
            }
        ]
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(raw, ledger, window)


@pytest.mark.parametrize(
    "case",
    (
        "duplicate_amendment",
        "gap_amendment",
        "unknown_amendment",
        "bad_amendment_reason",
        "duplicate_resolution",
        "invalid_resolution",
        "resolution_without_evidence",
        "beat_without_source",
        "beat_bad_essential",
        "beat_bad_causality",
    ),
)
def test_hybrid_reconciliation_rejects_unjustified_global_rewrites(
    case: str,
) -> None:
    ledger = _ledger(25)
    audits = _audit_outputs(ledger)
    response = _reconciliation(ledger)
    amendment = {
        "id": "s0001",
        "from": "keep",
        "to": "omit",
        "reason": "Explicit revision from a source-supported counterexample",
        "evidence": [{"id": "s0002", "start": 0, "end": 10, "role": "COUNTEREXAMPLE"}],
    }
    resolution = {
        "id": "a001-d01",
        "resolution": "qualified",
        "reason": "Bounded argument after contradictory source review",
        "evidence": [{"id": "s0002", "start": 0, "end": 10, "role": "COUNTEREXAMPLE"}],
    }
    if case == "duplicate_amendment":
        response["amendments"] = [amendment, copy.deepcopy(amendment)]
    elif case == "gap_amendment":
        response["amendments"] = [{**amendment, "id": "s0026", "from": "omit", "to": "keep"}]
    elif case == "unknown_amendment":
        response["amendments"] = [{**amendment, "id": "s9999"}]
    elif case == "bad_amendment_reason":
        response["amendments"] = [{**amendment, "reason": None}]
    elif case == "duplicate_resolution":
        audits[0]["disagreements"] = [
            {
                "id": resolution["id"],
                "issue": "Main argument needs qualification",
                "proposed_change": "Revise scope",
                "evidence": resolution["evidence"],
            }
        ]
        response["resolutions"] = [resolution, copy.deepcopy(resolution)]
    elif case == "invalid_resolution":
        audits[0]["disagreements"] = [
            {
                "id": resolution["id"],
                "issue": "Main argument needs qualification",
                "proposed_change": "Revise scope",
                "evidence": resolution["evidence"],
            }
        ]
        response["resolutions"] = [{**resolution, "resolution": "unresolved"}]
    elif case == "resolution_without_evidence":
        audits[0]["disagreements"] = [
            {
                "id": resolution["id"],
                "issue": "Main argument needs qualification",
                "proposed_change": "Revise scope",
                "evidence": resolution["evidence"],
            }
        ]
        response["resolutions"] = [{**resolution, "evidence": []}]
    elif case == "beat_without_source":
        response["beats"][0]["spans"][0]["id"] = "s9999"
    elif case == "beat_bad_essential":
        response["beats"][0]["essential"] = 1
    else:
        response["beats"][0]["causal_link"] = ""
    with pytest.raises(hybrid.HybridStop):
        hybrid.reconcile(response, ledger, _argument(ledger), audits)


def test_review_packets_reject_rehashed_but_semantically_mismatched_brief() -> None:
    ledger = _ledger(25)
    brief = hybrid.reconcile(
        _reconciliation(ledger), ledger, _argument(ledger), _audit_outputs(ledger)
    )
    brief["argument"] = "Test-only altered interpretation."
    with pytest.raises(hybrid.HybridStop, match="immutable source"):
        hybrid.human_review_packet(brief, ledger)


@pytest.mark.parametrize(
    "case", ("duplicate_unit", "missing_unit", "duplicate_beat", "missing_beat", "no_reason")
)
def test_human_attestation_refuses_partial_editorial_signoff(case: str) -> None:
    ledger = _ledger(25)
    brief = hybrid.reconcile(
        _reconciliation(ledger), ledger, _argument(ledger), _audit_outputs(ledger)
    )
    review = {
        "schema": hybrid.REVIEW_SCHEMA,
        "brief_sha256": brief["brief_sha256"],
        "reviewer": "Synthetic editor",
        "unit_decisions": [
            {"id": unit["id"], "review": "accept", "reason": "Original unit checked"}
            for unit in ledger["entries"]
        ],
        "beat_decisions": [
            {
                "beat_id": beat["beat_id"],
                "review": "support_attested",
                "reason": "Qualification and logical meaning checked",
            }
            for beat in brief["beats"]
        ],
    }
    if case == "duplicate_unit":
        review["unit_decisions"][0]["id"] = review["unit_decisions"][1]["id"]
    elif case == "missing_unit":
        review["unit_decisions"].pop()
    elif case == "duplicate_beat":
        review["beat_decisions"][0]["beat_id"] = review["beat_decisions"][1]["beat_id"]
    elif case == "missing_beat":
        review["beat_decisions"].pop()
    elif case == "no_reason":
        review["beat_decisions"][0]["reason"] = ""
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_human_review(review, brief, ledger)


def test_interrupted_hybrid_host_has_no_review_and_cannot_duplicate_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, manifest, settings = _private_setup(tmp_path, monkeypatch)
    _locked(runner, manifest, settings)
    called = Mock(side_effect=AssertionError("interrupted reconciliation cannot repeat"))
    miner = Mock(side_effect=AssertionError("direct source cannot mine"))
    monkeypatch.setattr(chapter, "evaluate_hybrid_chapter", called)
    monkeypatch.setattr(BookOrchestrator, "mine_candidate", miner)
    monkeypatch.setattr(chapter_host, "_release_models", lambda: None)
    for number in (1, 7):
        block = settings[f"chapter_{number}"]
        chapter_host._phase(
            runner, number, block["bundle_sha256"], block["scope_sha256"], "NOT_STARTED"
        )
        chapter_host._phase(
            runner,
            number,
            block["bundle_sha256"],
            block["scope_sha256"],
            "HYBRID_BRIEF_IN_FLIGHT",
            {"claim_owner": "a" * 32, "chapter_mode": "DIRECT_SOURCE_HYBRID"},
        )
    result = _call(runner, manifest, "hybrid-brief")
    assert {chapter_result["status"] for chapter_result in result["chapters"].values()} == {
        "INTERRUPTED_DURING_HYBRID_RECONCILIATION"
    }
    for number in (1, 7):
        block = settings[f"chapter_{number}"]
        inventory = chapter_host._hybrid_output_manifest(
            runner.root, number, block["bundle_sha256"], block["scope_sha256"]
        )
        assert inventory["inflight_inventory"] == "UNATTESTED_FAIL_CLOSED"
        assert inventory["files"] == []
        assert inventory["verified_artifact_identities"] == {}
    state = chapter_host.recovery_report(runner.root)
    assert {item["recovery_state"] for item in state["chapters"].values()} == {"IN_FLIGHT"}
    called.assert_not_called()
    miner.assert_not_called()


@pytest.mark.parametrize(
    "case",
    (
        "invalid_plan",
        "source_overcap",
        "source_freeze_failure",
        "tampered_ledger",
        "missing_test_tokenizer",
        "context_overflow",
    ),
)
def test_original_hybrid_source_and_context_fail_before_any_producer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    runner, selected, section = _selected_hybrid_source(tmp_path)
    producer = Mock(side_effect=AssertionError("model-free preflight must reject"))
    if case == "invalid_plan":
        with pytest.raises(chapter.ChapterStop, match="validated ChapterPlan"):
            chapter.evaluate_hybrid_chapter(runner, selected, section, plan=object())
    elif case == "source_overcap":
        monkeypatch.setattr(hybrid, "MAX_ENTRIES", 1)
        with pytest.raises(chapter.ChapterStop, match="finite original source cap"):
            chapter.evaluate_hybrid_chapter(runner, selected, section)
    elif case == "source_freeze_failure":
        monkeypatch.setattr(
            hybrid,
            "freeze",
            Mock(side_effect=hybrid.HybridStop("synthetic source schema rejected")),
        )
        with pytest.raises(chapter.ChapterStop, match="preflight refused"):
            chapter.evaluate_hybrid_chapter(runner, selected, section)
    elif case == "tampered_ledger":
        chapter.evaluate_hybrid_chapter(runner, selected, section)
        ledger_file = next(
            (runner.root / "book-candidates" / "chapter-evaluations").glob("*/source-ledger.json")
        )
        ledger_file.write_bytes(ledger_file.read_bytes() + b" ")
        with pytest.raises(chapter.ChapterStop, match="source ledger changed"):
            chapter.evaluate_hybrid_chapter(runner, selected, section)
    elif case == "missing_test_tokenizer":
        with pytest.raises(chapter.ChapterStop, match="tokenizer counter"):
            chapter.evaluate_hybrid_chapter(
                runner,
                selected,
                section,
                plan=chapter.ChapterPlan(brief_cpu=True),
                argument_completion=producer,
            )
    else:
        with pytest.raises(chapter.ChapterStop, match="token request preflight refused"):
            chapter.evaluate_hybrid_chapter(
                runner,
                selected,
                section,
                plan=chapter.ChapterPlan(brief_cpu=True),
                argument_completion=producer,
                token_counter=lambda _messages: 32768,
            )
    producer.assert_not_called()


def test_private_hybrid_review_packet_rejects_stale_source_and_brief(
    tmp_path: Path,
) -> None:
    runner, selected, section = _selected_hybrid_source(tmp_path)
    args = {
        "plan": chapter.ChapterPlan(brief_cpu=True),
        "argument_completion": lambda req: _injected_hybrid_response("argument", req),
        "audit_completion": lambda req: _injected_hybrid_response("audit", req),
        "reconcile_completion": lambda req: _injected_hybrid_response("reconcile", req),
        "token_counter": lambda _messages: 1200,
    }
    valid = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    assert valid["status"] == "AWAITING_HUMAN_CHAPTER_BEAT_REVIEW"
    chapter_host._hybrid_review_packet(runner, 1, valid)
    packet = runner.root / "book-candidates" / "private-host" / "chapter-1-review-packet.json"
    assert packet.is_file()
    for field, invalid, expected in (
        ("chapter_scope_identity", "not-a-digest", "scope identity"),
        ("source_ledger_sha256", "0" * 64, "source ledger changed"),
        ("brief_identity", "0" * 64, "brief absent or ambiguous"),
    ):
        forged = {**valid, field: invalid}
        with pytest.raises(chapter_host.PrivateHostStop, match=expected):
            chapter_host._hybrid_review_packet(runner, 1, forged)
        assert packet.is_file()
    validated = next(
        (runner.root / "book-candidates" / "hybrid_reconcile").glob("*/validated.json")
    )
    saved = validated.read_bytes()
    envelope = json.loads(saved)
    envelope["payload"] = None
    try:
        validated.write_bytes(evaluation._json_bytes(envelope))
        with pytest.raises(chapter_host.PrivateHostStop, match="payload missing"):
            chapter_host._hybrid_review_packet(runner, 1, valid)
    finally:
        validated.write_bytes(saved)

    envelope = json.loads(saved)
    envelope["payload"]["ledger_sha256"] = "0" * 64
    try:
        validated.write_bytes(evaluation._json_bytes(envelope))
        with pytest.raises(chapter_host.PrivateHostStop, match="detached from source ledger"):
            chapter_host._hybrid_review_packet(runner, 1, valid)
    finally:
        validated.write_bytes(saved)

    ledger_path = (
        runner.root
        / "book-candidates"
        / "chapter-evaluations"
        / valid["chapter_scope_identity"]
        / "source-ledger.json"
    )
    original_ledger = ledger_path.read_bytes()
    malformed_ledger = evaluation._json_bytes([])
    try:
        ledger_path.write_bytes(malformed_ledger)
        bound_claim = {
            **valid,
            "source_ledger_sha256": hashlib.sha256(malformed_ledger).hexdigest(),
        }
        with pytest.raises(chapter_host.PrivateHostStop, match="source ledger malformed"):
            chapter_host._hybrid_review_packet(runner, 1, bound_claim)
    finally:
        ledger_path.write_bytes(original_ledger)

    stage_root = runner.root / "book-candidates" / "hybrid_reconcile"
    overflow = [
        stage_root / f"synthetic-untrusted-extra-reconcile-{index:03d}" for index in range(128)
    ]
    try:
        for directory in overflow:
            directory.mkdir()
            (directory / "validated.json").write_bytes(b"{}\n")
        with pytest.raises(chapter_host.PrivateHostStop, match="inventory exceeds finite bound"):
            chapter_host._hybrid_review_packet(runner, 1, valid)
    finally:
        for directory in overflow:
            (directory / "validated.json").unlink(missing_ok=True)
            directory.rmdir()
    chapter_host._hybrid_review_packet(runner, 1, valid)


@pytest.mark.parametrize(
    ("adaptation_cpu", "script_cpu", "direction_cpu", "kokoro_cpu", "status"),
    (
        (True, False, False, False, "AWAITING_EXPLICIT_CPU_CHAPTER_SCRIPT"),
        (True, True, False, False, "AWAITING_EXPLICIT_CPU_CHAPTER_DIRECTION"),
        (True, True, False, True, "AWAITING_EXPLICIT_CPU_CHAPTER_DIRECTION"),
        (True, True, True, False, "TEST_DOUBLE_HYBRID_CHAPTER_TEXT_READY_UNREVIEWED"),
    ),
)
def test_source_preserving_hybrid_stage_stops_at_explicit_cpu_permissions(
    tmp_path: Path,
    adaptation_cpu: bool,
    script_cpu: bool,
    direction_cpu: bool,
    kokoro_cpu: bool,
    status: str,
) -> None:
    runner, selected, section = _selected_hybrid_source(tmp_path)
    limits = chapter.ChapterPlan(
        brief_cpu=True,
        adaptation_cpu=adaptation_cpu,
        script_cpu=script_cpu,
        direction_cpu=direction_cpu,
        kokoro_cpu=kokoro_cpu,
    )
    args = {
        "plan": limits,
        "argument_completion": lambda req: _injected_hybrid_response("argument", req),
        "audit_completion": lambda req: _injected_hybrid_response("audit", req),
        "reconcile_completion": lambda req: _injected_hybrid_response("reconcile", req),
        "adaptation_completion": lambda req: _hybrid_creative_output("adaptation", req),
        "script_completion": lambda req: _hybrid_creative_output("chapter_script", req),
        "direction_completion": lambda req: _hybrid_creative_output("chapter_direction", req),
        "narration_producer": _hybrid_wav,
        "token_counter": lambda _messages: 1200,
    }
    pending = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    root = runner.root / "book-candidates"
    ledger = json.loads(
        next((root / "chapter-evaluations").glob("*/source-ledger.json")).read_bytes()
    )
    stage_file = next((root / "hybrid_reconcile").glob("*/validated.json"))
    brief = json.loads(stage_file.read_bytes())["payload"]
    reviewed = {
        "schema": hybrid.REVIEW_SCHEMA,
        "brief_sha256": brief["brief_sha256"],
        "brief_artifact_identity": pending["brief_identity"],
        "reviewer": "Synthetic controlled phase reviewer",
        "unit_decisions": [
            {"id": unit["id"], "review": "accept", "reason": "Original reviewed in fixture"}
            for unit in ledger["entries"]
        ],
        "beat_decisions": [
            {
                "beat_id": beat["beat_id"],
                "review": "support_attested",
                "reason": "Original meaning and qualifications checked",
            }
            for beat in brief["beats"]
        ],
    }
    review_file = tmp_path / "synthetic-phase-review.json"
    review_file.write_bytes(evaluation._json_bytes(reviewed))
    resumed = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        review_file=review_file,
        expected_brief_identity=pending["brief_identity"],
        **args,
    )
    assert resumed["status"] == status
    assert resumed["publish_eligible"] is False
    if not kokoro_cpu:
        assert "narration_report_identity" not in resumed or (
            resumed["narration_report_identity"] is None
        )
    else:
        assert resumed["narration_report_identity"]


def test_hybrid_resume_callback_requires_exact_brief_claim(
    tmp_path: Path,
) -> None:
    runner, selected, section = _selected_hybrid_source(tmp_path)
    args = {
        "plan": chapter.ChapterPlan(brief_cpu=True),
        "argument_completion": lambda req: _injected_hybrid_response("argument", req),
        "audit_completion": lambda req: _injected_hybrid_response("audit", req),
        "reconcile_completion": lambda req: _injected_hybrid_response("reconcile", req),
        "token_counter": lambda _messages: 1200,
    }
    pending = chapter.evaluate_hybrid_chapter(runner, selected, section, **args)
    root = runner.root / "book-candidates"
    ledger = json.loads(
        next((root / "chapter-evaluations").glob("*/source-ledger.json")).read_bytes()
    )
    brief = json.loads(next((root / "hybrid_reconcile").glob("*/validated.json")).read_bytes())[
        "payload"
    ]
    reviewed = {
        "schema": hybrid.REVIEW_SCHEMA,
        "brief_sha256": brief["brief_sha256"],
        "brief_artifact_identity": pending["brief_identity"],
        "reviewer": "Synthetic reviewer",
        "unit_decisions": [
            {"id": unit["id"], "review": "accept", "reason": "Read source"}
            for unit in ledger["entries"]
        ],
        "beat_decisions": [
            {
                "beat_id": beat["beat_id"],
                "review": "support_attested",
                "reason": "Read original meaning",
            }
            for beat in brief["beats"]
        ],
    }
    file = tmp_path / "synthetic-reviewed.json"
    file.write_bytes(evaluation._json_bytes(reviewed))
    callback = Mock(side_effect=AssertionError("no unbound phase claim"))
    with pytest.raises(chapter.ChapterStop, match="exact journaled brief"):
        chapter.evaluate_hybrid_chapter(
            runner,
            selected,
            section,
            review_file=file,
            on_resume_verified=callback,
            **args,
        )
    callback.assert_not_called()


def test_hybrid_host_rejects_partial_brief_and_never_retries_claimed_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, manifest, inputs = _private_setup(tmp_path, monkeypatch)
    _locked(runner, manifest, inputs)
    fake = Mock(return_value={"status": "UNREVIEWED_INCOMPLETE_SYNTHETIC_BRIEF"})
    miner = Mock(side_effect=AssertionError("direct source path never mines"))
    monkeypatch.setattr(chapter, "evaluate_hybrid_chapter", fake)
    monkeypatch.setattr(BookOrchestrator, "mine_candidate", miner)
    monkeypatch.setattr(chapter_host, "_release_models", lambda: None)

    stopped = _call(runner, manifest, "hybrid-brief")
    assert set(stopped["chapters"]) == {"1", "7"}
    assert all(
        result["status"] == "PRIVATE_CHAPTER_PHASE_STOPPED_REVIEW_PRIVATE_EVIDENCE"
        for result in stopped["chapters"].values()
    )
    assert fake.call_count == 2
    assert not list((runner.root / "book-candidates" / "private-host").glob("*brief-record.json"))
    for number in (1, 7):
        block = inputs[f"chapter_{number}"]
        phases = chapter_host._phase_records(
            runner.root, number, block["bundle_sha256"], block["scope_sha256"]
        )
        assert [item["phase"] for item in phases] == [
            "NOT_STARTED",
            "HYBRID_BRIEF_IN_FLIGHT",
            "STOPPED",
        ]
    replay = _call(runner, manifest, "hybrid-brief")
    assert replay["chapters"] == stopped["chapters"]
    assert fake.call_count == 2, "stopped irreversible attempts must never replay"
    miner.assert_not_called()


@pytest.mark.parametrize("case", ("disabled_plan", "invalid_mode", "scope_drift"))
def test_hybrid_private_host_finite_scope_preflight_precedes_any_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    runner, manifest, settings = _private_setup(tmp_path, monkeypatch)
    _locked(runner, manifest, settings)
    prepared = chapter_host._prepare(runner, settings)
    plan = chapter.ChapterPlan.from_manifest(settings["plan"])
    mode = "hybrid-brief"
    if case == "disabled_plan":
        plan = chapter.ChapterPlan()
    elif case == "invalid_mode":
        mode = "invalid-synthetic-hybrid-mode"
    else:
        prepared[0][1]["scope_sha256"] = "0" * 64
    no_producer = Mock(side_effect=AssertionError("preflight refuses before CPU"))
    monkeypatch.setattr(chapter, "evaluate_hybrid_chapter", no_producer)
    with pytest.raises(chapter_host.PrivateHostStop, match=r"plan|scope"):
        chapter_host._execute_hybrid(
            runner, prepared, plan, mode, runner.root, "unused-before-guard"
        )
    no_producer.assert_not_called()
    assert not list((runner.root / "book-candidates" / "private-host").glob("*phase-events"))


@pytest.mark.parametrize(
    "failure",
    ("mismatched_output_budget", "real_context_overflow", "missing_effective_identity"),
)
def test_hybrid_reserved_stage_rejects_invalid_output_before_any_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    callback = Mock(side_effect=AssertionError("no model call before bound preflight"))
    plan = chapter.ChapterPlan()
    request = {"max_new_tokens": plan.max_new_tokens}
    if failure == "mismatched_output_budget":
        request["max_new_tokens"] += 1
    else:
        if failure == "real_context_overflow":
            request["verified_input_encoding"] = {
                "input_token_ids_sha256": "c" * 64,
                "tokenizer_config_sha256": "d" * 64,
                "chat_template_sha256": "e" * 64,
                "tokenizer_json_sha256": "f" * 64,
            }
        monkeypatch.setattr(scripting, "_ORIGINAL_LOCAL_CHAPTER_COMPLETION", callback)
        monkeypatch.setattr(scripting, "_local_chapter_completion", callback)
        monkeypatch.setattr(
            scripting, "_chapter_context_tokens", lambda _request: hybrid.SAFE_CONTEXT_TOKENS
        )
    with pytest.raises(
        chapter.ChapterStop,
        match=r"reservation differs from plan|reserved output exceed safe context|requires a complete rendered-token identity",
    ):
        chapter._stage(
            tmp_path / "book-candidates",
            "hybrid_argument",
            {"synthetic": "exact original context preflight"},
            plan,
            lambda raw: raw,
            callback,
            prepared_request=request,
            contract_version="clipper-hybrid-argument-v1",
            safe_context_tokens=hybrid.SAFE_CONTEXT_TOKENS,
            hybrid_request_identity="a" * 64,
        )
    callback.assert_not_called()
    assert not list(tmp_path.rglob("started-*.json"))


@pytest.mark.parametrize(
    "case", ["wrong_source", "unsupported", "disabled_prefix", "disabled_late"]
)
def test_configured_hybrid_preflight_blocks_before_producer(tmp_path: Path, case: str) -> None:
    from clipper.books import pipeline_plan

    runner, selected, section = _selected_hybrid_source(tmp_path)
    config = pipeline_plan.template(selected.stem, "brief")
    if case == "wrong_source":
        config["source_sha256"] = "0" * 64
    elif case == "unsupported":
        config["targets"] = ["video"]
    elif case == "disabled_prefix":
        config["stages"]["argument"]["enabled"] = False
    else:
        config["stages"]["reconcile"]["enabled"] = False
    forbidden = Mock(side_effect=AssertionError("provider called before preflight"))
    with pytest.raises(chapter.ChapterStop):
        chapter.evaluate_hybrid_chapter(
            runner,
            selected,
            section,
            plan=chapter.ChapterPlan(brief_cpu=True),
            pipeline_config=config,
            argument_completion=forbidden,
            audit_completion=forbidden,
            reconcile_completion=forbidden,
            token_counter=lambda _: 1200,
        )
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    "fault",
    [
        "source_disabled",
        "mixed_script_only",
        "downstream_permission",
        "text_descriptor",
        "source_descriptor",
        "human_disabled",
        "missing_permission",
        "missing_callback",
        "mixed_origin",
        "review_without_identity",
        "identity_without_review",
        "brief_review",
    ],
)
def test_configured_execution_guard_matrix_no_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from clipper.books import pipeline_plan

    runner, selected, section = _selected_hybrid_source(tmp_path)
    config = pipeline_plan.template(selected.stem, "script")
    forbidden = Mock(side_effect=AssertionError("forbidden provider"))
    callbacks = {
        "argument_completion": forbidden,
        "audit_completion": forbidden,
        "reconcile_completion": forbidden,
        "adaptation_completion": forbidden,
        "script_completion": forbidden,
    }
    permissions = chapter.ChapterPlan(brief_cpu=True, adaptation_cpu=True, script_cpu=True)
    extra: dict[str, object] = {}
    if fault == "source_disabled":
        config["stages"]["source"]["enabled"] = False
    elif fault == "mixed_script_only":
        extra["script_only"] = True
    elif fault == "downstream_permission":
        permissions = chapter.ChapterPlan(direction_cpu=True)
    elif fault in {"text_descriptor", "source_descriptor"}:
        name = "source" if fault == "source_descriptor" else "argument"
        config["stages"][name]["input"] = {
            "schema": pipeline_plan.DESCRIPTOR_SCHEMA,
            "identity": pipeline_plan.stage_input_identity(
                name,
                pipeline_plan.registry()[name],
                selected.stem,
                config["stages"][name]["semantic"],
                (),
            ),
            "output_sha256": "a" * 64,
            "path": "input.json",
        }
    elif fault == "human_disabled":
        config["stages"]["human_review"]["enabled"] = False
    elif fault == "missing_permission":
        permissions = chapter.ChapterPlan()
    elif fault == "missing_callback":
        callbacks["script_completion"] = None
    elif fault == "mixed_origin":
        callbacks["audit_completion"] = scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
    elif fault == "review_without_identity":
        extra["review_file"] = tmp_path / "no-approval.json"
    elif fault == "identity_without_review":
        extra["expected_brief_identity"] = "a" * 64
    elif fault == "brief_review":
        config["targets"] = ["brief"]
        extra["review_file"] = tmp_path / "no-approval.json"
    with pytest.raises(chapter.ChapterStop):
        chapter.evaluate_hybrid_chapter(
            runner,
            selected,
            section,
            plan=permissions,
            pipeline_config=config,
            token_counter=lambda _: 1000,
            **callbacks,
            **extra,
        )
    forbidden.assert_not_called()
    assert not list(runner.root.rglob("started-*.json"))


def _real_argument_contract() -> dict[str, object]:
    """The placeholder values the producer prompt really sends (shared constants)."""
    return {
        "hypothesis": hybrid.HYPOTHESIS_PLACEHOLDER,
        "questions": [hybrid.QUESTION_PLACEHOLDER],
    }


def test_argument_rejects_request_template_echo_with_clear_error() -> None:
    ledger = _ledger(25)
    echoed = {
        "stage": "argument",
        "schema": hybrid.ARGUMENT_SCHEMA,
        "response_contract": _real_argument_contract(),
    }
    with pytest.raises(hybrid.HybridStop, match="echoed the request contract"):
        hybrid.validate_argument(echoed, ledger)


@pytest.mark.parametrize(
    "mutate",
    (
        lambda a: a.update(hypothesis=hybrid.HYPOTHESIS_PLACEHOLDER),
        lambda a: a.update(hypothesis=hybrid.HYPOTHESIS_PLACEHOLDER + " extra words"),
        lambda a: a.update(questions=[hybrid.QUESTION_PLACEHOLDER]),
        lambda a: a.update(questions=["Real question?", "<anything in angle brackets>"]),
    ),
)
def test_argument_rejects_contract_placeholders_in_answer_keys(mutate) -> None:
    ledger = _ledger(25)
    argument = _argument(ledger)
    mutate(argument)
    with pytest.raises(hybrid.HybridStop, match="placeholder"):
        hybrid.validate_argument(argument, ledger)


def test_argument_accepts_real_answer_and_prompt_uses_shared_placeholders() -> None:
    ledger = _ledger(25)
    assert hybrid.validate_argument(_argument(ledger), ledger)["hypothesis"]
    import inspect

    source = inspect.getsource(chapter)
    assert "chapter_hybrid.HYPOTHESIS_PLACEHOLDER" in source
    assert "chapter_hybrid.QUESTION_PLACEHOLDER" in source


def test_argument_prompt_contract_has_no_copyable_filled_example() -> None:
    import inspect

    source = inspect.getsource(chapter)
    assert '"source_links": [{"id": "s0001", "start": 0, "end": 10' not in source


@pytest.mark.parametrize(
    "prompt_tokens,expected", [(1200, 16_384), (20_000, 32_768 - 20_000 - 512)]
)
def test_configured_auto_output_budget_reaches_every_brief_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompt_tokens: int, expected: int
) -> None:
    from clipper.books import pipeline_plan

    runner, selected, section = _selected_hybrid_source(tmp_path)
    monkeypatch.setattr(
        BookOrchestrator, "mine_candidate", Mock(side_effect=AssertionError("no mining"))
    )
    config = pipeline_plan.template(selected.stem, "brief")
    for name in ("argument", "audits", "reconcile"):
        config["stages"][name]["semantic"]["max_new_tokens"] = "auto"
    seen: list[tuple[str, int]] = []

    def producer(kind: str):
        def run(req: dict[str, object]) -> str:
            seen.append((kind, int(req["max_new_tokens"])))  # type: ignore[call-overload]
            return _injected_hybrid_response(kind, req)

        return run

    waiting = chapter.evaluate_hybrid_chapter(
        runner,
        selected,
        section,
        plan=chapter.ChapterPlan(brief_cpu=True),
        pipeline_config=config,
        argument_completion=producer("argument"),
        audit_completion=producer("audit"),
        reconcile_completion=producer("reconcile"),
        token_counter=lambda _messages: prompt_tokens,
    )
    assert waiting["status"] == "BRIEF_READY_UNREVIEWED"
    assert {kind for kind, _ in seen} == {"argument", "audit", "reconcile"}
    assert {budget for _, budget in seen} == {expected}


_ARGUMENT_CONTRACT = {
    "hypothesis": hybrid.HYPOTHESIS_PLACEHOLDER,
    "questions": [hybrid.QUESTION_PLACEHOLDER],
    "source_links": [{"id": "<id>", "start": "<n>", "end": "<n>", "role": "<role>"}],
}


def _argument_request(contract: object = _ARGUMENT_CONTRACT) -> dict[str, object]:
    payload = {
        "schema": hybrid.ARGUMENT_SCHEMA,
        "original_source": hybrid.projection(hybrid.validate_ledger(_ledger())),
        "response_contract": contract,
    }
    request, _key, _count = hybrid.request(
        "argument",
        payload,
        output_tokens=4096,
        token_count=lambda _messages: 7968,
        producer_identity={"schema": "runtime-v1", "runtime": "CPU", "producer": "a" * 64},
    )
    return request


def test_hybrid_prompt_reads_the_source_first_and_the_task_last() -> None:
    request = _argument_request()
    system, user = (message["content"] for message in request["messages"])  # type: ignore[index]
    assert "argument step" in system
    assert "Stage:" not in system
    # The shape is prose after the source, not a JSON key a model can fill in.
    assert user.index("INPUT (JSON") < user.index("TASK:") < user.index("hypothesis")
    assert "top-level keys are exactly: hypothesis, questions, source_links" in user
    assert "Do not wrap it in another object" in user
    assert user.rstrip().endswith("Now write the JSON object.")
    assert "COUNTEREXAMPLE" in user and "Do not write character offsets" in user
    parsed = hybrid.input_payload(request["messages"])  # type: ignore[arg-type]
    assert "response_contract" not in parsed
    assert parsed["schema"] == hybrid.ARGUMENT_SCHEMA
    assert parsed["original_source"] == hybrid.projection(hybrid.validate_ledger(_ledger()))


def test_hybrid_prompt_states_a_prose_contract_for_creative_stages() -> None:
    request = _argument_request("Existing chapter adaptation JSON: throughline, beats.")
    user = request["messages"][1]["content"]  # type: ignore[index]
    assert "Required content: Existing chapter adaptation JSON: throughline, beats." in user


def test_wrapped_answer_in_the_contract_slot_is_still_rejected_as_an_echo() -> None:
    ledger = _ledger()
    wrapped = {"stage": "argument", "response_contract": dict(_ARGUMENT_CONTRACT)}
    with pytest.raises(hybrid.HybridStop, match="echoed the request contract"):
        hybrid.validate_argument(wrapped, ledger)


def test_input_payload_rejects_a_malformed_request() -> None:
    with pytest.raises(ValueError):
        hybrid.input_payload([{"role": "system", "content": "s"}, {"role": "user", "content": "x"}])


def _text_of(ledger: dict[str, object], sid: str) -> str:
    return next(e["text"] for e in hybrid.validate_ledger(ledger) if e["id"] == sid)


def test_argument_id_reference_resolves_whole_unit_in_code() -> None:
    ledger = _ledger(25)
    argument = _argument(ledger)
    argument["source_links"] = [{"id": "s0003", "role": "QUALIFICATION"}]
    result = hybrid.validate_argument(argument, ledger)
    text = _text_of(ledger, "s0003")
    assert result["source_links"] == [
        {"id": "s0003", "start": 0, "end": len(text), "role": "QUALIFICATION"}
    ]


def test_argument_quote_reference_resolves_offsets_from_exact_unique_text() -> None:
    ledger = _ledger(25)
    text = _text_of(ledger, "s0003")
    quote = text[2:9]
    assert text.count(quote) == 1
    argument = _argument(ledger)
    argument["source_links"] = [{"id": "s0003", "role": "COUNTEREXAMPLE", "quote": quote}]
    result = hybrid.validate_argument(argument, ledger)
    assert result["source_links"] == [
        {"id": "s0003", "start": 2, "end": 9, "role": "COUNTEREXAMPLE"}
    ]


@pytest.mark.parametrize("quote", ("", "not in the unit text at all", None, 7))
def test_argument_quote_reference_rejects_missing_empty_or_nonstring(quote: object) -> None:
    ledger = _ledger(25)
    argument = _argument(ledger)
    argument["source_links"] = [{"id": "s0003", "role": "ASSERTION", "quote": quote}]
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_argument(argument, ledger)


def test_argument_quote_reference_rejects_a_quote_that_occurs_twice() -> None:
    ledger = _ledger(25)
    text = _text_of(ledger, "s0003")
    repeated = next(char for char in text if text.count(char) > 1)
    argument = _argument(ledger)
    argument["source_links"] = [{"id": "s0003", "role": "ASSERTION", "quote": repeated}]
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_argument(argument, ledger)


@pytest.mark.parametrize(
    "link",
    (
        {"id": "s9999", "role": "ASSERTION"},
        {"id": "s0003", "role": "INVENTED"},
        {"id": "gap-unresolved", "role": "ASSERTION"},
        {"id": "s0003", "role": "ASSERTION", "start": 0},
        {"id": "s0003", "role": "ASSERTION", "extra": 1},
        {"id": "s0003"},
    ),
)
def test_argument_id_reference_rejects_unknown_gap_role_and_extra_fields(
    link: dict[str, object],
) -> None:
    ledger = _ledger(25)
    argument = _argument(ledger)
    argument["source_links"] = [link]
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_argument(argument, ledger)


def test_legacy_offset_links_still_validate_and_a_repeated_constant_span_is_rejected() -> None:
    ledger = _ledger(25)
    argument = _argument(ledger)
    assert hybrid.validate_argument(argument, ledger)["source_links"][0]["end"] == 13
    short = min(
        (e for e in hybrid.validate_ledger(ledger) if e["kind"] == "CANONICAL_WORK_UNIT"),
        key=lambda e: len(e["text"]),
    )
    argument["source_links"] = [
        {"id": short["id"], "start": 0, "end": len(short["text"]) + 50, "role": "ASSERTION"}
    ]
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_argument(argument, ledger)


def test_audit_and_reconcile_accept_id_references_and_store_canonical_offsets() -> None:
    ledger = _ledger(25)
    outputs = _audit_outputs(ledger)
    for output in outputs:
        for decision in output["decisions"]:
            decision["evidence"] = [
                {"id": e["id"], "role": e["role"]} for e in decision["evidence"]
            ]
    audits = [
        hybrid.validate_audit(output, ledger, window)
        for output, window in zip(outputs, hybrid.audit_windows(ledger), strict=True)
    ]
    kept = [d for a in audits for d in a["decisions"] if d["evidence"]]
    assert kept and all(
        set(span) == {"id", "start", "end", "role"} for d in kept for span in d["evidence"]
    )
    reconciliation = _reconciliation(ledger)
    for beat in reconciliation["beats"]:
        beat["spans"] = [{"id": s["id"], "role": s["role"]} for s in beat["spans"]]
    brief = hybrid.reconcile(reconciliation, ledger, _argument(ledger), audits)
    assert brief["beats"]


def test_hybrid_contracts_ask_for_ids_not_character_offsets() -> None:
    source = Path(chapter.__file__).read_text(encoding="utf-8")
    contract_region = source[source.index('"hybrid_argument"') :]
    assert "integer character offset" not in contract_region
    assert '"start": 0' not in contract_region


def _unit_entries(text: str) -> dict[str, dict[str, object]]:
    return {"s1": {"kind": "CANONICAL_WORK_UNIT", "text": text, "source_id": "u1"}}


def test_quote_uniqueness_counts_overlapping_matches_and_rejects_blank_quotes() -> None:
    entry = _unit_entries("aaaa")["s1"]
    with pytest.raises(hybrid.HybridStop):
        hybrid._resolve_reference({"id": "s1", "role": "ASSERTION", "quote": "aaa"}, entry)
    for blank in (" ", "\n\t", ""):
        with pytest.raises(hybrid.HybridStop):
            hybrid._resolve_reference({"id": "s1", "role": "ASSERTION", "quote": blank}, entry)
    unique = hybrid._resolve_reference({"id": "s1", "role": "ASSERTION", "quote": "aaaa"}, entry)
    assert (unique["start"], unique["end"]) == (0, 4)
    # Offsets are character positions, not UTF-8 byte positions.
    entry = _unit_entries("é🧭 ok")["s1"]
    unicode_ref = hybrid._resolve_reference({"id": "s1", "role": "ASSERTION", "quote": "ok"}, entry)
    assert (unicode_ref["start"], unicode_ref["end"]) == (3, 5)


@pytest.mark.parametrize(("ledger", "quote"), [("Hello hello", "HELLO"), ("aaaa", "AAA")])
def test_case_insensitive_quote_fallback_rejects_multiple_matches(ledger: str, quote: str) -> None:
    entry = _unit_entries(ledger)["s1"]
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid._resolve_reference({"id": "s1", "role": "ASSERTION", "quote": quote}, entry)
    assert caught.value.diagnostics == [{"code": "QUOTE_AMBIGUOUS"}]


def test_the_character_bound_applies_to_every_citation_form() -> None:
    # A unit whose long tail is unique, so a quote of it is unambiguous.
    limit = hybrid.MAX_SPAN_CHARS
    entries = _unit_entries("head " + "".join(f"{n:04d}" for n in range(limit // 4 + 1)))
    ok = {"id": "s1", "start": 0, "end": limit, "role": "ASSERTION"}
    assert hybrid._canonical_span(ok, entries)["end"] == limit
    tail = entries["s1"]["text"][5:]
    forms = {
        "whole unit": {"id": "s1", "role": "ASSERTION"},
        "quote": {"id": "s1", "role": "ASSERTION", "quote": tail[: limit + 1]},
        "legacy offsets": {**ok, "end": limit + 1},
    }
    for name, bad in forms.items():
        with pytest.raises(hybrid.HybridStop) as caught:
            hybrid._canonical_span(bad, entries)
        assert caught.value.diagnostics == [{"code": "SPAN_TOO_LONG"}], name
    quote = {"id": "s1", "role": "ASSERTION", "quote": tail[:limit]}
    assert hybrid._canonical_span(quote, entries) == {
        "id": "s1",
        "start": 5,
        "end": 5 + limit,
        "role": "ASSERTION",
    }


@pytest.mark.parametrize(
    "link",
    (
        {"id": ["s0003"], "role": "ASSERTION"},
        {"id": {"a": 1}, "role": "ASSERTION"},
        {"id": "s0003", "role": ["ASSERTION"]},
        {"id": "s0003", "role": {"x": 1}},
        {"id": ["s0003"], "start": 0, "end": 3, "role": "ASSERTION"},
        {"id": "s0003", "start": 0, "end": 3, "role": ["ASSERTION"]},
    ),
)
def test_malformed_id_and_role_types_raise_hybrid_stop_not_type_error(
    link: dict[str, object],
) -> None:
    ledger = _ledger(25)
    argument = _argument(ledger)
    argument["source_links"] = [link]
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_argument(argument, ledger)


def test_identical_repeated_citations_are_kept_once_in_first_seen_order() -> None:
    ledger = _ledger(25)
    argument = _argument(ledger)
    argument["source_links"] = [
        {"id": "s0003", "role": "ASSERTION"},
        {"id": "s0002", "role": "QUALIFICATION"},
        {"id": "s0003", "role": "ASSERTION"},
        {"id": "s0003", "role": "COUNTEREXAMPLE"},
    ]
    links = hybrid.validate_argument(argument, ledger)["source_links"]
    assert [(link["id"], link["role"]) for link in links] == [
        ("s0003", "ASSERTION"),
        ("s0002", "QUALIFICATION"),
        ("s0003", "COUNTEREXAMPLE"),
    ]


def test_rejection_reports_source_free_per_citation_diagnostics() -> None:
    ledger = _ledger(25)
    argument = _argument(ledger)
    argument["source_links"] = [
        {"id": "s0003", "role": "ASSERTION"},
        {"id": "ATTACKER-TEXT", "role": "ASSERTION"},
        {"id": "s0004", "role": "INVENTED"},
        {"id": "s0005", "role": "ASSERTION", "quote": "never in the unit zzz"},
        {"id": "s0004", "start": 0, "end": 9999, "role": "ASSERTION"},
    ]
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid.validate_argument(argument, ledger)
    assert caught.value.diagnostics == [
        {"where": "source_links", "index": 1, "id": None, "code": "UNKNOWN_ID"},
        {"where": "source_links", "index": 2, "id": "s0004", "code": "BAD_ROLE"},
        {"where": "source_links", "index": 3, "id": "s0005", "code": "QUOTE_ABSENT"},
        {"where": "source_links", "index": 4, "id": "s0004", "code": "BAD_OFFSETS"},
    ]
    # The message (and therefore the stored rejection digest) is the first failure's.
    assert str(caught.value) == "hybrid source span outside allowed original units"
    assert "ATTACKER-TEXT" not in json.dumps(caught.value.diagnostics)
    feedback = hybrid.retry_feedback(caught.value)
    assert feedback is not None and feedback["reason"] == "INVALID_CITATIONS"
    assert "ATTACKER-TEXT" not in json.dumps(feedback)
    assert len(feedback["invalid_links"]) == 4
    # A message-only stop carries its fixed, code-authored message as structure feedback.
    assert hybrid.retry_feedback(hybrid.HybridStop("plain")) == {
        "reason": "STRUCTURE_INVALID",
        "message": "plain",
    }
    assert hybrid.retry_feedback(hybrid.HybridStop("x" * 201)) is None
    assert hybrid.retry_feedback(hybrid.HybridStop("bad\nmessage")) is None
    assert hybrid.retry_feedback(ValueError("x")) is None


def test_every_evidence_consumer_stores_canonical_offsets_from_id_references() -> None:
    ledger = _ledger()
    audits = _audit_outputs(ledger)
    ref = {"id": "s0004", "role": "COUNTEREXAMPLE"}
    audits[0]["disagreements"] = [
        {
            "id": "a001-d01",
            "issue": "Counterexample changes the opening claim.",
            "proposed_change": "Qualify the initial chapter argument.",
            "evidence": [dict(ref)],
        }
    ]
    window = hybrid.audit_windows(ledger)[0]
    checked = hybrid.validate_audit(audits[0], ledger, window)
    text = _text_of(ledger, "s0004")
    expected = {"id": "s0004", "start": 0, "end": len(text), "role": "COUNTEREXAMPLE"}
    assert checked["disagreements"][0]["evidence"] == [expected]
    response = _reconciliation(ledger)
    response["resolutions"] = [
        {
            "id": "a001-d01",
            "resolution": "qualified",
            "reason": "A narrower argument survives the contrary example.",
            "evidence": [dict(ref)],
        }
    ]
    response["amendments"] = [
        {
            "id": "s0002",
            "from": "keep",
            "to": "omit",
            "reason": "Superseded by an explicit counterexample.",
            "evidence": [dict(ref)],
        }
    ]
    response["beats"][0]["spans"] = [
        span for span in response["beats"][0]["spans"] if span["id"] != "s0002"
    ]
    hybrid.reconcile(response, ledger, _argument(ledger), audits)
    assert response["resolutions"][0]["evidence"] == [expected]
    assert response["amendments"][0]["evidence"] == [expected]


def test_repeated_legacy_offset_citations_keep_their_historical_normalized_form() -> None:
    ledger = _ledger(25)
    argument = _argument(ledger)
    link = {"id": "s0003", "start": 0, "end": 5, "role": "ASSERTION"}
    argument["source_links"] = [dict(link), dict(link)]
    assert hybrid.validate_argument(argument, ledger)["source_links"] == [link, link]


def test_retry_feedback_is_bounded_sanitized_and_renders_into_a_distinct_request() -> None:
    ledger = _ledger(25)
    # The argument stage caps links at MAX_ARGUMENT_LINKS, so the diagnostics bound is
    # exercised on the shared canonicalizer with more citations than the bound.
    entries = {entry["id"]: entry for entry in hybrid.validate_ledger(ledger)}
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid._canonical_spans([{"id": "nope", "role": "ASSERTION"}] * 60, entries, "source_links")
    feedback = hybrid.retry_feedback(caught.value)
    assert feedback is not None and len(feedback["invalid_links"]) == hybrid.MAX_DIAGNOSTICS
    payload = {"response_contract": {"hypothesis": "<h>"}, "original_source": [{"id": "s0001"}]}
    plain = hybrid._messages("argument", payload)
    retried = hybrid._messages("argument", {**payload, "retry_feedback": feedback})
    assert "UNKNOWN_ID" in retried[1]["content"] and "UNKNOWN_ID" not in plain[1]["content"]
    assert "original_source" not in retried[1]["content"].split("rejected")[1]
    assert hybrid.input_payload(plain) == hybrid.input_payload(retried)
    # Diagnostics that are not plain short labels are refused, never forwarded.
    bad = hybrid.HybridStop(
        "x",
        diagnostics=[
            {"where": "free text with spaces", "index": 0, "id": None, "code": "BAD_ROLE"}
        ],
    )
    assert hybrid.retry_feedback(bad) is None
    bad = hybrid.HybridStop(
        "x",
        diagnostics=[{"where": "source_links", "index": 0, "id": "a b", "code": "BAD_ROLE"}],
    )
    assert hybrid.retry_feedback(bad) is None


def test_wrong_key_retry_feedback_names_keys_and_keeps_the_rejection_digest() -> None:
    ledger = _ledger()
    good = _argument(ledger)
    wrong = {("hypo" if key == "hypothesis" else key): value for key, value in good.items()}
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid.validate_argument(wrong, ledger)
    # The message (and so the recorded rejection digest) is unchanged.
    assert str(caught.value) == "hybrid response has unexpected fields"
    feedback = hybrid.retry_feedback(caught.value)
    assert feedback == {
        "reason": "STRUCTURE_INVALID",
        "message": "hybrid response has unexpected fields",
        "misspelled_allowed_keys": ["hypothesis"],
        "unexpected_key_count": 1,
        "missing_keys": ["hypothesis"],
        "allowed_keys": ["hypothesis", "questions", "source_links"],
    }
    payload = {"response_contract": {"hypothesis": "<h>"}, "original_source": [{"id": "s0001"}]}
    shown = hybrid._messages("argument", {**payload, "retry_feedback": feedback})[1]["content"]
    assert '"misspelled_allowed_keys":["hypothesis"]' in shown.replace(" ", "")
    assert "hypo" not in shown.replace("hypothesis", "")
    # A model key that is not a short plain label is counted but never forwarded.
    odd = {**good, "free text with spaces and a long tail " * 3: 1}
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid.validate_argument(odd, ledger)
    odd_feedback = hybrid.retry_feedback(caught.value)
    assert odd_feedback is not None
    assert odd_feedback["misspelled_allowed_keys"] == []
    assert odd_feedback["unexpected_key_count"] == 1
    assert "free text" not in json.dumps(odd_feedback)
    # A non-object reply has no key detail: the old fixed message is the whole feedback.
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid.validate_argument([1], ledger)
    assert hybrid.retry_feedback(caught.value) == {
        "reason": "STRUCTURE_INVALID",
        "message": "hybrid response has unexpected fields",
    }


def test_wrong_key_feedback_does_not_collide_with_codes_or_crowd_out_labels() -> None:
    ledger = _ledger()
    good = _argument(ledger)
    crowded = {
        **good,
        **{f" pad{index}": 1 for index in range(9)},
        "TOO_MANY_LINKS": 1,
        "DEGENERATE_LINKS": 1,
        "hypo": 1,
    }
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid.validate_argument(crowded, ledger)
    feedback = hybrid.retry_feedback(caught.value)
    assert feedback is not None
    # No model key is forwarded; only the code-authored allowed key it resembles.
    assert feedback["misspelled_allowed_keys"] == ["hypothesis"]
    assert 'hypo"' not in json.dumps(feedback) and "TOO_MANY_LINKS" not in json.dumps(feedback)
    assert feedback["unexpected_key_count"] == 12
    payload = {"response_contract": {"hypothesis": "<h>"}, "original_source": [{"id": "s0001"}]}
    shown = hybrid._messages("argument", {**payload, "retry_feedback": feedback})[1]["content"]
    assert "means you wrote more than" not in shown
    assert "too concentrated" not in shown
    # Real validator codes still select their guidance.
    real = {
        "reason": "INVALID_CITATIONS",
        "invalid_links": [
            {"where": "source_links", "index": 0, "id": None, "code": "TOO_MANY_LINKS"}
        ],
    }
    assert (
        "means you wrote more than"
        in hybrid._messages("argument", {**payload, "retry_feedback": real})[1]["content"]
    )
    legacy = hybrid.legacy_retry_feedback(feedback)
    assert legacy == {
        "reason": "STRUCTURE_INVALID",
        "message": "hybrid response has unexpected fields",
    }


def test_key_feedback_is_top_level_only_and_never_names_unrelated_keys() -> None:
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid._object({"id": "x", "bogus": 1}, {"id", "role"})
    assert caught.value.key_detail is None
    assert hybrid.retry_feedback(caught.value) == {
        "reason": "STRUCTURE_INVALID",
        "message": "hybrid response has unexpected fields",
    }
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid._object({"SyntheticPrivateIdentifier": 1}, {"points"}, report_keys=True)
    feedback = hybrid.retry_feedback(caught.value)
    assert feedback is not None
    assert feedback["misspelled_allowed_keys"] == [] and feedback["unexpected_key_count"] == 1
    assert "SyntheticPrivateIdentifier" not in json.dumps(feedback)
    # A key that merely starts with an allowed name cannot smuggle its suffix into the prompt.
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid._object({"pointsSyntheticSuffix": 1}, {"points"}, report_keys=True)
    carried = json.dumps(hybrid.retry_feedback(caught.value))
    assert "SyntheticSuffix" not in carried and '"misspelled_allowed_keys": ["points"]' in carried
    # Both top-level stage validators opt in.
    ledger = _ledger()
    for name, call in (
        ("argument", lambda: hybrid.validate_argument({"hypo": 1}, ledger)),
        ("batch", lambda: hybrid.validate_argument_batch({"pointz": 1}, ledger, ["s0001"])),
    ):
        with pytest.raises(hybrid.HybridStop) as caught:
            call()
        assert caught.value.key_detail is not None, name


def test_key_suggestion_ignores_empty_and_unfit_keys_and_survives_crowding() -> None:
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid._object({"": 0}, {"points", "source_links"}, report_keys=True)
    empty = hybrid.retry_feedback(caught.value)
    assert empty is not None and empty["misspelled_allowed_keys"] == []
    crowded = (
        {f" pad{index}": 1 for index in range(40)}
        | {f"q{index}": 1 for index in range(40)}
        | {f"unrelated{index}": 1 for index in range(60)}
        | {"pointz": 1}
    )
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid._object(crowded, {"points", "source_links"}, report_keys=True)
    feedback = hybrid.retry_feedback(caught.value)
    assert feedback is not None
    assert feedback["misspelled_allowed_keys"] == ["points"]
    assert feedback["unexpected_key_count"] == 141


def test_final_beat_citation_errors_carry_actionable_diagnostics() -> None:
    ledger = _ledger()
    audits = _audit_outputs(ledger)
    response = _reconciliation(ledger)
    response["beats"][0]["spans"][0] = {"id": "s9999", "role": "ASSERTION"}
    with pytest.raises(hybrid.HybridStop) as caught:
        hybrid.reconcile(response, ledger, _argument(ledger), audits)
    assert caught.value.diagnostics == [
        {"where": "beat:beat-001", "index": 0, "id": None, "code": "UNKNOWN_ID"}
    ]
    assert hybrid.retry_feedback(caught.value) is not None


@pytest.mark.parametrize(
    "diagnostic",
    (
        {"where": "source_links", "index": -1, "id": None, "code": "BAD_ROLE"},
        {"where": "source_links", "index": 10**6, "id": None, "code": "BAD_ROLE"},
        {"where": "source_links", "index": 0, "id": None, "code": ["BAD_ROLE"]},
        {"where": "source_links", "index": 0, "id": None, "code": {"a": 1}},
        {"where": "private-secret-text", "index": 0, "id": None, "code": "BAD_ROLE"},
        {"where": "source_links", "index": True, "id": None, "code": "BAD_ROLE"},
        {"where": "source_links", "index": 0, "id": ["s1"], "code": "BAD_ROLE"},
    ),
)
def test_retry_feedback_refuses_malformed_or_untrusted_diagnostics(
    diagnostic: dict[str, object],
) -> None:
    assert hybrid.retry_feedback(hybrid.HybridStop("x", diagnostics=[diagnostic])) is None


def test_reconcile_rejects_placeholder_argument_and_non_string_amendment_fields() -> None:
    ledger = _ledger()
    audits = _audit_outputs(ledger)
    initial = hybrid.validate_argument(_argument(ledger), ledger)
    echoed = {**_reconciliation(ledger), "argument": "<your final argument>"}
    with pytest.raises(hybrid.HybridStop, match="placeholder"):
        hybrid.reconcile(echoed, ledger, initial, audits)
    for bad in (["s0001"], {"a": 1}, 7):
        response = {
            **_reconciliation(ledger),
            "amendments": [
                {"id": bad, "from": "x", "to": "y", "reason": "r", "evidence": []},
            ],
        }
        with pytest.raises(hybrid.HybridStop):
            hybrid.reconcile(response, ledger, initial, audits)
    with pytest.raises(hybrid.HybridStop):
        hybrid.reconcile(_reconciliation(ledger), ledger, "not an argument", audits)


def test_audit_rejects_non_string_decision_fields_without_type_errors() -> None:
    ledger = _ledger()
    window = hybrid.audit_windows(ledger)[0]
    good = _audit_outputs(ledger)[0]
    for field in ("id", "decision"):
        for bad in (["x"], {"a": 1}):
            raw = json.loads(json.dumps(good))
            raw["decisions"][0][field] = bad
            with pytest.raises(hybrid.HybridStop):
                hybrid.validate_audit(raw, ledger, window)


def _linked(ledger: dict[str, object], links: list[dict[str, object]]) -> dict[str, object]:
    return {**_argument(ledger), "source_links": links}


def test_degenerate_argument_links_fail_with_source_free_diagnostics() -> None:
    ledger = _ledger()
    roles = ["ASSERTION", "AUTHOR_EXAMPLE", "COUNTEREXAMPLE", "QUALIFICATION"]
    one_unit = [{"id": "s0003", "start": 0, "end": 3 + i, "role": roles[i % 4]} for i in range(7)]
    one_role = [{"id": f"s{n:04d}", "start": 0, "end": 3, "role": "ASSERTION"} for n in range(2, 9)]
    mixed = [{"id": f"s{n:04d}", "start": 0, "end": 3, "role": roles[n % 4]} for n in range(2, 9)]
    for links in (one_unit, one_role):
        with pytest.raises(hybrid.HybridStop, match="degenerate") as caught:
            hybrid.validate_argument(_linked(ledger, links), ledger)
        assert caught.value.diagnostics == [
            {"where": "source_links", "index": 0, "id": None, "code": "DEGENERATE_LINKS"}
        ]
        assert hybrid.retry_feedback(caught.value) is not None
    assert hybrid.validate_argument(_linked(ledger, mixed), ledger)["source_links"]
    # Small arguments are not judged on mix.
    assert hybrid.validate_argument(_linked(ledger, one_role[:5]), ledger)["source_links"]


def test_retry_attempt_uses_its_own_pinned_seed_bound_into_the_request_key() -> None:
    payload = {"source": hybrid.projection(hybrid.validate_ledger(_ledger()))}
    identity = {"schema": "runtime-v1", "runtime": "CPU", "producer": "a" * 64}

    def build(seed: int | None = None) -> tuple[dict[str, object], str, int]:
        extra = {} if seed is None else {"seed": seed}
        return hybrid.request(
            "argument",
            payload,
            output_tokens=4096,
            token_count=lambda _m: 7968,
            producer_identity=identity,
            **extra,
        )

    first, first_key, _ = build()
    retry, retry_key, _ = build(hybrid.RETRY_ATTEMPT_SEED)
    assert first["seed"] == 42 and retry["seed"] == 43 and first_key != retry_key
    for bad in (0, 41, 44, True, "42"):
        with pytest.raises(hybrid.HybridStop, match="seed"):
            build(bad)  # type: ignore[arg-type]


def test_one_character_spans_and_near_total_omission_are_rejected() -> None:
    ledger = _ledger()
    for end in (1, 2):
        with pytest.raises(hybrid.HybridStop) as caught:
            hybrid.validate_argument(
                _linked(ledger, [{"id": "s0003", "start": 0, "end": end, "role": "ASSERTION"}]),
                ledger,
            )
        assert caught.value.diagnostics[0]["code"] == "BAD_OFFSETS"
    assert hybrid.validate_argument(
        _linked(
            ledger, [{"id": "s0003", "start": 0, "end": hybrid.MIN_SPAN_CHARS, "role": "ASSERTION"}]
        ),
        ledger,
    )["source_links"]


def _synthetic_ledger(count: int) -> dict[str, object]:
    units = []
    for i in range(1, count + 1):
        text = f"Synthetic sentence number {i} about widgets. " * 5
        units.append(
            {
                "source_id": f"u{i}",
                "kind": "CANONICAL_WORK_UNIT",
                "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
    return hybrid.freeze(units, [], [u["source_id"] for u in units], {"chapter": 1})


def _keep_only(ledger: dict[str, object], keep: set[str]) -> list[dict[str, object]]:
    return [
        {
            "audit_id": w["audit_id"],
            "core_ids": w["core_ids"],
            "decisions": [
                {
                    "id": s,
                    "decision": "keep" if s in keep else "omit",
                    "reason": "r",
                    "evidence": [],
                }
                for s in w["core_ids"]
            ],
            "disagreements": [],
        }
        for w in hybrid.audit_windows(ledger)
    ]


def test_reconcile_refuses_to_omit_nearly_all_source_text() -> None:
    units, gaps, ordered = _original(3)
    for unit, text in zip(
        units, ("First short source.", "Second short source.", "x" * 7349), strict=True
    ):
        unit.update(text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest())
    ledger = hybrid.freeze(units, gaps, ordered, {"chapter": 1})

    def span(sid: str) -> dict[str, object]:
        return {"id": sid, "start": 0, "end": 10, "role": "ASSERTION"}

    def response(ids: list[str]) -> dict[str, object]:
        return {
            "argument": "a",
            "amendments": [],
            "resolutions": [],
            "beats": [
                {
                    "beat_id": f"beat-{i:03d}",
                    "spans": [span(sid)],
                    "meaning": "m",
                    "qualification": "",
                    "causal_link": "c",
                    "essential": True,
                }
                for i, sid in enumerate(ids, 1)
            ],
        }

    argument = {"hypothesis": "h", "questions": [], "source_links": [span("s0001")]}
    with pytest.raises(hybrid.HybridStop, match="omits nearly all"):
        hybrid.reconcile(
            response(["s0001", "s0002"]),
            ledger,
            argument,
            _keep_only(ledger, {"s0001", "s0002"}),
        )
    kept = {"s0001", "s0003"}
    enough_text = response(sorted(kept))
    enough_text["beats"][1]["spans"][0]["end"] = 400
    brief = hybrid.reconcile(enough_text, ledger, argument, _keep_only(ledger, kept))
    assert len(brief["beats"]) == len(kept)


def test_constrained_retention_excludes_host_omissions() -> None:
    short_sources = ["Choices shape the result.", "The result shapes choices."]
    long_source = "Examples illustrate the choices. " * 40
    note = "* " + "Supplementary detail. " * 270
    ledger = _constrained_ledger(8, [*short_sources, long_source, *([note] * 5)])

    with model_profile.use(replace(model_profile.active(), constrain_audit_json=True)):
        audits = _stored_audits(ledger, {}, set())
        groups = hybrid.constrained_beat_plan(ledger, audits, 20)
        response = {**_prose(groups), "amendments": [], "resolutions": []}
        brief = hybrid.reconcile(response, ledger, _argument(ledger), audits)
        assert {span["id"] for beat in brief["beats"] for span in beat["spans"]} == {
            "s0001",
            "s0002",
            "s0003",
        }

        audits = _stored_audits(ledger, {}, {"s0003"})
        groups = hybrid.constrained_beat_plan(ledger, audits, 20)
        response = {**_prose(groups), "amendments": [], "resolutions": []}
        with pytest.raises(hybrid.HybridStop, match="omits nearly all source text"):
            hybrid.reconcile(response, ledger, _argument(ledger), audits)


def test_quote_folds_curly_apostrophes_to_exact_ledger_offsets() -> None:
    text = "It\u2019s a plain claim - stated twice."
    entry = {"id": "s1", "text": text, "kind": "CANONICAL_WORK_UNIT", "source_id": "x"}
    quote = "It's a plain claim - stated twice."
    got = hybrid._resolve_reference({"id": "s1", "role": "ASSERTION", "quote": quote}, entry)
    assert (got["start"], got["end"]) == (0, len(text))
    part = hybrid._resolve_reference({"id": "s1", "role": "ASSERTION", "quote": "It's a"}, entry)
    assert (part["start"], part["end"]) == (0, 6)
    dash = {"id": "s1", "text": "flag is \u2013force", "kind": "X", "source_id": "x"}
    with pytest.raises(hybrid.HybridStop):
        hybrid._resolve_reference({"id": "s1", "role": "ASSERTION", "quote": "is -force"}, dash)


def test_quote_fold_still_rejects_absent_and_ambiguous_quotes() -> None:
    entry = {"id": "s1", "text": "Don\u2019t go. Don\u2019t go.", "kind": "X", "source_id": "x"}
    with pytest.raises(hybrid.HybridStop):
        hybrid._resolve_reference({"id": "s1", "role": "ASSERTION", "quote": "Don't"}, entry)
    with pytest.raises(hybrid.HybridStop):
        hybrid._resolve_reference({"id": "s1", "role": "ASSERTION", "quote": "Do not go"}, entry)


def test_malformed_json_gets_fixed_source_free_retry_feedback() -> None:
    try:
        json.loads('{"points": ["secret book words", "source_links": []}')
    except json.JSONDecodeError as error:
        feedback = hybrid.retry_feedback(error)
    assert feedback == {"reason": "STRUCTURE_INVALID", "message": hybrid._MALFORMED_JSON_MESSAGE}
    assert "secret" not in json.dumps(feedback)
    messages = hybrid._messages("argument_batch", {"x": 1, "retry_feedback": feedback})
    assert "It broke the response contract: " in messages[1]["content"]
    assert hybrid._MALFORMED_JSON_MESSAGE in messages[1]["content"]
    assert hybrid.retry_feedback(ValueError("other")) is None


def _settle_fixture() -> tuple[dict, dict, list[str]]:
    ledger = _ledger()
    window = hybrid.audit_windows(ledger)[0]
    out = {
        "audit_id": window["audit_id"],
        "core_ids": window["core_ids"],
        "decisions": [],
        "disagreements": [],
    }
    return ledger, {"window": window, "out": out}, list(window["core_ids"])


def test_audit_fills_missing_ids_by_position_and_reasons_when_count_matches() -> None:
    ledger, ctx, core = _settle_fixture()
    gap_ids = {
        e["id"] for e in hybrid.validate_ledger(ledger) if e["kind"] != "CANONICAL_WORK_UNIT"
    }
    ctx["out"]["decisions"] = [{"decision": "keep", "evidence": []} for _ in core]
    got = hybrid.validate_audit(ctx["out"], ledger, ctx["window"])
    assert [d["id"] for d in got["decisions"]] == core
    assert all(d["reason"] == hybrid.NO_REASON_GIVEN for d in got["decisions"])
    assert all(d["decision"] == "omit" for d in got["decisions"] if d["id"] in gap_ids)


def test_audit_repairs_do_not_hide_a_wrong_count_or_dropped_canonical_unit() -> None:
    ledger, ctx, core = _settle_fixture()
    short = [{"decision": "keep", "evidence": []} for _ in core[:-1]]
    ctx["out"]["decisions"] = short
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(ctx["out"], ledger, ctx["window"])
    ctx["out"]["decisions"] = [
        {"id": sid, "decision": "keep", "reason": "r", "evidence": []} for sid in core[1:]
    ]
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(ctx["out"], ledger, ctx["window"])


def test_audit_does_not_guess_ids_for_mixed_decisions_or_add_missing_gap_rows() -> None:
    ledger, ctx, core = _settle_fixture()
    mixed = [{"decision": "keep", "evidence": []} for _ in core]
    mixed[1]["decision"] = "omit"
    ctx["out"]["decisions"] = mixed
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(ctx["out"], ledger, ctx["window"])
    # A response one row short stays short even when the missing id is a gap.
    gap = next(
        e["id"] for e in hybrid.validate_ledger(ledger) if e["kind"] != "CANONICAL_WORK_UNIT"
    )
    window = next(w for w in hybrid.audit_windows(ledger) if gap in w["core_ids"])
    rows = [
        {"id": sid, "decision": "keep", "reason": "r", "evidence": []}
        for sid in window["core_ids"]
        if sid != gap
    ]
    out = {
        "audit_id": window["audit_id"],
        "core_ids": window["core_ids"],
        "decisions": rows,
        "disagreements": [],
    }
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(out, ledger, window)


def test_audit_positional_ids_refuse_rows_that_say_which_unit_they_mean() -> None:
    ledger, ctx, core = _settle_fixture()
    window = ctx["window"]
    canonical = [
        sid
        for sid in core
        if next(e for e in hybrid.validate_ledger(ledger) if e["id"] == sid)["kind"]
        == "CANONICAL_WORK_UNIT"
    ]
    assert len(canonical) >= 2
    base = [{"decision": "keep", "evidence": []} for _ in core]
    # A reason can describe a different unit than the position says.
    with_reason = [{**row, "reason": "about some unit"} for row in base]
    ctx["out"]["decisions"] = with_reason
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(ctx["out"], ledger, window)
    # Evidence citing another unit's slot means the order is not confirmed.
    cross = [dict(row) for row in base]
    cross[1]["evidence"] = [{"id": core[2], "role": "ASSERTION"}]
    ctx["out"]["decisions"] = cross
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(ctx["out"], ledger, window)
    mixed_cites = [dict(row) for row in base]
    mixed_cites[1]["evidence"] = [
        {"id": core[1], "role": "ASSERTION"},
        {"id": core[2], "role": "ASSERTION"},
    ]
    ctx["out"]["decisions"] = mixed_cites
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(ctx["out"], ledger, window)


def test_audit_positional_ids_accept_rows_whose_evidence_confirms_their_own_slot() -> None:
    # The shape attempt 12's 4B actually produced: no id, no reason, one link on its own unit.
    ledger, ctx, core = _settle_fixture()
    entries = {e["id"]: e for e in hybrid.validate_ledger(ledger)}
    rows = []
    for sid in core:
        gap = entries[sid]["kind"] != "CANONICAL_WORK_UNIT"
        rows.append(
            {"decision": "keep", "evidence": [] if gap else [{"id": sid, "role": "AUTHOR_EXAMPLE"}]}
        )
    ctx["out"]["decisions"] = rows
    got = hybrid.validate_audit(ctx["out"], ledger, ctx["window"])
    assert [d["id"] for d in got["decisions"]] == core
    assert all(
        d["reason"] == hybrid.NO_REASON_GIVEN or d["reason"] == hybrid.GAP_REASON
        for d in got["decisions"]
    )


def test_audit_contract_prefills_ids_and_retry_restates_the_row_shape() -> None:
    ledger, ctx, core = _settle_fixture()
    rows = hybrid.audit_decision_rows(ledger, ctx["window"])
    assert [row["id"] for row in rows] == core
    entries = {e["id"]: e for e in hybrid.validate_ledger(ledger)}
    for row in rows:
        if entries[row["id"]]["kind"] != "CANONICAL_WORK_UNIT":
            assert row["decision"] == "omit" and row["evidence"] == []
    feedback = {
        "reason": "STRUCTURE_INVALID",
        "message": "hybrid audit silently omitted original units",
    }
    first = hybrid._messages("audit", {"window": ctx["window"]})[1]["content"]
    retry = hybrid._messages("audit", {"window": ctx["window"], "retry_feedback": feedback})[1][
        "content"
    ]
    assert f"Write exactly {len(core)} decisions rows" not in first
    assert f"Write exactly {len(core)} decisions rows" in retry
    assert "id, decision, reason, evidence" in first


def test_gap_settlement_leaves_malformed_gap_rows_to_fail_and_resets_the_reason() -> None:
    ledger = _ledger()
    window = hybrid.audit_windows(ledger)[-1]
    gap = next(
        e["id"] for e in hybrid.validate_ledger(ledger) if e["kind"] != "CANONICAL_WORK_UNIT"
    )
    assert gap in window["core_ids"]
    good = _audit_outputs(ledger)[-1]
    row = next(d for d in good["decisions"] if d["id"] == gap)
    row.update({"decision": "keep", "reason": "essential evidence", "evidence": []})
    fixed = hybrid.validate_audit(copy.deepcopy(good), ledger, window)
    settled = next(d for d in fixed["decisions"] if d["id"] == gap)
    assert settled["decision"] == "omit" and settled["reason"] == hybrid.GAP_REASON
    for bad in (
        {"decision": {"bad": True}},
        {"reason": None},
        {"evidence": [{}]},
        {"evidence": [{"id": "x"}]},
        {"decision": "omit", "evidence": [{}]},
    ):
        row.update({"decision": "keep", "reason": "r", "evidence": [], **bad})
        with pytest.raises(hybrid.HybridStop):
            hybrid.validate_audit(copy.deepcopy(good), ledger, window)


def test_audit_refuses_self_citing_gap_slot_and_unfilled_reason_placeholder() -> None:
    ledger = _ledger()
    entries = {e["id"]: e for e in hybrid.validate_ledger(ledger)}
    window = next(
        w
        for w in hybrid.audit_windows(ledger)
        if any(entries[sid]["kind"] != "CANONICAL_WORK_UNIT" for sid in w["core_ids"])
    )
    core = list(window["core_ids"])
    ctx = {
        "window": window,
        "out": {
            "audit_id": window["audit_id"],
            "core_ids": core,
            "decisions": [],
            "disagreements": [],
        },
    }
    rows = [{"decision": "keep", "evidence": [{"id": sid, "role": "ASSERTION"}]} for sid in core]
    ctx["out"]["decisions"] = rows
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(ctx["out"], ledger, ctx["window"])
    assert any(entries[sid]["kind"] != "CANONICAL_WORK_UNIT" for sid in core)
    good = [
        {"id": sid, "decision": "keep", "reason": hybrid.REASON_PLACEHOLDER, "evidence": []}
        for sid in core
    ]
    ctx["out"]["decisions"] = good
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(ctx["out"], ledger, ctx["window"])


def test_gap_settlement_does_not_hide_placeholder_reason_or_bad_citation_contents() -> None:
    ledger = _ledger()
    window = hybrid.audit_windows(ledger)[-1]
    gap = next(
        e["id"] for e in hybrid.validate_ledger(ledger) if e["kind"] != "CANONICAL_WORK_UNIT"
    )
    good = _audit_outputs(ledger)[-1]
    row = next(d for d in good["decisions"] if d["id"] == gap)
    for bad in (
        {"reason": hybrid.REASON_PLACEHOLDER},
        {"evidence": [{"id": "unknown-unit", "role": "ASSERTION"}]},
        {"evidence": [{"id": gap, "role": "INVALID_ROLE"}]},
    ):
        row.update({"decision": "keep", "reason": "r", "evidence": [], **bad})
        with pytest.raises(hybrid.HybridStop):
            hybrid.validate_audit(copy.deepcopy(good), ledger, window)
    with pytest.raises(hybrid.HybridStop):
        hybrid.audit_decision_rows(ledger, {**window, "core_ids": ["nope"]})


def test_constrained_audit_rejects_lone_surrogates() -> None:
    ledger = _ledger(2)
    window = hybrid.audit_windows(ledger)[0]
    reply = _minimal_audit(ledger, window)
    row = next(r for r in reply["decisions"] if r["decision"] != "omit")
    row["reason"] = "bad \ud800 text"
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(copy.deepcopy(reply), ledger, window, constrained_json=True)


def test_constrained_audit_schema_has_only_enum_strings() -> None:
    (window,) = hybrid.audit_windows(_ledger(2))

    def check(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "string":
                assert node["enum"]
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)

    check(hybrid.audit_reply_schema(window))


@pytest.mark.parametrize("eligible_text", ["x" * hybrid.MAX_SPAN_CHARS, ""])
def test_constrained_audit_schema_choices_and_all_omit_validation(eligible_text: str) -> None:
    units, _, ordered = _original(3)
    for unit, source_text in zip(units, [eligible_text, "", " "], strict=True):
        unit.update(text=source_text, text_sha256=hashlib.sha256(source_text.encode()).hexdigest())
    ledger = hybrid.freeze(units, [], ordered[:-1], {"chapter": 1})
    (window,) = hybrid.audit_windows(ledger)
    schema = hybrid.audit_reply_schema(window)
    rows = schema["properties"]["decisions"]["items"]
    reply = _minimal_audit(ledger, window)
    for row, row_schema in zip(reply["decisions"], rows, strict=True):
        omit = row_schema["anyOf"][1] if "anyOf" in row_schema else row_schema
        assert omit["properties"]["decision"]["enum"] == ["omit"]
        assert omit["properties"]["reason"]["enum"] == [hybrid.OMIT_REASON]
        assert omit["properties"]["evidence"] == {"type": "array", "maxItems": 0}
        del row["beat_role"]
        row.update(reason=hybrid.OMIT_REASON, decision="omit", evidence=[])
    assert _audit_parser_accepts(schema, reply) is (not eligible_text)
    with pytest.raises(hybrid.HybridStop, match="ALL_TEXT_OMITTED"):
        hybrid.validate_audit(copy.deepcopy(reply), ledger, window, constrained_json=True)
    assert all("anyOf" not in row for row in rows[1:])
    if not eligible_text:
        assert "anyOf" not in rows[0]
        return

    retain = rows[0]["anyOf"][0]["properties"]
    evidence = retain["evidence"]
    properties = evidence["items"]["properties"]
    sid = reply["decisions"][0]["id"]
    assert properties["id"]["enum"] == [sid]
    links = [{"id": sid, "role": role} for role in properties["role"]["enum"]]
    assert evidence["minItems"] == 1
    assert evidence["maxItems"] == len(links) == hybrid.CONSTRAINED_MAX_LINKS
    for reason in retain["reason"]["enum"]:
        for decision in retain["decision"]["enum"]:
            for count in range(1, len(links) + 1):
                reply["decisions"][0].update(
                    reason=reason, decision=decision, evidence=links[:count], beat_role="setup"
                )
                assert _audit_parser_accepts(schema, reply)
                hybrid.validate_audit(copy.deepcopy(reply), ledger, window, constrained_json=True)

    reply["decisions"][1].update(reply["decisions"][0], id=reply["decisions"][1]["id"])
    assert not _audit_parser_accepts(schema, reply)
    with pytest.raises(hybrid.HybridStop, match="eligible text"):
        hybrid.validate_audit(reply, ledger, window, constrained_json=True)


@pytest.mark.parametrize("constrained_json", [True, False])
def test_audit_allows_gap_only_window_and_rejects_all_omitted_units(constrained_json: bool) -> None:
    ledger = _ledger(hybrid.MAX_CORE_UNITS)
    unit_window, gap_window = hybrid.audit_windows(ledger)
    gap_reply = _minimal_audit(ledger, gap_window)
    (gap_row,) = gap_reply["decisions"]
    assert gap_row["decision"] == "omit"
    assert gap_row["reason"] == hybrid.GAP_REASON
    assert (
        hybrid.validate_audit(gap_reply, ledger, gap_window, constrained_json=constrained_json)
        == gap_reply
    )

    unit_reply = _minimal_audit(ledger, unit_window)
    for row in unit_reply["decisions"]:
        del row["beat_role"]
        row.update(decision="omit", evidence=[], reason=hybrid.OMIT_REASON)
    with pytest.raises(hybrid.HybridStop, match=r"^ALL_TEXT_OMITTED$"):
        hybrid.validate_audit(unit_reply, ledger, unit_window, constrained_json=constrained_json)


def test_constrained_audit_can_keep_a_350_word_unit() -> None:
    units, gaps, ordered = _original(1)
    text = " ".join(["Clear goals help teams make good plans."] * 50)
    units[0].update(text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest())
    ledger = hybrid.freeze(units, gaps, ordered, {"chapter": 1})
    (window,) = hybrid.audit_windows(ledger)
    assert len(text.split()) == 350
    assert hybrid._audit_text_can_be_cited(text)
    rows = hybrid.audit_reply_schema(window)["properties"]["decisions"]["items"]
    assert rows[0]["anyOf"][0]["properties"]["decision"]["enum"] == ["keep", "compress"]
    reply = _minimal_audit(ledger, window)
    audit = hybrid.validate_audit(reply, ledger, window, constrained_json=True)
    row = audit["decisions"][0]
    assert row["decision"] == "keep"
    assert row["evidence"] == [{"id": row["id"], "start": 0, "end": len(text), "role": "ASSERTION"}]


def test_constrained_audit_rejects_all_omitted_long_units() -> None:
    units, _, ordered = _original(2)
    for unit in units:
        text = " ".join(["Clear goals help teams make good plans."] * 50)
        unit.update(text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest())
    ledger = hybrid.freeze(units, [], ordered[:-1], {"chapter": 1})
    (window,) = hybrid.audit_windows(ledger)
    reply = _minimal_audit(ledger, window)
    for row in reply["decisions"]:
        row.pop("beat_role", None)
        row.update(decision="omit", evidence=[], reason=hybrid.OMIT_REASON)
    with pytest.raises(hybrid.HybridStop, match=r"^ALL_TEXT_OMITTED$"):
        hybrid.validate_audit(reply, ledger, window, constrained_json=True)


@pytest.mark.parametrize("constrained_json", [True, False])
def test_long_unit_is_rejected_only_by_constrained_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, constrained_json: bool
) -> None:
    units, gaps, ordered = _original(1)
    limit = hybrid.MAX_SPAN_CHARS
    quote = "abcdefghijklmnopqrst"
    text = " ".join([quote, *["x" * 20] * 349])
    assert len(text) == 7349 > limit
    units[0].update(text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest())
    if constrained_json:
        runner, selected, section = _selected_hybrid_source(tmp_path)
        monkeypatch.setattr(chapter, "_full_source_scope", lambda *_: (units, gaps, ordered))
        request = Mock(side_effect=AssertionError("request must not be built"))
        monkeypatch.setattr(hybrid, "request", request)
        enabled = replace(model_profile.active(), constrain_audit_json=True)
        monkeypatch.setitem(model_profile._PROFILES, enabled.name, enabled)
        with pytest.raises(hybrid.HybridStop) as stopped:
            chapter.evaluate_hybrid_chapter(
                runner, selected, section, plan=chapter.ChapterPlan(brief_cpu=True)
            )
        assert str(stopped.value) == hybrid.OVERSIZED_AUDIT_SOURCE
        assert stopped.value.diagnostics == [
            {"source_id": units[0]["source_id"], "character_count": len(text)}
        ]
        assert hybrid.retry_feedback(stopped.value) is None
        request.assert_not_called()
        host_path = tmp_path / "host"
        host_path.mkdir()
        host_runner, manifest, inputs = _private_setup(host_path, monkeypatch)
        _locked(host_runner, manifest, inputs)
        monkeypatch.setattr(chapter_host, "_release_models", lambda: None)
        report = _call(host_runner, manifest, "hybrid-brief")
        for outcome in report["chapters"].values():
            assert outcome["status"] == "PRIVATE_CHAPTER_PHASE_STOPPED_REVIEW_PRIVATE_EVIDENCE"
            assert outcome["reason"] == hybrid.OVERSIZED_AUDIT_SOURCE
            assert outcome["source_id"] == units[0]["source_id"]
            assert outcome["character_count"] == len(text)
            assert "unconstrained audit profile" in outcome["next_action"]
        request.assert_not_called()
    else:
        ledger = hybrid.freeze(units, [], ordered[:-1], {"chapter": 1})
        (window,) = hybrid.audit_windows(ledger)
        reply = _minimal_audit(ledger, window)
        row = reply["decisions"][0]
        row.pop("beat_role")
        row["evidence"][0]["quote"] = quote
        audit = hybrid.validate_audit(reply, ledger, window)
        assert audit["decisions"][0]["evidence"] == [
            {"id": row["id"], "start": 0, "end": len(quote), "role": "ASSERTION"}
        ]
        row.update(decision="omit", evidence=[], reason=hybrid.OMIT_REASON)
        with pytest.raises(hybrid.HybridStop, match=r"^ALL_TEXT_OMITTED$"):
            hybrid.validate_audit(reply, ledger, window)


def test_constrained_audit_rejects_gap_free_all_omit_and_guides_retry() -> None:
    units, _, ordered = _original(7)
    ledger = hybrid.freeze(units, [], ordered[:-1], {"chapter": 1})
    (window,) = hybrid.audit_windows(ledger)
    reply = _minimal_audit(ledger, window)
    text_rows = reply["decisions"]
    assert len(text_rows) == 7
    for row in text_rows:
        del row["beat_role"]
        row.update(decision="omit", evidence=[], reason=hybrid.OMIT_REASON)
    assert not _audit_parser_accepts(hybrid.audit_reply_schema(window), reply)
    with pytest.raises(hybrid.HybridStop, match="ALL_TEXT_OMITTED"):
        hybrid.validate_audit(copy.deepcopy(reply), ledger, window)
    with pytest.raises(hybrid.HybridStop, match="ALL_TEXT_OMITTED") as caught:
        hybrid.validate_audit(reply, ledger, window, constrained_json=True)
    feedback = hybrid.retry_feedback(caught.value)
    assert feedback == {"reason": "ALL_TEXT_OMITTED"}
    with model_profile.use(replace(model_profile.active(), constrain_audit_json=True)):
        messages = hybrid._messages("audit", {"window": window, "retry_feedback": feedback})
    assert hybrid.OMIT_REASON in messages[-1]["content"]
    assert "keep or compress rows that carry the chapter's argument" in messages[-1]["content"]


def test_audit_prefix_allows_generation_end_tokens_only_once_the_reply_is_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    states = {"open": [5, 6], "done": [3]}
    state = {"now": "open"}
    integration = SimpleNamespace(
        build_transformers_prefix_allowed_tokens_fn=lambda _data, _parser: (
            lambda _batch, _ids: list(states[state["now"]])
        )
    )
    module = SimpleNamespace(CharacterLevelParserConfig=lambda **_options: None)
    monkeypatch.setattr(constrained, "_decoder", lambda: (module, integration))
    monkeypatch.setattr(
        constrained, "_tokenizer_data", lambda *_: SimpleNamespace(tokenizer_alphabet="a")
    )
    monkeypatch.setattr(constrained, "audit_parser", lambda *_a, **_k: object())
    tokenizer = SimpleNamespace(eos_token_id=3)
    fn = constrained.audit_prefix_for({}, tokenizer, "rev", (9,))
    assert fn(0, []) == [5, 6]
    state["now"] = "done"
    assert fn(0, []) == [3, 9]
    assert constrained.audit_prefix_for({}, tokenizer, "rev")(0, []) == [3]


def test_reconcile_rejects_prose_terms_outside_own_units_and_feeds_back() -> None:
    ledger = _constrained_ledger(25)
    audits = _stored_audits(ledger, {}, {"s0002"})
    groups = hybrid.constrained_beat_plan(ledger, audits, 20)
    response = {**_prose(groups), "amendments": [], "resolutions": []}
    response["beats"][0]["meaning"] = "The author explains the Zorblatt effect."
    argument = _argument(ledger)
    with (
        model_profile.use(replace(model_profile.active(), constrain_audit_json=True)),
        pytest.raises(hybrid.HybridStop, match="outside its own units") as rejected,
    ):
        hybrid.reconcile(response, ledger, argument, audits)
    feedback = hybrid.retry_feedback(rejected.value)
    assert feedback == {
        "reason": "UNGROUNDED_PROSE",
        "message": "hybrid beat prose names terms outside its own units",
        "beats": {groups[0]["beat_id"]: ["Zorblatt"]},
    }


def _parallel_fixture(count: int) -> tuple[list[dict[str, str]], list[int]]:
    texts = [f"Unit number {i} ends here." for i in range(count)]
    return [{"text": t} for t in texts], list(range(count + 1))


def test_parallel_cut_pulls_unit_back_when_next_beat_cannot_take_the_run() -> None:
    size = hybrid.MIN_WEIGHTED_BEAT_SIZE
    cut = size + 2
    retained, starts = _parallel_fixture(size * 4)
    retained[cut - 1]["text"] = "First reason is cost."
    retained[cut]["text"] = "First reason is speed."
    slices = [(0, cut, "a"), (cut, size * 4, "b")]
    hybrid._keep_parallel_openers_together(slices, starts, retained)
    assert slices == [(0, cut + 1, "a"), (cut + 1, size * 4, "b")]


def test_parallel_cut_merges_beats_when_pull_would_leave_next_too_small() -> None:
    size = hybrid.MIN_WEIGHTED_BEAT_SIZE
    cut = size
    end = cut + size
    retained, starts = _parallel_fixture(end)
    retained[cut - 1]["text"] = "First reason is cost."
    retained[cut]["text"] = "First reason is speed."
    slices = [(0, cut, "a"), (cut, end, "b")]
    hybrid._keep_parallel_openers_together(slices, starts, retained)
    assert slices == [(0, end, "b")]


def test_parallel_cut_pushes_unit_forward_when_next_beat_has_room() -> None:
    size = hybrid.MIN_WEIGHTED_BEAT_SIZE
    cut = hybrid.CONSTRAINED_BEAT_SIZE
    end = cut + size
    retained, starts = _parallel_fixture(end)
    retained[cut - 1]["text"] = "First reason is cost."
    retained[cut]["text"] = "First reason is speed."
    slices = [(0, cut, "a"), (cut, end, "b")]
    hybrid._keep_parallel_openers_together(slices, starts, retained)
    assert slices == [(0, cut - 1, "a"), (cut - 1, end, "b")]


def test_parallel_run_of_three_moves_whole_run_into_next_beat() -> None:
    size = hybrid.MIN_WEIGHTED_BEAT_SIZE
    cut = hybrid.CONSTRAINED_BEAT_SIZE
    end = cut + size
    retained, starts = _parallel_fixture(end)
    for offset in (-2, -1, 0):
        retained[cut + offset]["text"] = f"First reason is item {offset}."
    slices = [(0, cut, "a"), (cut, end, "b")]
    hybrid._keep_parallel_openers_together(slices, starts, retained)
    assert slices == [(0, cut - 2, "a"), (cut - 2, end, "b")]


def test_parallel_cut_left_alone_when_nothing_fits() -> None:
    size = hybrid.MIN_WEIGHTED_BEAT_SIZE
    cut = size
    end = cut + size + 5
    retained, starts = _parallel_fixture(end)
    retained[cut - 1]["text"] = "First reason is cost."
    retained[cut]["text"] = "First reason is speed."
    slices = [(0, cut, "a"), (cut, end, "b")]
    hybrid._keep_parallel_openers_together(slices, starts, retained)
    assert slices[0][0] == 0
    assert slices[-1][1] == end


def test_unconstrained_audit_accepts_reversed_mixed_window() -> None:
    ledger = _ledger(1)
    (window,) = hybrid.audit_windows(ledger)
    (reply,) = _audit_outputs(ledger)
    reply["decisions"].reverse()
    checked = hybrid.validate_audit(reply, ledger, window)
    assert [(row["id"], row["decision"]) for row in checked["decisions"]] == [
        ("s0002", "omit"),
        ("s0001", "keep"),
    ]


def test_reconcile_allows_omitted_heading_in_mixed_window() -> None:
    units, gaps, ordered = _original(hybrid.MAX_CORE_UNITS + 1)
    heading_text = "CHAPTER SUMMARY"
    units[-1].update(
        text=heading_text, text_sha256=hashlib.sha256(heading_text.encode()).hexdigest()
    )
    ledger = hybrid.freeze(units, gaps, ordered, {"chapter": 1})
    first, mixed = hybrid.audit_windows(ledger)
    heading, gap = mixed["core_ids"]
    keep = set(first["core_ids"])
    audits = _keep_only(ledger, keep)
    response = _reconciliation(ledger)
    (beat,) = response["beats"]
    spans = [span for span in beat["spans"] if span["id"] in keep]
    response["beats"] = [
        {**beat, "spans": spans[:4]},
        {**beat, "beat_id": "beat-002", "spans": spans[4:]},
    ]
    brief = hybrid.reconcile(response, ledger, _argument(ledger), audits)
    assert {row["id"] for row in brief["coverage"] if row["decision"] == "omit"} == {
        heading,
        gap,
    }


@pytest.mark.parametrize("constrained_json", [False, True])
def test_reconcile_rejects_all_text_omitted_in_mixed_window(constrained_json: bool) -> None:
    ledger = _ledger(3)
    (window,) = hybrid.audit_windows(ledger)
    reply = _minimal_audit(ledger, window)
    assert reply["decisions"][-1]["reason"] == hybrid.GAP_REASON
    for row in reply["decisions"][:-1]:
        row.pop("beat_role")
        row.update(decision="omit", evidence=[], reason=hybrid.OMIT_REASON)
    if constrained_json:
        assert _audit_parser_accepts(hybrid.audit_reply_schema(window), reply)
    hybrid.validate_audit(reply, ledger, window, constrained_json=constrained_json)
    response = _reconciliation(ledger)
    with (
        model_profile.use(replace(model_profile.active(), constrain_audit_json=constrained_json)),
        pytest.raises(hybrid.HybridStop, match=r"^ALL_TEXT_OMITTED$"),
    ):
        hybrid.reconcile(response, ledger, _argument(ledger), [reply])


def test_busy_phase_lock_on_one_chapter_does_not_block_recovery_of_the_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A locked chapter must not stop the other chapter from being recovered."""
    runner, bundle, scope, manifest, saved, final_id = _complete_recovery_before_ready(
        tmp_path, monkeypatch
    )
    _commit_recovery_ready(runner, bundle, scope, saved, final_id)
    chapter_host.private_recovery_archive(tmp_path)
    assert _recovery_archive_inventory(tmp_path)[0] == {**manifest, "inventory_status": "VERIFIED"}

    chapter_host._phase(runner, 7, bundle, scope, "NOT_STARTED")
    chapter_host._phase(runner, 7, bundle, scope, "HYBRID_BRIEF_IN_FLIGHT")
    start = clock = 10.0

    def advance(delay: float) -> None:
        nonlocal clock
        clock += delay

    monkeypatch.setattr(chapter_host, "monotonic", lambda: clock)
    monkeypatch.setattr(chapter_host, "sleep", advance)
    output = b"synthetic chapter seven inventory"
    relative_path = "book-candidates/private-host/chapter-7-output.txt"
    seventh_manifest = {
        "chapter": 7,
        "files": [
            {
                "chapter": 7,
                "kind": "text",
                "relative_path": relative_path,
                "sha256": hashlib.sha256(output).hexdigest(),
                "bytes": len(output),
            }
        ],
    }
    reconstruct = chapter_host._chapter_output_manifest

    def reconstruct_chapter(
        root: Path, number: int, *args: Any, **kwargs: Any
    ) -> dict[str, object]:
        if number == 7:
            return seventh_manifest
        return reconstruct(root, number, *args, **kwargs)

    monkeypatch.setattr(chapter_host, "_chapter_output_manifest", reconstruct_chapter)

    with ThreadPoolExecutor(max_workers=1) as executor, chapter_host._phase_lock(tmp_path, 1):
        (tmp_path / relative_path).write_bytes(output)
        future = executor.submit(chapter_host.private_recovery_archive, tmp_path)
        # Replacing the bounded acquisition with blocking _phase_lock must time out here.
        busy_receipt = future.result(timeout=1)
        assert busy_receipt["file_count"] == 1
    assert clock - start == pytest.approx(1.0)

    archive_path = tmp_path / "book-candidates/private-host/chapter-recovery.tar"
    with tarfile.open(archive_path) as archive:
        index = archive.extractfile("private-recovery-manifest.json")
        safe = archive.extractfile("safe-recovery-status.json")
        recovered_output = archive.extractfile(relative_path)
        assert index is not None and safe is not None and recovered_output is not None
        first, seventh = json.load(index)["chapters"]
        status = json.load(safe)["chapters"]
        assert recovered_output.read() == output
    assert first["chapter"] == 1
    assert first["inventory_status"] == "INCOMPLETE"
    assert first["files"] == []
    assert first["reason"] == chapter_host.RECOVERY_PHASE_LOCK_BUSY
    assert "busy" in first["reason"]
    assert status["1"]["retrieval_status"] == "INCOMPLETE"
    assert status["1"]["last_verified_artifact_identities"] == {}
    assert seventh == {
        **seventh_manifest,
        "inventory_status": "UNATTESTED",
        "final_manifest_attestation": "UNATTESTED",
    }
    assert status["7"]["retrieval_status"] == "INVENTORY_UNATTESTED_NOT_RETRIEVED"

    (tmp_path / "busy.tar").write_bytes(archive_path.read_bytes())
    (tmp_path / "busy.json").write_bytes(evaluation._json_bytes(busy_receipt))
    retry_receipt = chapter_host.private_recovery_archive(tmp_path)
    (tmp_path / "retry.tar").write_bytes(archive_path.read_bytes())
    (tmp_path / "retry.json").write_bytes(evaluation._json_bytes(retry_receipt))


def _recovery_before_ready(
    tmp_path: Path,
) -> tuple[BookOrchestrator, str, str, dict[str, object], Path]:
    runner = BookOrchestrator(tmp_path)
    bundle, scope = "a" * 64, "b" * 64
    for phase in (
        "NOT_STARTED",
        "MINING_IN_FLIGHT",
        "BRIEF_IN_FLIGHT",
        "AWAITING_HUMAN_REVIEW",
        "RESUME_IN_FLIGHT",
    ):
        chapter_host._phase(runner, 1, bundle, scope, phase)
    manifest = chapter_host._chapter_output_manifest(tmp_path, 1, bundle, scope)
    raw = evaluation._json_bytes(manifest)
    output = tmp_path / "book-candidates/private-host/chapter-1-output-manifest.json"
    output.write_bytes(raw)

    return runner, bundle, scope, manifest, output


def _complete_recovery_before_ready(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, bind_final_early: bool = False
) -> tuple[BookOrchestrator, str, str, dict[str, object], Path, str]:
    runner = BookOrchestrator(root)
    bundle, scope = "a" * 64, "b" * 64
    base = root / "book-candidates"
    audio_rel = "chapter-audio-injected_test_wav/segment.wav"
    audio = base / audio_rel
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"synthetic WAV")
    report = {
        "schema": "clipper-chapter-narration-v2",
        "provenance": "INJECTED_TEST_WAV",
        "records": [
            {
                "wav_relative_path": audio_rel,
                "sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
            }
        ],
    }
    report_id = chapter_host.content_fingerprint(report)
    (base / f"narration-report-{report_id}.json").write_bytes(evaluation._json_bytes(report))
    result_dir = base / "chapter-evaluations" / "fixture"
    result_dir.mkdir(parents=True)
    ledger = b"synthetic ledger"
    (result_dir / "source-ledger.json").write_bytes(ledger)
    approval = _legacy_approval("1" * 64)
    review_id = approval["review_sha256"]
    (result_dir / f"human-review-{review_id}.json").write_bytes(evaluation._json_bytes(approval))
    result = {
        "selected_source_bundle_sha256": bundle,
        "source_boundary": "HOST_VERIFIED_SELECTED_BUNDLE_EXPORTER_ATTESTED_PARENT",
        "parent_original_reverified_on_host": False,
        "publish_eligible": False,
        "source_ledger_sha256": hashlib.sha256(ledger).hexdigest(),
        "human_review_sha256": review_id,
        "narration_report_key": report_id,
    }
    for stage, identity in (
        ("brief", "1" * 64),
        ("adaptation", "2" * 64),
        ("script", "3" * 64),
        ("direction", "4" * 64),
    ):
        result[f"{stage}_key"] = identity
    final_id = chapter_host.content_fingerprint(result)
    (result_dir / f"chapter-result-{final_id}.json").write_bytes(evaluation._json_bytes(result))

    def stage_entries(
        root: Path, number: int, stage: str, identity: str
    ) -> list[dict[str, object]]:
        validated = root / "book-candidates" / stage / identity / "validated.json"
        validated.parent.mkdir(parents=True, exist_ok=True)
        validated.write_bytes(b"synthetic validated stage")
        return [chapter_host._private_output_entry(root, validated, number, "text", 250_000)]

    monkeypatch.setattr(chapter_host, "_stage_output_entries", stage_entries)
    for phase in (
        "NOT_STARTED",
        "MINING_IN_FLIGHT",
        "BRIEF_IN_FLIGHT",
        "AWAITING_HUMAN_REVIEW",
        "RESUME_IN_FLIGHT",
    ):
        chapter_host._phase(runner, 1, bundle, scope, phase)
    identities = {
        f"{stage}_identity": result[f"{stage}_key"]
        for stage in ("brief", "adaptation", "script", "direction", "narration_report")
    }
    if bind_final_early:
        identities["final_result_identity"] = final_id
    chapter_host._phase(runner, 1, bundle, scope, "ADAPTATION_IN_FLIGHT", identities)
    for phase in (
        "ADAPTATION_VERIFIED",
        "SCRIPT_IN_FLIGHT",
        "SCRIPT_VERIFIED",
        "NARRATION_IN_FLIGHT",
        "NARRATION_VERIFIED",
        "DIRECTION_IN_FLIGHT",
        "DIRECTION_VERIFIED",
    ):
        chapter_host._phase(runner, 1, bundle, scope, phase)
    manifest = chapter_host._chapter_output_manifest(
        root, 1, bundle, scope, final_result_identity=final_id
    )
    saved = base / "private-host/chapter-1-output-manifest.json"
    saved.write_bytes(evaluation._json_bytes(manifest))
    return runner, bundle, scope, manifest, saved, final_id


def _recovery_archive_inventory(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with tarfile.open(root / "book-candidates/private-host/chapter-recovery.tar") as archive:
        index = archive.extractfile("private-recovery-manifest.json")
        safe = archive.extractfile("safe-recovery-status.json")
        assert index is not None and safe is not None
        return json.load(index)["chapters"][0], json.load(safe)["chapters"]["1"]


def _commit_recovery_ready(
    runner: BookOrchestrator, bundle: str, scope: str, saved: Path, final_id: str
) -> dict[str, Any]:
    return chapter_host._phase(
        runner,
        1,
        bundle,
        scope,
        "PREPRODUCTION_READY",
        {
            "output_manifest_sha256": hashlib.sha256(saved.read_bytes()).hexdigest(),
            "final_result_identity": final_id,
        },
    )


def _try_recovery_lock(root: Path, number: int) -> bool:
    fcntl = pytest.importorskip("fcntl")
    with (root / "book-candidates/private-host" / f"chapter-{number}-phase.lock").open(
        "rb"
    ) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def _install_recovery_event(folder: Path, event: dict[str, Any]) -> Path:
    raw = evaluation._json_bytes(event)
    path = folder / f"{event['sequence']:05d}-{hashlib.sha256(raw).hexdigest()}.json"
    path.write_bytes(raw)
    return path


def test_attempt_matching_rejects_equal_non_v4_ids() -> None:
    malformed = {"attempt_id": "123456789abc1def8123456789abcdef"}
    assert not chapter_host._matches_hybrid_attempt(malformed, malformed)


def test_attempt_matching_accepts_historical_pair_without_fields() -> None:
    assert chapter_host._matches_hybrid_attempt({}, {})


@pytest.mark.parametrize("corrupt", [False, True])
def test_hybrid_recovery_without_terminal_record_keeps_checkpoint_behavior(
    tmp_path: Path, corrupt: bool
) -> None:
    root = tmp_path / "private"
    runner = BookOrchestrator(root)
    bundle, scope = "1" * 64, "2" * 64
    chapter_host._phase(runner, 1, bundle, scope, "NOT_STARTED")
    chapter_host._phase(
        runner,
        1,
        bundle,
        scope,
        "HYBRID_BRIEF_IN_FLIGHT",
        {"chapter_mode": "DIRECT_SOURCE_HYBRID", "claim_owner": "3" * 32},
    )
    assert chapter_host.recovery_report(root)["chapters"]["1"]["recovery_state"] == "IN_FLIGHT"
    if corrupt:
        chapter_host._phase_head(root, 1).unlink()
    chapter_host.private_recovery_archive(root)
    with tarfile.open(root / "book-candidates/private-host/chapter-recovery.tar") as archive:
        index = archive.extractfile("private-recovery-manifest.json")
        assert index is not None
        listing = json.load(index)
    first, seventh = listing["chapters"]
    assert first["inventory_status"] == ("INCOMPLETE" if corrupt else "UNATTESTED")
    if not corrupt:
        assert first["final_manifest_attestation"] == "UNATTESTED"
    assert first["files"] == []
    assert seventh == {"chapter": 7, "inventory_status": "NOT_STARTED", "files": []}


def test_recovery_archive_never_verifies_inventory_without_committed_manifest(
    tmp_path: Path,
) -> None:
    _, _, _, _, saved = _recovery_before_ready(tmp_path)
    assert saved.is_file()
    chapter_host.private_recovery_archive(tmp_path)
    inventory, status = _recovery_archive_inventory(tmp_path)
    assert inventory["inventory_status"] == "UNATTESTED"
    assert status["retrieval_status"] == "INVENTORY_UNATTESTED_NOT_RETRIEVED"


def test_recovery_warns_on_historical_transitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, bundle, scope, manifest, saved, final_id = _complete_recovery_before_ready(
        tmp_path, monkeypatch
    )
    terminal = _commit_recovery_ready(runner, bundle, scope, saved, final_id)
    chapter_host.private_recovery_archive(tmp_path)
    assert _recovery_archive_inventory(tmp_path)[0] == {**manifest, "inventory_status": "VERIFIED"}

    with pytest.raises(chapter_host.PhaseClaimContended, match="phase claim"):
        chapter_host._phase(runner, 1, bundle, scope, "STOPPED")

    extra = {
        **terminal,
        "sequence": terminal["sequence"] + 1,
        "phase": "STOPPED",
        "artifacts": {},
    }
    folder = saved.parent / "chapter-1-phase-events"
    path = _install_recovery_event(folder, extra)
    chapter_host._commit_phase_head(tmp_path, 1, extra, path.read_bytes())
    chapter_host.private_recovery_archive(tmp_path)
    inventory, _ = _recovery_archive_inventory(tmp_path)
    assert inventory == {
        **manifest,
        "inventory_status": "VERIFIED",
        "journal_warning": "Private chapter history contains a transition outside the current table.",
    }


@pytest.mark.parametrize("first_digest_matches", [False, True])
def test_recovery_rejects_duplicate_terminal_manifest_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_digest_matches: bool
) -> None:
    runner, bundle, scope, _, saved, final_id = _complete_recovery_before_ready(
        tmp_path, monkeypatch
    )
    digest = hashlib.sha256(saved.read_bytes()).hexdigest()
    first = chapter_host._phase(
        runner,
        1,
        bundle,
        scope,
        "PREPRODUCTION_READY",
        {
            "output_manifest_sha256": digest if first_digest_matches else "0" * 64,
            "final_result_identity": final_id,
        },
    )
    second = {
        **first,
        "sequence": first["sequence"] + 1,
        "artifacts": {**first["artifacts"], "output_manifest_sha256": digest},
    }
    event = _install_recovery_event(saved.parent / "chapter-1-phase-events", second)
    chapter_host._commit_phase_head(tmp_path, 1, second, event.read_bytes())
    assert chapter_host._phase_records(tmp_path, 1, bundle, scope)[-2:] == [first, second]

    chapter_host.private_recovery_archive(tmp_path)
    inventory, status = _recovery_archive_inventory(tmp_path)
    assert status["recovery_state"] == "READY"
    assert inventory["inventory_status"] == "INCOMPLETE"
    assert inventory["files"] == []


@pytest.mark.parametrize(
    ("reported_state", "matching"),
    [("READY", False), ("INTERRUPTED", False), ("INCOMPLETE", False), ("INCOMPLETE", True)],
)
def test_recovery_archive_checks_committed_manifest_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reported_state: str, matching: bool
) -> None:
    runner, bundle, scope, manifest, saved, final_id = _complete_recovery_before_ready(
        tmp_path, monkeypatch
    )
    raw = evaluation._json_bytes(manifest) + (b"" if matching else b" ")
    saved.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    chapter_host._phase(
        runner,
        1,
        bundle,
        scope,
        "PREPRODUCTION_READY",
        {"output_manifest_sha256": digest, "final_result_identity": final_id},
    )
    records = chapter_host._phase_records(tmp_path, 1, bundle, scope)
    assert records[-1]["artifacts"]["output_manifest_sha256"] == digest
    assert saved.read_bytes() == raw
    if reported_state != "READY":
        chapter_status = chapter_host._recovery_chapter_status

        def report_nonready(
            head: dict[str, Any], records: list[dict[str, Any]]
        ) -> dict[str, object]:
            status = chapter_status(head, records)
            if status["recovery_state"] == "READY":
                status["recovery_state"] = reported_state
                status["output_manifest_sha256"] = None
            return status

        monkeypatch.setattr(chapter_host, "_recovery_chapter_status", report_nonready)
    chapter_host.private_recovery_archive(tmp_path)
    inventory, status = _recovery_archive_inventory(tmp_path)
    assert status["recovery_state"] == reported_state
    if matching:
        assert inventory == {**manifest, "inventory_status": "VERIFIED"}
        return
    assert inventory["inventory_status"] == "INCOMPLETE"
    assert inventory["files"] == []


def test_recovery_archive_requires_final_identity_on_terminal_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, bundle, scope, manifest, saved, final_id = _complete_recovery_before_ready(
        tmp_path, monkeypatch, bind_final_early=True
    )
    assert any(entry["kind"] == "wav" for entry in manifest["files"])
    assert manifest["verified_artifact_identities"]["final_result_identity"] == final_id
    chapter_host._phase(
        runner,
        1,
        bundle,
        scope,
        "PREPRODUCTION_READY",
        {"output_manifest_sha256": hashlib.sha256(saved.read_bytes()).hexdigest()},
    )
    chapter_host.private_recovery_archive(tmp_path)
    inventory, status = _recovery_archive_inventory(tmp_path)
    assert inventory["inventory_status"] == status["retrieval_status"] == "INCOMPLETE"
    assert inventory["files"] == []


@pytest.mark.parametrize("missing", ["chapter_direction", "wav"])
def test_recovery_archive_rejects_incomplete_committed_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    runner, bundle, scope, manifest, saved, final_id = _complete_recovery_before_ready(
        tmp_path, monkeypatch
    )
    complete = manifest["files"]
    partial = [
        entry
        for entry in complete
        if entry["kind"] != missing and Path(entry["relative_path"]).parts[1] != missing
    ]
    assert len(partial) == len(complete) - 1
    incomplete = {**manifest, "files": partial}
    saved.write_bytes(evaluation._json_bytes(incomplete))
    _commit_recovery_ready(runner, bundle, scope, saved, final_id)
    monkeypatch.setattr(chapter_host, "_chapter_output_manifest", lambda *a, **k: incomplete)
    chapter_host.private_recovery_archive(tmp_path)
    inventory, status = _recovery_archive_inventory(tmp_path)
    assert inventory["inventory_status"] == status["retrieval_status"] == "INCOMPLETE"
    assert inventory["files"] == []


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ("invalid_json", "artifact invalid"),
        ("wrong_brief", "differs from reviewed brief"),
        ("wrong_approval_id", "approval envelope changed"),
        ("same_id_replaced_review", "differs from reviewed input"),
    ],
)
def test_legacy_manifest_rejects_replaced_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: str, message: str
) -> None:
    _, bundle, scope, manifest, _, final_id = _complete_recovery_before_ready(tmp_path, monkeypatch)
    (entry,) = [entry for entry in manifest["files"] if entry["kind"] == "human_review"]
    path = tmp_path / entry["relative_path"]
    envelope = json.loads(path.read_bytes())
    approval_source = tmp_path / "approval.json"
    approval_source.write_bytes(evaluation._json_bytes(envelope["review"]))
    if replacement == "invalid_json":
        path.write_bytes(b"replaced approval")
    else:
        if replacement == "wrong_brief":
            envelope["review"]["brief_sha256"] = "0" * 64
        elif replacement == "wrong_approval_id":
            envelope["review_sha256"] = "0" * 64
        else:
            envelope["review"]["reviewer"] = "Replaced reviewer"
        path.write_bytes(evaluation._json_bytes(envelope))
    with pytest.raises(chapter_host.PrivateHostStop, match=message):
        chapter_host._chapter_output_manifest(
            tmp_path,
            1,
            bundle,
            scope,
            final_result_identity=final_id,
            approval_source=approval_source,
        )


@pytest.mark.parametrize("journal_digest_correct", [False, True])
def test_recovery_archive_uses_committed_digest_not_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal_digest_correct: bool
) -> None:
    runner, bundle, scope, _, saved, final_id = _complete_recovery_before_ready(
        tmp_path, monkeypatch
    )
    correct = hashlib.sha256(saved.read_bytes()).hexdigest()
    wrong = "0" * 64
    journal_digest, status_digest = (correct, wrong) if journal_digest_correct else (wrong, correct)
    chapter_host._phase(
        runner,
        1,
        bundle,
        scope,
        "PREPRODUCTION_READY",
        {"output_manifest_sha256": journal_digest, "final_result_identity": final_id},
    )
    report = chapter_host._recovery_chapter_status

    def report_with_other_digest(
        head: dict[str, Any], records: list[dict[str, Any]]
    ) -> dict[str, object]:
        status = report(head, records)
        identities = cast(dict[str, str], status["last_verified_artifact_identities"])
        identities["output_manifest_sha256"] = status_digest
        return {**status, "output_manifest_sha256": status_digest}

    monkeypatch.setattr(chapter_host, "_recovery_chapter_status", report_with_other_digest)
    chapter_host.private_recovery_archive(tmp_path)
    inventory, status = _recovery_archive_inventory(tmp_path)
    assert status["output_manifest_sha256"] == status_digest
    assert inventory["inventory_status"] == ("VERIFIED" if journal_digest_correct else "INCOMPLETE")


def test_recovery_archive_holds_phase_lock_during_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fcntl")
    _recovery_before_ready(tmp_path)
    read_records = chapter_host._phase_records

    def read_while_writer_is_excluded(root: Path, number: int, *args: Any, **kwargs: Any) -> Any:
        if number == 1:
            assert not _try_recovery_lock(root, number)
        return read_records(root, number, *args, **kwargs)

    monkeypatch.setattr(chapter_host, "_phase_records", read_while_writer_is_excluded)
    chapter_host.private_recovery_archive(tmp_path)
    assert _recovery_archive_inventory(tmp_path)[0]["inventory_status"] == "UNATTESTED"


def test_recovery_archive_reconstructs_outside_phase_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fcntl")
    runner, bundle, scope, _, _, final_id = _complete_recovery_before_ready(tmp_path, monkeypatch)
    reconstruct = chapter_host._chapter_output_manifest

    def reconstruct_while_writer_advances(*args: Any, **kwargs: Any) -> dict[str, object]:
        assert _try_recovery_lock(tmp_path, 1)
        chapter_host._phase(
            runner, 1, bundle, scope, "STOPPED", {"final_result_identity": final_id}
        )
        return reconstruct(*args, **kwargs)

    monkeypatch.setattr(chapter_host, "_chapter_output_manifest", reconstruct_while_writer_advances)
    chapter_host.private_recovery_archive(tmp_path)
    inventory, status = _recovery_archive_inventory(tmp_path)
    assert inventory["inventory_status"] == "UNATTESTED"
    assert status["runtime_journal_status"] == "DIRECTION_VERIFIED"
    kinds = {entry["kind"] for entry in inventory["files"]}
    assert "wav" in kinds
    assert "final_result" not in kinds
    assert chapter_host.recovery_report(tmp_path)["chapters"]["1"]["runtime_journal_status"] == (
        "STOPPED"
    )


@pytest.mark.parametrize("acquired_after_deadline", [False, True])
def test_recovery_archive_retries_until_pending_event_is_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, acquired_after_deadline: bool
) -> None:
    fcntl = pytest.importorskip("fcntl")
    runner, bundle, scope, manifest, output, final_id = _complete_recovery_before_ready(
        tmp_path, monkeypatch
    )
    raw = output.read_bytes()
    commit = chapter_host._commit_phase_head
    staged = Event()
    contended = Event()
    writer_done = Event()
    flock = fcntl.flock
    clock = 10.0

    def observe_contention(fd: int, operation: int) -> None:
        nonlocal clock
        try:
            flock(fd, operation)
        except BlockingIOError:
            contended.set()
            assert writer_done.wait(timeout=10)
            raise
        if acquired_after_deadline and contended.is_set() and operation & fcntl.LOCK_NB:
            clock += 3.0
            contended.clear()

    def write_pending_event() -> None:
        try:
            with chapter_host._phase_lock(tmp_path, 1):
                pending_commit = Mock()
                with monkeypatch.context() as pending:
                    pending.setattr(chapter_host, "_commit_phase_head", pending_commit)
                    chapter_host._append_phase_locked(
                        runner,
                        1,
                        bundle,
                        scope,
                        "PREPRODUCTION_READY",
                        {
                            "output_manifest_sha256": hashlib.sha256(raw).hexdigest(),
                            "final_result_identity": final_id,
                        },
                    )
                pending_commit.assert_called_once()
                staged.set()
                assert contended.wait(timeout=10)
                commit(*pending_commit.call_args.args)
        finally:
            writer_done.set()

    monkeypatch.setattr(fcntl, "flock", observe_contention)
    monkeypatch.setattr(chapter_host, "monotonic", lambda: clock)
    monkeypatch.setattr(chapter_host, "RECOVERY_PHASE_LOCK_TIMEOUT_SECONDS", 2.0)
    with ThreadPoolExecutor(max_workers=1) as executor:
        writer = executor.submit(write_pending_event)
        assert staged.wait(timeout=10)
        status = chapter_host.recovery_report(tmp_path, tolerate_corrupt=True)
        assert status["chapters"]["1"]["recovery_state"] == "INCOMPLETE"
        chapter_host.private_recovery_archive(tmp_path)
        writer.result(timeout=10)
    inventory, status = _recovery_archive_inventory(tmp_path)
    with tarfile.open(tmp_path / "book-candidates/private-host/chapter-recovery.tar") as archive:
        index = archive.extractfile("private-recovery-manifest.json")
        assert index is not None
        assert json.load(index)["chapters"][1] == {
            "chapter": 7,
            "inventory_status": "NOT_STARTED",
            "files": [],
        }
    if acquired_after_deadline:
        assert inventory["inventory_status"] == "INCOMPLETE"
        assert inventory["reason"] == chapter_host.RECOVERY_PHASE_LOCK_BUSY
        assert inventory["files"] == []
    else:
        assert inventory == {**manifest, "inventory_status": "VERIFIED"}
        assert status["recovery_state"] == "READY"


def test_selected_physical_continuation_is_body_even_if_notes_are_longer():
    units, gaps, order = _original(5)
    for n, unit in enumerate(units):
        sid = f"page-{min(n + 1, 3):04d}"
        unit.update(section_id=sid, anchor=f"{sid}:b{n:04d}")
    ledger = hybrid.freeze(units, gaps, order, {"linked_sections": ["page-0003"]})
    entries = hybrid.validate_ledger(ledger)
    assert hybrid._host_omissions(entries) == {"s0003": "note", "s0004": "note", "s0005": "note"}
    assert [e["anchor"] for e in entries[:-1]] == [u["anchor"] for u in units]


def test_structured_disagreement_requires_resolution_on_its_own_evidence() -> None:
    ledger = _constrained_ledger(5)
    (window,) = hybrid.audit_windows(ledger)
    entries = hybrid.validate_ledger(ledger)
    reply = _minimal_audit(ledger, window)
    link = {"id": "s0003", "role": "QUALIFICATION"}
    row = reply["decisions"][2]
    row.update(reason="The observed change only held for this sample.", evidence=[link])
    issue = {
        "id": "a001-d01",
        "issue": "The first claim does not include the sample limit.",
        "proposed_change": "Restrict the finding to the tested sample.",
        "evidence": [link],
    }
    reply["disagreements"] = [issue]
    resolution = {
        "id": issue["id"],
        "resolution": "qualified",
        "reason": "The narrower claim keeps the sample limit.",
        "evidence": [link],
    }
    proposal = {
        "argument": "The effect applied only to this sample.",
        "amendments": [],
        "resolutions": [resolution],
    }
    with model_profile.use("qwen3-1.7b-constrained-brief"):
        audit = hybrid.validate_audit(copy.deepcopy(reply), ledger, window, constrained_json=True)
        assert audit["disagreements"][0]["evidence"][0]["end"] == len(entries[2]["text"])
        schema = hybrid.proposal_schema(entries, [audit])
        valid = hybrid.reconcile(copy.deepcopy(proposal), ledger, _argument(ledger), [audit])
        assert valid["proposal"]["resolutions"][0]["id"] == "a001-d01"
        for wrong in (
            [],
            [resolution, resolution],
            [{**resolution, "evidence": [{**link, "id": "s0004"}]}],
        ):
            with pytest.raises(hybrid.HybridStop):
                hybrid.reconcile(
                    {**proposal, "resolutions": copy.deepcopy(wrong)},
                    ledger,
                    _argument(ledger),
                    [audit],
                )
        with pytest.raises(hybrid.HybridStop):
            hybrid.validate_audit(
                {**copy.deepcopy(reply), "disagreements": [{**issue, "id": "other"}]},
                ledger,
                window,
                constrained_json=True,
            )
        assert _audit_parser_accepts(hybrid.audit_reply_schema(window), reply)
        assert _audit_parser_accepts(
            hybrid.audit_reply_schema(window), {**reply, "disagreements": []}
        )
        assert _audit_parser_accepts(schema, proposal)
        assert not _audit_parser_accepts(schema, {**proposal, "resolutions": []})


def test_structured_decoder_accepts_complete_long_fields_without_disabling_structure() -> None:
    ledger = _constrained_ledger(3)
    (window,) = hybrid.audit_windows(ledger)
    words = " ".join(f"observation{i}" for i in range(270)) + "."
    assert len(words) > 3500
    link = {"id": "s0001", "role": "QUALIFICATION"}
    batch = {"points": [words], "source_links": [link]}
    with model_profile.use("qwen3-1.7b-constrained-audit"), pytest.raises(hybrid.HybridStop):
        hybrid.validate_argument_batch(copy.deepcopy(batch), ledger, ["s0001"])
    with model_profile.use("qwen3-1.7b-constrained-brief"):
        checked = hybrid.validate_argument_batch(copy.deepcopy(batch), ledger, ["s0001"])
        assert hybrid.merge_argument_batches([checked], quota=1)["points"] == [words]
        argument = {"hypothesis": words, "questions": [words], "source_links": [link]}
        result = hybrid.validate_argument(copy.deepcopy(argument), ledger)
        assert result["hypothesis"] == words and result["questions"] == [words]
        reply = _minimal_audit(ledger, window)
        reply["decisions"][0]["reason"] = words
        reply["disagreements"] = [
            {"id": "a001-d01", "issue": words, "proposed_change": words, "evidence": [link]}
        ]
        audit = hybrid.validate_audit(copy.deepcopy(reply), ledger, window, constrained_json=True)
        assert audit["decisions"][0]["reason"] == words
        proposal = {
            "argument": words,
            "amendments": [],
            "resolutions": [
                {
                    "id": "a001-d01",
                    "resolution": "qualified",
                    "reason": "Retain the example and assertion about choices as " + words,
                    "evidence": [link],
                }
            ],
        }
        pending = hybrid.reconcile(copy.deepcopy(proposal), ledger, _argument(ledger), [audit])
        assert pending["proposal"]["argument"] == words
        rows = [
            {"beat_id": "beat-001", "meaning": words, "qualification": words, "causal_link": words}
        ]
        assert hybrid._beat_prose(rows, [{"beat_id": "beat-001"}]) == rows
        schemas = [
            hybrid.audit_reply_schema(window),
            hybrid.proposal_schema(hybrid.validate_ledger(ledger), [audit]),
            hybrid.beat_chunk_schema(["beat-001"]),
        ]
        assert all("maxLength" not in json.dumps(schema) for schema in schemas)
        for schema, response in zip(schemas, (reply, proposal, {"beats": rows}), strict=True):
            assert _audit_parser_accepts(schema, response)
            assert not _audit_parser_accepts(schema, {**response, "unexpected": words})


def test_qualification_cannot_be_used_as_proof_of_contradiction() -> None:
    ledger = _constrained_ledger(
        3,
        [
            "The mercury rose.",
            "The second sensor remained untested.",
            "A separate control remained fixed.",
        ],
    )
    (window,) = hybrid.audit_windows(ledger)
    reply = _minimal_audit(ledger, window)
    link = {"id": "s0002", "role": "ASSERTION"}
    reply["disagreements"] = [
        {
            "id": "a001-d01",
            "issue": "The rising mercury was contradicted by the sensor.",
            "proposed_change": "Reverse the reported outcome.",
            "evidence": [link],
        }
    ]
    with model_profile.use("qwen3-1.7b-constrained-brief"):
        with pytest.raises(hybrid.ClaimConflict, match="UNSUPPORTED_CONTRADICTION") as caught:
            hybrid.validate_audit(copy.deepcopy(reply), ledger, window, constrained_json=True)
        feedback = json.dumps(hybrid.retry_feedback(caught.value))
        assert "disagreements[0].issue" in feedback and "mercury" not in feedback
        reply["disagreements"][0].update(
            issue="The second sensor is a limitation.",
            proposed_change="The operator should use the",
        )
        with pytest.raises(hybrid.ClaimConflict, match="INCOMPLETE_PROSE"):
            hybrid.validate_audit(copy.deepcopy(reply), ledger, window, constrained_json=True)
        reply["disagreements"] = []
        audit = hybrid.validate_audit(reply, ledger, window, constrained_json=True)
        proposal = {
            "argument": "The mercury rose during the trial.",
            "resolutions": [],
            "amendments": [
                {
                    "id": "s0002",
                    "from": "keep",
                    "to": "compress",
                    "reason": "Remove the discussion of an",
                    "evidence": [link],
                }
            ],
        }
        with pytest.raises(hybrid.ClaimConflict, match="INCOMPLETE_PROSE"):
            hybrid.reconcile(proposal, ledger, _argument(ledger), [audit])
