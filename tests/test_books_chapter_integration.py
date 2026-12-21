"""Offline integration through the constrained chapter's native artifact path."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from _integration_fixtures import FRAGMENTS, OMITTED, Model, chapter_texts, selected_source

from clipper.books import brief_acceptance, chapter, chapter_host, model_profile
from clipper.books import chapter_hybrid as hybrid


@pytest.fixture(autouse=True)
def constrained_profile() -> Iterator[None]:
    with model_profile.use("qwen3.5-4b-constrained-audit"):
        yield


def artifacts(
    root: Path, summary: dict[str, object]
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    scope = root / "chapter-evaluations" / str(summary["chapter_scope_identity"])
    ledger = json.loads((scope / "source-ledger.json").read_bytes())
    (path,) = [
        path
        for path in (root / "hybrid_reconcile").glob("*/validated.json")
        if json.loads(path.read_bytes())["artifact_identity"] == summary["brief_identity"]
    ]
    return path, ledger, json.loads(path.read_bytes())["payload"]


def assert_brief(ledger: dict[str, Any], brief: dict[str, Any], *, minimum: int = 4) -> None:
    entries = ledger["entries"]
    coverage = brief["coverage"]
    assert [row["id"] for row in coverage] == [entry["id"] for entry in entries]
    by_id = {entry["id"]: entry for entry in entries}
    kept = []
    for row in coverage:
        if by_id[row["id"]]["text"] in OMITTED:
            assert row["decision"] == "omit"
        if row["decision"] == "omit":
            assert row["beat_ids"] == []
        else:
            kept.append(row["id"])
            assert len(row["beat_ids"]) == 1
    beats = brief["beats"]
    observed = []
    for beat in beats:
        previous = None
        weight = 0
        for span in beat["spans"]:
            sid = span["id"]
            entry = by_id[sid]
            assert entry["text"] not in OMITTED
            assert span["end"] - span["start"] >= 2
            assert span["quote"] == entry["text"][span["start"] : span["end"]]
            weight += not (
                previous
                and previous["text"] in FRAGMENTS
                and entry["text"] in FRAGMENTS
                and previous["order"] + 1 == entry["order"]
            )
            assert next(row for row in coverage if row["id"] == sid)["beat_ids"] == [
                beat["beat_id"]
            ]
            previous = entry
            observed.append(sid)
        assert minimum <= weight <= 8
    assert observed == kept
    assert beats[-1]["spans"][-1]["id"] == kept[-1]
    roles = {row["beat_role"] for row in coverage if row["id"] in kept}
    for role in ("hook", "loop", "payoff"):
        assert brief[f"{role}_present"] == (role in roles)
    assert not any(beat["loop_ending"] for beat in beats[:-1])
    assert brief["loop_in_final"] == beats[-1]["loop_ending"]
    assert brief["narrative_complete"] == (
        not brief["grouping_fallback"]
        and beats[0]["narrative_role"] == "hook"
        and beats[-1]["narrative_role"] == "payoff"
        and brief["loop_in_final"]
    )


def test_constrained_chapter_review_script_and_exact_replay(tmp_path: Path) -> None:
    texts = chapter_texts()
    source = selected_source(tmp_path, texts)
    root = source[0].root / "book-candidates"
    model = Model(texts)
    waiting = model.run(source)
    assert waiting["status"] == "BRIEF_READY_UNREVIEWED"
    assert stages(model) == ["argument", *["audit"] * 13, "proposal", *["chunk"] * 4]
    path, ledger, brief = artifacts(root, waiting)
    before = path.read_bytes()
    results = brief_acceptance.check_brief(brief, ledger)
    failed = [c for c in results if not c.passed and not c.advisory]
    assert not failed, brief_acceptance.report(results)
    assert [entry["text"] for entry in ledger["entries"]] == texts
    spines = [entry["anchor"].split(":")[0] for entry in ledger["entries"]]
    assert len(set(spines[:-2])) == len(set(spines[-2:])) == 1
    assert spines[0] != spines[-1]
    assert_brief(ledger, brief)
    assert brief["coverage"][1]["decision"] == "compress"

    chapter_host._hybrid_review_packet(source[0], 1, waiting)
    packet = json.loads((root / "private-host/chapter-1-review-packet.json").read_bytes())
    assert packet["beats"] == brief["beats"]
    assert packet["brief_identity"] == waiting["brief_identity"]
    assert packet["brief_sha256"] == brief["brief_sha256"]
    assert [unit["decision"] for unit in packet["units"]] == brief["coverage"]
    assert [unit["original_text"] for unit in packet["units"]] == texts
    for flag in hybrid.NARRATIVE_FLAGS:
        assert packet[flag] == brief[flag]
    review = packet["review_template"]
    review["reviewer"] = "Synthetic integration reviewer"
    for row in review["unit_decisions"]:
        row.update(review="accept", reason="Synthetic source disposition checked")
    for row in review["beat_decisions"]:
        row.update(review="support_attested", reason="Synthetic beat support checked")
    review_file = tmp_path / "human-review.json"
    review_file.write_text(json.dumps(review), encoding="utf-8")
    resumed = model.run(
        source, review_file=review_file, expected_brief_identity=waiting["brief_identity"]
    )
    assert resumed["status"] == "TEST_DOUBLE_CHAPTER_SCRIPT_READY_UNREVIEWED"
    assert resumed["brief_attempts"] == 0
    assert resumed["brief_identity"] == waiting["brief_identity"]
    assert resumed["human_attested_beat_count"] == len(brief["beats"])
    configured_results = resumed["configured_stage_results"]
    assert isinstance(configured_results, dict)
    assert {
        name: configured_results[name]
        for name in ("reconcile", "human_review", "adaptation", "script", "narration", "direction")
    } == {
        "reconcile": "REUSED",
        "human_review": "HUMAN_ATTESTED",
        "adaptation": "RAN",
        "script": "RAN",
        "narration": "DISABLED",
        "direction": "DISABLED",
    }
    assert not resumed["publish_eligible"]
    assert path.read_bytes() == before
    (script_path,) = (root / "chapter_script").glob("*/validated.json")
    script = json.loads(script_path.read_bytes())["payload"]
    assert script["brief_sha256"] == brief["brief_sha256"]
    assert [span for scene in script["scenes"] for span in scene["source_spans"]] == [
        span for beat in brief["beats"] for span in beat["spans"]
    ]
    call_order = stages(model)
    counts = dict(Counter(call_order))
    assert call_order == (
        ["argument"]
        + ["audit"] * counts["audit"]
        + ["proposal"]
        + ["chunk"] * counts["chunk"]
        + ["adaptation", "chapter_script"]
    )
    print(f"Failure-free model calls by stage: {counts}")
    assert counts == {
        "argument": 1,
        "audit": 13,
        "proposal": 1,
        "chunk": 4,
        "adaptation": 1,
        "chapter_script": 1,
    }
    cached = model.run(
        source, review_file=review_file, expected_brief_identity=waiting["brief_identity"]
    )
    assert cached["final_result_identity"] == resumed["final_result_identity"]
    assert path.read_bytes() == before
    assert stages(model) == call_order
    assert resumed["narration_status"] == "APPLIED"
    assert resumed["brief_acceptance_sha256"]
    _check_preproduction(source, model, waiting, review_file, resumed)


def _check_preproduction(source, model, waiting, review_file, resumed):
    from public_book_fixture_support import _hybrid_wav

    from clipper.books import pipeline_plan

    approved = {
        "schema": "clipper-private-script-approval-v1",
        "reviewer": "Synthetic human",
        "decision": "ACCEPT_FAITHFUL_SCRIPT",
        "result_identity": resumed["final_result_identity"],
    }
    wav_calls = []

    def voice(text, name):
        wav_calls.append(text)
        return _hybrid_wav(text, name)

    def run(target, approval):
        config = pipeline_plan.template(source[1].stem, target, model_profile.active().name)
        for stage in ("argument", "audits", "reconcile", "human_review", "adaptation", "script"):
            config["stages"][stage]["enabled"] = False
        return chapter.evaluate_hybrid_chapter(
            *source,
            review_file=review_file,
            expected_brief_identity=waiting["brief_identity"],
            pipeline_config=config,
            script_approval=approval,
            plan=chapter.ChapterPlan(
                kokoro_cpu=target != "direction", direction_cpu=target != "narration"
            ),
            argument_completion=lambda req: model.complete("argument", req),
            audit_completion=lambda req: model.complete("audit", req),
            reconcile_completion=lambda req: model.complete("reconcile", req),
            adaptation_completion=lambda req: model.complete("adaptation", req),
            script_completion=lambda req: model.complete("chapter_script", req),
            direction_completion=lambda req: model.complete("chapter_direction", req),
            narration_producer=voice,
            token_counter=lambda _: 1200,
        )

    calls = stages(model)
    with pytest.raises(chapter.ChapterStop):
        run("preproduction", None)
    with pytest.raises(chapter.ChapterReviewPending):
        run("preproduction", {**approved, "result_identity": "a" * 64})
    assert not wav_calls and stages(model) == calls
    sound = run("narration", approved)
    assert sound["status"] == "TEST_DOUBLE_CHAPTER_NARRATION_READY_UNREVIEWED"
    assert len(wav_calls) == 3
    result = run("preproduction", approved)
    assert result["script_result_identity"] == resumed["final_result_identity"]
    assert result["narration_report_identity"] == sound["narration_report_identity"]
    assert result["configured_stage_results"]["direction"] == "RAN"
    assert result["publish_eligible"] is False
    replayed = run("preproduction", approved)
    assert replayed["final_result_identity"] == result["final_result_identity"]
    assert replayed["configured_stage_results"]["direction"] == "REUSED"
    assert len(wav_calls) == 3 and stages(model) == [*calls, "chapter_direction"]


def stages(model: Model) -> list[str]:
    return [stage for stage, _ in model.calls]


def test_structural_only_stops_before_model(tmp_path: Path) -> None:
    texts = chapter_texts(12, "structural")
    model = Model(texts)
    with pytest.raises(hybrid.HybridStop, match="requires at least two narratable source units"):
        model.run(selected_source(tmp_path, texts))
    assert model.calls == []


@pytest.mark.parametrize("count,shape", [(1, "ordinary"), (3, "ordinary"), (12, "fragments")])
def test_short_and_fragment_chapters(tmp_path: Path, count: int, shape: str) -> None:
    texts = chapter_texts(count + 2, shape)
    model = Model(texts, roles="no_hook")
    source = selected_source(tmp_path, texts)
    if count == 1:
        with pytest.raises(
            hybrid.HybridStop, match="requires at least two narratable source units"
        ):
            model.run(source)
        assert model.calls == []
        return
    summary = model.run(source)
    _, ledger, brief = artifacts(source[0].root / "book-candidates", summary)
    assert_brief(ledger, brief, minimum=1)
    assert len(brief["beats"]) == 2
    assert stages(model) == ["argument"] + ["audit"] * (1 if count == 3 else 2) + [
        "proposal",
        "chunk",
    ]


@pytest.mark.parametrize("count", [16, 17])
def test_exact_weight_capacity(tmp_path: Path, count: int) -> None:
    texts = chapter_texts(count + 2, "ordinary")
    model = Model(texts, roles="no_hook")
    source = selected_source(tmp_path, texts)
    if count == 17:
        with pytest.raises(chapter.ChapterStop, match="planned beat capacity"):
            model.run(source, max_beats=2)
        assert stages(model) == ["argument", "audit", "audit", "audit", "proposal", "proposal"]
        return
    summary = model.run(source, max_beats=2)
    _, ledger, brief = artifacts(source[0].root / "book-candidates", summary)
    assert_brief(ledger, brief)
    assert [len(beat["spans"]) for beat in brief["beats"]] == [8, 8]
    assert stages(model) == ["argument", "audit", "audit", "audit", "proposal", "chunk"]


@pytest.mark.parametrize(
    "role,flags",
    [
        ("no_hook", (False, False, False)),
        ("all_hook", (True, False, False)),
        ("first_loop", (False, True, False)),
        ("middle_payoff", (False, False, True)),
        ("incomplete", (True, True, False)),
    ],
)
def test_noisy_roles_preserve_order(
    tmp_path: Path, role: str, flags: tuple[bool, bool, bool]
) -> None:
    texts = chapter_texts(26, "ordinary")
    model = Model(texts, roles=role)
    source = selected_source(tmp_path, texts)
    summary = model.run(source)
    _, ledger, brief = artifacts(source[0].root / "book-candidates", summary)
    assert_brief(ledger, brief)
    assert tuple(brief[f"{name}_present"] for name in ("hook", "loop", "payoff")) == flags
    assert brief["narrative_complete"] is False
    assert brief["loop_in_final"] is False
    assert all(beat["narrative_role"] != "hook" for beat in brief["beats"][1:])
    assert stages(model) == ["argument", *["audit"] * 4, "proposal", "chunk"]


@pytest.mark.parametrize(
    "case,message",
    [
        ("unknown_id", "decision order or coverage changed"),
        ("duplicate_id", "decision order or coverage changed"),
        ("missing_window", "audit identity or core order changed"),
        ("invalid_enum", "requires a valid beat role"),
    ],
)
def test_invalid_audit_stops_before_reconciliation(tmp_path: Path, case: str, message: str) -> None:
    def fault(stage: str, data: dict[str, Any], reply: dict[str, Any]) -> str | None:
        if stage == "audit" and data["window"]["audit_id"] == "a002":
            if case == "unknown_id":
                reply["decisions"][0]["id"] = "s9999"
            elif case == "duplicate_id":
                reply["decisions"][1]["id"] = reply["decisions"][0]["id"]
            elif case == "missing_window":
                reply["audit_id"] = "a003"
            else:
                reply["decisions"][0]["beat_role"] = "interlude"
        return None

    texts = chapter_texts()
    model = Model(texts, fault=fault)
    with pytest.raises(chapter.ChapterStop, match=message):
        model.run(selected_source(tmp_path, texts))
    assert stages(model) == ["argument", "audit", "audit", "audit"]
    assert message in model.prompts[-1]


@pytest.mark.parametrize(
    "case,message",
    [
        ("empty_argument", "missing or oversized editorial text"),
        ("omitted_evidence", "no narratable supporting spans"),
        ("oversize", "invalid bounded raw output"),
        ("omitted_target", "host-omitted unit"),
        ("unknown_resolution", "unknown audit disagreement"),
    ],
)
def test_invalid_proposal_stops_before_chunks(tmp_path: Path, case: str, message: str) -> None:
    def fault(stage: str, data: dict[str, Any], reply: dict[str, Any]) -> str | None:
        if stage != "proposal":
            return None
        heading, sentence = (row[0] for row in data["complete_original_source"][:2])
        if case == "empty_argument":
            reply["argument"] = ""
        elif case == "oversize":
            return " " * (chapter.MAX_RAW_BYTES + 1)
        elif case == "unknown_resolution":
            reply["resolutions"] = [
                {
                    "id": "a001-d01",
                    "resolution": "qualified",
                    "reason": "The latch limited travel.",
                    "evidence": [{"id": sentence, "role": "ASSERTION"}],
                }
            ]
        else:
            reply["amendments"] = [
                {
                    "id": heading if case == "omitted_target" else sentence,
                    "from": "keep",
                    "to": "compress",
                    "reason": "The latch limited travel.",
                    "evidence": [{"id": heading, "role": "ASSERTION"}],
                }
            ]
        return None

    texts = chapter_texts()
    model = Model(texts, fault=fault)
    with pytest.raises(chapter.ChapterStop, match=message):
        model.run(selected_source(tmp_path, texts))
    assert stages(model) == ["argument", *["audit"] * 13, "proposal"] + (
        [] if case == "oversize" else ["proposal"]
    )


@pytest.mark.parametrize(
    "case,message",
    [
        ("missing", "omitted expected beats"),
        ("extra_keys", "unexpected fields"),
        ("truncated", "not valid JSON"),
        ("fenced", "not valid JSON"),
        ("wrapped", "not valid JSON"),
        ("duplicate", "duplicate beat"),
    ],
)
def test_chunk_retries_exhaust_without_later_calls(tmp_path: Path, case: str, message: str) -> None:
    def fault(stage: str, data: dict[str, Any], reply: dict[str, Any]) -> str | None:
        if stage != "chunk":
            return None
        if case == "missing":
            reply["beats"].pop()
        elif case == "extra_keys":
            reply["extra"] = True
        elif case == "duplicate":
            reply["beats"].append(reply["beats"][0])
        else:
            raw = json.dumps(reply)
            return {
                "truncated": raw[:-1],
                "fenced": f"```json\n{raw}\n```",
                "wrapped": f"Here is the reply. {raw}",
            }[case]
        return None

    texts = chapter_texts()
    model = Model(texts, fault=fault)
    with pytest.raises(hybrid.HybridStop, match=f"chunk exhausted all attempts:.*{message}"):
        model.run(selected_source(tmp_path, texts))
    assert stages(model) == ["argument", *["audit"] * 13, "proposal", *["chunk"] * 3]
    reasons = [
        json.loads(path.read_bytes()).get("stop_reason", "")
        for path in tmp_path.rglob("failed-1.json")
    ]
    assert any(
        "chunk exhausted all attempts:" in reason and message in reason for reason in reasons
    )
    for attempt, prompt in enumerate(model.prompts[-2:], 2):
        assert f'"next_attempt":{attempt}' in prompt
        assert '"expected_count":3' in prompt
        assert message in prompt
    # The failed chunk's replies are kept only in the private stage directory, with the error type.
    stored = [json.loads(path.read_bytes()) for path in tmp_path.rglob("chunk-replies-1.json")]
    assert len(stored) == 1
    replies = stored[0]["replies"]
    assert [row["attempt"] for row in replies] == [1, 2, 3]
    assert {row["chunk"] for row in replies} == {1}
    assert all(row["error_type"] and isinstance(row["raw"], str) for row in replies)
    assert all(row["error_type"] in reasons[0] for row in replies[-1:])


def test_a_recovered_chunk_leaves_no_diagnostic_file(tmp_path: Path) -> None:
    seen = {"chunk": 0}

    def fault(stage: str, data: dict[str, Any], reply: dict[str, Any]) -> str | None:
        if stage != "chunk":
            return None
        seen["chunk"] += 1
        if seen["chunk"] == 1:
            reply["beats"].pop()
        return None

    texts = chapter_texts()
    model = Model(texts, fault=fault)
    waiting = model.run(selected_source(tmp_path, texts))
    assert waiting["status"] == "BRIEF_READY_UNREVIEWED"
    assert not list(tmp_path.rglob("chunk-replies-*.json"))
    assert stages(model).count("chunk") == 5


@pytest.mark.parametrize(
    ("case", "field", "code"),
    [
        ("short", "meaning", "TOO_SHORT"),
        ("repeat", "qualification", "REPEATED"),
        ("previous", "causal_link", "REPEATED"),
        ("persistent", "qualification", "REPEATED"),
        ("valid", "meaning", ""),
        ("legacy", "meaning", ""),
    ],
)
def test_prose_repair_respects_review_and_chunk_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, field: str, code: str
) -> None:
    import _integration_fixtures as fixtures

    if case != "legacy":
        monkeypatch.setattr(fixtures, "PROFILE", "qwen3-1.7b-constrained-brief")
    marker = "private detail"
    assert len(marker) == brief_acceptance.MIN_PROSE_CHARS - 1
    calls: Counter[str] = Counter()

    def fault(stage: str, data: dict[str, Any], reply: dict[str, Any]) -> None:
        if stage != "chunk":
            return
        rows = reply["beats"]
        first = rows[0]["beat_id"]
        calls[first] += 1
        if case == "previous" and first == "beat-001":
            rows[0][field] = marker + " applies here."
        if first != "beat-004" or (calls[first] > 1 and case != "persistent"):
            return
        if case == "valid":
            # Exactly 15 characters. Identical text in a different field is allowed.
            rows[1]["meaning"] = rows[0]["qualification"] = marker + "."
        elif case in ("short", "legacy"):
            rows[1][field] = "   " + marker + "   "
        else:
            if case != "previous":
                rows[0][field] = marker + " applies here."
            rows[1][field] = "  " + marker.upper() + " APPLIES HERE.  "

    texts = chapter_texts()
    source = selected_source(tmp_path, texts)
    model = Model(texts, fault=fault)
    result = model.run(source)
    held = case in ("persistent", "legacy")
    retries = hybrid.RECONCILE_CHUNK_ATTEMPTS - 1 if case == "persistent" else int(bool(code))
    assert calls == {"beat-001": 1, "beat-004": 1 + retries, "beat-007": 1, "beat-010": 1}
    assert stages(model).count("proposal") == 1
    prompts = [p for p in model.prompts if '"reason":"PROSE_QUALITY"' in p]
    assert len(prompts) == retries
    for index, prompt in enumerate(prompts, 2):
        assert f'"next_attempt":{index}' in prompt
        assert "beat-005" in prompt and field in prompt and code in prompt
        assert marker not in prompt.lower()
    assert result["status"] == "BRIEF_READY_UNREVIEWED"
    _, ledger, brief = artifacts(source[0].root / "book-candidates", result)
    checks = brief_acceptance.check_brief(brief, ledger)
    (criterion,) = [c for c in checks if c.name == "prose_present_and_distinct"]
    assert criterion.passed is not held
    assert (criterion.name in result["brief_acceptance_failures"]) is held
    assert brief["publish_eligible"] is False
    before = len(model.calls)
    assert model.run(source)["brief_identity"] == result["brief_identity"]
    assert len(model.calls) == before


def test_a_later_chunk_records_its_own_number(tmp_path: Path) -> None:
    seen = {"chunk": 0}

    def fault(stage: str, data: dict[str, Any], reply: dict[str, Any]) -> str | None:
        if stage != "chunk":
            return None
        seen["chunk"] += 1
        if seen["chunk"] > 1:
            reply["beats"].pop()
        return None

    texts = chapter_texts()
    model = Model(texts, fault=fault)
    with pytest.raises(hybrid.HybridStop, match=r"chunk 2"):
        model.run(selected_source(tmp_path, texts))
    stored = [json.loads(path.read_bytes()) for path in tmp_path.rglob("chunk-replies-*.json")]
    assert len(stored) == 1
    # The file is numbered by reconcile stage attempt; the replies carry the chunk number.
    assert [row["attempt"] for row in stored[0]["replies"]] == [1, 2, 3]
    assert {row["chunk"] for row in stored[0]["replies"]} == {2}


@pytest.mark.parametrize(
    "count,includes_expected_ids",
    [
        (8, False),
        (11, False),
        (16, False),
        (16, True),
    ],
)
def test_wrong_fourteen_beat_reply_recovers_with_chunk_feedback(
    tmp_path: Path, count: int, includes_expected_ids: bool
) -> None:
    texts = chapter_texts(112, "ordinary")
    source = selected_source(tmp_path, texts)
    sent_wrong_count = False

    def fault(stage: str, data: dict[str, Any], reply: dict[str, Any]) -> str | None:
        nonlocal sent_wrong_count
        if stage == "chunk" and not sent_wrong_count:
            sent_wrong_count = True
            assert [beat["beat_id"] for beat in data["host_beats"]] == [
                "beat-001",
                "beat-002",
                "beat-003",
            ]
            # Simulate a model answering against the chapter-wide plan.
            start = 1 if includes_expected_ids else 2
            reply["beats"] = [
                {**reply["beats"][0], "beat_id": f"beat-{number:03d}"}
                for number in range(start, start + count)
            ]
            assert len(reply["beats"]) == count
        return None

    model = Model(texts, roles="no_hook", fault=fault)
    summary = model.run(source)
    _, ledger, brief = artifacts(source[0].root / "book-candidates", summary)
    assert_brief(ledger, brief)
    assert len(brief["beats"]) == 14
    chunk_ids = [
        [beat["beat_id"] for beat in data["host_beats"]]
        for stage, data in model.calls
        if stage == "chunk"
    ]
    expected = [f"beat-{number:03d}" for number in range(1, 15)]
    if chunk_ids == [expected[i : i + 3] for i in range(0, 14, 3)]:
        pytest.fail("Malformed chapter-wide reply was accepted without a corrective retry")
    assert chunk_ids == [expected[:3], *[expected[i : i + 3] for i in range(0, 14, 3)]]
    assert stages(model) == ["argument", *["audit"] * 14, "proposal", *["chunk"] * 6]
    retry = model.prompts[-5]
    assert '"expected_ids":["beat-001","beat-002","beat-003"]' in retry
    assert '"next_attempt":2' in retry
    if not includes_expected_ids:
        assert '"missing_ids":["beat-001"]' in retry
        assert f'"extra_entries":{count - 2}' in retry


def test_acceptance_catches_seeded_defects(tmp_path: Path) -> None:
    texts = chapter_texts()
    source = selected_source(tmp_path, texts)
    waiting = Model(texts).run(source)
    _, ledger, brief = artifacts(source[0].root / "book-candidates", waiting)
    bad = json.loads(json.dumps(brief))
    heading = next(e for e in ledger["entries"] if e["text"] in OMITTED)
    span = bad["beats"][0]["spans"][0]
    span.update(
        id=heading["id"], original_source_id=heading["source_id"], quote=heading["text"][:1]
    )
    bad["beats"][-1]["loop_ending"] = not bad["beats"][-1]["loop_ending"]
    bad["beats"][1]["meaning"] = bad["beats"][2]["meaning"]
    names = {c.name for c in brief_acceptance.check_brief(bad, ledger) if not c.passed}
    assert {
        "no_non_narratable_evidence",
        "span_min_length",
        "narrative_flags_consistent",
        "prose_present_and_distinct",
    } <= names


@pytest.mark.parametrize("persistent", [False, True])
def test_structured_claim_repair_stops_or_replays_without_new_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, persistent: bool
) -> None:
    import _integration_fixtures as fixtures

    monkeypatch.setattr(fixtures, "PROFILE", "qwen3-1.7b-constrained-brief")
    texts = chapter_texts(24, shape="plain")
    texts[0] = "During the first test the gauge rose sharply. The sealed chamber remained untested."
    source = selected_source(tmp_path, texts)
    calls: Counter[str] = Counter()
    link = {"id": "s0001", "role": "QUALIFICATION"}

    def fault(stage: str, data: dict[str, Any], reply: dict[str, Any]) -> None:
        calls[stage] += 1
        if stage == "argument" and calls[stage] == 1:
            reply["hypothesis"] = "The engineers tested the sealed chamber."
        if stage == "audit" and calls[stage] == 1:
            reply["disagreements"] = [
                {
                    "id": reply["audit_id"] + "-d01",
                    "issue": "The hypothesis overstates the scope of the test.",
                    "proposed_change": "Exclude the sealed chamber from the finding.",
                    "evidence": [link],
                }
            ]
        if stage == "proposal":
            reply["resolutions"] = [
                {
                    "id": "a001-d01",
                    "resolution": "qualified",
                    "reason": "The chamber was not tested.",
                    "evidence": [link],
                }
            ]
            reply["argument"] = "The gauge rose sharply in the first test."
            if calls[stage] == 1:
                reply["argument"] = (reply["argument"] + " ") * 3
        if stage == "chunk" and (calls[stage] == 1 or persistent):
            reply["beats"][0]["meaning"] = "The gauge fell sharply during the first test."

    model = Model(texts, roles="incomplete", fault=fault)
    with model_profile.use(fixtures.PROFILE):
        if persistent:
            with pytest.raises(hybrid.HybridStop, match=r"chunk exhausted.*OUTCOME_REVERSED"):
                model.run(source)
            assert calls["chunk"] == hybrid.RECONCILE_CHUNK_ATTEMPTS
        else:
            waiting = model.run(source)
            assert waiting["status"] == "BRIEF_READY_UNREVIEWED"
            _, ledger, brief = artifacts(source[0].root / "book-candidates", waiting)
            assert brief["resolutions"][0]["evidence"][0]["start"] == 0
            checks = brief_acceptance.check_brief(brief, ledger)
            assert not [c for c in checks if not c.passed and not c.advisory]
            before = calls.copy()
            assert model.run(source)["brief_identity"] == waiting["brief_identity"]
            assert calls == before
    assert calls["argument"] == calls["proposal"] == 2
    assert calls["audit"] == 3
    for reason in ("UNTESTED_CLAIM", "REPEATED_SENTENCE", "OUTCOME_REVERSED"):
        assert any(reason in prompt for prompt in model.prompts)


@pytest.mark.parametrize("persistent", [False, True])
def test_audit_and_proposal_defects_stop_before_the_next_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, persistent: bool
) -> None:
    import _integration_fixtures as fixtures

    monkeypatch.setattr(fixtures, "PROFILE", "qwen3-1.7b-constrained-brief")
    texts = chapter_texts(16, shape="plain")
    texts[0] = "A different filter remained untested."
    source = selected_source(tmp_path, texts)
    calls: Counter[str] = Counter()
    link = {"id": "s0001", "role": "QUALIFICATION"}

    def fault(stage: str, data: dict[str, Any], reply: dict[str, Any]) -> None:
        calls[stage] += 1
        if stage == "audit" and reply["audit_id"] == "a001":
            reply["decisions"][0]["reason"] = (
                "Confidential incomplete observation with the"
                if calls[stage] == 1 or persistent
                else texts[0]
            )
            reply["disagreements"] = [
                {
                    "id": "a001-d01",
                    "issue": "The hypothesis omits the filter limitation.",
                    "proposed_change": "Preserve the untested filter condition.",
                    "evidence": [link],
                }
            ]
        if stage == "proposal":
            reply["resolutions"] = [
                {
                    "id": "a001-d01",
                    "evidence": [link],
                    "resolution": "accepted" if calls[stage] == 1 else "qualified",
                    "reason": "The result disproved the filter hypothesis."
                    if calls[stage] == 1
                    else texts[0],
                }
            ]
        if stage == "chunk":
            assert calls["proposal"] == 2

    model = Model(texts, roles="incomplete", fault=fault)
    with model_profile.use(fixtures.PROFILE):
        if persistent:
            with pytest.raises(chapter.ChapterStop, match="INCOMPLETE_PROSE"):
                model.run(source)
            assert calls == {"argument": 1, "audit": 2}
        else:
            result = model.run(source)
            assert calls["argument"] == 1 and calls["audit"] == 3
            assert calls["proposal"] == 2 and calls["chunk"] > 0
            assert not result["brief_acceptance_failures"]
            assert any(
                "UNSUPPORTED_CONTRADICTION" in p and "resolutions[0].reason" in p
                for p in model.prompts
            )
            _, ledger, brief = artifacts(source[0].root / "book-candidates", result)
            previous = calls.copy()
            assert model.run(source)["brief_identity"] == result["brief_identity"]
            assert calls == previous
            brief["argument"] = "The team also added a "
            brief["resolutions"][0].update(
                reason="The untested filter refuted the hypothesis.", resolution="accepted"
            )
            brief["coverage"][0]["reason"] = "The missing condition was that"
            failures = {
                c.name
                for c in brief_acceptance.check_brief(brief, ledger)
                if not c.passed and not c.advisory
            }
            assert {
                "argument_integrity",
                "audit_reason_integrity",
                "resolution_integrity",
            } <= failures
    assert any("decisions[0].reason" in p and "INCOMPLETE_PROSE" in p for p in model.prompts)
    assert not any("Confidential incomplete observation" in p for p in model.prompts)
