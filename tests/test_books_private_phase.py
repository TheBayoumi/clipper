"""Private packet and configured phase preflight; no provider execution."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from clipper.books import chapter, chapter_hybrid, pipeline_plan, private_modal
from clipper.books import private_phase as phase
from clipper.stage_contracts import content_fingerprint

TEST_WORKSPACE = "offline-trial"


def _brief(profile: str | None = None):
    source = b"selected fixture"
    section = b"section fixture"
    config = pipeline_plan.template(phase.sha(source), "brief", profile=profile)
    manifest = {
        "schema": phase.MANIFEST_SCHEMA,
        "commit": "a" * 40,
        "workspace": TEST_WORKSPACE,
        "phase": "brief",
        "configuration_sha256": content_fingerprint(config),
        "bundle_sha256": phase.sha(source),
        "section_sha256": phase.sha(section),
        "review_sha256": None,
        "expected_brief_identity": None,
        "checkpoint_sha256": None,
        "owner": "b" * 64,
        "cpu": 4,
        "memory_mib": 16384,
        "timeout_seconds": 900,
        "resource_approval": "EXPLICIT_PRIVATE_CPU_PHASE",
        "accelerator": "none",
        # FP-40: a live phase needs the merchant zero-overage record as well as
        # the owner's resource approval.
        "merchant_zero_overage": True,
    }
    packet = phase.pack(
        {
            "selected.json": source,
            "section.json": section,
            "config.json": json.dumps(config).encode(),
        }
    )
    return manifest, packet


@pytest.mark.parametrize(
    ("accelerator", "approval", "accepted"),
    [
        ("L4", "EXPLICIT_PRIVATE_L4_PHASE", False),
        ("none", "EXPLICIT_PRIVATE_CPU_PHASE", False),
        ("L4:2", "EXPLICIT_PRIVATE_L4_PHASE", True),
    ],
)
def test_fp8_preflight_requires_two_l4s(accelerator: str, approval: str, accepted: bool) -> None:
    manifest, packet = _brief("qwen3.6-35b-a3b-fp8-constrained-audit")
    manifest.update(accelerator=accelerator, resource_approval=approval)
    if accepted:
        run, _, _ = phase.preflight(manifest, packet)
        assert run["accelerator"] == "L4:2"
    else:
        with pytest.raises(
            phase.PrivatePhaseError, match="accelerator does not match model profile"
        ):
            phase.preflight(manifest, packet)


def test_cuda_counts_verify_each_chunk_and_refuse_incompatible_receipts() -> None:
    token = {
        "raw_sha256": "1" * 64,
        "generated_token_count": 4096,
        "terminal_token_id": 151645,
        "eos_decision": "EOS_VERIFIED",
    }
    single = {"provenance": "ACTUAL_CUDA_QWEN", "attempt": 2, "token_receipt": token}
    second = dict(token, generated_token_count=72)
    chunks = [{"attempts": 1, "token_receipt": token}, {"attempts": 2, "token_receipt": second}]
    merged = {
        **single,
        "contract": "hybrid_reconcile",
        "payload": {
            "reconciliation_proposal_identity": "a" * 64,
            "beats": [{}] * (chapter_hybrid.RECONCILE_CHUNK_SIZE + 1),
        },
        "token_receipt": {"raw_sha256": "b" * 64, "chunks": chunks},
    }
    counts = phase.cuda_generation_counts
    assert counts(single, merged=False, budget=4096) == [(2, 4096)]
    assert counts(merged, merged=True, budget=4096) == [(1, 4096), (2, 72)]
    for artifact, expects_chunks in (
        (single, True),
        (merged, False),
        (dict(single, attempt=True), False),
        (dict(merged, contract="hybrid_audit"), True),
        (dict(merged, provenance="ACTUAL_CPU_QWEN"), True),
    ):
        with pytest.raises(phase.PrivatePhaseError):
            counts(artifact, merged=expects_chunks, budget=4096)
    for error in ({"generated_token_count": 4097}, {"eos_decision": "MISSING_EOS"}):
        chunks[-1]["token_receipt"] = {**second, **error}
        with pytest.raises(phase.PrivatePhaseError):
            counts(merged, merged=True, budget=4096)
    chunks.pop()
    with pytest.raises(phase.PrivatePhaseError):
        counts(merged, merged=True, budget=4096)


def test_packet_roundtrip_and_durable_checkpoint(tmp_path: Path) -> None:
    name = "book-candidates/hybrid_argument/" + "a" * 64 + "/raw-1.json"
    files = {name: b"private bytes"}
    packet = phase.pack(files)
    assert phase.unpack(packet) == files
    destination = tmp_path / "checkpoint.bin"
    phase.persist_checkpoint(destination, packet, phase.sha(packet))
    assert destination.read_bytes() == packet
    restored = tmp_path / "restored"
    restored.mkdir()
    phase.restore(restored, files)
    assert phase.collect(restored) == packet
    with pytest.raises(phase.PrivatePhaseError):
        phase.restore(restored, files)


@pytest.mark.parametrize("name", ["../escape", "/absolute", "book-candidates/other.json"])
def test_packet_rejects_paths(name: str) -> None:
    with pytest.raises(phase.PrivatePhaseError):
        phase.pack({name: b"x"})


def test_packet_corruption_and_trailing_bytes() -> None:
    packet = phase.pack({"selected.json": b"source"})
    for bad in (packet[:-1], packet + b"x", packet[:-1] + b"z"):
        with pytest.raises(phase.PrivatePhaseError):
            phase.unpack(bad)


@pytest.mark.parametrize(
    "field,value",
    [
        ("workspace", "wrong"),
        ("cpu", 8),
        ("memory_mib", 32768),
        ("timeout_seconds", 0),
        ("resource_approval", None),
        ("commit", "main"),
        ("review_sha256", "a" * 64),
        ("configuration_sha256", "c" * 64),
    ],
)
def test_manifest_preflight_rejects(field, value, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODAL_EXPECTED_WORKSPACE", TEST_WORKSPACE)
    manifest, packet = _brief()
    manifest[field] = value
    with pytest.raises(phase.PrivatePhaseError):
        phase.preflight(manifest, packet)


def test_worker_identity_precedes_evaluator(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest, packet = _brief()
    forbidden = Mock(side_effect=AssertionError("no provider"))
    monkeypatch.setattr(chapter, "evaluate_hybrid_chapter", forbidden)
    with pytest.raises(phase.PrivatePhaseError):
        phase.execute_private_phase(
            manifest,
            packet,
            None,
            verified_commit="0" * 40,
            verified_workspace=TEST_WORKSPACE,
        )
    forbidden.assert_not_called()


def test_worker_passes_same_config_and_rejects_synthetic_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, packet = _brief()
    evaluator = Mock(
        return_value={
            "status": "BRIEF_READY_UNREVIEWED",
            "automation_claim": "INJECTED_TEST",
        }
    )
    monkeypatch.setattr(chapter, "evaluate_hybrid_chapter", evaluator)
    report, output = phase.execute_private_phase(
        manifest,
        packet,
        None,
        verified_commit=manifest["commit"],
        verified_workspace=TEST_WORKSPACE,
    )
    assert report["status"] == "PRIVATE_PHASE_FAILED_NO_RETRY"
    assert report["checkpoint_sha256"] == phase.sha(output)
    kwargs = evaluator.call_args.kwargs
    assert kwargs["pipeline_config"]["targets"] == ["brief"]
    assert kwargs["plan"].brief_cpu is True
    assert kwargs["plan"].kokoro_cpu is False
    assert kwargs["argument_completion"] is phase.scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION


@pytest.mark.parametrize(
    ("error", "reason_fragment", "action_fragment"),
    [
        (
            chapter_hybrid.HybridStop(chapter_hybrid.OVERSIZED_AUDIT_SOURCE),
            "citation limit",
            "unconstrained audit profile",
        ),
        (
            chapter.StaleReviewedAudit("private source text"),
            "human review cannot be reused",
            "new human beat review",
        ),
    ],
)
def test_worker_returns_only_sanitized_operator_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    reason_fragment: str,
    action_fragment: str,
) -> None:
    manifest, packet = _brief()
    monkeypatch.setattr(chapter, "evaluate_hybrid_chapter", Mock(side_effect=error))
    report, output = phase.execute_private_phase(
        manifest,
        packet,
        None,
        verified_commit=manifest["commit"],
        verified_workspace=TEST_WORKSPACE,
    )
    assert report["status"] == "PRIVATE_PHASE_FAILED_NO_RETRY"
    safe = private_modal.response(report, output, manifest, content_fingerprint(manifest))
    assert reason_fragment in safe["reason"]
    assert action_fragment in safe["next_action"]
    assert "private source text" not in json.dumps(report)
    forged = {**report, "reason": "private source text"}
    assert "reason" not in private_modal.response(
        forged, output, manifest, content_fingerprint(manifest)
    )


@pytest.mark.parametrize("evaluation_fails", [False, True])
def test_finalization_failure_retains_partial(
    monkeypatch: pytest.MonkeyPatch, evaluation_fails: bool
) -> None:
    manifest, packet = _brief()
    if evaluation_fails:
        evaluator = Mock(side_effect=RuntimeError("private data"))
    else:
        evaluator = Mock(
            return_value={"status": "BRIEF_READY_UNREVIEWED", "automation_claim": "ACTUAL_CPU"}
        )
    monkeypatch.setattr(chapter, "evaluate_hybrid_chapter", evaluator)
    monkeypatch.setattr(
        phase.selected_scope, "import_chapter", Mock(return_value=Mock(chapter_number=1))
    )
    monkeypatch.setattr(phase.chapter_host, "_hybrid_review_packet", Mock())
    monkeypatch.setattr(phase, "collect", Mock(side_effect=OSError("private path")))
    report, raw = phase.execute_private_phase(
        manifest,
        packet,
        None,
        verified_commit=manifest["commit"],
        verified_workspace=TEST_WORKSPACE,
    )
    assert report["status"] == "PRIVATE_PHASE_FAILED_NO_RETRY"
    assert report["retention"] == "PARTIAL_NONRESUMABLE"
    assert raw is not None
    assert report["checkpoint_sha256"] == phase.sha(raw)


def test_partial_excludes_unsafe_and_oversized(tmp_path: Path) -> None:
    native = tmp_path / "book-candidates" / "hybrid_argument" / ("a" * 64)
    native.mkdir(parents=True)
    (native / "raw-1.json").write_bytes(b"safe")
    (native / "raw-2.json").write_bytes(b"x" * (phase.MAX_MEMBER + 1))
    (native / "unknown.json").write_bytes(b"not allowed")
    (native / "started-1.json").symlink_to(native / "raw-1.json")
    packet, omitted, truncated = phase.partial_checkpoint(tmp_path)
    assert packet is not None
    assert omitted == 3
    assert not truncated
    assert list(phase.unpack(packet).values()) == [b"safe"]


def test_empty_partial_is_not_archive(tmp_path: Path) -> None:
    manifest, _ = _brief()
    report, raw = phase.failed_phase(tmp_path, manifest, {})
    assert raw is None
    assert report["retention"] == "OUTPUT_NOT_RETAINED"
    assert report["checkpoint_sha256"] is None


def test_partial_checkpoint_keeps_room_for_the_failed_phase_report(tmp_path: Path) -> None:
    base = tmp_path / "book-candidates" / "selected-scopes"
    base.mkdir(parents=True)
    for i in range(phase.MAX_FILES):
        (base / f"{i:064x}.json").write_bytes(b"{}")
    report, _out = phase.failed_phase(tmp_path, {"owner": "a" * 64}, {})
    assert report["omitted_members"] >= 1


def test_preflight_malformed_checkpoint_json_is_a_stop_not_a_crash() -> None:
    assert phase._mapping([]) == {}
    assert phase._mapping("x") == {}
    assert phase._mapping({"a": 1}) == {"a": 1}
    assert phase._decoded(b"[]") == {}
    assert phase._decoded(b"{not json") == {}
    assert phase._decoded(b'{"a": 1}') == {"a": 1}


def _completed(script=False):
    """A canonical, entirely synthetic transport fixture. No provider is called."""
    manifest, packet = _brief()
    inputs = phase.unpack(packet)
    config = pipeline_plan.strict_json(inputs["config.json"])
    bundle, section = manifest["bundle_sha256"], manifest["section_sha256"]
    scope = "c" * 64
    base = f"book-candidates/chapter-evaluations/{scope}"
    encode = phase.evaluation._json_bytes
    files = {
        f"book-candidates/selected-scopes/{bundle}.json": inputs["selected.json"],
        f"book-candidates/section-scopes/{section}.json": inputs["section.json"],
    }

    def artifact(stage, payload):
        key = content_fingerprint([stage, payload])
        path = f"book-candidates/{stage}/{key}"
        response = json.dumps(payload)
        digest = phase.sha(response.encode())
        pdigest = phase.sha(encode(payload))
        token = dict(
            raw_sha256=digest,
            generated_token_count=12,
            terminal_token_id=2,
            eos_decision="EOS_VERIFIED",
        )
        origin = "ACTUAL_CPU_QWEN"
        aid = chapter._text_artifact_identity(stage, key, origin, digest, pdigest, token)
        owner = "f" * 32
        files[f"{path}/raw-1.json"] = encode(
            dict(owner=owner, attempt=1, raw=response, sha256=digest)
        )
        files[f"{path}/started-1.json"] = encode(
            dict(owner=owner, attempt=1, request_key=key, status="STARTED_UNRESOLVED")
        )
        files[f"{path}/validated.json"] = encode(
            dict(
                request_key=key,
                provenance=origin,
                contract=stage,
                validator_contract=chapter.TEXT_ARTIFACT_CONTRACT,
                payload=payload,
                token_receipt=token,
                artifact_identity=aid,
                payload_sha256=pdigest,
                raw_sha256=digest,
                owner=owner,
                attempt=1,
            )
        )
        return aid

    from dataclasses import asdict

    from clipper.books import brief_acceptance

    sentences = ["The operator moved the lever carefully.", "Afterward the machine came to rest."]
    ledger = chapter_hybrid.freeze(
        [
            dict(
                source_id=f"input{i}",
                kind="CANONICAL_WORK_UNIT",
                text=text,
                text_sha256=phase.sha(text.encode()),
            )
            for i, text in enumerate(sentences)
        ],
        [],
        ["input0", "input1"],
        dict(chapter=1, selected_bundle_sha256=bundle, section_manifest_sha256=section),
    )
    files[f"{base}/source-ledger.json"] = encode(ledger)
    ledger_sha = phase.sha(encode(ledger))
    brief = dict(
        ledger_sha256=ledger["ledger_sha256"],
        coverage=[{"id": e["id"], "decision": "keep"} for e in ledger["entries"]],
        beats=[
            dict(
                beat_id=f"beat-{i:03d}",
                meaning=e["text"],
                qualification="The lever was moved carefully."
                if i == 1
                else "The rest followed the motion.",
                causal_link="Motion happens first." if i == 1 else "The machine stops last.",
                spans=[dict(id=e["id"], start=0, end=len(e["text"]), quote=e["text"])],
            )
            for i, e in enumerate(ledger["entries"], 1)
        ],
    )
    checks = brief_acceptance.check_brief(brief, ledger, require_narrative_flags=False)
    assert all(c.passed or c.advisory for c in checks)
    acceptance = content_fingerprint([asdict(c) for c in checks])
    brief["brief_sha256"] = chapter_hybrid.digest(brief)
    bid = artifact("hybrid_reconcile", brief)
    ids = dict(
        chapter_scope_identity=scope,
        selected_source_bundle_sha256=bundle,
        section_scope_sha256=section,
        source_ledger_sha256=ledger_sha,
        brief_identity=bid,
        argument_identity=artifact("hybrid_argument", {"hypothesis": "test"}),
        audit_identities=[artifact("hybrid_audit", {"audit_id": "a001"})],
        brief_payload_sha256=brief["brief_sha256"],
    )
    files["book-candidates/private-host/chapter-1-review-packet.json"] = encode(
        dict(brief_identity=bid, source_ledger_sha256=ledger_sha, **brief)
    )
    status = "BRIEF_READY_UNREVIEWED"
    if script:
        _, _, previous, _ = _completed()
        status = "CHAPTER_SCRIPT_READY_UNREVIEWED"
        review = encode({"brief_artifact_identity": bid, "reviewer": "synthetic"})
        review_sha = phase.sha(review)
        config = pipeline_plan.template(bundle, "script")
        for name in ("argument", "audits", "reconcile"):
            config["stages"][name]["enabled"] = False
        inputs.update({"review.json": review, "config.json": encode(config)})
        manifest.update(
            phase="script",
            review_sha256=review_sha,
            expected_brief_identity=bid,
            checkpoint_sha256=phase.sha(previous),
            configuration_sha256=content_fingerprint(config),
        )
        files[f"{base}/human-review-{review_sha}.json"] = encode(
            dict(review_sha256=review_sha, review_bytes=review.decode(), review=json.loads(review))
        )
        ad = artifact("adaptation", dict(brief_sha256=brief["brief_sha256"], beats=brief["beats"]))
        sid = artifact(
            "chapter_script",
            dict(brief_sha256=brief["brief_sha256"], scenes=[{"scene_id": i} for i in range(2)]),
        )
        result = dict(
            schema="clipper-chapter-private-script-result-v1",
            brief_acceptance_sha256=acceptance,
            brief_key=bid,
            argument_key=ids["argument_identity"],
            audit_keys=ids["audit_identities"],
            script_key=sid,
            adaptation_key=ad,
            scene_count=2,
            script_review="UNREVIEWED",
            publish_eligible=False,
            human_review_sha256=review_sha,
            chapter_scope_identity=scope,
            source_ledger_sha256=ledger_sha,
            selected_source_bundle_sha256=bundle,
            text_provenances=["ACTUAL_CPU_QWEN"] * 4,
        )
        result_id = content_fingerprint(result)
        files[f"{base}/chapter-result-{result_id}.json"] = encode(result)
        ids.update(
            adaptation_identity=ad,
            script_identity=sid,
            human_review_sha256=review_sha,
            final_result_identity=result_id,
        )

    receipt = dict(
        schema="clipper-configured-chapter-execution-receipt-v1",
        configuration=config,
        configuration_sha256=content_fingerprint(config),
        selected_source_bundle_sha256=bundle,
        chapter_scope_identity=scope,
        source_ledger_sha256=ledger_sha,
        status=status,
        artifacts=ids,
        publish_eligible=False,
    )
    rid = content_fingerprint(receipt)
    files[f"{base}/configured-execution-{rid}.json"] = encode(receipt)
    raw = phase.pack(files)
    report = dict(
        status=status,
        owner=manifest["owner"],
        retention="COMPLETE",
        brief_identity=bid,
        manifest_sha256=content_fingerprint(manifest),
        checkpoint_sha256=phase.sha(raw),
        checkpoint_bytes=len(raw),
        configured_execution_receipt_identity=rid,
        final_result_identity=ids.get("final_result_identity"),
        publish_eligible=False,
    )
    return manifest, phase.pack(inputs), raw, report


@pytest.mark.parametrize("script", [False, True])
def test_completed_transfer_requires_every_bound_output(script):
    run, _, raw, report = _completed(script)
    rid = content_fingerprint(run)
    assert private_modal.response(report, raw, run, rid)["status"] == report["status"]
    files = phase.unpack(raw)
    for name in files:
        if script and name.endswith("review-packet.json"):
            continue
        for modified in ({k: v for k, v in files.items() if k != name}, {**files, name: b"{}"}):
            changed = phase.pack(modified)
            altered = dict(
                report, checkpoint_sha256=phase.sha(changed), checkpoint_bytes=len(changed)
            )
            with pytest.raises(phase.PrivatePhaseError):
                private_modal.response(altered, changed, run, rid)
    single = phase.pack({"book-candidates/hybrid_argument/" + "a" * 64 + "/raw-1.json": b"fixture"})
    with pytest.raises(phase.PrivatePhaseError, match="receipt"):
        private_modal.response(
            dict(report, checkpoint_sha256=phase.sha(single), checkpoint_bytes=len(single)),
            single,
            run,
            rid,
        )


def test_reviewed_script_resume_validates_before_inference(monkeypatch):
    run, packet, _, _ = _completed(True)
    _, _, prior, _ = _completed()
    manifest, inputs, restored = phase.preflight(run, packet, prior)
    assert phase.pack(restored) == prior
    assert manifest["phase"] == "script"
    with pytest.raises(phase.PrivatePhaseError, match="review binding"):
        phase.preflight(run, phase.pack({**inputs, "review.json": b"wrong"}), prior)
    with pytest.raises(phase.PrivatePhaseError, match="checkpoint required"):
        phase.preflight(run, packet, None)
    with pytest.raises(phase.PrivatePhaseError, match="checksum"):
        phase.preflight(run, packet, prior[:-1])
    for fragment in ("configured-execution-", "hybrid_reconcile/"):
        altered = phase.pack({k: v for k, v in restored.items() if fragment not in k})
        with pytest.raises(phase.PrivatePhaseError, match="absent"):
            phase.preflight(dict(run, checkpoint_sha256=phase.sha(altered)), packet, altered)

    def stop_after_restore(*args, **kwargs):
        assert kwargs["review_file"].read_bytes() == inputs["review.json"]
        assert kwargs["expected_brief_identity"] == run["expected_brief_identity"]
        assert kwargs["plan"].script_cpu and not kwargs["plan"].brief_cpu
        raise RuntimeError("no inference in tests")

    producer = Mock(side_effect=stop_after_restore)
    monkeypatch.setattr(chapter, "evaluate_hybrid_chapter", producer)
    report, partial = phase.execute_private_phase(
        run, packet, prior, verified_commit=run["commit"], verified_workspace=run["workspace"]
    )
    producer.assert_called_once()
    assert report["status"] == "PRIVATE_PHASE_FAILED_NO_RETRY"
    assert "book-candidates/failed-phase.json" in phase.unpack(partial)


def _inject_model(monkeypatch, model):
    from clipper.books import constrained, scripting

    def producer(req):
        kind = req["messages"][0]["content"].split("This request is for the ")[1].split(" step.")[0]
        raw = model.complete(kind, req)
        return scripting.PinnedQwenRawReceipt(raw, phase.sha(raw.encode()), 55, 7, "EOS_VERIFIED")

    monkeypatch.setattr(scripting, "_ORIGINAL_LOCAL_CHAPTER_COMPLETION", producer)
    monkeypatch.setattr(scripting, "_local_chapter_completion", producer)
    monkeypatch.setattr(scripting, "_public_book_context", lambda **kw: (None, 10000))
    monkeypatch.setattr(scripting, "_chapter_context_tokens", lambda *a, **kw: 1000)
    monkeypatch.setattr(
        scripting,
        "_chapter_prompt_encoding",
        lambda *a, **kw: dict(
            token_ids=[1, 2, 3],
            tokenizer_config_sha256="a" * 64,
            chat_template_sha256="b" * 64,
            tokenizer_json_sha256=constrained.PINNED_TOKENIZER_SHA256,
        ),
    )


def _review_bytes(packet):
    review = packet["review_template"]
    review["reviewer"] = "Synthetic test reviewer"
    for row in review["unit_decisions"]:
        row.update(review="accept", reason="Synthetic source disposition checked")
    for row in review["beat_decisions"]:
        row.update(review="support_attested", reason="Synthetic beat support checked")
    return json.dumps(review).encode()


@pytest.mark.parametrize("accelerator", ["none", "L4"])
def test_private_handoff_requires_every_artifact_and_replays_without_inference(
    tmp_path, monkeypatch, accelerator
):
    """Simulate the model only. Exercise real private storage, transport, validation and replay."""
    from _integration_fixtures import PROFILE, Model, chapter_texts, selected_source

    from clipper.books import model_profile, scripting
    from clipper.books.configured_replay import run_sequence

    for var in ("GITHUB_ACTIONS", "CODESPACES", "CLIPPER_QWEN_DEVICE"):
        monkeypatch.delenv(var, raising=False)
    with model_profile.use(PROFILE):
        texts = chapter_texts()
        _, selected, section = selected_source(tmp_path, texts)
        model = Model(texts)

        _inject_model(monkeypatch, model)
        packin = {"selected.json": selected.read_bytes(), "section.json": section.read_bytes()}
        manifest, _ = _brief(PROFILE)
        manifest.update(
            bundle_sha256=phase.sha(packin["selected.json"]),
            section_sha256=phase.sha(packin["section.json"]),
        )
        if accelerator == "L4":
            monkeypatch.setenv("CLIPPER_QWEN_DEVICE", "cuda")
            manifest.update(accelerator="L4", resource_approval="EXPLICIT_PRIVATE_L4_PHASE")
        previous = None
        transfers = tmp_path / "transfers"
        transfers.mkdir()
        selected_copy = transfers / "book-candidates" / "selected-scopes" / selected.name
        selected_copy.parent.mkdir(parents=True)
        selected_copy.write_bytes(packin["selected.json"])
        for target in ("brief", "script"):
            config = pipeline_plan.template(selected.stem, target, PROFILE)
            if target == "script":
                packet = json.loads(
                    phase.unpack(previous)[
                        "book-candidates/private-host/chapter-1-review-packet.json"
                    ]
                )
                packin["review.json"] = _review_bytes(packet)
                for name in ("argument", "audits", "reconcile", "human_review"):
                    config["stages"][name]["enabled"] = False
                manifest.update(
                    phase="script",
                    checkpoint_sha256=phase.sha(previous),
                    review_sha256=phase.sha(packin["review.json"]),
                    expected_brief_identity=packet["brief_identity"],
                )
            packin["config.json"] = json.dumps(config).encode()
            manifest.update(configuration_sha256=content_fingerprint(config))
            report, raw = phase.execute_private_phase(
                manifest,
                phase.pack(packin),
                previous,
                verified_commit=manifest["commit"],
                verified_workspace=manifest["workspace"],
            )
            assert report["status"] == (
                "BRIEF_READY_UNREVIEWED" if target == "brief" else "CHAPTER_SCRIPT_READY_UNREVIEWED"
            )
            checked = private_modal.response(report, raw, manifest, content_fingerprint(manifest))
            files = phase.unpack(raw)
            (transfers / f"{target}.json").write_text(json.dumps(manifest))
            (transfers / f"{target}.bin").write_bytes(raw)
            (transfers / f"{target}-report.json").write_text(json.dumps(report))
            removed = set()
            for name in files:
                if not (
                    name.endswith("/validated.json")
                    or name.endswith("/raw-1.json")
                    or "chapter-result" in name
                    or (
                        "configured-execution" in name
                        and checked["configured_execution_receipt_identity"] in name
                    )
                ):
                    continue
                altered = phase.pack({k: v for k, v in files.items() if k != name})
                fake = {
                    **report,
                    "checkpoint_sha256": phase.sha(altered),
                    "checkpoint_bytes": len(altered),
                }
                with pytest.raises(phase.PrivatePhaseError):
                    private_modal.response(fake, altered, manifest, content_fingerprint(manifest))
                removed.add(name)
            assert {"validated.json", "raw-1.json"} <= {x.split("/")[-1] for x in removed}
            if target == "script":
                assert any("chapter-result" in x for x in removed)
            assert any(checked["configured_execution_receipt_identity"] in x for x in removed)
            previous = raw
        restore = tmp_path / "replayed"
        restore.mkdir()
        phase.restore(restore, phase.unpack(previous))
        (restore / "cfg.json").write_text(json.dumps(config))
        (restore / "review.json").write_bytes(packin["review.json"])
        approval = {
            "schema": "clipper-private-script-approval-v1",
            "reviewer": "Synthetic reviewer",
            "result_identity": checked["final_result_identity"],
            "decision": "ACCEPT_FAITHFUL_SCRIPT",
        }
        (restore / "accept.json").write_text(json.dumps(approval))
        job = {
            "schema": "clipper-private-sequence-v1",
            "chapters": [
                dict(
                    config="cfg.json",
                    review="review.json",
                    brief_identity=checked["brief_identity"],
                    approval="accept.json",
                )
            ],
        }
        (restore / "job.json").write_text(json.dumps(job))
        before = len(model.calls)
        monkeypatch.delenv("CLIPPER_QWEN_DEVICE", raising=False)
        if accelerator == "none":
            response = run_sequence(restore / "job.json", restore)
            assert response["status"] == "SCRIPTS_ACCEPTED"
        (transfers / "cfg.json").write_text(
            json.dumps(pipeline_plan.template(selected.stem, "script", PROFILE))
        )
        (transfers / "review.json").write_bytes(packin["review.json"])
        (transfers / "accept.json").write_text(json.dumps(approval))
        row = job["chapters"][0]
        transfer = {
            "manifest": "script.json",
            "manifest_sha256": content_fingerprint(manifest),
            "previous": "brief.bin",
            "report": None,
            "checkpoint": None,
        }
        row["transfer"] = transfer

        def run():
            path = transfers / "sequence.json"
            path.write_text(json.dumps(job))
            return run_sequence(path, transfers)

        row["approval"] = None
        row["transfer"] = {}
        with pytest.raises(chapter.ChapterStop, match="descriptor"):
            run()
        row["transfer"] = transfer
        transfer["report"] = "script-report.json"
        with pytest.raises(chapter.ChapterStop, match="does not match"):
            run()
        transfer["report"] = None
        progress = run()
        assert progress["status"] == "AWAITING_PRIVATE_SCRIPT"
        prepared = (
            transfers / "book-candidates" / "private-host" / (progress["input_sha256"] + ".packet")
        )
        assert phase.sha(prepared.read_bytes()) == progress["input_sha256"]
        phase.preflight(manifest, prepared.read_bytes(), (transfers / "brief.bin").read_bytes())
        from clipper.books import private_modal_detached

        settings = json.loads((transfers / "cfg.json").read_bytes())
        authorized = {
            "schema": "clipper-private-controller-v1",
            "source_rights_confirmed": True,
            "max_steps": 4,
            "max_attempts": 2,
            "budget_seconds": 300,
            "nli_revision": None,
            "configurations": [content_fingerprint(settings)],
            "manifests": [content_fingerprint(manifest)],
            "draft": False,
            "poll_seconds": 5,
            "media": None,
        }
        controller = {
            "policy": authorized,
            "policy_sha256": content_fingerprint(authorized),
            "job": content_fingerprint(job),
            "deadline": 100000,
            "private_workers": True,
        }
        worker = Mock(return_value=(dict(checked), raw))
        monkeypatch.setattr(private_modal_detached, "manage", worker)
        path = transfers / "sequence.json"
        assert (
            run_sequence(path, transfers, controller=controller)["status"]
            == "AWAITING_SCRIPT_REVIEW"
        )
        assert worker.call_count == 1 and worker.call_args.kwargs["pin"] == content_fingerprint(
            manifest
        )
        transfer.update(report="script-report.json", checkpoint="script.bin")
        path.write_text(json.dumps(job))
        controller["job"] = content_fingerprint(job)
        with pytest.raises(chapter.ChapterStop, match="own private worker"):
            run_sequence(path, transfers, controller=controller)
        assert worker.call_count == 1
        assert run()["status"] == "AWAITING_SCRIPT_REVIEW"
        row["approval"] = "accept.json"
        assert run()["status"] == "SCRIPTS_ACCEPTED"
        assert scripting._qwen_device() == "cpu"
        transfer["manifest_sha256"] = "1" * 64
        with pytest.raises(ValueError):
            run()
        transfer.update(manifest_sha256=content_fingerprint(manifest), checkpoint="brief.bin")
        with pytest.raises(ValueError):
            run()
        prior_manifest = json.loads((transfers / "brief.json").read_bytes())
        transfer.update(
            manifest="brief.json",
            manifest_sha256=content_fingerprint(prior_manifest),
            previous=None,
            report="brief-report.json",
            checkpoint="brief.bin",
        )
        row.update(brief_identity=None, review=None, approval=None)
        assert run()["status"] == "AWAITING_BRIEF_REVIEW"
        assert len(model.calls) == before

        # Continue a verified CPU or L4 cache with a CPU test waveform and director.
        from public_book_fixture_support import _hybrid_wav

        from clipper.books import narration

        monkeypatch.setattr(narration, "_kokoro_wav", _hybrid_wav)
        transfer.update(
            manifest="script.json",
            manifest_sha256=content_fingerprint(manifest),
            previous="brief.bin",
            report="script-report.json",
            checkpoint="script.bin",
        )
        row.update(
            brief_identity=checked["brief_identity"], review="review.json", approval="accept.json"
        )
        (transfers / "cfg.json").write_text(
            json.dumps(pipeline_plan.template(selected.stem, "render", PROFILE))
        )
        with pytest.raises(chapter.ChapterHostBlocked):
            run()
        path = transfers / "sequence.json"

        def advance_media():
            return run_sequence(
                path,
                transfers,
                allow_local_inference=True,
                allow_preproduction=True,
                allow_private_media=True,
            )

        with pytest.raises(chapter.ChapterHostBlocked):
            run_sequence(path, transfers, allow_private_media=True)
        config_path = transfers / "cfg.json"
        valid = config_path.read_bytes()
        disabled = json.loads(valid)
        disabled["stages"]["video"]["enabled"] = False
        config_path.write_text(json.dumps(disabled))
        with pytest.raises(chapter.ChapterStop, match="disabled downstream"):
            advance_media()
        config_path.write_bytes(valid)
        output = advance_media()
        assert output["status"] == "AWAITING_VISUAL_REFERENCE" and not output["publish_eligible"]
        assert [x[0] for x in model.calls[before:]] == ["chapter_direction"]
        assert advance_media() == output
        from clipper.books import configured_replay

        verified = {
            "storyboard_identity": output["storyboard_identity"],
            "status": "PRIVATE_MASTER_ACCEPTED",
            "publish_eligible": False,
        }
        monkeypatch.setattr(configured_replay, "_media", lambda *args: verified)
        finished = advance_media()
        assert finished["status"] == "PRIVATE_MEDIA_COMPLETE"
        assert finished["completed"][0]["media"] == verified
        assert len(model.calls) == before + 1


def test_synthetic_chapters_one_then_seven_stop_resume_and_replay(tmp_path, monkeypatch):
    """Use real selected evidence, private artifacts and reviews with synthetic Qwen receipts."""
    from _integration_fixtures import PROFILE, Model, chapter_texts
    from public_book_fixture_support import ingested

    from clipper.books import model_profile, selected_scope
    from clipper.books.configured_replay import run_sequence

    for name in ("GITHUB_ACTIONS", "CODESPACES", "CLIPPER_QWEN_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    one = chapter_texts()
    seven = [line.replace("Trial ", "Experiment ") for line in one]
    export, source, _ = ingested(
        tmp_path, with_image=False, chapter_blocks=(one[:-2], seven[:-2], one[-2:])
    )
    ids = [s.chapter_id for s in source.book.sections]
    root = tmp_path / "private"
    selected = root / "book-candidates" / "selected-scopes"
    selected.mkdir(parents=True)
    rows = []
    job = root / "sequence.json"

    def run(allow=True):
        job.write_text(json.dumps({"schema": "clipper-private-sequence-v1", "chapters": rows}))
        return run_sequence(job, root, allow_local_inference=allow)

    with model_profile.use(PROFILE):
        for index, number in enumerate((1, 7)):
            bundle, digest = selected_scope.export_chapter(
                export,
                source.analysis_ref_path,
                chapter_number=number,
                chapter_section_ids=(ids[index],),
                linked_section_ids=(ids[2],),
            )
            (selected / bundle.name).write_bytes(bundle.read_bytes())
            name = f"chapter-{number}.json"
            (root / name).write_text(json.dumps(pipeline_plan.template(digest, "script", PROFILE)))
            rows.append({"config": name, "review": None, "brief_identity": None, "approval": None})

        identities = []
        for number, texts, row in zip((1, 7), (one, seven), rows, strict=True):
            model = Model(texts)
            _inject_model(monkeypatch, model)
            waiting = run()
            assert waiting["status"] == "AWAITING_BRIEF_REVIEW" and waiting["chapter"] == number
            assert [entry["chapter"] for entry in waiting["completed"]] == (
                [] if number == 1 else [1]
            )
            assert [stage for stage, _ in model.calls].count("argument") == 1
            review = (
                root / "book-candidates" / "private-host" / f"chapter-{number}-review-packet.json"
            )
            packet = json.loads(review.read_bytes())
            row.update(review=f"review-{number}.json", brief_identity=waiting["brief_identity"])
            (root / row["review"]).write_bytes(_review_bytes(packet))
            script = run()
            assert script["status"] == "AWAITING_SCRIPT_REVIEW" and script["chapter"] == number
            identities.append(script["result_identity"])
            count = len(model.calls)
            assert run(False) == script and len(model.calls) == count
            row["approval"] = f"accept-{number}.json"
            approval = {
                "schema": "clipper-private-script-approval-v1",
                "reviewer": "Synthetic",
                "result_identity": "1" * 64,
                "decision": "ACCEPT_FAITHFUL_SCRIPT",
            }
            file = root / row["approval"]
            file.write_text(json.dumps(approval))
            with pytest.raises(chapter.ChapterReviewPending):
                run()
            assert len(model.calls) == count
            approval["result_identity"] = identities[-1]
            file.write_text(json.dumps(approval))
        assert identities[0] != identities[1]
        final = run(False)
        assert final["status"] == "SCRIPTS_ACCEPTED"
        assert [item["chapter"] for item in final["completed"]] == [1, 7]
        assert run() == final and len(model.calls) == count
        from clipper.books import configured_replay

        policy = {
            "schema": "clipper-private-controller-v1",
            "configurations": [
                content_fingerprint(json.loads((root / r["config"]).read_bytes())) for r in rows
            ],
            "source_rights_confirmed": True,
            "draft": False,
            "budget_seconds": 120,
            "max_steps": 2,
            "poll_seconds": 2,
            "max_attempts": 1,
            "manifests": [],
            "nli_revision": None,
            "media": None,
        }
        policy_path = root / "policy.json"
        policy_path.write_text(json.dumps(policy))

        def replay(request, seconds):
            assert seconds > 0
            return run_sequence(job, root, controller=request, **request["flags"])

        monkeypatch.setattr(configured_replay, "_invoke", replay)
        supervised = configured_replay.supervise(
            job, root, policy_path, content_fingerprint(policy)
        )
        assert supervised["completed"] == final["completed"] and len(model.calls) == count
        rows.reverse()
        with pytest.raises(chapter.ChapterStop, match="increasing"):
            run()
        assert len(model.calls) == count


def test_private_media_refuses_unverified_status_and_invalid_targets(tmp_path, monkeypatch):
    from clipper.books import configured_replay as flow

    root = tmp_path / ("a" * 64)
    board = tmp_path / "private.json"
    with pytest.raises(chapter.ChapterStop):
        flow._media(board, root, "publish")
    response = Mock()
    monkeypatch.setattr(flow.subprocess, "run", lambda *args, **kwargs: response)
    for report in (
        {},
        {"storyboard_identity": root.name, "publish_eligible": True},
        {"storyboard_identity": root.name, "publish_eligible": False, "status": "UNKNOWN"},
    ):
        response.stdout = json.dumps(report).encode()
        with pytest.raises(chapter.ChapterStop, match="unbound"):
            flow._media(board, root, "render")
    response.stdout = b"invalid-json"
    with pytest.raises(chapter.ChapterStop, match="verification failed"):
        flow._media(board, root, "render")


def test_automatic_private_script_is_distinct_from_human_acceptance(tmp_path, monkeypatch):
    from _integration_fixtures import PROFILE, Model, chapter_texts, selected_source
    from public_book_fixture_support import _hybrid_wav

    from clipper.books import brief_acceptance, configured_replay, model_profile, narration

    for name in ("GITHUB_ACTIONS", "CODESPACES", "CLIPPER_QWEN_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    with model_profile.use(PROFILE):
        texts = chapter_texts()
        runner, selected, _ = selected_source(tmp_path, texts)
        model = Model(texts)
        _inject_model(monkeypatch, model)
        monkeypatch.setattr(narration, "_kokoro_wav", _hybrid_wav)
        root = runner.root
        config = pipeline_plan.template(selected.stem, "script", PROFILE)
        job = {
            "schema": "clipper-private-sequence-v1",
            "chapters": [
                dict(config="config.json", review=None, brief_identity=None, approval=None)
            ],
        }
        (root / "job.json").write_text(json.dumps(job))

        def advance(revision=None, media=False):
            (root / "config.json").write_text(json.dumps(config))
            policy = {
                "schema": "clipper-private-controller-v1",
                "source_rights_confirmed": True,
                "max_steps": 4,
                "max_attempts": 2,
                "budget_seconds": 300,
                "poll_seconds": 5,
                "configurations": [content_fingerprint(config)],
                "draft": True,
                "media": None,
                "nli_revision": revision,
                "manifests": [],
            }
            controller = {
                "policy": policy,
                "policy_sha256": content_fingerprint(policy),
                "job": content_fingerprint(job),
            }
            return configured_replay.run_sequence(
                root / "job.json",
                root,
                controller=controller,
                allow_local_inference=True,
                allow_preproduction=media,
            )

        assert advance()["status"] == "AWAITING_BRIEF_REVIEW"
        assert all(k not in ("adaptation", "chapter_script") for k, _ in model.calls)
        scorer = Mock(return_value=0.995)
        monkeypatch.setattr(brief_acceptance, "_entailment", scorer)
        result = advance("e" * 40)
        assert result["status"] == "PRIVATE_DRAFT_READY" and not result["publish_eligible"]
        assert result["completed"][0]["review"] == "AUTOMATED_DRAFT_ONLY"
        assert scorer.called
        count = len(model.calls), scorer.call_count
        assert advance("e" * 40) == result
        assert (len(model.calls), scorer.call_count) == count
        assert not list(root.rglob("human-review-*.json"))
        assert not list(root.rglob("accepted-*.json"))
        assert advance()["status"] == "AWAITING_BRIEF_REVIEW"
        config = pipeline_plan.template(selected.stem, "preproduction", PROFILE)
        assert advance("e" * 40, True)["status"] == "PRIVATE_DRAFT_READY"
        (board,) = root.rglob("storyboard-*.json")
        result = json.loads(board.read_bytes())["result"]
        assert result["semantic_intervention"] == "AUTOMATED_DRAFT_ONLY"
        assert "script_approval_sha256" not in result and "human_review_sha256" not in result
        assert result["text_provenances"] == ["ACTUAL_CPU_QWEN"] * 5
        config = pipeline_plan.template(selected.stem, "render", PROFILE)
        (root / "config.json").write_text(json.dumps(config))
        policy = {
            "schema": "clipper-private-controller-v1",
            "configurations": [content_fingerprint(config)],
            "source_rights_confirmed": True,
            "draft": True,
            "budget_seconds": 300,
            "max_steps": 3,
            "poll_seconds": 1,
            "max_attempts": 2,
            "manifests": [],
            "nli_revision": "e" * 40,
            "media": None,
        }
        path = root / "policy.json"

        def run():
            path.write_text(json.dumps(policy))
            return configured_replay.supervise(
                root / "job.json",
                root,
                path,
                content_fingerprint(policy),
                allow_local_inference=True,
                allow_preproduction=True,
                allow_private_media=True,
                allow_local_gpu=True,
            )

        def local(request, seconds):
            return configured_replay.run_sequence(
                root / "job.json", root, controller=request, **request["flags"]
            )

        monkeypatch.setattr(configured_replay, "_invoke", local)
        assert run()["reason"] == "MEDIA_AUTHORIZATION_REQUIRED"
        policy["media"] = {
            "reference": "image.png",
            "reference_sha256": "a" * 64,
            "rights_confirmed": True,
            "local_gpu": True,
            "vision_revision": "c" * 40,
            "asr_revision": "d" * 40,
            "max_generations": 3,
        }

        def bridge(argv, **kwargs):
            request = json.loads(kwargs["input"])
            assert request["policy"] == policy and argv[-1] == "--draft"
            storyboard = json.loads(Path(argv[argv.index("--chapter-board") + 1]).read_bytes())
            assert storyboard["result"]["draft_policy_sha256"] == request["policy_sha256"]
            return Mock(
                stdout=json.dumps(
                    {
                        "storyboard_identity": content_fingerprint(storyboard),
                        "status": "DRAFT_MASTER_READY",
                        "policy_sha256": request["policy_sha256"],
                        "publish_eligible": False,
                    }
                ).encode()
            )

        monkeypatch.setattr(configured_replay.subprocess, "run", bridge)
        result = run()
        assert (
            result["status"] == "PRIVATE_DRAFT_READY"
            and result["completed"][0]["media"]["status"] == "DRAFT_MASTER_READY"
        )


def test_synthetic_signals_cover_the_two_outcomes_and_an_untested_limit():
    from public_book_fixture_support import synthetic_review_signals

    beat = {
        "meaning": "After straightening the guide, the pointer moved.",
        "qualification": "The effects of a different hinge remained untested.",
        "causal_link": "With the bent guide restored, the pointer stayed still.",
    }
    brief = {"argument": "The comparison applied to the original setup.", "beats": [beat]}
    assert all(synthetic_review_signals(brief).values())
    beat.update(
        meaning="The pointer moved.",
        qualification="They tested a different hinge.",
        causal_link="With the bent guide back in place, the pointer moved again.",
    )
    assert not any(synthetic_review_signals(brief).values())


def test_synthetic_signals_recognize_the_actual_reviewed_passages(tmp_path: Path) -> None:
    from public_book_fixture_support import synthetic_brief_packet, synthetic_review_signals

    packet = synthetic_brief_packet(
        tmp_path,
        "d47fd8f041fffa8ada054644d8f538d0961170133a38a17b33f1b1645c0fc97d",
        profile="qwen3-1.7b-constrained-brief",
    )
    blocks = json.loads(phase.unpack(packet)["selected.json"])["reading_blocks"]
    beat = {
        "meaning": blocks[4]["text"],
        "causal_link": blocks[5]["text"],
        "qualification": blocks[7]["text"],
    }
    brief = {"argument": "", "beats": [beat]}
    assert synthetic_review_signals(brief) == {
        "release_after_change": True,
        "reversal_after_restore": True,
        "untested_limit": True,
    }
    # Before any intervention the pointer was also still. That is not a reversal.
    beat["causal_link"] = blocks[2]["text"] + " " + blocks[3]["text"]
    assert not synthetic_review_signals(brief)["reversal_after_restore"]


@pytest.mark.parametrize(
    ("prose", "release", "reversal"),
    [
        ("They straightened the guide. The pointer moved.", True, False),
        ("The guide was straightened. The latch opened.", True, False),
        ("The guide was straightened. The pointer began to move.", True, False),
        ("Straightening the guide made the pointer move.", True, False),
        ("Once the bent guide was back, the pointer no longer moved.", False, True),
        ("They reinstalled the bent guide. The pointer didn\u2019t move.", False, True),
        ("The bent guide was returned. The pointer was motionless.", False, True),
        ("They put the bent guide back. The pointer never moved.", False, True),
        ("The pointer stopped moving when the bent guide was put back.", False, True),
        ("They put the bent guide back. The pointer remained stationary.", False, True),
        ("The pointer stayed still with the original bent guide.", False, False),
        ("They never restored the bent guide. The pointer was still.", False, False),
        ("If the bent guide were restored, the pointer stayed still.", False, False),
        ("With the bent guide restored, the pointer stopped?", False, False),
        ("Before they put the bent guide back, the pointer stayed still.", False, False),
        ("They put the bent guide back, but the pointer moved.", False, False),
        ("They put the bent guide back. The pointer never stopped moving.", False, False),
        ("They restored the bent guide. The pointer was still moving.", False, False),
        ("They restored the bent guide. The pointer stopped shaking.", False, False),
        ("They checked the bent guide back at the bench. The pointer stopped.", False, False),
        ("They restored the bent guide. The pointer moved. It stopped later.", False, False),
        ("They straightened the guide. The pointer did not move.", False, False),
        ("They did not straighten the guide. The pointer moved.", False, False),
        ("They tried to straighten the guide. The pointer moved.", False, False),
        ("They straightened the guide. The latch release failed.", False, False),
        ("They straightened the guide. The latch opened but the pointer stopped.", False, False),
        ("They restored the guide. They turned off the fan. The pointer stopped.", False, False),
        ("They restored the bent guide. After a fan change, the pointer stopped.", False, False),
        ("They put the guidebook back. The pointer stopped.", False, False),
        ("The bent guide was restored. With the straight guide the pointer moved.", True, False),
    ],
)
def test_synthetic_signals_bind_observed_outcomes_to_the_change(
    prose: str, release: bool, reversal: bool
) -> None:
    from public_book_fixture_support import synthetic_review_signals

    beat = {"meaning": prose, "qualification": "", "causal_link": ""}
    observed = synthetic_review_signals({"argument": "", "beats": [beat]})
    assert observed["release_after_change"] is release
    assert observed["reversal_after_restore"] is reversal


def test_synthetic_signals_do_not_pool_evidence_or_overlook_a_conflict() -> None:
    from public_book_fixture_support import synthetic_review_signals

    action = "They put the bent guide back."
    outcome = "The pointer stayed still."
    first = {"meaning": action, "qualification": outcome, "causal_link": action}
    second = {"meaning": outcome, "qualification": "", "causal_link": ""}
    brief = {"argument": f"{action} {outcome}", "beats": [first, second]}
    assert not synthetic_review_signals(brief)["reversal_after_restore"]
    first["meaning"] = f"{action} {outcome}"
    assert synthetic_review_signals(brief)["reversal_after_restore"]
    second["meaning"] = "When they put the bent guide back, the pointer moved."
    assert not synthetic_review_signals(brief)["reversal_after_restore"]
