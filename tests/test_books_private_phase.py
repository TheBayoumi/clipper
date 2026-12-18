"""Private packet and configured phase preflight; no provider execution."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from clipper.books import chapter, chapter_hybrid, pipeline_plan, private_modal
from clipper.books import private_phase as phase
from clipper.stage_contracts import content_fingerprint


def _brief(profile: str | None = None):
    source = b"selected fixture"
    section = b"section fixture"
    config = pipeline_plan.template(phase.sha(source), "brief", profile=profile)
    manifest = {
        "schema": phase.MANIFEST_SCHEMA,
        "commit": "a" * 40,
        "workspace": phase.WORKSPACE,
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
def test_manifest_preflight_rejects(field, value) -> None:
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
            verified_workspace=phase.WORKSPACE,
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
        verified_workspace=phase.WORKSPACE,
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
        verified_workspace=phase.WORKSPACE,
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
        verified_workspace=phase.WORKSPACE,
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

    ledger = chapter_hybrid.freeze(
        [
            dict(
                source_id="input",
                kind="CANONICAL_WORK_UNIT",
                text="test",
                text_sha256=phase.sha(b"test"),
            )
        ],
        [],
        ["input"],
        dict(chapter=1, selected_bundle_sha256=bundle, section_manifest_sha256=section),
    )
    files[f"{base}/source-ledger.json"] = encode(ledger)
    ledger_sha = phase.sha(encode(ledger))
    brief = dict(ledger_sha256=ledger["ledger_sha256"], beats=[{"beat_id": "beat-001"}])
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


def test_private_handoff_requires_every_artifact_and_replays_without_inference(
    tmp_path, monkeypatch
):
    """Simulate the model only. Exercise real private storage, transport, validation and replay."""
    from _integration_fixtures import PROFILE, Model, chapter_texts, selected_source

    from clipper.books import constrained, model_profile, scripting
    from clipper.books.configured_replay import run_sequence

    for var in ("GITHUB_ACTIONS", "CODESPACES", "CLIPPER_QWEN_DEVICE"):
        monkeypatch.delenv(var, raising=False)
    with model_profile.use(PROFILE):
        texts = chapter_texts()
        _, selected, section = selected_source(tmp_path, texts)
        model = Model(texts)

        def producer(req):
            kind = (
                req["messages"][0]["content"]
                .split("This request is for the ")[1]
                .split(" step.")[0]
            )
            raw = model.complete(kind, req)
            return scripting.PinnedQwenRawReceipt(
                raw, phase.sha(raw.encode()), 55, 7, "EOS_VERIFIED"
            )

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
        packin = {"selected.json": selected.read_bytes(), "section.json": section.read_bytes()}
        manifest, _ = _brief(PROFILE)
        manifest.update(
            bundle_sha256=phase.sha(packin["selected.json"]),
            section_sha256=phase.sha(packin["section.json"]),
        )
        previous = None
        for target in ("brief", "script"):
            config = pipeline_plan.template(selected.stem, target, PROFILE)
            if target == "script":
                packet = json.loads(
                    phase.unpack(previous)[
                        "book-candidates/private-host/chapter-1-review-packet.json"
                    ]
                )
                review = packet["review_template"]
                review["reviewer"] = "Synthetic test reviewer"
                for row in review["unit_decisions"]:
                    row.update(review="accept", reason="Synthetic source disposition checked")
                for row in review["beat_decisions"]:
                    row.update(review="support_attested", reason="Synthetic beat support checked")
                packin["review.json"] = json.dumps(review).encode()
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
        response = run_sequence(restore / "job.json", restore)
        assert response["status"] == "SCRIPTS_ACCEPTED"
        assert len(model.calls) == before
