"""Selected original chapter exporter/importer, no private or whole-book transfer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from public_book_fixture_support import _bundle, ingested

from clipper.books import chapter, evaluation, scripting, selected_scope, whole_book
from clipper.books.orchestrator import BookOrchestrator


def _edited(runner: BookOrchestrator, data: dict) -> Path:
    encoded = selected_scope._json(data)
    digest = hashlib.sha256(encoded).hexdigest()
    path = runner.root / "book-candidates" / "selected-scopes" / f"{digest}.json"
    path.write_bytes(encoded)
    return path


def test_selected_chapter_is_private_full_source_order_and_host_requires_no_parent(
    tmp_path: Path,
) -> None:
    runner, path, _ = _bundle(tmp_path)
    verified = selected_scope.import_chapter(runner.root, path)
    assert verified.work.units
    assert all(u.section_id in verified.work.section_ids for u in verified.work.units)
    assert all(
        b.section_id in verified.work.section_ids for b in verified.book.selected_reading_blocks
    )
    assert tuple(u.ordinal for u in verified.work.units) == tuple(
        sorted(u.ordinal for u in verified.work.units)
    )
    assert verified.ref.raw_sha256 == verified.book.content_sha256
    assert verified.book.source_boundary == "HOST_VERIFIED_SELECTED_BUNDLE_EXPORTER_ATTESTED_PARENT"
    assert verified.work.parent_total_units > len(verified.work.units)
    assert (
        whole_book.plan_for(verified.book, section_ids=verified.work.section_ids) == verified.work
    )
    with pytest.raises(ValueError):
        whole_book.plan_for(verified.book, section_ids=("other-chapter",))


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_file",
        "wrong_digest",
        "noncanonical",
        "raw_parent",
        "source_text",
        "missing_block",
        "reordered_blocks",
        "duplicated_block",
        "out_of_scope_block",
        "missing_unit",
        "reordered_units",
        "bool_ordinal",
        "bool_word_offset",
        "parent_unit_count",
        "changed_gap",
        "scope_digest",
        "false_parent_verification",
        "fake_approval",
        "invalid_chapter_number",
        "different_parent_fingerprint",
        "duplicate_declared_section",
    ],
)
def test_selected_scope_rejects_canonical_and_rehashed_tampering(
    tmp_path: Path, mutation: str
) -> None:
    runner, path, data = _bundle(tmp_path)
    if mutation == "missing_file":
        path.unlink()
        with pytest.raises(selected_scope.SelectedSourceStop):
            selected_scope.import_chapter(runner.root, path)
        return
    if mutation in {"wrong_digest", "noncanonical"}:
        if mutation == "wrong_digest":
            path.write_bytes(
                path.read_bytes().replace(b"SELECTED_SCOPE_SOURCE_UNREVIEWED", b"UNREVIEWED")
            )
        else:
            path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(selected_scope.SelectedSourceStop):
            selected_scope.import_chapter(runner.root, path)
        return
    if mutation == "duplicate_declared_section":
        data["linked_section_ids"] = [data["chapter_section_ids"][0]]
    elif mutation == "raw_parent":
        data["parent_ref"]["raw_sha256"] = "f" * 64
    elif mutation == "source_text":
        data["reading_blocks"][0]["text"] = "Invented changed source"
    elif mutation == "missing_block":
        del data["reading_blocks"][0]
    elif mutation == "reordered_blocks":
        data["reading_blocks"][0], data["reading_blocks"][1] = (
            data["reading_blocks"][1],
            data["reading_blocks"][0],
        )
    elif mutation == "duplicated_block":
        data["reading_blocks"].insert(1, data["reading_blocks"][0])
    elif mutation == "out_of_scope_block":
        data["reading_blocks"][0]["section_id"] = "chapter-not-selected"
    elif mutation == "missing_unit":
        data["work_plan"]["units"].pop()
    elif mutation == "reordered_units":
        data["work_plan"]["units"][0], data["work_plan"]["units"][1] = (
            data["work_plan"]["units"][1],
            data["work_plan"]["units"][0],
        )
    elif mutation == "bool_ordinal":
        data["work_plan"]["units"][0]["ordinal"] = True
    elif mutation == "bool_word_offset":
        # Python considers False == 0: confirm a self-consistent rehashed
        # work plan cannot exploit the dataclass equality comparison.
        data["work_plan"]["units"][0]["word_offset"] = False
        unit_record = data["work_plan"]
        rebuilt = whole_book.WorkPlan(
            book_fingerprint=unit_record["book_fingerprint"],
            units=tuple(whole_book.WorkUnit(**item) for item in unit_record["units"]),
            skipped=tuple(unit_record["skipped"]),
            section_ids=tuple(unit_record["section_ids"]),
            parent_plan_fingerprint=unit_record["parent_plan_fingerprint"],
            parent_total_units=unit_record["parent_total_units"],
            excluded_units=unit_record["excluded_units"],
        )
        unit_record["fingerprint"] = rebuilt.fingerprint
    elif mutation == "parent_unit_count":
        data["work_plan"]["parent_total_units"] = 1
    elif mutation == "changed_gap":
        if data["work_plan"]["skipped"]:
            data["work_plan"]["skipped"][0]["reason"] = "fabricated"
        else:
            data["work_plan"]["skipped"].append({"anchor": "fabricated"})
    elif mutation == "scope_digest":
        data["section_manifest_sha256"] = "f" * 64
    elif mutation == "false_parent_verification":
        data["parent_original_reverified_on_host"] = True
    elif mutation == "fake_approval":
        data["publish_eligible"] = True
    elif mutation == "invalid_chapter_number":
        data["chapter_number"] = 0
    else:
        data["source_identity"]["parent_book_fingerprint"] = "f" * 64
    tampered = _edited(runner, data)
    with pytest.raises(selected_scope.SelectedSourceStop):
        selected_scope.import_chapter(runner.root, tampered)


def test_selected_chapter_mining_uses_real_canonical_validation_and_raw_cache(
    tmp_path: Path,
) -> None:
    runner, bundle, data = _bundle(tmp_path, with_image=False)
    verified = selected_scope.import_chapter(runner.root, bundle)
    manifest = selected_scope._json(data["section_manifest"])
    section = (
        runner.root / "book-candidates/section-scopes" / (data["section_manifest_sha256"] + ".json")
    )
    section.parent.mkdir(parents=True)
    section.write_bytes(manifest)

    def fake_miner(request: dict[str, object]) -> str:
        assert request["model"] == "Qwen/Qwen3-1.7B"
        return '{"lessons": []}'

    result = runner.mine_candidate(
        bundle,
        local_cpu=True,
        section_ids=verified.work.section_ids,
        section_manifest_sha256=verified.section_manifest_sha256,
        selected_scope_path=bundle,
        max_new_units=len(verified.work.units),
        local_completion=fake_miner,
    )
    assert result["status"] == "complete"
    assert result["candidate_count"] == 0
    progress = Path(result["progress_path"])
    ledger, candidates, book = evaluation._mined_export(
        runner,
        bundle,
        progress,
        section_plan=verified.work,
        section_manifest_sha256=verified.section_manifest_sha256,
        selected_scope_path=bundle,
    )
    assert not candidates
    assert book.fingerprint == verified.book.fingerprint
    assert ledger["counts"]["zero_candidate"] == len(verified.work.units)
    assert ledger["execution_provenance"] == "INJECTED_TEST_PRODUCER"
    assert ledger["source_boundary"] == "HOST_VERIFIED_SELECTED_BUNDLE_EXPORTER_ATTESTED_PARENT"
    assert ledger["parent_original_reverified_here"] is False
    assert ledger["selected_scope_bundle_sha256"] == verified.bundle_sha256
    assert progress.is_file()
    assert result["export_path"] is not None
    with pytest.raises(chapter.ChapterStop):
        chapter.evaluate_chapter(
            runner,
            bundle,
            progress,
            section,
            selected_scope_path=bundle,
            plan=chapter.ChapterPlan(brief_cpu=True),
            brief_completion=lambda _req: (
                '{"argument":"cannot omit source","beats":[],"coverage":[]}'
            ),
        )


def test_selected_source_minable_chapter_brief_replays_without_parent_or_human_approval(
    tmp_path: Path,
) -> None:
    from unittest.mock import Mock

    runner, bundle, data = _bundle(tmp_path, with_image=True)
    chosen = selected_scope.import_chapter(runner.root, bundle)
    original = data["section_manifest"]
    section = (
        runner.root / "book-candidates/section-scopes" / (data["section_manifest_sha256"] + ".json")
    )
    section.parent.mkdir(parents=True)
    section.write_bytes(selected_scope._json(original))
    result = runner.mine_candidate(
        bundle,
        local_cpu=True,
        section_ids=chosen.work.section_ids,
        section_manifest_sha256=chosen.section_manifest_sha256,
        selected_scope_path=bundle,
        max_new_units=len(chosen.work.units),
        local_completion=lambda _request: '{"lessons":[]}',
    )
    assert result["status"] == "complete"

    def brief_completion(request: dict[str, object]) -> str:
        input_data = json.loads(request["messages"][1]["content"])["input"]
        source = input_data["source"]
        units = source["units"]
        gaps = source["gaps"]
        assert len(units) == len(chosen.work.units)
        assert len(gaps) == len(chosen.work.skipped)
        assert len(source["reading_order"]) == len(units) + len(gaps)
        assert source["parent_original_reverified_on_host"] is False
        assert source["source_boundary"] == (
            "HOST_VERIFIED_SELECTED_BUNDLE_EXPORTER_ATTESTED_PARENT"
        )
        return json.dumps(
            {
                "argument": "Synthetic original chapter material is reviewed unit by unit.",
                "beats": [
                    {
                        "beat_id": f"beat-{index:02d}",
                        "unit_id": unit["source_id"],
                        "span_start": 0,
                        "span_end": min(120, len(unit["text"])),
                        "quote": unit["text"][:120],
                        "candidate_id": None,
                        "meaning": "Original synthetic passage retained without invented support.",
                        "qualification": "",
                        "essential": True,
                        "source_role": "BOOK_ASSERTION",
                    }
                    for index, unit in enumerate(units, 1)
                ],
                "coverage": [
                    {
                        "source_id": item["source_id"],
                        "decision": "omit" if item["kind"] != "CANONICAL_WORK_UNIT" else "keep",
                        "reason": "Retain the exact original unit or acknowledge its gap.",
                    }
                    for item in [*units, *gaps]
                ],
            }
        )

    completion = Mock(side_effect=brief_completion)
    args = (runner, bundle, Path(result["progress_path"]), section)
    first = chapter.evaluate_chapter(
        *args,
        selected_scope_path=bundle,
        plan=chapter.ChapterPlan(brief_cpu=True),
        brief_completion=completion,
    )
    assert first["status"] == "AWAITING_HUMAN_CHAPTER_BEAT_REVIEW"
    assert first["parent_original_reverified_on_host"] is False
    assert first["publish_eligible"] is False
    assert first["brief_provenance"] == "INJECTED_TEST_PRODUCER"
    second = chapter.evaluate_chapter(
        *args,
        selected_scope_path=bundle,
        plan=chapter.ChapterPlan(brief_cpu=True),
        brief_completion=completion,
    )
    assert second["brief_identity"] == first["brief_identity"]
    assert second["selected_source_bundle_sha256"] == chosen.bundle_sha256
    assert second["brief_attempts"] == 0
    assert completion.call_count == 1
    assert not list(runner.root.rglob("analysis-refs"))
    assert not list(runner.root.rglob("*.epub"))


def test_selected_scope_exporter_cli_sanitizes_private_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from unittest.mock import Mock

    calls: list[tuple[int, tuple[str, ...], tuple[str, ...]]] = []

    def safe_export(
        _runner: object,
        _candidate: Path,
        *,
        chapter_number: int,
        chapter_section_ids: tuple[str, ...],
        linked_section_ids: tuple[str, ...],
    ) -> tuple[Path, str]:
        calls.append((chapter_number, chapter_section_ids, linked_section_ids))
        return tmp_path / "synthetic.json", "a" * 64

    monkeypatch.setattr(selected_scope, "export_chapter", safe_export)
    args = [
        "--artifact-root",
        str(tmp_path),
        "--candidate-ref",
        str(tmp_path / "private-candidate.json"),
        "--chapter-number",
        "1",
        "--chapter-sections",
        "chapter-one",
        "--linked-sections",
        "footnote-one",
    ]
    assert selected_scope.main(args) == 0
    standard, errors = capsys.readouterr()
    result = json.loads(standard)
    assert result["status"] == "SELECTED_SCOPE_EXPORTED"
    assert result["sha256"] == "a" * 64
    assert not errors
    assert calls == [(1, ("chapter-one",), ("footnote-one",))]
    failure = Mock(side_effect=RuntimeError("PRIVATE_SYNTHETIC_SOURCE_TEXT_CANARY"))
    monkeypatch.setattr(selected_scope, "export_chapter", failure)
    assert selected_scope.main(args) == 2
    standard, errors = capsys.readouterr()
    assert json.loads(standard)["status"] == "SELECTED_SCOPE_EXPORT_FAILED_CLOSED"
    assert not errors
    assert "PRIVATE_SYNTHETIC_SOURCE_TEXT_CANARY" not in standard
    failure.assert_called_once()


@pytest.mark.parametrize(
    "selection",
    ["zero_chapter", "empty", "same_linked", "missing_id", "reordered_chapters"],
)
def test_exporter_rejects_unverified_scope_before_creating_bundle(
    tmp_path: Path, selection: str
) -> None:
    owner = tmp_path / "retained"
    owner.mkdir()
    runner, acquired, _ = ingested(owner, paragraphs=8, with_image=True)
    ids = tuple(section.chapter_id for section in acquired.book.sections)
    chapter_number = 1
    chapters, linked = (ids[0],), ()
    if selection == "zero_chapter":
        chapter_number = 0
    elif selection == "empty":
        chapters = ()
    elif selection == "same_linked":
        linked = chapters
    elif selection == "missing_id":
        chapters = ("missing-original-section",)
    else:
        assert selection == "reordered_chapters"
        chapters = (ids[1], ids[0])
    with pytest.raises(selected_scope.SelectedSourceStop):
        selected_scope.export_chapter(
            runner,
            acquired.analysis_ref_path,
            chapter_number=chapter_number,
            chapter_section_ids=chapters,
            linked_section_ids=linked,
        )
    assert not list((runner.root / "book-candidates").rglob("selected-scopes/*.json"))


def test_importer_retains_explicit_linked_section_and_original_parent_order(
    tmp_path: Path,
) -> None:
    owner = tmp_path / "retained"
    owner.mkdir()
    runner, acquired, _ = ingested(owner, paragraphs=8, with_image=True)
    ids = tuple(section.chapter_id for section in acquired.book.sections)
    path, _sha = selected_scope.export_chapter(
        runner,
        acquired.analysis_ref_path,
        chapter_number=1,
        chapter_section_ids=(ids[0],),
        linked_section_ids=(ids[1],),
    )
    chosen = selected_scope.import_chapter(runner.root, path)
    assert chosen.linked_section_ids == (ids[1],)
    assert chosen.work.section_ids == ids[:2]
    assert chosen.book.parent_original_reverified_on_host is False
    assert len(chosen.book.selected_reading_blocks) > 1


@pytest.mark.parametrize(
    "malformed",
    ["source_schema", "identity_schema", "empty_blocks", "missing_work_units"],
)
def test_importer_rejects_internally_rehashed_incomplete_selected_evidence(
    tmp_path: Path, malformed: str
) -> None:
    runner, _path, evidence = _bundle(tmp_path)
    if malformed == "source_schema":
        evidence["source"].pop("title")
    elif malformed == "identity_schema":
        evidence["source_identity"].pop("parser_version")
    elif malformed == "empty_blocks":
        evidence["reading_blocks"] = []
    else:
        evidence["work_plan"]["units"] = []
    with pytest.raises(selected_scope.SelectedSourceStop):
        selected_scope.import_chapter(runner.root, _edited(runner, evidence))


@pytest.mark.parametrize("boundary", ["missing_json", "oversize", "outside", "symlink"])
def test_selected_importer_requires_bounded_content_addressed_private_file(
    tmp_path: Path, boundary: str
) -> None:
    runner, original, _ = _bundle(tmp_path)
    location = runner.root / "book-candidates/selected-scopes"
    if boundary == "missing_json":
        raw = b"{"
        target = location / f"{hashlib.sha256(raw).hexdigest()}.json"
        target.write_bytes(raw)
    elif boundary == "oversize":
        raw = b" " * (selected_scope.MAX_BUNDLE_BYTES + 1)
        target = location / f"{hashlib.sha256(raw).hexdigest()}.json"
        target.write_bytes(raw)
    elif boundary == "outside":
        target = runner.root / "outside-selected.json"
        target.write_bytes(original.read_bytes())
    else:
        target = location / "symlink-selected.json"
        target.symlink_to(original)
    with pytest.raises(selected_scope.SelectedSourceStop):
        selected_scope.import_chapter(runner.root, target)


@pytest.mark.parametrize(
    "damage",
    [
        "parent_book_id",
        "parent_hash_format",
        "missing_parent_ref",
        "missing_source_metadata",
        "missing_source_identity",
        "wrong_source_hash",
        "unreviewed_policy",
        "reading_block_type",
        "reading_block_origin",
        "missing_plan_shape",
        "noncanonical_status",
    ],
)
def test_selected_importer_rejects_corrupt_parent_and_source_evidence(
    tmp_path: Path, damage: str
) -> None:
    runner, _original, data = _bundle(tmp_path)
    if damage == "parent_book_id":
        data["parent_ref"]["book_id"] = ""
    elif damage == "parent_hash_format":
        data["parent_ref"]["ingest_stage_key"] = True
    elif damage == "missing_parent_ref":
        data["parent_ref"].pop("dossier_sha256")
    elif damage == "missing_source_metadata":
        data["source"].pop("source_uri")
    elif damage == "missing_source_identity":
        data["source_identity"].pop("recovery_status")
    elif damage == "wrong_source_hash":
        data["source_identity"]["source_fingerprint"] = "f" * 64
    elif damage == "unreviewed_policy":
        data["review_status"] = "APPROVED"
    elif damage == "reading_block_type":
        data["reading_blocks"][0] = 123
    elif damage == "reading_block_origin":
        data["reading_blocks"][0]["origin"] = "unknown_origin"
    elif damage == "missing_plan_shape":
        data["work_plan"].pop("parent_plan_fingerprint")
    else:
        data["schema"] = "unverified-selected"
    with pytest.raises(selected_scope.SelectedSourceStop):
        selected_scope.import_chapter(runner.root, _edited(runner, data))


def test_failed_selected_mining_request_is_never_regenerated_on_fresh_reentry(
    tmp_path: Path,
) -> None:
    runner, bundle, _ = _bundle(tmp_path, with_image=False)
    chosen = selected_scope.import_chapter(runner.root, bundle)
    calls = 0

    def invalid_once(_request: dict[str, object]) -> str:
        nonlocal calls
        calls += 1
        return '{"lessons":[{"invalid":"source"}]}'

    arguments = {
        "local_cpu": True,
        "section_ids": chosen.work.section_ids,
        "section_manifest_sha256": chosen.section_manifest_sha256,
        "selected_scope_path": bundle,
        "max_new_units": 1,
        "local_completion": invalid_once,
    }
    first = runner.mine_candidate(bundle, **arguments)
    assert first["status"] == "incomplete"
    assert first["counts"]["failed"] == 1
    assert calls == 1
    # New orchestrator and same private DAG: an earlier failure consumed the
    # request, including under a reclaimed failed stage.
    second = BookOrchestrator(runner.root).mine_candidate(bundle, **arguments)
    assert second["status"] == "incomplete"
    assert second["counts"]["failed"] == 1
    assert second["counts"]["unresolved"] == len(chosen.work.units) - 1
    assert calls == 1
    prior = json.loads(Path(second["progress_path"]).read_bytes())
    assert prior["progress"][0]["failure_category"] == "prior_attempt_interrupted_or_failed"


def test_selected_bundle_metadata_relabel_is_not_a_generation_cache_hit(
    tmp_path: Path,
) -> None:
    runner, chapter_one, raw = _bundle(tmp_path, with_image=False)
    work = selected_scope.import_chapter(runner.root, chapter_one).work
    calls = 0

    def zero(_request: dict[str, object]) -> str:
        nonlocal calls
        calls += 1
        return '{"lessons":[]}'

    first = runner.mine_candidate(
        chapter_one,
        local_cpu=True,
        selected_scope_path=chapter_one,
        section_ids=work.section_ids,
        section_manifest_sha256=raw["section_manifest_sha256"],
        max_new_units=len(work.units),
        local_completion=zero,
    )
    assert first["status"] == "complete"
    assert calls == len(work.units)
    raw["chapter_number"] = 7
    chapter_seven = _edited(runner, raw)
    replay = runner.mine_candidate(
        chapter_seven,
        local_cpu=True,
        selected_scope_path=chapter_seven,
        section_ids=work.section_ids,
        section_manifest_sha256=raw["section_manifest_sha256"],
        max_new_units=len(work.units),
        local_completion=zero,
    )
    assert replay["status"] == "complete"
    assert calls == 2 * len(work.units)
    assert replay["progress_path"] != first["progress_path"]
    assert (
        json.loads(Path(replay["progress_path"]).read_bytes())["selected_scope_bundle_sha256"]
        == chapter_seven.stem
    )


def test_gap_only_linked_section_preserved_in_source_order(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from clipper.books.contracts import ImageEvidence, ImageOccurrence, SourceBlock

    owner = tmp_path / "original"
    owner.mkdir()
    _runner, acquired, _ = ingested(owner, paragraphs=6, with_image=False)
    book = acquired.book
    selected_id = book.sections[0].chapter_id
    gap_id = "original-linked-gap-only-note"
    missing = SourceBlock(
        "note-figure-001",
        gap_id,
        "notes/figure-001.png",
        "image",
        "",
        "e" * 64,
    )
    asset = ImageEvidence(
        asset_sha256="e" * 64,
        media_type="image/png",
        byte_count=5,
        occurrences=(ImageOccurrence("note-figure-001", "notes/figure-001.png", ""),),
        review_status="needs_review",
    )
    derived = replace(book, blocks=(*book.blocks, missing), images=(*book.images, asset))
    ordered = whole_book.plan_for(derived, section_ids=(selected_id, gap_id))
    assert ordered.section_ids == (selected_id, gap_id)
    assert ordered.units
    assert all(unit.section_id == selected_id for unit in ordered.units)
    assert any(gap["section_id"] == gap_id for gap in ordered.skipped)
    with pytest.raises(ValueError):
        whole_book.plan_for(derived, section_ids=(gap_id, selected_id))


def test_selected_chapter_final_record_repeats_bound_source_identity(
    tmp_path: Path,
) -> None:
    from test_books_chapter import _brief, _full_kwargs, _plan, _review

    owner = tmp_path / "parent-only"
    owner.mkdir()
    exporter, acquired, _ = ingested(owner, paragraphs=12, with_image=False)
    section_id = acquired.book.sections[0].chapter_id
    exported, sha = selected_scope.export_chapter(
        exporter,
        acquired.analysis_ref_path,
        chapter_number=1,
        chapter_section_ids=(section_id,),
    )
    host = tmp_path / "host-selected-only"
    target = host / "book-candidates/selected-scopes" / f"{sha}.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(exported.read_bytes())
    runner = BookOrchestrator(host)
    chosen = selected_scope.import_chapter(host, target)
    section = host / "book-candidates/section-scopes" / (chosen.section_manifest_sha256 + ".json")
    section.parent.mkdir(parents=True)
    section.write_bytes(
        selected_scope._json(selected_scope._section_manifest(chosen.ref, chosen.book, chosen.work))
    )

    def miner(req: dict[str, object]) -> str:
        span = req["constraints"]["spans"][0]
        return json.dumps(
            {
                "lessons": [
                    {
                        "id": span["id"],
                        "evidence": span["text"],
                        "evidence_field": req["constraints"]["evidence_field"],
                        "topic": "Synthetic source passage",
                        "claim": "An invented worker uses observed evidence.",
                        "hook_angle": "Specific example",
                        "visual_action": "The worker records a note.",
                    }
                ],
            }
        )

    mined = runner.mine_candidate(
        target,
        local_cpu=True,
        selected_scope_path=target,
        section_ids=chosen.work.section_ids,
        section_manifest_sha256=chosen.section_manifest_sha256,
        max_new_units=len(chosen.work.units),
        local_completion=miner,
    )
    assert mined["status"] == "complete"
    assert len(chosen.work.units) == 5
    args = (runner, target, Path(mined["progress_path"]), section)
    initial = chapter.evaluate_chapter(
        *args,
        selected_scope_path=target,
        plan=_plan(adaptation_cpu=False, script_cpu=False, direction_cpu=False),
        brief_completion=_brief,
    )
    brief_path = next((host / "book-candidates/brief").rglob("validated.json"))
    brief = json.loads(brief_path.read_bytes())["payload"]
    reviewed = _review(tmp_path, initial["brief_identity"], brief)
    full = chapter.evaluate_chapter(
        *args,
        selected_scope_path=target,
        **_full_kwargs(reviewed),
    )
    assert full["status"] == "TEST_DOUBLE_CHAPTER_TEXT_READY_UNREVIEWED"
    record = next((host / "book-candidates/chapter-evaluations").rglob("chapter-result-*.json"))
    outcome = json.loads(record.read_bytes())
    ledger = next((host / "book-candidates/chapter-evaluations").rglob("source-ledger.json"))
    source = json.loads(ledger.read_bytes())
    assert (
        outcome["source_ledger_sha256"]
        == hashlib.sha256(evaluation._json_bytes(source)).hexdigest()
    )
    assert outcome["selected_source_bundle_sha256"] == sha
    assert outcome["source_boundary"] == source["source_boundary"]
    assert outcome["parent_original_reverified_on_host"] is False
    assert outcome["linked_section_completeness"] == source["linked_section_completeness"]
    assert source["linked_section_completeness"] == "UNVERIFIED_REQUIRES_SOURCE_REVIEW"
    assert outcome["publish_eligible"] is False
    assert not list(host.rglob("*.epub"))


def test_mocked_real_qwen_raw_receipt_uses_generated_token_ids_without_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    import torch

    from clipper.books import constrained, scripting

    tokenizer = Mock()
    tokenizer.eos_token_id = 2
    tokenizer.apply_chat_template.return_value = {"input_ids": torch.tensor([[77]])}
    tokenizer.decode.return_value = '{"lessons":[]}'
    model = Mock()
    model.generation_config.eos_token_id = 2
    model.generate.return_value = torch.tensor([[77, 11, 12, 2]], dtype=torch.long)
    monkeypatch.setattr(scripting, "_script_pipeline", lambda: (model, tokenizer))
    monkeypatch.setattr(scripting, "_public_cpu_smoke_phase", lambda _phase: None)
    monkeypatch.setattr(constrained, "prefix_for", lambda *_: lambda *_args: [2])
    request = {
        "seed": 42,
        "max_new_tokens": 960,
        "messages": [{"role": "user", "content": "fully synthetic"}],
    }
    output = scripting._run_pinned_qwen(request, normalize_script=False, capture_receipt=True)
    assert isinstance(output, scripting.PinnedQwenRawReceipt)
    assert output.generated_token_count == 3
    assert output.terminal_token_id == 2
    assert output.eos_decision == "EOS_VERIFIED"
    assert output.raw_sha256 == hashlib.sha256(output.raw.encode()).hexdigest()
    model.generate.return_value = torch.tensor([[77, 11, 12, 13]], dtype=torch.long)
    with pytest.raises(scripting.IncompleteConstrainedResponse):
        scripting._run_pinned_qwen(request, normalize_script=False, capture_receipt=True)


def test_injected_fake_real_token_receipt_is_not_accepted_as_provider(
    tmp_path: Path,
) -> None:
    from clipper.books import scripting

    runner, bundle, _ = _bundle(tmp_path, with_image=False)
    chosen = selected_scope.import_chapter(runner.root, bundle)
    forged = scripting.PinnedQwenRawReceipt(
        raw='{"lessons":[]}',
        raw_sha256="0" * 64,
        generated_token_count=2,
        terminal_token_id=2,
        eos_decision="EOS_VERIFIED",
    )
    mined = runner.mine_candidate(
        bundle,
        local_cpu=True,
        selected_scope_path=bundle,
        section_ids=chosen.work.section_ids,
        section_manifest_sha256=chosen.section_manifest_sha256,
        max_new_units=1,
        local_completion=lambda _request: forged,
    )
    assert mined["status"] == "incomplete"
    assert mined["counts"]["failed"] == 1
    progress = json.loads(Path(mined["progress_path"]).read_bytes())
    assert progress["execution_provenance"] == "INJECTED_TEST_PRODUCER"
    assert progress["progress"][0]["failure_category"] == "non_text_reply"


def test_internal_real_token_receipt_is_bound_to_raw_and_replay_checked(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from clipper.books import scripting
    from clipper.books.orchestrator import BookRunError
    from clipper.stage_contracts import content_fingerprint

    runner, bundle, _ = _bundle(tmp_path, with_image=False)
    selected = selected_scope.import_chapter(runner.root, bundle)
    unit = selected.work.units[0]
    request = whole_book._request_for_identity(selected.book, unit, selected.book.fingerprint)
    request["source_boundary"] = selected.book.source_boundary
    request["selected_scope_bundle_sha256"] = selected.bundle_sha256
    request_key = content_fingerprint(request)
    raw = '{"lessons":[]}'
    digest = hashlib.sha256(raw.encode()).hexdigest()
    receipt = scripting.PinnedQwenRawReceipt(raw, digest, 3, 2, "EOS_VERIFIED")
    # Synthetic direct internal validator fixture: NOT a real provider call
    # and NOT a proof that arbitrary injected callbacks can authenticate EOS.
    identity = SimpleNamespace(cache_key="a" * 64)
    generated = runner._produce_local_unit(
        ref=selected.ref,
        identity=identity,
        request=request,
        request_sha256=request_key,
        unit=unit,
        producer_fingerprint="b" * 64,
        completion=lambda _: receipt,
        actual_provider=True,
    )
    assert generated["provider_receipt"] == {
        "raw_sha256": digest,
        "generated_token_count": 3,
        "terminal_token_id": 2,
        "eos_decision": "EOS_VERIFIED",
    }
    value, cached_digest = runner._read_local_unit(
        ref=selected.ref,
        identity=identity,
        request_sha256=request_key,
        request=request,
        unit=unit,
        producer_fingerprint="b" * 64,
        stored=generated,
        actual_provider=True,
    )
    assert value == {"lessons": []}
    assert cached_digest == digest
    for bad in (
        {"generated_token_count": True},
        {"generated_token_count": 0},
        {"terminal_token_id": True},
        {"terminal_token_id": -1},
        {"eos_decision": "NOT_ATTESTED"},
        {"raw_sha256": "0" * 64},
    ):
        mutated = {
            **generated,
            "provider_receipt": {**generated["provider_receipt"], **bad},
        }
        with pytest.raises(BookRunError, match="receipt"):
            runner._read_local_unit(
                ref=selected.ref,
                identity=identity,
                request_sha256=request_key,
                request=request,
                unit=unit,
                producer_fingerprint="b" * 64,
                stored=mutated,
                actual_provider=True,
            )
    wrong_digest = scripting.PinnedQwenRawReceipt(raw, "0" * 64, 3, 2, "EOS_VERIFIED")
    with pytest.raises(whole_book.LocalReplyFailure):
        runner._produce_local_unit(
            ref=selected.ref,
            identity=identity,
            request=request,
            request_sha256=request_key,
            unit=unit,
            producer_fingerprint="b" * 64,
            completion=lambda _: wrong_digest,
            actual_provider=True,
        )


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_selected_legacy_mining_preserves_attempt_identity_across_cold_to_warm_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """REAL selected-source mining DAG: loader warms tokenizer after reservation.

    A failed selected-source attempt remains consumed, and a successful one
    replays with zero additional provider calls. No real tokenizer or weights.
    """
    runner, bundle, _data = _bundle(tmp_path, with_image=False)
    verified = selected_scope.import_chapter(runner.root, bundle)
    assert verified.work.units
    warmed = {"status": "TOKENIZER_NOT_CACHED"}
    observations: list[str] = []

    def observed_cache() -> dict[str, str]:
        return {"status": warmed["status"]}

    monkeypatch.setattr(scripting, "_cached_chapter_tokenizer_material", observed_cache)
    frozen_producer = whole_book.local_producer_material()

    def synthetic_loader_and_provider(request: dict[str, object]) -> str:
        assert request["model"] == scripting.SCRIPT_MODEL
        assert warmed["status"] == "TOKENIZER_NOT_CACHED"
        observations.append(warmed["status"])
        # Simulate provider's pinned public tokenizer installation/loading
        # AFTER the true DAG identity and attempt reservation.
        warmed["status"] = "PINNED_PUBLIC_TOKENIZER"
        if outcome == "failure":
            raise RuntimeError("synthetic load succeeded but provider failed")
        return '{"lessons": []}'

    arguments = {
        "ref_path": bundle,
        "local_cpu": True,
        "max_new_units": 1,
        "local_completion": synthetic_loader_and_provider,
        "selected_scope_path": bundle,
        "section_ids": verified.work.section_ids,
        "section_manifest_sha256": verified.section_manifest_sha256,
    }
    first = runner.mine_candidate(**arguments)
    assert observations == ["TOKENIZER_NOT_CACHED"]
    assert warmed["status"] == "PINNED_PUBLIC_TOKENIZER"
    assert whole_book.local_producer_material() == frozen_producer
    first_progress = json.loads(Path(first["progress_path"]).read_bytes())
    first_entry = first_progress["progress"][0]
    first_key = first_entry["generation_stage_key"]
    assert first_key
    assert first_progress["producer_fingerprint"] == whole_book.content_fingerprint(
        {
            **frozen_producer,
            "execution_provenance": "INJECTED_TEST_PRODUCER",
            "source_boundary": verified.book.source_boundary,
            "selected_scope_bundle_sha256": verified.bundle_sha256,
        }
    )
    assert first_entry["status"] == ("zero_candidate" if outcome == "success" else "failed")
    if outcome == "failure":
        assert first_entry["failure_category"] == "runtime_error"

    def must_not_call(_request: dict[str, object]) -> str:
        pytest.fail("cold-to-warm loader must NEVER create another selected mining attempt")

    arguments["local_completion"] = must_not_call
    for _ in range(2):
        rerun = runner.mine_candidate(**arguments)
        assert observations == ["TOKENIZER_NOT_CACHED"]
        rerun_progress = json.loads(Path(rerun["progress_path"]).read_bytes())
        rerun_first = rerun_progress["progress"][0]
        assert rerun_progress["producer_fingerprint"] == first_progress["producer_fingerprint"]
        assert rerun_first["generation_stage_key"] == first_key
        if outcome == "success":
            assert rerun_first["status"] == "zero_candidate"
            assert rerun_first["raw_completion_sha256"] == first_entry["raw_completion_sha256"]
        else:
            assert rerun_first["status"] == "failed"
            assert rerun_first["failure_category"] == "prior_attempt_interrupted_or_failed"
        stage_path = (
            runner.root / "book-dag" / "books-mining-local-completion-v1" / first_key / "stage.json"
        )
        persisted = json.loads(stage_path.read_bytes())
        assert persisted["attempt_count"] == 1
    assert Path(first["progress_path"]).is_file()


def test_verified_contents_maps_spine_ranges_and_excludes_back_matter(tmp_path: Path) -> None:
    runner, acquired, _ = ingested(
        tmp_path,
        with_image=False,
        chapter_blocks=(
            ["CHAPTER 1", "First Trial", "The first worker ran a trial before lunch."],
            ["The worker repeated that same procedure after lunch."],
            ["2. Next Trial", "The second procedure used a different tool."],
        ),
    )
    book = acquired.book
    ids = [s.chapter_id for s in book.sections]
    contents = {
        "source_sha256": book.source.content_sha256,
        "chapters": [
            {"number": 1, "title": "First Trial"},
            {"number": 2, "title": "Next Trial"},
        ],
        "end_before": "END_OF_BOOK",
    }
    assert selected_scope.chapter_map(book, contents)["chapters"] == [ids[:2], ids[2:]]
    first = {**contents, "chapters": contents["chapters"][:1], "end_before": ids[2]}
    assert selected_scope.chapter_map(book, first)["chapters"] == [ids[:2]]
    manifest = tmp_path / "contents.json"
    manifest.write_text(json.dumps(contents))
    bundle, sha = selected_scope.export_chapter(
        runner,
        acquired.analysis_ref_path,
        chapter_number=1,
        contents=manifest,
    )
    assert json.loads(bundle.read_bytes())["chapter_section_ids"] == ids[:2]
    (report,) = (runner.root / "book-candidates/chapter-maps").glob("*.json")
    assert json.loads(report.read_bytes())["bundle_sha256"] == sha
    assert not any(text in report.read_text() for text in ("First Trial", "Next Trial"))
    for override in (
        {"source_sha256": "b" * 64},
        {"end_before": "unknown"},
        {"chapters": []},
        {"chapters": [{"number": 2, "title": "Next Trial"}]},
        {"chapters": [{"number": 1, "title": "Missing"}]},
        {"chapters": [{"number": 1, "title": "One"}, {"number": 2, "title": "One"}]},
    ):
        with pytest.raises(selected_scope.SelectedSourceStop):
            selected_scope.chapter_map(book, {**contents, **override})
    with pytest.raises(selected_scope.SelectedSourceStop):
        selected_scope.export_chapter(
            runner, acquired.analysis_ref_path, chapter_number=3, contents=manifest
        )


def test_opener_ocr_is_identity_bound_and_never_rewrites_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    import fitz

    from clipper.books import faithful
    from clipper.books.contracts import OCRIdentity, SourceBlock

    _, acquired, _ = ingested(tmp_path, with_image=False, paragraphs=8)
    pdf = tmp_path / "book.pdf"
    with fitz.open() as doc:
        doc.new_page()
        doc.new_page()
        doc.save(pdf)
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    book = replace(
        acquired.book,
        source=replace(acquired.book.source, format="pdf", content_sha256=digest),
        blocks=(
            SourceBlock("p1", "page-0001", "p1", "image", ""),
            SourceBlock("p2", "page-0002", "p2", "pdf_text", "Second Trial"),
        ),
    )
    contents = {
        "source_sha256": digest,
        "end_before": "END_OF_BOOK",
        "chapters": [{"number": 1, "title": "First Trial"}, {"number": 2, "title": "Second Trial"}],
    }
    monkeypatch.setattr(
        faithful, "tesseract_identity", lambda: OCRIdentity("local-tesseract", "1" * 64, ())
    )
    seen = []

    def ocr(image: bytes, media: str) -> str:
        assert image.startswith(b"\x89PNG") and media == "image/png"
        seen.append(True)
        return "1\\nFirst Trial".replace("\\n", "\n")

    monkeypatch.setattr(faithful, "cpu_tesseract", ocr)
    with pytest.raises(selected_scope.SelectedSourceStop, match="missing"):
        selected_scope.chapter_map(book, contents)
    mapped = selected_scope.chapter_map(book, contents, opener_pdf=pdf)
    assert seen == [True]
    assert mapped["chapters"] == [["page-0001"], ["page-0002"]]
    assert mapped["openers"]["page-0001"]["origin"] == "ocr"
    assert mapped["ocr_identity_sha256"] and book.blocks[0].text == ""
    monkeypatch.setattr(faithful, "cpu_tesseract", lambda *_: "Second Trial")
    with pytest.raises(selected_scope.SelectedSourceStop, match="conflicting"):
        selected_scope.chapter_map(book, contents, opener_pdf=pdf)
    pdf.write_bytes(b"wrong")
    with pytest.raises(selected_scope.SelectedSourceStop, match="exact"):
        selected_scope.chapter_map(book, contents, opener_pdf=pdf)


def test_private_sequence_pauses_replays_and_requires_human_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from clipper.books import configured_replay as flow
    from clipper.books import pipeline_plan

    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("CODESPACES", raising=False)
    runner, selected, _ = _bundle(tmp_path)
    root = runner.root
    config = pipeline_plan.template(selected.stem)
    (root / "config.json").write_text(json.dumps(config))
    job = root / "queue.json"
    row = {"config": "config.json", "brief_identity": None, "review": None, "approval": None}
    calls = []
    stages = ("argument", "audits", "reconcile", "adaptation", "script")
    brief_id, result_id = "b" * 64, "c" * 64

    def evaluate(runner, bundle, scope, *, pipeline_config, plan, **kwargs):
        assert bundle == selected and scope.is_file()
        (target,) = pipeline_config["targets"]
        enabled = [s for s in stages if pipeline_config["stages"][s]["enabled"]]
        calls.append((target, enabled))
        if target == "brief":
            return {"brief_identity": brief_id}
        if target == "preproduction":
            assert not enabled and plan.kokoro_cpu and plan.direction_cpu
            assert kwargs["script_approval"]["result_identity"] == result_id
            return {
                "status": "CHAPTER_PREPRODUCTION_READY_UNREVIEWED",
                "final_result_identity": "e" * 64,
                "storyboard_identity": "1" * 64,
            }
        assert kwargs["expected_brief_identity"] == brief_id
        return {
            "final_result_identity": result_id,
            "script_identity": "d" * 64,
            "status": "CHAPTER_SCRIPT_READY_UNREVIEWED",
            "configured_stage_results": dict.fromkeys(stages, "REUSED"),
            "configured_execution_receipt_identity": "a" * 64,
        }

    monkeypatch.setattr(flow.chapter, "evaluate_hybrid_chapter", evaluate)
    monkeypatch.setattr(flow.chapter_host, "_hybrid_review_packet", lambda *args: None)

    def run(*, copies=1, allow=True, media=False):
        job.write_text(
            json.dumps({"schema": "clipper-private-sequence-v1", "chapters": [row] * copies})
        )
        return flow.run_sequence(job, root, allow_local_inference=allow, allow_preproduction=media)

    assert run()["status"] == "AWAITING_BRIEF_REVIEW"
    assert calls.pop() == ("brief", list(stages[:3]))
    row.update(review="review.json", brief_identity=brief_id)
    assert run()["status"] == "AWAITING_SCRIPT_REVIEW"
    assert calls.pop() == ("script", ["adaptation", "script"])
    row.update(approval="approval.json")
    approval = {
        "schema": "clipper-private-script-approval-v1",
        "reviewer": "Human",
        "result_identity": "9" * 64,
        "decision": "ACCEPT_FAITHFUL_SCRIPT",
    }
    (root / "approval.json").write_text(json.dumps(approval))
    with pytest.raises(chapter.ChapterReviewPending):
        run()
    approval["result_identity"] = result_id
    (root / "approval.json").write_text(json.dumps(approval))
    result = run(allow=False)
    assert result["status"] == "SCRIPTS_ACCEPTED" and result["publish_eligible"] is False
    assert calls[-1] == ("script", [])
    assert run(media=True)["status"] == "AWAITING_STORY_REVIEW"
    assert calls[-2:] == [("script", []), ("preproduction", [])]
    with pytest.raises(chapter.ChapterStop, match="increasing"):
        run(copies=2)
    with pytest.raises(chapter.ChapterHostBlocked):
        run(media=True, allow=False)
    with pytest.raises(chapter.ChapterStop, match="invalid private sequence"):
        run(copies=0)
    for path in ("../parent", "/absolute", None):
        with pytest.raises(chapter.ChapterStop):
            flow._job_file(root, path)
    row["review"] = None
    with pytest.raises(chapter.ChapterReviewPending):
        run()
    row.pop("config")
    with pytest.raises(chapter.ChapterStop, match="chapter job"):
        run()


@pytest.mark.parametrize(
    "headings",
    [
        ("Chapter 1", "CHAPTER 2: A New Trial"),
        ("Chapter One", "Chapter Two"),
        ("Chapter 1.", "Chapter 2."),
        ("Chapter I", "Chapter II"),
        ("1. First Trial", "2. A New Trial"),
    ],
)
def test_discovery_uses_physical_order_without_reviewed_contents(tmp_path, headings, capsys):
    runner, acquired, _ = ingested(
        tmp_path,
        with_image=False,
        chapter_blocks=(
            [headings[0], "The worker tried to adjust the dial before starting the engine."],
            ["The worker repeated that same procedure after lunch."],
            [headings[1], "Next the worker took a measurement with an oscilloscope."],
        ),
    )
    bundle, _ = selected_scope.export_chapter(
        runner, acquired.analysis_ref_path, chapter_number=1, automatic=True
    )
    data = json.loads(bundle.read_bytes())
    ids = [s.chapter_id for s in acquired.book.sections]
    assert data["chapter_section_ids"] == ids[:2]
    (report,) = (runner.root / "book-candidates/chapter-maps").glob("*.json")
    assert json.loads(report.read_bytes())["chapters"] == [ids[:2], ids[2:]]
    assert "worker" not in report.read_text() and "Trial" not in report.read_text()
    assert (
        selected_scope.main(
            [
                "--artifact-root",
                str(runner.root),
                "--candidate-ref",
                str(acquired.analysis_ref_path),
                "--chapter-number",
                "1",
                "--auto-chapters",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["sha256"] == bundle.stem
    with pytest.raises(selected_scope.SelectedSourceStop):
        selected_scope.export_chapter(
            runner,
            acquired.analysis_ref_path,
            chapter_number=1,
            automatic=True,
            chapter_section_ids=(ids[2],),
        )


def test_automatic_epub_and_pdf_backtest_rejects_uncertain_boundaries(tmp_path, monkeypatch):
    from dataclasses import replace

    from clipper.books.contracts import SourceBlock

    _, acquired, _ = ingested(tmp_path, with_image=False, paragraphs=8)

    def source(lines, kind="p"):
        return replace(
            acquired.book,
            blocks=tuple(
                SourceBlock(f"s{i}:b0001", f"s{i}", "x", kind, line) for i, line in enumerate(lines)
            ),
        )

    for lines in (
        ["Chapter 1", "Chapter 3"],
        ["Chapter 1", "Chapter 2", "Chapter 2"],
        ["Chapter 1", "Chapter 2", "Chapter 4"],
        ["Chapter 1", "Chapter 2\nChapter 3"],
        ["Chapter 1", "Chapter 2 describes the way a process went wrong."],
        ["No headings", "No chapter evidence"],
        ["Chapter 1", "Appendix", "Chapter 2"],
    ):
        with pytest.raises(selected_scope.SelectedSourceStop):
            selected_scope.chapter_map(source(lines))
    titled = source(["Contents", "Steady Hands", "Quiet Engine", "Notes"], "h1")
    result = selected_scope.chapter_map(titled)
    assert result["chapters"] == [["s1"], ["s2"]]
    with pytest.raises(selected_scope.SelectedSourceStop, match="multiple possible"):
        selected_scope.chapter_map(
            replace(
                titled,
                blocks=(
                    *titled.blocks,
                    SourceBlock("s1:b0002", "s1", "x", "h1", "Another Opening"),
                ),
            )
        )
    with pytest.raises(selected_scope.SelectedSourceStop, match="mixed"):
        selected_scope.chapter_map(source(["Chapter 1", "Unknown", "Chapter 2"], "h1"))
    pdf = replace(
        acquired.book,
        source=replace(acquired.book.source, format="pdf"),
        blocks=(
            SourceBlock("a", "page-0001", "p1", "image", ""),
            SourceBlock("b", "page-0002", "p2", "pdf_text", "A continued paragraph."),
            SourceBlock("c", "page-0003", "p3", "pdf_text", "Chapter 2"),
            SourceBlock("d", "page-0004", "p4", "pdf_text", "Bibliography"),
        ),
    )
    seen = []

    def read_headers(book, path, sections):
        seen.append(sections)
        return {"page-0001": "Chapter 1"}, "b" * 64

    monkeypatch.setattr(selected_scope, "_pdf_headings", read_headers)
    result = selected_scope.chapter_map(pdf, opener_pdf=tmp_path / "edition.pdf")
    assert seen == [["page-0001"]]
    assert result["chapters"] == [["page-0001", "page-0002"], ["page-0003"]]
    assert result["openers"]["page-0001"]["origin"] == "ocr"
    assert result["ocr_identity_sha256"] == "b" * 64
    monkeypatch.setattr(
        selected_scope,
        "_pdf_headings",
        lambda *args: ({"page-0001": "Chapter 1\nChapter 2"}, "c" * 64),
    )
    with pytest.raises(selected_scope.SelectedSourceStop, match="multiple OCR"):
        selected_scope.chapter_map(pdf, opener_pdf=tmp_path / "edition.pdf")


def test_automatic_split_opener_excludes_page_numbers_and_repeated_headings(tmp_path):
    from dataclasses import replace

    from clipper.books.contracts import SourceBlock

    _, acquired, _ = ingested(tmp_path, with_image=False, paragraphs=8)

    def mapping(lines, **kwargs):
        source = replace(acquired.book.source, format="pdf")
        book = replace(
            acquired.book,
            source=source,
            blocks=tuple(
                SourceBlock(f"p{i}", f"page-{i:04d}", f"p{i}", "pdf_text", line)
                for i, line in enumerate(lines, 1)
            ),
        )
        return selected_scope.chapter_map(book, **kwargs)

    result = mapping(
        [
            "Contents\n1. First Trial\n2. Second Trial",
            "1\nFirst Trial",
            "17\nThe story continues.",
            "2.\nSecond Trial",
            "Notes",
        ]
    )
    assert result["chapters"] == [["page-0002", "page-0003"], ["page-0004"]]
    with pytest.raises(selected_scope.SelectedSourceStop):
        mapping(["1\nFirst Trial", "1\nFirst Trial", "2.\nSecond Trial"])
    assert selected_scope._opener_number("الفصل ٢") == 2
    assert selected_scope._opener_number("Chapter unknown") is None
    assert selected_scope._opener_number("1. control the inlet") is None
