"""Offline configuration planning, independent of any model or host."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from clipper.books import pipeline_plan as plan
from clipper.books.cli import configure_books_parser, dispatch_books


def _rows(report):
    return {row["stage"]: row for row in report["ordered_stages"]}


def _input(config, root, name, body, dependencies=()):
    path = root / f"{name}.json"
    path.write_bytes(body)
    entry = config["stages"][name]
    specs = plan.registry()
    lineage = plan.semantic_lineage(config, specs)
    entry["input"] = {
        "schema": plan.DESCRIPTOR_SCHEMA,
        "identity": plan.stage_input_identity(
            name,
            plan.registry()[name],
            config["source_sha256"],
            entry["semantic"],
            dependencies,
            tuple(lineage[dep] for dep in specs[name].dependencies),
        ),
        "output_sha256": hashlib.sha256(body).hexdigest(),
        "path": path.name,
    }
    return entry["input"]["output_sha256"]


def test_disabled_dependencies_require_verified_bytes(tmp_path: Path) -> None:
    source = b'{"fixture":"source"}'
    config = plan.template(hashlib.sha256(source).hexdigest(), "script")
    config["stages"]["source"]["enabled"] = False
    forbidden = Mock(side_effect=AssertionError("provider must not run"))
    initial = _rows(plan.resolve(config, tmp_path, verifiers={"source": forbidden}))
    assert initial["source"]["status"] == "BLOCKED_DEPENDENCY"
    assert initial["script"]["status"] == "BLOCKED_DEPENDENCY"
    forbidden.assert_not_called()
    _input(config, tmp_path, "source", source)
    missing = _rows(plan.resolve(config, tmp_path))
    assert missing["source"]["reason"] == "UNVERIFIED_NO_STAGE_VALIDATOR"
    verifier = Mock(return_value=True)
    report = plan.resolve(config, tmp_path, verifiers={"source": verifier})
    rows = _rows(report)
    assert rows["source"]["status"] == "REUSE"
    assert rows["argument"]["status"] == "RUN"
    assert rows["audits"]["identity"] is None
    assert rows["human_review"]["status"] == "AWAITING_HUMAN_REVIEW"
    assert rows["script"]["status"] == "BLOCKED_DEPENDENCY"
    assert rows["narration"]["status"] == "DISABLED"
    assert report["mode"] == "DRY_RUN_ONLY"
    assert report["execution_authorized"] is False
    verifier.assert_called_once()
    (tmp_path / "source.json").write_bytes(b"changed")
    corrupt = _rows(plan.resolve(config, tmp_path, verifiers={"source": verifier}))
    assert corrupt["source"]["reason"] == "INPUT_BYTES_MISMATCH"


def test_exact_reuse_and_dependency_invalidation(tmp_path: Path) -> None:
    config = plan.template("a" * 64, "script")
    checks = {}
    hashes = {}
    for name in ("source", "argument", "audits", "reconcile", "human_review"):
        deps = plan.registry()[name].dependencies
        hashes[name] = _input(config, tmp_path, name, name.encode(), tuple(hashes[d] for d in deps))
        config["stages"][name]["enabled"] = False

        def verify(raw, descriptor, inputs, expected=name, names=deps):
            return raw == expected.encode() and tuple(inputs) == names

        checks[name] = verify
    result = _rows(plan.resolve(config, tmp_path, verifiers=checks))
    assert result["human_review"]["status"] == "REUSE"
    assert result["human_review"]["human_attestation"] == "HUMAN_ATTESTED_NOT_INDEPENDENTLY_PROVEN"
    assert result["adaptation"]["status"] == "RUN"
    assert result["script"]["status"] == "RUN"
    config["targets"] = ["brief"]
    brief = _rows(plan.resolve(config, tmp_path, verifiers=checks))
    assert brief["reconcile"]["identity"] == result["reconcile"]["identity"]
    config["stages"]["narration"]["semantic"]["voice"] = "af_bella"
    unrelated = _rows(plan.resolve(config, tmp_path, verifiers=checks))
    assert (
        unrelated["reconcile"]["semantic_lineage_sha256"]
        == (brief["reconcile"]["semantic_lineage_sha256"])
    )
    config["stages"]["argument"]["semantic"]["max_new_tokens"] = 2048
    changed = _rows(plan.resolve(config, tmp_path, verifiers=checks))
    assert changed["argument"]["reason"] == "INPUT_IDENTITY_MISMATCH"
    assert changed["reconcile"]["status"] == "BLOCKED_DEPENDENCY"
    assert (
        changed["reconcile"]["semantic_lineage_sha256"]
        != (brief["reconcile"]["semantic_lineage_sha256"])
    )
    config["source_sha256"] = "b" * 64
    changed_source = _rows(plan.resolve(config, tmp_path, verifiers=checks))
    assert changed_source["source"]["reason"] == "INPUT_IDENTITY_MISMATCH"


def test_untrusted_provenance_and_disabled_review(tmp_path: Path) -> None:
    config = plan.template("a" * 64)
    _input(config, tmp_path, "source", b"source")
    rejected = _rows(plan.resolve(config, tmp_path, verifiers={"source": lambda *_: False}))
    assert rejected["source"]["status"] == "UNVERIFIED"
    assert rejected["source"]["reason"] == "INPUT_CONTRACT_OR_PROVENANCE_REJECTED"
    config["stages"]["human_review"]["enabled"] = False
    rows = _rows(plan.resolve(config, tmp_path, verifiers={"source": lambda *_: True}))
    assert rows["human_review"]["reason"] == "HUMAN_ATTESTATION_REQUIRED"
    assert rows["script"]["status"] == "BLOCKED_DEPENDENCY"


def test_publication_is_still_unsupported(tmp_path):
    report = plan.resolve(plan.template("a" * 64, "publish"), tmp_path)
    assert _rows(report)["publish"]["status"] == "UNSUPPORTED"
    assert report["status"] == "PLAN_BLOCKED"


@pytest.mark.parametrize("target", ["visuals", "video", "render"])
def test_private_media_depends_on_measured_narration_and_review(tmp_path, target):
    config = plan.template("a" * 64, target)
    report = plan.resolve(config, tmp_path)
    rows = _rows(report)
    assert rows[target]["status"] == "BLOCKED_DEPENDENCY"
    assert rows[target]["support"] == "IMPLEMENTED"
    assert rows["direction"]["requested"] and rows["narration"]["requested"]
    assert not report["execution_authorized"] and not report["publish_eligible"]
    assert not rows["publish"]["requested"]
    assert "narration" in rows["visuals"]["dependencies"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda c: c["stages"].update(unknown={}),
        lambda c: c["stages"]["argument"].update(enabled=1),
        lambda c: c["stages"]["argument"]["semantic"].update(unknown=True),
        lambda c: c["stages"]["argument"]["semantic"].update(max_attempts=3),
        lambda c: c.update(targets=["script", "script"]),
        lambda c: c.update(targets=["unknown"]),
        lambda c: c["stages"]["source"].update(input={"validated": True}),
        lambda c: c["stages"].pop("source"),
    ],
)
def test_strict_config(tmp_path: Path, mutation) -> None:
    config = plan.template("a" * 64)
    assert plan.strict_json(json.dumps(config).encode()) == config
    mutation(config)
    with pytest.raises(plan.PlanError):
        plan.resolve(config, tmp_path)


@pytest.mark.parametrize(
    "specs",
    [
        {"x": plan.StageSpec(("x",), "x", "none")},
        {"x": plan.StageSpec(("y",), "x", "none")},
        {"x": plan.StageSpec(("y", "y"), "x", "none"), "y": plan.StageSpec((), "y", "none")},
    ],
)
def test_invalid_graph(specs) -> None:
    with pytest.raises(plan.PlanError):
        plan.ordered_stages(specs)


def test_cli_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    configure_books_parser(parser.add_subparsers())
    config_path = tmp_path / "plan.json"
    config_path.write_text(json.dumps(plan.template("a" * 64)), encoding="utf-8")
    args = parser.parse_args(
        [
            "books",
            "pipeline-plan",
            "--config",
            str(config_path),
            "--artifact-root",
            str(tmp_path),
        ]
    )
    assert dispatch_books(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "DRY_RUN_ONLY"
    assert report["status"] == "PLAN_BLOCKED"
    config_path.write_text('{"schema":1,"schema":2}', encoding="utf-8")
    assert dispatch_books(args) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "INVALID_CONFIGURATION"


@pytest.mark.parametrize("raw", [b"[]", b'{"a":1,"a":2}', b'{"a":NaN}', b"\xff"])
def test_invalid_json_variants(raw: bytes) -> None:
    with pytest.raises(plan.PlanError):
        plan.strict_json(raw)


@pytest.mark.parametrize(
    "fault", ["shape", "path", "nonobject", "voice", "pending", "symlink", "raises"]
)
def test_planner_uncovered_rejections(tmp_path: Path, fault: str) -> None:
    config = plan.template("a" * 64)
    _input(config, tmp_path, "source", b"source")
    if fault == "shape":
        config["stages"]["source"]["input"] = 1
    elif fault == "path":
        config["stages"]["source"]["input"]["path"] = "../escape.json"
    elif fault == "nonobject":
        with pytest.raises(plan.PlanError):
            plan.resolve([], tmp_path)
        return
    elif fault == "voice":
        config["stages"]["narration"]["semantic"]["voice"] = "invalid"
    elif fault == "pending":
        _input(config, tmp_path, "audits", b"audits")
        report = _rows(plan.resolve(config, tmp_path, verifiers={"source": lambda *_: True}))
        assert report["audits"]["reason"] == "INPUT_DEPENDENCIES_NOT_VERIFIED"
        return
    elif fault == "symlink":
        (tmp_path / "source.json").unlink()
        (tmp_path / "target.json").write_bytes(b"source")
        (tmp_path / "source.json").symlink_to(tmp_path / "target.json")
        report = _rows(plan.resolve(config, tmp_path, verifiers={"source": lambda *_: True}))
        assert report["source"]["reason"] == "INPUT_PATH_REDIRECTED"
        return
    else:

        def rejects(*_):
            raise RuntimeError("private details omitted")

        report = _rows(plan.resolve(config, tmp_path, verifiers={"source": rejects}))
        assert report["source"]["reason"] == "INPUT_VERIFICATION_FAILED"
        return
    with pytest.raises(plan.PlanError):
        plan.resolve(config, tmp_path)


def test_actual_selected_source_validator(tmp_path: Path) -> None:
    from public_book_fixture_support import _selected_hybrid_source

    (tmp_path / "fixture").mkdir()
    _runner, selected, _section = _selected_hybrid_source(tmp_path / "fixture")
    raw = selected.read_bytes()
    config = plan.template(hashlib.sha256(raw).hexdigest())
    _input(config, tmp_path, "source", raw)
    config["stages"]["source"]["enabled"] = False
    report = _rows(
        plan.resolve(config, tmp_path, verifiers={"source": plan.verify_selected_source})
    )
    assert report["source"]["status"] == "REUSE"
    descriptor = config["stages"]["source"]["input"]
    assert not plan.verify_selected_source(raw, descriptor, {"unexpected": b"bytes"})
    assert not plan.verify_selected_source(b"changed", descriptor, {})
    (tmp_path / "config.json").write_bytes(b"")
    with pytest.raises(plan.PlanError):
        plan.plan_file(tmp_path / "config.json", tmp_path)


def test_sequence_cli_sanitizes_errors_and_preserves_privacy(tmp_path, monkeypatch, capsys):
    import argparse

    from clipper.books import configured_replay

    def run(*args, **kwargs):
        print("PRIVATE_TEXT")
        if kwargs["allow_local_inference"]:
            raise RuntimeError("PRIVATE_TEXT")
        return {"status": "AWAITING_SCRIPT_REVIEW", "publish_eligible": False}

    monkeypatch.setattr(configured_replay, "run_sequence", run)
    parser = argparse.ArgumentParser()
    configure_books_parser(parser.add_subparsers())
    args = ["books", "pipeline-run", "--job", "job.json", "--artifact-root", str(tmp_path)]
    assert dispatch_books(parser.parse_args(args)) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "AWAITING_SCRIPT_REVIEW"
    assert dispatch_books(parser.parse_args([*args, "--allow-local-inference"])) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "PRIVATE_SEQUENCE_STOPPED"


def test_private_diagnostics_are_bounded_and_never_leak_to_cli(tmp_path, monkeypatch, capsys):
    from argparse import Namespace

    from clipper.books import cli

    args = Namespace(
        artifact_root=tmp_path,
        books_action="chapter-evaluate",
        candidate_ref="a" * 64,
        progress=None,
        section_manifest=None,
        run_manifest=None,
        review_file=None,
    )
    public = {"status": "CHAPTER_PREPRODUCTION_READY_UNREVIEWED", "publish_eligible": False}

    def evaluate(*args, **kwargs):
        print("PRIVATE" + "x" * 262144)
        return {**public, "secret": "PRIVATE"}

    monkeypatch.setattr(cli.chapter, "evaluate_chapter", evaluate)
    assert dispatch_books(args) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == public and captured.err == ""
    (log,) = list((tmp_path / "book-candidates" / "evaluation-console").glob("*.json"))
    private = json.loads(log.read_bytes())
    assert private["truncated"] is True and len(private["diagnostics"]) == 262144
    monkeypatch.setattr(cli.evaluation, "_store", Mock(side_effect=OSError("PRIVATE")))
    assert dispatch_books(args) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err) == {
        "status": "PRIVATE_EVALUATION_FAILED_CLOSED",
        "publish_eligible": False,
    }


def test_legacy_recorded_responses_are_bound_to_exact_file_bytes(tmp_path, monkeypatch):
    from argparse import Namespace

    from clipper.books import cli

    responses = tmp_path / "replies.json"
    args = Namespace(
        artifact_root=tmp_path,
        candidate_ref="a" * 64,
        progress=None,
        section_manifest=None,
        review_file=None,
        responses=responses,
    )
    options = cli.evaluation.EvaluationOptions()
    evaluate = Mock(return_value={"status": "ready"})
    monkeypatch.setattr(cli.BookOrchestrator, "evaluate_candidate", evaluate)
    responses.write_bytes(b'{"bad":1}')
    with pytest.raises(cli.evaluation.EvaluationStop, match="SHA-256"):
        cli._run_legacy_private_evaluation(args, options)
    evaluate.assert_not_called()
    data = {"b" * 64: "reply"}
    responses.write_bytes(json.dumps(data, indent=2).encode())
    assert cli._run_legacy_private_evaluation(args, options) == {"status": "ready"}
    assert evaluate.call_args.kwargs["recorded_responses"] == data
    assert (
        evaluate.call_args.kwargs["response_file_sha256"]
        == hashlib.sha256(responses.read_bytes()).hexdigest()
    )


def test_owner_file_ingest_requires_one_unambiguous_source(tmp_path):
    from argparse import Namespace

    from clipper.books import cli

    args = Namespace(
        books_action="ingest",
        artifact_root=tmp_path,
        source=tmp_path / "missing",
        author=None,
        pdf_chapter_request=None,
        title="Synthetic",
    )
    with pytest.raises(cli.BookRunError, match="--author"):
        dispatch_books(args)
    args.author = "Author"
    args.pdf_chapter_request = tmp_path / "chapter"
    with pytest.raises(cli.BookRunError, match="cannot be combined"):
        dispatch_books(args)
