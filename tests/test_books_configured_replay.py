"""Offline configured replay CLI policy, no model or remote execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from clipper.books import chapter, configured_replay, pipeline_plan, scripting
from clipper.books.cli import configure_books_parser, dispatch_books


def setup_config(tmp_path: Path, target: str = "brief") -> tuple[Path, dict]:
    config = pipeline_plan.template("a" * 64, target)
    for name in config["stages"]:
        if name not in {"source", "human_review"}:
            config["stages"][name]["enabled"] = False
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path, config


@pytest.mark.parametrize("target", ["brief", "script"])
def test_replay_entrypoint_consumes_actual_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    path, config = setup_config(tmp_path, target)
    expected = {
        "status": "BRIEF_READY_UNREVIEWED",
        "configured_execution_receipt_identity": "f" * 64,
        "configured_stage_results": {"argument": "REUSED"},
    }
    evaluate = Mock(return_value=expected)
    monkeypatch.setattr(chapter, "evaluate_hybrid_chapter", evaluate)
    report = configured_replay.replay_configured(
        config_path=path,
        selected_source=tmp_path / "source.json",
        section_manifest=tmp_path / "sections.json",
        artifact_root=tmp_path,
    )
    kwargs = evaluate.call_args.kwargs
    assert kwargs["pipeline_config"] == config
    assert kwargs["plan"] == chapter.ChapterPlan()
    assert kwargs["argument_completion"] is scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
    assert kwargs["script_completion"] is scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
    assert report["inference_calls"] == 0
    assert report["mode"] == "NATIVE_CACHE_REPLAY_ONLY"


@pytest.mark.parametrize("fault", ["enabled", "unsupported", "source_off"])
def test_replay_cannot_start_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    path, config = setup_config(tmp_path)
    if fault == "enabled":
        config["stages"]["argument"]["enabled"] = True
    elif fault == "unsupported":
        config["targets"] = ["video"]
    else:
        config["stages"]["source"]["enabled"] = False
    path.write_text(json.dumps(config))
    forbidden = Mock(side_effect=AssertionError("inference forbidden"))
    monkeypatch.setattr(scripting, "_ORIGINAL_LOCAL_CHAPTER_COMPLETION", forbidden)
    monkeypatch.setattr(scripting, "_local_chapter_completion", forbidden)
    with pytest.raises(chapter.ChapterStop):
        configured_replay.replay_configured(
            config_path=path,
            selected_source=tmp_path / "no-source.json",
            section_manifest=tmp_path / "no-sections.json",
            artifact_root=tmp_path,
        )
    forbidden.assert_not_called()


def test_replay_cli_sanitizes_failures(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = argparse.ArgumentParser()
    configure_books_parser(parser.add_subparsers())
    args = parser.parse_args(
        [
            "books",
            "pipeline-replay",
            "--config",
            str(tmp_path / "missing.json"),
            "--selected-source",
            str(tmp_path / "source.json"),
            "--section-manifest",
            str(tmp_path / "section.json"),
            "--artifact-root",
            str(tmp_path),
        ]
    )
    assert dispatch_books(args) == 2
    assert json.loads(capsys.readouterr().out) == {
        "status": "CONFIGURED_REPLAY_FAILED_CLOSED",
        "inference_calls": 0,
    }


def test_replay_cli_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        configured_replay,
        "replay_configured",
        lambda **kw: {
            "mode": "NATIVE_CACHE_REPLAY_ONLY",
            "inference_calls": 0,
        },
    )
    parser = argparse.ArgumentParser()
    configure_books_parser(parser.add_subparsers())
    args = parser.parse_args(
        [
            "books",
            "pipeline-replay",
            "--config",
            str(tmp_path / "config.json"),
            "--selected-source",
            str(tmp_path / "source.json"),
            "--section-manifest",
            str(tmp_path / "section.json"),
            "--artifact-root",
            str(tmp_path),
        ]
    )
    assert dispatch_books(args) == 0
    assert json.loads(capsys.readouterr().out)["inference_calls"] == 0


def _control(tmp_path, monkeypatch):
    from clipper.stage_contracts import content_fingerprint

    for name in ("GITHUB_ACTIONS", "CODESPACES", "CLIPPER_QWEN_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    cfg = pipeline_plan.template("a" * 64, "script")
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    job = tmp_path / "job.json"
    row = {"config": "cfg.json", "review": None, "brief_identity": None, "approval": None}

    def save():
        job.write_text(json.dumps({"schema": "clipper-private-sequence-v1", "chapters": [row]}))

    save()
    policy = {
        "schema": "clipper-private-controller-v1",
        "configurations": [content_fingerprint(cfg)],
        "source_rights_confirmed": True,
        "draft": False,
        "budget_seconds": 120,
        "max_steps": 10,
        "poll_seconds": 2,
        "max_attempts": 2,
        "manifests": [],
        "nli_revision": None,
        "media": None,
    }

    def run(pin=None):
        path = tmp_path / "policy.json"
        path.write_text(json.dumps(policy))
        return configured_replay.supervise(
            job, tmp_path, path, pin or content_fingerprint(policy), allow_local_inference=True
        )

    return run, policy, row, save


def test_controller_waits_without_replaying_then_resumes_and_rechecks(tmp_path, monkeypatch):
    flow = configured_replay
    run, _, row, save = _control(tmp_path, monkeypatch)
    first = dict(
        status="AWAITING_BRIEF_REVIEW", chapter=1, brief_identity="b" * 64, publish_eligible=False
    )
    end = dict(status="SCRIPTS_ACCEPTED", completed=[{"chapter": 1}], publish_eligible=False)
    runner = Mock(side_effect=[first, end, end])
    sleeps = []

    def answer(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            row.update(review="review.json", brief_identity="b" * 64)
            save()

    monkeypatch.setattr(flow, "_invoke", runner)
    monkeypatch.setattr(flow.time, "sleep", answer)
    assert run()["status"] == "SCRIPTS_ACCEPTED"
    assert runner.call_count == 2 and len(sleeps) == 2
    assert run()["status"] == "SCRIPTS_ACCEPTED" and runner.call_count == 3
    folder = next((tmp_path / "book-candidates" / "controllers").iterdir())
    assert len(list(folder.glob("*-claim.json"))) == 3
    assert len(list(folder.glob("*-result.json"))) == 3
    assert "review.json" not in "".join(p.read_text() for p in folder.glob("*.json"))
    next(folder.glob("*-result.json")).write_text("{}")
    with pytest.raises(chapter.ChapterStop):
        run()
    assert runner.call_count == 3


def test_controller_refuses_ambiguous_dispatch_after_restart(tmp_path, monkeypatch):
    run, _, _, _ = _control(tmp_path, monkeypatch)
    runner = Mock(side_effect=RuntimeError("worker interrupted"))
    monkeypatch.setattr(configured_replay, "_invoke", runner)
    with pytest.raises(RuntimeError):
        run()
    with pytest.raises(chapter.ChapterStop, match="unresolved"):
        run()
    assert runner.call_count == 1


@pytest.mark.parametrize(
    "key,bad",
    [
        ("max_steps", True),
        ("max_attempts", 0),
        ("budget_seconds", 9999999),
        ("poll_seconds", 0),
        ("draft", 1),
        ("manifests", ["x"]),
        ("configurations", ["a" * 64]),
        ("source_rights_confirmed", False),
        ("nli_revision", "latest"),
        ("media", {}),
        ("extra", None),
    ],
)
def test_controller_policy_fails_before_any_worker(tmp_path, monkeypatch, key, bad):
    run, policy, _, _ = _control(tmp_path, monkeypatch)
    forbidden = Mock(side_effect=AssertionError)
    monkeypatch.setattr(configured_replay, "_invoke", forbidden)
    with pytest.raises(chapter.ChapterStop):
        run("0" * 64)
    policy[key] = bad
    with pytest.raises(chapter.ChapterStop):
        run()
    forbidden.assert_not_called()


def test_semantic_guard_binds_qualifiers_numbers_and_omitted_evidence(monkeypatch, tmp_path):
    from clipper.books import brief_acceptance as quality

    quote = "The counter may advance by 15 steps only if the switch closes."
    beat = {
        "beat_id": "beat-001",
        "meaning": quote,
        "qualification": quote,
        "causal_link": quote,
        "spans": [{"id": "s0001", "quote": quote}],
    }
    brief = {"argument": quote, "beats": [beat], "coverage": [{"id": "s0001", "decision": "keep"}]}
    ledger = {"entries": [{"id": "s0001", "source_id": "p1", "text": quote, "kind": "text"}]}

    def evaluate(revision=None):
        return quality.assess_draft(brief, ledger, revision, tmp_path)

    assert evaluate()["decision"] == "SUPPORTED_DRAFT"
    beat["qualification"] = "The counter will always advance by 15 steps."
    assert evaluate()["decision"] == "REVIEW_REQUIRED"
    scorer = Mock(return_value=0.999)
    monkeypatch.setattr(quality, "_entailment", scorer)
    beat["qualification"] = "The counter may advance by 5 steps."
    assert evaluate("f" * 40)["decision"] == "REVIEW_REQUIRED"
    scorer.assert_not_called()
    beat["qualification"] = "The switch must close before the counter may advance."
    scorer.return_value = 0.61
    assert evaluate("f" * 40)["decision"] == "REVIEW_REQUIRED"
    scorer.return_value = 0.999
    result = evaluate("d" * 40)
    assert result["decision"] == "SUPPORTED_DRAFT" and quote not in json.dumps(result)
    count = scorer.call_count
    assert evaluate("d" * 40) == result and scorer.call_count == count
    scorer.reset_mock()
    scorer.side_effect = [0.999, 0.24]
    beat["qualification"] = quote
    brief["argument"] = "The switch enables the counter. The counter always advances."
    assert evaluate("e" * 40)["decision"] == "REVIEW_REQUIRED"
    assert [call.args[1] for call in scorer.call_args_list] == [
        "The switch enables the counter.",
        "The counter always advances.",
    ]
    scorer.reset_mock()
    brief["argument"] = "The switch was not the cause."
    assert evaluate("e" * 40)["decision"] == "REVIEW_REQUIRED"
    scorer.assert_not_called()
    brief["argument"] = quote
    brief["coverage"][0]["decision"] = "omit"
    assert evaluate("d" * 40)["decision"] == "REVIEW_REQUIRED"


def test_processor_kills_a_stalled_worker_and_refuses_invalid_response(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    flow = configured_replay
    popen = subprocess.Popen
    with open(tmp_path / "lock", "w") as lock:
        request = {"lock": lock.fileno()}

        def start(script):
            def spawn(args, **kwargs):
                assert args[1:] == ["-m", "clipper.books.configured_replay"]
                assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
                return popen([sys.executable, "-c", script], **kwargs)

            monkeypatch.setattr(flow.subprocess, "Popen", spawn)

        start("import os,time;open('pid','w').write(str(os.getpid()));time.sleep(30)")
        monkeypatch.chdir(tmp_path)
        with pytest.raises(subprocess.TimeoutExpired):
            flow._invoke(request, 0.5)
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / "pid").read_text()), 0)
        start("print('{}'); raise SystemExit(2)")
        with pytest.raises(chapter.ChapterStop):
            flow._invoke(request, 5)
        start("print('{}')")
        assert flow._invoke(request, 5) == {}


def test_classifier_uses_whole_units_and_checks_late_contradictions(monkeypatch):
    import contextlib
    from types import SimpleNamespace

    from clipper.books import brief_acceptance as quality

    pin = "1" * 40
    config = SimpleNamespace(
        id2label={0: "Contradiction", 1: "Entailment", 2: "Neutral"},
        _commit_hash=pin,
        max_position_embeddings=8,
    )
    seen = []

    def encode(text, claim, *, truncation, return_tensors):
        assert not truncation and return_tensors == "pt" and claim == "claim"
        return {"input_ids": SimpleNamespace(shape=(1, len(text) + 2), text=text)}

    probabilities = {"first": [0.001, 0.998, 0.001], "second": [0.005, 0.001, 0.994]}

    def classify(*, input_ids):
        seen.append(input_ids.text)
        return SimpleNamespace(
            logits=SimpleNamespace(
                softmax=lambda dim: [SimpleNamespace(tolist=lambda: probabilities[input_ids.text])]
            )
        )

    model = Mock(side_effect=classify)
    model.config = config
    loaded = Mock()
    loaded.AutoTokenizer.from_pretrained.return_value = encode
    loaded.AutoModelForSequenceClassification.from_pretrained.return_value.eval.return_value = model
    loaded.inference_mode = contextlib.nullcontext
    monkeypatch.setattr(quality.importlib, "import_module", lambda name: loaded)
    quality._classifier.cache_clear()
    try:
        assert quality._entailment(["first", "second"], "claim", pin) == 0.998
        assert seen == ["first", "second"]
        probabilities["second"] = [0.99, 0.001, 0.009]
        assert quality._entailment(["first", "second"], "claim", pin) == 0
        assert quality._entailment(["overlong"], "claim", pin) == 0
        assert len(seen) == 4
        with pytest.raises(ValueError, match="unverified"):
            quality._classifier("2" * 40)
    finally:
        quality._classifier.cache_clear()


def test_controller_cli_pins_compute_and_returns_explicit_hold(tmp_path, monkeypatch, capsys):
    from clipper.stage_contracts import content_fingerprint

    _, policy, _, _ = _control(tmp_path, monkeypatch)
    parser = argparse.ArgumentParser()
    configure_books_parser(parser.add_subparsers())
    base = [
        "books",
        "pipeline-run",
        "--job",
        str(tmp_path / "job.json"),
        "--artifact-root",
        str(tmp_path),
    ]
    policy.update(
        manifests=["d" * 64],
        draft=True,
        media={
            "reference": "ref.png",
            "reference_sha256": "a" * 64,
            "rights_confirmed": True,
            "local_gpu": True,
            "vision_revision": "c" * 40,
            "asr_revision": "d" * 40,
            "max_generations": 3,
        },
    )
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    run = Mock(
        return_value={
            "status": "AWAITING_BRIEF_REVIEW",
            "reason": "DRAFT_SUPPORT_UNCERTAIN",
            "publish_eligible": False,
        }
    )
    monkeypatch.setattr(configured_replay, "_invoke", run)

    def launch(*args):
        code = dispatch_books(parser.parse_args([*base, *args]))
        captured = capsys.readouterr()
        assert not captured.err and str(tmp_path) not in captured.out
        return code, json.loads(captured.out)["status"]

    assert launch("--allow-private-workers")[0] == 2
    permitted = [
        "--autonomous",
        str(path),
        "--policy-sha256",
        content_fingerprint(policy),
        "--allow-local-inference",
        "--allow-preproduction",
        "--allow-private-media",
    ]
    assert launch(*permitted)[0] == 2
    assert launch(*permitted, "--allow-private-workers")[0] == 2
    run.assert_not_called()
    assert launch(*permitted, "--allow-private-workers", "--allow-local-gpu") == (
        3,
        "REVIEW_REQUIRED",
    )
    assert run.call_args.args[0]["private_workers"] and run.call_args.args[0]["local_gpu"]


def test_controller_single_writer_refuses_truncated_tail(tmp_path, monkeypatch):
    from clipper.books import chapter_host

    run, _, _, _ = _control(tmp_path, monkeypatch)
    runner = Mock(return_value={"status": "PRIVATE_DRAFT_READY", "publish_eligible": False})
    monkeypatch.setattr(configured_replay, "_invoke", runner)
    with chapter_host._phase_lock(tmp_path, 0), pytest.raises(chapter.ChapterHostBlocked):
        run()
    assert run()["steps"] == 1 and run()["steps"] == 2
    folder = next((tmp_path / "book-candidates" / "controllers").iterdir())
    for path in folder.glob("0002-*.json"):
        path.unlink()
    with pytest.raises(chapter.ChapterStop, match="truncated"):
        run()
    assert runner.call_count == 2


def test_controller_bounded_wait_and_result_rejection(tmp_path, monkeypatch):
    flow = configured_replay
    run, policy, _, _ = _control(tmp_path, monkeypatch)
    policy["budget_seconds"] = 1
    current = [1.0]
    monkeypatch.setattr(flow.time, "time", lambda: current[0])
    monkeypatch.setattr(flow.time, "sleep", lambda n: current.__setitem__(0, current[0] + n + 0.1))
    runner = Mock(
        return_value={
            "status": "AWAITING_MASTER_REVIEW",
            "storyboard_identity": "d" * 64,
            "publish_eligible": False,
        }
    )
    monkeypatch.setattr(flow, "_invoke", runner)
    folder = tmp_path / "book-candidates" / "private-media" / ("d" * 64)
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text("{}")
    for _ in range(2):
        with pytest.raises(chapter.ChapterStop, match="time budget"):
            run()
    assert runner.call_count == 1
    policy["max_steps"] = 1
    runner.return_value = {"status": "PRIVATE_MEDIA_COMPLETE", "publish_eligible": True}
    with pytest.raises(chapter.ChapterStop, match="unexpected"):
        run()


def test_controller_child_quiet_validated_worker(tmp_path, monkeypatch, capsys):
    import io
    from types import SimpleNamespace

    from clipper.stage_contracts import content_fingerprint

    _, policy, _, _ = _control(tmp_path, monkeypatch)
    data = {
        "policy": policy,
        "policy_sha256": content_fingerprint(policy),
        "job_path": str(tmp_path / "job.json"),
        "root": str(tmp_path),
        "flags": {},
    }

    def execute(*a, **kw):
        print("private diagnostics")
        assert kw["controller"] == data
        return {"status": "SCRIPTS_ACCEPTED", "publish_eligible": False}

    monkeypatch.setattr(configured_replay, "run_sequence", execute)
    monkeypatch.setattr(
        configured_replay.sys,
        "stdin",
        SimpleNamespace(buffer=io.BytesIO(json.dumps(data).encode())),
    )
    configured_replay._child()
    captured = capsys.readouterr()
    assert not captured.err and json.loads(captured.out)["status"] == "SCRIPTS_ACCEPTED"
