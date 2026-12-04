from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
import os
import subprocess
import sys
import tempfile
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from clipper.books import vllm_probe


def test_capture_output_tails_both_streams_and_restores_descriptors(
    capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(vllm_probe.tempfile, "tempdir", str(tmp_path))

    # Use the actual descriptors because pytest replaces sys.stdout and sys.stderr.
    with (
        os.fdopen(1, "w", encoding="utf-8", closefd=False) as stdout,
        os.fdopen(2, "w", encoding="utf-8", closefd=False) as stderr,
        pytest.raises(RuntimeError, match="probe failed"),
        vllm_probe._capture_output() as tail,
    ):
        print("discarded " + "界" * 6000, file=stdout, flush=True)
        print("inside stdout", file=stdout, flush=True)
        print("inside stderr", file=stderr, flush=True)
        subprocess.run(
            [sys.executable, "-c", "import sys; print('child stderr', file=sys.stderr)"],
            check=True,
        )
        captured = tail()
        assert len(captured) == 6000
        assert "discarded" not in captured
        assert "inside stdout" in captured
        assert "inside stderr" in captured
        assert "child stderr" in captured
        raise RuntimeError("probe failed")

    os.write(1, b"restored stdout\n")
    os.write(2, b"restored stderr\n")
    output = capfd.readouterr()
    assert output.out == "restored stdout\n"
    assert output.err == "restored stderr\n"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure", ["download", "engine"])
def test_probe_load_failure_returns_container_log(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    def download(*args: Any, **kwargs: Any) -> None:
        os.write(2, b"checkpoint download\n")
        if failure == "download":
            raise RuntimeError("download failed")

    def load(**kwargs: Any) -> None:
        assert os.environ["VLLM_LOGGING_LEVEL"] == "DEBUG"
        os.write(2, b"engine root cause\n")
        raise RuntimeError("engine failed")

    monkeypatch.setattr(vllm_probe, "_ensure_image_packages", lambda: [])
    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "INFO")
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=load))
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=download)
    )

    result = vllm_probe.probe_in_container("test", speed=False, breakdown=False)

    assert result["status"] == "PROBE_LOAD_FAILED"
    assert f"RuntimeError: {failure} failed" in result["traceback"]
    assert "checkpoint download" in result["container_log_tail"]
    if failure == "engine":
        assert "engine root cause" in result["container_log_tail"]
        assert isinstance(result["download_seconds"], float)
    else:
        assert result["download_seconds"] is None


@pytest.mark.parametrize("cutlass_installed", [True, False])
def test_probe_caps_engine_sequences_and_reports_cutlass(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cutlass_installed: bool,
) -> None:
    sequence_limits: list[int] = []
    reports: list[dict[str, Any]] = []

    def build(*args: Any, cpu_only: bool) -> tuple[types.SimpleNamespace, types.SimpleNamespace]:
        target = vllm_probe.import_check if cpu_only else vllm_probe.probe_in_container

        def remote(*arguments: Any) -> dict[str, Any]:
            report = target(*arguments)
            reports.append(report)
            return report

        return (
            types.SimpleNamespace(run=lambda **kwargs: nullcontext()),
            types.SimpleNamespace(remote=remote),
        )

    def configure_engine(*, max_num_seqs: int, **kwargs: Any) -> types.SimpleNamespace:
        sequence_limits.append(max_num_seqs)
        return types.SimpleNamespace(create_model_config=lambda: None)

    def distribution_version(name: str) -> str:
        if name != "nvidia-cutlass-dsl":
            return "test"
        if not cutlass_installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return "4.8.0"

    cutlass_origin = tmp_path / "cutlass.py"
    cutlass_spec = importlib.util.spec_from_file_location("cutlass", cutlass_origin)
    assert cutlass_spec is not None
    cutlass = importlib.util.module_from_spec(cutlass_spec) if cutlass_installed else None
    monkeypatch.setitem(sys.modules, "cutlass", cutlass)
    monkeypatch.setattr(vllm_probe, "_ensure_image_packages", lambda: [])
    monkeypatch.setattr(vllm_probe, "_measure", lambda *args: {})
    monkeypatch.setattr(vllm_probe, "_probe_client", lambda workspace: (None, nullcontext()))
    monkeypatch.setattr(vllm_probe, "build", build)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(importlib.metadata, "version", distribution_version)
    monkeypatch.setattr(importlib.metadata, "requires", lambda name: [])
    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "INFO")
    caplog.set_level(logging.DEBUG)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            cuda=types.SimpleNamespace(get_device_name=lambda index: "L4", device_count=lambda: 2),
            version=types.SimpleNamespace(cuda="test"),
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=configure_engine))
    monkeypatch.setitem(
        sys.modules,
        "vllm.engine.arg_utils",
        types.SimpleNamespace(EngineArgs=configure_engine),
    )
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.registry", types.SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=lambda *a, **kw: None),
    )
    monkeypatch.setitem(sys.modules, "transformers", None)

    args = ["--execute", "--journal-root", str(tmp_path), "--max-num-seqs", "3"]
    assert vllm_probe.main(args) == 0
    assert vllm_probe.main([*args, "--cpu-check"]) == 0
    decode_report, report = reports
    assert decode_report["status"] == "PROBE_OK"
    assert report["status"] == "IMPORT_OK"
    engine = report["engine"]
    assert engine["model_config"] == "ok"
    assert report["sys_path"] == sys.path
    if cutlass_installed:
        assert engine["cutlass_import"] == "ok"
        assert engine["cutlass_origin"] == str(cutlass_origin)
        assert engine["version_cutlass"] == "4.8.0"
    else:
        assert engine["cutlass_import"].startswith("ModuleNotFoundError:")
        assert engine["cutlass_origin"] is None
        assert engine["version_cutlass"] is None
    assert sequence_limits == [3, 3]


@pytest.mark.parametrize("max_num_seqs", [0, 41, 256, 1.5, True])
def test_run_rejects_invalid_sequence_limits_before_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, max_num_seqs: Any
) -> None:
    def unexpected_client(workspace: str) -> None:
        pytest.fail("invalid sequence limit reached client creation")

    monkeypatch.setattr(vllm_probe, "_probe_client", unexpected_client)
    with pytest.raises(ValueError, match=rf"1\.\.40, got {max_num_seqs!r}$"):
        vllm_probe.run("test", 1800, execute=True, journal_root=tmp_path, max_num_seqs=max_num_seqs)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("max_num_seqs", [1, 8, 40])
def test_run_accepts_valid_sequence_limits(max_num_seqs: int) -> None:
    plan = vllm_probe.run("test", 1800, execute=False, max_num_seqs=max_num_seqs)

    assert plan["status"] == "PLAN_ONLY"
    assert plan["max_num_seqs"] == max_num_seqs


def test_measure_samples_device_wide_memory_after_each_run() -> None:
    gib = 1024**3
    totals = (24 * gib - gib // 8, 20 * gib)
    free_by_tokens = {
        vllm_probe.PROBE_TOKENS: (4 * gib, 6 * gib),
        vllm_probe.BREAKDOWN_TOKENS: (6 * gib, 2 * gib + gib // 8),
        vllm_probe.TIMED_TOKENS: (5 * gib, 4 * gib),
    }
    samples: list[tuple[int, int]] = []
    generated_tokens = 0

    def generate(
        prompts: list[str], sampling: types.SimpleNamespace
    ) -> list[types.SimpleNamespace]:
        nonlocal generated_tokens
        generated_tokens = sampling.max_tokens
        completion = types.SimpleNamespace(text="sample", token_ids=[1])
        return [types.SimpleNamespace(outputs=[completion])]

    def mem_get_info(index: int) -> tuple[int, int]:
        samples.append((generated_tokens, index))
        return free_by_tokens[generated_tokens][index], totals[index]

    vllm = types.SimpleNamespace(SamplingParams=types.SimpleNamespace)
    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(device_count=lambda: 2, mem_get_info=mem_get_info)
    )
    measured = vllm_probe._measure(vllm, torch, types.SimpleNamespace(generate=generate), "test")

    assert samples == [(tokens, index) for tokens in free_by_tokens for index in range(2)]
    assert measured["peak_gib_per_gpu"] == [19.88, 17.88]
    assert measured["peak_gib_per_gpu_basis"] == (
        "device-wide used memory sampled after each generate returns; "
        "lower bound, not a high-water mark"
    )
    assert measured["total_gib_per_gpu"] == [23.88, 20.0]
