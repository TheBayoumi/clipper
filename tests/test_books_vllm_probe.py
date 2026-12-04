from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
import os
import subprocess
import sys
import tempfile
import types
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

    assert (
        vllm_probe.probe_in_container("test", speed=False, breakdown=False)["status"] == "PROBE_OK"
    )
    report = vllm_probe.import_check()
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
    assert sequence_limits == [vllm_probe.MAX_NUM_SEQS] * 2
    assert all(1 <= limit <= 40 for limit in sequence_limits)
