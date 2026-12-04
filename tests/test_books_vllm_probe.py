from __future__ import annotations

import os
import subprocess
import sys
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
