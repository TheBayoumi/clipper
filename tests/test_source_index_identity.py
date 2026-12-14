"""FP-53: the source-index writer refuses a foreign deployment before it writes.

The writer is resolved by name, so the callee is the boundary that has to check.
This runs the real function with a real file on a real directory and proves the
refusal happens before anything is mutated.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

MEDIA_ROOT = "/media"


def _writer(media_root: Path):
    source = Path("scripts/modal_pipeline.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    names = {
        "_atomic_write_json",
        "_sha256",
        "_youtube_video_id",
        "_deployment_identity_record",
        "require_carried_identity",
        "persist_source_index",
    }
    functions = [
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions} == names
    for node in functions:
        node.decorator_list = []
    tree = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *functions,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(tree)

    class FakeVolume:
        def __init__(self) -> None:
            self.reloads = 0
            self.commits = 0

        def reload(self) -> None:
            self.reloads += 1

        def commit(self) -> None:
            self.commits += 1

    volume = FakeVolume()
    namespace: dict[str, object] = {
        "Any": object,
        "Path": Path,
        "json": json,
        "hashlib": hashlib,
        "re": re,
        "uuid": uuid,
        "urlparse": urlparse,
        "parse_qs": parse_qs,
        "MEDIA_ROOT": str(media_root),
        "media_cache": volume,
        "APP_NAME": "clipper-production-pipeline",
        "DEPLOYED_GIT_SHA": "a" * 40,
        "DEPLOYMENT_RUN_ID": "1234",
        "DEPLOYMENT_ATTEMPT": "1",
    }
    exec(compile(tree, "scripts/modal_pipeline.py", "exec"), namespace)  # noqa: S102
    return namespace["persist_source_index"], volume


def _evidence(media_root: Path, identity: dict[str, str]) -> dict[str, object]:
    target = media_root / "inputs" / "v1.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"source master")
    return {
        "video_id": "v1",
        "channel_id": "UC1",
        "canonical_identity": {
            "video_id": "v1",
            "channel_id": "UC1",
            "webpage_url": "https://www.youtube.com/watch?v=v1",
        },
        "volume_path": "/inputs/v1.mp4",
        "sha256": hashlib.sha256(b"source master").hexdigest(),
        "deployment_identity": identity,
    }


def test_a_foreign_deployment_is_refused_before_the_index_is_written(tmp_path: Path) -> None:
    writer, volume = _writer(tmp_path)
    foreign = {
        "app": "clipper-production-pipeline",
        "deployed_git_sha": "a" * 40,
        "deployment_run_id": "1234",
        "deployment_attempt": "2",
    }
    with pytest.raises(RuntimeError, match="different attempt of the run"):
        writer(_evidence(tmp_path, foreign))
    assert not (tmp_path / "source-index").exists()
    assert volume.reloads == 0
    assert volume.commits == 0


def test_the_matching_deployment_writes_the_index_without_the_identity(tmp_path: Path) -> None:
    writer, volume = _writer(tmp_path)
    matching = {
        "app": "clipper-production-pipeline",
        "deployed_git_sha": "a" * 40,
        "deployment_run_id": "1234",
        "deployment_attempt": "1",
    }
    result = writer(_evidence(tmp_path, matching))

    index = json.loads((tmp_path / "source-index" / "v1.json").read_text(encoding="utf-8"))
    assert "deployment_identity" not in index
    assert "deployment_identity" not in result
    assert index["video_id"] == "v1"
    assert volume.commits == 1
