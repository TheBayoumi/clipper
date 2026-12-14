"""The tree is the tree it is supposed to be.

Two failures tonight motivated this: a spliced file kept duplicate definitions and
the earlier copies never ran, and two branch files were absent with the suite
green because nothing imports a file that is not there. Both are silent by
construction, so they are checked rather than trusted.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _guard():
    path = ROOT / "tools" / "check_repository_integrity.py"
    spec = importlib.util.spec_from_file_location("check_repository_integrity", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_expected_path_is_present() -> None:
    guard = _guard()
    expected = guard.expected_paths()
    assert expected, "the manifest names nothing"
    assert guard.missing(expected) == []


def test_no_path_appeared_without_a_manifest_update() -> None:
    guard = _guard()
    extra = guard.unexpected(guard.tracked_paths(), guard.expected_paths())
    assert extra == [], f"update tools/integrity-manifest.txt in this commit: {extra}"


def test_no_definition_shadows_another_in_the_same_scope() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_no_shadowed_definitions.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
