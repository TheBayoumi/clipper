"""FP-49: a missing package must not stop collection, a wrong tree must."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_conftest() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("clipper_root_conftest", ROOT / "conftest.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_package_records_a_skipped_check(monkeypatch, capsys):
    module = _load_conftest()
    monkeypatch.setitem(sys.modules, "clipper", None)

    module.pytest_configure()

    assert module.SKIP_REASON == module.MISSING_PACKAGE_REASON
    assert "identity check did not run" in capsys.readouterr().err


def test_a_wrong_tree_still_stops_the_run(monkeypatch, tmp_path):
    module = _load_conftest()
    decoy = types.ModuleType("clipper")
    decoy.__file__ = str(tmp_path / "elsewhere" / "clipper" / "__init__.py")
    monkeypatch.setitem(sys.modules, "clipper", decoy)

    with pytest.raises(SystemExit) as excinfo:
        module.pytest_configure()

    assert "expected" in str(excinfo.value)


def test_this_tree_passes_the_check():
    module = _load_conftest()

    assert module.check_identity(ROOT) is None
