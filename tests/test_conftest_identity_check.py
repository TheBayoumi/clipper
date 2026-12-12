"""FP-49: a missing package must not stop collection, a wrong tree must."""

from __future__ import annotations

import importlib.util
import pathlib
import types
from importlib.machinery import ModuleSpec

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_conftest() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("clipper_root_conftest", ROOT / "conftest.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _use_expected_spec(module: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> str:
    origin = str(ROOT / "src" / "clipper" / "__init__.py")
    monkeypatch.setattr(module, "find_spec", lambda _: ModuleSpec("clipper", None, origin=origin))
    return origin


def test_missing_package_records_a_skipped_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _load_conftest()
    monkeypatch.setattr(module, "find_spec", lambda _: None)
    module.pytest_configure()
    assert module.SKIP_REASON == module.MISSING_PACKAGE_REASON
    assert "identity check did not run" in capsys.readouterr().err


@pytest.mark.parametrize("originless", [False, True])
def test_wrong_tree_stops_before_import(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, originless: bool
) -> None:
    module = _load_conftest()
    origin = None if originless else str(tmp_path / "clipper" / "__init__.py")
    monkeypatch.setattr(module, "find_spec", lambda _: ModuleSpec("clipper", None, origin=origin))

    def unexpected_import(_: str) -> types.ModuleType:
        pytest.fail("origin check must precede import")

    monkeypatch.setattr(module, "import_module", unexpected_import)
    with pytest.raises(SystemExit, match="expected"):
        module.pytest_configure()


@pytest.mark.parametrize(
    "error", [ImportError("initialization broke"), ModuleNotFoundError("dependency missing")]
)
def test_package_initialization_failure_is_not_a_skip(
    monkeypatch: pytest.MonkeyPatch, error: ImportError
) -> None:
    module = _load_conftest()

    _use_expected_spec(module, monkeypatch)

    def broken_import(_: str) -> types.ModuleType:
        raise error

    monkeypatch.setattr(module, "import_module", broken_import)
    with pytest.raises(type(error), match=str(error)):
        module.check_identity(ROOT)


def test_this_tree_passes_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_conftest()
    origin = _use_expected_spec(module, monkeypatch)
    package = types.ModuleType("clipper")
    package.__file__ = origin
    monkeypatch.setattr(module, "import_module", lambda _: package)
    assert module.check_identity(ROOT) is None
