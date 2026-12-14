"""Refuse to report a test result from a tree other than this one.

The venv on the development machine has an editable install pointing at a
sibling checkout, so a run without PYTHONPATH silently tests different source.
A count from the wrong tree is worse than no count.

FP-49: two workflows run pytest from the repository root without installing the
package, and with the src layout the import below used to raise before any test
ran. A missing package is now recorded as a skipped identity check, printed so
it shows in the job log, and exposed as SKIP_REASON. A package that resolves to
a different tree still stops the run, because that is the case this file exists
to catch.
"""

from __future__ import annotations

import os
import pathlib
import sys
from importlib import import_module
from importlib.util import find_spec

import pytest

SKIP_REASON: str | None = None

MISSING_PACKAGE_REASON = (
    "clipper is not importable here, so the tree identity check did not run; "
    "this run cannot prove which tree produced its results"
)


def check_identity(root: pathlib.Path) -> str | None:
    """Return None when clipper resolves to this tree, a reason only when no package can
    be found, and raise when its origin or initialization fails validation."""
    spec = find_spec("clipper")
    if spec is None:
        return MISSING_PACKAGE_REASON

    expected = root / "src" / "clipper" / "__init__.py"
    check_origin(spec.origin, expected)
    clipper = import_module("clipper")
    check_origin(getattr(clipper, "__file__", None), expected)
    return None


def check_origin(origin: str | None, expected: pathlib.Path) -> None:
    if origin is None or pathlib.Path(origin).resolve() != expected:
        raise SystemExit(
            f"clipper resolves to {origin}, expected {expected}. "
            'Run with PYTHONPATH="$PWD/src" from the worktree root.'
        )


def pytest_configure(*_args: object) -> None:
    global SKIP_REASON
    root = pathlib.Path(__file__).resolve().parent
    SKIP_REASON = check_identity(root)
    if SKIP_REASON:
        print(f"WARNING: {SKIP_REASON}", file=sys.stderr)


@pytest.fixture(autouse=True)
def _reset_producer_inventory() -> object:
    """Keep the run-scoped producer inventory from leaking between tests.

    FP-30 closes admission per execution id and the registry is process-global, so
    two tests that share an execution id would otherwise see each other's closure.
    """
    from clipper import producer_inventory

    execution_id = os.environ.get("CLIPPER_EXECUTION_ID", "").strip()
    if execution_id:
        producer_inventory.reset(execution_id)
    yield
    if execution_id:
        producer_inventory.reset(execution_id)
