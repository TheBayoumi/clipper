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

import importlib
import pathlib
import sys

SKIP_REASON: str | None = None

MISSING_PACKAGE_REASON = (
    "clipper is not importable here, so the tree identity check did not run; "
    "this run cannot prove which tree produced its results"
)


def check_identity(root: pathlib.Path) -> str | None:
    """Return None when clipper resolves to this tree, a reason when it is not
    importable at all, and raise when it resolves to a different tree."""
    try:
        clipper = importlib.import_module("clipper")
    except ImportError:
        return MISSING_PACKAGE_REASON

    source = pathlib.Path(clipper.__file__).resolve()
    expected = root / "src" / "clipper" / "__init__.py"
    if source != expected:
        raise SystemExit(
            f"clipper resolves to {source}, expected {expected}. "
            'Run with PYTHONPATH="$PWD/src" from the worktree root.'
        )
    return None


def pytest_configure(*_args: object) -> None:
    global SKIP_REASON
    root = pathlib.Path(__file__).resolve().parent
    SKIP_REASON = check_identity(root)
    if SKIP_REASON:
        print(f"WARNING: {SKIP_REASON}", file=sys.stderr)
