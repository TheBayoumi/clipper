"""Refuse to report a test result from a tree other than this one.

The venv on the development machine has an editable install pointing at a
sibling checkout, so a run without PYTHONPATH silently tests different source.
A count from the wrong tree is worse than no count.
"""

from __future__ import annotations

import pathlib


def pytest_configure() -> None:
    root = pathlib.Path(__file__).resolve().parent
    import clipper

    source = pathlib.Path(clipper.__file__).resolve()
    expected = root / "src" / "clipper" / "__init__.py"
    if source != expected:
        raise SystemExit(
            f"clipper resolves to {source}, expected {expected}. "
            'Run with PYTHONPATH="$PWD/src" from the worktree root.'
        )
