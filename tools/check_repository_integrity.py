"""Fail when the tree has lost a file it is supposed to have, or gained one silently.

A container loss, a bad merge or a partial replay can remove a module, a test or a
workflow and leave every remaining test green: nothing imports a file that is
simply absent, so the suite passes over a smaller tree. The only signal tonight
was a source-file count dropping by one, and nothing failed on it.

The manifest is version controlled on purpose. It is never regenerated from the
tree being checked, because that would legitimise an accidental deletion; a
deliberate addition, removal or rename updates it in the same reviewed commit.

Paths are checked rather than modules imported: importing may need credentials,
optional dependencies or a running service, and this runs before the expensive
tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tools" / "integrity-manifest.txt"
WATCHED = ("src", "tests", "scripts")
WATCHED_SUFFIXES = {".py"}
WORKFLOWS = ROOT / ".github" / "workflows"
WORKFLOW_SUFFIXES = {".yml", ".yaml"}


def tracked_paths() -> list[str]:
    """Every path the manifest is expected to name, sorted."""
    found: list[str] = []
    for directory in WATCHED:
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file() and path.suffix in WATCHED_SUFFIXES:
                found.append(path.relative_to(ROOT).as_posix())
    for path in sorted(WORKFLOWS.rglob("*")):
        if path.is_file() and path.suffix in WORKFLOW_SUFFIXES:
            found.append(path.relative_to(ROOT).as_posix())
    return sorted(found)


def expected_paths() -> list[str]:
    if not MANIFEST.is_file():
        raise SystemExit(f"the integrity manifest is absent: {MANIFEST.relative_to(ROOT)}")
    return [
        line.strip()
        for line in MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def missing(expected: list[str]) -> list[str]:
    return [path for path in expected if not (ROOT / path).exists()]


def unexpected(present: list[str], expected: list[str]) -> list[str]:
    known = set(expected)
    return [path for path in present if path not in known]


def main(argv: list[str]) -> int:
    if argv == ["--write"]:
        # Deliberate only: the manifest is written by hand, reviewed in the commit
        # that adds, removes or renames a file.
        MANIFEST.write_text("\n".join(tracked_paths()) + "\n", encoding="utf-8")
        print(f"wrote {len(tracked_paths())} paths to {MANIFEST.relative_to(ROOT)}")
        return 0

    expected = expected_paths()
    present = tracked_paths()
    gone = missing(expected)
    extra = unexpected(present, expected)
    for path in gone:
        print(f"missing: {path}")
    for path in extra:
        print(f"unexpected: {path} (update the manifest in the same commit if intended)")
    if gone or extra:
        print(
            f"\n{len(gone)} missing and {len(extra)} unexpected of {len(expected)} expected paths"
        )
        return 1
    print(f"integrity: {len(expected)} expected paths all present, none unexpected")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
