"""Fail if any module defines the same top-level name twice.

A file spliced twice keeps both copies. Python binds the last one and nothing
reports the shadowing, so the earlier definition never runs: in a test file that
is a test that silently stops existing, and in a source file it is a check that
is present, reviewed and inert. This runs before every gate.
"""

from __future__ import annotations

import ast
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def defined_names(body: list[ast.stmt], *, bindings: bool) -> list[tuple[str, int]]:
    """Every name bound in one scope, with its line.

    A duplicated definition shadows at any depth, not only at module level, so
    this walks function bodies too. Inside a function a plain rebinding is normal
    Python, so only definitions count there; at module level a repeated binding is
    the splice this exists to catch.
    """
    names: list[tuple[str, int]] = []
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # A property's setter deliberately shares its getter's name.
            if any(
                isinstance(d, ast.Attribute) and d.attr in {"setter", "getter", "deleter"}
                for d in node.decorator_list
            ):
                continue
            names.append((node.name, node.lineno))
        elif isinstance(node, ast.ClassDef):
            names.append((node.name, node.lineno))
        elif bindings and isinstance(node, (ast.Assign, ast.AnnAssign)):
            if isinstance(node, ast.AnnAssign) and node.value is None:
                continue  # an annotation alone binds nothing
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    names.append((target.id, node.lineno))
    return names


def scopes(tree: ast.Module) -> list[tuple[str, list[ast.stmt]]]:
    found: list[tuple[str, list[ast.stmt]]] = [("<module>", tree.body)]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append((f"{node.name}()", node.body))
        elif isinstance(node, ast.ClassDef):
            found.append((f"class {node.name}", node.body))
    return found


def main(paths: list[str]) -> int:
    files: list[Path] = []
    for root in paths:
        target = ROOT / root
        if target.is_file():
            files.append(target)
        else:
            files.extend(sorted(target.rglob("*.py")))
    offenders = 0
    for path in files:
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError as exc:
            print(f"{path.relative_to(ROOT)}: cannot parse: {exc}")
            offenders += 1
            continue
        for scope, body in scopes(tree):
            bound = defined_names(body, bindings=scope == "<module>" or scope.startswith("class "))
            counts = Counter(name for name, _ in bound)
            for name, count in counts.items():
                if count > 1:
                    lines = [line for other, line in bound if other == name]
                    where = "" if scope == "<module>" else f" in {scope}"
                    print(
                        f"{path.relative_to(ROOT)}: {name} defined {count} times "
                        f"at lines {lines}{where}"
                    )
                    offenders += 1
    if offenders:
        print(f"\n{offenders} shadowed definitions in {len(files)} modules")
        return 1
    print(f"no shadowed definitions in {len(files)} modules")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["src", "tests"]))
