"""One description of the store's shape, and the checks derived from it.

The store's validation used to be hand-written per field, which is how a field
added later could slip past it: the schema lived in the validators rather than in
a declaration they read. This module is the declaration and the engine that reads
it. A field that is not declared here is refused, so adding one without declaring
it fails rather than passing quietly.

What a schema cannot express is left where it belongs: the relational invariants -
generation ordinals increasing per pair, exactly one current generation, a receipt
agreeing with its own generation's tip - are checked in `scripts/review_verdicts.py`
after the shape has been established. Shape first, then relations.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

SHA256_RE = re.compile(r"[0-9a-f]{64}")


class SchemaRefusal(Exception):
    """A shape that is not the declared one."""


# --------------------------------------------------------------------------
# the vocabulary


def obj(fields: dict[str, Any], *, required: tuple[str, ...] = (), optional: tuple[str, ...] = ()):
    """An object with exactly these keys: anything else is refused."""
    return {"kind": "object", "fields": fields, "required": required, "optional": optional}


def mapping(key: Any, value: Any):
    """An object whose keys are data rather than names: every key must match `key`."""
    return {"kind": "map", "key": key, "value": value}


def seq(item: Any):
    return {"kind": "list", "item": item}


def ref():
    """A full ref, judged by git itself rather than by a pattern that approximates it."""
    return {"kind": "ref"}


def text(pattern: re.Pattern[str] | None = None, *, nonblank: bool = False):
    return {"kind": "str", "pattern": pattern, "nonblank": nonblank}


def choice(*values: str):
    return {"kind": "choice", "values": values}


def whole(minimum: int | None = None):
    return {"kind": "int", "minimum": minimum}


def boolean():
    return {"kind": "bool"}


def timestamp():
    return {"kind": "timestamp"}


def nullable(spec: Any):
    return {"kind": "nullable", "spec": spec}


def literal(value: Any):
    return {"kind": "literal", "value": value}


# --------------------------------------------------------------------------
# the engine


def check(value: Any, spec: Any, where: str) -> None:
    kind = spec["kind"]
    if kind == "nullable":
        if value is None:
            return
        check(value, spec["spec"], where)
        return
    if kind == "ref":
        if not isinstance(value, str) or not valid_ref(value):
            raise SchemaRefusal(f"{where}: {fingerprint(value)} is not a ref git accepts")
        return
    if kind == "literal":
        if value != spec["value"]:
            raise SchemaRefusal(f"{where}: expected {spec['value']!r}, found {fingerprint(value)}")
        return
    if kind == "object":
        if not isinstance(value, dict):
            raise SchemaRefusal(f"{where}: expected an object, found {type(value).__name__}")
        declared = set(spec["required"]) | set(spec["optional"])
        unexpected = sorted(set(value) - declared)
        if unexpected:
            # A key can be data rather than a name - a destination URL used as a map
            # key can carry a token - so the diagnostic carries its fingerprint and
            # never the key itself.
            shown = ", ".join(fingerprint(key) for key in unexpected)
            raise SchemaRefusal(f"{where}: carries {shown}, which this schema does not declare")
        missing = set(spec["required"]) - set(value)
        if missing:
            raise SchemaRefusal(f"{where}: missing {sorted(missing)}")
        for key, sub in spec["fields"].items():
            if key in value:
                check(value[key], sub, f"{where}.{key}")
        return
    if kind == "map":
        if not isinstance(value, dict):
            raise SchemaRefusal(f"{where}: expected an object, found {type(value).__name__}")
        for key, item in value.items():
            check(key, spec["key"], f"{where} key")
            check(item, spec["value"], f"{where}[key {fingerprint(key)}]")
        return
    if kind == "list":
        if not isinstance(value, list):
            raise SchemaRefusal(f"{where}: expected a list, found {type(value).__name__}")
        for index, item in enumerate(value):
            check(item, spec["item"], f"{where}[{index}]")
        return
    if kind == "str":
        if not isinstance(value, str):
            raise SchemaRefusal(f"{where}: expected a string, found {type(value).__name__}")
        if spec["nonblank"] and not value.strip():
            raise SchemaRefusal(f"{where}: must not be blank")
        if spec["pattern"] is not None and not spec["pattern"].fullmatch(value):
            raise SchemaRefusal(
                f"{where}: {fingerprint(value)} does not match {spec['pattern'].pattern}"
            )
        return
    if kind == "choice":
        if value not in spec["values"]:
            raise SchemaRefusal(
                f"{where}: {fingerprint(value)} is not one of {', '.join(spec['values'])}"
            )
        return
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaRefusal(f"{where}: expected an integer, found {type(value).__name__}")
        if spec["minimum"] is not None and value < spec["minimum"]:
            raise SchemaRefusal(f"{where}: {fingerprint(value)} is below {spec['minimum']}")
        return
    if kind == "bool":
        if not isinstance(value, bool):
            raise SchemaRefusal(f"{where}: expected a boolean, found {type(value).__name__}")
        return
    if kind == "timestamp":
        if not isinstance(value, str) or not value.strip():
            raise SchemaRefusal(f"{where}: the timestamp is missing, so its instant is unknown")
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise SchemaRefusal(
                f"{where}: {fingerprint(value)} is not an ISO 8601 timestamp"
            ) from exc
        if parsed.tzinfo is None:
            raise SchemaRefusal(f"{where}: {fingerprint(value)} carries no UTC offset")
        return
    raise SchemaRefusal(f"{where}: unknown schema kind {kind!r}")


def valid_ref(ref: str) -> bool:
    """Git is the authority on what a ref is, so git is asked.

    The pattern this replaced was wrong in both directions: it accepted `bad..ref`
    and rejected refs git allows. `check-ref-format` is local and cheap, and it is
    the same answer the hook and the store need.
    """
    import subprocess

    if not isinstance(ref, str) or "\x00" in ref or not ref.startswith("refs/"):
        # A NUL cannot be passed to a process at all, and git accepts short forms
        # like `heads/main` that no destination ref ever uses; requiring the prefix
        # keeps the store's refs and the hook's refs the same set.
        return False
    result = subprocess.run(
        ["git", "check-ref-format", ref], capture_output=True, text=True, check=False
    )
    return result.returncode == 0


# The one value a person has to read as itself: a range of two commit ids, which are
# fixed-width and cannot carry a credential. Every other value is a digest, and this
# is the single place that exception is declared.
SHOWN_EXACTLY = frozenset({"range"})


def describe(description: str, **values: object) -> str:
    """The only way a message in this gate names a value.

    A caller passes the value; the builder decides how it is shown. That is what
    makes printing a raw value something the code cannot express rather than
    something a test has to catch: there is no formatting left at the call site.
    """
    if not values:
        return description
    shown = []
    for name, value in values.items():
        label = name.replace("_", " ")
        shown.append(
            f"{label} {value}" if name in SHOWN_EXACTLY else f"{label} {fingerprint(value)}"
        )
    return f"{description} ({', '.join(shown)})"


def fingerprint(value: object) -> str:
    """How a value is named in a message: never its text.

    A key or a value can carry a destination, and a destination can carry a token,
    so what is reported is a short digest rather than the value itself.
    """
    import hashlib

    return "digest " + hashlib.sha256(repr(value).encode("utf-8")).hexdigest()[:12]
