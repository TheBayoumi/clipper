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


class Refusal(Exception):
    """The only thing this gate raises, and it formats its own message.

    A message is a literal description plus fields. A field is shown as its digest
    unless it is declared in SHOWN_EXACTLY, so showing a raw value is a decision
    made here, once, rather than at a call site that could forget.
    """

    SHOWN_EXACTLY = frozenset({"store", "where", "path", "range", "instant", "count"})

    def __init__(self, description: str, **fields: object) -> None:
        super().__init__(describe(description, shown=self.SHOWN_EXACTLY, **fields))


class SchemaRefusal(Refusal):
    """A shape that is not the declared one. The same type, raised by the engine."""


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
            raise SchemaRefusal("is not a ref git accepts", where=where, value=value)
        return
    if kind == "literal":
        if value != spec["value"]:
            raise SchemaRefusal("expected a literal", where=where, value=value)
        return
    if kind == "object":
        if not isinstance(value, dict):
            raise SchemaRefusal("expected an object", where=where)
        declared = set(spec["required"]) | set(spec["optional"])
        unexpected = sorted(set(value) - declared)
        if unexpected:
            # A key can be data rather than a name - a destination URL used as a map
            # key can carry a token - so the diagnostic carries its fingerprint and
            # never the key itself.
            keys = [fingerprint(key) for key in unexpected]
            raise SchemaRefusal("carries keys this schema does not declare", where=where, keys=keys)
        missing = set(spec["required"]) - set(value)
        if missing:
            raise SchemaRefusal("is missing declared keys", where=where, keys=sorted(missing))
        for key, sub in spec["fields"].items():
            if key in value:
                check(value[key], sub, f"{where}.{key}")
        return
    if kind == "map":
        if not isinstance(value, dict):
            raise SchemaRefusal("expected an object", where=where)
        for key, item in value.items():
            check(key, spec["key"], f"{where} key")
            check(item, spec["value"], f"{where}[key {fingerprint(key)}]")
        return
    if kind == "list":
        if not isinstance(value, list):
            raise SchemaRefusal("expected a list", where=where)
        for index, item in enumerate(value):
            check(item, spec["item"], f"{where}[{index}]")
        return
    if kind == "str":
        if not isinstance(value, str):
            raise SchemaRefusal("expected a string", where=where)
        if spec["nonblank"] and not value.strip():
            raise SchemaRefusal("must not be blank", where=where)
        if spec["pattern"] is not None and not spec["pattern"].fullmatch(value):
            raise SchemaRefusal("does not match its pattern", where=where, value=value)
        return
    if kind == "choice":
        if value not in spec["values"]:
            raise SchemaRefusal(
                f"is not one of {', '.join(spec['values'])}", where=where, value=value
            )
        return
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaRefusal("expected an integer", where=where)
        if spec["minimum"] is not None and value < spec["minimum"]:
            raise SchemaRefusal("is below its minimum", where=where, value=value)
        return
    if kind == "bool":
        if not isinstance(value, bool):
            raise SchemaRefusal("expected a boolean", where=where)
        return
    if kind == "timestamp":
        if not isinstance(value, str) or not value.strip():
            raise SchemaRefusal("the timestamp is missing, so its instant is unknown", where=where)
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise SchemaRefusal("is not an ISO 8601 timestamp", where=where, value=value) from exc
        if parsed.tzinfo is None:
            raise SchemaRefusal("carries no UTC offset", where=where, value=value)
        return
    raise SchemaRefusal("unknown schema kind", where=where, kind=kind)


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


def describe(
    description: str, shown: frozenset[str] | set[str] = frozenset(), **values: object
) -> str:
    """The only way a message in this gate names a value.

    A caller passes the value; the builder decides how it is shown. That is what
    makes printing a raw value something the code cannot express rather than
    something a test has to catch: there is no formatting left at the call site.
    """
    if not values:
        return description
    parts = []
    for name, value in values.items():
        label = name.replace("_", " ")
        parts.append(f"{label} {value}" if name in shown else f"{label} {fingerprint(value)}")
    return f"{description} ({', '.join(parts)})"


def fingerprint(value: object) -> str:
    """How a value is named in a message: never its text.

    A key or a value can carry a destination, and a destination can carry a token,
    so what is reported is a short digest rather than the value itself.
    """
    import hashlib

    # repr() of a string holding a lone surrogate does not encode as strict UTF-8, and
    # naming a value must not be able to fail where naming it is the diagnostic.
    return "digest " + hashlib.sha256(repr(value).encode("utf-8", "surrogatepass")).hexdigest()[:12]
