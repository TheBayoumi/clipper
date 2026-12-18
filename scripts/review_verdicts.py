"""The verdict store: the record the push gate reads and the only thing a person writes.

Two things live here, in one file, behind one lock:

- **Verdicts**, per commit, per reviewer, per phase. A person writes these.
- **Observations**, per destination and ref: the generations the gate has seen,
  and the receipts for the commits that were reported as a ref's tip. Only the
  gate writes these.

The rules this module enforces, all of them from the design at `ff9fb25`:

- One lock, one transaction: read, validate, modify, replace atomically. A lock
  that cannot be taken is a refusal, never a skip.
- Complete validation on every load. A store that is not exactly what the schema
  says is refused, never partially read.
- Duplicate keys are refused at any level, because a merged store that keeps the
  last value can hide an older CLEAR behind a newer history.
- Timestamps are instants: parsed, timezone-aware, and compared as instants. A
  verdict stamped after the moment it is compared against does not count.
- The latest verdict is the latest by instant, and a tie between CLEAR and NOT
  CLEAR resolves to NOT CLEAR.
- Generations are the observation model: one current generation per destination
  and ref, ordinals strictly increasing, a closed generation never current again.
"""

from __future__ import annotations

import sys as _sys

if __package__ in (None, ""):
    # `python scripts/review_verdicts.py status` puts scripts/, not its parent, on
    # sys.path, so the package import below fails in a clean checkout.
    _sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import contextlib
import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

from scripts.store_schema import (
    SHA256_RE,
    Refusal,
    SchemaRefusal,
    boolean,
    choice,
    fingerprint,
    literal,
    mapping,
    nullable,
    obj,
    ref,
    seq,
    text,
    timestamp,
    valid_ref,
    whole,
)
from scripts.store_schema import check as schema_check

try:  # pragma: no cover - the platform either has it or the gate refuses to run
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

STORE_DEFAULT = Path("docs/review-verdicts.json")
LOCK_SUFFIX = ".lock"

SCHEMA = 3
# The one metadata key the pre-generation loader wrote into the store. A migration
# drops it and nothing else it does not recognise.
LEGACY_METADATA_KEY = "push_confirmations"

# The reviewers this gate knows how to record. Recording a verdict from any of them is
# always allowed: a reviewer that ran is history, whatever the current policy asks
# for.
REVIEWERS: dict[str, str] = {
    "chatgpt_web": "ChatGPT web",
    "codex": "Codex",
    "open_code_review": "open-code-review",
}

# What this push must be cleared by. It was two, hardcoded at the owner's
# instruction - "update the hardcoded rule for 2 reviewer instead of 3, and no
# exceptions", phonemsg-01M9W3ZMZ8S6HMNSR4EM6XJZZW - and it is one now at the
# owner's later instruction, recorded below. Adding a reviewer back is this one
# line; the decision record says when to revisit it.
REQUIRED_REVIEWERS: tuple[str, ...] = ("chatgpt_web",)

REVIEWER_SET_DECISION: dict[str, str] = {
    "decided_at": "2026-12-15T11:10:12+02:00",
    "decided_by": "the owner, relayed by main in an agent message",
    "words": (
        "the ChatGPT plan quota is finished, so go back to ChatGPT web only. Stop all ocr attempts."
    ),
    "reason": (
        "the second reviewer's plan quota is exhausted, so it did not review this "
        "commit; no finding of its was accepted, waived or dismissed by this"
    ),
    "revisit_when": ("the owner says his ChatGPT plan window has reset; he has not given the date"),
}

VERDICTS = ("CLEAR", "NOT CLEAR")
PHASES = ("pre_push", "post_push")

SHA_RE = re.compile(r"[0-9a-f]{40}")
ZERO_SHA = "0" * 40

# The sections of the store. `verdicts` is keyed by commit SHA; `observations`
# holds the generation list; `freeze` is a single object.
SECTIONS = ("verdicts", "observations", "freeze")

LOCK_TIMEOUT_SECONDS = 5.0
LOCK_POLL_SECONDS = 0.05


# --------------------------------------------------------------------------
# the declared shape: every check below is derived from this, not hand-written


LEGACY_ROW_SPEC = obj(
    {
        "verdict": choice(*VERDICTS),
        "phase": choice(*PHASES),
        "source": text(nonblank=True),
        "recorded_at": timestamp(),
        "model": text(),
        "effort": text(),
        "range": text(),
    },
    required=("verdict", "phase", "source", "recorded_at"),
    optional=("model", "effort", "range"),
)

PROVENANCE_FIELDS = ("mode", "model", "effort", "thread", "reply_digest", "captured_at", "capture")
PROVENANCE_SPEC = obj(
    {field: text(nonblank=True) for field in PROVENANCE_FIELDS},
    required=PROVENANCE_FIELDS,
)
EFFORT_LABELS = frozenset(
    {
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        # x-high and x_high normalise to this, and leaving it out let those two
        # spellings through as if they were a model name.
        "x high",
        "extra high",
        "max",
        "maximum",
    }
)
REPLY_DIGEST_RE = re.compile(r"sha256:[0-9a-fA-F]{64}")
ROW_SPEC = obj(
    {
        **LEGACY_ROW_SPEC["fields"],
        "provenance": PROVENANCE_SPEC,
        "legacy": boolean(),
        "checkpoint": text(SHA256_RE),
    },
    required=(*LEGACY_ROW_SPEC["required"], "provenance"),
    optional=(*LEGACY_ROW_SPEC["optional"], "legacy", "checkpoint"),
)
# The reviewers schema 2 knew. Frozen, and deliberately not REVIEWERS: the migration
# must judge historical rows by the contract they were written under, or a reviewer
# added to the current registry would retroactively legitimise a store the old loader
# would have refused.
SCHEMA_2_REVIEWERS: tuple[str, ...] = ("chatgpt_web", "open_code_review")
LEGACY_ENTRY_SPEC = obj(
    {"sha": text(SHA_RE), "verdicts": mapping(choice(*SCHEMA_2_REVIEWERS), seq(LEGACY_ROW_SPEC))},
    required=("sha", "verdicts"),
)

ENTRY_SPEC = obj(
    {"sha": text(SHA_RE), "verdicts": mapping(choice(*REVIEWERS), seq(ROW_SPEC))},
    required=("sha", "verdicts"),
)

GENERATION_SPEC = obj(
    {
        "destination": text(SHA256_RE),
        "ref": ref(),
        "ordinal": whole(1),
        "tip": nullable(text(SHA_RE)),
        "observed_at": timestamp(),
        "closed": boolean(),
        "receipts": mapping(text(SHA_RE), timestamp()),
    },
    required=("destination", "ref", "ordinal", "tip", "observed_at", "closed", "receipts"),
)

FREEZE_SPEC = obj(
    {
        "state": choice("open", "closed"),
        "scope": text(nonblank=True),
        "reason": text(),
        "opened_at": timestamp(),
        "closed_at": timestamp(),
        "note": text(),
    },
    required=("state", "scope"),
    optional=("reason", "opened_at", "closed_at", "note"),
)

STORE_SPEC = obj(
    {
        "schema": literal(SCHEMA),
        "verdicts": mapping(text(SHA_RE), ENTRY_SPEC),
        "observations": obj({"generations": seq(GENERATION_SPEC)}, required=("generations",)),
        "freeze": nullable(FREEZE_SPEC),
    },
    required=("schema", "verdicts", "observations"),
    optional=("freeze",),
)


# --------------------------------------------------------------------------
# timestamps


def instant(value: object, *, where: str) -> datetime:
    """One stored timestamp, read as an instant on a real timeline.

    A missing timestamp becomes the string "None", and "None" sorts after every
    ISO date, so an unvalidated comparison treats a row with no time at all as
    the freshest one in the file. A timestamp with no UTC offset is refused for
    the same reason: it would be compared as though its offset were zero.
    """
    if not isinstance(value, str) or not value.strip():
        raise Refusal("the timestamp is missing, so its instant is unknown", where=where)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise Refusal("is not an ISO 8601 timestamp", where=where, value=value) from exc
    if parsed.tzinfo is None:
        raise Refusal("carries no UTC offset", where=where, value=value)
    return parsed


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


# --------------------------------------------------------------------------
# locking and the transaction


@contextlib.contextmanager
def locked(store: Path) -> Iterator[None]:
    """The store lock on its own, for writers that cannot use `transaction`.

    Migration reads a store whose schema `load` refuses, so it cannot go through
    `transaction`; it takes this lock instead. There is still exactly one locking
    mechanism.
    """
    if fcntl is None:  # pragma: no cover
        raise Refusal(
            "this platform has no file locking, so the store cannot be serialized; "
            "the gate refuses to run unserialized"
        )
    try:
        store.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise Refusal("the store directory cannot be created", store=store, error=exc) from exc
    lock_path = store.with_name(store.name + LOCK_SUFFIX)
    try:
        handle = open(lock_path, "a+")  # noqa: SIM115 - the lock is held for the yield
    except OSError as exc:
        raise Refusal("the store lock cannot be opened", store=store, error=exc) from exc
    with handle:
        # A wall clock that jumps can stretch or shorten the wait; the lock is about
        # elapsed time, so it is measured with the monotonic clock.
        deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise Refusal(
                        f"{lock_path} is held by another writer and did not free within "
                        f"{LOCK_TIMEOUT_SECONDS:.0f}s; refusing rather than proceeding "
                        "unserialized"
                    ) from None
                time.sleep(LOCK_POLL_SECONDS)
            except OSError as exc:
                # Contention is not the only way flock fails; a lock that cannot be
                # taken at all is a refusal, not a traceback.
                raise Refusal("the store lock cannot be taken", store=store, error=exc) from exc
        try:
            yield
        except BaseException:
            with contextlib.suppress(OSError):
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            raise
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError as exc:
            raise Refusal("the store lock cannot be released", store=store, error=exc) from exc


@contextlib.contextmanager
def transaction(store: Path) -> Iterator[dict[str, Any]]:
    """Read, validate, modify and replace the store under one exclusive lock.

    Every writer uses this, or `locked` when its own loader is the point. The lock
    is `flock` on a file that is never replaced: the kernel releases it when the
    process exits, so a dead process cannot hold it. A lock that cannot be taken
    within the bounded wait is a refusal - the gate never proceeds without it.
    """
    with locked(store):
        data = load(store)
        before = json.dumps(data, sort_keys=True)
        try:
            yield data
        except Refusal:
            # A refusal is a decision, not a rollback: whatever the body wrote
            # before refusing - an observation of what git reported - is still the
            # record of what was seen, and losing it would leave the next push
            # comparing against nothing.
            if json.dumps(data, sort_keys=True) != before:
                save(store, data)
            raise
        validate(store, data)
        if json.dumps(data, sort_keys=True) != before:
            save(store, data)


def validate(store: Path, data: dict[str, Any]) -> None:
    """The complete schema check, for a store that is about to be written."""
    if data.get("schema") != SCHEMA:
        raise Refusal(
            "refusing to write a schema this gate does not read",
            store=store,
            schema=data.get("schema"),
        )
    _validate_provenance_rows(data.get("verdicts"))
    _schema(store, data, STORE_SPEC, "store")
    verdicts = data.get("verdicts")
    if not isinstance(verdicts, dict):
        raise Refusal("verdicts is not an object", store=store)
    _validate_verdicts(store, verdicts)
    observations = data.get("observations")
    if not isinstance(observations, dict):
        raise Refusal("observations is not an object", store=store)
    _validate_observations(store, observations)
    _validate_freeze(store, data.get("freeze"))


def _no_duplicate_keys(
    pairs: list[tuple[str, Any]], *, source: str = "the store"
) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            # A JSON key can hold an escaped lone surrogate, and strict UTF-8 encoding
            # of one raises UnicodeEncodeError, which is a traceback rather than this
            # gate's refusal. The digest is only a name for the key, so it is taken over
            # the surrogatepass encoding, which is total.
            digest = hashlib.sha256(str(key).encode("utf-8", "surrogatepass")).hexdigest()[:12]
            raise Refusal(
                f"{source} repeats a key (digest {digest}); one key must appear once, and "
                "the key itself is not printed because it can carry a destination"
            )
        seen[key] = value
    return seen


# --------------------------------------------------------------------------
# load and validate


def load(store: Path) -> dict[str, Any]:
    """The whole store, validated. Anything unexpected is a refusal."""
    if not store.exists():
        return {"schema": SCHEMA, "verdicts": {}, "observations": {"generations": []}}
    try:
        raw = store.read_text()
    except (OSError, UnicodeDecodeError) as exc:
        raise Refusal("cannot read the store", store=store, error=exc) from exc
    return decode_store(raw, store)


def decode_store(raw: str, store: Path) -> dict[str, Any]:
    """One decoder for every store the gate reads, from a file or from a commit.

    The working tree and a committed blob hold the same document, so they get the same
    duplicate-key, schema and structure checks. A second, looser reader is how a
    committed store could carry something the working-tree reader refuses.
    """
    try:
        data = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise Refusal("is not valid JSON", store=store, error=exc) from exc
    if not isinstance(data, dict):
        raise Refusal("is not a JSON object", store=store)
    schema = data.get("schema")
    if schema != SCHEMA:
        raise Refusal(
            f"has schema {fingerprint(schema)}; this gate reads schema {SCHEMA}. "
            "Run the migration; the gate does not migrate on its own"
        )
    # The root is checked like any other section: a store with `freze` for `freeze`
    # used to be accepted and read as unfrozen, and saved back with the typo intact.
    # A section that is missing from an existing file is a refusal, not something to
    # fill in: filling it would report a healthy empty history over a reset.
    _validate_provenance_rows(data.get("verdicts"))
    _schema(store, data, STORE_SPEC, "store")
    verdicts = data["verdicts"]
    _validate_verdicts(store, verdicts)
    observations = data["observations"]
    _validate_observations(store, observations)
    _validate_freeze(store, data.get("freeze"))
    return data


def _require_clearance_provenance(
    where: str, provenance: dict[str, Any], *, verdict: object, legacy: object
) -> None:
    """What a newly recorded clearance has to carry, and nothing a refusal has to.

    A gate that cannot record a negative is worse than one that records it without
    provenance, so a NOT CLEAR may be thin. A CLEAR may not: it has to say how it was
    obtained, and carry at least one thing that can be checked against what was sent.
    """
    if verdict != "CLEAR" or legacy is True:
        return
    if provenance["mode"] == "unknown":
        raise Refusal(
            f"push refused: the clearance at {where} does not say how it was obtained; a "
            "verdict that cannot say where it came from is not a clearance"
        )
    if provenance["captured_at"] == "unknown" and provenance["reply_digest"] == "unknown":
        raise Refusal(
            f"push refused: the clearance at {where} carries neither a capture instant nor "
            "a reply digest, so nothing it says can be checked against what was sent"
        )


def _validate_provenance(sha: str, reviewer: str, row: dict[str, Any]) -> None:
    # Only validated SHA/reviewer labels enter the location; rejected values stay digested.
    where = f"{sha}/{reviewer}"
    provenance = row.get("provenance")
    if not isinstance(provenance, dict):
        raise Refusal(
            f"push refused: the verdict at {where} records no provenance; a verdict that "
            "cannot say where it came from is not a clearance"
        )
    for field in PROVENANCE_FIELDS:
        if field not in provenance:
            raise Refusal(
                f"push refused: the provenance at {where} does not say {field}; every field is "
                "a value or the word unknown, chosen rather than omitted"
            )
    if any(not isinstance(key, str) for key in provenance):
        raise Refusal(f"push refused: the provenance at {where} carries a non-string key")
    schema_check(provenance, PROVENANCE_SPEC, where)
    mode = provenance["mode"]
    if mode not in ("codex", "chatgpt", "unknown"):
        raise Refusal(
            f"push refused: the provenance at {where} gives the mode as {fingerprint(mode)}, "
            "which is not one of codex, chatgpt, unknown"
        )
    model = provenance["model"]
    label = " ".join(model.casefold().replace("-", " ").replace("_", " ").split())
    if label in EFFORT_LABELS:
        raise Refusal(
            f"push refused: the verdict at {where} records {fingerprint(model)} in the model "
            "field, and that is an effort, not a model; record it as the effort and mark "
            "the model unknown"
        )
    digest = provenance["reply_digest"]
    if digest != "unknown" and not REPLY_DIGEST_RE.fullmatch(digest):
        raise Refusal(f"push refused: the provenance at {where} has an invalid reply_digest")
    if provenance["captured_at"] != "unknown":
        captured = instant(
            provenance["captured_at"], where=f"the provenance at {where}.captured_at"
        )
        # A capture instant after now cannot be what was sent: the capture has not
        # happened yet. It is bounded here rather than only where recorded_at is
        # bounded, because a clearance may rest on this instant alone when it carries
        # no reply digest, and then nothing else in the row is checkable.
        if captured > datetime.now(UTC):
            raise Refusal(
                f"push refused: the provenance at {where} puts the capture instant in the "
                "future, so it cannot be a record of what was sent"
            )
        # Evidence cannot postdate the decision it supports. The gate orders a clearance
        # by recorded_at, so a capture stamped after that instant would let a row be
        # ranked by a time at which nothing had been captured yet.
        recorded = row.get("recorded_at")
        if (
            isinstance(recorded, str)
            and recorded.strip()
            and captured > instant(recorded, where=f"the provenance at {where}.recorded_at")
        ):
            raise Refusal(
                f"push refused: the provenance at {where} says the capture happened after "
                "the verdict was recorded, so the evidence postdates the decision"
            )
    # The minimum is a relation among a complete row's fields, so it is stated once and
    # called from both places that need it: here for a row that has its declared shape,
    # and by record_range for the row it is about to write, before that call reports the
    # commit set or opens the transaction. Gating it on completeness here is what keeps a
    # row that is missing a required field from being refused for the wrong reason; the
    # structural validator names that defect instead.
    if all(field in row for field in LEGACY_ROW_SPEC["required"]):
        _require_clearance_provenance(
            where, provenance, verdict=row.get("verdict"), legacy=row.get("legacy")
        )
    if row.get("legacy") is True:
        # No migration can produce a historical row for a reviewer schema 2 never had, so
        # such a row is fabricated by construction and the exemption does not reach it.
        if reviewer not in SCHEMA_2_REVIEWERS:
            raise Refusal(
                f"push refused: the legacy verdict at {where} claims a history for a reviewer "
                "the schema it predates never recorded"
            )
        if any(provenance[field] != "unknown" for field in PROVENANCE_FIELDS):
            raise Refusal(f"push refused: the legacy verdict at {where} claims new provenance")

    elif "legacy" in row or "model" in row or "effort" in row:
        raise Refusal(f"push refused: the verdict at {where} carries legacy-only metadata")


def _validate_provenance_rows(verdicts: object) -> None:
    """Named provenance diagnostics before the generic schema check of the whole store."""
    if not isinstance(verdicts, dict):
        return
    for sha, entry in verdicts.items():
        if not isinstance(sha, str) or not SHA_RE.fullmatch(sha) or not isinstance(entry, dict):
            continue
        history = entry.get("verdicts")
        if not isinstance(history, dict):
            continue
        for reviewer, rows in history.items():
            if reviewer not in REVIEWERS or not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict):
                    _validate_provenance(sha, reviewer, row)


def _validate_verdicts(
    store: Path, verdicts: dict[str, Any], *, entry_spec: dict = ENTRY_SPEC
) -> None:
    """The shape comes from the declaration; only the relations are written here."""
    # Missing or null history is damage, not an empty history, even during
    # migration. Only an explicit empty mapping means no reviews were recorded.
    _schema(store, verdicts, mapping(text(SHA_RE), entry_spec), "verdicts")
    for sha, entry in verdicts.items():
        if entry["sha"] != sha:
            raise Refusal(
                f"{store}: entry {sha} claims to be commit {entry['sha']}; a verdict belongs "
                "to the commit it is filed under, and the gate looks entries up by their key"
            )


def _validate_observations(store: Path, observations: object) -> None:
    if not isinstance(observations, dict):
        raise Refusal("observations is not an object", store=store)
    _schema(store, observations, STORE_SPEC["fields"]["observations"], "observations")
    generations = observations["generations"]
    current: dict[tuple[str, str], int] = {}
    highest: dict[tuple[str, str], int] = {}
    closed_pairs: set[tuple[str, str]] = set()
    for generation in generations:
        pair = (generation["destination"], generation["ref"])
        ordinal = generation["ordinal"]
        if ordinal <= highest.get(pair, 0):
            raise Refusal(
                f"{store}: {pair[1]} has generation {ordinal} after {highest.get(pair)}; "
                "ordinals must strictly increase per destination and ref"
            )
        highest[pair] = ordinal
        expected = (
            {} if generation["tip"] is None else {generation["tip"]: generation["observed_at"]}
        )
        if generation["receipts"] != expected:
            raise Refusal(
                f"{store}: {pair[1]} generation {ordinal} carries receipts that do not agree "
                "with its own observed tip and instant"
            )
        if generation["closed"]:
            closed_pairs.add(pair)
        elif pair in current:
            raise Refusal(
                f"{store}: {pair[1]} has two current generations ({current[pair]} and {ordinal})"
            )
        else:
            current[pair] = ordinal
    for pair in closed_pairs - set(current):
        raise Refusal(
            f"{store}: {pair[1]} has generations but none is current, so what the destination "
            "holds is unknown"
        )
    for (destination, ref_name), ordinal in current.items():
        newest = max(
            g["ordinal"]
            for g in generations
            if g["destination"] == destination and g["ref"] == ref_name
        )
        if ordinal != newest:
            raise Refusal(
                f"{store}: {fingerprint(ref_name)} has current generation {ordinal} but a "
                "later one exists; "
                "a closed generation cannot be current"
            )


def _validate_freeze(store: Path, freeze: object) -> None:
    _schema(store, freeze, nullable(FREEZE_SPEC), "freeze")
    if freeze is None:
        return
    scope = freeze["scope"]
    if scope != "*" and not valid_ref(scope):
        raise Refusal(
            f"{store}: freeze scope {fingerprint(scope)} is neither * nor a ref git accepts"
        )
    if freeze["state"] == "open":
        if "reason" not in freeze or "opened_at" not in freeze:
            raise Refusal("an open freeze has no reason or no opening instant", store=store)
        if not freeze["reason"].strip():
            # `open_freeze` refuses a blank reason; a store written by hand could
            # otherwise block every push with nothing to say about why.
            raise Refusal("an open freeze has a blank reason", store=store)
    elif "closed_at" not in freeze:
        raise Refusal("a closed freeze has no closing instant", store=store)
    if freeze["state"] == "closed":
        # The history is the record of why pushes were blocked: a closed freeze that
        # has lost its scope, reason or opening instant is not history, it is a gap.
        if not str(freeze.get("note", "")).strip():
            raise Refusal("a closed freeze has no closing note", store=store)
        for field in ("reason", "opened_at"):
            if field not in freeze:
                raise Refusal(
                    "a closed freeze has lost the history of why it was opened",
                    store=store,
                )
        if not str(freeze.get("reason", "")).strip():
            raise Refusal("a closed freeze has a blank reason", store=store)


def _schema(store: Path, value: object, spec: object, where: str) -> None:
    try:
        schema_check(value, spec, f"{store}: {where}")
    except SchemaRefusal as refusal:
        raise Refusal(str(refusal)) from refusal


def save(store: Path, data: dict[str, Any]) -> None:
    """Validate, then replace the store atomically.

    Validation lives here rather than at the call sites: a store object cannot be
    persisted without passing it, so there is no path that writes an unvalidated
    store and no call site whose correctness decides whether the schema holds.
    """
    validate(store, data)
    try:
        store.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise Refusal("the store directory cannot be created", store=store, error=exc) from exc
    try:
        handle, temp_name = tempfile.mkstemp(
            dir=str(store.parent), prefix=store.name, suffix=".tmp"
        )
    except OSError as exc:
        raise Refusal("the store cannot be written", store=store, error=exc) from exc
    try:
        with os.fdopen(handle, "w") as stream:
            stream.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, store)
    except OSError as exc:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise Refusal("the store cannot be replaced", store=store, error=exc) from exc
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise


# --------------------------------------------------------------------------
# verdicts


def latest(rows: list[dict[str, Any]], *, where: str) -> dict[str, Any] | None:
    """The latest row by its own instant. A tie between CLEAR and NOT CLEAR is NOT CLEAR.

    A row stamped after now is dropped before anything is selected: a fast clock
    must not be able to approve a push before the review was given. Every caller
    goes through here, so P1 and P2 cannot disagree about which rows count.
    """
    if not rows:
        return None
    now = datetime.now(UTC)
    rows = [row for row in rows if instant(row.get("recorded_at"), where=where) <= now]
    if not rows:
        return None
    ordered = sorted(rows, key=lambda row: instant(row.get("recorded_at"), where=where))
    newest = ordered[-1]
    newest_instant = instant(newest.get("recorded_at"), where=where)
    tied = [
        row for row in ordered if instant(row.get("recorded_at"), where=where) == newest_instant
    ]
    if len(tied) > 1 and any(row["verdict"] != "CLEAR" for row in tied):
        return next(row for row in tied if row["verdict"] != "CLEAR")
    return newest


def _rows(store: Path, data: dict[str, Any], sha: str, reviewer: str, phase: str) -> list:
    entry = data.get("verdicts", {}).get(sha, {})
    rows = entry.get("verdicts", {}).get(reviewer) or []
    return [row for row in rows if row.get("phase") == phase]


def _require_known_reviewers() -> None:
    for reviewer in REQUIRED_REVIEWERS:
        if reviewer not in REVIEWERS:
            raise Refusal(
                f"push refused: the gate requires a verdict from {fingerprint(reviewer)} and "
                "knows no such reviewer, so no push could ever be cleared; add the key "
                "before the requirement"
            )


def missing(store: Path, shas: str | list[str], phase: str = "pre_push") -> list[str]:
    """Reviewers with no current CLEAR verdict in this phase for these commits."""
    _require_known_reviewers()
    wanted = [shas] if isinstance(shas, str) else list(shas)
    for sha in wanted:
        if not SHA_RE.fullmatch(sha):
            raise Refusal("is not a full 40-character commit SHA", sha=sha)
    data = load(store)
    absent: list[str] = []
    for reviewer in REQUIRED_REVIEWERS:
        for sha in wanted:
            rows = _rows(store, data, sha, reviewer, phase)
            newest = latest(rows, where=f"{store}: {sha}/{reviewer}")
            if newest is None or newest["verdict"] != "CLEAR":
                if reviewer not in absent:
                    absent.append(reviewer)
                break
    return absent


def missing_in(data: dict[str, Any], shas: str | list[str], phase: str = "pre_push") -> list[str]:
    """Reviewers with no current CLEAR verdict in this phase, on data already loaded."""
    _require_known_reviewers()
    wanted = [shas] if isinstance(shas, str) else list(shas)
    for sha in wanted:
        if not SHA_RE.fullmatch(sha):
            raise Refusal("is not a full 40-character commit SHA", sha=sha)
    absent: list[str] = []
    for reviewer in REQUIRED_REVIEWERS:
        for sha in wanted:
            entry = data.get("verdicts", {}).get(sha, {})
            rows = [
                row
                for row in (entry.get("verdicts", {}).get(reviewer) or [])
                if row.get("phase") == phase
            ]
            newest = latest(rows, where=f"{sha}/{reviewer}")
            if newest is None or newest["verdict"] != "CLEAR":
                if reviewer not in absent:
                    absent.append(reviewer)
                break
    return absent


def require_clear_in(data: dict[str, Any], shas: str | list[str], phase: str = "pre_push") -> None:
    """The gate's P1 check, on data already in a transaction."""
    wanted = [shas] if isinstance(shas, str) else list(shas)
    absent = missing_in(data, wanted, phase)
    if not absent:
        return
    what = "push refused" if phase == "pre_push" else "continuing refused"
    lines = [
        f"{what} for {len(wanted)} commit(s): no CLEAR {phase} verdict from "
        f"{len(absent)} required reviewer(s)"
    ]
    for reviewer in absent:
        for sha in wanted:
            entry = data.get("verdicts", {}).get(sha, {})
            rows = [
                row
                for row in (entry.get("verdicts", {}).get(reviewer) or [])
                if row.get("phase") == phase
            ]
            newest = latest(rows, where=f"{sha}/{reviewer}")
            if newest is None or newest["verdict"] != "CLEAR":
                lines.append(f"  {sha}: {REVIEWERS[reviewer]} ({reviewer}) is not clear")
    raise Refusal("\n".join(lines))


def require_clear(store: Path, shas: str | list[str], phase: str = "pre_push") -> None:
    wanted = [shas] if isinstance(shas, str) else list(shas)
    absent = missing(store, wanted, phase)
    if not absent:
        return
    what = "push refused" if phase == "pre_push" else "continuing refused"
    lines = [
        f"{what} for {len(wanted)} commit(s): no CLEAR {phase} verdict from "
        f"{len(absent)} required reviewer(s)"
    ]
    data = load(store)
    for reviewer in absent:
        for sha in wanted:
            rows = _rows(store, data, sha, reviewer, phase)
            newest = latest(rows, where=f"{store}: {sha}/{reviewer}")
            if newest is None or newest["verdict"] != "CLEAR":
                lines.append(f"  {sha}: {REVIEWERS[reviewer]} ({reviewer}) is not clear")
    raise Refusal("\n".join(lines))


def require_clear_after(store: Path, sha: str, phase: str, observed_at: str) -> None:
    """Like require_clear, but only verdicts recorded after `observed_at` count."""
    require_clear_after_in(load(store), sha, phase, observed_at)


def _checkpoint(generation: dict[str, Any]) -> str:
    fields = ("destination", "ref", "tip", "ordinal", "observed_at")
    encoded = json.dumps([generation[k] for k in fields], separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _bind_checkpoint(
    data: dict[str, Any],
    sha: str,
    row: dict[str, Any],
    destination: str | None,
    ref: str | None,
) -> None:
    scoped = destination is not None or ref is not None
    if scoped and (row["phase"] != "post_push" or destination is None or ref is None):
        raise Refusal("post-push binding requires both destination and ref")
    if row["phase"] != "post_push":
        return
    # Only one current observation can be inferred from a SHA alone. Retain
    # unbound history for audit, but it cannot authorize a push or deletion.
    matches = [
        g for g in data["observations"]["generations"] if not g["closed"] and g["tip"] == sha
    ]
    if scoped:
        matches = [g for g in matches if g["destination"] == destination and g["ref"] == ref]
        if len(matches) != 1:
            raise Refusal("post-push binding does not identify a current checkpoint")
    if len(matches) == 1:
        row["checkpoint"] = _checkpoint(matches[0])


def require_clear_after_in(
    data: dict[str, Any],
    sha: str,
    phase: str,
    observed_at: str,
    *,
    destination: str | None = None,
    ref: str | None = None,
) -> None:
    """P2's clearance test, on data already in a transaction."""
    _require_known_reviewers()
    if not SHA_RE.fullmatch(sha):
        raise Refusal("is not a full 40-character commit SHA", sha=sha)
    threshold = instant(observed_at, where=f"the observation of {sha}")
    now = datetime.now(UTC)
    binding = None
    if destination is not None or ref is not None:
        if destination is None or ref is None:
            raise Refusal("checkpoint requires both destination and ref")
        generation = current_generation(data, destination, ref)
        if (
            generation is None
            or generation["tip"] != sha
            or generation["observed_at"] != observed_at
        ):
            raise Refusal("checkpoint observation has changed")
        binding = _checkpoint(generation)
    absent: list[str] = []
    for reviewer in REQUIRED_REVIEWERS:
        entry = data.get("verdicts", {}).get(sha, {})
        rows = [
            row
            for row in (entry.get("verdicts", {}).get(reviewer) or [])
            if row.get("phase") == phase
            and threshold < instant(row.get("recorded_at"), where=f"{sha}/{reviewer}") <= now
            and (
                binding is None
                or row["verdict"] == "NOT CLEAR"
                or (
                    row.get("checkpoint") == binding
                    and instant(row["recorded_at"], where="checkpoint") >= now - timedelta(hours=4)
                )
            )
        ]
        newest = latest(rows, where=f"{sha}/{reviewer}")
        if newest is None or newest["verdict"] != "CLEAR":
            absent.append(reviewer)
    if not absent:
        return
    lines = [
        f"continuing refused for {sha}: no CLEAR {phase} verdict recorded after "
        f"{observed_at} from {len(absent)} required reviewer(s)"
    ]
    for reviewer in absent:
        lines.append(f"  {reviewer}: nothing clear since that observation")
    raise Refusal("\n".join(lines))


def record(
    store: Path,
    sha: str,
    reviewer: str,
    verdict: str,
    source: str,
    *,
    provenance: dict[str, str],
    phase: str = "pre_push",
    checkpoint_destination: str | None = None,
    checkpoint_ref: str | None = None,
) -> dict[str, Any]:
    """Record one reviewer's verdict for one commit, in one transaction."""
    if not SHA_RE.fullmatch(sha):
        raise Refusal("is not a full 40-character commit SHA", sha=sha)
    if reviewer not in REVIEWERS:
        raise Refusal(
            f"{fingerprint(reviewer)} is not one of the required reviewers: "
            + ", ".join(f"{k} ({v})" for k, v in REVIEWERS.items())
        )
    if verdict not in VERDICTS:
        raise Refusal(f"verdict is not one of {', '.join(VERDICTS)}", verdict=verdict)
    if phase not in PHASES:
        raise Refusal(f"phase is not one of {', '.join(PHASES)}", phase=phase)
    if not source.strip():
        raise Refusal("a verdict needs a source: the thread, run or review it came from")
    row: dict[str, Any] = {
        "phase": phase,
        "verdict": verdict,
        "source": source,
        "recorded_at": _now(),
        "provenance": provenance,
    }
    _validate_provenance(sha, reviewer, row)
    row["provenance"] = dict(provenance)
    with transaction(store) as data:
        _bind_checkpoint(data, sha, row, checkpoint_destination, checkpoint_ref)
        entry = data["verdicts"].setdefault(sha, {"sha": sha, "verdicts": {}})
        entry["verdicts"].setdefault(reviewer, []).append(row)
    return row


# --------------------------------------------------------------------------
# observations: generations and receipts


def _generation_pair(destination: str, ref: str) -> dict[str, Any]:
    return {"destination": destination, "ref": ref}


def current_generation(data: dict[str, Any], destination: str, ref: str) -> dict[str, Any] | None:
    for generation in data["observations"]["generations"]:
        if (
            generation.get("destination") == destination
            and generation.get("ref") == ref
            and not generation.get("closed")
        ):
            return generation
    return None


def observe_generation(
    data: dict[str, Any],
    destination: str,
    ref: str,
    reported_tip: str | None,
) -> dict[str, Any]:
    """Apply one git report to the generation state, on data already in a transaction.

    `reported_tip` is git's `<remote sha>`, or None when it is all-zero (the
    destination reported no such ref). `local sha` is deliberately absent here: it
    says what the push proposes, never what the destination holds.
    """
    if reported_tip is not None and not SHA_RE.fullmatch(reported_tip):
        raise Refusal("is not a full 40-character commit SHA", sha=reported_tip)
    if True:
        generations = data["observations"]["generations"]
        current = current_generation(data, destination, ref)
        if current is None:
            ordinal = 1 + max(
                [
                    g["ordinal"]
                    for g in generations
                    if g.get("destination") == destination and g.get("ref") == ref
                ]
                or [0]
            )
            generation = {
                **_generation_pair(destination, ref),
                "ordinal": ordinal,
                "tip": reported_tip,
                "observed_at": _now(),
                "closed": False,
                "receipts": {},
            }
            if reported_tip is not None:
                generation["receipts"][reported_tip] = generation["observed_at"]
            generations.append(generation)
            return generation
        last_report = next(g for g in reversed(generations) if g["ref"] == ref)
        if current.get("tip") == reported_tip and last_report is current:
            return current
        current["closed"] = True
        ordinal = current["ordinal"] + 1
        generation = {
            **_generation_pair(destination, ref),
            "ordinal": ordinal,
            "tip": reported_tip,
            "observed_at": _now(),
            "closed": False,
            "receipts": {},
        }
        if reported_tip is not None:
            generation["receipts"][reported_tip] = generation["observed_at"]
        generations.append(generation)
        return generation


def observe(
    store: Path,
    destination: str,
    ref: str,
    reported_tip: str | None,
) -> dict[str, Any]:
    """Apply one git report inside its own transaction."""
    with transaction(store) as data:
        return observe_generation(data, destination, ref, reported_tip)


def receipt_time(data: dict[str, Any], destination: str, ref: str, commit: str) -> str | None:
    """When this commit was last reported as that ref's tip in the current generation."""
    generation = current_generation(data, destination, ref)
    if generation is None:
        return None
    return generation.get("receipts", {}).get(commit)


# --------------------------------------------------------------------------
# freeze


def freeze_status(data: dict[str, Any]) -> dict[str, Any] | None:
    freeze = data.get("freeze")
    return freeze if isinstance(freeze, dict) and freeze.get("state") == "open" else None


def require_not_frozen(data: dict[str, Any], ref: str) -> None:
    """Refuse when an open freeze covers this ref, at this instant."""
    freeze = freeze_status(data)
    if freeze is None:
        return
    scope = freeze["scope"]
    if scope not in ("*", ref):
        return
    raise Refusal(
        f"push refused: {fingerprint(scope)} is frozen since {freeze.get('opened_at')} for "
        f"an overall review - {freeze.get('reason')}. close the freeze when that review "
        "finishes."
    )


def open_freeze(store: Path, reason: str, scope: str) -> dict[str, Any]:
    if not reason.strip():
        raise Refusal("a freeze needs a reason: what overall review is reading the branch")
    if scope != "*" and not valid_ref(scope):
        raise Refusal("freeze scope is neither * nor a ref git accepts", scope=scope)
    with transaction(store) as data:
        existing = freeze_status(data)
        if existing is not None:
            raise Refusal(
                f"a freeze is already open on {fingerprint(existing['scope'])} since "
                f"{existing.get('opened_at')} - {existing.get('reason')}. close it first."
            )
        freeze = {
            "state": "open",
            "scope": scope,
            "reason": reason,
            "opened_at": _now(),
        }
        data["freeze"] = freeze
        return freeze


def close_freeze(store: Path, note: str) -> dict[str, Any]:
    if not note.strip():
        raise Refusal("closing a freeze needs a note: what finished")
    with transaction(store) as data:
        freeze = freeze_status(data)
        if freeze is None:
            raise Refusal("no freeze is open")
        freeze["state"] = "closed"
        freeze["closed_at"] = _now()
        freeze["note"] = note
        data["freeze"] = freeze
        return freeze


# --------------------------------------------------------------------------
# migration


def migrate(store: Path) -> dict[str, int]:
    """Bring an older store to this schema, under the lock.

    Historical verdict rows keep their exact-SHA meaning after validation.
    Only pre-schema observation rows are **discarded**: in the format that store used,
    the destination appeared in the observation's key as well as its value, so
    keeping either would keep a credential in a tracked file. They were never
    enforcement evidence, so nothing the gate needs is lost. Schema 2 observations remain intact.
    """
    if not store.exists():
        raise Refusal("there is no store to migrate", store=store)
    with locked(store):
        return _migrate_locked(store)


def _add_legacy_provenance(verdicts: dict[str, Any]) -> None:
    """Called only after validating an old store, never by the schema-3 loader."""
    for entry in verdicts.values():
        for rows in entry["verdicts"].values():
            for row in rows:
                row["provenance"] = dict.fromkeys(PROVENANCE_FIELDS, "unknown")
                row["legacy"] = True


def _migrate_locked(store: Path) -> dict[str, int]:
    try:
        raw = json.loads(store.read_text(), object_pairs_hook=_no_duplicate_keys)
    except (OSError, UnicodeDecodeError) as exc:
        raise Refusal("cannot read the store", store=store, error=exc) from exc
    except json.JSONDecodeError as exc:
        raise Refusal("is not valid JSON", store=store, error=exc) from exc
    if not isinstance(raw, dict):
        raise Refusal("is not a JSON object", store=store)
    if raw.get("schema") == SCHEMA:
        # Already current: validate and leave it alone. An administrative command
        # must not be able to empty a healthy store.
        validate(store, raw)
        return {"commits_kept": len(raw.get("verdicts", {})), "entries_dropped": 0}
    if type(raw.get("schema")) is int and raw["schema"] == 2:
        old_spec = obj(
            {
                **STORE_SPEC["fields"],
                "schema": literal(2),
                "verdicts": mapping(text(SHA_RE), LEGACY_ENTRY_SPEC),
            },
            required=STORE_SPEC["required"],
            optional=STORE_SPEC["optional"],
        )
        _schema(store, raw, old_spec, "store")
        _validate_verdicts(store, raw["verdicts"], entry_spec=LEGACY_ENTRY_SPEC)
        _validate_observations(store, raw["observations"])
        _validate_freeze(store, raw.get("freeze"))
        _add_legacy_provenance(raw["verdicts"])
        raw["schema"] = SCHEMA
        validate(store, raw)
        save(store, raw)
        return {"commits_kept": len(raw["verdicts"]), "entries_dropped": 0}
    if "schema" in raw:
        raise Refusal(
            f"{store} has schema {fingerprint(raw.get('schema'))}, which this migration "
            "does not know; refusing rather than guessing at its shape"
        )
    dropped = 0
    verdicts: dict[str, Any] = {}
    for sha, entry in raw.items():
        if sha == LEGACY_METADATA_KEY:
            # The one key the old loader wrote for itself. Dropping it loses nothing.
            dropped += 1
            continue
        if not isinstance(sha, str) or not SHA_RE.fullmatch(sha):
            # Anything else that is not a commit entry is either history this
            # migration does not understand or a key it cannot name safely. Refuse
            # rather than discard: a migration that drops what it does not recognise
            # can empty a store and report success.
            raise Refusal(
                "the migration does not recognise an entry; refusing rather than discarding it",
                store=store,
                key=sha,
            )
        verdicts[sha] = entry
    migrated = {"schema": SCHEMA, "verdicts": verdicts, "observations": {"generations": []}}
    _validate_verdicts(store, verdicts, entry_spec=LEGACY_ENTRY_SPEC)
    _add_legacy_provenance(verdicts)
    validate(store, migrated)
    save(store, migrated)
    return {"commits_kept": len(verdicts), "entries_dropped": dropped}


# --------------------------------------------------------------------------
# the person-facing CLI: recording, migrating, and reading. It cannot approve.


def _commits_in_range(base: str, tip: str, repo: str | None) -> list[str]:
    """The commits git introduces between base and tip, with replacement objects off."""
    import subprocess

    if not SHA_RE.fullmatch(base) or not SHA_RE.fullmatch(tip):
        raise Refusal("a range needs two full 40-character commit SHAs")
    # The same probe the push gate runs, before anything is enumerated: a shallow
    # clone, a promisor remote, grafts or replacement refs make a range that looks
    # complete and is not. Deferred import: the gate imports this module.
    from scripts.push_gate import prove_ancestry

    prove_ancestry(repo)
    # Eligibility before enumeration: both endpoints must be commits here, and the
    # base must be an ancestor of the tip. A tag object peels to a commit and a
    # detached range would otherwise record verdicts against commits the reviewer
    # never saw.
    for label, sha in (("base", base), ("tip", tip)):
        kind = subprocess.run(
            ["git", "--no-replace-objects", "cat-file", "-t", sha],
            capture_output=True,
            text=True,
            check=False,
            cwd=repo,
        )
        if kind.returncode != 0 or kind.stdout.strip() != "commit":
            raise Refusal(
                "a range endpoint is not a commit in this repository", range=f"{label} {sha}"
            )
    ancestry = subprocess.run(
        ["git", "--no-replace-objects", "merge-base", "--is-ancestor", base, tip],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo,
    )
    if ancestry.returncode != 0:
        raise Refusal(
            "the base is not an ancestor of the tip, so this is not a range",
            range=f"{base}..{tip}",
        )
    result = subprocess.run(
        ["git", "--no-replace-objects", "rev-list", f"{base}..{tip}"],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo,
    )
    if result.returncode != 0:
        # P5: a refusal names the range and nothing git said about it. Git's own
        # diagnostics can quote a path, a URL or a remote, and this message is printed.
        raise Refusal("cannot enumerate the range", range=f"{base}..{tip}")
    commits = [line.strip() for line in result.stdout.split("\n") if line.strip()]
    if tip not in commits:
        commits.append(tip)
    return commits


def record_range(
    store: Path,
    base: str,
    tip: str,
    reviewer: str,
    verdict: str,
    source: str,
    *,
    provenance: dict[str, str],
    phase: str = "pre_push",
    repo: str | None = None,
    report: Callable[[tuple[str, ...]], None] | None = None,
) -> list[str]:
    """Record one verdict per commit in the range, in one transaction.

    The range is resolved once, the commit set is what the reviewer is asserting
    they read, and the gate never reconstructs the range afterwards: it reads
    per-commit rows.
    """
    commits = _commits_in_range(base, tip, repo)
    if not commits:
        raise Refusal("the range introduces no commit", range=f"{base}..{tip}")
    if reviewer not in REVIEWERS:
        raise Refusal("is not one of the required reviewers", reviewer=reviewer)
    if verdict not in VERDICTS:
        raise Refusal(f"verdict is not one of {', '.join(VERDICTS)}", verdict=verdict)
    if phase not in PHASES:
        raise Refusal(f"phase is not one of {', '.join(PHASES)}", phase=phase)
    if not source.strip():
        raise Refusal("a verdict needs a source: the thread, run or review it came from")
    _validate_provenance(tip, reviewer, {"provenance": provenance, "verdict": verdict})
    # Before the report and before the transaction: the commit set a reviewer is shown
    # must not be shown for a verdict this gate would refuse to keep.
    _require_clearance_provenance(f"{tip}/{reviewer}", provenance, verdict=verdict, legacy=False)
    provenance = dict(provenance)
    if report is not None:
        # Before the store changes, not after: the set a reviewer is asked to
        # approve is shown first, and the rows written below are those same commits.
        # It is handed over as a tuple so the reporter cannot alter the set the
        # transaction is about to persist.
        report(tuple(commits))
    stamp = _now()
    with transaction(store) as data:
        for sha in commits:
            row: dict[str, Any] = {
                "phase": phase,
                "verdict": verdict,
                "source": source,
                "recorded_at": stamp,
                "range": f"{base}..{tip}",
                "provenance": dict(provenance),
            }
            _bind_checkpoint(data, sha, row, None, None)
            entry = data["verdicts"].setdefault(sha, {"sha": sha, "verdicts": {}})
            entry["verdicts"].setdefault(reviewer, []).append(row)
    return commits


def _print_range(base: str, tip: str) -> Callable[[tuple[str, ...]], None]:
    """The reporter the command uses: written and flushed before the store changes.

    Flushed explicitly because a buffered report would reach the operator after the
    record it is supposed to precede.
    """

    def report(commits: tuple[str, ...]) -> None:
        print(f"{base}..{tip} resolves to {len(commits)} commit(s):", flush=True)
        for sha in commits:
            print(f"  {sha}", flush=True)

    return report


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=str(STORE_DEFAULT), type=Path)
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="record one reviewer's verdict for one commit")
    rec.add_argument("--sha", required=True)
    rec.add_argument("--reviewer", required=True, choices=sorted(REVIEWERS))
    rec.add_argument("--verdict", required=True, choices=VERDICTS)
    rec.add_argument("--source", required=True)
    rec.add_argument("--checkpoint-destination", help="post-push destination SHA-256")
    rec.add_argument("--checkpoint-ref", help="full post-push destination ref")
    rec.add_argument("--provenance", required=True, help="JSON object with all seven fields")
    rec.add_argument("--phase", default="pre_push", choices=PHASES)

    rng = sub.add_parser("record-range", help="record one verdict per commit in a range")
    rng.add_argument("--base", required=True)
    rng.add_argument("--tip", required=True)
    rng.add_argument("--reviewer", required=True, choices=sorted(REVIEWERS))
    rng.add_argument("--verdict", required=True, choices=VERDICTS)
    rng.add_argument("--source", required=True)
    rng.add_argument("--provenance", required=True, help="JSON object with all seven fields")
    rng.add_argument("--phase", default="pre_push", choices=PHASES)
    rng.add_argument("--repo", default=None)

    sub.add_parser("migrate", help="bring an older store to this schema")
    sub.add_parser("status", help="print what the store holds; approves nothing")

    args = parser.parse_args(argv)
    try:
        if args.command in ("record", "record-range"):
            try:
                provenance = json.loads(
                    args.provenance,
                    object_pairs_hook=partial(
                        _no_duplicate_keys, source="the --provenance argument"
                    ),
                )
            except (ValueError, RecursionError) as exc:
                # JSONDecodeError is a ValueError, and the decoder can also raise
                # RecursionError on deep nesting and ValueError on an integer past the
                # string-conversion limit. Neither is this gate's refusal, so both are
                # caught here rather than escaping as a traceback.
                raise Refusal("provenance is not valid JSON") from exc
        if args.command == "record":
            row = record(
                args.store,
                args.sha,
                args.reviewer,
                args.verdict,
                args.source,
                provenance=provenance,
                phase=args.phase,
                checkpoint_destination=args.checkpoint_destination,
                checkpoint_ref=args.checkpoint_ref,
            )
            print(f"recorded {args.reviewer}={row['verdict']} for {args.sha}")
            return 0
        if args.command == "record-range":
            record_range(
                args.store,
                args.base,
                args.tip,
                args.reviewer,
                args.verdict,
                args.source,
                provenance=provenance,
                phase=args.phase,
                repo=args.repo,
                report=_print_range(args.base, args.tip),
            )
            print(f"recorded {args.reviewer}={args.verdict} for exactly that set")
            return 0
        if args.command == "migrate":
            counts = migrate(args.store)
            print(
                f"migrated {args.store}: {counts['commits_kept']} commit(s) kept, "
                f"{counts['entries_dropped']} non-commit entr(ies) discarded"
            )
            return 0
        data = load(args.store)
        generations = data["observations"]["generations"]
        open_generations = [g for g in generations if not g.get("closed")]
        freeze = freeze_status(data)
        print(f"commits with verdicts: {len(data['verdicts'])}")
        print(f"observation generations: {len(generations)} ({len(open_generations)} current)")
        print(
            "freeze: "
            + ("none" if freeze is None else f"{freeze['scope']} since {freeze['opened_at']}")
        )
        return 0
    except Refusal as refusal:
        print(str(refusal), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
