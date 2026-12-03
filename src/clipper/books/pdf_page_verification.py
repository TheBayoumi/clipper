"""Private offline warned-page verification with metadata-only receipts."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import hmac
import io
import json
import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
import unicodedata
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from contextvars import ContextVar
from ctypes import wintypes
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from queue import Empty, Queue
from typing import Any, cast

ERROR = "private PDF parser emitted native diagnostics"

POLICY = "clipper-pdf-ordered-words-v5"

_WORD_BOUNDARY_HYPHENS = frozenset(
    {
        "-",
        "\u2010",
        "\u2011",
    }
)

CHECKS = (
    "primary_snapshot_identical",
    "text_hygiene",
    "primary_order_preserved",
    "independent_words_identical",
)

MAX_RAW_BYTES = 16 * 1024 * 1024
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024
MAX_TEXT_CHARS = 1_000_000
_MAX_CANONICAL_EXPANSION = 4
MAX_PRE_NFC_CHARS = MAX_TEXT_CHARS * _MAX_CANONICAL_EXPANSION
MAX_NATIVE_SNAPSHOT_NODES = 1_000_000
MAX_NATIVE_SNAPSHOT_DEPTH = 32
MAX_NATIVE_INVENTORY_BYTES = 128 * 1024 * 1024
MAX_WORKER_REPLY = 4096
WORKER_CLEANUP_RESERVE_FRACTION = 0.20
MAX_WORKER_MEMORY_BYTES = 512 * 1024 * 1024
WORKER_CLEANUP_TIMEOUT_SECONDS = 5.0
_KILLED_WORKER_REAP_GRACE_SECONDS = 2.0
WORKER_IO_CHUNK = 65_536
SECONDARY_TIMEOUT_SECONDS = 60
VERIFICATION_TIMEOUT_SECONDS = 60.0
MAX_VERIFICATION_PAGES = 64
MAX_WORKER_CPU_SECONDS = 60

_VERIFICATION_DEADLINE: ContextVar[float | None] = ContextVar(
    "private_pdf_verification_deadline",
    default=None,
)

_LAUNCH_DEADLINE: ContextVar[float | None] = ContextVar(
    "private_pdf_verification_launch_deadline",
    default=None,
)

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){1,3}\Z")


class VerificationFailure(ValueError):
    """Internal fixed-message verification failure."""


@dataclass(frozen=True, slots=True)
class WordSequence:
    """Metadata describing an ordered normalized comparison sequence."""

    sha256: str
    word_count: int
    token_count: int


@dataclass(frozen=True, slots=True)
class SecondaryWords:
    """Metadata returned by the independent PDF engine."""

    version: str
    words: WordSequence


@dataclass(frozen=True, slots=True)
class PageVerification:
    """Successful verification evidence without source text."""

    page: int
    source_sha256: str
    snapshot_sha256: str
    primary_engine: str
    primary_version: str
    secondary_engine: str
    secondary_version: str
    primary_words: WordSequence
    secondary_words: WordSequence
    checks: tuple[str, ...] = CHECKS
    normalization_policy: str = POLICY


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest_valid(value: object) -> bool:
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def _version_valid(value: object) -> bool:
    return isinstance(value, str) and len(value) <= 32 and _VERSION.fullmatch(value) is not None


def _secondary_version_valid(value: object) -> bool:
    """Require the approved pypdf dependency range."""
    if not isinstance(value, str) or not _version_valid(value):
        return False

    parts = tuple(int(part) for part in value.split("."))

    return parts[0] == 6 and parts >= (6, 1, 3)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


def _require_scalar_string(value: str) -> None:
    """Reject surrogate code points before canonical JSON serialization."""
    if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
        raise VerificationFailure(ERROR)


def own_native_snapshot(value: object) -> object:
    """Copy concrete native values without invoking caller-defined methods."""
    active: set[int] = set()

    def copy_value(item: object) -> object:
        item_type = type(item)

        if item is None:
            return None

        if item_type is str:
            # The existing span parser remains responsible for text
            # hygiene on ordinary, non-verification extraction paths.
            return item

        if item_type is bool or item_type is int or item_type is float or item_type is bytes:
            return item

        identity = id(item)

        if identity in active:
            raise VerificationFailure(ERROR)

        active.add(identity)

        try:
            if type(item) is dict:
                copied: dict[str, object] = {}

                for key, child in item.items():
                    if type(key) is not str:
                        raise VerificationFailure(ERROR)

                    copied[key] = copy_value(child)

                return copied

            if type(item) is list:
                return [copy_value(child) for child in item]

            if type(item) is tuple:
                return tuple(copy_value(child) for child in item)

            raise VerificationFailure(ERROR)

        finally:
            active.remove(identity)

    result: object = None
    failed = False

    try:
        result = copy_value(value)

    except Exception:
        failed = True

    if failed:
        raise VerificationFailure(ERROR)

    return result


def _snapshot_record(value: object) -> object:
    """Encode exact native values without polymorphic serialization."""
    if type(value) is str:
        _require_scalar_string(value)
        return ["scalar", value]

    if value is None or type(value) is bool or type(value) is int:
        return ["scalar", value]

    if type(value) is float:
        if not math.isfinite(value):
            raise VerificationFailure(ERROR)

        return ["float", value.hex()]

    if type(value) is bytes:
        if len(value) > MAX_SNAPSHOT_BYTES // 2:
            raise VerificationFailure(ERROR)

        return ["bytes", value.hex()]

    if type(value) is list:
        return [
            "list",
            [_snapshot_record(item) for item in value],
        ]

    if type(value) is tuple:
        return [
            "tuple",
            [_snapshot_record(item) for item in value],
        ]

    if type(value) is dict:
        entries: list[tuple[str, object]] = []

        for key, item in value.items():
            if type(key) is not str:
                raise VerificationFailure(ERROR)

            _require_scalar_string(key)
            entries.append((key, item))

        return [
            "dict",
            [[key, _snapshot_record(item)] for key, item in sorted(entries)],
        ]

    raise VerificationFailure(ERROR)


def _observe_snapshot_encoding(
    page: object,
) -> tuple[bytes, bool]:
    """Encode bounded native trees and retain invalidity until traversal ends."""
    valid = True
    remaining_nodes = MAX_NATIVE_SNAPSHOT_NODES
    remaining_bytes = MAX_SNAPSHOT_BYTES
    active: set[int] = set()

    def charge(count: int) -> None:
        nonlocal remaining_bytes

        if count < 0 or count > remaining_bytes:
            raise VerificationFailure(ERROR)

        remaining_bytes -= count

    def scalar_string(value: str) -> None:
        nonlocal valid

        charge(len(value) * (6 if value.isascii() else 12) + 16)

        for character in value:
            if 0xD800 <= ord(character) <= 0xDFFF:
                valid = False

    def visit(value: object, depth: int) -> object:
        nonlocal remaining_nodes, valid

        remaining_nodes -= 1

        if remaining_nodes < 0 or depth > MAX_NATIVE_SNAPSHOT_DEPTH:
            raise VerificationFailure(ERROR)

        charge(32)

        if type(value) is str:
            scalar_string(value)
            return ["scalar", value]

        if value is None or type(value) is bool:
            return ["scalar", value]

        if type(value) is int:
            if value.bit_length() > 128:
                raise VerificationFailure(ERROR)

            charge(48)
            return ["scalar", value]

        if type(value) is float:
            if not math.isfinite(value):
                valid = False

            charge(64)

            return [
                "float",
                value.hex(),
            ]

        if type(value) is bytes:
            charge(2 * len(value) + 16)
            return ["bytes", value.hex()]

        identity = id(value)

        if identity in active:
            raise VerificationFailure(ERROR)

        active.add(identity)

        try:
            if type(value) is list or type(value) is tuple:
                charge(len(value) + 16)

                return [
                    "list" if type(value) is list else "tuple",
                    [visit(child, depth + 1) for child in value],
                ]

            if type(value) is dict:
                entries: list[tuple[str, object]] = []

                for key, child in value.items():
                    if type(key) is not str:
                        valid = False
                        continue

                    scalar_string(key)
                    entries.append((key, child))

                return [
                    "dict",
                    [
                        [
                            key,
                            visit(child, depth + 1),
                        ]
                        for key, child in sorted(entries)
                    ],
                ]

            valid = False
            return ["invalid"]

        finally:
            active.remove(identity)

    encoded = _canonical(visit(page, 0))

    if len(encoded) > MAX_SNAPSHOT_BYTES:
        raise VerificationFailure(ERROR)

    return encoded, valid


def snapshot_bytes(page: object) -> bytes:
    """Return canonical snapshot bytes only for completely valid native data."""
    encoded, valid = _observe_snapshot_encoding(page)

    if not valid:
        raise VerificationFailure(ERROR)

    return encoded


@dataclass(frozen=True, slots=True)
class _SnapshotObservation:
    sha256: str
    valid: bool


def _observe_snapshot(page: object) -> _SnapshotObservation:
    """Hash completed bounded observations even when hygiene is invalid."""
    encoded = b""
    valid = False

    try:
        encoded, valid = _observe_snapshot_encoding(page)

    except Exception:
        valid = False

    return _SnapshotObservation(
        sha256=_sha(encoded),
        valid=valid,
    )


def _hygiene_valid(text: str) -> bool:
    """Scan bounded original code points before canonical normalization."""
    if type(text) is not str or len(text) > MAX_PRE_NFC_CHARS:
        return False

    valid = True

    for character in text:
        category = unicodedata.category(character)

        prohibited = character == "\ufffd" or (
            category in {"Cc", "Cf", "Cs"} and character not in "\t\n\r"
        )

        if prohibited:
            valid = False

    return valid


def check_hygiene(text: str) -> None:
    """Reject prohibited Unicode only after the bounded hygiene scan."""
    if not _hygiene_valid(text):
        raise VerificationFailure(ERROR)


@dataclass(frozen=True, slots=True)
class _NativeTextObservation:
    text: str = field(repr=False)
    valid: bool


def _observe_native_text(
    page: object,
) -> _NativeTextObservation:
    """Collect complete bounded native text before comparison normalization."""
    if type(page) is not dict:
        return _NativeTextObservation("", False)

    blocks = page.get("blocks")

    if type(blocks) not in (list, tuple):
        return _NativeTextObservation("", False)

    lines: list[str] = []
    total = 0
    valid = True

    for block in cast("tuple[Any, ...]", blocks):
        if type(block) is not dict or type(block.get("type")) is not int:
            valid = False
            continue

        if block["type"] == 1:
            continue

        if block["type"] != 0 or type(block.get("lines")) not in (list, tuple):
            valid = False
            continue

        for line in block["lines"]:
            if type(line) is not dict or type(line.get("spans")) not in (list, tuple):
                valid = False
                continue

            parts: list[str] = []

            for span in line["spans"]:
                if type(span) is not dict or type(span.get("text")) is not str:
                    valid = False
                    continue

                text = span["text"]

                total += len(text)

                if total > MAX_PRE_NFC_CHARS:
                    raise VerificationFailure(ERROR)

                if not _hygiene_valid(text):
                    valid = False

                parts.append(text)

            if lines:
                total += 1

                if total > MAX_PRE_NFC_CHARS:
                    raise VerificationFailure(ERROR)

            lines.append("".join(parts))

    return _NativeTextObservation(
        text="\n".join(lines),
        valid=valid,
    )


# FINAL — supersedes G15.


def raw_page_text(page: object) -> str:
    """Return native text only when the complete observation is valid."""
    observation = _observe_native_text(page)

    if not observation.valid:
        raise VerificationFailure(ERROR)

    return observation.text


def _hyphen_continuation_end(
    text: str,
    start: int,
) -> int | None:
    """Locate a letter after an internal hyphen and observed line wrapping."""
    index = start

    while index < len(text) and text[index] in " \t":
        index += 1

    if index == start and (index < len(text) and unicodedata.category(text[index])[0] == "L"):
        return index

    if index >= len(text):
        return None

    if text[index] == "\r":
        index += 1

        if index < len(text) and text[index] == "\n":
            index += 1

    elif text[index] == "\n":
        index += 1

    else:
        return None

    while index < len(text) and text[index] in " \t":
        index += 1

    if index >= len(text) or unicodedata.category(text[index])[0] != "L":
        return None

    return index


def word_sequence(text: str) -> WordSequence:
    """Compare exact-case NFC tokens while preserving meaningful hyphens."""
    if type(text) is not str or len(text) > MAX_PRE_NFC_CHARS:
        raise VerificationFailure(ERROR)

    valid = _hygiene_valid(text)

    normalized = unicodedata.normalize("NFC", text)

    if len(normalized) > MAX_TEXT_CHARS:
        raise VerificationFailure(ERROR)

    tokens: list[tuple[str, str]] = []
    pending: list[str] = []

    word_count = 0
    component_letters_only = True

    def flush() -> None:
        nonlocal word_count, component_letters_only

        if pending:
            tokens.append(("word", "".join(pending)))
            pending.clear()
            word_count += 1

        component_letters_only = True

    index = 0

    while index < len(normalized):
        character = normalized[index]
        category = unicodedata.category(character)

        if category[0] in {"L", "N"}:
            pending.append(character)

            if category[0] == "N":
                component_letters_only = False

        elif category[0] == "M":
            if pending:
                pending.append(character)

            else:
                valid = False

        elif character in _WORD_BOUNDARY_HYPHENS:
            previous_is_letter = (
                bool(pending)
                and component_letters_only
                and unicodedata.category(pending[-1])[0] in {"L", "M"}
            )

            continuation = _hyphen_continuation_end(
                normalized,
                index + 1,
            )

            if previous_is_letter and continuation is not None:
                # Preserve the exact hyphen. Only a proven line wrap
                # may disappear from the comparison representation.
                pending.append(character)
                index = continuation
                continue

            flush()
            tokens.append(("punctuation", character))

        elif character.isspace():
            flush()

        elif category[0] == "P":
            flush()
            tokens.append(("punctuation", character))

        elif category[0] == "S":
            flush()
            tokens.append(("symbol", character))

        else:
            flush()
            valid = False

        index += 1

    flush()

    digest = _sha(_canonical(tokens))

    if not valid or not word_count:
        raise VerificationFailure(ERROR)

    return WordSequence(
        sha256=digest,
        word_count=word_count,
        token_count=len(tokens),
    )


def _valid_words(value: object) -> bool:
    return (
        type(value) is WordSequence
        and _digest_valid(value.sha256)
        and type(value.word_count) is int
        and type(value.token_count) is int
        and 0 < value.word_count <= value.token_count <= MAX_TEXT_CHARS
    )


def validate_record(
    record: object,
    *,
    page: int,
    source_sha256: str,
) -> PageVerification:
    """Validate receipt identity and every required successful check."""
    if (
        type(page) is not int
        or page < 1
        or type(record) is not PageVerification
        or type(record.page) is not int
        or record.page != page
        or not _digest_valid(source_sha256)
        or record.source_sha256 != source_sha256
        or not _digest_valid(record.snapshot_sha256)
        or record.primary_engine != "pymupdf"
        or record.secondary_engine != "pypdf"
        or not _version_valid(record.primary_version)
        or not _secondary_version_valid(record.secondary_version)
        or record.checks != CHECKS
        or record.normalization_policy != POLICY
        or not _valid_words(record.primary_words)
        or not _valid_words(record.secondary_words)
        or record.primary_words != record.secondary_words
    ):
        raise VerificationFailure(ERROR)

    return record


# FINAL — supersedes G16.


def _word_observations_match(
    first: WordSequence,
    second: WordSequence,
) -> bool:
    """Evaluate every word-sequence comparison field."""
    first_valid = _valid_words(first)
    second_valid = _valid_words(second)

    first_digest = first.sha256 if first_valid else "0" * 64

    second_digest = second.sha256 if second_valid else "0" * 64

    digest_matches = hmac.compare_digest(
        first_digest,
        second_digest,
    )

    words_match = first.word_count == second.word_count
    tokens_match = first.token_count == second.token_count

    return all(
        (
            first_valid,
            second_valid,
            digest_matches,
            words_match,
            tokens_match,
        )
    )


def verify_page(
    *,
    page: int,
    source_sha256: str,
    primary: object,
    repeated: object,
    normalized_text: str,
    primary_version: str,
    secondary: Callable[[], SecondaryWords],
    consumed: object = None,
) -> PageVerification:
    """Complete bounded native, word and receipt observations before deciding."""
    if consumed is None:
        consumed = primary

    invalid_words = WordSequence(
        sha256="0" * 64,
        word_count=0,
        token_count=0,
    )

    def observe_words(
        value: object,
    ) -> tuple[WordSequence, bool]:
        observation = _NativeTextObservation("", False)

        try:  # noqa: SIM105
            observation = _observe_native_text(value)

        except Exception:  # noqa: S110
            pass

        result = invalid_words
        valid = False

        try:
            result = word_sequence(observation.text)
            valid = True

        except Exception:  # noqa: S110
            pass

        return result, observation.valid and valid

    consumed_snapshot = _observe_snapshot(consumed)
    primary_snapshot = _observe_snapshot(primary)
    repeated_snapshot = _observe_snapshot(repeated)

    consumed_words, consumed_valid = observe_words(consumed)
    primary_words, primary_valid = observe_words(primary)

    normalized_words = invalid_words
    normalized_valid = False

    try:
        normalized_words = word_sequence(normalized_text)
        normalized_valid = True

    except Exception:  # noqa: S110
        pass

    independent_words = invalid_words
    secondary_version = ""
    independent_valid = False

    try:
        independent = secondary()

        if (
            type(independent) is SecondaryWords
            and type(independent.words) is WordSequence
            and type(independent.version) is str
        ):
            independent_words = independent.words
            secondary_version = independent.version
            independent_valid = True

    except Exception:  # noqa: S110
        pass

    consumed_matches = hmac.compare_digest(
        consumed_snapshot.sha256,
        primary_snapshot.sha256,
    )

    repeated_matches = hmac.compare_digest(
        primary_snapshot.sha256,
        repeated_snapshot.sha256,
    )

    consumed_words_match = _word_observations_match(
        consumed_words,
        primary_words,
    )

    normalized_words_match = _word_observations_match(
        primary_words,
        normalized_words,
    )

    independent_words_match = _word_observations_match(
        primary_words,
        independent_words,
    )

    candidate = PageVerification(
        page=page,
        source_sha256=source_sha256,
        snapshot_sha256=consumed_snapshot.sha256,
        primary_engine="pymupdf",
        primary_version=primary_version,
        secondary_engine="pypdf",
        secondary_version=secondary_version,
        primary_words=primary_words,
        secondary_words=independent_words,
    )

    checked: PageVerification | None = None

    try:
        checked = validate_record(
            candidate,
            page=page,
            source_sha256=source_sha256,
        )

    except Exception:
        checked = None

    valid = all(
        (
            consumed_snapshot.valid,
            primary_snapshot.valid,
            repeated_snapshot.valid,
            consumed_matches,
            repeated_matches,
            consumed_valid,
            primary_valid,
            normalized_valid,
            independent_valid,
            consumed_words_match,
            normalized_words_match,
            independent_words_match,
            checked is not None,
        )
    )

    if not valid or checked is None:
        raise VerificationFailure(ERROR)

    return checked


@dataclass(frozen=True, slots=True)
class PrimaryInventoryObservation:
    """Bounded metadata from one complete native extraction pass."""

    source_sha256: str
    version: str
    page_count: int
    inventory_sha256: str
    warnings_sha256: str
    required_sha256: str
    valid: bool


def primary_observation_record(
    observation: PrimaryInventoryObservation,
) -> dict[str, object]:
    """Return only non-text primary verification metadata."""
    return {
        "source_sha256": observation.source_sha256,
        "version": observation.version,
        "page_count": observation.page_count,
        "inventory_sha256": observation.inventory_sha256,
        "warnings_sha256": observation.warnings_sha256,
        "required_sha256": observation.required_sha256,
        "valid": observation.valid,
    }


# FINAL — supersedes its definition in H03.


# FINAL — supersedes H01.


def native_inventory_digest(value: object) -> str:
    """Fingerprint a concrete native tree under explicit work limits."""
    digest = hashlib.sha256()
    active: set[int] = set()

    remaining_nodes = MAX_NATIVE_SNAPSHOT_NODES
    remaining_bytes = MAX_NATIVE_INVENTORY_BYTES

    def charge(count: int) -> None:
        nonlocal remaining_bytes

        if count < 0 or count > remaining_bytes:
            raise VerificationFailure(ERROR)

        remaining_bytes -= count

    def emit(tag: bytes, payload: bytes) -> None:
        charge(len(tag) + 8 + len(payload))

        digest.update(tag)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)

    def visit(item: object, depth: int) -> None:
        nonlocal remaining_nodes

        remaining_nodes -= 1

        if remaining_nodes < 0 or depth > MAX_NATIVE_SNAPSHOT_DEPTH:
            raise VerificationFailure(ERROR)

        if item is None:
            emit(b"N", b"")
            return

        if type(item) is bool:
            emit(b"B", b"1" if item else b"0")
            return

        if type(item) is int:
            if item.bit_length() > 128:
                raise VerificationFailure(ERROR)

            emit(b"I", str(item).encode("ascii"))
            return

        if type(item) is float:
            if not math.isfinite(item):
                raise VerificationFailure(ERROR)

            emit(b"F", item.hex().encode("ascii"))
            return

        if type(item) is str:
            # Bound the allocation before performing UTF-8 encoding.
            if len(item) * 4 > remaining_bytes:
                raise VerificationFailure(ERROR)

            emit(
                b"S",
                item.encode("utf-8", errors="surrogatepass"),
            )

            return

        if type(item) is bytes:
            emit(b"Y", item)
            return

        identity = id(item)

        if identity in active:
            raise VerificationFailure(ERROR)

        active.add(identity)

        try:
            if type(item) is list or type(item) is tuple:
                if len(item) > remaining_nodes:
                    raise VerificationFailure(ERROR)

                emit(
                    b"L" if type(item) is list else b"T",
                    len(item).to_bytes(8, "big"),
                )

                for child in item:
                    visit(child, depth + 1)

                return

            if type(item) is dict:
                if len(item) > remaining_nodes // 2:
                    raise VerificationFailure(ERROR)

                if any(type(key) is not str for key in item):
                    raise VerificationFailure(ERROR)

                emit(b"D", len(item).to_bytes(8, "big"))

                for key in sorted(item):
                    visit(key, depth + 1)
                    visit(item[key], depth + 1)

                return

            raise VerificationFailure(ERROR)

        finally:
            active.remove(identity)

    result: str | None = None

    try:
        visit(value, 0)
        result = digest.hexdigest()

    except Exception:
        result = None

    if result is None:
        raise VerificationFailure(ERROR)

    return result


def primary_inventory_observation(
    pages: Sequence[object],
    *,
    required: tuple[int, ...],
    warned_pages: tuple[int, ...],
    source_sha256: str,
    version: str,
) -> PrimaryInventoryObservation:
    """Observe every native page and required strict snapshot."""
    inventory = hashlib.sha256()
    strict = hashlib.sha256()

    valid = True
    required_set = frozenset(required)

    for number, page in enumerate(pages, start=1):
        page_digest = "0" * 64

        try:
            page_digest = native_inventory_digest(page)

        except Exception:
            valid = False

        number_bytes = number.to_bytes(8, "big")

        inventory.update(number_bytes)
        inventory.update(bytes.fromhex(page_digest))

        if number in required_set:
            observation = _observe_snapshot(page)

            strict.update(number_bytes)
            strict.update(bytes.fromhex(observation.sha256))

            if not observation.valid:
                valid = False

    for number in required:
        if not 1 <= number <= len(pages):
            valid = False

    return PrimaryInventoryObservation(
        source_sha256=source_sha256,
        version=version,
        page_count=len(pages),
        inventory_sha256=inventory.hexdigest(),
        warnings_sha256=_sha(_canonical(warned_pages)),
        required_sha256=strict.hexdigest(),
        valid=valid,
    )


def primary_observations_match(
    first: PrimaryInventoryObservation,
    second: PrimaryInventoryObservation,
) -> bool:
    """Compare every native observation field without short circuiting."""
    source_matches = hmac.compare_digest(
        first.source_sha256,
        second.source_sha256,
    )

    inventory_matches = hmac.compare_digest(
        first.inventory_sha256,
        second.inventory_sha256,
    )

    warnings_match = hmac.compare_digest(
        first.warnings_sha256,
        second.warnings_sha256,
    )

    required_matches = hmac.compare_digest(
        first.required_sha256,
        second.required_sha256,
    )

    version_matches = first.version == second.version
    count_matches = first.page_count == second.page_count

    return all(
        (
            source_matches,
            inventory_matches,
            warnings_match,
            required_matches,
            version_matches,
            count_matches,
            first.valid,
            second.valid,
        )
    )


def native_snapshots_equal(
    first: object,
    second: object,
) -> bool:
    """Compare concrete native trees without first-mismatch short circuiting."""
    if type(first) is not type(second):
        return False

    if first is None:
        return second is None

    if type(first) is str and type(second) is str:
        return first == second

    if type(first) is bytes and type(second) is bytes:
        return first == second

    if type(first) is bool and type(second) is bool:
        return first == second

    if type(first) is int and type(second) is int:
        return first == second

    if type(first) is float and type(second) is float:
        return first.hex() == second.hex()

    if type(first) is list and type(second) is list:
        equal = len(first) == len(second)

        for left, right in zip(
            first,
            second,
            strict=False,
        ):
            if not native_snapshots_equal(left, right):
                equal = False

        return equal

    if type(first) is tuple and type(second) is tuple:
        equal = len(first) == len(second)

        for left, right in zip(
            first,
            second,
            strict=False,
        ):
            if not native_snapshots_equal(left, right):
                equal = False

        return equal

    if type(first) is dict and type(second) is dict:
        first_valid = True
        second_valid = True

        for key in first:
            if type(key) is not str:
                first_valid = False

        for key in second:
            if type(key) is not str:
                second_valid = False

        if not first_valid or not second_valid:
            return False

        equal = first.keys() == second.keys()

        for key in first:
            if key not in second:
                equal = False
                continue

            if not native_snapshots_equal(
                first[key],
                second[key],
            ):
                equal = False

        return equal

    return False


def validate_page_binding(
    record: object,
    *,
    page: int,
    source_sha256: str,
    primary: object,
    normalized_text: str,
) -> PageVerification:
    """Bind provider evidence to the actual page consumed by extraction."""
    checked = validate_record(
        record,
        page=page,
        source_sha256=source_sha256,
    )

    if (
        checked.snapshot_sha256 != _sha(snapshot_bytes(primary))
        or checked.primary_words != word_sequence(raw_page_text(primary))
        or checked.primary_words != word_sequence(normalized_text)
    ):
        raise VerificationFailure(ERROR)

    return checked


class _WarningCounter(logging.Handler):
    """Observe parser diagnostics without retaining their messages."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.seen = False

    def emit(self, record: logging.LogRecord) -> None:
        self.seen = True


def _read_pypdf_page(
    raw: bytes,
    page: int,
    expected_pages: int,
) -> SecondaryWords:
    """Run only in an isolated worker with private diagnostics suppressed."""
    counter = _WarningCounter()

    root = logging.getLogger()
    root.handlers[:] = [counter]
    root.setLevel(logging.WARNING)

    logger = logging.getLogger("pypdf")
    logger.handlers[:] = [counter]
    logger.setLevel(logging.WARNING)
    logger.propagate = False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        engine = import_module("pypdf")

        version: object = engine.__version__

        if not isinstance(version, str) or not _secondary_version_valid(version):
            raise VerificationFailure(ERROR)

        reader = engine.PdfReader(
            io.BytesIO(raw),
            strict=True,
        )

        if reader.is_encrypted or len(reader.pages) != expected_pages:
            raise VerificationFailure(ERROR)

        text: object = reader.pages[page - 1].extract_text()

        if not isinstance(text, str):
            raise VerificationFailure(ERROR)

        result = SecondaryWords(
            version=version,
            words=word_sequence(text),
        )

    # Warnings from the independent parser make agreement inconclusive.
    if caught or counter.seen:
        raise VerificationFailure(ERROR)

    return result


def _limit_linux_worker_memory(limit: int) -> None:
    """Enforce independent address-space and CPU-time ceilings."""
    resource = import_module("resource")

    def apply(
        resource_id: int,
        requested: int,
    ) -> None:
        soft, hard = resource.getrlimit(resource_id)

        finite = [requested]

        if soft != resource.RLIM_INFINITY:
            finite.append(int(soft))

        if hard != resource.RLIM_INFINITY:
            finite.append(int(hard))

        effective = min(finite)

        if effective <= 0:
            raise VerificationFailure(ERROR)

        resource.setrlimit(
            resource_id,
            (effective, effective),
        )

        observed_soft, observed_hard = resource.getrlimit(resource_id)

        if observed_soft != effective or observed_hard != effective:
            raise VerificationFailure(ERROR)

    apply(
        resource.RLIMIT_AS,
        limit,
    )

    apply(
        resource.RLIMIT_CPU,
        MAX_WORKER_CPU_SECONDS,
    )


class _JobBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JobIOCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JobExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JobBasicLimitInformation),
        ("IoInfo", _JobIOCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9

_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
_WINDOWS_CPU_TICKS_PER_SECOND = 10_000_000


def _limit_windows_worker_memory(limit: int) -> None:
    """Enforce Windows job memory and per-process user CPU limits."""
    loader = getattr(ctypes, "WinDLL")  # noqa: B009 - Windows-only attribute, resolved at runtime
    kernel32 = loader("kernel32", use_last_error=True)

    create_job = kernel32.CreateJobObjectW
    create_job.argtypes = [
        ctypes.c_void_p,
        wintypes.LPCWSTR,
    ]
    create_job.restype = wintypes.HANDLE

    set_information = kernel32.SetInformationJobObject
    set_information.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    set_information.restype = wintypes.BOOL

    query_information = kernel32.QueryInformationJobObject
    query_information.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    query_information.restype = wintypes.BOOL

    get_current_process = kernel32.GetCurrentProcess
    get_current_process.argtypes = []
    get_current_process.restype = wintypes.HANDLE

    assign_process = kernel32.AssignProcessToJobObject
    assign_process.argtypes = [
        wintypes.HANDLE,
        wintypes.HANDLE,
    ]
    assign_process.restype = wintypes.BOOL

    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL

    job = create_job(None, None)

    if not job:
        raise VerificationFailure(ERROR)

    try:
        information = _JobExtendedLimitInformation()

        required_flags = (
            _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | _JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | _JOB_OBJECT_LIMIT_JOB_MEMORY
            | _JOB_OBJECT_LIMIT_PROCESS_TIME
        )

        cpu_ticks = MAX_WORKER_CPU_SECONDS * _WINDOWS_CPU_TICKS_PER_SECOND

        information.BasicLimitInformation.LimitFlags = required_flags

        information.BasicLimitInformation.ActiveProcessLimit = 1

        information.BasicLimitInformation.PerProcessUserTimeLimit = cpu_ticks

        information.ProcessMemoryLimit = limit
        information.JobMemoryLimit = limit

        if not set_information(
            job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(information),
            ctypes.sizeof(information),
        ):
            raise VerificationFailure(ERROR)

        observed = _JobExtendedLimitInformation()
        returned_length = wintypes.DWORD()

        if not query_information(
            job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(observed),
            ctypes.sizeof(observed),
            ctypes.byref(returned_length),
        ):
            raise VerificationFailure(ERROR)

        if (observed.BasicLimitInformation.LimitFlags & required_flags) != required_flags:
            raise VerificationFailure(ERROR)

        if (
            observed.BasicLimitInformation.ActiveProcessLimit != 1
            or observed.ProcessMemoryLimit != limit
            or observed.JobMemoryLimit != limit
            or observed.BasicLimitInformation.PerProcessUserTimeLimit != cpu_ticks
        ):
            raise VerificationFailure(ERROR)

        if not assign_process(
            job,
            get_current_process(),
        ):
            raise VerificationFailure(ERROR)

    finally:
        if not close_handle(job):
            raise VerificationFailure(ERROR)


def _apply_worker_memory_limit() -> None:
    """Require supported kernel-enforced memory and CPU isolation."""
    memory_limit = MAX_WORKER_MEMORY_BYTES
    cpu_limit = MAX_WORKER_CPU_SECONDS

    if (
        type(memory_limit) is not int
        or memory_limit <= 0
        or type(cpu_limit) is not int
        or cpu_limit <= 0
        or cpu_limit > 86_400
    ):
        raise VerificationFailure(ERROR)

    if sys.platform == "linux":
        _limit_linux_worker_memory(memory_limit)
        return

    if sys.platform == "win32":
        _limit_windows_worker_memory(memory_limit)
        return

    raise VerificationFailure(ERROR)


def _worker_main() -> int:
    """Emit only bounded verification metadata under OS memory enforcement."""
    try:
        if len(sys.argv) != 3:
            return 1

        page, expected_pages = map(int, sys.argv[1:])

        if not 1 <= page <= expected_pages:
            return 1

        # This precedes input allocation and independent parser import.
        _apply_worker_memory_limit()

        raw = sys.stdin.buffer.read(MAX_RAW_BYTES + 1)

        if not 0 < len(raw) <= MAX_RAW_BYTES:
            return 1

        with (
            Path(os.devnull).open("w", encoding="utf-8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            result = _read_pypdf_page(
                raw,
                page,
                expected_pages,
            )

        reply = _canonical(
            {
                "version": result.version,
                "sha256": result.words.sha256,
                "word_count": result.words.word_count,
                "token_count": result.words.token_count,
            }
        )

        if not 0 < len(reply) <= MAX_WORKER_REPLY:
            return 1

        sys.stdout.buffer.write(reply)
        sys.stdout.buffer.flush()

        return 0

    except Exception:
        # MemoryError, import failures, parser failures and resource
        # enforcement failures all produce only a nonzero status.
        return 1


def _parse_worker_reply(raw: bytes) -> SecondaryWords:
    if not 0 < len(raw) <= MAX_WORKER_REPLY:
        raise VerificationFailure(ERROR)

    payload: object = json.loads(raw)

    if not isinstance(payload, dict) or set(payload) != {
        "version",
        "sha256",
        "word_count",
        "token_count",
    }:
        raise VerificationFailure(ERROR)

    version: object = payload["version"]
    digest: object = payload["sha256"]
    words: object = payload["word_count"]
    tokens: object = payload["token_count"]

    if (
        not isinstance(version, str)
        or not _secondary_version_valid(version)
        or not isinstance(digest, str)
        or type(words) is not int
        or type(tokens) is not int
    ):
        raise VerificationFailure(ERROR)

    result = WordSequence(
        sha256=digest,
        word_count=words,
        token_count=tokens,
    )

    if not _valid_words(result):
        raise VerificationFailure(ERROR)

    return SecondaryWords(
        version=version,
        words=result,
    )


def _worker_command(
    page: int,
    expected_pages: int,
) -> list[str]:
    """Construct the isolated local PDF verification worker command."""
    return [
        sys.executable,
        "-I",
        str(Path(__file__).resolve()),
        str(page),
        str(expected_pages),
    ]


@contextmanager
def verification_transaction() -> Iterator[float]:
    """Share one absolute monotonic deadline across the full verification."""
    proposed = time.monotonic() + VERIFICATION_TIMEOUT_SECONDS

    inherited = _VERIFICATION_DEADLINE.get()

    deadline = proposed if inherited is None else min(proposed, inherited)

    token = _VERIFICATION_DEADLINE.set(deadline)

    # Fixed launch cutoff: the cleanup reserve is held back for cleanup and
    # is never spent launching more verification work.
    inherited_launch = _LAUNCH_DEADLINE.get()
    proposed_launch = deadline - min(
        WORKER_CLEANUP_TIMEOUT_SECONDS,
        max(deadline - time.monotonic(), 0.0) * WORKER_CLEANUP_RESERVE_FRACTION,
    )
    launch_deadline = (
        proposed_launch if inherited_launch is None else min(proposed_launch, inherited_launch)
    )
    launch_token = _LAUNCH_DEADLINE.set(launch_deadline)

    try:
        yield deadline

    finally:
        _LAUNCH_DEADLINE.reset(launch_token)
        _VERIFICATION_DEADLINE.reset(token)


def acceptance_deadline(deadline: float) -> float:
    """Accept results only before the cleanup reserve begins."""
    cutoff = _LAUNCH_DEADLINE.get()

    return deadline if cutoff is None else min(deadline, cutoff)


def launch_cutoff() -> float | None:
    """Return the fixed worker-launch cutoff of the active transaction."""
    return _LAUNCH_DEADLINE.get()


def _effective_worker_deadline() -> float:
    """Never grant a worker more time than its containing transaction."""
    proposed = time.monotonic() + SECONDARY_TIMEOUT_SECONDS
    inherited = _VERIFICATION_DEADLINE.get()

    if inherited is None:
        return proposed

    return min(proposed, inherited)


def _remaining_worker_time(deadline: float) -> float:
    """Return the remaining operation budget or fail closed."""
    remaining = deadline - time.monotonic()

    if remaining <= 0.0:
        raise VerificationFailure(ERROR)

    return remaining


def _hand_off_to_reaper(process: subprocess.Popen[bytes]) -> None:
    """Make sure the exact child is killed and will be reaped."""
    with contextlib.suppress(BaseException):
        process.kill()

    try:
        threading.Thread(
            target=process.wait,
            name="private-pdf-worker-reaper",
            daemon=True,
        ).start()

    except BaseException as start_error:
        # No thread available or interrupted: reap here without a bound,
        # then keep the caller's cancellation if that was the cause.
        process.wait()

        if not isinstance(start_error, Exception):
            raise


def _close_worker(
    process: subprocess.Popen[bytes],
    threads: tuple[threading.Thread, ...],
    *,
    deadline: float,
) -> None:
    """Kill, reap and close the worker; never leave the child unowned.

    A killed child is always given a short fixed grace to be reaped, even
    when the transaction deadline has already passed. Any timeout or
    interruption during termination or reaping hands the exact child to a
    reaper. Pipes are closed on every path. The caller still fails closed
    on a late deadline.
    """
    try:
        try:
            if process.poll() is None:
                process.kill()

            process.wait(
                timeout=max(
                    _KILLED_WORKER_REAP_GRACE_SECONDS,
                    deadline - time.monotonic(),
                ),
            )

        except BaseException as error:
            _hand_off_to_reaper(process)

            if isinstance(error, subprocess.TimeoutExpired):
                raise VerificationFailure(ERROR) from None

            raise

        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))

        if any(thread.is_alive() for thread in threads):
            raise VerificationFailure(ERROR)

    finally:
        try:
            if process.stdin is not None:
                process.stdin.close()

        finally:
            if process.stdout is not None:
                process.stdout.close()


@dataclass(frozen=True, slots=True)
class _WorkerIOResult:
    channel: str
    success: bool
    reply: bytes = b""


def _write_worker_input(
    process: subprocess.Popen[bytes],
    raw: bytes,
    results: Queue[_WorkerIOResult],
) -> None:
    """Feed the worker incrementally without retaining exception payloads."""
    success = False

    try:
        stream = process.stdin

        if stream is None:
            raise VerificationFailure(ERROR)

        view = memoryview(raw)
        offset = 0

        while offset < len(raw):
            written = stream.write(view[offset : offset + WORKER_IO_CHUNK])

            if written is None or written <= 0:
                raise VerificationFailure(ERROR)

            offset += written

        stream.close()
        success = True

    except Exception:
        success = False

    finally:
        results.put(
            _WorkerIOResult(
                channel="input",
                success=success,
            )
        )


def _read_worker_output(
    process: subprocess.Popen[bytes],
    results: Queue[_WorkerIOResult],
) -> None:
    """Read at most one byte beyond the accepted reply limit."""
    reply = bytearray()
    success = False

    try:
        stream = process.stdout

        if stream is None:
            raise VerificationFailure(ERROR)

        while True:
            remaining = MAX_WORKER_REPLY + 1 - len(reply)

            if remaining <= 0:
                raise VerificationFailure(ERROR)

            chunk = stream.read(min(WORKER_IO_CHUNK, remaining))

            if chunk is None:
                raise VerificationFailure(ERROR)

            if not chunk:
                success = True
                break

            reply.extend(chunk)

            if len(reply) > MAX_WORKER_REPLY:
                raise VerificationFailure(ERROR)

    except Exception:
        success = False

    finally:
        results.put(
            _WorkerIOResult(
                channel="output",
                success=success,
                reply=bytes(reply) if success else b"",
            )
        )


def _exchange_worker_bytes(
    command: list[str],
    raw: bytes,
) -> bytes:
    """Run a bounded worker with cleanup reserved inside its deadline."""
    deadline = _effective_worker_deadline()
    available = _remaining_worker_time(deadline)

    reserve = min(
        WORKER_CLEANUP_TIMEOUT_SECONDS,
        available * WORKER_CLEANUP_RESERVE_FRACTION,
    )

    operation_deadline = deadline - reserve

    cutoff = _LAUNCH_DEADLINE.get()

    if cutoff is not None:
        # A running worker never spends the transaction's cleanup reserve.
        operation_deadline = min(operation_deadline, cutoff)

    _remaining_worker_time(operation_deadline)

    owned: list[subprocess.Popen[bytes]] = []
    started: list[threading.Thread] = []
    reply: bytes | None = None

    try:
        process: subprocess.Popen[bytes] = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )

        owned.append(process)

        _remaining_worker_time(operation_deadline)

        results: Queue[_WorkerIOResult] = Queue(maxsize=2)

        reader = threading.Thread(
            target=_read_worker_output,
            args=(process, results),
            name="private-pdf-worker-output",
            daemon=True,
        )

        writer = threading.Thread(
            target=_write_worker_input,
            args=(process, raw, results),
            name="private-pdf-worker-input",
            daemon=True,
        )

        reader.start()
        started.append(reader)

        writer.start()
        started.append(writer)

        completed: set[str] = set()

        while len(completed) < 2:
            result: _WorkerIOResult | None = None

            try:
                result = results.get(timeout=_remaining_worker_time(operation_deadline))

            except Empty:
                result = None

            if result is None:
                raise VerificationFailure(ERROR)

            _remaining_worker_time(operation_deadline)

            if (
                result.channel not in {"input", "output"}
                or result.channel in completed
                or not result.success
            ):
                raise VerificationFailure(ERROR)

            completed.add(result.channel)

            if result.channel == "output":
                reply = result.reply

                if len(reply) > MAX_WORKER_REPLY:
                    raise VerificationFailure(ERROR)

        returncode = process.wait(timeout=_remaining_worker_time(operation_deadline))

        # Guard 1: successful process exit must occur within the
        # operational portion of the transaction.
        _remaining_worker_time(operation_deadline)

        if returncode != 0 or reply is None:
            raise VerificationFailure(ERROR)

    finally:
        for owned_process in owned:
            _close_worker(
                owned_process,
                tuple(started),
                deadline=deadline,
            )

    # Guard 2: cleanup must complete before final acceptance.
    _remaining_worker_time(deadline)

    if reply is None:
        raise VerificationFailure(ERROR)

    return reply


def _primary_worker_command(
    expected_pages: int,
    required: tuple[int, ...],
) -> list[str]:
    """Start an isolated interpreter with the installed primary worker."""
    return [
        sys.executable,
        "-I",
        "-m",
        "clipper.books.pdf_primary_verification_worker",
        str(expected_pages),
        ",".join(str(number) for number in required),
    ]


def _parse_primary_worker_reply(
    raw: bytes,
) -> PrimaryInventoryObservation:
    """Validate primary worker metadata before it can enter verification."""
    if not 0 < len(raw) <= MAX_WORKER_REPLY:
        raise VerificationFailure(ERROR)

    record: object = json.loads(raw)

    if type(record) is not dict or set(record) != {
        "source_sha256",
        "version",
        "page_count",
        "inventory_sha256",
        "warnings_sha256",
        "required_sha256",
        "valid",
    }:
        raise VerificationFailure(ERROR)

    source = record["source_sha256"]
    version = record["version"]
    count = record["page_count"]
    inventory = record["inventory_sha256"]
    warnings_digest = record["warnings_sha256"]
    required = record["required_sha256"]
    valid = record["valid"]

    if (
        type(source) is not str
        or not _digest_valid(source)
        or type(version) is not str
        or not _version_valid(version)
        or type(count) is not int
        or not 1 <= count <= 1200
        or type(inventory) is not str
        or not _digest_valid(inventory)
        or type(warnings_digest) is not str
        or not _digest_valid(warnings_digest)
        or type(required) is not str
        or not _digest_valid(required)
        or type(valid) is not bool
    ):
        raise VerificationFailure(ERROR)

    return PrimaryInventoryObservation(
        source_sha256=source,
        version=version,
        page_count=count,
        inventory_sha256=inventory,
        warnings_sha256=warnings_digest,
        required_sha256=required,
        valid=valid,
    )


# FINAL — supersedes its definition in H04.


def read_primary_inventory(
    raw: bytes,
    *,
    expected_pages: int,
    required: tuple[int, ...],
) -> PrimaryInventoryObservation:
    """Accept one isolated native observation within its effective deadline."""
    if (
        type(raw) is not bytes
        or not 0 < len(raw) <= MAX_RAW_BYTES
        or type(expected_pages) is not int
        or not 1 <= expected_pages <= 1200
        or type(required) is not tuple
        or not required
        or len(required) > MAX_VERIFICATION_PAGES
        or any(type(number) is not int or not 1 <= number <= expected_pages for number in required)
        or required != tuple(sorted(set(required)))
    ):
        raise VerificationFailure(ERROR)

    result: PrimaryInventoryObservation | None = None

    try:
        with verification_transaction():
            deadline = _effective_worker_deadline()

            token = _VERIFICATION_DEADLINE.set(deadline)

            try:
                reply = _exchange_worker_bytes(
                    _primary_worker_command(
                        expected_pages,
                        required,
                    ),
                    raw,
                )

                _remaining_worker_time(acceptance_deadline(deadline))

                result = _parse_primary_worker_reply(reply)

                _remaining_worker_time(acceptance_deadline(deadline))

            finally:
                _VERIFICATION_DEADLINE.reset(token)

    except Exception:
        result = None

    if result is None:
        raise VerificationFailure(ERROR)

    return result


def read_secondary_words(
    raw: bytes,
    *,
    page: int,
    expected_pages: int,
) -> SecondaryWords:
    """Read and accept independent metadata only within its deadline."""
    if (
        type(raw) is not bytes
        or not 0 < len(raw) <= MAX_RAW_BYTES
        or type(page) is not int
        or type(expected_pages) is not int
        or not 1 <= page <= expected_pages
    ):
        raise VerificationFailure(ERROR)

    result: SecondaryWords | None = None

    try:
        with verification_transaction():
            deadline = _effective_worker_deadline()

            token = _VERIFICATION_DEADLINE.set(deadline)

            try:
                reply = _exchange_worker_bytes(
                    _worker_command(
                        page,
                        expected_pages,
                    ),
                    raw,
                )

                _remaining_worker_time(acceptance_deadline(deadline))

                result = _parse_worker_reply(reply)

                _remaining_worker_time(acceptance_deadline(deadline))

            finally:
                _VERIFICATION_DEADLINE.reset(token)

    except Exception:
        result = None

    if result is None:
        raise VerificationFailure(ERROR)

    return result


if __name__ == "__main__":
    raise SystemExit(_worker_main())
