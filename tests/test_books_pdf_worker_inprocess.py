"""In-process coverage of the isolated PDF workers with synthetic input."""

from __future__ import annotations

import ctypes
import importlib
import io
import logging
import sys
from collections.abc import Iterator
from typing import Any

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("pypdf")

from clipper.books import pdf_page_verification as verification  # noqa: E402
from clipper.books import pdf_primary_verification_worker as primary  # noqa: E402


def _pdf(pages: int = 2) -> bytes:
    doc = pymupdf.open()
    for number in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"synthetic words alpha beta {number}")
    data: bytes = doc.tobytes()
    doc.close()
    return data


class _Stdin:
    def __init__(self, data: bytes) -> None:
        self.buffer = io.BytesIO(data)


class _Stdout:
    def __init__(self) -> None:
        self.buffer = io.BytesIO()


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    root = logging.getLogger()
    saved = (list(root.handlers), root.level)
    pypdf_logger = logging.getLogger("pypdf")
    saved_py = (list(pypdf_logger.handlers), pypdf_logger.level, pypdf_logger.propagate)
    monkeypatch.setattr(verification, "_apply_worker_memory_limit", lambda: None)
    yield
    root.handlers[:] = saved[0]
    root.setLevel(saved[1])
    pypdf_logger.handlers[:] = saved_py[0]
    pypdf_logger.setLevel(saved_py[1])
    pypdf_logger.propagate = saved_py[2]


def _run(
    module_main: Any,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    data: bytes,
) -> tuple[int, bytes]:
    out = _Stdout()
    monkeypatch.setattr(sys, "argv", ["worker", *argv])
    monkeypatch.setattr(sys, "stdin", _Stdin(data))
    monkeypatch.setattr(sys, "stdout", out)
    code: int = module_main()
    return code, out.buffer.getvalue()


def test_secondary_worker_reads_a_synthetic_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, reply = _run(verification._worker_main, monkeypatch, ["1", "2"], _pdf())
    assert code == 0
    assert reply
    parsed = verification._parse_worker_reply(reply)
    assert parsed.words.word_count > 0


@pytest.mark.parametrize(
    "argv",
    [[], ["1"], ["0", "2"], ["3", "2"], ["x", "2"]],
)
def test_secondary_worker_rejects_bad_arguments(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    code, reply = _run(verification._worker_main, monkeypatch, argv, _pdf())
    assert code == 1
    assert reply == b""


def test_secondary_worker_rejects_empty_and_wrong_page_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _run(verification._worker_main, monkeypatch, ["1", "2"], b"")[0] == 1
    assert _run(verification._worker_main, monkeypatch, ["1", "5"], _pdf())[0] == 1
    assert _run(verification._worker_main, monkeypatch, ["1", "2"], b"not a pdf")[0] == 1


def test_secondary_worker_rejects_oversized_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verification, "MAX_WORKER_REPLY", 1)
    assert _run(verification._worker_main, monkeypatch, ["1", "2"], _pdf())[0] == 1


def test_primary_worker_emits_bounded_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, reply = _run(primary.main, monkeypatch, ["2", "1,2"], _pdf())
    assert code == 0
    assert 0 < len(reply) <= verification.MAX_WORKER_REPLY


@pytest.mark.parametrize(
    "argv",
    [[], ["2"], ["0", "1"], ["2", ""], ["2", "2,1"], ["2", "3"], ["x", "1"]],
)
def test_primary_worker_rejects_bad_arguments(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    code, reply = _run(primary.main, monkeypatch, argv, _pdf())
    assert code == 1
    assert reply == b""


def test_primary_worker_rejects_bad_input_and_oversized_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _run(primary.main, monkeypatch, ["2", "1"], b"")[0] == 1
    assert _run(primary.main, monkeypatch, ["2", "1"], b"not a pdf")[0] == 1
    monkeypatch.setattr(verification, "MAX_WORKER_REPLY", 1)
    assert _run(primary.main, monkeypatch, ["2", "1"], _pdf())[0] == 1


def test_memory_limit_dispatch_rejects_unsupported_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()
    monkeypatch.setattr(sys, "platform", "plan9")
    with pytest.raises(verification.VerificationFailure):
        verification._apply_worker_memory_limit()


def test_snapshot_record_encodes_exact_native_values() -> None:
    record = verification._snapshot_record
    assert record("a") == ["scalar", "a"]
    assert record(None) == ["scalar", None]
    assert record(True) == ["scalar", True]
    assert record(3) == ["scalar", 3]
    assert record(1.5) == ["float", (1.5).hex()]
    assert record(b"\x01") == ["bytes", "01"]
    assert record([1]) == ["list", [["scalar", 1]]]
    assert record((1,)) == ["tuple", [["scalar", 1]]]
    assert record({"b": 2, "a": 1}) == [
        "dict",
        [["a", ["scalar", 1]], ["b", ["scalar", 2]]],
    ]


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), "\ud800", {"\ud800": 1}, {1: 2}, {1, 2}, object(), 1 + 2j],
)
def test_snapshot_record_rejects_inexact_values(value: object) -> None:
    with pytest.raises(verification.VerificationFailure):
        verification._snapshot_record(value)


def test_snapshot_record_rejects_oversized_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verification, "MAX_SNAPSHOT_BYTES", 2)
    with pytest.raises(verification.VerificationFailure):
        verification._snapshot_record(b"abcd")


class _FakeResource:
    RLIM_INFINITY = -1
    RLIMIT_AS = 1
    RLIMIT_CPU = 2
    RLIMIT_CORE = 3

    def __init__(self, soft: int, hard: int, honest: bool = True) -> None:
        self.limits: dict[int, tuple[int, int]] = {
            self.RLIMIT_AS: (soft, hard),
            self.RLIMIT_CPU: (soft, hard),
            self.RLIMIT_CORE: (soft, hard),
        }
        self.honest = honest

    def getrlimit(self, which: int) -> tuple[int, int]:
        return self.limits[which]

    def setrlimit(self, which: int, pair: tuple[int, int]) -> None:
        self.limits[which] = pair if self.honest else (pair[0] + 1, pair[1])


def _patch_resource(monkeypatch: pytest.MonkeyPatch, fake: _FakeResource) -> None:
    real = importlib.import_module
    monkeypatch.setattr(
        verification,
        "import_module",
        lambda name: fake if name == "resource" else real(name),
    )


def test_linux_limit_applies_the_smallest_finite_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeResource(-1, -1)
    _patch_resource(monkeypatch, fake)
    verification._limit_linux_worker_memory(1000)
    assert fake.limits[fake.RLIMIT_AS] == (1000, 1000)

    bounded = _FakeResource(500, 800)
    _patch_resource(monkeypatch, bounded)
    verification._limit_linux_worker_memory(1000)
    assert bounded.limits[bounded.RLIMIT_AS] == (500, 500)


def test_linux_limit_rejects_unenforced_or_empty_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_resource(monkeypatch, _FakeResource(-1, -1, honest=False))
    with pytest.raises(verification.VerificationFailure):
        verification._limit_linux_worker_memory(1000)

    _patch_resource(monkeypatch, _FakeResource(-1, -1))
    with pytest.raises(verification.VerificationFailure):
        verification._limit_linux_worker_memory(0)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (None, None, True),
        ("a", "a", True),
        ("a", "b", False),
        (b"a", b"a", True),
        (True, True, True),
        (True, False, False),
        (1, 1, True),
        (1.5, 1.5, True),
        (1.5, 2.5, False),
        (1, "1", False),
        ([1, 2], [1, 2], True),
        ([1, 2], [1, 3], False),
        ([1], [1, 2], False),
        ((1, 2), (1, 2), True),
        ((1, 2), (1, 3), False),
        ({"a": 1}, {"a": 1}, True),
        ({"a": 1}, {"a": 2}, False),
        ({"a": 1}, {"b": 1}, False),
        ({1: 1}, {1: 1}, False),
        ({"a": 1}, {1: 1}, False),
        (object(), object(), False),
    ],
)
def test_native_snapshots_equal_compares_exact_trees(
    first: object,
    second: object,
    expected: bool,
) -> None:
    assert verification.native_snapshots_equal(first, second) is expected


class _Fn:
    """Callable that accepts ctypes prototype attributes."""

    argtypes: object = None
    restype: object = None

    def __init__(self, call: Any) -> None:
        self._call = call

    def __call__(self, *args: Any) -> Any:
        return self._call(*args)


class _FakeKernel32:
    """Windows job-object API double that records and echoes limits."""

    def __init__(self, *, fail: str = "", tamper: bool = False) -> None:
        self.fail = fail
        self.tamper = tamper
        self.stored: Any = None
        self.closed = 0
        self.CreateJobObjectW = _Fn(self._create)
        self.SetInformationJobObject = _Fn(self._set)
        self.QueryInformationJobObject = _Fn(self._query)
        self.GetCurrentProcess = _Fn(lambda: 1)
        self.AssignProcessToJobObject = _Fn(self._assign)
        self.CloseHandle = _Fn(self._close)

    def _create(self, attrs: object, name: object) -> int:
        return 0 if self.fail == "create" else 7

    def _set(self, job: object, kind: int, ref: Any, size: int) -> bool:
        self.stored = ref._obj
        return self.fail != "set"

    def _query(self, job: object, kind: int, ref: Any, size: int, length: Any) -> bool:
        target = ref._obj
        source = self.stored
        target.BasicLimitInformation.LimitFlags = source.BasicLimitInformation.LimitFlags
        target.BasicLimitInformation.ActiveProcessLimit = (
            source.BasicLimitInformation.ActiveProcessLimit
        )
        target.BasicLimitInformation.PerProcessUserTimeLimit = (
            source.BasicLimitInformation.PerProcessUserTimeLimit
        )
        target.ProcessMemoryLimit = source.ProcessMemoryLimit
        target.JobMemoryLimit = source.JobMemoryLimit
        if self.tamper:
            target.JobMemoryLimit = 0
        if self.fail == "flags":
            target.BasicLimitInformation.LimitFlags = 0
        return self.fail != "query"

    def _assign(self, job: object, process: object) -> bool:
        return self.fail != "assign"

    def _close(self, job: object) -> bool:
        self.closed += 1
        return self.fail != "close"


def _patch_windows(monkeypatch: pytest.MonkeyPatch, kernel: _FakeKernel32) -> None:
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda name, use_last_error=False: kernel,
        raising=False,
    )


def test_windows_limit_succeeds_when_the_job_reports_the_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel = _FakeKernel32()
    _patch_windows(monkeypatch, kernel)
    verification._limit_windows_worker_memory(4096)
    assert kernel.closed == 1


@pytest.mark.parametrize(
    "fail",
    ["create", "set", "query", "flags", "assign", "close"],
)
def test_windows_limit_rejects_every_failed_step(
    monkeypatch: pytest.MonkeyPatch,
    fail: str,
) -> None:
    _patch_windows(monkeypatch, _FakeKernel32(fail=fail))
    with pytest.raises(verification.VerificationFailure):
        verification._limit_windows_worker_memory(4096)


def test_windows_limit_rejects_limits_the_job_did_not_keep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_windows(monkeypatch, _FakeKernel32(tamper=True))
    with pytest.raises(verification.VerificationFailure):
        verification._limit_windows_worker_memory(4096)
