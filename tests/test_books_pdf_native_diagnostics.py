"""Synthetic native PDF diagnostic isolation tests."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from clipper.books import pdf_acquisition as acquisition

PRIVATE_WARNING = "synthetic-private-resource-name"


class FakeTools:
    """Simulate PyMuPDF's process-global diagnostic controls."""

    def __init__(self) -> None:
        self.errors = True
        self.warnings = True
        self.buffer = ""

    def mupdf_display_errors(
        self,
        enabled: bool | None = None,
    ) -> bool:
        if enabled is not None:
            self.errors = enabled
        return self.errors

    def mupdf_display_warnings(
        self,
        enabled: bool | None = None,
    ) -> bool:
        if enabled is not None:
            self.warnings = enabled
        return self.warnings

    def mupdf_warnings(self) -> str:
        result = self.buffer
        self.buffer = ""
        return result


class FakePage:
    def __init__(
        self,
        tools: FakeTools,
        failure: str,
    ) -> None:
        self.tools = tools
        self.failure = failure

    def get_text(
        self,
        mode: str,
        *,
        sort: bool,
        flags: int,
    ) -> object:
        assert mode == "dict"
        assert not sort
        assert flags == 12
        assert not self.tools.errors
        assert not self.tools.warnings

        if self.failure == "page-warning":
            self.tools.buffer = PRIVATE_WARNING

        if self.failure == "page-exception":
            raise RuntimeError(PRIVATE_WARNING)

        if self.failure == "malformed":
            return []

        return {
            "width": 600.0,
            "height": 800.0,
            "blocks": [],
        }


class FakeDocument:
    def __init__(
        self,
        tools: FakeTools,
        failure: str,
    ) -> None:
        self.tools = tools
        self.failure = failure
        self.needs_pass = failure == "encrypted"

    def __enter__(self) -> FakeDocument:
        return self

    def __exit__(self, *args: object) -> None:
        if self.failure == "close-warning":
            self.tools.buffer = PRIVATE_WARNING

    def __len__(self) -> int:
        if self.failure == "empty":
            return 0
        if self.failure == "count-mismatch":
            return 2
        return 1

    def __getitem__(self, index: int) -> FakePage:
        assert index >= 0

        if self.failure == "load-warning":
            self.tools.buffer = PRIVATE_WARNING

        return FakePage(self.tools, self.failure)


def install_native_parser(
    monkeypatch: pytest.MonkeyPatch,
    failure: str = "",
) -> FakeTools:
    tools = FakeTools()

    def open_document(
        *,
        stream: bytes,
        filetype: str,
    ) -> FakeDocument:
        assert stream.startswith(b"%PDF-")
        assert filetype == "pdf"
        assert not tools.errors
        assert not tools.warnings

        if failure == "open-warning":
            tools.buffer = PRIVATE_WARNING

        if failure == "open-exception":
            raise RuntimeError(PRIVATE_WARNING)

        return FakeDocument(tools, failure)

    monkeypatch.setitem(
        sys.modules,
        "pymupdf",
        SimpleNamespace(
            TOOLS=tools,
            TEXTFLAGS_DICT=140,
            TEXT_USE_CID_FOR_UNKNOWN_UNICODE=128,
            open=open_document,
        ),
    )

    return tools


@pytest.mark.parametrize(
    "failure",
    [
        "open-warning",
        "load-warning",
        "page-warning",
        "close-warning",
    ],
)
def test_native_warning_rejects_partial_pdf(
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tools = install_native_parser(monkeypatch, failure)

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match=r"parser emitted native diagnostics",
    ) as captured:
        acquisition._page_dictionaries(
            b"%PDF-synthetic",
            expected_pages=1,
        )

    assert PRIVATE_WARNING not in str(captured.value)
    assert PRIVATE_WARNING not in repr(captured.value)

    output = capsys.readouterr()

    assert PRIVATE_WARNING not in output.out
    assert PRIVATE_WARNING not in output.err

    assert tools.errors is True
    assert tools.warnings is True
    assert tools.buffer == ""


@pytest.mark.parametrize(
    "failure,message",
    [
        ("open-exception", "cannot be opened"),
        ("page-exception", "page extraction failed"),
        ("malformed", "extraction is malformed"),
        ("encrypted", "encrypted private PDF"),
        ("empty", "page count exceeds"),
        ("count-mismatch", "page count mismatch"),
    ],
)
def test_native_parser_failure_is_sanitized(
    failure: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = install_native_parser(monkeypatch, failure)

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match=message,
    ) as captured:
        acquisition._page_dictionaries(
            b"%PDF-synthetic",
            expected_pages=1,
        )

    assert PRIVATE_WARNING not in str(captured.value)
    assert PRIVATE_WARNING not in repr(captured.value)

    assert tools.errors
    assert tools.warnings
    assert tools.buffer == ""


def test_successful_native_parse_restores_display_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = install_native_parser(monkeypatch)

    result = acquisition._page_dictionaries(
        b"%PDF-synthetic",
        expected_pages=1,
    )

    assert len(result) == 1

    assert tools.errors is True
    assert tools.warnings is True


@pytest.mark.parametrize(
    "errors,warnings",
    [
        (False, False),
        (True, False),
        (False, True),
    ],
)
def test_original_diagnostic_display_state_is_preserved(
    errors: bool,
    warnings: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = install_native_parser(monkeypatch)
    tools.errors = errors
    tools.warnings = warnings

    acquisition._page_dictionaries(
        b"%PDF-synthetic",
        expected_pages=1,
    )

    assert tools.errors is errors
    assert tools.warnings is warnings


def test_stale_native_warning_is_not_a_current_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = install_native_parser(monkeypatch)
    tools.buffer = PRIVATE_WARNING

    result = acquisition._page_dictionaries(
        b"%PDF-synthetic",
        expected_pages=1,
    )

    assert len(result) == 1
    assert tools.buffer == ""


def test_missing_optional_dependency_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pymupdf", None)

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match=r"optional book-pdf dependency",
    ):
        acquisition._page_dictionaries(
            b"%PDF-synthetic",
            expected_pages=1,
        )


def test_unavailable_native_controls_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenTools:
        def mupdf_display_errors(self) -> Any:
            raise RuntimeError(PRIVATE_WARNING)

    monkeypatch.setitem(
        sys.modules,
        "pymupdf",
        SimpleNamespace(TOOLS=BrokenTools()),
    )

    with pytest.raises(
        acquisition.PrivatePDFAcquisitionError,
        match=r"diagnostic controls are unavailable",
    ) as captured:
        acquisition._page_dictionaries(
            b"%PDF-synthetic",
            expected_pages=1,
        )

    assert PRIVATE_WARNING not in str(captured.value)
