"""Regression tests for unknown-Unicode handling at the PDF boundary."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
from test_books_pdf_chapters import (
    line,
    page,
    span,
    text_block,
)

from clipper.books import pdf_acquisition
from clipper.books import pdf_chapters as pdf

PRESERVE_IMAGES = 1 << 2
PRESERVE_WHITESPACE = 1 << 3
CID_FALLBACK = 1 << 7

DEFAULT_FLAGS = PRESERVE_IMAGES | PRESERVE_WHITESPACE | CID_FALLBACK

EXPECTED_FLAGS = DEFAULT_FLAGS & ~CID_FALLBACK


class FakeTools:
    def __init__(self) -> None:
        self.errors = True
        self.warnings = True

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
        return ""


class FakePage:
    def __init__(
        self,
        *,
        unknown_unicode: bool,
        observed_flags: list[int],
    ) -> None:
        self.unknown_unicode = unknown_unicode
        self.observed_flags = observed_flags

    def get_text(
        self,
        mode: str,
        *,
        sort: bool,
        flags: int,
    ) -> pdf.PageDict:
        assert mode == "dict"
        assert not sort

        self.observed_flags.append(flags)

        if self.unknown_unicode:
            text = "A" if flags & CID_FALLBACK else "\ufffd"
        else:
            text = "Synthetic clean text."

        return page(text_block(line(span(text))))


class FakeDocument:
    needs_pass = False

    def __init__(self, fixture: FakePage) -> None:
        self.fixture = fixture

    def __enter__(self) -> FakeDocument:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> FakePage:
        assert index == 0
        return self.fixture


def install_parser(
    monkeypatch: pytest.MonkeyPatch,
    *,
    unknown_unicode: bool,
) -> tuple[FakeTools, list[int]]:
    tools = FakeTools()
    observed_flags: list[int] = []

    def open_document(
        *,
        stream: bytes,
        filetype: str,
    ) -> FakeDocument:
        assert stream.startswith(b"%PDF-")
        assert filetype == "pdf"
        assert not tools.errors
        assert not tools.warnings

        return FakeDocument(
            FakePage(
                unknown_unicode=unknown_unicode,
                observed_flags=observed_flags,
            )
        )

    monkeypatch.setitem(
        sys.modules,
        "pymupdf",
        SimpleNamespace(
            TOOLS=tools,
            TEXTFLAGS_DICT=DEFAULT_FLAGS,
            TEXT_USE_CID_FOR_UNKNOWN_UNICODE=CID_FALLBACK,
            open=open_document,
        ),
    )

    return tools, observed_flags


def test_dictionary_flags_disable_only_cid_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools, observed = install_parser(
        monkeypatch,
        unknown_unicode=False,
    )

    pages, warned = pdf_acquisition._page_dictionaries_with_diagnostics(
        b"%PDF-synthetic",
        expected_pages=1,
    )

    assert observed == [EXPECTED_FLAGS]
    assert observed[0] & PRESERVE_IMAGES
    assert observed[0] & PRESERVE_WHITESPACE
    assert not observed[0] & CID_FALLBACK

    assert warned == ()
    assert len(pages) == 1
    assert tools.errors
    assert tools.warnings


def test_unknown_unicode_without_native_warning_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, observed = install_parser(
        monkeypatch,
        unknown_unicode=True,
    )

    pages, warned = pdf_acquisition._page_dictionaries_with_diagnostics(
        b"%PDF-synthetic",
        expected_pages=1,
    )

    assert warned == ()
    assert observed == [EXPECTED_FLAGS]

    # The real geometry validator must reject the resulting glyph.
    # Do not mock the normalization boundary.
    with pytest.raises(pdf.ExtractionError):
        pdf.normalize_pages(pages)


def test_known_unicode_remains_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_parser(
        monkeypatch,
        unknown_unicode=False,
    )

    pages, warned = pdf_acquisition._page_dictionaries_with_diagnostics(
        b"%PDF-synthetic",
        expected_pages=1,
    )

    normalized = pdf.normalize_pages(pages)

    assert warned == ()
    assert normalized[0].lines[0].text == "Synthetic clean text."


def test_missing_cid_flag_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = FakeTools()

    monkeypatch.setitem(
        sys.modules,
        "pymupdf",
        SimpleNamespace(
            TOOLS=tools,
            TEXTFLAGS_DICT=DEFAULT_FLAGS,
        ),
    )

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"private PDF page extraction failed",
    ):
        pdf_acquisition._page_dictionaries_with_diagnostics(
            b"%PDF-synthetic",
            expected_pages=1,
        )

    assert tools.errors
    assert tools.warnings


def test_missing_default_dictionary_flags_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = FakeTools()

    monkeypatch.setitem(
        sys.modules,
        "pymupdf",
        SimpleNamespace(
            TOOLS=tools,
            TEXT_USE_CID_FOR_UNKNOWN_UNICODE=CID_FALLBACK,
        ),
    )

    with pytest.raises(
        pdf_acquisition.PrivatePDFAcquisitionError,
        match=r"private PDF page extraction failed",
    ):
        pdf_acquisition._page_dictionaries_with_diagnostics(
            b"%PDF-synthetic",
            expected_pages=1,
        )

    assert tools.errors
    assert tools.warnings
