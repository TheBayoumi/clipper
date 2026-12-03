"""Synthetic PyMuPDF-backed tests for private PDF page extraction."""

from __future__ import annotations

import builtins
from typing import Any

import pytest

from clipper.books import pdf_acquisition as acquisition

pymupdf = pytest.importorskip("pymupdf")


def make_pdf(pages: int, secret: str | None = None) -> bytes:
    document: Any = pymupdf.open()
    for number in range(pages):
        page = document.new_page()
        page.insert_text((72, 100), f"Synthetic page {number + 1}")
    if secret is None:
        data: bytes = document.tobytes()
    else:
        data = document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw=secret,
            user_pw=secret,
        )
    document.close()
    return data


def test_page_dictionaries_returns_one_dict_per_page() -> None:
    pages = acquisition._page_dictionaries(make_pdf(3), expected_pages=3)

    assert len(pages) == 3
    assert all("blocks" in page for page in pages)


def test_page_count_mismatch_fails_closed() -> None:
    with pytest.raises(acquisition.PrivatePDFAcquisitionError, match="count"):
        acquisition._page_dictionaries(make_pdf(2), expected_pages=3)


def test_unreadable_bytes_fail_closed() -> None:
    with pytest.raises(acquisition.PrivatePDFAcquisitionError):
        acquisition._page_dictionaries(b"%PDF-1.7\nnot a pdf", expected_pages=1)


def test_encrypted_pdf_is_rejected() -> None:
    with pytest.raises(acquisition.PrivatePDFAcquisitionError, match="encrypted"):
        acquisition._page_dictionaries(make_pdf(1, "synthetic-pw"), expected_pages=1)


def test_missing_optional_dependency_is_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pymupdf":
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(acquisition.PrivatePDFAcquisitionError, match="book-pdf"):
        acquisition._page_dictionaries(b"x", expected_pages=1)
