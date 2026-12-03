"""Excluded-page text digest evidence for private PDF acquisition."""

from __future__ import annotations

import re
from typing import Any

from clipper.books import pdf_acquisition as acquisition
from clipper.books import pdf_chapters

CONFIG = pdf_chapters.LayoutConfig(
    contents_start_page=1,
    contents_end_page=1,
    body_end_page_exclusive=3,
)


def page(text: str) -> dict[str, Any]:
    span = {
        "text": text,
        "size": 10.0,
        "flags": 0,
        "font": "Serif",
        "bbox": [72.0, 100.0, 200.0, 112.0],
    }
    line = {"bbox": [72.0, 100.0, 200.0, 112.0], "spans": [span]}
    block = {"type": 0, "bbox": [72.0, 100.0, 200.0, 112.0], "lines": [line]}
    return {"width": 612.0, "height": 792.0, "blocks": [block]}


def test_no_excluded_pages_gives_no_digests() -> None:
    assert acquisition._excluded_text_digests([page("a")], [], config=CONFIG, warned_pages=()) == ()


def test_digest_binds_to_observed_page_text() -> None:
    pages = [page("first page"), page("second page")]

    result = acquisition._excluded_text_digests(pages, [2], config=CONFIG, warned_pages=())

    assert len(result) == 1
    assert result[0][0] == 2
    assert re.fullmatch(r"[0-9a-f]{64}", result[0][1]) is not None
    assert (
        acquisition._excluded_text_digests(
            [page("first page"), page("changed")], [2], config=CONFIG, warned_pages=()
        )
        != result
    )
