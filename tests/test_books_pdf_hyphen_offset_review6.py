"""Direct regression tests for Unicode hyphen insertion boundaries."""

from __future__ import annotations

import pytest

from clipper.books.pdf_chapters import (
    ExtractionError,
    _verified_hyphen_offset,
)


def test_verified_offset_cannot_split_combining_sequence() -> None:
    original = "self\u0301testing"
    folded_prefix = "self"

    # Establish that the requested offset points directly at the
    # combining acute accent following the final prefix letter.
    assert original[:4] == folded_prefix
    assert original[4] == "\u0301"

    with pytest.raises(ExtractionError) as excinfo:
        _verified_hyphen_offset(
            original,
            folded_prefix,
        )

    error = excinfo.value

    assert type(error) is ExtractionError
    assert str(error) == ("private hyphen insertion would split a combining sequence")

    assert error.__cause__ is None
    assert error.__context__ is None
    assert original not in str(error)


def test_verified_offset_accepts_plain_ascii_boundary() -> None:
    assert (
        _verified_hyphen_offset(
            "selftesting",
            "self",
        )
        == 4
    )


def test_verified_offset_accepts_boundary_before_decomposed_letter() -> None:
    original = "selfte\u0301sting"

    offset = _verified_hyphen_offset(
        original,
        "self",
    )

    assert offset == 4

    assert original[:offset] + "-" + original[offset:] == "self-te\u0301sting"


def test_verified_offset_accepts_completed_combining_sequence() -> None:
    original = "a\u0301bc"

    offset = _verified_hyphen_offset(
        original,
        "a\u0301",
    )

    assert offset == 2

    assert original[:offset] + "-" + original[offset:] == "a\u0301-bc"
