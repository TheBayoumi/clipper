# FILE: tests/test_books_pdf_format_tokens_review7.py
# ADD new file.

"""Regression tests for complete format-bearing Unicode token ranges."""

from __future__ import annotations

import pytest
from test_books_pdf_format_tokens_review6 import (
    _lexicon,
    _normalize,
    _resolutions,
    _tokens,
)
from test_books_pdf_list_assembly_review5 import (
    CONFIG,
    SOURCE_SHA,
    body_line,
    chapter_page,
    contents_page,
)

from clipper.books import pdf_chapters as pdf


@pytest.mark.parametrize(
    "control",
    [
        "\u061c",
        "\u200e",
        "\u200f",
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
        "\u2066",
        "\u2067",
        "\u2068",
        "\u2069",
        "\ufeff",
    ],
)
def test_format_controls_do_not_expose_partial_words(
    control: str,
) -> None:
    original = f"selftesting{control}ground"

    assert _tokens(original) == (original,)

    lexicon = _lexicon(original)

    assert not lexicon.words
    assert not lexicon.hyphenated

    normalized, evidence, unresolved = _normalize(
        original,
        lexicon=_lexicon("testing"),
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


@pytest.mark.parametrize(
    "hyphen",
    ["-", "\u2010", "\u2011"],
)
@pytest.mark.parametrize(
    "controls",
    [
        "\u200d",
        "\u202e",
        "\u00ad",
        "\U000e0061",
        "\u200d\u202e\U000e0061",
    ],
)
def test_hyphen_followed_by_controls_protects_complete_range(
    hyphen: str,
    controls: str,
) -> None:
    original = f"selftesting{hyphen}{controls}ground"

    assert _tokens(original) == (original,)

    lexicon = _lexicon(original)

    assert not lexicon.words
    assert not lexicon.hyphenated

    normalized, evidence, unresolved = _normalize(
        original,
        lexicon=_lexicon("testing"),
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


@pytest.mark.parametrize(
    "original",
    [
        "selftesting-\u200d",
        "selftesting-\u202e ",
        "selftesting-\u200d.",
    ],
)
def test_trailing_hyphen_control_sequence_protects_left_fragment(
    original: str,
) -> None:
    normalized, evidence, unresolved = _normalize(
        original,
        lexicon=_lexicon("testing"),
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()

    lexicon = _lexicon(original)

    assert not lexicon.words
    assert not lexicon.hyphenated


def test_multiple_format_controls_do_not_create_lexical_fragments() -> None:
    original = "selftesting-\u200d\u202e\U000e0061ground"

    assert tuple(pdf._iter_complete_tokens(original)) == ((0, len(original)),)

    assert not _lexicon(original).words


def test_format_bearing_hyphenated_evidence_is_ineligible() -> None:
    lexicon = _lexicon("self-testing-\u200dground")

    assert not lexicon.words
    assert not lexicon.hyphenated

    assert (
        pdf.hyphen_splits(
            "selftesting",
            prefixes=("self",),
            lexicon=lexicon,
        )
        == ()
    )


@pytest.mark.parametrize(
    "separator",
    [
        " ",
        "\t",
        "\n",
        "\u00a0",
        "\u200b",
        "\u2028",
        "\u2029",
    ],
)
def test_genuine_word_separators_still_split_tokens(
    separator: str,
) -> None:
    original = f"selftesting{separator}ground"

    assert _tokens(original) == (
        "selftesting",
        "ground",
    )

    normalized, evidence, unresolved = _normalize(
        original,
        lexicon=_lexicon("testing"),
    )

    assert normalized == f"self-testing{separator}ground"
    assert len(evidence) == 1
    assert unresolved == set()


def test_ordinary_trailing_hyphen_retains_existing_scanner_behavior() -> None:
    assert _tokens("selftesting- ground") == (
        "selftesting",
        "ground",
    )


def test_ordinary_hyphenated_evidence_remains_eligible() -> None:
    lexicon = _lexicon("self-testing")

    assert lexicon.hyphenated == frozenset({"self-testing"})

    normalized, evidence, unresolved = _normalize(
        "Selftesting",
        lexicon=lexicon,
    )

    assert normalized == "Self-testing"
    assert len(evidence) == 1
    assert unresolved == set()


@pytest.mark.parametrize(
    "protected",
    [
        "selftesting\u202eground",
        "selftesting-\u200dground",
        "selftesting-\u202e\U000e0061ground",
    ],
)
def test_public_extraction_cannot_rewrite_protected_word_fragment(
    protected: str,
) -> None:
    pages = [
        contents_page(),
        chapter_page(
            [
                body_line(
                    "A synthetic testing sample.",
                    y=200.0,
                ),
                body_line(
                    f"A {protected} sample.",
                    y=240.0,
                ),
            ]
        ),
    ]

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=CONFIG,
        resolutions=_resolutions(),
    )

    chapter = result.chapters[0]

    assert any(block.text == f"A {protected} sample." for block in chapter.blocks)

    assert chapter.diagnostics.hyphen_resolutions == ()


@pytest.mark.parametrize(
    "protected",
    [
        "testing\u202eground",
        "testing-\u200dground",
        "self-testing-\u200dground",
    ],
)
def test_public_extraction_cannot_learn_protected_lexical_fragment(
    protected: str,
) -> None:
    pages = [
        contents_page(),
        chapter_page(
            [
                body_line(
                    f"A synthetic {protected} sample.",
                    y=200.0,
                ),
                body_line(
                    "A selftesting sample.",
                    y=240.0,
                ),
            ]
        ),
    ]

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=CONFIG,
        resolutions=_resolutions(),
    )

    chapter = result.chapters[0]

    assert any(block.text == "A selftesting sample." for block in chapter.blocks)

    assert chapter.diagnostics.hyphen_resolutions == ()
