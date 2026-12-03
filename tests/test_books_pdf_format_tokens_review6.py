"""Regression tests for format characters embedded in complete PDF tokens."""

from __future__ import annotations

import pytest
from test_books_pdf_list_assembly_review5 import (
    CONFIG,
    SOURCE_SHA,
    body_line,
    chapter_page,
    contents_page,
    raw_page,
)

from clipper.books import pdf_chapters as pdf

FORMAT_CHARACTERS = (
    pytest.param("\u00ad", id="soft-hyphen"),
    pytest.param("\u200c", id="zero-width-non-joiner"),
    pytest.param("\u200d", id="zero-width-joiner"),
    pytest.param("\u2060", id="word-joiner"),
    pytest.param("\U000e0001", id="language-tag"),
    pytest.param("\U000e0002", id="tag-range-unassigned"),
    pytest.param("\U000e0061", id="tag-lowercase-a"),
    pytest.param("\U000e007f", id="cancel-tag"),
)

ANCHOR = "pdf-chapter-0001:b0003"


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(text[start:end] for start, end in pdf._iter_complete_tokens(text))


def _lexicon(*texts: str) -> pdf.HyphenLexicon:
    pages = pdf.normalize_pages(
        [
            raw_page(
                [
                    body_line(
                        text,
                        y=70.0 + 20.0 * index,
                    )
                    for index, text in enumerate(texts)
                ]
            )
        ]
    )

    return pdf.build_lexicon(pages)


def _resolutions() -> pdf.HyphenResolutions:
    return pdf.HyphenResolutions(
        SOURCE_SHA,
        ("self",),
        (("selftesting", "restore_hyphen"),),
    )


def _normalize(
    text: str,
    *,
    lexicon: pdf.HyphenLexicon,
) -> tuple[str, tuple[pdf.HyphenEvidence, ...], set[str]]:
    unresolved: set[str] = set()

    normalized, evidence = pdf._normalize_hyphens(
        text,
        page=2,
        anchor=ANCHOR,
        lexicon=lexicon,
        resolutions=_resolutions(),
        unresolved=unresolved,
    )

    return normalized, evidence, unresolved


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_embedded_format_character_does_not_split_token(
    format_character: str,
) -> None:
    original = f"selftesting{format_character}ground"

    assert _tokens(original) == (original,)

    assert tuple(pdf._iter_complete_tokens(original)) == ((0, len(original)),)


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_format_character_is_not_a_lexical_token_character(
    format_character: str,
) -> None:
    assert pdf._is_embedded_token_format(format_character)
    assert not pdf._is_token_character(format_character)

    assert not pdf._is_letter_token(f"selftesting{format_character}ground")


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_scanner_preserves_original_offsets_and_surrounding_tokens(
    format_character: str,
) -> None:
    embedded = f"selftesting{format_character}ground"
    original = f"Blue ({embedded}), stones."

    assert _tokens(original) == (
        "Blue",
        embedded,
        "stones",
    )

    ranges = tuple(pdf._iter_complete_tokens(original))

    assert ranges[1] == (
        len("Blue ("),
        len("Blue (") + len(embedded),
    )


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_format_bearing_token_cannot_supply_lexical_fragments(
    format_character: str,
) -> None:
    original = f"selftesting{format_character}ground"

    lexicon = _lexicon(original)

    assert not lexicon.words
    assert not lexicon.hyphenated

    assert "selftesting" not in lexicon.words
    assert "ground" not in lexicon.words


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_format_bearing_remainder_cannot_supply_split_evidence(
    format_character: str,
) -> None:
    lexicon = _lexicon(f"testing{format_character}ground")

    assert "testing" not in lexicon.words

    assert (
        pdf.hyphen_splits(
            "selftesting",
            prefixes=("self",),
            lexicon=lexicon,
        )
        == ()
    )


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_format_bearing_compound_cannot_supply_hyphenated_evidence(
    format_character: str,
) -> None:
    original = f"self-testing{format_character}ground"

    lexicon = _lexicon(original)

    assert not lexicon.words
    assert not lexicon.hyphenated

    assert "self-testing" not in lexicon.hyphenated

    assert (
        pdf.hyphen_splits(
            "selftesting",
            prefixes=("self",),
            lexicon=lexicon,
        )
        == ()
    )


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_reviewed_short_decision_cannot_modify_format_bearing_token(
    format_character: str,
) -> None:
    original = f"selftesting{format_character}ground"

    lexicon = _lexicon("testing")

    # Establish that the ordinary reviewed token is actually eligible.
    assert pdf.hyphen_splits(
        "selftesting",
        prefixes=("self",),
        lexicon=lexicon,
    ) == ("self-testing",)

    # The format-bearing token itself is never an eligible candidate.
    assert (
        pdf.hyphen_splits(
            original,
            prefixes=("self",),
            lexicon=lexicon,
        )
        == ()
    )

    normalized, evidence, unresolved = _normalize(
        original,
        lexicon=lexicon,
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_exact_reviewed_token_can_change_beside_protected_token(
    format_character: str,
) -> None:
    protected = f"selftesting{format_character}ground"

    original = f"selftesting, {protected}."

    normalized, evidence, unresolved = _normalize(
        original,
        lexicon=_lexicon("testing"),
    )

    assert normalized == f"self-testing, {protected}."
    assert len(evidence) == 1
    assert evidence[0].decision == "restore_hyphen"
    assert unresolved == set()


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_leading_format_character_cannot_expose_eligible_suffix(
    format_character: str,
) -> None:
    original = f"{format_character}selftesting"

    assert _tokens(original) == (original,)

    normalized, evidence, unresolved = _normalize(
        original,
        lexicon=_lexicon("testing"),
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_trailing_format_character_cannot_expose_eligible_prefix(
    format_character: str,
) -> None:
    original = f"selftesting{format_character}"

    assert _tokens(original) == (original,)

    normalized, evidence, unresolved = _normalize(
        original,
        lexicon=_lexicon("testing"),
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_format_character_does_not_authorize_hyphen_continuation(
    format_character: str,
) -> None:
    original = f"selftesting-{format_character}ground"

    # The format-bearing sequence is not a legitimate compound,
    # but it must be scanned as one protected range.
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


@pytest.mark.parametrize("hyphen", ["-", "\u2010", "\u2011"])
def test_join_control_after_any_supported_hyphen_is_not_continuation(
    hyphen: str,
) -> None:
    original = f"selftesting{hyphen}\u200dground"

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


def test_multiple_embedded_format_characters_remain_in_one_range() -> None:
    original = "selftesting\u00ad\u200c\u200d\u2060\U000e0061ground"

    assert _tokens(original) == (original,)

    normalized, evidence, unresolved = _normalize(
        original,
        lexicon=_lexicon("testing"),
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


def test_format_only_range_cannot_supply_lexical_evidence() -> None:
    original = "\u00ad\u200d\U000e0061"

    assert _tokens(original) == (original,)

    lexicon = _lexicon(original)

    assert not lexicon.words
    assert not lexicon.hyphenated


@pytest.mark.parametrize(
    "character",
    ["\U000e0000", "\U000e0080"],
)
def test_characters_outside_requested_tag_range_are_not_extended(
    character: str,
) -> None:
    assert not pdf._is_embedded_token_format(character)

    assert _tokens(f"blue{character}stones") == (
        "blue",
        "stones",
    )


# Positive controls for the existing token and lexical contracts.


def test_ordinary_tokens_preserve_existing_scanner_behavior() -> None:
    original = "Blue stones, selftesting and self-testing."

    assert _tokens(original) == (
        "Blue",
        "stones",
        "selftesting",
        "and",
        "self-testing",
    )


def test_combining_marks_preserve_existing_scanner_behavior() -> None:
    original = "selfte\u0301sting"

    assert _tokens(original) == (original,)
    assert pdf._is_letter_token(original)


def test_numeric_and_connector_tokens_preserve_existing_boundaries() -> None:
    assert _tokens("selftesting2 selftesting_value") == (
        "selftesting2",
        "selftesting_value",
    )


@pytest.mark.parametrize("hyphen", ["-", "\u2010", "\u2011"])
def test_ordinary_hyphenated_words_remain_complete(
    hyphen: str,
) -> None:
    original = f"self{hyphen}testing"

    assert _tokens(original) == (original,)

    lexicon = _lexicon(original)

    assert lexicon.hyphenated == frozenset({"self-testing"})


def test_ordinary_lexical_evidence_still_supports_restoration() -> None:
    normalized, evidence, unresolved = _normalize(
        "Selftesting",
        lexicon=_lexicon("testing"),
    )

    assert normalized == "Self-testing"
    assert len(evidence) == 1
    assert unresolved == set()


def test_observed_hyphenated_evidence_still_supports_restoration() -> None:
    normalized, evidence, unresolved = _normalize(
        "selftesting",
        lexicon=_lexicon("self-testing"),
    )

    assert normalized == "self-testing"
    assert len(evidence) == 1
    assert unresolved == set()


def test_existing_hyphenated_text_is_not_rewritten() -> None:
    original = "self-testing self\u2010testing self\u2011testing"

    normalized, evidence, unresolved = _normalize(
        original,
        lexicon=_lexicon("testing"),
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


# Public extraction regressions.


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_public_extraction_does_not_restore_partial_format_token(
    format_character: str,
) -> None:
    protected = f"selftesting{format_character}ground"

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


@pytest.mark.parametrize("format_character", FORMAT_CHARACTERS)
def test_public_extraction_does_not_learn_format_delimited_fragment(
    format_character: str,
) -> None:
    protected = f"testing{format_character}ground"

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


def test_public_extraction_preserves_ordinary_reviewed_restoration() -> None:
    pages = [
        contents_page(),
        chapter_page(
            [
                body_line(
                    "A synthetic testing sample.",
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

    assert any(block.text == "A self-testing sample." for block in chapter.blocks)

    assert len(chapter.diagnostics.hyphen_resolutions) == 1
