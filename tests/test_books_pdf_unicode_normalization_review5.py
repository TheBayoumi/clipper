"""Synthetic integration tests for complete Unicode hyphen decisions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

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

ANCHOR = "pdf-chapter-0001:b0003"


def resolution_payload(
    decisions: dict[str, str],
    *,
    prefixes: Sequence[str] = ("self",),
) -> bytes:
    return json.dumps(
        {
            "schema": pdf.RESOLUTION_SCHEMA,
            "source_sha256": SOURCE_SHA,
            "prefixes": list(prefixes),
            "resolutions": decisions,
        },
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")


def reviewed(
    decisions: dict[str, str],
    *,
    prefixes: Sequence[str] = ("self",),
) -> pdf.HyphenResolutions:
    return pdf.parse_hyphen_resolutions(
        resolution_payload(
            decisions,
            prefixes=prefixes,
        ),
        source_sha256=SOURCE_SHA,
    )


def lexicon_from(*texts: str) -> pdf.HyphenLexicon:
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


def normalize(
    text: str,
    *,
    lexicon: pdf.HyphenLexicon,
    decisions: dict[str, str],
    prefixes: Sequence[str] = ("self",),
) -> tuple[
    str,
    tuple[pdf.HyphenEvidence, ...],
    set[str],
]:
    unresolved: set[str] = set()

    normalized, evidence = pdf._normalize_hyphens(
        text,
        page=2,
        anchor=ANCHOR,
        lexicon=lexicon,
        resolutions=reviewed(
            decisions,
            prefixes=prefixes,
        ),
        unresolved=unresolved,
    )

    return normalized, evidence, unresolved


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Complete lexical evidence
# ---------------------------------------------------------------------------


def test_lexicon_does_not_collect_truncated_combining_word() -> None:
    original = "selftesti\u0301ng"

    lexicon = lexicon_from(original)

    assert original in lexicon.words
    assert "selftesti" not in lexicon.words
    assert "ng" not in lexicon.words


def test_lexicon_preserves_multiple_combining_marks() -> None:
    original = "testi\u0301\u0327ng"

    lexicon = lexicon_from(original)

    assert lexicon.words == frozenset({original})


def test_lexicon_does_not_blanket_normalize_unicode() -> None:
    decomposed = "te\u0301sting"
    composed = "t\u00e9sting"

    lexicon = lexicon_from(decomposed)

    assert decomposed in lexicon.words
    assert composed not in lexicon.words


@pytest.mark.parametrize(
    "text",
    [
        "testing2",
        "testing_value",
        "2testing",
        "testing\u203fvalue",
        "testing\u0301_value",
    ],
)
def test_identifier_fragments_are_not_lexical_word_evidence(
    text: str,
) -> None:
    lexicon = lexicon_from(text)

    assert "testing" not in lexicon.words
    assert not lexicon.words
    assert not lexicon.hyphenated


@pytest.mark.parametrize(
    "text",
    [
        "self-testing2",
        "self-testing_value",
        "self-2testing",
    ],
)
def test_ineligible_hyphenated_identifiers_are_not_lexical_evidence(
    text: str,
) -> None:
    lexicon = lexicon_from(text)

    assert not lexicon.words
    assert not lexicon.hyphenated


@pytest.mark.parametrize(
    "hyphen",
    ["-", "\u2010", "\u2011"],
)
def test_observed_hyphen_spellings_keep_existing_lexical_policy(
    hyphen: str,
) -> None:
    lexicon = lexicon_from(f"self{hyphen}testing")

    assert lexicon.hyphenated == frozenset({"self-testing"})


def test_decomposed_hyphenated_word_remains_complete() -> None:
    original = "self-te\u0301sting"

    lexicon = lexicon_from(original)

    assert lexicon.hyphenated == frozenset({original})
    assert not lexicon.words


def test_leading_combining_mark_is_not_eligible_lexical_evidence() -> None:
    lexicon = lexicon_from("\u0301testing")

    assert not lexicon.words


def test_ordinary_word_lexicon_remains_unchanged() -> None:
    lexicon = lexicon_from(
        "Blue stones, WHITE flowers.",
        "Self-testing and testing.",
    )

    assert lexicon.words == frozenset(
        {
            "blue",
            "stones",
            "white",
            "flowers",
            "and",
            "testing",
        }
    )

    assert lexicon.hyphenated == frozenset({"self-testing"})


# ---------------------------------------------------------------------------
# Complete-token decision application
# ---------------------------------------------------------------------------


def test_reviewed_short_token_cannot_modify_longer_combining_word() -> None:
    original = "selftesti\u0301ng"

    lexicon = lexicon_from(
        "testi",
        "selftesti",
    )

    # The short token really is eligible. The regression must not pass
    # merely because no plausible split exists.
    assert pdf.hyphen_splits(
        "selftesti",
        prefixes=("self",),
        lexicon=lexicon,
    ) == ("self-testi",)

    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon,
        decisions={
            "selftesti": "restore_hyphen",
        },
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


def test_exact_short_token_changes_but_longer_combining_word_does_not() -> None:
    original = "selftesti selftesti\u0301ng."

    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon_from("testi"),
        decisions={
            "selftesti": "restore_hyphen",
        },
    )

    assert normalized == "self-testi selftesti\u0301ng."
    assert unresolved == set()
    assert len(evidence) == 1

    assert evidence[0].token_sha256 == sha("selftesti")
    assert evidence[0].replacement_sha256 == sha("self-testi")


def test_longer_combining_token_requires_its_own_decision() -> None:
    original = "selftesti\u0301ng"

    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon_from(
            "testi",
            "testi\u0301ng",
        ),
        decisions={
            "selftesti": "restore_hyphen",
        },
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == {original}


@pytest.mark.parametrize(
    "original",
    [
        "selftesting2",
        "selftesting_value",
        "2selftesting",
        "_selftesting",
        "selftesting\u203fvalue",
    ],
)
def test_reviewed_word_does_not_rewrite_identifier_substrings(
    original: str,
) -> None:
    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon_from("testing"),
        decisions={
            "selftesting": "restore_hyphen",
        },
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


def test_full_decomposed_token_can_be_explicitly_reviewed() -> None:
    original = "selfte\u0301sting"
    expected = "self-te\u0301sting"

    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon_from("te\u0301sting"),
        decisions={
            original: "restore_hyphen",
        },
    )

    assert normalized == expected
    assert unresolved == set()

    assert evidence == (
        pdf.HyphenEvidence(
            page=2,
            anchor=ANCHOR,
            token_sha256=sha(original),
            replacement_sha256=sha(expected),
            decision="restore_hyphen",
        ),
    )

    assert normalized.replace("-", "", 1) == original
    assert "\u00e9" not in normalized


def test_full_combining_token_keep_joined_preserves_original() -> None:
    original = "selfte\u0301sting"

    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon_from("te\u0301sting"),
        decisions={
            original: "keep_joined",
        },
    )

    assert normalized == original
    assert unresolved == set()

    assert evidence == (
        pdf.HyphenEvidence(
            page=2,
            anchor=ANCHOR,
            token_sha256=sha(original),
            replacement_sha256=sha(original),
            decision="keep_joined",
        ),
    )


def test_canonically_equivalent_decision_is_not_silently_reused() -> None:
    decomposed = "selfte\u0301sting"
    composed = "selft\u00e9sting"

    normalized, evidence, unresolved = normalize(
        decomposed,
        lexicon=lexicon_from("te\u0301sting"),
        decisions={
            composed: "restore_hyphen",
        },
    )

    assert normalized == decomposed
    assert evidence == ()
    assert unresolved == {decomposed}


def test_split_cannot_separate_combining_mark_from_prefix() -> None:
    original = "self\u0301testing"

    # Even a directly constructed lexical fixture containing the
    # unattached remainder cannot authorize an invalid boundary.
    lexicon = pdf.HyphenLexicon(
        words=frozenset({"\u0301testing"}),
        hyphenated=frozenset({"self-\u0301testing"}),
    )

    assert (
        pdf.hyphen_splits(
            original,
            prefixes=("self",),
            lexicon=lexicon,
        )
        == ()
    )

    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon,
        decisions={
            original: "restore_hyphen",
        },
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("selftesting", "self-testing"),
        ("Selftesting", "Self-testing"),
        ("SELFTESTING", "SELF-TESTING"),
    ],
)
def test_clean_case_variants_keep_existing_restore_behavior(
    original: str,
    expected: str,
) -> None:
    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon_from("testing"),
        decisions={
            "selftesting": "restore_hyphen",
        },
    )

    assert normalized == expected
    assert unresolved == set()
    assert len(evidence) == 1


def test_existing_hyphens_are_never_restored_again() -> None:
    original = "self-testing self\u2010testing self\u2011testing"

    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon_from("testing"),
        decisions={
            "selftesting": "restore_hyphen",
        },
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


def test_unrelated_combining_words_are_preserved() -> None:
    original = "Blue cafe\u0301 stones."

    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon_from("testing"),
        decisions={},
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


def test_non_token_text_is_preserved_exactly() -> None:
    original = "\t(selftesting),  blue\u2014stones.\n"

    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon_from("testing"),
        decisions={
            "selftesting": "restore_hyphen",
        },
    )

    assert normalized == "\t(self-testing),  blue\u2014stones.\n"
    assert unresolved == set()
    assert len(evidence) == 1


@pytest.mark.parametrize(
    "original",
    ["", ".,!?\n", "\t  "],
)
def test_text_without_tokens_is_unchanged(
    original: str,
) -> None:
    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon_from("testing"),
        decisions={},
    )

    assert normalized == original
    assert evidence == ()
    assert unresolved == set()


# ---------------------------------------------------------------------------
# Casefold mapping and ambiguity protection
# ---------------------------------------------------------------------------


def test_casefold_expansion_cannot_authorize_restoration() -> None:
    original = "selfgro\u00df"

    lexicon = lexicon_from("gross")

    assert pdf.hyphen_splits(
        original,
        prefixes=("self",),
        lexicon=lexicon,
    ) == ("self-gross",)

    with pytest.raises(
        pdf.ExtractionError,
        match=r"ambiguous character mapping",
    ) as captured:
        normalize(
            original,
            lexicon=lexicon,
            decisions={
                "selfgross": "restore_hyphen",
            },
        )

    assert original not in str(captured.value)


def test_dotted_capital_i_casefold_expansion_cannot_restore() -> None:
    original = "self\u0130nternational"

    folded = original.casefold()
    remainder = folded[len("self") :]

    with pytest.raises(
        pdf.ExtractionError,
        match=r"ambiguous character mapping",
    ):
        normalize(
            original,
            lexicon=lexicon_from(remainder),
            decisions={
                folded: "restore_hyphen",
            },
        )


def test_nonmutating_keep_joined_retains_existing_casefold_behavior() -> None:
    original = "selfgro\u00df"

    normalized, evidence, unresolved = normalize(
        original,
        lexicon=lexicon_from("gross"),
        decisions={
            "selfgross": "keep_joined",
        },
    )

    assert normalized == original
    assert unresolved == set()
    assert len(evidence) == 1

    assert evidence[0].token_sha256 == sha(original)
    assert evidence[0].replacement_sha256 == sha(original)


def test_multiple_plausible_splits_remain_fatal() -> None:
    original = "restarting"

    lexicon = lexicon_from(
        "starting",
        "arting",
    )

    assert pdf.hyphen_splits(
        original,
        prefixes=("re", "rest"),
        lexicon=lexicon,
    ) == (
        "re-starting",
        "rest-arting",
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"multiple plausible hyphen splits",
    ) as captured:
        normalize(
            original,
            lexicon=lexicon,
            prefixes=("re", "rest"),
            decisions={
                original: "restore_hyphen",
            },
        )

    assert original not in str(captured.value)
    assert sha(original) in str(captured.value)


def test_missing_ascii_decision_preserves_existing_unresolved_contract() -> None:
    normalized, evidence, unresolved = normalize(
        "Selftesting",
        lexicon=lexicon_from("testing"),
        decisions={},
    )

    assert normalized == "Selftesting"
    assert evidence == ()
    assert unresolved == {"selftesting"}


def test_observed_hyphenated_form_alone_can_support_restoration() -> None:
    normalized, evidence, unresolved = normalize(
        "selftesting",
        lexicon=lexicon_from("self-testing"),
        decisions={
            "selftesting": "restore_hyphen",
        },
    )

    assert normalized == "self-testing"
    assert unresolved == set()
    assert len(evidence) == 1


def test_parser_accepts_complete_decomposed_resolution_key() -> None:
    word = "selfte\u0301sting"

    resolutions = reviewed(
        {
            word: "restore_hyphen",
        }
    )

    assert resolutions.resolutions == ((word, "restore_hyphen"),)


def test_parser_retains_distinct_unicode_spellings() -> None:
    decomposed = "selfte\u0301sting"
    composed = "selft\u00e9sting"

    resolutions = reviewed(
        {
            decomposed: "restore_hyphen",
            composed: "keep_joined",
        }
    )

    assert dict(resolutions.resolutions) == {
        decomposed: "restore_hyphen",
        composed: "keep_joined",
    }


def test_composed_and_decomposed_keys_have_distinct_fingerprints() -> None:
    decomposed = reviewed(
        {
            "selfte\u0301sting": "restore_hyphen",
        }
    )

    composed = reviewed(
        {
            "selft\u00e9sting": "restore_hyphen",
        }
    )

    assert decomposed.fingerprint != composed.fingerprint


@pytest.mark.parametrize(
    "token",
    [
        "",
        "selftesting2",
        "selftesting_value",
        "self-testing",
        "Selftesting",
        "\u0301selftesting",
        "testing",
        "self" + "a" * 125,
    ],
)
def test_parser_rejects_invalid_complete_resolution_keys(
    token: str,
) -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"invalid reviewed hyphen token",
    ):
        reviewed(
            {
                token: "restore_hyphen",
            }
        )


def test_parser_rejects_non_casefolded_expansion_key() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"invalid reviewed hyphen token",
    ):
        reviewed(
            {
                "selfgro\u00df": "restore_hyphen",
            }
        )


def test_ascii_resolution_contract_remains_unchanged() -> None:
    actual = reviewed(
        {
            "selftesting": "restore_hyphen",
            "selftraining": "keep_joined",
        }
    )

    expected = pdf.HyphenResolutions(
        SOURCE_SHA,
        ("self",),
        (
            ("selftesting", "restore_hyphen"),
            ("selftraining", "keep_joined"),
        ),
    )

    assert actual == expected
    assert actual.fingerprint == expected.fingerprint


def test_resolution_source_binding_remains_mandatory() -> None:
    raw = resolution_payload(
        {
            "selfte\u0301sting": "restore_hyphen",
        }
    )

    with pytest.raises(
        pdf.ExtractionError,
        match=r"source binding mismatch",
    ):
        pdf.parse_hyphen_resolutions(
            raw,
            source_sha256="b" * 64,
        )


def test_invalid_review_decision_remains_rejected() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"invalid reviewed hyphen decision",
    ):
        reviewed(
            {
                "selfte\u0301sting": "delete_hyphen",
            }
        )


def test_duplicate_prefixes_remain_rejected() -> None:
    with pytest.raises(
        pdf.ExtractionError,
        match=r"invalid reviewed hyphen prefixes",
    ):
        reviewed(
            {},
            prefixes=("self", "self"),
        )


def test_chapter_extraction_does_not_restore_partial_combining_token() -> None:
    pages = [
        contents_page(),
        chapter_page(
            [
                body_line(
                    "A synthetic testi sample.",
                    y=200.0,
                ),
                body_line(
                    "A selftesti\u0301ng sample.",
                    y=240.0,
                ),
            ]
        ),
    ]

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=CONFIG,
        resolutions=reviewed(
            {
                "selftesti": "restore_hyphen",
            }
        ),
    )

    chapter = result.chapters[0]

    assert any(block.text == "A selftesti\u0301ng sample." for block in chapter.blocks)

    assert chapter.diagnostics.hyphen_resolutions == ()


def test_chapter_extraction_requires_complete_combining_decision() -> None:
    original = "selftesti\u0301ng"

    pages = [
        contents_page(),
        chapter_page(
            [
                body_line(
                    "A synthetic testi\u0301ng sample.",
                    y=200.0,
                ),
                body_line(
                    f"A {original} sample.",
                    y=240.0,
                ),
            ]
        ),
    ]

    with pytest.raises(
        pdf.UnresolvedHyphenError,
    ) as captured:
        pdf.extract_chapters(
            pages,
            source_sha256=SOURCE_SHA,
            config=CONFIG,
            resolutions=reviewed(
                {
                    "selftesti": "restore_hyphen",
                }
            ),
        )

    assert captured.value.candidates == (original,)
    assert original not in str(captured.value)
    assert "count=1" in str(captured.value)


def test_chapter_extraction_records_complete_token_repair_evidence() -> None:
    original = "selftesti\u0301ng"
    expected = "self-testi\u0301ng"

    pages = [
        contents_page(),
        chapter_page(
            [
                body_line(
                    "A synthetic testi\u0301ng sample.",
                    y=200.0,
                ),
                body_line(
                    f"A {original} sample.",
                    y=240.0,
                ),
            ]
        ),
    ]

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=CONFIG,
        resolutions=reviewed(
            {
                original: "restore_hyphen",
            }
        ),
    )

    chapter = result.chapters[0]

    repaired = next(block for block in chapter.blocks if block.text == f"A {expected} sample.")

    assert chapter.diagnostics.hyphen_resolutions == (
        pdf.HyphenEvidence(
            page=2,
            anchor=repaired.anchor,
            token_sha256=sha(original),
            replacement_sha256=sha(expected),
            decision="restore_hyphen",
        ),
    )


def test_chapter_diagnostics_do_not_expose_combining_token_text() -> None:
    original = "selftesti\u0301ng"

    pages = [
        contents_page(),
        chapter_page(
            [
                body_line(
                    "A synthetic testi\u0301ng sample.",
                    y=200.0,
                ),
                body_line(
                    f"A {original} sample.",
                    y=240.0,
                ),
            ]
        ),
    ]

    result = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=CONFIG,
        resolutions=reviewed(
            {
                original: "restore_hyphen",
            }
        ),
    )

    serialized = json.dumps(
        result.diagnostics(),
        ensure_ascii=False,
        sort_keys=True,
    )

    assert original not in serialized
    assert "self-testi\u0301ng" not in serialized
    assert sha(original) in serialized
