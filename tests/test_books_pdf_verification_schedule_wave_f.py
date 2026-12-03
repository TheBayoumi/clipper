"""Regression tests for aggregate verification failure scheduling."""

from __future__ import annotations

from copy import deepcopy

import pytest
from test_books_pdf_page_verification_wave_d import (
    PRIMARY_VERSION,
    SECONDARY_VERSION,
    _page,
)
from test_books_pdf_verification_scope_wave_d import _fixture
from test_books_pdf_warning_verification_wave_d import (
    RAW,
    SOURCE_SHA,
    _install_primary,
)

from clipper.books import pdf_chapters as pdf
from clipper.books import pdf_page_verification as verification


@pytest.mark.parametrize(
    "failure",
    ["determinism", "hygiene", "secondary"],
)
def test_page_verification_executes_independent_read_after_primary_failure(
    failure: str,
) -> None:
    original = "All-American blue stones."

    primary = _page(original if failure != "hygiene" else "All-American blue\u202estones.")

    repeated = deepcopy(primary)

    if failure == "determinism":
        repeated["width"] = 601.0

    calls: list[bool] = []

    def independent() -> verification.SecondaryWords:
        calls.append(True)

        if failure == "secondary":
            raise verification.VerificationFailure(verification.ERROR)

        return verification.SecondaryWords(
            version=SECONDARY_VERSION,
            words=verification.word_sequence(original),
        )

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.verify_page(
            page=1,
            source_sha256=SOURCE_SHA,
            primary=primary,
            repeated=repeated,
            normalized_text=original,
            primary_version=PRIMARY_VERSION,
            secondary=independent,
        )

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None

    assert calls == [True]


@pytest.mark.parametrize("failure_page", [3, 5])
@pytest.mark.parametrize(
    "failure",
    [
        "determinism",
        "hygiene",
        "independent_disagreement",
        "independent_exception",
    ],
)
def test_required_schedule_is_independent_of_failure_position(
    failure_page: int,
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, evidence = _fixture()

    primary_pages = list(deepcopy(pages))

    if failure == "hygiene":
        blocks = primary_pages[failure_page - 1]["blocks"]
        blocks[0]["lines"][0]["spans"][0]["text"] = "Synthetic\u202e protected text."

    repeated = list(deepcopy(primary_pages))

    if failure == "determinism":
        repeated[failure_page - 1]["width"] = 601.0

    normalized = pdf.normalize_pages(primary_pages)

    warned = (3, 5)

    # Direct executor instrumentation must return the changed repeat
    # on pass two, not acquisition's third overall native pass.
    primary_calls: list[int] = []

    def native(
        raw: bytes,
        *,
        expected_pages: int,
    ) -> tuple[tuple[pdf.PageDict, ...], tuple[int, ...]]:
        assert raw == RAW
        assert expected_pages == len(primary_pages)

        primary_calls.append(len(primary_calls) + 1)

        selected = primary_pages if len(primary_calls) == 1 else repeated

        return tuple(deepcopy(selected)), warned

    # Establish the normal engine-version fixture without replacing
    # the actual verification executor.
    _install_primary(
        monkeypatch,
        primary_pages,
        warned_pages=warned,
    )

    from clipper.books import pdf_acquisition

    monkeypatch.setattr(
        pdf_acquisition,
        "_page_dictionaries_with_diagnostics",
        native,
    )

    calls: list[int] = []

    def independent(
        raw: bytes,
        *,
        page: int,
        expected_pages: int,
    ) -> verification.SecondaryWords:
        assert raw == RAW
        assert expected_pages == len(primary_pages)

        calls.append(page)

        if page == failure_page:
            if failure == "independent_exception":
                raise UnicodeDecodeError(
                    "utf-8",
                    b"synthetic-private-payload\xff",
                    0,
                    1,
                    "synthetic private failure",
                )

            if failure == "independent_disagreement":
                return verification.SecondaryWords(
                    version=SECONDARY_VERSION,
                    words=verification.word_sequence("Synthetic different words."),
                )

        return verification.SecondaryWords(
            version=SECONDARY_VERSION,
            words=verification.word_sequence(verification.raw_page_text(pages[page - 1])),
        )

    monkeypatch.setattr(
        verification,
        "read_secondary_words",
        independent,
    )

    provider = pdf.PageVerificationProvider(
        raw=RAW,
        expected_pages=len(primary_pages),
        source_sha256=SOURCE_SHA,
        initial_warnings=warned,
    )

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf._verify_structural_pages(
            evidence,
            page_dicts=primary_pages,
            pages=normalized,
            source_sha256=SOURCE_SHA,
            warned_pages=warned,
            provider=provider,
        )

    assert str(excinfo.value) == verification.ERROR
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None

    assert primary_calls == [1, 2]
    assert calls == [3, 5]

    # No partial successful inventory may escape.
    assert evidence.warned_page_verifications == ()
