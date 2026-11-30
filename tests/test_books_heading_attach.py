"""A heading that ends a beat attaches forward to the next beat."""

from __future__ import annotations

from typing import Any

from clipper.books import chapter_hybrid as hybrid


def _units(texts: list[str]) -> tuple[list[dict[str, Any]], list[int]]:
    return [{"text": t} for t in texts], list(range(len(texts) + 1))


def _sentences(count: int) -> list[str]:
    return [f"Item{i} number{i} stands alone." for i in range(count)]


def test_heading_moves_to_next_beat_when_size_allows() -> None:
    texts = [*_sentences(5), "Problem #2 Short title.", *_sentences(5)]
    retained, starts = _units(texts)
    slices = [(0, 6, "start"), (6, 11, "role")]
    hybrid._attach_headings_forward(slices, starts, retained)
    assert slices == [(0, 5, "start"), (5, 11, "role")]


def test_heading_merges_undersized_beat_into_previous_beat() -> None:
    texts = [*_sentences(4), *_sentences(3), "Problem #4 Short title.", *_sentences(5)]
    retained, starts = _units(texts)
    slices = [(0, 4, "start"), (4, 8, "role"), (8, 13, "role")]
    hybrid._attach_headings_forward(slices, starts, retained)
    assert slices == [(0, 7, "start"), (7, 13, "role")]


def test_heading_left_alone_when_nothing_can_absorb_it() -> None:
    texts = [*_sentences(3), "Problem #4 Short title.", *_sentences(5)]
    retained, starts = _units(texts)
    slices = [(0, 4, "start"), (4, 9, "role")]
    hybrid._attach_headings_forward(slices, starts, retained)
    assert slices == [(0, 4, "start"), (4, 9, "role")]


def test_sentences_and_tiny_slices_are_untouched() -> None:
    retained, starts = _units(_sentences(8))
    slices = [(0, 4, "start"), (4, 8, "role")]
    hybrid._attach_headings_forward(slices, starts, retained)
    assert slices == [(0, 4, "start"), (4, 8, "role")]
    single = [{"text": "Title"}, {"text": "Body sentence here."}]
    one = [(0, 1, "start"), (1, 2, "role")]
    hybrid._attach_headings_forward(one, [0, 1, 2], single)
    assert one == [(0, 1, "start"), (1, 2, "role")]


def test_parallel_openers_stay_in_one_beat() -> None:
    texts = [
        *_sentences(5),
        "Coaches often start small and win.",
        "Coaches often finish strong too.",
        *_sentences(6),
    ]
    retained, starts = _units(texts)
    slices = [(0, 6, "start"), (6, 13, "role")]
    hybrid._keep_parallel_openers_together(slices, starts, retained)
    assert slices == [(0, 5, "start"), (5, 13, "role")]
    assert hybrid._parallel_openers("Coaches often win.", "coaches often lose.")
    assert not hybrid._parallel_openers("It is so.", "It is not.")
    assert not hybrid._parallel_openers("One", "One two")


def test_parallel_openers_pushed_forward_when_pulling_would_shrink_next_beat() -> None:
    texts = [*_sentences(5), "Coaches often a.", "Coaches often b.", *_sentences(2)]
    retained, starts = _units(texts)
    slices = [(0, 6, "start"), (6, 9, "role")]
    hybrid._keep_parallel_openers_together(slices, starts, retained)
    assert slices == [(0, 5, "start"), (5, 9, "role")]
    unrelated = [(0, 6, "start"), (6, 13, "role")]
    many, many_starts = _units(_sentences(13))
    hybrid._keep_parallel_openers_together(unrelated, many_starts, many)
    assert unrelated == [(0, 6, "start"), (6, 13, "role")]
