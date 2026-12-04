import dataclasses
import hashlib

import pytest
from test_books_chapter_hybrid import _keep_only

from clipper.books import chapter_hybrid as hybrid
from clipper.books import model_profile


def _links(n_units: list[int], roles: list[str]) -> list[dict[str, object]]:
    return [
        {"id": f"s{u:04d}", "start": 0, "end": 3, "role": r}
        for u, r in zip(n_units, roles, strict=True)
    ]


def _accepts(links: list[dict[str, object]]) -> bool:
    try:
        hybrid.reject_degenerate_links(links, "source_links")
    except hybrid.HybridStop:
        return False
    return True


R = ["ASSERTION", "AUTHOR_EXAMPLE", "COUNTEREXAMPLE", "QUALIFICATION"]


def test_gpt1_20_degeneracy_boundaries() -> None:
    # count boundary: 5 homogeneous accepted, 6 rejected (MIN_LINKS=6)
    assert _accepts(_links([2, 3, 4, 5, 6], ["ASSERTION"] * 5))
    assert not _accepts(_links([2, 3, 4, 5, 6, 7], ["ASSERTION"] * 6))
    # unit share: 3 of 6 = 50% accepted, 4 of 6 rejected
    assert _accepts(_links([2, 2, 2, 3, 4, 5], [R[i % 4] for i in range(6)]))
    assert not _accepts(_links([2, 2, 2, 2, 3, 4], [R[i % 4] for i in range(6)]))
    # role share: 8 of 10 = 80% accepted, 9 of 10 rejected
    assert _accepts(_links(list(range(2, 12)), ["ASSERTION"] * 8 + ["COUNTEREXAMPLE"] * 2))
    assert not _accepts(_links(list(range(2, 12)), ["ASSERTION"] * 9 + ["COUNTEREXAMPLE"]))


@pytest.mark.parametrize(
    ("unit_chars", "cited_chars", "total_chars", "expected_cited"),
    [(500, 24, 1000, 49), (500, 25, 1000, 51), (1000, 3, 2000, 6)],
)
def test_gpt1_21_retention_boundary(
    unit_chars: int, cited_chars: int, total_chars: int, expected_cited: int
) -> None:
    text = "x" * unit_chars
    units = [
        {
            "source_id": f"u{i}",
            "kind": "CANONICAL_WORK_UNIT",
            "text": text,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        for i in (1, 2)
    ]
    ledger = hybrid.freeze(units, [], [unit["source_id"] for unit in units], {"chapter": 1})
    assert len(hybrid.audit_windows(ledger)) == 1
    assert sum(len(entry["text"]) for entry in ledger["entries"]) == total_chars

    def span(sid: str, start: int, end: int) -> dict[str, str | int]:
        return {"id": sid, "start": start, "end": end, "role": "ASSERTION"}

    # Overlap on the first unit must contribute only once.
    first = [span("s0001", 0, cited_chars)]
    if cited_chars > 3:
        first.append(span("s0001", 1, cited_chars + 1))
    second = [span("s0002", 0, cited_chars)]
    assert (
        sum(
            len(set().union(*(range(int(s["start"]), int(s["end"])) for s in spans)))
            for spans in (first, second)
        )
        == expected_cited
    )
    response = {
        "argument": "a",
        "amendments": [],
        "resolutions": [],
        "beats": [
            {
                "beat_id": f"beat-{i:03d}",
                "spans": spans,
                "meaning": "m",
                "qualification": "",
                "causal_link": "c",
                "essential": True,
            }
            for i, spans in enumerate((first, second), 1)
        ],
    }
    arg = {"hypothesis": "h", "questions": [], "source_links": [first[0]]}
    audits = _keep_only(ledger, {"s0001", "s0002"})

    assert hybrid.MIN_KEPT_SHARE == 0.05
    if expected_cited / total_chars < 0.05:
        with pytest.raises(hybrid.HybridStop, match="omits nearly all source text"):
            hybrid.reconcile(response, ledger, arg, audits)
    else:
        assert len(hybrid.reconcile(response, ledger, arg, audits)["beats"]) == 2


def test_gpt1_22_nested_profile_mutation_cannot_change_fingerprint() -> None:
    base = model_profile.QWEN3_1_7B
    profile = dataclasses.replace(
        base, generation_settings={**base.sampling, "bad_words_ids": [[1, 2]]}
    )
    before = profile.fingerprint
    with pytest.raises((AttributeError, TypeError)):
        profile.generation_settings["bad_words_ids"][0].append(11)
    profile.sampling["bad_words_ids"][0].append(11)  # a returned copy only
    assert profile.fingerprint == before
    assert profile.sampling["bad_words_ids"] == [[1, 2]]
