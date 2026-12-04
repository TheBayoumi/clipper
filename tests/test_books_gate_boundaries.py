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


def test_gpt1_21_retention_boundary() -> None:
    def span(sid: str) -> dict[str, object]:
        return {"id": sid, "start": 0, "end": 10, "role": "ASSERTION"}

    def run(kept_length: int, expected_share: float) -> list[dict[str, object]]:
        texts = ["x" * kept_length] * 2 + ["x" * 150] * 5 + ["x" * (250 - 2 * kept_length)]
        units = [
            {
                "source_id": f"u{i}",
                "kind": "CANONICAL_WORK_UNIT",
                "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
            for i, text in enumerate(texts, 1)
        ]
        ledger = hybrid.freeze(units, [], [unit["source_id"] for unit in units], {"chapter": 1})
        ids = ["s0001", "s0002"]
        assert len(hybrid.audit_windows(ledger)) == 1
        total_chars = sum(len(entry["text"].strip()) for entry in ledger["entries"])
        kept_chars = sum(
            len(entry["text"].strip()) for entry in ledger["entries"] if entry["id"] in ids
        )
        assert total_chars == 1000
        assert kept_chars / total_chars == expected_share
        resp = {
            "argument": "a",
            "amendments": [],
            "resolutions": [],
            "beats": [
                {
                    "beat_id": f"beat-{i:03d}",
                    "spans": [span(s)],
                    "meaning": "m",
                    "qualification": "",
                    "causal_link": "c",
                    "essential": True,
                }
                for i, s in enumerate(ids, 1)
            ],
        }
        arg = {"hypothesis": "h", "questions": [], "source_links": [span("s0001")]}
        return hybrid.reconcile(resp, ledger, arg, _keep_only(ledger, set(ids)))["beats"]

    with pytest.raises(hybrid.HybridStop, match="omits nearly all source text"):
        run(20, 0.04)
    assert len(run(30, 0.06)) == 2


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
