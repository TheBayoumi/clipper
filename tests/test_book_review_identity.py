"""FP-39: a stored human review is held to its own bytes, not to a copied digest."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clipper.books import chapter_host as host  # noqa: E402


def _record(review: dict) -> tuple[dict, str]:
    body = json.dumps(review, separators=(",", ":"))
    review_id = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return (
        {
            "schema": "clipper-chapter-human-review-v1",
            "review": review,
            "review_bytes": body,
            "review_sha256": review_id,
        },
        review_id,
    )


def test_a_replaced_review_body_keeping_the_copied_digest_is_refused() -> None:
    record, review_id = _record({"reviewer": "Synthetic", "decisions": ["a"]})
    record["review"] = {"reviewer": "Synthetic", "decisions": ["b"]}
    record["review_bytes"] = json.dumps(record["review"], separators=(",", ":"))

    with pytest.raises(host.PrivateHostStop, match="do not match their identity"):
        host.verified_review_bytes(record, review_id)


def test_a_record_without_its_bytes_is_refused() -> None:
    record, review_id = _record({"reviewer": "Synthetic"})
    record.pop("review_bytes")

    with pytest.raises(host.PrivateHostStop, match="carries no review bytes"):
        host.verified_review_bytes(record, review_id)


def test_a_record_whose_parsed_review_disagrees_with_its_bytes_is_refused() -> None:
    record, review_id = _record({"reviewer": "Synthetic", "decisions": ["a"]})
    record["review"] = {"reviewer": "Synthetic", "decisions": ["b"]}

    with pytest.raises(host.PrivateHostStop, match="disagrees with its bytes"):
        host.verified_review_bytes(record, review_id)


def test_a_matching_record_is_accepted() -> None:
    record, review_id = _record({"reviewer": "Synthetic", "decisions": ["a"]})
    assert host.verified_review_bytes(record, review_id) == record["review_bytes"]


def test_an_independently_valid_replacement_review_is_refused() -> None:
    """FP-39: a valid review B cannot stand in for the review A that generated the run."""
    review_a = {"reviewer": "Synthetic", "decisions": ["a"], "brief_sha256": "b" * 64}
    record_a, identity_a = _record(review_a)
    review_b = {"reviewer": "Synthetic", "decisions": ["b"], "brief_sha256": "b" * 64}
    body_b = json.dumps(review_b, separators=(",", ":"))
    record_a["review"] = review_b
    record_a["review_bytes"] = body_b
    record_a["review_sha256"] = hashlib.sha256(body_b.encode("utf-8")).hexdigest()

    with pytest.raises(host.PrivateHostStop, match="do not match their identity"):
        host.verified_review_bytes(record_a, identity_a)
