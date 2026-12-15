"""The verdict record must refuse a push for a reason, and name the reason."""

from __future__ import annotations

import json

import pytest

from scripts.review_verdicts import REVIEWERS, Refusal, main, missing, record, require_clear

SHA = "a" * 40
OTHER = "b" * 40


def _clear_all(store):
    for reviewer in REVIEWERS:
        record(
            store, SHA, reviewer, "CLEAR", source="review thread", model="GPT-6.2", effort="High"
        )


def test_all_three_clear_permits_the_push(tmp_path):
    store = tmp_path / "verdicts.json"
    _clear_all(store)
    assert missing(store, SHA) == []
    require_clear(store, SHA)


def test_absent_reviewer_is_named_in_the_refusal(tmp_path):
    store = tmp_path / "verdicts.json"
    record(store, SHA, "chatgpt_web", "CLEAR", source="thread")
    assert missing(store, SHA) == ["open_code_review"]
    with pytest.raises(Refusal) as excinfo:
        require_clear(store, SHA)
    assert "open-code-review" in str(excinfo.value)
    assert "chatgpt_web" not in str(excinfo.value)


def test_not_clear_blocks_even_when_the_others_are_clear(tmp_path):
    store = tmp_path / "verdicts.json"
    _clear_all(store)
    record(store, SHA, "open_code_review", "NOT CLEAR", source="second round")
    assert missing(store, SHA) == ["open_code_review"]
    with pytest.raises(Refusal):
        require_clear(store, SHA)


def test_the_latest_verdict_for_a_reviewer_wins(tmp_path):
    store = tmp_path / "verdicts.json"
    record(store, SHA, "chatgpt_web", "NOT CLEAR", source="round 1")
    record(store, SHA, "chatgpt_web", "CLEAR", source="round 2")
    record(store, SHA, "open_code_review", "CLEAR", source="run")
    record(store, SHA, "open_code_review", "CLEAR", source="run")
    require_clear(store, SHA)
    record(store, SHA, "chatgpt_web", "NOT CLEAR", source="round 3 on the same SHA")
    assert missing(store, SHA) == ["chatgpt_web"]


def test_a_verdict_for_one_commit_does_not_authorise_another(tmp_path):
    store = tmp_path / "verdicts.json"
    _clear_all(store)
    assert missing(store, OTHER) == list(REVIEWERS)
    with pytest.raises(Refusal):
        require_clear(store, OTHER)


def test_abbreviated_sha_is_refused(tmp_path):
    store = tmp_path / "verdicts.json"
    with pytest.raises(Refusal) as excinfo:
        record(store, "a" * 8, "open_code_review", "CLEAR", source="run")
    assert "40-character" in str(excinfo.value)
    with pytest.raises(Refusal):
        missing(store, "a" * 8)


def test_unknown_reviewer_is_refused(tmp_path):
    store = tmp_path / "verdicts.json"
    with pytest.raises(Refusal) as excinfo:
        record(store, SHA, "a_colleague", "CLEAR", source="slack")
    assert "not one of the required reviewers" in str(excinfo.value)


def test_a_verdict_needs_a_source(tmp_path):
    store = tmp_path / "verdicts.json"
    with pytest.raises(Refusal):
        record(store, SHA, "open_code_review", "CLEAR", source="  ")


def test_history_is_kept_not_overwritten(tmp_path):
    store = tmp_path / "verdicts.json"
    record(store, SHA, "open_code_review", "NOT CLEAR", source="round 1")
    record(store, SHA, "open_code_review", "CLEAR", source="round 2")
    history = json.loads(store.read_text())[SHA]["verdicts"]["open_code_review"]
    assert [row["verdict"] for row in history] == ["NOT CLEAR", "CLEAR"]


def test_cli_check_exits_nonzero_and_names_the_missing_reviewer(tmp_path, capsys):
    store = tmp_path / "verdicts.json"
    record(store, SHA, "chatgpt_web", "CLEAR", source="thread")
    assert main(["--store", str(store), "check", "--sha", SHA]) == 1
    err = capsys.readouterr().err
    assert "open-code-review" in err
    record(store, SHA, "open_code_review", "CLEAR", source="run")
    assert main(["--store", str(store), "check", "--sha", SHA]) == 0
    assert "every required reviewer" in capsys.readouterr().out


# The four corrections of 15 December 2026. Each one is a store a person can
# write by hand, which is the store this gate has to survive.


def test_an_entry_that_claims_another_commit_is_refused(tmp_path):
    """A verdict belongs to the commit it is filed under, and the key is the lookup.

    An entry keyed by A whose own sha says B would credit A with B's verdicts:
    both gates look the entry up by the key and never read the nested field.
    """
    store = tmp_path / "verdicts.json"
    store.write_text(
        json.dumps(
            {
                SHA: {
                    "sha": OTHER,
                    "verdicts": {
                        reviewer: [
                            {
                                "phase": "pre_push",
                                "verdict": "CLEAR",
                                "source": "review thread",
                                "recorded_at": "2026-12-15T06:00:00+00:00",
                            }
                        ]
                        for reviewer in REVIEWERS
                    },
                }
            }
        )
    )
    with pytest.raises(Refusal, match="claims to be commit"):
        missing(store, SHA)


def test_a_store_key_that_is_not_a_full_sha_is_refused(tmp_path):
    store = tmp_path / "verdicts.json"
    store.write_text(json.dumps({"a1b2c3d": {"sha": "a1b2c3d", "verdicts": {}}}))
    with pytest.raises(Refusal, match="full 40-character commit SHA"):
        missing(store, SHA)


def test_an_entry_without_its_own_sha_is_refused(tmp_path):
    store = tmp_path / "verdicts.json"
    store.write_text(json.dumps({SHA: {"verdicts": {}}}))
    with pytest.raises(Refusal, match="does not carry its own full commit SHA"):
        missing(store, SHA)


def test_a_verdict_with_no_timestamp_is_refused(tmp_path):
    """A null timestamp becomes the string "None", which sorts as the freshest.

    Refused at load, so no comparison can be made against a row whose instant is
    unknown.
    """
    store = tmp_path / "verdicts.json"
    store.write_text(
        json.dumps(
            {
                SHA: {
                    "sha": SHA,
                    "verdicts": {
                        "chatgpt_web": [
                            {
                                "phase": "pre_push",
                                "verdict": "CLEAR",
                                "source": "review thread",
                                "recorded_at": None,
                            }
                        ]
                    },
                }
            }
        )
    )
    with pytest.raises(Refusal, match="recorded_at is missing"):
        missing(store, SHA)


def test_a_timestamp_with_no_offset_is_refused(tmp_path):
    store = tmp_path / "verdicts.json"
    store.write_text(
        json.dumps(
            {
                SHA: {
                    "sha": SHA,
                    "verdicts": {
                        "chatgpt_web": [
                            {
                                "phase": "pre_push",
                                "verdict": "CLEAR",
                                "source": "review thread",
                                "recorded_at": "2026-12-15T06:00:00",
                            }
                        ]
                    },
                }
            }
        )
    )
    with pytest.raises(Refusal, match="carries no UTC offset"):
        missing(store, SHA)


def test_timestamps_compare_as_instants_not_as_strings(tmp_path):
    """10:00+02:00 is 08:00 UTC, so it is not after an observation at 09:00 UTC.

    Compared as strings, "2026-12-14T10:00:00+02:00" sorts after
    "2026-12-14T09:00:00+00:00" and would clear a verdict an hour too early.
    """
    from scripts.review_verdicts import require_clear_after

    store = tmp_path / "verdicts.json"
    for reviewer in REVIEWERS:
        record(store, SHA, reviewer, "CLEAR", source="review thread", phase="post_push")
    data = json.loads(store.read_text())
    for reviewer in REVIEWERS:
        data[SHA]["verdicts"][reviewer][0]["recorded_at"] = "2026-12-14T10:00:00+02:00"
    store.write_text(json.dumps(data))
    with pytest.raises(Refusal):
        require_clear_after(store, SHA, "post_push", "2026-12-14T09:00:00+00:00")
    require_clear_after(store, SHA, "post_push", "2026-12-14T07:00:00+00:00")


def test_an_out_of_order_history_is_read_by_instant_not_by_position(tmp_path):
    """A later NOT CLEAR must not be outranked by an earlier CLEAR.

    The history is a JSON array anyone can reorder, so position is not order. A
    10:00 NOT CLEAR followed by a 09:00 CLEAR used to pass on the strength of the
    last element alone.
    """
    store = tmp_path / "verdicts.json"
    for reviewer in REVIEWERS:
        record(store, SHA, reviewer, "CLEAR", source="review thread")
    data = json.loads(store.read_text())
    for reviewer in REVIEWERS:
        data[SHA]["verdicts"][reviewer] = [
            {
                "phase": "pre_push",
                "verdict": "NOT CLEAR",
                "source": "review thread",
                "recorded_at": "2026-12-15T10:00:00+00:00",
            },
            {
                "phase": "pre_push",
                "verdict": "CLEAR",
                "source": "review thread",
                "recorded_at": "2026-12-15T09:00:00+00:00",
            },
        ]
    store.write_text(json.dumps(data))
    with pytest.raises(Refusal):
        require_clear(store, SHA)


def test_a_verdict_stamped_in_the_future_does_not_count(tmp_path):
    """A fast clock must not approve a push before the review was given."""
    from scripts.review_verdicts import require_clear_after

    store = tmp_path / "verdicts.json"
    for reviewer in REVIEWERS:
        record(store, SHA, reviewer, "CLEAR", source="review thread", phase="post_push")
    data = json.loads(store.read_text())
    for reviewer in REVIEWERS:
        data[SHA]["verdicts"][reviewer][0]["recorded_at"] = "2099-01-01T00:00:00+00:00"
    store.write_text(json.dumps(data))
    with pytest.raises(Refusal):
        require_clear_after(store, SHA, "post_push", "2026-12-15T06:00:00+00:00")


def test_absent_or_null_verdicts_is_an_empty_history_not_a_crash(tmp_path):
    """record() writes into it and both checks read from it: it must not raise
    KeyError or AttributeError."""
    store = tmp_path / "verdicts.json"
    store.write_text(json.dumps({SHA: {"sha": SHA}}))
    assert missing(store, SHA) == sorted(REVIEWERS)
    record(store, SHA, "chatgpt_web", "CLEAR", source="review thread")
    assert missing(store, SHA) == ["open_code_review"]
    store.write_text(json.dumps({SHA: {"sha": SHA, "verdicts": None}}))
    assert missing(store, SHA) == sorted(REVIEWERS)


def test_a_row_with_a_blank_source_does_not_count(tmp_path):
    store = tmp_path / "verdicts.json"
    store.write_text(
        json.dumps(
            {
                SHA: {
                    "sha": SHA,
                    "verdicts": {
                        reviewer: [
                            {
                                "phase": "pre_push",
                                "verdict": "CLEAR",
                                "source": "   ",
                                "recorded_at": "2026-12-14T06:00:00+00:00",
                            }
                        ]
                        for reviewer in REVIEWERS
                    },
                }
            }
        )
    )
    with pytest.raises(Refusal, match="no review source"):
        missing(store, SHA)
