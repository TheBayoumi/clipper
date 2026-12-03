"""Regression tests for the four stage-logic fixes.

Per-stage thinking, the capped audit output budget, the tightened audit reply contract and
the recovery snapshot that keeps finished windows when a container dies.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from clipper.books import chapter, model_profile, private_phase
from clipper.books import chapter_hybrid as hybrid

THINKING_PROFILE = "qwen3.6-35b-a3b-fp8-thinking-constrained-audit"


def _units(count: int = 3) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str]]:
    units: list[dict[str, object]] = []
    for index in range(count):
        text = f"Unit {index}: an example and an assertion about choices."
        units.append(
            {
                "source_id": f"unit-parent-{index:04d}",
                "kind": "CANONICAL_WORK_UNIT",
                "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "unit_fingerprint": "f" * 64,
                "anchor": "section-0",
                "origin": "source",
                "review_status": "unreviewed",
                "research_link_status": "none",
                "section_id": "s-0",
                "source_path": "section-0.html",
                "original_parent_ordinal": index,
            }
        )
    return units, [], [str(unit["source_id"]) for unit in units]


def _ledger(count: int = 3) -> dict[str, object]:
    units, gaps, ordered = _units(count)
    return hybrid.freeze(units, gaps, ordered, {"chapter": 1, "parent": "a" * 64})


def _reply(window: dict[str, object]) -> dict[str, object]:
    decisions = [
        {
            "id": sid,
            "decision": "keep",
            "reason": "Original argument stated directly in this unit",
            "evidence": [{"id": sid, "role": "ASSERTION"}],
        }
        for sid in window["core_ids"]
    ]
    return {
        "audit_id": window["audit_id"],
        "core_ids": window["core_ids"],
        "decisions": decisions,
        "disagreements": [],
    }


def _request(stage: str, window: dict[str, object]) -> dict[str, object]:
    request, _key, _count = hybrid.request(
        stage,
        {"window": window},
        output_tokens=2048,
        token_count=lambda _messages: 100,
        producer_identity={"test": True},
    )
    return request


def test_thinking_profile_runs_the_local_audit_without_thinking() -> None:
    profile = model_profile.get(THINKING_PROFILE)
    assert profile.thinking_for("argument") is True
    assert profile.thinking_for("reconcile") is True
    assert profile.thinking_for("audit") is False
    assert profile.template_kwargs_for("audit")["enable_thinking"] is False
    assert profile.template_kwargs_for("argument")["enable_thinking"] is True
    # The audit-only constraint leaves the reconcile prompt and validation unchanged.
    assert profile.constrain_audit_json is False
    assert profile.audit_json_constrained is True


def test_audit_request_carries_stage_thinking_and_shape_constraint() -> None:
    (window,) = hybrid.audit_windows(_ledger(2))
    with model_profile.use(THINKING_PROFILE):
        audit = _request("audit", window)
        argument = _request("argument", window)
        assert audit["thinking"] is False
        assert audit["audit_json_schema"] == hybrid.audit_reply_schema(window)
        assert argument["thinking"] is True
        assert "audit_json_schema" not in argument
        assert hybrid.audit_is_constrained() is True
    with model_profile.use(model_profile.DEFAULT_PROFILE):
        plain = _request("audit", window)
        assert plain["thinking"] is False
        assert "audit_json_schema" not in plain
        assert hybrid.audit_is_constrained() is False


def test_audit_output_budget_is_capped_whatever_the_config_asks_for() -> None:
    capped = chapter.cap_audit_budget(chapter.ChapterPlan(max_new_tokens=16_384))
    assert capped.max_new_tokens == chapter.AUDIT_OUTPUT_TOKENS
    small = chapter.cap_audit_budget(chapter.ChapterPlan(max_new_tokens=1_200))
    assert small.max_new_tokens == 1_200


@pytest.mark.parametrize(
    "defect",
    [
        "long_reason",
        "too_many_links",
        "too_many_disagreements",
        "long_issue",
        "long_change",
    ],
)
def test_audit_reply_contract_stays_inside_its_limits(defect: str) -> None:
    (window,) = hybrid.audit_windows(_ledger(2))
    reply = _reply(window)
    first = reply["decisions"][0]
    assert isinstance(first, dict)
    if defect == "long_reason":
        first["reason"] = "x" * (hybrid.MAX_AUDIT_REASON_CHARS + 1)
    elif defect == "too_many_links":
        first["evidence"] = [{"id": first["id"], "role": "ASSERTION"}] * (
            hybrid.MAX_AUDIT_DECISION_LINKS + 1
        )
    elif defect == "too_many_disagreements":
        reply["disagreements"] = [
            {
                "id": f"{reply['audit_id']}-d{index:02d}",
                "issue": "Issue",
                "proposed_change": "Change",
                "evidence": [{"id": first["id"], "role": "ASSERTION"}],
            }
            for index in range(1, hybrid.MAX_AUDIT_DISAGREEMENTS + 2)
        ]
    elif defect == "long_issue":
        reply["disagreements"] = [
            {
                "id": f"{reply['audit_id']}-d01",
                "issue": "x" * (hybrid.MAX_AUDIT_ISSUE_CHARS + 1),
                "proposed_change": "Change",
                "evidence": [{"id": first["id"], "role": "ASSERTION"}],
            }
        ]
    else:
        reply["disagreements"] = [
            {
                "id": f"{reply['audit_id']}-d01",
                "issue": "Issue",
                "proposed_change": "x" * (hybrid.MAX_AUDIT_CHANGE_CHARS + 1),
                "evidence": [{"id": first["id"], "role": "ASSERTION"}],
            }
        ]
    with pytest.raises(hybrid.HybridStop):
        hybrid.validate_audit(reply, _ledger(2), window, constrained_json=False)


def _recovery_root(base: Path) -> Path:
    root = base / "root"
    folder = root / "book-candidates" / "hybrid_audit" / ("a" * 64)
    folder.mkdir(parents=True)
    (folder / "validated.json").write_bytes(b'{"status": "test"}')
    return root


def test_recovery_snapshot_writes_the_finished_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _recovery_root(tmp_path)
    directory = tmp_path / "recovery"
    monkeypatch.setenv(private_phase.RECOVERY_DIR_ENV, str(directory))
    private_phase.recovery_snapshot(root, "audit-01")
    assert (directory / "audit-01.bin").is_file()
    assert (directory / "latest.bin").is_file()
    assert (directory / "audit-01.bin").read_bytes() == (directory / "latest.bin").read_bytes()
    assert (directory / "audit-01.bin").stat().st_mode & 0o777 == 0o600


def test_recovery_snapshot_is_inert_without_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _recovery_root(tmp_path)
    monkeypatch.delenv(private_phase.RECOVERY_DIR_ENV, raising=False)
    private_phase.recovery_snapshot(root, "audit-01")
    assert not any(tmp_path.glob("recovery*"))


def test_recovery_snapshot_never_raises_on_a_bad_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(private_phase.RECOVERY_DIR_ENV, str(tmp_path / "recovery"))
    private_phase.recovery_snapshot(tmp_path / "missing", "audit-01")
    private_phase.recovery_snapshot(tmp_path, "../escape")


class _ModeTokenizer:
    """A tokenizer whose rendering really does differ between thinking modes."""

    name_or_path = ""
    chat_template = "template"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        **kwargs: object,
    ) -> list[int]:
        assert tokenize is True and add_generation_prompt is True
        width = 40 if kwargs.get("enable_thinking") else 12
        return [5] * width


def test_exact_token_preflight_renders_with_the_request_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verification must render like the request it verifies, not like the profile."""
    from clipper.books import constrained, scripting

    monkeypatch.setattr(
        scripting,
        "_chapter_tokenizer_material",
        lambda _tokenizer: {
            "tokenizer_config_sha256": "a" * 64,
            "chat_template_sha256": "b" * 64,
            "tokenizer_json_sha256": constrained.PINNED_TOKENIZER_SHA256,
        },
    )
    tokenizer = _ModeTokenizer()
    messages = [{"role": "user", "content": "audit this window"}]
    with model_profile.use(THINKING_PROFILE):
        encoding = scripting._chapter_prompt_encoding(messages, tokenizer=tokenizer, thinking=False)
        assert len(encoding["token_ids"]) == 12
        # The profile-wide default is thinking on, which renders differently.
        assert (
            len(scripting._chapter_prompt_encoding(messages, tokenizer=tokenizer)["token_ids"])
            == 40
        )
        request: dict[str, object] = {
            "model": scripting.SCRIPT_MODEL,
            "revision": scripting.SCRIPT_REVISION,
            "seed": 42,
            "max_new_tokens": 2048,
            "messages": messages,
            "thinking": False,
            "verified_input_encoding": scripting._chapter_encoding_receipt(encoding),
        }
        assert (
            scripting._chapter_context_tokens(request, tokenizer_context=(tokenizer, 100_000)) == 12
        )


def test_recovery_snapshot_records_whether_it_is_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    root = _recovery_root(tmp_path)
    directory = tmp_path / "recovery"
    monkeypatch.setenv(private_phase.RECOVERY_DIR_ENV, str(directory))
    private_phase.recovery_snapshot(root, "audit-01")
    manifest = json.loads((directory / "audit-01.json").read_text())
    assert manifest["label"] == "audit-01"
    assert manifest["bytes"] == (directory / "audit-01.bin").stat().st_size
    assert manifest["complete"] is True
    assert (directory / "audit-01.json").stat().st_mode & 0o777 == 0o600
