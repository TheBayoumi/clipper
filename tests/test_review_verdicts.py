"""The store: what it accepts, what it refuses, and what a transaction guarantees.

Each test here is written against the design at `ff9fb25`, section 5, and against
the promise it defends. A test that passes against a broken store is not a test,
so the ones that matter were run against the unfixed code first.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from scripts.review_verdicts import (
    REQUIRED_REVIEWERS,
    REVIEWER_SET_DECISION,
    REVIEWERS,
    SCHEMA,
    Refusal,
    instant,
    latest,
    load,
    locked,
    main,
    migrate,
    record,
    record_range,
    require_clear,
    require_clear_after,
    save,
    transaction,
)

SHA = "a" * 40
OTHER = "b" * 40


def _stamp(delta_seconds: int = 0) -> str:
    return (datetime.now(UTC) + timedelta(seconds=delta_seconds)).isoformat(timespec="microseconds")


def _clear_all(store, sha: str = SHA, phase: str = "pre_push") -> None:
    for reviewer in REVIEWERS:
        record(store, sha, reviewer, "CLEAR", source="review thread", phase=phase)


def _write(store, data) -> None:
    store.write_text(json.dumps(data))


def _minimal(**overrides):
    data = {"schema": SCHEMA, "verdicts": {}, "observations": {"generations": []}}
    data.update(overrides)
    return data


# ---------------------------------------------------------------- the schema


def test_a_missing_store_is_an_empty_store(tmp_path):
    data = load(tmp_path / "absent.json")
    assert data["schema"] == SCHEMA
    assert data["verdicts"] == {}
    assert data["observations"]["generations"] == []


def test_a_store_without_the_current_schema_is_refused(tmp_path):
    store = tmp_path / "v.json"
    _write(store, {"verdicts": {}})
    with pytest.raises(Refusal, match="Run the migration"):
        load(store)


def test_a_duplicate_key_is_refused_at_any_level(tmp_path):
    """A merged store that keeps the last value can hide an older CLEAR behind a newer history."""
    store = tmp_path / "v.json"
    store.write_text(
        f'{{"schema": {SCHEMA}, "verdicts": {{"{SHA}": {{"sha": "{SHA}", "verdicts": '
        f'{{"chatgpt_web": [], "chatgpt_web": []}}}}}}, "observations": {{"generations": []}}}}'
    )
    with pytest.raises(Refusal, match="repeats a key"):
        load(store)


def test_an_entry_that_claims_another_commit_is_refused(tmp_path):
    store = tmp_path / "v.json"
    _write(store, _minimal(verdicts={SHA: {"sha": OTHER, "verdicts": {}}}))
    with pytest.raises(Refusal, match="claims to be commit"):
        load(store)


def test_a_key_that_is_not_a_full_sha_is_refused(tmp_path):
    store = tmp_path / "v.json"
    _write(store, _minimal(verdicts={"abc": {"sha": "abc", "verdicts": {}}}))
    with pytest.raises(Refusal, match="does not match"):
        load(store)


def test_a_row_with_no_source_or_no_phase_is_refused(tmp_path):
    for row in (
        {"verdict": "CLEAR", "phase": "pre_push", "recorded_at": _stamp()},
        {"verdict": "CLEAR", "source": "s", "recorded_at": _stamp()},
        {"verdict": "CLEAR", "phase": "pre_push", "source": " ", "recorded_at": _stamp()},
    ):
        store = tmp_path / "v.json"
        _write(store, _minimal(verdicts={SHA: {"sha": SHA, "verdicts": {"chatgpt_web": [row]}}}))
        with pytest.raises(Refusal):
            load(store)


def test_an_unreadable_or_undecodable_store_is_a_refusal_not_a_traceback(tmp_path):
    store = tmp_path / "v.json"
    store.write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(Refusal, match="cannot read"):
        load(store)


# ---------------------------------------------------------------- timestamps


def test_a_missing_or_offsetless_timestamp_is_refused(tmp_path):
    for recorded_at in (None, "2026-12-15T06:00:00", "not a time"):
        store = tmp_path / "v.json"
        _write(
            store,
            _minimal(
                verdicts={
                    SHA: {
                        "sha": SHA,
                        "verdicts": {
                            "chatgpt_web": [
                                {
                                    "verdict": "CLEAR",
                                    "phase": "pre_push",
                                    "source": "s",
                                    "recorded_at": recorded_at,
                                }
                            ]
                        },
                    }
                }
            ),
        )
        with pytest.raises(Refusal):
            load(store)


def test_timestamps_compare_as_instants_not_as_strings():
    early = instant("2026-12-14T10:00:00+02:00", where="t")  # 08:00 UTC
    late = instant("2026-12-14T09:00:00+00:00", where="t")
    assert early < late


def test_the_latest_verdict_is_the_latest_by_instant_and_a_tie_is_not_clear():
    clear = {
        "verdict": "CLEAR",
        "phase": "pre_push",
        "source": "s",
        "recorded_at": "2026-12-14T09:00:00+00:00",
    }
    not_clear = {
        "verdict": "NOT CLEAR",
        "phase": "pre_push",
        "source": "s",
        "recorded_at": "2026-12-14T10:00:00+00:00",
    }
    assert latest([not_clear, clear], where="t")["verdict"] == "NOT CLEAR"
    same = dict(clear)
    same["verdict"] = "NOT CLEAR"
    assert latest([clear, same], where="t")["verdict"] == "NOT CLEAR"


def test_a_verdict_stamped_in_the_future_does_not_count(tmp_path):
    store = tmp_path / "v.json"
    _clear_all(store, phase="post_push")
    data = json.loads(store.read_text())
    for reviewer in REVIEWERS:
        data["verdicts"][SHA]["verdicts"][reviewer][0]["recorded_at"] = "2099-01-01T00:00:00+00:00"
    _write(store, data)
    with pytest.raises(Refusal):
        require_clear_after(store, SHA, "post_push", _stamp(-60))


# ---------------------------------------------------------------- verdicts


def test_the_required_reviewer_is_the_one_that_has_to_clear(tmp_path):
    store = tmp_path / "v.json"
    with pytest.raises(Refusal) as refused:
        require_clear(store, SHA)
    assert "ChatGPT web" in str(refused.value)
    record(store, SHA, "chatgpt_web", "CLEAR", source="thread")
    require_clear(store, SHA)


def test_a_reviewer_the_policy_does_not_require_cannot_clear_the_gate(tmp_path):
    """Its quota was spent, not its findings accepted: the gate still waits."""
    store = tmp_path / "v.json"
    record(store, SHA, "open_code_review", "CLEAR", source="ocr run")
    with pytest.raises(Refusal, match="ChatGPT web"):
        require_clear(store, SHA)


def test_the_required_set_is_one_reviewer_by_the_owners_instruction():
    """Two, hardcoded at his instruction; one now, at his later instruction."""
    assert REQUIRED_REVIEWERS == ("chatgpt_web",)
    assert set(REQUIRED_REVIEWERS) <= set(REVIEWERS)
    decision = REVIEWER_SET_DECISION
    assert decision["decided_at"] == "2026-12-15T11:10:12+02:00"
    assert "quota" in decision["words"] and "quota" in decision["reason"]
    assert decision["revisit_when"].startswith("the owner says his ChatGPT plan window has reset")


def test_a_not_clear_after_a_clear_blocks(tmp_path):
    store = tmp_path / "v.json"
    _clear_all(store)
    record(store, SHA, "chatgpt_web", "NOT CLEAR", source="second pass")
    with pytest.raises(Refusal):
        require_clear(store, SHA)


def test_every_commit_in_a_range_needs_its_own_row(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True, capture_output=True)
    subprocess.run([*git, "config", "user.email", "t@example.invalid"], check=True)
    subprocess.run([*git, "config", "user.name", "t"], check=True)
    (repo / "a").write_text("a\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "one"], check=True, capture_output=True)
    base = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / "a").write_text("b\n")
    subprocess.run([*git, "commit", "-qam", "two"], check=True, capture_output=True)
    tip = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    store = tmp_path / "v.json"
    commits = record_range(store, base, tip, "chatgpt_web", "CLEAR", "range read", repo=str(repo))
    assert len(commits) == 1 and tip in commits
    require_clear(store, commits)
    record_range(store, base, tip, "chatgpt_web", "NOT CLEAR", "second read", repo=str(repo))
    with pytest.raises(Refusal):
        require_clear(store, commits)


def test_a_range_that_introduces_nothing_still_records_the_tip(tmp_path):
    """A rollback moves the ref without introducing a commit, and the tip still needs a row."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True, capture_output=True)
    subprocess.run([*git, "config", "user.email", "t@example.invalid"], check=True)
    subprocess.run([*git, "config", "user.name", "t"], check=True)
    (repo / "a").write_text("a\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "one"], check=True, capture_output=True)
    tip = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    store = tmp_path / "v.json"
    commits = record_range(store, tip, tip, "chatgpt_web", "CLEAR", "tip only", repo=str(repo))
    assert commits == [tip]


# ---------------------------------------------------------------- transactions


def test_a_held_lock_refuses_rather_than_proceeding_unserialized(tmp_path):
    store = tmp_path / "v.json"
    store.write_text(json.dumps(_minimal()))
    lock_path = store.with_name(store.name + ".lock")
    holder = (
        "import fcntl, sys, time\n"
        "f = open(sys.argv[1], 'a+')\n"
        "fcntl.flock(f.fileno(), fcntl.LOCK_EX)\n"
        "print('held', flush=True)\n"
        "time.sleep(30)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", holder, str(lock_path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert process.stdout.readline().strip() == "held"
        with pytest.raises(Refusal, match="held by another writer"), transaction(store):
            pass
    finally:
        process.kill()
        process.wait()


def test_a_dead_process_cannot_hold_the_lock(tmp_path):
    """flock is released by the kernel, so there is no stale lock to recover from."""
    store = tmp_path / "v.json"
    store.write_text(json.dumps(_minimal()))
    lock_path = store.with_name(store.name + ".lock")
    holder = (
        "import fcntl, sys, time\n"
        "f = open(sys.argv[1], 'a+')\n"
        "fcntl.flock(f.fileno(), fcntl.LOCK_EX)\n"
        "print('held', flush=True)\n"
        "time.sleep(30)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", holder, str(lock_path)], stdout=subprocess.PIPE, text=True
    )
    assert process.stdout.readline().strip() == "held"
    process.kill()
    process.wait()
    with transaction(store) as data:
        data["verdicts"] = {}


def test_two_writers_do_not_lose_each_others_updates(tmp_path):
    store = tmp_path / "v.json"
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from scripts.review_verdicts import record\n"
        "record(Path(sys.argv[1]), sys.argv[2], sys.argv[3], 'CLEAR', source='parallel')\n"
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(store), SHA if i % 2 else OTHER, reviewer],
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        for i, reviewer in enumerate(["chatgpt_web", "open_code_review"] * 4)
    ]
    for proc in procs:
        assert proc.wait() == 0
    data = load(store)
    total = sum(
        len(rows) for entry in data["verdicts"].values() for rows in entry["verdicts"].values()
    )
    # Eight writers, eight rows: a lost update would show up here as a smaller total.
    assert total == 8


# ---------------------------------------------------------------- migration


def test_migration_keeps_verdicts_and_discards_observations_and_their_credentials(tmp_path):
    store = tmp_path / "v.json"
    store.write_text(
        json.dumps(
            {
                SHA: {
                    "sha": SHA,
                    "verdicts": {
                        "chatgpt_web": [
                            {
                                "verdict": "CLEAR",
                                "phase": "pre_push",
                                "source": "thread",
                                "recorded_at": _stamp(),
                            }
                        ]
                    },
                },
                "push_confirmations": {
                    "https://x-access-token:SEKRET@host/r.git\nrefs/heads/x\n" + SHA: {
                        "tip": SHA,
                        "destination": "https://x-access-token:SEKRET@host/r.git",
                        "observed_at": _stamp(),
                    }
                },
            }
        )
    )
    counts = migrate(store)
    assert counts["commits_kept"] == 1
    written = store.read_text()
    assert "SEKRET" not in written
    assert "x-access-token" not in written
    assert load(store)["verdicts"][SHA]["sha"] == SHA


# ---------------------------------------------------------------- review findings I06-I11


def test_a_future_dated_clear_cannot_authorise_a_push(tmp_path):
    """I06: P1 must bound verdicts by now, exactly as P2 does."""
    store = tmp_path / "v.json"
    _clear_all(store)
    data = json.loads(store.read_text())
    for reviewer in REVIEWERS:
        data["verdicts"][SHA]["verdicts"][reviewer] = [
            {
                "verdict": "NOT CLEAR",
                "phase": "pre_push",
                "source": "yesterday",
                "recorded_at": "2026-12-14T09:00:00+00:00",
            },
            {
                "verdict": "CLEAR",
                "phase": "pre_push",
                "source": "tomorrow",
                "recorded_at": "2099-01-01T00:00:00+00:00",
            },
        ]
    _write(store, data)
    with pytest.raises(Refusal):
        require_clear(store, SHA)


def test_migration_takes_the_lock(tmp_path):
    """I07: migration is a writer like any other."""
    store = tmp_path / "v.json"
    store.write_text(json.dumps({SHA: {"sha": SHA, "verdicts": {}}}))
    lock_path = store.with_name(store.name + ".lock")
    holder = (
        "import fcntl, sys, time\n"
        "f = open(sys.argv[1], 'a+')\n"
        "fcntl.flock(f.fileno(), fcntl.LOCK_EX)\n"
        "print('held', flush=True)\n"
        "time.sleep(30)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", holder, str(lock_path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert process.stdout.readline().strip() == "held"
        before = store.read_bytes()
        with pytest.raises(Refusal, match="held by another writer"):
            migrate(store)
        assert store.read_bytes() == before
    finally:
        process.kill()
        process.wait()


def test_migrating_a_current_store_changes_nothing(tmp_path):
    """I08: an administrative command must not be able to empty a healthy store."""
    store = tmp_path / "v.json"
    _clear_all(store)
    data = json.loads(store.read_text())
    data["observations"]["generations"] = [
        {
            "destination": "a" * 64,
            "ref": "refs/heads/x",
            "ordinal": 1,
            "tip": SHA,
            "observed_at": _stamp(),
            "closed": False,
            "receipts": {SHA: None},
        }
    ]
    data["observations"]["generations"][0]["receipts"][SHA] = data["observations"]["generations"][
        0
    ]["observed_at"]
    data["freeze"] = {"state": "open", "scope": "*", "reason": "r", "opened_at": _stamp()}
    _write(store, data)
    before = store.read_bytes()
    migrate(store)
    assert store.read_bytes() == before


def test_a_generation_whose_receipt_disagrees_with_its_tip_is_refused(tmp_path):
    """I09: a receipt must belong to the generation's own tip and instant."""
    store = tmp_path / "v.json"
    generation = {
        "destination": "a" * 64,
        "ref": "refs/heads/x",
        "ordinal": 1,
        "tip": SHA,
        "observed_at": _stamp(),
        "closed": False,
        "receipts": {SHA: "2026-12-14T09:00:00+00:00"},
    }
    _write(store, _minimal(observations={"generations": [generation]}))
    with pytest.raises(Refusal, match="do not agree"):
        load(store)


def test_a_store_with_no_current_generation_is_refused(tmp_path):
    store = tmp_path / "v.json"
    generation = {
        "destination": "a" * 64,
        "ref": "refs/heads/x",
        "ordinal": 1,
        "tip": SHA,
        "observed_at": _stamp(),
        "closed": True,
        "receipts": {SHA: _stamp()},
    }
    generation["receipts"][SHA] = generation["observed_at"]
    _write(store, _minimal(observations={"generations": [generation]}))
    with pytest.raises(Refusal, match="none is current"):
        load(store)


def test_a_write_cannot_bypass_validation(tmp_path):
    """I10: every write goes through the same check, not just the call sites that remember."""
    store = tmp_path / "v.json"
    _write(store, _minimal())
    with pytest.raises(Refusal), transaction(store) as data:
        data["verdicts"]["not-a-sha"] = {"sha": "not-a-sha", "verdicts": {}}
    assert load(store)["verdicts"] == {}


def test_a_field_the_schema_does_not_declare_is_refused(tmp_path):
    """The shape lives in one declaration; a new field cannot slip past it."""
    store = tmp_path / "v.json"
    data = _minimal(verdicts={SHA: {"sha": SHA, "verdicts": {}, "extra": "smuggled"}})
    _write(store, data)
    with pytest.raises(Refusal, match="does not declare"):
        load(store)


def test_a_declared_field_with_the_wrong_shape_is_refused(tmp_path):
    store = tmp_path / "v.json"
    data = _minimal(verdicts={SHA: {"sha": SHA, "verdicts": {"chatgpt_web": {}}}})
    _write(store, data)
    with pytest.raises(Refusal, match="expected a list"):
        load(store)


def test_a_range_git_cannot_enumerate_does_not_quote_git(tmp_path):
    """I01: the recording CLI names the range, never git's own diagnostics."""
    with pytest.raises(Refusal) as refused:
        record_range(
            tmp_path / "v.json",
            "c" * 40,
            "d" * 40,
            sorted(REVIEWERS)[0],
            "CLEAR",
            "thread",
            repo=str(tmp_path),
        )
    # The range is refused before git is asked to enumerate it - here because the
    # directory is not a repository, so the ancestry cannot be proved. What matters
    # is that nothing git said is quoted.
    assert str(refused.value).startswith("push refused:")
    assert "fatal" not in str(refused.value)
    assert str(tmp_path) not in str(refused.value)


def test_a_store_with_an_undeclared_top_level_key_is_refused(tmp_path):
    """`freze` for `freeze` was accepted and read as unfrozen, then saved back."""
    store = tmp_path / "v.json"
    data = _minimal()
    data["freze"] = {"state": "open", "scope": "*"}
    _write(store, data)
    with pytest.raises(Refusal, match="does not declare"):
        load(store)


def test_an_existing_store_missing_a_section_is_refused(tmp_path):
    """Filling in a missing section would report a healthy empty history over a reset."""
    store = tmp_path / "v.json"
    data = _minimal()
    del data["verdicts"]
    _write(store, data)
    with pytest.raises(Refusal, match="missing"):
        load(store)


def test_a_diagnostic_never_prints_the_value_it_rejected(tmp_path):
    """An undeclared key can be a destination URL, which can carry a token."""
    store = tmp_path / "v.json"
    data = _minimal()
    data["observations"]["generations"] = [
        {
            "https://user:sekrit-token@example.invalid/r.git": {"anything": 1},
        }
    ]
    _write(store, data)
    with pytest.raises(Refusal) as refused:
        load(store)
    assert "sekrit-token" not in str(refused.value)


def test_the_store_runs_as_a_script(tmp_path):
    """`python scripts/review_verdicts.py status` must not fail on its own imports."""
    store = tmp_path / "v.json"
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "review_verdicts.py"),
            "--store",
            str(store),
            "status",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "ModuleNotFoundError" not in result.stderr
    assert result.returncode == 0, result.stderr


def test_an_observation_needs_a_full_ref(tmp_path):
    store = tmp_path / "v.json"
    data = _minimal()
    data["observations"]["generations"] = [
        {
            "destination": "a" * 64,
            "ref": "main",
            "ordinal": 1,
            "tip": SHA,
            "observed_at": "2026-12-15T00:00:00+00:00",
            "closed": False,
            "receipts": {},
        }
    ]
    _write(store, data)
    with pytest.raises(Refusal, match="is not a ref git accepts"):
        load(store)


def test_a_blank_freeze_reason_is_refused(tmp_path):
    store = tmp_path / "v.json"
    data = _minimal()
    data["freeze"] = {
        "state": "open",
        "scope": "*",
        "reason": "   ",
        "opened_at": "2026-12-15T00:00:00+00:00",
    }
    _write(store, data)
    with pytest.raises(Refusal, match="blank reason"):
        load(store)


def test_a_migration_refuses_an_entry_it_does_not_recognise(tmp_path):
    """Dropping what it does not recognise can empty a store and report success."""
    store = tmp_path / "v.json"
    _write(store, {SHA: {"sha": SHA, "verdicts": {}}, "not-a-commit-key": {"x": 1}})
    with pytest.raises(Refusal, match="does not recognise"):
        migrate(store)


def test_a_migration_still_drops_the_one_legacy_metadata_key(tmp_path):
    store = tmp_path / "v.json"
    _write(store, {SHA: {"sha": SHA, "verdicts": {}}, "push_confirmations": {"old": True}})
    counts = migrate(store)
    assert counts["entries_dropped"] == 1
    assert SHA in load(store)["verdicts"]


def test_an_invalid_ref_leaves_the_store_unchanged(tmp_path):
    """F04: a malformed ref is refused before anything is observed."""
    from scripts.review_verdicts import Refusal as _Refusal  # noqa: F401

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "scripts").symlink_to(Path(__file__).resolve().parents[1] / "scripts")
    (repo / "tools").symlink_to(Path(__file__).resolve().parents[1] / "tools")
    (repo / ".gitignore").write_text("scripts/\ntools/\n")
    (repo / "README.md").write_text("one\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "one"], cwd=repo, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    store = tmp_path / "v.json"
    result = subprocess.run(
        [
            "bash",
            str(Path(__file__).resolve().parents[1] / "tools" / "hooks" / "pre-push"),
            "origin",
            "https://example.invalid/r.git",
        ],
        cwd=repo,
        input=f"HEAD {head} refs/heads/bad..ref {'0' * 40}\n",
        capture_output=True,
        text=True,
        check=False,
        env={
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "CLIPPER_PYTHON": sys.executable,
            "CLIPPER_VERDICT_STORE": str(store),
        },
    )
    assert result.returncode == 1
    assert "not a valid ref" in result.stderr
    assert not store.exists() or not load(store)["observations"]["generations"]


def test_no_message_prints_a_value(tmp_path):
    """One rule, checked structurally: a message carries a description and a digest."""
    import ast

    root = Path(__file__).resolve().parents[1]
    # A commit sha and a ref that has already passed git's own format check are printed
    # as themselves: one is fixed-width and the other is what git accepted. Everything
    # that can hold arbitrary text is reported by digest only.
    sensitive = {
        "value",
        "raw",
        "scope",
        "key",
        "verdict",
        "phase",
        "reviewer",
        "data",
        # A sha that already matched 40 hex, and the range built from two of them, are
        # printed as themselves: they are fixed-width and cannot carry a credential.
        "line",
        "remote_ref",
        "local_ref",
        "destination",
    }
    problems: list[str] = []
    for name in ("review_verdicts.py", "store_schema.py", "push_gate.py"):
        source = (root / "scripts" / name).read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or not isinstance(node.exc, ast.Call):
                continue
            for part in ast.walk(node.exc):
                if not isinstance(part, ast.FormattedValue):
                    continue
                if part.conversion not in (-1, None) and any(
                    isinstance(sub, ast.Name) and sub.id in sensitive
                    for sub in ast.walk(part.value)
                ):
                    problems.append(f"{name}: conversion !{chr(part.conversion)} on a value")
                segment = ast.get_source_segment(source, part) or ""
                for word in sensitive:
                    if word not in segment:
                        continue
                    # `spec[...]` is the schema's own declared value, not data that
                    # arrived from anywhere.
                    if any(k in segment for k in ("fingerprint(", "_digest(", "type(", "spec[")):
                        continue
                    problems.append(f"{name}: prints {word} in a refusal: {segment[:60]}")
    assert problems == [], problems


def test_a_ref_needs_the_refs_prefix_and_no_nul(tmp_path):
    """git accepts `heads/main` and cannot be handed a NUL; the store accepts neither."""
    from scripts.store_schema import valid_ref

    assert valid_ref("refs/heads/main")
    assert not valid_ref("heads/main")
    assert not valid_ref("refs/heads/a\x00b")
    store = tmp_path / "v.json"
    data = _minimal()
    data["observations"]["generations"] = [
        {
            "destination": "a" * 64,
            "ref": "heads/main",
            "ordinal": 1,
            "tip": SHA,
            "observed_at": "2026-12-15T00:00:00+00:00",
            "closed": False,
            "receipts": {},
        }
    ]
    _write(store, data)
    with pytest.raises(Refusal, match="is not a ref git accepts"):
        load(store)


def test_a_credential_in_a_rejected_sha_never_reaches_a_message(tmp_path):
    """The counterexample the review used: a sha-shaped field carrying a token."""
    from scripts.review_verdicts import record

    token_like = "sekrit-token-0123456789abcdef01234567"  # noqa: S105 - a test value, not a secret
    with pytest.raises(Refusal) as refused:
        record(tmp_path / "v.json", token_like, sorted(REVIEWERS)[0], "CLEAR", "thread")
    assert token_like not in str(refused.value)
    assert "sekrit" not in str(refused.value)


def test_a_credential_in_a_malformed_record_never_reaches_stderr(tmp_path):
    """The second counterexample: a record line carrying a token."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    (repo / "scripts").symlink_to(Path(__file__).resolve().parents[1] / "scripts")
    (repo / "tools").symlink_to(Path(__file__).resolve().parents[1] / "tools")
    (repo / ".gitignore").write_text("scripts/\ntools/\n")
    token_like = "sekrit-token-0123456789abcdef01234567"  # noqa: S105 - a test value, not a secret
    result = subprocess.run(
        [
            "bash",
            str(Path(__file__).resolve().parents[1] / "tools" / "hooks" / "pre-push"),
            "origin",
            "https://example.invalid/r.git",
        ],
        cwd=repo,
        input=f"HEAD {token_like} refs/heads/main {'0' * 40}\n",
        capture_output=True,
        text=True,
        check=False,
        env={
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "CLIPPER_PYTHON": sys.executable,
            "CLIPPER_VERDICT_STORE": str(tmp_path / "v.json"),
        },
    )
    assert result.returncode == 1
    assert "sekrit" not in result.stdout and "sekrit" not in result.stderr


def test_the_only_thing_raised_is_the_refusal_type():
    """One type, so a message cannot be built anywhere else.

    This is the durable claim: every raise in these modules raises Refusal or its
    SchemaRefusal subclass, and that constructor is the only place a message is
    formatted. The value-level rule is checked by the digest test beside this one.
    """
    import ast

    root = Path(__file__).resolve().parents[1]
    allowed = {"Refusal", "SchemaRefusal"}
    problems: list[str] = []
    for name in ("review_verdicts.py", "store_schema.py", "push_gate.py"):
        source = (root / "scripts" / name).read_text()
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Raise):
                continue
            exc = node.exc
            if exc is None:
                continue  # a bare re-raise of the refusal just caught
            named = isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name)
            if named and (exc.func.id in allowed or exc.func.id == "SystemExit"):
                continue
            problems.append(f"{name}:{node.lineno}: raises something else")
    assert problems == [], problems


def test_a_range_needs_two_commits_in_ancestry(tmp_path):
    """I13: eligibility is checked before anything is recorded or shown."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "a").write_text("1\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "one"], cwd=repo, check=True)
    first = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / "a").write_text("2\n")
    subprocess.run(["git", "commit", "-qam", "two"], cwd=repo, check=True)
    second = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    store = tmp_path / "v.json"
    with pytest.raises(Refusal, match="not an ancestor"):
        record_range(store, second, first, sorted(REVIEWERS)[0], "CLEAR", "thread", repo=str(repo))
    assert not store.exists() or not load(store)["verdicts"]


def test_a_closed_freeze_keeps_its_history(tmp_path):
    """I12: a closed freeze that lost why it was opened is a gap, not history."""
    store = tmp_path / "v.json"
    data = _minimal()
    data["freeze"] = {
        "state": "closed",
        "scope": "*",
        "closed_at": "2026-12-15T00:00:00+00:00",
        "note": "closed after the gate cleared",
    }
    _write(store, data)
    with pytest.raises(Refusal, match="lost the history"):
        load(store)


def test_a_lock_that_cannot_be_opened_is_a_refusal(tmp_path):
    """I15: an OSError from the lock is a refusal, not a traceback."""
    store = tmp_path / "v.json"
    lock = store.with_name(store.name + ".lock")
    lock.mkdir()
    with pytest.raises(Refusal, match="lock cannot be opened"), transaction(store):
        pass


def test_a_grafted_range_cannot_be_recorded(tmp_path):
    """I13: the recording path runs the gate's ancestry probe, so a graft refuses."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "a").write_text("1\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "one"], cwd=repo, check=True)
    first = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / "a").write_text("2\n")
    subprocess.run(["git", "commit", "-qam", "two"], cwd=repo, check=True)
    second = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / ".git" / "info" / "grafts").write_text(f"{second} {first}\n")
    store = tmp_path / "v.json"
    with pytest.raises(Refusal, match="cannot be proved"):
        record_range(store, first, second, sorted(REVIEWERS)[0], "CLEAR", "thread", repo=str(repo))
    assert not store.exists()


def test_a_closed_freeze_needs_a_closing_note(tmp_path):
    """I12: closing without saying why leaves the record of the block unreadable."""
    store = tmp_path / "v.json"
    data = _minimal()
    data["freeze"] = {
        "state": "closed",
        "scope": "*",
        "reason": "reviewers disagree",
        "opened_at": "2026-12-15T00:00:00+00:00",
        "closed_at": "2026-12-15T01:00:00+00:00",
        "note": "  ",
    }
    _write(store, data)
    with pytest.raises(Refusal, match="no closing note"):
        load(store)


def test_a_closed_freeze_keeps_a_usable_reason(tmp_path):
    """A reason that is only whitespace is the same gap as a missing one."""
    store = tmp_path / "v.json"
    data = _minimal()
    data["freeze"] = {
        "state": "closed",
        "scope": "*",
        "reason": "   ",
        "opened_at": "2026-12-15T00:00:00+00:00",
        "closed_at": "2026-12-15T01:00:00+00:00",
        "note": "closed after the gate cleared",
    }
    _write(store, data)
    with pytest.raises(Refusal, match="blank reason"):
        load(store)


def test_a_write_path_that_fails_is_a_refusal(tmp_path, monkeypatch):
    """I15: no filesystem failure on the write path escapes as a traceback."""
    import scripts.review_verdicts as rv

    def refuse(*args, **kwargs):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(rv.tempfile, "mkstemp", refuse)
    with pytest.raises(Refusal, match="cannot be written"):
        save(tmp_path / "v.json", _minimal())


def test_a_store_directory_that_cannot_be_created_is_a_refusal(tmp_path, monkeypatch):
    """The mkdir in save() was outside the boundary the mkstemp guard drew."""
    import pathlib

    store = tmp_path / "sub" / "v.json"
    real = pathlib.Path.mkdir

    def refuse(self, *args, **kwargs):
        if self == store.parent:
            raise PermissionError(13, "denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "mkdir", refuse)
    with pytest.raises(Refusal, match="directory cannot be created"):
        save(store, _minimal())


def test_a_lock_that_cannot_be_taken_is_a_refusal(tmp_path, monkeypatch):
    """Contention is handled; a lock that cannot be taken at all was not."""
    import scripts.review_verdicts as rv

    def refuse(*args, **kwargs):
        raise OSError(13, "denied")

    monkeypatch.setattr(rv.fcntl, "flock", refuse)
    with pytest.raises(Refusal, match="lock cannot be taken"), locked(tmp_path / "v.json"):
        pass


def test_a_lock_that_cannot_be_released_is_a_refusal(tmp_path, monkeypatch):
    import scripts.review_verdicts as rv

    real = rv.fcntl.flock

    def flaky(fd, op):
        if op == rv.fcntl.LOCK_UN:
            raise OSError(5, "io")
        return real(fd, op)

    monkeypatch.setattr(rv.fcntl, "flock", flaky)
    with pytest.raises(Refusal, match="cannot be released"), locked(tmp_path / "v.json"):
        pass


def test_the_reported_range_is_the_persisted_range(tmp_path):
    """I13: one resolution feeds the printed set and the rows, and it is printed first."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True, capture_output=True)
    subprocess.run([*git, "config", "user.email", "t@example.invalid"], check=True)
    subprocess.run([*git, "config", "user.name", "t"], check=True)
    (repo / "a").write_text("a\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "one"], check=True, capture_output=True)
    base = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / "a").write_text("b\n")
    subprocess.run([*git, "commit", "-qam", "two"], check=True, capture_output=True)
    middle = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / "a").write_text("c\n")
    subprocess.run([*git, "commit", "-qam", "three"], check=True, capture_output=True)
    tip = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    store = tmp_path / "v.json"
    shown: list[tuple[str, ...]] = []

    def report(commits: tuple[str, ...]) -> None:
        assert not store.exists(), "the range was reported after the store changed"
        assert isinstance(commits, tuple), "the reporter could alter the set being persisted"
        shown.append(commits)

    recorded = record_range(
        store,
        base,
        tip,
        sorted(REVIEWERS)[0],
        "CLEAR",
        "range read",
        repo=str(repo),
        report=report,
    )
    assert shown == [(tip, middle)]
    assert recorded == [tip, middle]
    assert sorted(load(store)["verdicts"]) == sorted(recorded)


def test_the_record_range_command_prints_the_set_it_persists(tmp_path):
    """I13: the path an operator actually runs shows the set before it records it."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True, capture_output=True)
    subprocess.run([*git, "config", "user.email", "t@example.invalid"], check=True)
    subprocess.run([*git, "config", "user.name", "t"], check=True)
    (repo / "a").write_text("a\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "one"], check=True, capture_output=True)
    base = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / "a").write_text("b\n")
    subprocess.run([*git, "commit", "-qam", "two"], check=True, capture_output=True)
    tip = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    store = tmp_path / "v.json"
    run = subprocess.run(
        [
            sys.executable,
            "scripts/review_verdicts.py",
            "--store",
            str(store),
            "record-range",
            "--base",
            base,
            "--tip",
            tip,
            "--reviewer",
            sorted(REVIEWERS)[0],
            "--verdict",
            "CLEAR",
            "--source",
            "range read",
            "--repo",
            str(repo),
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    printed = [line.strip() for line in run.stdout.splitlines() if line.startswith("  ")]
    assert printed == [tip], run.stdout
    assert list(load(store)["verdicts"]) == printed
    assert run.stdout.index(tip) < run.stdout.index("recorded"), run.stdout


def test_a_post_push_clear_from_the_other_reviewer_cannot_satisfy_the_checkpoint(tmp_path):
    """The policy is the same after the push as before it."""
    store = tmp_path / "v.json"
    record(store, SHA, "open_code_review", "CLEAR", source="ocr run", phase="post_push")
    with pytest.raises(Refusal, match="chatgpt_web"):
        require_clear_after(store, SHA, "post_push", _stamp(-60))


def test_the_required_reviewer_alone_clears_the_post_push_checkpoint(tmp_path):
    """What discriminates the one-reviewer policy from the old two-reviewer rule.

    Without this the previous test passes under either policy, because the reviewer
    it omits is missing from both loops: it would go red for the wrong reason and
    green for the wrong reason.
    """
    store = tmp_path / "v.json"
    record(store, SHA, "chatgpt_web", "CLEAR", source="review thread", phase="post_push")
    require_clear_after(store, SHA, "post_push", _stamp(-60))


def test_the_report_is_written_and_flushed_before_the_store_changes(tmp_path):
    """A buffered report would reach the operator after the record it precedes."""

    class Recorder:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def write(self, text: str) -> int:
            self.calls.append(("write", text))
            return len(text)

        def flush(self) -> None:
            self.calls.append(("flush", ""))

    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True, capture_output=True)
    subprocess.run([*git, "config", "user.email", "t@example.invalid"], check=True)
    subprocess.run([*git, "config", "user.name", "t"], check=True)
    (repo / "a").write_text("a\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "one"], check=True, capture_output=True)
    base = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / "a").write_text("b\n")
    subprocess.run([*git, "commit", "-qam", "two"], check=True, capture_output=True)
    tip = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    store = tmp_path / "v.json"
    recorder = Recorder()
    real_stdout = sys.stdout
    sys.stdout = recorder  # type: ignore[assignment]
    try:
        code = main(
            [
                "--store",
                str(store),
                "record-range",
                "--base",
                base,
                "--tip",
                tip,
                "--reviewer",
                sorted(REVIEWERS)[0],
                "--verdict",
                "CLEAR",
                "--source",
                "range read",
                "--repo",
                str(repo),
            ]
        )
    finally:
        sys.stdout = real_stdout
    assert code == 0
    written = "".join(text for kind, text in recorder.calls if kind == "write")
    assert tip in written
    flushes = [i for i, (kind, _) in enumerate(recorder.calls) if kind == "flush"]
    assert flushes, "the report was never flushed"
    recorded_at = next(
        i for i, (kind, text) in enumerate(recorder.calls) if kind == "write" and "recorded" in text
    )
    assert flushes[0] < recorded_at, "the report was flushed after the record was printed"
    assert f"  {tip}" in written[: written.index("recorded")]
