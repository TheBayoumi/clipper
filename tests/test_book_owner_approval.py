"""FP-45: verify the real launcher guard and real SSH signature checks offline."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import book_modal_cpu_launcher as launcher
import book_owner_approval as approval
import pytest
from test_book_modal_cpu_launcher import SHA, _manifest

TAG = "b" * 40
ID = "c" * 32
INERT_INSTALLATION_VALUE = "ghs_" + "inert_fixture"


@pytest.fixture(scope="module")
def keys(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("synthetic-signature-fixtures")
    paths = root / "owner-test", root / "other-test"
    for path in paths:
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(path)],
            check=True,
            timeout=4,
        )
    return paths


@dataclass
class Scenario:
    args: list[str]
    statement: dict[str, object]
    signature: str
    owner_key: Path
    other_key: Path
    tag_ref: str
    github_calls: list[str]
    reached: list[str]
    missing: bool = False
    unreachable: bool = False
    reject_install: bool = False
    claimed: bool = False
    fail_signing_lookup: bool = False

    def sign(self, key: Path, path: Path) -> None:
        path.write_bytes(json.dumps(self.statement, sort_keys=True, separators=(",", ":")).encode())
        subprocess.run(
            ["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", approval.NAMESPACE, str(path)],
            check=True,
            capture_output=True,
            timeout=4,
        )
        self.signature = path.with_suffix(".sig").read_text()

    def github(self, path: str, *, token: str = "", create: dict[str, str] | None = None) -> object:
        self.github_calls.append(path)
        root = f"repos/{approval.REPO}"
        repo = {"full_name": approval.REPO, "id": approval.REPO_ID}
        if self.unreachable:
            raise OSError("synthetic GitHub outage")
        if path == root:
            return repo
        if path == f"{root}/git/ref/{self.tag_ref.removeprefix('refs/')}":
            if self.missing:
                raise approval.ApprovalRejected("no approval")
            return {"ref": self.tag_ref, "object": {"type": "tag", "sha": TAG}}
        if path == f"{root}/git/tags/{TAG}":
            return {
                "sha": TAG,
                "object": {"type": "commit", "sha": SHA},
                "message": json.dumps({"statement": self.statement, "signature": self.signature}),
            }
        if path == "users/TheBayoumi":
            assert not token
            return {"id": approval.OWNER_ID, "login": "TheBayoumi"}
        if path == "users/TheBayoumi/ssh_signing_keys?per_page=100":
            assert not token
            if self.fail_signing_lookup:
                raise OSError("synthetic key lookup outage")
            return [{"key": self.owner_key.with_suffix(".pub").read_text()}]
        if path == "installation/repositories?per_page=2":
            assert token == INERT_INSTALLATION_VALUE
            if self.reject_install:
                raise approval.ApprovalRejected("not an installation token")
            return {"total_count": 1, "repositories": [repo]}
        if path == f"{root}/git/refs":
            assert token == INERT_INSTALLATION_VALUE
            assert create == {"ref": f"refs/tags/clipper-consumed/{ID}", "sha": TAG}
            if self.claimed:
                raise approval.ApprovalRejected("already consumed")
            self.claimed = True
            return {"ref": create["ref"], "object": {"sha": TAG, "type": "tag"}}
        pytest.fail(f"unexpected GitHub path: {path}")


@pytest.fixture
def scenario(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keys: tuple[Path, Path]) -> Scenario:
    path, digest = _manifest(tmp_path)
    parsed = launcher.load_approval(path, digest, SHA)
    nonce = "d" * 64
    for name, value in {
        "GITHUB_ACTIONS": "true",
        "GITHUB_REPOSITORY": approval.REPO,
        "GITHUB_WORKFLOW_REF": approval.WORKFLOW,
        "GITHUB_REF": approval.REF,
        "GITHUB_SHA": SHA,
        "GITHUB_TOKEN": INERT_INSTALLATION_VALUE,
        "CLIPPER_MODAL_WORKER_NONCE": nonce,
    }.items():
        monkeypatch.setenv(name, value)
    statement: dict[str, object] = {
        "version": 1,
        "repo": approval.REPO,
        "workflow": approval.WORKFLOW,
        "ref": approval.REF,
        "sha": SHA,
        "operation": launcher.INTENT,
        "workspace": parsed.workspace,
        "expires_at": parsed.expires_utc.isoformat(),
        "approval_id": ID,
        "manifest_sha256": digest,
    }
    outcome = Scenario(
        [
            "--internal-worker",
            "--expected-sha",
            SHA,
            "--approval-file",
            str(path),
            "--approval-sha256",
            digest,
            "--journal",
            str(tmp_path / "ids.jsonl"),
            "--result-file",
            str(tmp_path / "result.json"),
            "--internal-owner-nonce",
            nonce,
        ],
        statement,
        "",
        *keys,
        f"refs/tags/clipper-approvals/{digest}",
        [],
        [],
    )
    monkeypatch.setattr(launcher, "local_source", lambda *_: None)
    monkeypatch.setattr(approval, "_github", outcome.github)
    monkeypatch.setattr(
        launcher, "_require_credential_route", lambda: outcome.reached.append("credential")
    )

    def worker(*_: object) -> int:
        outcome.reached.append("worker")
        return 0

    monkeypatch.setattr(launcher, "_internal_worker", worker)
    return outcome


def test_owner_signature_is_consumed_before_worker_and_replay_blocks(
    scenario: Scenario,
    tmp_path: Path,
) -> None:
    scenario.sign(scenario.owner_key, tmp_path / "valid")
    assert launcher.main(scenario.args) == 0
    assert scenario.claimed and scenario.reached == ["credential", "worker"]
    assert launcher.main(scenario.args) == 2
    assert scenario.reached == ["credential", "worker"]


@pytest.mark.parametrize(
    "failure", ["missing", "unreachable", "fail_signing_lookup", "reject_install"]
)
def test_unsatisfied_github_authority_blocks_before_modal(
    scenario: Scenario,
    tmp_path: Path,
    failure: str,
) -> None:
    scenario.sign(scenario.owner_key, tmp_path / "valid")
    setattr(scenario, failure, True)
    assert launcher.main(scenario.args) == 2
    assert not scenario.claimed and not scenario.reached


def test_machine_key_is_not_an_owner_signing_key(scenario: Scenario, tmp_path: Path) -> None:
    # Removing cryptographic verification reaches the credential/worker and fails this test.
    scenario.sign(scenario.other_key, tmp_path / "machine")
    assert launcher.main(scenario.args) == 2
    assert not scenario.claimed and not scenario.reached


@pytest.mark.parametrize(
    "field,value",
    [
        ("sha", "e" * 40),
        ("repo", "other/clipper"),
        ("workflow", "other"),
        ("ref", "refs/heads/main"),
        ("operation", "other"),
        ("workspace", "other"),
        ("expires_at", "2020-01-01T00:00:00+00:00"),
        ("manifest_sha256", "f" * 64),
    ],
)
def test_valid_owner_signature_for_wrong_scope_blocks(
    scenario: Scenario,
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    scenario.statement[field] = value
    scenario.sign(scenario.owner_key, tmp_path / "wrong-scope")
    assert launcher.main(scenario.args) == 2
    assert not scenario.claimed and not scenario.reached


def test_tampered_approval_id_breaks_signature(scenario: Scenario, tmp_path: Path) -> None:
    scenario.sign(scenario.owner_key, tmp_path / "original")
    scenario.statement["approval_id"] = "1" * 32
    assert launcher.main(scenario.args) == 2
    assert not scenario.claimed and not scenario.reached


def test_user_credential_cannot_consume(
    scenario: Scenario,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario.sign(scenario.owner_key, tmp_path / "valid")
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic_user_credential")
    assert launcher.main(scenario.args) == 2
    assert "installation/repositories?per_page=2" not in scenario.github_calls
    assert not scenario.claimed and not scenario.reached
