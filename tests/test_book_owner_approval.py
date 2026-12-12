"""FP-45: verify the real launcher guard and real SSH signature checks offline."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from email.message import Message
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import HTTPSHandler, Request, build_opener
from urllib.response import addinfourl

import book_modal_cpu_launcher as launcher
import book_owner_approval as approval
import pytest
from test_book_modal_cpu_launcher import SHA, _manifest

TAG = "b" * 40
ID = "c" * 32
INERT_INSTALLATION_VALUE = "ghs_" + "inert_fixture"
START = datetime(2026, 12, 12, 12, tzinfo=UTC)
EXPIRY = START + timedelta(minutes=5)
CLAIM = f"repos/{approval.REPO}/git/refs"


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
    now: datetime = START
    expire_during: str = ""
    claim_status: int = 201
    fail_case: str = ""
    events: list[str] = field(default_factory=list)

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
            return repo if self.fail_case != "repo_id" else {**repo, "id": -1}
        if path == f"{root}/git/ref/{self.tag_ref.removeprefix('refs/')}":
            if self.missing:
                raise approval.ApprovalRejected("no approval")
            return {"ref": self.tag_ref, "object": {"type": "tag", "sha": TAG}}
        if path == f"{root}/git/tags/{TAG}":
            envelope = json.dumps({"statement": self.statement, "signature": self.signature})
            if self.fail_case == "duplicate_member":
                envelope = envelope.replace('"version": 1', '"version": 2, "version": 1')
            return {
                "sha": TAG,
                "object": {"type": "commit", "sha": SHA},
                "message": envelope,
            }
        if path == "users/TheBayoumi":
            assert not token
            return {
                "id": -1 if self.fail_case == "owner_id" else approval.OWNER_ID,
                "login": "TheBayoumi",
            }
        if path == "users/TheBayoumi/ssh_signing_keys?per_page=100":
            assert not token
            if self.fail_signing_lookup:
                raise OSError("synthetic key lookup outage")
            key = self.owner_key.with_suffix(".pub").read_text()
            if self.fail_case == "unsupported_key":
                key = "ssh-rsa AAAA"
            elif self.fail_case == "malformed_key":
                key = "ssh-ed25519 ###"
            return [{"key": key}]
        if path == "installation/repositories?per_page=2":
            assert token == INERT_INSTALLATION_VALUE
            if self.reject_install:
                raise approval.ApprovalRejected("not an installation token")
            if self.fail_case == "multi_repo":
                return {"total_count": 2, "repositories": [repo, {"full_name": "other/repo"}]}
            return {"total_count": 1, "repositories": [repo]}
        if path == f"{root}/git/refs":
            assert token == INERT_INSTALLATION_VALUE
            assert create == {"ref": f"refs/tags/clipper-consumed/{ID}", "sha": TAG}
            if self.claimed or self.claim_status >= 400:
                return {"message": "synthetic ref creation rejected"}
            self.claimed = True
            self.events.append("claim written")
            if self.expire_during == "consume":
                self.now = EXPIRY
            if self.fail_case == "lost_confirmation":
                raise URLError("synthetic response lost after ref creation")
            self.events.append("claim response")
            return {
                "ref": "wrong" if self.fail_case == "claim_ref" else create["ref"],
                "object": {
                    "sha": SHA if self.fail_case == "claim_sha" else TAG,
                    "type": "commit" if self.fail_case == "claim_type" else "tag",
                },
            }
        pytest.fail(f"unexpected GitHub path: {path}")


@pytest.fixture
def scenario(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keys: tuple[Path, Path]) -> Scenario:
    path, digest = _manifest(tmp_path, expires_utc=EXPIRY.isoformat())
    outcome: Scenario | None = None

    class Clock(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:  # type: ignore[override]
            assert tz is UTC
            return START if outcome is None else outcome.now

    monkeypatch.setattr(launcher, "datetime", Clock)
    monkeypatch.setattr(approval, "datetime", Clock)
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
    current = outcome

    class OfflineHTTPS(HTTPSHandler):
        def https_open(self, req: Request) -> addinfourl:
            assert req.host == "api.github.com"
            path = req.selector.removeprefix("/")
            header = req.get_header("Authorization", "")
            create = None if req.data is None else json.loads(req.data)
            assert req.get_method() == ("POST" if path == CLAIM else "GET")
            already_claimed = current.claimed
            payload = current.github(path, token=header.removeprefix("Bearer "), create=create)
            status = 200 if path != CLAIM else 422 if already_claimed else current.claim_status
            double = BytesIO(json.dumps(payload).encode())
            response = addinfourl(double, Message(), req.full_url, status)
            response.msg = "Synthetic response"
            return response

    monkeypatch.setattr(
        approval, "build_opener", lambda *handlers: build_opener(*handlers, OfflineHTTPS())
    )
    verify_signature = approval._signed_by_owner

    def signature(statement: dict[str, object], signed: str) -> None:
        verify_signature(statement, signed)
        current.events.append("signature verified")
        if current.expire_during == "verify":
            current.now = EXPIRY

    monkeypatch.setattr(approval, "_signed_by_owner", signature)

    def credential() -> None:
        current.reached.append("credential")
        current.events.append("credential")

    monkeypatch.setattr(launcher, "_require_credential_route", credential)

    def worker(*_: object) -> int:
        current.reached.append("worker")
        current.events.append("worker")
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
    assert scenario.events == [
        "signature verified",
        "claim written",
        "claim response",
        "credential",
        "worker",
    ]
    assert launcher.main(scenario.args) == 2
    assert scenario.github_calls.count(CLAIM) == 2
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


@pytest.mark.parametrize("failure", ["claim_ref", "claim_sha", "claim_type", "lost_confirmation"])
def test_bad_or_lost_confirmation_fails_closed_without_retry(
    scenario: Scenario, tmp_path: Path, failure: str
) -> None:
    scenario.sign(scenario.owner_key, tmp_path / "valid")
    scenario.fail_case = failure
    assert launcher.main(scenario.args) == 2
    assert scenario.claimed and not scenario.reached
    assert scenario.github_calls.count(CLAIM) == 1
    expected = ["signature verified", "claim written"]
    if failure != "lost_confirmation":
        expected.append("claim response")
    assert scenario.events == expected


@pytest.mark.parametrize(
    "failure",
    [
        "owner_id",
        "repo_id",
        "multi_repo",
        "duplicate_member",
        "unsupported_key",
        "malformed_key",
        "unexpected_field",
    ],
)
def test_bad_authority_never_claims_or_reaches_modal(
    scenario: Scenario, tmp_path: Path, failure: str
) -> None:
    scenario.fail_case = failure
    if failure == "unexpected_field":
        scenario.statement["extra"] = True
    scenario.sign(scenario.owner_key, tmp_path / "valid")
    assert launcher.main(scenario.args) == 2
    assert not scenario.claimed and not scenario.reached
    assert CLAIM not in scenario.github_calls


@pytest.mark.parametrize(
    "name", ["GITHUB_REPOSITORY", "GITHUB_WORKFLOW_REF", "GITHUB_REF", "GITHUB_SHA"]
)
def test_bad_worker_scope_stops_before_github(
    scenario: Scenario, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    scenario.sign(scenario.owner_key, tmp_path / "valid")
    monkeypatch.setenv(name, "wrong")
    assert launcher.main(scenario.args) == 2
    assert not scenario.github_calls and not scenario.reached


@pytest.mark.parametrize("phase", ["verify", "consume"])
def test_expiry_transition_blocks_before_credentials(
    scenario: Scenario, tmp_path: Path, phase: str
) -> None:
    scenario.sign(scenario.owner_key, tmp_path / "valid")
    scenario.expire_during = phase
    assert launcher.main(scenario.args) == 2
    assert not scenario.reached
    if phase == "verify":
        assert scenario.events == ["signature verified"]
        assert not scenario.claimed and CLAIM not in scenario.github_calls
    else:
        assert scenario.events == ["signature verified", "claim written", "claim response"]
        assert scenario.claimed and scenario.github_calls.count(CLAIM) == 1


@pytest.mark.parametrize("mode", ["redirect", "unexpected_status", "oversized", "pagination"])
def test_transport_rejects_unsafe_http_responses(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    requests: list[str] = []

    class OfflineHTTPS(HTTPSHandler):
        def https_open(self, req: Request) -> addinfourl:
            requests.append(req.full_url)
            headers = Message()
            if mode == "redirect":
                headers["Location"] = "https://example.invalid/never-follow"
            if mode == "pagination":
                headers["Link"] = '<https://example.invalid/next>; rel="next"'
            code = {"redirect": 302, "unexpected_status": 202}.get(mode, 200)
            raw = b"{}" if mode != "oversized" else b"{}" + b" " * 65535
            response = addinfourl(BytesIO(raw), headers, req.full_url, code)
            response.msg = "Synthetic response"
            return response

    monkeypatch.setattr(
        approval, "build_opener", lambda *handlers: build_opener(*handlers, OfflineHTTPS())
    )
    with pytest.raises(approval.ApprovalRejected):
        approval._github("synthetic")
    assert requests == ["https://api.github.com/synthetic"]


@pytest.mark.parametrize("status", [201, 200, 202, 403, 422])
def test_real_consumption_post_requires_http_201(
    scenario: Scenario, tmp_path: Path, status: int
) -> None:
    scenario.claim_status = status
    scenario.sign(scenario.owner_key, tmp_path / "valid")
    assert launcher.main(scenario.args) == (0 if status == 201 else 2)
    assert scenario.github_calls.count(CLAIM) == 1
    assert scenario.reached == (["credential", "worker"] if status == 201 else [])
    expected = ["signature verified"]
    if status < 400:
        # A correct matching ref/object body still cannot substitute for 201.
        expected.extend(["claim written", "claim response"])
    if status == 201:
        expected.extend(["credential", "worker"])
    assert scenario.events == expected
