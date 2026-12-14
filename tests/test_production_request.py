"""FP-11: the request file alone authorises nothing without a nonce bound to the head."""

from __future__ import annotations

import hashlib

import pytest

from clipper import production_request
from clipper.budgets import CeilingError
from clipper.identity_store import IdentityError, Mint, Purpose, mint

HEAD = "a" * 40
DIGEST = "c" * 64
NOW = 2000
TAG = "clipper-hilp-20261213"
ALLOWED = frozenset({"main", TAG})


class Repository:
    def __init__(self) -> None:
        self.tags: dict[str, tuple[str, str]] = {}
        self.refs: dict[str, str] = {}

    def create_tag(self, head: str, message: str) -> str:
        sha = hashlib.sha256(f"{head}:{message}".encode()).hexdigest()[:40]
        self.tags[sha] = head, message
        return sha

    def create_ref(self, ref: str, tag_sha: str) -> None:
        if ref in self.refs:
            raise IdentityError("ref already exists")
        self.refs[ref] = tag_sha

    def read_ref(self, ref: str) -> str | None:
        return self.refs.get(ref)

    def read_tag(self, sha: str) -> tuple[str, str]:
        return self.tags[sha]


class Runs(dict[int, Mint]):
    def read_mint(self, run_id: int) -> Mint:
        if run_id not in self:
            raise IdentityError("minting run evidence missing")
        return self[run_id]


@pytest.fixture
def issued() -> tuple[Repository, Runs, Mint]:
    repo = Repository()
    record = mint(repo, Purpose.PRODUCTION_REQUEST, DIGEST, HEAD, run_id=1, now=NOW)
    return repo, Runs({1: record}), record


def request(nonce: object, **changes: object) -> dict[str, object]:
    body: dict[str, object] = {
        "enabled": True,
        "confirm_production": True,
        "request_nonce": nonce,
        "max_gpu_seconds": 21600,
        "max_estimated_usd": 10,
    }
    body.update(changes)
    return body


def authorise(
    repo: Repository,
    runs: Runs,
    record: Mint,
    body: dict[str, object],
    *,
    head: str = HEAD,
    ref: str = TAG,
    allowed: frozenset[str] = ALLOWED,
    now: int = NOW,
) -> production_request.AuthorizedRequest:
    return production_request.authorize_production_request(
        body,
        head=head,
        ref=ref,
        allowed_refs=allowed,
        record=record,
        repo=repo,
        evidence=runs,
        consuming_run_id=7,
        now=now,
        max_age_seconds=10,
    )


def test_a_bound_nonce_authorises_one_run_with_both_ceilings(
    issued: tuple[Repository, Runs, Mint],
) -> None:
    repo, runs, record = issued
    result = authorise(repo, runs, record, request(record.nonce))

    assert result.head == HEAD
    assert result.nonce == record.nonce
    assert result.ceilings.max_gpu_seconds == 21600
    assert result.ceilings.max_estimated_usd == 10
    assert repo.read_ref(result.consumption.consumption_ref) is not None


def test_the_same_request_authorises_only_once(issued: tuple[Repository, Runs, Mint]) -> None:
    repo, runs, record = issued
    authorise(repo, runs, record, request(record.nonce))

    with pytest.raises(IdentityError, match="already exists"):
        authorise(repo, runs, record, request(record.nonce))


@pytest.mark.parametrize("nonce", [None, "", "   ", 12, True])
def test_the_request_file_alone_authorises_nothing(
    issued: tuple[Repository, Runs, Mint], nonce: object
) -> None:
    repo, runs, record = issued

    with pytest.raises(production_request.RequestError, match="carries no nonce"):
        authorise(repo, runs, record, request(nonce))
    assert repo.refs == {record.ref: repo.read_ref(record.ref)}


def test_a_nonce_minted_for_another_commit_authorises_nothing(
    issued: tuple[Repository, Runs, Mint],
) -> None:
    repo, runs, record = issued

    with pytest.raises(production_request.RequestError, match="bound to another commit"):
        authorise(repo, runs, record, request(record.nonce), head="b" * 40)


def test_a_nonce_minted_for_another_purpose_authorises_nothing(
    issued: tuple[Repository, Runs, Mint],
) -> None:
    repo, runs, _ = issued
    other = mint(repo, Purpose.CI_CORRELATION, DIGEST, HEAD, run_id=2, now=NOW)
    runs[2] = other

    with pytest.raises(production_request.RequestError, match="another purpose"):
        authorise(repo, runs, other, request(other.nonce))


def test_a_request_nonce_that_does_not_match_the_mint_authorises_nothing(
    issued: tuple[Repository, Runs, Mint],
) -> None:
    repo, runs, record = issued

    with pytest.raises(production_request.RequestError, match="does not match the minted nonce"):
        authorise(repo, runs, record, request(f"{record.nonce}0"))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"enabled": False}, "not enabled"),
        ({"enabled": "true"}, "not enabled"),
        ({"confirm_production": False}, "not confirmed"),
        ({"confirm_production": None}, "not confirmed"),
    ],
)
def test_an_unconfirmed_or_disabled_request_authorises_nothing(
    issued: tuple[Repository, Runs, Mint], changes: dict[str, object], message: str
) -> None:
    repo, runs, record = issued

    with pytest.raises(production_request.RequestError, match=message):
        authorise(repo, runs, record, request(record.nonce, **changes))


def test_a_push_that_introduces_the_marker_on_another_ref_authorises_nothing(
    issued: tuple[Repository, Runs, Mint],
) -> None:
    repo, runs, record = issued

    with pytest.raises(production_request.RequestError, match="not allowed to start production"):
        authorise(repo, runs, record, request(record.nonce), ref="feature/unreviewed")


def test_an_unenforceable_ceiling_does_not_spend_the_nonce(
    issued: tuple[Repository, Runs, Mint],
) -> None:
    repo, runs, record = issued
    body = request(record.nonce, max_gpu_seconds=-1)

    with pytest.raises(CeilingError, match="max_gpu_seconds"):
        authorise(repo, runs, record, body)
    assert repo.read_ref(record.consumption_ref) is None

    result = authorise(repo, runs, record, request(record.nonce))
    assert result.ceilings.max_gpu_seconds == 21600


@pytest.mark.parametrize("head", ["", "abc", "A" * 40, HEAD + "0"])
def test_a_head_that_is_not_a_commit_authorises_nothing(
    issued: tuple[Repository, Runs, Mint], head: str
) -> None:
    repo, runs, record = issued

    with pytest.raises(production_request.RequestError, match="head SHA"):
        authorise(repo, runs, record, request(record.nonce), head=head)
