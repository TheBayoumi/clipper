"""F11/F12: the adapter validates what GitHub returns, and the tests prove it."""

from __future__ import annotations

import io
import json
from http.client import BadStatusLine, IncompleteRead, LineTooLong, UnknownProtocol
from unittest.mock import Mock
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from clipper.github_identity_refs import GitHubRefs, _NoRedirect
from clipper.identity_store import IdentityError

REF = "refs/clipper-mints/production-request/" + "d" * 64
TAG = "a" * 40
HEAD = "b" * 40
MESSAGE = "record"
ROOT = "https://api.github.com/repos/test-owner/test-repo/git/"


class Response(io.BytesIO):
    def __init__(self, status: int, body: object) -> None:
        super().__init__(json.dumps(body).encode())
        self.status = status


def tag_body(**changes: object) -> dict[str, object]:
    body: dict[str, object] = {
        "sha": TAG,
        "tag": "clipper-identity",
        "message": MESSAGE,
        "object": {"type": "commit", "sha": HEAD},
    }
    body.update(changes)
    return body


def ref_body(**changes: object) -> dict[str, object]:
    body: dict[str, object] = {"ref": REF, "object": {"type": "tag", "sha": TAG}}
    body.update(changes)
    return body


def adapter(monkeypatch: pytest.MonkeyPatch, *responses: object) -> tuple[GitHubRefs, Mock]:
    repo = GitHubRefs("test-owner/test-repo", "synthetic-test-token")
    opener = Mock(side_effect=list(responses))
    monkeypatch.setattr(repo._opener, "open", opener)
    return repo, opener


def test_the_documented_round_trip_uses_exact_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, opener = adapter(
        monkeypatch,
        Response(201, tag_body()),
        Response(201, ref_body()),
        Response(200, ref_body()),
        Response(200, tag_body()),
    )

    assert repo.create_tag(HEAD, MESSAGE) == TAG
    repo.create_ref(REF, TAG)
    assert repo.read_ref(REF) == TAG
    assert repo.read_tag(TAG) == (HEAD, MESSAGE)
    requests: list[Request] = [call.args[0] for call in opener.call_args_list]
    assert [(r.get_method(), r.full_url.removeprefix(ROOT)) for r in requests] == [
        ("POST", "tags"),
        ("POST", "refs"),
        ("GET", "ref/" + REF.removeprefix("refs/")),
        ("GET", "tags/" + TAG),
    ]
    assert all(r.full_url.startswith(ROOT) for r in requests)
    assert json.loads(requests[0].data or b"") == {
        "tag": "clipper-identity",
        "message": MESSAGE,
        "object": HEAD,
        "type": "commit",
    }
    assert json.loads(requests[1].data or b"") == {"ref": REF, "sha": TAG}


@pytest.mark.parametrize(
    "body",
    [
        tag_body(tag="someone-elses-tag"),
        tag_body(message="a different record"),
        tag_body(object={"type": "commit", "sha": "c" * 40}),
        tag_body(object={"type": "blob", "sha": HEAD}),
        tag_body(object={"sha": HEAD}),
        tag_body(object="commit"),
        tag_body(sha="not-a-sha"),
        tag_body(sha=None),
        {k: v for k, v in tag_body().items() if k != "sha"},
        {k: v for k, v in tag_body().items() if k != "tag"},
        {k: v for k, v in tag_body().items() if k != "message"},
        {k: v for k, v in tag_body().items() if k != "object"},
        [],
    ],
)
def test_a_tag_creation_response_for_another_object_is_refused(
    monkeypatch: pytest.MonkeyPatch, body: object
) -> None:
    repo, _ = adapter(monkeypatch, Response(201, body))

    with pytest.raises(IdentityError):
        repo.create_tag(HEAD, MESSAGE)


@pytest.mark.parametrize(
    "body",
    [
        ref_body(ref="refs/clipper-mints/production-request/" + "e" * 64),
        ref_body(object={"type": "commit", "sha": TAG}),
        ref_body(object={"type": "tag", "sha": "c" * 40}),
        ref_body(object="tag"),
        {"ref": REF},
        [],
    ],
)
def test_a_ref_creation_response_for_another_ref_is_refused(
    monkeypatch: pytest.MonkeyPatch, body: object
) -> None:
    repo, _ = adapter(monkeypatch, Response(201, body))

    with pytest.raises(IdentityError):
        repo.create_ref(REF, TAG)


@pytest.mark.parametrize(
    "body",
    [
        {"sha": TAG, "object": {"type": "commit", "sha": HEAD}},
        {"sha": TAG, "object": {"type": "commit", "sha": HEAD}, "message": 5},
        {"sha": "c" * 40, "object": {"type": "commit", "sha": HEAD}, "message": MESSAGE},
        {"sha": TAG, "object": {"type": "blob", "sha": HEAD}, "message": MESSAGE},
        [],
    ],
)
def test_a_tag_lookup_that_does_not_match_is_refused(
    monkeypatch: pytest.MonkeyPatch, body: object
) -> None:
    repo, _ = adapter(monkeypatch, Response(200, body))

    with pytest.raises(IdentityError):
        repo.read_tag(TAG)


def test_a_missing_ref_is_none_only_on_the_lookup_path(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = adapter(monkeypatch, HTTPError("https://api.github.com", 404, "gone", None, None))

    assert repo.read_ref(REF) is None


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (401, "contents: write"),
        (403, "contents: write"),
        (404, "contents: write"),
        (409, "duplicate"),
        (422, "duplicate"),
        (500, "500"),
        (503, "503"),
    ],
)
def test_a_refused_create_never_reports_success(
    monkeypatch: pytest.MonkeyPatch, code: int, message: str
) -> None:
    repo, opener = adapter(monkeypatch, HTTPError("https://api.github.com", code, "x", None, None))

    with pytest.raises(IdentityError, match=message):
        repo.create_ref(REF, TAG)
    assert opener.call_count == 1


@pytest.mark.parametrize("failure", [URLError("down"), TimeoutError(), OSError("reset")])
def test_an_uncertain_write_result_is_refused(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    repo, _ = adapter(monkeypatch, failure)

    with pytest.raises(IdentityError, match="could not be verified"):
        repo.create_tag(HEAD, MESSAGE)


def test_a_write_must_be_confirmed_with_201(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = adapter(monkeypatch, Response(200, tag_body()))

    with pytest.raises(IdentityError, match="did not confirm"):
        repo.create_tag(HEAD, MESSAGE)


def test_a_read_must_be_confirmed_with_200(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = adapter(monkeypatch, Response(201, ref_body()))

    with pytest.raises(IdentityError, match="did not confirm"):
        repo.read_ref(REF)


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_every_redirect_is_refused_by_the_handler(code: int) -> None:
    request = Request(f"{ROOT}refs")  # noqa: S310 - fixed https URL in a test

    assert (
        _NoRedirect().redirect_request(request, None, code, "moved", {}, f"{ROOT}elsewhere") is None
    )


def test_the_adapter_installs_the_redirect_refusing_handler() -> None:
    repo = GitHubRefs("test-owner/test-repo", "synthetic-test-token")

    handlers = [type(handler) for handler in repo._opener.handlers]

    assert _NoRedirect in handlers


def test_a_ref_lookup_rejects_a_different_ref(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = adapter(
        monkeypatch,
        Response(200, ref_body(ref="refs/clipper-mints/production-request/" + "e" * 64)),
    )

    with pytest.raises(IdentityError, match="different ref"):
        repo.read_ref(REF)


@pytest.mark.parametrize("bad_sha", ["not-a-sha", "c" * 39, "C" * 40, None])
def test_a_ref_lookup_rejects_an_invalid_target_sha(
    monkeypatch: pytest.MonkeyPatch, bad_sha: object
) -> None:
    repo, _ = adapter(monkeypatch, Response(200, ref_body(object={"type": "tag", "sha": bad_sha})))

    with pytest.raises(IdentityError):
        repo.read_ref(REF)


def test_a_tag_lookup_rejects_an_invalid_commit_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = adapter(
        monkeypatch, Response(200, tag_body(object={"type": "commit", "sha": "not-a-sha"}))
    )

    with pytest.raises(IdentityError, match="invalid Git object SHA"):
        repo.read_tag(TAG)


@pytest.mark.parametrize("code", [401, 403, 500])
def test_a_failed_lookup_raises_rather_than_returning_none(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    repo, _ = adapter(monkeypatch, HTTPError("https://api.github.com", code, "x", None, None))

    with pytest.raises(IdentityError):
        repo.read_ref(REF)


@pytest.mark.parametrize(
    "ref",
    [
        "refs/heads/main",
        "refs/clipper-mints/../escape",
        "refs/clipper-nonces//double",
        "refs/clipper-grants/1",
    ],
)
def test_a_ref_outside_the_namespaces_never_reaches_the_network(
    monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    repo, opener = adapter(monkeypatch)

    with pytest.raises(IdentityError):
        repo.create_ref(ref, TAG)
    assert opener.call_count == 0


def test_an_oversized_response_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    padding = " " * 70000
    oversized = io.BytesIO((json.dumps(ref_body()) + padding).encode())
    oversized.status = 201
    repo, _ = adapter(monkeypatch, oversized)

    with pytest.raises(IdentityError, match="oversized"):
        repo.create_ref(REF, TAG)


def test_a_ref_lookup_rejects_a_different_ref(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = adapter(
        monkeypatch,
        Response(200, ref_body(ref="refs/clipper-mints/production-request/" + "e" * 64)),
    )

    with pytest.raises(IdentityError, match="different ref"):
        repo.read_ref(REF)


@pytest.mark.parametrize("bad_sha", ["not-a-sha", "c" * 39, "C" * 40, None])
def test_a_ref_lookup_rejects_an_invalid_target_sha(
    monkeypatch: pytest.MonkeyPatch, bad_sha: object
) -> None:
    repo, _ = adapter(monkeypatch, Response(200, ref_body(object={"type": "tag", "sha": bad_sha})))

    with pytest.raises(IdentityError):
        repo.read_ref(REF)


def test_a_tag_lookup_rejects_an_invalid_commit_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = adapter(
        monkeypatch, Response(200, tag_body(object={"type": "commit", "sha": "not-a-sha"}))
    )

    with pytest.raises(IdentityError, match="invalid Git object SHA"):
        repo.read_tag(TAG)


@pytest.mark.parametrize("code", [401, 403, 500])
def test_a_failed_lookup_raises_rather_than_returning_none(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    repo, _ = adapter(monkeypatch, HTTPError("https://api.github.com", code, "x", None, None))

    with pytest.raises(IdentityError):
        repo.read_ref(REF)


@pytest.mark.parametrize(
    "ref",
    [
        "refs/heads/main",
        "refs/clipper-mints/../escape",
        "refs/clipper-nonces//double",
        "refs/clipper-grants/1",
    ],
)
def test_a_ref_outside_the_namespaces_never_reaches_the_network(
    monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    repo, opener = adapter(monkeypatch)

    with pytest.raises(IdentityError):
        repo.create_ref(ref, TAG)
    assert opener.call_count == 0


def test_an_oversized_response_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    padding = " " * 70000
    oversized = io.BytesIO((json.dumps(ref_body()) + padding).encode())
    oversized.status = 201
    repo, _ = adapter(monkeypatch, oversized)

    with pytest.raises(IdentityError, match="oversized"):
        repo.create_ref(REF, TAG)


def test_a_response_that_ended_early_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    short = Response(201, ref_body())
    short.length = 32
    repo, _ = adapter(monkeypatch, short)

    with pytest.raises(IdentityError, match="incomplete"):
        repo.create_ref(REF, TAG)


def test_an_incomplete_read_is_classified_as_unverifiable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Truncated(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            raise IncompleteRead(b"partial")

    repo, _ = adapter(monkeypatch, Truncated())

    with pytest.raises(IdentityError, match="could not be verified"):
        repo.create_tag(HEAD, MESSAGE)


def test_a_response_exactly_at_the_limit_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps(ref_body()).encode()
    at_limit = io.BytesIO(body + b" " * (65536 - len(body)))
    at_limit.status = 201
    repo, _ = adapter(monkeypatch, at_limit)

    repo.create_ref(REF, TAG)


def test_a_ref_lookup_rejects_a_different_ref(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = adapter(
        monkeypatch,
        Response(200, ref_body(ref="refs/clipper-mints/production-request/" + "e" * 64)),
    )

    with pytest.raises(IdentityError, match="different ref"):
        repo.read_ref(REF)


@pytest.mark.parametrize("bad_sha", ["not-a-sha", "c" * 39, "C" * 40, None])
def test_a_ref_lookup_rejects_an_invalid_target_sha(
    monkeypatch: pytest.MonkeyPatch, bad_sha: object
) -> None:
    repo, _ = adapter(monkeypatch, Response(200, ref_body(object={"type": "tag", "sha": bad_sha})))

    with pytest.raises(IdentityError):
        repo.read_ref(REF)


def test_a_tag_lookup_rejects_an_invalid_commit_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = adapter(
        monkeypatch, Response(200, tag_body(object={"type": "commit", "sha": "not-a-sha"}))
    )

    with pytest.raises(IdentityError, match="invalid Git object SHA"):
        repo.read_tag(TAG)


@pytest.mark.parametrize("code", [401, 403, 500])
def test_a_failed_lookup_raises_rather_than_returning_none(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    repo, _ = adapter(monkeypatch, HTTPError("https://api.github.com", code, "x", None, None))

    with pytest.raises(IdentityError):
        repo.read_ref(REF)


@pytest.mark.parametrize(
    "ref",
    [
        "refs/heads/main",
        "refs/clipper-mints/../escape",
        "refs/clipper-nonces//double",
        "refs/clipper-grants/1",
    ],
)
def test_a_ref_outside_the_namespaces_never_reaches_the_network(
    monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    repo, opener = adapter(monkeypatch)

    with pytest.raises(IdentityError):
        repo.create_ref(ref, TAG)
    assert opener.call_count == 0


def test_an_oversized_response_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    padding = " " * 70000
    oversized = io.BytesIO((json.dumps(ref_body()) + padding).encode())
    oversized.status = 201
    repo, _ = adapter(monkeypatch, oversized)

    with pytest.raises(IdentityError, match="oversized"):
        repo.create_ref(REF, TAG)


def test_a_ref_lookup_rejects_a_different_ref(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = adapter(
        monkeypatch,
        Response(200, ref_body(ref="refs/clipper-mints/production-request/" + "e" * 64)),
    )

    with pytest.raises(IdentityError, match="different ref"):
        repo.read_ref(REF)


@pytest.mark.parametrize("bad_sha", ["not-a-sha", "c" * 39, "C" * 40, None])
def test_a_ref_lookup_rejects_an_invalid_target_sha(
    monkeypatch: pytest.MonkeyPatch, bad_sha: object
) -> None:
    repo, _ = adapter(monkeypatch, Response(200, ref_body(object={"type": "tag", "sha": bad_sha})))

    with pytest.raises(IdentityError):
        repo.read_ref(REF)


def test_a_tag_lookup_rejects_an_invalid_commit_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = adapter(
        monkeypatch, Response(200, tag_body(object={"type": "commit", "sha": "not-a-sha"}))
    )

    with pytest.raises(IdentityError, match="invalid Git object SHA"):
        repo.read_tag(TAG)


@pytest.mark.parametrize("code", [401, 403, 500])
def test_a_failed_lookup_raises_rather_than_returning_none(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    repo, _ = adapter(monkeypatch, HTTPError("https://api.github.com", code, "x", None, None))

    with pytest.raises(IdentityError):
        repo.read_ref(REF)


@pytest.mark.parametrize(
    "ref",
    [
        "refs/heads/main",
        "refs/clipper-mints/../escape",
        "refs/clipper-nonces//double",
        "refs/clipper-grants/1",
    ],
)
def test_a_ref_outside_the_namespaces_never_reaches_the_network(
    monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    repo, opener = adapter(monkeypatch)

    with pytest.raises(IdentityError):
        repo.create_ref(ref, TAG)
    assert opener.call_count == 0


def test_an_oversized_response_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    padding = " " * 70000
    oversized = io.BytesIO((json.dumps(ref_body()) + padding).encode())
    oversized.status = 201
    repo, _ = adapter(monkeypatch, oversized)

    with pytest.raises(IdentityError, match="oversized"):
        repo.create_ref(REF, TAG)


def test_a_response_that_ended_early_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    short = Response(201, ref_body())
    short.length = 32
    repo, _ = adapter(monkeypatch, short)

    with pytest.raises(IdentityError, match="incomplete"):
        repo.create_ref(REF, TAG)


def test_an_incomplete_read_is_classified_as_unverifiable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Truncated(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            raise IncompleteRead(b"partial")

    repo, _ = adapter(monkeypatch, Truncated())

    with pytest.raises(IdentityError, match="could not be verified"):
        repo.create_tag(HEAD, MESSAGE)


def test_a_response_exactly_at_the_limit_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps(ref_body()).encode()
    at_limit = io.BytesIO(body + b" " * (65536 - len(body)))
    at_limit.status = 201
    repo, _ = adapter(monkeypatch, at_limit)

    repo.create_ref(REF, TAG)


def test_a_response_that_ended_early_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    short = Response(201, ref_body())
    short.length = 32
    repo, _ = adapter(monkeypatch, short)

    with pytest.raises(IdentityError, match="incomplete"):
        repo.create_ref(REF, TAG)


def test_an_incomplete_read_is_classified_as_unverifiable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Truncated(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            raise IncompleteRead(b"partial")

    repo, _ = adapter(monkeypatch, Truncated())

    with pytest.raises(IdentityError, match="could not be verified"):
        repo.create_tag(HEAD, MESSAGE)


def test_a_response_exactly_at_the_limit_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps(ref_body()).encode()
    at_limit = io.BytesIO(body + b" " * (65536 - len(body)))
    at_limit.status = 201
    repo, _ = adapter(monkeypatch, at_limit)

    repo.create_ref(REF, TAG)
