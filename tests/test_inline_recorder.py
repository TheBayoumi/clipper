"""Extract the recorder's inline script from the workflow and run it.

These tests do not test a copy. The code they execute is read out of the workflow
file that would land on main, so the file and its tests cannot drift apart.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

WORKFLOW = (
    Path(__file__).resolve().parents[1] / ".github" / "workflows" / "production-authorisation.yml"
)
SHA = "a" * 40
DIGEST = "b" * 64
OWNER = 107598562
APPROVED = f"/clipper approve-production\nrequest_sha256={DIGEST}"


def inline_script(job: str = "record-invalidations") -> str:
    document = yaml.safe_load(WORKFLOW.read_text())
    run = document["jobs"][job]["steps"][0]["run"]
    return run.split("python3 - <<'PY'", 1)[1].split("\nPY", 1)[0]


class FakeGitHub:
    def __init__(self, comments: list[dict[str, object]], refs: list[str]) -> None:
        self.comments = comments
        self.refs = list(refs)
        self.created: list[dict[str, object]] = []
        self.fail_on: set[str] = set()
        self.fail_post: set[str] = set()
        self.existing_refs: set[str] = set()
        self.dispatches: list[dict[str, object]] = []
        self.dispatches: list[dict[str, object]] = []
        self.existing_refs: set[str] = set()
        self.dispatches: list[dict[str, object]] = []
        self.dispatches: list[dict[str, object]] = []
        self.fail_post: set[str] = set()
        self.existing_refs: set[str] = set()
        self.dispatches: list[dict[str, object]] = []
        self.dispatches: list[dict[str, object]] = []
        self.existing_refs: set[str] = set()
        self.dispatches: list[dict[str, object]] = []
        self.dispatches: list[dict[str, object]] = []

    def handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                return

            def _send(self, status: int, payload: object) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if any(bad in path for bad in fake.fail_on):
                    self._send(500, {"message": "boom"})
                    return
                if path.endswith("/comments"):
                    # Honour the page the caller asked for, so a collection that
                    # needs a second page really is served in two.
                    query = self.path.split("?", 1)[1] if "?" in self.path else ""
                    params = dict(part.split("=", 1) for part in query.split("&") if "=" in part)
                    page = int(params.get("page", "1"))
                    per_page = int(params.get("per_page", "100"))
                    start = (page - 1) * per_page
                    self._send(200, fake.comments[start : start + per_page])
                    return
                if "/git/matching-refs/" in path:
                    tail = path.split("/git/matching-refs/", 1)[1]
                    prefix = "refs/" + tail
                    self._send(200, [{"ref": ref} for ref in fake.refs if ref.startswith(prefix)])
                    return
                if "/git/ref/" in path and "/git/refs" not in path:
                    wanted = path.split("/git/ref/", 1)[1]
                    if wanted in fake.existing_refs or f"refs/{wanted}" in fake.existing_refs:
                        self._send(
                            200, {"ref": f"refs/{wanted}", "object": {"type": "commit", "sha": SHA}}
                        )
                        return
                    self._send(404, {"message": "not found"})
                    return
                if path.endswith("/git/ref/heads/main"):
                    self._send(200, {"object": {"type": "commit", "sha": SHA}})
                    return
                if "/git/ref/" in path and "/git/refs" not in path:
                    wanted = path.split("/git/ref/", 1)[1]
                    if wanted in fake.existing_refs or f"refs/{wanted}" in fake.existing_refs:
                        self._send(
                            200, {"ref": f"refs/{wanted}", "object": {"type": "commit", "sha": SHA}}
                        )
                        return
                    self._send(404, {"message": "not found"})
                    return
                if path.endswith("/repos/test-owner/test-repo"):
                    self._send(200, {"default_branch": "main"})
                    return
                self._send(404, {"message": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                path = self.path.split("?", 1)[0]
                if path.endswith("/graphql"):
                    # The second source's edit evidence, as the real API reports it.
                    self._send(200, {"data": {"node": {"lastEditedAt": fake.last_edited_at}}})
                    return
                if "/actions/workflows/" in self.path and self.path.endswith("/dispatches"):
                    fake.dispatches.append(payload)
                    self._send(204, {})
                    return
                if path.endswith("/graphql"):
                    # The second source's edit evidence, as the real API reports it.
                    self._send(200, {"data": {"node": {"lastEditedAt": fake.last_edited_at}}})
                    return
                if "/actions/workflows/" in self.path and self.path.endswith("/dispatches"):
                    fake.dispatches.append(payload)
                    self._send(204, {})
                    return
                ref = payload.get("ref", "")
                if any(bad in ref for bad in fake.fail_post):
                    self._send(500, {"message": "boom"})
                    return
                if ref in fake.refs:
                    self._send(422, {"message": "already exists"})
                    return
                fake.refs.append(ref)
                fake.created.append(payload)
                self._send(201, payload)

        return Handler


@pytest.fixture(name="serve")
def serve_fixture() -> Iterator[Callable[[FakeGitHub], str]]:
    servers: list[ThreadingHTTPServer] = []

    def start(fake: FakeGitHub) -> str:
        server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()


def run_inline(
    url: str,
    tmp_path: Path,
    *,
    job: str = "record-invalidations",
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    script = tmp_path / "inline-job-under-test.py"
    script.write_text(inline_script(job))
    env = {
        "GITHUB_API_URL": url,
        "GITHUB_REPOSITORY": "test-owner/test-repo",
        "GH_TOKEN": "synthetic",
        "APPROVAL_OWNER_ID": str(OWNER),
        "LIVENESS_MINUTES": "60",
        "PATH": "/usr/bin:/bin",
    }
    env.update(extra_env or {})
    return subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )


def comment(
    body: str = APPROVED,
    *,
    comment_id: int = 3011223344,
    created: str = "2026-12-14T11:00:00Z",
    edit_metadata: bool = True,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": comment_id,
        "user": {"id": OWNER},
        "commit_id": SHA,
        "body": body,
        "created_at": created,
        "updated_at": created,
        "node_id": f"IC_kwDOAA{comment_id}",
    }
    if edit_metadata:
        payload["user_content_edits"] = []
        payload["last_edited_at"] = None
    return payload


REVOKE = comment(
    "/clipper revoke-production approval_id=3011223344",
    comment_id=3011223401,
    created="2026-12-14T11:10:00Z",
)
FRESH_MARKER = f"refs/clipper-invalidation-markers/{int(time.time())}"


def test_the_script_is_embedded_in_the_workflow() -> None:
    script = inline_script()

    assert "class Refuse" in script
    assert "refs/clipper-invalidations/" in script
    assert "import clipper" not in script


def test_a_revoke_is_recorded_by_the_inline_job(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment(), REVOKE], [FRESH_MARKER])

    result = run_inline(serve(fake), tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "refs/clipper-invalidations/3011223344" in [item["ref"] for item in fake.created]


def test_a_clean_approval_records_no_invalidation(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], [FRESH_MARKER])

    result = run_inline(serve(fake), tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert [item["ref"] for item in fake.created] == [
        ref
        for ref in [item["ref"] for item in fake.created]
        if ref.startswith("refs/clipper-invalidation-markers/")
    ]


def test_a_comment_shaped_the_way_github_sends_it_is_accepted(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    """C4-F05: GitHub sends no edit fields, and a legitimate comment is not refused.

    The previous behaviour refused every comment that carried neither
    user_content_edits nor last_edited_at, which is every real commit comment.
    """
    fake = FakeGitHub([comment(edit_metadata=False)], [FRESH_MARKER])

    result = run_inline(serve(fake), tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr


def test_an_edit_only_the_second_source_shows_is_refused(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    """C4-F05: one source cannot hide an edit the other shows."""
    fake = FakeGitHub([comment(edit_metadata=False)], bootstrap_and_marker())
    fake.last_edited_at = utc_stamp(-600)

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    # An edit is not missing evidence: the comment is simply not an approval.
    assert "no current approval" in result.stdout
    assert fake.created == []


def test_a_command_on_a_later_page_is_still_seen(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    """C4-F09: a full page means another page, and the collection is complete."""
    filler = [
        comment(body="a note from the owner", comment_id=3011225000 + index) for index in range(100)
    ]
    # The approval is on the first page and its revoke on the second.
    fake = FakeGitHub([comment(), *filler, REVOKE], bootstrap_and_marker())

    result = run_inline(serve(fake), tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "refs/clipper-invalidations/3011223344" in [item["ref"] for item in fake.created]


def test_a_failed_listing_refuses_the_whole_pass(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], [FRESH_MARKER])
    fake.fail_on = {"/comments"}

    result = run_inline(serve(fake), tmp_path)

    assert result.returncode == 1
    assert fake.created == []


def test_a_stale_marker_publishes_a_gap_before_the_marker(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], ["refs/clipper-invalidation-markers/1000000000"])

    result = run_inline(serve(fake), tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    created = [item["ref"] for item in fake.created]
    assert created[0].startswith("refs/clipper-invalidation-gaps/")
    assert created[-1].startswith("refs/clipper-invalidation-markers/")
    assert len(created) == 2


def test_a_first_run_records_a_bootstrap_cutoff(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], [])

    result = run_inline(serve(fake), tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    created = [item["ref"] for item in fake.created]
    assert created[0].startswith("refs/clipper-invalidation-gaps/bootstrap-")


def test_an_already_recorded_invalidation_is_not_duplicated(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment(), REVOKE], [FRESH_MARKER, "refs/clipper-invalidations/3011223344"])

    result = run_inline(serve(fake), tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "refs/clipper-invalidations/3011223344" not in [item["ref"] for item in fake.created]


def test_a_failed_gap_publication_never_refreshes_the_marker(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], ["refs/clipper-invalidation-markers/1000000000"])
    fake.fail_post = {"refs/clipper-invalidation-gaps/"}

    result = run_inline(serve(fake), tmp_path)

    assert result.returncode == 1
    assert [item["ref"] for item in fake.created] == []


def test_a_failed_gap_publication_never_refreshes_the_marker(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], ["refs/clipper-invalidation-markers/1000000000"])
    fake.fail_post = {"refs/clipper-invalidation-gaps/"}

    result = run_inline(serve(fake), tmp_path)

    assert result.returncode == 1
    assert [item["ref"] for item in fake.created] == []


def authorise_env(sha: str = SHA, digest: str = DIGEST) -> dict[str, str]:
    return {
        "APPROVED_SHA": sha,
        "REQUEST_SHA256": digest,
        "GITHUB_RUN_ID": "42",
        "GITHUB_RUN_ATTEMPT": "1",
    }


def bootstrap_and_marker() -> list[str]:
    return [
        f"refs/clipper-invalidation-gaps/bootstrap-{int(time.time()) - 86400}",
        FRESH_MARKER,
    ]


def test_the_authorise_job_is_in_the_same_workflow() -> None:
    assert "class Refuse" in inline_script("authorise")
    assert "import clipper" not in inline_script("authorise")


def test_authorisation_refuses_without_a_liveness_marker(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()], [f"refs/clipper-invalidation-gaps/bootstrap-{int(time.time()) - 86400}"]
    )

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "never completed a pass" in result.stdout


def test_authorisation_refuses_a_stale_marker(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()],
        [
            f"refs/clipper-invalidation-gaps/bootstrap-{int(time.time()) - 86400}",
            "refs/clipper-invalidation-markers/1000000000",
        ],
    )

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "stale" in result.stdout


def test_authorisation_refuses_without_a_bootstrap_record(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], [FRESH_MARKER])

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "bootstrap" in result.stdout


def test_authorisation_refuses_a_revoked_approval(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment(), REVOKE], bootstrap_and_marker())

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "no current approval" in result.stdout


def test_authorisation_refuses_a_digest_that_does_not_match(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], bootstrap_and_marker())

    result = run_inline(
        serve(fake), tmp_path, job="authorise", extra_env=authorise_env(digest="c" * 64)
    )

    assert result.returncode == 1
    assert "different request digest" in result.stdout


def test_authorisation_refuses_an_approval_the_ledger_holds(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()], bootstrap_and_marker() + ["refs/clipper-invalidations/3011223344"]
    )

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "invalidated" in result.stdout


def test_authorisation_refuses_a_second_reservation(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()],
        bootstrap_and_marker() + ["refs/clipper-mints/production-request/3011223344"],
    )
    fake.existing_refs = {"refs/clipper-mints/production-request/3011223344"}

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "reservation already exists" in result.stdout


def test_authorisation_creates_the_reservation(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], bootstrap_and_marker())

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 0, result.stdout + result.stderr
    created = [item["ref"] for item in fake.created]
    assert "refs/clipper-mints/production-request/3011223344" in created


def authorise_env(sha: str = SHA, digest: str = DIGEST) -> dict[str, str]:
    return {
        "APPROVED_SHA": sha,
        "REQUEST_SHA256": digest,
        "GITHUB_RUN_ID": "42",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_WORKFLOW_REF": (
            "test-owner/test-repo/.github/workflows/production-authorisation.yml@refs/heads/main"
        ),
    }


def bootstrap_and_marker() -> list[str]:
    return [
        f"refs/clipper-invalidation-gaps/bootstrap-{int(time.time()) - 86400}",
        FRESH_MARKER,
    ]


def test_the_authorise_job_is_in_the_same_workflow() -> None:
    assert "class Refuse" in inline_script("authorise")
    assert "import clipper" not in inline_script("authorise")


def test_authorisation_refuses_without_a_liveness_marker(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()], [f"refs/clipper-invalidation-gaps/bootstrap-{int(time.time()) - 86400}"]
    )

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "never completed a pass" in result.stdout


def test_authorisation_refuses_a_stale_marker(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()],
        [
            f"refs/clipper-invalidation-gaps/bootstrap-{int(time.time()) - 86400}",
            "refs/clipper-invalidation-markers/1000000000",
        ],
    )

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "stale" in result.stdout


def test_authorisation_refuses_without_a_bootstrap_record(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], [FRESH_MARKER])

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "bootstrap" in result.stdout


def test_authorisation_refuses_a_revoked_approval(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment(), REVOKE], bootstrap_and_marker())

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "no current approval" in result.stdout


def test_authorisation_refuses_a_digest_that_does_not_match(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], bootstrap_and_marker())

    result = run_inline(
        serve(fake), tmp_path, job="authorise", extra_env=authorise_env(digest="c" * 64)
    )

    assert result.returncode == 1
    assert "different request digest" in result.stdout


def test_authorisation_refuses_an_approval_the_ledger_holds(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()], bootstrap_and_marker() + ["refs/clipper-invalidations/3011223344"]
    )

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "invalidated" in result.stdout


def test_authorisation_refuses_a_second_reservation(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()], bootstrap_and_marker() + ["refs/clipper-mints/production-request/3011223344"]
    )
    fake.existing_refs = {"refs/clipper-mints/production-request/3011223344"}

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "reservation already exists" in result.stdout


def test_authorisation_creates_the_reservation(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], bootstrap_and_marker())

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 0, result.stdout + result.stderr
    assert "refs/clipper-mints/production-request/3011223344" in [
        item["ref"] for item in fake.created
    ]


def test_both_inline_jobs_agree_on_what_is_invalidated(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    """Differential check: the recorder and the authoriser read the same rules.

    The two jobs cannot share code in one workflow file, so the guard against
    drift is this test: the same fixtures, through both extracted scripts, must
    produce the same invalidation set.
    """
    cases = [
        [comment()],
        [comment(), REVOKE],
        [
            comment(),
            comment(
                "/clipper approve-production\nrequest_sha256=" + "c" * 64,
                comment_id=3011223402,
                created="2026-12-14T11:05:00Z",
            ),
        ],
    ]

    for case in cases:
        recorder_fake = FakeGitHub(case, [FRESH_MARKER])
        recorder_result = run_inline(serve(recorder_fake), tmp_path)
        assert recorder_result.returncode == 0, recorder_result.stdout
        recorder_created = {
            item["ref"]
            for item in recorder_fake.created
            if str(item["ref"]).startswith("refs/clipper-invalidations/")
        }

        authoriser_fake = FakeGitHub(case, bootstrap_and_marker())
        run_inline(serve(authoriser_fake), tmp_path, job="authorise", extra_env=authorise_env())
        authoriser_created = {
            item["ref"]
            for item in authoriser_fake.created
            if str(item["ref"]).startswith("refs/clipper-invalidations/")
        }

        assert recorder_created == authoriser_created


def test_both_inline_jobs_agree_on_what_is_invalidated(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    """Differential check: the recorder and the authoriser read the same rules.

    The two jobs cannot share code in one workflow file, so the guard against drift
    is this test: the same fixtures, through both extracted scripts, must produce the
    same invalidation set.
    """
    cases = [
        [comment()],
        [comment(), REVOKE],
        [
            comment(),
            comment(
                "/clipper approve-production\nrequest_sha256=" + "c" * 64,
                comment_id=3011223402,
                created="2026-12-14T11:05:00Z",
            ),
        ],
    ]

    for case in cases:
        recorder_fake = FakeGitHub(case, [FRESH_MARKER])
        recorder_result = run_inline(serve(recorder_fake), tmp_path)
        assert recorder_result.returncode == 0, recorder_result.stdout
        recorder_created = {
            item["ref"]
            for item in recorder_fake.created
            if str(item["ref"]).startswith("refs/clipper-invalidations/")
        }

        authoriser_fake = FakeGitHub(case, bootstrap_and_marker())
        run_inline(serve(authoriser_fake), tmp_path, job="authorise", extra_env=authorise_env())
        authoriser_created = {
            item["ref"]
            for item in authoriser_fake.created
            if str(item["ref"]).startswith("refs/clipper-invalidations/")
        }

        assert recorder_created == authoriser_created


RESERVATION = "refs/clipper-mints/production-request/3011223344"
GRANT = "refs/clipper-grants/3011223344"


def dispatch_env(attempt: str = "1") -> dict[str, str]:
    return {
        "APPROVED_SHA": SHA,
        "REQUEST_SHA256": DIGEST,
        "GITHUB_RUN_ATTEMPT": attempt,
        "GITHUB_RUN_ID": "99",
        "PRODUCTION_WORKFLOW": "production-pipeline.yml",
    }


def dispatch_ready_refs() -> list[str]:
    return [RESERVATION, GRANT]


def test_a_rerun_of_the_dispatch_job_is_refused(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], dispatch_ready_refs())

    result = run_inline(
        serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env(attempt="2")
    )

    assert result.returncode == 1
    assert "first attempt" in result.stdout
    assert fake.dispatches == []


def test_dispatch_refuses_without_a_reservation(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], [GRANT])

    result = run_inline(serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env())

    assert result.returncode == 1
    assert "exactly one reservation" in result.stdout
    assert fake.dispatches == []


def test_dispatch_refuses_when_the_grant_is_revoked(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()], dispatch_ready_refs() + ["refs/clipper-grant-revocations/3011223344"]
    )

    result = run_inline(serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env())

    assert result.returncode == 1
    assert "revoked" in result.stdout
    assert fake.dispatches == []


def test_dispatch_refuses_without_a_grant(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], [RESERVATION])

    result = run_inline(serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env())

    assert result.returncode == 1
    assert "no grant" in result.stdout
    assert fake.dispatches == []


def test_dispatch_refuses_a_spent_dispatch_tag(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()], dispatch_ready_refs() + ["refs/tags/clipper-dispatch/3011223344"]
    )
    fake.existing_refs = {"refs/tags/clipper-dispatch/3011223344"}

    result = run_inline(serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env())

    assert result.returncode == 1
    assert "already exists" in result.stdout
    assert fake.dispatches == []


def test_dispatch_publishes_the_tag_before_dispatching(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], dispatch_ready_refs())

    result = run_inline(serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env())

    assert result.returncode == 0, result.stdout + result.stderr
    created = [item["ref"] for item in fake.created]
    assert created == ["refs/tags/clipper-dispatch/3011223344"]
    assert len(fake.dispatches) == 1
    inputs = fake.dispatches[0]["inputs"]
    assert inputs["dispatch_tag"] == "refs/tags/clipper-dispatch/3011223344"
    assert inputs["approval_id"] == "3011223344"


RESERVATION = "refs/clipper-mints/production-request/3011223344"
GRANT = "refs/clipper-grants/3011223344"


def dispatch_env(attempt: str = "1") -> dict[str, str]:
    return {
        "APPROVED_SHA": SHA,
        "REQUEST_SHA256": DIGEST,
        "GITHUB_RUN_ATTEMPT": attempt,
        "GITHUB_RUN_ID": "99",
        "PRODUCTION_WORKFLOW": "production-pipeline.yml",
    }


def dispatch_ready_refs() -> list[str]:
    return [RESERVATION, GRANT]


def test_a_rerun_of_the_dispatch_job_is_refused(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], dispatch_ready_refs())

    result = run_inline(
        serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env(attempt="2")
    )

    assert result.returncode == 1
    assert "first attempt" in result.stdout
    assert fake.dispatches == []


def test_dispatch_refuses_without_a_reservation(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], [GRANT])

    result = run_inline(serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env())

    assert result.returncode == 1
    assert "exactly one reservation" in result.stdout
    assert fake.dispatches == []


def test_dispatch_refuses_when_the_grant_is_revoked(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()], [*dispatch_ready_refs(), "refs/clipper-grant-revocations/3011223344"]
    )

    result = run_inline(serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env())

    assert result.returncode == 1
    assert "revoked" in result.stdout
    assert fake.dispatches == []


def test_dispatch_refuses_without_a_grant(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], [RESERVATION])

    result = run_inline(serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env())

    assert result.returncode == 1
    assert "no grant" in result.stdout
    assert fake.dispatches == []


def test_dispatch_refuses_a_spent_dispatch_tag(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub(
        [comment()], [*dispatch_ready_refs(), "refs/tags/clipper-dispatch/3011223344"]
    )
    fake.existing_refs = {"refs/tags/clipper-dispatch/3011223344"}

    result = run_inline(serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env())

    assert result.returncode == 1
    assert "already exists" in result.stdout
    assert fake.dispatches == []


def test_dispatch_publishes_the_tag_before_dispatching(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], dispatch_ready_refs())

    result = run_inline(serve(fake), tmp_path, job="dispatch-production", extra_env=dispatch_env())

    assert result.returncode == 0, result.stdout + result.stderr
    assert [item["ref"] for item in fake.created] == ["refs/tags/clipper-dispatch/3011223344"]
    assert len(fake.dispatches) == 1
    inputs = fake.dispatches[0]["inputs"]
    assert inputs["dispatch_tag"] == "refs/tags/clipper-dispatch/3011223344"
    assert inputs["approval_id"] == "3011223344"


def test_authorisation_publishes_the_grant_after_the_reservation(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], bootstrap_and_marker())

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 0, result.stdout + result.stderr
    created = [item["ref"] for item in fake.created]
    assert created == [
        "refs/clipper-mints/production-request/3011223344",
        "refs/clipper-grants/3011223344",
    ]
    grant = json.loads(result.stdout)["grant"]
    assert grant["approval_id"] == "3011223344"
    assert grant["reservation_ref"] == "refs/clipper-mints/production-request/3011223344"
    assert grant["mint_nonce"] == json.loads(result.stdout)["reservation"]["mint_nonce"]
    assert grant["issued_at"] < grant["expires_at"]


def test_authorisation_refuses_when_a_grant_already_exists(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], [*bootstrap_and_marker(), "refs/clipper-grants/3011223344"])
    fake.existing_refs = {"refs/clipper-grants/3011223344"}

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "grant already exists" in result.stdout


def test_authorisation_publishes_the_grant_after_the_reservation(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], bootstrap_and_marker())

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 0, result.stdout + result.stderr
    assert [item["ref"] for item in fake.created] == [
        "refs/clipper-mints/production-request/3011223344",
        "refs/clipper-grants/3011223344",
    ]
    grant = json.loads(result.stdout)["grant"]
    assert grant["approval_id"] == "3011223344"
    assert grant["reservation_ref"] == "refs/clipper-mints/production-request/3011223344"
    assert grant["mint_nonce"] == json.loads(result.stdout)["reservation"]["mint_nonce"]
    assert grant["issued_at"] < grant["expires_at"]


def test_authorisation_refuses_when_a_grant_already_exists(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    fake = FakeGitHub([comment()], [*bootstrap_and_marker(), "refs/clipper-grants/3011223344"])
    fake.existing_refs = {"refs/clipper-grants/3011223344"}

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "grant already exists" in result.stdout


def test_authorisation_refuses_an_unresolved_coverage_gap(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    future = int(time.time()) + 3600
    began = int(time.time()) - 7200
    fake = FakeGitHub(
        [comment()],
        [f"refs/clipper-invalidation-gaps/{began}-{future}", FRESH_MARKER],
    )

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "unresolved" in result.stdout


def test_authorisation_refuses_an_unresolved_coverage_gap(
    serve: Callable[[FakeGitHub], str], tmp_path: Path
) -> None:
    future = int(time.time()) + 3600
    began = int(time.time()) - 7200
    fake = FakeGitHub(
        [comment()],
        [f"refs/clipper-invalidation-gaps/{began}-{future}", FRESH_MARKER],
    )

    result = run_inline(serve(fake), tmp_path, job="authorise", extra_env=authorise_env())

    assert result.returncode == 1
    assert "unresolved" in result.stdout
