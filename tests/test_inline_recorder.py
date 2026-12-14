"""Extract the recorder's inline script from the workflow and run it.

These tests do not test a copy. The code they execute is read out of the workflow
file that would land on main, so the file and its tests cannot drift apart.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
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


def inline_script() -> str:
    document = yaml.safe_load(WORKFLOW.read_text())
    run = document["jobs"]["record-invalidations"]["steps"][0]["run"]
    return run.split("python3 - <<'PY'", 1)[1].split("\nPY", 1)[0]


class FakeGitHub:
    def __init__(self, comments: list[dict[str, object]], refs: list[str]) -> None:
        self.comments = comments
        self.refs = list(refs)
        self.created: list[dict[str, object]] = []
        self.fail_on: set[str] = set()
        self.fail_post: set[str] = set()
        self.fail_post: set[str] = set()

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
                    self._send(200, fake.comments)
                    return
                if "/git/matching-refs/" in path:
                    tail = path.split("/git/matching-refs/", 1)[1]
                    prefix = "refs/" + tail
                    self._send(200, [{"ref": ref} for ref in fake.refs if ref.startswith(prefix)])
                    return
                if path.endswith("/git/ref/heads/main"):
                    self._send(200, {"object": {"sha": SHA}})
                    return
                if path.endswith("/repos/test-owner/test-repo"):
                    self._send(200, {"default_branch": "main"})
                    return
                self._send(404, {"message": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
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


def run_inline(url: str) -> subprocess.CompletedProcess[str]:
    script = Path("/tmp/inline-recorder-under-test.py")
    script.write_text(inline_script())
    return subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        env={
            "GITHUB_API_URL": url,
            "GITHUB_REPOSITORY": "test-owner/test-repo",
            "GH_TOKEN": "synthetic",
            "APPROVAL_OWNER_ID": str(OWNER),
            "LIVENESS_MINUTES": "60",
            "PATH": "/usr/bin:/bin",
        },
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
FRESH_MARKER = "refs/clipper-invalidation-markers/1765000000"


def test_the_script_is_embedded_in_the_workflow() -> None:
    script = inline_script()

    assert "class Refuse" in script
    assert "refs/clipper-invalidations/" in script
    assert "import clipper" not in script


def test_a_revoke_is_recorded_by_the_inline_job(
    serve: Callable[[FakeGitHub], str],
) -> None:
    fake = FakeGitHub([comment(), REVOKE], [FRESH_MARKER])

    result = run_inline(serve(fake))

    assert result.returncode == 0, result.stdout + result.stderr
    assert "refs/clipper-invalidations/3011223344" in [item["ref"] for item in fake.created]


def test_a_clean_approval_records_no_invalidation(serve: Callable[[FakeGitHub], str]) -> None:
    fake = FakeGitHub([comment()], [FRESH_MARKER])

    result = run_inline(serve(fake))

    assert result.returncode == 0, result.stdout + result.stderr
    assert [item["ref"] for item in fake.created] == [
        ref
        for ref in [item["ref"] for item in fake.created]
        if ref.startswith("refs/clipper-invalidation-markers/")
    ]


def test_an_unreadable_comment_refuses_the_whole_pass(serve: Callable[[FakeGitHub], str]) -> None:
    fake = FakeGitHub([comment(edit_metadata=False)], [FRESH_MARKER])

    result = run_inline(serve(fake))

    assert result.returncode == 1
    assert "refused" in result.stdout
    assert fake.created == []


def test_a_failed_listing_refuses_the_whole_pass(serve: Callable[[FakeGitHub], str]) -> None:
    fake = FakeGitHub([comment()], [FRESH_MARKER])
    fake.fail_on = {"/comments"}

    result = run_inline(serve(fake))

    assert result.returncode == 1
    assert fake.created == []


def test_a_stale_marker_publishes_a_gap_before_the_marker(
    serve: Callable[[FakeGitHub], str],
) -> None:
    fake = FakeGitHub([comment()], ["refs/clipper-invalidation-markers/1000000000"])

    result = run_inline(serve(fake))

    assert result.returncode == 0, result.stdout + result.stderr
    created = [item["ref"] for item in fake.created]
    assert created[0].startswith("refs/clipper-invalidation-gaps/")
    assert created[-1].startswith("refs/clipper-invalidation-markers/")
    assert len(created) == 2


def test_a_first_run_records_a_bootstrap_cutoff(serve: Callable[[FakeGitHub], str]) -> None:
    fake = FakeGitHub([comment()], [])

    result = run_inline(serve(fake))

    assert result.returncode == 0, result.stdout + result.stderr
    created = [item["ref"] for item in fake.created]
    assert created[0].startswith("refs/clipper-invalidation-gaps/bootstrap-")


def test_an_already_recorded_invalidation_is_not_duplicated(
    serve: Callable[[FakeGitHub], str],
) -> None:
    fake = FakeGitHub([comment(), REVOKE], [FRESH_MARKER, "refs/clipper-invalidations/3011223344"])

    result = run_inline(serve(fake))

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
