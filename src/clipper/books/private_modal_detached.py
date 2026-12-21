"""Detached private Modal phase: start once, then poll in short separate invocations.

The long CPU phase must not depend on the client process that started it. `start`
spawns the reviewed Function under a detached App, journals the exact App ID and
FunctionCall ID in a private attach record, and exits without stopping the App.
`poll` is a separate short invocation: it re-authenticates, re-attaches by ID and
either reports a pending run or verifies the result, persists the checkpoint and
runs the same exact-App cleanup as the synchronous launcher. Network stays blocked
in the container. The packet goes in and the compressed checkpoint comes out through a
dedicated private Volume named from the manifest digest. The Volume is retained on every path.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from clipper.stage_contracts import content_fingerprint

from . import acquisition, evaluation, pipeline_plan, private_modal, private_phase

# Probe-decided: True keeps the container from using Modal resources beyond its mounted
# Volume. If the data-free probe shows the Volume commit needs more, this becomes False.
RESTRICT_ACCESS = True
CALL = re.compile(r"fc-[A-Za-z0-9]{10,64}")
ATTACH = "ATTACH.json"
DEADLINE_MARGIN_SECONDS = 900
MAX_ATTACH_BYTES = 32768
require = private_modal.require


def _finished(directory: Path) -> bool:
    for path in directory.glob("[0-9][0-9][0-9][0-9].json"):
        if json.loads(path.read_bytes()).get("event") == "DETACHED_FINISHED":
            return True
    return False


def _read_volume_file(volume: Any, path: str) -> bytes:
    chunks = []
    total = 0
    for chunk in volume.read_file(path):
        total += len(chunk)
        require(total <= private_modal.VOLUME_CHECKPOINT_SIZE_LIMIT, "volume file too large")
        chunks.append(chunk)
    return b"".join(chunks)


def read_retained_brief(
    workspace: str, *, manifest_sha256: str, checkpoint_sha256: str, brief_identity: str
) -> bytes:
    """Fetch one existing compressed checkpoint using a previously verified trial receipt."""
    name = private_modal.volume_name_for_digest(manifest_sha256)
    require(
        pipeline_plan.is_digest(checkpoint_sha256) and pipeline_plan.is_digest(brief_identity),
        "invalid checkpoint receipt",
    )
    modal, client = private_modal.identify(private_phase.workspace_name(workspace))
    try:
        volume = modal.Volume.from_name(
            name, environment_name="main", create_if_missing=False, client=client
        )
        blob = _read_volume_file(volume, private_modal.VOLUME_CHECKPOINT)
    except Exception:
        raise private_phase.PrivatePhaseError("retained checkpoint unavailable") from None
    finally:
        require(private_modal.close_client(client), "checkpoint client did not close")
    # The trial receipt covers the uncompressed packet. Preserve the original transport bytes.
    raw = private_modal.decompress_checkpoint(blob)
    require(private_phase.sha(raw) == checkpoint_sha256, "retained checkpoint digest mismatch")
    reviews = [
        data
        for path, data in private_phase.unpack(raw).items()
        if path.endswith("-review-packet.json")
    ]
    require(
        len(reviews) == 1
        and pipeline_plan.strict_json(reviews[0]).get("brief_identity") == brief_identity,
        "retained brief identity mismatch",
    )
    return blob


def start(
    manifest: object,
    packet: bytes,
    checkpoint: bytes | None,
    *,
    approved_manifest_sha256: str,
    execute: bool,
    checkout: Path,
    journal_root: Path,
    now: Callable[[], float] = time.time,
) -> dict[str, object]:
    run, _, _ = private_phase.preflight(manifest, packet, checkpoint)
    profile = private_phase.packet_profile(packet)
    identity = content_fingerprint(run)
    require(identity == approved_manifest_sha256, "reviewed manifest digest mismatch")
    require(type(execute) is bool, "explicit execution boolean required")
    if not execute:
        return {"status": "PREFLIGHT_ONLY", "manifest_sha256": identity}
    # FP-40 and FP-41: the same qualification the public launch path demands,
    # checked before any Volume is created or any private input is uploaded.
    private_phase.require_live_qualification(run)
    private_modal.verify_checkout(checkout, run["commit"])
    require(private_modal.private_directory(journal_root), "existing private journal root required")
    journal = private_modal.Journal(journal_root, run)
    client = None
    app_id: str | None = None
    spawned = False
    call_id: str | None = None
    name = private_modal.volume_name(run)
    volume_made = False
    try:
        journal.record("IDENTIFY_BEGIN")
        modal, client = private_modal.identify(run["workspace"])
        journal.record("WORKSPACE_VERIFIED")
        journal.record("VOLUME_CREATE_BEGIN", volume=name)
        modal.Volume.objects.create(
            name, allow_existing=False, environment_name="main", client=client
        )
        volume_made = True
        volume = modal.Volume.from_name(name, environment_name="main", client=client)
        with volume.batch_upload() as upload:
            upload.put_file(io.BytesIO(packet), "/" + private_modal.VOLUME_PACKET)
            if checkpoint is not None:
                upload.put_file(io.BytesIO(checkpoint), "/prior.bin")
        journal.record("VOLUME_PACKET_UPLOADED", volume=name)
        app, function = private_modal.factory(
            modal, run, restrict_access=RESTRICT_ACCESS, volume=volume, profile=profile
        )
        journal.record("APP_RUN_BEGIN", detached=True)
        with app.run(client=client, detach=True, environment_name="main"):
            candidate = app.app_id
            require(
                isinstance(candidate, str) and private_modal.APP.fullmatch(candidate) is not None,
                "exact App ID unavailable",
            )
            app_id = candidate
            journal.record("APP_ID", app_id=app_id)
            journal.record("SPAWN_BEGIN", app_id=app_id)
            call = function.spawn(run, name)
            candidate_call = call.object_id
            require(
                isinstance(candidate_call, str) and CALL.fullmatch(candidate_call) is not None,
                "exact FunctionCall ID unavailable",
            )
            call_id = candidate_call
            spawned = True
            record = {
                "app_id": app_id,
                "call_id": call_id,
                "volume": name,
                "manifest_sha256": identity,
                "owner": run["owner"],
                "run": run,
                "started_at": now(),
                "timeout_seconds": run["timeout_seconds"],
            }
            acquisition._private_write(
                journal.directory / ATTACH,
                evaluation._json_bytes(record),
                private_root=journal_root,
            )
            journal.record("SPAWNED", app_id=app_id, call_id=call_id)
        journal.record("DETACHED_RUNNING", app_id=app_id)
    except Exception:
        journal.record("START_FAILED_NO_RETRY", app_id=app_id)
        spawned = False
        if app_id is not None:
            private_modal.cleanup(app_id, journal)
    finally:
        try:
            if volume_made:
                journal.record("VOLUME_RETAINED", volume=name)
        finally:
            if client is not None:
                closed = private_modal.close_client(client)
                journal.record("CLIENT_CLOSED" if closed else "CLIENT_CLOSE_FAILED")
    return {
        "status": "DETACHED_RUNNING" if spawned else "PRIVATE_PHASE_BLOCKED_NO_RETRY",
        "app_id": app_id,
        "call_id": call_id if spawned else None,
        "manifest_sha256": identity,
        "publish_eligible": False,
    }


def _load_attach(journal: private_modal.Journal, approved: str) -> dict[str, Any]:
    raw = evaluation._read(journal.directory / ATTACH, MAX_ATTACH_BYTES)
    record = pipeline_plan.strict_json(raw)
    run = record.get("run")
    require(
        isinstance(run, dict)
        and content_fingerprint(run) == approved == record.get("manifest_sha256")
        and record.get("owner") == run.get("owner")
        and isinstance(record.get("app_id"), str)
        and private_modal.APP.fullmatch(record["app_id"]) is not None
        and record.get("volume") == private_modal.volume_name(run)
        and isinstance(record.get("call_id"), str)
        and CALL.fullmatch(record["call_id"]) is not None
        and type(record.get("started_at")) in (int, float)
        and 0 <= record["started_at"] < 1e12
        and record.get("timeout_seconds") == run["timeout_seconds"]
        and isinstance(record.get("timeout_seconds"), int)
        and 0 < record["timeout_seconds"] <= 86400,
        "attach record does not match the reviewed manifest",
    )
    return record


def poll(
    manifest: object,
    *,
    approved_manifest_sha256: str,
    journal_root: Path,
    output: Path,
    hard_stop: float | None = None,
    now: Callable[[], float] = time.time,
) -> dict[str, object]:
    run_manifest = private_phase.validate_manifest(manifest)
    require(private_modal.private_directory(journal_root), "existing private journal root required")
    require(
        private_modal.private_directory(output.parent),
        "private output parent required",
    )
    journal = private_modal.Journal.reopen(journal_root, run_manifest)
    if _finished(journal.directory):
        return {"status": "ALREADY_FINISHED", "manifest_sha256": approved_manifest_sha256}
    record = _load_attach(journal, approved_manifest_sha256)
    run: dict[str, Any] = record["run"]
    require(run == run_manifest, "attach scope differs from requested phase")
    app_id: str = record["app_id"]
    name: str = record["volume"]
    identity = approved_manifest_sha256
    expected = (
        "BRIEF_READY_UNREVIEWED" if run["phase"] == "brief" else "CHAPTER_SCRIPT_READY_UNREVIEWED"
    )
    client = None
    saved = False
    result: dict[str, Any] = {}
    cleaned = False
    pending = False
    try:
        modal, client = private_modal.identify(run["workspace"])
        journal.record("POLL_BEGIN", app_id=app_id)
        call = modal.FunctionCall.from_id(record["call_id"], client=client)
        deadline = record["started_at"] + record["timeout_seconds"] + DEADLINE_MARGIN_SECONDS
        if hard_stop is not None:
            deadline = min(deadline, hard_stop)
        try:
            report, _unused = call.get(timeout=0)
        except modal.exception.FunctionTimeoutError:
            # Modal ended the worker. A built-in TimeoutError only ends this poll.
            journal.record("WORKER_TIMEOUT_NO_RETRY", app_id=app_id)
        except TimeoutError:
            if now() <= deadline:
                journal.record("POLL_PENDING", app_id=app_id)
                pending = True
            else:
                journal.record("DEADLINE_EXCEEDED_NO_RETRY", app_id=app_id)
        else:
            require(now() <= deadline, "late phase response")
            require(not output.exists() and not output.is_symlink(), "checkpoint output exists")
            raw = None
            if isinstance(report, dict) and report.get("checkpoint_bytes"):
                try:
                    volume = modal.Volume.from_name(name, environment_name="main", client=client)
                    blob = _read_volume_file(volume, private_modal.VOLUME_CHECKPOINT)
                except Exception:
                    # A transport failure is not a verdict on the checkpoint: keep the
                    # Volume and the App so a later poll can read it again, until the deadline.
                    if now() > deadline:
                        raise
                    journal.record("VOLUME_READ_RETRYABLE", app_id=app_id)
                    pending = True
                else:
                    raw = private_modal.decompress_checkpoint(blob)
            if not pending:
                result = private_modal.response(report, raw, run, identity)
                journal.record("RESPONSE_VERIFIED", app_id=app_id, response=result)
            if raw is not None:
                require(now() <= deadline, "late checkpoint")
                journal.record("CHECKPOINT_WRITE_BEGIN", app_id=app_id)
                private_phase.persist_checkpoint(output, raw, result["checkpoint_sha256"])
                saved = True
                journal.record(
                    "CHECKPOINT_VERIFIED",
                    app_id=app_id,
                    checkpoint_sha256=result["checkpoint_sha256"],
                )
    except Exception:
        journal.record("POLL_FAILED_NO_RETRY", app_id=app_id)
    finally:
        try:
            if pending:
                journal.record("POLL_RELEASED_APP_KEPT", app_id=app_id)
            else:
                cleaned = private_modal.cleanup(app_id, journal)
                journal.record("VOLUME_RETAINED", volume=name)
        finally:
            if client is not None:
                closed = private_modal.close_client(client)
                journal.record("CLIENT_CLOSED" if closed else "CLIENT_CLOSE_FAILED")
                cleaned = cleaned and closed
    if pending:
        return {
            "status": "DETACHED_PENDING",
            "app_id": app_id,
            "manifest_sha256": identity,
            "publish_eligible": False,
        }
    if cleaned:
        journal.record(
            "DETACHED_FINISHED",
            app_id=app_id,
            call_id=record["call_id"],
            complete=saved and result.get("status") == expected,
        )
    return {
        "status": (
            expected
            if saved and cleaned and result.get("status") == expected
            else "PRIVATE_PHASE_BLOCKED_NO_RETRY"
        ),
        "app_id": app_id,
        "checkpoint_saved": saved,
        "retention": result.get("retention") if saved else "OUTPUT_NOT_RETAINED",
        **{key: result[key] for key in ("reason", "next_action") if key in result},
        "cleanup_verified": cleaned,
        "manifest_sha256": identity,
        "checkpoint_sha256": result.get("checkpoint_sha256"),
        "publish_eligible": False,
    }


def manage(
    manifest: dict[str, Any],
    packet: bytes,
    checkpoint: bytes | None,
    *,
    pin: str,
    journal_root: Path,
    deadline: float,
    poll_seconds: int,
) -> tuple[dict[str, Any], bytes]:
    """Resume an exact approved call. Never issue a second start after an uncertain attempt."""
    run, _, _ = private_phase.preflight(manifest, packet, checkpoint)
    require(content_fingerprint(run) == pin, "unapproved private phase")
    private_phase.require_live_qualification(run)
    private_modal.verify_checkout(Path(__file__).resolve().parents[3], run["commit"])
    require(type(poll_seconds) is int and 1 <= poll_seconds <= 300, "invalid polling interval")
    require(private_modal.private_directory(journal_root), "private journal required")
    folder = private_modal.Journal.directory_for(journal_root, run)
    output = folder / "verified.bin"
    if not folder.exists():
        require(
            deadline - time.time() > run["timeout_seconds"] + DEADLINE_MARGIN_SECONDS + 300,
            "insufficient time for phase and cleanup",
        )
        launched = start(
            run,
            packet,
            checkpoint,
            approved_manifest_sha256=pin,
            execute=True,
            checkout=Path(__file__).resolve().parents[3],
            journal_root=journal_root,
        )
        require(launched["status"] == "DETACHED_RUNNING", "unresolved private start")
    journal = private_modal.Journal.reopen(journal_root, run)
    require((folder / ATTACH).is_file(), "unresolved phase lacks attach record")
    attached = _load_attach(journal, pin)
    app_id = attached["app_id"]

    def records() -> list[dict[str, Any]]:
        files = sorted(folder.glob("[0-9][0-9][0-9][0-9].json"))
        rows = []
        for i, path in enumerate(files, 1):
            row = pipeline_plan.strict_json(evaluation._read(path, 65536))
            require(
                path.stem == f"{i:04d}"
                and row.get("sequence") == i
                and row.get("manifest_sha256") == pin
                and row.get("owner") == run["owner"]
                and row.get("app_id", app_id) == app_id
                and row.get("call_id", attached["call_id"]) == attached["call_id"],
                "inconsistent private dispatch history",
            )
            rows.append(row)
        events = [r["event"] for r in rows]
        require(
            events.count("SPAWNED") == 1
            and events.count("DETACHED_RUNNING") == 1
            and not any("FAILED" in e or "UNVERIFIED" in e or "NO_RETRY" in e for e in events),
            "uncertain private phase history",
        )
        return rows

    rows = records()
    if rows[-1]["event"] != "DETACHED_FINISHED":
        require(
            rows[-1]["event"] == "CLIENT_CLOSED"
            and not output.exists()
            and not any(r["event"] == "DETACHED_FINISHED" for r in rows),
            "interrupted terminal evidence",
        )
        while True:
            status = poll(
                run,
                approved_manifest_sha256=pin,
                journal_root=journal_root,
                output=output,
                hard_stop=deadline - 90,
            )
            if status["status"] != "DETACHED_PENDING":
                require(
                    status.get("cleanup_verified") is True
                    and status.get("checkpoint_saved") is True,
                    "incomplete private worker lifecycle",
                )
                break
            time.sleep(min(poll_seconds, max(0, deadline - 90 - time.time())))
        rows = records()
    responses = [r["response"] for r in rows if r["event"] == "RESPONSE_VERIFIED"]
    require(
        rows[-1]["event"] == "DETACHED_FINISHED"
        and rows[-1].get("complete") is True
        and len(responses) == 1
        and time.time() < deadline,
        "private response lacks exact terminal cleanup",
    )
    raw = evaluation._read(output, private_phase.MAX_PACKET)
    return private_modal.response(responses[0], raw, run, pin), raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("start", "poll"):
        item = sub.add_parser(name)
        item.add_argument("--manifest", type=Path, required=True)
        item.add_argument("--journal-root", type=Path, required=True)
        item.add_argument("--approved-manifest-sha256", required=True)
    start_parser = sub.choices["start"]
    start_parser.add_argument("--packet", type=Path, required=True)
    start_parser.add_argument("--checkout", type=Path, required=True)
    start_parser.add_argument("--checkpoint", type=Path)
    start_parser.add_argument("--execute", action="store_true")
    sub.choices["poll"].add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manifest = pipeline_plan.strict_json(pipeline_plan._read(args.manifest, 16384))
        if args.command == "start":
            result = start(
                manifest,
                evaluation._read(args.packet, private_phase.MAX_PACKET),
                evaluation._read(args.checkpoint, private_phase.MAX_PACKET)
                if args.checkpoint
                else None,
                approved_manifest_sha256=args.approved_manifest_sha256,
                execute=args.execute,
                checkout=args.checkout,
                journal_root=args.journal_root,
            )
        else:
            result = poll(
                manifest,
                approved_manifest_sha256=args.approved_manifest_sha256,
                journal_root=args.journal_root,
                output=args.output,
            )
    except Exception:
        print(json.dumps({"status": "PRIVATE_PHASE_BLOCKED_NO_RETRY"}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 2 if result["status"] == "PRIVATE_PHASE_BLOCKED_NO_RETRY" else 0


if __name__ == "__main__":
    raise SystemExit(main())
