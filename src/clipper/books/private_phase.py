"""Private configured chapter phase boundary. No SDK import or remote allocation."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
from contextlib import AbstractContextManager, redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import Any

from clipper.stage_contracts import content_fingerprint

from . import (
    acquisition,
    chapter,
    chapter_host,
    evaluation,
    model_profile,
    pipeline_plan,
    scripting,
    selected_scope,
)
from .orchestrator import BookOrchestrator

MANIFEST_SCHEMA = "clipper-private-configured-phase-v1"
PACKET_SCHEMA = "clipper-private-chapter-packet-v1"
MAX_PACKET = 32_000_000
MAX_HEADER = 128_000
MAX_FILES = 512
MAX_MEMBER = 2_000_000
WORKSPACE_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
NATIVE_PATH = re.compile(
    r"book-candidates/(?:"
    r"failed-phase\.json|"
    r"selected-scopes/[0-9a-f]{64}\.json|"
    r"section-scopes/[0-9a-f]{64}\.json|"
    r"(?:hybrid_argument_batch|hybrid_argument|hybrid_audit|hybrid_reconcile|adaptation|chapter_script)/"
    r"[0-9a-f]{64}/(?:validated|started-[12]|raw-[12]|failed-[12]|"
    r"log-[0-9a-f]{32})\.json|"
    r"hybrid_reconcile/[0-9a-f]{64}/chunk-replies-[12]\.json|"
    r"chapter-evaluations/[0-9a-f]{64}/(?:source-ledger|"
    r"(?:human-review|chapter-result|configured-execution)-[0-9a-f]{64})\.json|"
    r"private-host/chapter-[1-9][0-9]*-review-packet\.json)"
)
INPUT_NAMES = {"config.json", "selected.json", "section.json", "review.json"}


class PrivatePhaseError(ValueError):
    """Fixed-category failure without private text or filenames."""


def _decoded(data: bytes) -> dict[str, Any]:
    """Checkpoint member JSON as an object, or an empty mapping when it is not one."""
    try:
        return _mapping(pipeline_plan.strict_json(data))
    except pipeline_plan.PlanError:
        return {}


def _mapping(value: object) -> dict[str, Any]:
    """A decoded JSON value as a dict; anything else is an empty mapping, not a crash."""
    return value if isinstance(value, dict) else {}


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise PrivatePhaseError(reason)


def workspace_name(value: object) -> str:
    """A single workspace slug. No profile lookup, trimming or implicit default."""
    if not isinstance(value, str) or WORKSPACE_SLUG.fullmatch(value) is None:
        raise PrivatePhaseError("invalid or missing workspace")
    return value


def configured_workspace(expected: str | None = None) -> str:
    """Resolve the independently supplied workspace before any SDK call."""
    selected = workspace_name(os.environ.get("MODAL_EXPECTED_WORKSPACE"))
    require(expected is None or selected == expected, "workspace mismatch")
    return selected


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def allowed(name: str) -> bool:
    return name in INPUT_NAMES or NATIVE_PATH.fullmatch(name) is not None


def pack(files: dict[str, bytes]) -> bytes:
    """Canonical length-framed archive; no tar extraction or path normalization."""
    require(0 < len(files) <= MAX_FILES, "packet member count")
    rows = []
    chunks = []
    size = 0
    for name, raw in sorted(files.items()):
        require(allowed(name), "packet member outside allowlist")
        require(type(raw) is bytes and 0 < len(raw) <= MAX_MEMBER, "packet member bound")
        size += len(raw)
        require(size <= MAX_PACKET, "packet total bound")
        rows.append({"name": name, "size": len(raw), "sha256": sha(raw)})
        chunks.append(raw)
    header = evaluation._json_bytes({"schema": PACKET_SCHEMA, "members": rows})
    require(len(header) <= MAX_HEADER, "packet header bound")
    result = len(header).to_bytes(4, "big") + header + b"".join(chunks)
    require(len(result) <= MAX_PACKET, "packet total bound")
    return result


def unpack(packet: bytes) -> dict[str, bytes]:
    require(type(packet) is bytes and 4 < len(packet) <= MAX_PACKET, "packet byte bound")
    length = int.from_bytes(packet[:4], "big")
    require(0 < length <= MAX_HEADER and 4 + length < len(packet), "packet header bound")
    header = pipeline_plan.strict_json(packet[4 : 4 + length])
    require(
        set(header) == {"schema", "members"} and header["schema"] == PACKET_SCHEMA,
        "packet schema",
    )
    rows = header["members"]
    require(isinstance(rows, list) and 0 < len(rows) <= MAX_FILES, "packet member count")
    files: dict[str, bytes] = {}
    offset = 4 + length
    for row in rows:
        require(
            isinstance(row, dict) and set(row) == {"name", "size", "sha256"},
            "packet member schema",
        )
        name, size = row["name"], row["size"]
        require(
            isinstance(name, str) and allowed(name) and name not in files,
            "packet member invalid or duplicate",
        )
        require(
            type(size) is int and 0 < size <= MAX_MEMBER and offset + size <= len(packet),
            "packet member bound",
        )
        raw = packet[offset : offset + size]
        require(sha(raw) == row["sha256"], "packet member checksum mismatch")
        files[name] = raw
        offset += size
    require(offset == len(packet) and pack(files) == packet, "packet not canonical")
    return files


# Accelerator and the explicit owner approval marker must agree; neither is a cost limit.
RESOURCE_APPROVALS = (
    ("none", "EXPLICIT_PRIVATE_CPU_PHASE"),
    ("L4", "EXPLICIT_PRIVATE_L4_PHASE"),
    ("L4:2", "EXPLICIT_PRIVATE_L4_PHASE"),
)


ZERO_OVERAGE_FIELD = "merchant_zero_overage"


def require_resource_approval(manifest: dict[str, Any]) -> None:
    """The accelerator and its approval are one pair, checked in one place (FP-40).

    Both the manifest contract and the live-execution guard call this, so there
    is a single definition of the pair and two call sites that cannot drift.
    """
    require(
        (manifest.get("accelerator"), manifest.get("resource_approval")) in RESOURCE_APPROVALS,
        "manifest resource approval",
    )


def require_live_qualification(manifest: dict[str, Any]) -> None:
    """A live phase needs the owner's resource approval and zero-overage terms (FP-40).

    Both the public launch path and the detached path pass through here, so a
    detached start cannot reach Modal with less qualification than the public
    one, and neither can create a Volume or upload private inputs first.
    """
    require_resource_approval(manifest)
    require(
        manifest.get(ZERO_OVERAGE_FIELD) is True,
        "live phase blocked pending merchant zero-overage and owner resource approval",
    )


def validate_manifest(raw: object) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise PrivatePhaseError("manifest object required")
    require(
        set(raw)
        == {
            "schema",
            "commit",
            "workspace",
            "phase",
            "configuration_sha256",
            "bundle_sha256",
            "section_sha256",
            "review_sha256",
            "expected_brief_identity",
            "checkpoint_sha256",
            "owner",
            "cpu",
            "memory_mib",
            "timeout_seconds",
            "resource_approval",
            "accelerator",
            ZERO_OVERAGE_FIELD,
        },
        "manifest fields",
    )
    # FP-40: the zero-overage record is part of the manifest contract and must
    # be an explicit boolean, never inferred from its absence.
    require(type(raw[ZERO_OVERAGE_FIELD]) is bool, "manifest zero-overage record")
    require(raw["schema"] == MANIFEST_SCHEMA, "manifest scope")
    workspace = workspace_name(raw["workspace"])
    # Offline packet validation needs no SDK or account. Respect any configured
    # restriction here too. Live entry points always require an explicit binding.
    if "MODAL_EXPECTED_WORKSPACE" in os.environ:
        configured_workspace(workspace)
    require(
        isinstance(raw["commit"], str) and HEX40.fullmatch(raw["commit"]) is not None,
        "manifest commit",
    )
    for key in ("configuration_sha256", "bundle_sha256", "section_sha256", "owner"):
        require(pipeline_plan.is_digest(raw[key]), "manifest identity")
    require(
        type(raw["cpu"]) is int
        and raw["cpu"] == 4
        and type(raw["memory_mib"]) is int
        and raw["memory_mib"] == 16384
        and type(raw["timeout_seconds"]) is int
        and 60 <= raw["timeout_seconds"] <= 43200
        and (raw["accelerator"], raw["resource_approval"]) in RESOURCE_APPROVALS,
        "manifest resource bounds or approval",
    )
    require_resource_approval(raw)
    require(raw["phase"] in ("brief", "script"), "manifest phase")
    for key in ("review_sha256", "expected_brief_identity", "checkpoint_sha256"):
        require(
            pipeline_plan.is_digest(raw[key]) if raw["phase"] == "script" else raw[key] is None,
            "manifest phase evidence",
        )
    return dict(raw)


def _packet_profile_scope(packet: bytes) -> AbstractContextManager[None]:
    """Model profile named by the packet's configuration (default when unreadable)."""
    try:
        config = pipeline_plan.strict_json(unpack(packet)["config.json"])
    except Exception:
        config = None
    return pipeline_plan.profile_scope(config)


def packet_profile(packet: bytes) -> model_profile.ModelProfile:
    """The registered model profile the packet's configuration selects.

    The Modal image build follows this profile (package pins, tokenizer files, loader class,
    snapshot download), so any registered profile can run; an unknown name is rejected.
    """
    try:
        config = pipeline_plan.strict_json(unpack(packet)["config.json"])
    except Exception:
        raise PrivatePhaseError("packet configuration unreadable") from None
    try:
        return model_profile.get(pipeline_plan.config_profile_name(config))
    except pipeline_plan.PlanError:
        raise PrivatePhaseError("unknown model profile") from None


def preflight(
    manifest: object, packet: bytes, checkpoint: bytes | None = None
) -> tuple[dict[str, Any], dict[str, bytes], dict[str, bytes]]:
    """Byte-only validation, no model or provider activity."""
    with _packet_profile_scope(packet):
        return _preflight(manifest, packet, checkpoint)


def _preflight(
    manifest: object, packet: bytes, checkpoint: bytes | None = None
) -> tuple[dict[str, Any], dict[str, bytes], dict[str, bytes]]:
    run = validate_manifest(manifest)
    profile = model_profile.active()
    allowed_accelerators = {profile.modal_accelerator}
    if profile.gpu_count == 1:
        allowed_accelerators.add("none")
    require(run["accelerator"] in allowed_accelerators, "accelerator does not match model profile")
    inputs = unpack(packet)
    expected = {"config.json", "selected.json", "section.json"}
    if run["phase"] == "script":
        expected.add("review.json")
    require(set(inputs) == expected, "phase input inventory")
    for name, field in (
        ("selected.json", "bundle_sha256"),
        ("section.json", "section_sha256"),
    ):
        require(sha(inputs[name]) == run[field], "phase input checksum mismatch")
    require(len(inputs["selected.json"]) <= selected_scope.MAX_BUNDLE_BYTES, "source bound")
    require(len(inputs["section.json"]) <= 16_384, "section bound")
    require(len(inputs["config.json"]) <= pipeline_plan.MAX_JSON, "configuration bound")
    config = pipeline_plan.validate_config(
        pipeline_plan.strict_json(inputs["config.json"]), pipeline_plan.registry()
    )
    require(
        content_fingerprint(config) == run["configuration_sha256"]
        and config["source_sha256"] == run["bundle_sha256"]
        and config["targets"] == [run["phase"]],
        "phase configuration binding",
    )
    stages = config["stages"]
    require(stages["source"]["enabled"], "native source validation required")
    require(all(entry["input"] is None for entry in stages.values()), "native input only")
    required = {"argument", "audits", "reconcile"}
    if run["phase"] == "brief":
        require(checkpoint is None, "brief cannot restore checkpoint")
        require(all(stages[name]["enabled"] for name in required), "brief analysis permission")
        restored: dict[str, bytes] = {}
    else:
        require(
            all(not stages[name]["enabled"] for name in required)
            and stages["adaptation"]["enabled"]
            and stages["script"]["enabled"],
            "script phase requires analysis replay and creative permission",
        )
        require(
            sha(inputs["review.json"]) == run["review_sha256"]
            and len(inputs["review.json"]) <= 250000,
            "review binding",
        )
        require(checkpoint is not None, "checkpoint required")
        if checkpoint is None:
            raise PrivatePhaseError("checkpoint required")
        require(sha(checkpoint) == run["checkpoint_sha256"], "checkpoint checksum mismatch")
        restored = unpack(checkpoint)
        require("book-candidates/failed-phase.json" not in restored, "failed phase cannot resume")
        require(all(NATIVE_PATH.fullmatch(name) for name in restored), "checkpoint inventory")
        require(
            not any(
                name.startswith(("book-candidates/adaptation/", "book-candidates/chapter_script/"))
                for name in restored
            ),
            "resume checkpoint must precede creative attempts",
        )
        # The exact prior brief will also be reconstructed by native raw replay.
        require(
            any(
                name.startswith("book-candidates/hybrid_reconcile/")
                and name.endswith("/validated.json")
                and _decoded(data).get("artifact_identity") == run["expected_brief_identity"]
                for name, data in restored.items()
            ),
            "checkpoint brief identity absent",
        )
        receipts = [
            _document(restored, name) for name in restored if "/configured-execution-" in name
        ]
        require(len(receipts) == 1, "checkpoint configured brief receipt absent or ambiguous")
        previous = receipts[0]
        verify_completed(
            restored,
            {**run, "phase": "brief", "configuration_sha256": previous.get("configuration_sha256")},
            {
                "configured_execution_receipt_identity": content_fingerprint(previous),
                "status": "BRIEF_READY_UNREVIEWED",
                "brief_identity": run["expected_brief_identity"],
            },
        )
        previous_config = _mapping(previous.get("configuration"))
        with pipeline_plan.profile_scope(previous_config):
            old_lineage = pipeline_plan.semantic_lineage(
                pipeline_plan.validate_config(previous_config, pipeline_plan.registry()),
                pipeline_plan.registry(),
            )
        require(
            old_lineage["reconcile"]
            == pipeline_plan.semantic_lineage(config, pipeline_plan.registry())["reconcile"],
            "checkpoint analysis configuration changed",
        )
    allowed_enabled = required if run["phase"] == "brief" else {"adaptation", "script"}
    require(
        all(
            not entry["enabled"] or name in allowed_enabled | {"source", "human_review"}
            for name, entry in stages.items()
        ),
        "unsupported phase feature",
    )
    return run, inputs, restored


def _document(files: dict[str, bytes], path: str) -> dict[str, Any]:
    raw = files.get(path, b"")
    value = _decoded(raw)
    require(
        bool(value) and evaluation._json_bytes(value) == raw, "missing or invalid checkpoint member"
    )
    return value


def _artifact(
    files: dict[str, bytes],
    stage: str,
    identity: object,
    provenance: str,
    index: dict[tuple[str, str], str],
) -> dict[str, Any]:
    """Bind the retained payload, real token receipt and exact winning response."""
    require(pipeline_plan.is_digest(identity), "invalid completed stage identity")
    name = index.get((stage, str(identity)))
    if name is None:
        raise PrivatePhaseError("missing completed stage")
    item = _document(files, name)
    directory, key = name.rsplit("/", 1)[0], item.get("request_key")
    payload = _mapping(item.get("payload"))
    digest = sha(evaluation._json_bytes(payload))
    attempt = item.get("attempt")
    require(
        directory == f"book-candidates/{stage}/{key}"
        and item.get("contract") == stage
        and item.get("provenance") == provenance
        and item.get("validator_contract") == chapter.TEXT_ARTIFACT_CONTRACT
        and bool(payload)
        and item.get("payload_sha256") == digest
        and type(attempt) is int
        and attempt in (1, 2),
        "checkpoint stage payload mismatch",
    )
    owner = item.get("owner")
    started = _document(files, f"{directory}/started-{attempt}.json")
    raw = _document(files, f"{directory}/raw-{attempt}.json")
    response = raw.get("raw")
    require(
        isinstance(owner, str)
        and re.fullmatch("[0-9a-f]{32}", owner) is not None
        and started
        == {"request_key": key, "attempt": attempt, "owner": owner, "status": "STARTED_UNRESOLVED"}
        and type(started.get("attempt")) is int
        and type(raw.get("attempt")) is int
        and raw["attempt"] == attempt
        and raw.get("owner") == owner
        and isinstance(response, str),
        "checkpoint winning attempt mismatch",
    )
    response_sha = sha(raw["raw"].encode())
    token = _mapping(item.get("token_receipt"))
    budget = model_profile.active().max_output_tokens
    prior = item.get("prior_rejection_sha256")
    require(
        raw.get("sha256") == response_sha == item.get("raw_sha256") == token.get("raw_sha256")
        and (
            chapter._valid_token_receipt(token, budget)
            or chapter._merged_token_receipt_valid(token, stage, payload, budget)
        )
        and (
            (attempt == 1 and prior is None)
            or (
                attempt == 2
                and f"{directory}/failed-1.json" in files
                and prior == sha(files[f"{directory}/failed-1.json"])
            )
        )
        and chapter._text_artifact_identity(
            stage,
            item["request_key"],
            provenance,
            response_sha,
            digest,
            token,
            prior,
            item.get("attempt_request"),
        )
        == identity,
        "checkpoint stage evidence mismatch",
    )
    return payload


def cuda_generation_counts(
    artifact: dict[str, Any], *, merged: bool, budget: int
) -> list[tuple[int, int]]:
    """Return (attempts, winning tokens) per generation in a verified CUDA checkpoint."""
    require(artifact.get("provenance") == "ACTUAL_CUDA_QWEN", "unverified CUDA producer")
    token = _mapping(artifact.get("token_receipt"))
    if merged:
        require(
            chapter._merged_token_receipt_valid(
                token, artifact.get("contract", ""), _mapping(artifact.get("payload")), budget
            ),
            "unverified reconciliation chunks",
        )
        return [
            (chunk["attempts"], chunk["token_receipt"]["generated_token_count"])
            for chunk in token["chunks"]
        ]
    attempt = artifact.get("attempt")
    require(
        type(attempt) is int and attempt in (1, 2) and chapter._valid_token_receipt(token, budget),
        "unverified generation",
    )
    return [(artifact["attempt"], token["generated_token_count"])]


def verify_completed(files: dict[str, bytes], run: dict[str, Any], report: dict[str, Any]) -> None:
    """Verify outputs before marking a transfer complete. No model, network or disk IO."""
    rid = report["configured_execution_receipt_identity"]
    receipts = [name for name in files if name.endswith(f"/configured-execution-{rid}.json")]
    require(len(receipts) == 1, "missing or ambiguous execution receipt")
    receipt = _document(files, receipts[0])
    scope = receipt.get("chapter_scope_identity")
    base = f"book-candidates/chapter-evaluations/{scope}"
    config = _mapping(receipt.get("configuration"))
    ids = _mapping(receipt.get("artifacts"))
    bundle, section = run["bundle_sha256"], run["section_sha256"]
    ledger = files.get(f"{base}/source-ledger.json", b"")
    require(
        receipt.get("schema") == "clipper-configured-chapter-execution-receipt-v1"
        and content_fingerprint(receipt) == rid
        and receipts[0].startswith(base + "/")
        and receipt.get("publish_eligible") is False
        and receipt.get("status") == report["status"]
        and config.get("targets") == [run["phase"]]
        and config.get("source_sha256") == bundle
        and content_fingerprint(config)
        == receipt.get("configuration_sha256")
        == run["configuration_sha256"]
        and sha(files.get(f"book-candidates/selected-scopes/{bundle}.json", b"")) == bundle
        and sha(files.get(f"book-candidates/section-scopes/{section}.json", b"")) == section
        and ids.get("chapter_scope_identity") == scope
        and ids.get("selected_source_bundle_sha256")
        == receipt.get("selected_source_bundle_sha256")
        == bundle
        and ids.get("section_scope_sha256") == section
        and bool(ledger)
        and sha(ledger) == ids.get("source_ledger_sha256") == receipt.get("source_ledger_sha256")
        and ids.get("brief_identity") == report["brief_identity"],
        "completed receipt mismatch",
    )
    source = _document(files, f"{base}/source-ledger.json")
    identity = _mapping(source.get("identity"))
    provenance = "ACTUAL_CPU_QWEN" if run["accelerator"] == "none" else "ACTUAL_CUDA_QWEN"
    index: dict[tuple[str, str], str] = {}
    for path in files:
        if path.endswith("/validated.json"):
            ident = _document(files, path).get("artifact_identity")
            key = (path.split("/")[1], str(ident))
            require(
                pipeline_plan.is_digest(ident) and key not in index,
                "invalid or ambiguous stage identity",
            )
            index[key] = path
    with pipeline_plan.profile_scope(config):
        _artifact(files, "hybrid_argument", ids.get("argument_identity"), provenance, index)
        for stage, field in (
            ("hybrid_audit", "audit_identities"),
            ("hybrid_argument_batch", "argument_batch_identities"),
        ):
            keys = ids.get(field, [])
            require(
                isinstance(keys, list)
                and all(pipeline_plan.is_digest(k) for k in keys)
                and len(keys) == len(set(keys))
                and (stage != "hybrid_audit" or bool(keys)),
                "invalid completed stage sequence",
            )
            for stage_id in keys:
                _artifact(files, stage, stage_id, provenance, index)
        if "reconciliation_proposal_identity" in ids:
            _artifact(
                files,
                "hybrid_reconcile",
                ids["reconciliation_proposal_identity"],
                provenance,
                index,
            )
        brief = _artifact(files, "hybrid_reconcile", ids["brief_identity"], provenance, index)
        require(
            identity.get("selected_bundle_sha256") == bundle
            and identity.get("section_manifest_sha256") == section
            and pipeline_plan.is_digest(source.get("ledger_sha256"))
            and source["ledger_sha256"] == brief.get("ledger_sha256")
            and bool(brief.get("beats"))
            and brief.get("brief_sha256") == ids.get("brief_payload_sha256")
            and pipeline_plan.is_digest(ids.get("brief_payload_sha256")),
            "checkpoint brief detached from source",
        )
        if run["phase"] == "brief":
            number = identity.get("chapter")
            review = _document(
                files, f"book-candidates/private-host/chapter-{number}-review-packet.json"
            )
            require(
                review.get("brief_identity") == ids["brief_identity"]
                and review.get("brief_sha256") == brief["brief_sha256"]
                and review.get("beats") == brief["beats"]
                and review.get("source_ledger_sha256") == sha(ledger)
                and not any(
                    name.startswith(
                        ("book-candidates/chapter_script/", "book-candidates/adaptation/")
                    )
                    for name in files
                ),
                "checkpoint review packet mismatch",
            )
            return
        from . import brief_acceptance

        try:
            criteria = brief_acceptance.check_brief(
                brief, source, require_narrative_flags=model_profile.active().constrain_audit_json
            )
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            raise PrivatePhaseError("malformed checkpoint brief") from None
        require(
            bool(criteria) and all(c.passed or c.advisory for c in criteria),
            "checkpoint brief acceptance",
        )
        acceptance = content_fingerprint([asdict(c) for c in criteria])
        adaptation = _artifact(
            files, "adaptation", ids.get("adaptation_identity"), provenance, index
        )
        script = _artifact(files, "chapter_script", ids.get("script_identity"), provenance, index)
    result_id, review_sha = report["final_result_identity"], run["review_sha256"]
    result = _document(files, f"{base}/chapter-result-{result_id}.json")
    attestation = _document(files, f"{base}/human-review-{review_sha}.json")
    scenes = script.get("scenes")
    require(
        isinstance(scenes, list)
        and len(scenes) >= 2
        and result.get("scene_count") == len(scenes)
        and result.get("brief_acceptance_sha256") == acceptance
        and adaptation.get("brief_sha256") == script.get("brief_sha256") == brief["brief_sha256"]
        and result.get("schema") == "clipper-chapter-private-script-result-v1"
        and content_fingerprint(result) == result_id == ids.get("final_result_identity")
        and result.get("publish_eligible") is False
        and result.get("script_review") == "UNREVIEWED"
        and result.get("selected_source_bundle_sha256") == bundle
        and result.get("chapter_scope_identity") == scope
        and result.get("source_ledger_sha256") == sha(ledger)
        and result.get("human_review_sha256") == ids.get("human_review_sha256") == review_sha
        and attestation.get("review_sha256") == review_sha
        and isinstance(attestation.get("review_bytes"), str)
        and sha(attestation["review_bytes"].encode()) == review_sha
        and result.get("brief_key") == run["expected_brief_identity"] == ids["brief_identity"]
        and result.get("argument_key") == ids["argument_identity"]
        and result.get("audit_keys") == ids["audit_identities"]
        and result.get("script_key") == ids["script_identity"]
        and result.get("adaptation_key") == ids["adaptation_identity"]
        and result.get("text_provenances") == [provenance] * 4,
        "completed script mismatch",
    )


def restore(root: Path, files: dict[str, bytes]) -> None:
    """Restore only native allowlisted members into a new private root."""
    require(
        root.is_dir() and not root.is_symlink() and not any(root.iterdir()), "fresh root required"
    )
    for name, raw in files.items():
        require(NATIVE_PATH.fullmatch(name) is not None, "restore member outside allowlist")
        acquisition._private_write(root / name, raw, private_root=root)


def collect(root: Path) -> bytes:
    files: dict[str, bytes] = {}
    for path in sorted((root / "book-candidates").rglob("*")):
        require(not path.is_symlink(), "checkpoint symlink refused")
        if path.is_dir():
            continue
        name = path.relative_to(root).as_posix()
        require(NATIVE_PATH.fullmatch(name) is not None, "unexpected native checkpoint file")
        files[name] = evaluation._read(path, MAX_MEMBER)
    return pack(files)


def partial_checkpoint(root: Path) -> tuple[bytes | None, int, bool]:
    """Best effort bounded evidence, never a complete/resumable phase result."""
    files: dict[str, bytes] = {}
    omitted = 0
    truncated = False
    total = 0
    try:
        base = root / "book-candidates"
        if base.is_symlink() or not base.is_dir():
            return None, 0, True
        scanned = 0
        for directory, dirs, names in os.walk(base, followlinks=False):
            parent = Path(directory)
            for name in list(dirs):
                if (parent / name).is_symlink():
                    dirs.remove(name)
                    omitted += 1
            for name in names:
                scanned += 1
                if scanned > MAX_FILES * 4:
                    truncated = True
                    break
                path = parent / name
                relative = path.relative_to(root).as_posix()
                try:
                    if (
                        not NATIVE_PATH.fullmatch(relative)
                        or not stat.S_ISREG(path.lstat().st_mode)
                        or path.resolve() != path.absolute()
                        or len(files) >= MAX_FILES - 1
                    ):
                        omitted += 1
                        continue
                    data = evaluation._read(path, MAX_MEMBER)
                    if not data or total + len(data) > MAX_PACKET - MAX_HEADER - 4:
                        omitted += 1
                        continue
                    files[relative] = data
                    total += len(data)
                except Exception:
                    omitted += 1
            if truncated:
                break
        if files:
            return pack(files), omitted, truncated
    except Exception:
        return None, omitted, True
    return None, omitted, truncated


def failed_phase(
    root: Path, run: dict[str, Any], result: dict[str, object]
) -> tuple[dict[str, object], bytes | None]:
    """Sanitized terminal envelope, even when archive finalization itself fails."""
    output, omitted, truncated = partial_checkpoint(root)
    if output is not None:
        try:
            files = unpack(output)
            marker = "book-candidates/failed-phase.json"
            files[marker] = evaluation._json_bytes(
                {"status": "PARTIAL_NONRESUMABLE", "manifest_sha256": content_fingerprint(run)}
            )
            output = pack(files)
        except Exception:
            output = None
            truncated = True
    report: dict[str, object] = {
        "status": "PRIVATE_PHASE_FAILED_NO_RETRY",
        "manifest_sha256": content_fingerprint(run),
        "owner": run["owner"],
        "checkpoint_sha256": sha(output) if output is not None else None,
        "checkpoint_bytes": len(output) if output is not None else 0,
        "retention": "PARTIAL_NONRESUMABLE" if output is not None else "OUTPUT_NOT_RETAINED",
        "omitted_members": omitted,
        "inventory_truncated": truncated,
        "publish_eligible": False,
    }
    for key in ("brief_identity", "configured_execution_receipt_identity", "final_result_identity"):
        if pipeline_plan.is_digest(result.get(key)):
            report[key] = result[key]
    return report, output


def persist_checkpoint(path: Path, packet: bytes, expected_sha256: str) -> None:
    """Owner-side durable write; never claims external backup."""
    require(sha(packet) == expected_sha256, "checkpoint response checksum mismatch")
    unpack(packet)
    acquisition._private_write(path, packet, private_root=path.parent)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    require(
        sha(evaluation._read(path, MAX_PACKET)) == expected_sha256, "checkpoint reread mismatch"
    )


def execute_private_phase(
    manifest: object,
    packet: bytes,
    checkpoint: bytes | None,
    *,
    verified_commit: str,
    verified_workspace: str,
) -> tuple[dict[str, object], bytes | None]:
    with _packet_profile_scope(packet):
        return _execute_private_phase(
            manifest,
            packet,
            checkpoint,
            verified_commit=verified_commit,
            verified_workspace=verified_workspace,
        )


def _execute_private_phase(
    manifest: object,
    packet: bytes,
    checkpoint: bytes | None,
    *,
    verified_commit: str,
    verified_workspace: str,
) -> tuple[dict[str, object], bytes | None]:
    """Worker consumer for a future authenticated, reviewed SDK Function launcher.

    The launcher must supply independently established deployment identity and
    durable one-shot claim. This function does not establish those authorities.
    """
    run, inputs, restored = preflight(manifest, packet, checkpoint)
    require(
        verified_commit == run["commit"] and verified_workspace == run["workspace"],
        "worker identity mismatch",
    )
    with tempfile.TemporaryDirectory(prefix="clipper-private-phase-") as temporary:
        root = Path(temporary)
        restore(root, restored)
        selected = root / "book-candidates" / "selected-scopes" / f"{run['bundle_sha256']}.json"
        section = root / "book-candidates" / "section-scopes" / f"{run['section_sha256']}.json"
        for path, raw in ((selected, inputs["selected.json"]), (section, inputs["section.json"])):
            acquisition._private_write(path, raw, private_root=root)
        review = None
        if run["phase"] == "script":
            review = root / "review.json"
            acquisition._private_write(review, inputs["review.json"], private_root=root)
        config = pipeline_plan.strict_json(inputs["config.json"])
        producer = scripting._ORIGINAL_LOCAL_CHAPTER_COMPLETION
        runner = BookOrchestrator(root)
        # No source prose or model output on the provider's standard streams.
        with (
            tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            result: dict[str, object] = {}
            try:
                result = chapter.evaluate_hybrid_chapter(
                    runner,
                    selected,
                    section,
                    pipeline_config=config,
                    plan=chapter.ChapterPlan(
                        brief_cpu=run["phase"] == "brief",
                        adaptation_cpu=run["phase"] == "script",
                        script_cpu=run["phase"] == "script",
                    ),
                    review_file=review,
                    expected_brief_identity=run["expected_brief_identity"],
                    argument_completion=producer,
                    audit_completion=producer,
                    reconcile_completion=producer,
                    adaptation_completion=producer,
                    script_completion=producer,
                )
                expected_status = (
                    "BRIEF_READY_UNREVIEWED"
                    if run["phase"] == "brief"
                    else "CHAPTER_SCRIPT_READY_UNREVIEWED"
                )
                require(
                    result["status"] == expected_status
                    and result["automation_claim"]
                    == ("ACTUAL_CPU" if run["accelerator"] == "none" else "ACTUAL_CUDA"),
                    "actual phase output not verified",
                )
                if run["phase"] == "brief":
                    verified = selected_scope.import_chapter(root, selected)
                    chapter_host._hybrid_review_packet(runner, verified.chapter_number, result)
                output = collect(root)
            except Exception as error:
                report, partial = failed_phase(root, run, result)
                return {**report, **chapter.phase_diagnostic(error)}, partial
        return {
            "status": expected_status,
            "retention": "COMPLETE",
            "manifest_sha256": content_fingerprint(run),
            "owner": run["owner"],
            "checkpoint_sha256": sha(output),
            "checkpoint_bytes": len(output),
            "brief_identity": result["brief_identity"],
            "configured_execution_receipt_identity": result[
                "configured_execution_receipt_identity"
            ],
            "final_result_identity": result.get("final_result_identity"),
            "publish_eligible": False,
        }, output
