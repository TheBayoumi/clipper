"""Offline detached-launcher tests; never authenticate or allocate a resource."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, Mock

import pytest
from test_books_private_phase import _brief, _completed

from clipper.books import private_modal, private_phase
from clipper.books import private_modal_detached as det
from clipper.stage_contracts import content_fingerprint

APP = "ap-" + "a" * 22
CALL = "fc-" + "B" * 24


class FakeVolume:
    def __init__(self, store: dict[str, dict[str, bytes]], name: str) -> None:
        self.name = name
        self.files = store[name]

    @contextmanager
    def batch_upload(self):
        files = self.files

        class Up:
            def put_file(self, handle, path):
                files[path.lstrip("/")] = handle.read()

        yield Up()

    def read_file(self, path):
        data = self.files[path]
        yield data[:5]
        yield data[5:]


class FakeObjects:
    def __init__(self, store: dict[str, dict[str, bytes]]) -> None:
        self.store = store
        self.delete = Mock(side_effect=AssertionError("private volume deletion attempted"))

    def create(self, name, *, allow_existing, environment_name, client):
        assert allow_existing is False and environment_name == "main"
        if name in self.store:
            raise RuntimeError("exists")
        self.store[name] = {}


class FakeFunctionTimeoutError(Exception):
    pass


class FakeModal:
    def __init__(self) -> None:
        self.store: dict[str, dict[str, bytes]] = {}
        self.Volume = Mock()
        self.Volume.objects = FakeObjects(self.store)
        self.Volume.from_name.side_effect = lambda n, **_: FakeVolume(self.store, n)
        self.FunctionCall = Mock()
        self.exception = SimpleNamespace(FunctionTimeoutError=FakeFunctionTimeoutError)


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, spawn_ok: bool = True):
    tmp_path.chmod(0o700)
    manifest, packet = _brief()
    identity = content_fingerprint(manifest)
    client = MagicMock()
    modal = FakeModal()
    app = Mock(app_id=APP)
    function = Mock()
    function.spawn.return_value = Mock(object_id=CALL if spawn_ok else "bad")
    factory_calls: list[dict] = []

    @contextmanager
    def scope(**kw):
        scope.kw = kw  # type: ignore[attr-defined]
        yield

    app.run.side_effect = scope
    monkeypatch.setattr(private_modal, "identify", lambda expected: (modal, client))
    monkeypatch.setattr(private_modal, "verify_checkout", lambda *_: None)

    def factory(_modal, _run, **kw):
        factory_calls.append(kw)
        return app, function

    monkeypatch.setattr(private_modal, "factory", factory)
    cleanup = Mock(return_value=True)
    monkeypatch.setattr(private_modal, "cleanup", cleanup)
    return {
        "manifest": manifest,
        "packet": packet,
        "identity": identity,
        "client": client,
        "modal": modal,
        "function": function,
        "factory_calls": factory_calls,
        "cleanup": cleanup,
        "scope": scope,
    }


def test_read_retained_brief_only_fetches_the_pinned_checkpoint(monkeypatch):
    manifest, _, raw, report = _completed()
    workspace = manifest["workspace"]
    name = private_modal.volume_name(manifest)
    volume = Mock()
    blob = private_modal.compress_checkpoint(raw)
    volume.read_file.return_value = iter([blob[:5], blob[5:]])
    sdk, client = Mock(), MagicMock()
    sdk.Volume.from_name.return_value = volume
    identify = Mock(return_value=(sdk, client))
    monkeypatch.setattr(private_modal, "identify", identify)

    result = det.read_retained_brief(
        workspace,
        manifest_sha256=report["manifest_sha256"],
        checkpoint_sha256=report["checkpoint_sha256"],
        brief_identity=report["brief_identity"],
    )
    assert result == blob
    identify.assert_called_once_with(workspace)
    sdk.Volume.from_name.assert_called_once_with(
        name, environment_name="main", create_if_missing=False, client=client
    )
    volume.read_file.assert_called_once_with("checkpoint.bin")
    assert len(volume.method_calls) == 1
    assert len(sdk.method_calls) == 1
    client.__exit__.assert_called_once_with(None, None, None)


@pytest.mark.parametrize(
    "fault",
    ["manifest", "workspace", "missing", "oversize", "close", "damaged", "digest", "brief"],
)
def test_retained_brief_refuses_unverified_data(monkeypatch, fault):
    manifest, _, raw, report = _completed()
    workspace = manifest["workspace"]
    sdk, client = Mock(), MagicMock()
    identify = Mock(return_value=(sdk, client))
    monkeypatch.setattr(private_modal, "identify", identify)
    volume = sdk.Volume.from_name.return_value
    blob = private_modal.compress_checkpoint(raw)
    volume.read_file.return_value = [blob]
    if fault == "manifest":
        report["manifest_sha256"] = "a" * 40
    elif fault == "workspace":
        workspace = ""
    elif fault == "missing":
        volume.read_file.side_effect = FileNotFoundError("private detail")
    elif fault == "oversize":
        monkeypatch.setattr(private_modal, "VOLUME_CHECKPOINT_SIZE_LIMIT", len(blob) - 1)
    elif fault == "close":
        client.__exit__.side_effect = RuntimeError("private detail")
    elif fault == "damaged":
        volume.read_file.return_value = [blob[:-1]]
    elif fault == "digest":
        report["checkpoint_sha256"] = "0" * 64
    else:
        report["brief_identity"] = "0" * 64
    with pytest.raises(private_phase.PrivatePhaseError) as exc:
        det.read_retained_brief(
            workspace,
            manifest_sha256=report["manifest_sha256"],
            checkpoint_sha256=report["checkpoint_sha256"],
            brief_identity=report["brief_identity"],
        )
    assert "private detail" not in str(exc.value)
    if fault in {"manifest", "workspace"}:
        identify.assert_not_called()
    else:
        volume.read_file.assert_called_once_with("checkpoint.bin")
        client.__exit__.assert_called_once_with(None, None, None)


def _start(tmp_path, ctx, **kw):
    return det.start(
        ctx["manifest"],
        ctx["packet"],
        None,
        approved_manifest_sha256=ctx["identity"],
        execute=True,
        checkout=tmp_path,
        journal_root=tmp_path,
        **kw,
    )


def _assert_volume_retained(tmp_path, ctx, *, events_expected=1):
    name = private_modal.volume_name(ctx["manifest"])
    ctx["modal"].Volume.objects.delete.assert_not_called()
    assert ctx["modal"].store[name]["packet.bin"] == ctx["packet"]
    records = [json.loads(p.read_bytes()) for p in tmp_path.glob("*/0*.json")]
    retained = [record["volume"] for record in records if record["event"] == "VOLUME_RETAINED"]
    assert retained == [name] * events_expected


def test_start_uploads_packet_spawns_detached_and_journals_ids(tmp_path, monkeypatch):
    ctx = _setup(tmp_path, monkeypatch)
    result = _start(tmp_path, ctx, now=lambda: 1000.0)
    name = private_modal.volume_name(ctx["manifest"])
    assert name.startswith("clipper-private-") and len(name) <= 64
    assert result["status"] == "DETACHED_RUNNING"
    assert result["call_id"] == CALL and result["app_id"] == APP
    assert ctx["modal"].store[name] == {"packet.bin": ctx["packet"]}
    assert ctx["factory_calls"][0]["restrict_access"] is det.RESTRICT_ACCESS
    assert ctx["factory_calls"][0]["volume"] is not None
    assert ctx["scope"].kw["detach"] is True
    ctx["function"].spawn.assert_called_once_with(ctx["manifest"], name)
    ctx["cleanup"].assert_not_called()
    _assert_volume_retained(tmp_path, ctx)
    attach = json.loads(next(tmp_path.glob("*/ATTACH.json")).read_bytes())
    assert attach["call_id"] == CALL and attach["volume"] == name
    ctx["client"].__exit__.assert_called_once_with(None, None, None)
    with pytest.raises(FileExistsError):
        _start(tmp_path, ctx)


def test_start_bad_call_id_cleans_app_and_retains_volume(tmp_path, monkeypatch):
    ctx = _setup(tmp_path, monkeypatch, spawn_ok=False)
    result = _start(tmp_path, ctx)
    assert result["status"] == "PRIVATE_PHASE_BLOCKED_NO_RETRY"
    assert result["call_id"] is None
    ctx["cleanup"].assert_called_once()
    _assert_volume_retained(tmp_path, ctx)


def test_preflight_only_does_not_authenticate(tmp_path, monkeypatch):
    manifest, packet = _brief()
    monkeypatch.setattr(private_modal, "identify", Mock(side_effect=AssertionError))
    result = det.start(
        manifest,
        packet,
        None,
        approved_manifest_sha256=content_fingerprint(manifest),
        execute=False,
        checkout=tmp_path,
        journal_root=tmp_path,
    )
    assert result["status"] == "PREFLIGHT_ONLY"


def _poll(tmp_path, ctx, monkeypatch, get, now=2000.0, identity=None):
    ctx["modal"].FunctionCall.from_id.return_value = Mock(get=get)
    out = tmp_path / "out" / "result.bin"
    out.parent.mkdir(mode=0o700, exist_ok=True)
    result = det.poll(
        ctx["manifest"],
        approved_manifest_sha256=identity or ctx["identity"],
        journal_root=tmp_path,
        output=out,
        now=lambda: now,
    )
    return result, out


def test_poll_pending_keeps_app_and_volume(tmp_path, monkeypatch):
    ctx = _setup(tmp_path, monkeypatch)
    _start(tmp_path, ctx, now=lambda: 1000.0)
    result, out = _poll(tmp_path, ctx, monkeypatch, Mock(side_effect=TimeoutError()))
    assert result["status"] == "DETACHED_PENDING"
    ctx["cleanup"].assert_not_called()
    _assert_volume_retained(tmp_path, ctx)
    assert len(ctx["modal"].store) == 1
    assert not out.exists()
    assert ctx["modal"].FunctionCall.from_id.call_args.args[0] == CALL


def test_poll_past_deadline_cleans_app_and_retains_volume(tmp_path, monkeypatch):
    ctx = _setup(tmp_path, monkeypatch)
    _start(tmp_path, ctx, now=lambda: 1000.0)
    late = 1000.0 + ctx["manifest"]["timeout_seconds"] + det.DEADLINE_MARGIN_SECONDS + 1
    result, out = _poll(tmp_path, ctx, monkeypatch, Mock(side_effect=TimeoutError()), now=late)
    assert result["status"] == "PRIVATE_PHASE_BLOCKED_NO_RETRY"
    ctx["cleanup"].assert_called_once()
    assert result["cleanup_verified"] is True
    _assert_volume_retained(tmp_path, ctx, events_expected=2)
    assert not out.exists()


@pytest.mark.parametrize(
    ("error", "event"),
    [
        (RuntimeError, "POLL_FAILED_NO_RETRY"),
        (FakeFunctionTimeoutError, "WORKER_TIMEOUT_NO_RETRY"),
    ],
)
def test_failed_function_call_cleans_app_and_retains_volume(tmp_path, monkeypatch, error, event):
    ctx = _setup(tmp_path, monkeypatch)
    _start(tmp_path, ctx, now=lambda: 1000.0)
    get = Mock(side_effect=error("private error details"))
    result, out = _poll(tmp_path, ctx, monkeypatch, get)
    assert result["status"] == "PRIVATE_PHASE_BLOCKED_NO_RETRY"
    assert result["cleanup_verified"] is True
    assert not out.exists()
    ctx["cleanup"].assert_called_once_with(APP, ANY)
    ctx["function"].spawn.assert_called_once()
    _assert_volume_retained(tmp_path, ctx, events_expected=2)
    records = [p.read_text() for p in tmp_path.glob("*/0*.json")]
    assert all("private error details" not in row for row in records)
    events = [json.loads(row)["event"] for row in records]
    assert [name for name in events if name.endswith("_NO_RETRY")] == [event]


def _report(ctx, raw):
    _, _, expected, report = _completed()
    assert raw == expected and report["manifest_sha256"] == ctx["identity"]
    return report


def _raw():
    return _completed()[2]


def test_poll_success_reads_volume_persists_and_retains(tmp_path, monkeypatch):
    ctx = _setup(tmp_path, monkeypatch)
    _start(tmp_path, ctx, now=lambda: 1000.0)
    raw = _raw()
    name = private_modal.volume_name(ctx["manifest"])
    ctx["modal"].store[name]["checkpoint.bin"] = private_modal.compress_checkpoint(raw)
    get = Mock(return_value=(_report(ctx, raw), None))
    result, out = _poll(tmp_path, ctx, monkeypatch, get)
    assert result["status"] == "BRIEF_READY_UNREVIEWED"
    assert result["checkpoint_saved"] is True and out.read_bytes() == raw
    ctx["cleanup"].assert_called_once()
    assert result["cleanup_verified"] is True
    _assert_volume_retained(tmp_path, ctx, events_expected=2)
    events = [json.loads(p.read_bytes())["event"] for p in tmp_path.glob("*/0*.json")]
    assert "DETACHED_FINISHED" in events
    again, _ = _poll(tmp_path, ctx, monkeypatch, get)
    assert again["status"] == "ALREADY_FINISHED"


def test_poll_corrupt_volume_checkpoint_rejected_and_volume_retained(tmp_path, monkeypatch):
    ctx = _setup(tmp_path, monkeypatch)
    _start(tmp_path, ctx, now=lambda: 1000.0)
    raw = _raw()
    name = private_modal.volume_name(ctx["manifest"])
    other = private_modal.compress_checkpoint(
        private_phase.pack(
            {"book-candidates/hybrid_argument/" + "c" * 64 + "/raw-1.json": b"different"}
        )
    )
    ctx["modal"].store[name]["checkpoint.bin"] = other
    result, out = _poll(tmp_path, ctx, monkeypatch, Mock(return_value=(_report(ctx, raw), None)))
    assert result["status"] == "PRIVATE_PHASE_BLOCKED_NO_RETRY"
    assert not out.exists()
    assert result["cleanup_verified"] is True
    _assert_volume_retained(tmp_path, ctx, events_expected=2)


@pytest.mark.parametrize("cleanup_failure", ["app_stop", "client_close"])
def test_unverified_cleanup_blocks_and_stays_retryable(tmp_path, monkeypatch, cleanup_failure):
    ctx = _setup(tmp_path, monkeypatch)
    _start(tmp_path, ctx, now=lambda: 1000.0)
    raw = _raw()
    name = private_modal.volume_name(ctx["manifest"])
    ctx["modal"].store[name]["checkpoint.bin"] = private_modal.compress_checkpoint(raw)
    if cleanup_failure == "app_stop":
        ctx["cleanup"].return_value = False
    else:
        ctx["client"].__exit__.side_effect = RuntimeError("client close failed")
    get = Mock(return_value=(_report(ctx, raw), None))
    result, _ = _poll(tmp_path, ctx, monkeypatch, get)
    assert result["status"] == "PRIVATE_PHASE_BLOCKED_NO_RETRY"
    assert result["cleanup_verified"] is False
    _assert_volume_retained(tmp_path, ctx, events_expected=2)
    events = [json.loads(p.read_bytes())["event"] for p in tmp_path.glob("*/0*.json")]
    assert "DETACHED_FINISHED" not in events


def test_poll_owner_mismatch_rejected(tmp_path, monkeypatch):
    ctx = _setup(tmp_path, monkeypatch)
    _start(tmp_path, ctx, now=lambda: 1000.0)
    report = {
        "status": "BRIEF_READY_UNREVIEWED",
        "manifest_sha256": ctx["identity"],
        "owner": "c" * 64,
        "publish_eligible": False,
    }
    result, out = _poll(tmp_path, ctx, monkeypatch, Mock(return_value=(report, None)))
    assert result["status"] == "PRIVATE_PHASE_BLOCKED_NO_RETRY"
    assert not out.exists()
    assert result["cleanup_verified"] is True
    _assert_volume_retained(tmp_path, ctx, events_expected=2)


def test_poll_requires_matching_attach(tmp_path, monkeypatch):
    ctx = _setup(tmp_path, monkeypatch)
    _start(tmp_path, ctx)
    with pytest.raises(private_phase.PrivatePhaseError):
        _poll(tmp_path, ctx, monkeypatch, Mock(), identity="d" * 64)


def test_remote_volume_entry_commits_checkpoint(tmp_path, monkeypatch):
    manifest, packet = _brief()
    raw = _raw()
    monkeypatch.setattr(private_modal, "VOLUME_MOUNT", str(tmp_path))
    (tmp_path / "packet.bin").write_bytes(packet)
    monkeypatch.setattr(
        private_modal, "_execute_in_container", lambda m, p, c: ({"status": "x"}, raw)
    )
    commit = Mock()
    fake = Mock()
    fake.Volume.from_name.return_value = Mock(commit=commit)
    monkeypatch.setitem(__import__("sys").modules, "modal", fake)
    report, none = private_modal._remote_phase_volume(manifest, "clipper-private-x")
    assert none is None and report == {"status": "x"}
    assert private_modal.decompress_checkpoint((tmp_path / "checkpoint.bin").read_bytes()) == raw
    commit.assert_called_once()
    assert not (tmp_path / "checkpoint.bin.tmp").exists()


def test_factory_mounts_volume_with_network_blocked_and_no_secrets():
    modal = Mock()
    app = modal.App.return_value
    private_modal.factory(modal, _brief()[0], restrict_access=True, volume="V")
    kw = app.function.call_args.kwargs
    assert kw["volumes"] == {"/vol": "V"}
    assert kw["block_network"] is True and kw["restrict_modal_access"] is True
    assert "secrets" not in kw and kw["retries"] == 0


def test_remote_volume_entry_survives_blocked_commit(tmp_path, monkeypatch):
    manifest, packet = _brief()
    raw = _raw()
    monkeypatch.setattr(private_modal, "VOLUME_MOUNT", str(tmp_path))
    (tmp_path / "packet.bin").write_bytes(packet)
    monkeypatch.setattr(
        private_modal, "_execute_in_container", lambda m, p, c: ({"status": "x"}, raw)
    )
    fake = Mock()
    fake.Volume.from_name.return_value = Mock(commit=Mock(side_effect=RuntimeError("401")))
    monkeypatch.setitem(__import__("sys").modules, "modal", fake)
    report, _ = private_modal._remote_phase_volume(manifest, "clipper-private-x")
    assert report == {"status": "x"} and (tmp_path / "checkpoint.bin").is_file()


def _l4_manifest():
    manifest, _ = _brief()
    manifest["accelerator"] = "L4"
    manifest["resource_approval"] = "EXPLICIT_PRIVATE_L4_PHASE"
    return manifest


def test_manifest_accelerator_and_approval_must_agree():
    assert private_phase.validate_manifest(_l4_manifest())["accelerator"] == "L4"
    for accelerator, approval in (
        ("L4", "EXPLICIT_PRIVATE_CPU_PHASE"),
        ("none", "EXPLICIT_PRIVATE_L4_PHASE"),
        ("A100", "EXPLICIT_PRIVATE_L4_PHASE"),
    ):
        bad = _l4_manifest()
        bad["accelerator"], bad["resource_approval"] = accelerator, approval
        with pytest.raises(private_phase.PrivatePhaseError):
            private_phase.validate_manifest(bad)
    missing = _l4_manifest()
    del missing["accelerator"]
    with pytest.raises(private_phase.PrivatePhaseError):
        private_phase.validate_manifest(missing)


@pytest.mark.parametrize("l4", [True, False])
def test_factory_selects_l4_and_torch_wheel(l4):
    modal = Mock()
    chain = modal.Image.debian_slim.return_value
    for name in ("apt_install", "run_commands", "pip_install", "env"):
        getattr(chain, name).return_value = chain
    manifest = _l4_manifest() if l4 else _brief()[0]
    private_modal.factory(modal, manifest, volume="V")
    kw = modal.App.return_value.function.call_args.kwargs
    assert kw["gpu"] == ("L4" if l4 else None)
    assert kw["block_network"] is True and kw["retries"] == 0
    joined = " ".join(str(c) for c in chain.run_commands.call_args_list)
    assert ("torch==2.6.0+cpu" in joined) is not l4


@pytest.mark.parametrize("l4", [True, False])
def test_container_sets_qwen_device_from_manifest(l4, monkeypatch):
    import os
    import subprocess

    manifest = _l4_manifest() if l4 else _brief()[0]
    manifest["commit"] = "f" * 40
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: Mock(stdout="f" * 40, returncode=0),
    )
    from clipper.books import private_phase as phase

    monkeypatch.setattr(phase, "execute_private_phase", lambda *a, **k: ({"s": 1}, None))
    monkeypatch.setenv("MODAL_EXPECTED_WORKSPACE", manifest["workspace"])
    monkeypatch.setenv("CLIPPER_QWEN_DEVICE", "unset")
    private_modal._execute_in_container(manifest, b"", None)
    assert os.environ["CLIPPER_QWEN_DEVICE"] == ("cuda" if l4 else "cpu")


def _image_calls(profile):
    from clipper.books import model_profile

    modal = Mock()
    chain = modal.Image.debian_slim.return_value
    for name in ("apt_install", "run_commands", "pip_install", "env"):
        getattr(chain, name).return_value = chain
    kwargs = {} if profile is None else {"profile": model_profile.get(profile)}
    private_modal.factory(modal, _l4_manifest(), volume="V", **kwargs)
    pins = [a for c in chain.pip_install.call_args_list for a in c.args]
    cmds = [a for c in chain.run_commands.call_args_list for a in c.args]
    return pins, cmds


def test_factory_default_image_keeps_the_original_pins_and_default_snapshot():
    pins, cmds = _image_calls(None)
    assert "transformers==4.57.3" in pins and "huggingface_hub==0.36.2" in pins
    assert _snapshot_program(cmds, "qwen3-1.7b")


def test_factory_image_follows_the_selected_profile():
    pins, cmds = _image_calls("qwen3.5-4b")
    assert "transformers==5.24.1" in pins and "huggingface_hub==2.5.0" in pins
    assert "transformers==4.57.3" not in pins
    program = _snapshot_program(cmds, "qwen3.5-4b")
    assert program.index("scope.__enter__()") < program.index("_pinned_qwen_snapshot()")


def _snapshot_program(cmds: list[str], name: str) -> str:
    """The python program after the shell has parsed the command (what Python really gets)."""
    import ast
    import shlex

    snapshot = [c for c in cmds if "_pinned_qwen_snapshot" in c]
    assert len(snapshot) == 1
    argv = shlex.split(snapshot[0])
    assert argv[:2] == ["python", "-c"] and len(argv) == 3
    ast.parse(argv[2])  # a syntax error here is what the real image build would hit
    assert f"model_profile.use({name!r})" in argv[2]
    return argv[2]


@pytest.mark.parametrize("stage", ["identify", "volume", "upload", "factory", "app_run", "spawn"])
def test_crash_at_each_start_boundary_fails_closed_keeps_volume_and_blocks_retry(
    tmp_path, monkeypatch, stage
):
    ctx = _setup(tmp_path, monkeypatch)
    boom = RuntimeError("synthetic crash")
    if stage == "identify":
        monkeypatch.setattr(private_modal, "identify", Mock(side_effect=boom))
    elif stage == "volume":
        ctx["modal"].Volume.objects.create = Mock(side_effect=boom)
    elif stage == "upload":
        ctx["modal"].Volume.from_name.side_effect = boom
    elif stage == "factory":
        monkeypatch.setattr(private_modal, "factory", Mock(side_effect=boom))
    elif stage == "app_run":
        ctx["scope"].kw = {}
        app = Mock(app_id=APP)
        app.run.side_effect = boom
        monkeypatch.setattr(private_modal, "factory", lambda *_a, **_k: (app, ctx["function"]))
    else:
        ctx["function"].spawn.side_effect = boom
    result = _start(tmp_path, ctx)
    assert result["status"] == "PRIVATE_PHASE_BLOCKED_NO_RETRY"
    records = [json.loads(p.read_bytes()) for p in tmp_path.glob("*/0*.json")]
    events = [record["event"] for record in records]
    assert "START_FAILED_NO_RETRY" in events and "DETACHED_RUNNING" not in events
    assert "SPAWNED" not in events and not list(tmp_path.glob("*/ATTACH.json"))
    ctx["modal"].Volume.objects.delete.assert_not_called()
    if stage in {"upload", "factory", "app_run", "spawn"}:
        assert "VOLUME_RETAINED" in events
    if stage == "spawn":
        ctx["cleanup"].assert_called_once()
    with pytest.raises(FileExistsError):
        _start(tmp_path, ctx)


def test_a_detached_start_without_the_zero_overage_record_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FP-40 and FP-41: no approval means no Volume, no upload and no spawn."""
    ctx = _setup(tmp_path, monkeypatch)
    ctx["manifest"]["merchant_zero_overage"] = False
    ctx["identity"] = content_fingerprint(ctx["manifest"])
    identify = Mock(side_effect=AssertionError("provider opened before qualification"))
    monkeypatch.setattr(private_modal, "identify", identify)

    with pytest.raises(private_phase.PrivatePhaseError, match="zero-overage"):
        _start(tmp_path, ctx)
    identify.assert_not_called()
    assert ctx["factory_calls"] == []


def test_a_detached_start_with_the_record_proceeds_to_create_the_volume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _setup(tmp_path, monkeypatch)
    assert ctx["manifest"]["merchant_zero_overage"] is True

    result = _start(tmp_path, ctx)
    assert result["status"] == "DETACHED_RUNNING"
    assert ctx["factory_calls"]


def test_the_shared_guard_enforces_the_accelerator_and_approval_pair() -> None:
    """FP-40: the guard itself rejects a mismatched pair, not only the manifest contract."""
    qualified = {
        "accelerator": "none",
        "resource_approval": "EXPLICIT_PRIVATE_CPU_PHASE",
        "merchant_zero_overage": True,
    }
    private_phase.require_live_qualification(qualified)

    for accelerator, approval in (
        ("L4", "EXPLICIT_PRIVATE_CPU_PHASE"),
        ("A100", "EXPLICIT_PRIVATE_L4_PHASE"),
        ("none", None),
    ):
        with pytest.raises(private_phase.PrivatePhaseError, match="resource approval"):
            private_phase.require_live_qualification(
                {
                    "accelerator": accelerator,
                    "resource_approval": approval,
                    "merchant_zero_overage": True,
                }
            )


def test_a_live_start_with_a_mismatched_pair_never_reaches_the_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _setup(tmp_path, monkeypatch)
    ctx["manifest"]["accelerator"] = "L4"
    ctx["manifest"]["resource_approval"] = "EXPLICIT_PRIVATE_CPU_PHASE"
    ctx["identity"] = content_fingerprint(ctx["manifest"])
    identify = Mock(side_effect=AssertionError("provider opened before qualification"))
    monkeypatch.setattr(private_modal, "identify", identify)

    with pytest.raises(private_phase.PrivatePhaseError):
        _start(tmp_path, ctx)
    identify.assert_not_called()


def test_a_valid_resource_approval_cannot_compensate_for_missing_qualification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FP-40: approval of resources is not approval of the merchant terms."""
    ctx = _setup(tmp_path, monkeypatch)
    assert (ctx["manifest"]["accelerator"], ctx["manifest"]["resource_approval"]) in (
        private_phase.RESOURCE_APPROVALS
    )
    ctx["manifest"]["merchant_zero_overage"] = False
    ctx["identity"] = content_fingerprint(ctx["manifest"])

    with pytest.raises(private_phase.PrivatePhaseError, match="zero-overage"):
        _start(tmp_path, ctx)


def test_an_invalid_merchant_qualification_value_is_refused() -> None:
    """FP-40: the record must be an explicit true, never a truthy stand-in."""
    qualified = {
        "accelerator": "none",
        "resource_approval": "EXPLICIT_PRIVATE_CPU_PHASE",
        "merchant_zero_overage": "yes",
    }
    with pytest.raises(private_phase.PrivatePhaseError, match="zero-overage"):
        private_phase.require_live_qualification(qualified)


def test_a_false_merchant_qualification_is_refused_by_the_guard() -> None:
    with pytest.raises(private_phase.PrivatePhaseError, match="zero-overage"):
        private_phase.require_live_qualification(
            {
                "accelerator": "none",
                "resource_approval": "EXPLICIT_PRIVATE_CPU_PHASE",
                "merchant_zero_overage": False,
            }
        )


def test_a_non_boolean_merchant_record_fails_the_manifest_contract(tmp_path: Path) -> None:
    manifest, _packet = _brief()
    manifest["merchant_zero_overage"] = "true"
    with pytest.raises(private_phase.PrivatePhaseError, match="zero-overage"):
        private_phase.validate_manifest(manifest)


def test_controller_uses_exact_detached_call_once_and_accepts_only_clean_terminal(
    tmp_path, monkeypatch
):
    import time

    ctx = _setup(tmp_path, monkeypatch)
    raw = _raw()

    def finish(*, timeout):
        assert timeout == 0
        name = private_modal.volume_name(ctx["manifest"])
        ctx["modal"].store[name]["checkpoint.bin"] = private_modal.compress_checkpoint(raw)
        return _report(ctx, raw), None

    get = Mock(side_effect=[TimeoutError(), ("unused", None)])

    def poll_once(**kwargs):
        if not hasattr(poll_once, "seen"):
            poll_once.seen = True
            raise TimeoutError
        return finish(**kwargs)

    get.side_effect = poll_once
    ctx["modal"].FunctionCall.from_id.return_value = Mock(get=get)
    wait = Mock()
    monkeypatch.setattr(det.time, "sleep", wait)

    def run():
        return det.manage(
            ctx["manifest"],
            ctx["packet"],
            None,
            pin=ctx["identity"],
            journal_root=tmp_path,
            deadline=time.time() + 4000,
            poll_seconds=4,
        )

    report, output = run()
    assert report == private_modal.response(
        _report(ctx, raw), raw, ctx["manifest"], ctx["identity"]
    )
    assert output == raw
    assert run() == (report, raw)
    assert get.call_count == 2
    ctx["function"].spawn.assert_called_once()
    ctx["cleanup"].assert_called_once_with(APP, ANY)
    wait.assert_called_once_with(4)
    assert ctx["modal"].FunctionCall.from_id.call_args.args == (CALL,)
    next(tmp_path.rglob("verified.bin")).write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        run()
    ctx["function"].spawn.assert_called_once()


def test_late_success_is_never_accepted(tmp_path, monkeypatch):
    ctx = _setup(tmp_path, monkeypatch)
    _start(tmp_path, ctx, now=lambda: 1000.0)
    raw = _raw()
    name = private_modal.volume_name(ctx["manifest"])
    ctx["modal"].store[name]["checkpoint.bin"] = private_modal.compress_checkpoint(raw)
    result, output = _poll(
        tmp_path,
        ctx,
        monkeypatch,
        Mock(return_value=(_report(ctx, raw), None)),
        now=1001.0 + ctx["manifest"]["timeout_seconds"] + det.DEADLINE_MARGIN_SECONDS,
    )
    assert result["status"] == "PRIVATE_PHASE_BLOCKED_NO_RETRY"
    assert not output.exists()
    ctx["cleanup"].assert_called_once()


def test_controller_detached_budget_and_ambiguous_start_stop_before_dispatch(tmp_path, monkeypatch):
    import time

    ctx = _setup(tmp_path, monkeypatch)

    def run(seconds):
        return det.manage(
            ctx["manifest"],
            ctx["packet"],
            None,
            pin=ctx["identity"],
            journal_root=tmp_path,
            deadline=time.time() + seconds,
            poll_seconds=3,
        )

    with pytest.raises(ValueError):
        run(10)
    private_modal.Journal(tmp_path, ctx["manifest"])
    with pytest.raises(ValueError):
        run(5000)
    ctx["function"].spawn.assert_not_called()


def test_detached_workspace_bound_through_resume(tmp_path, monkeypatch):
    ctx = _setup(tmp_path, monkeypatch)
    selected = "isolated-runner"
    ctx["manifest"]["workspace"] = selected
    ctx["identity"] = content_fingerprint(ctx["manifest"])
    identity = Mock(return_value=(ctx["modal"], ctx["client"]))
    monkeypatch.setattr(private_modal, "identify", identity)
    monkeypatch.setenv("MODAL_EXPECTED_WORKSPACE", selected)
    _start(tmp_path, ctx, now=lambda: 1000.0)
    identity.assert_called_once_with(selected)
    identity.reset_mock()
    monkeypatch.setenv("MODAL_EXPECTED_WORKSPACE", "different-runner")
    with pytest.raises(private_phase.PrivatePhaseError, match="workspace"):
        _poll(tmp_path, ctx, monkeypatch, Mock())
    identity.assert_not_called()
    ctx["modal"].FunctionCall.from_id.assert_not_called()
    ctx["cleanup"].assert_not_called()
    monkeypatch.setenv("MODAL_EXPECTED_WORKSPACE", selected)
    result, _ = _poll(tmp_path, ctx, monkeypatch, Mock(side_effect=TimeoutError()))
    assert result["status"] == "DETACHED_PENDING"
    identity.assert_called_once_with(selected)
    ctx["function"].spawn.assert_called_once()


def test_foreign_attach_cannot_choose_workspace_for_cleanup(tmp_path, monkeypatch):
    ctx = _setup(tmp_path, monkeypatch)
    _start(tmp_path, ctx, now=lambda: 1000.0)
    path = next(tmp_path.glob("*/ATTACH.json"))
    row = json.loads(path.read_bytes())
    row["run"]["workspace"] = "different-runner"
    row["manifest_sha256"] = content_fingerprint(row["run"])
    row["volume"] = private_modal.volume_name(row["run"])
    path.write_text(json.dumps(row))
    with pytest.raises(private_phase.PrivatePhaseError):
        _poll(tmp_path, ctx, monkeypatch, Mock(), identity=row["manifest_sha256"])
    ctx["modal"].FunctionCall.from_id.assert_not_called()
    ctx["cleanup"].assert_not_called()


@pytest.mark.parametrize("profile", ["qwen3-1.7b", "qwen3-1.7b-constrained-audit"])
def test_trial_uses_the_reviewed_public_text_and_only_brief_stages(tmp_path, profile):
    from public_book_fixture_support import synthetic_brief_packet

    from clipper.books import pipeline_plan

    reviewed = "d47fd8f041fffa8ada054644d8f538d0961170133a38a17b33f1b1645c0fc97d"
    packet = synthetic_brief_packet(tmp_path, reviewed, profile=profile)
    files = private_phase.unpack(packet)
    assert set(files) == {"config.json", "selected.json", "section.json"}
    config = pipeline_plan.strict_json(files["config.json"])
    assert config["source_sha256"] == private_phase.sha(files["selected.json"])
    assert config["targets"] == ["brief"]
    assert {k for k, v in config["stages"].items() if v["enabled"]} == {
        "source",
        "argument",
        "audits",
        "reconcile",
    }
    assert private_phase.packet_profile(packet).name == profile
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="synthetic text changed"):
        synthetic_brief_packet(other, "0" * 64)
