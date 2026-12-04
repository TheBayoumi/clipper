"""vLLM engine probe: the same synthetic decode, measured under vLLM instead of transformers.

The transformers probe (`profile_probe`) showed what the pinned stack costs on 2x L4: about
8,872 kernel launches per decode step, 155 ms of CPU per step against 59 ms of CUDA, and a
15.8% device-busy fraction. That is a launch-bound step, which is what continuous batching
plus CUDA graphs are supposed to remove. This probe answers the question directly: with the
same checkpoint, the same made-up sentence and the same decode length, how many tokens per
second does vLLM produce on the same two L4s?

It is deliberately isolated from the pinned image: vLLM pins its own torch and CUDA kernels,
so it must not share the private phase's environment. Nothing here reads book text, and
nothing runs without --execute.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

PROBE_PROMPT = "Reply with one short sentence about why the sky looks blue."
PROBE_TOKENS = 24  # same short generate as the transformers probe
TIMED_TOKENS = 256  # same timed decode length as the transformers probe
BREAKDOWN_TOKENS = 64  # same short decode length as the transformers breakdown
# CUDA graph capture failed: max_num_seqs (256) exceeds available Mamba cache blocks (40).
# The decode probe needs one sequence, which limits KV cache demand on the two L4s.
MAX_NUM_SEQS = 8
MAX_SUPPORTED_NUM_SEQS = 40  # Mamba cache block count for CUDA graph capture
MAX_TIMEOUT = 1800  # vLLM needs longer than the transformers probe: graph capture is slow
DEFAULT_ACCELERATOR = "L4:2"
WEIGHTS_DIR = "/root/hf/Qwen3.6-35B-A3B-FP8"
MODEL_ID = "Qwen/Qwen3.6-35B-A3B-FP8"
REVISION = "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"


def _image(modal: Any) -> Any:
    """The official vLLM image, pulled rather than built.

    A pip build of vLLM plus a baked 35 GB checkpoint cannot finish inside the client window
    this environment gives a launcher, and an interrupted build takes the app with it. The
    published image is a pull (a minute or two inside the container's startup) and the
    checkpoint is fetched at start instead of baked.
    """
    return (
        modal.Image.from_registry("vllm/vllm-openai:v0.34.0", add_python="3.12")
        # The published image's entrypoint is the `vllm` CLI; Modal needs to run its own
        # python, so the entrypoint is cleared.
        .entrypoint([])
        # CUDA graph capture failed with "No module named 'cutlass'": vLLM 0.34.0 imports the
        # CUTLASS Python DSL during warm-up, and this image does not ship it. The version is
        # vLLM's own pin (requirements/cuda.txt); the [cu13] extra is left off because the
        # image already carries the CUDA 13 runtime that vLLM's build installs it for.
        .pip_install("nvidia-cutlass-dsl==4.8.0")
        .env(
            {
                "HF_HOME": "/root/hf",
                # Modal installs its own 3.12 interpreter; vLLM's wheels live in the image's
                # site-packages, so point this interpreter at them.
                "PYTHONPATH": "/usr/local/lib/python3.12/site-packages",
            }
        )
    )


def _ensure_image_packages() -> list[str]:
    """Make the pulled image's own wheels importable under Modal's interpreter.

    Modal runs the function with a 3.12 interpreter it installs itself, while vLLM, torch and
    the CUDA kernels live in the image's own site-packages. The directory is not the same on
    every tag, so it is discovered at import time. Only directories matching the running
    interpreter's minor version are added: the compiled extensions are ABI-specific, and a
    3.11 directory under a 3.12 interpreter would fail in a more confusing way than a miss.
    """
    import glob

    wanted = f"python{sys.version_info.major}.{sys.version_info.minor}"
    patterns = (
        f"/usr/local/lib/{wanted}/dist-packages",
        f"/usr/local/lib/{wanted}/site-packages",
        f"/usr/lib/{wanted}/dist-packages",
        f"/usr/lib/{wanted}/site-packages",
        f"/opt/*/lib/{wanted}/site-packages",
        f"/opt/venv/lib/{wanted}/site-packages",
        f"/root/.venv/lib/{wanted}/site-packages",
    )
    added: list[str] = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            if os.path.isdir(path) and path not in sys.path:
                added.append(path)
    if added:
        # The image's environment goes in front: Modal vendors its own copies of common
        # libraries under /__modal/deps, and those older copies shadow the image's (that is
        # how an import of `typing_extensions.Sentinel` fails inside vLLM, and how a protobuf
        # runtime older than the image's generated code raises a gencode/runtime error).
        sys.path[:0] = added
        # vLLM inspects a model class by running `python -m vllm.model_executor.models.registry`
        # in a subprocess, and a fresh interpreter only knows what the environment tells it.
        # Without this the inspection dies with `No module named 'vllm'` and vLLM reports it
        # as the opaque "failed to be inspected".
        inherited = os.environ.get("PYTHONPATH", "")
        prefix = [path for path in added if path not in inherited.split(os.pathsep)]
        os.environ["PYTHONPATH"] = os.pathsep.join(prefix + ([inherited] if inherited else []))
        # Modal has already imported its vendored copies by the time the function runs, so a
        # new sys.path order alone is not enough: a module already in sys.modules keeps being
        # reused. Drop the vendored copies that the image also ships, so the next import
        # resolves to the image's own version. Vendored modules the image does not ship, which
        # is what Modal itself runs on, are left alone.
        for name in list(sys.modules):
            module = sys.modules.get(name)
            origin = getattr(module, "__file__", None) or ""
            if not origin.startswith("/__modal/deps"):
                continue
            top = name.split(".")[0]
            # A package is a directory in the image; a single-file module such as
            # `typing_extensions.py` is not, and missing that distinction leaves the older
            # vendored copy in place.
            shipped = any(
                os.path.isdir(os.path.join(path, top))
                or os.path.isfile(os.path.join(path, f"{top}.py"))
                for path in added
            )
            if shipped:
                sys.modules.pop(name, None)
    return added


def import_check(max_num_seqs: int = MAX_NUM_SEQS) -> dict[str, Any]:
    """Runs in a CPU container: proves the image's wheels import under Modal's interpreter.

    A GPU launch is the expensive way to discover an import path problem, so this mode
    answers the same question for a few cents: does `torch` and `vllm` import here, and which
    version does it find? It never loads the model and never touches a GPU.
    """
    import importlib
    import importlib.metadata as metadata
    import importlib.util

    added = _ensure_image_packages()
    try:
        torch = importlib.import_module("torch")
        importlib.import_module("vllm")
    except Exception as exc:
        visible = [path for path in sys.path if "packages" in path]
        raise RuntimeError(
            f"{type(exc).__name__}: {exc}; added={added}; sys_path={visible}"
        ) from None
    # vLLM imports part of its engine lazily, so the import check walks the modules the probe
    # reaches after the top-level import. Each failure is reported rather than raised: one CPU
    # run should show every missing piece, not the first one.
    lazy: dict[str, str] = {}
    for name in (
        "vllm.entrypoints.llm",
        "vllm.v1.engine.llm_engine",
        "vllm.v1.worker.gpu_worker",
        "vllm.sampling_params",
        "huggingface_hub",
    ):
        try:
            importlib.import_module(name)
            lazy[name] = "ok"
        except Exception as exc:
            lazy[name] = f"{type(exc).__name__}: {exc}"[:200]
    # Does the engine actually accept this checkpoint's architecture? That is the other half
    # of "will this image run the model", and it fails on the GPU as an opaque
    # "failed to be inspected", so the CPU check answers it with the traceback attached.
    import traceback

    engine: dict[str, Any] = {}
    try:
        cutlass_spec = importlib.util.find_spec("cutlass")
        engine["cutlass_origin"] = cutlass_spec.origin if cutlass_spec else None
    except (ImportError, ValueError) as exc:
        engine["cutlass_origin"] = f"{type(exc).__name__}: {exc}"
    try:
        importlib.import_module("cutlass")
        engine["cutlass_import"] = "ok"
    except Exception as exc:
        engine["cutlass_import"] = f"{type(exc).__name__}: {exc}"
    try:
        engine["version_cutlass"] = metadata.version("nvidia-cutlass-dsl")
    except metadata.PackageNotFoundError:
        engine["version_cutlass"] = None
    architecture = "Qwen3_5MoeForConditionalGeneration"
    try:
        registry = importlib.import_module("vllm.model_executor.models.registry")
        names = sorted(getattr(registry, "_VLLM_MODELS", getattr(registry, "_MODELS", {})))
        engine["qwen3_architectures"] = [name for name in names if "Qwen3" in name][:40]
        engine["has_architecture"] = architecture in names
        # Importing the model class is what the engine does first, and its failure is the
        # opaque "failed to be inspected". The registry holds a lazy entry per architecture,
        # so loading that entry reproduces the engine's own import with the traceback kept.
        entries = getattr(registry, "_VLLM_MODELS", None) or getattr(registry, "_MODELS", {})
        entry = entries.get(architecture)
        engine["entry"] = repr(entry)[:200]
        loader = getattr(entry, "load_model_cls", None)
        if loader is None:
            engine["load_model_cls"] = "no lazy loader on this entry"
        else:
            try:
                engine["load_model_cls"] = f"ok: {loader()!r}"[:200]
            except Exception:
                engine["load_model_cls"] = "RAISED " + traceback.format_exc()[-1200:]
        # vLLM logs the real reason it rejects a model and raises a generic message, so the
        # engine's log is captured to a file and returned. Without this the cause exists only
        # in container output, which a detached call cannot show.
        import logging
        import tempfile

        log_handle = tempfile.NamedTemporaryFile(  # noqa: SIM115 - closed below
            prefix="vllm-inspect-", suffix=".log", delete=False
        )
        log_path = log_handle.name
        log_handle.close()
        handler = logging.FileHandler(log_path)
        handler.setLevel(logging.DEBUG)
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.DEBUG)
        try:
            arg_utils = importlib.import_module("vllm.engine.arg_utils")
            engine_args = arg_utils.EngineArgs(
                model=MODEL_ID,
                tokenizer=MODEL_ID,
                trust_remote_code=True,
                tensor_parallel_size=2,
                max_num_seqs=max_num_seqs,
                language_model_only=True,
                max_model_len=8192,
            )
            engine_args.create_model_config()
            engine["model_config"] = "ok"
        except Exception:
            engine["model_config"] = "RAISED " + traceback.format_exc()[-700:]
        handler.flush()
        root_logger.removeHandler(handler)
        handler.close()
        if os.path.exists(log_path):
            with open(log_path, encoding="utf-8", errors="replace") as log_file:
                engine["engine_log_tail"] = log_file.read()[-3000:]
        try:
            module = importlib.import_module("vllm.models.qwen3_5")
            engine["model_module"] = (f"ok: {getattr(module, architecture, 'class missing')!r}")[
                :200
            ]
        except Exception:
            engine["model_module"] = "RAISED " + traceback.format_exc()[-1200:]
        engine["pins"] = [
            requirement
            for requirement in (metadata.requires("vllm") or [])
            if "transformers" in requirement or requirement.startswith("torch")
        ]
    except Exception:
        engine["registry"] = "RAISED " + traceback.format_exc()[-600:]
    try:
        transformers = importlib.import_module("transformers")
        config = transformers.AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
        engine["declared_architectures"] = getattr(config, "architectures", None)
        engine["model_type"] = getattr(config, "model_type", None)
        engine["version_transformers"] = transformers.__version__
    except Exception:
        engine["config"] = "RAISED " + traceback.format_exc()[-600:]

    extensions = importlib.import_module("typing_extensions")
    return {
        "status": "IMPORT_OK",
        "python": sys.version.split()[0],
        "version_torch": metadata.version("torch"),
        "version_vllm": metadata.version("vllm"),
        "torch_cuda": torch.version.cuda,
        "typing_extensions": getattr(extensions, "__version__", "unknown"),
        "has_sentinel": hasattr(extensions, "Sentinel"),
        "lazy_imports": lazy,
        "engine": engine,
        "sys_path": list(sys.path),
        "added_paths": added,
        "inputs": "none",
    }


def _measure(vllm: Any, torch: Any, llm: Any, prompt: str) -> dict[str, Any]:
    """Warm up, then time the same decode lengths the transformers probe reports.

    Device-wide used memory is sampled after each generate returns, so the reported peak
    is a lower bound on the true peak, not a captured high-water mark.
    """
    sampling = vllm.SamplingParams
    device_count = torch.cuda.device_count()
    peak_used_bytes = [0] * device_count
    total_bytes = [0] * device_count

    def run(tokens: int) -> dict[str, Any]:
        started = time.monotonic()
        output = llm.generate(
            [prompt], sampling(temperature=0.0, max_tokens=tokens, ignore_eos=True)
        )
        elapsed = time.monotonic() - started
        # Post-generate device-wide usage gives a lower bound, not a high-water mark.
        for index in range(device_count):
            free, total = torch.cuda.mem_get_info(index)
            peak_used_bytes[index] = max(peak_used_bytes[index], total - free)
            total_bytes[index] = total
        completion = output[0].outputs[0]
        produced = len(completion.token_ids)
        return {
            "requested_tokens": tokens,
            "new_tokens": produced,
            "seconds": round(elapsed, 2),
            "tok_s": round(produced / elapsed, 2) if elapsed > 0 and produced else 0.0,
            "ms_per_token": round(elapsed * 1000 / produced, 1) if produced else None,
            "text_sha256": hashlib.sha256(completion.text.encode()).hexdigest(),
            "chars": len(completion.text),
        }

    warmup = run(PROBE_TOKENS)
    breakdown = run(BREAKDOWN_TOKENS)
    timed = run(TIMED_TOKENS)
    return {
        "warmup": warmup,
        "breakdown": breakdown,
        "timed_256": timed,
        "peak_gib_per_gpu": [round(used / 1024**3, 2) for used in peak_used_bytes],
        "peak_gib_per_gpu_basis": (
            "device-wide used memory sampled after each generate returns; "
            "lower bound, not a high-water mark"
        ),
        "total_gib_per_gpu": [round(total / 1024**3, 2) for total in total_bytes],
    }


@contextmanager
def _capture_output() -> Iterator[Callable[[], str]]:
    """Capture stdout and stderr at the descriptor level so child processes inherit them."""
    sys.stdout.flush()
    sys.stderr.flush()
    with ExitStack() as cleanup:
        log_file = cleanup.enter_context(tempfile.NamedTemporaryFile(delete=False))
        log_path = Path(log_file.name)
        cleanup.callback(log_path.unlink, missing_ok=True)

        for fd in (1, 2):
            original = os.dup(fd)
            cleanup.callback(os.close, original)
            cleanup.callback(os.dup2, original, fd, inheritable=os.get_inheritable(fd))
            os.dup2(log_file.fileno(), fd)

        def tail() -> str:
            sys.stdout.flush()
            sys.stderr.flush()
            # Read through a separate descriptor so seeking cannot move the writers' offset.
            with log_path.open("rb") as reader:
                size = reader.seek(0, os.SEEK_END)
                reader.seek(max(0, size - 4 * 6000))
                return reader.read(4 * 6000).decode("utf-8", errors="replace")[-6000:]

        try:
            yield tail
        finally:
            sys.stdout.flush()
            sys.stderr.flush()


def probe_in_container(
    profile_name: str, speed: bool, breakdown: bool, max_num_seqs: int = MAX_NUM_SEQS
) -> dict[str, Any]:
    """Runs inside the GPU container. Synthetic prompt only; no private input."""
    with _capture_output() as log_tail:
        import importlib
        import importlib.metadata as metadata

        _ensure_image_packages()
        torch = importlib.import_module("torch")
        os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"
        vllm = importlib.import_module("vllm")
        hub = importlib.import_module("huggingface_hub")

        download_seconds: float | None = None
        # Return a string traceback because vLLM exceptions may not survive serialization.
        try:
            download_started = time.monotonic()
            hub.snapshot_download(MODEL_ID, revision=REVISION, local_dir=WEIGHTS_DIR)
            download_seconds = round(time.monotonic() - download_started, 2)

            started = time.monotonic()
            llm = vllm.LLM(
                model=WEIGHTS_DIR,
                tokenizer=WEIGHTS_DIR,
                tensor_parallel_size=2,
                max_num_seqs=max_num_seqs,
                language_model_only=True,
                max_model_len=8192,
                # On two L4s, the weights leave too little room for cache blocks at 0.85.
                gpu_memory_utilization=0.95,
                trust_remote_code=True,
                disable_log_stats=True,
            )
        except Exception:
            import traceback

            return {
                "status": "PROBE_LOAD_FAILED",
                "engine": "vllm",
                "model": MODEL_ID,
                "revision": REVISION,
                "download_seconds": download_seconds,
                "traceback": traceback.format_exc()[-4000:],
                "container_log_tail": log_tail(),
                "inputs": "made-up public sentence only",
            }
        load_seconds = round(time.monotonic() - started, 2)
        measured = _measure(vllm, torch, llm, PROBE_PROMPT)
        result = {
            "status": "PROBE_OK",
            "engine": "vllm",
            "profile": profile_name,
            "model": MODEL_ID,
            "revision": REVISION,
            "cuda": torch.cuda.get_device_name(0),
            "gpu_count": torch.cuda.device_count(),
            "version_vllm": metadata.version("vllm"),
            "version_torch": metadata.version("torch"),
            "download_seconds": download_seconds,
            "load_seconds": load_seconds,
            "speed": speed,
            "breakdown": breakdown,
            "measured": measured,
            "scope": "engine comparison only; not chapter-generator qualification",
            "inputs": "made-up public sentence only",
        }
    # A detached call has no client to return to: the log line is how the result survives.
    print(json.dumps(result, sort_keys=True, default=str), flush=True)
    return result


def _probe_client(expected_workspace: str) -> tuple[Any, Any]:
    """Modal client for a probe, on a named workspace, from environment credentials only.

    The private phase's `identify()` pins one workspace by design. A probe may run on an
    approved backup workspace, so the expected name is an argument here and the check is
    still a hard stop: credentials must come from the environment, no profile fallback, and
    the resolved workspace must be exactly the one the launch named.
    """
    import importlib

    from . import private_modal, private_phase

    private_phase.require(
        bool(os.environ.get("MODAL_TOKEN_ID"))
        and bool(os.environ.get("MODAL_TOKEN_SECRET"))
        and not os.environ.get("MODAL_PROFILE"),
        "probe credentials must come from the environment",
    )
    private_phase.require(os.environ.get("MODAL_ENVIRONMENT") == "main", "environment must be main")
    modal = importlib.import_module("modal")
    client = modal.Client.from_env()
    try:
        workspace = modal.Workspace.from_context(client=client)
        workspace.hydrate(client=client)
        name = str(workspace.name)
        private_phase.require(name == expected_workspace, f"workspace mismatch: {name}")
    except Exception:
        private_modal.close_client(client)
        raise
    return modal, client


def build(
    modal: Any, timeout_seconds: int, accelerator: str, *, cpu_only: bool = False
) -> tuple[Any, Any]:
    app = modal.App()
    if cpu_only:
        # The import check needs no GPU and no 32 GB: two cores and 4 GB are enough to import
        # torch and vLLM, and a CPU container cannot burn GPU credit if the import hangs.
        resources: dict[str, Any] = {"cpu": (2, 2), "memory": (4096, 4096)}
        target: Any = import_check
    else:
        resources = {
            "cpu": (4, 4),
            "memory": (32768, 32768),
            "gpu": accelerator,
        }
        target = probe_in_container
    function = app.function(
        image=_image(modal),
        block_network=False,
        single_use_containers=True,
        min_containers=0,
        max_containers=1,
        buffer_containers=0,
        retries=0,
        startup_timeout=1800,
        timeout=timeout_seconds,
        scaledown_window=2,
        **resources,
    )(target)
    return app, function


def run(
    profile_name: str,
    timeout_seconds: int,
    *,
    execute: bool,
    journal_root: Path | None = None,
    accelerator: str = DEFAULT_ACCELERATOR,
    speed: bool = False,
    breakdown: bool = False,
    detach: bool = False,
    collect: str | None = None,
    cpu_check: bool = False,
    workspace: str | None = None,
    max_num_seqs: int = MAX_NUM_SEQS,
) -> dict[str, Any]:
    if type(max_num_seqs) is not int or not 1 <= max_num_seqs <= MAX_SUPPORTED_NUM_SEQS:
        raise ValueError(
            f"max_num_seqs must be an integer in 1..{MAX_SUPPORTED_NUM_SEQS}, got {max_num_seqs!r}"
        )
    # Imported here, not at module scope: the GPU container imports this module to run
    # `probe_in_container`, and the private-phase package needs the pinned stack's
    # dependencies (yaml, numpy, opencv), which the vLLM image does not carry.
    from . import private_modal, private_phase

    plan = {
        "engine": "vllm",
        "mode": "import-check" if cpu_check else "decode-probe",
        "model": MODEL_ID,
        "revision": REVISION,
        "accelerator": "cpu" if cpu_check else accelerator,
        "speed": speed,
        "breakdown": breakdown,
        "timeout_seconds": timeout_seconds,
        "max_num_seqs": max_num_seqs,
        "workspace": workspace or private_phase.WORKSPACE,
        "inputs": "none" if cpu_check else "made-up public sentence only",
    }
    if not execute:
        return {"status": "PLAN_ONLY", **plan}
    if journal_root is None:
        raise private_phase.PrivatePhaseError("probe journal root required")
    modal, client = _probe_client(workspace or private_phase.WORKSPACE)
    try:
        if collect is not None:
            return dict(modal.FunctionCall.from_id(collect).get())
        journal_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        marker = journal_root / (
            hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() + ".started"
        )
        try:
            descriptor = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            raise private_phase.PrivatePhaseError("this probe plan already started") from None
        os.close(descriptor)
        app, function = build(modal, timeout_seconds, accelerator, cpu_only=cpu_check)
        arguments = (max_num_seqs,) if cpu_check else (profile_name, speed, breakdown, max_num_seqs)
        if detach:
            with app.run(client=client, detach=True, environment_name="main"):
                call = function.spawn(*arguments)
            handle = {"call_id": call.object_id, "app_id": app.app_id}
            (journal_root / "call.json").write_text(json.dumps(handle, sort_keys=True))
            return {"status": "PROBE_DETACHED", **handle, "plan": plan}
        with app.run(client=client, detach=False, environment_name="main"):
            result = function.remote(*arguments)
    finally:
        private_modal.close_client(client)
    return {**result, "plan": plan}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="qwen3.6-35b-a3b-fp8-constrained-audit")
    parser.add_argument("--timeout-seconds", type=int, default=MAX_TIMEOUT)
    parser.add_argument("--max-num-seqs", type=int, default=MAX_NUM_SEQS)
    parser.add_argument("--journal-root", type=Path)
    parser.add_argument("--accelerator", default=DEFAULT_ACCELERATOR)
    parser.add_argument("--speed", action="store_true")
    parser.add_argument("--breakdown", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--collect", default=None)
    parser.add_argument(
        "--workspace",
        default=None,
        help="Modal workspace the run must resolve to (default: the private phase's)",
    )
    parser.add_argument(
        "--cpu-check",
        action="store_true",
        help="CPU-only import check: prove torch and vLLM import in the image, no GPU, no model",
    )
    args = parser.parse_args(argv)
    try:
        result = run(
            args.profile,
            args.timeout_seconds,
            execute=args.execute,
            journal_root=args.journal_root,
            accelerator=args.accelerator,
            speed=args.speed,
            breakdown=args.breakdown,
            detach=args.detach,
            collect=args.collect,
            cpu_check=args.cpu_check,
            workspace=args.workspace,
            max_num_seqs=args.max_num_seqs,
        )
    except Exception as exc:
        print(
            json.dumps(
                {"status": "PROBE_FAILED", "error": type(exc).__name__, "detail": str(exc)[:400]}
            )
        )
        return 2
    print(json.dumps(result, sort_keys=True, default=str))
    return (
        0
        if result.get("status")
        in ("PLAN_ONLY", "PROBE_OK", "PROBE_DETACHED", "IMPORT_OK", "PROBE_LOAD_FAILED")
        else 2
    )


if __name__ == "__main__":
    sys.exit(main())
