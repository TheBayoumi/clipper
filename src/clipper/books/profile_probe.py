"""Model-load probe: does a registered profile load and generate on the pinned image?

Uses only a made-up public sentence, never book text or a private packet. The container is
the same reviewed image the private phase uses (pinned commit, offline pinned snapshot), so a
pass here answers the runtime questions (loader class, torch and transformers pairing,
tokenizer and chat template, speed) before any chapter run. Nothing runs without --execute.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

from . import model_profile, private_modal, private_phase

PROBE_PROMPT = "Reply with one short sentence about why the sky looks blue."
PROBE_TOKENS = 24
MAX_TIMEOUT = 900  # the approved invocation ceiling for the load probe
BREAKDOWN_TOKENS = 64  # fixed decode length for every variant comparison
BREAKDOWN_PROFILE_TOKENS = 12  # steps captured by the profiler, on top of a warmup
EXPERTS_BACKENDS = ("eager", "batched_mm", "grouped_mm")


def probe_in_container(
    profile_name: str, speed: bool = False, breakdown: bool = False
) -> dict[str, object]:
    """Runs inside the container. Returns facts only; generated text is hashed, not kept."""
    import os

    from . import scripting

    os.environ["CLIPPER_QWEN_DEVICE"] = "cuda"
    started = time.monotonic()
    report: dict[str, object] = {"profile": profile_name}
    with model_profile.use(profile_name):
        profile = model_profile.active()
        report["model"] = profile.model
        report["revision"] = profile.revision
        report["model_class"] = profile.model_class
        for package in ("torch", "transformers", "huggingface_hub", "lm-format-enforcer"):
            report["version_" + package] = version(package)
        torch = importlib.import_module("torch")

        report["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        request = {
            "messages": [{"role": "user", "content": PROBE_PROMPT}],
            "seed": 1,
            "max_new_tokens": PROBE_TOKENS,
        }
        model, tokenizer = scripting._script_pipeline()
        report["load_seconds"] = round(time.monotonic() - started, 2)
        report["tokenizer_eos_token_id"] = tokenizer.eos_token_id
        report["generation_config_eos_token_id"] = getattr(
            getattr(model, "generation_config", None), "eos_token_id", None
        )
        generation_started = time.monotonic()
        raw = scripting._run_pinned_qwen(request, normalize_script=True)
        report["generate_seconds"] = round(time.monotonic() - generation_started, 2)
        report["reencoded_text_tokens"] = len(
            tokenizer(str(raw), add_special_tokens=False)["input_ids"]
        )
        report["generated_sha256"] = hashlib.sha256(str(raw).encode()).hexdigest()
        report["generated_chars"] = len(str(raw))
        if torch.cuda.is_available():
            report["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if speed:
            report["speed"] = _speed_probe(model, tokenizer, torch)
        if breakdown:
            report["breakdown"] = _breakdown_probe(model, tokenizer, torch)
    report["scope"] = "load and basic generate only; not chapter-generator qualification"
    # An empty generation is a failed probe, not a pass.
    report["status"] = "PROBE_OK" if report.get("generated_chars") else "PROBE_EMPTY_GENERATION"
    return report


def _gpu_samples(stop: Any, out: list[list[int]]) -> None:
    """Sample per-GPU utilization percent with nvidia-smi until stop is set (counts only)."""
    import subprocess

    while not stop.is_set():
        try:
            text = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout
            out.append([int(x) for x in text.split()])
        except Exception:
            out.append([])
        stop.wait(0.5)


def _speed_probe(model: Any, tokenizer: Any, torch: Any) -> dict[str, object]:
    """Timed fixed-length generation on a made-up public prompt: tokens per second, per-GPU
    utilization and memory, device placement. Generated text is neither kept nor returned."""
    import threading

    messages = [{"role": "user", "content": PROBE_PROMPT + " Then keep writing in plain words."}]
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    ids = {k: v.to(model.device) for k, v in ids.items()}
    placement: dict[str, int] = {}
    for device in getattr(model, "hf_device_map", {}).values():
        placement[str(device)] = placement.get(str(device), 0) + 1
    result: dict[str, object] = {"placement_modules_per_device": placement}
    runs: list[dict[str, object]] = []
    for label, count in (("warmup", 32), ("timed_256", 256)):
        stop = threading.Event()
        samples: list[list[int]] = []
        thread = threading.Thread(target=_gpu_samples, args=(stop, samples), daemon=True)
        thread.start()
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.inference_mode():
            out = model.generate(**ids, max_new_tokens=count, min_new_tokens=count, do_sample=False)
        torch.cuda.synchronize()
        seconds = time.monotonic() - started
        stop.set()
        thread.join(timeout=2)
        new = int(out.shape[-1]) - int(ids["input_ids"].shape[-1])
        per_gpu: dict[str, list[int]] = {}
        for sample in samples:
            for index, value in enumerate(sample):
                per_gpu.setdefault(str(index), []).append(value)
        runs.append(
            {
                "label": label,
                "new_tokens": new,
                "seconds": round(seconds, 2),
                "tok_s": round(new / seconds, 2),
                "util_mean_pct": {k: round(sum(v) / len(v), 1) for k, v in per_gpu.items() if v},
                "util_max_pct": {k: max(v) for k, v in per_gpu.items() if v},
                "samples": len(samples),
            }
        )
    result["runs"] = runs
    result["gpu_count"] = torch.cuda.device_count()
    result["peak_gib_per_gpu"] = [
        round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
        for i in range(torch.cuda.device_count())
    ]
    return result


def _text_config(model: Any) -> Any:
    """The config the expert modules read their dispatch backend from (text config if nested)."""
    config = getattr(model, "config", None)
    nested = getattr(config, "text_config", None)
    return nested if nested is not None else config


def _experts_backend(model: Any) -> str | None:
    """The experts implementation the model will dispatch to, read, never guessed."""
    value = getattr(_text_config(model), "_experts_implementation", None)
    return value if isinstance(value, str) else None


def _set_experts_backend(model: Any, name: str) -> None:
    """Point the expert modules at another registered implementation (no weight change)."""
    for config in (getattr(model, "config", None), _text_config(model)):
        if config is not None:
            config._experts_implementation = name


def _device_map_order(model: Any) -> list[str]:
    """The ordered device map, so a split is reported as it actually runs."""
    mapping = getattr(model, "hf_device_map", None) or {}
    return [f"{name}:{device}" for name, device in mapping.items()]


def _timed_generate(model: Any, ids: Any, torch: Any, tokens: int) -> dict[str, object]:
    """Fixed-length greedy generation, timed on the wall clock with a sync at both ends."""
    torch.cuda.synchronize()
    started = time.monotonic()
    with torch.inference_mode():
        out = model.generate(**ids, max_new_tokens=tokens, min_new_tokens=tokens, do_sample=False)
    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    new = int(out.shape[-1]) - int(ids["input_ids"].shape[-1])
    return {
        "new_tokens": new,
        "seconds": round(seconds, 2),
        "tok_s": round(new / seconds, 2),
        "ms_per_token": round(seconds * 1000 / max(new, 1), 1),
    }


def _profile_decode(
    model: Any, ids: Any, torch: Any, baseline: dict[str, object]
) -> dict[str, object]:
    """Where the per-token time goes: kernel launches, device time, CPU time, top kernels."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    started = time.monotonic()
    with (
        profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof,
        torch.inference_mode(),
    ):
        out = model.generate(
            **ids,
            max_new_tokens=BREAKDOWN_PROFILE_TOKENS,
            min_new_tokens=BREAKDOWN_PROFILE_TOKENS,
            do_sample=False,
        )
    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    steps = int(out.shape[-1]) - int(ids["input_ids"].shape[-1])
    events = prof.key_averages()
    kernels = [event for event in events if getattr(event, "self_device_time_total", 0) > 0]
    launches = sum(int(event.count) for event in kernels)
    cuda_us = sum(event.self_device_time_total for event in kernels)
    cpu_us = sum(event.self_cpu_time_total for event in events)
    top = sorted(kernels, key=lambda event: event.self_device_time_total, reverse=True)[:12]
    step_us = seconds * 1e6 / max(steps, 1)
    return {
        "steps": steps,
        "profiled_seconds": round(seconds, 2),
        "kernel_launches_total": launches,
        "kernel_launches_per_step": round(launches / max(steps, 1), 1),
        "cuda_time_per_step_us": round(cuda_us / max(steps, 1)),
        "cpu_time_per_step_us": round(cpu_us / max(steps, 1)),
        "step_us_from_profile_wall": round(step_us),
        "device_busy_fraction": round(cuda_us / max(step_us * steps, 1), 3),
        "baseline_ms_per_token": baseline.get("ms_per_token"),
        "top_kernels": [
            {
                "key": event.key,
                "count": int(event.count),
                "cuda_us": round(event.self_device_time_total),
            }
            for event in top
        ],
    }


def _breakdown_probe(model: Any, tokenizer: Any, torch: Any) -> dict[str, object]:
    """Measures the decode path: actual experts backend, device split, profiled per-step cost,
    and the same fixed decode under each registered experts backend. Counts and timings only;
    generated text is neither kept nor returned."""
    messages = [{"role": "user", "content": PROBE_PROMPT + " Then keep writing in plain words."}]
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    ids = {k: v.to(model.device) for k, v in ids.items()}
    original = _experts_backend(model)
    result: dict[str, object] = {
        "expert_backend": original,
        "device_map_order": _device_map_order(model),
    }
    with torch.inference_mode():
        model.generate(**ids, max_new_tokens=16, min_new_tokens=16, do_sample=False)
    baseline = _timed_generate(model, ids, torch, BREAKDOWN_TOKENS)
    result["baseline"] = baseline
    result["profile"] = _profile_decode(model, ids, torch, baseline)
    variants: list[dict[str, object]] = []
    for name in EXPERTS_BACKENDS:
        entry: dict[str, object] = {"backend": name}
        if name == original:
            entry["note"] = "already active"
            entry.update(baseline)
            variants.append(entry)
            continue
        try:
            _set_experts_backend(model, name)
            with torch.inference_mode():
                model.generate(**ids, max_new_tokens=8, min_new_tokens=8, do_sample=False)
            entry.update(_timed_generate(model, ids, torch, BREAKDOWN_TOKENS))
        except Exception as exc:  # a backend that cannot run here is a result, not a failure
            entry["error"] = type(exc).__name__
        finally:
            if original is not None:
                _set_experts_backend(model, original)
        variants.append(entry)
    result["variants"] = variants
    return result


def build(
    modal: Any, commit: str, profile_name: str, timeout_seconds: int, accelerator: str = "L4"
) -> tuple[Any, Any]:
    """The reviewed private-phase image with the probe as the entry point (L4, no network)."""
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise private_phase.PrivatePhaseError("invalid source commit")
    if not 60 <= timeout_seconds <= MAX_TIMEOUT:
        raise private_phase.PrivatePhaseError("probe timeout out of range")
    profile = model_profile.get(profile_name)
    manifest = {"commit": commit, "accelerator": accelerator, "timeout_seconds": timeout_seconds}
    return private_modal.factory(modal, manifest, profile=profile, entry=probe_in_container)


def run(
    commit: str,
    profile_name: str,
    timeout_seconds: int,
    *,
    execute: bool,
    journal_root: Path | None = None,
    accelerator: str = "L4",
    speed: bool = False,
    breakdown: bool = False,
    detach: bool = False,
    collect: str | None = None,
) -> dict[str, Any]:
    plan = {
        "commit": commit,
        "profile": profile_name,
        "accelerator": accelerator,
        "speed": speed,
        "breakdown": breakdown,
        "timeout_seconds": timeout_seconds,
        "inputs": "made-up public sentence only",
    }
    if not execute:
        return {"status": "PLAN_ONLY", **plan}
    if journal_root is None:
        raise private_phase.PrivatePhaseError("probe journal root required")
    # Reviewed workspace identity first (same check the private phase uses), then a one-shot
    # marker: the same probe plan cannot start twice.
    if collect is not None:
        # A detached probe outlives the client that started it: fetch its result later.
        modal, client = private_modal.identify()
        try:
            return dict(modal.FunctionCall.from_id(collect).get())
        finally:
            private_modal.close_client(client)
    modal, client = private_modal.identify()
    try:
        journal_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        marker = journal_root / (
            hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() + ".started"
        )
        try:
            descriptor = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            raise private_phase.PrivatePhaseError("this probe plan already started") from None
        os.close(descriptor)
        app, function = build(modal, commit, profile_name, timeout_seconds, accelerator)
        if detach:
            # The probe has to survive the client: a client that exits takes a non-detached
            # app with it, which is what killed every earlier attempt mid-load.
            with app.run(client=client, detach=True, environment_name="main"):
                call = function.spawn(profile_name, speed, breakdown)
            handle = {"call_id": call.object_id, "app_id": app.app_id}
            (journal_root / "call.json").write_text(json.dumps(handle, sort_keys=True))
            return {"status": "PROBE_DETACHED", **handle, "plan": plan}
        with app.run(client=client, detach=False, environment_name="main"):
            result = function.remote(profile_name, speed, breakdown)
    finally:
        private_modal.close_client(client)
    return {**result, "plan": plan}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    parser.add_argument("--journal-root", type=Path)
    parser.add_argument("--accelerator", default="L4")
    parser.add_argument("--speed", action="store_true")
    parser.add_argument("--breakdown", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--collect", default=None)
    args = parser.parse_args(argv)
    try:
        result = run(
            args.commit,
            args.profile,
            args.timeout_seconds,
            execute=args.execute,
            journal_root=args.journal_root,
            accelerator=args.accelerator,
            speed=args.speed,
            breakdown=args.breakdown,
            detach=args.detach,
            collect=args.collect,
        )
    except Exception as exc:
        print(json.dumps({"status": "PROBE_FAILED", "error": type(exc).__name__}))
        return 2
    print(json.dumps(result, sort_keys=True, default=str))
    return 0 if result.get("status") in ("PLAN_ONLY", "PROBE_OK", "PROBE_DETACHED") else 2


if __name__ == "__main__":
    sys.exit(main())
