"""Offline planner for a chapter draft video: shot count, cost and time before any GPU.

It reads only scene ids and audio seconds, never source or narration text. The cost
model is an explicit assumption supplied by the caller; the planner never starts
inference, never calls Modal and never publishes. A plan that could exceed the caps is
refused, so a paid run can only be approved against a number that was checked.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from clipper.stage_contracts import content_fingerprint

MAX_SHOT_SECONDS = 6.5
WORDS_PER_MINUTE = 150.0
ESTIMATE_BASIS = "assumed per-shot cost model, not a measured bill"


class PlanError(ValueError):
    """Invalid scene audio, sample size or a plan that breaks its caps."""


@dataclass(frozen=True)
class SceneAudio:
    scene_id: str
    audio_seconds: float


@dataclass(frozen=True)
class CostModel:
    shot_usd_low: float
    shot_usd_high: float
    shot_minutes_low: float
    shot_minutes_high: float


@dataclass(frozen=True)
class Caps:
    max_usd: float
    max_gpu_hours: float
    max_shots: int


@dataclass(frozen=True)
class Shot:
    shot_id: str
    scene_id: str
    audio_seconds: float


@dataclass(frozen=True)
class Estimate:
    usd_low: float
    usd_high: float
    gpu_hours_low: float
    gpu_hours_high: float
    basis: str = ESTIMATE_BASIS


@dataclass(frozen=True)
class Manifest:
    shots: tuple[Shot, ...]
    estimate: Estimate

    def to_dict(self) -> dict[str, Any]:
        return {
            "shots": [asdict(s) for s in self.shots],
            "estimate": asdict(self.estimate),
            "total_audio_seconds": round(sum(s.audio_seconds for s in self.shots), 3),
        }

    @property
    def fingerprint(self) -> str:
        return content_fingerprint(self.to_dict())


def seconds_from_words(words: int) -> float:
    return words / WORDS_PER_MINUTE * 60.0


def _estimate(count: int, cost: CostModel) -> Estimate:
    return Estimate(
        usd_low=count * cost.shot_usd_low,
        usd_high=count * cost.shot_usd_high,
        gpu_hours_low=count * cost.shot_minutes_low / 60.0,
        gpu_hours_high=count * cost.shot_minutes_high / 60.0,
    )


def build(scenes: list[SceneAudio], cost: CostModel) -> Manifest:
    if not scenes:
        raise PlanError("at least one scene is required")
    if len({s.scene_id for s in scenes}) != len(scenes):
        raise PlanError("scene ids must be unique")
    shots: list[Shot] = []
    for scene in scenes:
        seconds = scene.audio_seconds
        if not (isinstance(seconds, float | int) and math.isfinite(seconds) and seconds > 0):
            raise PlanError(f"{scene.scene_id}: audio seconds must be a positive finite number")
        count = math.ceil(seconds / MAX_SHOT_SECONDS - 1e-9)
        base = seconds / count
        shots += [
            Shot(f"{scene.scene_id}-shot-{i + 1:02d}", scene.scene_id, round(base, 3))
            for i in range(count)
        ]
    return Manifest(tuple(shots), _estimate(len(shots), cost))


def check_caps(manifest: Manifest, caps: Caps) -> list[str]:
    problems = []
    if manifest.estimate.usd_high > caps.max_usd:
        problems.append(
            f"usd high estimate {manifest.estimate.usd_high:.2f} exceeds cap {caps.max_usd:.2f}"
        )
    if manifest.estimate.gpu_hours_high > caps.max_gpu_hours:
        problems.append(
            f"gpu hours high estimate {manifest.estimate.gpu_hours_high:.2f} "
            f"exceeds cap {caps.max_gpu_hours:.2f}"
        )
    if len(manifest.shots) > caps.max_shots:
        problems.append(f"{len(manifest.shots)} shots exceeds cap {caps.max_shots}")
    return problems


def require_within(manifest: Manifest, caps: Caps) -> None:
    problems = check_caps(manifest, caps)
    if problems:
        raise PlanError("; ".join(problems))


def sample(manifest: Manifest, count: int, cost: CostModel) -> Manifest:
    """Evenly spaced shots in chapter order, for a small measurement run."""
    if count < 1:
        raise PlanError("sample size must be at least 1")
    total = len(manifest.shots)
    if count >= total:
        return manifest
    picked = tuple(manifest.shots[(i * total) // count] for i in range(count))
    return Manifest(picked, _estimate(count, cost))
