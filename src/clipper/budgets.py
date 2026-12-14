"""Read and validate the declared production ceilings before wiring enforcement."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

REQUEST_FIELDS = ("max_gpu_seconds", "max_estimated_usd")


class CeilingError(ValueError):
    """A ceiling that cannot be enforced. The message names the field."""


@dataclass(frozen=True)
class Ceilings:
    """A validated pair of ceilings. Constructing one validates both fields."""

    max_gpu_seconds: float
    max_estimated_usd: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_gpu_seconds", _limit(self.max_gpu_seconds, "max_gpu_seconds"))
        object.__setattr__(
            self, "max_estimated_usd", _limit(self.max_estimated_usd, "max_estimated_usd")
        )

    def exceeded_by(self, gpu_seconds: float, estimated_usd: float) -> tuple[str, ...]:
        """Return the names of the ceilings a usage figure breaks."""
        for field, value in (("gpu_seconds", gpu_seconds), ("estimated_usd", estimated_usd)):
            _usage(value, field)
        broken: list[str] = []
        if gpu_seconds > self.max_gpu_seconds:
            broken.append("max_gpu_seconds")
        if estimated_usd > self.max_estimated_usd:
            broken.append("max_estimated_usd")
        return tuple(broken)


@dataclass(frozen=True)
class UsageTotals:
    gpu_seconds: float
    estimated_usd: float


def _usage(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CeilingError(f"{field} usage must be a number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise CeilingError(f"{field} usage exceeds the numeric range") from exc
    if not math.isfinite(number) or number < 0:
        raise CeilingError(f"{field} usage must be finite and nonnegative")
    return number


def require_usage_within_ceilings(
    ceilings: Ceilings, records: Iterable[Mapping[str, object]], *, require_evidence: bool
) -> UsageTotals:
    """Validate accounting rows before aggregation, then enforce both ceilings."""
    gpu: list[float] = []
    cost: list[float] = []
    for record in records:
        gpu.append(_usage(record.get("gpu_seconds"), "gpu_seconds"))
        cost.append(_usage(record.get("estimated_cost_usd"), "estimated_cost_usd"))
    if require_evidence and not gpu:
        raise CeilingError("production run has no usage accounting")
    try:
        totals = UsageTotals(gpu_seconds=math.fsum(gpu), estimated_usd=math.fsum(cost))
    except OverflowError as exc:
        raise CeilingError("aggregate usage exceeds the numeric range") from exc
    broken = ceilings.exceeded_by(totals.gpu_seconds, totals.estimated_usd)
    if broken:
        raise CeilingError(f"production usage exceeds {', '.join(broken)}")
    return totals


def _limit(value: object, field: str) -> float:
    """The one validation both the reader and the object use."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CeilingError(f"{field} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise CeilingError(f"{field} exceeds the numeric range") from exc
    if not math.isfinite(number):
        raise CeilingError(f"{field} must be finite, got {value!r}")
    if number <= 0:
        raise CeilingError(f"{field} must be greater than zero, got {number!r}")
    return number


def _ceiling(request: Mapping[str, object], field: str) -> float:
    if field not in request:
        raise CeilingError(f"{field} is not declared; a run without it has no ceiling")
    return _limit(request[field], field)


def read_ceilings(request: Mapping[str, object]) -> Ceilings:
    """Read both ceilings, or raise naming the one that cannot be enforced."""
    return Ceilings(
        max_gpu_seconds=_ceiling(request, "max_gpu_seconds"),
        max_estimated_usd=_ceiling(request, "max_estimated_usd"),
    )


def read_ceilings_file(path: str | Path) -> Ceilings:
    try:
        request = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CeilingError(f"cannot read the production request at {path}: {exc}") from exc
    if not isinstance(request, Mapping):
        raise CeilingError(f"the production request at {path} is not an object")
    return read_ceilings(request)
