"""Read-only preflight for the Modal volumes the worker apps mount.

Every volume an app mounts must already exist. Resolving a name with
``create_if_missing=True`` turns a missing volume into an empty one, so the app
looks healthy while the run later fails on data that was never there. This
module resolves each required name with ``create_if_missing=False`` and reports
every missing volume in a single error, before any app is built.

It never creates a volume and never writes to one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

__all__ = [
    "APP_VOLUMES",
    "DATA_VOLUMES",
    "VolumePreflightError",
    "check_volumes",
]


class VolumePreflightError(RuntimeError):
    """Raised when a required volume is absent or an expected data volume is empty."""

    def __init__(self, missing: Sequence[str], empty: Sequence[str]) -> None:
        self.missing = tuple(missing)
        self.empty = tuple(empty)
        parts = []
        if self.missing:
            parts.append("missing volumes: " + ", ".join(self.missing))
        if self.empty:
            parts.append("volumes with no data: " + ", ".join(self.empty))
        super().__init__("; ".join(parts))


# Volume names each app mounts, keyed by the file that resolves them.
APP_VOLUMES: Mapping[str, tuple[str, ...]] = {
    "scripts/modal_open_models.py": ("clipper-hf-cache", "clipper-media-cache"),
    "scripts/modal_pipeline.py": ("clipper-media-cache", "clipper-production-artifacts"),
    "scripts/modal_qwen_keyframes.py": ("clipper-qwen-keyframes",),
    "scripts/modal_trellis2.py": ("clipper-trellis2-weights",),
    "scripts/modal_wan_s2v.py": ("clipper-wan2-weights",),
    "src/clipper/providers/modal_speech.py": ("clipper-media-cache",),
}

# Volumes whose whole purpose is to hold weights or model output: an empty one is
# a failure, not a cold cache, because the app cannot populate it on its own.
DATA_VOLUMES: tuple[str, ...] = (
    "clipper-trellis2-weights",
    "clipper-wan2-weights",
)


def _unique(names: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for name in names:
        seen.setdefault(name, None)
    return list(seen)


def check_volumes(
    modal: object,
    names: Iterable[str] | None = None,
    *,
    environment: str = "main",
    require_data: Iterable[str] | None = None,
) -> dict[str, int]:
    """Resolve every required volume without creating anything.

    Returns a mapping of volume name to the number of entries at its root.
    Raises :class:`VolumePreflightError` listing every missing volume and every
    data volume that came back empty, so one run reports all problems.
    """

    wanted = _unique(names if names is not None else (n for ns in APP_VOLUMES.values() for n in ns))
    data_required = set(_unique(require_data if require_data is not None else DATA_VOLUMES))
    from_name = modal.Volume.from_name  # type: ignore[attr-defined]

    missing: list[str] = []
    empty: list[str] = []
    sizes: dict[str, int] = {}
    for name in wanted:
        try:
            volume = from_name(name, create_if_missing=False, environment_name=environment)
            # from_name is lazy: it builds a handle without asking the server.
            # hydrate() is the call that actually resolves the name, so absence
            # is only established here, never by the constructor.
            volume.hydrate()
        except Exception as exc:
            if type(exc).__name__ == "NotFoundError":
                missing.append(name)
                continue
            # An authentication or authorization failure is not evidence that the
            # volume is absent, so it must not be reported as one.
            raise
        try:
            # A recursive read is one call and counts real files; a single-level
            # listdir can report NotFoundError for a populated volume whose root
            # holds only directories, which would look like an empty volume.
            entries = [e for e in volume.iterdir("", recursive=True) if e.type.name != "DIRECTORY"]
        except Exception as exc:
            if type(exc).__name__ == "NotFoundError":
                entries = []
            else:
                raise
        sizes[name] = len(entries)
        if name in data_required and not entries:
            empty.append(name)

    if missing or empty:
        raise VolumePreflightError(missing, empty)
    return sizes
