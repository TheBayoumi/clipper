"""Idempotent provisioning for the Modal volumes the worker apps mount.

Deploys resolve volumes with ``create_if_missing=False`` so a missing volume
fails loudly. A fresh environment therefore needs one deliberate provisioning
step before its first deploy. This module is that step, and it is never called
implicitly: nothing here runs on a normal deploy.

It reads first and creates only what the read reported missing, so running it
twice creates nothing the second time and it never creates a volume that a
preflight read was measuring.

Usage:
    python -m clipper.modal_volume_provision [--environment main] [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from typing import Iterable, Sequence

from .modal_volume_preflight import APP_VOLUMES

__all__ = ["provision_volumes", "worker_volume_names"]


def worker_volume_names() -> list[str]:
    """Every volume name the worker apps mount, in first-seen order."""

    seen: dict[str, None] = {}
    for names in APP_VOLUMES.values():
        for name in names:
            seen.setdefault(name, None)
    return list(seen)


def provision_volumes(
    modal: object,
    names: Iterable[str] | None = None,
    *,
    environment: str = "main",
    dry_run: bool = False,
) -> dict[str, tuple[str, ...]]:
    """Create the volumes that are absent, and only those.

    Returns ``{"existing": (...), "missing": (...), "created": (...)}``. With
    ``dry_run`` nothing is created and ``created`` is empty.
    """

    wanted = list(names) if names is not None else worker_volume_names()
    from_name = modal.Volume.from_name  # type: ignore[attr-defined]

    existing: list[str] = []
    missing: list[str] = []
    for name in wanted:
        try:
            handle = from_name(name, create_if_missing=False, environment_name=environment)
            # from_name is lazy; hydrate() is what asks the server. Without it a
            # missing volume looks present and the create loop never runs.
            handle.hydrate()
        except Exception as exc:
            if type(exc).__name__ == "NotFoundError":
                missing.append(name)
                continue
            raise
        existing.append(name)

    created: list[str] = []
    if not dry_run:
        for name in missing:
            # Only a name this run has just confirmed absent is created, and the
            # create is idempotent, so a concurrent run cannot produce a
            # duplicate or clobber data.
            objects = getattr(modal.Volume, "objects", None)  # type: ignore[attr-defined]
            if objects is not None and hasattr(objects, "create"):
                objects.create(name, allow_existing=True, environment_name=environment)
            else:  # pragma: no cover - older SDKs
                from_name(name, create_if_missing=True, environment_name=environment).hydrate()
            created.append(name)

    return {"existing": tuple(existing), "missing": tuple(missing), "created": tuple(created)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--environment", default="main")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    import modal

    result = provision_volumes(modal, environment=args.environment, dry_run=args.dry_run)
    print(
        "existing=%d missing=%d created=%d"
        % (len(result["existing"]), len(result["missing"]), len(result["created"]))
    )
    for name in result["existing"]:
        print("  present %s" % name)
    for name in result["missing"]:
        print("  %s %s" % ("would create" if args.dry_run else "created", name))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
