"""The preflight resolves volumes read-only and fails loudly on absence or emptiness."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from clipper.modal_volume_preflight import (
    APP_VOLUMES,
    VolumePreflightError,
    check_volumes,
)


class NotFoundError(Exception):
    """Stand-in for modal.exception.NotFoundError, matched by class name."""


FILE = SimpleNamespace(name="FILE")
DIRECTORY = SimpleNamespace(name="DIRECTORY")


def _entry(path: str, size: int = 1, kind=FILE):
    return SimpleNamespace(path=path, size=size, type=kind)


class _Volume:
    """A lazy handle: the constructor never asks the server, hydrate() does."""

    def __init__(self, exists, entries):
        self._exists = exists
        self._entries = entries
        self.reads = []
        self.hydrated = 0

    def hydrate(self):
        self.hydrated += 1
        if not self._exists:
            raise NotFoundError("no such volume")
        return self

    def iterdir(self, path, recursive=False):
        self.reads.append((path, recursive))
        if not self._entries:
            raise NotFoundError("empty root")
        return iter(list(self._entries))


def _modal(existing, entries=None):
    entries = [_entry("file.bin")] if entries is None else entries
    calls = []

    def from_name(name, **kwargs):
        calls.append((name, kwargs))
        return _Volume(name in existing, list(entries))

    return SimpleNamespace(Volume=SimpleNamespace(from_name=from_name)), calls


def test_missing_volume_raises_before_anything_is_created():
    modal, calls = _modal(existing={"clipper-media-cache"})

    with pytest.raises(VolumePreflightError) as excinfo:
        check_volumes(modal, ["clipper-media-cache", "clipper-hf-cache"])

    assert excinfo.value.missing == ("clipper-hf-cache",)
    assert excinfo.value.empty == ()
    assert calls and all(kwargs["create_if_missing"] is False for _, kwargs in calls)
    assert {name for name, _ in calls} == {"clipper-media-cache", "clipper-hf-cache"}


def test_empty_data_volume_is_rejected_not_treated_as_a_cold_cache():
    modal, _ = _modal(existing={"clipper-trellis2-weights"}, entries=[])

    with pytest.raises(VolumePreflightError) as excinfo:
        check_volumes(
            modal, ["clipper-trellis2-weights"], require_data=["clipper-trellis2-weights"]
        )

    assert excinfo.value.missing == ()
    assert excinfo.value.empty == ("clipper-trellis2-weights",)


def test_a_volume_whose_root_holds_only_directories_still_counts_as_data():
    entries = [_entry("weights", kind=DIRECTORY), _entry("weights/model.bin", 42)]
    modal, _ = _modal(existing={"clipper-wan2-weights"}, entries=entries)

    sizes = check_volumes(modal, ["clipper-wan2-weights"], require_data=["clipper-wan2-weights"])

    assert sizes == {"clipper-wan2-weights": 1}


def test_registry_names_every_worker_mount():
    names = {n for ns in APP_VOLUMES.values() for n in ns}
    assert names == {
        "clipper-hf-cache",
        "clipper-media-cache",
        "clipper-production-artifacts",
        "clipper-qwen-keyframes",
        "clipper-trellis2-weights",
        "clipper-wan2-weights",
    }
