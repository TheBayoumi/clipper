"""Provisioning reads first, creates only what is missing, and is idempotent."""

from __future__ import annotations

from types import SimpleNamespace

from clipper.modal_volume_provision import provision_volumes, worker_volume_names


class NotFoundError(Exception):
    """Stand-in for modal.exception.NotFoundError, matched by class name."""


def _modal(existing):
    state = {"volumes": set(existing), "calls": []}

    def from_name(name, **kwargs):
        state["calls"].append((name, kwargs.get("create_if_missing")))
        if name in state["volumes"]:
            return SimpleNamespace(name=name)
        if kwargs.get("create_if_missing"):
            state["volumes"].add(name)
            return SimpleNamespace(name=name)
        raise NotFoundError(name)

    return SimpleNamespace(Volume=SimpleNamespace(from_name=from_name)), state


def test_creates_only_the_missing_volumes():
    modal, state = _modal({"clipper-media-cache"})

    result = provision_volumes(modal, ["clipper-media-cache", "clipper-hf-cache"])

    assert result["existing"] == ("clipper-media-cache",)
    assert result["created"] == ("clipper-hf-cache",)
    # the read came first, and creation was never requested for a present volume
    assert state["calls"][:2] == [("clipper-media-cache", False), ("clipper-hf-cache", False)]
    assert ("clipper-media-cache", True) not in state["calls"]


def test_second_run_creates_nothing():
    modal, state = _modal(set())

    first = provision_volumes(modal, ["clipper-hf-cache"])
    second = provision_volumes(modal, ["clipper-hf-cache"])

    assert first["created"] == ("clipper-hf-cache",)
    assert second["created"] == ()
    assert second["existing"] == ("clipper-hf-cache",)


def test_dry_run_creates_nothing():
    modal, state = _modal(set())

    result = provision_volumes(modal, ["clipper-hf-cache"], dry_run=True)

    assert result["missing"] == ("clipper-hf-cache",)
    assert result["created"] == ()
    assert all(kwargs is False for _, kwargs in state["calls"])


def test_worker_volume_names_covers_every_mount_site():
    names = worker_volume_names()
    assert len(names) == len(set(names))
    assert "clipper-production-artifacts" in names
    assert "clipper-wan2-weights" in names
