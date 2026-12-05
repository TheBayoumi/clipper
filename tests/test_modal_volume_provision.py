"""Provisioning reads first, creates only what is missing, and is idempotent."""

from __future__ import annotations

from types import SimpleNamespace

from clipper.modal_volume_provision import provision_volumes, worker_volume_names


class NotFoundError(Exception):
    """Stand-in for modal.exception.NotFoundError, matched by class name."""


class _Handle:
    """Lazy handle: existence is only known once hydrate() asks the server."""

    def __init__(self, state, name, create_if_missing):
        self.state = state
        self.name = name
        self.create_if_missing = create_if_missing

    def hydrate(self):
        self.state["hydrations"].append((self.name, self.create_if_missing))
        if self.name in self.state["volumes"]:
            return self
        if self.create_if_missing:
            self.state["volumes"].add(self.name)
            return self
        raise NotFoundError(self.name)


def _modal(existing):
    state = {"volumes": set(existing), "calls": [], "hydrations": [], "created": []}

    def from_name(name, **kwargs):
        state["calls"].append((name, kwargs.get("create_if_missing")))
        return _Handle(state, name, kwargs.get("create_if_missing"))

    def create(name, **kwargs):
        state["created"].append((name, kwargs.get("allow_existing")))
        state["volumes"].add(name)

    volume_cls = SimpleNamespace(from_name=from_name, objects=SimpleNamespace(create=create))
    return SimpleNamespace(Volume=volume_cls), state


def test_creates_only_the_missing_volumes():
    modal, state = _modal({"clipper-media-cache"})

    result = provision_volumes(modal, ["clipper-media-cache", "clipper-hf-cache"])

    assert result["existing"] == ("clipper-media-cache",)
    assert result["created"] == ("clipper-hf-cache",)
    # the read came first and was hydrated, and nothing was created for a present volume
    assert state["hydrations"][:2] == [("clipper-media-cache", False), ("clipper-hf-cache", False)]
    assert [name for name, _ in state["created"]] == ["clipper-hf-cache"]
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
    assert state["created"] == []


def test_worker_volume_names_covers_every_mount_site():
    names = worker_volume_names()
    assert len(names) == len(set(names))
    assert "clipper-production-artifacts" in names
    assert "clipper-wan2-weights" in names
