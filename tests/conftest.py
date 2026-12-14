"""Shared test setup.

FP-07: every production call carries the model deployment the run authenticated,
and a provider refuses to construct or call a model container without one. Tests
that build those providers state the identity they verified here, once, rather
than leaving it implicit; the refusal itself is covered by dedicated tests that
remove the variable.
"""

from __future__ import annotations

import json

import pytest

AUTHENTICATED_MODEL_IDENTITY = {
    "app": "clipper-open-editor",
    "deployed_git_sha": "a" * 40,
    "deployment_run_id": "1234",
    "deployment_attempt": "1",
}


@pytest.fixture(autouse=True)
def _authenticated_model_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "CLIPPER_MODEL_DEPLOYMENT_IDENTITY",
        json.dumps(AUTHENTICATED_MODEL_IDENTITY, sort_keys=True),
    )
