from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


def _module():
    path = Path("scripts/modal_open_models.py")
    spec = importlib.util.spec_from_file_location("modal_open_models_fp36", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load modal_open_models")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Tokenizer:
    def apply_chat_template(self, *_args: object, **_kwargs: object) -> str:
        return "rendered-request"

    def __call__(self, *_args: object, **_kwargs: object) -> dict[str, list[int]]:
        return {"input_ids": [1] * 16}

    def encode(self, text: str, *_args: object, **_kwargs: object) -> list[int]:
        return [1] * max(1, len(text.split()))

    def decode(self, *_args: object, **_kwargs: object) -> str:
        return "{}"


def _model() -> Any:
    return SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=32768),
        parameters=lambda: (),
        buffers=lambda: (),
        device="cpu",
    )


def _payload(*, repartitionable: bool) -> dict[str, Any]:
    return {
        "task": "source_hazards:w0000000-w0000009",
        "execution_id": "e" * 32,
        "editorial_invocation_id": "inv-1",
        "payload": {"capacity_repartitionable": repartitionable},
    }


def _slow_model(seconds: float) -> Any:
    def structured_model(_rendered: str, _schema: object, **_kwargs: object) -> str:
        time.sleep(seconds)
        return json.dumps({"hazards": []})

    return structured_model


def _slow_failing_model(seconds: float) -> Any:
    def structured_model(_rendered: str, _schema: object, **_kwargs: object) -> str:
        time.sleep(seconds)
        raise RuntimeError("generation failed after the deadline")

    return structured_model


def _infer(module: Any, *, repartitionable: bool, deadline: float, sleep: float) -> Any:
    module.EDITORIAL_GENERATION_DEADLINE_SECONDS = deadline
    # The capacity-state persistence talks to a deployed Modal function; it is not
    # what this test is about, so it is neutralised rather than exercised.
    module._persist_editorial_capacity_state = lambda *_a, **_k: None
    return module._editorial_infer(
        _payload(repartitionable=repartitionable),
        _Tokenizer(),
        _model(),
        _slow_model(sleep),
        {},
        lifecycle_id="lifecycle-1",
    )


def test_a_late_return_on_a_non_repartitionable_request_is_rejected() -> None:
    """FP-36: the deadline applies to every late return, not only repartitionable ones."""
    module = _module()
    from clipper.providers.base import EditorialCapacityError

    with pytest.raises(EditorialCapacityError) as raised:
        _infer(module, repartitionable=False, deadline=0.01, sleep=0.05)

    details = raised.value.details
    assert details["reason"] == "generation_runtime_deadline"
    assert details["capacity_repartitionable"] is False
    assert details["elapsed_seconds"] >= 0.01


def test_a_late_return_on_a_repartitionable_request_keeps_its_structured_detail() -> None:
    module = _module()
    from clipper.providers.base import EditorialCapacityError

    with pytest.raises(EditorialCapacityError) as raised:
        _infer(module, repartitionable=True, deadline=0.01, sleep=0.05)

    details = raised.value.details
    assert details["reason"] == "generation_runtime_deadline"
    assert details["capacity_repartitionable"] is True
    assert details["elapsed_seconds"] >= 0.01


def test_a_late_failure_on_a_non_repartitionable_request_is_a_deadline_rejection() -> None:
    """FP-36 is blast-complete: the exception path carries the same rule."""
    module = _module()
    from clipper.providers.base import EditorialCapacityError

    module.EDITORIAL_GENERATION_DEADLINE_SECONDS = 0.01
    module._persist_editorial_capacity_state = lambda *_a, **_k: None
    with pytest.raises(EditorialCapacityError) as raised:
        module._editorial_infer(
            _payload(repartitionable=False),
            _Tokenizer(),
            _model(),
            _slow_failing_model(0.05),
            {},
            lifecycle_id="lifecycle-1",
        )

    details = raised.value.details
    assert details["reason"] == "generation_runtime_deadline"
    assert details["capacity_repartitionable"] is False
