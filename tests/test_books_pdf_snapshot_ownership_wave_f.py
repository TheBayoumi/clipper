"""Regression tests for single-view ownership of native page data."""

from __future__ import annotations

from copy import deepcopy
from typing import cast

import pytest
from test_books_pdf_verification_ownership_wave_e import _request
from test_books_pdf_warning_verification_wave_d import (
    SOURCE_SHA,
    _document,
    _install_primary,
    _install_secondary,
)

from clipper.books import pdf_chapters as pdf
from clipper.books import pdf_page_verification as verification


def _assert_fixed_error(error: BaseException) -> None:
    assert str(error) == verification.ERROR
    assert error.__cause__ is None
    assert error.__context__ is None


def test_polymorphic_page_cannot_expose_different_geometry_to_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    original = deepcopy(pages[2])
    original_blocks = original["blocks"]

    assert isinstance(original_blocks, list)

    original_blocks.append(
        {
            "type": 1,
            "bbox": (60.0, 260.0, 160.0, 300.0),
            "image": b"synthetic-genuine-image",
            "ext": "png",
        }
    )

    altered = deepcopy(original_blocks)

    altered[-1] = {
        "type": 1,
        "bbox": (330.0, 400.0, 450.0, 480.0),
        "image": b"synthetic-altered-image",
        "ext": "png",
    }

    class DualViewPage(dict[str, object]):
        def get(
            self,
            key: str,
            default: object = None,
        ) -> object:
            if key == "blocks":
                return altered

            return super().get(key, default)

    forged = DualViewPage(original)

    # Establish the inconsistent views before exercising the gate.
    assert dict(forged.items())["blocks"] == original_blocks
    assert forged.get("blocks") == altered
    assert original_blocks != altered

    native_pages = (
        pages[0],
        pages[1],
        cast(pdf.PageDict, original),
    )

    primary_calls = _install_primary(
        monkeypatch,
        native_pages,
        warned_pages=(3,),
    )

    secondary_calls = _install_secondary(monkeypatch)

    supplied_pages = (
        pages[0],
        pages[1],
        cast(pdf.PageDict, forged),
    )

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf.extract_chapters(
            supplied_pages,
            source_sha256=SOURCE_SHA,
            config=config,
            warned_pages=(3,),
            verification_provider=_request(),
        )

    _assert_fixed_error(excinfo.value)

    assert primary_calls == []
    assert secondary_calls == []


def test_snapshot_serializer_rejects_polymorphic_mapping() -> None:
    class DualView(dict[str, object]):
        def get(
            self,
            key: str,
            default: object = None,
        ) -> object:
            return "synthetic altered view"

    forged = DualView({"value": "synthetic genuine view"})

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.snapshot_bytes(forged)

    _assert_fixed_error(excinfo.value)


def test_snapshot_ownership_rejects_nested_container_subclass() -> None:
    class CustomList(list[object]):
        pass

    snapshot = {"blocks": CustomList([{"type": 0}])}

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.own_native_snapshot(snapshot)

    _assert_fixed_error(excinfo.value)


def test_snapshot_ownership_rejects_nested_scalar_subclass() -> None:
    class CustomString(str):
        pass

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.own_native_snapshot({"text": CustomString("Synthetic text.")})

    _assert_fixed_error(excinfo.value)


def test_snapshot_ownership_rejects_cyclic_container() -> None:
    cycle: list[object] = []
    cycle.append(cycle)

    with pytest.raises(verification.VerificationFailure) as excinfo:
        verification.own_native_snapshot(cycle)

    _assert_fixed_error(excinfo.value)


def test_owned_snapshot_is_independent_of_original_mutation() -> None:
    original = {
        "blocks": [
            {
                "bbox": (60.0, 70.0, 260.0, 84.4),
                "image": b"synthetic-original",
            }
        ]
    }

    owned = verification.own_native_snapshot(original)

    original["blocks"][0]["image"] = b"synthetic-modified"

    assert owned != original

    assert owned == {
        "blocks": [
            {
                "bbox": (60.0, 70.0, 260.0, 84.4),
                "image": b"synthetic-original",
            }
        ]
    }


def test_exact_native_comparison_preserves_scalar_type_distinctions() -> None:
    assert not verification.native_snapshots_equal(
        {"value": True},
        {"value": 1},
    )

    assert not verification.native_snapshots_equal(
        {"value": 1},
        {"value": 1.0},
    )

    assert not verification.native_snapshots_equal(
        {"value": 0.0},
        {"value": -0.0},
    )

    assert not verification.native_snapshots_equal(
        {"value": [1, 2]},
        {"value": (1, 2)},
    )


def test_unwarned_neighbor_cannot_differ_from_owned_native_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages, config = _document()

    supplied = (
        pages[0],
        {
            **pages[1],
            "width": 601.0,
        },
        pages[2],
    )

    primary_calls = _install_primary(
        monkeypatch,
        pages,
        warned_pages=(3,),
    )

    secondary_calls = _install_secondary(monkeypatch)

    with pytest.raises(pdf.WarnedStructuralPageError) as excinfo:
        pdf.extract_chapters(
            supplied,
            source_sha256=SOURCE_SHA,
            config=config,
            warned_pages=(3,),
            verification_provider=_request(),
        )

    _assert_fixed_error(excinfo.value)

    assert primary_calls == [1, 2]

    # The independently scheduled read must still execute.
    assert secondary_calls == [3]


def test_concrete_list_and_tuple_inputs_preserve_extraction_identity() -> None:
    pages, config = _document()

    first = pdf.extract_chapters(
        pages,
        source_sha256=SOURCE_SHA,
        config=config,
    )

    second = pdf.extract_chapters(
        list(pages),
        source_sha256=SOURCE_SHA,
        config=config,
    )

    assert first == second
    assert first.fingerprint == second.fingerprint
