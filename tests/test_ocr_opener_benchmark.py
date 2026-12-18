"""FP-21: the benchmark scores this render of this PDF, not whatever PNG has the name."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location(
    "ocr_opener_benchmark_fp21", ROOT / "scripts/ocr_opener_benchmark.py"
)
assert spec and spec.loader
bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bench
spec.loader.exec_module(bench)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pdf(tmp_path: Path) -> Path:
    import fitz

    path = tmp_path / "source.pdf"
    document = fitz.open()
    for number in range(3):
        page = document.new_page()
        page.insert_text((72, 72), f"Chapter {number} opener")
    document.save(str(path))
    document.close()
    return path


def _fixture(tmp_path: Path, pdf: Path) -> Path:
    path = tmp_path / "expected.json"
    path.write_text(
        json.dumps(
            {
                "book_id": "fp21",
                "source_sha256": _sha(pdf),
                "note": "fp21 fixture",
                "openers": [{"page": 1, "number": 1}],
                "contents_pages": [2],
            }
        ),
        encoding="utf-8",
    )
    return path


def _rendered(tmp_path: Path, *, crop: bool = False) -> tuple[Path, Path, dict]:
    pdf = _pdf(tmp_path)
    fixture = _fixture(tmp_path, pdf)
    out = tmp_path / "pages"
    argv = ["render", "--pdf", str(pdf), "--fixture", str(fixture), "--out-dir", str(out)]
    if crop:
        argv.append("--crop")
    assert bench.main(argv) == 0
    manifest = json.loads((out / bench.RENDER_MANIFEST).read_text(encoding="utf-8"))
    return pdf, out, manifest


def test_the_render_records_what_produced_each_scored_image(tmp_path: Path) -> None:
    pdf, out, manifest = _rendered(tmp_path)
    assert manifest["schema"] == bench.RENDER_SCHEMA
    assert manifest["pdf_sha256"] == _sha(pdf)
    assert manifest["dpi"] == bench.DPI
    assert manifest["crop_fraction"] == bench.CROP_FRACTION
    entries = manifest["images"]
    assert entries and all(
        {"page", "file", "crop", "width", "height", "sha256"} <= set(entry) for entry in entries
    )
    assert all(entry["sha256"] == _sha(out / entry["file"]) for entry in entries)


def test_an_image_from_a_different_render_is_refused(tmp_path: Path) -> None:
    _pdf_path, out, manifest = _rendered(tmp_path)
    page = out / "page-1.png"
    page.write_bytes(page.read_bytes() + b"stale")

    with pytest.raises(SystemExit, match="not the one this render produced"):
        bench.verified_image(out, manifest, 1, crop=False)


def test_a_manifest_for_another_pdf_is_refused(tmp_path: Path) -> None:
    pdf, out, manifest = _rendered(tmp_path)
    manifest["pdf_sha256"] = "0" * 64
    (out / bench.RENDER_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit, match="different PDF"):
        bench.verified_render(
            out,
            pdf,
            crop=False,
            dpi=bench.DPI,
            expected_manifest_sha256=_sha(out / bench.RENDER_MANIFEST),
        )


def test_a_render_at_another_dpi_is_refused(tmp_path: Path) -> None:
    pdf, out, _manifest = _rendered(tmp_path)

    with pytest.raises(SystemExit, match="different DPI"):
        bench.verified_render(
            out,
            pdf,
            crop=False,
            dpi=bench.DPI + 1,
            expected_manifest_sha256=_sha(out / bench.RENDER_MANIFEST),
        )


def test_scoring_without_a_render_manifest_is_refused(tmp_path: Path) -> None:
    pdf, out, _manifest = _rendered(tmp_path)
    expected = _sha(out / bench.RENDER_MANIFEST)
    (out / bench.RENDER_MANIFEST).unlink()

    with pytest.raises(SystemExit, match="no render manifest"):
        bench.verified_render(
            out, pdf, crop=False, dpi=bench.DPI, expected_manifest_sha256=expected
        )


def test_a_regenerated_manifest_for_a_substituted_image_is_refused(tmp_path: Path) -> None:
    """FP-21: internal consistency is not provenance; the caller holds the digest."""
    pdf, out, manifest = _rendered(tmp_path)
    expected = _sha(out / bench.RENDER_MANIFEST)

    page = out / "page-1.png"
    page.write_bytes(page.read_bytes() + b"substituted")
    for entry in manifest["images"]:
        if entry["file"] == page.name:
            entry["sha256"] = _sha(page)
    (out / bench.RENDER_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit, match="not the one this run produced"):
        bench.verified_render(
            out, pdf, crop=False, dpi=bench.DPI, expected_manifest_sha256=expected
        )


def test_a_cropped_image_of_the_wrong_height_is_refused(tmp_path: Path) -> None:
    pdf, out, manifest = _rendered(tmp_path, crop=True)
    for entry in manifest["images"]:
        if entry["crop"]:
            entry["height"] = entry["height"] * 2
    (out / bench.RENDER_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    expected = _sha(out / bench.RENDER_MANIFEST)

    with pytest.raises(SystemExit, match="crop fraction"):
        bench.verified_render(out, pdf, crop=True, dpi=bench.DPI, expected_manifest_sha256=expected)


def test_benchmark_fetches_only_the_unique_pinned_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse
    from types import SimpleNamespace

    from clipper.books import acquisition

    source = _pdf(tmp_path)
    dest = tmp_path / "private" / "verified.pdf"
    manifest = tmp_path / "registry.json"
    registry = json.loads((ROOT / acquisition.REGISTRY).read_bytes())
    pdf = next(
        row
        for row in registry["books"]
        if row["book_id"] == "psychology-of-money" and row["format"] == "pdf"
    )
    pdf.update(expected_bytes=source.stat().st_size, expected_sha256=_sha(source), expected_pages=3)
    manifest.write_text(json.dumps(registry))
    args = argparse.Namespace(book_id=pdf["book_id"], manifest=manifest, out=dest)
    seen = []

    def acquire(self: object, candidate: acquisition.ReviewedCandidate) -> SimpleNamespace:
        seen.append(candidate.filename)
        return SimpleNamespace(raw_path=source)

    monkeypatch.setattr(acquisition.ArchiveAcquirer, "acquire", acquire)
    assert bench.cmd_fetch(args) == 0
    assert dest.read_bytes() == source.read_bytes()
    registry["books"].append({**pdf, "filename": "alternate.pdf"})
    manifest.write_text(json.dumps(registry))
    assert bench.cmd_fetch(args) == 2
    assert seen == [pdf["filename"]]
    registry["books"].pop()
    pdf["expected_sha256"] = "0" * 64
    manifest.write_text(json.dumps(registry))
    assert bench.cmd_fetch(args) == 2
    assert dest.read_bytes() == source.read_bytes()
