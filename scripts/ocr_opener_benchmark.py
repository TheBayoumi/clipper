"""OCR opener benchmark: score candidate OCR engines on pinned chapter-opening pages.

The source PDF is fetched at run time from the record pinned in
``niches/book-source-candidates-v1.json``, verified by size and SHA-256, and the
fixture is checked against that same digest before any page is rendered, so the
ground truth and the file cannot drift apart.

Nothing from the book is committed, logged or uploaded. The fixture holds page
numbers and chapter numbers only, the public score is whether the chapter number
was recovered and whether a title-shaped line follows it, and every candidate's
own output is captured and discarded so a library cannot print page text into a
public log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path

DPI = 200
CROP_FRACTION = 0.35

_ENGINES: dict[str, object] = {}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.lower()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _title_shaped(words: list[str]) -> bool:
    """A short run of mostly alphabetic words that is not a number or a page folio."""
    if not 1 <= len(words) <= 12:
        return False
    if words[0].isdigit():
        return False
    letters = sum(ch.isalpha() for word in words for ch in word)
    total = sum(len(word) for word in words) or 1
    return letters / total >= 0.6


def derive_titles(pdf: Path, contents_pages: list[int]) -> dict[int, str]:
    """Read the chapter titles from the book's own contents pages.

    The titles are never stored, logged or uploaded: they exist only in memory
    for the length of the run, and only booleans derived from them are printed.
    """
    import fitz  # PyMuPDF

    doc = fitz.open(pdf)
    entries: dict[int, str] = {}
    for page_number in contents_pages:
        for line in doc[page_number - 1].get_text().splitlines():
            match = re.match(r"^(\d{1,2})\.\s*(.+)$", line.strip())
            if match:
                entries[int(match.group(1))] = match.group(2).strip()
    return entries


def score_page(
    text: str, entry: dict[str, object], expected_title: str | None = None
) -> dict[str, object]:
    """Score one page on structure: the chapter number, then a title-shaped line.

    The number may share its line with the title or sit on its own line, so the
    line carrying the number is checked first and the next non-empty line after
    it is checked when the number line carries nothing else.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    tokens = norm(text).split()
    number_ok = any(tok.strip(".,:;#") == str(entry["number"]) for tok in tokens[:6])
    title_line = False
    for index, line in enumerate(lines[:6]):
        words = norm(line).split()
        if not words or words[0].strip(".,:;#") != str(entry["number"]):
            continue
        candidate = words[1:]
        if not _title_shaped(candidate) and index + 1 < len(lines):
            candidate = norm(lines[index + 1]).split()
        title_line = _title_shaped(candidate)
        break
    exact = bool(expected_title) and norm(expected_title) in norm(text)
    return {"number": number_ok, "title_line": title_line, "title_exact": exact}


RENDER_MANIFEST = "render-manifest.json"
RENDER_SCHEMA = "clipper-ocr-opener-render-v1"


def write_manifest(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def verified_render(
    images_dir: Path,
    pdf: Path,
    *,
    crop: bool,
    dpi: int,
    expected_manifest_sha256: str,
) -> dict[str, object]:
    """The render manifest, proven to describe this PDF and this mode (FP-21).

    Scoring selects images by filename, so without this the benchmark would
    score whatever PNG happens to sit at that name: another PDF's render, a
    different DPI, or a crop where the run asked for a full page.
    """
    manifest_path = images_dir / RENDER_MANIFEST
    if not manifest_path.is_file():
        raise SystemExit("no render manifest; run `render` before scoring")
    if not expected_manifest_sha256 or sha256_file(manifest_path) != expected_manifest_sha256:
        raise SystemExit("render manifest is not the one this run produced")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != RENDER_SCHEMA:
        raise SystemExit("render manifest schema is not the current one")
    if manifest.get("pdf_sha256") != sha256_file(pdf):
        raise SystemExit("rendered images belong to a different PDF")
    if int(manifest.get("dpi", 0)) != dpi:
        raise SystemExit("rendered images were produced at a different DPI")
    if bool(manifest.get("crop")) != crop and not any(
        bool(item.get("crop")) == crop for item in manifest.get("images", [])
    ):
        raise SystemExit("rendered images do not include the requested crop mode")
    fraction = manifest.get("crop_fraction")
    if not isinstance(fraction, (int, float)) or not 0 < float(fraction) <= 1:
        raise SystemExit("render manifest carries no usable crop fraction")
    full_height = {
        int(item["page"]): int(item["height"])
        for item in manifest.get("images", [])
        if not bool(item.get("crop"))
    }
    for item in manifest.get("images", []):
        if not bool(item.get("crop")):
            continue
        page = int(item["page"])
        if page in full_height:
            expected_height = round(full_height[page] * float(fraction))
            if abs(int(item["height"]) - expected_height) > 1:
                raise SystemExit("cropped image height does not match the declared crop fraction")
    return manifest


def verified_image(images_dir: Path, manifest: dict[str, object], page: int, *, crop: bool) -> Path:
    entries = [
        item
        for item in manifest.get("images", [])
        if int(item.get("page", -1)) == page and bool(item.get("crop")) == crop
    ]
    if len(entries) != 1:
        raise SystemExit(f"render manifest has no single image for page {page}")
    image = images_dir / str(entries[0]["file"])
    if not image.is_file() or sha256_file(image) != entries[0]["sha256"]:
        raise SystemExit(f"page {page} image is not the one this render produced")
    return image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fixture(path: Path, pdf: Path) -> dict[str, object]:
    fixture = json.loads(path.read_text())
    actual = sha256_file(pdf)
    if actual != fixture["source_sha256"]:
        raise SystemExit(f"fixture is bound to {fixture['source_sha256']}, file is {actual}")
    return fixture


def cmd_fetch(args: argparse.Namespace) -> int:
    from clipper.books import acquisition

    try:
        entries = [
            row
            for row in acquisition.load_registry(Path(args.manifest))
            if row.book_id == args.book_id and row.format == "pdf"
        ]
        if len(entries) != 1 or not entries[0].edition_identity or not entries[0].expected_pages:
            raise acquisition.AcquisitionError("a unique pinned PDF edition is required")
        edition = entries[0]
        with tempfile.TemporaryDirectory() as temp:
            acquired = acquisition.ArchiveAcquirer(Path(temp)).acquire(edition)
            data = acquisition._read_pinned_artifact(edition, acquired.raw_path)
            acquisition._private_write(Path(args.out), data)
    except (OSError, ValueError, TypeError):
        print("pinned PDF acquisition failed", file=sys.stderr)
        return 2
    print(
        f"source verified: bytes={len(data)} sha256={edition.expected_sha256} "
        f"pages={edition.expected_pages}"
    )
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    import fitz  # PyMuPDF
    from PIL import Image

    pdf = Path(args.pdf)
    fixture = load_fixture(Path(args.fixture), pdf)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf)
    rendered: list[dict[str, object]] = []
    for entry in fixture["openers"]:
        page = doc[entry["page"] - 1]
        full = out_dir / f"page-{entry['page']}.png"
        page.get_pixmap(dpi=args.dpi).save(full)
        produced = [{"file": full.name, "crop": False}]
        if args.crop:
            img = Image.open(full)
            width, height = img.size
            cropped = out_dir / f"crop-{entry['page']}.png"
            img.crop((0, 0, width, int(height * args.crop_fraction))).save(cropped)
            produced.append({"file": cropped.name, "crop": True})
        for item in produced:
            image = out_dir / str(item["file"])
            with Image.open(image) as opened:
                width, height = opened.size
            rendered.append(
                {
                    "page": entry["page"],
                    "file": item["file"],
                    "crop": item["crop"],
                    "width": width,
                    "height": height,
                    "sha256": sha256_file(image),
                }
            )
    # FP-21: the render records what produced each image, so a later scoring
    # pass can prove the image it scores is this render of this PDF.
    write_manifest(
        out_dir / RENDER_MANIFEST,
        {
            "schema": RENDER_SCHEMA,
            "pdf_sha256": sha256_file(pdf),
            "dpi": args.dpi,
            "crop_fraction": args.crop_fraction,
            "images": rendered,
        },
    )
    print(f"rendered {len(fixture['openers'])} pages at {args.dpi} dpi")
    # FP-21: the caller keeps this digest and hands it to scoring, so scoring
    # never derives its expectation from the manifest it is validating.
    print(f"render manifest sha256={sha256_file(out_dir / RENDER_MANIFEST)}")
    return 0


def _engine(name: str, factory: Callable[[], object]) -> object:
    """Build each engine once; the factory is only called on a cache miss."""
    if name not in _ENGINES:
        _ENGINES[name] = factory()
    return _ENGINES[name]


def _tesseract(path: Path) -> list[str]:
    proc = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "6"],
        input=path.read_bytes(),
        capture_output=True,
        timeout=60,
        check=False,
    )
    return proc.stdout.decode("utf-8", "replace").splitlines()


def _rapidocr(path: Path) -> list[str]:
    from rapidocr_onnxruntime import RapidOCR

    engine = _engine("rapidocr", RapidOCR)
    result, _ = engine(str(path))  # type: ignore[operator]
    return [line[1] for line in (result or [])]


def _easyocr(path: Path) -> list[str]:
    import easyocr

    reader = _engine("easyocr", lambda: easyocr.Reader(["en"], gpu=False, verbose=False))
    return list(reader.readtext(str(path), detail=0, paragraph=False))  # type: ignore[attr-defined]


def _granite(path: Path) -> list[str]:
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    mid = "ibm-granite/granite-docling-258M"
    proc = _engine("granite-proc", lambda: AutoProcessor.from_pretrained(mid))
    model = _engine(
        "granite-model", lambda: AutoModelForImageTextToText.from_pretrained(mid, dtype="auto")
    )
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Convert this page to docling."},
            ],
        }
    ]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)  # type: ignore[attr-defined]
    inputs = proc(text=prompt, images=[Image.open(path).convert("RGB")], return_tensors="pt")  # type: ignore[operator]
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False)  # type: ignore[attr-defined]
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[
        0
    ].splitlines()  # type: ignore[attr-defined]


CANDIDATES = {
    "tesseract": _tesseract,
    "rapidocr": _rapidocr,
    "easyocr": _easyocr,
    "granite-docling": _granite,
}


def _page_worker(candidate: str, image: str, out: str) -> int:
    """Run one page in this process; the parent discards everything it prints."""
    try:
        lines = CANDIDATES[candidate](Path(image))
    except Exception as exc:
        Path(out).write_text(json.dumps({"error": type(exc).__name__}))
        return 1
    Path(out).write_text(json.dumps({"lines": lines}))
    return 0


def _run_isolated(candidate: str, image: Path, scratch: Path) -> dict[str, object]:
    """Run one page in a child process with stdout and stderr on /dev/null.

    A library that writes to file descriptors 1 and 2 directly, or that spawns a
    helper, cannot reach the parent's log this way.
    """
    out = scratch / f"{image.stem}-{candidate}.json"
    if out.exists():
        out.unlink()
    with open(os.devnull, "wb") as null:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.ocr_opener_benchmark",
                "_worker",
                candidate,
                str(image),
                str(out),
            ],
            stdout=null,
            stderr=null,
            stdin=subprocess.DEVNULL,
            timeout=600,
            check=False,
        )
    if not out.exists():
        return {"error": f"worker exit {proc.returncode}"}
    return json.loads(out.read_text())


def cmd_run(args: argparse.Namespace) -> int:
    fixture = load_fixture(Path(args.fixture), Path(args.pdf))
    titles = derive_titles(Path(args.pdf), list(fixture["contents_pages"]))
    missing = [entry["number"] for entry in fixture["openers"] if entry["number"] not in titles]
    if missing:
        raise SystemExit(f"contents pages give no title for chapter numbers {missing}")
    images = Path(args.images_dir)
    manifest = verified_render(
        images,
        Path(args.pdf),
        crop=bool(args.crop),
        dpi=args.dpi,
        expected_manifest_sha256=args.expected_manifest_sha256,
    )
    mapped = {
        int(item.get("page", -1))
        for item in manifest.get("images", [])
        if bool(item.get("crop")) == bool(args.crop)
    }
    if any(entry["page"] not in mapped for entry in fixture["openers"]):
        raise SystemExit("render manifest does not map every opener page")
    scratch = Path(args.out).parent / "ocr-scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in fixture["openers"]:
        path = verified_image(images, manifest, entry["page"], crop=bool(args.crop))
        started = time.monotonic()
        result = _run_isolated(args.candidate, path, scratch)
        if "error" in result:
            rows.append(
                {
                    "page": entry["page"],
                    "error": str(result["error"]),
                    "sec": round(time.monotonic() - started, 2),
                }
            )
            continue
        lines = result["lines"]
        rows.append(
            {
                "page": entry["page"],
                "sec": round(time.monotonic() - started, 2),
                **score_page("\n".join(lines), entry, titles[entry["number"]]),
            }
        )
    done = [row for row in rows if "error" not in row]
    summary = {
        "candidate": args.candidate,
        "crop": bool(args.crop),
        "pages": len(rows),
        "scored": len(done),
        "number_ok": sum(1 for row in done if row["number"]),
        "title_exact": sum(1 for row in done if row["title_exact"]),
        "mean_sec_per_page": round(sum(row["sec"] for row in done) / len(done), 2)
        if done
        else None,
        "errors": [row for row in rows if "error" in row],
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--manifest", default="niches/book-source-candidates-v1.json")
    fetch.add_argument("--book-id", default="psychology-of-money")
    fetch.add_argument("--out", required=True)
    fetch.set_defaults(func=cmd_fetch)
    render = sub.add_parser("render")
    render.add_argument("--pdf", required=True)
    render.add_argument("--fixture", default="tests/fixtures/ocr_opener_expected.json")
    render.add_argument("--out-dir", required=True)
    render.add_argument("--dpi", type=int, default=DPI)
    render.add_argument(
        "--crop", action="store_true", help="also write a top-fraction crop per page"
    )
    render.add_argument("--crop-fraction", type=float, default=CROP_FRACTION)
    render.set_defaults(func=cmd_render)
    run = sub.add_parser("run")
    run.add_argument("--candidate", required=True, choices=sorted(CANDIDATES))
    run.add_argument("--pdf", required=True)
    run.add_argument("--fixture", default="tests/fixtures/ocr_opener_expected.json")
    run.add_argument("--images-dir", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--crop", action="store_true")
    run.add_argument("--dpi", type=int, default=DPI)
    run.add_argument("--expected-manifest-sha256", required=True)
    run.set_defaults(func=cmd_run)
    worker = sub.add_parser("_worker")
    worker.add_argument("candidate")
    worker.add_argument("image")
    worker.add_argument("out")
    worker.set_defaults(func=lambda a: _page_worker(a.candidate, a.image, a.out))
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
