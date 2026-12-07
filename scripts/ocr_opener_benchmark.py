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
import contextlib
import hashlib
import io
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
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


def score_page(text: str, entry: dict[str, object]) -> dict[str, object]:
    """Score one page on structure only: the chapter number, then a title-shaped line."""
    lines = [line for line in text.splitlines() if line.strip()]
    tokens = norm(text).split()
    number_ok = any(tok.strip(".,:;#") == str(entry["number"]) for tok in tokens[:6])
    title_line = False
    for line in lines[:6]:
        words = norm(line).split()
        if not words or words[0].strip(".,:;#") != str(entry["number"]):
            continue
        rest = words[1:]
        title_line = len(rest) >= 2 and not rest[0].isdigit()
        break
    return {"number": number_ok, "title_line": title_line}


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
    manifest = json.loads(Path(args.manifest).read_text())
    entry = next(c for c in manifest["candidates"] if c["book_id"] == args.book_id)
    ident = entry["record_url"].rstrip("/").rsplit("/", 1)[-1]
    url = f"https://archive.org/download/{ident}/{urllib.parse.quote(entry['filename'])}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        data = resp.read()
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != int(entry["expected_bytes"]) or digest != entry["expected_sha256"]:
        print(f"source mismatch: bytes={len(data)} sha256={digest}", file=sys.stderr)
        return 2
    Path(args.out).write_bytes(data)
    print(f"source verified: bytes={len(data)} sha256={digest} pages={entry['expected_pages']}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    import fitz  # PyMuPDF
    from PIL import Image

    pdf = Path(args.pdf)
    fixture = load_fixture(Path(args.fixture), pdf)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf)
    for entry in fixture["openers"]:
        page = doc[entry["page"] - 1]
        full = out_dir / f"page-{entry['page']}.png"
        page.get_pixmap(dpi=args.dpi).save(full)
        if args.crop:
            img = Image.open(full)
            width, height = img.size
            img.crop((0, 0, width, int(height * args.crop_fraction))).save(
                out_dir / f"crop-{entry['page']}.png"
            )
    print(f"rendered {len(fixture['openers'])} pages at {args.dpi} dpi")
    return 0


def _engine(name: str, factory: Callable[[], object]) -> object:
    """Build each engine once; the factory is only called on a cache miss."""
    if name not in _ENGINES:
        _ENGINES[name] = factory()
    return _ENGINES[name]


def _tesseract(path: Path) -> list[str]:
    import subprocess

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


def cmd_run(args: argparse.Namespace) -> int:
    fixture = load_fixture(Path(args.fixture), Path(args.pdf))
    engine = CANDIDATES[args.candidate]
    images = Path(args.images_dir)
    rows = []
    for entry in fixture["openers"]:
        path = images / f"{'crop' if args.crop else 'page'}-{entry['page']}.png"
        started = time.monotonic()
        sink = io.StringIO()
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                lines = engine(path)
        except Exception as exc:
            rows.append(
                {
                    "page": entry["page"],
                    "error": type(exc).__name__,
                    "sec": round(time.monotonic() - started, 2),
                }
            )
            continue
        rows.append(
            {
                "page": entry["page"],
                "sec": round(time.monotonic() - started, 2),
                **score_page("\n".join(lines), entry),
            }
        )
    done = [row for row in rows if "error" not in row]
    summary = {
        "candidate": args.candidate,
        "crop": bool(args.crop),
        "pages": len(rows),
        "scored": len(done),
        "number_ok": sum(1 for row in done if row["number"]),
        "title_line": sum(1 for row in done if row["title_line"]),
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
    run.set_defaults(func=cmd_run)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
