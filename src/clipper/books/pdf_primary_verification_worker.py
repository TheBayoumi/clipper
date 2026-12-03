"""Isolated native PDF repeat extraction for warned-page verification."""

from __future__ import annotations

import hashlib
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from . import pdf_page_verification as verification


def main() -> int:
    """Run a fresh native extraction and emit bounded digest metadata."""
    try:
        if len(sys.argv) != 3:
            return 1

        expected_pages = int(sys.argv[1])

        required = tuple(int(value) for value in sys.argv[2].split(","))

        if (
            not 1 <= expected_pages <= 1200
            or not required
            or len(required) > verification.MAX_VERIFICATION_PAGES
            or required != tuple(sorted(set(required)))
            or any(not 1 <= number <= expected_pages for number in required)
        ):
            return 1

        verification._apply_worker_memory_limit()

        raw = sys.stdin.buffer.read(verification.MAX_RAW_BYTES + 1)

        if not 0 < len(raw) <= verification.MAX_RAW_BYTES:
            return 1

        with (
            Path(os.devnull).open("w", encoding="utf-8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            from . import pdf_acquisition

            pages, warned = pdf_acquisition._page_dictionaries_with_diagnostics(
                raw,
                expected_pages=expected_pages,
            )

            result = verification.primary_inventory_observation(
                pages,
                required=required,
                warned_pages=warned,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                version=pdf_acquisition._primary_engine_version(),
            )

        reply = verification._canonical(verification.primary_observation_record(result))

        if not 0 < len(reply) <= verification.MAX_WORKER_REPLY:
            return 1

        sys.stdout.buffer.write(reply)
        sys.stdout.buffer.flush()

        return 0

    except Exception:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
