"""FP-51: the render manifest may only claim what the render measured."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "scripts/book_3d_claims.mjs"

NODE = shutil.which("node")


def _claims(evidence: dict, decode: dict) -> dict:
    if NODE is None:
        pytest.skip("node is not installed, so the render claim module cannot be executed here")
    script = (
        "import('" + CLAIMS.as_posix() + "').then(m=>process.stdout.write("
        "JSON.stringify(m.deriveClaims(" + json.dumps(evidence) + "," + json.dumps(decode) + "))))"
    )
    done = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-800:]
    return json.loads(done.stdout)


def test_a_static_clip_does_not_claim_skeletal_motion() -> None:
    claims = _claims({"skinning": True, "vertexDisplacement": 0.0}, {"status": 0})
    assert claims["realBodyAnimation"] is False
    assert claims["status"] != "REAL_SKELETAL_MOTION_REVIEW_ONLY"


def test_a_failed_decode_does_not_claim_a_full_decode() -> None:
    claims = _claims({"skinning": True, "vertexDisplacement": 0.5}, {"status": 1})
    assert claims["fullDecode"] is False
    assert claims["status"] != "REAL_SKELETAL_MOTION_REVIEW_ONLY"


def test_an_unskinned_actor_does_not_claim_motion() -> None:
    claims = _claims({"skinning": False, "vertexDisplacement": 0.5}, {"status": 0})
    assert claims["realBodyAnimation"] is False


def test_a_measured_render_claims_what_it_measured() -> None:
    claims = _claims({"skinning": True, "vertexDisplacement": 0.5}, {"status": 0})
    assert claims == {
        "fullDecode": True,
        "realBodyAnimation": True,
        "status": "REAL_SKELETAL_MOTION_REVIEW_ONLY",
    }


def test_the_measured_deformation_path_agrees_with_the_claim() -> None:
    """FP-51: the measurement itself, exercised through real three.js skinning."""
    if NODE is None:
        pytest.skip("node is not installed, so the skinning harness cannot run here")
    check = ROOT / "scripts/book_3d_measure_check.mjs"
    done = subprocess.run([NODE, str(check)], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert done.returncode == 0, done.stderr[-800:]
    measured = json.loads(done.stdout)
    assert measured["genuine"] > 1e-4
    assert measured["static"] == 0
    assert measured["unweighted"] == 0
    assert _claims({"skinning": True, "vertexDisplacement": measured["genuine"]}, {"status": 0})[
        "realBodyAnimation"
    ]
    assert not _claims(
        {"skinning": True, "vertexDisplacement": measured["unweighted"]}, {"status": 0}
    )["realBodyAnimation"]


def test_a_decode_that_fails_near_the_end_is_not_a_full_decode() -> None:
    """FP-51: fullDecode means the whole stream decoded, not the first part of it."""
    late_failure = {"status": 1, "stderr": "Invalid data found at 11.9s of 12.0s"}
    claims = _claims({"skinning": True, "vertexDisplacement": 0.5}, late_failure)
    assert claims["fullDecode"] is False
    assert claims["status"] != "REAL_SKELETAL_MOTION_REVIEW_ONLY"


def test_the_decode_covers_the_whole_output_stream() -> None:
    source = (ROOT / "scripts/book_3d_render.mjs").read_text(encoding="utf-8")
    decode = source[source.index("const decode=spawnSync") : source.index("const probe=")]
    assert "'-f','null'" in decode or '"-f", "null"' in decode
    assert "'-t'" not in decode and '"-t"' not in decode
