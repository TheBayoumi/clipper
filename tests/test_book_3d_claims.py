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
    claims = _claims({"skinning": True, "actualSkeletalMotion": False}, {"status": 0})
    assert claims["realBodyAnimation"] is False
    assert claims["status"] != "REAL_SKELETAL_MOTION_REVIEW_ONLY"


def test_a_failed_decode_does_not_claim_a_full_decode() -> None:
    claims = _claims({"skinning": True, "actualSkeletalMotion": True}, {"status": 1})
    assert claims["fullDecode"] is False
    assert claims["status"] != "REAL_SKELETAL_MOTION_REVIEW_ONLY"


def test_an_unskinned_actor_does_not_claim_motion() -> None:
    claims = _claims({"skinning": False, "actualSkeletalMotion": True}, {"status": 0})
    assert claims["realBodyAnimation"] is False


def test_a_measured_render_claims_what_it_measured() -> None:
    claims = _claims({"skinning": True, "actualSkeletalMotion": True}, {"status": 0})
    assert claims == {
        "fullDecode": True,
        "realBodyAnimation": True,
        "status": "REAL_SKELETAL_MOTION_REVIEW_ONLY",
    }
