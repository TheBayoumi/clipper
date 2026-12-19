"""Reproducible open-model keyframe requests from Clipper's approved storyboard.

Pure CPU planning; actual reference-conditioned image inference runs on Modal.
Generated keyframes are candidates and never constitute creative approval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from wan_shot_contract import inspect_image
from wan_storyboard_plan import build_plan

SCHEMA = "clipper-cinematic-keyframe-v1"
MODEL_ID = "Qwen/Qwen-Image-Edit-2511"
MODEL_REVISION = "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9"
SHOTS = ("hook", "book_intro", "lesson_example")
BASE_SEED = 724

SCENE_INSTRUCTIONS = {
    "hook": (
        "Vertical 9:16 medium close-up, chest-and-head prominent, speaking to camera. "
        "Seated at a real desk in a warmly lit lived-in evening bedroom, lamp and shelves "
        "visible in softly blurred background; smartphone alarm on the desk near one hand. "
        "Neutral-to-curious expressive face with lips slightly parted mid-sentence. "
        "One natural hand poised close to the phone; believable finger anatomy. "
        "Use a three-quarter eye-level cinematic camera, not a plain gray backdrop."
    ),
    "book_intro": (
        "Vertical 9:16 cinematic medium-close shot in a warm book-lined study. "
        "The SAME host physically holds an elegant deep-navy hardcover book fully in view "
        "with pages open naturally and anatomically convincing fingers. This specific "
        "physical book MUST have beautifully typeset, precisely spelled gold typography "
        "on the front cover: ATOMIC HABITS. Directly below it: JAMES CLEAR. "
        "The title and author are printed on the physical book ONLY, not floating over "
        "the picture; the book is the important visual prop. No other printed letters "
        "on the visible jacket. ABSOLUTELY NO embedded subtitles, subtitles boxes, "
        "translucent caption panels, black lower-third overlays, gibberish letters, "
        "watermarks, synthetic signs, or stray words anywhere else in the frame. "
        "Keep the exact established host identity, warm amber studio and real desk."
    ),
    "lesson_example": (
        "Vertical 9:16 intimate over-the-shoulder desk shot in the same bedroom. "
        "The SAME host is carefully repositioning an open notebook beside the phone "
        "with physically plausible hand contact, focusing on making the first habit easy. "
        "Maintain exact outfit and styling; natural hands, consistent furniture and lighting."
    ),
}


class KeyframeContractError(ValueError):
    """Source identity or requested cinematic shot is not valid."""


def fingerprint_of(identity: dict) -> str:
    """The cache identity of a keyframe request, from its own fields.

    FP-37: this is the one definition of the key. The workers recompute it from
    the request they were handed instead of trusting the fingerprint it carries,
    so a supplied key cannot name a cache entry its fields did not produce.
    """
    material = {key: value for key, value in identity.items() if key != "fingerprint"}
    return hashlib.sha256(
        json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def prepare(reference: Path, storyboard: Path, shot_id: str, seed: int = BASE_SEED) -> dict:
    if shot_id not in SHOTS:
        raise KeyframeContractError("shot must belong to the approved three-shot storyboard")
    if not 0 <= seed < 2**31:
        raise KeyframeContractError("invalid deterministic seed")
    image = inspect_image(reference)
    board = json.loads(storyboard.read_text(encoding="utf-8"))
    plan = build_plan(board, image["sha256"])
    shot = next(x for x in plan["shots"] if x["id"] == shot_id)
    prompt = (
        "REFERENCE-IMAGE CHARACTER EDIT: Use the attached reference image as the "
        "ONLY identity source for our recurring young adult male animated presenter. "
        "Preserve exact recognizable facial identity, expressive large brown eyes, "
        "black rectangular eyeglasses, voluminous dark-brown wavy curly hair, "
        "charcoal hooded sweatshirt with drawstrings and matching dark trousers. "
        "Create an entirely professional polished 3D-styled cinematic animation film "
        "frame with clear facial detail, realistically textured fabric, appealing "
        "stylized proportions, soft key/rim lighting and dimensional depth. "
        "Do not make the character photorealistic or change face, glasses or outfit. "
        "This is one video SHOT START FRAME, not a character reference sheet. "
        f"{SCENE_INSTRUCTIONS[shot_id]} "
        f"Story action: {shot['prompt']}. "
        "Professional film frame, crisp subject, physically plausible hands and props, "
        "no captions, no watermarks, no labels, no split screens, no extra people."
    )
    identity = {
        "schema": SCHEMA,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "source_reference": image,
        "source_image_sha256": image["sha256"],
        "storyboard_plan_sha256": plan["plan_sha256"],
        "shot_id": shot_id,
        "prompt": prompt,
        "seed": seed,
        "render_width": 832,
        "render_height": 1472,
        "steps": 40,
    }
    identity["fingerprint"] = fingerprint_of(identity)
    identity.update(
        stage="KEYFRAME_REQUEST_NOT_RENDERED",
        creative_review="PENDING",
        publish_eligible=False,
    )
    return identity


def chapter_requests(reference: Path, board: dict, approval: dict) -> list[dict]:
    """Construct pinned shot requests from one approved reference and the directed scenes."""
    from clipper.stage_contracts import content_fingerprint

    source = inspect_image(reference)
    identity = content_fingerprint(board)
    if (
        board.get("schema") != "clipper-private-chapter-storyboard-v1"
        or board.get("publish_eligible") is not False
        or approval.get("schema") != "clipper-chapter-reference-approval-v1"
        or approval.get("decision") != "APPROVE_KEYFRAME_INPUT"
        or approval.get("storyboard_identity") != identity
        or approval.get("reference_sha256") != source["sha256"]
        or approval.get("rights_confirmed") is not True
        or not isinstance(approval.get("reviewer"), str)
        or not approval["reviewer"].strip()
        or not 1 <= len(board["shots"]) <= 80
    ):
        raise KeyframeContractError("chapter reference requires exact rights and story review")
    # Do not send the private reviewer's name or any extra fields to a worker.
    attestation = {
        k: approval[k]
        for k in (
            "schema",
            "decision",
            "rights_confirmed",
            "storyboard_identity",
            "reference_sha256",
        )
    }
    attestation["reviewer_sha256"] = hashlib.sha256(approval["reviewer"].encode()).hexdigest()
    jobs = []
    for index, shot in enumerate(board["shots"], 1):
        if shot["shot_id"] != f"shot-{index:03d}":
            raise KeyframeContractError("chapter shots are out of order")
        prompt = (
            "Create one vertical cinematic animated keyframe. Preserve the approved reference "
            "character's face, anatomy, proportions, wardrobe and visual style. Keep the same "
            "lighting and environment across adjacent shots unless the shot explicitly moves. "
            "Pose hands and props naturally at the start of the stated action. Keep spatial "
            "relationships physically plausible. No overlays, watermarks or captions. "
            f"Setting: {shot.get('environment_id', 'same set')}. Action: {shot['action']}. "
            f"Camera: {shot['camera']}. Initial state: "
            f"{json.dumps(shot.get('state_before', {}), sort_keys=True, ensure_ascii=False)}."
        )
        if len(prompt) > 3200:
            raise KeyframeContractError("shot description exceeds private keyframe limit")
        request = {
            "schema": "clipper-chapter-keyframe-v1",
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "source_reference": source,
            "source_image_sha256": source["sha256"],
            "storyboard_plan_sha256": identity,
            "approval": attestation,
            "approval_sha256": content_fingerprint(attestation),
            "shot_id": shot["shot_id"],
            "prompt": prompt,
            "seed": BASE_SEED + index,
            "render_width": 832,
            "render_height": 1472,
            "steps": 40,
        }
        request.update(
            fingerprint=fingerprint_of(request),
            stage="KEYFRAME_REQUEST_NOT_RENDERED",
            creative_review="PENDING",
            publish_eligible=False,
        )
        jobs.append(request)
    return jobs


def verified_local_keyframe(frame: Path, manifest: Path, request: dict) -> bool:
    """Only reuse a completed frame whose provenance and actual bytes match."""
    if not frame.is_file() or not manifest.is_file():
        return False
    try:
        if request.get("schema") == "clipper-chapter-keyframe-v1":
            from clipper.books import evaluation, pipeline_plan

            evidence = pipeline_plan.strict_json(evaluation._read(manifest, 256000))
            if evidence.get("stage") != "KEYFRAME_AWAITING_VISUAL_REVIEW" or any(
                evidence.get(k) != value for k, value in request.items() if k != "stage"
            ):
                return False
        else:
            evidence = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(evidence, dict) or any(
                evidence.get(k) != request.get(k)
                for k in ("fingerprint", "source_image_sha256", "model_id", "model_revision")
            ):
                return False
        if (
            evidence.get("status") != "FRAME_GENERATED_TECHNICAL_CANDIDATE"
            or evidence.get("publish_eligible") is not False
            or evidence.get("creative_review") != "PENDING"
        ):
            return False
        if not 100_000 <= frame.stat().st_size <= 20_000_000:
            return False
        inspected = inspect_image(frame)
        return (
            inspected["sha256"] == evidence.get("image_sha256")
            and inspected["width"] == request.get("render_width")
            and inspected["height"] == request.get("render_height")
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--storyboard",
        type=Path,
        default=Path("niches/atomic-habits-approved-storyboard.json"),
    )
    parser.add_argument("--shot-id", choices=SHOTS, required=True)
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    payload = prepare(args.reference, args.storyboard, args.shot_id, args.seed)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(payload["fingerprint"])


if __name__ == "__main__":
    main()
