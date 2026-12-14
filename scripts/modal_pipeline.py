from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import modal

from clipper import producer_inventory

APP_NAME = os.getenv("CLIPPER_MODAL_PIPELINE_APP", "clipper-production-pipeline")
MODEL_APP = os.getenv("CLIPPER_MODAL_APP", "clipper-open-editor")
DEPLOYED_GIT_SHA = os.getenv("CLIPPER_DEPLOYED_GIT_SHA", "").strip().lower()
DEPLOYMENT_RUN_ID = os.getenv("CLIPPER_DEPLOYMENT_RUN_ID", "").strip()
DEPLOYMENT_ATTEMPT = os.getenv("CLIPPER_DEPLOYMENT_ATTEMPT", "").strip()
MEDIA_ROOT = "/media"
ARTIFACT_ROOT = "/artifacts"

app = modal.App(APP_NAME)
media_cache = modal.Volume.from_name("clipper-media-cache", create_if_missing=False)
artifact_volume = modal.Volume.from_name("clipper-production-artifacts", create_if_missing=False)

if modal.is_local():
    youtube_secret = modal.Secret.from_dict(
        {"CLIPPER_YOUTUBE_COOKIES_B64": os.environ.get("CLIPPER_YOUTUBE_COOKIES_B64", "")}
    )
else:
    youtube_secret = modal.Secret.from_dict({})

media_image = (
    modal.Image.from_registry("node:22-bookworm-slim", add_python="3.12")
    .entrypoint([])
    .env({"CLIPPER_DEPLOYED_GIT_SHA": DEPLOYED_GIT_SHA})
    .apt_install("ffmpeg", "git")
    .uv_pip_install(
        "yt-dlp[default]>=2026.7.4,<2027",
        "bgutil-ytdlp-pot-provider==1.3.1",
    )
    .run_commands(
        "git clone --depth 1 --branch 1.3.1 "
        "https://github.com/Brainicism/bgutil-ytdlp-pot-provider.git "
        "/root/bgutil-ytdlp-pot-provider",
        "cd /root/bgutil-ytdlp-pot-provider/server && npm ci && npx tsc",
    )
)

runner_image = (
    modal.Image.from_dockerfile(
        "Dockerfile",
        build_args={"CLIPPER_SOURCE_SHA": DEPLOYED_GIT_SHA},
    )
    .entrypoint([])
    .apt_install("git")
    .uv_pip_install("modal==1.5.5", "huggingface-hub>=1.24,<2")
    .env({"CLIPPER_DEPLOYED_GIT_SHA": DEPLOYED_GIT_SHA})
)


def _assert_expected_git_sha(payload: dict[str, Any]) -> None:
    expected = str(payload.get("expected_git_sha") or "").strip().lower()
    if not expected:
        return
    if not DEPLOYED_GIT_SHA:
        raise RuntimeError("production pipeline worker has no embedded deployment SHA")
    if expected != DEPLOYED_GIT_SHA:
        raise RuntimeError(
            "production pipeline worker SHA mismatch: "
            f"expected={expected} deployed={DEPLOYED_GIT_SHA}"
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    payload = json.loads(completed.stdout)
    if not isinstance(payload, dict):
        raise RuntimeError("ffprobe returned invalid source metadata")
    return payload


def _youtube_video_id(video_url: str) -> str:
    parsed = urlparse(video_url)
    if parsed.scheme != "https":
        raise ValueError("source acquisition requires an https video_url")
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    video_id = ""
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/", 1)[0]
    elif host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            video_id = (parse_qs(parsed.query).get("v") or [""])[0]
        else:
            for prefix in ("/shorts/", "/live/", "/embed/"):
                if parsed.path.startswith(prefix):
                    video_id = parsed.path[len(prefix) :].split("/", 1)[0]
                    break
    else:
        raise ValueError("source acquisition requires a YouTube video URL")

    safe = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    if not video_id or any(character not in safe for character in video_id):
        raise ValueError("source acquisition URL does not identify a safe YouTube video ID")
    return video_id


def _validate_extracted_source_identity(
    *,
    expected_video_id: str,
    expected_channel_id: str,
    requested_url: str,
    actual_video_id: str,
    actual_channel_id: str,
    canonical_url: str,
) -> dict[str, str]:
    requested_video_id = _youtube_video_id(requested_url)
    if requested_video_id != expected_video_id:
        raise RuntimeError(
            "authorized target URL video ID mismatch: "
            f"expected={expected_video_id} url={requested_video_id}"
        )
    if actual_video_id != expected_video_id:
        raise RuntimeError(
            "acquired media video ID does not match authorized target: "
            f"expected={expected_video_id} actual={actual_video_id}"
        )
    if actual_channel_id != expected_channel_id:
        raise RuntimeError(
            "acquired media channel ID does not match authorized target: "
            f"expected={expected_channel_id} actual={actual_channel_id}"
        )
    canonical_video_id = _youtube_video_id(canonical_url)
    if canonical_video_id != expected_video_id:
        raise RuntimeError(
            "yt-dlp canonical URL does not match authorized target: "
            f"expected={expected_video_id} canonical={canonical_video_id}"
        )
    return {
        "video_id": actual_video_id,
        "channel_id": actual_channel_id,
        "webpage_url": canonical_url,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _source_evidence(
    path: Path,
    *,
    video_id: str,
    channel_id: str,
    requested_url: str,
    canonical_url: str,
    volume_path: str,
    authenticated: bool,
    reused: bool,
) -> dict[str, Any]:
    payload = _probe(path)
    streams = payload.get("streams")
    stream_list = streams if isinstance(streams, list) else []
    video = next(
        (
            item
            for item in stream_list
            if isinstance(item, dict) and item.get("codec_type") == "video"
        ),
        {},
    )
    audio = next(
        (
            item
            for item in stream_list
            if isinstance(item, dict) and item.get("codec_type") == "audio"
        ),
        {},
    )
    raw_format = payload.get("format")
    fmt = raw_format if isinstance(raw_format, dict) else {}
    return {
        "video_id": video_id,
        "channel_id": channel_id,
        "source_url": canonical_url,
        "requested_url": requested_url,
        "canonical_identity": {
            "video_id": video_id,
            "channel_id": channel_id,
            "webpage_url": canonical_url,
        },
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
        "volume_path": volume_path,
        "mount_path": str(path),
        "container": path.suffix.lower().lstrip(".") or "mkv",
        "quality_policy": "highest_available_no_transcode",
        "authentication": "youtube_cookies" if authenticated else "anonymous",
        "authenticated": authenticated,
        "reused": reused,
        "duration_seconds": float(fmt.get("duration") or 0.0),
        "video": {
            "width": int(video.get("width") or 0),
            "height": int(video.get("height") or 0),
            "codec": str(video.get("codec_name") or "unknown"),
            "pixel_format": str(video.get("pix_fmt") or "unknown"),
            "frame_rate": str(video.get("avg_frame_rate") or "unknown"),
        },
        "audio": {
            "codec": str(audio.get("codec_name") or "unknown"),
            "sample_rate": str(audio.get("sample_rate") or "unknown"),
            "channels": int(audio.get("channels") or 0),
        },
    }


def _existing_source(
    video_id: str,
    channel_id: str,
    video_url: str,
) -> dict[str, Any] | None:
    if _youtube_video_id(video_url) != video_id:
        return None
    index_path = Path(MEDIA_ROOT) / "source-index" / f"{video_id}.json"
    if not index_path.is_file():
        return None
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(index, dict):
        return None
    identity = index.get("canonical_identity")
    if not isinstance(identity, dict):
        return None
    canonical_url = str(identity.get("webpage_url") or "")
    if (
        str(identity.get("video_id") or "") != video_id
        or str(identity.get("channel_id") or "") != channel_id
    ):
        return None
    try:
        if _youtube_video_id(canonical_url) != video_id:
            return None
    except ValueError:
        return None

    volume_path = str(index.get("volume_path") or "")
    expected = str(index.get("sha256") or "")
    target = Path(MEDIA_ROOT) / volume_path.lstrip("/")
    if not volume_path.startswith("/inputs/") or not target.is_file() or not expected:
        return None
    if _sha256(target) != expected:
        return None
    evidence = _source_evidence(
        target,
        video_id=video_id,
        channel_id=channel_id,
        requested_url=video_url,
        canonical_url=canonical_url,
        volume_path=volume_path,
        authenticated=bool(index.get("authenticated")),
        reused=True,
    )
    return evidence if evidence["sha256"] == expected else None


@app.function(
    image=media_image,
    volumes={MEDIA_ROOT: media_cache},
    timeout=120,
    memory=1024,
    max_containers=1,
)
def persist_source_index(evidence: dict[str, Any]) -> dict[str, Any]:
    """Serialize source-index and provenance sidecar writes across concurrent acquisitions."""
    # FP-53: the handle resolves by name, so the callee checks the deployment
    # rather than assuming the caller and this process are the same one. The
    # identity is stripped before the index is written, which keeps the on-disk
    # schema unchanged.
    require_carried_identity(evidence)
    evidence = {key: value for key, value in evidence.items() if key != "deployment_identity"}
    media_cache.reload()
    video_id = str(evidence.get("video_id") or "")
    channel_id = str(evidence.get("channel_id") or "")
    identity = evidence.get("canonical_identity")
    volume_path = str(evidence.get("volume_path") or "")
    expected = str(evidence.get("sha256") or "")
    if not video_id or not channel_id or not isinstance(identity, dict):
        raise RuntimeError("source index writer requires canonical source identity")
    if (
        str(identity.get("video_id") or "") != video_id
        or str(identity.get("channel_id") or "") != channel_id
    ):
        raise RuntimeError("source index writer rejected mismatched canonical identity")
    canonical_url = str(identity.get("webpage_url") or "")
    if _youtube_video_id(canonical_url) != video_id:
        raise RuntimeError("source index writer rejected mismatched canonical URL")

    target = Path(MEDIA_ROOT) / volume_path.lstrip("/")
    if not volume_path.startswith("/inputs/") or not target.is_file() or not expected:
        raise RuntimeError("source index writer cannot resolve content-addressed source")
    if _sha256(target) != expected:
        raise RuntimeError("source index writer detected source hash mismatch")

    index_path = Path(MEDIA_ROOT) / "source-index" / f"{video_id}.json"
    _atomic_write_json(index_path, evidence)
    _atomic_write_json(target.with_suffix(".source.json"), evidence)
    media_cache.commit()
    return evidence


@app.function(
    image=media_image,
    volumes={MEDIA_ROOT: media_cache},
    secrets=[youtube_secret],
    timeout=7200,
    memory=4096,
    scaledown_window=2,
)
def acquire_source(payload: dict[str, Any]) -> dict[str, Any]:
    """Acquire one exact authorized target into the content-addressed media volume."""
    _assert_expected_git_sha(payload)
    require_carried_identity(payload)
    video_url = str(payload.get("video_url") or "").strip()
    video_id = str(payload.get("video_id") or "").strip()
    channel_id = str(payload.get("channel_id") or "").strip()
    safe = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    if not video_id or any(character not in safe for character in video_id):
        raise ValueError("source acquisition requires a safe video_id")
    if not channel_id or any(character not in safe for character in channel_id):
        raise ValueError("source acquisition requires a safe channel_id")
    if _youtube_video_id(video_url) != video_id:
        raise RuntimeError("source acquisition URL does not match the authorized video_id")

    media_cache.reload()
    existing = _existing_source(video_id, channel_id, video_url)
    if existing is not None:
        return existing

    staging = Path(MEDIA_ROOT) / "staging" / video_id / uuid.uuid4().hex
    staging.mkdir(parents=True, exist_ok=False)
    output_template = staging / "source.%(ext)s"
    cookie_path = staging / "youtube.cookies.txt"
    try:
        encoded_cookies = os.getenv("CLIPPER_YOUTUBE_COOKIES_B64", "").strip()
        cookies_available = bool(encoded_cookies)
        if cookies_available:
            try:
                cookie_bytes = base64.b64decode(encoded_cookies, validate=True)
            except ValueError as exc:
                raise RuntimeError("CLIPPER_YOUTUBE_COOKIES_B64 is not valid base64") from exc
            if not cookie_bytes.strip():
                raise RuntimeError("CLIPPER_YOUTUBE_COOKIES_B64 decoded to an empty cookie file")
            cookie_path.write_bytes(cookie_bytes)
            cookie_path.chmod(0o600)

        provider_arg = "youtubepot-bgutilscript:server_home=/root/bgutil-ytdlp-pot-provider/server"
        attempts: list[tuple[str, list[str], bool]] = [
            (
                "bgutil_default_mweb",
                [
                    "--extractor-args",
                    "youtube:player_client=default,mweb",
                    "--extractor-args",
                    provider_arg,
                ],
                False,
            ),
            ("bgutil_default_clients", ["--extractor-args", provider_arg], False),
            (
                "bgutil_embedded_android_vr",
                [
                    "--extractor-args",
                    "youtube:player_client=web_embedded,android_vr",
                    "--extractor-args",
                    provider_arg,
                ],
                False,
            ),
        ]
        if cookies_available:
            attempts.append(
                (
                    "cookies_bgutil_default_mweb",
                    [
                        "--extractor-args",
                        "youtube:player_client=default,mweb",
                        "--extractor-args",
                        provider_arg,
                    ],
                    True,
                )
            )

        base_command = [
            "yt-dlp",
            "--verbose",
            "--js-runtimes",
            "node",
            "--no-playlist",
            "--retries",
            "10",
            "--fragment-retries",
            "10",
            "--concurrent-fragments",
            "4",
            "--format",
            "bestvideo+bestaudio/best",
            "--merge-output-format",
            "mkv",
            "--output",
            str(output_template),
            "--print",
            "after_move:clipper_path:%(filepath)s",
            "--print",
            "after_move:clipper_video_id:%(id)s",
            "--print",
            "after_move:clipper_channel_id:%(channel_id)s",
            "--print",
            "after_move:clipper_webpage_url:%(webpage_url)s",
        ]
        completed: subprocess.CompletedProcess[str] | None = None
        authenticated = False
        acquisition_errors: list[str] = []
        try:
            for strategy, extractor_options, use_cookies in attempts:
                for partial in staging.glob("source.*"):
                    partial.unlink(missing_ok=True)
                command = [*base_command, *extractor_options]
                if use_cookies:
                    command.extend(["--cookies", str(cookie_path)])
                command.append(video_url)
                try:
                    candidate = subprocess.run(
                        command,
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=1500,
                    )
                except subprocess.CalledProcessError as exc:
                    detail = "\n".join(
                        part.strip() for part in (exc.stderr, exc.stdout) if part and part.strip()
                    )[-6000:]
                    acquisition_errors.append(f"[{strategy}] {detail}")
                    continue
                completed = candidate
                authenticated = use_cookies
                break
        finally:
            cookie_path.unlink(missing_ok=True)

        if completed is None:
            detail = "\n\n".join(acquisition_errors)[-12000:]
            raise RuntimeError(
                "yt-dlp source acquisition exhausted all configured strategies"
                + (" including authenticated fallback" if cookies_available else "")
                + f":\n{detail}"
            )

        extracted: dict[str, str] = {}
        prefixes = {
            "clipper_path:": "path",
            "clipper_video_id:": "video_id",
            "clipper_channel_id:": "channel_id",
            "clipper_webpage_url:": "webpage_url",
        }
        for raw_line in completed.stdout.splitlines():
            line = raw_line.strip()
            for prefix, key in prefixes.items():
                if line.startswith(prefix):
                    extracted[key] = line[len(prefix) :].strip()
                    break

        source = Path(extracted.get("path") or "")
        if not source.is_file() or source.stat().st_size <= 0:
            candidates = [path for path in staging.glob("source.*") if path.is_file()]
            if not candidates:
                raise RuntimeError("yt-dlp completed without creating a source master")
            source = max(candidates, key=lambda item: item.stat().st_size)

        identity = _validate_extracted_source_identity(
            expected_video_id=video_id,
            expected_channel_id=channel_id,
            requested_url=video_url,
            actual_video_id=extracted.get("video_id") or "",
            actual_channel_id=extracted.get("channel_id") or "",
            canonical_url=extracted.get("webpage_url") or "",
        )

        digest = _sha256(source)
        suffix = source.suffix.lower() or ".mkv"
        volume_path = f"/inputs/{digest}{suffix}"
        target = Path(MEDIA_ROOT) / volume_path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            if _sha256(target) != digest:
                raise RuntimeError("content-addressed source master hash mismatch")
            source.unlink(missing_ok=True)
        else:
            source.replace(target)

        evidence = _source_evidence(
            target,
            video_id=video_id,
            channel_id=channel_id,
            requested_url=video_url,
            canonical_url=identity["webpage_url"],
            volume_path=volume_path,
            authenticated=authenticated,
            reused=False,
        )
        if evidence["video"]["width"] <= 0 or evidence["video"]["height"] <= 0:
            raise RuntimeError("source master has no decodable video stream")

        shutil.rmtree(staging, ignore_errors=True)
        media_cache.commit()
        persisted = persist_source_index.remote(
            {**evidence, "deployment_identity": _deployment_identity_record()}
        )
        if not isinstance(persisted, dict):
            raise RuntimeError("source index writer returned invalid evidence")
        return {
            **{str(key): value for key, value in persisted.items()},
            "deployment_identity": _deployment_identity_record(),
        }
    finally:
        shutil.rmtree(staging, ignore_errors=True)


class VolumeSourceClient:
    """Serve every exact pre-acquired target from the mounted content-addressed volume."""

    def __init__(self, source_items: list[dict[str, Any]]) -> None:
        from clipper.models import VideoCandidate

        self._records: dict[str, dict[str, Any]] = {}
        self._videos: list[Any] = []
        for item in source_items:
            evidence = item.get("evidence")
            if not isinstance(evidence, dict):
                raise ValueError("source item requires evidence")
            video_id = str(item.get("video_id") or evidence.get("video_id") or "").strip()
            channel_id = str(item.get("channel_id") or "").strip()
            canonical_url = str(
                item.get("canonical_url") or evidence.get("source_url") or ""
            ).strip()
            source_path = Path(str(evidence.get("mount_path") or ""))
            source_sha256 = str(evidence.get("sha256") or "")
            duration = float(evidence.get("duration_seconds") or 0.0)
            if not video_id or not channel_id or not canonical_url.startswith("https://"):
                raise ValueError("source item requires video_id, channel_id, and canonical_url")
            identity = evidence.get("canonical_identity")
            if not isinstance(identity, dict):
                raise RuntimeError("mounted source is missing canonical source identity")
            if (
                str(identity.get("video_id") or "") != video_id
                or str(identity.get("channel_id") or "") != channel_id
                or _youtube_video_id(canonical_url) != video_id
                or _youtube_video_id(str(identity.get("webpage_url") or "")) != video_id
            ):
                raise RuntimeError(f"mounted source identity mismatch: {video_id}")
            canonical_url = str(identity["webpage_url"])
            if video_id in self._records:
                raise ValueError(f"duplicate mounted source video_id: {video_id}")
            if evidence.get("quality_policy") != "highest_available_no_transcode":
                raise RuntimeError(f"source master violates no-downgrade policy: {video_id}")
            self._records[video_id] = {
                "path": source_path,
                "sha256": source_sha256,
                "duration": duration,
                "evidence": evidence,
            }
            self._videos.append(
                VideoCandidate(
                    video_id=video_id,
                    title="Authorized production target",
                    channel_id=channel_id,
                    channel_title="Authorized target channel",
                    url=canonical_url,
                    duration_seconds=duration,
                )
            )
        if not self._videos:
            raise ValueError("at least one mounted source is required")

    @property
    def videos(self) -> list[Any]:
        return list(self._videos)

    def discover(self, brief: Any) -> list[Any]:
        # Transitional protocol method. Production pipeline resolves exact targets and
        # validates that this list matches them; no discovery occurs here.
        del brief
        return self.videos

    def download_subtitles(self, video: Any, work_dir: Path, language: str) -> None:
        del video, work_dir, language
        return None

    def download_media(self, video: Any, work_dir: Path) -> Path:
        del work_dir
        record = self._records.get(str(video.video_id))
        if record is None:
            raise RuntimeError(f"mounted source requested unknown video: {video.video_id}")
        source_path = Path(record["path"])
        expected = str(record["sha256"])
        if not source_path.is_file() or _sha256(source_path) != expected:
            raise RuntimeError(
                f"mounted source master failed SHA-256 verification: {video.video_id}"
            )
        return source_path

    def download_media_span(
        self,
        video: Any,
        start: float,
        end: float,
        work_dir: Path,
    ) -> Any:
        from clipper.fixture import SpanMedia

        source_path = self.download_media(video, work_dir)
        record = self._records[str(video.video_id)]
        duration = float(record["duration"])
        if start < -1e-6 or end > duration + 1e-6:
            raise RuntimeError(
                f"requested render span is outside master {video.video_id}: {start:.3f}-{end:.3f}"
            )
        return SpanMedia(source_path, 0.0, duration, str(record["sha256"]))

    def evidence_by_video(self) -> dict[str, dict[str, Any]]:
        return {video_id: dict(record["evidence"]) for video_id, record in self._records.items()}


def _editorial_acceptance_probe(
    run_dir: Path,
    brief_yaml: str,
    video_ids: tuple[str, ...],
) -> dict[str, Any]:
    """Prove projection, token-aware repartition, and the live 300-second generation boundary."""

    from clipper.brief import load_brief
    from clipper.canonical import CanonicalTimeline
    from clipper.editorial_capacity import token_aware_repartition
    from clipper.multimodal_timeline import build_multimodal_timeline
    from clipper.providers.modal import (
        invoke_editorial_capacity_probe,
        invoke_editorial_deadline_probe,
    )
    from clipper.source_hazards import SourceHazardClassifier, campaign_context
    from clipper.visual import VisualTimeline

    brief_path = Path(f"/tmp/clipper-editorial-probe-{uuid.uuid4().hex}.yaml")
    brief_path.write_text(brief_yaml, encoding="utf-8")
    try:
        brief = load_brief(brief_path)
    finally:
        brief_path.unlink(missing_ok=True)

    # FP-07: the probe constructs the model container too, so it must name the
    # deployment this run authenticated; the container refuses before loading.
    probe_identity = os.getenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", "").strip()
    if not probe_identity:
        raise RuntimeError("the editorial acceptance probe has no authenticated model deployment")
    worker = modal.Cls.from_name(MODEL_APP, "EditorialModel")(
        deployment_identity=json.loads(probe_identity)
    )
    expected_sha = os.getenv("CLIPPER_ACCEPTANCE_SHA", "")
    execution_id = os.getenv("CLIPPER_EXECUTION_ID", "")
    deadline_probe_min_new_tokens = 65_536
    results: list[dict[str, Any]] = []
    deadline_evidence: dict[str, Any] | None = None

    for video_id in video_ids:
        timeline = CanonicalTimeline.from_dict(
            json.loads((run_dir / "canonical" / f"{video_id}.json").read_text(encoding="utf-8"))
        )
        visual = VisualTimeline.from_dict(
            json.loads((run_dir / "visual-scout" / f"{video_id}.json").read_text(encoding="utf-8"))
        )
        multimodal = build_multimodal_timeline(timeline, visual)
        if not timeline.words:
            raise RuntimeError(f"editorial acceptance probe has no canonical words: {video_id}")

        source_start = timeline.words[0].source_start
        source_end = timeline.words[-1].source_end
        raw_payload: dict[str, Any] = {
            "campaign": campaign_context(brief),
            "instruction": (
                "Classify the entire supplied source interval into exhaustive chronological "
                "segments. Fuse speech and multimodal evidence. Ordinary source material is "
                "editorial_content. Use unknown when evidence is insufficient; uncertainty "
                "must never be converted into an automatic PASS."
            ),
            "words": SourceHazardClassifier._word_payload(
                timeline,
                0,
                len(timeline.words),
            ),
            "capacity_repartitionable": True,
            "multimodal_evidence": SourceHazardClassifier._legacy_multimodal_payload(
                multimodal,
                source_start,
                source_end,
            ),
        }
        task = f"source_hazards:acceptance_probe:{video_id}"
        response = invoke_editorial_capacity_probe(
            worker.capacity_probe.remote,
            task=task,
            payload=raw_payload,
            expected_git_sha=expected_sha,
            execution_id=execution_id,
        )
        probe = response.get("value")
        if not isinstance(probe, dict):
            raise RuntimeError("EditorialModel.capacity_probe did not return measured capacity")
        details = {str(key): value for key, value in probe.items()}
        repartition = token_aware_repartition(
            timeline,
            0,
            len(timeline.words),
            details,
        )
        if repartition is None:
            raise RuntimeError(
                "live raw-evidence capacity probe did not produce a token-aware repartition"
            )
        repartition_event = repartition.telemetry(stage=task)
        evidence = {
            "video_id": video_id,
            "capacity_probe": details,
            "repartition": repartition_event,
        }
        results.append(evidence)
        print(
            json.dumps(
                {
                    "event": "editorial_acceptance_probe_result",
                    "execution_id": execution_id,
                    **evidence,
                },
                sort_keys=True,
            )
        )

        if deadline_evidence is not None:
            continue

        candidate_start = 0
        candidate_end = min(len(timeline.words), 256)
        deadline_task = f"source_hazards:deadline_probe:{video_id}"
        if candidate_end - candidate_start <= 1:
            raise RuntimeError("deadline probe requires at least two source words")

        projected_payload: dict[str, Any] | None = None
        preflight: dict[str, Any] | None = None
        for preflight_attempt in range(16):
            candidate_words = timeline.words[candidate_start:candidate_end]
            candidate_source_start = candidate_words[0].source_start
            candidate_source_end = candidate_words[-1].source_end
            projection = SourceHazardClassifier._project_multimodal_payload(
                multimodal,
                candidate_source_start,
                candidate_source_end,
            )
            projected_payload = {
                "campaign": campaign_context(brief),
                "instruction": (
                    "Classify the entire supplied source interval into exhaustive chronological "
                    "segments. Fuse speech and multimodal evidence. Ordinary source material is "
                    "editorial_content. Use unknown when evidence is insufficient; uncertainty "
                    "must never be converted into an automatic PASS."
                ),
                "words": SourceHazardClassifier._word_payload(
                    timeline,
                    candidate_start,
                    candidate_end,
                ),
                "capacity_repartitionable": True,
                "multimodal_evidence": list(projection.events),
            }
            if projection.provenance:
                projected_payload["multimodal_provenance"] = list(projection.provenance)

            preflight_task = f"{deadline_task}:preflight:{preflight_attempt}"
            preflight_response = invoke_editorial_capacity_probe(
                worker.capacity_probe.remote,
                task=preflight_task,
                payload=projected_payload,
                expected_git_sha=expected_sha,
                execution_id=execution_id,
            )
            raw_preflight = preflight_response.get("value")
            if not isinstance(raw_preflight, dict):
                raise RuntimeError("deadline probe preflight returned no capacity measurement")
            preflight = {str(key): value for key, value in raw_preflight.items()}
            input_tokens = int(preflight.get("input_tokens") or 0)
            available_output = int(preflight.get("available_output_tokens") or 0)
            runtime_safe = int(preflight.get("runtime_safe_input_tokens") or 0)
            if (
                preflight.get("status") == "FIT"
                and input_tokens > 0
                and runtime_safe > 0
                and input_tokens <= runtime_safe
                and available_output >= deadline_probe_min_new_tokens
            ):
                break

            preflight_plan = token_aware_repartition(
                timeline,
                candidate_start,
                candidate_end,
                preflight,
            )
            if preflight_plan is None:
                raise RuntimeError(
                    "deadline probe cannot reach a runtime-safe source interval with "
                    f"{deadline_probe_min_new_tokens} output tokens reserved: {preflight}"
                )
            previous_words = candidate_end - candidate_start
            candidate_start, candidate_end = preflight_plan.ranges[0]
            if candidate_end - candidate_start >= previous_words:
                raise RuntimeError(
                    "deadline probe preflight repartition did not make strict source progress"
                )
        else:
            raise RuntimeError("deadline probe preflight exceeded bounded repartition attempts")

        if projected_payload is None or preflight is None:
            raise AssertionError("deadline probe preflight produced no projected payload")
        deadline_result = invoke_editorial_deadline_probe(
            worker.deadline_probe.remote,
            task=deadline_task,
            payload=projected_payload,
            expected_git_sha=expected_sha,
            execution_id=execution_id,
        )
        deadline_details = deadline_result.get("details")
        if not isinstance(deadline_details, dict):
            raise RuntimeError("deadline probe returned no capacity rejection details")
        terminal_status = str(deadline_result.get("terminal_status") or "")
        if terminal_status != "CAPACITY_REJECTED":
            raise RuntimeError(
                "deadline probe did not close through the required producer terminal state: "
                f"{terminal_status!r}"
            )
        if deadline_details.get("deadline_probe") is not True:
            raise RuntimeError("deadline proof omitted the acceptance-probe identity marker")
        if deadline_details.get("late_candidate_rejected") is not True:
            raise RuntimeError(
                "deadline proof did not explicitly reject the post-deadline candidate"
            )
        deadline_input_tokens = int(deadline_details.get("input_tokens") or 0)
        deadline_target_tokens = int(deadline_details.get("runtime_safe_input_tokens") or 0)
        deadline_seconds = float(deadline_details.get("generation_deadline_seconds") or 0.0)
        elapsed_seconds = float(deadline_details.get("elapsed_seconds") or 0.0)
        output_tokens = int(deadline_details.get("output_tokens") or 0)
        forced_min_new_tokens = int(deadline_details.get("forced_min_new_tokens") or 0)
        if deadline_seconds != 300.0:
            raise RuntimeError(
                f"deadline probe did not exercise the production 300-second boundary: "
                f"{deadline_seconds}"
            )
        if elapsed_seconds < deadline_seconds:
            raise RuntimeError(
                "deadline probe returned before the configured generation boundary: "
                f"elapsed={elapsed_seconds} deadline={deadline_seconds}"
            )
        if (
            deadline_input_tokens <= 1
            or deadline_target_tokens <= 0
            or deadline_target_tokens >= deadline_input_tokens
        ):
            raise RuntimeError(
                "deadline rejection did not produce a strictly smaller runtime token target: "
                f"{deadline_details}"
            )
        if forced_min_new_tokens < deadline_probe_min_new_tokens:
            raise RuntimeError(
                "deadline probe did not force enough generation to exclude natural early EOS: "
                f"{deadline_details}"
            )
        if output_tokens < 0 or output_tokens >= forced_min_new_tokens:
            raise RuntimeError(
                "deadline probe did not prove max_time interrupted the forced token target: "
                f"{deadline_details}"
            )

        deadline_repartition = token_aware_repartition(
            timeline,
            candidate_start,
            candidate_end,
            deadline_details,
        )
        if deadline_repartition is None:
            raise RuntimeError("deadline capacity rejection did not produce a source repartition")
        parent_words = candidate_end - candidate_start
        if any(
            child_end - child_start >= parent_words
            for child_start, child_end in deadline_repartition.ranges
        ):
            raise RuntimeError(
                "deadline capacity repartition failed to make strict source progress: "
                f"{deadline_repartition.ranges}"
            )
        deadline_repartition_event = {
            **deadline_repartition.telemetry(stage=deadline_task),
            "invocation_id": str(deadline_result.get("invocation_id") or ""),
        }
        print(json.dumps(deadline_repartition_event, sort_keys=True))
        deadline_evidence = {
            "video_id": video_id,
            "source_range": [candidate_start, candidate_end],
            "preflight": preflight,
            "invocation_id": str(deadline_result.get("invocation_id") or ""),
            "terminal_status": terminal_status,
            "capacity_rejection": deadline_details,
            "repartition": deadline_repartition_event,
        }

    if deadline_evidence is None:
        raise RuntimeError("editorial acceptance produced no live generation deadline evidence")
    result = {
        "status": "PASS",
        "sources": results,
        "generation_deadline_probe": deadline_evidence,
    }
    (run_dir / "editorial-acceptance-probe.json").write_text(
        json.dumps(result, indent=2) + chr(10),
        encoding="utf-8",
    )
    artifact_volume.commit()
    return result


_TERMINAL_SCHEMA = "clipper-dag-authoritative-terminal-v1"


def _dag_canonical_identity_matches(
    record: dict[str, Any], stage_name: str, cache_key: str
) -> bool:
    """Validate the complete requested stage identity without type coercion."""
    from clipper.dag import DagStore
    from clipper.stage_contracts import StageIdentity

    raw = record.get("identity")
    fields = {
        "stage_name",
        "source_hash",
        "contract_hash",
        "dependency_output_hashes",
        "model_revision",
        "decoding_parameters",
        "relevant_policy_hash",
        "cache_key",
    }
    if not isinstance(raw, dict) or set(raw) != fields:
        return False
    if (
        raw["stage_name"] != stage_name
        or not isinstance(raw["stage_name"], str)
        or not isinstance(raw["source_hash"], str)
        or not isinstance(raw["contract_hash"], str)
        or not isinstance(raw["cache_key"], str)
        or raw["cache_key"] != cache_key
    ):
        return False
    dependencies = raw["dependency_output_hashes"]
    decoding = raw["decoding_parameters"]
    if not isinstance(dependencies, list) or not all(
        isinstance(item, str) for item in dependencies
    ):
        return False
    if not isinstance(decoding, dict) or not all(isinstance(key, str) for key in decoding):
        return False
    if raw["model_revision"] is not None and not isinstance(raw["model_revision"], str):
        return False
    if raw["relevant_policy_hash"] is not None and not isinstance(raw["relevant_policy_hash"], str):
        return False
    try:
        canonical = StageIdentity(
            stage_name=raw["stage_name"],
            source_hash=raw["source_hash"],
            contract_hash=raw["contract_hash"],
            dependency_output_hashes=tuple(dependencies),
            model_revision=raw["model_revision"],
            decoding_parameters=decoding,
            relevant_policy_hash=raw["relevant_policy_hash"],
        )
        return (
            canonical.stage_name == stage_name
            and canonical.cache_key == cache_key
            and DagStore._matches_identity(record, canonical)
        )
    except (TypeError, ValueError, AttributeError, RecursionError, OverflowError):
        return False


def _durable_json(path: str) -> dict[str, Any] | None:
    """Read committed Volume bytes without reload or flushing this mount."""
    try:
        payload = b"".join(artifact_volume.read_file(path))
    except (FileNotFoundError, modal.exception.NotFoundError):
        return None
    document = json.loads(payload)
    if not isinstance(document, dict):
        raise RuntimeError("DAG committed storage contains invalid JSON evidence")
    return document


def _dag_terminal_path(stage_name: str, cache_key: str) -> str:
    key = hashlib.sha256(f"{stage_name}\0{cache_key}".encode()).hexdigest()
    return f"_dag-authority/{key}.json"


def _dag_legacy_terminal(stage_name: str, cache_key: str, dag_root: str) -> dict[str, Any] | None:
    """Read a complete, previously committed PASS without rewriting legacy bytes."""
    from clipper.dag import DagStore
    from clipper.stage_contracts import content_fingerprint

    if not dag_root:
        return None
    root = Path(dag_root)
    if root.is_absolute() or any(part in {"..", "."} for part in root.parts):
        raise ValueError("DAG legacy root must be a safe relative artifact path")
    stage = "".join(c if c.isalnum() or c in {"-", "_"} else "-" for c in stage_name)
    prefix = str(root / stage / cache_key)
    record = _durable_json(f"{prefix}/stage.json")
    if record is None or not DagStore._complete_pass_record(record):
        return None
    if not _dag_canonical_identity_matches(record, stage_name, cache_key):
        return None
    # Output can be any valid JSON value, including null and scalar values.
    try:
        payload = b"".join(artifact_volume.read_file(f"{prefix}/output.json"))
    except (FileNotFoundError, modal.exception.NotFoundError):
        return None
    output_value: object = json.loads(payload)
    if content_fingerprint(output_value) != record["output_fingerprint"]:
        return None
    return {"record": record, "output": output_value}


def _dag_committed_terminal(
    stage_name: str, cache_key: str, dag_root: str
) -> dict[str, Any] | None:
    stored = _durable_json(_dag_terminal_path(stage_name, cache_key))
    if stored is not None:
        if (
            stored.get("schema") != _TERMINAL_SCHEMA
            or not isinstance(stored.get("record"), dict)
            or "output" not in stored
        ):
            raise RuntimeError("DAG authoritative terminal envelope is malformed")
        return {"record": stored["record"], "output": stored["output"]}
    return _dag_legacy_terminal(stage_name, cache_key, dag_root)


@app.function(
    image=runner_image,
    volumes={ARTIFACT_ROOT: artifact_volume},
    timeout=60,
    memory=1024,
    max_containers=1,
    scaledown_window=2,
)
def dag_execution_lease(payload: dict[str, Any]) -> dict[str, Any]:
    """Serialize ownership and terminal publication within one existing authority."""

    from clipper.dag import DagStore
    from clipper.stage_contracts import content_fingerprint

    _assert_expected_git_sha(payload)
    # FP-07: the DAG authority is a descendant too, and a lease granted by a
    # different deployment of this app is not authority for this run.
    require_carried_identity(payload)
    _identity_answer = {"deployment_identity": _deployment_identity_record()}
    action = str(payload.get("action") or "")
    stage_name = str(payload.get("stage_name") or "")
    cache_key = str(payload.get("cache_key") or "")
    owner_id = str(payload.get("owner_id") or "")
    dag_root = str(payload.get("dag_root") or "")
    ttl_seconds = float(payload.get("ttl_seconds") or 0.0)
    if action not in {"claim", "renew", "release", "read", "publish"}:
        raise ValueError("unsupported DAG lease action")
    if not stage_name or not cache_key or (action != "read" and len(owner_id) != 32):
        raise ValueError("DAG lease request identity is invalid")
    if action in {"claim", "renew"} and (
        not math.isfinite(ttl_seconds) or ttl_seconds <= 0 or ttl_seconds > 21_600
    ):
        raise ValueError("DAG lease ttl must be finite and within the production timeout")
    # Never use reload to query durability: Modal reload may persist dirty files.
    if action == "read":
        return {
            **_identity_answer,
            "terminal": _dag_committed_terminal(stage_name, cache_key, dag_root),
        }

    artifact_volume.reload()
    key = hashlib.sha256(f"{stage_name}\0{cache_key}".encode()).hexdigest()
    lease_path = Path(ARTIFACT_ROOT) / "_dag-leases" / f"{key}.json"
    state: dict[str, Any] = {}
    if lease_path.is_file():
        loaded = json.loads(lease_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise RuntimeError("DAG persisted lease contains invalid ownership evidence")
        state = loaded

    now = time.time()
    current_owner = str(state.get("owner_id") or "")
    expires_at = state.get("expires_at")
    active = (
        isinstance(expires_at, (int, float))
        and not isinstance(expires_at, bool)
        and math.isfinite(float(expires_at))
        and float(expires_at) > now
    )
    attempts = state.get("attempt_count")
    counter = attempts if isinstance(attempts, int) and not isinstance(attempts, bool) else 0

    if action == "release":
        if current_owner != owner_id:
            return {**_identity_answer, "released": False, "owner_id": current_owner}
        state["owner_id"] = ""
        state["expires_at"] = 0.0
        _atomic_write_json(lease_path, state)
        artifact_volume.commit()
        return {**_identity_answer, "released": True, "owner_id": owner_id}

    if action == "claim":
        terminal = _dag_committed_terminal(stage_name, cache_key, dag_root)
        if terminal is not None and terminal["record"].get("status") == "PASS":
            return {**_identity_answer, "acquired": False, "attempt_count": counter}
        if active and current_owner != owner_id:
            return {**_identity_answer, "acquired": False, "attempt_count": counter}
        if current_owner != owner_id or not active:
            previous = terminal["record"].get("attempt_count", 0) if terminal else 0
            prior = previous if isinstance(previous, int) and not isinstance(previous, bool) else 0
            counter = max(counter, prior) + 1
        state = {
            "stage_name": stage_name,
            "cache_key": cache_key,
            "owner_id": owner_id,
            "claimed_at": now,
            "expires_at": now + ttl_seconds,
            "updated_at": now,
            "attempt_count": counter,
        }
        _atomic_write_json(lease_path, state)
        artifact_volume.commit()
        return {**_identity_answer, "acquired": True, **state}

    if action == "renew":
        if not active or current_owner != owner_id:
            return {**_identity_answer, "renewed": False, "owner_id": current_owner}
        state["expires_at"] = now + ttl_seconds
        state["updated_at"] = now
        _atomic_write_json(lease_path, state)
        artifact_volume.commit()
        return {**_identity_answer, "renewed": True, **state}

    # The serialized owner authority is the ONLY new writer of terminal records.
    # A worker has no canonical PASS file to flush via background/shutdown commits.
    if not active or current_owner != owner_id:
        return {**_identity_answer, "published": False, "owner_id": current_owner}
    record = payload.get("record")
    if not isinstance(record, dict) or record.get("status") not in {"PASS", "FAILED"}:
        raise ValueError("DAG terminal publication record is invalid")
    if not _dag_canonical_identity_matches(record, stage_name, cache_key):
        raise ValueError("DAG terminal publication identity mismatch")
    if record.get("attempt_count") != counter:
        return {**_identity_answer, "published": False, "owner_id": current_owner}
    output: object = payload.get("output")
    if record["status"] == "PASS":
        if not DagStore._complete_pass_record(record) or (
            content_fingerprint(output) != record.get("output_fingerprint")
        ):
            raise ValueError("DAG terminal publication lacks valid PASS evidence")
    else:
        if (
            not isinstance(record.get("error_type"), str)
            or not record["error_type"]
            or record.get("output_fingerprint") is not None
        ):
            raise ValueError("DAG terminal failure report is invalid")
    prior = _dag_committed_terminal(stage_name, cache_key, dag_root)
    if prior is not None and prior["record"].get("status") == "PASS":
        return {**_identity_answer, "published": False, "owner_id": current_owner}
    _atomic_write_json(
        Path(ARTIFACT_ROOT) / _dag_terminal_path(stage_name, cache_key),
        {"schema": _TERMINAL_SCHEMA, "record": record, "output": output},
    )
    artifact_volume.commit()
    return {**_identity_answer, "published": True, "owner_id": owner_id}


PIPELINE_IDENTITY_IMAGE = modal.Image.debian_slim(python_version="3.12").env(
    {
        "CLIPPER_DEPLOYED_GIT_SHA": DEPLOYED_GIT_SHA,
        "CLIPPER_DEPLOYMENT_RUN_ID": DEPLOYMENT_RUN_ID,
        "CLIPPER_DEPLOYMENT_ATTEMPT": DEPLOYMENT_ATTEMPT,
    }
)


def _deployment_identity_record() -> dict[str, Any]:
    """This container's own identity, read locally rather than through a remote call.

    FP-53: a check that asked another container what deployment this is could be
    answered by the deployment it is trying to detect.
    """
    return {
        "app": APP_NAME,
        "deployed_git_sha": DEPLOYED_GIT_SHA,
        "deployment_run_id": DEPLOYMENT_RUN_ID,
        "deployment_attempt": DEPLOYMENT_ATTEMPT,
    }


@app.function(image=PIPELINE_IDENTITY_IMAGE, timeout=60, scaledown_window=2)
def deployment_identity() -> dict[str, Any]:
    return _deployment_identity_record()


@app.function(
    image=runner_image,
    volumes={MEDIA_ROOT: media_cache, ARTIFACT_ROOT: artifact_volume},
    timeout=21600,
    memory=8192,
    scaledown_window=2,
)
def require_carried_identity(payload: dict[str, Any]) -> None:
    """FP-03: the identity the caller verified, checked by the callee itself.

    The identity travels with the request, so a redeployment between the caller's
    check and this call cannot satisfy it: this process compares what it was told
    to expect with what it actually is.
    """
    carried = payload.get("deployment_identity")
    if not isinstance(carried, dict):
        raise RuntimeError("the request carries no deployment identity")
    live = _deployment_identity_record()
    for field in ("app", "deployed_git_sha", "deployment_run_id", "deployment_attempt"):
        expected = carried.get(field)
        actual = live.get(field)
        if not isinstance(expected, str) or not expected.strip():
            raise RuntimeError(
                f"the request carries no {field} for the deployment it was verified against"
            )
        if not isinstance(actual, str) or not actual.strip():
            raise RuntimeError(f"this deployment does not know its own {field}")
    if carried.get("deployed_git_sha") != live["deployed_git_sha"]:
        raise RuntimeError(
            "this deployment is not the one the request was verified against: "
            f"carried={carried.get('deployed_git_sha')!r} live={live['deployed_git_sha']!r}"
        )
    if carried.get("app") != live["app"]:
        raise RuntimeError("the request was verified against a different application")
    if carried.get("deployment_run_id") != live["deployment_run_id"]:
        # The same commit deployed again is a different deployment, and this
        # request was verified against the first one.
        raise RuntimeError(
            "this deployment was produced by a different run than the one verified: "
            f"carried={carried.get('deployment_run_id')!r} "
            f"live={live['deployment_run_id']!r}"
        )
    if carried.get("deployment_attempt") != live["deployment_attempt"]:
        # A rerun keeps the run id and increments the attempt, so the two are
        # different deployments of the same run.
        raise RuntimeError(
            "this deployment is a different attempt of the run that was verified: "
            f"carried={carried.get('deployment_attempt')!r} "
            f"live={live['deployment_attempt']!r}"
        )


def run_full_cycle(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one autonomous production DAG over all explicitly targeted source masters."""
    from clipper.brief import load_brief
    from clipper.dag import DagLeaseCoordinator, DagStore
    from clipper.pipeline import PipelineSettings, run_pipeline
    from clipper.providers.factory import editorial_provider, speech_providers, vision_provider
    from clipper.resume import validate_resume_artifact

    require_carried_identity(payload)
    # FP-07: the model application's authenticated identity is propagated to every
    # provider this run constructs, so a descendant call cannot reach a different
    # deployment of the model than the one this run verified.
    identities = payload.get("deployment_identities")
    model_identity = identities.get("model") if isinstance(identities, dict) else None
    if not isinstance(model_identity, dict):
        raise RuntimeError("the request carries no model deployment identity")
    os.environ["CLIPPER_MODEL_DEPLOYMENT_IDENTITY"] = json.dumps(model_identity, sort_keys=True)
    raw_sources = payload.get("sources")
    if (
        not isinstance(raw_sources, list)
        or not raw_sources
        or not all(isinstance(item, dict) for item in raw_sources)
    ):
        raise ValueError("run_full_cycle requires a non-empty sources array")
    source_items = [dict(item) for item in raw_sources]
    brief_yaml = str(payload.get("brief_yaml") or "")
    if not brief_yaml.strip():
        raise ValueError("run_full_cycle requires a campaign brief")

    render = bool(payload.get("render", True))
    editorial_acceptance_probe = bool(payload.get("editorial_acceptance_probe", False))
    fresh_inference = bool(payload.get("fresh_inference", False))
    resume_from_run_id = str(payload.get("resume_from_run_id") or "").strip() or None
    if fresh_inference and resume_from_run_id is not None:
        raise ValueError("fresh inference cannot be combined with a resume_from_run_id")
    execution_mode = "fresh-inference" if fresh_inference else "content-addressed-resume"
    execution_id = str(payload.get("execution_id") or "").strip()
    if len(execution_id) != 32 or any(
        character not in "0123456789abcdef" for character in execution_id.lower()
    ):
        raise ValueError("run_full_cycle execution_id must be a 32-character hexadecimal ID")

    requested_git_sha = str(payload.get("git_sha") or "").strip().lower()
    if len(requested_git_sha) != 40 or any(
        character not in "0123456789abcdef" for character in requested_git_sha
    ):
        raise ValueError("run_full_cycle git_sha must be a full hexadecimal commit SHA")
    if not DEPLOYED_GIT_SHA:
        raise RuntimeError("production pipeline worker has no embedded deployment SHA")
    if requested_git_sha != DEPLOYED_GIT_SHA:
        raise RuntimeError(
            "production pipeline worker SHA mismatch: "
            f"expected={requested_git_sha} deployed={DEPLOYED_GIT_SHA}"
        )

    editorial_producer_lifecycle_id = uuid.uuid4().hex
    os.environ.update(
        {
            "GITHUB_SHA": requested_git_sha,
            "CLIPPER_ACCEPTANCE_SHA": requested_git_sha,
            "CLIPPER_EXECUTION_ID": execution_id.lower(),
            "CLIPPER_EDITORIAL_PRODUCER_LIFECYCLE_ID": editorial_producer_lifecycle_id,
        }
    )

    media_cache.reload()
    artifact_volume.reload()
    source = VolumeSourceClient(source_items)
    brief_path = Path(f"/tmp/clipper-brief-{uuid.uuid4().hex}.yaml")
    brief_path.write_text(brief_yaml, encoding="utf-8")

    os.environ.update(
        {
            "CLIPPER_MODAL_APP": MODEL_APP,
            "CLIPPER_COMPUTE_PROFILE": "balanced",
            "CLIPPER_VISUAL_SCOUT": "true",
            "CLIPPER_VISUAL_REVIEW": "true",
            "CLIPPER_VISUAL_ESCALATION": "false",
            "CLIPPER_RENDER_PROFILE": "production",
            "CLIPPER_ARTIFACT_ROOT": ARTIFACT_ROOT,
            "CLIPPER_CACHE_ROOT": f"{ARTIFACT_ROOT}/_cache",
        }
    )
    settings = PipelineSettings.from_env()
    if fresh_inference:
        settings = replace(
            settings,
            cache_root=Path(ARTIFACT_ROOT) / "_fresh-cache" / uuid.uuid4().hex,
        )
    editor = editorial_provider(settings.compute_profile)
    scout = vision_provider(settings.compute_profile)
    asr, alignment, diarization = speech_providers(settings.compute_profile)

    resume_validation: dict[str, Any] | None = None
    if resume_from_run_id is not None:
        raw_provenance = payload.get("resume_provenance")
        if not isinstance(raw_provenance, dict):
            raise RuntimeError("resume execution requires explicit compatible artifact provenance")
        current_brief = load_brief(brief_path).to_dict()
        current_source_hashes: dict[str, str] = {}
        for item in source_items:
            video_id = str(item.get("video_id") or "")
            evidence = item.get("evidence")
            if not video_id or not isinstance(evidence, dict):
                raise RuntimeError("resume source evidence is incomplete")
            source_hash = str(evidence.get("sha256") or "")
            if len(source_hash) != 64:
                raise RuntimeError("resume source evidence is missing a content hash")
            current_source_hashes[video_id] = source_hash
        resume_validation = validate_resume_artifact(
            artifact_root=ARTIFACT_ROOT,
            requested_run_id=resume_from_run_id,
            provenance={str(key): value for key, value in raw_provenance.items()},
            current_brief=current_brief,
            current_source_hashes=current_source_hashes,
            current_compute_profile=settings.compute_profile,
            current_cache_root=settings.cache_root,
            current_models={
                "editorial": editor.identity.to_dict(),
                "transcription": asr.identity.to_dict(),
                "alignment": alignment.identity.to_dict(),
                "diarization": diarization.identity.to_dict(),
                "vision_scout": scout.identity.to_dict(),
            },
        )

    lease_function = modal.Function.from_name(APP_NAME, "dag_execution_lease")

    def coordinated_dag_store(root: Path) -> DagStore:
        from clipper.dag import StageClaim

        # Stage identity is unchanged; root is used only for read-only legacy reuse.
        dag_root = Path(root).resolve().relative_to(Path(ARTIFACT_ROOT).resolve()).as_posix()

        def lease_action(
            action: str,
            identity: Any,
            owner_id: str = "",
            ttl_seconds: float = 0.0,
            *,
            record: dict[str, object] | None = None,
            output: object = None,
        ) -> dict[str, Any]:
            request: dict[str, object] = {
                "action": action,
                "stage_name": identity.stage_name,
                "cache_key": identity.cache_key,
                "dag_root": dag_root,
                "owner_id": owner_id,
                "ttl_seconds": ttl_seconds,
                "expected_git_sha": requested_git_sha,
                "deployment_identity": _deployment_identity_record(),
            }
            if record is not None:
                request["record"] = record
                request["output"] = output
            response = lease_function.remote(request)
            if not isinstance(response, dict):
                raise RuntimeError("distributed DAG authority returned invalid evidence")
            # FP-07/T8: the authority answers with the deployment that served it, and
            # a lease granted by another deployment is not authority for this run.
            from clipper.deployment_identity import require_matching_identity

            require_matching_identity(
                response, _deployment_identity_record(), consumer="DAG authority"
            )
            return response

        def claim(identity: Any, owner_id: str, ttl: float) -> StageClaim:
            response = lease_action("claim", identity, owner_id, ttl)
            attempts = response.get("attempt_count")
            if not isinstance(attempts, int) or isinstance(attempts, bool):
                raise RuntimeError("DAG authority claim counter is invalid")
            return StageClaim(bool(response.get("acquired")), attempts)

        def read_committed(identity: Any) -> dict[str, Any] | None:
            response = lease_action("read", identity)
            value = response.get("terminal")
            if value is not None and not isinstance(value, dict):
                raise RuntimeError("DAG committed terminal response is malformed")
            return value

        def publish_terminal(identity: Any, owner: str, record: Any, output: object) -> bool:
            response = lease_action(
                "publish", identity, owner, record=record.to_dict(), output=output
            )
            return response.get("published") is True

        coordinator = DagLeaseCoordinator(
            claim=claim,
            renew=lambda identity, owner_id, ttl: bool(
                lease_action("renew", identity, owner_id, ttl).get("renewed")
            ),
            release=lambda identity, owner_id: bool(
                lease_action("release", identity, owner_id).get("released")
            ),
            commit=artifact_volume.commit,
            reload=artifact_volume.reload,
            read_committed=read_committed,
            publish_terminal=publish_terminal,
        )
        return DagStore(
            root,
            execution_lease_seconds=120.0,
            follower_poll_seconds=0.5,
            coordinator=coordinator,
        )

    try:
        run_dir = run_pipeline(
            brief_path,
            settings=settings,
            source_client=source,
            editorial_provider=editor,
            visual_scout_provider=scout,
            visual_review_provider=scout,
            transcription_provider=asr,
            alignment_provider=alignment,
            diarization_provider=diarization,
            render=render,
            checkpoint_commit=artifact_volume.commit,
            dag_store_factory=coordinated_dag_store,
            execution_id=execution_id.lower(),
        )
    finally:
        brief_path.unlink(missing_ok=True)

    # FP-30: the pipeline cannot create another producer invocation once
    # run_pipeline has returned, so this is the point the producer set closes and
    # the sealed inventory travels with the run's own result.
    producer_inventory_sealed = producer_inventory.close_admission(execution_id.lower())

    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise RuntimeError("production pipeline returned an invalid manifest")

    run_relative = "/" + str(run_dir.relative_to(Path(ARTIFACT_ROOT))).replace(os.sep, "/")
    failed = (render and manifest.get("status") not in {"SUCCESS", "DEGRADED"}) or (
        not render and manifest.get("status") == "FAILED"
    )
    if failed:
        raw_errors = manifest.get("errors")
        errors = (
            [dict(item) for item in raw_errors if isinstance(item, dict)]
            if isinstance(raw_errors, list)
            else []
        )
        metadata = manifest.get("run_metadata")
        git_sha = metadata.get("git_sha") if isinstance(metadata, dict) else requested_git_sha
        artifact_volume.commit()
        print(
            json.dumps(
                {
                    "event": "production_cycle_terminal",
                    "execution_id": execution_id.lower(),
                    "status": "FAIL",
                    "pipeline_status": manifest.get("status"),
                    "review_status": "NOT_REVIEWABLE",
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return {
            "status": "FAIL",
            "execution_mode": execution_mode,
            "execution_id": execution_id.lower(),
            "deployed_git_sha": DEPLOYED_GIT_SHA,
            "run_volume": "clipper-production-artifacts",
            "run_path": run_relative,
            "sources": source_items,
            "pipeline_status": manifest.get("status"),
            "status_reason": manifest.get("status_reason"),
            "errors": errors,
            "git_sha": git_sha,
            "rendered": len(manifest.get("rendered_clips") or []),
            "reviewable": len(manifest.get("submission_shortlist") or []),
            "review_status": "NOT_REVIEWABLE",
            "producer_inventory": producer_inventory_sealed,
        }

    editorial_probe_result: dict[str, Any] | None = None
    if editorial_acceptance_probe:
        editorial_probe_result = _editorial_acceptance_probe(
            run_dir,
            brief_yaml,
            tuple(video.video_id for video in source.videos),
        )

    metadata = manifest.get("run_metadata")
    if not isinstance(metadata, dict):
        raise RuntimeError("production manifest is missing run_metadata")
    source_hashes = metadata.get("source_hashes")
    if not isinstance(source_hashes, dict):
        raise RuntimeError("production manifest is missing source hashes")

    source_execution: list[dict[str, object]] = []
    for video in source.videos:
        evidence = source.evidence_by_video()[video.video_id]
        expected = str(evidence.get("sha256") or "")
        if str(source_hashes.get(video.video_id) or "") != expected:
            raise RuntimeError(
                f"pipeline did not process the Modal-acquired source hash: {video.video_id}"
            )
        source_execution.append(
            {
                "video_id": video.video_id,
                "mode": "modal-native",
                "source_volume": "clipper-media-cache",
                "source_mount_path": str(evidence.get("mount_path") or ""),
                "source_sha256": expected,
            }
        )
    metadata["source_execution"] = source_execution
    metadata["execution_mode"] = execution_mode
    if not fresh_inference:
        metadata["resume"] = {
            "from_run_id": resume_from_run_id,
            "mode": "content-addressed-stage-resume",
            "cache_root": str(settings.cache_root),
            "validated_provenance": resume_validation,
        }
        if resume_validation is not None:
            (run_dir / "resume-provenance-validation.json").write_text(
                json.dumps(resume_validation, indent=2) + chr(10),
                encoding="utf-8",
            )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    artifact_volume.commit()
    terminal_review_status = "PENDING_ACTUAL_MP4_REVIEW" if render else "NOT_RENDERED"
    print(
        json.dumps(
            {
                "event": "production_cycle_terminal",
                "execution_id": execution_id.lower(),
                "status": "PASS",
                "pipeline_status": manifest.get("status"),
                "review_status": terminal_review_status,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return {
        "status": "PASS",
        "execution_mode": execution_mode,
        "execution_id": execution_id.lower(),
        "deployed_git_sha": DEPLOYED_GIT_SHA,
        "deployment_identity": _deployment_identity_record(),
        "run_volume": "clipper-production-artifacts",
        "run_path": run_relative,
        "sources": source_items,
        "pipeline_status": manifest.get("status"),
        "eligible_quality_moments": int(
            (metadata.get("quality_yield") or {}).get("eligible_quality_moments", 0)
            if isinstance(metadata.get("quality_yield"), dict)
            else 0
        ),
        "rendered": len(manifest.get("rendered_clips") or []),
        "reviewable": len(manifest.get("submission_shortlist") or []),
        "review_status": "PENDING_ACTUAL_MP4_REVIEW" if render else "NOT_RENDERED",
        "editorial_acceptance_probe": editorial_probe_result,
        "producer_inventory": producer_inventory_sealed,
    }
