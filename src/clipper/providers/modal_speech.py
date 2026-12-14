from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from ..canonical import CanonicalTimeline, canonical_timeline_from_word_payloads
from ..deployment_identity import require_matching_identity
from .base import InferenceUsage, ModelIdentity, ProviderResult
from .local import ProviderUnavailable
from .speech import apply_speaker_turns, apply_whisperx_alignment

LOGGER = logging.getLogger(__name__)
_AUDIO_SUFFIXES = {
    ".aac",
    ".flac",
    ".m4a",
    ".mka",
    ".mp3",
    ".ogg",
    ".opus",
    ".wav",
    ".wave",
}


class ModalMediaBridge:
    def __init__(self, volume_name: str = "clipper-media-cache") -> None:
        self.volume_name = volume_name
        self._uploaded: dict[tuple[str, str], str] = {}

    def _volume(self) -> Any:
        try:
            modal = importlib.import_module("modal")
        except ImportError as exc:
            raise ProviderUnavailable("install clipper[modal]") from exc
        return modal.Volume.from_name(self.volume_name, create_if_missing=False)

    @staticmethod
    def _mounted_modal_path(source: Path) -> str | None:
        """Return a shared Modal mount path when the source already lives on the media Volume."""
        normalized = source.as_posix()
        if normalized.startswith("/media/inputs/"):
            return normalized
        return None

    @staticmethod
    def _speech_source(source: Path, source_hash: str) -> Path:
        """Return a compact speech-only derivative for video inputs.

        Speech inference never needs the video stream. Uploading multi-gigabyte podcast
        masters through the local Modal client can exceed the Volume upload deadline, so
        video inputs are decoded once to 16 kHz mono PCM and cached beside the source.
        The derivative is keyed by the full source hash so it is safe to reuse across runs.
        """
        if source.suffix.lower() in _AUDIO_SUFFIXES:
            return source
        cache_dir = source.parent / ".speech-cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = cache_dir / f"{source_hash}.speech.wav"
        if target.is_file() and target.stat().st_size > 44:
            LOGGER.info(
                "reusing cached speech derivative %s (%d bytes)",
                target,
                target.stat().st_size,
            )
            return target

        temporary = cache_dir / f"{source_hash}.speech.tmp.wav"
        temporary.unlink(missing_ok=True)
        LOGGER.info(
            "extracting 16 kHz mono speech derivative from %s (%d bytes)",
            source,
            source.stat().st_size,
        )
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(source),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(temporary),
                ],
                check=True,
                timeout=1800,
            )
            if not temporary.is_file() or temporary.stat().st_size <= 44:
                raise RuntimeError("ffmpeg produced no usable speech derivative")
            temporary.replace(target)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        LOGGER.info(
            "speech derivative ready %s (%d bytes; %.1f%% of source)",
            target,
            target.stat().st_size,
            (target.stat().st_size / max(source.stat().st_size, 1)) * 100.0,
        )
        return target

    def ensure_uploaded(self, source: Path, source_hash: str) -> str:
        key = (str(source.resolve()), source_hash)
        cached = self._uploaded.get(key)
        if cached is not None:
            return cached

        mounted_path = self._mounted_modal_path(source)
        if mounted_path is not None:
            LOGGER.info("reusing source already mounted on Modal media volume: %s", mounted_path)
            self._uploaded[key] = mounted_path
            return mounted_path

        transfer_source = self._speech_source(source, source_hash)
        suffix = transfer_source.suffix.lower() or ".bin"
        is_derivative = transfer_source != source
        remote_volume_path = (
            f"/inputs/{source_hash}.speech{suffix}"
            if is_derivative
            else f"/inputs/{source_hash}{suffix}"
        )
        remote_mount_path = f"/media{remote_volume_path}"
        volume = self._volume()
        try:
            existing = list(volume.listdir(remote_volume_path))
        except Exception:
            existing = []
        if not existing:
            LOGGER.info(
                "uploading speech media to Modal volume %s: %s -> %s (%d bytes)",
                self.volume_name,
                transfer_source,
                remote_volume_path,
                transfer_source.stat().st_size,
            )
            with volume.batch_upload(force=True) as upload:
                upload.put_file(str(transfer_source), remote_volume_path)
            LOGGER.info("Modal speech media upload complete: %s", remote_volume_path)
        else:
            LOGGER.info("reusing Modal speech media %s", remote_volume_path)
        self._uploaded[key] = remote_mount_path
        return remote_mount_path


class _ModalSpeechBase:
    def __init__(
        self,
        *,
        app_name: str,
        function_name: str,
        identity: ModelIdentity,
        media_bridge: ModalMediaBridge,
    ) -> None:
        self.app_name = app_name
        self.function_name = function_name
        self.identity = identity
        self.media_bridge = media_bridge
        # FP-07: the deployment this provider was built for, read once, so a later
        # change to the process environment cannot re-point it.
        self._deployment_identity: dict[str, Any] | None = None

    def _authenticated_deployment_identity(self) -> dict[str, Any]:
        if self._deployment_identity is None:
            model_identity = os.getenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", "").strip()
            if not model_identity:
                raise RuntimeError(
                    "the speech provider has no authenticated model deployment identity"
                )
            record = json.loads(model_identity)
            if not isinstance(record, dict):
                raise RuntimeError("the authenticated model deployment identity is not a record")
            self._deployment_identity = record
        return self._deployment_identity

    def _require_answer_identity(self, response: Any, *, consumer: str) -> None:
        """FP-07/T8: the answer must come from the deployment this provider was built for."""
        require_matching_identity(
            response, self._authenticated_deployment_identity(), consumer=consumer
        )

    def _function(self) -> Any:
        try:
            modal = importlib.import_module("modal")
        except ImportError as exc:
            raise ProviderUnavailable("install clipper[modal]") from exc
        return modal.Function.from_name(self.app_name, self.function_name)

    @staticmethod
    def _request_context() -> dict[str, str]:
        context: dict[str, str] = {}
        execution_id = os.getenv("CLIPPER_EXECUTION_ID", "").strip()
        expected_git_sha = (
            os.getenv("CLIPPER_ACCEPTANCE_SHA", "").strip() or os.getenv("GITHUB_SHA", "").strip()
        )
        if execution_id:
            context["execution_id"] = execution_id
        if expected_git_sha:
            context["expected_git_sha"] = expected_git_sha.lower()
        model_identity = os.getenv("CLIPPER_MODEL_DEPLOYMENT_IDENTITY", "").strip()
        if model_identity:
            context["deployment_identity"] = model_identity
        return context

    def _resolved_identity(self, response: dict[str, Any]) -> ModelIdentity:
        raw = response.get("model")
        if not isinstance(raw, dict):
            return self.identity
        return ModelIdentity(
            str(raw.get("model_id") or self.identity.model_id),
            str(raw.get("revision") or self.identity.revision),
            self.identity.quantization,
            self.identity.inference_engine,
            self.identity.prompt_version,
            self.identity.schema_version,
        )

    def _validated_remote_identity(
        self,
        response: dict[str, Any],
        *,
        label: str,
    ) -> ModelIdentity:
        raw = response.get("model")
        if not isinstance(raw, dict):
            raise ValueError(f"Modal {label} provider returned no model identity")
        observed = {
            "model_id": str(raw.get("model_id") or ""),
            "revision": str(raw.get("revision") or ""),
            "quantization": str(raw.get("quantization") or ""),
        }
        expected = {
            "model_id": self.identity.model_id,
            "revision": self.identity.revision,
            "quantization": self.identity.quantization,
        }
        if observed != expected:
            raise ValueError(
                f"Modal {label} model identity mismatch: "
                f"expected={expected!r} observed={observed!r}"
            )
        return self.identity

    @staticmethod
    def _usage(response: dict[str, Any]) -> InferenceUsage:
        raw = response.get("usage")
        usage: dict[str, Any] = raw if isinstance(raw, dict) else {}
        return InferenceUsage(
            provider="modal",
            started_at=str(usage.get("started_at") or "unknown"),
            duration_seconds=float(usage.get("duration_seconds") or 0.0),
            gpu_type=str(usage["gpu_type"]) if usage.get("gpu_type") else None,
            gpu_seconds=float(usage.get("gpu_seconds") or 0.0),
            peak_vram_mb=(
                float(usage["peak_vram_mb"]) if usage.get("peak_vram_mb") is not None else None
            ),
            input_units=int(usage.get("input_units") or 0),
            output_units=int(usage.get("output_units") or 0),
            estimated_cost_usd=float(usage.get("estimated_cost_usd") or 0.0),
        )


class ModalTranscriptionProvider(_ModalSpeechBase):
    def transcribe(
        self, source: Path, *, video_id: str, source_hash: str
    ) -> ProviderResult[CanonicalTimeline]:
        remote_path = self.media_bridge.ensure_uploaded(source, source_hash)
        response = self._function().remote(
            {
                "source_path": remote_path,
                "video_id": video_id,
                "source_hash": source_hash,
                **self._request_context(),
            }
        )
        if not isinstance(response, dict) or not isinstance(response.get("words"), list):
            raise ValueError("Modal transcription provider returned an invalid response")
        self._require_answer_identity(response, consumer="transcription")
        words = [item for item in response["words"] if isinstance(item, dict)]
        timeline = canonical_timeline_from_word_payloads(
            video_id,
            source_hash,
            words,
            transcript_source="modal-faster-whisper-large-v3-turbo",
        )
        return ProviderResult(
            timeline,
            self._validated_remote_identity(response, label="transcription"),
            self._usage(response),
        )


class ModalAlignmentProvider(_ModalSpeechBase):
    def align(self, source: Path, timeline: CanonicalTimeline) -> ProviderResult[CanonicalTimeline]:
        remote_path = self.media_bridge.ensure_uploaded(source, timeline.source_hash)
        response = self._function().remote(
            {
                "source_path": remote_path,
                "timeline": timeline.to_dict(),
                **self._request_context(),
            }
        )
        raw_segments = response.get("segments") if isinstance(response, dict) else None
        if not isinstance(raw_segments, list):
            raise ValueError("Modal alignment provider returned an invalid response")
        self._require_answer_identity(response, consumer="alignment")
        segments = [item for item in raw_segments if isinstance(item, dict)]
        value = apply_whisperx_alignment(timeline, segments)
        return ProviderResult(
            value,
            self._validated_remote_identity(response, label="alignment"),
            self._usage(response),
        )


class ModalDiarizationProvider(_ModalSpeechBase):
    def diarize(
        self, source: Path, timeline: CanonicalTimeline
    ) -> ProviderResult[CanonicalTimeline]:
        remote_path = self.media_bridge.ensure_uploaded(source, timeline.source_hash)
        response = self._function().remote({"source_path": remote_path, **self._request_context()})
        if isinstance(response, dict) and isinstance(response.get("error"), dict):
            error = response["error"]
            raise RuntimeError(
                f"Modal diarization failed: {error.get('type', 'RemoteError')}: "
                f"{error.get('message', 'unknown remote error')}"
            )
        raw_turns = response.get("turns") if isinstance(response, dict) else None
        if not isinstance(raw_turns, list):
            raise ValueError("Modal diarization provider returned an invalid response")
        self._require_answer_identity(response, consumer="diarization")
        turns: list[tuple[float, float, str]] = []
        for raw in raw_turns:
            if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                raise ValueError("Modal diarization turn is invalid")
            turns.append((float(raw[0]), float(raw[1]), str(raw[2])))
        value = apply_speaker_turns(timeline, turns)
        return ProviderResult(
            value,
            self._validated_remote_identity(response, label="diarization"),
            self._usage(response),
        )
