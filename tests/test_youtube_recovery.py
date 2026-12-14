from __future__ import annotations

import io
import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from clipper.models import VideoCandidate
from clipper.youtube import (
    DiscoveryRequest,
    YouTubeClient,
    YouTubeError,
    _is_http_403,
    _json_object,
    _object,
    _object_list,
    _retry_player_clients,
    _run,
)


def _format_payload(*, include_4k: bool = True) -> dict[str, object]:
    formats: list[dict[str, object]] = []
    if include_4k:
        formats.extend(
            [
                {
                    "format_id": "313",
                    "height": 2160,
                    "width": 3840,
                    "fps": 60,
                    "vcodec": "vp9",
                    "acodec": "none",
                    "ext": "webm",
                    "tbr": 10000,
                },
                {
                    "format_id": "401",
                    "height": 2160,
                    "width": 3840,
                    "fps": 30,
                    "vcodec": "av01",
                    "acodec": "none",
                    "ext": "mp4",
                    "tbr": 4500,
                },
            ]
        )
    formats.append(
        {
            "format_id": "137",
            "height": 1080,
            "width": 1920,
            "fps": 30,
            "vcodec": "avc1",
            "acodec": "none",
            "ext": "mp4",
            "tbr": 1900,
        }
    )
    return {
        "id": "v1",
        "channel_id": "UC1",
        "webpage_url": "https://www.youtube.com/watch?v=v1",
        "formats": formats,
    }


def test_youtube_helper_edge_cases(monkeypatch) -> None:
    with pytest.raises(YouTubeError, match="expected a JSON object"):
        _json_object("[]")
    assert _object_list(None) == []
    assert _object(None) == {}
    assert _is_http_403(YouTubeError("HTTP Error 403: Forbidden"))
    assert _is_http_403(YouTubeError("403 Forbidden"))
    assert not _is_http_403(YouTubeError("HTTP Error 500"))

    monkeypatch.setenv("CLIPPER_YTDLP_RETRY_CLIENTS", "android_vr, web_embedded")
    assert _retry_player_clients() == ("android_vr", "web_embedded")
    monkeypatch.setenv("CLIPPER_YTDLP_RETRY_CLIENTS", "")
    assert _retry_player_clients() == ("android_vr", "web_embedded")


def test_visible_run_timeout_kills_process() -> None:
    class Process:
        stdout = io.BytesIO(b"")
        killed = False

        def wait(self, timeout):
            raise subprocess.TimeoutExpired(["yt-dlp"], timeout)

        def kill(self):
            self.killed = True

    process = Process()
    with (
        patch("clipper.youtube.subprocess.Popen", return_value=process),
        pytest.raises(YouTubeError, match="timed out after 1s"),
    ):
        _run(["yt-dlp"], visible=True, timeout=1)
    assert process.killed is True


def test_visible_run_flushes_incomplete_utf8_tail(capsys) -> None:
    class Process:
        stdout = io.BytesIO(b"\xe2\x82")

        def wait(self, timeout):
            assert timeout == 900
            return 0

        def kill(self):
            return None

    with patch("clipper.youtube.subprocess.Popen", return_value=Process()):
        result = _run(["yt-dlp"], visible=True)
    assert result.returncode == 0
    assert "\ufffd" in capsys.readouterr().err


def test_direct_video_discovery_uses_metadata_path() -> None:
    request = DiscoveryRequest(video_ids=("v1",), limit=1)
    payload = {
        "id": "v1",
        "title": "Allowed",
        "channel_id": "UC1",
        "channel": "Channel",
        "webpage_url": "https://www.youtube.com/watch?v=v1",
        "duration": 42,
    }
    client = YouTubeClient(None)
    with (
        patch("clipper.youtube.shutil.which", return_value="yt-dlp"),
        patch("clipper.youtube._run", return_value=Mock(stdout=json.dumps(payload))) as run,
    ):
        videos = client.discover(request)
    assert [video.video_id for video in videos] == ["v1"]
    assert "https://www.youtube.com/watch?v=v1" in run.call_args.args[0]


def test_api_discovery_forwards_published_after() -> None:
    request = DiscoveryRequest(
        query="neutral",
        channel_ids=("UC1",),
        published_after="2026-01-01T00:00:00Z",
        limit=1,
    )
    client = YouTubeClient("key")
    with patch.object(
        client,
        "_api_get",
        side_effect=[{"items": []}],
    ) as api_get:
        assert client.discover(request) == []
    search_params = api_get.call_args_list[0].args[1]
    assert search_params["publishedAfter"] == "2026-01-01T00:00:00Z"


def test_private_api_requires_key_and_format_selector_handles_muxed() -> None:
    client = YouTubeClient(None)
    with pytest.raises(YouTubeError, match="API key is required"):
        client._api_get("search", {})
    assert client._format_selector({"format_id": "22", "audio_codec": "aac"}) == "22"
    assert client._format_selector({"format_id": "313", "audio_codec": "none"}).startswith(
        "313+bestaudio"
    )
    assert client._extractor_args(None) == []
    assert client._extractor_args("android_vr") == [
        "--extractor-args",
        "youtube:player_client=android_vr",
    ]


def test_format_selection_ignores_non_video_formats() -> None:
    payload = _format_payload()
    formats = payload["formats"]
    assert isinstance(formats, list)
    formats.insert(0, {"format_id": "audio", "height": 0, "vcodec": "none"})
    selected, _ = YouTubeClient._select_video_format(payload, None)
    assert selected["height"] == 2160


def test_non_403_download_failure_does_not_enter_recovery(tmp_path: Path) -> None:
    client = YouTubeClient(None)
    video = VideoCandidate("v1", "T", "UC1", "C", "https://www.youtube.com/watch?v=v1")
    calls: list[list[str]] = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        if "--dump-single-json" in command:
            return Mock(stdout=json.dumps(_format_payload()))
        raise YouTubeError("HTTP Error 500: upstream failure")

    with (
        patch("clipper.youtube._run", side_effect=fake_run),
        pytest.raises(YouTubeError, match="HTTP Error 500"),
    ):
        client.download_media(video, tmp_path)
    assert len([call for call in calls if "--dump-single-json" in call]) == 1
    assert all("--extractor-args" not in call for call in calls)


def test_403_exhaustion_records_refresh_and_quality_lock(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLIPPER_YTDLP_RETRY_CLIENTS", "android_vr,web_embedded")
    client = YouTubeClient(None)
    video = VideoCandidate("v1", "T", "UC1", "C", "https://www.youtube.com/watch?v=v1")
    calls: list[list[str]] = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        is_metadata = "--dump-single-json" in command
        client_arg = next(
            (item for item in command if item.startswith("youtube:player_client=")), None
        )
        if is_metadata and client_arg is None:
            return Mock(stdout=json.dumps(_format_payload()))
        if is_metadata and client_arg == "youtube:player_client=android_vr":
            raise YouTubeError("android metadata refresh failed")
        if is_metadata and client_arg == "youtube:player_client=web_embedded":
            return Mock(stdout=json.dumps(_format_payload(include_4k=False)))
        raise YouTubeError("ERROR: unable to download video data: HTTP Error 403: Forbidden")

    with (
        patch("clipper.youtube._run", side_effect=fake_run),
        pytest.raises(YouTubeError, match="quality remained locked to 3840x2160") as captured,
    ):
        client.download_media(video, tmp_path)

    assert "android metadata refresh failed" in str(captured.value.__cause__)
    assert any("youtube:player_client=android_vr" in call for call in calls)
    assert any("youtube:player_client=web_embedded" in call for call in calls)


def test_403_retry_candidates_remain_exact_resolution() -> None:
    client = YouTubeClient(None)
    selected = {
        "format_id": "313",
        "height": 2160,
        "width": 3840,
        "fps": 60.0,
        "bitrate_kbps": 10000.0,
    }
    available = [
        selected,
        {
            "format_id": "401",
            "height": 2160,
            "width": 3840,
            "fps": 30.0,
            "bitrate_kbps": 4500.0,
        },
        {
            "format_id": "137",
            "height": 1080,
            "width": 1920,
            "fps": 30.0,
            "bitrate_kbps": 1900.0,
        },
    ]
    assert [item["format_id"] for item in client._same_quality_formats(available, selected)] == [
        "313",
        "401",
    ]


def _media_payload(**overrides) -> dict:
    payload = {
        "id": "v1",
        "channel_id": "UC1",
        "webpage_url": "https://www.youtube.com/watch?v=v1",
        "duration": 30,
        "formats": [
            {
                "format_id": "401",
                "height": 2160,
                "width": 3840,
                "fps": 24,
                "vcodec": "av01",
                "acodec": "none",
                "ext": "mp4",
                "tbr": 4500,
            }
        ],
    }
    payload.update(overrides)
    return payload


def test_media_labelled_with_metadata_from_a_later_extraction_is_rejected(
    tmp_path: Path,
) -> None:
    """FP-44: the label comes from the download, not from a separate extraction."""
    client = YouTubeClient(None)
    video = VideoCandidate("v1", "T", "UC1", "C", "https://www.youtube.com/watch?v=v1")
    media = tmp_path / "v1.mkv"

    def fake_run(command, **_kwargs):
        if "--dump-single-json" in command:
            return Mock(stdout=json.dumps(_media_payload()))
        media.write_bytes(b"video")
        media.with_suffix(".info.json").write_text(
            json.dumps(_media_payload(id="other-video")), encoding="utf-8"
        )
        return Mock(stdout="")

    with (
        patch("clipper.youtube._run", side_effect=fake_run),
        pytest.raises(YouTubeError),
    ):
        client.download_media(video, tmp_path)
    assert not media.with_suffix(".source.json").is_file()


def test_the_403_recovery_path_labels_from_its_own_download(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLIPPER_YTDLP_RETRY_CLIENTS", "android_vr")
    client = YouTubeClient(None)
    video = VideoCandidate("v1", "T", "UC1", "C", "https://www.youtube.com/watch?v=v1")
    media = tmp_path / "v1.mkv"

    def fake_run(command, **_kwargs):
        if "--dump-single-json" in command:
            return Mock(stdout=json.dumps(_media_payload()))
        if not any(item.startswith("youtube:player_client=") for item in command):
            raise YouTubeError("ERROR: unable to download video data: HTTP Error 403: Forbidden")
        media.write_bytes(b"video")
        media.with_suffix(".info.json").write_text(
            json.dumps(_media_payload(channel_id="UC2")), encoding="utf-8"
        )
        return Mock(stdout="")

    with (
        patch("clipper.youtube._run", side_effect=fake_run),
        pytest.raises(YouTubeError),
    ):
        client.download_media(video, tmp_path)
    assert not media.with_suffix(".source.json").is_file()


def test_the_recorded_identity_is_the_media_it_stores(tmp_path: Path) -> None:
    client = YouTubeClient(None)
    video = VideoCandidate("v1", "T", "UC1", "C", "https://www.youtube.com/watch?v=v1")
    media = tmp_path / "v1.mkv"
    payload = _media_payload()

    def fake_run(command, **_kwargs):
        if "--dump-single-json" in command:
            return Mock(stdout=json.dumps(payload))
        media.write_bytes(b"video")
        media.with_suffix(".info.json").write_text(json.dumps(payload), encoding="utf-8")
        return Mock(stdout="")

    with patch("clipper.youtube._run", side_effect=fake_run):
        assert client.download_media(video, tmp_path) == media

    evidence = json.loads(media.with_suffix(".source.json").read_text())
    assert evidence["sha256"] == hashlib.sha256(media.read_bytes()).hexdigest()
    assert evidence["canonical_identity"]["video_id"] == "v1"


def test_a_stale_info_file_is_not_taken_for_the_current_download(tmp_path: Path) -> None:
    """FP-44: metadata from an earlier attempt cannot label a resumed download."""
    client = YouTubeClient(None)
    video = VideoCandidate("v1", "T", "UC1", "C", "https://www.youtube.com/watch?v=v1")
    media = tmp_path / "v1.mkv"
    media.with_suffix(".info.json").write_text(json.dumps(_media_payload()), encoding="utf-8")

    def fake_run(command, **_kwargs):
        if "--dump-single-json" in command:
            return Mock(stdout=json.dumps(_media_payload()))
        media.write_bytes(b"video")
        return Mock(stdout="")

    with (
        patch("clipper.youtube._run", side_effect=fake_run),
        pytest.raises(YouTubeError, match="no identity evidence"),
    ):
        client.download_media(video, tmp_path)


def test_cached_media_is_judged_by_its_stored_evidence_not_a_fresh_extraction(
    tmp_path: Path,
) -> None:
    client = YouTubeClient(None)
    video = VideoCandidate("v1", "T", "UC1", "C", "https://www.youtube.com/watch?v=v1")
    media = tmp_path / "v1.mkv"
    media.write_bytes(b"cached")
    media.with_suffix(".source.json").write_text(
        json.dumps(
            {
                "canonical_identity": {
                    "video_id": "v1",
                    "channel_id": "UC1",
                    "webpage_url": "https://www.youtube.com/watch?v=v1",
                },
                "sha256": hashlib.sha256(b"a different master").hexdigest(),
            }
        ),
        encoding="utf-8",
    )

    with (
        patch("clipper.youtube.YouTubeClient._video_info") as video_info,
        pytest.raises(YouTubeError, match="does not match identity evidence"),
    ):
        client.download_media(video, tmp_path)
    video_info.assert_not_called()
