import hashlib
import json
from unittest.mock import patch

import pytest
from requests import Response

from app.services.ai_nodes_platform import AINodesClient, AINodesPlatformError


def _response(value, status=200):
    response = Response()
    response.status_code = status
    response.headers["Content-Type"] = "application/json"
    response._content = json.dumps(value).encode()
    response._content_consumed = True
    return response


def test_wav_upload_uses_platform_mime_regardless_of_system_mapping(tmp_path):
    audio = tmp_path / "narration.WAV"
    audio.write_bytes(b"test audio bytes")
    asset = {
        "id": "test-asset",
        "status": "ready",
        "bytes": audio.stat().st_size,
        "sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
    }
    client = AINodesClient("https://platform.example", "test-key", "test-app")
    with (
        patch("app.services.ai_nodes_platform.mimetypes.guess_type", return_value=("audio/x-wav", None)),
        patch("app.services.ai_nodes_platform.requests.request", side_effect=[
            _response({"asset": {"id": asset["id"]}}, 201),
            _response({"asset": asset}),
        ]) as request,
    ):
        assert client.upload_asset(audio) == asset["id"]
    assert request.call_args_list[0].kwargs["json"]["mime"] == "audio/wav"
    assert request.call_args_list[1].kwargs["headers"]["Content-Type"] == "audio/wav"


def test_request_does_not_follow_credential_redirect():
    client = AINodesClient("https://platform.example", "test-key", "test-app")
    redirected = _response({}, 307)
    redirected.headers["Location"] = "https://untrusted.example/"
    with patch("app.services.ai_nodes_platform.requests.request", return_value=redirected) as request:
        with pytest.raises(AINodesPlatformError) as exc_info:
            client.json_request("GET", "/v1/models")
    assert exc_info.value.status == 307
    assert request.call_count == 1
    assert request.call_args.kwargs["allow_redirects"] is False


def test_sync_speech_uses_platform_archive_headers_and_preserves_error_call_id():
    client = AINodesClient("https://platform.example", "test-key", "test-app")
    success = _response({})
    success.headers.update({"X-Platform-Call-Id": "call-1", "X-Platform-Asset-Id": "asset-1"})
    unknown = _response({"error": {
        "code": "model_result_unknown", "call_id": "call-2", "retry_action": "observe_original",
    }}, 502)
    payload = {"model": "tts", "input": "Hello.", "voice": "speech-voice", "response_format": "mp3"}
    with patch("app.services.ai_nodes_platform.requests.request", side_effect=[success, unknown]) as request:
        assert client.submit_speech(payload) == ("call-1", "asset-1")
        with pytest.raises(AINodesPlatformError) as exc_info:
            client.submit_speech(payload)
    assert exc_info.value.call_id == "call-2"
    assert exc_info.value.retry_action == "observe_original"
    assert request.call_args.args == ("POST", "https://platform.example/v1/audio/speech")
    assert request.call_args.kwargs["json"] == payload
