import hashlib
import io
import json
import shutil
import subprocess
import wave
from unittest.mock import Mock

import pytest

from app.services import ai_nodes_platform, ai_nodes_tasks, llm, subtitle, voice


def test_chat_uses_openai_contract_and_applies_model_override(monkeypatch):
    client = Mock()
    client.json_request.return_value = {"choices": [{"message": {"content": "  OK  "}}]}
    monkeypatch.setattr(ai_nodes_platform, "get_client", lambda: client)
    monkeypatch.setenv("AI_NODES_LLM_MODEL", "platform-model")

    response = llm._generate_response(
        "Say OK", {"llm_provider": "ai_nodes_platform"}, request_timeout=30,
    )

    assert response == "OK"
    client.json_request.assert_called_once_with(
        "POST", "/v1/chat/completions", timeout=30,
        payload={
            "model": "platform-model",
            "messages": [{"role": "user", "content": "Say OK"}],
            "stream": False,
        },
    )


def test_script_generation_does_not_replay_ambiguous_chat_post(monkeypatch):
    client = Mock()
    client.json_request.side_effect = ai_nodes_platform.AINodesPlatformError(
        "Response was interrupted.", code="connection_error",
    )
    monkeypatch.setattr(ai_nodes_platform, "get_client", lambda: client)

    assert llm.generate_script("Sunrise", app_config={"llm_provider": "ai_nodes_platform"}) == ""
    client.json_request.assert_called_once()


def test_platform_voice_sends_narration_and_publishes_validated_audio(tmp_path, monkeypatch):
    output = tmp_path / "voice.mp3"
    receipt = tmp_path / "speech-receipt.json"
    client, task = object(), {"id": "speech-task"}
    monkeypatch.setenv("AI_NODES_TTS_PROFILE", "scoped-speech")
    monkeypatch.setattr(ai_nodes_platform, "get_client", lambda: client)
    run = Mock(return_value=task)
    monkeypatch.setattr(ai_nodes_tasks, "run_capability", run)

    def download(connection, result, key, path, *, max_bytes):
        assert (connection, result, key) == (client, task, "primary")
        assert max_bytes == 50_000_000
        path.write_bytes(b"audio")

    publish = Mock(return_value=1.2)
    monkeypatch.setattr(ai_nodes_tasks, "download_artifact", download)
    monkeypatch.setattr(voice, "_write_validated_minimax_audio", publish)

    assert voice.tts(
        "Hello world.", "ai-nodes:female-chengshu", 1.25, str(output),
        ai_nodes_receipt_path=str(receipt),
    ) is not None
    run.assert_called_once_with(
        client, "speech.tts.v2", profile_id="scoped-speech",
        inputs={"text": {"text": "Hello world."}},
        parameters={"voice": "female-chengshu", "speed": 1.25},
        receipt_path=str(receipt),
    )
    publish.assert_called_once_with(b"audio", str(output))
    assert not voice.is_azure_v1_voice("ai-nodes:female-chengshu")


@pytest.fixture
def sherpa_wav():
    """A tenth of a second of local PCM in the Sherpa profile's container."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("native FFmpeg and FFprobe are required for the audio contract")
    sample = io.BytesIO()
    with wave.open(sample, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(44_100)
        output.writeframes(b"\0\0" * 4410)
    return sample.getvalue()


def _probe_mp3(path):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=codec_name:format=duration", "-of", "json", str(path),
    ]))
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
        "-map", "0:a:0", "-f", "null", "-",
    ], check=True)
    assert probe["streams"][0]["codec_name"] == "mp3"
    return float(probe["format"]["duration"])


def test_sherpa_fixed_voice_rejects_a_different_voice_before_request(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_NODES_TTS_PROFILE", "sherpa-melo-zh-v2")
    get_client = Mock()
    monkeypatch.setattr(ai_nodes_platform, "get_client", get_client)

    assert voice.tts("你好。", "ai-nodes:female-chengshu", 1.0, str(tmp_path / "audio.mp3")) is None
    get_client.assert_not_called()


def test_sherpa_fixed_voice_does_not_send_voice_and_publishes_mp3(
    tmp_path, monkeypatch, sherpa_wav,
):
    output = tmp_path / "voice.mp3"
    receipt = str(tmp_path / "speech-receipt.json")
    client, task = object(), {"id": "sherpa-speech"}
    monkeypatch.setenv("AI_NODES_TTS_PROFILE", "sherpa-melo-zh-v2")
    monkeypatch.setattr(ai_nodes_platform, "get_client", lambda: client)
    run = Mock(return_value=task)
    monkeypatch.setattr(ai_nodes_tasks, "run_capability", run)

    def download(connection, result, key, path, *, max_bytes):
        assert (connection, result, key) == (client, task, "primary")
        path.write_bytes(sherpa_wav)

    monkeypatch.setattr(ai_nodes_tasks, "download_artifact", download)

    assert voice.tts(
        "你好，欢迎收听。", "ai-nodes:melo-zh-cn-v1", 1.2, str(output),
        ai_nodes_receipt_path=receipt,
    ) is not None
    run.assert_called_once_with(
        client, "speech.tts.v2", profile_id="sherpa-melo-zh-v2",
        inputs={"text": {"text": "你好，欢迎收听。"}}, parameters={"speed": 1.2},
        receipt_path=receipt,
    )
    assert _probe_mp3(output) == pytest.approx(0.1, abs=0.04)


def test_sherpa_long_text_keeps_order_and_per_chunk_receipts(tmp_path, monkeypatch, sherpa_wav):
    output = tmp_path / "voice.mp3"
    receipt = tmp_path / "speech-receipt.json"
    monkeypatch.setenv("AI_NODES_TTS_PROFILE", "sherpa-melo-zh-v2")
    monkeypatch.setattr(ai_nodes_platform, "get_client", lambda: object())
    results = [{"id": f"sherpa-part-{part}"} for part in range(1, 4)]
    run = Mock(side_effect=results)
    monkeypatch.setattr(ai_nodes_tasks, "run_capability", run)
    consumed = []

    def download(connection, result, key, path, *, max_bytes):
        assert key == "primary"
        consumed.append(result["id"])
        path.write_bytes(sherpa_wav)

    monkeypatch.setattr(ai_nodes_tasks, "download_artifact", download)
    expected_chunks = ["甲" * 239 + "。", "乙" * 239 + "。", "丙句。"]

    assert voice.tts(
        "".join(expected_chunks), "ai-nodes:melo-zh-cn-v1", 1.0, str(output),
        ai_nodes_receipt_path=str(receipt),
    ) is not None
    calls = [invocation.kwargs for invocation in run.call_args_list]
    chunks = [call["inputs"]["text"]["text"] for call in calls]
    assert chunks == expected_chunks
    assert all(0 < len(chunk) <= 240 for chunk in chunks)
    assert all(call["parameters"] == {} for call in calls)
    assert [str(call["receipt_path"]) for call in calls] == [
        str(receipt), str(tmp_path / "speech-receipt.part-002.json"),
        str(tmp_path / "speech-receipt.part-003.json"),
    ]
    assert consumed == [task["id"] for task in results]
    assert _probe_mp3(output) == pytest.approx(0.3, abs=0.04)


def test_asr_checks_timestamp_contract_before_uploading_audio(tmp_path, monkeypatch):
    client = Mock()
    monkeypatch.setattr(ai_nodes_platform, "get_client", lambda: client)
    monkeypatch.setattr(ai_nodes_tasks, "select_profile", lambda *_: {"parameters": ["language"]})

    with pytest.raises(ValueError, match="does not provide timed subtitles"):
        subtitle.create_ai_nodes_subtitle(tmp_path / "audio.mp3", tmp_path / "result.srt")
    client.upload_asset.assert_not_called()


@pytest.mark.parametrize("valid", [True, False])
def test_asr_only_publishes_valid_platform_srt(tmp_path, monkeypatch, valid):
    client = Mock()
    client.upload_asset.return_value = "source-asset"
    monkeypatch.setenv("AI_NODES_ASR_PROFILE", "scoped-asr")
    monkeypatch.setattr(ai_nodes_platform, "get_client", lambda: client)
    monkeypatch.setattr(
        ai_nodes_tasks, "select_profile",
        lambda *_: {"parameters": ["language", "include_timestamps"]},
    )
    task = {"id": "asr-task"}
    run = Mock(return_value=task)
    monkeypatch.setattr(ai_nodes_tasks, "run_capability", run)
    cue = "1\n00:00:00,125 --> 00:00:00,900\nActual timing\n"

    def download(connection, result, key, path, *, max_bytes):
        assert (connection, result, key) == (client, task, "subtitles_srt")
        assert max_bytes == 1_000_000
        with open(path, "w", encoding="utf-8") as output:
            output.write(cue if valid else "untimed transcript")

    monkeypatch.setattr(ai_nodes_tasks, "download_artifact", download)
    audio_path, output_path = tmp_path / "audio.mp3", tmp_path / "result.srt"
    output_path.write_text("old captions", encoding="utf-8")

    if valid:
        assert subtitle.create_ai_nodes_subtitle(audio_path, output_path) == output_path
        assert output_path.read_text(encoding="utf-8") == cue
    else:
        with pytest.raises(ValueError, match="did not return usable timed subtitle cues"):
            subtitle.create_ai_nodes_subtitle(audio_path, output_path)
        assert output_path.read_text(encoding="utf-8") == "old captions"
    client.upload_asset.assert_called_once_with(audio_path)
    run.assert_called_once_with(
        client, "speech.asr.v2", profile_id="scoped-asr",
        inputs={"audio": {"asset_id": "source-asset"}},
        parameters={"language": "auto", "include_timestamps": True},
        receipt_path=None,
    )


def test_asr_recovers_verified_audio_without_another_upload(tmp_path, monkeypatch):
    source = tmp_path / "audio.wav"
    source.write_bytes(b"original-audio")
    receipt = tmp_path / "asr.json"
    client = Mock()
    client.upload_asset.side_effect = lambda _source, *, on_reserved: on_reserved("audio-id")
    client.get_asset.return_value = {
        "id": "audio-id", "status": "ready", "bytes": len(source.read_bytes()),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    profile = Mock(return_value={"parameters": ["include_timestamps"]})
    monkeypatch.setattr(ai_nodes_tasks, "select_profile", profile)

    for _ in range(2):
        assert subtitle._ai_nodes_asr_input(client, source, "local-asr-v2", receipt) == (
            "audio-id", {"include_timestamps": True},
        )
    client.upload_asset.assert_called_once()
    profile.assert_called_once()
    assert not receipt.with_suffix(".input.json").stat().st_mode & 0o077

    source.write_bytes(b"different-audio")
    with pytest.raises(ValueError, match="does not match"):
        subtitle._ai_nodes_asr_input(client, source, "local-asr-v2", receipt)
    client.upload_asset.assert_called_once()


def test_asr_interrupted_upload_preserves_original_asset_id(tmp_path, monkeypatch):
    source = tmp_path / "audio.wav"
    source.write_bytes(b"audio")
    receipt = tmp_path / "asr.json"
    client = Mock()
    client.get_asset.return_value = {"id": "known-audio", "status": "pending"}
    monkeypatch.setattr(
        ai_nodes_tasks, "select_profile", lambda *_: {"parameters": ["include_timestamps"]}
    )

    def upload(_source, *, on_reserved):
        on_reserved("known-audio")
        raise ai_nodes_platform.AINodesPlatformError("Upload response was interrupted.")

    client.upload_asset.side_effect = upload
    with pytest.raises(RuntimeError, match="known-audio"):
        subtitle._ai_nodes_asr_input(client, source, "local-asr-v2", receipt)
    with pytest.raises(RuntimeError, match="known-audio"):
        subtitle._ai_nodes_asr_input(client, source, "local-asr-v2", receipt)
    client.upload_asset.assert_called_once()
    client.get_asset.assert_called_once_with("known-audio")
