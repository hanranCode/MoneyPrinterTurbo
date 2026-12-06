import hashlib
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
