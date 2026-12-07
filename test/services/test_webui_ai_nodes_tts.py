import ast
import hashlib
import math
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.config import config
from app.services import ai_nodes_platform, ai_nodes_speech, voice
from app.services.task import _resolve_reusable_voice_preview


WEBUI = Path(__file__).parents[2] / "webui/Main.py"
SHERPA = ai_nodes_speech.SpeechProfile(
    "sherpa-melo-zh-v2", "sherpa-onnx", "MeloTTS", "melo-zh-cn-v1", "melo-zh-cn-v1",
    (("melo-zh-cn-v1", "Mandarin"),), False,
)
MINIMAX = ai_nodes_speech.SpeechProfile(
    "uca-minimax-speech-v2-canary", "minimax", "uca-minimax-speech-v2-canary", None, "shared-voice",
    (("shared-voice", "Shared voice"), ("female-chengshu", "Chengshu")), True,
)
EDGE = ai_nodes_speech.SpeechProfile(
    "edge-tts-v2", "edge", "Read Aloud", None, "shared-voice",
    (("shared-voice", "Shared voice"), ("en-US-JennyNeural", "Jenny")), True,
)
PROFILE_WIDGET = "ai_nodes_tts_profile_select_en"


@pytest.fixture
def speech_app(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setattr(config, "app", dict(config.app, video_source="pexels"))
    monkeypatch.setattr(config, "try_save_config", lambda: True)
    monkeypatch.setattr(ai_nodes_platform, "configured", lambda: True)
    monkeypatch.setattr(ai_nodes_platform, "get_client", object)
    monkeypatch.setattr(voice, "ai_nodes_tts_profile_id", lambda: SHERPA.profile_id)

    def launch(*, voice_name="", profiles=(SHERPA, MINIMAX, EDGE), language="en"):
        ui = {key: value for key, value in config.ui.items() if not key.startswith("ai_nodes_tts_")}
        ui.update(language=language, voice_mode="tts", tts_server="ai_nodes_platform", voice_name=voice_name)
        monkeypatch.setattr(config, "ui", ui)
        catalog = Mock(return_value=profiles)
        monkeypatch.setattr(ai_nodes_speech, "available_profiles", catalog)
        app = AppTest.from_file(str(WEBUI), default_timeout=60)
        app.session_state["ui_language"] = language
        return app, catalog, ui

    yield launch
    st.cache_data.clear()


def voice_widget(profile):
    return f"ai_nodes_tts_voice_{profile.profile_id}_en"


def test_ai_nodes_fixed_and_configurable_voices_are_remembered_per_model(speech_app):
    app, catalog, ui = speech_app()
    app.run()
    assert not app.exception
    assert app.selectbox(key=PROFILE_WIDGET).options == [
        "Sherpa-ONNX · MeloTTS", "MiniMax TTS · uca-minimax-speech-v2-canary", "Microsoft Edge · Read Aloud"
    ]
    sherpa_voice = app.selectbox(key=voice_widget(SHERPA))
    assert sherpa_voice.disabled and sherpa_voice.value == "melo-zh-cn-v1"

    app.selectbox(key=PROFILE_WIDGET).select(MINIMAX.profile_id).run()
    app.selectbox(key=voice_widget(MINIMAX)).select("female-chengshu").run()
    assert ui["voice_name"] == "ai-nodes:uca-minimax-speech-v2-canary:female-chengshu"
    assert "custom voice ID" in app.selectbox(key=voice_widget(MINIMAX)).help
    app.selectbox(key=PROFILE_WIDGET).select(EDGE.profile_id).run()
    assert app.selectbox(key=voice_widget(EDGE)).value == "shared-voice"
    app.selectbox(key=PROFILE_WIDGET).select(MINIMAX.profile_id).run()
    assert app.selectbox(key=voice_widget(MINIMAX)).value == "female-chengshu"
    assert not app.exception
    assert catalog.call_count == 1 and catalog.call_args.kwargs == {"timeout": (3, 5)}


def test_revoked_or_unreadable_speech_model_keeps_selection_and_blocks_jobs(speech_app):
    saved = "ai-nodes:uca-minimax-speech-v2-canary:my-custom-id"
    app, catalog, ui = speech_app(voice_name=saved)
    app.run()
    assert not app.exception
    assert app.selectbox(key=voice_widget(MINIMAX)).value == "my-custom-id"
    assert not app.button(key="generate_video_button").disabled

    st.cache_data.clear()
    catalog.side_effect = ai_nodes_platform.AINodesPlatformError("offline")
    app.run()
    assert not app.exception
    assert app.selectbox(key=PROFILE_WIDGET).value == MINIMAX.profile_id
    assert app.selectbox(key=voice_widget(MINIMAX)).value == "my-custom-id"
    assert app.button(key="generate_video_button").disabled
    assert not any(button.key == "play_voice_button" for button in app.button)

    catalog.side_effect = None
    catalog.return_value = (SHERPA,)
    app.run()
    assert app.selectbox(key=PROFILE_WIDGET).value == MINIMAX.profile_id
    assert app.button(key="generate_video_button").disabled
    assert ui["voice_name"] == saved
    app.selectbox(key=PROFILE_WIDGET).select(SHERPA.profile_id).run()
    assert not app.exception
    assert not app.button(key="generate_video_button").disabled


def test_speech_preset_and_history_restore_profile_and_legacy_voice(speech_app):
    app, _, _ = speech_app()
    app.session_state["settings_preset_payload"] = {"voice_name": "ai-nodes:edge-tts-v2:en-US-JennyNeural"}
    app.run()
    assert not app.exception
    assert app.selectbox(key="tts_server_select_en").value == "ai_nodes_platform"
    assert app.selectbox(key=PROFILE_WIDGET).value == EDGE.profile_id
    assert app.selectbox(key=voice_widget(EDGE)).value == "en-US-JennyNeural"

    app.session_state["task_restore_payload"] = {
        "task_id": "legacy-tts", "params": {"voice_name": "ai-nodes:melo-zh-cn-v1"},
    }
    app.run()
    assert not app.exception
    assert app.selectbox(key="tts_server_select_en").value == "ai_nodes_platform"
    assert app.selectbox(key=PROFILE_WIDGET).value == SHERPA.profile_id
    assert app.selectbox(key=voice_widget(SHERPA)).value == "melo-zh-cn-v1"


def test_same_voice_id_different_models_never_reuse_sample_or_full_preview(speech_app, monkeypatch):
    app, _, _ = speech_app(voice_name="ai-nodes:uca-minimax-speech-v2-canary:shared-voice")

    def fake_tts(**kwargs):
        Path(kwargs["voice_file"]).write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32)
        return object()

    synthesize = Mock(side_effect=fake_tts)
    monkeypatch.setattr(voice, "tts", synthesize)
    monkeypatch.setattr(voice, "get_audio_duration", lambda _: 2.0)
    app.session_state["video_script"] = "This is the script used for both voiceover models."
    app.run()
    for button_key in ("play_voice_button", "generate_full_voiceover_preview_button"):
        app.button(key=button_key).click().run()
        app.button(key=button_key).click().run()
    assert synthesize.call_count == 2
    assert {call.kwargs["voice_name"] for call in synthesize.call_args_list} == {
        "ai-nodes:uca-minimax-speech-v2-canary:shared-voice",
    }

    app.selectbox(key=PROFILE_WIDGET).select(EDGE.profile_id).run()
    assert not app.get("audio")
    app.button(key="generate_full_voiceover_preview_button").click().run()
    assert not app.exception
    assert synthesize.call_count == 3
    assert synthesize.call_args.kwargs["voice_name"] == "ai-nodes:edge-tts-v2:shared-voice"


@pytest.mark.parametrize(("voice_id", "ui_language", "preview_text"), [
    ("English_expressive_narrator", "zh", "This is an example text for testing speech synthesis"),
    ("male-qn-jingying", "en", "这是一段测试语音合成的示例文本"),
])
def test_minimax_presets_preview_in_their_language(speech_app, monkeypatch, voice_id, ui_language, preview_text):
    selected = ai_nodes_speech.format_voice_name(MINIMAX.profile_id, voice_id)
    app, _, _ = speech_app(voice_name=selected, language=ui_language)
    synthesize = Mock(return_value=None)
    monkeypatch.setattr(voice, "tts", synthesize)

    app.run().button(key="play_voice_button").click().run()

    assert not app.exception
    assert synthesize.call_args.kwargs["voice_name"] == selected
    assert synthesize.call_args.kwargs["text"] == preview_text


def test_model_fixed_speed_overrides_a_previous_models_rate(speech_app):
    fixed_speed = replace(EDGE, speed_range=None, default_speed=1.1)
    app, _, ui = speech_app(profiles=(SHERPA, fixed_speed))
    app.run()
    app.selectbox(key="voice_rate_select_en").select(1.3).run()
    app.selectbox(key=PROFILE_WIDGET).select(EDGE.profile_id).run()
    assert not app.exception
    speed = app.selectbox(key="voice_rate_select_en")
    assert speed.disabled and speed.value == 1.1
    assert ui["voice_rate"] == 1.1


def test_timeline_duration_and_worker_reject_preview_from_another_profile(monkeypatch, tmp_path):
    script = "The same script and voice ID use two distinct models."
    cached_voice = ai_nodes_speech.format_voice_name(MINIMAX.profile_id, "shared-voice")
    active_voice = ai_nodes_speech.format_voice_name(EDGE.profile_id, "shared-voice")
    audio = tmp_path / "preview.mp3"
    audio.write_bytes(b"test preview")
    preview = {
        "preview_type": "full", "content_digest": hashlib.sha256(script.encode()).hexdigest(),
        "tts_server": "ai_nodes_platform", "script": script, "voice_name": cached_voice, "voice_rate": 1.0,
        "voice_volume": 1.0, "duration": 2.0, "sub_maker": object(), "audio_file": str(audio),
    }
    timeline_helpers = {"_matching_full_voice_preview_duration", "_qualified_ai_nodes_tts_voice"}
    functions = [node for node in ast.parse(WEBUI.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in timeline_helpers]
    namespace = dict(
        hashlib=hashlib, math=math, config=config, ai_nodes_speech=ai_nodes_speech,
        st=SimpleNamespace(session_state={"voice_preview_audio": preview, "tts_server_select_en": "ai_nodes_platform"}),
        localized_widget_key=lambda key: f"{key}_en",
        _current_ai_nodes_tts_choice=lambda: (EDGE.profile_id, "shared-voice"),
    )
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(WEBUI), "exec"), namespace)
    assert namespace["_matching_full_voice_preview_duration"](script, 1.0) is None
    namespace["_current_ai_nodes_tts_choice"] = lambda: (MINIMAX.profile_id, "shared-voice")
    assert namespace["_matching_full_voice_preview_duration"](script, 1.0) == 2.0

    monkeypatch.setattr("app.services.task.utils.task_dir", lambda _: str(tmp_path))
    params = SimpleNamespace(voice_name=active_voice, voice_rate=1.0, voice_volume=1.0)
    assert _resolve_reusable_voice_preview("task", params, script, preview) is None
    params.voice_name = cached_voice
    assert _resolve_reusable_voice_preview("task", params, script, preview) == (str(audio), 2, preview["sub_maker"])
