from pathlib import Path
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.config import config
from app.models.ai_nodes_video import AINodesVideoModel
from app.services import ai_nodes_longform, ai_nodes_platform, voice


WEBUI = Path(__file__).parents[2] / "webui/Main.py"


@pytest.fixture
def video_app(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setattr(config, "app", dict(config.app, video_source="ai_nodes_video"))
    monkeypatch.setattr(config, "try_save_config", lambda: True)
    monkeypatch.setattr(ai_nodes_platform, "configured", lambda: True)
    monkeypatch.setattr(ai_nodes_platform, "get_client", object)
    monkeypatch.setattr(voice, "get_all_azure_voices", lambda *_a, **_kw: ["en-US-JennyNeural-Female"])

    def launch(*, saved_model=None):
        ui = {**config.ui, "language": "en", "video_aspect_ai_nodes_video": "9:16"}
        ui.pop("ai_nodes_video_model", None)
        if saved_model is not None:
            ui["ai_nodes_video_model"] = saved_model.value
        monkeypatch.setattr(config, "ui", ui)
        catalog = Mock(return_value=tuple(AINodesVideoModel))
        monkeypatch.setattr(ai_nodes_longform, "available_video_models", catalog)
        app = AppTest.from_file(str(WEBUI), default_timeout=60)
        app.session_state["ui_language"] = "en"
        return app, catalog, ui

    yield launch
    st.cache_data.clear()


def test_hyperflow_forces_landscape_and_minimax_remembers_its_own_ratio(video_app):
    app, catalog, ui = video_app()
    app.run()
    assert not app.exception
    model = "ai_nodes_video_model_select_en"
    assert app.selectbox(key=model).options == ["MiniMax H3 FP8", "HyperFlow H3", "HyperFlow H3 Flash"]
    ratio = "video_aspect_for_ai_nodes_video_en"
    assert app.selectbox(key=ratio).value == "9:16"
    assert "Square 1:1" in app.selectbox(key=ratio).options
    app.selectbox(key=ratio).select("1:1").run()

    for selection in (AINodesVideoModel.HYPERFLOW_H3, AINodesVideoModel.HYPERFLOW_H3_FLASH):
        app.selectbox(key=model).select(selection.value).run()
        assert not app.exception
        assert app.selectbox(key=model).value == selection.value
        assert app.selectbox(key="video_aspect_for_ai_nodes_video_hyperflow_en").value == "16:9"
        assert ui["ai_nodes_video_model"] == selection.value

    app.selectbox(key=model).select(AINodesVideoModel.MINIMAX_H3.value).run()
    assert not app.exception
    assert app.selectbox(key=ratio).value == "1:1"
    assert not app.button(key="generate_video_button").disabled
    assert catalog.call_count == 1


def test_unavailable_selection_is_kept_and_blocks_generation_until_replaced(video_app):
    saved = AINodesVideoModel.HYPERFLOW_H3_FLASH
    app, catalog, ui = video_app(saved_model=saved)
    app.run()
    model = "ai_nodes_video_model_select_en"
    assert not app.exception
    assert catalog.call_args.kwargs == {"timeout": (3, 5)}
    assert not app.button(key="generate_video_button").disabled

    st.cache_data.clear()
    catalog.side_effect = ai_nodes_platform.AINodesPlatformError("connection_error")
    app.run()
    assert not app.exception
    assert app.selectbox(key=model).value == saved.value
    assert app.button(key="generate_video_button").disabled

    catalog.side_effect = None
    catalog.return_value = (AINodesVideoModel.MINIMAX_H3,)
    app.run()
    assert not app.exception
    assert app.selectbox(key=model).value == saved.value
    assert app.button(key="generate_video_button").disabled
    assert ui["ai_nodes_video_model"] == saved.value

    app.selectbox(key=model).select(AINodesVideoModel.MINIMAX_H3.value).run()
    assert not app.exception
    assert not app.button(key="generate_video_button").disabled
    assert ui["ai_nodes_video_model"] == AINodesVideoModel.MINIMAX_H3.value


def test_settings_presets_restore_video_model_and_default_olds_to_minimax(video_app):
    app, _, _ = video_app()
    app.session_state["settings_preset_payload"] = {
        "video_source": "ai_nodes_video",
        "video_aspect": "16:9",
        "ai_nodes_video_model": AINodesVideoModel.HYPERFLOW_H3_FLASH.value,
    }
    app.run()
    assert not app.exception
    model = "ai_nodes_video_model_select_en"
    assert app.selectbox(key=model).value == AINodesVideoModel.HYPERFLOW_H3_FLASH.value

    app.session_state["settings_preset_payload"] = {
        "video_source": "ai_nodes_video",
        "video_aspect": "9:16",
    }
    app.run()
    assert not app.exception
    assert app.selectbox(key=model).value == AINodesVideoModel.MINIMAX_H3.value
    assert app.selectbox(key="video_aspect_for_ai_nodes_video_en").value == "9:16"
