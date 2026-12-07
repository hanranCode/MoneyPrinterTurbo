"""Discover AI Nodes speech models and resume archived synthesis."""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from app.services import ai_nodes_tasks
from app.services.ai_nodes_platform import AINodesPlatformError


CAPABILITY = "speech.tts.v2"
VOICE_PREFIX = "ai-nodes:"
MINIMAX_GATEWAY_MODEL = "uca-minimax-speech-v2-canary"
_PROFILE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}")
_VOICE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_FORMATS = {"audio/mpeg": "mp3", "audio/wav": "wav", "audio/flac": "flac"}
# MiniMax system voice IDs accepted by the AI Nodes speech gateway.
_MINIMAX_PRESETS = {
    "male-qn-qingse": ("青涩青年 / Qingse", "zh"),
    "female-chengshu": ("成熟女声 / Chengshu", "zh"),
    "male-qn-jingying": ("精英青年 / Professional young man", "zh"),
    "male-qn-badao": ("霸道青年 / Assertive young man", "zh"),
    "male-qn-daxuesheng": ("青年大学生 / College student", "zh"),
    "female-shaonv": ("少女 / Youthful woman", "zh"),
    "female-yujie": ("御姐 / Elegant woman", "zh"),
    "female-tianmei": ("甜美女声 / Sweet woman", "zh"),
    "English_expressive_narrator": ("英文旁白 / Expressive narrator", "en"),
    "English_Gentle-voiced_man": ("英文温柔男声 / Gentle male voice", "en"),
}

# An open voice field also allows the application's custom voice IDs.
_PRESETS = {
    "edge": {"zh-CN-XiaoxiaoNeural": "晓晓 / Xiaoxiao", "zh-CN-YunxiNeural": "云希 / Yunxi",
             "en-US-JennyNeural": "Jenny"},
    "minimax": {voice_id: label for voice_id, (label, _) in _MINIMAX_PRESETS.items()},
    "sherpa-onnx": {"melo-zh-cn-v1": "中文普通话 / Mandarin"},
}
_MINIMAX_VOICE = "male-qn-qingse"


def parse_voice_name(value, default_profile):
    selected = str(value or "").removeprefix(VOICE_PREFIX).strip()
    if ":" in selected:
        profile_id, _, voice_id = selected.rpartition(":")
        if not _PROFILE_ID.fullmatch(profile_id) or not _VOICE_ID.fullmatch(voice_id):
            raise ValueError("AI Nodes Platform requires a valid TTS profile and voice ID.")
        return profile_id, voice_id
    return default_profile, selected


def format_voice_name(profile_id, voice_id):
    return f"{VOICE_PREFIX}{profile_id}:{voice_id}"


def has_explicit_profile(voice_name):
    return ":" in voice_name.removeprefix(VOICE_PREFIX)


def minimax_preset_language(voice_id: str) -> str | None:
    preset = _MINIMAX_PRESETS.get(voice_id)
    return preset[1] if preset else None


@dataclass(frozen=True)
class SpeechProfile:
    profile_id: str
    provider: str
    model: str
    fixed_voice: str | None
    default_voice: str
    voices: tuple[tuple[str, str], ...]
    accepts_custom_voice: bool
    audio_format: str = "mp3"
    max_text_characters: int | None = None
    speed_range: tuple[float, float] | None = (0.5, 2.0)
    default_speed: float = 1.0

    def parameters(self, voice_id, speed):
        if not _VOICE_ID.fullmatch(voice_id):
            raise ValueError("AI Nodes Platform requires a valid voice ID.")
        if self.fixed_voice and voice_id != self.fixed_voice:
            raise ValueError(f"The {self.profile_id} profile uses the fixed voice {self.fixed_voice}.")
        if not self.accepts_custom_voice and voice_id not in dict(self.voices):
            raise ValueError(f"The selected voice is unavailable for {self.profile_id}.")
        parameters = {} if self.fixed_voice else {"voice": voice_id}
        if not math.isfinite(speed):
            raise ValueError("AI Nodes Platform speech speed must be finite.")
        if self.speed_range:
            minimum, maximum = self.speed_range
            if not minimum <= speed <= maximum:
                raise ValueError(f"Speech speed for {self.profile_id} must be between {minimum} and {maximum}.")
            if speed != self.default_speed:
                parameters["speed"] = speed
        elif speed != self.default_speed:
            raise ValueError(f"The {self.profile_id} profile uses a fixed speech speed of {self.default_speed}.")
        return parameters


def _profile(client, row, *, timeout=None):
    profile_id = row.get("profile_id")
    release_id = row.get("release_id")
    if not isinstance(profile_id, str) or not _PROFILE_ID.fullmatch(profile_id) or not isinstance(release_id, str) or not release_id:
        raise ai_nodes_tasks.AINodesTaskError("invalid_tts_profile")
    options = {"timeout": timeout} if timeout is not None else {}
    detail = client.json_request(
        "GET", f"/api/v2/capabilities/{CAPABILITY}/releases/{quote(release_id, safe='')}",
        params={"profile_id": profile_id}, **options,
    ).get("release") or {}
    if detail.get("profile_id") != profile_id or detail.get("release_id") != release_id:
        raise ai_nodes_tasks.AINodesTaskError("tts_profile_release_mismatch")
    fixed = row.get("fixed_parameters") or {}
    defaults = row.get("default_parameters") or {}
    properties = (detail.get("parameters_schema") or {}).get("properties") or {}
    voice_field = properties.get("voice") or {}
    speed_field = properties.get("speed") or {}
    provider = str(fixed.get("provider") or defaults.get("provider") or "")
    model = str(fixed.get("model") or defaults.get("model") or "")
    fixed_voice = fixed.get("voice")
    default_voice = fixed_voice or voice_field.get("default") or defaults.get("voice") or ""
    allowed = voice_field.get("enum") or ()
    presets = _PRESETS.get(provider, {})
    voice_ids = (fixed_voice,) if fixed_voice else allowed or (default_voice, *presets)
    voices = tuple((voice, presets.get(voice, voice)) for voice in dict.fromkeys(voice_ids)
                   if isinstance(voice, str) and _VOICE_ID.fullmatch(voice))
    custom = not fixed_voice and not allowed and voice_field.get("type") == "string"
    if not (voices or custom):
        raise ai_nodes_tasks.AINodesTaskError("tts_profile_has_no_supported_voices")
    if not custom and default_voice not in dict(voices):
        default_voice = voices[0][0]
    mime = next((role.get("mime") for role in row.get("output_roles", []) if role.get("key") == "primary"), None)
    if mime not in _FORMATS:
        raise ai_nodes_tasks.AINodesTaskError("tts_profile_audio_format_not_supported")
    limit = (detail.get("limits") or {}).get("max_text_characters")
    speed_range = (speed_field.get("minimum", 0.5), speed_field.get("maximum", 2.0)) if speed_field else None
    default_speed = fixed.get("speed", speed_field.get("default", defaults.get("speed", 1.0)))
    return SpeechProfile(profile_id, provider, model, fixed_voice, default_voice, voices, custom, _FORMATS[mime],
                         limit if type(limit) is int and limit > 0 else None, speed_range, default_speed)


def available_profiles(client, *, timeout=None):
    native = tuple(
        _profile(client, row, timeout=timeout) for row in ai_nodes_tasks.discover_profiles(client, timeout=timeout)
        if row.get("id") == CAPABILITY
    )
    gateway = _minimax_gateway_profile(client, timeout=timeout)
    return native + (gateway,) if gateway else native


def select_profile(client, profile_id):
    if profile_id == MINIMAX_GATEWAY_MODEL:
        profile = _minimax_gateway_profile(client)
        if profile is None:
            raise ai_nodes_tasks.AINodesTaskError("tts_model_not_authorized")
        return profile
    return _profile(client, ai_nodes_tasks.select_profile(client, CAPABILITY, profile_id))


def _minimax_gateway_profile(client, *, timeout=None):
    options = {"timeout": timeout} if timeout is not None else {}
    try:
        data = client.json_request("GET", "/v1/models", **options).get("data")
    except AINodesPlatformError as error:
        if error.status == 403:
            return None
        raise
    if not isinstance(data, list):
        raise ai_nodes_tasks.AINodesTaskError("invalid_model_catalog")
    if any(isinstance(row, dict) and row.get("id") == MINIMAX_GATEWAY_MODEL for row in data):
        return SpeechProfile(
            MINIMAX_GATEWAY_MODEL, "minimax", MINIMAX_GATEWAY_MODEL, None, _MINIMAX_VOICE,
            tuple(_PRESETS["minimax"].items()), True, max_text_characters=1500,
        )
    return None


def download_gateway_speech(client, text, parameters, destination, receipt_path):
    """Submit a sync model call once. Retries only download a known archive."""
    payload = {"model": MINIMAX_GATEWAY_MODEL, "input": text, "response_format": "mp3", **parameters}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    path = Path(receipt_path) if receipt_path is not None else None
    receipt = {"input_digest": digest, "state": "submitting"}
    try:
        ai_nodes_tasks.write_receipt(path, receipt, create=True)
    except FileExistsError:
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(receipt, dict) or receipt.get("input_digest") != digest:
            raise ai_nodes_tasks.AINodesTaskError("local_speech_receipt_mismatch") from None
    else:
        try:
            call_id, asset_id = client.submit_speech(payload)
        except AINodesPlatformError as error:
            if error.call_id:
                receipt["call_id"] = error.call_id
                ai_nodes_tasks.write_receipt(path, receipt)
                raise AINodesPlatformError(f"{error} Speech call ID: {error.call_id}.") from error
            raise
        receipt.update(state="archived", call_id=call_id, asset_id=asset_id)
        ai_nodes_tasks.write_receipt(path, receipt)
    if receipt.get("state") != "archived" or not receipt.get("asset_id"):
        call_id = receipt.get("call_id")
        detail = f" Speech call ID: {call_id}." if call_id else ""
        raise AINodesPlatformError(f"The original AI Nodes speech submission needs review.{detail}")
    return client.download_asset(receipt["asset_id"], destination, max_bytes=50_000_000)
