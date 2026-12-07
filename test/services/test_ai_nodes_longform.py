"""Regression coverage for assembling AI Nodes H3 footage over longer narration."""

import json
import math
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from app.models.schema import VideoAspect, VideoParams
from app.services import ai_nodes_longform


@pytest.mark.parametrize("duration", [59.976, 53.976])
def test_long_narration_has_contiguous_short_shots_without_subtitles(duration):
    script = (
        "屋顶聚起清晨的第一汪积水，雨滴敲在青瓦上，镜头慢慢转向街角。"
        "桥下流水映出岸边的灯，镜头跟随木船经过拱门。"
        "黄昏照亮站台，乘客沿着月台慢慢走向空荡的车厢，火车驶离车站。"
    )

    shots = ai_nodes_longform.plan_timeline(script, None, duration, 5, 1.0)

    assert len(shots) >= math.ceil(duration / 5)
    assert shots[0]["start_frame"] == 0
    for shot in shots:
        assert shot["seconds"] in {4, 5}
        assert 0 < shot["end_frame"] - shot["start_frame"] <= 150
        assert shot["narration"].strip()
    assert all(first["end_frame"] == second["start_frame"]
               for first, second in zip(shots, shots[1:]))
    assert shots[-1]["end_frame"] / 30 == pytest.approx(duration, abs=1 / 30)
    assert shots[-1]["end_frame"] / 30 >= duration
    assert "屋顶" in shots[0]["narration"]
    assert "车站" in shots[-1]["narration"]


def test_narration_for_each_shot_uses_active_subtitle_cues(tmp_path):
    subtitle = tmp_path / "speech.srt"
    subtitle.write_text(
        "1\n00:00:00,000 --> 00:00:04,500\n清晨屋顶上的积水\n\n"
        "2\n00:00:05,500 --> 00:00:10,000\n山间车站的最后一班车\n",
        encoding="utf-8",
    )

    shots = ai_nodes_longform.plan_timeline(
        "清晨屋顶上的积水。山间车站的最后一班车。",
        str(subtitle), 10.0, 5, 1.0,
    )

    assert "清晨屋顶" in shots[0]["narration"]
    assert "山间车站" not in shots[0]["narration"]
    assert "山间车站" in shots[-1]["narration"]
    assert "清晨屋顶" not in shots[-1]["narration"]
    assert shots[-1]["end_frame"] == 300


def _make_h3_source(ffmpeg, path, color, *, white_tail=False):
    filter_args = (
        ["-vf", "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable=gte(t\\,4.25)"]
        if white_tail else []
    )
    subprocess.run([
        ffmpeg, "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"color={color}:s=72x128:r=24:d=4.458",
        "-f", "lavfi", "-i", "sine=frequency=720:duration=4.458",
        *filter_args,
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(path),
    ], check=True)


def _pixel_at_frame(ffmpeg, path, index):
    return tuple(subprocess.check_output([
        ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-frames:v", "1",
        "-vf", f"select=eq(n\\,{index}),scale=1:1,format=rgb24",
        "-fps_mode", "vfr", "-f", "rawvideo", "pipe:1",
    ]))


def test_h3_timeline_reuses_connected_tail_and_renders_each_shot_once(tmp_path, monkeypatch):
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("native FFmpeg and FFprobe required")
    monkeypatch.setattr(VideoAspect, "to_resolution", lambda _: (72, 128))
    monkeypatch.setattr(ai_nodes_longform.utils, "get_ffmpeg_binary", lambda: ffmpeg)
    monkeypatch.setitem(ai_nodes_longform.video.config.app, "video_codec", "libx264")
    monkeypatch.setattr(ai_nodes_longform.llm, "_generate_response", lambda *_a, **_kw: json.dumps([
        {"cut": True, "prompt": "Fade into a red wall as a car passes.", "anchor": "Red wall."},
        {"cut": False, "prompt": "Continue toward a blue entrance.", "anchor": "Blue entrance."},
    ]))

    red, blue = (tmp_path / filename for filename in ("red.mp4", "blue.mp4"))
    _make_h3_source(ffmpeg, red, "red", white_tail=True)
    _make_h3_source(ffmpeg, blue, "blue")

    def anchor(_client, _prompt, destination, **_kwargs):
        Image.new("RGB", (256, 256), (0, 255, 0)).save(destination)
        return Path(destination)

    uploads = []

    def upload(frame, *, asset_id, on_reserved):
        assert asset_id is None
        with Image.open(frame) as image:
            uploads.append(image.convert("RGB").getpixel((image.width // 2, image.height // 2)))
        asset_id = f"image-{len(uploads)}"
        on_reserved(asset_id)
        return asset_id

    sources = iter([red, blue])

    def generate(_client, _prompt, destination, **_kwargs):
        shutil.copyfile(next(sources), destination)
        return Path(destination)

    image_mock = Mock(side_effect=anchor)
    video_mock = Mock(side_effect=generate)
    client = Mock(upload_asset=Mock(side_effect=upload))
    monkeypatch.setattr(ai_nodes_longform.ai_nodes_tasks, "generate_image", image_mock)
    monkeypatch.setattr(ai_nodes_longform.ai_nodes_tasks, "generate_video", video_mock)

    params = VideoParams(
        video_subject="City streets", video_source="ai_nodes_video",
        video_aspect="9:16", video_clip_duration=5, bgm_type="", subtitle_enabled=False,
        n_threads=1,
    )
    arguments = (client, "task", str(tmp_path), params, "红墙前车辆驶过。蓝色门廊逐渐靠近。", None, 7.6, [])
    clips = ai_nodes_longform.generate_materials(*arguments)
    combined = tmp_path / "combined.mp4"
    assert ai_nodes_longform.generate_materials(*arguments) == clips
    ai_nodes_longform.combine_materials(str(tmp_path), 1, str(combined), 1)

    assert len(clips) == 2
    image_mock.assert_called_once()
    assert uploads[0] == (0, 255, 0)
    assert uploads[1][0] > 200 and max(uploads[1][1:]) < 30
    assert video_mock.call_count == 2
    remotes = [invocation.kwargs for invocation in video_mock.call_args_list]
    assert [call["first_frame"] for call in remotes] == ["image-1", "image-2"]
    assert {call["profile_id"] for call in remotes} == {"minimax-h3-keyframes-r3"}
    assert {call["aspect_ratio"] for call in remotes} == {"9:16"}
    assert {call["seconds"] for call in remotes} == {4}
    assert len({call["seed"] for call in remotes}) == 2
    assert len({call["receipt_path"] for call in remotes}) == 2

    probe = json.loads(subprocess.check_output([
        ffprobe, "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_type,width,height,nb_read_frames", "-of", "json", str(combined),
    ]))
    assert probe["streams"] == [
        {"codec_type": "video", "width": 72, "height": 128, "nb_read_frames": "228"}
    ]
    plan = json.loads(ai_nodes_longform.plan_path(tmp_path).read_text(encoding="utf-8"))
    boundary = plan["shots"][0]["end_frame"]
    assert _pixel_at_frame(ffmpeg, combined, boundary - 1)[0] > 200
    assert _pixel_at_frame(ffmpeg, combined, boundary)[2] > 200
    assert _pixel_at_frame(ffmpeg, combined, 227)[2] > 200

    narration = tmp_path / "narration.wav"
    final = tmp_path / "final.mp4"
    subprocess.run([
        ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi",
        "-i", "sine=frequency=440:sample_rate=44100:duration=7.6", str(narration),
    ], check=True)
    ai_nodes_longform.video.generate_video(
        str(combined), str(narration), "", str(final), params,
    )
    pcm = subprocess.check_output([
        ffmpeg, "-nostdin", "-v", "error", "-ss", "1", "-i", str(final), "-t", "0.5",
        "-map", "0:a:0", "-ac", "1", "-ar", "44100", "-f", "s16le", "pipe:1",
    ])
    samples = np.frombuffer(pcm, dtype="<i2").astype(float)
    strongest = np.argmax(np.abs(np.fft.rfft(samples)))
    assert strongest * 44_100 / len(samples) == pytest.approx(440, abs=2)

    Path(clips[-1]).unlink()
    partial = tmp_path / "partial.mp4"
    with pytest.raises(ValueError, match="timeline is incomplete"):
        ai_nodes_longform.combine_materials(str(tmp_path), 1, str(partial), 1)
    assert not partial.exists()
