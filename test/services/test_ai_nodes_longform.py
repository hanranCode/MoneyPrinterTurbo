"""Regression coverage for assembling AI Nodes H3 footage over longer narration."""

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from app.models.ai_nodes_video import AINodesVideoModel
from app.models.schema import VideoAspect, VideoParams
from app.services import ai_nodes_longform


def test_video_model_list_uses_executable_provider_profiles():
    def row(capability, profile, *, executable=True):
        return dict(id=capability, profile_id=profile, release_id="r1", executable=executable)

    client = Mock()
    client.json_request.return_value = {"data": [
        row(*ai_nodes_longform.VIDEO_PROFILE),
        row(*ai_nodes_longform.TEXT_VIDEO_PROFILE),
        row(*ai_nodes_longform.HYPERFLOW_PROFILES[AINodesVideoModel.HYPERFLOW_H3], executable=False),
        row(*ai_nodes_longform.HYPERFLOW_PROFILES[AINodesVideoModel.HYPERFLOW_H3_FLASH]),
        row("media.video_reference_generation.v2", "minimax-h3-ref2va"),
    ]}
    assert ai_nodes_longform.available_video_models(client) == (
        AINodesVideoModel.MINIMAX_H3, AINodesVideoModel.HYPERFLOW_H3_FLASH,
    )
    client.json_request.assert_called_once_with("GET", "/api/v2/capabilities")


@pytest.mark.parametrize("model", [AINodesVideoModel.HYPERFLOW_H3, AINodesVideoModel.HYPERFLOW_H3_FLASH])
def test_hyperflow_requests_only_supported_fields_and_pins_saved_model(model, tmp_path, monkeypatch):
    tasks = ai_nodes_longform.ai_nodes_tasks
    client = Mock()
    request = Mock(return_value={"id": "remote"})
    normalize = Mock(side_effect=lambda _source, output, *_: output.touch())
    monkeypatch.setattr(tasks, "run_capability", request)
    monkeypatch.setattr(tasks, "download_artifact", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ai_nodes_longform, "_normalize_shot", normalize)
    monkeypatch.setattr(ai_nodes_longform.llm, "_generate_response", lambda *_args, **_kwargs: json.dumps({
        "style": "Natural light.",
        "shots": [
            {"transition": "cut", "anchor": "A boat", "prompt": "A wooden boat enters the creek."},
            {"transition": "continue", "anchor": "A dock", "prompt": "A wooden boat reaches the dock."},
        ],
    }))
    params = VideoParams(video_subject="Creek", video_source="ai_nodes_video", video_aspect="16:9",
                         ai_nodes_video_model=model, video_clip_duration=4)
    arguments = (client, "task", tmp_path, params, "The boat enters. It approaches the dock.", None, 6.5, [])

    clips = ai_nodes_longform.generate_materials(*arguments)
    assert len(clips) == request.call_count == normalize.call_count == 2
    assert sum(call.args[2] for call in normalize.call_args_list) == 195
    for call in request.call_args_list:
        capability, profile = ai_nodes_longform.HYPERFLOW_PROFILES[model]
        assert call.args == (client, capability)
        assert call.kwargs["profile_id"] == profile
        assert call.kwargs["inputs"] == {}
        assert set(call.kwargs["parameters"]) == {"prompt", "seed"}
    client.upload_asset.assert_not_called()
    saved = json.loads(ai_nodes_longform.plan_path(tmp_path).read_text())
    assert saved["video_model"] == model.value
    assert [shot["seconds"] for shot in saved["shots"]] == [5, 5]
    assert [shot["transition"] for shot in saved["shots"]] == ["cut", "cut"]

    assert ai_nodes_longform.generate_materials(*arguments) == clips
    assert request.call_count == 2
    params.ai_nodes_video_model = AINodesVideoModel.MINIMAX_H3
    with pytest.raises(ValueError, match="Use a new task ID"):
        ai_nodes_longform.generate_materials(*arguments)
    assert request.call_count == 2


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
    monkeypatch.setattr(ai_nodes_longform.llm, "_generate_response", lambda *_a, **_kw: json.dumps({
        "style": "Documentary street photography.",
        "shots": [
            {"transition": "cut", "reference_shot": None, "match_action": False,
             "prompt": "Fade into a red wall as a car passes.", "anchor": "Red wall."},
            {"transition": "continue", "reference_shot": None, "match_action": False,
             "prompt": "Continue toward a blue entrance.", "anchor": "Blue entrance."},
        ],
    }))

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


def test_director_uses_stable_identity_across_camera_cuts_and_resume(tmp_path, monkeypatch):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("native FFmpeg required")
    monkeypatch.setattr(VideoAspect, "to_resolution", lambda _: (72, 128))
    monkeypatch.setattr(ai_nodes_longform.utils, "get_ffmpeg_binary", lambda: ffmpeg)

    descriptions = [
        ("cut", None, False, "A cyclist reaches the red brick path."),
        ("continue", None, False, "The tracking shot follows the same cyclist."),
        ("match_cut", 2, True, "Reframe from a low angle as the same cyclist pedals."),
        ("match_cut", 3, False, "A wider shot reveals the same cyclist at the corner."),
        ("cut", None, False, "A commuter waits in a separate room."),
        ("match_cut", 5, False, "A closer shot shows the waiting commuter."),
        ("match_cut", 4, True, "Return to the cyclist from the opening scene."),
        ("cutaway", 4, True, "Reverse to the listener across the same street, following the eye line."),
        ("match_cut", 8, False, "Move in on the listener at that same spot."),
        ("match_cut", 4, True, "Reverse back to the cyclist facing the listener."),
    ]
    plan_response = Mock(return_value=json.dumps({
        "style": "Handheld color documentary.",
        "shots": [
            {"transition": transition, "reference_shot": reference, "match_action": action,
             "prompt": description, "anchor": description}
            for transition, reference, action, description in descriptions
        ],
    }))
    monkeypatch.setattr(ai_nodes_longform.llm, "_generate_response", plan_response)

    sources = {}
    for color in ("red", "blue", "orange", "white"):
        filename = tmp_path / f"{color}.mp4"
        _make_h3_source(ffmpeg, filename, color, white_tail=color == "red")
        sources[color] = filename
    source_colors = ["red", "blue", "orange", "orange", "white", "blue", "red", "white", "blue", "red"]

    image_colors = iter([
        (0, 255, 0), (255, 0, 255), (127, 127, 127),
        (255, 255, 0), (0, 255, 255), (127, 0, 255),
        (32, 96, 200), (72, 28, 77), (105, 33, 17),
    ])

    def generate_image(_client, _prompt, destination, **_kwargs):
        Image.new("RGB", (256, 256), next(image_colors)).save(destination)
        return Path(destination)

    pixel_by_asset = {}
    uploads = Mock()

    def upload(frame, *, asset_id=None, on_reserved=None):
        if asset_id is not None:
            assert asset_id in pixel_by_asset
            return asset_id
        with Image.open(frame) as image:
            pixel = image.convert("RGB").getpixel((image.width // 2, image.height // 2))
        asset_id = f"image-{len(pixel_by_asset) + 1}"
        pixel_by_asset[asset_id] = pixel
        uploads(Path(frame).name, asset_id)
        if on_reserved:
            on_reserved(asset_id)
        return asset_id

    simulated_disconnect = True

    def generate_video(_client, _prompt, destination, **_kwargs):
        nonlocal simulated_disconnect
        shot_number = int(Path(destination).name.split(".", 1)[0].removeprefix("shot-"))
        if shot_number == 3 and simulated_disconnect:
            simulated_disconnect = False
            raise ai_nodes_longform.ai_nodes_tasks.AINodesTaskError(
                "task_observation_failed", task_id="paid-shot-3",
            )
        shutil.copyfile(sources[source_colors[shot_number - 1]], destination)
        return Path(destination)

    image_mock = Mock(side_effect=generate_image)
    video_mock = Mock(side_effect=generate_video)
    client = Mock(upload_asset=Mock(side_effect=upload))
    monkeypatch.setattr(ai_nodes_longform.ai_nodes_tasks, "generate_image", image_mock)
    monkeypatch.setattr(ai_nodes_longform.ai_nodes_tasks, "generate_video", video_mock)

    params = VideoParams(video_subject="Cyclist and commuter", video_source="ai_nodes_video",
                         video_aspect="9:16", video_clip_duration=4)
    args = (client, "task", str(tmp_path), params, "骑车人经过砖街。乘客在室内等车。街上的听者转头。", None, 38.0, [])
    with pytest.raises(ai_nodes_longform.ai_nodes_tasks.AINodesTaskError, match="paid-shot-3"):
        ai_nodes_longform.generate_materials(*args)
    plan_file = ai_nodes_longform.plan_path(tmp_path)
    saved_plan = plan_file.read_bytes()

    finished = ai_nodes_longform.generate_materials(*args)
    assert len(finished) == 10
    assert ai_nodes_longform.generate_materials(*args) == finished

    assert plan_file.read_bytes() == saved_plan
    plan_response.assert_called_once()
    video_calls = [invocation.kwargs for invocation in video_mock.call_args_list]
    assert len(video_calls) == 11
    assert len({call["receipt_path"] for call in video_calls}) == 10
    assert video_calls[2]["receipt_path"] == video_calls[3]["receipt_path"]
    assert video_calls[2]["first_frame"] == video_calls[3]["first_frame"]
    assert video_calls[2]["seed"] == video_calls[3]["seed"]
    assert len({name for name, _ in (call.args for call in uploads.call_args_list)}) == uploads.call_count

    anchors = [invocation.kwargs for invocation in image_mock.call_args_list]
    assert [call.get("profile_id", "minimax-h3-image-text") for call in anchors] == [
        "minimax-h3-image-text", "minimax-h3-image-edit", "minimax-h3-image-edit",
        "minimax-h3-image-text", "minimax-h3-image-edit", "minimax-h3-image-edit",
        "minimax-h3-image-edit", "minimax-h3-image-edit", "minimax-h3-image-edit",
    ]
    assert not anchors[0].get("reference_images")
    assert not anchors[3].get("reference_images")
    actor_a, actor_b = (anchors[index]["reference_images"][0] for index in (2, 4))
    assert pixel_by_asset[actor_a] == (0, 255, 0)
    assert pixel_by_asset[actor_b] == (255, 255, 0)
    assert anchors[2]["reference_images"] == [actor_a]
    assert anchors[4]["reference_images"] == [actor_b]
    assert anchors[5]["reference_images"] == [actor_a]
    assert len(anchors[1]["reference_images"]) == 2
    assert anchors[1]["reference_images"][0] == actor_a
    continued_tail = pixel_by_asset[video_calls[1]["first_frame"]]
    action_tail = pixel_by_asset[anchors[1]["reference_images"][1]]
    assert continued_tail[0] > 200 and max(continued_tail[1:]) < 30
    assert action_tail[2] > 200 and max(action_tail[:2]) < 30

    frames_by_shot = {call["receipt_path"].name: call["first_frame"] for call in video_calls}
    street_set = frames_by_shot["shot-004.video.json"]
    listener = frames_by_shot["shot-008.video.json"]
    assert street_set != actor_a
    assert anchors[6]["reference_images"] == [street_set]
    assert anchors[7]["reference_images"] == [listener]
    assert anchors[8]["reference_images"] == [actor_a]
    assert pixel_by_asset[listener] == (32, 96, 200)
    cutaway_prompt = image_mock.call_args_list[6].args[1]
    assert "<Picture 1>" in cutaway_prompt and "<Picture 2>" not in cutaway_prompt
    assert all(word in cutaway_prompt for word in (
        "set geometry", "lighting", "props", "screen axis", "Do not copy the reference subject or pose", "listener",
    ))
    cutaway_plan = json.loads(saved_plan)["shots"][7]
    assert cutaway_plan["transition"] == "cutaway"
    assert cutaway_plan["reference_shot"] == 4
    assert cutaway_plan["match_action"] is False


def test_legacy_landscape_plan_resumes_with_its_existing_frame_conditioning(tmp_path, monkeypatch):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("native FFmpeg required")
    monkeypatch.setattr(VideoAspect, "to_resolution", lambda _: (128, 72))
    monkeypatch.setattr(ai_nodes_longform.utils, "get_ffmpeg_binary", lambda: ffmpeg)
    plan_response = Mock(side_effect=AssertionError("A resumed plan cannot be regenerated"))
    monkeypatch.setattr(ai_nodes_longform.llm, "_generate_response", plan_response)
    plan = ai_nodes_longform.plan_path(tmp_path)
    folder = plan.parent / "video-01"
    folder.mkdir(parents=True)
    saved = json.dumps({
        # Fingerprint produced by the previous release for these task inputs.
        "identity": "6533abdf9555be8f779e6d78492451f9a77845df3e100e41cb24f19517c54c85",
        "shots": [{
            "start_frame": 0, "end_frame": 96, "narration": "A cyclist rides.", "seconds": 4,
            "cut": True, "prompt": "Existing paid prompt.", "anchor": "Existing anchor.",
        }],
    })
    plan.write_text(saved, encoding="utf-8")
    frame = folder / "shot-001.first.png"
    Image.new("RGB", (128, 72), (120, 60, 30)).save(frame)
    (folder / "shot-001.first.json").write_text(json.dumps({
        "asset_id": "saved-first-frame", "sha256": hashlib.sha256(frame.read_bytes()).hexdigest(),
    }), encoding="utf-8")
    source = tmp_path / "h3-source.mp4"
    _make_h3_source(ffmpeg, source, "red")

    def generate_video(_client, _prompt, destination, **_kwargs):
        shutil.copyfile(source, destination)
        return Path(destination)

    client = Mock(upload_asset=Mock(return_value="saved-first-frame"))
    video_mock = Mock(side_effect=generate_video)
    monkeypatch.setattr(ai_nodes_longform.ai_nodes_tasks, "generate_video", video_mock)
    params = VideoParams(video_subject="Cyclist", video_source="ai_nodes_video",
                         video_aspect="16:9", video_clip_duration=4)

    clips = ai_nodes_longform.generate_materials(
        client, "legacy-task", str(tmp_path), params, "A cyclist rides.", None, 3.2, [],
    )

    assert clips == [str(folder / "shot-001.mp4")]
    assert plan.read_text(encoding="utf-8") == saved
    assert client.upload_asset.call_args.kwargs["asset_id"] == "saved-first-frame"
    assert video_mock.call_args.args[1] == "Existing paid prompt."
    assert video_mock.call_args.kwargs["profile_id"] == "minimax-h3-keyframes-r3"
    assert video_mock.call_args.kwargs["first_frame"] == "saved-first-frame"
    assert video_mock.call_args.kwargs["aspect_ratio"] == "16:9"
    assert video_mock.call_args.kwargs["receipt_path"] == folder / "shot-001.video.json"
    plan_response.assert_not_called()
