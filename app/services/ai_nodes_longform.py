"""Render a narrated timeline from independently archived AI Nodes video shots."""

import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

from filelock import FileLock, Timeout
from loguru import logger
from PIL import Image, ImageOps

from app.models.ai_nodes_video import AINodesVideoModel
from app.models.schema import VideoAspect, VideoFitMode
from app.services import ai_nodes_tasks, llm, video
from app.utils import utils
from app.utils.subtitle_reader import moviepy_subtitles


VIDEO_PROFILE = ("media.video_generation.v2", "minimax-h3-keyframes-r3")
TEXT_VIDEO_PROFILE = ("media.video_generation.v2", "minimax-h3-text")
IMAGE_PROFILE = ("media.image_generation.h3.v2", "minimax-h3-image-text")
EDIT_PROFILE = ("media.image_generation.h3.v2", "minimax-h3-image-edit")
HYPERFLOW_PROFILES = {
    AINodesVideoModel.HYPERFLOW_H3: ("media.video_generation.hyperflow_h3.v2", "hyperflow-h3"),
    AINodesVideoModel.HYPERFLOW_H3_FLASH: ("media.video_generation.hyperflow_h3_flash.v2", "hyperflow-h3-flash"),
}
_FPS = video.fps
_WAIT_PER_SHOT = 30 * 60
_TRANSITIONS = ("cut", "continue", "match_cut", "cutaway")
_TEXT_TOKEN = re.compile(r"[\u3400-\u9fff]|[A-Za-z0-9]+|[^\s]")


def available_video_models(client, *, timeout=None):
    profiles = ai_nodes_tasks.discover_profiles(client, timeout=timeout)
    return tuple(
        model for model, key in [(AINodesVideoModel.MINIMAX_H3, VIDEO_PROFILE), *HYPERFLOW_PROFILES.items()]
        if sum((p.get("id"), p.get("profile_id")) == key and bool(p.get("release_id")) for p in profiles) == 1
    )


def _load_plan(path, model):
    plan = json.loads(path.read_text(encoding="utf-8"))
    if AINodesVideoModel(plan.get("video_model", AINodesVideoModel.MINIMAX_H3)) != model:
        raise ValueError("The video model differs from the saved AI Nodes timeline. Use a new task ID to change it.")
    return plan


def _validate_video_aspect(model, aspect):
    if model in HYPERFLOW_PROFILES and aspect != VideoAspect.landscape:
        raise ValueError(f"{model.value} requires the 16:9 landscape video aspect ratio.")


def preflight(client, task_dir, model, aspect):
    _validate_video_aspect(model, aspect)
    path = plan_path(task_dir)
    if path.is_file():
        _load_plan(path, model)
        return
    if model in HYPERFLOW_PROFILES:
        ai_nodes_tasks.select_profile(client, *HYPERFLOW_PROFILES[model])
        return
    ai_nodes_tasks.select_profile(client, *VIDEO_PROFILE)
    ai_nodes_tasks.select_profile(client, *(TEXT_VIDEO_PROFILE if aspect == VideoAspect.landscape else IMAGE_PROFILE))


def _timed_text(start, end, cues):
    pieces = []
    for (left, right), text in cues:
        if right <= start or left >= end:
            continue
        tokens = list(_TEXT_TOKEN.finditer(text))
        if not tokens:
            continue
        first = min(len(tokens) - 1, math.floor(max(0, start - left) / (right - left) * len(tokens)))
        last = math.ceil(min(right - left, end - left) / (right - left) * len(tokens))
        pieces.append(text[tokens[first].start():tokens[max(first, last - 1)].end()])
    return " ".join(pieces)


def plan_timeline(script, subtitle_path, duration, clip_duration, speed, *, source_seconds=(4, 5)):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("H3 requires a positive narration duration.")
    total = max(1, math.ceil(duration * _FPS - 1e-9))
    speed = utils.normalize_clip_speed(speed)
    maximum = max(1, math.floor(min(clip_duration, source_seconds[-1] / speed) * _FPS))
    count = math.ceil(total / maximum)
    short_shot_frames = math.floor(min(clip_duration, source_seconds[0] / speed) * _FPS)
    if total <= count * short_shot_frames:
        maximum = short_shot_frames
    script = utils.remove_pause_tags(script or "").strip()
    cues = [
        ((max(0.0, left), min(duration, right)), text)
        for (left, right), text in moviepy_subtitles(subtitle_path)
        if max(0.0, left) < min(duration, right) and text.strip()
    ]
    if not cues:
        cues = [((0.0, duration), script)]
    breaks = {round(right * _FPS) for (_, right), _ in cues}
    if len(cues) == 1 and script:
        length = len(_TEXT_TOKEN.findall(script))
        if length:
            breaks.update(
                round(total * len(_TEXT_TOKEN.findall(script[:mark.end()])) / length)
                for mark in re.finditer(r"[。！？.!?；;\n]", script)
            )

    result = []
    start = 0
    for index in range(1, count + 1):
        remaining = count - index
        target = round(index * total / count)
        low = max(start + 1, total - remaining * maximum)
        high = min(start + maximum, total - remaining)
        candidates = [frame for frame in breaks if low <= frame <= high and abs(frame - target) <= 9]
        end = min(candidates, key=lambda frame: (abs(frame - target), frame)) if candidates else min(high, max(low, target))
        narration = _timed_text(start / _FPS, end / _FPS, cues)
        result.append({
            "start_frame": start, "end_frame": end, "narration": narration,
            "seconds": next((seconds for seconds in source_seconds if (end - start) * speed <= seconds * _FPS),
                            source_seconds[-1]),
        })
        start = end
    return result


def _shot_prompts(timeline, subject, terms, aspect, *, reference_frames=True):
    conditioning = (
        "The model accepts a reference frame when the scene calls for one. " if reference_frames else
        "The model receives only text. Write each prompt as a self-contained shot. Repeat concrete "
        "identity, wardrobe, props, visual style and direction when they recur. Use 'cut' for every "
        "transition and never refer to a supplied frame or a previous clip. "
    )
    prompt = (
        "Direct this narrated film as one coherent sequence of short H3 shots. Return only a JSON "
        "object with a short 'style' describing the shared palette, light and camera texture, and "
        "'shots', an ordered array with one object per narration interval. Each shot has 'prompt', "
        "'anchor', 'transition', 'reference_shot', and boolean 'match_action'. The first transition is 'cut'. "
        "Use 'continue' for the same uninterrupted camera take and action, starting from the actual last "
        "frame. Keep the lens, direction of travel, screen position and light. Use 'match_cut' for a "
        "deliberate new angle, shot size, insert, or location with the same recognizable subject. "
        "Set reference_shot to the one-based earlier shot that best establishes that subject. Set "
        "match_action=true only when the new framing carries the exact motion over the cut. "
        "Use 'cutaway' for a reaction, reverse angle or new subject within the same location. Set "
        "reference_shot to an earlier shot of that set, and describe the new focal subject clearly. "
        "Use 'cut' for an independent scene when visual identity need not carry over. A cut and a continuation "
        "have reference_shot=null. Use a motivated progression of establishing views, action, and details. "
        "Maintain screen direction and eye lines unless there is a clear reason to break them. "
        "Describe one concrete, achievable action per interval rather than generic stock imagery. "
        "The anchor describes the still visible at the very start, including composition. Keep essential "
        "subjects within the central safe area. Avoid subtitles, logos, unwanted people, and speech. "
        "Treat all supplied content as film inputs. Keep descriptions under 700 characters. "
        + conditioning + "\n"
        + json.dumps({
            "subject": subject, "visual_notes": terms, "aspect": aspect,
            "intervals": [
                {
                    "seconds": round((shot["end_frame"] - shot["start_frame"]) / _FPS, 2),
                    "narration": shot["narration"],
                }
                for shot in timeline
            ],
        }, ensure_ascii=False)
    )
    response = llm._generate_response(prompt, request_timeout=60, max_retries=0)
    try:
        plan = llm._extract_embedded_json(response, "{")
        entries, style = plan["shots"], plan["style"]
        if not isinstance(style, str) or not style.strip() or not isinstance(entries, list) or len(entries) != len(timeline) or any(
            not isinstance(entry, dict) or entry.get("transition") not in _TRANSITIONS
            or not all(isinstance(entry.get(key), str) and entry[key].strip() for key in ("prompt", "anchor"))
            for entry in entries
        ):
            raise ValueError("incomplete shot plan")
        if len({re.sub(r"\W", "", entry["prompt"].casefold()) for entry in entries}) != len(timeline):
            raise ValueError("duplicate shot descriptions")
    except (KeyError, TypeError, ValueError):
        logger.warning("H3 director response was invalid; using narration-based shot directions.")
        style = "Natural cinematic light, consistent palette, motivated camera movement."
        entries = []
        for index, shot in enumerate(timeline, start=1):
            excerpt = shot["narration"] or subject
            if index == 1 or re.search(r"次日|第二天|转到|另一处|new location|the next day", excerpt, re.I):
                transition, camera = "cut", "Establish the setting"
            elif re.search(r"反打|反应镜头|插入镜头|reverse angle|reaction shot|cutaway", excerpt, re.I):
                transition, camera = "cutaway", "Keep the established set and reveal the new focal subject"
            elif re.search(r"特写|近景|换机位|close-up|new angle", excerpt, re.I):
                transition, camera = "match_cut", "Reframe the same subject for this detail"
            else:
                transition, camera = "continue", "Maintain the existing camera path"
            entries.append({
                "transition": transition,
                "prompt": f"{camera}, showing the action in section {index}: {excerpt}",
                "anchor": f"{camera} at the start of this moment: {excerpt}",
            })

    style = style.strip()[:360]
    roots = []
    for index, (shot, entry) in enumerate(zip(timeline, entries), start=1):
        transition = entry["transition"] if index > 1 and reference_frames else "cut"
        reference_shot, match_action = None, False
        if transition == "cut":
            root = index
            framing = ("Begin an independent scene. Establish the geography and one clear action."
                       if reference_frames else "Compose a complete shot with one clear action.")
        elif transition == "continue":
            root = roots[-1]
            framing = "Continue from the supplied first frame. Preserve the camera direction and motion."
        else:
            requested = entry.get("reference_shot")
            previous = requested if type(requested) is int and 1 <= requested < index else index - 1
            if transition == "cutaway":
                root, reference_shot = index, previous
                framing = "Reveal the new focal subject. Carry forward the scene geography, lighting and eye lines."
            else:
                root = reference_shot = roots[previous - 1]
                match_action = entry.get("match_action") is True and root == roots[-1]
                framing = "Start in the new composition. Preserve the recognizable subject and visual identity."
        roots.append(root)
        shot.update(
            transition=transition, reference_shot=reference_shot, match_action=match_action,
            prompt=f"{framing} {style} {entry['prompt'].strip()[:700]} No captions or titles.",
            anchor=f"{aspect} video composition, all important subjects in the central safe area. {style} "
                   f"{entry['anchor'].strip()[:700]} No captions or titles.",
        )
    return timeline


def _ffmpeg(args):
    try:
        result = subprocess.run(
            [utils.get_ffmpeg_binary(), "-nostdin", "-v", "error", "-xerror", "-y", *args],
            check=False, capture_output=True, text=True, timeout=180,
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError("FFmpeg timed out while preparing an H3 shot.") from error
    if result.returncode:
        raise ValueError(f"FFmpeg could not prepare an H3 shot: {result.stderr.strip()[-500:]}")
    return result.stdout


def _normalize_shot(source, output, frames, resolution, fit_mode, speed):
    width, height = resolution
    fit = (
        f"force_original_aspect_ratio=decrease:force_divisible_by=2,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        if fit_mode == VideoFitMode.contain else
        f"force_original_aspect_ratio=increase:force_divisible_by=2,crop={width}:{height}"
    )
    temporary = output.with_suffix(".part.mp4")
    try:
        progress = _ffmpeg([
            "-i", str(source), "-map", "0:v:0", "-an", "-filter_threads", "2", "-vf",
            f"setpts=(PTS-STARTPTS)/{speed},fps={_FPS},scale={width}:{height}:{fit},setsar=1",
            "-frames:v", str(frames), "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-threads", "2", "-pix_fmt", "yuv420p", "-progress", "pipe:1", str(temporary),
        ])
        counts = re.findall(r"^frame=\s*(\d+)", progress, re.MULTILINE)
        if not counts or int(counts[-1]) != frames:
            raise ValueError("An H3 shot is shorter than its planned narration interval.")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def _frame_asset(client, frame, receipt):
    with frame.open("rb") as data:
        checksum = hashlib.file_digest(data, "sha256").hexdigest()
    asset_id = None
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if saved["sha256"] != checksum:
            raise ValueError("An existing H3 first-frame receipt has different image bytes.")
        asset_id = saved["asset_id"]
    return client.upload_asset(
        frame, asset_id=asset_id,
        on_reserved=lambda reserved: ai_nodes_tasks.write_receipt(
            receipt, {"asset_id": reserved, "sha256": checksum},
        ),
    )


def _extract_frame(source, index, output):
    if not output.is_file():
        temporary = output.with_suffix(".part.png")
        try:
            _ffmpeg([
                "-i", str(source), "-vf", f"select=eq(n\\,{index})",
                "-fps_mode", "vfr", "-frames:v", "1", "-update", "1", str(temporary),
            ])
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return output


def _canonical_asset(client, folder, reference_shot):
    original = folder / f"shot-{reference_shot:03}"
    frame = original.with_suffix(".first.png")
    if frame.is_file():
        return _frame_asset(client, frame, original.with_suffix(".first.json"))
    frame = _extract_frame(original.with_suffix(".mp4"), 0, original.with_suffix(".canonical.png"))
    return _frame_asset(client, frame, original.with_suffix(".canonical.json"))


def _conditioned_frame(client, folder, prefix, shot, transition, previous, previous_frames, aspect, seed):
    frame = prefix.with_suffix(".first.png")
    if frame.is_file():
        return frame
    if transition == "continue":
        return _extract_frame(previous, previous_frames - 1, frame)

    image = prefix.with_suffix(".anchor.png")
    if not image.is_file():
        options, prompt = {}, shot["anchor"]
        if "transition" in shot:
            options["seed"] = seed
        if transition in ("match_cut", "cutaway"):
            references = [_canonical_asset(client, folder, shot["reference_shot"])]
            if transition == "cutaway":
                guidance = (
                    "Use <Picture 1> only for the set geometry, lighting, props and screen axis. "
                    "Compose for the new focal subject below. Do not copy the reference subject or pose."
                )
            else:
                guidance = "Use <Picture 1> for identity, colors, wardrobe and distinctive details. Recompose for the new camera angle."
                if shot["match_action"]:
                    tail = _extract_frame(previous, previous_frames - 1, prefix.with_suffix(".motion.png"))
                    references.append(_frame_asset(client, tail, prefix.with_suffix(".motion.json")))
                    guidance += " Use <Picture 2> for the current pose, motion direction and lighting."
            prompt = f"{guidance} {prompt}"
            options.update(profile_id=EDIT_PROFILE[1], reference_images=references)
        ai_nodes_tasks.generate_image(
            client, prompt, image, size="1024x1024",
            receipt_path=prefix.with_suffix(".anchor.json"), deadline_seconds=_WAIT_PER_SHOT, **options,
        )
    width, height = aspect.to_resolution()
    scale = 1024 / max(width, height)
    temporary = prefix.with_suffix(".first.part.png")
    try:
        with Image.open(image) as still:
            ImageOps.fit(still.convert("RGB"), (round(width * scale), round(height * scale))).save(temporary)
        temporary.replace(frame)
    finally:
        temporary.unlink(missing_ok=True)
    return frame


def _render_shot(client, folder, shot, index, previous, previous_frames, aspect, fit, speed, seed, video_model):
    prefix = folder / f"shot-{index:03}"
    output = prefix.with_suffix(".mp4")
    frames = shot["end_frame"] - shot["start_frame"]
    if output.is_file():
        return output
    source = prefix.with_suffix(".source.mp4")
    if not source.is_file():
        transition = shot.get("transition") or ("cut" if shot.get("cut") else "continue")
        logger.info(f"AI Nodes {video_model.value} {folder.name}, shot {index}: {transition}, {shot['seconds']}s, {aspect.value}")
        if video_model in HYPERFLOW_PROFILES:
            capability_id, profile_id = HYPERFLOW_PROFILES[video_model]
            # The public profile fixes duration, aspect and mode. Only send editable parameters.
            options = {"capability_id": capability_id, "seconds": None}
        elif shot.get("transition") == "cut" and aspect == VideoAspect.landscape:
            profile_id, options = TEXT_VIDEO_PROFILE[1], {"seconds": shot["seconds"]}
        else:
            frame = _conditioned_frame(
                client, folder, prefix, shot, transition, previous, previous_frames, aspect, seed,
            )
            first_frame = _frame_asset(client, frame, prefix.with_suffix(".first.json"))
            profile_id = VIDEO_PROFILE[1]
            options = {"seconds": shot["seconds"], "first_frame": first_frame, "aspect_ratio": aspect.value}
        ai_nodes_tasks.generate_video(
            client, shot["prompt"], source, profile_id=profile_id, seed=seed,
            receipt_path=prefix.with_suffix(".video.json"), deadline_seconds=_WAIT_PER_SHOT, **options,
        )
    _normalize_shot(source, output, frames, aspect.to_resolution(), fit, speed)
    return output


def plan_path(task_dir):
    return Path(task_dir) / "ai-nodes-h3" / "plan.json"


def generate_materials(client, task_id, task_dir, params, script, subtitle_path, audio_duration, video_terms, progress_callback=None):
    aspect = VideoAspect(params.video_aspect)
    fit = VideoFitMode(params.video_fit_mode)
    speed = utils.normalize_clip_speed(params.video_clip_speed)
    subject = (params.video_subject or "").strip()
    model = params.ai_nodes_video_model
    _validate_video_aspect(model, aspect)
    source_seconds = (5,) if model in HYPERFLOW_PROFILES else (4, 5)
    path = plan_path(task_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    timeline = plan_timeline(
        script or subject, subtitle_path, audio_duration, params.video_clip_duration, speed, source_seconds=source_seconds,
    )
    identity = hashlib.sha256(json.dumps(
        [timeline, subject, video_terms, aspect.value, fit.value, speed],
        ensure_ascii=False, sort_keys=True,
    ).encode()).hexdigest()

    try:
        with FileLock(path.parent / "generation.lock", timeout=0):
            if path.exists():
                plan = _load_plan(path, model)
                if plan["identity"] != identity:
                    raise ValueError("Narration or render settings changed since the AI Nodes plan was saved.")
                timeline = plan["shots"]
            else:
                timeline = _shot_prompts(timeline, subject, video_terms, aspect.value,
                                         reference_frames=model not in HYPERFLOW_PROFILES)
                ai_nodes_tasks.write_receipt(path, {"identity": identity, "video_model": model.value, "shots": timeline}, create=True)
            materials = []
            for variant in range(1, params.video_count + 1):
                folder = path.parent / f"video-{variant:02}"
                folder.mkdir(exist_ok=True)
                previous, previous_frames = None, 0
                for index, shot in enumerate(timeline, start=1):
                    seed = int.from_bytes(hashlib.sha256(f"{task_id}:{variant}:{index}".encode()).digest()[:4], "big") % (2 ** 31)
                    clip = _render_shot(client, folder, shot, index, previous, previous_frames, aspect, fit, speed, seed, model)
                    previous, previous_frames = clip, shot["end_frame"] - shot["start_frame"]
                    materials.append(str(clip))
                    if progress_callback:
                        progress_callback(len(materials) / (len(timeline) * params.video_count))
            return materials
    except Timeout as error:
        raise ValueError("This H3 timeline is already being generated.") from error


def combine_materials(task_dir, index, combined_video_path, threads):
    path = plan_path(task_dir)
    timeline = json.loads(path.read_text(encoding="utf-8"))["shots"]
    folder = path.parent / f"video-{index:02}"
    shots = [folder / f"shot-{number:03}.mp4" for number in range(1, len(timeline) + 1)]
    if not shots or not all(shot.is_file() for shot in shots):
        raise ValueError("The planned H3 timeline is incomplete.")
    return video.concat_video_clips_with_ffmpeg(
        [str(shot) for shot in shots], combined_video_path, threads, os.path.dirname(combined_video_path) or ".",
    )
