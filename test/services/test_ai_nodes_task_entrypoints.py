from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import call, patch

import cli
from app.models.ai_nodes_video import AINodesVideoModel
from app.models.schema import TaskVideoRequest, VideoParams
from app.services import task
from app.services.ai_nodes_tasks import AINodesTaskError
from app.services.state import MemoryState


class TestAINodesTaskEntrypoints(TestCase):
    def test_image_material_uses_one_remote_source_and_existing_render(self):
        params = VideoParams(video_subject="water", video_source="ai_nodes_image", video_aspect="16:9")
        with TemporaryDirectory() as folder:
            image = Path(folder, "ai-nodes-image.png")
            with (
                patch.object(task.utils, "task_dir", return_value=folder),
                patch.object(task.ai_nodes_platform, "get_client", return_value="client"),
                patch.object(task.ai_nodes_tasks, "generate_image", return_value=image) as generate,
                patch.object(task.video, "render_image_zoom_video", return_value="clip.mp4") as render,
            ):
                result = task.get_video_materials("task", params, ["water wheel", "river"], 30)

        self.assertEqual(result, ["clip.mp4"])
        generate.assert_called_once_with(
            "client", "water wheel. Frame the subject for a 16:9 composition.", str(image),
            profile_id="minimax-h3-image-text", size="1024x1024",
            receipt_path=str(Path(folder, ".ai-nodes-material.json")),
            deadline_seconds=1800,
        )
        render.assert_called_once_with(
            str(image), clip_duration=params.video_clip_duration, image_motion=params.image_motion,
        )

    def test_video_material_failure_retains_admitted_remote_id(self):
        params = VideoParams(video_subject="water", video_source="ai_nodes_video")
        error = AINodesTaskError("task_wait_timeout", task_id="remote-job", submission_key="submitted")
        narration = "The river turns the water wheel."
        with (
            TemporaryDirectory() as folder,
            patch.object(task.utils, "task_dir", return_value=folder),
            patch.object(task.ai_nodes_platform, "get_client", return_value="client"),
            patch.object(task.ai_nodes_longform, "generate_materials", side_effect=error) as generate,
            patch.object(task.sm, "state", MemoryState()),
        ):
            self.assertIsNone(task.get_video_materials(
                "task", params, ["water wheel"], 30,
                video_script=narration, subtitle_path="captions.srt",
            ))
            state = task.sm.state.get_task("task")

        self.assertEqual(state["failed_stage"], "materials")
        self.assertEqual(state["ai_nodes_task_id"], "remote-job")
        self.assertEqual(state["ai_nodes_submission_key"], "submitted")
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(
            generate.call_args.args,
            ("client", "task", folder, params, narration, "captions.srt", 30, ["water wheel"]),
        )
        self.assertTrue(callable(generate.call_args.kwargs["progress_callback"]))

    def test_h3_outputs_use_their_planned_timeline_even_with_random_shuffle_selected(self):
        params = VideoParams(
            video_subject="water", video_source="ai_nodes_video", video_count=2, video_concat_mode="random",
            video_transition_mode="Shuffle", bgm_type="",
        )
        with (
            TemporaryDirectory() as folder,
            patch.object(task.utils, "task_dir", return_value=folder),
            patch.object(task.sm, "state", MemoryState()),
            patch.object(task.ai_nodes_longform, "combine_materials") as combine,
            patch.object(task._render_backend, "combine_videos") as generic_combine,
            patch.object(task._render_backend, "generate_video") as render,
        ):
            final, combined, warnings = task.generate_final_videos(
                "task", params, ["h3-shot-1.mp4", "h3-shot-2.mp4"],
                "narration.mp3", "captions.srt", 17,
            )

        self.assertEqual(combined, [str(Path(folder, f"combined-{i}.mp4")) for i in (1, 2)])
        self.assertEqual(final, [str(Path(folder, f"final-{i}.mp4")) for i in (1, 2)])
        self.assertEqual(combine.call_args_list, [
            call(folder, i, output, params.n_threads)
            for i, output in enumerate(combined, 1)
        ])
        generic_combine.assert_not_called()
        self.assertEqual([invocation.kwargs["audio_path"] for invocation in render.call_args_list],
                         ["narration.mp3", "narration.mp3"])
        self.assertEqual([invocation.kwargs["subtitle_path"] for invocation in render.call_args_list],
                         ["captions.srt", "captions.srt"])
        self.assertEqual(warnings, [])

    def test_cli_accepts_both_ai_nodes_material_sources(self):
        for source in ("ai_nodes_image", "ai_nodes_video"):
            with self.subTest(source=source):
                params = cli.build_video_params(cli.parse_args([
                    "--video-subject", "water", "--video-source", source,
                ]))
                self.assertEqual(params.video_source, source)

    def test_cli_and_api_accept_an_explicit_ai_nodes_video_model(self):
        args = cli.parse_args([
            "--video-subject", "water", "--video-source", "ai_nodes_video",
            "--video-aspect", "16:9", "--ai-nodes-video-model", "hyperflow-h3-flash",
        ])
        self.assertEqual(cli.build_video_params(args).ai_nodes_video_model, AINodesVideoModel.HYPERFLOW_H3_FLASH)
        self.assertEqual(TaskVideoRequest(video_subject="water").ai_nodes_video_model, AINodesVideoModel.MINIMAX_H3)
        self.assertEqual(TaskVideoRequest(video_subject="water", ai_nodes_video_model="hyperflow-h3").ai_nodes_video_model,
                         AINodesVideoModel.HYPERFLOW_H3)

    def test_hyperflow_portrait_rejected_before_model_work(self):
        params = VideoParams(video_subject="water", video_source="ai_nodes_video", ai_nodes_video_model="hyperflow-h3")
        with (
            TemporaryDirectory() as folder,
            patch.object(task.utils, "task_dir", return_value=folder),
            patch.object(task.sm, "state", MemoryState()),
            patch.object(task.ai_nodes_platform, "get_client", return_value="client"),
            patch.object(task.ai_nodes_tasks, "select_profile") as profile,
            patch.object(task, "generate_script") as script,
            patch.object(task, "generate_audio") as audio,
        ):
            result = task.start("task", params, stop_at="materials")
        self.assertEqual(result["failed_stage"], "preflight")
        self.assertIn("16:9", result["error"])
        profile.assert_not_called()
        script.assert_not_called()
        audio.assert_not_called()

    def test_unavailable_material_profile_fails_before_script_or_narration(self):
        params = VideoParams(video_subject="water", video_source="ai_nodes_video")
        with (
            TemporaryDirectory() as folder,
            patch.object(task.utils, "task_dir", return_value=folder),
            patch.object(task.sm, "state", MemoryState()),
            patch.object(task.ai_nodes_platform, "get_client", return_value="client"),
            patch.object(task.ai_nodes_tasks, "select_profile", side_effect=AINodesTaskError("capability_not_ready")) as profile,
            patch.object(task, "generate_script") as script,
            patch.object(task, "generate_audio") as audio,
        ):
            result = task.start("task", params, stop_at="materials")

        self.assertEqual(result["failed_stage"], "preflight")
        self.assertIn("capability_not_ready", result["error"])
        profile.assert_called_once_with("client", "media.video_generation.v2", "minimax-h3-keyframes-r3")
        script.assert_not_called()
        audio.assert_not_called()

    def test_asr_accepts_audio_without_a_subtitle_maker(self):
        params = VideoParams(video_subject="water", subtitle_display_mode="sentence")

        def write_subtitle(**kwargs):
            Path(kwargs["subtitle_file"]).write_text("1\n00:00:00,000 --> 00:00:02,000\nA line\n\n")

        with TemporaryDirectory() as folder:
            with (
                patch.object(task.utils, "task_dir", return_value=folder),
                patch.dict(task.config.app, {"subtitle_provider": "ai_nodes_platform"}),
                patch.object(task.subtitle, "create_ai_nodes_subtitle", side_effect=write_subtitle) as asr,
            ):
                result = task.generate_subtitle("task", params, "A line", None, "source.wav")
                self.assertEqual(result, str(Path(folder, "subtitle.srt")))
                self.assertIn("A line", Path(result).read_text())

        self.assertEqual(asr.call_args.kwargs["audio_file"], "source.wav")
        self.assertEqual(asr.call_args.kwargs["receipt_path"], str(Path(folder, ".ai-nodes-asr.json")))

    def test_unavailable_tts_profile_fails_before_spending_on_script(self):
        params = VideoParams(video_subject="water", voice_name="ai-nodes:test-voice")
        with (
            TemporaryDirectory() as folder,
            patch.object(task.utils, "task_dir", return_value=folder),
            patch.object(task.sm, "state", MemoryState()),
            patch.object(task.ai_nodes_platform, "get_client", return_value="client"),
            patch.object(task.voice, "ai_nodes_tts_profile_id", return_value="test-tts"),
            patch.object(
                task.ai_nodes_tasks, "select_profile", side_effect=AINodesTaskError("capability_not_ready")
            ) as profile,
            patch.object(task, "generate_script") as script,
        ):
            result = task.start("task", params, stop_at="audio")

        self.assertEqual(result["failed_stage"], "preflight")
        profile.assert_called_once_with("client", "speech.tts.v2", "test-tts")
        script.assert_not_called()

    def test_word_level_asr_fails_preflight_before_script_or_audio(self):
        params = VideoParams(video_subject="water", subtitle_display_mode="word_by_word")
        with (
            patch.dict(task.config.app, {"subtitle_provider": "ai_nodes_platform"}),
            patch.object(task.sm, "state", MemoryState()),
            patch.object(task, "generate_script") as script,
            patch.object(task, "generate_audio") as audio,
        ):
            result = task.start("task", params, stop_at="subtitle")

        self.assertEqual(result["failed_stage"], "preflight")
        self.assertIn("sentence", result["error"])
        script.assert_not_called()
        audio.assert_not_called()
