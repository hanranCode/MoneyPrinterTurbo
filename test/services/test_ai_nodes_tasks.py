import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.services import ai_nodes_tasks
from app.services.ai_nodes_platform import AINodesPlatformError


class StubClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.downloads = []

    def json_request(self, method, path, **options):
        self.requests.append((method, path, options))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def download_asset(self, asset_id, destination, *, max_bytes):
        self.downloads.append((asset_id, Path(destination), max_bytes))
        return Path(destination)


def catalog(capability_id, profile_id="test-profile"):
    return {"data": [{
        "id": capability_id, "profile_id": profile_id, "release_id": "release-1", "executable": True,
    }]}


def preflight(status="completed"):
    return {"preflight": {"id": "preflight-1", "status": status, "preflight_fingerprint": "fp-1"}}


def task(status="completed"):
    return {"task": {
        "id": "task-1", "status": status,
        "artifacts": [{"key": "primary", "asset_id": "asset-1", "status": "ready",
                       "content_url": "https://untrusted.example/asset-1"}],
    }}


class NativeTaskTest(unittest.TestCase):
    @patch.object(ai_nodes_tasks.time, "sleep")
    def test_full_preflight_submit_archive_and_same_origin_download(self, _sleep):
        capability = "media.video_generation.v2"
        client = StubClient(catalog(capability, "minimax-h3-first-frame"), preflight("queued"),
                            preflight(), task("awaiting_archive"), task())
        result = ai_nodes_tasks.generate_video(
            client, "A seedling grows", "/tmp/sample.mp4",
            profile_id="minimax-h3-first-frame", seconds=5, first_frame="source-1",
        )

        self.assertEqual(result, Path("/tmp/sample.mp4"))
        self.assertEqual(client.downloads, [("asset-1", result, 200_000_000)])
        self.assertEqual([(method, path) for method, path, _ in client.requests], [
            ("GET", "/api/v2/capabilities"), ("POST", "/api/v2/preflights"),
            ("GET", "/api/v2/preflights/preflight-1"), ("POST", "/api/v2/tasks"),
            ("GET", "/api/v2/tasks/task-1"),
        ])
        preflight_options, task_options = client.requests[1][2], client.requests[3][2]
        self.assertNotEqual(preflight_options["headers"]["Idempotency-Key"],
                            task_options["headers"]["Idempotency-Key"])
        self.assertEqual(task_options["payload"], {
            "capability_id": capability, "release_id": "release-1", "profile_id": "minimax-h3-first-frame",
            "inputs": {"first_frame": {"asset_id": "source-1"}},
            "parameters": {"prompt": "A seedling grows", "seconds": 5},
            "preflight_id": "preflight-1", "preflight_fingerprint": "fp-1",
        })

    def test_lost_submission_response_recovers_original_key(self):
        capability = "media.image_generation.h3.v2"
        client = StubClient(catalog(capability), preflight(), TimeoutError(), task())
        actual = ai_nodes_tasks.run_capability(client, capability, submission_key="original-key")

        self.assertEqual(actual["id"], "task-1")
        self.assertEqual(client.requests[-2][2]["headers"]["Idempotency-Key"], "original-key")
        self.assertEqual(client.requests[-1][:2], ("GET", "/api/v2/submissions/original-key"))
        self.assertEqual(sum(path == "/api/v2/tasks" for _, path, _ in client.requests), 1)

    def test_lost_preflight_response_queries_same_key(self):
        capability = "speech.tts.v2"
        client = StubClient(catalog(capability), TimeoutError(), preflight(), task())
        ai_nodes_tasks.run_capability(client, capability, inputs={"text": "hello"})

        first = client.requests[1][2]
        self.assertEqual(first["payload"]["inputs"], {"text": {"text": "hello"}})
        self.assertEqual(client.requests[2], (
            "GET", "/api/v2/preflights", {"params": {"key": first["headers"]["Idempotency-Key"]}},
        ))

    def test_existing_receipt_only_observes_original_task(self):
        capability = "speech.tts.v2"
        with TemporaryDirectory() as directory:
            receipt = Path(directory) / "receipt.json"
            inputs = {"text": {"text": "Sample without credentials"}}
            first_client = StubClient(catalog(capability), preflight(), TimeoutError(), TimeoutError())
            with self.assertRaises(ai_nodes_tasks.AINodesTaskError) as error:
                ai_nodes_tasks.run_capability(first_client, capability, inputs=inputs, receipt_path=receipt)

            saved = json.loads(receipt.read_text())
            self.assertEqual(error.exception.submission_key, saved["submission_key"])
            self.assertEqual(saved["state"], "submission")
            self.assertNotIn("Sample without credentials", receipt.read_text())
            if os.name != "nt":
                self.assertEqual(receipt.stat().st_mode & 0o777, 0o600)

            resumed = StubClient(task())
            self.assertEqual(ai_nodes_tasks.run_capability(
                resumed, capability, inputs=inputs, receipt_path=receipt
            )["id"], "task-1")
            self.assertEqual(resumed.requests, [("GET", f"/api/v2/submissions/{saved['submission_key']}", {})])
            with self.assertRaisesRegex(ai_nodes_tasks.AINodesTaskError, "local_task_receipt_mismatch"):
                ai_nodes_tasks.run_capability(
                    StubClient(), capability, inputs={"text": "Different request"}, receipt_path=receipt,
                )

    def test_admission_retry_keeps_submission_key_even_when_retry_response_is_lost(self):
        capability = "media.video_generation.v2"
        rejected = AINodesPlatformError(
            "Rate limit reached before admission", status=429,
            phase="admission", retry_action="retry_admission",
        )
        fresh_preflight = {
            "preflight": {"id": "preflight-2", "status": "completed", "preflight_fingerprint": "fp-2"},
        }
        with TemporaryDirectory() as directory:
            receipt = Path(directory) / "shot.json"
            parameters = {"prompt": "Rain crosses a bridge", "seconds": 4}
            first = StubClient(catalog(capability), preflight(), rejected)
            with self.assertRaises(AINodesPlatformError):
                ai_nodes_tasks.run_capability(
                    first, capability, parameters=parameters, receipt_path=receipt,
                )
            original = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(original["state"], "admission_rejected")
            key = original["submission_key"]
            self.assertEqual(first.requests[-1][2]["headers"]["Idempotency-Key"], key)

            retry = StubClient(catalog(capability), fresh_preflight, TimeoutError(), TimeoutError())
            with self.assertRaisesRegex(ai_nodes_tasks.AINodesTaskError, "task_result_unknown") as error:
                ai_nodes_tasks.run_capability(
                    retry, capability, parameters=parameters, receipt_path=receipt,
                )
            self.assertEqual(error.exception.submission_key, key)
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved["state"], "submission")
            self.assertNotEqual(saved["preflight_key"], original["preflight_key"])
            self.assertEqual(saved["submission_key"], key)
            self.assertEqual([(method, path) for method, path, _ in retry.requests], [
                ("GET", "/api/v2/capabilities"), ("POST", "/api/v2/preflights"),
                ("POST", "/api/v2/tasks"), ("GET", f"/api/v2/submissions/{key}"),
            ])
            self.assertEqual(
                retry.requests[2][2],
                {
                    "headers": {"Idempotency-Key": key},
                    "payload": {
                        **first.requests[-1][2]["payload"],
                        "preflight_id": "preflight-2", "preflight_fingerprint": "fp-2",
                    },
                },
            )

            observation = StubClient(task())
            self.assertEqual(ai_nodes_tasks.run_capability(
                observation, capability, parameters=parameters, receipt_path=receipt,
            )["id"], "task-1")
            self.assertEqual(observation.requests, [("GET", f"/api/v2/submissions/{key}", {})])

    def test_generic_rate_limit_advice_cannot_authorize_a_second_post(self):
        capability = "media.video_generation.v2"
        rejected = AINodesPlatformError(
            "Rate limit from a gateway", status=429, phase="request", retry_action="retry_admission",
        )
        with TemporaryDirectory() as directory:
            receipt = Path(directory) / "shot.json"
            first = StubClient(catalog(capability), preflight(), rejected)
            with self.assertRaises(AINodesPlatformError):
                ai_nodes_tasks.run_capability(first, capability, receipt_path=receipt)
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved["state"], "submission")

            observation = StubClient(task())
            ai_nodes_tasks.run_capability(observation, capability, receipt_path=receipt)
            self.assertEqual(observation.requests, [
                ("GET", f"/api/v2/submissions/{saved['submission_key']}", {}),
            ])

    def test_ambiguous_profiles_require_explicit_selection(self):
        capability = "media.video_generation.v2"
        profiles = catalog(capability, "text")["data"] + catalog(capability, "first-frame")["data"]
        client = StubClient({"data": profiles})
        with self.assertRaisesRegex(ai_nodes_tasks.AINodesTaskError, "profile_selection_required"):
            ai_nodes_tasks.run_capability(client, capability)
        self.assertEqual(len(client.requests), 1)

    def test_no_submission_after_preflight_rejection(self):
        capability = "media.video_generation.v2"
        client = StubClient(catalog(capability), preflight("failed"))
        with self.assertRaisesRegex(ai_nodes_tasks.AINodesTaskError, "preflight_failed"):
            ai_nodes_tasks.run_capability(client, capability)
        self.assertEqual(len(client.requests), 2)

    def test_never_downloads_incomplete_archive(self):
        client = StubClient()
        with self.assertRaisesRegex(ai_nodes_tasks.AINodesTaskError, "task_archive_not_ready"):
            ai_nodes_tasks.download_artifact(client, task("awaiting_archive")["task"], "primary", "out.mp4")
        self.assertEqual(client.downloads, [])
