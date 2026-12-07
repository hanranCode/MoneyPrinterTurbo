"""AI Nodes Platform native v2 media task lifecycle."""

import errno
import hashlib
import json
import math
import os
import time
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from app.services.ai_nodes_platform import AINodesPlatformError


class AINodesTaskError(RuntimeError):
    """A failed task step, retaining the original operation identity for recovery."""

    def __init__(self, code, *, task_id=None, preflight_key=None, submission_key=None):
        self.code = code
        self.task_id = task_id
        self.preflight_key = preflight_key
        self.submission_key = submission_key
        recovery = [f"{name}={value}" for name, value in (
            ("task", task_id), ("preflight_key", preflight_key), ("submission_key", submission_key)
        ) if value]
        super().__init__(f"{code} ({', '.join(recovery)})" if recovery else code)


_PREFLIGHT_PENDING = {"pending", "queued", "accepted", "running", "canceling", "unknown"}
_TASK_PENDING = _PREFLIGHT_PENDING | {"submitting", "dispatching", "awaiting_archive"}


def _identifier(value, field):
    identifier = value.get(field) if isinstance(value, dict) else None
    if not isinstance(identifier, str) or not identifier:
        raise AINodesTaskError(f"invalid_{field}_receipt")
    return identifier


def discover_profiles(client, *, timeout=None):
    options = {"timeout": timeout} if timeout is not None else {}
    response = client.json_request("GET", "/api/v2/capabilities", **options)
    profiles = response.get("data") if isinstance(response, dict) else None
    if not isinstance(profiles, list):
        raise AINodesTaskError("invalid_capability_catalog")
    return [profile for profile in profiles if isinstance(profile, dict) and profile.get("executable") is True]


def select_profile(client, capability_id, profile_id=None):
    matching = [
        profile for profile in discover_profiles(client)
        if profile.get("id") == capability_id
        and (profile_id is None or profile.get("profile_id") == profile_id)
    ]
    if len(matching) != 1:
        raise AINodesTaskError("profile_selection_required" if matching else "capability_not_ready")
    _identifier(matching[0], "release_id")
    _identifier(matching[0], "profile_id")
    return matching[0]


def write_receipt(path, value, *, create=False):
    """Publish a private local receipt, optionally only if it does not exist."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        if create:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    if os.name != "nt":
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        except OSError as error:
            if error.errno not in {errno.EINVAL, errno.ENOTSUP}:
                raise
        finally:
            os.close(directory)


def _receipt_read(path, expected_digest):
    if path is None or not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AINodesTaskError("invalid_local_task_receipt") from error
    if not isinstance(value, dict) or value.get("input_digest") != expected_digest:
        raise AINodesTaskError("local_task_receipt_mismatch")
    for field in ("preflight_key", "submission_key", "state"):
        _identifier(value, field)
    return value


def _operation_receipt(response, name):
    value = response.get(name) if isinstance(response, dict) else None
    _identifier(value, "id")
    _identifier(value, "status")
    return value


def _post_once(client, endpoint, name, key, body, observe):
    try:
        response = client.json_request("POST", endpoint, payload=body, headers={"Idempotency-Key": key})
        return _operation_receipt(response, name)
    except (RuntimeError, OSError, ValueError) as error:
        if getattr(error, "retry_action", None) in {"correct_input", "retry_admission"}:
            raise
        try:
            return observe()
        except (RuntimeError, OSError, ValueError):
            identity = {"preflight_key" if name == "preflight" else "submission_key": key}
            raise AINodesTaskError(f"{name}_result_unknown", **identity) from error


def _wait(client, record, name, deadline, *, preflight_key=None, submission_key=None):
    identity = {"preflight_key": preflight_key, "submission_key": submission_key}
    pending = _PREFLIGHT_PENDING if name == "preflight" else _TASK_PENDING
    record_id = _identifier(record, "id")
    if name == "task":
        identity["task_id"] = record_id
    while record["status"] in pending:
        if name == "task" and record.get("archive_state") == "awaiting_recovery":
            raise AINodesTaskError("archive_recovery_required", **identity)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AINodesTaskError(f"{name}_wait_timeout", **identity)
        time.sleep(min(1, remaining))
        if time.monotonic() >= deadline:
            raise AINodesTaskError(f"{name}_wait_timeout", **identity)
        try:
            response = client.json_request("GET", f"/api/v2/{name}s/{quote(record_id, safe='')}")
            record = _operation_receipt(response, name)
        except (RuntimeError, OSError, ValueError) as error:
            raise AINodesTaskError(f"{name}_observation_failed", **identity) from error
        if record["id"] != record_id:
            raise AINodesTaskError(f"{name}_receipt_mismatch", **identity)
    if record["status"] != "completed" or record.get("valid") is False:
        raise AINodesTaskError(record.get("error_code") or f"{name}_{record['status']}", **identity)
    return record


def wait_for_task(client, task_id, *, deadline_seconds=900):
    """Resume observing a previously admitted task without a new submission."""
    record = _operation_receipt(
        client.json_request("GET", f"/api/v2/tasks/{quote(task_id, safe='')}"), "task"
    )
    if record["id"] != task_id:
        raise AINodesTaskError("task_receipt_mismatch", task_id=task_id)
    return _wait(client, record, "task", time.monotonic() + deadline_seconds)


def _observe_submission(client, submission_key):
    try:
        response = client.json_request("GET", f"/api/v2/submissions/{quote(submission_key, safe='')}")
        return _operation_receipt(response, "task")
    except (RuntimeError, OSError, ValueError) as error:
        raise AINodesTaskError("task_result_unknown", submission_key=submission_key) from error


def run_capability(
    client, capability_key, *, inputs=None, parameters=None, profile_id=None,
    deadline_seconds=900, receipt_path=None, submission_key=None,
):
    """Preflight, submit once, and wait for the platform's verified archive.

    An accepted or uncertain submission can only be observed. An explicit
    admission rejection can be retried with the original submission key.
    """
    if (isinstance(deadline_seconds, bool) or not isinstance(deadline_seconds, (int, float))
            or not math.isfinite(deadline_seconds) or deadline_seconds <= 0):
        raise ValueError("deadline_seconds must be finite and positive")
    deadline = time.monotonic() + deadline_seconds
    receipt_path = Path(receipt_path) if receipt_path is not None else None
    inputs, parameters = dict(inputs or {}), dict(parameters or {})
    if isinstance(inputs.get("text"), str):
        inputs["text"] = {"text": inputs["text"]}
    identity = [capability_key, profile_id, inputs, parameters, submission_key]
    input_digest = hashlib.sha256(json.dumps(
        identity, sort_keys=True, ensure_ascii=True, allow_nan=False
    ).encode()).hexdigest()

    receipt = _receipt_read(receipt_path, input_digest)
    if receipt is None:
        profile = select_profile(client, capability_key, profile_id)
        receipt = {
            "input_digest": input_digest,
            "preflight_key": uuid.uuid4().hex,
            "submission_key": submission_key or uuid.uuid4().hex,
            "state": "preflight",
        }
        try:
            write_receipt(receipt_path, receipt, create=True)
        except FileExistsError:
            receipt = _receipt_read(receipt_path, input_digest)
            if receipt is None:
                raise AINodesTaskError("invalid_local_task_receipt")
        else:
            return _submit_capability(client, capability_key, profile, inputs, parameters,
                                      receipt, receipt_path, deadline)
    if receipt["state"] == "admission_rejected":
        profile = select_profile(client, capability_key, profile_id)
        receipt.update(preflight_key=uuid.uuid4().hex, state="preflight")
        write_receipt(receipt_path, receipt)
        return _submit_capability(client, capability_key, profile, inputs, parameters,
                                  receipt, receipt_path, deadline)
    if receipt["state"] != "submission":
        raise AINodesTaskError("original_preflight_requires_review", preflight_key=receipt["preflight_key"])
    task = _observe_submission(client, receipt["submission_key"])
    return _wait(client, task, "task", deadline, submission_key=receipt["submission_key"])


def _submit_capability(client, capability_key, profile, inputs, parameters, receipt, path, deadline):
    preflight_key, submission_key = receipt["preflight_key"], receipt["submission_key"]
    release_id, profile_id = profile["release_id"], profile["profile_id"]
    body = dict(capability_id=capability_key, release_id=release_id, profile_id=profile_id,
                inputs=inputs, parameters=parameters)

    def observe_preflight():
        response = client.json_request("GET", "/api/v2/preflights", params={"key": preflight_key})
        return _operation_receipt(response, "preflight")

    preflight = _post_once(client, "/api/v2/preflights", "preflight", preflight_key, body, observe_preflight)
    preflight = _wait(client, preflight, "preflight", deadline, preflight_key=preflight_key)
    if (preflight.get("release_id", release_id) != release_id
            or preflight.get("profile_id", profile_id) != profile_id):
        raise AINodesTaskError("preflight_receipt_mismatch", preflight_key=preflight_key)
    fingerprint = preflight.get("preflight_fingerprint") or preflight.get("fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise AINodesTaskError("invalid_preflight_fingerprint", preflight_key=preflight_key)
    if time.monotonic() >= deadline:
        raise AINodesTaskError("preflight_wait_timeout", preflight_key=preflight_key)

    body = {**body, "preflight_id": preflight["id"], "preflight_fingerprint": fingerprint}
    receipt["state"] = "submission"
    write_receipt(path, receipt)
    try:
        task = _post_once(client, "/api/v2/tasks", "task", submission_key, body,
                          lambda: _observe_submission(client, submission_key))
    except AINodesPlatformError as error:
        if error.status == 429 and error.phase == "admission" and error.retry_action == "retry_admission":
            receipt["state"] = "admission_rejected"
            write_receipt(path, receipt)
        raise
    return _wait(client, task, "task", deadline, submission_key=submission_key)


def download_artifact(client, task, key, destination, *, max_bytes=300_000_000):
    artifacts = task.get("artifacts") if isinstance(task, dict) and task.get("status") == "completed" else None
    if not isinstance(artifacts, list):
        raise AINodesTaskError("task_archive_not_ready")
    matches = [artifact for artifact in artifacts if isinstance(artifact, dict) and artifact.get("key") == key]
    if len(matches) != 1 or matches[0].get("status") != "ready":
        raise AINodesTaskError("artifact_not_ready", task_id=task.get("id"))
    artifact = matches[0]
    asset_id = _identifier(artifact, "asset_id")
    try:
        return client.download_asset(asset_id, destination, max_bytes=max_bytes)
    except (OSError, AINodesPlatformError) as error:
        raise AINodesTaskError("artifact_download_failed", task_id=task.get("id")) from error


def generate_image(
    client, prompt, destination, *, profile_id="minimax-h3-image-text", size=None,
    reference_images=None, seed=None, deadline_seconds=900, receipt_path=None,
):
    """Generate an archived PNG, optionally from existing reference asset IDs."""
    inputs = {}
    if reference_images:
        inputs["reference_images"] = [{"asset_id": asset_id} for asset_id in reference_images]
    parameters = {"prompt": prompt}
    if size:
        parameters["size"] = size
    if seed is not None:
        parameters["seed"] = seed
    task = run_capability(client, "media.image_generation.h3.v2", profile_id=profile_id,
                          inputs=inputs, parameters=parameters, deadline_seconds=deadline_seconds,
                          receipt_path=receipt_path)
    return download_artifact(client, task, "primary", destination, max_bytes=100_000_000)


def generate_video(
    client, prompt, destination, *, profile_id="minimax-h3-text", seconds=4,
    first_frame=None, aspect_ratio=None, seed=None, deadline_seconds=900, receipt_path=None,
    capability_id="media.video_generation.v2",
):
    """Generate an archived MP4, optionally from an existing first-frame asset ID."""
    inputs = {"first_frame": {"asset_id": first_frame}} if first_frame is not None else {}
    parameters = {"prompt": prompt}
    if seconds is not None:
        parameters["seconds"] = seconds
    if aspect_ratio is not None:
        parameters["aspect_ratio"] = aspect_ratio
    if seed is not None:
        parameters["seed"] = seed
    task = run_capability(client, capability_id, profile_id=profile_id,
                          inputs=inputs, parameters=parameters,
                          deadline_seconds=deadline_seconds, receipt_path=receipt_path)
    return download_artifact(client, task, "primary", destination, max_bytes=200_000_000)
