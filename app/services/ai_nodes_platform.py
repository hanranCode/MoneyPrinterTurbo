"""HTTP transport for an application-scoped AI Nodes Platform integration."""

import hashlib
import ipaddress
import json
import mimetypes
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import quote, urlsplit

import requests


_JSON_LIMIT = 16 * 1024 ** 2
_CHUNK_SIZE = 1024 ** 2
_CODE = re.compile(r"[a-zA-Z0-9_.-]{1,100}")
_SHA256 = re.compile(r"[a-f0-9]{64}")
_AUDIO_MIMES = {
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
}


class AINodesPlatformError(RuntimeError):
    def __init__(self, message, *, code=None, status=None, phase=None, retry_action=None, call_id=None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.phase = phase
        self.retry_action = retry_action
        self.call_id = call_id


def _is_loopback(hostname):
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _asset_path(asset_id):
    if not isinstance(asset_id, str) or not _CODE.fullmatch(asset_id) or asset_id in {".", ".."}:
        raise AINodesPlatformError("AI Nodes Platform returned an invalid asset ID.")
    return "/api/v2/assets/" + quote(asset_id, safe="")


def _read_json(response):
    try:
        body = bytearray()
        for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
            body.extend(chunk)
            if len(body) > _JSON_LIMIT:
                raise AINodesPlatformError("AI Nodes Platform returned an oversized response.")
        payload = json.loads(body)
    except (ValueError, UnicodeError) as error:
        raise AINodesPlatformError("AI Nodes Platform returned invalid JSON.") from error
    if not isinstance(payload, dict):
        raise AINodesPlatformError("AI Nodes Platform returned an invalid document.")
    return payload


class AINodesClient:
    def __init__(self, base_url, api_key, app_id, gateway_authorization=""):
        url = urlsplit(base_url.rstrip("/"))
        if (
            not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.path not in {"", "/"}
            or (url.scheme != "https" and not (url.scheme == "http" and _is_loopback(url.hostname)))
        ):
            raise AINodesPlatformError("AI_NODES_BASE_URL must be an HTTPS origin.")
        self.base_url = url.geturl().rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}", "X-App-Id": app_id}
        if gateway_authorization:
            self._headers["X-AI-Nodes-Gateway-Authorization"] = gateway_authorization

    def _request(self, method, path, *, headers=None, timeout=None, **kwargs):
        parsed = urlsplit(path)
        if parsed.scheme or parsed.netloc or parsed.fragment or not parsed.path.startswith(("/v1/", "/api/v2/")):
            raise AINodesPlatformError("AI Nodes Platform requires a relative API path.")
        try:
            response = requests.request(
                method, self.base_url + path,
                headers={**(headers or {}), **self._headers},
                allow_redirects=False, stream=True, timeout=(8, 60) if timeout is None else timeout,
                **kwargs,
            )
        except requests.RequestException as error:
            raise AINodesPlatformError("Could not reach AI Nodes Platform.", code="connection_error") from error
        if 200 <= response.status_code < 300:
            return response
        with response:
            error_fields = {}
            if response.headers.get("Content-Type", "").startswith("application/json"):
                try:
                    document = _read_json(response)
                    detail = document.get("error") or document.get("detail")
                    error_fields = detail if isinstance(detail, dict) else {"code": detail}
                except (AINodesPlatformError, requests.RequestException):
                    pass
            safe_fields = {
                name: value
                for name in ("code", "phase", "retry_action", "call_id")
                if isinstance(value := error_fields.get(name), str) and _CODE.fullmatch(value)
            }
            code = safe_fields.get("code")
            suffix = f" ({code})" if code else ""
            raise AINodesPlatformError(
                f"AI Nodes Platform returned HTTP {response.status_code}{suffix}.",
                status=response.status_code,
                **safe_fields,
            )

    def json_request(self, method, path, *, payload=None, params=None, headers=None, files=None, timeout=None):
        try:
            with self._request(
                method, path, headers=headers, params=params, json=payload if files is None else None,
                files=files, data=payload if files is not None else None, timeout=timeout,
            ) as response:
                return _read_json(response)
        except requests.RequestException as error:
            raise AINodesPlatformError("AI Nodes Platform response was interrupted.", code="connection_error") from error

    def get_asset(self, asset_id):
        return self.json_request("GET", _asset_path(asset_id)).get("asset") or {}

    def submit_speech(self, payload):
        # A successful sync response already has a verified platform archive.
        # Record its IDs before downloading it through the normal asset API.
        with self._request("POST", "/v1/audio/speech", json=payload, timeout=(8, 120)) as response:
            call_id = response.headers.get("X-Platform-Call-Id", "")
            asset_id = response.headers.get("X-Platform-Asset-Id", "")
            if not _CODE.fullmatch(call_id):
                raise AINodesPlatformError("AI Nodes Platform returned no valid speech call ID.")
            try:
                _asset_path(asset_id)
            except AINodesPlatformError as error:
                raise AINodesPlatformError(str(error), call_id=call_id) from error
            return call_id, asset_id

    def upload_asset(self, source, *, on_reserved=None, asset_id=None):
        source = Path(source)
        if not source.is_file() or (size := source.stat().st_size) < 1:
            raise AINodesPlatformError("AI Nodes Platform requires a nonempty input file.")
        mime = _AUDIO_MIMES.get(source.suffix.lower()) or mimetypes.guess_type(source.name)[0]
        if not mime:
            raise AINodesPlatformError("AI Nodes Platform could not identify the input file's MIME type.")
        if asset_id is None:
            initial = self.json_request(
                "POST", "/api/v2/assets", payload={"name": source.name, "mime": mime, "bytes": size},
            ).get("asset") or {}
            asset_id = initial.get("id")
            path = _asset_path(asset_id)
            if on_reserved is not None:
                on_reserved(asset_id)
            asset = None
        else:
            path = _asset_path(asset_id)
            asset = self.get_asset(asset_id)
        with source.open("rb") as file:
            checksum = hashlib.file_digest(file, "sha256").hexdigest()
            if not asset or asset.get("status") != "ready":
                file.seek(0)
                try:
                    with self._request(
                        "PUT", path + "/content", headers={"Content-Type": mime, "Content-Length": str(size)},
                        data=file, timeout=(8, 180),
                    ) as response:
                        asset = _read_json(response).get("asset") or {}
                except (AINodesPlatformError, requests.RequestException) as error:
                    # A lost response may already have finalized this same upload.
                    if getattr(error, "status", None) in {400, 401, 403, 413, 422, 429}:
                        raise
                    asset = self.get_asset(asset_id)
        if (
            asset.get("id") != asset_id or asset.get("status") != "ready"
            or asset.get("bytes") != size or asset.get("sha256") != checksum
        ):
            raise AINodesPlatformError(f"AI Nodes Platform did not verify uploaded asset {asset_id}.")
        return asset_id

    def download_asset(self, asset_id, destination, *, max_bytes=512 * 1024 ** 2):
        path = _asset_path(asset_id)
        asset = self.get_asset(asset_id)
        size, checksum = asset.get("bytes"), asset.get("sha256")
        if (
            asset.get("id") != asset_id or asset.get("status") != "ready"
            or type(size) is not int or not 0 < size <= max_bytes
            or not isinstance(checksum, str) or not _SHA256.fullmatch(checksum)
        ):
            raise AINodesPlatformError("AI Nodes Platform asset metadata could not be verified.")
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, local_path = tempfile.mkstemp(prefix=".ai-nodes-", dir=destination.parent)
        temporary = Path(local_path)
        received, digest = 0, hashlib.sha256()
        try:
            with os.fdopen(fd, "wb") as output, self._request(
                "GET", path + "/content", timeout=(8, 180),
            ) as response:
                for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                    received += len(chunk)
                    if received > size:
                        raise AINodesPlatformError("AI Nodes Platform asset exceeded its declared size.")
                    digest.update(chunk)
                    output.write(chunk)
            if received != size or digest.hexdigest() != checksum:
                raise AINodesPlatformError("AI Nodes Platform asset failed integrity verification.")
            temporary.replace(destination)
            return destination
        except requests.RequestException as error:
            raise AINodesPlatformError("AI Nodes Platform asset download was interrupted.") from error
        finally:
            temporary.unlink(missing_ok=True)


def _settings():
    names = ("AI_NODES_BASE_URL", "AI_NODES_API_KEY", "AI_NODES_APP_ID")
    return [os.environ.get(name, "").strip() for name in names]


def configured():
    return all(_settings())


def get_client():
    settings = _settings()
    if not all(settings):
        raise AINodesPlatformError(
            "Set AI_NODES_BASE_URL, AI_NODES_APP_ID and AI_NODES_API_KEY to use AI Nodes Platform."
        )
    return AINodesClient(*settings, os.environ.get("AI_NODES_GATEWAY_AUTHORIZATION", "").strip())
