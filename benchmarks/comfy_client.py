"""Shared stdlib-only ComfyUI HTTP client, bounded polling, and timing helpers.

Uses only the Python standard library so benchmark scripts can run in minimal
environments (e.g. benchmarks/suite.sh requires stdlib-only python3).
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, NoReturn


class ComfyClientError(Exception):
    """Base exception for ComfyUI client failures."""

    def __init__(
        self,
        message: str,
        *,
        status: str = "client_error",
        exit_code: int = 1,
        status_code: int | None = None,
        body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.exit_code = exit_code
        self.status_code = status_code
        self.body = body


class ComfyHTTPError(ComfyClientError):
    """HTTP error response from ComfyUI."""

    def __init__(self, status_code: int, body: str, url: str) -> None:
        snippet = body.strip().replace("\n", " ")[:300]
        msg = f"HTTP {status_code} from {url}" + (f": {snippet}" if snippet else "")
        super().__init__(
            msg,
            status="http_error",
            exit_code=1,
            status_code=status_code,
            body=body,
        )


class ComfyConnectionError(ComfyClientError):
    """Network or connection failure reaching ComfyUI."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status="connection_error", exit_code=1)


class ComfyTimeoutError(ComfyClientError):
    """Request or polling timeout waiting on ComfyUI."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status="timeout", exit_code=4)


class ComfyJSONError(ComfyClientError):
    """Malformed or unexpected JSON returned by ComfyUI."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status="invalid_json", exit_code=1)


@dataclass(frozen=True)
class ExecutionInfo:
    """Extracted execution status, server-side duration, and error details."""

    status_str: str | None
    server_s: float | None
    error_messages: list[str] = field(default_factory=list)
    error_type: str = ""
    error_message: str = ""
    raw_messages: list[Any] = field(default_factory=list)

    @property
    def is_error(self) -> bool:
        return self.status_str == "error"

    def format_error(self, max_msg_len: int = 600) -> str:
        """Format execution_error as '<type>: <message>' or '' when no error exists."""
        if not self.error_type and not self.error_message:
            return ""
        return f"{self.error_type}: {self.error_message[:max_msg_len]}"


_ALLOWED_SCHEMES = ("http", "https")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject all HTTP 3xx redirects instead of following them."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if fp is not None:
            try:
                fp.close()
            except Exception:
                pass
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP {code} redirect is not allowed",
            headers,
            None,
        )

    def http_error_302(self, req, fp, code, msg, headers):
        if fp is not None:
            try:
                fp.close()
            except Exception:
                pass
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP {code} redirect is not allowed",
            headers,
            None,
        )

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _build_http_opener() -> urllib.request.OpenerDirector:
    """Create an HTTP/HTTPS-only opener that refuses redirects and non-HTTP schemes."""
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPSHandler(),
        _NoRedirectHandler(),
        urllib.request.HTTPErrorProcessor(),
        urllib.request.HTTPDefaultErrorHandler(),
    ):
        opener.add_handler(handler)
    return opener


_HTTP_OPENER = _build_http_opener()


def normalize_host(host: str) -> str:
    """Validate and normalize an http(s) host URL without a trailing slash."""
    if not isinstance(host, str) or not host:
        raise ComfyConnectionError("host URL must be a non-empty string")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in host):
        raise ComfyConnectionError(f"invalid host URL {host!r}: contains whitespace or control characters")

    try:
        parsed = urllib.parse.urlsplit(host)
    except ValueError as exc:
        raise ComfyConnectionError(f"invalid host URL {host!r}: {exc}") from exc

    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise ComfyConnectionError(
            f"unsupported URL scheme {parsed.scheme!r} in host {host!r}; only http and https are allowed"
        )
    if not parsed.hostname:
        raise ComfyConnectionError(f"missing hostname in host URL {host!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ComfyConnectionError(f"embedded credentials are not allowed in host URL {host!r}")
    if parsed.query or parsed.fragment or "?" in host or "#" in host:
        raise ComfyConnectionError(f"query strings and fragments are not allowed in host URL {host!r}")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ComfyConnectionError(f"invalid port in host URL {host!r}: {exc}") from exc

    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _validate_prompt_id(prompt_id: Any) -> str:
    """Validate that prompt_id is a safe single path segment."""
    if not isinstance(prompt_id, str) or not prompt_id:
        raise ComfyJSONError("invalid prompt_id: must be a non-empty string")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in prompt_id):
        raise ComfyJSONError(f"invalid prompt_id {prompt_id!r}: contains whitespace or control characters")
    if "/" in prompt_id or "\\" in prompt_id or prompt_id in (".", "..") or ".." in prompt_id:
        raise ComfyJSONError(f"invalid prompt_id {prompt_id!r}: path separators and traversal segments are not allowed")
    return prompt_id


def _build_url(host: str, path: str) -> str:
    base = normalize_host(host)
    if not path.startswith("/"):
        path = "/" + path
    return f"{base}{path}"


def _positive_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise ComfyClientError(
            f"invalid environment variable {name}={raw!r}: expected a positive number",
            status="config_error",
            exit_code=2,
        ) from exc
    if val <= 0:
        raise ComfyClientError(
            f"invalid environment variable {name}={raw!r}: must be > 0",
            status="config_error",
            exit_code=2,
        )
    return val


def request_json(
    host: str,
    path: str,
    *,
    data: dict[str, Any] | None = None,
    timeout: float = 60.0,
    max_error_body: int = 2000,
) -> Any:
    """Send an HTTP GET or JSON POST request to ComfyUI and decode the JSON response."""
    url = _build_url(host, path)
    payload = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}

    try:
        req = urllib.request.Request(url, data=payload, headers=headers)
    except ValueError as exc:
        raise ComfyConnectionError(f"invalid URL {url!r}: {exc}") from exc

    try:
        with _HTTP_OPENER.open(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            body = ""
        else:
            try:
                body = exc.read().decode("utf-8", errors="replace")[:max_error_body]
            except Exception:
                body = ""
        try:
            exc.close()
        except Exception:
            pass
        raise ComfyHTTPError(exc.code, body, url) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise ComfyTimeoutError(f"request timed out after {timeout:g}s for {url}") from exc
        raise ComfyConnectionError(f"failed to connect to {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ComfyTimeoutError(f"request timed out after {timeout:g}s for {url}") from exc
    except OSError as exc:
        raise ComfyConnectionError(f"network error for {url}: {exc}") from exc

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ComfyJSONError(f"invalid UTF-8 response from {url}: {exc}") from exc

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        snippet = text.strip().replace("\n", " ")[:200]
        raise ComfyJSONError(
            f"invalid JSON from {url}: {exc.msg} (line {exc.lineno} col {exc.colno})"
            + (f"; body={snippet!r}" if snippet else "")
        ) from exc


def get_json(host: str, path: str, *, timeout: float = 60.0) -> dict[str, Any]:
    """Perform a JSON GET request and verify the response is a JSON object."""
    parsed = request_json(host, path, data=None, timeout=timeout)
    if not isinstance(parsed, dict):
        url = _build_url(host, path)
        raise ComfyJSONError(f"expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def post_json(
    host: str,
    path: str,
    body: dict[str, Any],
    *,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Perform a JSON POST request and verify the response is a JSON object."""
    parsed = request_json(host, path, data=body, timeout=timeout)
    if not isinstance(parsed, dict):
        url = _build_url(host, path)
        raise ComfyJSONError(f"expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def submit_prompt(
    host: str,
    prompt: dict[str, Any],
    *,
    client_id: str | None = None,
    timeout: float = 120.0,
) -> str:
    """Submit a workflow graph to /prompt and return its prompt_id."""
    body: dict[str, Any] = {"prompt": prompt}
    if client_id is not None:
        body["client_id"] = client_id
    resp = post_json(host, "/prompt", body, timeout=timeout)
    pid = resp.get("prompt_id")
    if not isinstance(pid, str) or not pid:
        raise ComfyJSONError(f"missing 'prompt_id' in /prompt response: {str(resp)[:300]}")
    return _validate_prompt_id(pid)


def poll_history(
    host: str,
    prompt_id: str,
    *,
    timeout_s: float = 1800.0,
    poll_interval: float = 1.0,
    request_timeout: float = 60.0,
    max_transient_errors: int = 3,
    start_time: float | None = None,
) -> dict[str, Any]:
    """Poll /history/{prompt_id} until completion or timeout ceiling.

    Environment variable overrides:
      COMFY_TIMEOUT        Override timeout_s (seconds, positive float).
      COMFY_POLL_INTERVAL  Override poll_interval (seconds, positive float).
    """
    base_host = normalize_host(host)
    validated_pid = _validate_prompt_id(prompt_id)
    encoded_pid = urllib.parse.quote(validated_pid, safe="")
    history_path = f"/history/{encoded_pid}"

    effective_timeout = _positive_float_env("COMFY_TIMEOUT", timeout_s)
    effective_interval = _positive_float_env("COMFY_POLL_INTERVAL", poll_interval)
    t0 = start_time if start_time is not None else time.monotonic()
    deadline = t0 + effective_timeout
    consecutive_errors = 0

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ComfyTimeoutError(
                f"timed out after {effective_timeout:g}s waiting for prompt {validated_pid} on {base_host}"
            )

        req_timeout = min(request_timeout, max(0.1, remaining))
        try:
            history = get_json(base_host, history_path, timeout=req_timeout)
            consecutive_errors = 0
        except ComfyHTTPError as exc:
            # 3xx redirects and 4xx client errors are not transient; fail immediately.
            if exc.status_code is not None and 300 <= exc.status_code < 500:
                raise
            consecutive_errors += 1
            sys.stderr.write(
                f"warning: transient poll error ({consecutive_errors}/{max_transient_errors}): {exc.message}\n"
            )
            sys.stderr.flush()
            if consecutive_errors >= max_transient_errors:
                raise
        except (ComfyConnectionError, ComfyJSONError, ComfyTimeoutError) as exc:
            consecutive_errors += 1
            sys.stderr.write(
                f"warning: transient poll error ({consecutive_errors}/{max_transient_errors}): {exc.message}\n"
            )
            sys.stderr.flush()
            if consecutive_errors >= max_transient_errors:
                raise
        else:
            entry = history.get(validated_pid)
            if isinstance(entry, dict):
                status = entry.get("status")
                if isinstance(status, dict):
                    status_str = status.get("status_str")
                    if status_str in ("success", "error") or status.get("completed") is True:
                        return entry

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ComfyTimeoutError(
                f"timed out after {effective_timeout:g}s waiting for prompt {validated_pid} on {base_host}"
            )
        time.sleep(min(effective_interval, remaining))


def extract_execution_info(entry: Any) -> ExecutionInfo:
    """Extract status_str, server-side duration (seconds), and error details from a history entry."""
    if not isinstance(entry, dict):
        return ExecutionInfo(status_str=None, server_s=None)

    status = entry.get("status")
    if not isinstance(status, dict):
        return ExecutionInfo(status_str=None, server_s=None)

    status_str = status.get("status_str")
    raw_messages = status.get("messages")
    messages_list = raw_messages if isinstance(raw_messages, list) else []

    timestamps: dict[str, float] = {}
    error_messages: list[str] = []
    error_type = ""
    error_message = ""

    for item in messages_list:
        if not (isinstance(item, (list, tuple)) and len(item) >= 2):
            continue
        msg_type, payload = item[0], item[1]
        if not isinstance(msg_type, str) or not isinstance(payload, dict):
            continue
        ts = payload.get("timestamp")
        if isinstance(ts, (int, float)):
            timestamps[msg_type] = float(ts)
        if msg_type == "execution_error":
            exc_msg = str(payload.get("exception_message", ""))
            exc_type = str(payload.get("exception_type", ""))
            error_messages.append(exc_msg)
            error_type = exc_type
            error_message = exc_msg

    start_ts = timestamps.get("execution_start")
    end_ts = timestamps.get("execution_success")
    if end_ts is None:
        end_ts = timestamps.get("execution_error")

    server_s: float | None = None
    if start_ts is not None and end_ts is not None:
        server_s = (end_ts - start_ts) / 1000.0

    return ExecutionInfo(
        status_str=status_str if isinstance(status_str, str) else None,
        server_s=server_s,
        error_messages=error_messages,
        error_type=error_type,
        error_message=error_message,
        raw_messages=messages_list,
    )


def emit_json_error(
    err: ComfyClientError,
    *,
    fields: dict[str, Any] | None = None,
    max_body: int = 1500,
) -> NoReturn:
    """Print a single-line structured JSON error to stdout and exit non-zero."""
    record: dict[str, Any] = {}
    if fields:
        record.update(fields)
    record["status"] = err.status
    if err.status_code is not None:
        record["http_status"] = err.status_code
    if err.body is not None:
        record["body"] = err.body[:max_body]
    record["err"] = err.message
    print(json.dumps(record, ensure_ascii=False), flush=True)
    raise SystemExit(err.exit_code)


def die(message: str, code: int = 1) -> NoReturn:
    """Print a concise diagnostic error line to stderr and exit non-zero."""
    prefix = "" if message.startswith("error:") else "error: "
    sys.stderr.write(f"{prefix}{message}\n")
    sys.stderr.flush()
    raise SystemExit(code)
