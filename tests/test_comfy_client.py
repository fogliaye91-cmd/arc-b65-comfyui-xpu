"""Stdlib-only unit and end-to-end tests for benchmarks/comfy_client.py and its callers."""
from __future__ import annotations

import contextlib
import http.client
import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

import comfy_client  # noqa: E402


class _MockResponse:
    """Minimal context-manager response stub for urllib.request.urlopen."""

    def __init__(self, body: bytes = b"{}", read_exc: Exception | None = None) -> None:
        self._body = body
        self._read_exc = read_exc

    def read(self) -> bytes:
        if self._read_exc is not None:
            raise self._read_exc
        return self._body

    def __enter__(self) -> _MockResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class TestRequestJsonHTTPException(unittest.TestCase):
    """request_json() wraps http.client.HTTPException subclasses as ComfyConnectionError."""

    def test_incomplete_read_on_urlopen_raises_connection_error(self) -> None:
        exc = http.client.IncompleteRead(b'{"partial":', 12)
        with mock.patch("urllib.request.urlopen", side_effect=exc):
            with self.assertRaises(comfy_client.ComfyConnectionError) as ctx:
                comfy_client.request_json("http://127.0.0.1:8188", "/history/abc")
        self.assertEqual(ctx.exception.status, "connection_error")
        self.assertEqual(ctx.exception.exit_code, 1)
        self.assertIn("http://127.0.0.1:8188/history/abc", ctx.exception.message)
        self.assertIn("IncompleteRead", ctx.exception.message)

    def test_incomplete_read_on_body_read_raises_connection_error(self) -> None:
        exc = http.client.IncompleteRead(b'{"partial":', 8)
        with mock.patch("urllib.request.urlopen", return_value=_MockResponse(read_exc=exc)):
            with self.assertRaises(comfy_client.ComfyConnectionError) as ctx:
                comfy_client.request_json("http://127.0.0.1:8188", "/history/abc")
        self.assertIn("http://127.0.0.1:8188/history/abc", ctx.exception.message)
        self.assertIn("IncompleteRead", ctx.exception.message)

    def test_bad_status_line_raises_connection_error(self) -> None:
        exc = http.client.BadStatusLine("GARBAGE")
        with mock.patch("urllib.request.urlopen", side_effect=exc):
            with self.assertRaises(comfy_client.ComfyConnectionError) as ctx:
                comfy_client.request_json("http://127.0.0.1:8188", "/history/abc")
        self.assertEqual(ctx.exception.status, "connection_error")
        self.assertIn("http://127.0.0.1:8188/history/abc", ctx.exception.message)
        self.assertIn("GARBAGE", ctx.exception.message)

    def test_remote_disconnected_raises_connection_error(self) -> None:
        exc = http.client.RemoteDisconnected("Remote end closed connection without response")
        with mock.patch("urllib.request.urlopen", side_effect=exc):
            with self.assertRaises(comfy_client.ComfyConnectionError) as ctx:
                comfy_client.request_json("http://127.0.0.1:8188", "/history/abc")
        self.assertIn("http://127.0.0.1:8188/history/abc", ctx.exception.message)


class TestPollHistoryHTTPExceptionRetry(unittest.TestCase):
    """poll_history() retries transient http.client.HTTPException failures."""

    def test_retries_incomplete_read_and_bad_status_line_then_succeeds(self) -> None:
        completed_entry = {
            "status": {
                "status_str": "success",
                "completed": True,
                "messages": [
                    ["execution_start", {"timestamp": 1000}],
                    ["execution_success", {"timestamp": 2500}],
                ],
            }
        }
        payload = json.dumps({"pid-1": completed_entry}).encode("utf-8")
        side_effects = [
            http.client.IncompleteRead(b"{", 10),
            http.client.BadStatusLine(""),
            _MockResponse(payload),
        ]
        stderr_buf = io.StringIO()
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch("urllib.request.urlopen", side_effect=side_effects) as m_open,
            mock.patch("time.sleep") as m_sleep,
            contextlib.redirect_stderr(stderr_buf),
        ):
            os.environ.pop("COMFY_TIMEOUT", None)
            os.environ.pop("COMFY_POLL_INTERVAL", None)
            entry = comfy_client.poll_history(
                "http://127.0.0.1:8188",
                "pid-1",
                timeout_s=30.0,
                poll_interval=0.1,
                request_timeout=5.0,
                max_transient_errors=3,
            )

        self.assertEqual(entry, completed_entry)
        self.assertEqual(m_open.call_count, 3)
        self.assertEqual(m_sleep.call_count, 2)
        self.assertIn("transient poll error (1/3)", stderr_buf.getvalue())
        self.assertIn("transient poll error (2/3)", stderr_buf.getvalue())

    def test_exhausting_retries_on_http_exception_raises_connection_error(self) -> None:
        side_effects = [
            http.client.IncompleteRead(b"", 5),
            http.client.BadStatusLine("bad"),
            http.client.IncompleteRead(b"", 5),
        ]
        stderr_buf = io.StringIO()
        with (
            mock.patch("urllib.request.urlopen", side_effect=side_effects) as m_open,
            mock.patch("time.sleep"),
            contextlib.redirect_stderr(stderr_buf),
        ):
            with self.assertRaises(comfy_client.ComfyConnectionError):
                comfy_client.poll_history(
                    "http://127.0.0.1:8188",
                    "pid-2",
                    timeout_s=30.0,
                    poll_interval=0.1,
                    request_timeout=5.0,
                    max_transient_errors=3,
                )
        self.assertEqual(m_open.call_count, 3)


class TestPositiveFloatValidation(unittest.TestCase):
    """_positive_float_env() and poll_history() reject non-finite and non-positive values."""

    def test_env_rejects_nan_inf_and_non_positive(self) -> None:
        bad_values = ["nan", "NaN", "inf", "+inf", "-inf", "Infinity", "-Infinity", "0", "-1", "-0.01", "abc"]
        for env_name in ("COMFY_TIMEOUT", "COMFY_POLL_INTERVAL"):
            for bad in bad_values:
                with self.subTest(env_name=env_name, value=bad):
                    with mock.patch.dict(os.environ, {env_name: bad}, clear=False):
                        with self.assertRaises(comfy_client.ComfyClientError) as ctx:
                            comfy_client._positive_float_env(env_name, 10.0)
                    self.assertEqual(ctx.exception.status, "config_error")
                    self.assertEqual(ctx.exception.exit_code, 2)
                    self.assertIn(env_name, ctx.exception.message)

    def test_env_accepts_valid_positive_floats(self) -> None:
        with mock.patch.dict(os.environ, {"COMFY_TIMEOUT": "12.5", "COMFY_POLL_INTERVAL": "0.25"}, clear=False):
            self.assertEqual(comfy_client._positive_float_env("COMFY_TIMEOUT", 10.0), 12.5)
            self.assertEqual(comfy_client._positive_float_env("COMFY_POLL_INTERVAL", 1.0), 0.25)

    def test_poll_history_rejects_invalid_env_vars(self) -> None:
        for env_name in ("COMFY_TIMEOUT", "COMFY_POLL_INTERVAL"):
            for bad in ("nan", "inf", "-inf", "0", "-2"):
                with self.subTest(env_name=env_name, value=bad):
                    with mock.patch.dict(os.environ, {env_name: bad}, clear=False):
                        with self.assertRaises(comfy_client.ComfyClientError) as ctx:
                            comfy_client.poll_history("http://127.0.0.1:8188", "pid-cfg")
                    self.assertEqual(ctx.exception.status, "config_error")
                    self.assertEqual(ctx.exception.exit_code, 2)

    def test_poll_history_rejects_invalid_direct_arguments(self) -> None:
        bad_values = [float("nan"), float("inf"), float("-inf"), 0, 0.0, -1.0, True, "10"]
        for param in ("timeout_s", "poll_interval", "request_timeout"):
            for bad in bad_values:
                with self.subTest(param=param, value=bad):
                    kwargs = {"timeout_s": 10.0, "poll_interval": 0.5, "request_timeout": 5.0}
                    kwargs[param] = bad
                    with mock.patch.dict(os.environ, {}, clear=False):
                        os.environ.pop("COMFY_TIMEOUT", None)
                        os.environ.pop("COMFY_POLL_INTERVAL", None)
                        with self.assertRaises(comfy_client.ComfyClientError) as ctx:
                            comfy_client.poll_history("http://127.0.0.1:8188", "pid-direct", **kwargs)
                    self.assertEqual(ctx.exception.status, "config_error")
                    self.assertEqual(ctx.exception.exit_code, 2)
                    self.assertIn(param, ctx.exception.message)


class TestExecutionInfoSuccessSemantics(unittest.TestCase):
    """ExecutionInfo.is_success is True only for 'success'; is_error stays backward compatible."""

    def test_is_success_and_is_error_across_statuses(self) -> None:
        cases = [
            ("success", True, False),
            ("error", False, True),
            ("interrupted", False, False),
            ("cancelled", False, False),
            (None, False, False),
        ]
        for status_str, expected_success, expected_error in cases:
            with self.subTest(status_str=status_str):
                info = comfy_client.ExecutionInfo(status_str=status_str, server_s=1.2)
                self.assertIs(info.is_success, expected_success)
                self.assertIs(info.is_error, expected_error)

    def test_is_success_is_read_only(self) -> None:
        info = comfy_client.ExecutionInfo(status_str="success", server_s=1.0)
        with self.assertRaises(AttributeError):
            info.is_success = False  # type: ignore[misc]


class _FakeComfyServer:
    """In-process stdlib HTTP server mocking ComfyUI /prompt and /history endpoints."""

    def __init__(self) -> None:
        self.status_str: str | None = "success"
        self.include_exec_error: bool = False
        self.prompt_id: str = "test-prompt-1"
        self._server = self._make_server()
        self.host = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _make_server(self) -> http.server.ThreadingHTTPServer:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            disable_nagle_algorithm = True

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def _send_json(self, payload: dict) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                if length > 0:
                    self.rfile.read(length)
                if self.path == "/prompt":
                    self._send_json({"prompt_id": parent.prompt_id})
                else:
                    self.send_error(404)

            def do_GET(self) -> None:  # noqa: N802
                messages: list = [
                    ["execution_start", {"timestamp": 1000}],
                ]
                if parent.status_str == "success":
                    messages.append(["execution_success", {"timestamp": 2500}])
                elif parent.include_exec_error:
                    messages.append(
                        [
                            "execution_error",
                            {
                                "timestamp": 2200,
                                "exception_type": "RuntimeError",
                                "exception_message": "simulated boom",
                            },
                        ]
                    )

                status_obj: dict = {"completed": True, "messages": messages}
                if parent.status_str is not None:
                    status_obj["status_str"] = parent.status_str

                entry = {
                    "status": status_obj,
                    "outputs": {
                        "2": {"text": ["OmniXPUStatus OK"]},
                    },
                }
                if self.path.startswith("/history"):
                    self._send_json({parent.prompt_id: entry})
                else:
                    self.send_error(404)

        return http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    def __enter__(self) -> _FakeComfyServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


class TestBenchmarkCallersExitCodes(unittest.TestCase):
    """All six benchmark callers enforce is_success; last_exec.py stays read-only."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        tpl_path = Path(cls._tmpdir.name) / "image_flux3_klein_distilled_t2i.json"
        tpl_path.write_text(
            json.dumps({"nodes": [{"id": 18, "widgets_values": ["test prompt"]}]}),
            encoding="utf-8",
        )
        cls._server = _FakeComfyServer()
        cls._server.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._server.__exit__(None, None, None)
        cls._tmpdir.cleanup()

    def _run_script(self, args: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.pop("COMFY_TIMEOUT", None)
        env.pop("COMFY_POLL_INTERVAL", None)
        env["NM_TEMPLATES"] = self._tmpdir.name
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=False,
        )

    def _json_caller_commands(self) -> list[tuple[str, list[str]]]:
        host = self._server.host
        return [
            ("h3_bench.py", [str(BENCHMARKS_DIR / "h3_bench.py"), "lbl", "42", "6", "124", "480", "864", host]),
            ("img_bench.py", [str(BENCHMARKS_DIR / "img_bench.py"), "krea2", "lbl", "42", "1024", "1024", "8", host]),
            ("music3_bench.py", [str(BENCHMARKS_DIR / "music3_bench.py"), "lbl", "42", "30", "120", host]),
            ("newmodels_bench.py", [str(BENCHMARKS_DIR / "newmodels_bench.py"), "flux3", "lbl", "42", host]),
            ("q21_bench.py", [str(BENCHMARKS_DIR / "q21_bench.py"), "orig", "lbl", "42", "1280", "720", "25", host]),
        ]

    def test_json_callers_exit_zero_on_success_and_one_on_non_success(self) -> None:
        scenarios = [
            ("success", False, 0),
            ("error", True, 1),
            ("interrupted", False, 1),
            ("cancelled", False, 1),
            (None, False, 1),
        ]
        for status_str, include_err, expected_rc in scenarios:
            self._server.status_str = status_str
            self._server.include_exec_error = include_err
            for name, cmd in self._json_caller_commands():
                with self.subTest(script=name, status=status_str):
                    proc = self._run_script(cmd)
                    self.assertEqual(proc.returncode, expected_rc, msg=proc.stderr)
                    record = json.loads(proc.stdout.strip())
                    self.assertEqual(record["label"], "lbl")
                    self.assertEqual(record["seed"], 42)
                    self.assertEqual(record["status"], status_str)
                    self.assertIn("server_s", record)
                    self.assertIn("err", record)

    def test_xpu_status_exit_codes_and_diagnostics(self) -> None:
        host = self._server.host
        cmd = [str(BENCHMARKS_DIR / "xpu_status.py"), "1", "--host", host]

        self._server.status_str = "success"
        self._server.include_exec_error = False
        proc = self._run_script(cmd)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("OmniXPUStatus OK", proc.stdout)

        for status_str, include_err, expected_substr in [
            ("error", True, "RuntimeError: simulated boom"),
            ("interrupted", False, "status=interrupted"),
            ("cancelled", False, "status=cancelled"),
            (None, False, "unknown error"),
        ]:
            with self.subTest(status=status_str):
                self._server.status_str = status_str
                self._server.include_exec_error = include_err
                proc = self._run_script(cmd)
                self.assertEqual(proc.returncode, 1)
                self.assertIn("OmniXPUStatus workflow failed:", proc.stderr)
                self.assertIn(expected_substr, proc.stderr)

    def test_config_error_exits_with_code_2(self) -> None:
        host = self._server.host
        proc = self._run_script(
            [str(BENCHMARKS_DIR / "img_bench.py"), "krea2", "lbl", "42", "1024", "1024", "8", host],
            extra_env={"COMFY_TIMEOUT": "nan"},
        )
        self.assertEqual(proc.returncode, 2)
        record = json.loads(proc.stdout.strip())
        self.assertEqual(record["status"], "config_error")
        self.assertIn("COMFY_TIMEOUT", record["err"])

    def test_last_exec_stays_read_only_on_non_success(self) -> None:
        host = self._server.host
        for status_str, include_err in [("interrupted", False), ("error", True), ("cancelled", False)]:
            with self.subTest(status=status_str):
                self._server.status_str = status_str
                self._server.include_exec_error = include_err
                proc = self._run_script([str(BENCHMARKS_DIR / "last_exec.py"), host])
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertTrue(proc.stdout.strip())


if __name__ == "__main__":
    unittest.main()
