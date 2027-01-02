"""Unit tests for benchmarks/comfy_client.py security hardening and HTTP behavior."""

from __future__ import annotations

import http.server
import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

import comfy_client  # noqa: E402


class _LoopbackServer:
    """Context manager running a lightweight loopback HTTP server on an ephemeral port."""

    def __init__(self, handler_cls: type[http.server.BaseHTTPRequestHandler]) -> None:
        self._handler_cls = handler_cls
        self.server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self.server is not None
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> _LoopbackServer:
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler_cls)
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)


class TestNormalizeHost(unittest.TestCase):
    def test_accepts_valid_http_and_https_hosts(self) -> None:
        self.assertEqual(comfy_client.normalize_host("http://127.0.0.1:8188"), "http://127.0.0.1:8188")
        self.assertEqual(comfy_client.normalize_host("http://127.0.0.1:8188/"), "http://127.0.0.1:8188")
        self.assertEqual(comfy_client.normalize_host("HTTPS://Comfy.Example.com:8443/api///"), "https://Comfy.Example.com:8443/api")
        self.assertEqual(comfy_client.normalize_host("http://[::1]:8188/"), "http://[::1]:8188")

    def test_rejects_non_http_schemes(self) -> None:
        for bad in (
            "file:///etc/passwd",
            "file:///tmp/comfy",
            "ftp://127.0.0.1/system_stats",
            "data:application/json,{}",
            "gopher://127.0.0.1:8188/",
            "127.0.0.1:8188",
            "",
        ):
            with self.subTest(host=bad):
                with self.assertRaises(comfy_client.ComfyConnectionError):
                    comfy_client.normalize_host(bad)

    def test_rejects_missing_hostname_credentials_query_fragment_and_control_chars(self) -> None:
        for bad in (
            "http://",
            "https:///system_stats",
            "http://user:pass@127.0.0.1:8188",
            "http://user@127.0.0.1:8188",
            "http://@127.0.0.1:8188",
            "http://127.0.0.1:8188?foo=bar",
            "http://127.0.0.1:8188?",
            "http://127.0.0.1:8188#frag",
            "http://127.0.0.1:8188#",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:abc",
            "http://127.0.0.1:8188\r\nX-Injected: 1",
            " http://127.0.0.1:8188",
        ):
            with self.subTest(host=bad):
                with self.assertRaises(comfy_client.ComfyConnectionError):
                    comfy_client.normalize_host(bad)


class TestOpenerAndRequestJson(unittest.TestCase):
    def test_opener_omits_file_ftp_and_data_handlers(self) -> None:
        handler_types = tuple(type(h) for h in comfy_client._HTTP_OPENER.handlers)
        self.assertNotIn(urllib.request.FileHandler, handler_types)
        self.assertNotIn(urllib.request.FTPHandler, handler_types)
        self.assertNotIn(urllib.request.DataHandler, handler_types)
        self.assertIn(urllib.request.HTTPHandler, handler_types)
        self.assertIn(urllib.request.HTTPSHandler, handler_types)

    def test_rejects_file_and_ftp_without_reading_local_files(self) -> None:
        canary = "CANARY_LOCAL_FILE_READ_MARKER"
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "system_stats").write_text(canary, encoding="utf-8")
            with self.assertRaises(comfy_client.ComfyConnectionError) as ctx:
                comfy_client.request_json(f"file://{tmpdir}", "/system_stats", timeout=5)
            self.assertNotIn(canary, ctx.exception.message)

        with self.assertRaises(comfy_client.ComfyConnectionError):
            comfy_client.request_json("ftp://127.0.0.1", "/system_stats", timeout=5)

    def test_valid_get_and_post_succeed(self) -> None:
        seen: list[tuple[str, str, bytes]] = []

        class OkHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                seen.append(("GET", self.path, b""))
                payload = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                seen.append(("POST", self.path, body))
                payload = json.dumps({"prompt_id": "abc-123"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args) -> None:
                pass

        with _LoopbackServer(OkHandler) as srv:
            self.assertEqual(comfy_client.get_json(srv.url, "/system_stats", timeout=5), {"ok": True})
            self.assertEqual(comfy_client.post_json(srv.url, "/prompt", {"prompt": {}}, timeout=5), {"prompt_id": "abc-123"})

        self.assertEqual(seen[0][:2], ("GET", "/system_stats"))
        self.assertEqual(seen[1][:2], ("POST", "/prompt"))

    def test_blocks_3xx_redirects_without_contacting_target_or_leaking_body(self) -> None:
        canary = "CANARY_REDIRECT_TARGET_REACHED"
        target_hits: list[str] = []

        class TargetHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                target_hits.append(self.path)
                payload = canary.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args) -> None:
                pass

        with _LoopbackServer(TargetHandler) as target_srv:
            for status_code in (301, 302, 303, 307, 308):
                with self.subTest(status_code=status_code):
                    code_to_send = status_code

                    class RedirectHandler(http.server.BaseHTTPRequestHandler):
                        def do_GET(self) -> None:
                            body = b"REDIRECT_BODY_SHOULD_NOT_LEAK"
                            self.send_response(code_to_send)
                            self.send_header("Location", f"{target_srv.url}/internal-canary")
                            self.send_header("Content-Length", str(len(body)))
                            self.end_headers()
                            self.wfile.write(body)

                        def log_message(self, format: str, *args) -> None:
                            pass

                    with _LoopbackServer(RedirectHandler) as redir_srv:
                        with self.assertRaises(comfy_client.ComfyHTTPError) as ctx:
                            comfy_client.request_json(redir_srv.url, "/history?max_items=1", timeout=5)
                        self.assertEqual(ctx.exception.status_code, status_code)
                        self.assertEqual(ctx.exception.body, "")
                        self.assertNotIn(canary, ctx.exception.message)
                        self.assertNotIn("REDIRECT_BODY_SHOULD_NOT_LEAK", ctx.exception.message)

        self.assertEqual(target_hits, [])

    def test_4xx_and_5xx_errors_still_raise_comfy_http_error(self) -> None:
        class ErrHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = b"bad request details"
                self.send_response(400)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args) -> None:
                pass

        with _LoopbackServer(ErrHandler) as srv:
            with self.assertRaises(comfy_client.ComfyHTTPError) as ctx:
                comfy_client.request_json(srv.url, "/system_stats", timeout=5)
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.body, "bad request details")


class TestSubmitAndPollHistory(unittest.TestCase):
    def test_submit_prompt_rejects_traversal_prompt_id(self) -> None:
        for bad_pid in ("../system_stats", "..", ".", "foo/bar", "foo\\bar", "bad\nid", ""):
            with self.subTest(prompt_id=bad_pid):
                pid_to_return = bad_pid

                class BadPidHandler(http.server.BaseHTTPRequestHandler):
                    def do_POST(self) -> None:
                        length = int(self.headers.get("Content-Length", "0"))
                        _ = self.rfile.read(length)
                        payload = json.dumps({"prompt_id": pid_to_return}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)

                    def log_message(self, format: str, *args) -> None:
                        pass

                with _LoopbackServer(BadPidHandler) as srv:
                    with self.assertRaises(comfy_client.ComfyJSONError):
                        comfy_client.submit_prompt(srv.url, {"1": {}}, timeout=5)

    def test_poll_history_rejects_traversal_prompt_id_before_request(self) -> None:
        requests_seen: list[str] = []

        class SpyHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                requests_seen.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, format: str, *args) -> None:
                pass

        with _LoopbackServer(SpyHandler) as srv:
            for bad_pid in ("../system_stats", "..", ".", "a/b", "a\\b", ""):
                with self.subTest(prompt_id=bad_pid):
                    with self.assertRaises(comfy_client.ComfyJSONError):
                        comfy_client.poll_history(srv.url, bad_pid, timeout_s=5.0, poll_interval=0.1)

        self.assertEqual(requests_seen, [])

    def test_poll_history_url_encodes_prompt_id(self) -> None:
        raw_pid = "prompt:1+2?x=3"
        expected_path = "/history/prompt%3A1%2B2%3Fx%3D3"
        requests_seen: list[str] = []

        class HistoryHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                requests_seen.append(self.path)
                payload = json.dumps({
                    raw_pid: {"status": {"status_str": "success", "completed": True}}
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args) -> None:
                pass

        with _LoopbackServer(HistoryHandler) as srv:
            entry = comfy_client.poll_history(srv.url, raw_pid, timeout_s=5.0, poll_interval=0.1)

        self.assertEqual(requests_seen, [expected_path])
        self.assertEqual(entry["status"]["status_str"], "success")

    def test_poll_history_fails_fast_on_invalid_host_and_302_redirect(self) -> None:
        with self.assertRaises(comfy_client.ComfyConnectionError):
            comfy_client.poll_history("file:///tmp", "abc-123", timeout_s=5.0, poll_interval=0.1)

        hits = 0

        class RedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                nonlocal hits
                hits += 1
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/never")
                self.end_headers()

            def log_message(self, format: str, *args) -> None:
                pass

        with _LoopbackServer(RedirectHandler) as srv:
            with self.assertRaises(comfy_client.ComfyHTTPError) as ctx:
                comfy_client.poll_history(srv.url, "abc-123", timeout_s=5.0, poll_interval=0.1)
            self.assertEqual(ctx.exception.status_code, 302)
        self.assertEqual(hits, 1)


if __name__ == "__main__":
    unittest.main()
