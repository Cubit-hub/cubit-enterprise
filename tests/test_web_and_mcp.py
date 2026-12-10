"""
Offline integration & security tests for app/cubit_web_app.py and app/cubit_mcp_server.py.

Zero live API calls, zero external dependencies (Python stdlib unittest only).
"""

import http.client
import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest
from unittest import mock

TESTS_DIR = pathlib.Path(__file__).resolve().parent
APP_DIR = TESTS_DIR.parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import Cubit as cubit
import cubit_mcp_server as mcp
import cubit_web_app as web


class TestCubitWebAppIntegrationAndSecurity(unittest.TestCase):
    def setUp(self) -> None:
        with web._RATE_LOCK:
            web._AUDIT_RATE_BUCKETS.clear()
        self.server = web.create_server("127.0.0.1", 0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _get(self, path: str) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            body = resp.read()
            headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, headers, body
        finally:
            conn.close()

    def _post_raw(self, path: str, raw_body: bytes) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(
                "POST",
                path,
                body=raw_body,
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(raw_body)),
                },
            )
            resp = conn.getresponse()
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body)
        finally:
            conn.close()

    def _post_json(self, path: str, payload: object) -> tuple[int, dict]:
        return self._post_raw(path, json.dumps(payload).encode("utf-8"))

    def test_get_health_and_security_headers(self) -> None:
        status, headers, body = self._get("/api/health")
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertEqual(data["version"], "v1.0.0-alpha")
        self.assertIn("enterprise", data["packs"])
        self.assertNotIn("personal", data["packs"])
        for hdr_name, _ in web.SECURITY_HEADERS:
            self.assertIn(hdr_name.lower(), headers)

        st_home, hdr_home, body_home = self._get("/")
        self.assertEqual(st_home, 200)
        self.assertIn("v1.0.0-alpha", body_home.decode("utf-8"))
        self.assertIn("content-security-policy", hdr_home)

    def test_post_api_verify_localhost_http(self) -> None:
        csv_prompt = (
            "Pre-check this Q4 vendor table:\n\n"
            "Vendor,Spend\n"
            "Alpha,$10000\n"
            "Beta,$15000\n"
            "Total,$20000"
        )
        status, data = self._post_json("/api/verify", {"prompt": csv_prompt})
        self.assertEqual(status, 200)
        self.assertGreaterEqual(data["check_count"], 1)
        categories = [c["category"] for c in data["checks"]]
        self.assertIn("TABLE_SUM_MISMATCH", categories)
        self.assertIsInstance(data["elapsed_ms"], (int, float))

    def test_post_api_audit_localhost_http_with_mocked_routed_result(self) -> None:
        fake_result = cubit.RoutedExecutionResult(
            text=(
                "===ANSWER===\n"
                "Hold payment release: the Q4 vendor ledger sums to $25,000, not the stated $20,000.\n"
                "===WORK===\n"
                "- Verified column sum is $10,000 + $15,000 = $25,000 vs reported $20,000.\n"
                "- Reconcile the $5,000 discrepancy before releasing wire transfers."
            ),
            mode="audit",
            model_used="gemini-3.8-flash",
            model_tier_used="fast",
            usage={"prompt": 1200, "completion": 350, "thoughts": 150, "cached": 200, "total": 1700},
            total_tokens=1700,
            latency_ms=480,
            pack_used="enterprise",
            sub_calls=[
                {
                    "step": "fast_pass_1",
                    "model": "gemini-3.8-flash",
                    "prompt_tokens": 1200,
                    "completion_tokens": 350,
                    "thoughts_tokens": 150,
                    "cached_tokens": 200,
                }
            ],
        )

        payload = {
            "prompt": "Vendor,Spend\nAlpha,$10000\nBeta,$15000\nTotal,$20000",
            "mode": "audit",
            "tier": "fast",
            "pack": "enterprise",
        }
        with (
            mock.patch.object(cubit, "get_api_key", return_value="mock-test-key") as m_key,
            mock.patch.object(cubit, "run_cubit_routed", return_value=fake_result) as m_run,
        ):
            status, data = self._post_json("/api/audit", payload)

        m_key.assert_called_once()
        m_run.assert_called_once()
        self.assertEqual(status, 200)
        self.assertEqual(data["mode"], "audit")
        self.assertEqual(data["pack"], "enterprise")
        self.assertEqual(data["tier_used"], "fast")
        self.assertTrue(data["answer"].strip())
        self.assertTrue(data["work"].strip())
        self.assertIn("Hold payment release", data["answer"])
        self.assertIn("Reconcile the $5,000 discrepancy", data["work"])
        self.assertIsInstance(data["est_cost_usd"], float)
        self.assertGreater(data["est_cost_usd"], 0.0)
        self.assertIn("TABLE_SUM_MISMATCH", [c["category"] for c in data["checks"]])

    def test_post_api_audit_rate_limit_returns_429(self) -> None:
        with mock.patch.object(web, "check_audit_rate_limit", return_value=False):
            status, data = self._post_json("/api/audit", {"prompt": "Audit this memo."})
        self.assertEqual(status, 429)
        self.assertIn("rate limit", data["error"].lower())

    def test_estimate_result_cost_subcalls_and_fallback_paths(self) -> None:
        res_with_subcalls = cubit.RoutedExecutionResult(
            text="ok",
            mode="audit",
            model_used="gemini-3.8-flash",
            model_tier_used="fast",
            usage={"prompt": 1000, "completion": 400, "thoughts": 100, "cached": 0, "total": 1500},
            sub_calls=[
                {
                    "model": "gemini-3.8-flash",
                    "prompt_tokens": 1000,
                    "completion_tokens": 400,
                    "thoughts_tokens": 100,
                    "cached_tokens": 0,
                }
            ],
        )
        res_fallback = cubit.RoutedExecutionResult(
            text="ok",
            mode="audit",
            model_used="gemini-3.8-flash",
            model_tier_used="fast",
            usage={"prompt": 1000, "completion": 400, "thoughts": 100, "cached": 0, "total": 1500},
            sub_calls=[],
        )
        cost_sub = web._estimate_result_cost(res_with_subcalls)
        cost_fb = web._estimate_result_cost(res_fallback)
        self.assertIsInstance(cost_sub, float)
        self.assertIsInstance(cost_fb, float)
        self.assertGreater(cost_sub, 0.0)
        self.assertAlmostEqual(cost_sub, cost_fb, places=6)

    def test_error_status_codes_400_for_client_and_500_for_server_bugs(self) -> None:
        status_bad_json, data_bad_json = self._post_raw("/api/verify", b"{not valid json")
        self.assertEqual(status_bad_json, 400)
        self.assertIn("error", data_bad_json)

        status_non_obj, data_non_obj = self._post_json("/api/verify", ["not", "an", "object"])
        self.assertEqual(status_non_obj, 400)
        self.assertIn("error", data_non_obj)

        status_empty, data_empty = self._post_json("/api/verify", {"prompt": "   "})
        self.assertEqual(status_empty, 400)
        self.assertIn("error", data_empty)

        with (
            mock.patch.object(cubit, "get_api_key", return_value="mock-test-key"),
            mock.patch.object(cubit, "run_cubit_routed", side_effect=RuntimeError("unexpected backend failure")),
        ):
            status_err, data_err = self._post_json(
                "/api/audit",
                {"prompt": "Audit this memo.", "mode": "audit", "tier": "fast"},
            )
        self.assertEqual(status_err, 500)
        self.assertIn("RuntimeError", data_err["error"])

    def test_html_page_eliminates_dom_xss_innerhtml_interpolation(self) -> None:
        page = web.HTML_PAGE

        def _extract_js_block(start_marker: str, end_marker: str) -> str:
            start = page.index(start_marker)
            end = page.index(end_marker, start)
            return page[start:end]

        render_files_src = _extract_js_block("function renderFiles()", "async function ingestFiles")
        self.assertNotIn("innerHTML", render_files_src)
        self.assertIn("createElement", render_files_src)
        self.assertIn("textContent", render_files_src)

        render_checks_src = _extract_js_block("function renderChecks(checks)", "async function callApi")
        self.assertNotIn("innerHTML", render_checks_src)
        self.assertIn("createElement", render_checks_src)
        self.assertIn("textContent", render_checks_src)

        call_api_src = _extract_js_block("async function callApi(endpoint)", 'document.getElementById("btnVerify").onclick')
        self.assertNotIn("metaBar.innerHTML", call_api_src)
        self.assertIn("metaBar.replaceChildren()", call_api_src)
        self.assertIn("metaBar.appendChild", call_api_src)

        inner_html_lines = [line.strip() for line in page.splitlines() if "innerHTML" in line]
        self.assertEqual(len(inner_html_lines), 2, f"Unexpected innerHTML usage: {inner_html_lines}")
        for line in inner_html_lines:
            self.assertRegex(line, r"^(?:answerBox|workBox)\.innerHTML\s*=\s*renderSimpleMarkdown\(")

        esc_src = _extract_js_block("function escHtml(s)", "function renderSimpleMarkdown")
        for entity in ("&amp;", "&lt;", "&gt;", "&quot;", "&#39;"):
            self.assertIn(entity, esc_src)
        md_src = _extract_js_block("function renderSimpleMarkdown(md)", "function renderChecks")
        self.assertIn("escHtml(", md_src)


class TestCubitMcpServerSandboxing(unittest.TestCase):
    def setUp(self) -> None:
        self.allowed_tmp = tempfile.TemporaryDirectory()
        self.outside_tmp = tempfile.TemporaryDirectory()
        self.allowed_root = pathlib.Path(self.allowed_tmp.name).resolve()
        self.outside_root = pathlib.Path(self.outside_tmp.name).resolve()

        self.valid_csv = self.allowed_root / "q4_vendors.csv"
        self.valid_csv.write_text(
            "Vendor,Spend\nAlpha,$10000\nBeta,$15000\nTotal,$20000\n",
            encoding="utf-8",
        )

        self.dotenv_file = self.allowed_root / ".env"
        self.dotenv_file.write_text("GEMINI_API_KEY=super-secret-value\n", encoding="utf-8")

        self.gemini_key_file = self.allowed_root / ".gemini_key"
        self.gemini_key_file.write_text("secret-key\n", encoding="utf-8")

        self.hidden_dir = self.allowed_root / ".hidden"
        self.hidden_dir.mkdir()
        self.hidden_dir_file = self.hidden_dir / "ledger.csv"
        self.hidden_dir_file.write_text("Vendor,Spend\nA,$10\nTotal,$20\n", encoding="utf-8")

        self.outside_file = self.outside_root / "outside_secret.txt"
        self.outside_file.write_text("sensitive external content\n", encoding="utf-8")

        self.nested_root = self.allowed_root / "workspace"
        self.nested_root.mkdir()
        self.parent_escape_target = self.allowed_root / "parent_secret.txt"
        self.parent_escape_target.write_text("parent secret\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.allowed_tmp.cleanup()
        self.outside_tmp.cleanup()

    def test_valid_file_inside_allowed_root_succeeds(self) -> None:
        with mock.patch.dict(os.environ, {"CUBIT_MCP_ALLOWED_ROOT": str(self.allowed_root)}):
            res_rel = mcp.dispatch_tool("cubit_verify", {"attach_files": ["q4_vendors.csv"]})
            self.assertNotIn("error", res_rel)
            self.assertIn("TABLE_SUM_MISMATCH", res_rel["categories"])

            res_abs = mcp.dispatch_tool("cubit_verify", {"attach_files": [str(self.valid_csv)]})
            self.assertNotIn("error", res_abs)
            self.assertIn("TABLE_SUM_MISMATCH", res_abs["categories"])

    def test_path_traversal_is_rejected(self) -> None:
        with mock.patch.dict(os.environ, {"CUBIT_MCP_ALLOWED_ROOT": str(self.nested_root)}):
            with mock.patch.object(cubit, "load_attached_files") as m_load:
                res = mcp.dispatch_tool("cubit_verify", {"attach_files": ["../parent_secret.txt"]})
            self.assertIn("error", res)
            self.assertIn("outside allowed root", res["error"].lower())
            m_load.assert_not_called()

            rpc = mcp.handle_jsonrpc_message(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "cubit_verify",
                        "arguments": {"attach_files": ["../parent_secret.txt"]},
                    },
                }
            )
            self.assertTrue(rpc["result"]["isError"])

    def test_absolute_path_outside_allowed_root_is_rejected(self) -> None:
        with mock.patch.dict(os.environ, {"CUBIT_MCP_ALLOWED_ROOT": str(self.allowed_root)}):
            with mock.patch.object(cubit, "load_attached_files") as m_load:
                res = mcp.dispatch_tool("cubit_verify", {"attach_files": [str(self.outside_file)]})
            self.assertIn("error", res)
            self.assertIn("outside allowed root", res["error"].lower())
            m_load.assert_not_called()

    def test_hidden_files_and_dot_segments_are_rejected(self) -> None:
        blocked_targets = [
            ".env",
            str(self.dotenv_file),
            ".gemini_key",
            str(self.gemini_key_file),
            ".hidden/ledger.csv",
            str(self.hidden_dir_file),
        ]
        with mock.patch.dict(os.environ, {"CUBIT_MCP_ALLOWED_ROOT": str(self.allowed_root)}):
            for target in blocked_targets:
                with self.subTest(target=target):
                    with mock.patch.object(cubit, "load_attached_files") as m_load:
                        res = mcp.dispatch_tool("cubit_verify", {"attach_files": [target]})
                    self.assertIn("error", res)
                    self.assertIn("hidden", res["error"].lower())
                    m_load.assert_not_called()

    def test_cubit_audit_also_blocks_disallowed_paths_before_api_key_lookup(self) -> None:
        with mock.patch.dict(os.environ, {"CUBIT_MCP_ALLOWED_ROOT": str(self.allowed_root)}):
            with (
                mock.patch.object(cubit, "get_api_key") as m_key,
                mock.patch.object(cubit, "run_cubit_routed") as m_run,
            ):
                res = mcp.dispatch_tool(
                    "cubit_audit",
                    {"prompt": "Audit secrets", "attach_files": [".env"]},
                )
            self.assertIn("error", res)
            m_key.assert_not_called()
            m_run.assert_not_called()

    def test_default_allowed_root_uses_project_root(self) -> None:
        env_copy = dict(os.environ)
        env_copy.pop("CUBIT_MCP_ALLOWED_ROOT", None)
        with mock.patch.dict(os.environ, env_copy, clear=True):
            self.assertEqual(mcp._get_allowed_root(), cubit.PROJECT_ROOT.resolve())
            res = mcp.dispatch_tool("cubit_verify", {"attach_files": [str(self.outside_file)]})
            self.assertIn("error", res)


if __name__ == "__main__":
    unittest.main()
