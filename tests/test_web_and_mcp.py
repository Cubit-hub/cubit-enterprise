"""
Offline integration & security tests for app/cubit_web_app.py and app/cubit_mcp_server.py.

Zero live API calls, zero external dependencies (Python stdlib unittest only).
"""

import base64
import http.client
import io
import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest
import zipfile
from unittest import mock

TESTS_DIR = pathlib.Path(__file__).resolve().parent
APP_DIR = TESTS_DIR.parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import Cubit as cubit
import cubit_ingestion as ingestion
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

    def _post_raw(self, path: str, raw_body: bytes, extra_headers: dict[str, str] | None = None) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            headers = {
                "Content-Type": "application/json",
                "Content-Length": str(len(raw_body)),
            }
            if extra_headers:
                headers.update(extra_headers)
            conn.request(
                "POST",
                path,
                body=raw_body,
                headers=headers,
            )
            resp = conn.getresponse()
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body)
        finally:
            conn.close()

    def _post_json(self, path: str, payload: object, extra_headers: dict[str, str] | None = None) -> tuple[int, dict]:
        return self._post_raw(path, json.dumps(payload).encode("utf-8"), extra_headers=extra_headers)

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

        clear_src = _extract_js_block('document.getElementById("btnClear").onclick', "const FRIENDLY_LABELS")
        self.assertIn('document.getElementById("modeSel").value = "auto"', clear_src)

    def test_csrf_blocks_cross_origin_text_plain_and_mismatched_origin_and_host(self) -> None:
        payload_bytes = json.dumps({"prompt": "Burn API budget", "tier": "fast"}).encode("utf-8")
        with (
            mock.patch.object(cubit, "get_api_key", return_value="mock-key") as m_key,
            mock.patch.object(cubit, "run_cubit_routed") as m_run,
        ):
            # 1. Cross-origin CORS simple request (Content-Type: text/plain) -> 415
            st_tp, data_tp = self._post_raw(
                "/api/audit",
                payload_bytes,
                extra_headers={"Content-Type": "text/plain", "Origin": "https://evil.example"},
            )
            self.assertEqual(st_tp, 415)
            self.assertIn("application/json", data_tp["error"])

            # 2. Cross-origin Origin header with application/json -> 403
            st_orig, data_orig = self._post_raw(
                "/api/audit",
                payload_bytes,
                extra_headers={"Origin": "https://evil.example"},
            )
            self.assertEqual(st_orig, 403)
            self.assertIn("cross-origin", data_orig["error"].lower())

            # 3. Cross-site Sec-Fetch-Site header -> 403
            st_sfs, data_sfs = self._post_raw(
                "/api/audit",
                payload_bytes,
                extra_headers={"Sec-Fetch-Site": "cross-site"},
            )
            self.assertEqual(st_sfs, 403)
            self.assertIn("cross-site", data_sfs["error"].lower())

            # 4. DNS-rebinding Host header -> 403
            st_host, data_host = self._post_raw(
                "/api/audit",
                payload_bytes,
                extra_headers={"Host": "evil.example:8765"},
            )
            self.assertEqual(st_host, 403)
            self.assertIn("host", data_host["error"].lower())

            m_key.assert_not_called()
            m_run.assert_not_called()

        # 5. Legitimate same-origin localhost request succeeds
        st_ok, data_ok = self._post_json(
            "/api/verify",
            {"prompt": "Vendor,Spend\nA,$100\nB,$200\nTotal,$250"},
            extra_headers={"Origin": f"http://127.0.0.1:{self.port}", "Sec-Fetch-Site": "same-origin"},
        )
        self.assertEqual(st_ok, 200)
        self.assertGreaterEqual(data_ok["check_count"], 1)

    def test_web_audit_blocks_hidden_frontier_tier(self) -> None:
        with (
            mock.patch.object(cubit, "get_api_key", return_value="mock-key") as m_key,
            mock.patch.object(cubit, "run_cubit_routed") as m_run,
        ):
            for bad_tier in ("frontier", "specialist"):
                with self.subTest(tier=bad_tier):
                    st, data = self._post_json(
                        "/api/audit",
                        {"prompt": "Audit this memo.", "mode": "audit", "tier": bad_tier},
                    )
                    self.assertEqual(st, 400)
                    self.assertIn("unsupported web tier", data["error"].lower())
            m_key.assert_not_called()
            m_run.assert_not_called()

    def test_web_single_parse_route_and_ratelimit_order_and_400_on_bad_xlsx(self) -> None:
        sample_b64 = base64.b64encode(web.build_sample_xlsx_bytes()).decode("ascii")
        payload = {
            "prompt": "Check Excel",
            "files": [{"name": "sample.xlsx", "encoding": "base64", "content": sample_b64}],
        }

        # 1. Valid /api/verify parses the .xlsx file ONCE (not twice)
        with mock.patch.object(
            ingestion,
            "extract_xlsx_as_csv_blocks",
            wraps=ingestion.extract_xlsx_as_csv_blocks,
        ) as m_xlsx:
            st_ok, data_ok = self._post_json("/api/verify", payload)
        self.assertEqual(st_ok, 200)
        self.assertEqual(m_xlsx.call_count, 1)
        self.assertGreaterEqual(data_ok["check_count"], 1)

        # 2. Rate-limited /api/audit returns 429 BEFORE parsing uploads
        with (
            mock.patch.object(web, "check_audit_rate_limit", return_value=False),
            mock.patch.object(web, "build_combined_prompt_from_payload") as m_build,
        ):
            st_rl, _ = self._post_json("/api/audit", payload)
        self.assertEqual(st_rl, 429)
        m_build.assert_not_called()

        # 3. Unknown POST route returns 404 BEFORE parsing uploads
        with mock.patch.object(web, "build_combined_prompt_from_payload") as m_build:
            st_nf, _ = self._post_json("/api/does-not-exist", payload)
        self.assertEqual(st_nf, 404)
        m_build.assert_not_called()

        # 4. Corrupt .xlsx returns HTTP 400 (never HTTP 500)
        corrupt_b64 = base64.b64encode(b"not-a-valid-zip-workbook").decode("ascii")
        st_bad, data_bad = self._post_json(
            "/api/verify",
            {"prompt": "Check bad xlsx", "files": [{"name": "bad.xlsx", "encoding": "base64", "content": corrupt_b64}]},
        )
        self.assertEqual(st_bad, 400)
        self.assertIn("invalid .xlsx", data_bad["error"].lower())

        # 5. Too many files returns HTTP 400
        too_many_files = [{"name": f"f{i}.txt", "encoding": "utf8", "content": "hi"} for i in range(web.MAX_UPLOAD_FILES + 1)]
        st_many, data_many = self._post_json("/api/verify", {"prompt": "hi", "files": too_many_files})
        self.assertEqual(st_many, 400)
        self.assertIn("too many uploaded files", data_many["error"].lower())

    def test_web_audit_surfaces_prose_calc_checks_and_avoids_duplicate_noncompliant_display(self) -> None:
        prose_chk_dict = {
            "category": "PROSE_CALC",
            "summary": "Product Alpha — Gross Margin: `((price - cost) / price) * 100` = 33.33 (DISCREPANCY: computed 33.33, NOT stated 50)",
            "details": {"entity": "Product Alpha", "computed_value": 33.33, "has_discrepancy": True},
        }
        fake_res = cubit.RoutedExecutionResult(
            text="Plain unformatted report noting true gross margin is 33.33%, not 50%.",
            mode="audit",
            model_used="gemini-3.8-flash",
            model_tier_used="fast",
            usage={"prompt": 200, "completion": 60, "thoughts": 0, "cached": 0, "total": 260},
            total_tokens=260,
            latency_ms=320,
            pack_used="builder",
            verifier_checks=["PROSE_CALC"],
            verifier_report_checks=[prose_chk_dict],
        )
        with (
            mock.patch.object(cubit, "get_api_key", return_value="mock-key"),
            mock.patch.object(cubit, "run_cubit_routed", return_value=fake_res),
        ):
            st, data = self._post_json(
                "/api/audit",
                {
                    "prompt": "Product Alpha sells at $180 with $120 unit cost, claiming 50% margin.",
                    "mode": "audit",
                    "tier": "fast",
                    "pack": "builder",
                },
            )
        self.assertEqual(st, 200)
        self.assertEqual([c["category"] for c in data["checks"]], ["PROSE_CALC"])
        # Non-compliant output appears once in answer, not duplicated into work
        self.assertEqual(data["answer"], fake_res.text)
        self.assertEqual(data["work"], "")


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

    def test_mcp_hides_server_root_path_handles_bad_xlsx_and_caps_stdio_frames(self) -> None:
        # 1. Access-denied message must NOT disclose the server's full allowed_root filesystem path
        with mock.patch.dict(os.environ, {"CUBIT_MCP_ALLOWED_ROOT": str(self.allowed_root)}):
            res_out = mcp.dispatch_tool("cubit_verify", {"attach_files": [str(self.outside_file)]})
        self.assertIn("error", res_out)
        self.assertNotIn(str(self.allowed_root), res_out["error"])

        # 2. Corrupt / XXE .xlsx returns clean tool error (isError=True) rather than uncaught RuntimeError
        bad_xlsx = self.allowed_root / "corrupt.xlsx"
        bad_xlsx.write_bytes(b"not-a-zip")
        with mock.patch.dict(os.environ, {"CUBIT_MCP_ALLOWED_ROOT": str(self.allowed_root)}):
            res_bad = mcp.dispatch_tool("cubit_verify", {"attach_files": ["corrupt.xlsx"]})
            self.assertIn("error", res_bad)
            self.assertIn("invalid .xlsx", res_bad["error"].lower())

        # 3. Content-Length framing rejects <= 0 and oversized lengths cleanly
        for bad_hdr in ("Content-Length: 0\r\n\r\n", "Content-Length: -10\r\n\r\n", f"Content-Length: {mcp.MAX_STDIO_FRAME_BYTES + 1}\r\n\r\n"):
            with self.subTest(bad_hdr=bad_hdr.strip()):
                with self.assertRaises(ValueError):
                    mcp._read_next_message(io.StringIO(bad_hdr))

        valid_body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        framed = f"Content-Length: {len(valid_body)}\r\n\r\n{valid_body}"
        parsed = mcp._read_next_message(io.StringIO(framed))
        self.assertEqual(parsed, {"jsonrpc": "2.0", "id": 1, "method": "ping"})


if __name__ == "__main__":
    unittest.main()
