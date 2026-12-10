"""
Offline unit & integration test suite for Cubit Enterprise v1.0.0-alpha.

Covers:
  - Unified version numbering & secular enterprise decoupling (no personal/scholar/citation-ID bureaucracy)
  - Answer-First format contract, mode-aware repair prompts, and idempotent blind-judge normalizer
  - Heuristic routing, complexity scoring, hybrid tiers, specialist fault tolerance, and REST retry/budget guards
  - Deterministic neuro-symbolic verifier (financial, real-scale tables, non-financial contracts/staffing, European decimals)
  - Closed-loop post-generation verifier gate and targeted repair
  - Episodic precedent memory (selective retrieval, mtime cache invalidation, atomic writes)
  - Hardened pure-stdlib .xlsx reader (QuickBooks banner skipping, XXE/DTD & ZIP-bomb guards)
  - Eval harness helpers (provider, judge decoder, Promptfoo reporter, batch runner, YAML suites)

Zero live API calls, zero external dependencies (Python stdlib unittest only).
"""

import base64
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import types
import unittest
import urllib.error
import zipfile
from unittest import mock

TESTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
APP_DIR = REPO_ROOT / "app"
EVAL_DIR = REPO_ROOT / "eval"
for _p in (str(APP_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import Cubit as cubit
import cubit_memory as cm
import cubit_mcp_server as mcp
import cubit_output as co
import cubit_verifier as cv
import cubit_web_app as web
import cubit_judge_provider as judge_prov
import cubit_provider as cubit_prov
import run_batch_eval as rbe
import run_promptfoo as rp


class TestDecouplingAndVersioning(unittest.TestCase):
    def test_unified_version_across_core_modules(self) -> None:
        self.assertEqual(co.CUBIT_VERSION, "v1.0.0-alpha")
        self.assertEqual(cubit.CUBIT_VERSION, co.CUBIT_VERSION)
        self.assertEqual(co.OUTPUT_VERSION, co.CUBIT_VERSION)
        self.assertEqual(cm.MEMORY_VERSION, co.CUBIT_VERSION)
        self.assertEqual(cv.VERIFIER_VERSION, co.CUBIT_VERSION)
        self.assertEqual(web.WEB_APP_VERSION, co.CUBIT_VERSION)
        self.assertEqual(mcp.SERVER_INFO["version"], co.CUBIT_VERSION)
        self.assertIn("v1.0.0-alpha", cv.__doc__ or "")

    def test_default_pack_is_enterprise_and_personal_and_scholar_removed(self) -> None:
        self.assertEqual(cubit.DEFAULT_PACK, "enterprise")
        self.assertEqual(cubit.VALID_MODES, ("audit", "resolve", "concord", "matrix"))
        self.assertNotIn("scholar", cubit.VALID_MODES)
        packs = cubit.list_available_packs()
        self.assertIn("enterprise", packs)
        self.assertIn("builder", packs)
        self.assertNotIn("personal", packs)
        # Unknown pack gracefully falls back to enterprise
        self.assertEqual(cubit.get_pack_config("nonexistent_pack")["name"], "enterprise")

    def test_plain_english_guidelines_emit_no_internal_citation_codes(self) -> None:
        id_pat = re.compile(r"\b(?:P\d+\.\d+|G\d+|Pr\d{2})\b")
        for pack in ("enterprise", "builder"):
            for mode in cubit.VALID_MODES:
                disc = cubit.load_core_discipline(mode=mode, prompt="Audit vendor spend table", compact=True, pack=pack)
                self.assertTrue(len(disc) > 200)
                self.assertIsNone(id_pat.search(disc), f"Unexpected internal code in {pack}/{mode} prompt: {id_pat.findall(disc)}")
                bud = cubit.estimate_prompt_budget(mode, "Evaluate SLA cap.", compact=True, pack=pack)
                self.assertLess(bud["est_system_tokens"], 1800)

        for lens_name, lens_prompt in cubit.SPECIALIST_LENSES:
            scoped = cubit.build_specialist_discipline(lens_name, pack="enterprise")
            self.assertIsNone(id_pat.search(scoped))
            self.assertIsNone(id_pat.search(lens_prompt))

    def test_web_app_has_no_billing_or_eval_import_coupling(self) -> None:
        src = (APP_DIR / "cubit_web_app.py").read_text(encoding="utf-8")
        self.assertNotIn("run_promptfoo", src)
        self.assertNotIn("usage_store", src)
        self.assertNotIn("stage1_saas", src)
        self.assertNotIn("stripe", src.lower())


class TestAnswerFirstAndNormalizer(unittest.TestCase):
    def test_strict_markers_parse_and_display(self) -> None:
        raw = "===ANSWER===\nFlawed premise: sample size is 1.\n===WORK===\n- Anecdote cannot generalize."
        parsed = co.parse_cubit_response(raw)
        self.assertTrue(parsed.compliant_format)
        self.assertEqual(parsed.answer, "Flawed premise: sample size is 1.")
        self.assertIn("Anecdote cannot generalize.", parsed.work)
        self.assertEqual(co.check_answer_first_compliance(parsed), [])
        self.assertIn("--show-work", co.format_for_display(parsed, show_work=False))
        self.assertIn("Work:", co.format_for_display(parsed, show_work=True))

    def test_markdown_fallback_empty_and_bloated_answer_compliance(self) -> None:
        md_raw = "### Answer\nShort verdict.\n### Work\n- Bullet 1"
        parsed_md = co.parse_cubit_response(md_raw)
        self.assertFalse(parsed_md.compliant_format)
        self.assertEqual(parsed_md.answer, "Short verdict.")
        self.assertIn("Bullet 1", parsed_md.work)

        empty = co.parse_cubit_response("")
        self.assertFalse(empty.compliant_format)
        self.assertEqual(co.format_for_display(empty), "<empty response>")

        bloated = co.ParsedCubitResponse(answer="x" * 805, work="- ok", compliant_format=True, raw="")
        issues = co.check_answer_first_compliance(bloated, max_answer_chars=800)
        self.assertTrue(any("too long" in i.lower() for i in issues))

    def test_inverted_markers_preserve_body_and_flag_non_compliant(self) -> None:
        inverted = "===WORK===\n- Step 1\n===ANSWER===\nDirect verdict."
        parsed = co.parse_cubit_response(inverted)
        self.assertFalse(parsed.compliant_format)
        self.assertIn("Direct verdict.", parsed.answer)

    def test_mode_aware_repair_prompt_omits_delimiters_for_concord_and_matrix(self) -> None:
        rep_audit = co.build_repair_prompt("bad output", ["Missing strict delimiters"], mode="audit")
        self.assertIn("===ANSWER===", rep_audit)
        self.assertNotIn("VALID IDS", rep_audit)

        rep_matrix = co.build_repair_prompt("bad matrix", ["Unexpected delimiters"], mode="matrix")
        self.assertIn("do NOT add `===ANSWER===` or `===WORK===`", rep_matrix)

    def test_blind_normalizer_is_idempotent_and_strips_artifacts(self) -> None:
        sample = (
            "===ANSWER===\n"
            "2. Cubit v1.0.0-alpha + Flash (Enterprise): Hold payment release [Inference].\n"
            "===WORK===\n"
            "VERIFIED QUANTITATIVE PRE-CHECK (auto-computed):\n"
            "- [TABLE_SUM_MISMATCH] Ledger checks: True total is $25,000, not $20,000 [GDPR].\n"
            "- [BURN_CLOCK]: 3.5 hours left.\n"
            "[ESCALATE]\n"
        )
        once = co.normalize_for_blind_judge(sample)
        twice = co.normalize_for_blind_judge(once)
        self.assertEqual(once, twice)
        self.assertNotIn("===ANSWER===", once)
        self.assertNotIn("===WORK===", once)
        self.assertNotIn("TABLE_SUM_MISMATCH", once)
        self.assertNotIn("BURN_CLOCK", once)
        self.assertNotIn("Cubit v1.0.0-alpha", once)
        self.assertNotIn("[ESCALATE]", once)
        self.assertIn("[GDPR]", once)
        self.assertIn("Key analysis:", once)


class TestRoutingComplexityAndExecutionTiers(unittest.TestCase):
    def setUp(self) -> None:
        cubit.reset_frontier_budget()
        cubit.reset_model_cooldowns()

    def test_heuristic_route_and_repl_parser(self) -> None:
        self.assertEqual(cubit.heuristic_route("Audit this claim: 99% uptime proves zero defects."), "audit")
        self.assertEqual(cubit.heuristic_route("Should we ship tonight or delay 48 hours?"), "resolve")
        self.assertEqual(cubit.heuristic_route("Reconcile Product and Security on release cadence."), "concord")
        self.assertEqual(cubit.heuristic_route("Blueprint a lightweight deployment architecture."), "matrix")
        self.assertEqual(cubit.parse_repl_command("/pack builder"), ("/pack", "builder"))
        self.assertEqual(cubit.parse_repl_command("Audit this memo"), ("", "Audit this memo"))

    def test_score_prompt_complexity_tables_and_high_stakes(self) -> None:
        simple = "Audit: 99.9% uptime last quarter proves reliability is solved."
        self.assertLess(cubit.score_prompt_complexity(simple, "audit", 0), cubit.COMPLEXITY_DEEP_THRESHOLD)

        complex_table = (
            "Audit GDPR compliance exposure ($500k penalty, 72 hours SLA, 15% cap) vs. latency trade-off:\n"
            "Vendor;Spend\nAlpha;$10000\nBeta;$15000\nTotal;$20000"
        )
        self.assertGreaterEqual(cubit.score_prompt_complexity(complex_table, "audit", 0), cubit.COMPLEXITY_DEEP_THRESHOLD)

    def test_pacer_free_vs_tier1_and_429_cooldown(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUBIT_MIN_CALL_INTERVAL", None)
            os.environ.pop("CUBIT_API_TIER", None)
            self.assertAlmostEqual(cubit.get_min_call_interval(), cubit.DEFAULT_FREE_MIN_INTERVAL, places=2)
            self.assertAlmostEqual(cubit.get_min_call_interval("tier1"), cubit.DEFAULT_TIER1_MIN_INTERVAL, places=2)
        self.assertGreaterEqual(cubit.MODEL_COOLDOWN_429_SECONDS, 60.0)

    def test_post_generation_verifier_gate_triggers_targeted_repair(self) -> None:
        csv_prompt = "Vendor,Spend\nAlpha,$10000\nBeta,$15000\nTotal,$20000"
        bad_pass1 = cubit.GenerationResult(
            text="===ANSWER===\nThe table looks fine at $20,000.\n===WORK===\n- Totals appear reasonable.",
            model_used="gemini-3.8-flash",
            usage={"prompt": 200, "completion": 50, "thoughts": 0, "total": 250},
        )
        good_repair = cubit.GenerationResult(
            text="===ANSWER===\nHold release: true sum is $25,000, not $20,000.\n===WORK===\n- Alpha ($10,000) + Beta ($15,000) = $25,000 vs reported $20,000.",
            model_used="gemini-3.8-flash",
            usage={"prompt": 220, "completion": 60, "thoughts": 0, "total": 280},
        )
        with (
            mock.patch.object(cubit, "run_cubit_mode_detailed", return_value=bad_pass1),
            mock.patch.object(cubit, "generate_content_detailed", return_value=good_repair),
        ):
            res = cubit.run_cubit_routed(
                api_key="test-key",
                mode="audit",
                prompt=csv_prompt,
                tier="fast",
                pack="enterprise",
            )
        self.assertTrue(res.repair_attempted)
        self.assertEqual(res.model_tier_used, "fast_repaired")
        self.assertEqual(res.verifier_post_issues, [])
        self.assertIn("$25,000", res.text)

    def test_parallel_specialist_survives_single_lens_failure_and_uses_zero_frontier(self) -> None:
        call_count = {"n": 0}

        def _fake_gen(**kwargs):
            call_count["n"] += 1
            sys_txt = kwargs.get("system_instruction") or ""
            if "Legal, Compliance" in sys_txt:
                raise RuntimeError("transient lens failure")
            if "MODE=SYNTHESIZE" in sys_txt:
                return cubit.GenerationResult(
                    text="===ANSWER===\nSynthesized verdict: cap exposure and phase rollout.\n===WORK===\n- Combined premise and structural checks.",
                    model_used="gemini-3.8-flash",
                    usage={"prompt": 300, "completion": 100, "thoughts": 20, "total": 420},
                )
            return cubit.GenerationResult(
                text="- Specialist bullet with concrete finding.",
                model_used="gemini-3.8-flash",
                usage={"prompt": 150, "completion": 60, "thoughts": 10, "total": 220},
            )

        with mock.patch.object(cubit, "generate_content_detailed", side_effect=_fake_gen):
            res = cubit.run_cubit_routed(
                api_key="test-key",
                mode="resolve",
                prompt="Should we sign the vendor contract with a $500k penalty cap?",
                tier="specialist",
                pack="enterprise",
            )
        self.assertEqual(res.model_tier_used, "specialist_flash")
        self.assertEqual(cubit.get_frontier_call_count(), 0)
        self.assertIn("Synthesized verdict", res.text)

    def test_escalate_prose_mention_does_not_trigger_false_escalation(self) -> None:
        text = "===ANSWER===\nAdopt staged rollout.\n===WORK===\n- Mentioning [ESCALATE] in prose should not escalate."
        fmt, has_esc = cubit._evaluate_output_gates(text, "resolve")
        self.assertEqual(fmt, [])
        self.assertFalse(has_esc)

        text_esc = "===ANSWER===\nNeeds review.\n===WORK===\n- Unresolved legal conflict.\n[ESCALATE]"
        _, has_esc2 = cubit._evaluate_output_gates(text_esc, "resolve")
        self.assertTrue(has_esc2)

    def test_preserves_key_numbers_numeric_equivalence(self) -> None:
        orig = "Exposure is $1,120,000 across 15% of accounts."
        rep_ok = "Exposure equals $1.12M across 15.0% of accounts."
        rep_bad = "Exposure is significant across accounts."
        self.assertTrue(cubit._preserves_key_numbers(orig, rep_ok))
        self.assertFalse(cubit._preserves_key_numbers(orig, rep_bad))

    def test_thinking_budget_never_starves_visible_output_and_400_progressive_strip(self) -> None:
        seen_payloads: list[dict] = []

        def _fake_single(api_key, model, data_bytes, timeout):
            payload = json.loads(data_bytes.decode("utf-8"))
            seen_payloads.append(payload)
            if "thinkingConfig" in payload.get("generationConfig", {}):
                return None, 400, "thinkingConfig unsupported", {}
            return '{"pass": true}', 200, "", {"prompt": 10, "completion": 5, "thoughts": 0, "cached": 0, "total": 15}

        with mock.patch.object(cubit, "_call_single_model", side_effect=_fake_single):
            res = cubit.generate_content_detailed(
                api_key="k",
                model="gemini-3.8-flash",
                user_text="hi",
                max_output_tokens=2048,
                thinking_budget=2048,
                response_mime_type="application/json",
                allow_fallback=False,
            )
        self.assertEqual(res.text, '{"pass": true}')
        # First call expanded maxOutputTokens above thinkingBudget
        self.assertGreaterEqual(seen_payloads[0]["generationConfig"]["maxOutputTokens"], 4096)
        # Second call stripped thinkingConfig while preserving responseMimeType
        self.assertNotIn("thinkingConfig", seen_payloads[1]["generationConfig"])
        self.assertEqual(seen_payloads[1]["generationConfig"].get("responseMimeType"), "application/json")


class TestDeterministicVerifiersAndHardening(unittest.TestCase):
    def test_safe_ast_math_and_blocks_code_injection(self) -> None:
        self.assertAlmostEqual(cv.safe_eval_math("(100 + 50) * 2 / 3"), 100.0, places=6)
        for malicious in ("__import__('os').system('echo pwn')", "open('x')", "2 ** 10000"):
            with self.assertRaises(ValueError):
                cv.safe_eval_math(malicious)

    def test_real_scale_financial_and_table_verifiers_and_post_gate(self) -> None:
        # 1. Mixed currency exact per-currency subtotals
        p_fx = (
            "| Corridor | Spend |\n|---|---|\n"
            "| A | $100,000.50 |\n| B | $250,000.25 |\n"
            "| C | €80,000.10 |\n| D | €120,000.40 |\n| Total | $550,001.25 |"
        )
        rep_fx = cv.run_deterministic_verifiers(p_fx)
        fx_c = [c for c in rep_fx.checks if c.category == "TABLE_MIXED_CURRENCY_SUM"]
        self.assertEqual(len(fx_c), 1)
        self.assertAlmostEqual(fx_c[0].details["currency_subtotals"]["$"], 350000.75, places=2)
        self.assertAlmostEqual(fx_c[0].details["currency_subtotals"]["\u20ac"], 200000.50, places=2)

        # 2. Combined row-product error + duplicates -> TABLE_RECONCILED_NET_TOTAL
        p_rec = (
            "| Vendor | Qty | Unit Cost | Total Spend |\n|---|---|---|---|\n"
            "| Alpha | 10 | $100 | $1,000 |\n"
            "| Beta | 20 | $50 | $800 |\n"
            "| Gamma | 5 | $200 | $1,000 |\n"
            "| Alpha | 10 | $100 | $1,000 |\n"
            "| Gamma | 5 | $200 | $1,000 |\n"
            "| Total | 50 | - | $4,500 |"
        )
        rep_rec = cv.run_deterministic_verifiers(p_rec)
        rec_c = [c for c in rep_rec.checks if c.category == "TABLE_RECONCILED_NET_TOTAL"]
        self.assertEqual(len(rec_c), 1)
        self.assertAlmostEqual(rec_c[0].details["reconciled_net_total"], 3000.0, places=2)
        self.assertTrue(len(cv.verify_output_against_checks("Looks fine at $4,500.", rep_rec)) > 0)
        self.assertEqual(
            cv.verify_output_against_checks(
                "Raw sum is $4,800; Beta should be $1,000 (product-corrected $5,000); removing duplicate Alpha and Gamma rows yields reconciled net total $3,000.",
                rep_rec,
            ),
            [],
        )

        # 3. Buried negative-margin SKUs in 40-row catalog
        rows_40 = ["SKU,Units Sold,Unit Price,Unit Cost"]
        for i in range(1, 41):
            rows_40.append(f"SKU-{i:03d},100,$40.00,$55.00" if i in (13, 29, 37) else f"SKU-{i:03d},100,$80.00,$50.00")
        rep_nm = cv.run_deterministic_verifiers("\n".join(rows_40))
        nm_c = [c for c in rep_nm.checks if c.category == "TABLE_NEGATIVE_MARGIN_ROWS"]
        self.assertEqual(len(nm_c), 1)
        self.assertEqual(nm_c[0].details["count"], 3)
        self.assertAlmostEqual(nm_c[0].details["total_loss"], 4500.0, places=2)

        # 4. Cross-table grand-total mismatch & stacked discounts
        p_ct = (
            "Table 1:\nRegion,Q4 Revenue\nEast,$120000\nWest,$130000\nTotal,$250000\n\n"
            "Table 2:\nProduct,Q4 Revenue\nCore,$150000\nAddOns,$130000\nTotal,$280000"
        )
        ct_c = [c for c in cv.run_deterministic_verifiers(p_ct).checks if c.category == "CROSS_TABLE_TOTAL_MISMATCH"]
        self.assertEqual(len(ct_c), 1)
        self.assertAlmostEqual(ct_c[0].details["diff"], 30000.0, places=2)

        # Unstructured prose triggers zero deterministic table checks (handled by entity-bound prose math instead)
        stacked_prose = "Procurement offers 20% + 15% + 10% stacked discounts totaling 45% off list price."
        self.assertEqual(cv.run_deterministic_verifiers(stacked_prose).checks, [])

    def test_non_financial_prose_produces_zero_unscoped_regex_checks(self) -> None:
        p_not = "Today is 2026-04-15. Our vendor MSA auto-renews on 2026-06-01 and requires 60 days' prior written notice to cancel."
        self.assertEqual(cv.run_deterministic_verifiers(p_not).checks, [])

        p_stf = "We have 8 nurses working maximum 40 hours/week to maintain 24/7 ICU coverage with at least 2 nurses on duty at all times."
        self.assertEqual(cv.run_deterministic_verifiers(p_stf).checks, [])

        p_cd = (
            "MSA Section 4: Payment terms are Net 30, breach notification within 24 hours, and 99.95% monthly uptime SLA.\n"
            "Order Form Exhibit B: Payment terms are Net 90, breach notification within 72 hours, and 99.9% monthly uptime SLA."
        )
        self.assertEqual(cv.run_deterministic_verifiers(p_cd).checks, [])
        # Legacy unscoped prose-regex functions have been permanently pruned
        self.assertFalse(hasattr(cv, "verify_base_rate_ppv"))
        self.assertFalse(hasattr(cv, "verify_rate_and_budget_caps"))
        self.assertFalse(hasattr(cv, "verify_timeline_deadlines"))
        self.assertFalse(hasattr(cv, "verify_non_financial_constraints"))

    def test_v631_european_decimals_semicolon_csv_and_quickbooks_banner_xlsx(self) -> None:
        self.assertAlmostEqual(cv.parse_scaled_number("€14.820,40"), 14820.40, places=2)
        self.assertAlmostEqual(cv.parse_scaled_number("€45,90"), 45.90, places=2)
        self.assertAlmostEqual(cv.parse_scaled_number("$14,820.40"), 14820.40, places=2)
        self.assertAlmostEqual(cv.parse_scaled_number("1,250,000"), 1250000.0, places=1)

        eu_csv = (
            "```csv\n"
            "EU Q4 Lieferanten Export\n"
            "Lieferant;Betrag\n"
            "Alpha GmbH;€10.500,50\n"
            "Beta AG;€14.250,25\n"
            "Total;€20.000,00\n"
            "```"
        )
        rep_eu = cv.run_deterministic_verifiers(eu_csv)
        sum_hits = [c for c in rep_eu.checks if c.category == "TABLE_SUM_MISMATCH"]
        self.assertEqual(len(sum_hits), 1)
        self.assertAlmostEqual(sum_hits[0].details["actual_sum"], 24750.75, places=2)

        # Built-in sample.xlsx has 1-cell QuickBooks banner row, product error, duplicate, and sum mismatch
        sample_b = web.build_sample_xlsx_bytes()
        csv_blk = cubit.extract_xlsx_as_csv_blocks(sample_b, filename="sample_q4_ap_ledger.xlsx")
        self.assertIn("Sheet Notes: ACME Corp Q4 Vendor Payout Export", csv_blk)
        v_res = web.handle_verify_payload({
            "prompt": "Pre-check sample Excel",
            "files": [{"name": "sample_q4_ap_ledger.xlsx", "encoding": "base64", "content": base64.b64encode(sample_b).decode("ascii")}],
        })
        cats = {c["category"] for c in v_res["checks"]}
        self.assertTrue({"TABLE_SUM_MISMATCH", "TABLE_ROW_PRODUCT_MISMATCH", "TABLE_DUPLICATE_ROW_CHECK", "TABLE_RECONCILED_NET_TOTAL"}.issubset(cats))

    def test_v631_xlsx_zipbomb_xxe_owasp_headers_and_rate_limiting(self) -> None:
        # 1. XML DTD / ENTITY (XXE / Billion-Laughs) inside .xlsx must be blocked
        xxe_buf = io.BytesIO()
        with zipfile.ZipFile(xxe_buf, "w") as zf:
            zf.writestr("xl/sharedStrings.xml", '<!DOCTYPE lolz [<!ENTITY lol "lol">]><sst><si><t>&lol;</t></si></sst>')
            zf.writestr("xl/worksheets/sheet1.xml", "<worksheet><sheetData/></worksheet>")
        with self.assertRaises(RuntimeError) as cm_xxe:
            cubit.extract_xlsx_as_csv_blocks(xxe_buf.getvalue(), filename="evil.xlsx")
        self.assertIn("DTD/ENTITY", str(cm_xxe.exception))

        # 2. ZIP-bomb entry flood (>200 entries) inside .xlsx must be blocked
        flood_buf = io.BytesIO()
        with zipfile.ZipFile(flood_buf, "w") as zf:
            for idx in range(205):
                zf.writestr(f"xl/dummy_{idx}.xml", "<x/>")
        with self.assertRaises(RuntimeError) as cm_flood:
            cubit.extract_xlsx_as_csv_blocks(flood_buf.getvalue(), filename="flood.xlsx")
        self.assertIn("entries", str(cm_flood.exception))

        # 3. OWASP security headers & per-IP rate limiter
        hdr_keys = {k for k, _ in web.SECURITY_HEADERS}
        self.assertTrue({"X-Content-Type-Options", "X-Frame-Options", "Content-Security-Policy", "Referrer-Policy"}.issubset(hdr_keys))
        test_ip = "198.51.100.42"
        with web._RATE_LOCK:
            web._AUDIT_RATE_BUCKETS.clear()
        self.assertTrue(web.check_audit_rate_limit(test_ip, limit_per_min=2, now_ts=100.0))
        self.assertTrue(web.check_audit_rate_limit(test_ip, limit_per_min=2, now_ts=101.0))
        self.assertFalse(web.check_audit_rate_limit(test_ip, limit_per_min=2, now_ts=102.0))
        self.assertTrue(web.check_audit_rate_limit(test_ip, limit_per_min=2, now_ts=165.0))

        # 4. In-memory handle_audit_payload with sub_calls
        fake_res = types.SimpleNamespace(
            text="===ANSWER===\nReject wire release; sum is $25,000 not $20,000.\n===WORK===\n- Verified sum $25,000 vs $20,000.",
            model_used="gemini-3.8-flash",
            model_tier_used="fast",
            latency_ms=420,
            total_tokens=1500,
            usage={"prompt": 1000, "completion": 400, "thoughts": 100, "cached": 0, "total": 1500},
            sub_calls=[{"step": "fast_pass_1", "model": "gemini-3.8-flash", "prompt_tokens": 1000, "completion_tokens": 400, "thoughts_tokens": 100, "cached_tokens": 0}],
        )
        with mock.patch.object(cubit, "run_cubit_routed", return_value=fake_res):
            out_aud = web.handle_audit_payload(
                {"prompt": "Vendor,Spend\nA,$10000\nB,$15000\nTotal,$20000", "mode": "audit", "tier": "fast", "pack": "builder"},
                api_key="test-key",
            )
        self.assertEqual(out_aud["pack"], "builder")
        self.assertGreater(out_aud["est_cost_usd"], 0.0)
        self.assertIn("TABLE_SUM_MISMATCH", [c["category"] for c in out_aud["checks"]])


class TestPrecedentMemoryAndEvalHarness(unittest.TestCase):
    def test_precedent_memory_retrieval_cache_and_atomic_roundtrip(self) -> None:
        ent_dir = REPO_ROOT / "packs" / "enterprise"
        hits = cm.retrieve_precedents(
            "Our EU GDPR PII tokenization forwards pseudonymized records out of Frankfurt with a re-identification key.",
            ent_dir,
        )
        self.assertTrue(any(h.get("id") == "PREC-01" for h in hits))
        formatted = cm.format_precedents_for_prompt(hits)
        self.assertIn("Pseudonymized Data", formatted)
        # No internal P/G/Pr citation codes emitted into prompt
        self.assertNotRegex(formatted, r"\(P\d+\.\d+")

        # Unrelated prompt receives zero noise
        self.assertEqual(cm.retrieve_precedents("Schedule a team lunch next Thursday.", ent_dir), [])

        with tempfile.TemporaryDirectory() as td:
            pdir = pathlib.Path(td)
            cm.record_precedent(pdir, "T-01", "Custom Rule", ["widget", "sprocket"], "Verify widget-sprocket ratio.")
            loaded = cm.load_precedents(pdir)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["id"], "T-01")

    def test_eval_suites_and_helpers_offline(self) -> None:
        suites = [
            EVAL_DIR / "enterprise_scale_gauntlet.yaml",
            EVAL_DIR / "hard_gauntlet.yaml",
            EVAL_DIR / "nonfinancial_gauntlet.yaml",
        ]
        for sp in suites:
            self.assertTrue(sp.exists(), f"Missing suite: {sp}")
            raw = sp.read_text(encoding="utf-8")
            self.assertNotIn("ledger_citation_issues", raw)
            tests = rbe.parse_suite_tests(sp)
            self.assertGreaterEqual(len(tests), 6, f"Expected >= 6 tests in {sp.name}")

        # Judge JSON fence stripping & provider/reporter helpers
        self.assertEqual(
            json.loads(judge_prov._strip_json_fences('```json\n{"pass": true, "score": 1.0}\n```')),
            {"pass": True, "score": 1.0},
        )
        self.assertEqual(rp.sanitize_out_tag("Q4: Audit / Run*"), "Q4_Audit_Run")
        self.assertTrue(cubit_prov._as_bool("true"))
        self.assertFalse(cubit_prov._as_bool("false"))

        # Judge provider defaults to MODEL_FRONTIER (not flash-lite) per GEMINI.md Rule 6
        fake_judge_gen = cubit.GenerationResult(
            text='{"pass": true, "score": 1.0}',
            model_used=cubit.MODEL_FRONTIER,
            usage={"prompt": 50, "completion": 10, "thoughts": 0, "cached": 0, "total": 60},
        )
        with (
            mock.patch.object(cubit, "get_api_key", return_value="mock-key"),
            mock.patch.object(cubit, "generate_content_detailed", return_value=fake_judge_gen) as m_jgen,
        ):
            j_res = judge_prov.call_api('Return JSON {"pass": true}', {"config": {}}, {})
        self.assertEqual(m_jgen.call_args.kwargs["model"], cubit.MODEL_FRONTIER)
        self.assertEqual(j_res["metadata"]["judge_model_used"], cubit.MODEL_FRONTIER)

        # cubit_provider exposes and forwards enable_prose_math
        fake_routed = cubit.RoutedExecutionResult(
            text="===ANSWER===\nOK\n===WORK===\n- Done",
            mode="audit",
            model_used="gemini-3.8-flash",
            model_tier_used="fast",
        )
        with (
            mock.patch.object(cubit, "get_api_key", return_value="mock-key"),
            mock.patch.object(cubit, "run_cubit_routed", return_value=fake_routed) as m_rout,
        ):
            cubit_prov.call_api("Audit this.", {"config": {"mode": "audit", "enable_prose_math": False}}, {})
        self.assertFalse(m_rout.call_args.kwargs["enable_prose_math"])

        # MCP protocol handshake & offline tools
        r_init = mcp.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        self.assertEqual(r_init["result"]["serverInfo"]["version"], "v1.0.0-alpha")
        r_bud = mcp.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "cubit_budget", "arguments": {"prompt": "Audit Q4 vendor spend."}}})
        bud_data = json.loads(r_bud["result"]["content"][0]["text"])
        self.assertEqual(bud_data["pack"], "enterprise")


if __name__ == "__main__":
    unittest.main()
