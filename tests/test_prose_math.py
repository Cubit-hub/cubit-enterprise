"""
Offline unit & integration test suite for Ticket 3B:
  - Structured-tables-only default deterministic verification (no unscoped prose regex cross-wiring)
  - Entity-bound prose math pipeline (`app/cubit_prose_math.py`)
  - Safe AST variable resolution, calendar date helpers, security, fault tolerance, and item capping
  - Table duplicate-row false-positive fix (all distinguishing columns checked)
  - End-to-end mocked `run_cubit_routed()` telemetry & post-generation verifier gate

Zero live API calls, zero external dependencies (Python stdlib unittest only).
"""

import json
import pathlib
import sys
import unittest
from unittest import mock

TESTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import Cubit as cubit
import cubit_mcp_server as mcp
import cubit_prose_math as pm
import cubit_verifier as cv
import cubit_web_app as web


class TestAntiCrossWiringAndProseMath(unittest.TestCase):
    def test_multi_entity_memo_zero_regex_cross_wiring_and_exact_prose_math(self) -> None:
        memo = (
            "Paragraph 1 — Division A (Hardware): Legacy fulfillment runs at a 40% gross margin "
            "due to freight and warehouse overhead across regional distribution hubs.\n\n"
            "Paragraph 2 — Operations Note: Support ticket routing is being consolidated into one queue "
            "before the Q3 board review.\n\n"
            "Paragraph 3 — Division B (Cloud SaaS): Customer acquisition cost (CAC) is $14,400 with "
            "monthly ARPU of $1,200 and a 75% gross margin. Sales claims payback is 12 months."
        )

        # 1. Default deterministic verifier runs structured tables ONLY -> ZERO cross-wired regex hits
        default_rep = cv.run_deterministic_verifiers(memo)
        self.assertEqual(default_rep.checks, [])

        # Confirm quarantined legacy regex WOULD have cross-wired Division A's 40% GM into Division B (30.0 mo)
        legacy_rep = cv.run_deterministic_verifiers(memo, include_legacy_prose_regex=True)
        legacy_cac = [c for c in legacy_rep.checks if c.category == "CAC_PAYBACK"]
        self.assertEqual(len(legacy_cac), 1)
        self.assertAlmostEqual(legacy_cac[0].details["true_payback_mo"], 30.0, places=1)

        # 2. Entity-bound prose math with mocked JSON extraction computes Division B's exact 16.0 months
        mock_json = json.dumps([
            {
                "entity": "Division B (Cloud SaaS)",
                "metric": "GM-Adjusted CAC Payback (months)",
                "inputs": {"cac": 14400, "arpu": 1200, "gm": 0.75},
                "formula": "cac / (arpu * gm)",
                "claimed_value": 12,
                "source_quote": "Division B (Cloud SaaS): CAC is $14,400 with monthly ARPU of $1,200 and a 75% gross margin.",
            }
        ])
        fake_gen = cubit.GenerationResult(
            text=mock_json,
            model_used="gemini-3.8-flash",
            usage={"prompt": 180, "completion": 95, "thoughts": 0, "cached": 0, "total": 275},
        )
        fake_fn = mock.Mock(return_value=fake_gen)

        ext = pm.extract_prose_calculations(
            text=memo,
            api_key="test-key",
            model="gemini-3.8-flash",
            generate_fn=fake_fn,
        )
        self.assertFalse(ext.skipped)
        fake_fn.assert_called_once()
        call_kw = fake_fn.call_args.kwargs
        self.assertEqual(call_kw["temperature"], 0.0)
        self.assertEqual(call_kw["thinking_budget"], 0)
        self.assertEqual(call_kw["response_mime_type"], "application/json")

        checks = pm.evaluate_prose_calculations(ext.specs)
        self.assertEqual(len(checks), 1)
        chk = checks[0]
        self.assertEqual(chk.category, "PROSE_CALC")
        self.assertEqual(chk.details["entity"], "Division B (Cloud SaaS)")
        self.assertAlmostEqual(chk.details["computed_value"], 16.0, places=4)
        self.assertTrue(chk.details["has_discrepancy"])

        block = pm.format_prose_math_block(checks)
        self.assertIn("[PROSE_CALC]", block)
        self.assertIn("Division B (Cloud SaaS)", block)
        self.assertIn("16", block)
        self.assertIn("Division B (Cloud SaaS): CAC is $14,400", block)

    def test_natural_language_contract_date_math_missed_and_upcoming(self) -> None:
        specs = [
            {
                "entity": "Vendor MSA — CloudCorp",
                "metric": "Cancellation Notice Cutoff Date",
                "inputs": {"renewal_date": "2026-06-01", "notice_days": 60},
                "formula": "date_add_days(renewal_date, -notice_days)",
                "claimed_value": "2026-04-20",
                "source_quote": "renews on June 1, 2026 unless written notice is sent 60 days prior (by Apr 20)",
            },
            {
                "entity": "Vendor MSA — CloudCorp",
                "metric": "Days Remaining to Notice Cutoff",
                "inputs": {"today": "2026-04-15", "renewal_date": "2026-06-01", "notice_days": 60},
                "formula": "date_diff_days(today, date_add_days(renewal_date, -notice_days))",
                "claimed_value": 5,
                "source_quote": "As of mid-April (2026-04-15), we still have 5 days to opt out.",
            },
            {
                "entity": "Office Lease — North Tower",
                "metric": "Upcoming Opt-Out Window (days left)",
                "inputs": {"today": "2026-04-15", "renewal_date": "2026-09-01", "notice_days": 90},
                "formula": "date_diff_days(today, date_add_days(renewal_date, -notice_days))",
                "claimed_value": 49,
                "source_quote": "Lease expires Sept 1, 2026 with 90-day notice; 49 days remain from April 15.",
            },
        ]

        checks = pm.evaluate_prose_calculations(specs)
        self.assertEqual(len(checks), 3)

        # Cutoff date = 2026-06-01 - 60 days = 2026-04-02 (discrepancy vs claimed 2026-04-20)
        self.assertEqual(checks[0].details["computed_value"], "2026-04-02")
        self.assertTrue(checks[0].details["has_discrepancy"])

        # Missed by 13 days (-13) as of 2026-04-15 (discrepancy vs claimed +5)
        self.assertEqual(checks[1].details["computed_value"], -13.0)
        self.assertTrue(checks[1].details["has_discrepancy"])

        # Upcoming deadline: 2026-09-01 - 90 days = 2026-06-03; 2026-06-03 - 2026-04-15 = +49 days (consistent!)
        self.assertEqual(checks[2].details["computed_value"], 49.0)
        self.assertFalse(checks[2].details["has_discrepancy"])


class TestSecurityFaultToleranceAndSignalGate(unittest.TestCase):
    def test_blocks_code_injection_and_handles_bad_specs_gracefully(self) -> None:
        malicious_and_bad_specs = [
            {
                "entity": "Evil1",
                "metric": "RCE",
                "inputs": {"x": 1},
                "formula": "__import__('os').system('echo pwn')",
            },
            {
                "entity": "Evil2",
                "metric": "FileRead",
                "inputs": {},
                "formula": "open('/etc/passwd')",
            },
            {
                "entity": "Evil3",
                "metric": "AttrAccess",
                "inputs": {"x": 1},
                "formula": "(1).__class__.__base__",
            },
            {
                "entity": "Evil4",
                "metric": "Subscript",
                "inputs": {"x": 1},
                "formula": "x[0]",
            },
            {
                "entity": "BadDiv0",
                "metric": "ZeroDiv",
                "inputs": {"a": 100, "b": 0},
                "formula": "a / b",
            },
            {
                "entity": "BadVar",
                "metric": "UnknownVar",
                "inputs": {"a": 10},
                "formula": "a + missing_var",
            },
            {
                "entity": "BadDate",
                "metric": "InvalidDate",
                "inputs": {"d": "2026-02-30"},
                "formula": "date_add_days(d, 10)",
            },
            "not-even-a-dict",
            None,
        ]
        self.assertEqual(pm.evaluate_prose_calculations(malicious_and_bad_specs), [])
        self.assertEqual(pm.evaluate_prose_calculations("not-a-list"), [])

    def test_ast_variable_resolution_never_corrupts_function_names(self) -> None:
        # Short variable names 'r', 'o', 'm' overlap with letters in 'round' and 'max';
        # AST-level resolution must keep function names intact and evaluate exact result.
        specs = [
            {
                "entity": "Unit Test Co",
                "metric": "Rounded Max Payback",
                "inputs": {"r": 14400, "o": 1200, "m": 0.75},
                "formula": "round(max(r / (o * m), 1), 2)",
                "claimed_value": 16.0,
                "source_quote": "r=14400, o=1200, m=0.75",
            }
        ]
        checks = pm.evaluate_prose_calculations(specs)
        self.assertEqual(len(checks), 1)
        self.assertAlmostEqual(checks[0].details["computed_value"], 16.0, places=4)
        self.assertFalse(checks[0].details["has_discrepancy"])

    def test_zero_cost_gate_skips_qualitative_and_table_only_prompts(self) -> None:
        qualitative = "Should Product ship weekly while Security wants quarterly freezes? Align both teams."
        self.assertFalse(pm.has_quantitative_prose_signals(qualitative))

        table_only_csv = (
            "Pre-check this vendor export:\n\n"
            "Vendor,Qty,Unit Cost,Total Spend\n"
            "Apex,10,$100,$1000\n"
            "Beta,20,$50,$1000\n"
            "Total,30,-,$2000"
        )
        self.assertFalse(pm.has_quantitative_prose_signals(table_only_csv))

        fenced_only = (
            "Audit attached file:\n"
            "```csv\nVendor,Spend\nAlpha,$10000\nBeta,$15000\nTotal,$20000\n```"
        )
        self.assertFalse(pm.has_quantitative_prose_signals(fenced_only))

        md_table_only = (
            "Audit this table:\n"
            "| Vendor | Spend |\n|---|---|\n| Alpha | $10,000 |\n| Beta | $15,000 |\n| Total | $20,000 |"
        )
        self.assertFalse(pm.has_quantitative_prose_signals(md_table_only))

        fake_fn = mock.Mock(side_effect=AssertionError("Must not call LLM when zero-cost gate is False"))
        res = pm.extract_prose_calculations(qualitative, api_key="k", model="gemini-3.8-flash", generate_fn=fake_fn)
        self.assertTrue(res.skipped)
        self.assertEqual(res.specs, [])
        fake_fn.assert_not_called()

    def test_extractor_handles_malformed_json_and_api_errors_gracefully(self) -> None:
        prose = "Division X spends $50,000/month with a $40,000/month budget cap."
        bad_json_res = cubit.GenerationResult(
            text="not valid json {{{",
            model_used="gemini-3.8-flash",
            usage={"prompt": 50, "completion": 10, "thoughts": 0, "cached": 0, "total": 60},
        )
        ext_bad = pm.extract_prose_calculations(
            prose, api_key="k", model="gemini-3.8-flash", generate_fn=mock.Mock(return_value=bad_json_res)
        )
        self.assertEqual(ext_bad.specs, [])
        self.assertIn("invalid JSON", ext_bad.error)

        ext_err = pm.extract_prose_calculations(
            prose, api_key="k", model="gemini-3.8-flash", generate_fn=mock.Mock(side_effect=RuntimeError("503 unavailable"))
        )
        self.assertEqual(ext_err.specs, [])
        self.assertIn("503 unavailable", ext_err.error)

    def test_caps_extracted_calculations_and_prioritizes_discrepancies(self) -> None:
        specs = []
        for idx in range(15):
            specs.append({
                "entity": f"Entity {idx}",
                "metric": f"Metric {idx}",
                "inputs": {"a": 100 + idx, "b": 2},
                "formula": "a * b",
                # Mark indices 12 and 14 as discrepant to prove they survive the cap!
                "claimed_value": (100 + idx) * 2 + (50 if idx in (12, 14) else 0),
                "source_quote": f"Entity {idx} quote",
            })
        checks = pm.evaluate_prose_calculations(specs)
        self.assertEqual(len(checks), pm.MAX_PROSE_CALCS)
        ents = [c.details["entity"] for c in checks]
        self.assertIn("Entity 12", ents[:2])
        self.assertIn("Entity 14", ents[:2])


class TestTableDuplicateRowFixAndCopy(unittest.TestCase):
    def test_distinct_invoice_id_or_date_rows_not_flagged_as_duplicates(self) -> None:
        # Include an intentional sum mismatch ($9,999 vs actual $11,000) to prove the table was genuinely parsed
        ledger_distinct_ids = (
            "Vendor,Invoice_ID,Date,Amount\n"
            'Apex Cloud,INV-101,2026-01-15,"$4,500.00"\n'
            'Apex Cloud,INV-102,2026-02-15,"$4,500.00"\n'
            'Beacon Labs,INV-103,2026-02-20,"$2,000.00"\n'
            'Total,-,-,"$9,999.00"'
        )
        rep = cv.run_deterministic_verifiers(ledger_distinct_ids)
        cats = [c.category for c in rep.checks]
        self.assertIn("TABLE_SUM_MISMATCH", cats)
        self.assertNotIn("TABLE_DUPLICATE_ROW_CHECK", cats)

        ledger_distinct_dates = (
            "| Vendor | Date | Amount |\n"
            "|---|---|---|\n"
            "| Apex Cloud | 2026-01-01 | $4,500.00 |\n"
            "| Apex Cloud | 2026-02-01 | $4,500.00 |\n"
            "| Beacon Labs | 2026-02-01 | $2,000.00 |\n"
            "| Total | - | $9,999.00 |"
        )
        rep_dates = cv.run_deterministic_verifiers(ledger_distinct_dates)
        cats_dates = [c.category for c in rep_dates.checks]
        self.assertIn("TABLE_SUM_MISMATCH", cats_dates)
        self.assertNotIn("TABLE_DUPLICATE_ROW_CHECK", cats_dates)

    def test_exact_full_row_duplicates_are_flagged_honestly(self) -> None:
        ledger_exact_dup = (
            "Vendor,Invoice_ID,Date,Amount\n"
            'Apex Cloud,INV-101,2026-01-15,"$4,500.00"\n'
            'Apex Cloud,INV-101,2026-01-15,"$4,500.00"\n'
            'Beacon Labs,INV-103,2026-02-20,"$2,000.00"\n'
            'Total,-,-,"$11,000.00"'
        )
        rep = cv.run_deterministic_verifiers(ledger_exact_dup)
        dup_hits = [c for c in rep.checks if c.category == "TABLE_DUPLICATE_ROW_CHECK"]
        self.assertEqual(len(dup_hits), 1)
        self.assertIn("potential duplicate line item to verify", dup_hits[0].summary.lower())

        block = rep.format_prompt_block()
        self.assertIn("DETERMINISTIC STRUCTURED-TABLE PRE-CHECKS", block)
        self.assertNotIn("ground truth", block.lower())

    def test_web_app_and_mcp_copy_alignment(self) -> None:
        self.assertIn("Structured Table Pre-Checks ($0)", web.HTML_PAGE)
        self.assertNotIn("Exact Ground Truth", web.HTML_PAGE)
        self.assertIn("entity-bound prose math", web.HTML_PAGE.lower())
        self.assertEqual(pm.PROSE_MATH_VERSION, cubit.CUBIT_VERSION)

        verify_tool = next(t for t in mcp.TOOLS if t["name"] == "cubit_verify")
        self.assertIn("structured tables", verify_tool["description"].lower())
        self.assertIn("markdown tables", verify_tool["description"].lower())


class TestEndToEndRoutedProseMathGate(unittest.TestCase):
    def setUp(self) -> None:
        cubit.reset_frontier_budget()
        cubit.reset_model_cooldowns()

    def test_run_cubit_routed_logs_extractor_and_enforces_prose_math_discrepancy(self) -> None:
        memo = (
            "Audit our pricing claim: Product Alpha sells at $180 with a $120 unit cost, "
            "which the team claims is a 50.0% gross margin."
        )
        extractor_gen = cubit.GenerationResult(
            text=json.dumps([
                {
                    "entity": "Product Alpha",
                    "metric": "Gross Margin (%)",
                    "inputs": {"price": 180, "cost": 120},
                    "formula": "((price - cost) / price) * 100",
                    "claimed_value": 50.0,
                    "source_quote": "Product Alpha sells at $180 with a $120 unit cost, which the team claims is a 50.0% gross margin.",
                }
            ]),
            model_used="gemini-3.8-flash",
            usage={"prompt": 160, "completion": 80, "thoughts": 0, "cached": 0, "total": 240},
        )
        # Pass 1 wrongly agrees with the 50% margin claim (missing true 33.33%)
        bad_pass1 = cubit.GenerationResult(
            text="===ANSWER===\nThe 50% gross margin looks healthy.\n===WORK===\n- Pricing covers unit cost.",
            model_used="gemini-3.8-flash",
            usage={"prompt": 250, "completion": 45, "thoughts": 0, "cached": 0, "total": 295},
        )
        # Targeted repair fixes the response to include exact 33.33% gross margin
        good_repair = cubit.GenerationResult(
            text="===ANSWER===\nFlawed: Product Alpha's true gross margin is 33.33% (($180 - $120) / $180), not 50% (which is markup on cost).\n===WORK===\n- Gross margin is $60 / $180 = 33.33%; 50% confuses markup ($60 / $120) with margin.",
            model_used="gemini-3.8-flash",
            usage={"prompt": 310, "completion": 75, "thoughts": 0, "cached": 0, "total": 385},
        )

        call_seq: list[str] = []

        def _fake_generate(**kwargs):
            sys_txt = kwargs.get("system_instruction") or ""
            if kwargs.get("response_mime_type") == "application/json":
                call_seq.append("extractor")
                return extractor_gen
            if "REPAIR TASK:" in (kwargs.get("user_text") or ""):
                call_seq.append("repair")
                return good_repair
            call_seq.append("pass1")
            # Confirm [PROSE_CALC] block was injected into synthesis user prompt
            self.assertIn("[PROSE_CALC]", kwargs.get("user_text") or "")
            self.assertIn("Product Alpha", kwargs.get("user_text") or "")
            return bad_pass1

        with mock.patch.object(cubit, "generate_content_detailed", side_effect=_fake_generate):
            res = cubit.run_cubit_routed(
                api_key="test-key",
                mode="audit",
                prompt=memo,
                tier="fast",
                pack="enterprise",
                enable_prose_math=True,
            )

        self.assertEqual(call_seq, ["extractor", "pass1", "repair"])
        steps = [sc["step"] for sc in res.sub_calls]
        self.assertIn("prose_math_extractor", steps)
        self.assertIn("fast_pass_1", steps)
        self.assertIn("fast_repair", steps)
        self.assertIn("PROSE_CALC", res.verifier_checks)
        self.assertTrue(res.repair_attempted)
        self.assertEqual(res.model_tier_used, "fast_repaired")
        self.assertEqual(res.verifier_post_issues, [])
        self.assertIn("33.33%", res.text)
        self.assertEqual(res.total_tokens, 240 + 295 + 385)

    def test_run_cubit_routed_degrades_gracefully_on_extractor_error(self) -> None:
        memo = "Audit our pricing claim: Product Beta sells at $180 with a $120 unit cost."
        good_pass1 = cubit.GenerationResult(
            text="===ANSWER===\nGross margin is 33.3% ($60/$180).\n===WORK===\n- Computed directly from $180 price and $120 cost.",
            model_used="gemini-3.8-flash",
            usage={"prompt": 200, "completion": 50, "thoughts": 0, "cached": 0, "total": 250},
        )

        def _fake_generate(**kwargs):
            if kwargs.get("response_mime_type") == "application/json":
                raise RuntimeError("transient extractor timeout")
            return good_pass1

        with mock.patch.object(cubit, "generate_content_detailed", side_effect=_fake_generate):
            res = cubit.run_cubit_routed(
                api_key="test-key",
                mode="audit",
                prompt=memo,
                tier="fast",
                pack="enterprise",
                enable_prose_math=True,
            )

        self.assertEqual(res.model_tier_used, "fast")
        self.assertFalse(res.repair_attempted)
        self.assertEqual(res.verifier_checks, [])
        self.assertIn("33.3%", res.text)


if __name__ == "__main__":
    unittest.main()
