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


class TestRealWorldFinancialMathAndProseEdgeCases(unittest.TestCase):
    def test_multi_section_pnl_clean_and_broken_section(self) -> None:
        clean_pnl = (
            "Line Item,Amount\n"
            "Product Revenue,$100000\n"
            "Service Revenue,$50000\n"
            "Total Revenue,$150000\n"
            "Direct Labor,$30000\n"
            "Cloud Hosting,$20000\n"
            "Total COGS,$50000\n"
            "Gross Profit,$100000\n"
        )
        rep_clean = cv.run_deterministic_verifiers(clean_pnl)
        self.assertEqual(rep_clean.checks, [])

        broken_pnl = clean_pnl.replace("Total COGS,$50000", "Total COGS,$60000")
        rep_broken = cv.run_deterministic_verifiers(broken_pnl)
        sum_hits = [c for c in rep_broken.checks if c.category == "TABLE_SUM_MISMATCH"]
        self.assertEqual(len(sum_hits), 1)
        self.assertEqual(sum_hits[0].details["section"], "Total COGS")
        self.assertAlmostEqual(sum_hits[0].details["actual_sum"], 50000.0, places=2)
        self.assertAlmostEqual(sum_hits[0].details["stated_total"], 60000.0, places=2)

    def test_credit_memos_preserved_in_duplicate_net_reconciliation(self) -> None:
        ledger = (
            "Vendor,Amount\n"
            "Alpha Corp,$10000\n"
            "Alpha Corp,$10000\n"
            "Credit Memo,-$2000\n"
            "Total,$18000\n"
        )
        rep = cv.run_deterministic_verifiers(ledger)
        dup_hits = [c for c in rep.checks if c.category == "TABLE_DUPLICATE_ROW_CHECK"]
        self.assertEqual(len(dup_hits), 1)
        self.assertAlmostEqual(dup_hits[0].details["dedup_total"], 8000.0, places=2)

    def test_blank_dash_cells_do_not_blind_sums_but_ref_errors_do_not_fabricate(self) -> None:
        dash_tbl = (
            "Vendor,Spend\n"
            "Alpha,$10000\n"
            "Pending Vendor,-\n"
            "Beta,$15000\n"
            "Total,$99999\n"
        )
        rep_dash = cv.run_deterministic_verifiers(dash_tbl)
        sum_hits = [c for c in rep_dash.checks if c.category == "TABLE_SUM_MISMATCH"]
        self.assertEqual(len(sum_hits), 1)
        self.assertAlmostEqual(sum_hits[0].details["actual_sum"], 25000.0, places=2)

        ref_tbl = (
            "Vendor,Spend\n"
            "Alpha,$10000\n"
            "Broken,#REF!\n"
            "Beta,$15000\n"
            "Total,$25000\n"
        )
        rep_ref = cv.run_deterministic_verifiers(ref_tbl)
        self.assertEqual([c for c in rep_ref.checks if c.category == "TABLE_SUM_MISMATCH"], [])

    def test_no_unscoped_prose_cross_wiring_q3_q4_unit_cogs_truncation_and_currency_parsing(self) -> None:
        # 1. Division A prose budget cap must NOT cross-wire onto Division B table in default mode
        cross_doc = (
            "Division A has a strict $50,000 travel budget cap for Q4.\n\n"
            "Division B Ops Spend:\n"
            "Vendor,Spend\n"
            "CloudOps,$20000\n"
            "SecOps,$15000\n"
            "Total,$35000\n"
        )
        self.assertEqual(cv.run_deterministic_verifiers(cross_doc).checks, [])

        # 2. Multi-sheet Q3 vs Q4 and Budget vs Actuals must NOT trigger false CROSS_TABLE_TOTAL_MISMATCH
        q3_q4 = (
            "Attached Excel Sheet — board.xlsx [Q3]:\n"
            "```csv\nRegion,Revenue\nEast,$100000\nWest,$100000\nTotal,$200000\n```\n\n"
            "Attached Excel Sheet — board.xlsx [Q4]:\n"
            "```csv\nRegion,Revenue\nEast,$120000\nWest,$130000\nTotal,$250000\n```"
        )
        self.assertEqual(
            [c for c in cv.run_deterministic_verifiers(q3_q4).checks if c.category == "CROSS_TABLE_TOTAL_MISMATCH"],
            [],
        )

        # 3. Truncated 2,000-row sheet must NOT participate in CROSS_TABLE_TOTAL_MISMATCH
        trunc_multi = (
            "Attached Excel Sheet — big.xlsx [ExportA]:\n"
            "```csv\nRegion,Q4 Revenue\nEast,$100000\nWest,$100000\n```\n"
            "[WARNING: Sheet 'ExportA' truncated at 2000 rows]\n\n"
            "Attached Excel Sheet — big.xlsx [ExportB]:\n"
            "```csv\nRegion,Q4 Revenue\nEast,$120000\nWest,$130000\n```"
        )
        self.assertEqual(
            [c for c in cv.run_deterministic_verifiers(trunc_multi).checks if c.category == "CROSS_TABLE_TOTAL_MISMATCH"],
            [],
        )

        # 4. Unit Price ($80) vs Total COGS ($50,000) must NOT trigger false underwater SKU alert
        unit_vs_cogs = (
            "SKU,Units Sold,Unit Price,COGS\n"
            "SKU-1,1000,$80,$50000\n"
            "SKU-2,500,$90,$30000\n"
        )
        self.assertEqual(
            [c for c in cv.run_deterministic_verifiers(unit_vs_cogs).checks if c.category == "TABLE_NEGATIVE_MARGIN_ROWS"],
            [],
        )

        # 5. European thousands, accounting negatives, and ISO currency codes parse cleanly
        self.assertAlmostEqual(cv.parse_scaled_number("€1.500"), 1500.0, places=2)
        self.assertAlmostEqual(cv.parse_scaled_number("1.250.000"), 1250000.0, places=2)
        self.assertAlmostEqual(cv.parse_scaled_number("$(500.00)"), -500.0, places=2)
        self.assertAlmostEqual(cv.parse_scaled_number("USD 1,200.50"), 1200.50, places=2)
        self.assertAlmostEqual(cv.parse_scaled_number("CAD 500"), 500.0, places=2)
        # US 3-decimal precision without Euro stays decimal
        self.assertAlmostEqual(cv.parse_scaled_number("$1.500"), 1.5, places=3)

    def test_prose_math_percent_units_long_formula_fenced_memo_and_negative_date_post_gate(self) -> None:
        # 1. String percentage input ("75%") normalizes to 0.75 for cac / (arpu * gm) -> 16.0 (not 0.16)
        specs_pct = [
            {
                "entity": "Cloud SaaS",
                "metric": "CAC Payback",
                "inputs": {"cac": 14400, "arpu": 1200, "gm": "75%"},
                "formula": "cac / (arpu * gm)",
                "claimed_value": 12,
                "source_quote": "CAC $14,400, ARPU $1,200, 75% GM",
            },
            # 2. Computed decimal 0.3333 vs claimed "33.3%" is consistent (NOT a false discrepancy)
            {
                "entity": "Product A",
                "metric": "Gross Margin",
                "inputs": {"price": 180, "cost": 120},
                "formula": "(price - cost) / price",
                "claimed_value": "33.3%",
                "source_quote": "price $180, cost $120, 33.3% margin",
            },
            # 3. Valid 12-variable sum does NOT get silently dropped by 200-char string expansion
            {
                "entity": "Annual OpEx",
                "metric": "12-Month Sum",
                "inputs": {f"v{i}": 1000 * i for i in range(1, 13)},
                "formula": "v1+v2+v3+v4+v5+v6+v7+v8+v9+v10+v11+v12",
                "claimed_value": 78000,
                "source_quote": "Monthly spend sums to $78,000",
            },
        ]
        checks = pm.evaluate_prose_calculations(specs_pct)
        self.assertEqual(len(checks), 3)
        by_ent = {c.details["entity"]: c for c in checks}
        self.assertAlmostEqual(by_ent["Cloud SaaS"].details["computed_value"], 16.0, places=3)
        self.assertTrue(by_ent["Cloud SaaS"].details["has_discrepancy"])
        self.assertFalse(by_ent["Product A"].details["has_discrepancy"])
        self.assertAlmostEqual(by_ent["Annual OpEx"].details["computed_value"], 78000.0, places=2)
        self.assertFalse(by_ent["Annual OpEx"].details["has_discrepancy"])

        # 4. Pasted prose memo inside plain ```...``` fence is NOT blinded at the signal gate
        fenced_memo = (
            "Please review this pasted AI memo:\n"
            "```\n"
            "Our product sells at $180 with $120 unit cost, giving 50% margin.\n"
            "```\n"
        )
        self.assertTrue(pm.has_quantitative_prose_signals(fenced_memo))

        # 5. Negative date delta (-13 days) passes post-gate when phrased naturally as "closed 13 days ago"
        neg_date_chk = cv.VerificationCheck(
            category="PROSE_CALC",
            summary="Vendor MSA — Days Remaining: -13",
            details={
                "entity": "Vendor MSA",
                "metric": "Days Remaining to Notice Cutoff",
                "formula": "date_diff_days(today, date_add_days(renewal_date, -notice_days))",
                "computed_value": -13.0,
                "claimed_value": 5.0,
                "has_discrepancy": True,
            },
        )
        rep_neg = cv.VerificationReport(checks=[neg_date_chk])
        issues = cv.verify_output_against_checks(
            "You missed the cancellation cutoff: the notice window closed 13 days ago on 2026-04-02.",
            rep_neg,
        )
        self.assertEqual(issues, [])

    def test_sp500_allstate_ticker_and_id_eps_columns_trigger_zero_false_alarms(self) -> None:
        # Real-world S&P 500 financials layout where ticker 'ALL' (Allstate) appears mid-table AND at bottom
        sp500_mid = (
            "Symbol,Name,Sector,CIK,Revenue,EPS Diluted,Unit Price\n"
            "MMM,3M,Industrials,0000066740,24948000000,6.00,$120\n"
            "ALL,Allstate,Insurance,0000899051,67685000000,38.06,$190\n"
            "ABT,Abbott,Health Care,0000001800,44328000000,7.50,$110\n"
            "ACN,Accenture,IT Services,0001467373,74183445000,12.10,$310\n"
        )
        self.assertEqual(cv.run_deterministic_verifiers(sp500_mid).checks, [])

        # Even if 'ALL' is the final row, populated entity text ('Allstate', 'Insurance') prevents false grand total
        sp500_end = (
            "Symbol,Name,Sector,CIK,Revenue,EPS Diluted\n"
            "MMM,3M,Industrials,0000066740,24948000000,6.00\n"
            "ABT,Abbott,Health Care,0000001800,44328000000,7.50\n"
            "ALL,Allstate,Insurance,0000899051,67685000000,38.06\n"
        )
        self.assertEqual(cv.run_deterministic_verifiers(sp500_end).checks, [])

        # Identifier (CIK) and per-share (EPS) columns must NOT trigger sum mismatches even on a real Total row
        real_total_with_ids = (
            "Vendor,CIK,EPS Diluted,Spend\n"
            "Alpha,0000100,4.50,$10000\n"
            "Beta,0000200,5.50,$15000\n"
            "Total,0000100,5.00,$25000\n"
        )
        self.assertEqual(cv.run_deterministic_verifiers(real_total_with_ids).checks, [])

    def test_manufacturing_price_not_confused_with_sales_vs_cogs_negative_margin(self) -> None:
        # Exact Microsoft Financial Sample column structure: Manufacturing Price is a unit cost, NOT selling price;
        # negative-margin check must compare total Sales vs total COGS (catching only the 1 true loss row).
        msft_like = (
            "Segment,Units Sold,Manufacturing Price,Sale Price,Gross Sales,Sales,COGS,Profit\n"
            "Government,1000,$3.00,$20.00,$20000,$20000,$10000,$10000\n"
            "Midmarket,500,$10.00,$15.00,$7500,$7500,$5000,$2500\n"
            "Enterprise,1000,$120.00,$125.00,$125000,$106250,$120000,-$13750\n"
        )
        rep = cv.run_deterministic_verifiers(msft_like)
        nm_hits = [c for c in rep.checks if c.category == "TABLE_NEGATIVE_MARGIN_ROWS"]
        self.assertEqual(len(nm_hits), 1)
        self.assertEqual(nm_hits[0].details["count"], 1)
        self.assertEqual(nm_hits[0].details["rows"], ["Enterprise"])
        self.assertAlmostEqual(nm_hits[0].details["total_loss"], 13750.0, places=2)
        self.assertIn("'COGS' exceeds 'Sales'", nm_hits[0].summary)
        self.assertIn("Sales $106,250.00 vs COGS $120,000.00", nm_hits[0].summary)


if __name__ == "__main__":
    unittest.main()
