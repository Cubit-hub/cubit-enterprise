"""
Offline unit & integration tests for Ticket 4E (`eval/run_field_test.py`):
  - `--dry-run` zero-cost pre-flight on real generated .xlsx, .pdf, .csv, and corrupt/encrypted files
  - Skips README.md and dotfiles (.env)
  - Hard `--max-budget-usd` circuit breaker halts cleanly and still exports reports
  - Mocked `--live` A/B comparison (Arm A Cubit Fast vs Arm B Frontier Text-Only Baseline)
    + blind Frontier judge (normalizer, order alternation, rejecting flash-lite)
  - Valid timestamped Markdown and JSON report exports

Zero live API calls ($0 offline).
"""

import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import openpyxl
import pypdf

TESTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
APP_DIR = REPO_ROOT / "app"
EVAL_DIR = REPO_ROOT / "eval"
for d in (APP_DIR, EVAL_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import Cubit as cubit
import cubit_output
import run_field_test as rft


def _make_sample_xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "AP_Ledger"
    ws.append(["Vendor", "Amount"])
    ws.append(["Alpha LLC", 10000])
    ws.append(["Beta Corp", 15000])
    ws.append(["Total", 20000])  # Intentional $5,000 sum error
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def _make_blank_pdf_bytes() -> bytes:
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_encrypted_pdf_bytes(password: str = "secret") -> bytes:
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt(user_password=password, algorithm="RC4-128")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestFieldTestHarnessOffline(unittest.TestCase):
    def test_dry_run_preflight_real_files_skips_readme_and_dotfiles_zero_api_calls(self) -> None:
        with tempfile.TemporaryDirectory() as td_samples, tempfile.TemporaryDirectory() as td_reports:
            sdir = pathlib.Path(td_samples)
            rdir = pathlib.Path(td_reports)

            # Should be skipped
            (sdir / "README.md").write_text("# Drop folder instructions\n", encoding="utf-8")
            (sdir / ".env").write_text("GEMINI_API_KEY=secret\n", encoding="utf-8")

            # Valid real files + 1 scanned PDF warning + 1 locked PDF parser error
            (sdir / "01_ap.xlsx").write_bytes(_make_sample_xlsx_bytes())
            (sdir / "02_memo.txt").write_text(
                "Division B CAC is $14,400 with monthly ARPU of $1,200 and 75% gross margin.",
                encoding="utf-8",
            )
            (sdir / "03_scanned.pdf").write_bytes(_make_blank_pdf_bytes())
            (sdir / "04_locked.pdf").write_bytes(_make_encrypted_pdf_bytes())
            (sdir / "05_clean.csv").write_text("Vendor,Spend\nA,$100\nB,$200\nTotal,$300\n", encoding="utf-8")

            with (
                mock.patch.object(cubit, "get_api_key", side_effect=AssertionError("Must not read API key in dry-run")),
                mock.patch.object(cubit, "run_cubit_routed", side_effect=AssertionError("Must not call LLM in dry-run")),
                mock.patch.object(cubit, "generate_content_detailed", side_effect=AssertionError("Must not call LLM in dry-run")),
            ):
                summary = rft.run_field_test(
                    samples_dir=sdir,
                    reports_dir=rdir,
                    live=False,
                    max_budget_usd=1.50,
                )

            self.assertEqual(summary["mode"], "dry_run")
            self.assertEqual(summary["version"], cubit.CUBIT_VERSION)
            self.assertEqual(summary["totals"]["total_cost_usd"], 0.0)
            self.assertEqual(summary["totals"]["files_total"], 5)
            self.assertEqual(summary["totals"]["ingestion_failed"], 1)
            self.assertGreater(summary["totals"]["est_worst_case_usd"], 0.0)

            by_name = {f["file"]: f for f in summary["files"]}
            self.assertNotIn("README.md", by_name)
            self.assertNotIn(".env", by_name)

            # Excel table mismatch detected at $0
            self.assertEqual(by_name["01_ap.xlsx"]["status"], "PREFLIGHT_OK")
            self.assertIn("TABLE_SUM_MISMATCH", by_name["01_ap.xlsx"]["table_check_categories"])
            self.assertGreater(by_name["01_ap.xlsx"]["est_worst_case_usd"], 0.0)

            # Prose memo triggers entity-bound prose math signal gate
            self.assertTrue(by_name["02_memo.txt"]["triggers_prose_math"])

            # Scanned PDF surfaces explicit warning
            self.assertTrue(any("scanned" in w.lower() for w in by_name["03_scanned.pdf"]["warnings"]))

            # Encrypted PDF recorded as parser failure without crashing batch
            self.assertEqual(by_name["04_locked.pdf"]["status"], "INGESTION_FAILED")
            self.assertIn("encrypted", by_name["04_locked.pdf"]["parser_error"].lower())

            # Clean CSV triggers zero table errors and zero prose-math signals
            self.assertEqual(by_name["05_clean.csv"]["table_checks_count"], 0)
            self.assertFalse(by_name["05_clean.csv"]["triggers_prose_math"])

            self.assertIn("Dry-Run Pre-Flight", summary["dry_run_table"])
            self.assertEqual(list(rdir.iterdir()), [])  # Dry-run writes no live report files

    def test_budget_circuit_breaker_halts_before_next_file_and_exports_reports(self) -> None:
        with tempfile.TemporaryDirectory() as td_samples, tempfile.TemporaryDirectory() as td_reports:
            sdir = pathlib.Path(td_samples)
            rdir = pathlib.Path(td_reports)

            (sdir / "01_first.csv").write_text("Vendor,Spend\nAlpha,$10000\nBeta,$15000\nTotal,$20000\n", encoding="utf-8")
            (sdir / "02_second.csv").write_text("Vendor,Spend\nGamma,$5000\nDelta,$7000\nTotal,$12000\n", encoding="utf-8")

            # Simulate high spend on file 1 (~$0.60) against a $0.50 cap so file 2 is skipped
            expensive_routed = cubit.RoutedExecutionResult(
                text="===ANSWER===\nDiscrepancy of $5,000.\n===WORK===\n- Actual sum is $25,000.",
                mode="audit",
                model_used=cubit.MODEL_FAST,
                model_tier_used="fast",
                usage={"prompt": 10000, "completion": 5000, "thoughts": 0, "cached": 0, "total": 15000},
                total_tokens=15000,
                verifier_checks=["TABLE_SUM_MISMATCH"],
            )
            expensive_frontier = cubit.GenerationResult(
                text="Actual sum is $25,000 vs stated $20,000.",
                model_used=cubit.MODEL_FRONTIER,
                usage={"prompt": 50000, "completion": 20000, "thoughts": 10000, "cached": 0, "total": 80000},
            )
            judge_json = cubit.GenerationResult(
                text=json.dumps({
                    "response_a": {"factual_math_accuracy": 5, "caught_discrepancies": 5, "false_alarms_control": 5, "practical_usefulness": 5},
                    "response_b": {"factual_math_accuracy": 4, "caught_discrepancies": 4, "false_alarms_control": 5, "practical_usefulness": 4},
                    "winner": "response_a",
                    "rationale": "Response A verified the exact discrepancy concisely.",
                }),
                model_used=cubit.MODEL_FRONTIER,
                usage={"prompt": 10000, "completion": 1000, "thoughts": 0, "cached": 0, "total": 11000},
            )

            gen_calls = [expensive_frontier, judge_json]

            with (
                mock.patch.object(cubit, "run_cubit_routed", return_value=expensive_routed) as m_routed,
                mock.patch.object(cubit, "generate_content_detailed", side_effect=gen_calls) as m_gen,
            ):
                summary = rft.run_field_test(
                    samples_dir=sdir,
                    reports_dir=rdir,
                    live=True,
                    max_budget_usd=0.50,
                    api_key="mock-key",
                )

            # Only 1 file executed; file 2 halted cleanly by budget circuit breaker
            self.assertEqual(m_routed.call_count, 1)
            self.assertEqual(m_gen.call_count, 2)  # 1 baseline + 1 judge
            self.assertTrue(summary["budget_cap_triggered"])
            self.assertEqual(summary["totals"]["completed"], 1)
            self.assertEqual(summary["totals"]["skipped_budget_cap"], 1)

            by_name = {f["file"]: f for f in summary["files"]}
            self.assertEqual(by_name["01_first.csv"]["status"], "COMPLETED")
            self.assertEqual(by_name["02_second.csv"]["status"], "SKIPPED_BUDGET_CAP")

            # Reports still exported despite early budget halt
            md_path = pathlib.Path(summary["report_md_path"])
            json_path = pathlib.Path(summary["report_json_path"])
            self.assertTrue(md_path.exists())
            self.assertTrue(json_path.exists())
            self.assertIn("SKIPPED_BUDGET_CAP", md_path.read_text(encoding="utf-8"))

    def test_mocked_live_ab_blind_frontier_judge_alternation_and_report_export(self) -> None:
        # Judge strictly rejects flash-lite per GEMINI.md Rule 6
        with self.assertRaises(ValueError):
            rft._validate_frontier_judge_model("gemini-3.5-flash-lite")

        with tempfile.TemporaryDirectory() as td_samples, tempfile.TemporaryDirectory() as td_reports:
            sdir = pathlib.Path(td_samples)
            rdir = pathlib.Path(td_reports)

            (sdir / "01_ap.xlsx").write_bytes(_make_sample_xlsx_bytes())
            (sdir / "02_memo.txt").write_text(
                "CloudCorp sells at $180 with $120 unit cost and claims a 50% gross margin.",
                encoding="utf-8",
            )
            (sdir / "03_locked.pdf").write_bytes(_make_encrypted_pdf_bytes())

            routed_calls: list[dict] = []
            baseline_prompts: list[str] = []
            judge_calls: list[dict] = []

            def _fake_routed(**kwargs):
                routed_calls.append(kwargs)
                return cubit.RoutedExecutionResult(
                    text="===ANSWER===\nCubit v1.0.0-alpha + Flash caught the math error [TABLE_SUM_MISMATCH].\n===WORK===\n- Verified exact math.",
                    mode="audit",
                    model_used=cubit.MODEL_FAST,
                    model_tier_used="fast",
                    usage={"prompt": 800, "completion": 250, "thoughts": 100, "cached": 0, "total": 1150},
                    total_tokens=1150,
                    verifier_checks=["TABLE_SUM_MISMATCH"],
                )

            def _fake_gen(**kwargs):
                if kwargs.get("response_mime_type") == "application/json":
                    judge_calls.append(kwargs)
                    # File 0: A=cubit, B=baseline -> response_a wins (cubit)
                    # File 1: A=baseline, B=cubit -> response_b wins (cubit)
                    winner_slot = "response_a" if len(judge_calls) == 1 else "response_b"
                    return cubit.GenerationResult(
                        text=json.dumps({
                            "response_a": {"factual_math_accuracy": 5 if winner_slot == "response_a" else 4, "caught_discrepancies": 5, "false_alarms_control": 5, "practical_usefulness": 5},
                            "response_b": {"factual_math_accuracy": 5 if winner_slot == "response_b" else 4, "caught_discrepancies": 4, "false_alarms_control": 5, "practical_usefulness": 4},
                            "winner": winner_slot,
                            "rationale": f"Winner ({winner_slot}) caught the exact discrepancy without false alarms.",
                        }),
                        model_used=cubit.MODEL_FRONTIER,
                        usage={"prompt": 1200, "completion": 180, "thoughts": 100, "cached": 0, "total": 1480},
                    )
                baseline_prompts.append(kwargs["user_text"])
                return cubit.GenerationResult(
                    text="Frontier baseline analysis of the document.",
                    model_used=cubit.MODEL_FRONTIER,
                    usage={"prompt": 900, "completion": 300, "thoughts": 150, "cached": 0, "total": 1350},
                )

            with (
                mock.patch.object(cubit, "run_cubit_routed", side_effect=_fake_routed),
                mock.patch.object(cubit, "generate_content_detailed", side_effect=_fake_gen),
                mock.patch.object(cubit_output, "normalize_for_blind_judge", wraps=cubit_output.normalize_for_blind_judge) as m_norm,
            ):
                summary = rft.run_field_test(
                    samples_dir=sdir,
                    reports_dir=rdir,
                    live=True,
                    max_budget_usd=1.50,
                    api_key="mock-key",
                )

            # Verify Arm A flags & identical prompt sent to Arm B
            self.assertEqual(len(routed_calls), 2)
            for idx, r_kw in enumerate(routed_calls):
                self.assertEqual(r_kw["tier"], "fast")
                self.assertTrue(r_kw["enable_prose_math"])
                self.assertTrue(r_kw["enable_verifier"])
                self.assertTrue(r_kw["enable_precedents"])
                self.assertEqual(r_kw["prompt"], baseline_prompts[idx])

            # Verify blind Frontier judge used MODEL_FRONTIER, normalized outputs, and alternated A/B order
            self.assertEqual(len(judge_calls), 2)
            self.assertEqual(m_norm.call_count, 4)  # 2 responses x 2 files
            for j_kw in judge_calls:
                self.assertEqual(j_kw["model"], cubit.MODEL_FRONTIER)
                # Cubit branding & verifier tags stripped before reaching judge
                self.assertNotIn("Cubit v1.0.0-alpha", j_kw["user_text"])
                self.assertNotIn("[TABLE_SUM_MISMATCH]", j_kw["user_text"])

            by_name = {f["file"]: f for f in summary["files"]}
            self.assertEqual(by_name["01_ap.xlsx"]["judge"]["presentation_order"], "A=cubit,B=baseline")
            self.assertEqual(by_name["02_memo.txt"]["judge"]["presentation_order"], "A=baseline,B=cubit")
            self.assertEqual(summary["totals"]["cubit_wins"], 2)
            self.assertEqual(summary["totals"]["baseline_wins"], 0)
            self.assertEqual(summary["totals"]["ingestion_failed"], 1)
            self.assertGreater(summary["totals"]["total_cost_usd"], 0.0)
            self.assertGreater(summary["totals"]["total_tokens"], 0)

            # Verify exported Markdown & JSON reports
            md_text = pathlib.Path(summary["report_md_path"]).read_text(encoding="utf-8")
            json_data = json.loads(pathlib.Path(summary["report_json_path"]).read_text(encoding="utf-8"))
            self.assertIn(cubit.CUBIT_VERSION, md_text)
            self.assertIn("Frontier Text-Only Baseline (No Code Execution)", md_text)
            self.assertIn("Cubit Wins = **2**", md_text)
            self.assertIn("03_locked.pdf", md_text)
            self.assertIn("encrypted", md_text.lower())
            self.assertEqual(json_data["totals"]["cubit_wins"], 2)
            self.assertEqual(json_data["version"], cubit.CUBIT_VERSION)

    def test_baseline_unstarved_output_cap_and_max_tokens_truncation_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td_samples, tempfile.TemporaryDirectory() as td_reports:
            sdir = pathlib.Path(td_samples)
            rdir = pathlib.Path(td_reports)

            (sdir / "01_ap.xlsx").write_bytes(_make_sample_xlsx_bytes())

            baseline_kwargs: list[dict] = []

            def _fake_routed(**kwargs):
                return cubit.RoutedExecutionResult(
                    text="===ANSWER===\nFound $5,000 sum error.\n===WORK===\n- Verified.",
                    mode="audit",
                    model_used=cubit.MODEL_FAST,
                    model_tier_used="fast",
                    usage={
                        "prompt": 1000,
                        "completion": 300,
                        "thoughts": 120,
                        "cached": 0,
                        "total": 1420,
                        "finish_reason": "STOP",
                    },
                    total_tokens=1420,
                    verifier_checks=["TABLE_SUM_MISMATCH"],
                )

            def _fake_gen(**kwargs):
                if kwargs.get("response_mime_type") == "application/json":
                    return cubit.GenerationResult(
                        text=json.dumps({
                            "response_a": {"factual_math_accuracy": 5, "caught_discrepancies": 5, "false_alarms_control": 5, "practical_usefulness": 5},
                            "response_b": {"factual_math_accuracy": 5, "caught_discrepancies": 5, "false_alarms_control": 5, "practical_usefulness": 4},
                            "winner": "response_a",
                            "rationale": "Response B truncated mid-sentence.",
                        }),
                        model_used=cubit.MODEL_FRONTIER,
                        usage={
                            "prompt": 1500,
                            "completion": 190,
                            "thoughts": 210,
                            "cached": 0,
                            "total": 1900,
                            "finish_reason": "STOP",
                        },
                    )
                baseline_kwargs.append(kwargs)
                return cubit.GenerationResult(
                    text="Truncated partial analysis...",
                    model_used=cubit.MODEL_FRONTIER,
                    usage={
                        "prompt": 1000,
                        "completion": 6100,
                        "thoughts": 2048,
                        "cached": 0,
                        "total": 9148,
                        "finish_reason": "MAX_TOKENS",
                    },
                )

            with (
                mock.patch.object(cubit, "run_cubit_routed", side_effect=_fake_routed),
                mock.patch.object(cubit, "generate_content_detailed", side_effect=_fake_gen),
            ):
                summary = rft.run_field_test(
                    samples_dir=sdir,
                    reports_dir=rdir,
                    live=True,
                    max_budget_usd=1.50,
                    api_key="mock-key",
                )

            # Arm B receives >= 8192 output tokens so thoughts + visible text are not starved
            self.assertEqual(len(baseline_kwargs), 1)
            self.assertGreaterEqual(int(baseline_kwargs[0]["max_output_tokens"]), 8192)
            self.assertEqual(summary["baseline_max_output_tokens"], rft.BASELINE_MAX_OUTPUT_TOKENS)

            frec = summary["files"][0]
            self.assertEqual(frec["cubit"]["finish_reason"], "STOP")
            self.assertEqual(frec["cubit"]["thoughts_tokens"], 120)
            self.assertEqual(frec["baseline"]["finish_reason"], "MAX_TOKENS")
            self.assertEqual(frec["baseline"]["completion_tokens"], 6100)
            self.assertEqual(frec["baseline"]["thoughts_tokens"], 2048)
            self.assertEqual(frec["judge"]["finish_reason"], "STOP")

            # MAX_TOKENS truncation is flagged visibly in both JSON warnings and Markdown report
            self.assertTrue(any("Arm B (Baseline) hit MAX_TOKENS truncation" in w for w in frec["warnings"]))
            md_text = pathlib.Path(summary["report_md_path"]).read_text(encoding="utf-8")
            self.assertIn("Arm B (Baseline) hit MAX_TOKENS truncation", md_text)
            self.assertIn("max_output_tokens=8192", md_text)


if __name__ == "__main__":
    unittest.main()
