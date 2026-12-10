"""
Cubit Enterprise — Budget-Capped Real-World Field-Test Harness.

Supports:
  - `--dry-run` (default, $0 API spend): safely ingests local files from `field_test_samples/`,
    runs deterministic structured-table verification + prose-math signal detection, surfaces
    all parser warnings/errors, and estimates worst-case live API spend.
  - `--live`: runs an honest A/B comparison on real uncurated files with a hard USD budget
    circuit breaker (`--max-budget-usd`, default $1.50):
      * Arm A: Cubit (`tier="fast"`, `enable_verifier=True`, `enable_prose_math=True`, `enable_precedents=True`)
      * Arm B: Frontier Text-Only Baseline (No Code Execution) on the exact same extracted document text
      * Blind Frontier Judge (`MODEL_FRONTIER`, strictly rejecting `flash-lite`), using
        `cubit_output.normalize_for_blind_judge` and alternating A/B order to curb position bias.
  - Exports timestamped Markdown and JSON reports to `field_test_reports/`.
"""

import argparse
import datetime
import json
import pathlib
import re
import sys
from typing import Any

EVAL_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import Cubit as cubit
import cubit_ingestion as ingestion
import cubit_output
import cubit_prose_math as prose_math
import cubit_verifier as cv

SUPPORTED_EXTENSIONS = frozenset({".xlsx", ".csv", ".tsv", ".pdf", ".md", ".txt"})
DEFAULT_SAMPLES_DIR = REPO_ROOT / "field_test_samples"
DEFAULT_REPORTS_DIR = REPO_ROOT / "field_test_reports"
DEFAULT_MAX_BUDGET_USD = 1.50
# Give Arm B generous output headroom (Gemini counts thoughts + visible text together
# against maxOutputTokens, so 4096 with a 2048 thinking budget can clip long workbook reports).
BASELINE_MAX_OUTPUT_TOKENS = max(8192, int(cubit.FRONTIER_MAX_OUTPUT_TOKENS))

_WARNING_LINE_RE = re.compile(r"^\[(?:WARNING|NOTE):[^\]]+\]$", flags=re.MULTILINE)
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", flags=re.IGNORECASE | re.DOTALL)

BASELINE_SYSTEM_PROMPT = (
    "You are an experienced B2B financial and operational analyst. "
    "Review the attached document carefully, check all arithmetic, totals, dates, and operational claims, "
    "flag concrete discrepancies or hidden risks, avoid false alarms on clean figures, "
    "and provide practical, plain-English next steps."
)

BLIND_JUDGE_SYSTEM_PROMPT = (
    "You are a strict, impartial blind evaluator comparing two anonymous business-document pre-check reports "
    "(Response A and Response B) against the original extracted document.\n"
    "Verify the math and facts directly from the source document. Penalize missed real discrepancies AND "
    "penalize false alarms (flagging clean numbers as errors).\n"
    "Return ONLY valid JSON with these exact keys:\n"
    '  "response_a": {"factual_math_accuracy": 1-5, "caught_discrepancies": 1-5, "false_alarms_control": 1-5, "practical_usefulness": 1-5},\n'
    '  "response_b": {"factual_math_accuracy": 1-5, "caught_discrepancies": 1-5, "false_alarms_control": 1-5, "practical_usefulness": 1-5},\n'
    '  "winner": "response_a" | "response_b" | "tie",\n'
    '  "rationale": "concise plain-English explanation (2-4 sentences)"\n'
)

JUDGE_CRITERIA = (
    "factual_math_accuracy",
    "caught_discrepancies",
    "false_alarms_control",
    "practical_usefulness",
)


def discover_sample_files(samples_dir: pathlib.Path) -> list[pathlib.Path]:
    """
    Discovers supported real-world sample files inside `samples_dir`, skipping `README.md`
    and any dotfile / hidden directory segment.
    """
    root = pathlib.Path(samples_dir).resolve()
    if not root.exists() or not root.is_dir():
        return []
    found: list[pathlib.Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue
        if any(part.startswith(".") for part in rel.parts):
            continue
        if p.name.lower() == "readme.md":
            continue
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        found.append(p)
    found.sort(key=lambda item: str(item.relative_to(root)).lower())
    return found


def build_neutral_review_prompt(filename: str, extracted_text: str) -> str:
    """Builds a single neutral, non-engineered decision-support review prompt."""
    return (
        f"Review the attached business document ('{filename}') for arithmetic, financial, timeline, "
        f"or operational discrepancies, hidden risks, and concrete next steps.\n\n"
        f"{extracted_text}"
    )


def estimate_file_worst_case_cost_usd(
    extracted_chars: int,
    triggers_prose_math: bool,
    fast_model: str | None = None,
    frontier_model: str | None = None,
) -> float:
    """
    Computes a conservative worst-case USD cost estimate for running one file through:
      - Arm A: Cubit Fast (Pass 1 + optional prose-math extractor + possible targeted repair)
      - Arm B: Frontier Text-Only Baseline (No Code Execution)
      - Blind Frontier Judge (MODEL_FRONTIER)
    """
    fast_m = fast_model or cubit.MODEL_FAST
    front_m = frontier_model or cubit.MODEL_FRONTIER
    est_prompt_tok = max(300, int(extracted_chars / 3.5) + 900)

    sub_calls = [
        {"model": fast_m, "prompt_tokens": est_prompt_tok, "completion_tokens": 1800, "thoughts_tokens": 512, "cached_tokens": 0},
        {"model": fast_m, "prompt_tokens": est_prompt_tok + 1200, "completion_tokens": 1200, "thoughts_tokens": 0, "cached_tokens": 0},
        {"model": front_m, "prompt_tokens": est_prompt_tok, "completion_tokens": 3500, "thoughts_tokens": 2048, "cached_tokens": 0},
        {"model": front_m, "prompt_tokens": est_prompt_tok + 3200, "completion_tokens": 600, "thoughts_tokens": 512, "cached_tokens": 0},
    ]
    if triggers_prose_math:
        sub_calls.append(
            {"model": fast_m, "prompt_tokens": est_prompt_tok, "completion_tokens": 512, "thoughts_tokens": 0, "cached_tokens": 0}
        )
    return round(cubit.estimate_subcall_cost_usd(sub_calls), 6)


def _extract_usage_telemetry(usage: Any) -> dict[str, Any]:
    u = usage if isinstance(usage, dict) else {}
    return {
        "finish_reason": str(u.get("finish_reason") or "").strip(),
        "prompt_tokens": int(u.get("prompt", 0) or 0),
        "completion_tokens": int(u.get("completion", 0) or 0),
        "thoughts_tokens": int(u.get("thoughts", 0) or 0),
        "cached_tokens": int(u.get("cached", 0) or 0),
        "total_tokens": int(u.get("total", 0) or 0),
    }


def _estimate_generation_cost_usd(gen: Any) -> float:
    u = getattr(gen, "usage", None) or {}
    p_tok = int(u.get("prompt", 0) or 0)
    c_tok = int(u.get("completion", 0) or 0) + int(u.get("thoughts", 0) or 0)
    ca_tok = int(u.get("cached", 0) or 0)
    return round(
        cubit.estimate_subcall_cost_usd(
            [],
            fallback_model=str(getattr(gen, "model_used", "") or ""),
            prompt_tok=p_tok,
            completion_tok=c_tok,
            cached_tok=ca_tok,
        ),
        6,
    )


def _estimate_routed_cost_usd(res: Any) -> float:
    sub_calls = [sc for sc in (getattr(res, "sub_calls", None) or []) if isinstance(sc, dict)]
    u = getattr(res, "usage", None) or {}
    return round(
        cubit.estimate_subcall_cost_usd(
            sub_calls,
            fallback_model=str(getattr(res, "model_used", "") or ""),
            prompt_tok=int(u.get("prompt", 0) or 0),
            completion_tok=int(u.get("completion", 0) or 0) + int(u.get("thoughts", 0) or 0),
            cached_tok=int(u.get("cached", 0) or 0),
        ),
        6,
    )


def _strip_json_fences(raw: str) -> str:
    s = (raw or "").strip()
    m = _JSON_FENCE_RE.match(s)
    if m:
        return m.group(1).strip()
    return s


def _validate_frontier_judge_model(judge_model: str) -> str:
    jm = (judge_model or "").strip()
    if not jm:
        raise ValueError("Judge model must be non-empty.")
    if "lite" in jm.lower():
        raise ValueError(
            f"Refusing to run blind judge on lightweight model '{jm}'. "
            "GEMINI.md Rule 6 requires a frontier-grade judge model."
        )
    return jm


def preflight_sample_file(path: pathlib.Path, samples_dir: pathlib.Path) -> dict[str, Any]:
    """
    Runs zero-cost ($0) local ingestion, deterministic structured-table verification,
    prose-math signal detection, and worst-case cost estimation for one file.
    """
    rel_name = str(path.resolve().relative_to(pathlib.Path(samples_dir).resolve())).replace("\\", "/")
    record: dict[str, Any] = {
        "file": rel_name,
        "status": "PREFLIGHT_OK",
        "extracted_chars": 0,
        "warnings": [],
        "parser_error": "",
        "table_checks_count": 0,
        "table_check_categories": [],
        "triggers_prose_math": False,
        "est_worst_case_usd": 0.0,
        "extracted_text": "",
    }
    try:
        extracted = ingestion.load_attached_files([str(path)], allowed_root=samples_dir)
    except (PermissionError, ValueError, RuntimeError, OSError) as exc:
        record["status"] = "INGESTION_FAILED"
        record["parser_error"] = str(exc)
        return record

    warnings = [m.group(0) for m in _WARNING_LINE_RE.finditer(extracted)]
    vrep = cv.run_deterministic_verifiers(extracted)
    triggers_pm = prose_math.has_quantitative_prose_signals(extracted)
    est_usd = estimate_file_worst_case_cost_usd(len(extracted), triggers_pm)

    record.update({
        "extracted_chars": len(extracted),
        "warnings": warnings,
        "table_checks_count": len(vrep.checks),
        "table_check_categories": [c.category for c in vrep.checks],
        "triggers_prose_math": triggers_pm,
        "est_worst_case_usd": est_usd,
        "extracted_text": extracted,
    })
    return record


def _run_blind_frontier_judge(
    api_key: str,
    filename: str,
    extracted_text: str,
    cubit_output_text: str,
    baseline_output_text: str,
    file_index: int,
    judge_model: str,
) -> tuple[dict[str, Any], float, int]:
    """
    Blindly grades Cubit vs. Frontier Text-Only Baseline using `MODEL_FRONTIER`.
    Normalizes both outputs with `normalize_for_blind_judge` and alternates A/B slot order
    deterministically by `file_index` to neutralize position bias.
    """
    jm = _validate_frontier_judge_model(judge_model)
    norm_cubit = cubit_output.normalize_for_blind_judge(cubit_output_text)
    norm_baseline = cubit_output.normalize_for_blind_judge(baseline_output_text)

    cubit_is_a = (file_index % 2 == 0)
    resp_a = norm_cubit if cubit_is_a else norm_baseline
    resp_b = norm_baseline if cubit_is_a else norm_cubit

    # Cap source excerpt in judge prompt to keep token spend bounded on large spreadsheets
    src_excerpt = extracted_text[:40_000]
    if len(extracted_text) > 40_000:
        src_excerpt += "\n... [source excerpt truncated for judge context]"

    judge_prompt = (
        f"DOCUMENT FILENAME: {filename}\n\n"
        f"SOURCE DOCUMENT (EXTRACTED):\n{src_excerpt}\n\n"
        f"=== RESPONSE A ===\n{resp_a}\n\n"
        f"=== RESPONSE B ===\n{resp_b}\n"
    )
    gen = cubit.generate_content_detailed(
        api_key=api_key,
        model=jm,
        user_text=judge_prompt,
        system_instruction=BLIND_JUDGE_SYSTEM_PROMPT,
        temperature=0.0,
        max_output_tokens=1024,
        thinking_budget=cubit.FRONTIER_THINKING_BUDGET,
        response_mime_type="application/json",
    )
    cost_usd = _estimate_generation_cost_usd(gen)
    judge_usage = _extract_usage_telemetry(getattr(gen, "usage", None))
    tokens = judge_usage["total_tokens"]

    try:
        parsed = json.loads(_strip_json_fences(gen.text))
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return (
            {
                "winner": "judge_error",
                "rationale": f"Judge returned invalid JSON: {exc}",
                "cubit_scores": {},
                "baseline_scores": {},
                "presentation_order": "A=cubit,B=baseline" if cubit_is_a else "A=baseline,B=cubit",
                "judge_model": getattr(gen, "model_used", jm),
                "finish_reason": judge_usage["finish_reason"],
                "prompt_tokens": judge_usage["prompt_tokens"],
                "completion_tokens": judge_usage["completion_tokens"],
                "thoughts_tokens": judge_usage["thoughts_tokens"],
            },
            cost_usd,
            tokens,
        )

    raw_winner = str(parsed.get("winner") or "tie").strip().lower()
    if raw_winner == "response_a":
        mapped_winner = "cubit" if cubit_is_a else "baseline"
    elif raw_winner == "response_b":
        mapped_winner = "baseline" if cubit_is_a else "cubit"
    else:
        mapped_winner = "tie"

    scores_a = parsed.get("response_a") if isinstance(parsed.get("response_a"), dict) else {}
    scores_b = parsed.get("response_b") if isinstance(parsed.get("response_b"), dict) else {}
    cubit_scores = scores_a if cubit_is_a else scores_b
    baseline_scores = scores_b if cubit_is_a else scores_a

    return (
        {
            "winner": mapped_winner,
            "rationale": str(parsed.get("rationale") or "").strip(),
            "cubit_scores": {k: cubit_scores.get(k) for k in JUDGE_CRITERIA},
            "baseline_scores": {k: baseline_scores.get(k) for k in JUDGE_CRITERIA},
            "presentation_order": "A=cubit,B=baseline" if cubit_is_a else "A=baseline,B=cubit",
            "judge_model": getattr(gen, "model_used", jm),
            "finish_reason": judge_usage["finish_reason"],
            "prompt_tokens": judge_usage["prompt_tokens"],
            "completion_tokens": judge_usage["completion_tokens"],
            "thoughts_tokens": judge_usage["thoughts_tokens"],
        },
        cost_usd,
        tokens,
    )


def format_dry_run_table(records: list[dict[str, Any]], max_budget_usd: float) -> str:
    """Formats a plain-English pre-flight summary table for `--dry-run`."""
    lines = [
        f"Cubit Enterprise {cubit.CUBIT_VERSION} — Field-Test Dry-Run Pre-Flight ($0.00 API Spend)",
        f"Budget Cap Configured: ${max_budget_usd:.2f} | Files Discovered: {len(records)}",
        "",
        "| File | Status | Chars | Table Checks | Prose Math | Warnings / Errors | Worst-Case Est. USD |",
        "|---|---|---:|---:|:---:|---|---:|",
    ]
    total_est = 0.0
    for rec in records:
        total_est += float(rec.get("est_worst_case_usd") or 0.0)
        notes = []
        if rec.get("parser_error"):
            notes.append(f"ERROR: {rec['parser_error']}")
        if rec.get("warnings"):
            notes.append(f"{len(rec['warnings'])} warning(s)")
        note_str = "; ".join(notes) if notes else "None"
        pm_flag = "Yes" if rec.get("triggers_prose_math") else "No"
        lines.append(
            f"| {rec['file']} | {rec['status']} | {rec['extracted_chars']:,} | "
            f"{rec['table_checks_count']} | {pm_flag} | {note_str} | ${rec['est_worst_case_usd']:.4f} |"
        )
    lines.append("")
    lines.append(f"Total Worst-Case Estimated Live Spend: ${total_est:.4f} (Cap: ${max_budget_usd:.2f})")
    return "\n".join(lines)


def build_markdown_report(summary: dict[str, Any]) -> str:
    """Builds a plain-English Markdown report summarizing field-test outcomes, telemetry, and warnings."""
    totals = summary["totals"]
    lines = [
        f"# Cubit Enterprise Field-Test Report ({summary['version']})",
        "",
        f"- **Timestamp (UTC):** {summary['timestamp_utc']}",
        f"- **Mode:** `{summary['mode']}`",
        f"- **Pack:** `{summary['pack']}`",
        f"- **Arm A:** Cubit (`tier=" + '"fast"' + "`, `enable_verifier=True`, `enable_prose_math=True`, `enable_precedents=True`)",
        f"- **Arm B:** Frontier Text-Only Baseline (No Code Execution) — `{summary['baseline_model']}` "
        f"(`max_output_tokens={summary.get('baseline_max_output_tokens', BASELINE_MAX_OUTPUT_TOKENS)}`)",
        f"- **Blind Judge:** `{summary['judge_model']}` (blind-normalized, alternating A/B presentation order)",
        f"- **Budget Cap:** `${summary['max_budget_usd']:.2f}` | **Budget Halted Early:** `{summary['budget_cap_triggered']}`",
        "",
        "## Headline Results",
        "",
        f"- **Files Discovered:** {totals['files_total']} "
        f"(Completed: {totals['completed']}, Ingestion Failed: {totals['ingestion_failed']}, Skipped Budget Cap: {totals['skipped_budget_cap']})",
        f"- **Blind Judge Scorecard:** Cubit Wins = **{totals['cubit_wins']}** | "
        f"Baseline Wins = **{totals['baseline_wins']}** | Ties = **{totals['ties']}** | Judge Errors = **{totals['judge_errors']}**",
        f"- **Total Live Spend:** `${totals['total_cost_usd']:.6f}` "
        f"(Arm A Cubit: `${totals['cubit_cost_usd']:.6f}` | Arm B Baseline: `${totals['baseline_cost_usd']:.6f}` | Judge: `${totals['judge_cost_usd']:.6f}`)",
        f"- **Total Tokens:** {totals['total_tokens']:,} "
        f"(Arm A: {totals['cubit_tokens']:,} | Arm B: {totals['baseline_tokens']:,} | Judge: {totals['judge_tokens']:,})",
        "",
    ]

    avg_c = summary.get("avg_scores", {}).get("cubit", {})
    avg_b = summary.get("avg_scores", {}).get("baseline", {})
    if avg_c or avg_b:
        lines.extend([
            "## Average Blind Judge Criteria (1–5 Scale)",
            "",
            "| Criterion | Arm A: Cubit (Fast + Verifier) | Arm B: Frontier Text-Only Baseline |",
            "|---|---:|---:|",
        ])
        for crit in JUDGE_CRITERIA:
            cv_s = f"{avg_c[crit]:.2f}" if isinstance(avg_c.get(crit), (int, float)) else "-"
            bv_s = f"{avg_b[crit]:.2f}" if isinstance(avg_b.get(crit), (int, float)) else "-"
            lines.append(f"| `{crit}` | {cv_s} | {bv_s} |")
        lines.append("")

    lines.extend([
        "## Per-File Details",
        "",
        "| File | Status | Winner | Table Checks | Prose Math | Total USD | Warnings / Errors |",
        "|---|---|---|---:|:---:|---:|---|",
    ])
    for item in summary["files"]:
        winner = (item.get("judge") or {}).get("winner", "-")
        cost_f = float(item.get("total_cost_usd") or 0.0)
        notes = []
        if item.get("parser_error"):
            notes.append(f"Parser Error: {item['parser_error']}")
        if item.get("warnings"):
            notes.extend(item["warnings"])
        note_text = " ; ".join(notes) if notes else "None"
        pm_flag = "Yes" if item.get("triggers_prose_math") else "No"
        lines.append(
            f"| {item['file']} | {item['status']} | {winner} | {item['table_checks_count']} | "
            f"{pm_flag} | ${cost_f:.6f} | {note_text} |"
        )
    lines.append("")

    for item in summary["files"]:
        j = item.get("judge") or {}
        if j.get("rationale"):
            lines.append(f"### {item['file']} — Winner: `{j.get('winner', 'n/a')}`")
            lines.append(f"- **Order:** {j.get('presentation_order', 'n/a')}")
            lines.append(f"- **Rationale:** {j['rationale']}")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def export_reports(summary: dict[str, Any], reports_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Writes timestamped Markdown and JSON reports to `reports_dir`."""
    out_dir = pathlib.Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = summary.get("timestamp_slug") or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    md_path = out_dir / f"{stamp}_field_test_report.md"
    json_path = out_dir / f"{stamp}_field_test_results.json"

    md_path.write_text(build_markdown_report(summary), encoding="utf-8")
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return md_path, json_path


def run_field_test(
    samples_dir: pathlib.Path = DEFAULT_SAMPLES_DIR,
    reports_dir: pathlib.Path = DEFAULT_REPORTS_DIR,
    live: bool = False,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    pack: str = "enterprise",
    judge_model: str | None = None,
    baseline_model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """
    Executes either a $0 `--dry-run` pre-flight OR a budget-capped `--live` A/B field test
    with blind Frontier judging and automatic Markdown + JSON report export.
    """
    eff_baseline = baseline_model or cubit.MODEL_FRONTIER
    eff_judge = _validate_frontier_judge_model(judge_model or cubit.MODEL_FRONTIER)

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    ts_iso = now_utc.isoformat(timespec="seconds")
    ts_slug = now_utc.strftime("%Y%m%d_%H%M%S")

    sample_paths = discover_sample_files(samples_dir)
    preflights = [preflight_sample_file(p, samples_dir) for p in sample_paths]

    if not live:
        dry_records = [{k: v for k, v in rec.items() if k != "extracted_text"} for rec in preflights]
        total_est = round(sum(float(r["est_worst_case_usd"]) for r in dry_records), 6)
        return {
            "version": cubit.CUBIT_VERSION,
            "timestamp_utc": ts_iso,
            "timestamp_slug": ts_slug,
            "mode": "dry_run",
            "pack": pack,
            "baseline_model": eff_baseline,
            "judge_model": eff_judge,
            "max_budget_usd": max_budget_usd,
            "budget_cap_triggered": False,
            "totals": {
                "files_total": len(dry_records),
                "completed": 0,
                "ingestion_failed": sum(1 for r in dry_records if r["status"] == "INGESTION_FAILED"),
                "skipped_budget_cap": 0,
                "cubit_wins": 0,
                "baseline_wins": 0,
                "ties": 0,
                "judge_errors": 0,
                "total_cost_usd": 0.0,
                "est_worst_case_usd": total_est,
                "cubit_cost_usd": 0.0,
                "baseline_cost_usd": 0.0,
                "judge_cost_usd": 0.0,
                "total_tokens": 0,
                "cubit_tokens": 0,
                "baseline_tokens": 0,
                "judge_tokens": 0,
            },
            "avg_scores": {"cubit": {}, "baseline": {}},
            "files": dry_records,
            "dry_run_table": format_dry_run_table(dry_records, max_budget_usd),
        }

    eff_key = api_key if api_key is not None else cubit.get_api_key()
    cumulative_usd = 0.0
    budget_cap_triggered = False

    file_results: list[dict[str, Any]] = []
    totals = {
        "files_total": len(preflights),
        "completed": 0,
        "ingestion_failed": 0,
        "skipped_budget_cap": 0,
        "cubit_wins": 0,
        "baseline_wins": 0,
        "ties": 0,
        "judge_errors": 0,
        "total_cost_usd": 0.0,
        "cubit_cost_usd": 0.0,
        "baseline_cost_usd": 0.0,
        "judge_cost_usd": 0.0,
        "total_tokens": 0,
        "cubit_tokens": 0,
        "baseline_tokens": 0,
        "judge_tokens": 0,
    }
    score_accum = {
        "cubit": {k: [] for k in JUDGE_CRITERIA},
        "baseline": {k: [] for k in JUDGE_CRITERIA},
    }

    for idx, pre in enumerate(preflights):
        base_entry = {k: v for k, v in pre.items() if k != "extracted_text"}
        if pre["status"] == "INGESTION_FAILED":
            totals["ingestion_failed"] += 1
            base_entry["total_cost_usd"] = 0.0
            file_results.append(base_entry)
            continue

        # Hard budget circuit breaker BEFORE starting the next file
        est_next = float(pre["est_worst_case_usd"])
        if max_budget_usd <= 0.0 or cumulative_usd >= max_budget_usd or (
            cumulative_usd > 0.0 and (cumulative_usd + est_next) > max_budget_usd
        ):
            budget_cap_triggered = True
            totals["skipped_budget_cap"] += 1
            base_entry["status"] = "SKIPPED_BUDGET_CAP"
            base_entry["total_cost_usd"] = 0.0
            file_results.append(base_entry)
            continue

        extracted_text = pre["extracted_text"]
        review_prompt = build_neutral_review_prompt(pre["file"], extracted_text)

        # Arm A: Cubit (Fast + Verifier + Entity-Bound Prose Math + Precedents)
        cubit_res = cubit.run_cubit_routed(
            api_key=eff_key,
            mode="audit",
            prompt=review_prompt,
            compact=True,
            tier="fast",
            pack=pack,
            enable_verifier=True,
            enable_precedents=True,
            enable_prose_math=True,
        )
        cubit_cost = _estimate_routed_cost_usd(cubit_res)
        cubit_tok = int(getattr(cubit_res, "total_tokens", 0) or 0)

        # Arm B: Frontier Text-Only Baseline (No Code Execution) on exact same extracted text
        base_gen = cubit.generate_content_detailed(
            api_key=eff_key,
            model=eff_baseline,
            user_text=review_prompt,
            system_instruction=BASELINE_SYSTEM_PROMPT,
            temperature=0.2,
            max_output_tokens=BASELINE_MAX_OUTPUT_TOKENS,
            thinking_budget=cubit.FRONTIER_THINKING_BUDGET,
        )
        base_cost = _estimate_generation_cost_usd(base_gen)
        cubit_usage = _extract_usage_telemetry(getattr(cubit_res, "usage", None))
        base_usage = _extract_usage_telemetry(getattr(base_gen, "usage", None))
        base_tok = base_usage["total_tokens"]

        # Blind Frontier Judge
        judge_res, judge_cost, judge_tok = _run_blind_frontier_judge(
            api_key=eff_key,
            filename=pre["file"],
            extracted_text=extracted_text,
            cubit_output_text=cubit_res.text,
            baseline_output_text=base_gen.text,
            file_index=idx,
            judge_model=eff_judge,
        )

        file_cost = round(cubit_cost + base_cost + judge_cost, 6)
        cumulative_usd = round(cumulative_usd + file_cost, 6)

        totals["completed"] += 1
        totals["cubit_cost_usd"] = round(totals["cubit_cost_usd"] + cubit_cost, 6)
        totals["baseline_cost_usd"] = round(totals["baseline_cost_usd"] + base_cost, 6)
        totals["judge_cost_usd"] = round(totals["judge_cost_usd"] + judge_cost, 6)
        totals["total_cost_usd"] = cumulative_usd
        totals["cubit_tokens"] += cubit_tok
        totals["baseline_tokens"] += base_tok
        totals["judge_tokens"] += judge_tok
        totals["total_tokens"] += cubit_tok + base_tok + judge_tok

        w = judge_res["winner"]
        if w == "cubit":
            totals["cubit_wins"] += 1
        elif w == "baseline":
            totals["baseline_wins"] += 1
        elif w == "tie":
            totals["ties"] += 1
        else:
            totals["judge_errors"] += 1

        for crit in JUDGE_CRITERIA:
            cs = judge_res.get("cubit_scores", {}).get(crit)
            bs = judge_res.get("baseline_scores", {}).get(crit)
            if isinstance(cs, (int, float)):
                score_accum["cubit"][crit].append(float(cs))
            if isinstance(bs, (int, float)):
                score_accum["baseline"][crit].append(float(bs))

        trunc_warnings = list(base_entry.get("warnings") or [])
        if cubit_usage["finish_reason"].upper() == "MAX_TOKENS":
            trunc_warnings.append("[WARNING: Arm A (Cubit) hit MAX_TOKENS truncation]")
        if base_usage["finish_reason"].upper() == "MAX_TOKENS":
            trunc_warnings.append("[WARNING: Arm B (Baseline) hit MAX_TOKENS truncation]")
        if str(judge_res.get("finish_reason") or "").upper() == "MAX_TOKENS":
            trunc_warnings.append("[WARNING: Blind Judge hit MAX_TOKENS truncation]")

        base_entry.update({
            "status": "COMPLETED",
            "warnings": trunc_warnings,
            "cubit": {
                "model_used": getattr(cubit_res, "model_used", ""),
                "tier_used": getattr(cubit_res, "model_tier_used", ""),
                "verifier_checks": list(getattr(cubit_res, "verifier_checks", []) or []),
                "finish_reason": cubit_usage["finish_reason"],
                "prompt_tokens": cubit_usage["prompt_tokens"],
                "completion_tokens": cubit_usage["completion_tokens"],
                "thoughts_tokens": cubit_usage["thoughts_tokens"],
                "tokens": cubit_tok,
                "cost_usd": cubit_cost,
            },
            "baseline": {
                "label": "Frontier Text-Only Baseline (No Code Execution)",
                "model_used": getattr(base_gen, "model_used", eff_baseline),
                "max_output_tokens": BASELINE_MAX_OUTPUT_TOKENS,
                "finish_reason": base_usage["finish_reason"],
                "prompt_tokens": base_usage["prompt_tokens"],
                "completion_tokens": base_usage["completion_tokens"],
                "thoughts_tokens": base_usage["thoughts_tokens"],
                "tokens": base_tok,
                "cost_usd": base_cost,
            },
            "judge": judge_res,
            "judge_tokens": judge_tok,
            "judge_cost_usd": judge_cost,
            "total_cost_usd": file_cost,
        })
        file_results.append(base_entry)

    avg_scores = {
        arm: {
            crit: round(sum(vals) / len(vals), 3)
            for crit, vals in crit_map.items()
            if vals
        }
        for arm, crit_map in score_accum.items()
    }

    summary = {
        "version": cubit.CUBIT_VERSION,
        "timestamp_utc": ts_iso,
        "timestamp_slug": ts_slug,
        "mode": "live",
        "pack": pack,
        "baseline_model": eff_baseline,
        "baseline_max_output_tokens": BASELINE_MAX_OUTPUT_TOKENS,
        "judge_model": eff_judge,
        "max_budget_usd": max_budget_usd,
        "budget_cap_triggered": budget_cap_triggered,
        "totals": totals,
        "avg_scores": avg_scores,
        "files": file_results,
    }
    md_path, json_path = export_reports(summary, reports_dir)
    summary["report_md_path"] = str(md_path)
    summary["report_json_path"] = str(json_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Cubit Enterprise {cubit.CUBIT_VERSION} Budget-Capped Real-World Field-Test Harness."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Zero-cost ($0) local pre-flight inspection and worst-case cost estimator (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run live A/B comparison (Arm A Cubit vs Arm B Frontier Text-Only) + blind Frontier judge.",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=DEFAULT_MAX_BUDGET_USD,
        help=f"Hard USD spend cap circuit breaker for --live runs (default: {DEFAULT_MAX_BUDGET_USD:.2f}).",
    )
    parser.add_argument(
        "--samples-dir",
        type=pathlib.Path,
        default=DEFAULT_SAMPLES_DIR,
        help="Drop folder containing real-world test files (default: field_test_samples/).",
    )
    parser.add_argument(
        "--reports-dir",
        type=pathlib.Path,
        default=DEFAULT_REPORTS_DIR,
        help="Output folder for timestamped Markdown and JSON reports (default: field_test_reports/).",
    )
    parser.add_argument(
        "--pack",
        default="enterprise",
        help="Principle pack for Arm A Cubit (default: enterprise).",
    )
    args = parser.parse_args(argv)

    summary = run_field_test(
        samples_dir=args.samples_dir,
        reports_dir=args.reports_dir,
        live=bool(args.live),
        max_budget_usd=float(args.max_budget_usd),
        pack=str(args.pack),
    )
    if not args.live:
        print(summary["dry_run_table"])
    else:
        print(f"Live field test finished ({summary['totals']['completed']}/{summary['totals']['files_total']} files completed).")
        print(f"Total Live Spend: ${summary['totals']['total_cost_usd']:.6f} (Cap: ${summary['max_budget_usd']:.2f})")
        print(f"Markdown Report: {summary.get('report_md_path')}")
        print(f"JSON Report:     {summary.get('report_json_path')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
