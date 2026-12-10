"""
Automated Promptfoo Runner, Markdown Report Exporter & CSV Generator for Cubit v1.0.0-alpha.

Supports custom YAML configs via `-c` (e.g. `enterprise_scale_gauntlet.yaml`),
distinguishes PASS / FAIL (Rubric) / GRADER_ERROR / PROVIDER_ERROR / UNGRADED,
builds a Provider Scoreboard with latency/token/cost telemetry, and saves artifacts to:
  eval_runs/
    - <timestamp>_<config_stem>.json
    - <timestamp>_<config_stem>_report.md
    - <timestamp>_<config_stem>_sheets.csv

Usage:
  python eval/run_promptfoo.py -c enterprise_scale_gauntlet.yaml -n 1
"""

import argparse
import csv
import datetime
import json
import pathlib
import re
import shutil
import subprocess
import sys

EVAL_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
APP_DIR = PROJECT_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import Cubit as cubit

OBS_DIR = PROJECT_ROOT / "eval_runs"
estimate_subcall_cost_usd = cubit.estimate_subcall_cost_usd


def find_promptfoo() -> str:
    for candidate in ("promptfoo.cmd", "promptfoo"):
        found = shutil.which(candidate)
        if found:
            return found
    raise FileNotFoundError(
        "Could not find 'promptfoo' on PATH. Install Promptfoo or activate Node.js first."
    )


def resolve_config_path(config_arg: str) -> pathlib.Path:
    p = pathlib.Path(config_arg)
    if p.exists():
        return p.resolve()
    candidate = EVAL_DIR / config_arg
    if candidate.exists():
        return candidate.resolve()
    raise FileNotFoundError(f"Promptfoo config not found: {config_arg} (checked CWD and {EVAL_DIR})")


def classify_row_status(r: dict) -> str:
    resp_obj = r.get("response", {})
    meta = resp_obj.get("metadata", {}) if isinstance(resp_obj, dict) else {}
    grading = r.get("gradingResult", {}) or {}
    comps = grading.get("componentResults", []) if isinstance(grading, dict) else []
    if meta.get("ungraded") and not comps:
        provider_err = resp_obj.get("error") if isinstance(resp_obj, dict) else None
        output_val = resp_obj.get("output") if isinstance(resp_obj, dict) else resp_obj
        if provider_err or not (output_val and str(output_val).strip()):
            return "PROVIDER_ERROR"
        return "UNGRADED"

    if r.get("success"):
        return "PASS"

    provider_err = resp_obj.get("error") if isinstance(resp_obj, dict) else None
    output_val = resp_obj.get("output") if isinstance(resp_obj, dict) else resp_obj
    has_output = bool(output_val and str(output_val).strip())

    if provider_err or not has_output:
        return "PROVIDER_ERROR"

    has_grader_err = any(
        isinstance(c, dict) and (c.get("metadata") or {}).get("graderError")
        for c in comps
    )
    if has_grader_err:
        return "GRADER_ERROR"

    if comps:
        return "FAIL"

    return "PROVIDER_ERROR" if r.get("error") else "FAIL"


def _provider_label_of(r: dict) -> str:
    provider_info = r.get("provider", {})
    if isinstance(provider_info, dict):
        return str(provider_info.get("label") or provider_info.get("id") or "Unknown")
    return str(provider_info or "Unknown")


def merge_promptfoo_reports(json_paths: list[pathlib.Path]) -> dict:
    """
    Merges multiple Promptfoo JSON evaluation files.
    Deduplicates by (provider_label, prompt_text) keeping the LATER file's entry when overlapping.
    """
    merged_map: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for jp in json_paths:
        data = json.loads(jp.read_text(encoding="utf-8"))
        res_block = data.get("results", {})
        rows = res_block.get("results", []) if isinstance(res_block, dict) else []
        for r in rows:
            plabel = _provider_label_of(r)
            vars_d = r.get("vars", {}) if isinstance(r.get("vars"), dict) else {}
            ptxt = str(vars_d.get("prompt", "")).strip()
            key = (plabel, ptxt)
            if key not in merged_map:
                order.append(key)
            merged_map[key] = r
    return {"results": {"results": [merged_map[k] for k in order], "prompts": []}}


def format_markdown_report(
    raw_data: dict,
    stamp: str,
    cmd_str: str,
    config_name: str = "enterprise_scale_gauntlet.yaml",
) -> tuple[str, list[dict]]:
    results_block = raw_data.get("results", {})
    rows = results_block.get("results", []) if isinstance(results_block, dict) else []
    prompts_summary = results_block.get("prompts", []) if isinstance(results_block, dict) else []

    counts = {"PASS": 0, "FAIL": 0, "GRADER_ERROR": 0, "PROVIDER_ERROR": 0, "UNGRADED": 0}
    per_provider: dict[str, dict] = {}
    csv_rows: list[dict] = []

    for r in rows:
        st = classify_row_status(r)
        counts[st] += 1
        plabel = _provider_label_of(r)
        stats = per_provider.setdefault(
            plabel,
            {
                "cases": 0,
                "pass": 0,
                "fail": 0,
                "errors": 0,
                "assert_pass": 0,
                "assert_total": 0,
                "latency_ms": 0,
                "prompt_tok": 0,
                "completion_tok": 0,
                "thoughts_tok": 0,
                "cached_tok": 0,
                "est_cost_usd": 0.0,
                "tier1_cost_usd": 0.0,
                "has_batch_rows": False,
                "repairs": 0,
                "escalations": 0,
                "verifier_hits": 0,
                "tiers": {},
            },
        )
        stats["cases"] += 1
        if st == "PASS":
            stats["pass"] += 1
        elif st == "FAIL":
            stats["fail"] += 1
        elif st == "UNGRADED":
            stats["ungraded"] = stats.get("ungraded", 0) + 1
        else:
            stats["errors"] += 1

        grading = r.get("gradingResult", {}) or {}
        comps = grading.get("componentResults", []) if isinstance(grading, dict) else []
        for c in comps:
            if isinstance(c, dict):
                stats["assert_total"] += 1
                if c.get("pass"):
                    stats["assert_pass"] += 1

        resp_obj = r.get("response", {}) or {}
        tu = resp_obj.get("tokenUsage", {}) if isinstance(resp_obj, dict) else {}
        meta = resp_obj.get("metadata", {}) if isinstance(resp_obj, dict) else {}
        stats["latency_ms"] += int(r.get("latencyMs", 0) or meta.get("latency_ms", 0) or 0)
        stats["prompt_tok"] += int(tu.get("prompt", 0) or 0)
        stats["completion_tok"] += int(tu.get("completion", 0) or 0)
        th_t = int(meta.get("thoughts_tokens", 0) or 0)
        ca_t = int(meta.get("cached_tokens", 0) or 0)
        stats["thoughts_tok"] += th_t
        stats["cached_tok"] += ca_t
        is_batch_row = bool(meta.get("batch_discount_applied"))
        row_billed_cost = estimate_subcall_cost_usd(
            meta.get("sub_calls") or [],
            fallback_model=str(meta.get("model_used") or plabel),
            prompt_tok=int(tu.get("prompt", 0) or 0),
            completion_tok=int(tu.get("completion", 0) or 0),
            cached_tok=ca_t,
            batch_discount=is_batch_row,
        )
        row_tier1_cost = estimate_subcall_cost_usd(
            meta.get("sub_calls") or [],
            fallback_model=str(meta.get("model_used") or plabel),
            prompt_tok=int(tu.get("prompt", 0) or 0),
            completion_tok=int(tu.get("completion", 0) or 0),
            cached_tok=ca_t,
            batch_discount=False,
        )
        stats["est_cost_usd"] += row_billed_cost
        stats["tier1_cost_usd"] += row_tier1_cost
        if is_batch_row:
            stats["has_batch_rows"] = True
        if meta.get("repair_attempted") or meta.get("repaired"):
            stats["repairs"] += 1
        if meta.get("escalated"):
            stats["escalations"] += 1
        if meta.get("verifier_checks"):
            stats["verifier_hits"] += len(meta.get("verifier_checks") or [])
        tier = str(meta.get("model_tier_used") or "")
        if tier:
            stats["tiers"][tier] = stats["tiers"].get(tier, 0) + 1

    lines = [
        "---",
        f"title: Promptfoo Evaluation ({config_name}) — {stamp}",
        f"date: {datetime.date.today().isoformat()}",
        f"config: {config_name}",
        f"version: {cubit.CUBIT_VERSION}",
        "---",
        "",
        f"# Promptfoo Evaluation Report — `{config_name}` ({stamp})",
        f"- **Command:** `{cmd_str}`",
        (
            f"- **Passed:** {counts['PASS']} | **Rubric Failed:** {counts['FAIL']} | "
            f"**Grader Errors (503):** {counts['GRADER_ERROR']} | "
            f"**Provider Errors:** {counts['PROVIDER_ERROR']}"
        ),
        "",
    ]

    if per_provider:
        lines.extend([
            "## Provider Scoreboard & Telemetry",
            "",
            "| Provider | Cases Passed | Assertions Passed | Avg Latency (s) | Prompt Tok (Cached) | Out+Thoughts (Thoughts) | Billed Cost ($) | Tier-1 Cost vs. Neon | Repairs / Esc | Tiers Used |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        neon_tier1_costs = [s["tier1_cost_usd"] for lbl, s in per_provider.items() if "neon" in lbl.lower() and "cubit" not in lbl.lower()]
        ref_tier1_cost = max(neon_tier1_costs) if neon_tier1_costs else max((s["tier1_cost_usd"] for s in per_provider.values()), default=0.0)
        for plabel, s in per_provider.items():
            pct = (s["pass"] / s["cases"] * 100.0) if s["cases"] else 0.0
            avg_lat = (s["latency_ms"] / s["cases"] / 1000.0) if s["cases"] else 0.0
            tier_str = ", ".join(f"{k}:{v}" for k, v in sorted(s["tiers"].items())) or "-"
            p_col = f"{s['prompt_tok']:,} ({s['cached_tok']:,})"
            th_col = f"{s['completion_tok']:,} ({s['thoughts_tok']:,})"
            cost_col = f"${s['est_cost_usd']:.4f}" + (" (batch)" if s["has_batch_rows"] else "")
            rel_cost_str = f"{(s['tier1_cost_usd'] / ref_tier1_cost * 100.0):.1f}%" if ref_tier1_cost > 0 else "-"
            lines.append(
                f"| {plabel} | **{s['pass']}/{s['cases']} ({pct:.0f}%)** | "
                f"{s['assert_pass']}/{s['assert_total']} | {avg_lat:.1f}s | "
                f"{p_col} | {th_col} | {cost_col} | {rel_cost_str} | {s['repairs']} / {s['escalations']} | `{tier_str}` |"
            )
        lines.append("")

        neon_entries = [(lbl, s) for lbl, s in per_provider.items() if "neon" in lbl.lower() and "cubit" not in lbl.lower() and s["cases"] > 0]
        cubit_entries = [(lbl, s) for lbl, s in per_provider.items() if "cubit" in lbl.lower() and s["cases"] > 0]
        if neon_entries and cubit_entries:
            neon_lbl, neon_s = max(neon_entries, key=lambda pair: pair[1]["tier1_cost_usd"])
            neon_pct = (neon_s["pass"] / neon_s["cases"]) * 100.0
            lines.append("### Track B Landmark Gate Verdict (Target: >= +15.0 pp vs. Neon at <= 25.0% Tier-1 Cost)")
            for c_lbl, c_s in cubit_entries:
                c_pct = (c_s["pass"] / c_s["cases"]) * 100.0
                delta_pp = c_pct - neon_pct
                cost_pct = (c_s["tier1_cost_usd"] / neon_s["tier1_cost_usd"] * 100.0) if neon_s["tier1_cost_usd"] > 0 else 0.0
                badge = "TRACK B PASS" if (delta_pp >= 15.0 and cost_pct <= 25.0) else ("COST PASS" if cost_pct <= 25.0 else "REVIEW")
                lines.append(
                    f"- **[{badge}]** `{c_lbl}` vs. `{neon_lbl}`: "
                    f"**{delta_pp:+.1f} pp** accuracy (`{c_pct:.1f}%` vs `{neon_pct:.1f}%`) at **{cost_pct:.1f}%** of Neon Tier-1 cost"
                )
            lines.append("")
    elif prompts_summary:
        lines.extend([
            "## Provider Telemetry",
            "",
            "| Provider | Pass / Total Assertions | Total Latency (s) | Prompt Tokens | Completion Tokens | Est. Cost ($) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for p in prompts_summary:
            label = p.get("provider", "Unknown")
            m = p.get("metrics", {}) or {}
            ap = m.get("assertPassCount", 0)
            af = m.get("assertFailCount", 0)
            lat_s = (m.get("totalLatencyMs", 0) or 0) / 1000.0
            tu = m.get("tokenUsage", {}) or {}
            cost = m.get("cost", 0.0) or 0.0
            lines.append(
                f"| {label} | {ap} / {ap + af} | {lat_s:.1f}s | {tu.get('prompt', 0)} | {tu.get('completion', 0)} | ${cost:.4f} |"
            )
        lines.append("")

    lines.extend([
        "## Summary Table",
        "",
        "| # | Mode | Provider | Tier | Status | Score | Prompt |",
        "| :--- | :--- | :--- | :--- | :--- | :---: | :--- |",
    ])

    for idx, r in enumerate(rows, start=1):
        provider_label = _provider_label_of(r)
        vars_dict = r.get("vars", {}) if isinstance(r.get("vars"), dict) else {}
        mode = vars_dict.get("mode", "auto")
        prompt_text = str(vars_dict.get("prompt", "")).replace("|", "/").replace("\n", " ")
        status = classify_row_status(r)
        score = float(r.get("score", 0) or 0)

        grading = r.get("gradingResult", {}) or {}
        comps = grading.get("componentResults", []) if isinstance(grading, dict) else []
        fail_notes = "; ".join(
            str(c.get("reason", "")).replace("\n", " ")[:140]
            for c in comps
            if isinstance(c, dict) and not c.get("pass")
        )
        resp_obj = r.get("response", {}) or {}
        meta = resp_obj.get("metadata", {}) if isinstance(resp_obj, dict) else {}
        tu = resp_obj.get("tokenUsage", {}) if isinstance(resp_obj, dict) else {}
        tier_used = str(meta.get("model_tier_used") or "-")

        lines.append(
            f"| {idx} | {mode} | {provider_label} | `{tier_used}` | **{status}** | {score:.2f} | {prompt_text[:72]} |"
        )

        csv_rows.append({
            "Run_Timestamp": stamp,
            "Config": config_name,
            "Index": idx,
            "Mode": mode,
            "Provider": provider_label,
            "Model_Used": meta.get("model_used", ""),
            "Model_Tier_Used": tier_used,
            "Status": status,
            "Score": round(score, 3),
            "Latency_ms": r.get("latencyMs", 0) or meta.get("latency_ms", 0),
            "Prompt_Tokens": tu.get("prompt", 0),
            "Completion_Tokens": tu.get("completion", 0),
            "Thoughts_Tokens": meta.get("thoughts_tokens", 0),
            "Cached_Tokens": meta.get("cached_tokens", 0),
            "Est_Cost_USD": round(
                estimate_subcall_cost_usd(
                    meta.get("sub_calls") or [],
                    fallback_model=str(meta.get("model_used") or provider_label),
                    prompt_tok=int(tu.get("prompt", 0) or 0),
                    completion_tok=int(tu.get("completion", 0) or 0),
                    cached_tok=int(meta.get("cached_tokens", 0) or 0),
                    batch_discount=bool(meta.get("batch_discount_applied")),
                ),
                6,
            ),
            "Tier1_List_Cost_USD": round(
                estimate_subcall_cost_usd(
                    meta.get("sub_calls") or [],
                    fallback_model=str(meta.get("model_used") or provider_label),
                    prompt_tok=int(tu.get("prompt", 0) or 0),
                    completion_tok=int(tu.get("completion", 0) or 0),
                    cached_tok=int(meta.get("cached_tokens", 0) or 0),
                    batch_discount=False,
                ),
                6,
            ),
            "Repaired": bool(meta.get("repair_attempted") or meta.get("repaired")),
            "Escalated": bool(meta.get("escalated")),
            "Total_Tokens": meta.get("total_tokens", 0) or tu.get("total", 0),
            "Verifier_Checks": "; ".join(meta.get("verifier_checks") or []),
            "Precedents_Used": "; ".join(meta.get("precedents_used") or []),
            "Prompt": prompt_text,
            "Failure_Notes": fail_notes or (str(r.get("error", ""))[:200] if status == "PROVIDER_ERROR" else ""),
        })

    lines.extend(["", "---", "", "## Detailed Observations & Judge Notes", ""])

    for idx, r in enumerate(rows, start=1):
        provider_label = _provider_label_of(r)
        vars_dict = r.get("vars", {}) if isinstance(r.get("vars"), dict) else {}
        mode = vars_dict.get("mode", "auto")
        prompt_text = str(vars_dict.get("prompt", ""))
        status = classify_row_status(r)
        resp_obj = r.get("response", {}) or {}
        meta = resp_obj.get("metadata", {}) if isinstance(resp_obj, dict) else {}
        tier_used = meta.get("model_tier_used", "")
        tier_suffix = f" · `{tier_used}`" if tier_used else ""

        lines.extend([
            f"### {idx}. [{status}] {provider_label} (`{mode}`{tier_suffix})",
            f"**Prompt:** {prompt_text}",
            "",
        ])

        if status == "PROVIDER_ERROR" and r.get("error"):
            lines.extend(["**Provider Error:**", "```text", str(r.get("error")), "```", ""])

        grading = r.get("gradingResult", {})
        if isinstance(grading, dict):
            comp_results = grading.get("componentResults", [])
            if comp_results:
                lines.append("**Assertion Breakdown:**")
                for comp in comp_results:
                    c_pass = "PASS" if comp.get("pass") else "FAIL"
                    reason = str(comp.get("reason", "")).strip()
                    assertion_type = (
                        comp.get("assertion", {}).get("type", "check")
                        if isinstance(comp.get("assertion"), dict)
                        else "check"
                    )
                    lines.append(f"- **[{c_pass}] ({assertion_type}):** {reason}")
                lines.append("")

        output_text = resp_obj.get("output", "") if isinstance(resp_obj, dict) else str(resp_obj)
        if output_text:
            lines.extend(["**Model Output:**", "```markdown", str(output_text).strip(), "```", ""])

        lines.extend(["---", ""])

    return "\n".join(lines), csv_rows


def sanitize_out_tag(raw: str) -> str:
    return re.sub(r'[<>:"/\\|?*\s]+', "_", (raw or "").strip()).strip("_.") or "merged_benchmark"


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Cubit {cubit.CUBIT_VERSION} Promptfoo Runner & Markdown/CSV Exporter.")
    parser.add_argument(
        "-c", "--config",
        default="enterprise_scale_gauntlet.yaml",
        help="Promptfoo YAML config file (default: enterprise_scale_gauntlet.yaml)",
    )
    parser.add_argument("-n", "--limit", type=int, default=0, help="Run only the first N test cases")
    parser.add_argument("--use-cache", action="store_true", help="Reuse Promptfoo cache (default: disabled)")
    parser.add_argument(
        "--merge",
        nargs="+",
        default=None,
        help="Merge 2+ Promptfoo JSON reports with zero API calls",
    )
    parser.add_argument(
        "--out-tag",
        default="merged_benchmark",
        help="Output filename stem when using --merge (default: merged_benchmark)",
    )
    args = parser.parse_args()

    if args.merge:
        json_paths: list[pathlib.Path] = []
        for item in args.merge:
            p = pathlib.Path(item)
            if not p.exists():
                alt = OBS_DIR / item
                if alt.exists():
                    p = alt
                else:
                    print(f"Error: Merge input JSON not found: {item}", file=sys.stderr)
                    return 1
            json_paths.append(p.resolve())
        OBS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        tag = sanitize_out_tag(args.out_tag)
        merged_data = merge_promptfoo_reports(json_paths)
        json_out = OBS_DIR / f"{stamp}_{tag}.json"
        md_out = OBS_DIR / f"{stamp}_{tag}_report.md"
        csv_out = OBS_DIR / f"{stamp}_{tag}_sheets.csv"
        json_out.write_text(json.dumps(merged_data, indent=2, ensure_ascii=False), encoding="utf-8")
        cmd_str = "merge: " + " + ".join(p.name for p in json_paths)
        md_text, csv_rows = format_markdown_report(merged_data, stamp, cmd_str, config_name=tag)
        md_out.write_text(md_text, encoding="utf-8")
        if csv_rows:
            with csv_out.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(csv_rows)
        print(f"Merged {len(json_paths)} JSON files -> {len(merged_data['results']['results'])} total rows")
        print(f"Saved merged JSON -> {json_out}")
        print(f"Saved Markdown    -> {md_out}")
        print(f"Saved CSV         -> {csv_out}")
        return 0

    try:
        pf_bin = find_promptfoo()
        cfg_path = resolve_config_path(args.config)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    OBS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    tag = cfg_path.stem

    json_out = OBS_DIR / f"{stamp}_{tag}.json"
    md_out = OBS_DIR / f"{stamp}_{tag}_report.md"
    csv_out = OBS_DIR / f"{stamp}_{tag}_sheets.csv"

    cmd = [pf_bin, "eval", "-c", str(cfg_path), "-o", str(json_out)]
    if not args.use_cache:
        cmd.append("--no-cache")
    if args.limit > 0:
        cmd.extend(["-n", str(args.limit)])

    print(f"Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(EVAL_DIR))

    if not json_out.exists():
        print(f"Warning: Expected JSON output not found at {json_out}", file=sys.stderr)
        return proc.returncode or 1

    raw_data = json.loads(json_out.read_text(encoding="utf-8"))
    md_text, csv_rows = format_markdown_report(raw_data, stamp, " ".join(cmd), config_name=cfg_path.name)
    md_out.write_text(md_text, encoding="utf-8")

    if csv_rows:
        with csv_out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    print("-" * 72)
    print(f"Saved raw JSON -> {json_out}")
    print(f"Saved Markdown -> {md_out}")
    print(f"Saved CSV      -> {csv_out}")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
