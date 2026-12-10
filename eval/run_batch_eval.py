"""
Gemini Batch API Evaluation Runner for Cubit v1.0.0-alpha (50% Token Discount).

Submits single-pass evaluation requests (`Fair Flash`, `Cubit Fast`, or `Fair Neon`)
via Gemini's REST Batch API (`models/{model}:batchGenerateContent`) at 50% off standard
Tier 1 token pricing, polls asynchronously until complete, and exports a Promptfoo-compatible
JSON file ready to combine with `run_promptfoo.py --merge`.

Supports `--dry-run` ($0.00) to preview exact request counts, model splits, and 50%-off
estimated cost before spending a cent.

Zero third-party dependencies (Python stdlib only).

Usage:
  python eval/run_batch_eval.py -c enterprise_scale_gauntlet.yaml --arm fair_neon --dry-run
  python eval/run_batch_eval.py -c enterprise_scale_gauntlet.yaml --arm cubit_fast --dry-run
"""

import argparse
import datetime
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

EVAL_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
APP_DIR = PROJECT_ROOT / "app"
OBS_DIR = PROJECT_ROOT / "eval_runs"
for _p in (str(APP_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import Cubit as cubit


def parse_suite_tests(yaml_path: pathlib.Path) -> list[dict]:
    """Minimal stdlib parser extracting description, mode, and prompt from Cubit Promptfoo YAML suites."""
    text = yaml_path.read_text(encoding="utf-8")
    tests: list[dict] = []
    m_tests = re.search(r"(?:^|\n)tests:\s*\n", text)
    if not m_tests:
        return tests
    body = "\n" + text[m_tests.end():]
    chunks = re.split(r"\n\s*-\s+description:\s*", body)
    for chunk in chunks[1:]:
        lines = chunk.splitlines()
        desc = lines[0].strip().strip('"').strip("'")
        mode_m = re.search(r'^\s*mode:\s*"?([a-zA-Z]+)"?', chunk, re.MULTILINE)
        mode = mode_m.group(1).lower() if mode_m else "audit"
        prompt_val = ""
        block_m = re.search(
            r"^\s*prompt:\s*\|[+-]?\s*\n((?:[ \t]+.*\n?|\s*\n)*?)(?=^\s*(?:assert|vars|-\s+description):|\Z)",
            chunk,
            re.MULTILINE,
        )
        if block_m:
            raw_lines = block_m.group(1).splitlines()
            non_empty = [l for l in raw_lines if l.strip()]
            indent = min((len(l) - len(l.lstrip(" ")) for l in non_empty), default=0)
            prompt_val = "\n".join(l[indent:] if len(l) >= indent else "" for l in raw_lines).strip()
        else:
            q_m = re.search(r'^\s*prompt:\s*(?:"((?:[^"\\]|\\.)*)"|\'((?:[^\'\\]|\\.)*)\')', chunk, re.MULTILINE)
            if q_m:
                raw_q = q_m.group(1) if q_m.group(1) is not None else q_m.group(2)
                prompt_val = raw_q.replace('\\"', '"').replace("\\'", "'").replace("\\n", "\n")
        rubrics: list[str] = []
        for rm in re.finditer(r'type:\s*llm-rubric\s*\n\s*value:\s*(?:"((?:[^"\\]|\\.)*)"|\'((?:[^\'\\]|\\.)*)\'|>[+-]?\s*\n((?:[ \t]+.*\n?)*))', chunk):
            rv = (rm.group(1) or rm.group(2) or rm.group(3) or "").strip()
            rv = re.sub(r"\s+", " ", rv.replace('\\"', '"').replace("\\'", "'"))
            if rv:
                rubrics.append(rv)
        if prompt_val:
            tests.append({"description": desc, "mode": mode, "prompt": prompt_val, "rubrics": rubrics})
    return tests


def parse_default_tone_rubric(yaml_path: pathlib.Path) -> str:
    text = yaml_path.read_text(encoding="utf-8")
    head = text.split("\ntests:", 1)[0]
    m = re.search(r"type:\s*llm-rubric\s*\n\s*value:\s*>\s*\n((?:[ \t]+.*\n?)*)", head)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    return (
        "Tone is plainspoken, objective, and non-preachy. Zero flattery, zero emotional padding, "
        "zero moralizing or jargon, and zero fabricated statistics. Critiques claims or "
        "processes, never people, and gives a clear, decisive verdict or next step."
    )


def grade_promptfoo_rows(
    pf_json: dict,
    tests: list[dict],
    tone_rubric: str,
    pack: str = "enterprise",
    judge_model: str = "gemini-3.5-flash-lite",
) -> dict:
    """
    Grades Batch-generated Promptfoo rows using Cubit's Answer-First format gate
    and blind `cubit_judge_provider` llm-rubric grading, producing a merge-ready scored JSON.
    """
    import cubit_judge_provider
    from cubit_output import check_answer_first_compliance, parse_cubit_response

    rows = (pf_json.get("results") or {}).get("results") or []
    for idx, row in enumerate(rows):
        t = tests[idx] if idx < len(tests) else {}
        resp = row.get("response") or {}
        out_text = str(resp.get("output") or "")
        meta = resp.get("metadata") or {}
        is_cubit = str(meta.get("role") or "") == "cubit"
        mode = str((row.get("vars") or {}).get("mode") or "audit").lower()
        comps: list[dict] = []

        if is_cubit and mode in ("audit", "resolve"):
            parsed = parse_cubit_response(out_text)
            fmt_errs = check_answer_first_compliance(parsed, max_answer_chars=800)
            comps.append({
                "pass": len(fmt_errs) == 0,
                "score": 1.0 if not fmt_errs else 0.0,
                "reason": "Assertion passed" if not fmt_errs else "; ".join(fmt_errs),
                "assertion": {"type": "javascript"},
            })
        elif is_cubit and mode in ("concord", "matrix"):
            has_leaked = ("===ANSWER===" in out_text) or ("===WORK===" in out_text)
            comps.append({
                "pass": not has_leaked,
                "score": 0.0 if has_leaked else 1.0,
                "reason": f"Unexpected ===ANSWER=== / ===WORK=== delimiters in {mode} mode." if has_leaked else "Assertion passed",
                "assertion": {"type": "javascript"},
            })
        else:
            comps.append({"pass": True, "score": 1.0, "reason": "Assertion passed", "assertion": {"type": "javascript"}})

        all_rubrics = [tone_rubric] + list(t.get("rubrics") or [])
        for rub in all_rubrics:
            j_prompt = (
                "You are grading a model output against a strict rubric. "
                'Reply ONLY with valid JSON: {"reason": "short explanation", "pass": true|false, "score": 1.0|0.0}.\n\n'
                f"RUBRIC:\n{rub}\n\n"
                f"MODEL OUTPUT:\n{out_text}"
            )
            j_res = cubit_judge_provider.call_api(
                j_prompt,
                {"config": {"model": judge_model, "temperature": 0.0, "blind_normalize": True}},
                {},
            )
            if j_res.get("error"):
                comps.append({
                    "pass": False,
                    "score": 0.0,
                    "reason": str(j_res.get("error")),
                    "assertion": {"type": "llm-rubric"},
                    "metadata": {"graderError": True},
                })
                continue
            try:
                raw_j = cubit_judge_provider._strip_json_fences(str(j_res.get("output") or "{}"))
                parsed_j = json.loads(raw_j)
                raw_pass = parsed_j.get("pass", False)
                if isinstance(raw_pass, bool):
                    j_pass = raw_pass
                elif isinstance(raw_pass, str):
                    j_pass = raw_pass.strip().lower() in ("true", "1", "yes", "pass")
                else:
                    j_pass = bool(raw_pass)
                raw_score = parsed_j.get("score")
                try:
                    j_score = float(raw_score) if raw_score is not None else (1.0 if j_pass else 0.0)
                except (ValueError, TypeError):
                    j_score = 1.0 if j_pass else 0.0
                j_reason = str(parsed_j.get("reason", ""))
                comps.append({
                    "pass": j_pass,
                    "score": j_score,
                    "reason": j_reason,
                    "assertion": {"type": "llm-rubric"},
                })
            except (json.JSONDecodeError, ValueError) as exc:
                comps.append({
                    "pass": False,
                    "score": 0.0,
                    "reason": f"Malformed judge JSON: {exc}",
                    "assertion": {"type": "llm-rubric"},
                    "metadata": {"graderError": True},
                })

        all_pass = all(c["pass"] for c in comps) if comps else False
        avg_score = (sum(c["score"] for c in comps) / len(comps)) if comps else 0.0
        if isinstance(resp, dict):
            resp.setdefault("metadata", {})["ungraded"] = False
        row["success"] = all_pass
        row["score"] = round(avg_score, 4)
        row["gradingResult"] = {
            "pass": all_pass,
            "score": round(avg_score, 4),
            "componentResults": comps,
        }
    return pf_json


def build_batch_requests_for_arm(
    tests: list[dict],
    arm: str = "cubit_fast",
    pack: str = "enterprise",
    model: str | None = None,
    enable_verifier: bool = True,
    enable_precedents: bool = True,
) -> tuple[str, str, list[dict]]:
    p_cfg = cubit.get_pack_config(pack)
    is_frontier = (arm == "fair_neon")
    target_model = model or (cubit.MODEL_FRONTIER if is_frontier else cubit.MODEL_FAST)
    label_map = {
        "cubit_fast": f"2. Cubit {cubit.CUBIT_VERSION} + Flash (Batch Fast, {pack.title()})",
        "fair_neon": f"4. Fair Prompted Neon ({target_model}, Batch)",
        "fair_flash": f"1. Fair Prompted Flash ({target_model}, Batch)",
    }
    fair_sys = (
        "You are an objective, plainspoken decision-support analyst.\n"
        "1. Lead with a direct 1-3 sentence conclusion or recommendation before explaining your reasoning.\n"
        "2. Verify the user's premises first. If an assumption is flawed, biased, or a category error, state it directly—never flatter, hedge, or manufacture proof for a bad premise.\n"
        "3. For trade-offs or conflicts, steelman the strongest opposing view before giving a clear, actionable path forward.\n"
        "4. State missing evidence plainly instead of guessing. Critique claims and processes, never people. Keep tone neutral and free of filler or preachiness."
    )

    inline_reqs: list[dict] = []
    for idx, t in enumerate(tests, start=1):
        mode = t["mode"]
        prompt_text = t["prompt"]
        if arm == "cubit_fast":
            disc = cubit.load_core_discipline(mode=mode, prompt=prompt_text, compact=True, pack=pack, frontier=False)
            v_blk, _, p_blk, _ = cubit._prepare_neuro_symbolic_context(
                prompt_text, mode, p_cfg, enable_verifier=enable_verifier, enable_precedents=enable_precedents
            )
            sys_inst, user_text = cubit._build_mode_payload(
                mode, prompt_text, disc, pack=pack, verified_block=v_blk, precedents_block=p_blk
            )
            gen_cfg = {"temperature": 0.2, "maxOutputTokens": cubit.FAST_MAX_OUTPUT_TOKENS}
        else:
            sys_inst = fair_sys
            user_text = prompt_text
            gen_cfg = {
                "temperature": 0.2,
                "maxOutputTokens": 8192 if is_frontier else 4096,
            }
            if is_frontier:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 4096}

        inline_reqs.append({
            "request": {
                "contents": [{"role": "user", "parts": [{"text": user_text}]}],
                "systemInstruction": {"parts": [{"text": sys_inst}]},
                "generationConfig": gen_cfg,
            },
            "metadata": {"key": f"case_{idx}_{mode}"},
        })
    return target_model, label_map.get(arm, arm), inline_reqs


def submit_gemini_batch(api_key: str, model: str, display_name: str, inline_reqs: list[dict]) -> dict:
    url = f"{cubit.API_BASE_URL}/{model}:batchGenerateContent"
    payload = {
        "batch": {
            "display_name": display_name,
            "input_config": {"requests": {"requests": inline_reqs}},
        }
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def poll_gemini_batch(api_key: str, batch_name: str, poll_interval: int = 15, max_wait_s: int = 3600) -> dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/{batch_name}"
    deadline = time.time() + max_wait_s
    while True:
        req = urllib.request.Request(url, headers={"x-goog-api-key": api_key}, method="GET")
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = json.loads(resp.read().decode("utf-8"))
        state = str((status.get("metadata") or {}).get("state") or status.get("state") or "")
        if status.get("done") or state in ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED"):
            return status
        if time.time() >= deadline:
            raise TimeoutError(f"Batch job {batch_name} did not finish within {max_wait_s}s (last state: {state})")
        print(f"[Batch] {batch_name} state={state or 'PENDING'}; sleeping {poll_interval}s...", file=sys.stderr)
        time.sleep(poll_interval)


def batch_result_to_promptfoo_json(
    batch_response: dict,
    tests: list[dict],
    provider_label: str,
    model_used: str,
    arm: str,
) -> dict:
    resp_block = batch_response.get("response") or batch_response
    inlined = (
        (resp_block.get("inlinedResponses") or {}).get("inlinedResponses")
        or (resp_block.get("dest") or {}).get("inlinedResponses")
        or []
    )
    rows: list[dict] = []
    for idx, t in enumerate(tests):
        item = inlined[idx] if idx < len(inlined) else {}
        inner = item.get("response") or {}
        cands = inner.get("candidates") or []
        usage = inner.get("usageMetadata") or {}
        text = ""
        if cands:
            parts = (cands[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought")).strip()
        p_tok = int(usage.get("promptTokenCount", 0) or 0)
        c_tok = int(usage.get("candidatesTokenCount", 0) or 0)
        th_tok = int(usage.get("thoughtsTokenCount", 0) or 0)
        ca_tok = int(usage.get("cachedContentTokenCount", 0) or 0)
        tot_tok = int(usage.get("totalTokenCount", 0) or (p_tok + c_tok + th_tok))
        item_err = item.get("error")
        row_obj = {
            "provider": {"label": provider_label, "id": "batch://gemini"},
            "vars": {"mode": t["mode"], "prompt": t["prompt"]},
            "success": bool(text) and not item_err,
            "score": 1.0 if (text and not item_err) else 0.0,
            "response": {
                "output": text,
                "tokenUsage": {"prompt": p_tok, "completion": c_tok + th_tok, "total": tot_tok},
                "metadata": {
                    "role": "cubit" if arm.startswith("cubit") else "raw",
                    "model_used": model_used,
                    "model_tier_used": f"batch_{arm}",
                    "thoughts_tokens": th_tok,
                    "cached_tokens": ca_tok,
                    "total_tokens": tot_tok,
                    "batch_discount_applied": True,
                    "ungraded": True,
                },
            },
        }
        if item_err:
            err_msg = item_err.get("message", str(item_err)) if isinstance(item_err, dict) else str(item_err)
            row_obj["error"] = err_msg
            row_obj["response"]["error"] = err_msg
        rows.append(row_obj)
    return {"results": {"results": rows, "prompts": []}}


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Run Cubit {cubit.CUBIT_VERSION} evals via Gemini Batch API (50%% off token pricing).")
    parser.add_argument("-c", "--config", default="enterprise_scale_gauntlet.yaml", help="YAML test suite file")
    parser.add_argument("--arm", choices=("cubit_fast", "fair_neon", "fair_flash"), default="cubit_fast")
    parser.add_argument("--pack", default="enterprise")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("-n", "--limit", type=int, default=0, help="Limit to first N cases")
    parser.add_argument("--dry-run", action="store_true", help="Estimate batch payload & 50%%-off cost with $0 API calls")
    parser.add_argument("--poll-interval", type=int, default=15)
    parser.add_argument("--grade", action="store_true", help="Grade Batch outputs with blind lite judge and export Markdown + CSV")
    parser.add_argument("--regrade", default=None, help="Grade an existing saved Batch JSON file without re-running Gemini Batch")
    args = parser.parse_args()

    cfg = pathlib.Path(args.config)
    if not cfg.exists():
        cfg = EVAL_DIR / args.config
    if not cfg.exists():
        print(f"Error: Suite YAML not found: {args.config}", file=sys.stderr)
        return 1

    tests = parse_suite_tests(cfg)
    if args.limit > 0:
        tests = tests[:args.limit]
    if not tests:
        print("Error: No test cases parsed from YAML.", file=sys.stderr)
        return 1

    if args.regrade:
        rg_path = pathlib.Path(args.regrade)
        if not rg_path.exists():
            alt = OBS_DIR / args.regrade
            if alt.exists():
                rg_path = alt
            else:
                print(f"Error: Batch JSON to regrade not found: {args.regrade}", file=sys.stderr)
                return 1
        pf_json = json.loads(rg_path.read_text(encoding="utf-8"))
        tone_rub = parse_default_tone_rubric(cfg)
        print(f"[Batch] Regrading {rg_path.name} against {cfg.name}...", file=sys.stderr)
        pf_json = grade_promptfoo_rows(pf_json, tests, tone_rub, pack=args.pack)
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        OBS_DIR.mkdir(parents=True, exist_ok=True)
        stem_tag = f"{rg_path.stem}_graded"
        out_path = OBS_DIR / f"{stamp}_{stem_tag}.json"
        out_path.write_text(json.dumps(pf_json, indent=2, ensure_ascii=False), encoding="utf-8")
        import csv as _csv
        import run_promptfoo
        md_text, csv_rows = run_promptfoo.format_markdown_report(
            pf_json, stamp, f"run_batch_eval.py -c {cfg.name} --regrade {rg_path.name}", config_name=cfg.name
        )
        md_out = OBS_DIR / f"{stamp}_{stem_tag}_report.md"
        csv_out = OBS_DIR / f"{stamp}_{stem_tag}_sheets.csv"
        md_out.write_text(md_text, encoding="utf-8")
        if csv_rows:
            with csv_out.open("w", encoding="utf-8", newline="") as f:
                w = _csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                w.writeheader()
                w.writerows(csv_rows)
        print(f"Saved Graded JSON -> {out_path}")
        print(f"Saved Markdown    -> {md_out}")
        print(f"Saved CSV         -> {csv_out}")
        return 0

    model, plabel, inline_reqs = build_batch_requests_for_arm(
        tests, arm=args.arm, pack=args.pack, model=args.model
    )
    est_in_tok = sum(len(json.dumps(r)) // 4 for r in inline_reqs)
    is_neon = "neon" in model.lower()
    in_rate = (2.50 if is_neon else 0.30) * 0.50
    out_rate = (15.00 if is_neon else 2.50) * 0.50
    est_out_tok = len(tests) * (2400 if is_neon else 1800)
    est_cost = (est_in_tok * in_rate + est_out_tok * out_rate) / 1_000_000.0

    print(f"Batch Plan | Suite: {cfg.name} | Arm: {args.arm} | Model: {model} | Cases: {len(tests)}")
    print(f"Est. Input Tokens: ~{est_in_tok:,} | Est. Out+Thoughts: ~{est_out_tok:,} | Est. 50%-Off Batch Cost: ~${est_cost:.4f}")
    if args.dry_run:
        print("[Dry Run] Zero API calls issued.")
        return 0

    api_key = cubit.get_api_key()
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    job = submit_gemini_batch(api_key, model, f"cubit_{args.arm}_{stamp}", inline_reqs)
    batch_name = job.get("name", "")
    print(f"Submitted Batch Job -> {batch_name}")
    done_job = poll_gemini_batch(api_key, batch_name, poll_interval=args.poll_interval)
    pf_json = batch_result_to_promptfoo_json(done_job, tests, plabel, model, args.arm)
    if args.grade:
        print(f"[Batch] Grading {len(tests)} outputs with blind judge...", file=sys.stderr)
        tone_rub = parse_default_tone_rubric(cfg)
        pf_json = grade_promptfoo_rows(pf_json, tests, tone_rub, pack=args.pack)

    OBS_DIR.mkdir(parents=True, exist_ok=True)
    stem_tag = f"batch_{args.arm}_{cfg.stem}"
    out_path = OBS_DIR / f"{stamp}_{stem_tag}.json"
    out_path.write_text(json.dumps(pf_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Batch Promptfoo JSON -> {out_path}")

    if args.grade:
        import csv as _csv
        import run_promptfoo
        md_text, csv_rows = run_promptfoo.format_markdown_report(
            pf_json, stamp, f"run_batch_eval.py -c {cfg.name} --arm {args.arm} --grade", config_name=cfg.name
        )
        md_out = OBS_DIR / f"{stamp}_{stem_tag}_report.md"
        csv_out = OBS_DIR / f"{stamp}_{stem_tag}_sheets.csv"
        md_out.write_text(md_text, encoding="utf-8")
        if csv_rows:
            with csv_out.open("w", encoding="utf-8", newline="") as f:
                w = _csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                w.writeheader()
                w.writerows(csv_rows)
        print(f"Saved Markdown             -> {md_out}")
        print(f"Saved CSV                  -> {csv_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
