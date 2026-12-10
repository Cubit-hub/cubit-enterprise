"""
Promptfoo Python provider bridge for Cubit v1.0.0-alpha.
Supports pluggable secular packs ("enterprise" | "builder"), explicit `tier`
("fast" | "hybrid" | "specialist" | "frontier"), `max_output_tokens`, `thinking_budget`,
exact REST `thoughts_tokens` + `sub_calls` telemetry, and Answer-First/verifier metadata.
"""

import pathlib
import sys
import time

EVAL_DIR = pathlib.Path(__file__).resolve().parent
APP_DIR = EVAL_DIR.parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import Cubit as cubit
from cubit_output import parse_cubit_response


def _as_bool(val, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    return default


def call_api(prompt: str, options: dict, context: dict) -> dict:
    try:
        config = (options or {}).get("config", {})
        test_vars = (context or {}).get("vars", {})

        role = str(config.get("role") or "cubit").lower().strip()
        model_override = test_vars.get("model") or config.get("model")
        fast_model_override = test_vars.get("fast_model") or config.get("fast_model")
        frontier_model_override = test_vars.get("frontier_model") or config.get("frontier_model")
        allow_fallback = _as_bool(config.get("allow_fallback"), default=True)
        temperature = float(config.get("temperature", 0.2))
        compact = _as_bool(config.get("compact"), default=True)
        pack = test_vars.get("pack") or config.get("pack") or "enterprise"
        max_output_tokens = config.get("max_output_tokens")
        thinking_budget = config.get("thinking_budget")

        raw_tier = test_vars.get("tier") or config.get("tier")
        force_frontier = _as_bool(
            test_vars.get("frontier") if "frontier" in test_vars else config.get("frontier"),
            default=False,
        )
        if raw_tier:
            tier = str(raw_tier).lower().strip()
        else:
            tier = "frontier" if force_frontier else "hybrid"

        deep = _as_bool(
            test_vars.get("deep") if "deep" in test_vars else config.get("deep"),
            default=False,
        )
        enable_verifier = _as_bool(
            test_vars.get("enable_verifier") if "enable_verifier" in test_vars else config.get("enable_verifier"),
            default=True,
        )
        enable_precedents = _as_bool(
            test_vars.get("enable_precedents") if "enable_precedents" in test_vars else config.get("enable_precedents"),
            default=True,
        )
        enable_prose_math = _as_bool(
            test_vars.get("enable_prose_math") if "enable_prose_math" in test_vars else config.get("enable_prose_math"),
            default=True,
        )

        api_key = cubit.get_api_key()

        if role in ("raw", "baseline"):
            sys_prompt = config.get("system_prompt")
            tier_label = "fair_prompted_baseline" if sys_prompt else "raw_baseline"
            t0 = time.perf_counter()
            raw_model = model_override or cubit.MODEL_FRONTIER
            raw_is_frontier = (raw_model == cubit.MODEL_FRONTIER) or any(
                k in raw_model.lower() for k in ("neon", "pro", "ultra")
            )
            raw_timeout = cubit.FRONTIER_TIMEOUT_SECONDS if raw_is_frontier else cubit.FAST_TIMEOUT_SECONDS
            gen = cubit.generate_content_detailed(
                api_key=api_key,
                model=raw_model,
                user_text=prompt,
                system_instruction=sys_prompt,
                temperature=temperature,
                timeout=raw_timeout,
                allow_fallback=allow_fallback,
                fallback_models=(cubit.MODEL_FRONTIER_FALLBACKS if raw_is_frontier else cubit.MODEL_FAST_FALLBACKS),
                max_attempts_per_model=1,
                max_output_tokens=max_output_tokens,
                thinking_budget=thinking_budget,
            )
            lat_ms = int(round((time.perf_counter() - t0) * 1000))
            p_tok = gen.usage.get("prompt", 0)
            c_tok = gen.usage.get("completion", 0)
            th_tok = gen.usage.get("thoughts", 0)
            ca_tok = gen.usage.get("cached", 0)
            total_tok = gen.usage.get("total", 0) or (p_tok + c_tok + th_tok)
            return {
                "output": gen.text,
                "tokenUsage": {
                    "prompt": p_tok,
                    "completion": c_tok + th_tok,
                    "total": total_tok,
                },
                "metadata": {
                    "role": "raw",
                    "model_used": gen.model_used,
                    "model_tier_used": tier_label,
                    "latency_ms": lat_ms,
                    "thoughts_tokens": th_tok,
                    "cached_tokens": ca_tok,
                    "total_tokens": total_tok,
                    "fallback_triggered": gen.fallback_triggered,
                    "sub_calls": [{
                        "step": tier_label,
                        "model": gen.model_used,
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "thoughts_tokens": th_tok,
                        "cached_tokens": ca_tok,
                        "total_tokens": total_tok,
                        "latency_ms": lat_ms,
                    }],
                },
            }

        requested_mode = str(test_vars.get("mode") or config.get("mode") or "auto").lower().strip()
        return_part = str(test_vars.get("return_part") or config.get("return_part") or "full").lower().strip()

        if requested_mode in cubit.VALID_MODES:
            mode = requested_mode
        else:
            h_route = cubit.heuristic_route(prompt)
            mode = h_route if h_route else cubit.classify_with_model(api_key, prompt)

        res = cubit.run_cubit_routed(
            api_key=api_key,
            mode=mode,
            prompt=prompt,
            compact=compact,
            tier=tier,
            force_frontier=force_frontier,
            deep=deep,
            model_override=model_override,
            fast_model_override=fast_model_override,
            frontier_model_override=frontier_model_override,
            allow_fallback=allow_fallback,
            pack=pack,
            max_output_tokens=max_output_tokens,
            thinking_budget=thinking_budget,
            enable_verifier=enable_verifier,
            enable_precedents=enable_precedents,
            enable_prose_math=enable_prose_math,
        )

        th_tok = res.usage.get("thoughts", 0)
        token_usage = {
            "prompt": res.usage.get("prompt", 0),
            "completion": res.usage.get("completion", 0) + th_tok,
            "total": res.total_tokens,
        }

        output_text = res.text
        compliant_format = True
        if mode in ("audit", "resolve"):
            parsed = parse_cubit_response(res.text)
            compliant_format = parsed.compliant_format
            if return_part == "answer":
                output_text = parsed.answer
            elif return_part == "work":
                output_text = parsed.work

        return {
            "output": output_text,
            "tokenUsage": token_usage,
            "metadata": {
                "role": "cubit",
                "version": cubit.CUBIT_VERSION,
                "pack": res.pack_used,
                "mode": mode,
                "configured_tier": tier,
                "model_used": res.model_used,
                "model_tier_used": res.model_tier_used,
                "latency_ms": res.latency_ms,
                "thoughts_tokens": th_tok,
                "cached_tokens": res.cached_tokens,
                "frontier_budget_capped": res.frontier_budget_capped,
                "verifier_checks": res.verifier_checks,
                "verifier_checks_count": len(res.verifier_checks),
                "precedents_used": res.precedents_used,
                "verifier_post_issues": res.verifier_post_issues,
                "total_tokens": res.total_tokens,
                "complexity_score": res.complexity_score,
                "matched_tier2_count": res.matched_tier2_count,
                "repaired": res.repair_attempted,
                "repair_attempted": res.repair_attempted,
                "escalated": res.escalated,
                "deep_pass": res.deep_pass,
                "fallback_triggered": res.fallback_triggered,
                "sub_calls": res.sub_calls,
                "compact_budget": compact,
                "compliant_format": compliant_format,
                "format_pass": len(res.format_issues) == 0,
                "format_issues": res.format_issues,
                "compliance_issues": res.compliance_issues,
            },
        }
    except Exception as exc:
        return {"error": f"[cubit_provider] {exc}"}
