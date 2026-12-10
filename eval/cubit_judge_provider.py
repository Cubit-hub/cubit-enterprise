"""
Custom Promptfoo Python grading provider for Cubit v1.0.0-alpha.
Routes llm-rubric grading through Cubit's retry/cooldown/pacing engine, applies
blind output normalization so the judge cannot identify Cubit vs. Baseline,
enforces `responseMimeType: application/json` when grading JSON rubrics, and
strips stray Markdown code fences to eliminate malformed-JSON GRADER_ERRORs.
"""

import json
import pathlib
import re
import sys

EVAL_DIR = pathlib.Path(__file__).resolve().parent
APP_DIR = EVAL_DIR.parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import Cubit as cubit
from cubit_output import normalize_for_blind_judge


def _as_bool(val, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    return default


def _strip_json_fences(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*\n?", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\n?```\s*$", "", s)
    s = s.strip()
    if not s:
        return s
    try:
        json.loads(s)
        return s
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        pos = 0
        while True:
            idx = s.find("{", pos)
            if idx == -1:
                break
            try:
                obj, end = decoder.raw_decode(s, idx)
                if isinstance(obj, dict):
                    return s[idx:end].strip()
            except json.JSONDecodeError:
                pass
            pos = idx + 1
    return s


def call_api(prompt: str, options: dict, context: dict) -> dict:
    try:
        config = (options or {}).get("config", {})
        model = config.get("model") or cubit.MODEL_FRONTIER
        temperature = float(config.get("temperature", 0.0))
        allow_fallback = _as_bool(config.get("allow_fallback"), default=True)
        blind_normalize = _as_bool(config.get("blind_normalize"), default=True)
        max_output_tokens = int(config.get("max_output_tokens", 2048))
        thinking_budget = config.get("thinking_budget", 0)
        api_key = cubit.get_api_key()

        prompt_to_grade = normalize_for_blind_judge(prompt) if blind_normalize else prompt
        wants_json = ("json" in (prompt_to_grade or "").lower()) or ('"pass"' in (prompt_to_grade or ""))

        res = cubit.generate_content_detailed(
            api_key=api_key,
            model=model,
            user_text=prompt_to_grade,
            temperature=temperature,
            timeout=90,
            allow_fallback=allow_fallback,
            max_attempts_per_model=2,
            max_output_tokens=max_output_tokens,
            thinking_budget=thinking_budget,
            response_mime_type=("application/json" if wants_json else None),
        )
        out_text = _strip_json_fences(res.text) if wants_json else res.text
        if not (out_text or "").strip():
            return {
                "error": "[cubit_judge_provider] Empty judge response",
                "metadata": {"graderError": True, "judge_model_used": res.model_used},
            }
        return {
            "output": out_text,
            "tokenUsage": {
                "prompt": res.usage.get("prompt", 0),
                "completion": res.usage.get("completion", 0) + res.usage.get("thoughts", 0),
                "total": res.usage.get("total", 0),
            },
            "metadata": {
                "judge_model_used": res.model_used,
                "judge_fallback": res.fallback_triggered,
                "blind_normalized": blind_normalize,
            },
        }
    except Exception as exc:
        return {
            "error": f"[cubit_judge_provider] {exc}",
            "metadata": {"graderError": True},
        }
