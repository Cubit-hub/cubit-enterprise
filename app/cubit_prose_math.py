"""
Cubit v1.0.0-alpha Entity-Bound Prose Math Pipeline (LLM-Extract -> Safe Python Compute -> Synthesis).

Replaces unscoped document-wide prose regexes with a bounded, entity-isolated workflow:
  1. Zero-cost gate (`has_quantitative_prose_signals`): strips structured tables first and
     skips extraction ($0 API cost, 0ms latency) unless unstructured prose has >= 2 quantitative/date signals.
  2. Entity-bound JSON extractor (`extract_prose_calculations`): single low-cost Flash call
     (`temperature=0.0`, `thinking_budget=0`, `response_mime_type="application/json"`) emitting
     entity-scoped calculation specs with verbatim source quotes.
  3. Safe deterministic evaluator (`evaluate_prose_calculations`): resolves `inputs` strictly at
     the AST `ast.Name` node level (never naive string `.replace()`, never Python `eval()`),
     delegates arithmetic to `cubit_verifier.safe_eval_math`, and supports whitelisted calendar
     date helpers (`date_diff_days`, `date_add_days`).

Zero third-party dependencies (Python stdlib only).
"""

import ast
import csv
import datetime
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from cubit_output import CUBIT_VERSION as PROSE_MATH_VERSION
import cubit_verifier as cv

MAX_PROSE_CALCS = 10
MAX_PROSE_EXTRACTOR_CHARS = 50_000
_MAX_FORMULA_LEN = 200
_MAX_AST_DEPTH = 40
_MAX_DATE_OFFSET_DAYS = 36500  # ~100 years safety bound

_SAFE_MATH_FUNCS = frozenset({"abs", "round", "min", "max", "sqrt", "ceil", "floor"})
_SAFE_DATE_FUNCS = frozenset({"date_diff_days", "date_add_days"})
_STRIPPED_FENCE_LANGS = frozenset({
    "csv", "tsv", "json", "xml", "html", "sql", "yaml", "yml",
    "python", "py", "js", "javascript", "ts", "typescript", "sh", "bash", "powershell",
})
_BIN_OP_SYMBOLS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
}
_UNARY_OP_SYMBOLS = {
    ast.UAdd: "+",
    ast.USub: "-",
}

_FENCED_CODE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", flags=re.DOTALL)
_MD_SEP_CELL_RE = re.compile(r"^:?-{1,}:?$")
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", flags=re.IGNORECASE | re.DOTALL)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Quantitative & calendar-date prose signals (evaluated only AFTER stripping structured tables)
_PROSE_QUANT_SIGNAL_RE = re.compile(
    r"(?:"
    r"[\$\u20ac\u00a3\u00a5]\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kKmMbB])\b)?"
    r"|\b\d+(?:\.\d+)?\s*%"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{4}\b"
    r"|\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:/\s*(?:hr|hour|day|wk|week|mo|month|yr|year|unit|seat|user)\b|per\s+(?:hour|day|week|month|year|unit|seat|user)\b)"
    r"|\b\d+(?:,\d{3})*(?:\.\d+)?[-\s]+(?:days?|weeks?|months?|years?|hours?|hrs?|minutes?|mins?|variants?|arms?|staff|engineers?|nurses?|agents?|reps?|units?|seats?|tickets?|orders?)\b"
    r"|\bp\s*(?:=|<|<=)\s*0?\.\d+\b"
    r"|\bnet\s*[-\s]?\d{1,3}\b"
    r"|\b24\s*/\s*7\b"
    r")",
    flags=re.IGNORECASE,
)

PROSE_EXTRACTOR_SYSTEM_PROMPT = (
    "You are a strict financial and operational calculation extractor.\n"
    "Read ONLY unstructured prose in the user text (ignore CSV, TSV, and Markdown tables).\n"
    "Extract up to 10 self-contained quantitative or calendar-date checks stated in the prose.\n"
    "CRITICAL ENTITY ISOLATION RULE:\n"
    "- Every calculation MUST belong to ONE exact entity/division/contract/party.\n"
    "- NEVER combine numbers from two different divisions, products, companies, or scenarios.\n"
    "- Only emit a calculation when all required numbers or dates appear together for that exact entity.\n"
    "Return ONLY a JSON array of objects with these exact keys:\n"
    '  "entity": string (exact subject/division/party),\n'
    '  "metric": string (plain-English metric name, e.g. "GM-Adjusted CAC Payback", "Contract Notice Deadline"),\n'
    '  "inputs": object mapping short variable names to finite numbers or ISO date strings ("YYYY-MM-DD"),\n'
    '  "formula": string using ONLY variable names from inputs, arithmetic operators (+ - * / // % **), '
    'safe math functions (abs, round, min, max, sqrt, ceil, floor), OR whitelisted calendar helpers '
    'date_diff_days(start_iso, end_iso) and date_add_days(iso_date, days_int),\n'
    '  "claimed_value": optional number or ISO date string stated in the prose (null if no result is claimed; '
    'must use the same units as formula),\n'
    '  "source_quote": short verbatim snippet (<= 120 chars) from the prose proving the inputs belong together.\n'
    "If there are no verifiable prose calculations, return []."
)


@dataclass
class ProseMathExtractionResult:
    specs: list[dict] = field(default_factory=list)
    generation_result: Any = None
    skipped: bool = False
    error: str = ""


def _strip_structured_tables(text: str) -> str:
    """
    Strips structured table/code fenced blocks, Markdown pipe tables, and bare CSV/TSV/semicolon
    table blocks while preserving plain fenced prose memos (e.g. ``` / ```text / ```markdown).
    """
    if not text:
        return ""

    def _replace_fence(m: re.Match) -> str:
        lang = (m.group(1) or "").strip().lower()
        body = m.group(2) or ""
        if lang in _STRIPPED_FENCE_LANGS:
            return "\n"
        # Unlabeled/text fence: keep prose memos intact so quantitative prose inside ```...``` is still verified!
        return "\n" + body + "\n"

    cleaned = _FENCED_CODE_RE.sub(_replace_fence, text)
    lines = cleaned.splitlines()
    kept: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i].strip()
        # 1. Markdown pipe table (header row + separator row + body rows)
        if "|" in ln and i + 1 < n and "|" in lines[i + 1]:
            sep_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            if len(sep_cells) >= 2 and all(_MD_SEP_CELL_RE.match(c) for c in sep_cells if c):
                i += 2
                while i < n and "|" in lines[i]:
                    i += 1
                continue

        # 2. Bare CSV / TSV / semicolon table (>= 3 contiguous lines with identical col count >= 2)
        delim = None
        if ln and "|" not in ln:
            if "\t" in ln:
                delim = "\t"
            elif ";" in ln and "," not in ln:
                delim = ";"
            elif "," in ln:
                delim = ","
        if delim is not None:
            try:
                first_row = next(csv.reader([ln], delimiter=delim))
            except csv.Error:
                first_row = []
            col_n = len(first_row)
            hdr_clean = col_n >= 2 and not any(len(c.strip()) > 45 for c in first_row) and not ln.endswith((".", "?", "!"))
            if hdr_clean:
                block_lines = [ln]
                j = i + 1
                while j < n:
                    nxt = lines[j].strip()
                    if not nxt or "|" in nxt or delim not in nxt:
                        break
                    try:
                        r_parsed = next(csv.reader([nxt], delimiter=delim))
                    except csv.Error:
                        break
                    if len(r_parsed) != col_n:
                        break
                    block_lines.append(nxt)
                    j += 1
                if len(block_lines) >= 3:
                    parsed = [[c.strip() for c in r] for r in csv.reader(block_lines, delimiter=delim)]
                    if col_n == 2:
                        num_rows = sum(1 for r in parsed[1:] if cv.parse_scaled_number(r[1]) is not None)
                    else:
                        num_rows = sum(1 for r in parsed[1:] if any(cv.parse_scaled_number(cell) is not None for cell in r[1:]))
                    if num_rows >= 2:
                        i = j
                        continue

        kept.append(lines[i])
        i += 1
    return "\n".join(kept)


def has_quantitative_prose_signals(text: str) -> bool:
    """
    Zero-cost pre-filter ($0, ~0ms): strips structured tables first, then checks if remaining
    unstructured prose contains at least 2 quantitative or calendar-date signals.
    """
    if not text or not text.strip():
        return False
    prose_only = _strip_structured_tables(text)
    if not prose_only.strip():
        return False
    count = 0
    for _ in _PROSE_QUANT_SIGNAL_RE.finditer(prose_only):
        count += 1
        if count >= 2:
            return True
    return False


def _parse_iso_date_strict(val: Any) -> datetime.date:
    if not isinstance(val, str):
        raise ValueError("Date argument must be an ISO YYYY-MM-DD string.")
    s = val.strip()
    if not _ISO_DATE_RE.match(s):
        raise ValueError(f"Invalid ISO date format: {s!r}")
    return datetime.date.fromisoformat(s)


def _eval_numeric_ast(node: ast.AST, inputs: dict[str, Any], depth: int = 0) -> float:
    """
    Safely evaluates a validated AST numeric expression directly using `cubit_verifier`'s
    whitelisted operators, functions, and safety bounds (zero `eval()`, no 200-char expanded-string
    overflow on valid multi-term formulas). Variable lookup occurs strictly at `ast.Name` nodes.
    """
    if depth > _MAX_AST_DEPTH:
        raise ValueError("Expression nesting exceeds safety bound.")
    if isinstance(node, ast.Expression):
        return _eval_numeric_ast(node.body, inputs, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("Non-finite numeric constant.")
            return val
        raise ValueError(f"Unsupported constant type in numeric expression: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        var_name = node.id
        if var_name not in inputs:
            raise ValueError(f"Unknown variable: {var_name}")
        raw_val = inputs[var_name]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(f"Variable '{var_name}' is not a numeric value.")
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"Variable '{var_name}' is non-finite.")
        return val
    if isinstance(node, ast.UnaryOp) and type(node.op) in cv._UNARY_OPS:
        val = float(cv._UNARY_OPS[type(node.op)](_eval_numeric_ast(node.operand, inputs, depth + 1)))
        if not math.isfinite(val):
            raise ValueError("Non-finite unary calculation result.")
        return val
    if isinstance(node, ast.BinOp) and type(node.op) in cv._BIN_OPS:
        left = _eval_numeric_ast(node.left, inputs, depth + 1)
        right = _eval_numeric_ast(node.right, inputs, depth + 1)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 20 or abs(left) > 1e9:
                raise ValueError("Exponent or base exceeds safety bound.")
            if left < 0 and not right.is_integer():
                raise ValueError("Negative base with non-integer exponent produces complex result.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero.")
        try:
            raw_res = cv._BIN_OPS[type(node.op)](left, right)
        except OverflowError as exc:
            raise ValueError("Arithmetic overflow.") from exc
        if isinstance(raw_res, complex):
            raise ValueError("Complex numeric results are not supported.")
        res_f = float(raw_res)
        if not math.isfinite(res_f):
            raise ValueError("Non-finite intermediate calculation result.")
        return res_f
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.keywords:
            raise ValueError("Keyword arguments are not permitted in prose formulas.")
        fname = node.func.id
        if fname == "date_diff_days":
            if len(node.args) != 2:
                raise ValueError("date_diff_days() requires exactly 2 positional arguments.")
            start_d = _resolve_date_ast(node.args[0], inputs, depth + 1)
            end_d = _resolve_date_ast(node.args[1], inputs, depth + 1)
            return float((end_d - start_d).days)
        if fname in _SAFE_MATH_FUNCS and fname in cv._SAFE_FUNCS:
            arg_vals = [_eval_numeric_ast(a, inputs, depth + 1) for a in node.args]
            if fname == "round" and len(arg_vals) == 2:
                res_f = float(round(arg_vals[0], int(arg_vals[1])))
            elif fname == "sqrt" and (len(arg_vals) != 1 or arg_vals[0] < 0):
                raise ValueError("sqrt() requires a single non-negative argument.")
            else:
                res_f = float(cv._SAFE_FUNCS[fname](*arg_vals))
            if not math.isfinite(res_f):
                raise ValueError("Non-finite function result.")
            return res_f
        raise ValueError(f"Disallowed function call: {fname}")
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _resolve_date_ast(node: ast.AST, inputs: dict[str, Any], depth: int = 0) -> datetime.date:
    """Resolves a date argument strictly from an ISO constant, an `inputs` ast.Name, or nested `date_add_days`."""
    if depth > _MAX_AST_DEPTH:
        raise ValueError("Expression nesting exceeds safety bound.")
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _parse_iso_date_strict(node.value)
    if isinstance(node, ast.Name):
        if node.id not in inputs:
            raise ValueError(f"Unknown date variable: {node.id}")
        return _parse_iso_date_strict(inputs[node.id])
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "date_add_days":
        if node.keywords or len(node.args) != 2:
            raise ValueError("date_add_days() requires exactly 2 positional arguments.")
        base_date = _resolve_date_ast(node.args[0], inputs, depth + 1)
        offset_f = _eval_numeric_ast(node.args[1], inputs, depth + 1)
        if not math.isfinite(offset_f) or abs(offset_f - round(offset_f)) > 1e-9:
            raise ValueError("date_add_days() days offset must be an integer.")
        days_int = int(round(offset_f))
        if abs(days_int) > _MAX_DATE_OFFSET_DAYS:
            raise ValueError("date_add_days() days offset exceeds safety bound.")
        return base_date + datetime.timedelta(days=days_int)
    raise ValueError(f"Unsupported date expression node: {type(node).__name__}")


def _ast_to_safe_numeric_expr(node: ast.AST, inputs: dict[str, Any], depth: int = 0) -> str:
    """
    Converts a validated AST numeric expression into a pure-numeric string for
    `cubit_verifier.safe_eval_math`, resolving `ast.Name` strictly from `inputs`
    and executing whitelisted `date_diff_days(...)` helpers deterministically.
    """
    if depth > _MAX_AST_DEPTH:
        raise ValueError("Expression nesting exceeds safety bound.")
    if isinstance(node, ast.Expression):
        return _ast_to_safe_numeric_expr(node.body, inputs, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("Non-finite numeric constant.")
            return repr(val)
        raise ValueError(f"Unsupported constant type in numeric expression: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        var_name = node.id
        if var_name not in inputs:
            raise ValueError(f"Unknown variable: {var_name}")
        raw_val = inputs[var_name]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(f"Variable '{var_name}' is not a numeric value.")
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"Variable '{var_name}' is non-finite.")
        return f"({repr(val)})"
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OP_SYMBOLS:
        sym = _UNARY_OP_SYMBOLS[type(node.op)]
        sub = _ast_to_safe_numeric_expr(node.operand, inputs, depth + 1)
        return f"({sym}{sub})"
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OP_SYMBOLS:
        sym = _BIN_OP_SYMBOLS[type(node.op)]
        left = _ast_to_safe_numeric_expr(node.left, inputs, depth + 1)
        right = _ast_to_safe_numeric_expr(node.right, inputs, depth + 1)
        return f"({left} {sym} {right})"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.keywords:
            raise ValueError("Keyword arguments are not permitted in prose formulas.")
        fname = node.func.id
        if fname == "date_diff_days":
            if len(node.args) != 2:
                raise ValueError("date_diff_days() requires exactly 2 positional arguments.")
            start_d = _resolve_date_ast(node.args[0], inputs, depth + 1)
            end_d = _resolve_date_ast(node.args[1], inputs, depth + 1)
            diff_days = (end_d - start_d).days
            return f"({diff_days})"
        if fname in _SAFE_MATH_FUNCS:
            arg_exprs = [_ast_to_safe_numeric_expr(a, inputs, depth + 1) for a in node.args]
            return f"{fname}({', '.join(arg_exprs)})"
        raise ValueError(f"Disallowed function call: {fname}")
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _evaluate_formula(formula: str, inputs: dict[str, Any]) -> float | str:
    """
    Safely evaluates a prose calculation formula against `inputs`.
    Returns a finite float (for arithmetic / `date_diff_days`) or an ISO date string
    (for top-level `date_add_days`).
    """
    if not isinstance(formula, str):
        raise ValueError("Formula must be a string.")
    expr = formula.strip()
    if not expr or len(expr) > _MAX_FORMULA_LEN:
        raise ValueError("Formula empty or exceeds 200-char safety bound.")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"Invalid formula syntax: {exc}") from exc

    body = tree.body
    if isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id == "date_add_days":
        return _resolve_date_ast(body, inputs, depth=1).isoformat()

    return _eval_numeric_ast(tree, inputs, depth=0)


def _strip_json_fences(raw: str) -> str:
    s = (raw or "").strip()
    m = _JSON_FENCE_RE.match(s)
    if m:
        return m.group(1).strip()
    return s


def _normalize_inputs(raw_inputs: Any, formula: str = "") -> dict[str, Any] | None:
    if not isinstance(raw_inputs, dict):
        return None
    cleaned: dict[str, Any] = {}
    for k, v in raw_inputs.items():
        if not isinstance(k, str) or not k.isidentifier():
            return None
        if isinstance(v, bool):
            return None
        if isinstance(v, (int, float)):
            fv = float(v)
            if not math.isfinite(fv):
                return None
            cleaned[k] = fv
        elif isinstance(v, str):
            sv = v.strip()
            if _ISO_DATE_RE.match(sv):
                cleaned[k] = sv
            else:
                is_pct_str = sv.endswith("%")
                parsed_n = cv.parse_scaled_number(sv)
                if parsed_n is None:
                    return None
                # Convert string percentages like "75%" to decimal ratio 0.75 unless the formula already divides by 100
                if is_pct_str and not re.search(rf"\b{re.escape(k)}\s*/\s*100(?:\.0*)?\b", formula or ""):
                    parsed_n = parsed_n / 100.0
                cleaned[k] = parsed_n
        else:
            return None
    return cleaned


def _parse_claimed_value(raw_claimed: Any, expect_date: bool) -> float | str | None:
    if raw_claimed is None:
        return None
    if isinstance(raw_claimed, bool):
        return None
    if expect_date:
        if isinstance(raw_claimed, str):
            sv = raw_claimed.strip()
            if _ISO_DATE_RE.match(sv):
                try:
                    return datetime.date.fromisoformat(sv).isoformat()
                except ValueError:
                    return None
            parsed_d = cv._parse_calendar_date(sv)
            return parsed_d.isoformat() if parsed_d is not None else None
        return None
    if isinstance(raw_claimed, (int, float)):
        fv = float(raw_claimed)
        return fv if math.isfinite(fv) else None
    if isinstance(raw_claimed, str):
        return cv.parse_scaled_number(raw_claimed)
    return None


def _fmt_number(val: float) -> str:
    if abs(val - round(val)) < 1e-9 and abs(val) < 1e12:
        return f"{int(round(val)):,}"
    if abs(val) >= 100:
        return f"{val:,.2f}"
    if abs(val) >= 1:
        return f"{val:.4g}"
    return f"{val:.4f}"


def evaluate_prose_calculations(
    specs: list[dict] | Any,
    max_items: int = MAX_PROSE_CALCS,
) -> list[cv.VerificationCheck]:
    """
    Deterministically evaluates extracted prose calculation specs via AST validation,
    `cubit_verifier.safe_eval_math`, and whitelisted `datetime.date` helpers.

    Gracefully skips malformed specs, unknown variables, division by zero, or unsafe
    expressions without crashing. Caps output to `max_items` high-signal entries
    (prioritizing discrepancies first).
    """
    if not isinstance(specs, list):
        return []

    evaluated: list[cv.VerificationCheck] = []
    seen_keys: set[tuple[str, str, str]] = set()

    for spec in specs:
        if not isinstance(spec, dict):
            continue
        entity = str(spec.get("entity") or "").strip()
        metric = str(spec.get("metric") or "").strip()
        formula = spec.get("formula")
        source_quote = str(spec.get("source_quote") or "").strip()
        if len(source_quote) > 120:
            source_quote = source_quote[:117].rstrip() + "..."
        if not entity or not metric or not isinstance(formula, str) or not formula.strip():
            continue

        inputs = _normalize_inputs(spec.get("inputs"), formula=formula)
        if inputs is None:
            continue

        try:
            computed = _evaluate_formula(formula, inputs)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError, KeyError):
            continue

        dedup_key = (entity.lower(), metric.lower(), formula.strip())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        is_date_result = isinstance(computed, str)
        raw_claimed = spec.get("claimed_value")
        raw_claimed_is_pct = isinstance(raw_claimed, str) and "%" in raw_claimed
        claimed = _parse_claimed_value(raw_claimed, expect_date=is_date_result)
        has_discrepancy = False
        delta: float | int | None = None

        if claimed is not None:
            if is_date_result and isinstance(claimed, str):
                d_comp = datetime.date.fromisoformat(computed)
                d_claim = datetime.date.fromisoformat(claimed)
                delta = (d_comp - d_claim).days
                has_discrepancy = (d_comp != d_claim)
            elif not is_date_result and isinstance(computed, (int, float)) and isinstance(claimed, (int, float)):
                comp_cmp = float(computed)
                claim_cmp = float(claimed)
                # Harmonize ratio-vs-percentage scale (e.g. computed 0.3333 vs claimed "33.3%")
                if raw_claimed_is_pct and 0.0 < abs(comp_cmp) <= 1.0 and abs(claim_cmp) > 1.0:
                    comp_cmp = comp_cmp * 100.0
                    computed = comp_cmp
                tol = max(0.01, abs(comp_cmp) * 0.015)
                delta = round(comp_cmp - claim_cmp, 4)
                has_discrepancy = abs(comp_cmp - claim_cmp) > tol

        comp_display = computed if is_date_result else _fmt_number(float(computed))
        if has_discrepancy:
            claim_display = claimed if is_date_result else _fmt_number(float(claimed))
            verdict_part = f"DISCREPANCY: computed {comp_display}, NOT stated {claim_display}"
        elif claimed is not None:
            claim_display = claimed if is_date_result else _fmt_number(float(claimed))
            verdict_part = f"computed {comp_display} (consistent with stated {claim_display})"
        else:
            verdict_part = f"computed {comp_display}"

        quote_part = f' | source: "{source_quote}"' if source_quote else ""
        summary = f"{entity} — {metric}: `{formula.strip()}` = {comp_display} ({verdict_part}){quote_part}"

        computed_stored: float | str = computed if is_date_result else round(float(computed), 6)
        evaluated.append(
            cv.VerificationCheck(
                category="PROSE_CALC",
                summary=summary,
                details={
                    "entity": entity,
                    "metric": metric,
                    "inputs": inputs,
                    "formula": formula.strip(),
                    "computed_value": computed_stored,
                    "claimed_value": claimed,
                    "has_discrepancy": has_discrepancy,
                    "delta": delta,
                    "source_quote": source_quote,
                },
            )
        )

    cap = max(1, int(max_items)) if max_items else MAX_PROSE_CALCS
    if len(evaluated) > cap:
        # Prioritize discrepancies first while preserving original order within each group
        discrepant = [c for c in evaluated if c.details.get("has_discrepancy")]
        consistent = [c for c in evaluated if not c.details.get("has_discrepancy")]
        evaluated = (discrepant + consistent)[:cap]

    return evaluated


def format_prose_math_block(checks: list[cv.VerificationCheck]) -> str:
    """Formats verified entity-bound prose calculations into a clean prompt block tagged with [PROSE_CALC]."""
    if not checks:
        return ""
    lines = [
        "ENTITY-BOUND PROSE CALCULATIONS (Python-verified from extracted prose inputs — keep entities separate and verify against full context):"
    ]
    for chk in checks:
        lines.append(f"- [{chk.category}] {chk.summary}")
    return "\n".join(lines)


def extract_prose_calculations(
    text: str,
    api_key: str,
    model: str,
    *,
    generate_fn: Callable[..., Any] | None = None,
    allow_fallback: bool = True,
    fallback_models: tuple[str, ...] | None = None,
    timeout: int = 30,
    max_items: int = MAX_PROSE_CALCS,
) -> ProseMathExtractionResult:
    """
    Runs the zero-cost signal gate followed by a single cheap Flash JSON extraction call
    (`temperature=0.0`, `thinking_budget=0`, `response_mime_type="application/json"`).

    Never raises on malformed JSON or transient API failures; degrades gracefully to empty specs.
    """
    if not has_quantitative_prose_signals(text):
        return ProseMathExtractionResult(specs=[], skipped=True)

    prose_text = _strip_structured_tables(text).strip()
    if not prose_text:
        return ProseMathExtractionResult(specs=[], skipped=True)
    if len(prose_text) > MAX_PROSE_EXTRACTOR_CHARS:
        prose_text = prose_text[:MAX_PROSE_EXTRACTOR_CHARS]

    if generate_fn is None:
        import Cubit as cubit
        generate_fn = cubit.generate_content_detailed

    user_prompt = (
        f"Extract up to {max(1, min(int(max_items), MAX_PROSE_CALCS))} entity-bound quantitative or "
        "calendar-date calculations from the following prose. Return ONLY a JSON array.\n\n"
        f"{prose_text}"
    )

    try:
        gen_res = generate_fn(
            api_key=api_key,
            model=model,
            user_text=user_prompt,
            system_instruction=PROSE_EXTRACTOR_SYSTEM_PROMPT,
            temperature=0.0,
            timeout=timeout,
            allow_fallback=allow_fallback,
            fallback_models=fallback_models,
            max_output_tokens=1024,
            thinking_budget=0,
            response_mime_type="application/json",
        )
    except Exception as exc:
        return ProseMathExtractionResult(specs=[], generation_result=None, skipped=False, error=str(exc))

    raw_text = getattr(gen_res, "text", "") if gen_res is not None else ""
    if not (raw_text or "").strip():
        return ProseMathExtractionResult(specs=[], generation_result=gen_res, skipped=False, error="empty response")

    try:
        parsed = json.loads(_strip_json_fences(raw_text))
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return ProseMathExtractionResult(specs=[], generation_result=gen_res, skipped=False, error=f"invalid JSON: {exc}")

    if isinstance(parsed, dict) and isinstance(parsed.get("calculations"), list):
        parsed = parsed["calculations"]
    if not isinstance(parsed, list):
        return ProseMathExtractionResult(specs=[], generation_result=gen_res, skipped=False, error="JSON root is not a list")

    clean_specs = [item for item in parsed if isinstance(item, dict)][: max(1, min(int(max_items), MAX_PROSE_CALCS))]
    return ProseMathExtractionResult(specs=clean_specs, generation_result=gen_res, skipped=False)
