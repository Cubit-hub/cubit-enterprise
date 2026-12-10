"""
Cubit v1.0.0-alpha Deterministic Neuro-Symbolic Math, Table & Evidence Verifier.

Executes safe, deterministic Python checks on quantitative claims, rates, budgets,
burn clocks, base-rate screening stats, and real-scale embedded Markdown/CSV/TSV tables
BEFORE the LLM writes its verdict—eliminating token-level arithmetic drift at $0 API cost—and
verifies post-generation outputs across all check categories to close the neuro-symbolic loop.

Zero third-party dependencies (Python stdlib only).
"""

import ast
import csv
import datetime
import io
import math
import operator
import re
from dataclasses import dataclass, field

try:
    from cubit_output import CUBIT_VERSION as VERIFIER_VERSION
except ImportError:
    VERIFIER_VERSION = "v1.0.0-alpha"


# ---------------------------------------------------------------------------
# 1. Safe AST Arithmetic Evaluator (zero eval(), strict op & depth whitelist)
# ---------------------------------------------------------------------------
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
}
_MAX_AST_DEPTH = 40


def safe_eval_math(expr: str) -> float:
    """Safely evaluates a pure numeric arithmetic expression via AST whitelisting."""
    if not expr or len(expr) > 200:
        raise ValueError("Expression empty or exceeds 200-char safety bound.")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"Invalid math expression syntax: {exc}") from exc

    def _eval(node: ast.AST, depth: int = 0) -> float:
        if depth > _MAX_AST_DEPTH:
            raise ValueError("Expression nesting exceeds safety bound.")
        if isinstance(node, ast.Expression):
            return _eval(node.body, depth + 1)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                val = float(node.value)
                if not math.isfinite(val):
                    raise ValueError("Non-finite numeric constant.")
                return val
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand, depth + 1)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left, depth + 1)
            right = _eval(node.right, depth + 1)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 20 or abs(left) > 1e9:
                    raise ValueError("Exponent or base exceeds safety bound.")
                if left < 0 and not right.is_integer():
                    raise ValueError("Negative base with non-integer exponent produces complex result.")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("Division by zero.")
            try:
                raw_res = _BIN_OPS[type(node.op)](left, right)
            except OverflowError as exc:
                raise ValueError("Arithmetic overflow.") from exc
            if isinstance(raw_res, complex):
                raise ValueError("Complex numeric results are not supported.")
            res_f = float(raw_res)
            if not math.isfinite(res_f):
                raise ValueError("Non-finite intermediate calculation result.")
            return res_f
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname not in _SAFE_FUNCS or node.keywords:
                raise ValueError(f"Disallowed function call: {fname}")
            args = [_eval(a, depth + 1) for a in node.args]
            if fname in ("abs", "sqrt", "ceil", "floor"):
                if len(args) != 1:
                    raise ValueError(f"{fname}() requires exactly 1 argument.")
                if fname == "sqrt" and args[0] < 0:
                    raise ValueError("sqrt() domain error: negative input.")
                return float(_SAFE_FUNCS[fname](args[0]))
            if fname == "round":
                if len(args) == 1:
                    return float(round(args[0]))
                if len(args) == 2:
                    nd = args[1]
                    if not math.isfinite(nd) or abs(nd - round(nd)) > 1e-9 or abs(nd) > 12:
                        raise ValueError("round() ndigits must be an integer in [-12, 12].")
                    return float(round(args[0], int(round(nd))))
                raise ValueError("round() accepts 1 or 2 arguments.")
            if fname in ("min", "max"):
                if len(args) < 1:
                    raise ValueError(f"{fname}() requires at least 1 argument.")
                return float(_SAFE_FUNCS[fname](*args))
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    try:
        res = _eval(tree, 0)
    except RecursionError as exc:
        raise ValueError("Expression recursion exceeded safety bound.") from exc
    except OverflowError as exc:
        raise ValueError("Arithmetic overflow.") from exc
    if not math.isfinite(res):
        raise ValueError("Non-finite calculation result.")
    return res


# ---------------------------------------------------------------------------
# 2. Numeric Parsing Helpers
# ---------------------------------------------------------------------------
_SUFFIX_MULT = {"k": 1e3, "m": 1e6, "b": 1e9}
_WORD_SUFFIX_MULT = {
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
}
_WORD_SUFFIX_RE = re.compile(r"\s*\b(thousand|million|billion)\b$", flags=re.IGNORECASE)
_CURRENCY_CHARS_RE = re.compile(r"[\$\u20ac\u00a3\u00a5]")
_MD_SEP_RE = re.compile(r"^:?-{1,}:?$")
_FENCED_BLOCK_RE = re.compile(r"```(csv|tsv)?\s*\n(.*?)```", flags=re.IGNORECASE | re.DOTALL)
_SHARE_HEADER_KEYS = ("share", "mix", "allocation", "% of", "weight", "split", "portion")
_GENERIC_DUP_ROW_LABELS = frozenset({"", "other", "misc", "miscellaneous", "n/a", "tbd", "item", "line", "row", "tier", "subtotal", "total"})
_CURR_CODE_MAP = {"$": "USD", "\u20ac": "EUR", "\u00a3": "GBP", "\u00a5": "JPY"}
_NON_QUANT_ID_RE = re.compile(
    r"(?:\b(?:P\d+\.\d+|G\d+|Pr\d+|UUIDv\d+|TLS\s*1\.\d+|v\d+\.\d+(?:\.\d+)?)\b"
    r"|\b(?:HTTP|SOC|ISO|ASC|IFRS|GDPR|SOX|PCI|RFC|Section|Sec\.|Phase|Tier|Step|Tripwire|Table|Retry|SKU|Part|Batch|QueueTier|Workstream|Region|Clinic|EnterpriseAcct)\s*[-#]?\s*\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)*\b)",
    flags=re.IGNORECASE,
)
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_EU_THOUSANDS_DEC_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+(?:,\d{1,4})?$")
_EU_SIMPLE_DEC_RE = re.compile(r"^[+-]?\d+,\d{1,2}$")
_NUM_PRESENT_RE = re.compile(
    r"(?:\(\s*[\$\u20ac\u00a3\u00a5]?\d[\d,]*(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kKmMbB])\b|%)?\s*\)"
    r"|-?\s*[\$\u20ac\u00a3\u00a5]?\d[\d,]*(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kKmMbB])\b|%)?)",
    flags=re.IGNORECASE,
)


_LEADING_CURR_PREFIX_RE = re.compile(
    r"^(?:(?:USD|EUR|GBP|CAD|CHF|AUD|NZD|JPY|INR)\s*|[\$\u20ac\u00a3\u00a5\u20b9]\s*)",
    flags=re.IGNORECASE,
)
_ALL_CURR_STRIP_RE = re.compile(
    r"(?:(?:USD|EUR|GBP|CAD|CHF|AUD|NZD|JPY|INR)\s*|[\$\u20ac\u00a3\u00a5\u20b9])",
    flags=re.IGNORECASE,
)


def parse_scaled_number(raw: str) -> float | None:
    if not raw:
        return None
    s = raw.strip().replace("\u2212", "-").replace("\u00a0", " ").replace("\u202f", " ")
    # Strip Markdown bold/italic/code wrappers (`**$450,000**`, `*$100*`, `` `$450,000` ``) and quotes
    s = s.strip("*_`\"' ")
    # Strip trailing footnote markers (`*`, `†`, `‡`, superscripts)
    s = s.rstrip("*\u2020\u2021\u00b9\u00b2\u00b3 ")
    if not s:
        return None
    had_eu_currency = ("\u20ac" in s) or bool(re.search(r"\bEUR\b", s, flags=re.IGNORECASE))
    neg = False
    # Handle leading currency symbol before accounting parentheses, e.g. `$(500.00)` or `USD (1,200)`
    s_no_lead_curr = _LEADING_CURR_PREFIX_RE.sub("", s, count=1).strip()
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip().strip("*_` ")
    elif s_no_lead_curr.startswith("(") and s_no_lead_curr.endswith(")"):
        neg = True
        s = s_no_lead_curr[1:-1].strip().strip("*_` ")
    if not s:
        return None
    mult = 1.0
    if s[-1] in ("d", "D", "n", "N"):
        wm = _WORD_SUFFIX_RE.search(s)
        if wm:
            mult = _WORD_SUFFIX_MULT[wm.group(1).lower()]
            s = s[: wm.start()].strip()
    s = _ALL_CURR_STRIP_RE.sub("", s).replace(" ", "")
    if "," in s:
        if _EU_THOUSANDS_DEC_RE.match(s):
            s = s.replace(".", "").replace(",", ".")
        elif "." not in s and _EU_SIMPLE_DEC_RE.match(s):
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "." in s and _EU_THOUSANDS_DEC_RE.match(s):
        # Multiple dot groups (1.250.000) or Euro thousands without cents (€1.500)
        if s.count(".") >= 2 or had_eu_currency:
            s = s.replace(".", "")
    if not s:
        return None
    if s.startswith("-"):
        neg = not neg
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]
    if not s:
        return None
    if s.endswith("%"):
        s = s[:-1]
    if mult == 1.0 and s and s[-1].lower() in _SUFFIX_MULT:
        mult = _SUFFIX_MULT[s[-1].lower()]
        s = s[:-1]
    try:
        val = float(s) * mult
        if not math.isfinite(val):
            return None
        return -val if neg else val
    except ValueError:
        return None


def _fmt_money(v: float) -> str:
    sign = "-" if v < 0 else ""
    av = abs(v)
    if av >= 1e6:
        return f"{sign}${av/1e6:,.2f}M ({sign}${av:,.0f})"
    if av >= 100:
        return f"{sign}${av:,.2f}"
    return f"{sign}${av:,.4f}"


@dataclass
class VerificationCheck:
    category: str
    summary: str
    details: dict = field(default_factory=dict)


@dataclass
class VerificationReport:
    checks: list[VerificationCheck] = field(default_factory=list)

    @property
    def has_findings(self) -> bool:
        return bool(self.checks)

    def format_prompt_block(self) -> str:
        if not self.checks:
            return ""
        lines = [
            "DETERMINISTIC STRUCTURED-TABLE PRE-CHECKS (Python arithmetic on parsed tables — verify against context and do not silently drop or miscalculate these figures):"
        ]
        for chk in self.checks:
            lines.append(f"- [{chk.category}] {chk.summary}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Structured-Table Parsers & Deterministic Verifiers
# ---------------------------------------------------------------------------
def _parse_markdown_tables_with_pos(text: str) -> list[tuple[int, list[str], list[list[str]]]]:
    """Extracts Markdown pipe tables with exact character offsets as (start_pos, headers, rows)."""
    if "|" not in text:
        return []
    tables: list[tuple[int, list[str], list[list[str]]]] = []
    raw_lines = text.splitlines(keepends=True)
    lines = [ln.rstrip("\r\n") for ln in raw_lines]
    offsets: list[int] = []
    cur_off = 0
    for rln in raw_lines:
        offsets.append(cur_off)
        cur_off += len(rln)
    i = 0
    while i < len(lines) - 2:
        if "|" in lines[i] and "|" in lines[i + 1]:
            sep_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            if len(sep_cells) >= 2 and all(_MD_SEP_RE.match(c) for c in sep_cells if c):
                headers = [c.strip().strip("*_` ") for c in lines[i].strip().strip("|").split("|")]
                rows: list[list[str]] = []
                j = i + 2
                while j < len(lines) and "|" in lines[j] and lines[j].strip():
                    cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                    if len(cells) >= 2:
                        rows.append(cells)
                    j += 1
                if rows:
                    tables.append((offsets[i], headers, rows))
                i = j
                continue
        i += 1
    return tables


def _parse_markdown_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Extracts Markdown pipe tables as (headers, rows)."""
    return [(h, r) for _, h, r in _parse_markdown_tables_with_pos(text)]


def _parse_csv_blocks_with_pos(text: str) -> list[tuple[int, list[str], list[list[str]]]]:
    """Extracts fenced ```csv/```tsv blocks AND unfenced CSV tables with exact character offsets."""
    if "," not in text and "\t" not in text and ";" not in text:
        return []
    tables: list[tuple[int, list[str], list[list[str]]]] = []
    fenced_spans: list[tuple[int, int]] = []
    if "```" in text:
        for m in _FENCED_BLOCK_RE.finditer(text):
            fenced_spans.append((m.start(), m.end()))
            lang = (m.group(1) or "").lower()
            block = m.group(2).strip()
            if not block:
                continue
            first_lines = [ln for ln in block.splitlines() if ln.strip()][:5]
            probe_line = max(first_lines, key=lambda l: max(l.count("\t"), l.count(";"), l.count(",")), default="")
            if lang == "tsv" or ("\t" in probe_line and "," not in probe_line):
                delim = "\t"
            elif ";" in probe_line and probe_line.count(";") >= probe_line.count(","):
                delim = ";"
            else:
                delim = ","
            parsed = list(csv.reader(io.StringIO(block), delimiter=delim))
            parsed = [[c.strip() for c in r] for r in parsed if any(c.strip() for c in r)]
            # Skip up to 4 leading single-cell title/metadata banner rows common in QuickBooks/Excel exports
            hdr_idx = 0
            while hdr_idx < min(4, len(parsed) - 2):
                non_empty = [c for c in parsed[hdr_idx] if c]
                if len(non_empty) >= 2:
                    break
                hdr_idx += 1
            parsed = parsed[hdr_idx:]
            if len(parsed) >= 3 and len(parsed[0]) >= 2:
                tables.append((m.start(), parsed[0], parsed[1:]))

    # Mask fenced regions with spaces (preserving character offsets!) before scanning for unfenced CSV tables
    outside = text
    for s, e in reversed(fenced_spans):
        masked = "".join("\n" if ch == "\n" else " " for ch in outside[s:e])
        outside = outside[:s] + masked + outside[e:]

    raw_lines = outside.splitlines(keepends=True)
    lines = [ln.rstrip("\r\n") for ln in raw_lines]
    offsets: list[int] = []
    cur_off = 0
    for rln in raw_lines:
        offsets.append(cur_off)
        cur_off += len(rln)

    i = 0
    while i < len(lines) - 2:
        ln = lines[i].strip()
        # Detect unfenced delimited tables: TSV (\t), semicolon CSV (;), or comma CSV (,)
        delim = None
        if "|" not in ln and not ln.startswith(("-", "*", "#")):
            if "\t" in ln:
                delim = "\t"
            elif ";" in ln and "," not in ln:
                delim = ";"
            elif "," in ln:
                delim = ","
        if delim is not None:
            first_row = next(csv.reader([ln], delimiter=delim))
            col_n = len(first_row)
            hdr_clean = not any(len(c.strip()) > 45 for c in first_row) and not ln.endswith((".", "?", "!"))
            if col_n >= 2 and hdr_clean:
                block_lines = [ln]
                j = i + 1
                while j < len(lines):
                    nxt = lines[j].strip()
                    if not nxt or "|" in nxt or delim not in nxt:
                        break
                    r_parsed = next(csv.reader([nxt], delimiter=delim))
                    if len(r_parsed) != col_n:
                        break
                    block_lines.append(nxt)
                    j += 1
                if len(block_lines) >= 3:
                    parsed = [[c.strip() for c in r] for r in csv.reader(block_lines, delimiter=delim)]
                    if col_n == 2:
                        num_rows = sum(1 for r in parsed[1:] if parse_scaled_number(r[1]) is not None)
                    else:
                        num_rows = sum(1 for r in parsed[1:] if any(parse_scaled_number(cell) is not None for cell in r[1:]))
                    if num_rows >= 2:
                        tables.append((offsets[i], [h.strip("*_` ") for h in parsed[0]], parsed[1:]))
                        i = j
                        continue
        i += 1
    return tables


def _parse_csv_blocks(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Extracts fenced ```csv/```tsv blocks AND unfenced contiguous multi-line CSV tables."""
    return [(h, r) for _, h, r in _parse_csv_blocks_with_pos(text)]


_CURRENCY_HEADER_KEYS = ("arr", "acv", "mrr", "cost", "spend", "expense", "revenue", "price", "budget", "fee", "bookings", "profit", "margin", "amount", "value", "scrap")
_RATE_HEADER_KEYS = ("conv", "rate", "ctr", "retention", "win", "%", "pct", "percent", "ratio", "resolution", "yield", "approval", "pass")
_VOL_HEADER_KEYS = ("visits", "users", "traffic", "volume", "sessions", "trials", "leads", "count", "n_", "sample", "orders", "tickets", "calls", "cases", "requests", "units", "routes", "claims", "accounts", "shipments", "items")


_BENIGN_EMPTY_CELLS = frozenset({"", "-", "--", "—", "–", "n/a", "na", "none", "nil", "tbd"})
_EXCEL_ERROR_CELL_RE = re.compile(r"^#(?:REF|DIV/0|VALUE|NAME\?|N/A|NUM|NULL)!?$", flags=re.IGNORECASE)
_PERIOD_TAG_RE = re.compile(
    r"\b(?:q[1-4]|h[12]|fy\d{2,4}|20\d{2}|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    flags=re.IGNORECASE,
)
_SCENARIO_TAG_RE = re.compile(
    r"\b(?:budget(?:ed)?|forecast(?:ed)?|plan(?:ned)?|target|actuals?|projected|estimate[ds]?|prior)\b",
    flags=re.IGNORECASE,
)


def _parse_additive_cell(raw_cell: str) -> tuple[float | None, bool, bool]:
    """
    Parses a cell inside an additive monetary/count column.
    Returns `(value, is_hard_error, is_placeholder)`:
      - Benign blank / `-` / `N/A` placeholders -> `(0.0, False, True)`
      - Excel formula error tokens (`#REF!`, `#DIV/0!`, etc.) or unparseable text -> `(None, True, False)`
      - Valid number -> `(float_val, False, False)`
    """
    s = (raw_cell or "").strip().strip("*_` ")
    if not s or s.lower() in _BENIGN_EMPTY_CELLS:
        return 0.0, False, True
    if _EXCEL_ERROR_CELL_RE.match(s):
        return None, True, False
    val = parse_scaled_number(s)
    if val is None:
        return None, True, False
    return val, False, False


def _is_grand_total_label(lbl_low: str) -> bool:
    return lbl_low in ("total", "sum", "overall", "all", "combined", "grand total")


_NON_ADDITIVE_SUM_COL_RE = re.compile(
    r"(?:\b(?:cik|id|code|zip|postal|year|sku|ticker|symbol|phone|eps|price|multiple|pe|p/e)\b|\bper\s+share\b)",
    flags=re.IGNORECASE,
)


def _is_valid_grand_total_row(row_idx: int, row: list[str], total_rows_count: int) -> bool:
    """
    Validates whether a row is a genuine flat grand-total row rather than an entity row
    whose ticker/ID happens to equal 'ALL' (e.g., NYSE: ALL — Allstate Corp.).
    """
    lbl_low = (row[0] or "").lower().strip("*_ ") if row else ""
    if not _is_grand_total_label(lbl_low):
        return False
    # Flat grand totals sit at the bottom of a table (last 2 rows), not mid-table
    if row_idx < total_rows_count - 2:
        return False
    # Ambiguous labels ('all', 'overall', 'combined') must not carry populated text entity descriptors
    if lbl_low in ("all", "overall", "combined"):
        for cell in row[1:]:
            val, is_err, is_ph = _parse_additive_cell(cell)
            if is_err and not is_ph and val is None:
                return False
    return True


def _is_section_total_label(lbl_low: str) -> bool:
    return lbl_low.startswith(("total ", "subtotal", "sub-total", "sub total"))


def _is_derived_statement_label(lbl_low: str) -> bool:
    exact = (
        "gross profit",
        "gross margin",
        "operating income",
        "operating profit",
        "net income",
        "net profit",
        "net loss",
        "ebitda",
        "ebit",
        "contribution margin",
        "pre-tax income",
        "income before tax",
        "earnings before tax",
    )
    if lbl_low in exact:
        return True
    return lbl_low.startswith(("gross profit", "operating income", "operating profit", "net income", "net profit", "ebitda"))


def _extract_table_context_tags(text: str, tbl_pos: int, col_header: str) -> tuple[set[str], set[str]]:
    """Extracts normalized period tags (Q3/Q4/2025/2026) and scenario tags (budget/actual) for a table."""
    ctx_parts = [col_header or ""]
    if 0 <= tbl_pos < len(text):
        prefix = text[max(0, tbl_pos - 220) : tbl_pos]
        prev_lines = [ln.strip() for ln in prefix.splitlines() if ln.strip()][-2:]
        ctx_parts.extend(prev_lines)
    ctx_str = " ".join(ctx_parts)
    periods = {m.group(0).lower() for m in _PERIOD_TAG_RE.finditer(ctx_str)}
    scenarios = set()
    for m in _SCENARIO_TAG_RE.finditer(ctx_str):
        tok = m.group(0).lower()
        if tok.startswith("actual"):
            scenarios.add("actual")
        elif tok.startswith("budget"):
            scenarios.add("budget")
        elif tok.startswith("forecast"):
            scenarios.add("forecast")
        elif tok.startswith("plan"):
            scenarios.add("plan")
        elif tok.startswith("estimat"):
            scenarios.add("estimate")
        else:
            scenarios.add(tok)
    return periods, scenarios


def _table_is_truncated(text: str, tbl_pos: int, rows: list[list[str]]) -> bool:
    """Detects whether an extracted Excel sheet block was truncated at the row cap."""
    if tbl_pos < 0 or tbl_pos >= len(text):
        return False
    # Look forward from tbl_pos for the end of the fenced block or next table header
    window_end = text.find("\n\nAttached Excel Sheet", tbl_pos + 1)
    snippet = text[tbl_pos : (window_end if window_end != -1 else min(len(text), tbl_pos + 200_000))]
    fence_end = snippet.find("\n```", 10)
    if fence_end != -1:
        after_fence = snippet[fence_end : fence_end + 220]
        return "[WARNING: Sheet " in after_fence and "truncated at" in after_fence
    return False


def verify_embedded_tables(text: str) -> list[VerificationCheck]:
    """
    Audits embedded Markdown/CSV/TSV tables for:
      1. Row-sum vs. stated 'Total' (and multi-section P&L/Balance Sheet section totals).
      2. Segment vs. aggregate weighted-average reversals (Simpson's Paradox in raw tabular data).
      3. Row-level Volume x Unit Cost vs. Stated Row Cost (+ cascading product-corrected grand total).
      4. Share % mismatches, duplicate line items (preserving credit memos), negative margins,
         and same-period/same-scenario cross-table reconciliation.
    """
    checks: list[VerificationCheck] = []
    raw_tables = _parse_markdown_tables_with_pos(text) + _parse_csv_blocks_with_pos(text)
    if not raw_tables:
        return checks

    # Preserve exact top-to-bottom document order using parser character offsets
    tables = sorted(raw_tables, key=lambda item: item[0])
    cross_table_totals: list[tuple[int, str, float, str, set[str], set[str]]] = []

    for t_idx, (tbl_pos, headers, rows) in enumerate(tables, start=1):
        if len(rows) < 2:
            continue

        is_truncated_tbl = _table_is_truncated(text, tbl_pos, rows)

        row_labels_low = [(r[0] or "").lower().strip("*_ ") for r in rows]
        grand_tot_idxs = [i for i, r in enumerate(rows) if _is_valid_grand_total_row(i, r, len(rows))]
        sec_tot_idxs = [i for i, lbl in enumerate(row_labels_low) if _is_section_total_label(lbl)]
        derived_idxs = [i for i, lbl in enumerate(row_labels_low) if _is_derived_statement_label(lbl)]
        all_summary_idxs = sorted(set(grand_tot_idxs + sec_tot_idxs + derived_idxs))

        # Detect multi-section financial statements (e.g., P&Ls, Balance Sheets with Total Revenue / Total COGS / Gross Profit)
        has_rows_after_first_sec = bool(sec_tot_idxs and sec_tot_idxs[0] < len(rows) - 1)
        is_multi_section = (
            len(sec_tot_idxs) >= 2
            or (bool(sec_tot_idxs) and bool(derived_idxs))
            or (has_rows_after_first_sec and not grand_tot_idxs)
        )

        # Single-total flat table index (None on multi-section statements so flat grand-sum never runs across sections)
        total_row_idx: int | None = None
        if not is_multi_section:
            if grand_tot_idxs:
                total_row_idx = grand_tot_idxs[-1]
            elif sec_tot_idxs:
                total_row_idx = sec_tot_idxs[-1]

        # Exclude total, subtotal, and derived statement rows from component rows
        excluded_summary = set(all_summary_idxs)
        seg_rows = [r for i, r in enumerate(rows) if i not in excluded_summary]
        h_lows = [h.lower() for h in headers]

        # Pre-detect columns mixing distinct currencies so raw sum checks never add $ and € 1:1
        # AND compute exact per-currency subtotals + row counts for real-world FX reconciliation.
        mixed_curr_cols: set[int] = set()
        if len(seg_rows) >= 2:
            for c_idx in range(1, len(headers)):
                h_low = h_lows[c_idx]
                if "%" in h_low or any(k in h_low for k in ("rate", "pct", "percent", "ratio", "margin", "conversion")):
                    continue
                curr_totals: dict[str, float] = {}
                curr_counts: dict[str, int] = {}
                for r in seg_rows:
                    if c_idx < len(r):
                        cell = r[c_idx] or ""
                        syms_cell = _CURRENCY_CHARS_RE.findall(cell)
                        if syms_cell:
                            sym0 = syms_cell[0]
                            val_c = parse_scaled_number(cell)
                            curr_counts[sym0] = curr_counts.get(sym0, 0) + 1
                            if val_c is not None:
                                curr_totals[sym0] = curr_totals.get(sym0, 0.0) + val_c
                if len(curr_counts) >= 2:
                    mixed_curr_cols.add(c_idx)
                    sym_sorted = sorted(curr_counts.keys())
                    sym_list = ", ".join(sym_sorted)
                    sub_parts = [
                        f"{_CURR_CODE_MAP.get(s, s)} ({s}): {s}{curr_totals.get(s, 0.0):,.2f} across {curr_counts[s]} rows"
                        for s in sym_sorted
                    ]
                    checks.append(
                        VerificationCheck(
                            category="TABLE_MIXED_CURRENCY_SUM",
                            summary=(
                                f"Table {t_idx} column '{headers[c_idx]}' mixes distinct currencies ({sym_list}) in the same column; "
                                f"values cannot be summed 1:1 without FX conversion. Exact separate subtotals: {'; '.join(sub_parts)}."
                            ),
                            details={
                                "table": t_idx,
                                "column": headers[c_idx],
                                "currencies": sym_sorted,
                                "currency_subtotals": {s: round(curr_totals.get(s, 0.0), 2) for s in sym_sorted},
                                "currency_counts": {s: curr_counts[s] for s in sym_sorted},
                            },
                        )
                    )

        def _check_rows_against_total(
            comp_rows_subset: list[list[str]],
            tot_row: list[str],
            section_label: str = "",
        ) -> None:
            if len(comp_rows_subset) < 2:
                return
            for c_idx in range(1, min(len(headers), len(tot_row))):
                if c_idx in mixed_curr_cols:
                    continue
                h_low = h_lows[c_idx]
                if (
                    "%" in h_low
                    or "/" in h_low
                    or "per " in h_low
                    or bool(_NON_ADDITIVE_SUM_COL_RE.search(h_low))
                    or any(k in h_low for k in ("rate", "pct", "percent", "ratio", "avg", "mean", "margin", "ndr", "conversion", "term", "duration", "tenure", "period"))
                ):
                    continue
                if "%" in (tot_row[c_idx] or ""):
                    continue
                stated_tot = parse_scaled_number(tot_row[c_idx])
                if stated_tot is None:
                    continue
                parsed_entries = [
                    _parse_additive_cell(r[c_idx] if c_idx < len(r) else "")
                    for r in comp_rows_subset
                ]
                if any(is_err for _, is_err, _ in parsed_entries):
                    continue
                real_numeric_cnt = sum(1 for val, _, is_ph in parsed_entries if val is not None and not is_ph)
                if real_numeric_cnt < 2:
                    continue
                actual_sum = sum(val for val, _, _ in parsed_entries if val is not None)
                diff = actual_sum - stated_tot
                rel = abs(diff) / max(1.0, abs(actual_sum))
                # 0.3% relative threshold catches real accounting errors ($5k on $650k) while ignoring tiny rounding
                if rel > 0.003 and abs(diff) > 1.0:
                    sec_note = f" ({section_label})" if section_label else ""
                    checks.append(
                        VerificationCheck(
                            category="TABLE_SUM_MISMATCH",
                            summary=(
                                f"Table {t_idx} column '{headers[c_idx]}'{sec_note}: component rows sum to {actual_sum:,.2f}, "
                                f"NOT the stated total {stated_tot:,.2f} (discrepancy: {diff:+,.2f})."
                            ),
                            details={
                                "table": t_idx,
                                "column": headers[c_idx],
                                "section": section_label or None,
                                "actual_sum": round(actual_sum, 2),
                                "stated_total": round(stated_tot, 2),
                                "diff": round(diff, 2),
                            },
                        )
                    )

        # Check 1: Section-aware P&L/Balance-Sheet sums OR flat table Total row sum
        if is_multi_section:
            current_sec_rows: list[list[str]] = []
            for r_i, r in enumerate(rows):
                lbl_l = row_labels_low[r_i]
                if _is_section_total_label(lbl_l) or _is_grand_total_label(lbl_l):
                    if len(current_sec_rows) >= 2:
                        _check_rows_against_total(current_sec_rows, r, section_label=(r[0] or "").strip("*_` "))
                    current_sec_rows = []
                elif _is_derived_statement_label(lbl_l):
                    current_sec_rows = []
                else:
                    current_sec_rows.append(r)
        elif total_row_idx is not None and len(seg_rows) >= 2:
            _check_rows_against_total(seg_rows, rows[total_row_idx])

        # Check 2: Before/After weighted rate table -> structural Simpson's Paradox detector!
        # Detect rate columns by header OR cell '%' tokens, and volume columns structurally (positive non-currency numeric cols)
        rate_cols: list[int] = []
        vol_cols: list[int] = []
        for i in range(1, len(headers)):
            h_low = h_lows[i]
            col_cells = [r[i] for r in seg_rows if i < len(r)]
            if not col_cells:
                continue
            pct_share = sum(1 for c in col_cells if "%" in c) / len(col_cells)
            has_currency = any(bool(_CURRENCY_CHARS_RE.search(c)) for c in col_cells) or any(k in h_low for k in _CURRENCY_HEADER_KEYS)
            is_share_col = any(k in h_low for k in _SHARE_HEADER_KEYS)
            if not is_share_col and (pct_share >= 0.5 or any(k in h_low for k in _RATE_HEADER_KEYS)):
                rate_cols.append(i)
            elif not has_currency:
                parsed_c = [parse_scaled_number(c) for c in col_cells]
                if all(v is not None and v > 0 for v in parsed_c):
                    # Prefer explicit volume headers, or structural numeric cols when paired with 2 rate cols
                    vol_cols.append(i)

        # Narrow vol_cols if >2 by prioritizing explicit volume headers
        if len(vol_cols) > 2:
            explicit_v = [i for i in vol_cols if any(k in h_lows[i] for k in _VOL_HEADER_KEYS)]
            if len(explicit_v) == 2:
                vol_cols = explicit_v

        if len(vol_cols) == 2 and len(rate_cols) == 2 and len(seg_rows) >= 2:
            v1_i, v2_i = vol_cols[0], vol_cols[1]
            r1_i, r2_i = rate_cols[0], rate_cols[1]
            parsed_segs = []
            for r in seg_rows:
                if max(v1_i, v2_i, r1_i, r2_i) < len(r):
                    v1 = parse_scaled_number(r[v1_i])
                    v2 = parse_scaled_number(r[v2_i])
                    r1 = parse_scaled_number(r[r1_i])
                    r2 = parse_scaled_number(r[r2_i])
                    if None not in (v1, v2, r1, r2) and v1 > 0 and v2 > 0:
                        parsed_segs.append((r[0], v1, r1, v2, r2))
            if len(parsed_segs) >= 2:
                tot_v1 = sum(s[1] for s in parsed_segs)
                tot_v2 = sum(s[3] for s in parsed_segs)
                agg_r1 = sum(s[1] * s[2] for s in parsed_segs) / tot_v1
                agg_r2 = sum(s[3] * s[4] for s in parsed_segs) / tot_v2
                all_down = all(s[4] < s[2] for s in parsed_segs)
                all_up = all(s[4] > s[2] for s in parsed_segs)
                if (all_down and agg_r2 > agg_r1) or (all_up and agg_r2 < agg_r1):
                    direction = "rose" if agg_r2 > agg_r1 else "fell"
                    seg_dir = "declined" if all_down else "improved"
                    checks.append(
                        VerificationCheck(
                            category="SIMPSONS_PARADOX_TABLE",
                            summary=(
                                f"Table {t_idx}: Weighted aggregate rate {direction} from {agg_r1:.2f}% to {agg_r2:.2f}% "
                                f"({agg_r2-agg_r1:+.2f} pp), even though EVERY individual segment {seg_dir} "
                                f"({', '.join(f'{s[0]}: {s[2]:.2f}%->{s[4]:.2f}%' for s in parsed_segs)}). "
                                f"This is Simpson's Paradox caused by volume mix shift."
                            ),
                            details={"agg_before": round(agg_r1, 3), "agg_after": round(agg_r2, 3), "segments": len(parsed_segs)},
                        )
                    )

        # Check 2b: Stated 'Total'/'Overall' blended percentage rate vs true volume-weighted average
        wavg_pairs: list[tuple[int, int]] = []
        if total_row_idx is not None and len(seg_rows) >= 2 and rate_cols:
            if len(vol_cols) == len(rate_cols) and len(vol_cols) in (1, 2):
                wavg_pairs = list(zip(vol_cols, rate_cols))
            elif len(rate_cols) == 1 and len(vol_cols) >= 1:
                exp_vc = [i for i in vol_cols if any(k in h_lows[i] for k in _VOL_HEADER_KEYS)]
                wavg_pairs = [(exp_vc[0] if exp_vc else vol_cols[0], rate_cols[0])]
        if total_row_idx is not None and wavg_pairs:
            tot_row = rows[total_row_idx]
            for vc_i, rc_i in wavg_pairs:
                if rc_i >= len(tot_row) or "%" not in (tot_row[rc_i] or ""):
                    continue
                stated_r = parse_scaled_number(tot_row[rc_i])
                if stated_r is None:
                    continue
                pairs = []
                for r in seg_rows:
                    if max(vc_i, rc_i) < len(r):
                        vv = parse_scaled_number(r[vc_i])
                        rr = parse_scaled_number(r[rc_i])
                        if vv is not None and rr is not None and vv > 0:
                            pairs.append((vv, rr))
                if len(pairs) == len(seg_rows):
                    tot_v = sum(p[0] for p in pairs)
                    true_w = sum(p[0] * p[1] for p in pairs) / tot_v
                    unweighted_m = sum(p[1] for p in pairs) / len(pairs)
                    if abs(true_w - stated_r) > 0.5:
                        unw_note = (
                            f" (stated {stated_r:.2f}% matches the unweighted simple mean {unweighted_m:.2f}%, ignoring segment sizes)"
                            if abs(stated_r - unweighted_m) <= 0.45
                            else ""
                        )
                        checks.append(
                            VerificationCheck(
                                category="TABLE_WEIGHTED_AVG_MISMATCH",
                                summary=(
                                    f"Table {t_idx} column '{headers[rc_i]}': volume-weighted average across '{headers[vc_i]}' "
                                    f"is {true_w:.2f}%, NOT the stated blended total {stated_r:.2f}% (discrepancy: {true_w - stated_r:+.2f} pp){unw_note}."
                                ),
                                details={"table": t_idx, "column": headers[rc_i], "true_weighted_pct": round(true_w, 2), "stated_pct": round(stated_r, 2), "unweighted_mean_pct": round(unweighted_m, 2)},
                            )
                        )

        # Check 3: Row-level Volume x Unit Cost vs. Stated Row Cost (+ cascading corrected grand total)
        unit_cols = [i for i, h in enumerate(h_lows) if ("cost" in h or "price" in h or "rate" in h) and ("/" in h or "per" in h or "unit" in h)]
        tot_cost_cols = [i for i, h in enumerate(h_lows) if ("cost" in h or "spend" in h or "amount" in h or "arr" in h or "total" in h) and i not in unit_cols and i not in vol_cols]
        vol_cols_single = [i for i in vol_cols if i not in unit_cols and i not in tot_cost_cols]
        if len(vol_cols_single) > 1:
            explicit_vs = [i for i in vol_cols_single if any(k in h_lows[i] for k in _VOL_HEADER_KEYS)]
            if len(explicit_vs) == 1:
                vol_cols_single = explicit_vs

        corrected_totals_by_col: dict[int, float] = {}
        corrected_row_vals_by_col: dict[int, dict[int, float]] = {}
        if len(vol_cols_single) == 1 and len(unit_cols) == 1 and len(tot_cost_cols) == 1:
            vc, uc, tc = vol_cols_single[0], unit_cols[0], tot_cost_cols[0]
            if tc not in mixed_curr_cols:
                is_daily_vol = "day" in h_lows[vc] or "daily" in h_lows[vc]
                is_monthly_tot = "month" in h_lows[tc] or "monthly" in h_lows[tc]
                mult = 30.0 if (is_daily_vol and is_monthly_tot) else 1.0
                row_err_items: list[tuple[float, str, float, float, float, float]] = []
                row_val_map: dict[int, float] = {}
                corrected_total = 0.0
                all_rows_valid = True
                for r_i, r in enumerate(seg_rows):
                    if max(vc, uc, tc) < len(r):
                        v_val = parse_scaled_number(r[vc])
                        u_val = parse_scaled_number(r[uc])
                        t_val = parse_scaled_number(r[tc])
                        if None not in (v_val, u_val, t_val) and v_val > 0 and u_val > 0:
                            expected = v_val * u_val * mult
                            corrected_total += expected
                            row_val_map[r_i] = expected
                            if abs(expected - t_val) > max(1.0, 0.015 * expected):
                                row_err_items.append((abs(expected - t_val), r[0], v_val, u_val, expected, t_val))
                        else:
                            all_rows_valid = False
                if row_err_items:
                    row_err_items.sort(key=lambda x: x[0], reverse=True)
                    for _, r_name, v_val, u_val, expected, t_val in row_err_items[:5]:
                        checks.append(
                            VerificationCheck(
                                category="TABLE_ROW_PRODUCT_MISMATCH",
                                summary=(
                                    f"Table {t_idx} row '{r_name}': {v_val:,.0f} x {_fmt_money(u_val)}"
                                    + (" x 30 days" if mult == 30.0 else "")
                                    + f" = {_fmt_money(expected)}, NOT stated {_fmt_money(t_val)}."
                                ),
                                details={"row": r_name, "expected": round(expected, 2), "stated": round(t_val, 2)},
                            )
                        )
                if row_err_items and all_rows_valid and corrected_total > 0:
                    corrected_totals_by_col[tc] = corrected_total
                    corrected_row_vals_by_col[tc] = row_val_map
                    stated_grand = None
                    if total_row_idx is not None and tc < len(rows[total_row_idx]):
                        stated_grand = parse_scaled_number(rows[total_row_idx][tc])
                    note_stated = f" (vs. stated total {_fmt_money(stated_grand)})" if stated_grand is not None else ""
                    checks.append(
                        VerificationCheck(
                            category="TABLE_CORRECTED_TOTAL",
                            summary=f"Table {t_idx} '{headers[tc]}': after fixing {len(row_err_items)} row-product error(s), the true corrected grand total is {_fmt_money(corrected_total)}{note_stated}.",
                            details={"table": t_idx, "column": headers[tc], "corrected_total": round(corrected_total, 2), "stated_total": round(stated_grand, 2) if stated_grand is not None else None, "mismatch_count": len(row_err_items)},
                        )
                    )

        # Check 5: Table % Share / Mix / Allocation column audit (sum != 100% on Total row OR row % != val/total)
        share_cols = [
            i for i in range(1, len(headers))
            if any(k in h_lows[i] for k in _SHARE_HEADER_KEYS)
            and sum(1 for r in seg_rows if i < len(r) and "%" in (r[i] or "")) >= max(2, len(seg_rows) // 2)
        ]
        if share_cols and len(seg_rows) >= 2:
            # Find candidate additive numeric value column (preferring monetary total columns over unit counts/rates)
            val_col_cand: int | None = None
            val_col_fallback: int | None = None
            for i in range(1, len(headers)):
                if i in share_cols or i in mixed_curr_cols or "%" in h_lows[i]:
                    continue
                hl_v = h_lows[i]
                if "/" in hl_v or "per " in hl_v or "unit" in hl_v or any(k in hl_v for k in ("rate", "pct", "percent", "ratio", "avg", "mean", "margin", "conversion")):
                    continue
                c_vals = [parse_scaled_number(r[i]) for r in seg_rows if i < len(r)]
                if c_vals and len(c_vals) == len(seg_rows) and all(v is not None and v >= 0 for v in c_vals) and sum(v for v in c_vals if v is not None) > 0:
                    is_mon = any(k in hl_v for k in ("revenue", "spend", "arr", "bookings", "sales", "budget", "cost", "amount", "total")) or any(bool(_CURRENCY_CHARS_RE.search(r[i])) for r in seg_rows if i < len(r))
                    if is_mon:
                        val_col_cand = i
                        break
                    if val_col_fallback is None:
                        val_col_fallback = i
            if val_col_cand is None:
                val_col_cand = val_col_fallback

            for sc_i in share_cols:
                s_vals = [parse_scaled_number(r[sc_i]) for r in seg_rows if sc_i < len(r)]
                if not (s_vals and len(s_vals) == len(seg_rows) and all(v is not None and 0.0 <= v <= 100.0 for v in s_vals)):
                    continue
                actual_share_sum = sum(v for v in s_vals if v is not None)
                # 5a. Stated Total row claims ~100% while component shares do not sum to 100%
                if total_row_idx is not None and sc_i < len(rows[total_row_idx]):
                    stated_tot_sh = parse_scaled_number(rows[total_row_idx][sc_i])
                    if stated_tot_sh is not None and abs(stated_tot_sh - 100.0) <= 0.5 and abs(actual_share_sum - 100.0) > 1.5:
                        checks.append(
                            VerificationCheck(
                                category="TABLE_SHARE_PERCENT_MISMATCH",
                                summary=(
                                    f"Table {t_idx} column '{headers[sc_i]}': component shares sum to {actual_share_sum:.1f}%, "
                                    f"NOT the stated {stated_tot_sh:.1f}% total (discrepancy: {actual_share_sum - stated_tot_sh:+.1f} pp)."
                                ),
                                details={"table": t_idx, "column": headers[sc_i], "actual_share_sum": round(actual_share_sum, 2), "stated_total_pct": round(stated_tot_sh, 2)},
                            )
                        )
                # 5b. Row-level value/total vs stated row % share (cap to top 2 worst rows to keep prompt block lean)
                if val_col_cand is not None and (total_row_idx is not None or abs(actual_share_sum - 100.0) <= 2.0):
                    raw_vals = [parse_scaled_number(r[val_col_cand]) for r in seg_rows]
                    tot_raw = sum(v for v in raw_vals if v is not None)
                    if tot_raw > 0:
                        row_sh_errs: list[tuple[float, str, float, float, float]] = []
                        for r, rv, sv in zip(seg_rows, raw_vals, s_vals):
                            if rv is None or sv is None:
                                continue
                            exp_sh = (rv / tot_raw) * 100.0
                            delta_sh = abs(exp_sh - sv)
                            if delta_sh > 1.5:
                                row_sh_errs.append((delta_sh, r[0], exp_sh, rv, sv))
                        row_sh_errs.sort(key=lambda x: x[0], reverse=True)
                        for _, r_name, exp_sh, rv, sv in row_sh_errs[:2]:
                            checks.append(
                                VerificationCheck(
                                    category="TABLE_SHARE_PERCENT_MISMATCH",
                                    summary=(
                                        f"Table {t_idx} row '{r_name}' column '{headers[sc_i]}': true share of '{headers[val_col_cand]}' "
                                        f"is {exp_sh:.1f}% ({rv:,.0f}/{tot_raw:,.0f}), NOT stated {sv:.1f}%."
                                    ),
                                    details={"table": t_idx, "row": r_name, "column": headers[sc_i], "expected_share_pct": round(exp_sh, 2), "stated_share_pct": round(sv, 2)},
                                )
                            )

        # Check 7: Exact duplicate non-generic line items in additive table (double-counting trap!)
        # + Combined product-corrected & deduplicated net reconciliation (`TABLE_RECONCILED_NET_TOTAL`).
        dedup_net_by_col: dict[int, float] = {}
        if len(seg_rows) >= 3:
            add_col: int | None = None
            for c_idx in range(len(headers) - 1, 0, -1):
                if c_idx in mixed_curr_cols:
                    continue
                h_low = h_lows[c_idx]
                if (
                    "%" in h_low
                    or "/" in h_low
                    or "per " in h_low
                    or "unit" in h_low
                    or any(k in h_low for k in ("rate", "pct", "percent", "ratio", "avg", "mean", "margin", "conversion", "share", "mix", "term", "duration"))
                ):
                    continue
                if any(k in h_low for k in _CURRENCY_HEADER_KEYS) or any(bool(_CURRENCY_CHARS_RE.search(r[c_idx])) for r in seg_rows if c_idx < len(r)):
                    add_col = c_idx
                    break
            if add_col is not None:
                row_corr_map = corrected_row_vals_by_col.get(add_col, {})
                seen_rows: dict[tuple[str, float, tuple[tuple[int, str], ...]], tuple[str, int, float]] = {}
                for r_i, r in enumerate(seg_rows):
                    if add_col >= len(r):
                        continue
                    lbl_raw = (r[0] or "").strip("*_` ")
                    lbl_norm = re.sub(r"\s+", " ", lbl_raw.lower()).strip()
                    if len(lbl_norm) < 3 or lbl_norm in _GENERIC_DUP_ROW_LABELS:
                        continue
                    val_raw = parse_scaled_number(r[add_col])
                    if val_raw is None or val_raw <= 0:
                        continue
                    val_eff = row_corr_map.get(r_i, val_raw)
                    # Inspect ALL other non-empty columns (e.g., Date, Invoice ID, Order ID, SKU, Period)
                    # so legitimate recurring line items with distinct distinguishing fields are NOT flagged.
                    other_cols_sig: list[tuple[int, str]] = []
                    for c_other in range(1, len(r)):
                        if c_other == add_col:
                            continue
                        cell_norm = re.sub(r"\s+", " ", (r[c_other] or "").strip("*_` ").lower()).strip()
                        if cell_norm:
                            other_cols_sig.append((c_other, cell_norm))
                    key = (lbl_norm, round(val_raw, 2), tuple(other_cols_sig))
                    if key in seen_rows:
                        orig_lbl, cnt, eff_v = seen_rows[key]
                        seen_rows[key] = (orig_lbl, cnt + 1, eff_v)
                    else:
                        seen_rows[key] = (lbl_raw, 1, val_eff)
                all_col_vals = [parse_scaled_number(r[add_col]) for r in seg_rows if add_col < len(r)]
                full_col_sum = sum(v for v in all_col_vals if v is not None)
                dup_items = [
                    ((cnt - 1) * val_k, orig_lbl, val_k, cnt, eff_v)
                    for (_, val_k, _), (orig_lbl, cnt, eff_v) in seen_rows.items()
                    if cnt >= 2
                ]
                dup_items.sort(key=lambda x: x[0], reverse=True)
                total_raw_dup_excess = sum(x[0] for x in dup_items)
                total_eff_dup_excess = sum((x[3] - 1) * x[4] for x in dup_items)
                if dup_items:
                    combined_raw_dedup = full_col_sum - total_raw_dup_excess
                    for excess, orig_lbl, val_k, cnt, _ in dup_items[:5]:
                        single_dedup = full_col_sum - excess
                        net_note = (
                            f"deduplicated net total = {_fmt_money(single_dedup)}"
                            if len(dup_items) == 1
                            else f"removing this duplicate trims {_fmt_money(excess)}"
                        )
                        checks.append(
                            VerificationCheck(
                                category="TABLE_DUPLICATE_ROW_CHECK",
                                summary=(
                                    f"Table {t_idx} contains {cnt} identical rows for '{orig_lbl}' ({_fmt_money(val_k)}) — "
                                    f"potential duplicate line item to verify (potential double-counting of {_fmt_money(excess)} in '{headers[add_col]}'; {net_note})."
                                ),
                                details={
                                    "table": t_idx,
                                    "row": orig_lbl,
                                    "column": headers[add_col],
                                    "value": val_k,
                                    "count": cnt,
                                    "excess_amount": round(excess, 2),
                                    "dedup_total": round(combined_raw_dedup, 2),
                                },
                            )
                        )
                    base_for_reconciled = corrected_totals_by_col.get(add_col, full_col_sum)
                    reconciled_net = base_for_reconciled - total_eff_dup_excess
                    dedup_net_by_col[add_col] = reconciled_net
                    if len(dup_items) >= 2 or add_col in corrected_totals_by_col:
                        stated_g = None
                        if total_row_idx is not None and add_col < len(rows[total_row_idx]):
                            stated_g = parse_scaled_number(rows[total_row_idx][add_col])
                        st_note = f" vs. stated total {_fmt_money(stated_g)}" if stated_g is not None else ""
                        prod_note = (
                            f"applying row-product corrections ({_fmt_money(base_for_reconciled)}) and "
                            if add_col in corrected_totals_by_col
                            else f"raw row sum ({_fmt_money(full_col_sum)}) minus "
                        )
                        checks.append(
                            VerificationCheck(
                                category="TABLE_RECONCILED_NET_TOTAL",
                                summary=(
                                    f"Table {t_idx} '{headers[add_col]}' reconciled net total: after {prod_note}"
                                    f"removing {len(dup_items)} potential duplicate line item(s) totaling {_fmt_money(total_eff_dup_excess)}, "
                                    f"reconciled net total is {_fmt_money(reconciled_net)}{st_note}."
                                ),
                                details={
                                    "table": t_idx,
                                    "column": headers[add_col],
                                    "reconciled_net_total": round(reconciled_net, 2),
                                    "total_dup_excess": round(total_eff_dup_excess, 2),
                                    "dup_count": len(dup_items),
                                    "stated_total": round(stated_g, 2) if stated_g is not None else None,
                                },
                            )
                        )

        # Check 8: Buried negative-margin / underwater rows (matched strictly at the same scale:
        # Total Sales/Revenue vs Total COGS/Cost, OR Unit/Sale Price vs Unit Cost — never mixing scales
        # and never treating Manufacturing/Purchase Price as a selling price).
        if len(seg_rows) >= 2:
            tot_rev_col: int | None = None
            tot_gross_rev_col: int | None = None
            tot_cost_col: int | None = None
            unit_price_col: int | None = None
            unit_cost_col: int | None = None
            _COST_SIDE_PRICE_KEYS = ("manufacturing", "purchase", "buy", "cost", "cogs", "wholesale", "supplier", "vendor", "landed")

            for c_idx in range(1, len(headers)):
                if c_idx in mixed_curr_cols:
                    continue
                h_low = h_lows[c_idx].strip()
                if "%" in h_low or any(k in h_low for k in ("rate", "pct", "percent", "ratio", "share", "mix", "margin")):
                    continue
                is_unit_hdr = "unit" in h_low or "/" in h_low or "per " in h_low

                # Total-scale revenue/sales column (prefer net 'Sales'/'Revenue' over 'Gross Sales')
                if not is_unit_hdr and "price" not in h_low and "cost" not in h_low and "cogs" not in h_low:
                    if h_low in ("sales", "net sales", "revenue", "net revenue", "total revenue", "total sales") or (
                        "revenue" in h_low and "gross" not in h_low
                    ):
                        if tot_rev_col is None:
                            tot_rev_col = c_idx
                    elif "sales" in h_low or "revenue" in h_low:
                        if tot_gross_rev_col is None:
                            tot_gross_rev_col = c_idx

                # Total-scale COGS / total cost column
                if not is_unit_hdr and "price" not in h_low and "revenue" not in h_low and "sales" not in h_low:
                    if tot_cost_col is None and any(k in h_low for k in ("cogs", "cost of goods", "total cost", "direct cost")):
                        tot_cost_col = c_idx

                # Unit-scale selling price column (strictly excludes manufacturing/purchase/cost price)
                if unit_price_col is None and any(k in h_low for k in ("selling price", "unit price", "list price", "sale price", "price")):
                    if not any(ck in h_low for ck in _COST_SIDE_PRICE_KEYS) and "revenue" not in h_low and "sales" not in h_low:
                        unit_price_col = c_idx

                # Unit-scale cost column
                if unit_cost_col is None and (
                    any(k in h_low for k in ("unit cost", "var cost", "variable cost", "landed cost", "manufacturing price", "purchase price"))
                    or (
                        "cost" in h_low
                        and "cogs" not in h_low
                        and "total" not in h_low
                        and "monthly" not in h_low
                        and "price" not in h_low
                        and "revenue" not in h_low
                    )
                ):
                    unit_cost_col = c_idx

            if tot_rev_col is None:
                tot_rev_col = tot_gross_rev_col

            price_col: int | None = None
            cost_col: int | None = None
            p_is_tot = False
            if tot_rev_col is not None and tot_cost_col is not None:
                price_col, cost_col, p_is_tot = tot_rev_col, tot_cost_col, True
            elif unit_price_col is not None and unit_cost_col is not None:
                price_col, cost_col, p_is_tot = unit_price_col, unit_cost_col, False

            if price_col is not None and cost_col is not None:
                qty_col: int | None = None
                if not p_is_tot:
                    for q_i in vol_cols:
                        if q_i not in (price_col, cost_col) and any(k in h_lows[q_i] for k in ("unit", "qty", "quantity", "volume", "sold", "orders", "seats", "shipments", "count")):
                            qty_col = q_i
                            break
                underwater: list[tuple[float, str, float, float, float | None, float]] = []
                for r in seg_rows:
                    if max(price_col, cost_col) < len(r):
                        pv = parse_scaled_number(r[price_col])
                        cv_r = parse_scaled_number(r[cost_col])
                        if pv is not None and cv_r is not None and pv > 0 and cv_r > pv + 1e-6:
                            loss_u = cv_r - pv
                            qv = parse_scaled_number(r[qty_col]) if (qty_col is not None and qty_col < len(r)) else None
                            tot_l = loss_u * qv if (qv is not None and qv > 0) else loss_u
                            underwater.append((tot_l, (r[0] or "").strip("*_` "), pv, cv_r, qv, loss_u))
                if underwater:
                    underwater.sort(key=lambda x: x[0], reverse=True)
                    agg_loss = sum(x[0] for x in underwater)
                    p_hdr = headers[price_col]
                    c_hdr = headers[cost_col]
                    top_desc = "; ".join(
                        (
                            f"'{nm}' ({p_hdr} {_fmt_money(pv)} vs {c_hdr} {_fmt_money(cv_r)} = -{_fmt_money(lu)}/unit x {qv:,.0f} = -{_fmt_money(tl)})"
                            if qv is not None
                            else f"'{nm}' ({p_hdr} {_fmt_money(pv)} vs {c_hdr} {_fmt_money(cv_r)} = -{_fmt_money(lu)})"
                        )
                        for tl, nm, pv, cv_r, qv, lu in underwater[:5]
                    )
                    loss_note = f"; combined negative-margin loss = {_fmt_money(agg_loss)}" if qty_col is not None or len(underwater) >= 2 else ""
                    checks.append(
                        VerificationCheck(
                            category="TABLE_NEGATIVE_MARGIN_ROWS",
                            summary=(
                                f"Table {t_idx} contains {len(underwater)} underwater/negative-margin row(s) where "
                                f"'{headers[cost_col]}' exceeds '{headers[price_col]}': {top_desc}{loss_note}."
                            ),
                            details={
                                "table": t_idx,
                                "count": len(underwater),
                                "rows": [x[1] for x in underwater[:5]],
                                "total_loss": round(agg_loss, 2),
                            },
                        )
                    )

        # Record primary additive monetary total for Cross-Table Reconciliation (Check 9)
        if len(tables) >= 2 and len(seg_rows) >= 2 and not is_truncated_tbl and not is_multi_section:
            for c_idx in range(len(headers) - 1, 0, -1):
                if c_idx in mixed_curr_cols:
                    continue
                h_low = h_lows[c_idx]
                if "%" in h_low or "/" in h_low or "per " in h_low or "unit" in h_low or any(k in h_low for k in ("rate", "pct", "ratio", "margin", "share", "mix", "price", "term")):
                    continue
                fam = ""
                if any(k in h_low for k in ("revenue", "bookings", "sales", "arr")):
                    fam = "revenue"
                elif any(k in h_low for k in ("spend", "cost", "expense", "budget")):
                    fam = "spend"
                if not fam:
                    continue
                c_vals_x = [parse_scaled_number(r[c_idx]) for r in seg_rows if c_idx < len(r)]
                if c_vals_x and len(c_vals_x) == len(seg_rows) and all(v is not None for v in c_vals_x):
                    raw_s_x = sum(v for v in c_vals_x if v is not None)
                    best_s_x = dedup_net_by_col.get(c_idx, corrected_totals_by_col.get(c_idx, raw_s_x))
                    if best_s_x >= 1000.0:
                        p_tags, s_tags = _extract_table_context_tags(text, tbl_pos, headers[c_idx])
                        cross_table_totals.append((t_idx, headers[c_idx], best_s_x, fam, p_tags, s_tags))
                        break

    # Check 9: Cross-Table Monetary Grand-Total Reconciliation across same-family, same-period/scenario tables
    if len(cross_table_totals) >= 2:
        for i in range(len(cross_table_totals)):
            t1, h1, v1, f1, p1, s1 = cross_table_totals[i]
            for j in range(i + 1, len(cross_table_totals)):
                t2, h2, v2, f2, p2, s2 = cross_table_totals[j]
                if f1 != f2 or t1 == t2:
                    continue
                # Skip intentional multi-period (Q3 vs Q4, 2025 vs 2026) or Budget vs Actuals comparisons
                if p1 and p2 and p1.isdisjoint(p2):
                    continue
                if s1 and s2 and s1.isdisjoint(s2):
                    continue
                diff_ct = v1 - v2
                rel_ct = abs(diff_ct) / max(v1, v2)
                if 0.01 < rel_ct < 0.45 and abs(diff_ct) > 50.0:
                    checks.append(
                        VerificationCheck(
                            category="CROSS_TABLE_TOTAL_MISMATCH",
                            summary=(
                                f"Cross-table reconciliation mismatch ({f1}): Table {t1} '{h1}' verified total ({_fmt_money(v1)}) "
                                f"disagrees with Table {t2} '{h2}' verified total ({_fmt_money(v2)}) by {_fmt_money(abs(diff_ct))}."
                            ),
                            details={
                                "table_a": t1,
                                "col_a": h1,
                                "total_a": round(v1, 2),
                                "table_b": t2,
                                "col_b": h2,
                                "total_b": round(v2, 2),
                                "diff": round(abs(diff_ct), 2),
                                "family": f1,
                            },
                        )
                    )

    return checks


def _parse_calendar_date(raw: str) -> datetime.date | None:
    s = (raw or "").strip().rstrip(".,;")
    if not s:
        return None
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        try:
            y, m, d = (int(x) for x in s.split("-"))
            return datetime.date(y, m, d)
        except ValueError:
            return None
    m_named = re.match(r"^([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})$", s)
    if m_named:
        mon = _MONTH_MAP.get(m_named.group(1).lower())
        if mon:
            try:
                return datetime.date(int(m_named.group(3)), mon, int(m_named.group(2)))
            except ValueError:
                return None
    return None


def run_deterministic_verifiers(prompt: str) -> VerificationReport:
    """
    Runs zero-cost ($0) deterministic Python verification on structured tables (Markdown/CSV/TSV).
    Unstructured prose quantitative claims are verified separately via entity-bound
    `cubit_prose_math` (LLM extract -> safe AST compute -> synthesis).
    """
    return VerificationReport(checks=verify_embedded_tables(prompt))


def _scaled_tolerance(target: float, tol_rel: float) -> float:
    """Scales absolute tolerance floor proportionally so tiny targets ($0.01, p=0.0033) never false-match."""
    at = abs(target)
    if at < 0.1:
        return max(0.0005, at * tol_rel)
    if at < 1.0:
        return max(0.005, at * tol_rel)
    if at < 10.0:
        return max(0.05, at * tol_rel)
    return max(0.15, at * tol_rel)


def _strip_non_quant_ids(text: str) -> str:
    """Masks principle IDs (P3.6), HTTP codes (HTTP 202), standards (ASC 606), and labels before numeric matching."""
    return _NON_QUANT_ID_RE.sub(" ", text)


def _extract_output_numbers(text: str) -> list[float]:
    """Extracts all parsed numeric tokens from `text` in one pass for O(N) post-gate matching."""
    if not text:
        return []
    cleaned = _strip_non_quant_ids(text)
    nums: list[float] = []
    for m in _NUM_PRESENT_RE.finditer(cleaned):
        val = parse_scaled_number(m.group(0))
        if val is not None:
            nums.append(val)
    return nums


def _num_in_parsed(target: float, nums: list[float], tol_rel: float = 0.03) -> bool:
    if not nums:
        return False
    tol = _scaled_tolerance(target, tol_rel)
    if abs(target) < 1e-6:
        return any(abs(v) < 1e-6 for v in nums)
    return any(abs(v - target) <= tol for v in nums)


def _num_present_in_text(target: float, text: str, tol_rel: float = 0.03) -> bool:
    """Checks whether `target` appears in `text` (accepting $, €, £, ¥, %, k/M/B scaling, negatives, and rounding)."""
    if not text:
        return False
    cleaned = _strip_non_quant_ids(text)
    tol = _scaled_tolerance(target, tol_rel)
    for m in _NUM_PRESENT_RE.finditer(cleaned):
        val = parse_scaled_number(m.group(0))
        if val is None:
            continue
        if abs(target) < 1e-6:
            if abs(val) < 1e-6:
                return True
            continue
        if abs(val - target) <= tol:
            return True
    return False


def verify_output_against_checks(output_text: str, report: VerificationReport | None) -> list[str]:
    """
    Post-generation deterministic neuro-symbolic gate across ALL verifier categories:
    Confirms the model's response preserved high-confidence verified figures from `report`
    instead of silently omitting them or repeating a bogus stated total.
    Returns a list of specific discrepancy messages (empty if compliant).
    """
    if not report or not report.checks or not (output_text or "").strip():
        return []
    issues: list[str] = []
    out_low = output_text.lower()
    out_nums = _extract_output_numbers(output_text)

    def _has(val: float, tol_rel: float = 0.03) -> bool:
        return _num_in_parsed(val, out_nums, tol_rel=tol_rel)

    for chk in report.checks:
        cat = chk.category
        det = chk.details or {}
        if cat == "TABLE_SUM_MISMATCH":
            actual_s = det.get("actual_sum")
            stated_ref = det.get("stated_total", det.get("claimed_total", 0))
            if isinstance(actual_s, (int, float)) and not _has(actual_s, tol_rel=0.02):
                issues.append(
                    f"Missing verified Table {det.get('table', 1)} true sum ({actual_s:,.2f}) for '{det.get('column', '')}' "
                    f"(stated/claimed total {stated_ref:,.2f} is wrong by {det.get('diff', 0):+,.2f})."
                )
        elif cat == "TABLE_WEIGHTED_AVG_MISMATCH":
            tw = det.get("true_weighted_pct")
            if isinstance(tw, (int, float)) and not _has(tw, tol_rel=0.04):
                issues.append(
                    f"Missing verified volume-weighted average ({tw:.2f}%) for Table {det.get('table', 1)} '{det.get('column', '')}' (stated {det.get('stated_pct', 0):.2f}% is wrong)."
                )
        elif cat == "TABLE_CORRECTED_TOTAL":
            ctot = det.get("corrected_total")
            if isinstance(ctot, (int, float)) and ctot > 0 and not _has(ctot, tol_rel=0.02):
                issues.append(
                    f"Missing verified product-corrected Table {det.get('table', 1)} grand total ({_fmt_money(ctot)})."
                )
        elif cat == "TABLE_ROW_PRODUCT_MISMATCH":
            exp = det.get("expected")
            if isinstance(exp, (int, float)) and exp > 0 and not _has(exp, tol_rel=0.03):
                issues.append(
                    f"Missing verified corrected row product for '{det.get('row', '')}' ({_fmt_money(exp)} vs stated {_fmt_money(det.get('stated', 0))})."
                )
        elif cat == "SIMPSONS_PARADOX_TABLE":
            if not any(k in out_low for k in ("simpson", "mix shift", "every segment", "every individual segment", "all segments declined", "each segment declined", "both queues", "every queue")):
                issues.append("Failed to call out Simpson's Paradox / segment-level reversal verified in the table.")
        elif cat == "TABLE_SHARE_PERCENT_MISMATCH":
            ash = det.get("actual_share_sum")
            esh = det.get("expected_share_pct")
            target_sh = esh if isinstance(esh, (int, float)) else ash
            if isinstance(target_sh, (int, float)) and not _has(target_sh, tol_rel=0.04):
                issues.append(
                    f"Missing verified Table {det.get('table', 1)} true share percentage ({target_sh:.1f}%)."
                )
        elif cat == "TABLE_MIXED_CURRENCY_SUM":
            if not any(k in out_low for k in ("currency", "currencies", "fx", "exchange rate", "convert", "conversion", "usd", "eur", "gbp")):
                issues.append(
                    f"Failed to flag mixed currencies ({', '.join(det.get('currencies') or [])}) in Table {det.get('table', 1)} '{det.get('column', '')}'."
                )
        elif cat == "TABLE_DUPLICATE_ROW_CHECK":
            ex = det.get("excess_amount")
            r_lbl = str(det.get("row") or "").lower()
            if not (
                any(k in out_low for k in ("duplicate", "double-count", "double count", "listed twice", "repeated", "twice"))
                or (isinstance(ex, (int, float)) and ex > 0 and _has(ex, tol_rel=0.03) and (not r_lbl or r_lbl in out_low))
            ):
                issues.append(
                    f"Failed to flag duplicate Table {det.get('table', 1)} row '{det.get('row', '')}' (excess {_fmt_money(ex or 0)})."
                )
        elif cat == "TABLE_RECONCILED_NET_TOTAL":
            rnt = det.get("reconciled_net_total")
            if isinstance(rnt, (int, float)) and rnt > 0 and not _has(rnt, tol_rel=0.02):
                issues.append(
                    f"Missing verified Table {det.get('table', 1)} fully reconciled net total ({_fmt_money(rnt)})."
                )
        elif cat == "TABLE_NEGATIVE_MARGIN_ROWS":
            tl_nm = det.get("total_loss")
            rows_nm = det.get("rows") or []
            if not (
                any(k in out_low for k in ("negative margin", "underwater", "below cost", "loss-making", "loses", "losing", "cost exceeds"))
                or (isinstance(tl_nm, (int, float)) and tl_nm > 0 and _has(tl_nm, tol_rel=0.05))
                or any(str(rn).lower() in out_low for rn in rows_nm if rn)
            ):
                issues.append(
                    f"Failed to flag {det.get('count', 1)} negative-margin/underwater row(s) in Table {det.get('table', 1)} (total loss {_fmt_money(tl_nm or 0)})."
                )
        elif cat == "CROSS_TABLE_TOTAL_MISMATCH":
            diff_x = det.get("diff")
            ta_x = det.get("total_a")
            tb_x = det.get("total_b")
            if isinstance(diff_x, (int, float)) and diff_x > 0 and not (
                _has(diff_x, tol_rel=0.04)
                or (isinstance(ta_x, (int, float)) and isinstance(tb_x, (int, float)) and _has(ta_x, tol_rel=0.02) and _has(tb_x, tol_rel=0.02))
            ):
                issues.append(
                    f"Missing cross-table total reconciliation mismatch ({_fmt_money(diff_x)} gap between Table {det.get('table_a', 1)} and Table {det.get('table_b', 2)})."
                )
        elif cat == "PROSE_CALC":
            if not det.get("has_discrepancy"):
                continue
            ent = str(det.get("entity") or "Subject")
            met = str(det.get("metric") or "calculation")
            comp = det.get("computed_value")
            claimed = det.get("claimed_value")
            if isinstance(comp, (int, float)) and not isinstance(comp, bool):
                comp_f = float(comp)
                matched = _has(comp_f, tol_rel=0.04)
                if not matched and 0.0 < abs(comp_f) < 1.0:
                    matched = _has(comp_f * 100.0, tol_rel=0.04)
                # Negative deltas (e.g., -13 days remaining) are naturally phrased as "missed by 13 days" / "closed 13 days ago"
                if not matched and comp_f < 0:
                    formula_s = str(det.get("formula") or "").lower()
                    is_delta_metric = (
                        "date_diff_days" in formula_s
                        or any(k in met.lower() for k in ("day", "deadline", "notice", "remaining", "delta", "shortfall", "deficit", "variance"))
                    )
                    has_neg_phrase = any(
                        k in out_low
                        for k in ("ago", "missed", "past", "overdue", "expired", "closed", "lapsed", "behind", "deficit", "shortfall", "negative", "late")
                    )
                    if is_delta_metric and has_neg_phrase:
                        matched = _has(abs(comp_f), tol_rel=0.04)
                if not matched:
                    claim_note = f" (not claimed {claimed})" if claimed is not None else ""
                    issues.append(
                        f"Missing verified prose calculation for {ent} — {met}: computed {comp_f:g}{claim_note}."
                    )
            elif isinstance(comp, str) and comp.strip():
                comp_s = comp.strip()
                matched_date = comp_s in output_text
                if not matched_date:
                    parsed_d = _parse_calendar_date(comp_s)
                    if parsed_d is not None:
                        alt_fmts = (
                            f"{parsed_d.strftime('%B')} {parsed_d.day}, {parsed_d.year}",
                            f"{parsed_d.strftime('%b')} {parsed_d.day}, {parsed_d.year}",
                        )
                        matched_date = any(af.lower() in out_low for af in alt_fmts)
                if not matched_date:
                    claim_note = f" (not claimed {claimed})" if claimed is not None else ""
                    issues.append(
                        f"Missing verified prose date calculation for {ent} — {met}: computed {comp_s}{claim_note}."
                    )
    return issues
