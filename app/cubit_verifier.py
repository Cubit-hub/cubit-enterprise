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

_NON_ENTITY_NOUNS = frozenset({
    "dollars", "dollar", "usd", "euros", "euro", "cents", "cent", "pounds",
    "seconds", "second", "minutes", "minute", "mins", "min",
    "hours", "hour", "hrs", "hr", "days", "day", "weeks", "week", "wks",
    "months", "month", "mos", "years", "year", "yrs", "percent", "pct",
    "times", "points", "basis",
})

_TIME_UNIT_ADJS = (
    r"(?:monthly|daily|annual|weekly|quarterly|total|active|all|incoming|outgoing|"
    r"scanned|tested|monitored|processed|logged|flagged|sampled|recorded|valid|unique|"
    r"enterprise|customer|employee|patient|production|self-serve|paid|free|mobile|desktop)\s+"
)


_WORD_SUFFIX_MULT = {
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
}
_WORD_SUFFIX_RE = re.compile(r"\s*\b(thousand|million|billion)\b$", flags=re.IGNORECASE)
_CURRENCY_CHARS_RE = re.compile(r"[\$\u20ac\u00a3\u00a5]")

# Precompiled module-level regexes for all deterministic verifiers (avoids per-call recompile overhead on large docs)
_BAYES_SENS_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?)\s*%\s*(?:sensitivity|true[\s-]positive\s+rate|recall)|(?:sensitivity|true[\s-]positive\s+rate|recall)\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*%)",
    flags=re.IGNORECASE,
)
_BAYES_SPEC_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?)\s*%\s*(?:specificity|true[\s-]negative\s+rate)|(?:specificity|true[\s-]negative\s+rate)\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*%)",
    flags=re.IGNORECASE,
)
_BAYES_PREV_RE = re.compile(
    r"(?:"
    r"(?:occurs?\s+in|base\s*rate|prevalence|incidence|true\s+[a-z-]+\s+rate)"
    r"\s*(?:(?:is|of|=|:|at)\s+)?(?:only\s+|roughly\s+|about\s+|around\s+|approximately\s+|~)?(?:in\s+)?"
    r"(\d+(?:\.\d+)?)\s*%"
    r"|"
    r"(\d+(?:\.\d+)?)\s*%\s*(?:base\s*rate|prevalence|incidence|of\s+(?:(?:all|monthly|daily|annual|total|scanned|tested)\s+)?[a-z]{3,}s\b)"
    r")",
    flags=re.IGNORECASE,
)
_BAYES_POP_RE = re.compile(
    rf"(?<!\$)\b(\d{{1,3}}(?:,\d{{3}})+|\d+(?:\.\d+)?\s*[kKmM])\s+(?:{_TIME_UNIT_ADJS}){{0,2}}([a-z]{{3,}}s)\b",
    flags=re.IGNORECASE,
)
_HR_BURN_RE = re.compile(r"(\$[\d.,]+[kKmMbB]?)\s*(?:/|per\s+)(?:hour|hr)\b", flags=re.IGNORECASE)
_CAP_RE = re.compile(
    r"(?:cap(?:ped)?|budget|limit|ceiling)[^$.\n]{0,45}(\$[\d.,]+[kKmMbB]?)|(\$[\d.,]+[kKmMbB]?)\s+(?:[a-z0-9-]+\s+){0,3}(?:cap|ceiling|limit)\b",
    flags=re.IGNORECASE,
)
_MO_BUDGET_RE = re.compile(
    r"(\$[\d.,]+[kKmMbB]?)\s*(?:/|per\s+)(?:month|mo)\b[^.\n]{0,35}?(?:budget|cap|limit|llm|spend|cost|cloud)?",
    flags=re.IGNORECASE,
)
_DAILY_VOL_RE = re.compile(
    r"(?<!\$)\b(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?\s*[kKmM]?)\s+(?:[a-z-]+\s+){0,2}([a-z]{3,}s?)\s*(?:/|per\s+)day\b",
    flags=re.IGNORECASE,
)
_CASH_RE = re.compile(
    r"(?:(?:have|hold|with)\s+(\$[\d.,]+[kKmMbB]?)\s+(?:in\s+)?cash(?:\s+left|\s+on\s+hand)?|cash(?:\s+on\s+hand|\s+balance|\s+reserves?)?\s+(?:is|of|at|=|:)\s*(\$[\d.,]+[kKmMbB]?))",
    flags=re.IGNORECASE,
)
_MO_BURN_RE = re.compile(
    r"(?:burn(?:ing)?|net\s+burn\s+of)\s+(\$[\d.,]+[kKmMbB]?)\s*(?:/|per\s+)(?:month|mo)\b",
    flags=re.IGNORECASE,
)
_COV_RE = re.compile(
    r"min(?:imum)?[\s-]cash\s+covenant\s*(?:of|at|is|=|:)?\s*\(?(\$[\d.,]+[kKmMbB]?)\)?",
    flags=re.IGNORECASE,
)
_SLA_RE = re.compile(r"\b(99\.\d+)\s*%\s*(?:monthly\s+)?(?:uptime|availability|sla)\b", flags=re.IGNORECASE)
_NEED_RE = re.compile(
    r"(?:need|require|requires|required|target(?:ing)?\s+of|shortfall\s+of|raise|bring\s+in)\s+(?:at\s+least\s+)?(\$[\d.,]+[kKmMbB]?)\s+(?:in\s+)?(?:fresh\s+|new\s+|upfront\s+|net\s+)?(?:cash|funding|capital|inflow|revenue|arr)?",
    flags=re.IGNORECASE,
)
_OFFER_RE = re.compile(
    r"(?:discount|prepay|wire|offer(?:s|ing)?|bring|yields?|generates?)\s*(?:\(\s*)?(\$[\d.,]+[kKmMbB]?)\s*(?:cash|upfront|today|wire)?",
    flags=re.IGNORECASE,
)
_PCT_DISC_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*%\s*(?:discount|credit|penalty|fee|reduction|cut|rebate)\b",
    flags=re.IGNORECASE,
)
_POOL_RE = re.compile(
    r"(?:across|on|of|have|with|totaling|representing|covering)\s+(?:currently\s+)?"
    r"(\$[\d.,]+[kKmMbB]?)\s*(?:/\s*(?:month|mo|year|yr)\s+)?"
    r"(?:in\s+|of\s+)?"
    r"(?:enterprise\s+|monthly\s+|annual\s+|total\s+|renewing\s+|upcoming\s+|active\s+){0,2}"
    r"(?:mrr|arr|renewals|contracts|revenue|spend|volume|exposure|bookings)\b",
    flags=re.IGNORECASE,
)
_DAY_BURN_RE = re.compile(r"(\$[\d.,]+[kKmMbB]?)\s*(?:/|per\s+)(?:day|daily)\b", flags=re.IGNORECASE)
_VARIANTS_RE = re.compile(
    r"\b(\d{1,3})\s+(?:[a-z-]+\s+){0,2}(?:variants?|arms?|variations?|cohorts?|hypotheses|tests)\b",
    flags=re.IGNORECASE,
)
_PVAL_RE = re.compile(r"\bp\s*(?:=|<|<=)\s*(0?\.\d+)\b", flags=re.IGNORECASE)
_CAC_RE = re.compile(r"\bcac\b[^$.\n]{0,20}(\$[\d.,]+[kKmMbB]?)", flags=re.IGNORECASE)
_GM_RE = re.compile(
    r"(?:gross\s+margin\s*(?:is|of|=|:)?\s*(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*gross\s+margin)",
    flags=re.IGNORECASE,
)
_ARPU_RE = re.compile(
    r"(?:monthly\s+(?:arpu|arpa|mrr|revenue\s+per\s+customer)\s*(?:is|of|=|:)?\s*(\$[\d.,]+[kKmMbB]?)|(\$[\d.,]+[kKmMbB]?)\s*(?:/|per\s+)(?:month|mo)\s+(?:arpu|arpa))",
    flags=re.IGNORECASE,
)
_RATE_CTX_RE = re.compile(r"\$[\d.,]+[kKmMbB]?\s*(?:/|per\s+)(?:year|yr|month|mo)\b", flags=re.IGNORECASE)
_CONTRACT_1_RE = re.compile(
    r"\b(\d{1,2})\s*[-\s]?(month|mo|year|yr)s?\s+(?:[a-z-]+\s+){0,3}(\$[\d.,]+[kKmMbB]?)\s+(?:[a-z-]+\s+){0,2}(?:contract|commitment|agreement|reservation|deal)\b",
    flags=re.IGNORECASE,
)
_CONTRACT_2_RE = re.compile(
    r"(\$[\d.,]+[kKmMbB]?)\s+(?:for\s+a\s+|over\s+(?:a\s+)?)(\d{1,2})\s*[-\s]?(month|mo|year|yr)s?\s+(?:[a-z-]+\s+){0,2}(?:contract|commitment|agreement|reservation|deal)\b",
    flags=re.IGNORECASE,
)
_CHURN_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?)\s*%\s*(?:monthly|per[\s-]month|/mo(?:nth)?)\s+(?:logo\s+|customer\s+|gross\s+)?churn"
    r"|monthly\s+(?:logo\s+|customer\s+|gross\s+)?churn\s*(?:is|of|=|:|at)\s*(\d+(?:\.\d+)?)\s*%)",
    flags=re.IGNORECASE,
)
_LIFT_RE = re.compile(
    r"\bfrom\s+(\d+(?:\.\d+)?)\s*%\s+to\s+(\d+(?:\.\d+)?)\s*%\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*%\s*(?:relative\s+)?(?:lift|gain|increase|jump|drop|decrease|decline|change)\b",
    flags=re.IGNORECASE,
)
_DEADLINE_RE = re.compile(
    r"(?:"
    r"(?:requires?|must\s+[a-z]+|deadline|due|go-live|live\b|launch|attestation|audit)[^.\n]{0,55}?\b(?:in|within)\s+(\d{1,3})\s*(days?|weeks?)\b"
    r"|\b(\d{1,3})[-\s](day|week)\s+(?:[a-z0-9-]+\s+){0,3}(?:deadline|cutoff|requirement|audit|go-live|launch|target)\b"
    r")",
    flags=re.IGNORECASE,
)
_TIMELINE_CAND_RE = re.compile(
    r"\b(migrates?|remediation|remediate|ships?|delivers?|completes?|takes?|ready|available|patch(?:ing)?|rollout|implementation|for\s+another)\s+"
    r"(?:in|takes?|within|for\s+another|of|at\s+least)?\s*(?:at\s+least\s+|roughly\s+|about\s+|another\s+)?"
    r"(\d{1,3})(?:\s*[-–—]\s*(\d{1,3}))?\s*(days?|weeks?|months?)\b",
    flags=re.IGNORECASE,
)
_MD_SEP_RE = re.compile(r"^:?-{1,}:?$")
_FENCED_BLOCK_RE = re.compile(r"```(csv|tsv)?\s*\n(.*?)```", flags=re.IGNORECASE | re.DOTALL)
_COL_WORD_RE = re.compile(r"[a-z]{3,}")
_TABLE_DISC_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*%\s*(?:discount|reduction|cut|rebate)\b", flags=re.IGNORECASE)
_MONEY_TOK = r"[\$\u20ac\u00a3]\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kKmMbB])\b)?"
_CONC_DIRECT_RE = re.compile(
    rf"(?:single|largest|top|biggest|one|key)\s+(?:[a-z0-9-]+\s+){{0,2}}"
    rf"(?:customer|client|account|vendor|supplier|partner|buyer|carrier)[^.\n$\u20ac\u00a3]{{0,45}}({_MONEY_TOK})"
    rf"[^.\n$\u20ac\u00a3]{{0,45}}(?:out\s+of(?:\s+(?:our|the))?|of\s+(?:our|total|annual|the)?)\s*(?:(?:total|annual|monthly|combined|overall)\s+){{0,2}}({_MONEY_TOK})"
    rf"\s+(?:in\s+|of\s+)?(?:[a-z0-9-]+\s+){{0,3}}(?:arr|mrr|revenue|sales|spend|bookings)\b",
    flags=re.IGNORECASE,
)
_CONC_SHORT_RE = re.compile(
    rf"({_MONEY_TOK})\s+(?:out\s+of(?:\s+(?:our|the))?|of\s+(?:our|total|the))\s*(?:(?:total|annual|monthly|combined|overall)\s+){{0,2}}({_MONEY_TOK})"
    rf"\s+(?:in\s+|of\s+)?(?:[a-z0-9-]+\s+){{0,3}}(?:arr|mrr|revenue|sales|spend|bookings)\b",
    flags=re.IGNORECASE,
)
_FIXED_COST_RE = re.compile(
    rf"(?:fixed\s+(?:monthly\s+|annual\s+|overhead\s+|operating\s+)?costs?\s*(?:are|is|of|=|:|at)\s*({_MONEY_TOK})"
    rf"|({_MONEY_TOK})\s+(?:in\s+)?fixed\s+(?:monthly\s+|annual\s+|overhead\s+)?costs?)",
    flags=re.IGNORECASE,
)
_UNIT_PRICE_RE = re.compile(
    rf"(?:selling\s+|unit\s+|sale\s+)?price\s*(?:is|of|=|:|at)\s*({_MONEY_TOK})(?:\s*(?:/|per\s+)(?:unit|item|widget|order|seat|license|subscription|box))?",
    flags=re.IGNORECASE,
)
_UNIT_VAR_COST_RE = re.compile(
    rf"(?:variable\s+(?:unit\s+)?cost|unit\s+(?:variable\s+)?cost|marginal\s+cost|unit\s+cogs|cogs\s+per\s+unit)\s*(?:is|of|=|:|at)\s*({_MONEY_TOK})",
    flags=re.IGNORECASE,
)
_COMPOUND_YRS_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*%\s+(?:annual|yearly|per[\s-]year)\s+"
    r"(growth|increase|cagr|return|inflation|attrition|churn|decline|reduction|erosion)"
    r"\s+(?:for|over)\s+(\d{1,2})\s+years?\b[^.\n%]{0,60}?"
    r"(?:totals?|equals?|reaches?|means?|delivers?|yields?|is\s+(?:a\s+)?|cuts?[^.\n%]{0,20}?(?:by\s+)?|grows?[^.\n%]{0,20}?(?:by\s+)?|compounds?\s+to)\s*"
    r"(?:roughly\s+|about\s+|around\s+|only\s+|a\s+)?([+-]?\d+(?:\.\d+)?)\s*%",
    flags=re.IGNORECASE,
)
_MARGIN_CLAIM_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*%\s+(?:gross\s+|profit\s+)?margin\b",
    flags=re.IGNORECASE,
)
_MARGIN_REV_RE = re.compile(
    rf"(?:(?:selling\s+|sale\s+|unit\s+)?price|revenue)\s*(?:is|of|=|:|at)\s*({_MONEY_TOK})",
    flags=re.IGNORECASE,
)
_MARGIN_COGS_RE = re.compile(
    rf"(?:unit\s+cost|variable\s+cost|cogs|cost\s+of\s+goods|direct\s+cost|costs?\s+us)\s*(?:is|of|=|:|at)?\s*({_MONEY_TOK})",
    flags=re.IGNORECASE,
)
_SHARE_HEADER_KEYS = ("share", "mix", "allocation", "% of", "weight", "split", "portion")
_GENERIC_DUP_ROW_LABELS = frozenset({"", "other", "misc", "miscellaneous", "n/a", "tbd", "item", "line", "row", "tier", "subtotal", "total"})
_NDR_START_RE = re.compile(
    rf"(?:starting|beginning|opening|initial)\s+(?:arr|mrr|revenue)\s*(?:was|is|of|=|:|at)?\s*({_MONEY_TOK})",
    flags=re.IGNORECASE,
)
_NDR_EXP_RE = re.compile(
    rf"(?:expansion(?:\s+arr|\s+mrr|\s+revenue)?\s*(?:was|is|of|=|:|at)?\s*({_MONEY_TOK})|({_MONEY_TOK})\s+(?:in\s+)?expansion)",
    flags=re.IGNORECASE,
)
_NDR_CHURN_RE = re.compile(
    rf"(?:(?:churn(?:\s+and\s+contraction|\s*/\s*contraction)?|contraction(?:\s+and\s+churn)?)\s*(?:was|is|of|=|:|at)?\s*({_MONEY_TOK})|({_MONEY_TOK})\s+(?:in\s+)?(?:churn|contraction))",
    flags=re.IGNORECASE,
)
_NDR_CLAIM_RE = re.compile(
    r"(?:(?:ndr|nrr|net\s+(?:dollar|revenue)\s+retention)\s*(?:is|of|=|:|at|hit|reached)?\s*(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*(?:ndr|nrr|net\s+(?:dollar|revenue)\s+retention))",
    flags=re.IGNORECASE,
)
_MRR_AMT_RE = re.compile(
    rf"(?:(?:current|total|monthly|our)\s+mrr\s*(?:is|of|=|:|at)?\s*({_MONEY_TOK})|({_MONEY_TOK})\s+(?:in\s+)?(?:monthly\s+)?mrr\b)",
    flags=re.IGNORECASE,
)
_ARR_AMT_RE = re.compile(
    rf"(?:(?:current|total|annual|claimed|reported|our)\s+arr\s*(?:is|of|=|:|at)?\s*({_MONEY_TOK})|({_MONEY_TOK})\s+(?:in\s+)?(?:annual\s+)?arr\b)",
    flags=re.IGNORECASE,
)
_ROI_INV_RE = re.compile(
    rf"(?:upfront\s+(?:investment|cost|spend|capex|implementation\s+cost)|initial\s+(?:investment|cost))\s*(?:is|of|=|:|at)?\s*({_MONEY_TOK})",
    flags=re.IGNORECASE,
)
_ROI_BEN_RE = re.compile(
    rf"(?:(annual|yearly|monthly)\s+(?:net\s+)?(?:savings?|benefit|return|gain)\s*(?:is|are|of|=|:|at)?\s*({_MONEY_TOK})|({_MONEY_TOK})\s*(?:/|per\s+)(year|yr|month|mo)\s+(?:in\s+)?(?:net\s+)?(?:savings?|benefit))",
    flags=re.IGNORECASE,
)
_ROI_PAYBACK_CLAIM_RE = re.compile(
    r"(?:payback(?:\s+period)?\s*(?:is|of|=|:|in)?\s*(\d+(?:\.\d+)?)\s*(months?|mos?|years?|yrs?)|(\d+(?:\.\d+)?)[-\s](month|year)\s+payback)",
    flags=re.IGNORECASE,
)
_ROI_PCT_CLAIM_RE = re.compile(
    r"(?:(?:year[\s-]?1|first[\s-]year|annual)\s+roi\s*(?:is|of|=|:|at)?\s*([+-]?\d+(?:\.\d+)?)\s*%|([+-]?\d+(?:\.\d+)?)\s*%\s*(?:year[\s-]?1|first[\s-]year|annual)\s+roi)",
    flags=re.IGNORECASE,
)
_QUEUE_CAP_RE = re.compile(
    r"\b(\d{1,5})\s+(?:[a-z-]+\s+){0,2}(?:agents?|reps?|workers?|operators?|engineers?|nodes?|servers?|lines?|specialists?)\b[^.\n]{0,40}?"
    r"(?:each\s+|can\s+)?(?:handl(?:e|ing)|process(?:ing)?|resolv(?:e|ing)|serv(?:e|ing)|complet(?:e|ing)|capacity\s+of)\s+"
    r"(?:up\s+to\s+|at\s+most\s+)?(\d{1,5}(?:,\d{3})*)\s+(?:[a-z-]+\s+)?(?:tickets?|orders?|calls?|requests?|claims?|cases?|units?|tasks?)\s*(?:/|per\s+)(hour|hr|day)\b",
    flags=re.IGNORECASE,
)
_QUEUE_ARRIVAL_RE = re.compile(
    r"\b(?:incoming|arriving|inbound|demand|volume|receiving|receive)\s+(?:(?:demand|volume|load|traffic)\s+)?(?:is\s+|of\s+|at\s+)?(\d{1,6}(?:,\d{3})*)\s+"
    r"(?:[a-z-]+\s+)?(?:tickets?|orders?|calls?|requests?|claims?|cases?|units?|tasks?)\s*(?:/|per\s+)(hour|hr|day)\b",
    flags=re.IGNORECASE,
)
_RAW_RATIO_CLAIM_RE = re.compile(
    r"\b(\d{1,6}(?:,\d{3})*)\s+out\s+of\s+(\d{1,7}(?:,\d{3})*)\s+(?:[a-z-]+\s+){1,5}\(\s*(\d+(?:\.\d+)?)\s*%\s*\)",
    flags=re.IGNORECASE,
)
_STACKED_DISC_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s*(?:\+|and|then|followed\s+by)\s*(\d+(?:\.\d+)?)\s*%"
    r"(?:\s*(?:\+|and|then|followed\s+by)\s*(\d+(?:\.\d+)?)\s*%)?"
    r"[^.\n]{0,55}?(?:stacked|sequential|cascading|combined|total|cumulative)\s+"
    r"(?:discounts?|reductions?|cuts?|markdowns?|rebates?)[^.\n]{0,40}?"
    r"(?:=|equals?|is|of|gives?|giving|total(?:ing|s)?|yields?)\s*(\d+(?:\.\d+)?)\s*%",
    flags=re.IGNORECASE,
)
_STACKED_DISC_ALT_RE = re.compile(
    r"(?:stacked|sequential|cascading)\s+(?:discounts?|reductions?|markdowns?)\s+(?:of\s+)?"
    r"(\d+(?:\.\d+)?)\s*%\s*(?:\+|,|and|then)\s*(\d+(?:\.\d+)?)\s*%"
    r"(?:\s*(?:\+|,|and|then)\s*(\d+(?:\.\d+)?)\s*%)?"
    r"[^.\n]{0,55}?(?:=|equals?|is|gives?|giving|total(?:ing|s)?|means?)\s*(\d+(?:\.\d+)?)\s*%",
    flags=re.IGNORECASE,
)
_DROP_REBOUND_RE = re.compile(
    r"(?:dropped|fell|declined|cut|reduced|down)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%[^.\n]{0,50}?"
    r"(?:then\s+)?(?:rose|grew|increased|rebounded|recovered|up|raised)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%"
    r"[^.\n]{0,50}?(?:break[\s-]?even|back\s+to\s+(?:even|original|baseline|100%|zero)|0%\s+net|net\s+zero|unchanged|flat)",
    flags=re.IGNORECASE,
)
_CURR_CODE_MAP = {"$": "USD", "\u20ac": "EUR", "\u00a3": "GBP", "\u00a5": "JPY"}
_NON_QUANT_ID_RE = re.compile(
    r"(?:\b(?:P\d+\.\d+|G\d+|Pr\d+|UUIDv\d+|TLS\s*1\.\d+|v\d+\.\d+(?:\.\d+)?)\b"
    r"|\b(?:HTTP|SOC|ISO|ASC|IFRS|GDPR|SOX|PCI|RFC|Section|Sec\.|Phase|Tier|Step|Tripwire|Table|Retry|SKU|Part|Batch|QueueTier|Workstream|Region|Clinic|EnterpriseAcct)\s*[-#]?\s*\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)*\b)",
    flags=re.IGNORECASE,
)
# Non-financial deterministic verifier regexes (v6.3.0): calendar notice windows, 24/7 shift coverage, cross-doc conflicts
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_DATE_ATOM = r"(?:\d{4}-\d{2}-\d{2}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4})"
_TODAY_DATE_RE = re.compile(
    rf"(?:today(?:'s\s+date)?\s*(?:is|:)?|as\s+of|current\s+date\s*(?:is|:)?)\s*({_DATE_ATOM})",
    flags=re.IGNORECASE,
)
_RENEWAL_DATE_RE = re.compile(
    rf"(?:(?:auto[-\s]?renews?|renews?|renewal\s+date|expires?|expiration\s+date|term\s+ends?|contract\s+ends?)\s*(?:on|is|:)?)\s*({_DATE_ATOM})",
    flags=re.IGNORECASE,
)
_NOTICE_DAYS_RE = re.compile(
    r"(?:requires?\s+(?:at\s+least\s+)?(\d{1,3})\s*[-\s]?days?(?:'|s)?\s+(?:prior\s+)?(?:written\s+)?notice|(\d{1,3})[-\s]days?(?:'|s)?\s+(?:prior\s+)?(?:written\s+)?(?:cancellation|non-renewal|termination|advance|prior)?\s*notice)",
    flags=re.IGNORECASE,
)
_STAFF_COUNT_RE = re.compile(
    r"\b(\d{1,4})\s+(?:full[-\s]?time\s+|on[-\s]?call\s+)?(?:engineers?|nurses?|clinicians?|analysts?|operators?|guards?|technicians?|staff|specialists?|sres?|dispatchers?|reps?|agents?)\b",
    flags=re.IGNORECASE,
)
_STAFF_MAX_HRS_RE = re.compile(
    r"(?:max(?:imum)?\s+|capped\s+at\s+|up\s+to\s+|working\s+(?:at\s+most\s+)?|limited\s+to\s+)(\d{1,3}(?:\.\d+)?)\s*(?:hours?|hrs?)\s*(?:/|per\s+)week\b",
    flags=re.IGNORECASE,
)
_STAFF_24_7_RE = re.compile(r"\b24\s*/\s*7\b|24\s+hours\s+a\s+day[^.\n]{0,20}7\s+days", flags=re.IGNORECASE)
_STAFF_CONCURRENT_RE = re.compile(
    r"(?:at\s+least|minimum(?:\s+of)?|require[sd]?\s+(?:a\s+minimum\s+of\s+)?|must\s+have)\s+(\d{1,3})\s+(?:concurrent\s+|simultaneous\s+)?(?:staff|people|engineers?|nurses?|clinicians?|analysts?|operators?|guards?|technicians?|sres?|specialists?|dispatchers?)\s+(?:on\s+duty|per\s+shift|at\s+all\s+times|simultaneously|concurrently)",
    flags=re.IGNORECASE,
)
_CROSS_DOC_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("payment terms", re.compile(r"\bnet\s*[-\s]?(\d{1,3})\b", flags=re.IGNORECASE)),
    ("breach notification window", re.compile(r"\b(?:breach|incident)\s+notif(?:ication|y)[^.\n]{0,35}?(?:within\s+)?(\d{1,3})\s*(hours?|hrs?|days?)\b", flags=re.IGNORECASE)),
    ("cure period", re.compile(r"\bcure\s+period[^.\n]{0,25}?(?:of\s+)?(\d{1,3})\s*(days?|hours?)\b", flags=re.IGNORECASE)),
    ("data retention period", re.compile(r"\bdata\s+retention[^.\n]{0,30}?(?:of\s+|for\s+|period\s+of\s+)?(\d{1,4})\s*(days?|months?|years?)\b", flags=re.IGNORECASE)),
    ("liability cap", re.compile(r"\bliability\s+cap[^.\n]{0,35}?(?:of\s+|at\s+|to\s+)?(?:(\d{1,2})\s*months?|([\$\u20ac\u00a3]\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:thousand|million|[kKmM])\b)?))", flags=re.IGNORECASE)),
    ("uptime SLA", re.compile(r"\b(99\.\d{1,4})\s*%\s*(?:monthly\s+|annual\s+)?(?:uptime|availability|sla)\b", flags=re.IGNORECASE)),
)
_CHANGE_CONTRAST_RE = re.compile(r"\b(?:from|instead\s+of|rather\s+than|versus|vs\.?|changed\s+to|reduced\s+to|increased\s+to|up\s+from|down\s+from)\b", flags=re.IGNORECASE)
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
# 3. General Pattern Verifiers (Base-Rate Bayes, Burn Clocks, Unit Ceilings, Tables)
# ---------------------------------------------------------------------------
def verify_base_rate_ppv(text: str) -> list[VerificationCheck]:
    """Computes exact Bayesian PPV & false-positive counts when sensitivity/specificity + base rate appear."""
    checks: list[VerificationCheck] = []
    if not text or "%" not in text:
        return checks

    sens_m = _BAYES_SENS_RE.search(text)
    if not sens_m:
        return checks
    spec_m = _BAYES_SPEC_RE.search(text)
    if not spec_m:
        return checks

    sens = float(sens_m.group(1) or sens_m.group(2)) / 100.0
    spec = float(spec_m.group(1) or spec_m.group(2)) / 100.0
    if not (0.0 < sens <= 1.0 and 0.0 < spec <= 1.0):
        return checks

    prev_m = _BAYES_PREV_RE.search(text)
    if not prev_m:
        return checks
    prev = float(prev_m.group(1) or prev_m.group(2)) / 100.0
    if not (0.0 < prev < 0.5):
        return checks

    pop = 100000.0
    pop_found = False
    for pm in _BAYES_POP_RE.finditer(text):
        noun = pm.group(2).lower()
        if noun in _NON_ENTITY_NOUNS:
            continue
        cand = parse_scaled_number(pm.group(1))
        if cand and cand >= 100:
            pop = cand
            pop_found = True
            break

    actual_pos = pop * prev
    actual_neg = pop * (1.0 - prev)
    tp = actual_pos * sens
    fn = actual_pos * (1.0 - sens)
    fp = actual_neg * (1.0 - spec)
    tn = actual_neg * spec
    flagged = tp + fp
    ppv = (tp / flagged * 100.0) if flagged > 0 else 0.0
    fdr = 100.0 - ppv

    pop_label = f"{pop:,.0f}" if pop_found else "100,000 (normalized)"
    checks.append(
        VerificationCheck(
            category="BAYES_BASE_RATE",
            summary=(
                f"At {prev*100:.2f}% base rate across {pop_label} items with {sens*100:.1f}% sensitivity & {spec*100:.1f}% specificity: "
                f"TP={tp:,.1f}, FP={fp:,.1f}, FN={fn:,.1f}, total flagged={flagged:,.1f} -> "
                f"Precision (PPV)={ppv:.2f}% and False-Positive share of flagged items={fdr:.2f}%."
            ),
            details={"tp": round(tp, 2), "fp": round(fp, 2), "fn": round(fn, 2), "tn": round(tn, 2), "ppv_pct": round(ppv, 2), "fdr_pct": round(fdr, 2)},
        )
    )
    return checks


def verify_rate_and_budget_caps(text: str) -> list[VerificationCheck]:
    """Computes exact hourly burn clocks, per-unit cost ceilings, cash-covenant runway, SLA, FWER, and CAC payback math."""
    checks: list[VerificationCheck] = []
    if not text:
        return checks

    has_dollar = "$" in text
    has_pct = "%" in text

    # A. Hourly burn rate vs. emergency/total dollar cap
    hr_burn_m = _HR_BURN_RE.search(text) if has_dollar else None
    cap_m = _CAP_RE.search(text) if (has_dollar and hr_burn_m) else None
    if hr_burn_m and cap_m:
        burn_hr = parse_scaled_number(hr_burn_m.group(1))
        cap_val = parse_scaled_number(cap_m.group(1) or cap_m.group(2))
        if burn_hr and cap_val and burn_hr > 0 and cap_val > 0 and cap_val != burn_hr:
            hrs = cap_val / burn_hr
            mins = hrs * 60.0
            checks.append(
                VerificationCheck(
                    category="BURN_CLOCK",
                    summary=f"At {_fmt_money(burn_hr)}/hr against a {_fmt_money(cap_val)} cap, budget exhausts in {hrs:.2f} hours ({mins:.0f} minutes).",
                    details={"burn_per_hr": burn_hr, "cap": cap_val, "hours_to_cap": round(hrs, 2), "minutes_to_cap": round(mins, 1)},
                )
            )

    # B. Daily volume vs. monthly dollar budget -> exact per-unit ceiling (general noun matching; prefer aggregate volume over per-agent rate)
    mo_budget_m = _MO_BUDGET_RE.search(text) if has_dollar else None
    v_day: float | None = None
    if mo_budget_m:
        day_cands: list[float] = []
        for vm in _DAILY_VOL_RE.finditer(text):
            noun = vm.group(2).lower()
            if noun in _NON_ENTITY_NOUNS:
                continue
            prefix_ctx = text[max(0, vm.start() - 32) : vm.start()].lower()
            if any(k in prefix_ctx for k in ("each ", "per agent", "per rep", "per worker", "per server", "per operator")):
                continue
            cand_v = parse_scaled_number(vm.group(1))
            if cand_v and cand_v >= 10:
                day_cands.append(cand_v)
        if day_cands:
            v_day = max(day_cands)
    if v_day and mo_budget_m:
        b_mo = parse_scaled_number(mo_budget_m.group(1))
        if b_mo and b_mo > 0:
            v_mo = v_day * 30.0
            unit_cap = b_mo / v_mo
            checks.append(
                VerificationCheck(
                    category="UNIT_COST_CEILING",
                    summary=f"{v_day:,.0f}/day = {v_mo:,.0f}/month (30-day basis); under {_fmt_money(b_mo)}/mo, hard ceiling is ${unit_cap:.4f}/unit.",
                    details={"daily_volume": v_day, "monthly_volume": v_mo, "monthly_budget": b_mo, "max_cost_per_unit": round(unit_cap, 6)},
                )
            )

    # C. Cash balance + monthly burn + minimum-cash covenant -> exact runway to breach
    cash_m = _CASH_RE.search(text) if has_dollar else None
    mo_burn_m = _MO_BURN_RE.search(text) if (has_dollar and cash_m) else None
    cov_m = _COV_RE.search(text) if (cash_m and mo_burn_m) else None
    cash_val_seen: float | None = None
    burn_val_seen: float | None = None
    if cash_m and mo_burn_m:
        cash = parse_scaled_number(cash_m.group(1) or cash_m.group(2))
        burn = parse_scaled_number(mo_burn_m.group(1))
        cash_val_seen, burn_val_seen = cash, burn
        if cash and burn and burn > 0:
            zero_mo = cash / burn
            if cov_m:
                cov = parse_scaled_number(cov_m.group(1))
                if cov is not None:
                    buf = cash - cov
                    if buf > 0:
                        cov_mo = buf / burn
                        cov_days = cov_mo * 30.0
                        checks.append(
                            VerificationCheck(
                                category="COVENANT_RUNWAY",
                                summary=(
                                    f"Cash {_fmt_money(cash)} minus {_fmt_money(cov)} minimum-cash covenant = {_fmt_money(buf)} buffer; "
                                    f"at {_fmt_money(burn)}/mo burn, covenant breaches in {cov_mo:.2f} months (~{cov_days:.0f} days); "
                                    f"zero-cash runway is {zero_mo:.2f} months."
                                ),
                                details={"cash": cash, "burn_mo": burn, "covenant": cov, "buffer": buf, "months_to_breach": round(cov_mo, 2), "days_to_breach": round(cov_days, 1)},
                            )
                        )
                    else:
                        checks.append(
                            VerificationCheck(
                                category="COVENANT_RUNWAY",
                                summary=(
                                    f"IMMEDIATE COVENANT BREACH: Cash {_fmt_money(cash)} is already at or below the {_fmt_money(cov)} "
                                    f"minimum-cash covenant (buffer: {_fmt_money(buf)}; zero-cash runway is {zero_mo:.2f} months)."
                                ),
                                details={"cash": cash, "burn_mo": burn, "covenant": cov, "buffer": round(buf, 2), "months_to_breach": 0.0, "days_to_breach": 0.0, "already_breached": True},
                            )
                        )
            else:
                checks.append(
                    VerificationCheck(
                        category="CASH_RUNWAY",
                        summary=f"Cash {_fmt_money(cash)} at {_fmt_money(burn)}/mo burn = {zero_mo:.2f} months ({zero_mo*30:.0f} days) runway.",
                        details={"cash": cash, "burn_mo": burn, "months_runway": round(zero_mo, 2), "days_runway": round(zero_mo * 30.0, 1)},
                    )
                )

    # D. SLA uptime percentage -> exact allowed monthly downtime in minutes
    sla_m = _SLA_RE.search(text) if has_pct else None
    if sla_m:
        pct = float(sla_m.group(1))
        if 99.0 <= pct < 100.0:
            allowed_mins = (1.0 - pct / 100.0) * 30.0 * 24.0 * 60.0
            checks.append(
                VerificationCheck(
                    category="SLA_DOWNTIME_BUDGET",
                    summary=f"{pct}% monthly availability allows exactly {allowed_mins:.2f} minutes of unplanned downtime per 30-day month.",
                    details={"sla_pct": pct, "allowed_downtime_mins_30d": round(allowed_mins, 2)},
                )
            )

    # E. Required cash/funding target vs. offered/incoming dollar amount -> exact shortfall/surplus
    need_m = _NEED_RE.search(text) if has_dollar else None
    offer_m = _OFFER_RE.search(text) if (has_dollar and need_m) else None
    if need_m and offer_m:
        req_val = parse_scaled_number(need_m.group(1))
        off_val = parse_scaled_number(offer_m.group(1))
        if req_val and off_val and req_val > 0 and off_val > 0 and req_val != off_val:
            delta = off_val - req_val
            if delta < 0:
                checks.append(
                    VerificationCheck(
                        category="TARGET_INFLOW_GAP",
                        summary=f"Proposed inflow {_fmt_money(off_val)} falls {_fmt_money(abs(delta))} short of the {_fmt_money(req_val)} target.",
                        details={"required": req_val, "offered": off_val, "shortfall": round(abs(delta), 2)},
                    )
                )

    # F. Percentage rate/discount/credit applied to a stated dollar pool -> exact dollar exposure
    pct_m = _PCT_DISC_RE.search(text) if (has_pct and has_dollar) else None
    pool_m = _POOL_RE.search(text) if pct_m else None
    if pct_m and pool_m:
        rate = float(pct_m.group(1)) / 100.0
        pool_val = parse_scaled_number(pool_m.group(1))
        if 0.0 < rate <= 1.0 and pool_val and pool_val >= 1000 and pool_val not in (cash_val_seen, burn_val_seen):
            impact = pool_val * rate
            checks.append(
                VerificationCheck(
                    category="PERCENT_BASE_EXPOSURE",
                    summary=f"{pct_m.group(1)}% applied to {_fmt_money(pool_val)} equals {_fmt_money(impact)} in direct dollar impact.",
                    details={"pct": float(pct_m.group(1)), "base": pool_val, "impact": round(impact, 2)},
                )
            )

    # G. Daily spend/burn rate vs. monthly budget/cap -> exact 30-day projection & overage
    day_burn_m = _DAY_BURN_RE.search(text) if has_dollar else None
    if day_burn_m and mo_budget_m:
        d_burn = parse_scaled_number(day_burn_m.group(1))
        b_mo_val = parse_scaled_number(mo_budget_m.group(1))
        if d_burn and b_mo_val and d_burn > 0 and b_mo_val > 0 and d_burn != b_mo_val:
            proj_mo = d_burn * 30.0
            over = proj_mo - b_mo_val
            if abs(over) > 1.0:
                rel_word = f"exceeds cap by {_fmt_money(over)}" if over > 0 else f"leaves {_fmt_money(abs(over))} monthly headroom"
                checks.append(
                    VerificationCheck(
                        category="DAILY_MONTHLY_BURN",
                        summary=f"At {_fmt_money(d_burn)}/day, 30-day projected spend is {_fmt_money(proj_mo)}/mo against a {_fmt_money(b_mo_val)}/mo cap ({rel_word}).",
                        details={"daily_burn": d_burn, "projected_monthly": round(proj_mo, 2), "monthly_cap": b_mo_val, "variance": round(over, 2)},
                    )
                )

    # H. Multiple-comparisons / A/B test Family-Wise Error Rate (FWER) & Bonferroni alpha
    p_m = _PVAL_RE.search(text)
    var_m = _VARIANTS_RE.search(text) if p_m else None
    if var_m and p_m:
        k_vars = int(var_m.group(1))
        p_val = float(p_m.group(1))
        if 2 <= k_vars <= 200 and 0.0 < p_val < 0.25:
            alpha = 0.05 if p_val <= 0.05 else p_val
            fwer = (1.0 - (1.0 - alpha) ** k_vars) * 100.0
            bonf = alpha / k_vars
            checks.append(
                VerificationCheck(
                    category="AB_MULTIPLE_COMPARISONS",
                    summary=(
                        f"Testing {k_vars} simultaneous variants at alpha={alpha:.2f} inflates the family-wise false-positive rate (FWER) "
                        f"to {fwer:.1f}% (1-(1-{alpha:.2f})^{k_vars}); Bonferroni-adjusted significance threshold is p<{bonf:.4f} (observed p={p_val})."
                    ),
                    details={"variants": k_vars, "alpha": alpha, "fwer_pct": round(fwer, 1), "bonferroni_alpha": round(bonf, 5), "observed_p": p_val},
                )
            )

    # I. Gross-margin-adjusted CAC Payback Period
    cac_m = _CAC_RE.search(text) if (has_dollar and has_pct) else None
    gm_m = _GM_RE.search(text) if cac_m else None
    arpu_m = _ARPU_RE.search(text) if (cac_m and gm_m) else None
    if cac_m and gm_m and arpu_m:
        cac_v = parse_scaled_number(cac_m.group(1))
        gm_pct = float(gm_m.group(1) or gm_m.group(2))
        arpu_v = parse_scaled_number(arpu_m.group(1) or arpu_m.group(2))
        if cac_v and arpu_v and cac_v > 0 and arpu_v > 0 and 0.0 < gm_pct <= 100.0:
            gm_frac = gm_pct / 100.0
            naive_mo = cac_v / arpu_v
            true_mo = cac_v / (arpu_v * gm_frac)
            checks.append(
                VerificationCheck(
                    category="CAC_PAYBACK",
                    summary=(
                        f"At {_fmt_money(cac_v)} CAC, {_fmt_money(arpu_v)}/mo ARPU, and {gm_pct:.1f}% gross margin: "
                        f"gross-margin-adjusted CAC payback is {true_mo:.1f} months (naive unadjusted revenue payback is {naive_mo:.1f} months)."
                    ),
                    details={"cac": cac_v, "arpu_mo": arpu_v, "gross_margin_pct": gm_pct, "true_payback_mo": round(true_mo, 2), "naive_payback_mo": round(naive_mo, 2)},
                )
            )

    # J. Multi-month/multi-year lump-sum contract implied monthly & annualized run-rate (when compared to budget/cap/burn)
    has_rate_context = bool(mo_budget_m or day_burn_m or hr_burn_m or cap_m or (has_dollar and _RATE_CTX_RE.search(text)))
    if has_rate_context:
        cm1 = _CONTRACT_1_RE.search(text)
        cm2 = _CONTRACT_2_RE.search(text) if not cm1 else None
        c_total: float | None = None
        c_months: int | None = None
        if cm1:
            n_dur = int(cm1.group(1))
            unit = cm1.group(2).lower()
            c_months = n_dur * 12 if unit.startswith("y") else n_dur
            c_total = parse_scaled_number(cm1.group(3))
        elif cm2:
            c_total = parse_scaled_number(cm2.group(1))
            n_dur = int(cm2.group(2))
            unit = cm2.group(3).lower()
            c_months = n_dur * 12 if unit.startswith("y") else n_dur
        if c_total and c_months and c_months >= 6 and c_total >= 10000:
            imp_mo = c_total / c_months
            imp_yr = imp_mo * 12.0
            checks.append(
                VerificationCheck(
                    category="CONTRACT_MONTHLY_RATE",
                    summary=(
                        f"A {c_months}-month {_fmt_money(c_total)} commitment implies {_fmt_money(imp_mo)}/month "
                        f"({_fmt_money(imp_yr)}/year) in fixed run-rate obligation."
                    ),
                    details={"months": c_months, "total_contract": round(c_total, 2), "monthly_rate": round(imp_mo, 2), "annual_rate": round(imp_yr, 2)},
                )
            )

    # K. Monthly Churn -> Exact Annual Compounding Retention/Churn & Implied Lifetime (+ GM-Adjusted LTV:CAC)
    churn_m = _CHURN_RE.search(text) if has_pct else None
    if churn_m:
        ch_pct = float(churn_m.group(1) or churn_m.group(2))
        if 0.5 <= ch_pct <= 50.0:
            ch_r = ch_pct / 100.0
            ann_ret = ((1.0 - ch_r) ** 12) * 100.0
            ann_churn = 100.0 - ann_ret
            avg_life_mo = 1.0 / ch_r
            checks.append(
                VerificationCheck(
                    category="COMPOUND_CHURN_RATE",
                    summary=(
                        f"{ch_pct:.2f}% monthly churn compounds to {ann_churn:.1f}% annual logo churn "
                        f"({ann_ret:.1f}% 12-month retention; implied average lifetime = {avg_life_mo:.1f} months)."
                    ),
                    details={"monthly_churn_pct": ch_pct, "annual_churn_pct": round(ann_churn, 1), "annual_retention_pct": round(ann_ret, 1), "avg_lifetime_mo": round(avg_life_mo, 1)},
                )
            )
            # If CAC + ARPU + Gross Margin also present -> compute exact GM-adjusted LTV & LTV:CAC!
            if cac_m and gm_m and arpu_m:
                cac_v2 = parse_scaled_number(cac_m.group(1))
                gm_pct2 = float(gm_m.group(1) or gm_m.group(2))
                arpu_v2 = parse_scaled_number(arpu_m.group(1) or arpu_m.group(2))
                if cac_v2 and arpu_v2 and cac_v2 > 0 and arpu_v2 > 0 and 0.0 < gm_pct2 <= 100.0:
                    true_ltv = (arpu_v2 * (gm_pct2 / 100.0)) / ch_r
                    naive_ltv = arpu_v2 / ch_r
                    ltv_cac = true_ltv / cac_v2
                    checks.append(
                        VerificationCheck(
                            category="LTV_CAC_SANITY",
                            summary=(
                                f"GM-adjusted LTV is {_fmt_money(true_ltv)} (naive unadjusted LTV {_fmt_money(naive_ltv)}); "
                                f"against {_fmt_money(cac_v2)} CAC, true LTV:CAC ratio is {ltv_cac:.2f}x."
                            ),
                            details={"true_ltv": round(true_ltv, 2), "naive_ltv": round(naive_ltv, 2), "cac": cac_v2, "ltv_cac_ratio": round(ltv_cac, 2)},
                        )
                    )

    # L. Claimed Percentage Lift vs. Exact Percentage-Point & Relative Change Audit
    lift_m = _LIFT_RE.search(text) if has_pct else None
    if lift_m:
        x_old = float(lift_m.group(1))
        y_new = float(lift_m.group(2))
        claimed_lift = float(lift_m.group(3))
        if x_old > 0.0 and y_new >= 0.0 and abs(y_new - x_old) > 1e-6:
            pp_delta = y_new - x_old
            rel_pct = (pp_delta / x_old) * 100.0
            raw_claimed_s = lift_m.group(3).strip()
            same_sign = (claimed_lift * pp_delta > 0) if raw_claimed_s.startswith(("+", "-")) else True
            matches_rel = same_sign and abs(abs(claimed_lift) - abs(rel_pct)) <= max(0.5, abs(rel_pct) * 0.03)
            matches_pp = same_sign and abs(abs(claimed_lift) - abs(pp_delta)) <= 0.15
            if not matches_rel and not matches_pp:
                checks.append(
                    VerificationCheck(
                        category="RELATIVE_VS_PP_LIFT",
                        summary=(
                            f"Move from {x_old:.2f}% to {y_new:.2f}% is {pp_delta:+.2f} percentage points ({rel_pct:+.1f}% relative change), "
                            f"NOT the claimed {claimed_lift:+.1f}%."
                        ),
                        details={"old_pct": x_old, "new_pct": y_new, "pp_delta": round(pp_delta, 2), "relative_pct": round(rel_pct, 2), "claimed_pct": claimed_lift},
                    )
                )

    has_any_curr = has_dollar or ("\u20ac" in text) or ("\u00a3" in text)
    text_low = text.lower()

    # M. Customer / Vendor Concentration Ratio ($X out of $Y total ARR/revenue/spend)
    if has_any_curr and ("out of" in text_low or "of our" in text_low or "of total" in text_low or "of annual" in text_low):
        conc_m = _CONC_SHORT_RE.search(text) or _CONC_DIRECT_RE.search(text)
        if conc_m:
            part_v = parse_scaled_number(conc_m.group(1))
            whole_v = parse_scaled_number(conc_m.group(2))
            if part_v and whole_v and whole_v >= 10000 and 0.0 < part_v < whole_v:
                share_pct = (part_v / whole_v) * 100.0
                if 5.0 <= share_pct <= 99.0:
                    rem_v = whole_v - part_v
                    checks.append(
                        VerificationCheck(
                            category="CONCENTRATION_RATIO_CHECK",
                            summary=(
                                f"{_fmt_money(part_v)} out of {_fmt_money(whole_v)} represents {share_pct:.1f}% concentration exposure "
                                f"(losing it leaves {_fmt_money(rem_v)} remaining)."
                            ),
                            details={"part": round(part_v, 2), "whole": round(whole_v, 2), "share_pct": round(share_pct, 2), "remaining": round(rem_v, 2)},
                        )
                    )

    # N. Break-Even Volume & Contribution Margin (Fixed Cost + Unit Price + Unit Variable Cost)
    if has_any_curr and "fixed" in text_low and "price" in text_low:
        fc_m = _FIXED_COST_RE.search(text)
        up_m = _UNIT_PRICE_RE.search(text) if fc_m else None
        uv_m = _UNIT_VAR_COST_RE.search(text) if (fc_m and up_m) else None
        if fc_m and up_m and uv_m:
            f_val = parse_scaled_number(fc_m.group(1) or fc_m.group(2))
            p_val = parse_scaled_number(up_m.group(1))
            v_val = parse_scaled_number(uv_m.group(1))
            if f_val and p_val and v_val and f_val > 0 and p_val > 0 and v_val > 0 and f_val > p_val:
                cm = p_val - v_val
                if cm <= 0:
                    checks.append(
                        VerificationCheck(
                            category="BREAK_EVEN_VOLUME_CHECK",
                            summary=(
                                f"NEGATIVE/ZERO CONTRIBUTION MARGIN: At {_fmt_money(p_val)} price vs. {_fmt_money(v_val)} variable cost, "
                                f"contribution margin is {_fmt_money(cm)}/unit — cannot break even on {_fmt_money(f_val)} fixed costs at any volume."
                            ),
                            details={"fixed_cost": round(f_val, 2), "unit_price": round(p_val, 2), "unit_var_cost": round(v_val, 2), "contribution_margin": round(cm, 4), "break_even_units": None, "negative_margin": True},
                        )
                    )
                else:
                    be_units = f_val / cm
                    be_rev = be_units * p_val
                    checks.append(
                        VerificationCheck(
                            category="BREAK_EVEN_VOLUME_CHECK",
                            summary=(
                                f"Unit contribution margin is {_fmt_money(cm)} ({_fmt_money(p_val)} - {_fmt_money(v_val)}); "
                                f"covering {_fmt_money(f_val)} fixed costs requires {be_units:,.1f} break-even units ({_fmt_money(be_rev)} revenue)."
                            ),
                            details={"fixed_cost": round(f_val, 2), "unit_price": round(p_val, 2), "unit_var_cost": round(v_val, 2), "contribution_margin": round(cm, 4), "break_even_units": round(be_units, 2), "break_even_revenue": round(be_rev, 2), "negative_margin": False},
                        )
                    )

    # O. Multi-Year Compound Growth / Attrition vs. Claimed Naive Linear Total
    if has_pct and "year" in text_low:
        cy_m = _COMPOUND_YRS_RE.search(text)
        if cy_m:
            r_pct = float(cy_m.group(1))
            kind_w = cy_m.group(2).lower()
            n_yrs = int(cy_m.group(3))
            claimed_tot = abs(float(cy_m.group(4)))
            if 0.5 <= r_pct <= 100.0 and 2 <= n_yrs <= 30:
                is_decline = kind_w in ("attrition", "churn", "decline", "reduction", "erosion")
                if is_decline:
                    if r_pct < 100.0:
                        rem_mult = (1.0 - r_pct / 100.0) ** n_yrs
                        true_pct = (1.0 - rem_mult) * 100.0
                        if abs(claimed_tot - true_pct) > max(1.0, true_pct * 0.04):
                            checks.append(
                                VerificationCheck(
                                    category="MULTI_YEAR_COMPOUND_CHECK",
                                    summary=(
                                        f"{r_pct:.1f}% annual {kind_w} over {n_yrs} years compounds to {true_pct:.1f}% cumulative loss "
                                        f"({rem_mult*100:.1f}% remaining), NOT the claimed {claimed_tot:.1f}%."
                                    ),
                                    details={"annual_rate_pct": r_pct, "years": n_yrs, "direction": "decline", "true_compound_pct": round(true_pct, 2), "multiplier": round(rem_mult, 4), "claimed_pct": claimed_tot},
                                )
                            )
                else:
                    mult = (1.0 + r_pct / 100.0) ** n_yrs
                    true_pct = (mult - 1.0) * 100.0
                    if abs(claimed_tot - true_pct) > max(1.0, true_pct * 0.04):
                        checks.append(
                            VerificationCheck(
                                category="MULTI_YEAR_COMPOUND_CHECK",
                                summary=(
                                    f"{r_pct:.1f}% annual {kind_w} over {n_yrs} years compounds to +{true_pct:.1f}% total growth "
                                    f"({mult:.2f}x starting base), NOT the claimed {claimed_tot:.1f}%."
                                ),
                                details={"annual_rate_pct": r_pct, "years": n_yrs, "direction": "growth", "true_compound_pct": round(true_pct, 2), "multiplier": round(mult, 4), "claimed_pct": claimed_tot},
                            )
                        )

    # P. Margin vs. Markup Audit (Selling Price/Revenue + Cost/COGS vs. Claimed Gross Margin %)
    if has_any_curr and has_pct and "margin" in text_low:
        mc_m = _MARGIN_CLAIM_RE.search(text)
        mr_m = _MARGIN_REV_RE.search(text) if mc_m else None
        mg_m = _MARGIN_COGS_RE.search(text) if (mc_m and mr_m) else None
        if mc_m and mr_m and mg_m:
            claimed_mg = float(mc_m.group(1))
            rev_v = parse_scaled_number(mr_m.group(1))
            cogs_v = parse_scaled_number(mg_m.group(1))
            if rev_v and cogs_v and rev_v > 0 and cogs_v > 0 and 0.0 < claimed_mg < 100.0:
                ratio_cp = cogs_v / rev_v
                if 0.05 <= ratio_cp <= 0.99:
                    true_mg = ((rev_v - cogs_v) / rev_v) * 100.0
                    markup = ((rev_v - cogs_v) / cogs_v) * 100.0
                    if abs(claimed_mg - true_mg) > 1.5:
                        markup_note = (
                            f" (claimed {claimed_mg:.1f}% matches markup {(markup):.1f}%, confusing markup with gross margin)"
                            if abs(claimed_mg - markup) <= 2.0
                            else ""
                        )
                        checks.append(
                            VerificationCheck(
                                category="MARGIN_VS_MARKUP_CHECK",
                                summary=(
                                    f"At {_fmt_money(rev_v)} price/revenue and {_fmt_money(cogs_v)} cost/COGS, true gross margin is "
                                    f"{true_mg:.1f}%, NOT the claimed {claimed_mg:.1f}%{markup_note}."
                                ),
                                details={"revenue": round(rev_v, 2), "cost": round(cogs_v, 2), "true_margin_pct": round(true_mg, 2), "markup_pct": round(markup, 2), "claimed_margin_pct": claimed_mg},
                            )
                        )

    # Q. Net Dollar Retention (NDR/NRR) & Gross Revenue Retention (GRR) Reconciliation
    if has_any_curr and has_pct and ("ndr" in text_low or "nrr" in text_low or "net dollar retention" in text_low or "net revenue retention" in text_low):
        ns_m = _NDR_START_RE.search(text)
        ne_m = _NDR_EXP_RE.search(text) if ns_m else None
        nc_m = _NDR_CHURN_RE.search(text) if (ns_m and ne_m) else None
        ncl_m = _NDR_CLAIM_RE.search(text) if (ns_m and ne_m and nc_m) else None
        if ns_m and ne_m and nc_m and ncl_m:
            s_v = parse_scaled_number(ns_m.group(1))
            e_v = parse_scaled_number(ne_m.group(1) or ne_m.group(2))
            c_v = parse_scaled_number(nc_m.group(1) or nc_m.group(2))
            cl_ndr = float(ncl_m.group(1) or ncl_m.group(2))
            if s_v and e_v is not None and c_v is not None and s_v > 0 and e_v >= 0 and c_v >= 0 and c_v <= s_v:
                true_ndr = ((s_v + e_v - c_v) / s_v) * 100.0
                true_grr = ((s_v - c_v) / s_v) * 100.0
                if abs(cl_ndr - true_ndr) > 1.5:
                    checks.append(
                        VerificationCheck(
                            category="NET_DOLLAR_RETENTION_CHECK",
                            summary=(
                                f"With {_fmt_money(s_v)} starting ARR + {_fmt_money(e_v)} expansion - {_fmt_money(c_v)} churn/contraction, "
                                f"true NDR is {true_ndr:.1f}% (GRR {true_grr:.1f}%), NOT the claimed {cl_ndr:.1f}%."
                            ),
                            details={"start_arr": round(s_v, 2), "expansion": round(e_v, 2), "churn": round(c_v, 2), "true_ndr_pct": round(true_ndr, 2), "true_grr_pct": round(true_grr, 2), "claimed_ndr_pct": cl_ndr},
                        )
                    )

    # R. MRR x 12 vs. Claimed ARR Run-Rate Mismatch
    if has_any_curr and "mrr" in text_low and "arr" in text_low:
        mrr_m = _MRR_AMT_RE.search(text)
        arr_m = _ARR_AMT_RE.search(text) if mrr_m else None
        if mrr_m and arr_m:
            mrr_v = parse_scaled_number(mrr_m.group(1) or mrr_m.group(2))
            arr_v = parse_scaled_number(arr_m.group(1) or arr_m.group(2))
            if mrr_v and arr_v and mrr_v >= 1000 and arr_v >= 10000 and arr_v > mrr_v:
                imp_arr = mrr_v * 12.0
                ratio = arr_v / imp_arr
                if 0.25 <= ratio <= 4.0 and abs(arr_v - imp_arr) / imp_arr > 0.05:
                    diff_a = arr_v - imp_arr
                    checks.append(
                        VerificationCheck(
                            category="MRR_ARR_RUNRATE_MISMATCH",
                            summary=(
                                f"{_fmt_money(mrr_v)} MRR annualizes to {_fmt_money(imp_arr)} ARR (12x), "
                                f"NOT the stated {_fmt_money(arr_v)} ARR (discrepancy: {diff_a:+,.0f})."
                            ),
                            details={"mrr": round(mrr_v, 2), "implied_arr": round(imp_arr, 2), "claimed_arr": round(arr_v, 2), "diff": round(diff_a, 2)},
                        )
                    )

    # S. ROI & Simple Payback Period Sanity Audit (Upfront Investment + Recurring Savings vs Claimed Payback/ROI)
    if has_any_curr and ("upfront" in text_low or "initial investment" in text_low or "initial cost" in text_low) and ("payback" in text_low or "roi" in text_low):
        inv_m = _ROI_INV_RE.search(text)
        ben_m = _ROI_BEN_RE.search(text) if inv_m else None
        if inv_m and ben_m:
            inv_v = parse_scaled_number(inv_m.group(1))
            if ben_m.group(1):
                per_w = ben_m.group(1).lower()
                ben_raw = parse_scaled_number(ben_m.group(2))
            else:
                per_w = (ben_m.group(4) or "year").lower()
                ben_raw = parse_scaled_number(ben_m.group(3))
            if inv_v and ben_raw and inv_v >= 5000 and ben_raw > 0:
                ann_b = ben_raw * 12.0 if per_w.startswith("mo") else ben_raw
                mo_b = ann_b / 12.0
                true_pb_mo = inv_v / mo_b
                true_yr1_roi = ((ann_b - inv_v) / inv_v) * 100.0
                pb_m = _ROI_PAYBACK_CLAIM_RE.search(text)
                roi_m = _ROI_PCT_CLAIM_RE.search(text)
                bad_pb = False
                bad_roi = False
                cl_note_parts: list[str] = []
                if pb_m:
                    cl_pb_num = float(pb_m.group(1) or pb_m.group(3))
                    cl_pb_u = (pb_m.group(2) or pb_m.group(4) or "months").lower()
                    cl_pb_mo = cl_pb_num * 12.0 if cl_pb_u.startswith("y") else cl_pb_num
                    if abs(cl_pb_mo - true_pb_mo) > max(1.0, true_pb_mo * 0.08):
                        bad_pb = True
                        cl_note_parts.append(f"claimed payback {cl_pb_mo:.1f} mo is wrong")
                if roi_m:
                    cl_roi = float(roi_m.group(1) or roi_m.group(2))
                    if abs(cl_roi - true_yr1_roi) > max(3.0, abs(true_yr1_roi) * 0.08):
                        bad_roi = True
                        cl_note_parts.append(f"claimed Year-1 ROI {cl_roi:.1f}% is wrong")
                if bad_pb or bad_roi:
                    checks.append(
                        VerificationCheck(
                            category="ROI_PAYBACK_SANITY_CHECK",
                            summary=(
                                f"On {_fmt_money(inv_v)} upfront investment saving {_fmt_money(ann_b)}/year: "
                                f"true simple payback is {true_pb_mo:.1f} months and Year-1 net ROI is {true_yr1_roi:+.1f}% "
                                f"({'; '.join(cl_note_parts)})."
                            ),
                            details={"investment": round(inv_v, 2), "annual_benefit": round(ann_b, 2), "payback_months": round(true_pb_mo, 2), "yr1_roi_pct": round(true_yr1_roi, 2)},
                        )
                    )

    # T. Queue / Operations Capacity Overload Check (Agents x Service Rate vs. Incoming Arrival Rate)
    if ("/" in text or "per " in text_low) and ("incoming" in text_low or "arriving" in text_low or "inbound" in text_low or "demand" in text_low or "volume" in text_low or "receiv" in text_low):
        qc_m = _QUEUE_CAP_RE.search(text)
        qa_m = _QUEUE_ARRIVAL_RE.search(text) if qc_m else None
        if qc_m and qa_m:
            n_srv = int(qc_m.group(1))
            rate_each = parse_scaled_number(qc_m.group(2))
            u_cap = "hour" if qc_m.group(3).lower().startswith("h") else "day"
            arr_rate = parse_scaled_number(qa_m.group(1))
            u_arr = "hour" if qa_m.group(2).lower().startswith("h") else "day"
            if u_cap == u_arr and 1 <= n_srv <= 10000 and rate_each and arr_rate and rate_each > 0 and arr_rate > 0:
                tot_cap = n_srv * rate_each
                util_pct = (arr_rate / tot_cap) * 100.0
                if util_pct > 100.5:
                    backlog = arr_rate - tot_cap
                    checks.append(
                        VerificationCheck(
                            category="QUEUE_CAPACITY_OVERLOAD_CHECK",
                            summary=(
                                f"CAPACITY OVERLOAD: {n_srv:,} servers x {rate_each:,.0f}/{u_cap} = {tot_cap:,.0f}/{u_cap} max capacity, "
                                f"against {arr_rate:,.0f}/{u_cap} incoming demand ({util_pct:.1f}% utilization -> unbounded backlog growing by +{backlog:,.0f}/{u_cap})."
                            ),
                            details={"servers": n_srv, "total_capacity": round(tot_cap, 2), "arrival_rate": round(arr_rate, 2), "utilization_pct": round(util_pct, 1), "backlog_per_period": round(backlog, 2), "period": u_cap},
                        )
                    )

    # U. Raw Ratio ("X out of N ... (claimed%)") vs. Exact Percentage Audit
    if has_pct and "out of" in text_low:
        rr_m = _RAW_RATIO_CLAIM_RE.search(text)
        if rr_m:
            x_v = parse_scaled_number(rr_m.group(1))
            n_v = parse_scaled_number(rr_m.group(2))
            cl_p = float(rr_m.group(3))
            if x_v is not None and n_v is not None and 1 <= x_v < n_v and n_v >= 10:
                true_p = (x_v / n_v) * 100.0
                if abs(cl_p - true_p) > max(0.5, true_p * 0.04):
                    checks.append(
                        VerificationCheck(
                            category="RAW_RATIO_VS_CLAIMED_PCT_CHECK",
                            summary=(
                                f"{x_v:,.0f} out of {n_v:,.0f} equals {true_p:.2f}%, NOT the stated {cl_p:.2f}%."
                            ),
                            details={"numerator": round(x_v, 2), "denominator": round(n_v, 2), "true_pct": round(true_p, 2), "claimed_pct": cl_p},
                        )
                    )

    # V. Stacked / Sequential Discounts & Asymmetric Drop-then-Rebound Percentage Trap
    if has_pct:
        sd_m = _STACKED_DISC_RE.search(text) or _STACKED_DISC_ALT_RE.search(text)
        if sd_m:
            rates = [float(sd_m.group(1)), float(sd_m.group(2))]
            if sd_m.group(3):
                rates.append(float(sd_m.group(3)))
            claimed_eff = float(sd_m.group(4))
            if all(1.0 <= r < 95.0 for r in rates) and 1.0 < claimed_eff <= 100.0:
                rem_factor = 1.0
                for r in rates:
                    rem_factor *= (1.0 - r / 100.0)
                true_eff = (1.0 - rem_factor) * 100.0
                if abs(claimed_eff - true_eff) > 1.0:
                    r_desc = " + ".join(f"{r:g}%" for r in rates)
                    checks.append(
                        VerificationCheck(
                            category="STACKED_PERCENT_TRAP",
                            summary=(
                                f"Sequential discounts ({r_desc}) compound multiplicatively to {true_eff:.2f}% effective discount "
                                f"(net factor {rem_factor:.4f}), NOT the naively summed {claimed_eff:.1f}%."
                            ),
                            details={"kind": "stacked_discount", "rates": rates, "true_effective_pct": round(true_eff, 2), "claimed_pct": claimed_eff},
                        )
                    )
        dr_m = _DROP_REBOUND_RE.search(text)
        if dr_m:
            d_pct = float(dr_m.group(1))
            u_pct = float(dr_m.group(2))
            if 2.0 <= d_pct < 95.0 and 2.0 <= u_pct <= 200.0:
                net_factor = (1.0 - d_pct / 100.0) * (1.0 + u_pct / 100.0)
                net_pct = (net_factor - 1.0) * 100.0
                req_rebound = (d_pct / (100.0 - d_pct)) * 100.0
                if abs(net_pct) > 1.0:
                    checks.append(
                        VerificationCheck(
                            category="STACKED_PERCENT_TRAP",
                            summary=(
                                f"A -{d_pct:g}% drop followed by +{u_pct:g}% leaves a net change of {net_pct:+.2f}% "
                                f"(factor {net_factor:.4f}), NOT break-even; recovering a -{d_pct:g}% drop requires +{req_rebound:.2f}%."
                            ),
                            details={"kind": "drop_rebound", "drop_pct": d_pct, "rebound_pct": u_pct, "true_effective_pct": round(net_pct, 2), "required_rebound_pct": round(req_rebound, 2)},
                        )
                    )

    return checks


def _duration_to_days(val: float, unit: str) -> float:
    u = unit.lower()
    if u.startswith("w"):
        return val * 7.0
    if u.startswith("mo"):
        return val * 30.0
    if u.startswith("h"):
        return val / 24.0
    return val


def verify_timeline_deadlines(text: str) -> list[VerificationCheck]:
    """
    Compares explicit candidate delivery/migration/remediation durations (days/weeks/months)
    against an explicit hard deadline, firing only when a real deadline breach/conflict exists.
    """
    checks: list[VerificationCheck] = []
    if not text:
        return checks

    dl_m = _DEADLINE_RE.search(text)
    if not dl_m:
        return checks

    dl_num = float(dl_m.group(1) or dl_m.group(3))
    dl_unit = (dl_m.group(2) or dl_m.group(4) or "days").lower()
    dl_days = _duration_to_days(dl_num, dl_unit)
    if dl_days <= 0 or dl_days > 365:
        return checks

    candidates: list[tuple[str, float, float]] = []
    for dm in _TIMELINE_CAND_RE.finditer(text):
        verb = dm.group(1).lower()
        if verb == "for another":
            verb = "availability"
        lo = float(dm.group(2))
        hi = float(dm.group(3)) if dm.group(3) else lo
        u = dm.group(4).lower()
        lo_d = _duration_to_days(lo, u)
        hi_d = _duration_to_days(hi, u)
        if lo_d <= 0 or hi_d > 730:
            continue
        # Skip if it's just restating the exact deadline number itself
        if abs(lo_d - dl_days) < 0.01 and abs(hi_d - dl_days) < 0.01:
            continue
        candidates.append((verb, lo_d, hi_d))

    if not candidates:
        return checks

    # Fire only when at least one candidate misses/exceeds the deadline (real scheduling conflict!)
    if not any(hi_d > dl_days for _, _, hi_d in candidates):
        return checks

    parts: list[str] = []
    breaches: list[dict] = []
    clears: list[dict] = []
    for verb, lo_d, hi_d in candidates[:4]:
        dur_str = f"{lo_d:.0f} days" if abs(lo_d - hi_d) < 0.1 else f"{lo_d:.0f}-{hi_d:.0f} days"
        if lo_d > dl_days:
            miss_lo = lo_d - dl_days
            miss_hi = hi_d - dl_days
            miss_str = f"+{miss_lo:.0f} days" if abs(miss_lo - miss_hi) < 0.1 else f"+{miss_lo:.0f} to +{miss_hi:.0f} days"
            parts.append(f"'{verb}' ({dur_str}) MISSES the {dl_days:.0f}-day deadline by {miss_str}")
            breaches.append({"action": verb, "min_days": round(lo_d, 1), "max_days": round(hi_d, 1), "over_by_min": round(miss_lo, 1)})
        elif hi_d <= dl_days:
            buf = dl_days - hi_d
            parts.append(f"'{verb}' ({dur_str}) CLEARS the {dl_days:.0f}-day deadline with {buf:.0f} days headroom")
            clears.append({"action": verb, "days": round(hi_d, 1), "headroom_days": round(buf, 1)})
        else:
            parts.append(f"'{verb}' ({dur_str}) straddles the {dl_days:.0f}-day deadline (up to +{hi_d - dl_days:.0f} days late)")
            breaches.append({"action": verb, "min_days": round(lo_d, 1), "max_days": round(hi_d, 1), "over_by_min": 0.0})

    checks.append(
        VerificationCheck(
            category="TIMELINE_DEADLINE_CHECK",
            summary=f"Against the {dl_days:.0f}-day hard deadline: " + "; ".join(parts) + ".",
            details={"deadline_days": round(dl_days, 1), "breaches": breaches, "clears": clears},
        )
    )
    return checks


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


def verify_embedded_tables(text: str, include_legacy_prose_regex: bool = False) -> list[VerificationCheck]:
    """
    Audits embedded Markdown/CSV/TSV tables for:
      1. Row-sum vs. stated 'Total' (and multi-section P&L/Balance Sheet section totals).
      2. Segment vs. aggregate weighted-average reversals (Simpson's Paradox in raw tabular data).
      3. Row-level Volume x Unit Cost vs. Stated Row Cost (+ cascading product-corrected grand total).
      4. Share % mismatches, duplicate line items (preserving credit memos), negative margins,
         and same-period/same-scenario cross-table reconciliation.

    Unscoped document-wide prose regexes (Check 1b / Check 4) are quarantined behind
    `include_legacy_prose_regex=True` (OFF by default) to prevent cross-entity wiring.
    """
    checks: list[VerificationCheck] = []
    raw_tables = _parse_markdown_tables_with_pos(text) + _parse_csv_blocks_with_pos(text)
    if not raw_tables:
        return checks

    # Preserve exact top-to-bottom document order using parser character offsets
    tables = sorted(raw_tables, key=lambda item: item[0])

    # Hoist legacy prompt-wide cross-table regex lookups ONLY when explicitly enabled
    prompt_disc_m = _TABLE_DISC_RE.search(text) if (include_legacy_prose_regex and "%" in text) else None
    prompt_cap_m = _CAP_RE.search(text) if (include_legacy_prose_regex and "$" in text) else None
    prompt_hr_burn_m = _HR_BURN_RE.search(text) if (include_legacy_prose_regex and prompt_cap_m and "$" in text) else None
    cross_table_totals: list[tuple[int, str, float, str, set[str], set[str]]] = []

    for t_idx, (tbl_pos, headers, rows) in enumerate(tables, start=1):
        if len(rows) < 2:
            continue

        is_truncated_tbl = _table_is_truncated(text, tbl_pos, rows)

        row_labels_low = [(r[0] or "").lower().strip("*_ ") for r in rows]
        grand_tot_idxs = [i for i, lbl in enumerate(row_labels_low) if _is_grand_total_label(lbl)]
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

        # Check 1b (legacy opt-in only): If table has NO Total row, cross-check prose-claimed totals matching a table column
        if include_legacy_prose_regex and not is_truncated_tbl and not is_multi_section and total_row_idx is None and len(seg_rows) >= 2:
            for c_idx in range(1, len(headers)):
                if c_idx in mixed_curr_cols:
                    continue
                h_low = h_lows[c_idx]
                if (
                    "%" in h_low
                    or "/" in h_low
                    or "per " in h_low
                    or "unit" in h_low
                    or any(k in h_low for k in ("rate", "pct", "percent", "ratio", "avg", "mean", "margin", "ndr", "conversion", "term", "duration"))
                ):
                    continue
                comp_vals = [parse_scaled_number(r[c_idx]) for r in seg_rows if c_idx < len(r)]
                if not (comp_vals and all(v is not None for v in comp_vals)):
                    continue
                actual_sum = sum(v for v in comp_vals if v is not None)
                if actual_sum <= 0:
                    continue
                col_words = [w for w in _COL_WORD_RE.findall(h_low) if w not in ("total", "month", "monthly", "annual", "current", "estimated", "est", "net", "gross", "item", "line")]
                if not col_words:
                    continue
                col_alt = "|".join(re.escape(w) for w in col_words)
                prose_m = re.search(
                    rf"(?:\btotal(?:ed)?\b[^.\n]{{0,35}}\b(?:{col_alt})\b|\b(?:{col_alt})\b[^.\n]{{0,25}}\btotal(?:ed|s|ing)?\b)"
                    rf"[^.\n$\u20ac\u00a3]{{0,30}}([\$\u20ac\u00a3][\d.,]+(?:\s*(?:thousand|million|billion|[kKmMbB])\b)?)",
                    text,
                    flags=re.IGNORECASE,
                )
                if prose_m:
                    claimed_tot = parse_scaled_number(prose_m.group(1))
                    if claimed_tot is not None and claimed_tot > 0:
                        diff = actual_sum - claimed_tot
                        rel = abs(diff) / max(1.0, abs(actual_sum))
                        if rel > 0.005 and abs(diff) > 1.0:
                            checks.append(
                                VerificationCheck(
                                    category="PROSE_VS_TABLE_TOTAL",
                                    summary=(
                                        f"Table {t_idx} column '{headers[c_idx]}' (no Total row): component rows sum to {actual_sum:,.2f}, "
                                        f"NOT the prose-claimed total {claimed_tot:,.2f} (discrepancy: {diff:+,.2f})."
                                    ),
                                    details={"table": t_idx, "column": headers[c_idx], "actual_sum": round(actual_sum, 2), "claimed_total": round(claimed_tot, 2), "diff": round(diff, 2)},
                                )
                            )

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

        # Check 4 (legacy opt-in only): Cross-table checks against prompt percentage discounts and dollar budget caps
        if include_legacy_prose_regex and total_row_idx is not None:
            for c_idx in range(1, len(headers)):
                if c_idx in mixed_curr_cols:
                    continue
                h_low = h_lows[c_idx]
                if (
                    "%" in h_low
                    or "/" in h_low
                    or "per " in h_low
                    or "unit" in h_low
                    or any(k in h_low for k in ("rate", "pct", "percent", "ratio", "avg", "mean", "margin", "ndr", "conversion", "volume", "visits", "users", "term", "duration"))
                ):
                    continue
                comp_vals = [parse_scaled_number(r[c_idx]) for r in seg_rows if c_idx < len(r)]
                if not (comp_vals and all(v is not None and v >= 0 for v in comp_vals)):
                    continue
                raw_col_sum = sum(v for v in comp_vals if v is not None)
                true_col_sum = corrected_totals_by_col.get(c_idx, raw_col_sum)
                if true_col_sum <= 0:
                    continue

                # 4a. Percentage discount/reduction in prompt applied to a renewal/contract table total
                if prompt_disc_m and any(k in h_low for k in ("acv", "arr", "revenue", "contract", "renewal", "value")):
                    d_pct = float(prompt_disc_m.group(1))
                    exposure = true_col_sum * (d_pct / 100.0)
                    checks.append(
                        VerificationCheck(
                            category="TABLE_PERCENT_EXPOSURE",
                            summary=f"A {d_pct:.0f}% rate applied across Table {t_idx} '{headers[c_idx]}' total ({_fmt_money(true_col_sum)}) equals {_fmt_money(exposure)} in portfolio exposure.",
                            details={"pct": d_pct, "table_total": round(true_col_sum, 2), "exposure": round(exposure, 2)},
                        )
                    )

                # 4b. Incurred spend table total vs. stated budget/remediation dollar cap -> exact remaining headroom
                if prompt_cap_m and any(k in h_low for k in ("spend", "cost", "expense", "incurred")):
                    cap_val = parse_scaled_number(prompt_cap_m.group(1) or prompt_cap_m.group(2))
                    if cap_val and cap_val > 0 and cap_val >= true_col_sum * 0.5:
                        rem = cap_val - true_col_sum
                        time_note = ""
                        if prompt_hr_burn_m:
                            b_hr = parse_scaled_number(prompt_hr_burn_m.group(1))
                            if b_hr and b_hr > 0 and rem > 0:
                                mins_left = (rem / b_hr) * 60.0
                                time_note = f" (~{mins_left:.1f} minutes remaining at {_fmt_money(b_hr)}/hr)"
                        raw_note = (
                            f" (raw un-corrected headroom: {_fmt_money(cap_val - raw_col_sum)})"
                            if c_idx in corrected_totals_by_col and abs(true_col_sum - raw_col_sum) > 1.0
                            else ""
                        )
                        if rem >= 0:
                            hr_summary = f"Actual Table {t_idx} spend ({_fmt_money(true_col_sum)}) vs. {_fmt_money(cap_val)} cap leaves {_fmt_money(rem)} remaining headroom{time_note}{raw_note}."
                        else:
                            hr_summary = f"CAP EXCEEDED: Actual Table {t_idx} spend ({_fmt_money(true_col_sum)}) already exceeds the {_fmt_money(cap_val)} cap by {_fmt_money(abs(rem))}{raw_note}."
                        checks.append(
                            VerificationCheck(
                                category="CAP_HEADROOM",
                                summary=hr_summary,
                                details={"actual_spend": round(true_col_sum, 2), "cap": cap_val, "remaining_headroom": round(rem, 2)},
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

        # Check 8: Buried negative-margin / underwater rows (Unit Cost > Selling Price OR Cost > Revenue)
        if len(seg_rows) >= 2:
            price_col: int | None = None
            cost_col: int | None = None
            for c_idx in range(1, len(headers)):
                if c_idx in mixed_curr_cols:
                    continue
                h_low = h_lows[c_idx]
                if "%" in h_low or any(k in h_low for k in ("rate", "pct", "percent", "ratio", "share", "mix", "margin")):
                    continue
                if price_col is None and any(k in h_low for k in ("selling price", "unit price", "list price", "sale price", "price", "revenue")):
                    if "cost" not in h_low and "cogs" not in h_low:
                        price_col = c_idx
                elif cost_col is None and any(k in h_low for k in ("unit cost", "var cost", "variable cost", "landed cost", "cogs", "cost")):
                    if "price" not in h_low and "revenue" not in h_low and "total" not in h_low and "monthly" not in h_low:
                        cost_col = c_idx
            # Ensure price & cost are matched at the same unit scale (both unit-level OR both total-level)
            if price_col is not None and cost_col is not None:
                p_is_tot = "revenue" in h_lows[price_col] or "total" in h_lows[price_col]
                p_is_unit = "unit" in h_lows[price_col] or "/" in h_lows[price_col] or "per " in h_lows[price_col]
                c_is_unit = "unit" in h_lows[cost_col] or "/" in h_lows[cost_col] or "per " in h_lows[cost_col]
                c_is_tot = ("cogs" in h_lows[cost_col] and not c_is_unit) or "total" in h_lows[cost_col]
                if not (p_is_tot and c_is_unit) and not (p_is_unit and c_is_tot):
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
                        top_desc = "; ".join(
                            (
                                f"'{nm}' ({_fmt_money(pv)} vs {_fmt_money(cv_r)} = -{_fmt_money(lu)}/unit x {qv:,.0f} = -{_fmt_money(tl)})"
                                if qv is not None
                                else f"'{nm}' ({_fmt_money(pv)} vs {_fmt_money(cv_r)} = -{_fmt_money(lu)})"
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


def verify_non_financial_constraints(text: str) -> list[VerificationCheck]:
    """
    Universal non-financial deterministic checks (v6.3.0):
      1. CONTRACT_NOTICE_WINDOW_CHECK: Exact calendar-date auto-renewal / notice deadline verification.
      2. STAFFING_SHIFT_COVERAGE_CHECK: Exact 24/7 shift-hour staffing sufficiency math.
      3. CROSS_DOC_CONFLICT_CHECK: Explicit numeric/policy contradictions across clauses/documents.
    """
    checks: list[VerificationCheck] = []
    if not text:
        return checks
    text_low = text.lower()

    # 1. Exact Calendar Date & Contract Auto-Renewal Notice-Window Check
    if "notice" in text_low and any(k in text_low for k in ("renew", "expir", "term ends", "contract ends")):
        tm = _TODAY_DATE_RE.search(text)
        rm = _RENEWAL_DATE_RE.search(text) if tm else None
        nm = _NOTICE_DAYS_RE.search(text) if (tm and rm) else None
        if tm and rm and nm:
            d_today = _parse_calendar_date(tm.group(1))
            d_renew = _parse_calendar_date(rm.group(1))
            notice_d = int(nm.group(1) or nm.group(2))
            if d_today and d_renew and d_renew > d_today and 1 <= notice_d <= 365:
                d_deadline = d_renew - datetime.timedelta(days=notice_d)
                days_to_renew = (d_renew - d_today).days
                delta_deadline = (d_deadline - d_today).days
                if delta_deadline < 0:
                    days_late = abs(delta_deadline)
                    checks.append(
                        VerificationCheck(
                            category="CONTRACT_NOTICE_WINDOW_CHECK",
                            summary=(
                                f"NOTICE WINDOW MISSED: With renewal/expiration on {d_renew.isoformat()} and a {notice_d}-day notice requirement, "
                                f"the cutoff deadline was {d_deadline.isoformat()}. As of {d_today.isoformat()}, the notice window closed "
                                f"{days_late} day(s) ago (only {days_to_renew} days remain until {d_renew.isoformat()})."
                            ),
                            details={
                                "today": d_today.isoformat(),
                                "renewal_date": d_renew.isoformat(),
                                "notice_days": notice_d,
                                "deadline_date": d_deadline.isoformat(),
                                "days_remaining_to_deadline": delta_deadline,
                                "days_to_renewal": days_to_renew,
                                "missed": True,
                            },
                        )
                    )
                elif delta_deadline <= 14:
                    checks.append(
                        VerificationCheck(
                            category="CONTRACT_NOTICE_WINDOW_CHECK",
                            summary=(
                                f"URGENT NOTICE DEADLINE: With renewal on {d_renew.isoformat()} and {notice_d}-day notice, "
                                f"written notice is due by {d_deadline.isoformat()} — only {delta_deadline} day(s) remaining from {d_today.isoformat()}."
                            ),
                            details={
                                "today": d_today.isoformat(),
                                "renewal_date": d_renew.isoformat(),
                                "notice_days": notice_d,
                                "deadline_date": d_deadline.isoformat(),
                                "days_remaining_to_deadline": delta_deadline,
                                "days_to_renewal": days_to_renew,
                                "missed": False,
                            },
                        )
                    )

    # 2. 24/7 Multi-Shift Staffing Coverage Sufficiency Check
    if _STAFF_24_7_RE.search(text) and ("week" in text_low or "hour" in text_low):
        sc_m = _STAFF_COUNT_RE.search(text)
        mh_m = _STAFF_MAX_HRS_RE.search(text) if sc_m else None
        if sc_m and mh_m:
            n_staff = int(sc_m.group(1))
            max_hrs = float(mh_m.group(1))
            conc_m = _STAFF_CONCURRENT_RE.search(text)
            min_conc = int(conc_m.group(1)) if conc_m else 1
            if 1 <= n_staff <= 5000 and 10.0 <= max_hrs <= 80.0 and 1 <= min_conc <= 100:
                req_hrs = 168.0 * min_conc
                avail_hrs = n_staff * max_hrs
                if avail_hrs < req_hrs - 0.5:
                    shortfall = req_hrs - avail_hrs
                    min_needed = math.ceil(req_hrs / max_hrs)
                    checks.append(
                        VerificationCheck(
                            category="STAFFING_SHIFT_COVERAGE_CHECK",
                            summary=(
                                f"24/7 STAFFING SHORTFALL: {n_staff} staff x {max_hrs:g} hrs/week max = {avail_hrs:,.1f} hrs/week available, "
                                f"which CANNOT cover 24/7 coverage with {min_conc} concurrent on duty ({req_hrs:,.1f} hrs/week required) — "
                                f"deficit of {shortfall:,.1f} hrs/week; minimum {min_needed} staff required before PTO/fatigue buffer."
                            ),
                            details={
                                "staff": n_staff,
                                "max_hrs_per_week": max_hrs,
                                "concurrent_required": min_conc,
                                "available_hrs_week": round(avail_hrs, 1),
                                "required_hrs_week": round(req_hrs, 1),
                                "shortfall_hrs_week": round(shortfall, 1),
                                "min_headcount": min_needed,
                            },
                        )
                    )

    # 3. Cross-Document / Multi-Clause Numeric & Policy Contradiction Detector
    if len(text) >= 60:
        for attr_name, pat in _CROSS_DOC_PATTERNS:
            found_vals: list[tuple[str, float, int]] = []
            for m in pat.finditer(text):
                # Ignore intentional before->after comparisons inside the same short clause ("changed from Net 30 to Net 60")
                win_pre = text[max(0, m.start() - 32):m.start()]
                if found_vals and (m.start() - found_vals[-1][2]) < 55 and _CHANGE_CONTRAST_RE.search(win_pre):
                    continue
                if attr_name == "liability cap":
                    if m.group(1):
                        norm_v = float(m.group(1)) * 30.0
                        lbl = f"{m.group(1)} months"
                    elif m.group(2):
                        pv = parse_scaled_number(m.group(2))
                        if pv is None:
                            continue
                        norm_v = pv
                        lbl = _fmt_money(pv)
                    else:
                        continue
                elif attr_name == "payment terms":
                    norm_v = float(m.group(1))
                    lbl = f"Net {int(norm_v)}"
                elif attr_name == "uptime SLA":
                    norm_v = float(m.group(1))
                    lbl = f"{m.group(1)}%"
                else:
                    v_num = float(m.group(1))
                    u_str = m.group(2).lower()
                    if u_str.startswith("h"):
                        norm_v = v_num / 24.0
                    elif u_str.startswith("mo"):
                        norm_v = v_num * 30.0
                    elif u_str.startswith("y"):
                        norm_v = v_num * 365.0
                    else:
                        norm_v = v_num
                    lbl = f"{m.group(1)} {m.group(2)}"
                # Record distinct normalized values (tight tolerance for 99.9% vs 99.95% SLAs)
                eq_tol = 1e-5 if attr_name == "uptime SLA" else max(1e-4, abs(norm_v) * 0.001)
                if not any(abs(norm_v - ev) <= eq_tol for _, ev, _ in found_vals):
                    found_vals.append((lbl, norm_v, m.start()))
            if len(found_vals) >= 2:
                # For liability cap, only compare same kind (months vs months OR dollars vs dollars)
                if attr_name == "liability cap":
                    has_mo = any("month" in x[0] for x in found_vals)
                    has_dl = any("$" in x[0] for x in found_vals)
                    if has_mo and has_dl and len(found_vals) == 2:
                        continue
                vals_str = " vs. ".join(x[0] for x in found_vals[:3])
                checks.append(
                    VerificationCheck(
                        category="CROSS_DOC_CONFLICT_CHECK",
                        summary=(
                            f"CONFLICTING CLAUSE VALUES for '{attr_name}': document cites conflicting terms ({vals_str}); "
                            f"reconcile order-of-precedence before execution."
                        ),
                        details={"attribute": attr_name, "values": [x[0] for x in found_vals[:3]]},
                    )
                )

    return checks


def run_deterministic_verifiers(prompt: str, include_legacy_prose_regex: bool = False) -> VerificationReport:
    """
    Runs zero-cost deterministic Python verification on structured tables (Markdown/CSV/TSV).

    Legacy unscoped English prose regex verifiers are quarantined behind
    `include_legacy_prose_regex=True` (opt-in only, OFF by default) to prevent
    cross-entity number mixing on unstructured multi-paragraph prose.
    """
    table_checks = verify_embedded_tables(prompt, include_legacy_prose_regex=include_legacy_prose_regex)
    if not include_legacy_prose_regex:
        return VerificationReport(checks=table_checks)

    checks: list[VerificationCheck] = []
    checks.extend(verify_base_rate_ppv(prompt))
    checks.extend(verify_rate_and_budget_caps(prompt))
    checks.extend(verify_timeline_deadlines(prompt))
    checks.extend(verify_non_financial_constraints(prompt))
    # Deduplicate PERCENT_BASE_EXPOSURE if TABLE_PERCENT_EXPOSURE already computed the exact same (pct, exposure)
    tbl_exposures = {
        (round(float(c.details.get("pct", 0)), 2), round(float(c.details.get("exposure", 0)), 0))
        for c in table_checks
        if c.category == "TABLE_PERCENT_EXPOSURE"
    }
    if tbl_exposures:
        checks = [
            c for c in checks
            if not (
                c.category == "PERCENT_BASE_EXPOSURE"
                and (round(float(c.details.get("pct", 0)), 2), round(float(c.details.get("impact", 0)), 0)) in tbl_exposures
            )
        ]
    checks.extend(table_checks)
    return VerificationReport(checks=checks)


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
        if cat in ("TABLE_SUM_MISMATCH", "PROSE_VS_TABLE_TOTAL"):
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
        elif cat == "BAYES_BASE_RATE":
            ppv = det.get("ppv_pct")
            fdr = det.get("fdr_pct")
            if isinstance(ppv, (int, float)) and not (
                _has(ppv, tol_rel=0.06)
                or (isinstance(fdr, (int, float)) and _has(fdr, tol_rel=0.03))
            ):
                fdr_v = fdr if isinstance(fdr, (int, float)) else (100.0 - ppv)
                issues.append(
                    f"Missing verified Bayes base-rate precision (PPV={ppv:.2f}%, FP share={fdr_v:.2f}%)."
                )
        elif cat == "SIMPSONS_PARADOX_TABLE":
            if not any(k in out_low for k in ("simpson", "mix shift", "every segment", "every individual segment", "all segments declined", "each segment declined", "both queues", "every queue")):
                issues.append("Failed to call out Simpson's Paradox / segment-level reversal verified in the table.")
        elif cat == "CAP_HEADROOM":
            rem = det.get("remaining_headroom")
            if isinstance(rem, (int, float)):
                if rem > 0 and not _has(rem, tol_rel=0.05):
                    issues.append(
                        f"Missing verified remaining cap headroom ({_fmt_money(rem)} left against {_fmt_money(det.get('cap', 0))} cap)."
                    )
                elif rem <= 0 and not (
                    _has(rem, tol_rel=0.05)
                    or _has(abs(rem), tol_rel=0.05)
                    or (isinstance(det.get("actual_spend"), (int, float)) and _has(det["actual_spend"], tol_rel=0.03))
                ):
                    issues.append(
                        f"Missing verified cap overrun ({_fmt_money(det.get('actual_spend', 0))} exceeds {_fmt_money(det.get('cap', 0))} cap by {_fmt_money(abs(rem))})."
                    )
        elif cat == "UNIT_COST_CEILING":
            uc = det.get("max_cost_per_unit")
            if isinstance(uc, (int, float)) and uc > 0 and not _has(uc, tol_rel=0.05):
                issues.append(
                    f"Missing verified hard unit-cost ceiling (${uc:.4f}/unit)."
                )
        elif cat == "CAC_PAYBACK":
            tp = det.get("true_payback_mo")
            if isinstance(tp, (int, float)) and tp > 0 and not _has(tp, tol_rel=0.05):
                issues.append(
                    f"Missing verified gross-margin-adjusted CAC payback ({tp:.1f} months)."
                )
        elif cat == "AB_MULTIPLE_COMPARISONS":
            fwer = det.get("fwer_pct")
            bonf = det.get("bonferroni_alpha")
            if isinstance(fwer, (int, float)) and not (
                _has(fwer, tol_rel=0.06)
                or (isinstance(bonf, (int, float)) and _has(bonf, tol_rel=0.1))
                or "bonferroni" in out_low
                or "family-wise" in out_low
                or "fwer" in out_low
            ):
                bonf_str = f", Bonferroni p<{bonf:.4f}" if isinstance(bonf, (int, float)) else ""
                issues.append(
                    f"Missing verified multiple-comparisons inflation (FWER={fwer:.1f}%{bonf_str})."
                )
        elif cat == "BURN_CLOCK":
            hrs = det.get("hours_to_cap")
            mins = det.get("minutes_to_cap")
            if isinstance(hrs, (int, float)) and not (
                _has(hrs, tol_rel=0.06)
                or (isinstance(mins, (int, float)) and _has(mins, tol_rel=0.06))
            ):
                mins_val = mins if isinstance(mins, (int, float)) else hrs * 60.0
                issues.append(
                    f"Missing verified burn clock ({hrs:.2f} hours / {mins_val:.0f} minutes to cap)."
                )
        elif cat == "COVENANT_RUNWAY":
            days = det.get("days_to_breach")
            mos = det.get("months_to_breach")
            if det.get("already_breached"):
                if not any(k in out_low for k in ("breach", "below", "default", "violat", "exhaust")):
                    issues.append("Failed to call out immediate minimum-cash covenant breach (cash <= covenant).")
            elif isinstance(days, (int, float)) and not (
                _has(days, tol_rel=0.06)
                or (isinstance(mos, (int, float)) and _has(mos, tol_rel=0.06))
            ):
                mos_val = mos if isinstance(mos, (int, float)) else days / 30.0
                issues.append(
                    f"Missing verified covenant runway ({mos_val:.2f} months / ~{days:.0f} days to breach)."
                )
        elif cat == "CASH_RUNWAY":
            mos = det.get("months_runway")
            days = det.get("days_runway")
            if isinstance(mos, (int, float)) and not (
                _has(mos, tol_rel=0.06)
                or (isinstance(days, (int, float)) and _has(days, tol_rel=0.06))
            ):
                issues.append(f"Missing verified cash runway ({mos:.2f} months).")
        elif cat == "SLA_DOWNTIME_BUDGET":
            am = det.get("allowed_downtime_mins_30d")
            if isinstance(am, (int, float)) and am > 0 and not _has(am, tol_rel=0.06):
                issues.append(
                    f"Missing verified SLA monthly downtime budget ({am:.2f} minutes/month)."
                )
        elif cat == "TARGET_INFLOW_GAP":
            sf = det.get("shortfall")
            if isinstance(sf, (int, float)) and sf > 0 and not _has(sf, tol_rel=0.04):
                issues.append(
                    f"Missing verified target inflow shortfall ({_fmt_money(sf)} short of {_fmt_money(det.get('required', 0))})."
                )
        elif cat == "PERCENT_BASE_EXPOSURE":
            imp = det.get("impact")
            if isinstance(imp, (int, float)) and imp > 0 and not _has(imp, tol_rel=0.04):
                issues.append(
                    f"Missing verified percentage base exposure ({_fmt_money(imp)} impact)."
                )
        elif cat == "TABLE_PERCENT_EXPOSURE":
            exp = det.get("exposure")
            if isinstance(exp, (int, float)) and exp > 0 and not _has(exp, tol_rel=0.04):
                issues.append(
                    f"Missing verified table portfolio exposure ({_fmt_money(exp)})."
                )
        elif cat == "CONTRACT_MONTHLY_RATE":
            mr = det.get("monthly_rate")
            ar_c = det.get("annual_rate")
            if isinstance(mr, (int, float)) and mr > 0 and not (
                _has(mr, tol_rel=0.04)
                or (isinstance(ar_c, (int, float)) and _has(ar_c, tol_rel=0.04))
            ):
                issues.append(
                    f"Missing verified contract implied run-rate ({_fmt_money(mr)}/mo)."
                )
        elif cat == "TIMELINE_DEADLINE_CHECK":
            dl_d = det.get("deadline_days")
            breaches = det.get("breaches") or []
            if breaches and not (
                any(k in out_low for k in ("miss", "exceed", "late", "breach", "slip", "delay", "overrun", "past the deadline", "after the deadline", "cannot meet", "will not meet", "won't meet", "fail", "infeasible", "impossible", "conflict", "too slow"))
                or (isinstance(dl_d, (int, float)) and _has(dl_d, tol_rel=0.05))
            ):
                issues.append(
                    f"Failed to flag verified deadline conflict against the {dl_d or 0:.0f}-day hard deadline."
                )
        elif cat == "COMPOUND_CHURN_RATE":
            ac = det.get("annual_churn_pct")
            ar = det.get("annual_retention_pct")
            al = det.get("avg_lifetime_mo")
            if isinstance(ac, (int, float)) and not (
                _has(ac, tol_rel=0.05)
                or (isinstance(ar, (int, float)) and _has(ar, tol_rel=0.05))
                or (isinstance(al, (int, float)) and _has(al, tol_rel=0.06))
            ):
                ar_v = ar if isinstance(ar, (int, float)) else (100.0 - ac)
                issues.append(
                    f"Missing verified compounded annual churn ({ac:.1f}%/yr, {ar_v:.1f}% 12-mo retention)."
                )
        elif cat == "LTV_CAC_SANITY":
            ratio = det.get("ltv_cac_ratio")
            tltv = det.get("true_ltv")
            if isinstance(ratio, (int, float)) and not (
                _has(ratio, tol_rel=0.06)
                or (isinstance(tltv, (int, float)) and _has(tltv, tol_rel=0.05))
            ):
                ltv_note = f"; true LTV {_fmt_money(tltv)}" if isinstance(tltv, (int, float)) else ""
                issues.append(
                    f"Missing verified GM-adjusted LTV:CAC ({ratio:.2f}x{ltv_note})."
                )
        elif cat == "RELATIVE_VS_PP_LIFT":
            rp = det.get("relative_pct")
            pp = det.get("pp_delta")
            if isinstance(rp, (int, float)) and not (
                _has(abs(rp), tol_rel=0.05)
                or (isinstance(pp, (int, float)) and _has(abs(pp), tol_rel=0.08))
            ):
                pp_str = f"{pp:+.2f} pp / " if isinstance(pp, (int, float)) else ""
                issues.append(
                    f"Missing verified true lift ({pp_str}{rp:+.1f}% relative, not claimed {det.get('claimed_pct', 0):+.1f}%)."
                )
        elif cat == "DAILY_MONTHLY_BURN":
            pm = det.get("projected_monthly")
            var = det.get("variance")
            if isinstance(pm, (int, float)) and not (
                _has(pm, tol_rel=0.04)
                or (isinstance(var, (int, float)) and _has(abs(var), tol_rel=0.05))
            ):
                issues.append(
                    f"Missing verified 30-day burn projection ({_fmt_money(pm)}/mo vs {_fmt_money(det.get('monthly_cap', 0))}/mo cap)."
                )
        elif cat == "CONCENTRATION_RATIO_CHECK":
            sp = det.get("share_pct")
            rem_c = det.get("remaining")
            if isinstance(sp, (int, float)) and not (
                _has(sp, tol_rel=0.04)
                or (isinstance(rem_c, (int, float)) and _has(rem_c, tol_rel=0.03))
            ):
                issues.append(
                    f"Missing verified concentration exposure ({sp:.1f}% of {_fmt_money(det.get('whole', 0))})."
                )
        elif cat == "BREAK_EVEN_VOLUME_CHECK":
            cm_v = det.get("contribution_margin")
            be_u = det.get("break_even_units")
            be_r = det.get("break_even_revenue")
            if det.get("negative_margin"):
                if not (
                    any(k in out_low for k in ("negative", "below cost", "loses", "losing", "loss per unit", "never break even", "cannot break even", "impossible"))
                    or (isinstance(cm_v, (int, float)) and _has(abs(cm_v), tol_rel=0.05))
                ):
                    issues.append("Failed to flag verified negative/zero unit contribution margin (cannot break even).")
            elif isinstance(be_u, (int, float)) and not (
                _has(be_u, tol_rel=0.04)
                or (isinstance(cm_v, (int, float)) and _has(cm_v, tol_rel=0.05))
                or (isinstance(be_r, (int, float)) and _has(be_r, tol_rel=0.04))
            ):
                issues.append(
                    f"Missing verified break-even volume ({be_u:,.1f} units at {_fmt_money(cm_v or 0)}/unit margin)."
                )
        elif cat == "MULTI_YEAR_COMPOUND_CHECK":
            tp = det.get("true_compound_pct")
            mu = det.get("multiplier")
            if isinstance(tp, (int, float)) and not (
                _has(tp, tol_rel=0.05)
                or (isinstance(mu, (int, float)) and _has(mu, tol_rel=0.05))
            ):
                issues.append(
                    f"Missing verified multi-year compounded figure ({tp:.1f}%, NOT claimed {det.get('claimed_pct', 0):.1f}%)."
                )
        elif cat == "MARGIN_VS_MARKUP_CHECK":
            tm = det.get("true_margin_pct")
            if isinstance(tm, (int, float)) and not _has(tm, tol_rel=0.05):
                issues.append(
                    f"Missing verified true gross margin ({tm:.1f}%, NOT claimed {det.get('claimed_margin_pct', 0):.1f}%)."
                )
        elif cat == "TABLE_SHARE_PERCENT_MISMATCH":
            ash = det.get("actual_share_sum")
            esh = det.get("expected_share_pct")
            target_sh = esh if isinstance(esh, (int, float)) else ash
            if isinstance(target_sh, (int, float)) and not _has(target_sh, tol_rel=0.04):
                issues.append(
                    f"Missing verified Table {det.get('table', 1)} true share percentage ({target_sh:.1f}%)."
                )
        elif cat == "NET_DOLLAR_RETENTION_CHECK":
            tndr = det.get("true_ndr_pct")
            tgrr = det.get("true_grr_pct")
            if isinstance(tndr, (int, float)) and not (
                _has(tndr, tol_rel=0.04)
                or (isinstance(tgrr, (int, float)) and _has(tgrr, tol_rel=0.04))
            ):
                issues.append(
                    f"Missing verified true NDR ({tndr:.1f}%, NOT claimed {det.get('claimed_ndr_pct', 0):.1f}%)."
                )
        elif cat == "MRR_ARR_RUNRATE_MISMATCH":
            ia = det.get("implied_arr")
            if isinstance(ia, (int, float)) and ia > 0 and not _has(ia, tol_rel=0.04):
                issues.append(
                    f"Missing verified 12x MRR implied ARR ({_fmt_money(ia)} vs claimed {_fmt_money(det.get('claimed_arr', 0))})."
                )
        elif cat == "ROI_PAYBACK_SANITY_CHECK":
            pb = det.get("payback_months")
            yr1 = det.get("yr1_roi_pct")
            if isinstance(pb, (int, float)) and not (
                _has(pb, tol_rel=0.06)
                or (isinstance(yr1, (int, float)) and _has(yr1, tol_rel=0.06))
            ):
                issues.append(
                    f"Missing verified ROI/payback ({pb:.1f} months payback / {yr1 or 0:+.1f}% Year-1 ROI)."
                )
        elif cat == "QUEUE_CAPACITY_OVERLOAD_CHECK":
            tc = det.get("total_capacity")
            bl = det.get("backlog_per_period")
            ut = det.get("utilization_pct")
            if isinstance(tc, (int, float)) and not (
                _has(tc, tol_rel=0.05)
                or (isinstance(bl, (int, float)) and _has(bl, tol_rel=0.05))
                or (isinstance(ut, (int, float)) and _has(ut, tol_rel=0.05))
            ):
                issues.append(
                    f"Missing verified capacity overload ({tc:,.0f} max capacity, +{bl or 0:,.0f} backlog growth)."
                )
        elif cat == "RAW_RATIO_VS_CLAIMED_PCT_CHECK":
            tp_r = det.get("true_pct")
            if isinstance(tp_r, (int, float)) and not _has(tp_r, tol_rel=0.05):
                issues.append(
                    f"Missing verified exact ratio percentage ({tp_r:.2f}%, NOT claimed {det.get('claimed_pct', 0):.2f}%)."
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
        elif cat == "STACKED_PERCENT_TRAP":
            te_p = det.get("true_effective_pct")
            rq_p = det.get("required_rebound_pct")
            if isinstance(te_p, (int, float)) and not (
                _has(abs(te_p), tol_rel=0.05)
                or (isinstance(rq_p, (int, float)) and _has(rq_p, tol_rel=0.05))
            ):
                issues.append(
                    f"Missing verified compounded percentage ({te_p:.2f}% effective, NOT naive linear sum)."
                )
        elif cat == "CONTRACT_NOTICE_WINDOW_CHECK":
            dl_iso = str(det.get("deadline_date") or "")
            rem_d = det.get("days_remaining_to_deadline")
            missed_f = bool(det.get("missed"))
            has_kw = any(k in out_low for k in ("missed", "expired", "passed", "closed", "lapsed", "too late", "past the notice")) if missed_f else any(k in out_low for k in ("deadline", "due by", "remaining", "notice window"))
            if not (
                (dl_iso and dl_iso in output_text)
                or (isinstance(rem_d, (int, float)) and _has(abs(rem_d), tol_rel=0.05) and has_kw)
                or has_kw
            ):
                issues.append(
                    f"Failed to flag verified contract notice-window deadline ({dl_iso}, {rem_d} days delta)."
                )
        elif cat == "STAFFING_SHIFT_COVERAGE_CHECK":
            min_hc = det.get("min_headcount")
            sf_h = det.get("shortfall_hrs_week")
            av_h = det.get("available_hrs_week")
            if not (
                (isinstance(min_hc, (int, float)) and _has(min_hc, tol_rel=0.02))
                or (isinstance(sf_h, (int, float)) and _has(sf_h, tol_rel=0.05))
                or (isinstance(av_h, (int, float)) and _has(av_h, tol_rel=0.04))
            ):
                issues.append(
                    f"Missing verified 24/7 staffing shortfall ({sf_h} hrs/week deficit; minimum {min_hc} staff needed)."
                )
        elif cat == "CROSS_DOC_CONFLICT_CHECK":
            attr_n = str(det.get("attribute") or "")
            vals_c = det.get("values") or []
            if not (
                any(k in out_low for k in ("conflict", "contradict", "inconsistent", "discrepancy", "order of precedence", "mismatch", "reconcile"))
                and (not vals_c or any(str(v).lower() in out_low for v in vals_c))
            ):
                issues.append(
                    f"Failed to flag conflicting clause values for '{attr_n}' ({' vs. '.join(vals_c)})."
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
