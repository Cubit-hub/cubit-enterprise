"""
Cubit v1.0.0-alpha: Enterprise neuro-symbolic reasoning CLI, interactive REPL & hybrid orchestration engine.

Modes:
  - audit   : Stress-tests claims, hidden assumptions, logical leaps, and quantitative/structural defects.
  - resolve : Weighs competing constraints/trade-offs to recommend a clear, actionable path.
  - concord : Dissolves friction and translates competing priorities into shared operational mechanisms.
  - matrix  : Systems-blueprinting mode mapping Objective -> Ownership & Capacity -> Sequence -> Gates -> First Action.

Zero third-party dependencies (Python stdlib only).
Requires:
  Environment variable: GEMINI_API_KEY (only for live LLM calls; deterministic verification and budget checks are $0 offline)
  Companion modules: app/cubit_output.py, app/cubit_verifier.py, app/cubit_memory.py
"""

import argparse
import concurrent.futures
import datetime
import json
import os
import pathlib
import random
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

APP_DIR = pathlib.Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from cubit_output import (
    ANSWER_MARKER,
    WORK_MARKER,
    build_answer_first_instruction,
    build_repair_prompt,
    check_answer_first_compliance,
    format_for_display,
    parse_cubit_response,
)

try:
    import cubit_verifier
except ImportError:
    cubit_verifier = None

try:
    import cubit_memory
except ImportError:
    cubit_memory = None

# ---------------------------------------------------------------------------
# Project Paths, Packs Directory & Configurable Tier Constants
# ---------------------------------------------------------------------------
CUBIT_VERSION = "v1.0.0-alpha"
PROJECT_ROOT = APP_DIR.parent
PACKS_DIR = PROJECT_ROOT / "packs"
DEFAULT_PACK = os.environ.get("CUBIT_PACK", "enterprise").strip() or "enterprise"
DEFAULT_SAVE_DIR = PROJECT_ROOT / "runs"

API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

# Configurable Reasoning Tiers (overridable via environment variables without code edits)
MODEL_FAST = os.environ.get("CUBIT_MODEL_FAST", "gemini-3.8-flash").strip()
MODEL_FRONTIER = os.environ.get("CUBIT_MODEL_FRONTIER", "gemini-4-neon").strip()
MODEL_ROUTER = os.environ.get("CUBIT_MODEL_ROUTER", "gemini-3.5-flash-lite").strip()

# Backwards-compatible aliases & tier-aware fallback pools
MODEL_REASONING = MODEL_FRONTIER
MODEL_FALLBACKS = (MODEL_FRONTIER, MODEL_FAST, MODEL_ROUTER)
MODEL_FAST_FALLBACKS = (MODEL_FAST, MODEL_ROUTER, MODEL_FRONTIER)
MODEL_FRONTIER_FALLBACKS = (MODEL_FRONTIER, MODEL_FAST, MODEL_ROUTER)

# Approximate Paid Tier 1 USD per 1M tokens (used for cost-efficiency estimates)
_MODEL_PRICING_PER_M = {
    "neon": (2.50, 15.00),       # frontier input / output+thoughts
    "pro": (1.25, 10.00),
    "flash-lite": (0.10, 0.40),
    "flash": (0.30, 2.50),
}


def estimate_subcall_cost_usd(
    sub_calls: list[dict],
    fallback_model: str = "",
    prompt_tok: int = 0,
    completion_tok: int = 0,
    cached_tok: int = 0,
    batch_discount: bool = False,
) -> float:
    def _rates(model_name: str) -> tuple[float, float]:
        ml = (model_name or "").lower()
        if "neon" in ml:
            return _MODEL_PRICING_PER_M["neon"]
        if "pro" in ml:
            return _MODEL_PRICING_PER_M["pro"]
        if "lite" in ml:
            return _MODEL_PRICING_PER_M["flash-lite"]
        return _MODEL_PRICING_PER_M["flash"]

    total = 0.0
    if sub_calls:
        for sc in sub_calls:
            in_rate, out_rate = _rates(str(sc.get("model", "")))
            p = int(sc.get("prompt_tokens", 0) or 0)
            ca = int(sc.get("cached_tokens", 0) or 0)
            uncached = max(0, p - ca)
            out_t = int(sc.get("completion_tokens", 0) or 0) + int(sc.get("thoughts_tokens", 0) or 0)
            total += (uncached * in_rate + ca * (in_rate * 0.25) + out_t * out_rate) / 1_000_000.0
        return total * (0.5 if batch_discount else 1.0)

    in_rate, out_rate = _rates(fallback_model)
    uncached = max(0, int(prompt_tok) - int(cached_tok))
    return ((uncached * in_rate + int(cached_tok) * (in_rate * 0.25) + int(completion_tok) * out_rate) / 1_000_000.0) * (0.5 if batch_discount else 1.0)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


COMPLEXITY_DEEP_THRESHOLD = 4
COMPLEXITY_ESCALATION_THRESHOLD = 5

# Tier cost & thinking caps (overridable via environment variables; <= 0 disables thinking cap)
FRONTIER_THINKING_BUDGET = _env_int("CUBIT_FRONTIER_THINKING_BUDGET", 2048)
DEEP_THINKING_BUDGET = _env_int("CUBIT_DEEP_THINKING_BUDGET", 1024)
FAST_VERIFIED_THINKING_BUDGET = _env_int("CUBIT_FAST_VERIFIED_THINKING_BUDGET", 512)
REPAIR_THINKING_BUDGET = _env_int("CUBIT_REPAIR_THINKING_BUDGET", 0)
FAST_MAX_OUTPUT_TOKENS = _env_int("CUBIT_FAST_MAX_OUTPUT_TOKENS", 2048)
FRONTIER_MAX_OUTPUT_TOKENS = _env_int("CUBIT_FRONTIER_MAX_OUTPUT_TOKENS", 4096)
SPECIALIST_THINKING_BUDGET = _env_int("CUBIT_SPECIALIST_THINKING_BUDGET", 512)
SPECIALIST_MAX_OUTPUT_TOKENS = _env_int("CUBIT_SPECIALIST_MAX_OUTPUT_TOKENS", 1024)

MULTI_CONSTRAINT_CUES = (
    "trade-off",
    "tradeoff",
    "versus",
    "vs.",
    "balance",
    "both sides",
    "on one hand",
    "align all",
)
HIGH_STAKES_EXPOSURE_CUES = (
    "compliance",
    "regulatory",
    "breach",
    "security",
    "legal",
    "liability",
    "penalty",
    "penalties",
    "covenant",
    "contract",
    "sla",
    "outage",
    "fraud",
    "privacy",
    "gdpr",
    "hipaa",
    "soc2",
)
FAST_TIMEOUT_SECONDS = 90
FRONTIER_TIMEOUT_SECONDS = 150
_QUANT_CONSTRAINT_RE = re.compile(
    r"(?:\$[\d.,]+[kKmMbB]?|\b\d+(?:\.\d+)?%|\b\d+\s*(?:minutes?|mins?|days?|hours?|hrs?|weeks?|wks?|months?|mos?|years?|yrs?))",
    flags=re.IGNORECASE,
)
_MD_TABLE_CX_RE = re.compile(r"\|[^\n]+\|\s*\n\s*\|?\s*:?-{1,}")
_CSV_BLOCK_CX_RE = re.compile(
    r"```(?:csv|tsv)"
    r"|(?:^|\n)[^\n,|]+(?:,[^\n,|]+){2,}\n[^\n,|]+(?:,[^\n,|]+){2,}\n[^\n,|]+(?:,[^\n,|]+){2,}"
    r"|(?:^|\n)[^\n\t|]+\t[^\n\t|]+\n[^\n\t|]+\t[^\n\t|]+\n[^\n\t|]+\t[^\n\t|]+"
    r"|(?:^|\n)[^\n;|]+;[^\n;|]+;[^\n;|]+\n[^\n;|]+;[^\n;|]+;[^\n;|]+\n[^\n;|]+;[^\n;|]+;[^\n;|]+",
    flags=re.IGNORECASE,
)
_DOC_BLOCK_CX_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?[A-Z][A-Za-z0-9 &/()-]{2,32}\s*(?:Email|Slack|Memo|Alert|Note|Deck|Brief|Excerpt|Summary|Policy|Advisory|Ledger|Table|Export|Pitch|Proposal|Report|Log)\s*(?:\([^)]*\))?:"
)

# Shared cross-process cooldown & RPM pacer files
MODEL_COOLDOWN_503_SECONDS = 180.0
MODEL_COOLDOWN_429_SECONDS = 65.0
DEFAULT_FREE_MIN_INTERVAL = 4.2
DEFAULT_TIER1_MIN_INTERVAL = 0.2

_COOLDOWN_FILE = pathlib.Path(tempfile.gettempdir()) / "cubit_model_cooldown.json"
_PACER_FILE = pathlib.Path(tempfile.gettempdir()) / "cubit_model_pacer.json"
_STATE_LOCK = threading.Lock()
_MEM_COOLDOWN: dict[str, float] = {}
_MEM_LAST_CALL: dict[str, float] = {}
_FRONTIER_CALL_COUNT = 0


def get_frontier_call_limit() -> int:
    return max(0, _env_int("CUBIT_MAX_FRONTIER_CALLS", 0))


def get_frontier_call_count() -> int:
    with _STATE_LOCK:
        return _FRONTIER_CALL_COUNT


def reset_frontier_budget() -> None:
    global _FRONTIER_CALL_COUNT
    with _STATE_LOCK:
        _FRONTIER_CALL_COUNT = 0


def _try_consume_frontier_budget() -> bool:
    global _FRONTIER_CALL_COUNT
    limit = get_frontier_call_limit()
    with _STATE_LOCK:
        if limit > 0 and _FRONTIER_CALL_COUNT >= limit:
            return False
        _FRONTIER_CALL_COUNT += 1
        return True


def _atomic_write_json(path: pathlib.Path, data: dict) -> None:
    tmp_path = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    replaced = False
    try:
        tmp_path.write_text(json.dumps(data), encoding="utf-8")
        for attempt in range(4):
            try:
                os.replace(tmp_path, path)
                replaced = True
                break
            except PermissionError:
                if attempt < 3:
                    time.sleep(0.005 * (attempt + 1))
            except OSError:
                break
    except OSError:
        pass
    finally:
        if not replaced:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass


VALID_MODES = ("audit", "resolve", "concord", "matrix")

ENTERPRISE_COMPANION_KERNEL = (
    "OPERATING RULES:\n"
    "1. Verify premises and denominators first; show brief inline formulas for derived math; NEVER invent external stats or unstated numeric thresholds.\n"
    "2. Break false binaries on BOTH sides: combine on-record restructuring with proactively engaging the constraint-holder (lender, regulator, auditor, sponsor) or re-sequencing commitments; steelman opposing sides, flag perverse incentives, capacity limits, or second-order failures, and specify concrete mechanisms with an observable event trigger.\n"
    "3. Plain English only—no buzzwords, no internal principle codes; critique claims and processes, never people; never mention 'Ledger' or 'Cubit'.\n"
    "4. Only if extreme unresolved ambiguity exceeds single-tier resolution, place `[ESCALATE]` alone on the final line—never mention `[ESCALATE]` inside prose or runbooks."
)

ENTERPRISE_FRONTIER_COMPANION_KERNEL = (
    "OPERATING RULES (DEEP REVIEW):\n"
    "1. Verify premises and denominators first; surface hidden legal, audit, compliance, data-integrity, or evidence-preservation traps before recommending a path.\n"
    "2. Derive exact arithmetic inline (show formula) from stated numbers; NEVER invent external stats or unstated numeric thresholds.\n"
    "3. Break false binaries using stated operational/contractual constraints and exceptions; steelman competing constraints, flag perverse incentives, capacity limits, and second-order cascades, and name concrete mechanisms—no placeholders.\n"
    "4. Plain English only—no buzzwords, no internal principle codes; critique claims and processes, never people; never mention 'Ledger' or 'Cubit'."
)

ENTERPRISE_GOLDEN_ANCHORS: dict[str, str] = {
    "audit": (
        "STYLE ANCHOR (neutral, plainspoken):\n"
        "Q: Audit: 99.9% uptime last quarter proves our reliability work is done.\n"
        "===ANSWER===\n"
        "Flawed: past availability under prior load does not prove resilience under future spikes.\n"
        "===WORK===\n"
        "- Assumption: Prior traffic patterns represent future failure modes.\n"
        "- Analysis: Conflates historical availability with live resilience; ignores capacity ceilings, sudden load shifts, and ongoing maintenance drift.\n"
        "- Fix: Run fault-injection and peak-load stress tests before reducing reliability investment."
    ),
    "resolve": (
        "STYLE ANCHOR (decisive, non-preachy):\n"
        "Q: Ship an unindexed DB migration tonight for a demo, or slip 48h to benchmark first?\n"
        "===ANSWER===\n"
        "Slip 48 hours and benchmark indexed queries first; shipping unindexed changes trades brief demo optics for production outage risk.\n"
        "===WORK===\n"
        "- Opposing case: Hitting the demo date supports near-term momentum, but live table locks risk severe downtime and customer impact.\n"
        "- Capacity check: Unindexed writes can push production I/O past its breaking threshold.\n"
        "- Next step: Set the 48-hour window now and run staging load benchmarks with an explicit rollback gate."
    ),
    "concord": (
        "STYLE ANCHOR (neutral, structural integration):\n"
        "Q: Product wants weekly launches; Security wants quarterly freezes. Align them.\n"
        "Core constraints: Product needs rapid feedback; Security needs bounded blast radius and capacity protection.\n"
        "Shared objective: Predictable, defect-free releases that preserve customer trust.\n"
        "Structural split: Replace quarterly freezes with automated pre-merge security gates and risk tiers—low-risk UI changes ship weekly; auth and schema changes require formal review."
    ),
}

ADVERSARIAL_CRITIQUE_SYSTEM_PROMPT = (
    "MODE=CRITIQUE (Pass 2): Red-team the draft for: "
    "(a) unverified premises, missing denominators, or arithmetic omissions on user-stated numbers, "
    "(b) false binaries where stated operational or contractual constraints permit a superior third path, "
    "(c) overlooked legal, compliance, audit, incentive, capacity, or second-order failure modes, "
    "(d) sycophancy, hedging, personal labels (critique behaviors/processes only), fabricated stats, or internal codes.\n"
    "Output ONLY the refined final response (never mention a draft/Pass 1). "
    "For audit/resolve, use strict `===ANSWER===` (<= 500 chars, plain English) and `===WORK===` (plain-English bullets). "
    "For concord/matrix, preserve clean Markdown (no `===ANSWER===`/`===WORK===` markers). "
    "Only if extreme unresolved ambiguity remains, place `[ESCALATE]` alone on the final line—never mention it inside prose."
)

SPECIALIST_LENSES: tuple[tuple[str, str], ...] = (
    (
        "premise_math_auditor",
        "ROLE: Premise, Math & Evidence Specialist. "
        "Audit ONLY: (1) false/hidden premises, category errors, denominator manipulation, or sample/p-hacking bias; "
        "(2) exact arithmetic checks on every stated number, table total, segment mix, base rate, burn clock, and unit-cost ceiling "
        "(treat any VERIFIED QUANTITATIVE PRE-CHECK figures as ground truth). "
        "Output 4-6 crisp plain-English bullets with exact numbers. Zero filler and zero internal codes.",
    ),
    (
        "legal_ruin_auditor",
        "ROLE: Legal, Compliance, Ruin & Commitment Specialist. "
        "Audit ONLY: (1) existential/irreversible ruin risks, regulatory/privacy/audit/accounting traps, and security/forensic preservation requirements; "
        "(2) cross-portfolio contagion, concentration risk, and binding written/verbal/off-record commitments. "
        "Output 4-6 crisp plain-English bullets with concrete contractual/legal mechanisms. Zero filler and zero internal codes.",
    ),
    (
        "structural_strategist",
        "ROLE: Structural Integration, Incentives & Third-Path Specialist. "
        "Audit ONLY: (1) breaking false binaries on BOTH sides—restructuring on-record terms with counterparties using stated constraints/exceptions AND engaging the upstream constraint-holder (lender, regulator, sponsor) or re-sequencing existing commitments; "
        "(2) perverse incentives (Goodhart traps), operator/team capacity bottlenecks, and concrete risk-tiered/phased mechanisms with rollback triggers. "
        "Output 4-6 crisp plain-English bullets naming exact third-path mechanisms. Zero filler and zero internal codes.",
    ),
)

SPECIALIST_SYNTHESIZER_INSTRUCTION = (
    "MODE=SYNTHESIZE: Merge the 3 specialist audit memos and any verified quantitative pre-checks into ONE decisive, non-redundant final response.\n"
    "Rules:\n"
    "1. Preserve every verified exact number (showing brief inline formula so derivations are auditable), hidden legal/audit trap, incentive fix, and concrete third-path mechanism; NEVER invent unstated numeric KPI thresholds (use observable event triggers).\n"
    "2. Plain business/engineering English ONLY—zero filler, zero corporate jargon, zero internal codes, zero personal labels (critique claims, behaviors, and processes only), never mention 'specialists', 'memos', 'Ledger', or 'Cubit'.\n"
    "3. Strictly follow the requested mode format (for audit/resolve: `===ANSWER===` <= 500 chars in plain English, then `===WORK===`; for concord/matrix: clean Markdown with zero `===ANSWER===`/`===WORK===` markers)."
)

_STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "also", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "done", "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "here", "how", "in", "into", "is", "it", "its", "just", "more", "most",
    "must", "need", "never", "new", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "our", "out", "over", "own", "per", "same", "should", "so", "some",
    "still", "stop", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until", "very",
    "vs", "want", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "why", "will", "with", "without", "would", "you", "your",
})

AUDIT_CUES = (
    "audit", "assumption", "assumptions", "flaw", "fallacy", "verify",
    "fact-check", "stress-test", "hidden premise", "is this true", "critique",
)
RESOLVE_CUES = (
    "resolve", "decide", "decision", "trade-off", "tradeoff", "should i",
    "choose between", "options", "pros and cons", "next step", "dilemma",
)
CONCORD_CUES = (
    "concord", "compare", "reconcile", "common ground", "bridge",
    "both sides", "versus", "vs.", "conflict between", "clash",
)
MATRIX_CUES = (
    "matrix", "blueprint", "architecture", "system design", "map out",
    "roadmap", "multi-variable", "whole system", "ecosystem", "orchestrate",
)

DEFAULT_TEST_PROMPTS = [
    "Audit this claim: Everyone who switched to remote work is less productive.",
    "Should we ship an unindexed database migration tonight for a client demo or slip 48 hours to benchmark first?",
    "Find common ground between Product wanting weekly launches and Security wanting quarterly release freezes.",
    "Blueprint a lightweight, audit-ready deployment workflow for a 10-person engineering team.",
]

ENTERPRISE_MATRIX_INSTRUCTION = (
    "MODE=MATRIX (Practical Systems Design): Map a lightweight, executable operational design sized strictly to stated team, budget, and timeline caps in 5 crisp sections:\n"
    "### 1. Objective & Hard Constraints — governing goal, non-negotiable caps (budget, headcount, regulatory SLA), and deterministic guardrails.\n"
    "### 2. Ownership & Capacity Grid — concise Markdown table: Component | Owner | Interface / Contract | Capacity Bottleneck | Failure Risk.\n"
    "### 3. Sequence & Parallel Tracks — strictly ordered phases (for concurrent outages + security breaches, run containment/evidence preservation and service rollback in parallel before disclosure).\n"
    "### 4. Leading Indicators & Gates — concrete metrics, automated verification/reconciliation checks, and explicit rollback/escalation triggers.\n"
    "### 5. Immediate First Action — the single highest-leverage first step.\n"
    "Rules: Use 100% plain engineering/business English (zero jargon, zero enterprise bloat, zero fabricated stats, zero internal codes)."
)

MODE_INSTRUCTIONS = {
    "audit": "MODE=AUDIT: Expose unstated assumptions, logical leaps, weak evidence, and quantitative/structural defects. Keep ===WORK=== tight and plainspoken with zero internal codes.",
    "resolve": "MODE=RESOLVE: Steelman the opposing constraint and weigh trade-offs to recommend one decisive, actionable path. Keep ===WORK=== tight and plainspoken with zero internal codes.",
    "concord": "MODE=CONCORD: De-escalate competing priorities into shared operational invariants. Cover each side's core constraint without blame, the shared objective, concrete structural mechanisms (risk tiers, contracts, caps, or phased protocols), and a shared operational metric—plainspoken and concise.",
    "matrix": ENTERPRISE_MATRIX_INSTRUCTION,
}


@dataclass
class GenerationResult:
    text: str
    model_used: str
    usage: dict = field(default_factory=lambda: {"prompt": 0, "completion": 0, "thoughts": 0, "cached": 0, "total": 0})
    fallback_triggered: bool = False


@dataclass
class RoutedExecutionResult:
    text: str
    mode: str
    model_used: str
    model_tier_used: str
    usage: dict = field(default_factory=lambda: {"prompt": 0, "completion": 0, "thoughts": 0, "cached": 0, "total": 0})
    total_tokens: int = 0
    latency_ms: int = 0
    complexity_score: int = 0
    matched_tier2_count: int = 0
    compliance_issues: list[str] = field(default_factory=list)
    format_issues: list[str] = field(default_factory=list)
    repair_attempted: bool = False
    escalated: bool = False
    deep_pass: bool = False
    fallback_triggered: bool = False
    pack_used: str = "enterprise"
    sub_calls: list[dict] = field(default_factory=list)
    cached_tokens: int = 0
    frontier_budget_capped: bool = False
    verifier_checks: list[str] = field(default_factory=list)
    precedents_used: list[str] = field(default_factory=list)
    verifier_post_issues: list[str] = field(default_factory=list)


def list_available_packs() -> list[str]:
    packs: list[str] = []
    if PACKS_DIR.exists():
        for child in sorted(PACKS_DIR.iterdir()):
            if child.is_dir() and not child.name.startswith(("_", ".")):
                packs.append(child.name)
    return packs or ["enterprise"]


def get_pack_config(pack: str | None = None) -> dict:
    p_name = (pack or DEFAULT_PACK or "enterprise").strip().lower()
    pack_dir = PACKS_DIR / p_name
    if not pack_dir.exists():
        fallback_dir = PACKS_DIR / "enterprise"
        pack_dir = fallback_dir if fallback_dir.exists() else None
        if pack_dir is not None:
            p_name = "enterprise"

    cfg = {
        "name": p_name,
        "secular": True,
        "matrix_compact": True,
        "enable_verifier": True,
        "enable_precedents": True,
        "pack_dir": pack_dir,
    }
    if pack_dir is not None:
        cfg_file = pack_dir / "pack_config.json"
        if cfg_file.exists():
            try:
                loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cfg.update(loaded)
                    cfg["pack_dir"] = pack_dir
            except (OSError, json.JSONDecodeError):
                pass
    return cfg


def resolve_role_path(
    role: str,
    pack: str | None = None,
) -> pathlib.Path:
    p_cfg = get_pack_config(pack)
    pack_dir = p_cfg.get("pack_dir") or (PACKS_DIR / "enterprise")
    role_filenames = {
        "principle_ledger": "Principle Ledger.md",
        "goals_layer": "Goals Layer.md",
        "precedents": "precedents.json",
    }
    fname = role_filenames.get(role)
    if not fname:
        raise KeyError(f"Unknown role: {role}")
    return pathlib.Path(pack_dir) / fname


def get_min_call_interval(tier_override: str | None = None) -> float:
    raw_interval = os.environ.get("CUBIT_MIN_CALL_INTERVAL", "").strip()
    if raw_interval:
        try:
            return max(0.0, float(raw_interval))
        except ValueError:
            pass
    tier = (tier_override or os.environ.get("CUBIT_API_TIER", "")).strip().lower()
    if tier in ("tier1", "tier-1", "tier_1", "paid", "1"):
        return DEFAULT_TIER1_MIN_INTERVAL
    return DEFAULT_FREE_MIN_INTERVAL


def _pace_model_request(model: str, min_interval: float | None = None) -> float:
    interval = get_min_call_interval() if min_interval is None else max(0.0, float(min_interval))
    if interval <= 0.0:
        return 0.0

    with _STATE_LOCK:
        now = time.time()
        last_ts = _MEM_LAST_CALL.get(model, 0.0)
        disk: dict = {}
        if _PACER_FILE.exists():
            try:
                parsed = json.loads(_PACER_FILE.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    disk = parsed
                    if isinstance(disk.get(model), (int, float)):
                        last_ts = max(last_ts, float(disk[model]))
            except (OSError, json.JSONDecodeError):
                pass

        scheduled_ts = max(now, last_ts + interval)
        wait_s = max(0.0, scheduled_ts - now)
        _MEM_LAST_CALL[model] = scheduled_ts
        disk[model] = scheduled_ts
        _atomic_write_json(_PACER_FILE, disk)

    if wait_s > 0.0:
        time.sleep(wait_s)
    return wait_s


def _read_cooldowns() -> dict[str, float]:
    with _STATE_LOCK:
        now = time.time()
        merged = {m: ts for m, ts in _MEM_COOLDOWN.items() if ts > now}
        if _COOLDOWN_FILE.exists():
            try:
                disk = json.loads(_COOLDOWN_FILE.read_text(encoding="utf-8"))
                if isinstance(disk, dict):
                    for m, ts in disk.items():
                        if isinstance(ts, (int, float)) and ts > now:
                            merged[m] = max(merged.get(m, 0.0), float(ts))
            except (OSError, json.JSONDecodeError):
                pass
        _MEM_COOLDOWN.clear()
        _MEM_COOLDOWN.update(merged)
        return dict(merged)


def _mark_model_cooldown(model: str, seconds: float = MODEL_COOLDOWN_503_SECONDS) -> None:
    with _STATE_LOCK:
        now = time.time()
        current = {m: ts for m, ts in _MEM_COOLDOWN.items() if ts > now}
        if _COOLDOWN_FILE.exists():
            try:
                disk = json.loads(_COOLDOWN_FILE.read_text(encoding="utf-8"))
                if isinstance(disk, dict):
                    for m, ts in disk.items():
                        if isinstance(ts, (int, float)) and ts > now:
                            current[m] = max(current.get(m, 0.0), float(ts))
            except (OSError, json.JSONDecodeError):
                pass
        until = now + seconds
        current[model] = max(current.get(model, 0.0), until)
        _MEM_COOLDOWN.clear()
        _MEM_COOLDOWN.update(current)
        _atomic_write_json(_COOLDOWN_FILE, current)


def reset_model_cooldowns() -> None:
    with _STATE_LOCK:
        _MEM_COOLDOWN.clear()
        _MEM_LAST_CALL.clear()
        for path in (_COOLDOWN_FILE, _PACER_FILE):
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass


def get_api_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
    return api_key


def _call_single_model(
    api_key: str,
    model: str,
    data_bytes: bytes,
    timeout: int,
) -> tuple[str | None, int | None, str, dict]:
    _pace_model_request(model)
    url = f"{API_BASE_URL}/{model}:generateContent"
    req = urllib.request.Request(
        url,
        data=data_bytes,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        candidates = body.get("candidates", [])
        usage_meta = body.get("usageMetadata", {}) or {}
        prompt_tok = int(usage_meta.get("promptTokenCount", 0) or 0)
        cand_tok = int(usage_meta.get("candidatesTokenCount", 0) or 0)
        thoughts_tok = int(usage_meta.get("thoughtsTokenCount", 0) or 0)
        cached_tok = int(usage_meta.get("cachedContentTokenCount", 0) or 0)
        total_tok = int(usage_meta.get("totalTokenCount", 0) or (prompt_tok + cand_tok + thoughts_tok))
        usage = {
            "prompt": prompt_tok,
            "completion": cand_tok,
            "thoughts": thoughts_tok,
            "cached": cached_tok,
            "total": total_tok,
        }
        if not candidates:
            return "", 200, "", usage
        usage["finish_reason"] = str(candidates[0].get("finishReason", "") or "")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought")).strip()
        return text, 200, "", usage
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        return None, e.code, err_body, {}
    except (urllib.error.URLError, TimeoutError) as e:
        return None, 503, str(e), {}


def generate_content_detailed(
    api_key: str,
    model: str,
    user_text: str,
    system_instruction: str | None = None,
    temperature: float = 0.2,
    timeout: int = 90,
    allow_fallback: bool = True,
    max_attempts_per_model: int = 1,
    fallback_models: tuple[str, ...] | None = None,
    max_output_tokens: int | None = None,
    thinking_budget: int | None = None,
    response_mime_type: str | None = None,
) -> GenerationResult:
    gen_cfg: dict = {"temperature": temperature}
    if max_output_tokens is not None and int(max_output_tokens) > 0:
        gen_cfg["maxOutputTokens"] = int(max_output_tokens)
    if thinking_budget is not None and int(thinking_budget) >= 0:
        tb_val = int(thinking_budget)
        gen_cfg["thinkingConfig"] = {"thinkingBudget": tb_val}
        # Gemini counts thoughts + visible text against maxOutputTokens; never allow
        # thinkingBudget >= maxOutputTokens to starve visible output to 0 chars.
        if tb_val > 0 and "maxOutputTokens" in gen_cfg and gen_cfg["maxOutputTokens"] <= tb_val:
            gen_cfg["maxOutputTokens"] = tb_val + 2048
    if response_mime_type:
        gen_cfg["responseMimeType"] = str(response_mime_type)

    payload: dict = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_text}],
            }
        ],
        "generationConfig": gen_cfg,
    }
    if system_instruction:
        payload["systemInstruction"] = {
            "parts": [{"text": system_instruction}],
        }

    data_bytes = json.dumps(payload).encode("utf-8")
    pool = fallback_models if fallback_models is not None else MODEL_FALLBACKS

    if allow_fallback:
        ordered_base = [model] + [m for m in pool if m != model]
        cooldowns = _read_cooldowns()
        healthy = [m for m in ordered_base if m not in cooldowns]
        cooling = [m for m in ordered_base if m in cooldowns]
        candidate_models = healthy + cooling
    else:
        candidate_models = [model]

    last_code = None
    last_err = ""
    effective_attempts = max(1, max_attempts_per_model if allow_fallback else max(2, max_attempts_per_model))

    for m_idx, target_model in enumerate(candidate_models):
        is_last_model = (m_idx == len(candidate_models) - 1)
        attempts = effective_attempts if (not allow_fallback or is_last_model) else 1
        cur_bytes = data_bytes
        for attempt in range(attempts):
            text, code, err_body, usage = _call_single_model(api_key, target_model, cur_bytes, timeout)
            # Progressive selective HTTP-400 fallback: strip thinkingConfig FIRST (preserving responseMimeType),
            # then strip responseMimeType only if a second HTTP 400 occurs.
            if text is None and code == 400 and ("thinkingConfig" in gen_cfg or "responseMimeType" in gen_cfg):
                for opt_k in ("thinkingConfig", "responseMimeType"):
                    if text is not None or code != 400:
                        break
                    stripped_payload = json.loads(cur_bytes.decode("utf-8"))
                    gcfg = stripped_payload.get("generationConfig", {})
                    if opt_k in gcfg:
                        gcfg.pop(opt_k, None)
                        cur_bytes = json.dumps(stripped_payload).encode("utf-8")
                        text, code, err_body, usage = _call_single_model(api_key, target_model, cur_bytes, timeout)

            if text is not None and usage.get("finish_reason") == "MAX_TOKENS" and max_output_tokens is not None:
                cur_cap = int(max_output_tokens)
                max_expand = 8192 if not text.strip() else 4096
                if cur_cap < max_expand:
                    expanded_payload = json.loads(cur_bytes.decode("utf-8"))
                    expanded_payload.setdefault("generationConfig", {})["maxOutputTokens"] = min(max_expand, cur_cap * 2)
                    exp_bytes = json.dumps(expanded_payload).encode("utf-8")
                    text2, code2, err_body2, usage2 = _call_single_model(api_key, target_model, exp_bytes, timeout)
                    if text2 is not None and text2.strip():
                        text, code, err_body, usage = text2, code2, err_body2, usage2
            elif text is not None and not text.strip():
                text2, code2, err_body2, usage2 = _call_single_model(api_key, target_model, cur_bytes, timeout)
                if text2 is not None and text2.strip():
                    text, code, err_body, usage = text2, code2, err_body2, usage2

            if text is not None:
                return GenerationResult(
                    text=text,
                    model_used=target_model,
                    usage=usage,
                    fallback_triggered=(target_model != model),
                )
            last_code = code
            last_err = err_body
            if code in (429, 500, 502, 503, 504):
                if allow_fallback and not is_last_model:
                    cd = MODEL_COOLDOWN_429_SECONDS if code == 429 else MODEL_COOLDOWN_503_SECONDS
                    _mark_model_cooldown(target_model, cd)
                    print(
                        f"[Cubit] {target_model} HTTP {code}; cooling down {int(cd)}s and failing over...",
                        file=sys.stderr,
                    )
                    time.sleep(0.3)
                    break
                wait_s = min(20.0, 2.5 * (2 ** attempt)) + random.uniform(0.2, 0.8)
                print(
                    f"[Cubit] {target_model} HTTP {code}; retrying in {wait_s:.1f}s...",
                    file=sys.stderr,
                )
                time.sleep(wait_s)
            else:
                raise RuntimeError(f"API HTTP Error {code} ({target_model}): {err_body}")

    raise RuntimeError(
        f"API HTTP Error {last_code} across candidate models {candidate_models}: {last_err}"
    )


def generate_content(
    api_key: str,
    model: str,
    user_text: str,
    system_instruction: str | None = None,
    temperature: float = 0.2,
    timeout: int = 90,
    allow_fallback: bool = True,
) -> str:
    return generate_content_detailed(
        api_key=api_key,
        model=model,
        user_text=user_text,
        system_instruction=system_instruction,
        temperature=temperature,
        timeout=timeout,
        allow_fallback=allow_fallback,
    ).text


def strip_frontmatter(raw: str) -> str:
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return raw.strip()


def parse_principle_entries(ledger_text: str) -> list[dict]:
    entries: list[dict] = []
    current_domain = ""
    pat = re.compile(
        r"^\s*[-*]\s+\*\*(P\d+\.\d+(?:\.\d+)?[a-z]?)\*\*\s*(?:\*\(([^)]+)\)\*)?\s*:\s*(.+)$"
    )
    for line in strip_frontmatter(ledger_text).splitlines():
        if line.startswith("## "):
            current_domain = line.lstrip("# ").strip()
            continue
        m = pat.match(line)
        if not m:
            continue
        pid = m.group(1)
        meta_raw = (m.group(2) or "").strip()
        stmt = m.group(3).strip()
        status = "Canon" if "canon" in meta_raw.lower() else "Provisional"
        entries.append({
            "id": pid,
            "status": status,
            "domain": current_domain,
            "text": stmt,
        })
    return entries


def parse_goals_and_practices(goals_text: str) -> tuple[dict[str, dict], dict[str, dict]]:
    goals: dict[str, dict] = {}
    practices: dict[str, dict] = {}
    goal_pat = re.compile(r"^\s*[-*]\s+\*\*(G\d+)\s*[\u2014\u2013\-]+\s*([^:*]+?):\*\*\s*(.+)$")
    prac_pat = re.compile(r"^\s*[-*]\s+`?(Pr\d+)`?\s+\*\*([^:*]+?):\*\*\s*(.+)$")

    for line in strip_frontmatter(goals_text).splitlines():
        mg = goal_pat.match(line)
        if mg:
            goals[mg.group(1)] = {"title": mg.group(2).strip(), "text": mg.group(3).strip()}
            continue
        mp = prac_pat.match(line)
        if mp:
            practices[mp.group(1)] = {"title": mp.group(2).strip(), "text": mp.group(3).strip()}
    return goals, practices


def load_pack_guideline_counts(pack: str | None = None) -> dict[str, int]:
    ledger_path = resolve_role_path("principle_ledger", pack=pack)
    goals_path = resolve_role_path("goals_layer", pack=pack)
    p_entries = parse_principle_entries(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else []
    goals, practices = (
        parse_goals_and_practices(goals_path.read_text(encoding="utf-8"))
        if goals_path.exists()
        else ({}, {})
    )
    return {
        "principles": len(p_entries),
        "goals": len(goals),
        "practices": len(practices),
    }


_ROOT_WORD_RE = re.compile(r"[a-z]{3,}")
_ROOT_STEM_RE = re.compile(
    r"(?:ingly|edly|ation|ition|ness|ment|able|ible|ing|ies|ied|ers|est|ion|ity|ous|ive|ful|ed|es|ly|s)$"
)


def _unique_roots(text: str) -> set[str]:
    unique_words = set(_ROOT_WORD_RE.findall((text or "").lower())) - _STOPWORDS
    roots: set[str] = set()
    for w in unique_words:
        root = _ROOT_STEM_RE.sub("", w)
        roots.add(root if len(root) >= 3 else w)
    return roots


def select_matched_tier2_ids(
    ledger_text: str,
    mode: str = "audit",
    prompt: str = "",
    max_provisionals: int = 4,
) -> list[str]:
    entries = parse_principle_entries(ledger_text)
    if not entries:
        return []
    canon_ids = {e["id"] for e in entries if e["status"] == "Canon"}
    prompt_roots = _unique_roots(prompt or "")

    scored_extra: list[tuple[int, int, str]] = []
    for idx, e in enumerate(entries):
        if e["id"] in canon_ids:
            continue
        sc = len(prompt_roots & _unique_roots(e["text"])) * 2
        if sc > 0:
            scored_extra.append((sc, -idx, e["id"]))

    scored_extra.sort(reverse=True)
    return [pid for _, _, pid in scored_extra[:max_provisionals]]


def count_matched_tier2_for_prompt(
    prompt: str,
    mode: str = "audit",
    max_provisionals: int = 4,
    pack: str | None = None,
) -> int:
    ledger_path = resolve_role_path("principle_ledger", pack=pack)
    if not ledger_path.exists():
        return 0
    return len(
        select_matched_tier2_ids(
            ledger_path.read_text(encoding="utf-8"),
            mode=mode,
            prompt=prompt,
            max_provisionals=max_provisionals,
        )
    )


def format_ledger_for_prompt(
    ledger_text: str,
    mode: str = "audit",
    prompt: str = "",
    compact: bool = True,
    max_provisionals: int = 4,
    matrix_compact: bool = True,
) -> str:
    entries = parse_principle_entries(ledger_text)
    if not entries:
        return strip_frontmatter(ledger_text)

    use_full = (not compact) or (mode.lower() == "matrix" and not matrix_compact)
    if use_full:
        lines = [f"### Operational Reasoning Guidelines ({len(entries)} principles)"]
        last_domain = None
        for e in entries:
            if e["domain"] != last_domain:
                last_domain = e["domain"]
                short_dom = re.sub(r"\s*\([^)]*\)", "", last_domain).strip()
                lines.append(f"#### {short_dom}")
            lines.append(f"- {e['text']}")
        return "\n".join(lines)

    canon_ids = {e["id"] for e in entries if e["status"] == "Canon"}
    chosen_extra = set(
        select_matched_tier2_ids(ledger_text, mode=mode, prompt=prompt, max_provisionals=max_provisionals)
    )
    final_ids = canon_ids | chosen_extra
    selected = [e for e in entries if e["id"] in final_ids]

    lines = ["REASONING GUIDELINES (apply rigorously in plain English; never emit internal codes):"]
    for e in selected:
        lines.append(f"- {e['text']}")
    return "\n".join(lines)


def _compact_clause(text: str, strip_parenthetical: bool = True) -> str:
    out = re.sub(r"\s*\(`P[^)]*\)\.?$", ".", text.strip())
    if strip_parenthetical:
        out = re.sub(r"\s*\([^)]{15,}\)", "", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def format_goals_for_prompt(goals_text: str, compact: bool = True) -> str:
    goals, practices = parse_goals_and_practices(goals_text)
    if not goals and not practices:
        return "### Goals & Practices\n" + strip_frontmatter(goals_text)

    if not compact:
        lines = ["### Operational Goals & Practices"]
        for info in goals.values():
            lines.append(f"- **{info['title']}:** {info['text']}")
        for info in practices.values():
            lines.append(f"- **{info['title']}:** {info['text']}")
        return "\n".join(lines)

    lines = ["OPERATIONAL GOALS & PRACTICES:"]
    for info in goals.values():
        lines.append(f"- {info['title']}: {_compact_clause(info['text'])}")
    for info in practices.values():
        title_clean = re.sub(r"\s*\([^)]*\)", "", info["title"]).strip()
        lines.append(f"- {title_clean}: {_compact_clause(info['text'])}")
    return "\n".join(lines)


def build_discipline_components(
    mode: str = "audit",
    prompt: str = "",
    compact: bool = True,
    pack: str | None = None,
    frontier: bool = False,
) -> dict[str, str]:
    p_cfg = get_pack_config(pack)
    matrix_compact = bool(p_cfg.get("matrix_compact", True))
    parts: dict[str, str] = {}

    # Static-first ordering (Principles -> Goals -> Kernel) maximizes free Gemini implicit prefix cache hits across modes
    ledger_path = resolve_role_path("principle_ledger", pack=pack)
    if ledger_path.exists():
        parts["principle_ledger"] = format_ledger_for_prompt(
            ledger_path.read_text(encoding="utf-8"),
            mode=mode,
            prompt=prompt,
            compact=compact,
            matrix_compact=matrix_compact,
        )

    goals_path = resolve_role_path("goals_layer", pack=pack)
    if goals_path.exists():
        parts["goals_layer"] = format_goals_for_prompt(
            goals_path.read_text(encoding="utf-8"),
            compact=(compact or matrix_compact),
        )

    parts["operating_kernel"] = (
        ENTERPRISE_FRONTIER_COMPANION_KERNEL if frontier else ENTERPRISE_COMPANION_KERNEL
    )

    # Omit short 3-line 1-shot anchors on Frontier tier so deep reasoning is never compressed into shallow brevity
    if not frontier:
        anchor = ENTERPRISE_GOLDEN_ANCHORS.get(mode.lower())
        if anchor:
            parts["golden_anchor"] = anchor

    return parts


def load_core_discipline(
    mode: str = "audit",
    prompt: str = "",
    compact: bool = True,
    pack: str | None = None,
    frontier: bool = False,
) -> str:
    parts = build_discipline_components(mode=mode, prompt=prompt, compact=compact, pack=pack, frontier=frontier)
    return "\n\n".join(v for v in parts.values() if v)


def _get_mode_instruction(mode: str, pack: str | None = None) -> str:
    return MODE_INSTRUCTIONS[mode]


def estimate_prompt_budget(
    mode: str,
    prompt: str,
    compact: bool = True,
    pack: str | None = None,
    frontier: bool = False,
) -> dict:
    p_cfg = get_pack_config(pack)
    parts = build_discipline_components(mode=mode, prompt=prompt, compact=compact, pack=pack, frontier=frontier)
    breakdown = {}
    mi = _get_mode_instruction(mode, pack=pack)
    total_chars = len(mi)
    breakdown["mode_instruction"] = {"chars": total_chars, "est_tokens": round(total_chars / 4)}
    for name, text in parts.items():
        c = len(text)
        total_chars += c
        breakdown[name] = {"chars": c, "est_tokens": round(c / 4)}
    if mode in ("audit", "resolve"):
        af = len(build_answer_first_instruction(mode))
        total_chars += af
        breakdown["answer_first_contract"] = {"chars": af, "est_tokens": round(af / 4)}
    t2_count = count_matched_tier2_for_prompt(prompt, mode=mode, pack=pack)
    cx = score_prompt_complexity(prompt, mode, t2_count)
    _, v_cats, _, p_ids = _prepare_neuro_symbolic_context(prompt, mode, p_cfg)
    return {
        "version": CUBIT_VERSION,
        "pack": p_cfg["name"],
        "mode": mode,
        "compact": compact,
        "frontier_envelope": frontier,
        "complexity_score": cx,
        "matched_tier2_count": t2_count,
        "verifier_checks": v_cats,
        "precedents_used": p_ids,
        "routed_initial_tier": (
            "specialist_flash"
            if (cx >= COMPLEXITY_DEEP_THRESHOLD and os.environ.get("CUBIT_HYBRID_SPECIALIST", "1").strip().lower() not in ("0", "false", "no", "off"))
            else ("direct_frontier" if cx >= COMPLEXITY_ESCALATION_THRESHOLD else ("fast_deep" if cx >= COMPLEXITY_DEEP_THRESHOLD else "fast"))
        ),
        "total_system_chars": total_chars,
        "est_system_tokens": round(total_chars / 4),
        "pacer_interval_s": get_min_call_interval(),
        "breakdown": breakdown,
    }


_OPENING_MODE_PATTERNS: dict[str, re.Pattern] = {
    "audit": re.compile(r"^(?:please\s+)?(?:audit|fact-check|stress-test|verify|critique|evaluate\s+this\s+claim)\b", re.IGNORECASE),
    "resolve": re.compile(r"^(?:please\s+)?(?:decide|resolve|choose\s+between|should\s+(?:we|i)\b|review\s+[^\n.]{0,50}\band\s+decide\b)", re.IGNORECASE),
    "concord": re.compile(r"^(?:please\s+)?(?:reconcile|align|bridge|mediate|harmonize|find\s+common\s+ground)\b", re.IGNORECASE),
    "matrix": re.compile(r"^(?:please\s+)?(?:map(?:\s+out)?|blueprint|design\s+(?:a|an|the)|architect|build\s+a\s+(?:roadmap|workflow|architecture))\b", re.IGNORECASE),
}
_CLOSING_MODE_PATTERNS: dict[str, re.Pattern] = {
    "audit": re.compile(r"\b(?:audit|fact-check|stress-test|is\s+this\s+claim\s+(?:valid|true|sound))\b", re.IGNORECASE),
    "resolve": re.compile(r"^(?:should\s+(?:we|i)\b|decide\b|which\s+option\b)", re.IGNORECASE),
    "concord": re.compile(r"^(?:align\s+(?:all|both|these)|reconcile\b|balance\s+all\b|find\s+common\s+ground\b)", re.IGNORECASE),
    "matrix": re.compile(r"^(?:map\s+(?:the|immediate|recovery|out)\b|blueprint\b|design\s+the\s+architecture\b)", re.IGNORECASE),
}


def _count_cue_hits(cues: tuple[str, ...], text_lower: str) -> int:
    hits = 0
    for cue in cues:
        if " " in cue or "." in cue or "-" in cue:
            if cue in text_lower:
                hits += 1
        else:
            if re.search(rf"\b{re.escape(cue)}\b", text_lower):
                hits += 1
    return hits


def heuristic_route(prompt: str) -> str | None:
    raw = (prompt or "").strip()
    if not raw:
        return None
    p = raw.lower()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    first_line = lines[0] if lines else raw
    last_line = lines[-1] if len(lines) > 1 else ""

    scores = {
        "audit": _count_cue_hits(AUDIT_CUES, p),
        "resolve": _count_cue_hits(RESOLVE_CUES, p),
        "concord": _count_cue_hits(CONCORD_CUES, p),
        "matrix": _count_cue_hits(MATRIX_CUES, p),
    }

    # Explicit opening imperative directive carries highest structural weight (+4)
    for mode_k, pat in _OPENING_MODE_PATTERNS.items():
        if pat.search(first_line):
            scores[mode_k] += 4

    # Explicit closing directive line carries secondary weight (+2)
    if last_line:
        for mode_k, pat in _CLOSING_MODE_PATTERNS.items():
            if pat.search(last_line):
                scores[mode_k] += 2

    best_mode = max(scores, key=scores.get)
    best_score = scores[best_mode]
    if best_score == 0:
        return None
    if list(scores.values()).count(best_score) > 1:
        return None
    return best_mode


def classify_with_model(api_key: str, prompt: str) -> str:
    router_prompt = (
        "Classify the user prompt into exactly ONE mode: audit, resolve, concord, or matrix.\n"
        "- audit: check claims, hidden assumptions, logic flaws, or numbers\n"
        "- resolve: weigh decisions, trade-offs, next steps\n"
        "- concord: reconcile or compare clashing viewpoints or teams\n"
        "- matrix: blueprint a multi-part system, roadmap, or multi-variable architecture\n"
        "Reply with ONLY the single lowercase word.\n\n"
        f"Prompt: {prompt}"
    )
    raw = generate_content(
        api_key=api_key,
        model=MODEL_ROUTER,
        user_text=router_prompt,
        temperature=0.0,
    ).lower()
    for mode in VALID_MODES:
        if mode in raw:
            return mode
    return "audit"


def select_multi_modes(prompt: str) -> list[str]:
    p = prompt.lower()
    picked: list[str] = []
    cue_map = [
        ("audit", AUDIT_CUES),
        ("concord", CONCORD_CUES),
        ("resolve", RESOLVE_CUES),
        ("matrix", MATRIX_CUES),
    ]
    for mode, cues in cue_map:
        if any(cue in p for cue in cues):
            picked.append(mode)
    if len(picked) < 2:
        for default_m in ("audit", "resolve", "matrix"):
            if default_m not in picked:
                picked.append(default_m)
            if len(picked) == 2:
                break
    return picked[:3]


def score_prompt_complexity(prompt: str, mode: str, matched_tier2_count: int = 0) -> int:
    text = prompt or ""
    p_low = text.lower()
    score = 0
    if (mode or "").lower() in ("matrix", "concord"):
        score += 2
    if any(cue in p_low for cue in MULTI_CONSTRAINT_CUES):
        score += 2
    if len(text) > 600 or text.count("?") > 2:
        score += 1
    if matched_tier2_count >= 3:
        score += 1

    # General compound high-stakes complexity (regulatory/legal/security/financial risk + dense quantitative constraints)
    quant_hits = len(_QUANT_CONSTRAINT_RE.findall(text))
    high_stakes_hits = sum(1 for cue in HIGH_STAKES_EXPOSURE_CUES if cue in p_low)
    if high_stakes_hits >= 1 and quant_hits >= 3:
        score += 2
        if quant_hits >= 7:
            score += 2

    # General structural complexity: embedded Markdown/CSV/TSV/semicolon table or >= 2 distinct multi-document blocks
    has_md_table = ("|" in text) and bool(_MD_TABLE_CX_RE.search(text))
    has_csv_block = (
        ("```" in text or "," in text or "\t" in text or ";" in text)
        and bool(_CSV_BLOCK_CX_RE.search(text))
    )
    doc_blocks = len(_DOC_BLOCK_CX_RE.findall(text)) if ":" in text else 0
    if has_md_table or has_csv_block or doc_blocks >= 2:
        score += 2
    return score


def _merge_usage(acc: dict, delta: dict) -> dict:
    p = int(acc.get("prompt", 0) or 0) + int((delta or {}).get("prompt", 0) or 0)
    c = int(acc.get("completion", 0) or 0) + int((delta or {}).get("completion", 0) or 0)
    th = int(acc.get("thoughts", 0) or 0) + int((delta or {}).get("thoughts", 0) or 0)
    ca = int(acc.get("cached", 0) or 0) + int((delta or {}).get("cached", 0) or 0)
    t = int(acc.get("total", 0) or 0) + int((delta or {}).get("total", 0) or 0)
    if t == 0 and (p or c or th):
        t = p + c + th
    return {"prompt": p, "completion": c, "thoughts": th, "cached": ca, "total": t}


def _build_mode_payload(
    mode: str,
    prompt: str,
    discipline_text: str,
    pack: str | None = None,
    verified_block: str = "",
    precedents_block: str = "",
) -> tuple[str, str]:
    system_parts: list[str] = []
    if discipline_text:
        system_parts.append(discipline_text)
    if precedents_block:
        system_parts.append(precedents_block)
    system_parts.append(_get_mode_instruction(mode, pack=pack))
    if mode in ("audit", "resolve"):
        system_parts.append(build_answer_first_instruction(mode))

    user_content = f"{prompt}\n\n{verified_block}" if verified_block else prompt
    return "\n\n".join(system_parts), user_content


def run_cubit_mode_detailed(
    api_key: str,
    mode: str,
    prompt: str,
    discipline_text: str,
    model: str | None = None,
    allow_fallback: bool = True,
    fallback_models: tuple[str, ...] | None = None,
    pack: str | None = None,
    max_output_tokens: int | None = None,
    thinking_budget: int | None = None,
    timeout: int = FAST_TIMEOUT_SECONDS,
    verified_block: str = "",
    precedents_block: str = "",
) -> GenerationResult:
    sys_inst, user_content = _build_mode_payload(
        mode,
        prompt,
        discipline_text,
        pack=pack,
        verified_block=verified_block,
        precedents_block=precedents_block,
    )
    return generate_content_detailed(
        api_key=api_key,
        model=model or MODEL_REASONING,
        user_text=user_content,
        system_instruction=sys_inst,
        temperature=0.2,
        timeout=timeout,
        allow_fallback=allow_fallback,
        fallback_models=fallback_models,
        max_output_tokens=max_output_tokens,
        thinking_budget=thinking_budget,
    )


def run_cubit_mode(
    api_key: str,
    mode: str,
    prompt: str,
    discipline_text: str,
    model: str | None = None,
    allow_fallback: bool = True,
    pack: str | None = None,
) -> str:
    return run_cubit_mode_detailed(
        api_key=api_key,
        mode=mode,
        prompt=prompt,
        discipline_text=discipline_text,
        model=model,
        allow_fallback=allow_fallback,
        pack=pack,
    ).text


def _evaluate_output_gates(
    output_text: str,
    mode: str,
) -> tuple[list[str], bool]:
    """
    Evaluates deterministic Answer-First format compliance and standalone escalation signals.
    Returns: (format_issues, has_escalate).
    """
    format_issues: list[str] = []
    work_scope = output_text or ""

    if mode in ("audit", "resolve"):
        parsed = parse_cubit_response(output_text)
        format_issues = check_answer_first_compliance(parsed)
        work_scope = parsed.work or output_text
    elif mode in ("concord", "matrix"):
        if ANSWER_MARKER in work_scope or WORK_MARKER in work_scope:
            format_issues.append(f"Unexpected ===ANSWER=== / ===WORK=== delimiters in {mode} mode.")

    has_escalate = bool(
        re.search(
            r"(?:^|\n)\s*(?:[-*]\s*)?\[ESCALATE\]\s*(?:\([^)]*\)\.?)?\s*(?:$|\n)",
            work_scope or "",
            flags=re.IGNORECASE,
        )
    )
    return format_issues, has_escalate


_KEY_NUMBER_RE = re.compile(
    r"(?:\$[\d.,]+(?:\s*(?:thousand|million|billion|[kKmMbB])\b)?|\b\d+(?:\.\d+)?%|\b\d{2,}(?:,\d{3})*(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kKmMbB])\b)?)",
    flags=re.IGNORECASE,
)


def _extract_key_numbers(text: str) -> set[str]:
    out: set[str] = set()
    for m in _KEY_NUMBER_RE.findall(text or ""):
        norm = m.replace(",", "").lower().rstrip(".").strip()
        if norm:
            out.add(norm)
    return out


def _preserves_key_numbers(original_text: str, repaired_text: str) -> bool:
    orig_nums = _extract_key_numbers(original_text)
    if not orig_nums:
        return True
    rep_nums = _extract_key_numbers(repaired_text)
    if orig_nums.issubset(rep_nums):
        return True
    # Numeric equivalence fallback: '$1.12M', '$1,120,000', and '$1.12 million' represent the same magnitude
    if cubit_verifier is None:
        return False
    rep_vals = [
        v for v in (cubit_verifier.parse_scaled_number(tok) for tok in rep_nums)
        if v is not None
    ]
    for orig_tok in orig_nums:
        if orig_tok in rep_nums:
            continue
        ov = cubit_verifier.parse_scaled_number(orig_tok)
        if ov is None:
            return False
        tol = max(0.01, abs(ov) * 0.015)
        if not any(abs(rv - ov) <= tol for rv in rep_vals):
            return False
    return True


def run_adversarial_critique(
    api_key: str,
    mode: str,
    prompt: str,
    pass1_output: str,
    model: str | None = None,
    allow_fallback: bool = True,
    max_output_tokens: int | None = None,
    thinking_budget: int | None = None,
) -> GenerationResult:
    eff_max_out = max_output_tokens if max_output_tokens is not None else FAST_MAX_OUTPUT_TOKENS
    eff_tb = thinking_budget if thinking_budget is not None else (DEEP_THINKING_BUDGET if DEEP_THINKING_BUDGET >= 0 else None)
    critique_user = (
        f"MODE: {mode.upper()}\n"
        f"USER PROMPT:\n{prompt}\n\n"
        f"DRAFT RESPONSE TO AUDIT & REFINE:\n{pass1_output}"
    )
    return generate_content_detailed(
        api_key=api_key,
        model=model or MODEL_FAST,
        user_text=critique_user,
        system_instruction=ADVERSARIAL_CRITIQUE_SYSTEM_PROMPT,
        temperature=0.15,
        timeout=FAST_TIMEOUT_SECONDS,
        allow_fallback=allow_fallback,
        fallback_models=MODEL_FAST_FALLBACKS,
        max_output_tokens=eff_max_out,
        thinking_budget=eff_tb,
    )


def _prepare_neuro_symbolic_context(
    prompt: str,
    mode: str,
    pack_cfg: dict,
    enable_verifier: bool = True,
    enable_precedents: bool = True,
    return_report: bool = False,
):
    """
    Runs zero-cost deterministic Python verification (`cubit_verifier`) and selective
    episodic precedent retrieval (`cubit_memory`).
    Returns: (verified_block, verifier_categories, precedents_block, precedent_ids)
    or 5-tuple including `vrep` when `return_report=True`.
    """
    verified_block = ""
    verifier_cats: list[str] = []
    vrep = None
    if enable_verifier and cubit_verifier is not None:
        vrep = cubit_verifier.run_deterministic_verifiers(prompt)
        if vrep.has_findings:
            verified_block = vrep.format_prompt_block()
            verifier_cats = [c.category for c in vrep.checks]

    precedents_block = ""
    precedent_ids: list[str] = []
    if enable_precedents and cubit_memory is not None:
        pack_dir = pack_cfg.get("pack_dir")
        if isinstance(pack_dir, pathlib.Path):
            matched = cubit_memory.retrieve_precedents(prompt, pack_dir, top_k=3)
            if matched:
                precedents_block = cubit_memory.format_precedents_for_prompt(matched)
                precedent_ids = [str(m.get("id") or m.get("title", "")) for m in matched]

    if return_report:
        return verified_block, verifier_cats, precedents_block, precedent_ids, vrep
    return verified_block, verifier_cats, precedents_block, precedent_ids


SPECIALIST_DOMAIN_SCOPES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "premise_math_auditor": (
        frozenset({"P1.1", "P1.4", "P3.1", "P3.2", "P3.3", "P3.4", "P3.5", "P3.6"}),
        frozenset({"G1", "G5"}),
    ),
    "legal_ruin_auditor": (
        frozenset({"P1.3", "P1.5", "P1.6", "P2.6", "P4.2", "P4.3"}),
        frozenset({"G1", "G4", "G5"}),
    ),
    "structural_strategist": (
        frozenset({"P1.2", "P1.4", "P2.1", "P2.2", "P2.3", "P2.4", "P2.5", "P4.1", "P4.4"}),
        frozenset({"G2", "G3", "G4", "G5", "Pr01", "Pr02", "Pr03"}),
    ),
}


def build_specialist_discipline(
    lens_name: str,
    pack: str | None = None,
    fallback_discipline: str = "",
) -> str:
    """
    Returns a domain-scoped plain-English slice of the pack's guidelines for a specialist lens
    (~450-550 tokens instead of ~1,600), cutting specialist input cost ~35-40% while
    keeping every specialist laser-focused on its own domain principles.
    """
    if lens_name not in SPECIALIST_DOMAIN_SCOPES:
        return fallback_discipline

    allowed_p, allowed_g = SPECIALIST_DOMAIN_SCOPES[lens_name]
    ledger_path = resolve_role_path("principle_ledger", pack=pack)
    goals_path = resolve_role_path("goals_layer", pack=pack)
    if not ledger_path.exists():
        return fallback_discipline

    lines: list[str] = ["DOMAIN REASONING GUIDELINES (apply in plain English; zero internal codes):"]
    for e in parse_principle_entries(ledger_path.read_text(encoding="utf-8")):
        if e["id"] in allowed_p:
            lines.append(f"- {e['text']}")

    if goals_path.exists():
        goals, practices = parse_goals_and_practices(goals_path.read_text(encoding="utf-8"))
        lines.append("\nDOMAIN GOALS & PRACTICES:")
        for gid, info in goals.items():
            if gid in allowed_g:
                lines.append(f"- {info['title']}: {_compact_clause(info['text'])}")
        for prid, info in practices.items():
            if prid in allowed_g:
                title_clean = re.sub(r"\s*\([^)]*\)", "", info["title"]).strip()
                lines.append(f"- {title_clean}: {_compact_clause(info['text'])}")

    return "\n".join(lines)


def run_specialist_flash_pipeline(
    api_key: str,
    mode: str,
    prompt: str,
    discipline_text: str,
    pack_name: str,
    fast_target: str,
    verified_block: str = "",
    precedents_block: str = "",
    allow_fallback: bool = True,
    max_output_tokens: int | None = None,
    thinking_budget: int | None = None,
) -> tuple[GenerationResult, list[tuple[str, GenerationResult, float]]]:
    """
    Structured test-time compute on cheap Flash:
      1. Runs 3 parallel focused Flash micro-auditors (Premise/Math, Legal/Ruin, Structural/Third-Path).
      2. Synthesizes all verified specialist findings into one compliant final output on Flash.
    """
    spec_records: list[tuple[str, GenerationResult, float]] = []
    spec_outputs: dict[str, str] = {}
    spec_tb = thinking_budget if thinking_budget is not None else (
        SPECIALIST_THINKING_BUDGET if SPECIALIST_THINKING_BUDGET >= 0 else None
    )

    user_with_facts = f"{prompt}\n\n{verified_block}" if verified_block else prompt

    def _run_one(lens_name: str, lens_prompt: str) -> tuple[str, GenerationResult, float]:
        s_t0 = time.perf_counter()
        scoped_disc = build_specialist_discipline(lens_name, pack=pack_name, fallback_discipline=discipline_text)
        sys_parts = [scoped_disc] if scoped_disc else []
        if precedents_block:
            sys_parts.append(precedents_block)
        sys_parts.append(lens_prompt)
        gen = generate_content_detailed(
            api_key=api_key,
            model=fast_target,
            user_text=user_with_facts,
            system_instruction="\n\n".join(sys_parts),
            temperature=0.15,
            timeout=FAST_TIMEOUT_SECONDS,
            allow_fallback=allow_fallback,
            fallback_models=MODEL_FAST_FALLBACKS,
            max_output_tokens=SPECIALIST_MAX_OUTPUT_TOKENS,
            thinking_budget=spec_tb,
        )
        return lens_name, gen, s_t0

    lens_errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(SPECIALIST_LENSES)) as pool:
        fut_map = {pool.submit(_run_one, name, instr): name for name, instr in SPECIALIST_LENSES}
        for fut in concurrent.futures.as_completed(fut_map):
            lname_key = fut_map[fut]
            try:
                lname, res, st0 = fut.result()
                spec_records.append((f"specialist_{lname}", res, st0))
                if (res.text or "").strip():
                    spec_outputs[lname] = res.text
                else:
                    lens_errors.append(f"{lname_key}: empty output")
                    print(f"[Cubit] Specialist lens '{lname_key}' degraded: empty output", file=sys.stderr)
            except Exception as exc:
                lens_errors.append(f"{lname_key}: {exc}")
                print(f"[Cubit] Specialist lens '{lname_key}' degraded: {exc}", file=sys.stderr)
    if not spec_outputs:
        raise RuntimeError(f"All specialist lenses failed: {'; '.join(lens_errors) or 'no output'}")

    ordered_memos = "\n\n".join(
        f"### {name.upper()}\n{spec_outputs.get(name, '').strip()}"
        for name, _ in SPECIALIST_LENSES
        if spec_outputs.get(name, "").strip()
    )

    synth_sys_parts = [discipline_text] if discipline_text else []
    if precedents_block:
        synth_sys_parts.append(precedents_block)
    synth_sys_parts.append(_get_mode_instruction(mode, pack=pack_name))
    synth_sys_parts.append(SPECIALIST_SYNTHESIZER_INSTRUCTION)
    if mode in ("audit", "resolve"):
        synth_sys_parts.append(build_answer_first_instruction(mode))

    synth_user = (
        f"USER PROMPT:\n{prompt}\n\n"
        + (f"{verified_block}\n\n" if verified_block else "")
        + f"SPECIALIST AUDIT FINDINGS:\n{ordered_memos}"
    )

    syn_t0 = time.perf_counter()
    synth_gen = generate_content_detailed(
        api_key=api_key,
        model=fast_target,
        user_text=synth_user,
        system_instruction="\n\n".join(synth_sys_parts),
        temperature=0.15,
        timeout=FAST_TIMEOUT_SECONDS,
        allow_fallback=allow_fallback,
        fallback_models=MODEL_FAST_FALLBACKS,
        max_output_tokens=max_output_tokens or FAST_MAX_OUTPUT_TOKENS,
        thinking_budget=DEEP_THINKING_BUDGET if DEEP_THINKING_BUDGET >= 0 else None,
    )
    spec_records.append(("specialist_synthesizer", synth_gen, syn_t0))
    return synth_gen, spec_records


def run_cubit_routed(
    api_key: str,
    mode: str,
    prompt: str,
    discipline_text: str | None = None,
    compact: bool = True,
    tier: str = "hybrid",
    force_frontier: bool = False,
    deep: bool = False,
    model_override: str | None = None,
    fast_model_override: str | None = None,
    frontier_model_override: str | None = None,
    allow_fallback: bool = True,
    matched_tier2_count: int | None = None,
    pack: str | None = None,
    max_output_tokens: int | None = None,
    thinking_budget: int | None = None,
    enable_verifier: bool = True,
    enable_precedents: bool = True,
) -> RoutedExecutionResult:
    t0 = time.perf_counter()
    p_cfg = get_pack_config(pack)
    pack_name = p_cfg["name"]
    t2_count = (
        matched_tier2_count
        if matched_tier2_count is not None
        else count_matched_tier2_for_prompt(prompt, mode=mode, pack=pack_name)
    )
    complexity = score_prompt_complexity(prompt, mode, t2_count)

    eff_tier = "frontier" if force_frontier else (tier or "hybrid").strip().lower()
    if eff_tier not in ("fast", "hybrid", "frontier", "specialist"):
        eff_tier = "hybrid"

    verified_block, verifier_cats, precedents_block, precedent_ids, vrep = _prepare_neuro_symbolic_context(
        prompt=prompt,
        mode=mode,
        pack_cfg=p_cfg,
        enable_verifier=enable_verifier,
        enable_precedents=enable_precedents,
        return_report=True,
    )

    def _resolve_discipline(is_frontier: bool) -> str:
        if discipline_text is not None:
            return discipline_text
        return load_core_discipline(mode=mode, prompt=prompt, compact=compact, pack=pack_name, frontier=is_frontier)

    total_usage = {"prompt": 0, "completion": 0, "thoughts": 0, "cached": 0, "total": 0}
    sub_calls: list[dict] = []
    any_fallback = False
    frontier_budget_capped = False

    frontier_target = frontier_model_override or model_override or MODEL_FRONTIER
    fast_target = fast_model_override or model_override or MODEL_FAST

    eff_fast_max_out = max_output_tokens if max_output_tokens is not None else FAST_MAX_OUTPUT_TOKENS
    eff_frontier_max_out = max_output_tokens if max_output_tokens is not None else FRONTIER_MAX_OUTPUT_TOKENS
    eff_frontier_tb = (
        thinking_budget
        if thinking_budget is not None
        else (FRONTIER_THINKING_BUDGET if FRONTIER_THINKING_BUDGET > 0 else None)
    )
    eff_repair_tb = REPAIR_THINKING_BUDGET if REPAIR_THINKING_BUDGET >= 0 else None

    def _record_subcall(step: str, res: GenerationResult, step_t0: float) -> None:
        step_ms = int(round((time.perf_counter() - step_t0) * 1000))
        p_tok = int(res.usage.get("prompt", 0) or 0)
        c_tok = int(res.usage.get("completion", 0) or 0)
        th_tok = int(res.usage.get("thoughts", 0) or 0)
        ca_tok = int(res.usage.get("cached", 0) or 0)
        t_tok = int(res.usage.get("total", 0) or (p_tok + c_tok + th_tok))
        sub_calls.append({
            "step": step,
            "model": res.model_used,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "thoughts_tokens": th_tok,
            "cached_tokens": ca_tok,
            "total_tokens": t_tok,
            "latency_ms": step_ms,
        })

    def _check_post_verifier(text_to_check: str) -> list[str]:
        if enable_verifier and cubit_verifier is not None and vrep is not None and vrep.has_findings:
            return cubit_verifier.verify_output_against_checks(text_to_check, vrep)
        return []

    def _run_targeted_repair(
        candidate_text: str,
        candidate_issues: list[str],
        step_name: str,
        use_frontier: bool = False,
        preserve_numbers: bool = False,
        include_post_verifier: bool = False,
    ) -> tuple[str, list[str], bool, bool]:
        nonlocal total_usage, any_fallback
        repair_prompt = build_repair_prompt(candidate_text, candidate_issues, mode=mode)
        repair_sys_parts = [_get_mode_instruction(mode, pack=pack_name)]
        if mode in ("audit", "resolve"):
            repair_sys_parts.append(build_answer_first_instruction(mode))
        if include_post_verifier and verified_block:
            repair_sys_parts.append(verified_block)
        repair_sys = "\n".join(p for p in repair_sys_parts if p)
        rep_model = frontier_target if use_frontier else fast_target
        rep_pool = MODEL_FRONTIER_FALLBACKS if use_frontier else MODEL_FAST_FALLBACKS
        rep_timeout = FRONTIER_TIMEOUT_SECONDS if use_frontier else FAST_TIMEOUT_SECONDS
        rep_max_out = eff_frontier_max_out if use_frontier else eff_fast_max_out
        rep_tb = eff_frontier_tb if use_frontier else eff_repair_tb
        s_t0 = time.perf_counter()
        rep = generate_content_detailed(
            api_key=api_key,
            model=rep_model,
            user_text=repair_prompt,
            system_instruction=repair_sys,
            temperature=0.1,
            timeout=rep_timeout,
            allow_fallback=allow_fallback,
            fallback_models=rep_pool,
            max_output_tokens=rep_max_out,
            thinking_budget=rep_tb,
        )
        _record_subcall(step_name, rep, s_t0)
        total_usage = _merge_usage(total_usage, rep.usage)
        any_fallback = any_fallback or rep.fallback_triggered
        if not rep.text.strip():
            return candidate_text, [], False, False
        if preserve_numbers and not _preserves_key_numbers(candidate_text, rep.text):
            return candidate_text, [], False, False
        n_fmt, n_esc = _evaluate_output_gates(rep.text, mode)
        n_post = _check_post_verifier(rep.text) if include_post_verifier else []
        if len(n_fmt) + len(n_post) < len(candidate_issues):
            return rep.text, n_fmt, n_esc, True
        return candidate_text, [], False, False

    def _repair_frontier_output(
        candidate_text: str,
        candidate_issues: list[str],
        prefix: str,
        include_post_verifier: bool = False,
    ) -> tuple[str, list[str], bool]:
        rep_text, n_fmt, _, accepted = _run_targeted_repair(
            candidate_text,
            candidate_issues,
            f"{prefix}_flash_repair",
            use_frontier=False,
            preserve_numbers=(not include_post_verifier),
            include_post_verifier=include_post_verifier,
        )
        if accepted:
            return rep_text, n_fmt, True
        if _try_consume_frontier_budget():
            rep_text, n_fmt, _, accepted = _run_targeted_repair(
                candidate_text,
                candidate_issues,
                f"{prefix}_frontier_repair",
                use_frontier=True,
                preserve_numbers=False,
                include_post_verifier=include_post_verifier,
            )
            if accepted:
                return rep_text, n_fmt, True
        return candidate_text, [], False

    def _execute_specialist_tier(budget_capped: bool = False) -> RoutedExecutionResult:
        nonlocal total_usage, any_fallback
        synth_gen, spec_recs = run_specialist_flash_pipeline(
            api_key=api_key,
            mode=mode,
            prompt=prompt,
            discipline_text=_resolve_discipline(is_frontier=False),
            pack_name=pack_name,
            fast_target=fast_target,
            verified_block=verified_block,
            precedents_block=precedents_block,
            allow_fallback=allow_fallback,
            max_output_tokens=eff_fast_max_out,
            thinking_budget=thinking_budget,
        )
        for step_name, rec_gen, rec_t0 in spec_recs:
            _record_subcall(step_name, rec_gen, rec_t0)
            total_usage = _merge_usage(total_usage, rec_gen.usage)
            any_fallback = any_fallback or rec_gen.fallback_triggered
        current_text = synth_gen.text
        fmt_issues, _ = _evaluate_output_gates(current_text, mode)
        post_ver_issues = _check_post_verifier(current_text)
        all_issues = fmt_issues + post_ver_issues
        repair_attempted = False
        tier_used = "specialist_flash"
        if all_issues:
            repair_attempted = True
            rep_text, n_fmt, _, accepted = _run_targeted_repair(
                current_text,
                all_issues,
                "specialist_repair",
                use_frontier=False,
                preserve_numbers=(not post_ver_issues),
                include_post_verifier=bool(post_ver_issues),
            )
            if accepted:
                current_text = rep_text
                fmt_issues = n_fmt
                post_ver_issues = _check_post_verifier(current_text)
                if not fmt_issues and not post_ver_issues:
                    tier_used = "specialist_flash_repaired"
        latency_ms = int(round((time.perf_counter() - t0) * 1000))
        return RoutedExecutionResult(
            text=current_text,
            mode=mode,
            model_used=synth_gen.model_used,
            model_tier_used=tier_used,
            usage=total_usage,
            total_tokens=total_usage["total"],
            latency_ms=latency_ms,
            complexity_score=complexity,
            matched_tier2_count=t2_count,
            compliance_issues=list(fmt_issues),
            format_issues=fmt_issues,
            repair_attempted=repair_attempted,
            escalated=False,
            deep_pass=True,
            fallback_triggered=any_fallback,
            pack_used=pack_name,
            sub_calls=sub_calls,
            cached_tokens=total_usage.get("cached", 0),
            frontier_budget_capped=budget_capped,
            verifier_checks=verifier_cats,
            precedents_used=precedent_ids,
            verifier_post_issues=post_ver_issues,
        )

    if eff_tier == "specialist":
        return _execute_specialist_tier(budget_capped=False)

    hybrid_specialist_mode = os.environ.get("CUBIT_HYBRID_SPECIALIST", "1").strip().lower() not in ("0", "false", "no", "off")
    wants_direct_frontier = eff_tier == "frontier" or (
        eff_tier == "hybrid" and complexity >= COMPLEXITY_ESCALATION_THRESHOLD and not hybrid_specialist_mode
    )
    if wants_direct_frontier:
        if eff_tier == "frontier" or _try_consume_frontier_budget():
            s_t0 = time.perf_counter()
            gen = run_cubit_mode_detailed(
                api_key=api_key,
                mode=mode,
                prompt=prompt,
                discipline_text=_resolve_discipline(is_frontier=True),
                model=frontier_target,
                allow_fallback=allow_fallback,
                fallback_models=MODEL_FRONTIER_FALLBACKS,
                pack=pack_name,
                max_output_tokens=eff_frontier_max_out,
                thinking_budget=eff_frontier_tb,
                timeout=FRONTIER_TIMEOUT_SECONDS,
                verified_block=verified_block,
                precedents_block=precedents_block,
            )
            _record_subcall("direct_frontier", gen, s_t0)
            total_usage = _merge_usage(total_usage, gen.usage)
            any_fallback = any_fallback or gen.fallback_triggered
            current_text = gen.text
            fmt_issues, _ = _evaluate_output_gates(current_text, mode)
            post_ver_issues = _check_post_verifier(current_text)
            repair_triggers = fmt_issues + post_ver_issues
            repair_attempted = False
            tier_used = "direct_frontier"
            if repair_triggers:
                repair_attempted = True
                rep_text, n_fmt, accepted = _repair_frontier_output(
                    current_text, repair_triggers, "direct", include_post_verifier=bool(post_ver_issues)
                )
                if accepted:
                    current_text = rep_text
                    fmt_issues = n_fmt
                    post_ver_issues = _check_post_verifier(current_text)
                    if not fmt_issues and not post_ver_issues:
                        tier_used = "direct_frontier_repaired"
            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            return RoutedExecutionResult(
                text=current_text,
                mode=mode,
                model_used=gen.model_used,
                model_tier_used=tier_used,
                usage=total_usage,
                total_tokens=total_usage["total"],
                latency_ms=latency_ms,
                complexity_score=complexity,
                matched_tier2_count=t2_count,
                compliance_issues=list(fmt_issues),
                format_issues=fmt_issues,
                repair_attempted=repair_attempted,
                escalated=False,
                deep_pass=False,
                fallback_triggered=any_fallback,
                pack_used=pack_name,
                sub_calls=sub_calls,
                cached_tokens=total_usage.get("cached", 0),
                frontier_budget_capped=False,
                verifier_checks=verifier_cats,
                precedents_used=precedent_ids,
                verifier_post_issues=post_ver_issues,
            )
        else:
            frontier_budget_capped = True

    if eff_tier == "hybrid" and complexity >= COMPLEXITY_DEEP_THRESHOLD and hybrid_specialist_mode:
        return _execute_specialist_tier(budget_capped=frontier_budget_capped)

    eff_fast_tb = (
        thinking_budget
        if thinking_budget is not None
        else (FAST_VERIFIED_THINKING_BUDGET if (verified_block and FAST_VERIFIED_THINKING_BUDGET >= 0) else None)
    )
    s_t0 = time.perf_counter()
    gen = run_cubit_mode_detailed(
        api_key=api_key,
        mode=mode,
        prompt=prompt,
        discipline_text=_resolve_discipline(is_frontier=False),
        model=fast_target,
        allow_fallback=allow_fallback,
        fallback_models=MODEL_FAST_FALLBACKS,
        pack=pack_name,
        max_output_tokens=eff_fast_max_out,
        thinking_budget=eff_fast_tb,
        timeout=FAST_TIMEOUT_SECONDS,
        verified_block=verified_block,
        precedents_block=precedents_block,
    )
    _record_subcall("fast_pass_1", gen, s_t0)
    total_usage = _merge_usage(total_usage, gen.usage)
    any_fallback = any_fallback or gen.fallback_triggered
    current_text = gen.text
    current_model = gen.model_used
    tier_used = "fast"
    did_deep = False

    use_deep = deep or frontier_budget_capped or (
        eff_tier == "hybrid" and complexity >= COMPLEXITY_DEEP_THRESHOLD
    )
    if use_deep:
        s_t0 = time.perf_counter()
        crit_prompt = f"{prompt}\n\n{verified_block}" if verified_block else prompt
        crit = run_adversarial_critique(
            api_key=api_key,
            mode=mode,
            prompt=crit_prompt,
            pass1_output=current_text,
            model=fast_target,
            allow_fallback=allow_fallback,
            max_output_tokens=eff_fast_max_out,
            thinking_budget=thinking_budget,
        )
        _record_subcall("fast_deep_critique", crit, s_t0)
        total_usage = _merge_usage(total_usage, crit.usage)
        any_fallback = any_fallback or crit.fallback_triggered
        if crit.text.strip():
            current_text = crit.text
            current_model = crit.model_used
            tier_used = "fast_deep"
            did_deep = True

    fmt_issues, has_escalate = _evaluate_output_gates(current_text, mode)
    post_ver_issues = _check_post_verifier(current_text)
    repair_triggers = fmt_issues + post_ver_issues
    repair_attempted = False

    if repair_triggers and not has_escalate:
        repair_attempted = True
        rep_text, n_fmt, n_esc, accepted = _run_targeted_repair(
            current_text,
            repair_triggers,
            "fast_repair",
            use_frontier=False,
            preserve_numbers=False,
            include_post_verifier=bool(post_ver_issues),
        )
        if accepted:
            current_text = rep_text
            fmt_issues, has_escalate = n_fmt, n_esc
            post_ver_issues = _check_post_verifier(current_text)
            if not fmt_issues and not post_ver_issues and not has_escalate:
                tier_used = "fast_deep_repaired" if did_deep else "fast_repaired"

    escalated = False
    if eff_tier == "hybrid" and (fmt_issues or has_escalate):
        if _try_consume_frontier_budget():
            escalated = True
            s_t0 = time.perf_counter()
            esc_gen = run_cubit_mode_detailed(
                api_key=api_key,
                mode=mode,
                prompt=prompt,
                discipline_text=_resolve_discipline(is_frontier=True),
                model=frontier_target,
                allow_fallback=allow_fallback,
                fallback_models=MODEL_FRONTIER_FALLBACKS,
                pack=pack_name,
                max_output_tokens=eff_frontier_max_out,
                thinking_budget=eff_frontier_tb,
                timeout=FRONTIER_TIMEOUT_SECONDS,
                verified_block=verified_block,
                precedents_block=precedents_block,
            )
            _record_subcall("escalated_frontier", esc_gen, s_t0)
            total_usage = _merge_usage(total_usage, esc_gen.usage)
            any_fallback = any_fallback or esc_gen.fallback_triggered
            current_text = esc_gen.text
            current_model = esc_gen.model_used
            tier_used = "escalated_frontier"
            fmt_issues, _ = _evaluate_output_gates(current_text, mode)
            post_ver_issues = _check_post_verifier(current_text)
            esc_repair_triggers = fmt_issues + post_ver_issues
            if esc_repair_triggers:
                repair_attempted = True
                rep_text, n_fmt, accepted = _repair_frontier_output(
                    current_text, esc_repair_triggers, "escalated", include_post_verifier=bool(post_ver_issues)
                )
                if accepted:
                    current_text = rep_text
                    fmt_issues = n_fmt
                    post_ver_issues = _check_post_verifier(current_text)
                    if not fmt_issues and not post_ver_issues:
                        tier_used = "escalated_frontier_repaired"
        else:
            frontier_budget_capped = True

    latency_ms = int(round((time.perf_counter() - t0) * 1000))
    return RoutedExecutionResult(
        text=current_text,
        mode=mode,
        model_used=current_model,
        model_tier_used=tier_used,
        usage=total_usage,
        total_tokens=total_usage["total"],
        latency_ms=latency_ms,
        complexity_score=complexity,
        matched_tier2_count=t2_count,
        compliance_issues=list(fmt_issues),
        format_issues=fmt_issues,
        repair_attempted=repair_attempted,
        escalated=escalated,
        deep_pass=did_deep,
        fallback_triggered=any_fallback,
        pack_used=pack_name,
        sub_calls=sub_calls,
        cached_tokens=total_usage.get("cached", 0),
        frontier_budget_capped=frontier_budget_capped,
        verifier_checks=verifier_cats,
        precedents_used=precedent_ids,
        verifier_post_issues=post_ver_issues,
    )


def run_nexus_multi(
    api_key: str,
    modes: list[str],
    prompt: str,
    synthesize: bool = True,
    model: str | None = None,
    allow_fallback: bool = True,
    compact: bool = True,
    tier: str = "hybrid",
    force_frontier: bool = False,
    deep: bool = False,
    pack: str | None = None,
) -> dict:
    clean_modes = [m.strip().lower() for m in (modes or []) if m and str(m).strip()]
    if not clean_modes:
        return {"modes": [], "lenses": {}, "synthesis": None, "degraded_modes": {}}

    results_by_mode: dict[str, RoutedExecutionResult] = {}
    degraded_modes: dict[str, str] = {}

    def _worker(m: str) -> tuple[str, RoutedExecutionResult]:
        res = run_cubit_routed(
            api_key=api_key,
            mode=m,
            prompt=prompt,
            compact=compact,
            tier=tier,
            force_frontier=force_frontier,
            deep=deep,
            model_override=model,
            allow_fallback=allow_fallback,
            pack=pack,
        )
        return m, res

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(clean_modes)) as pool:
        fut_map = {pool.submit(_worker, m): m for m in clean_modes}
        for fut in concurrent.futures.as_completed(fut_map):
            m_key = fut_map[fut]
            try:
                m, res = fut.result()
                if (res.text or "").strip():
                    results_by_mode[m] = res
                else:
                    degraded_modes[m_key] = "empty output"
                    print(f"[Cubit] Multi-lens mode '{m_key}' degraded: empty output", file=sys.stderr)
            except Exception as exc:
                degraded_modes[m_key] = str(exc)
                print(f"[Cubit] Multi-lens mode '{m_key}' degraded: {exc}", file=sys.stderr)

    if not results_by_mode:
        err_summary = "; ".join(f"{k}: {v}" for k, v in degraded_modes.items()) or "no output"
        raise RuntimeError(f"All parallel modes failed: {err_summary}")

    ordered = {m: results_by_mode[m] for m in clean_modes if m in results_by_mode}
    synthesis_res: RoutedExecutionResult | None = None

    if synthesize and len(ordered) > 1:
        compiled = "\n\n".join(
            f"=== {m.upper()} LENS ===\n{r.text}" for m, r in ordered.items()
        )
        synth_prompt = (
            f"ORIGINAL QUESTION:\n{prompt}\n\n"
            f"PARALLEL LENS OUTPUTS:\n{compiled}\n\n"
            "Synthesize these parallel lenses into one unified, non-redundant Matrix blueprint. "
            "Preserve verified numbers, eliminate contradictions, and output the single executable sequence in plain English."
        )
        synthesis_res = run_cubit_routed(
            api_key=api_key,
            mode="matrix",
            prompt=synth_prompt,
            compact=compact,
            tier=tier,
            force_frontier=force_frontier,
            model_override=model,
            allow_fallback=allow_fallback,
            pack=pack,
        )

    return {
        "modes": clean_modes,
        "lenses": ordered,
        "synthesis": synthesis_res,
        "degraded_modes": degraded_modes,
    }


def run_baseline_model(api_key: str, prompt: str, model: str | None = None) -> str:
    return generate_content(
        api_key=api_key,
        model=model or MODEL_FRONTIER,
        user_text=prompt,
        temperature=0.2,
    )


def save_run_note(
    mode: str,
    prompt: str,
    raw_output: str,
    compliance_issues: list[str],
    baseline_output: str | None = None,
    model_used: str = "",
    model_tier_used: str = "",
    latency_ms: int = 0,
    total_tokens: int = 0,
    pack_used: str = "enterprise",
) -> pathlib.Path:
    DEFAULT_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_path = DEFAULT_SAVE_DIR / f"{stamp}_{mode}_run.md"

    status = "PASS" if not compliance_issues else f"WARN ({len(compliance_issues)} issue(s))"
    lines = [
        f"# Cubit Run — {mode.upper()}",
        f"- **Version:** `{CUBIT_VERSION}` | **Pack:** `{pack_used}`",
        f"- **Timestamp:** {stamp}",
        f"- **Model Used:** `{model_used or MODEL_FRONTIER}`",
        f"- **Model Tier Used:** `{model_tier_used or 'direct_frontier'}`",
        f"- **Latency:** {latency_ms} ms | **Total Tokens:** {total_tokens}",
        f"- **Format Compliance:** {status}",
        "",
        "## Prompt",
        prompt,
        "",
        "## Cubit Output (Full)",
        raw_output,
    ]
    if compliance_issues:
        lines.extend(["", "## Compliance Warnings"] + [f"- {i}" for i in compliance_issues])
    if baseline_output is not None:
        lines.extend(["", "## Raw Baseline Model Output", baseline_output])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def parse_repl_command(line: str) -> tuple[str, str]:
    stripped = (line or "").strip()
    if not stripped.startswith("/"):
        return "", stripped
    parts = stripped.split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    return cmd, arg


def _xlsx_col_ref_to_idx(ref: str) -> int:
    """Converts Excel cell ref like 'C12' or 'AA4' to 0-based column index."""
    col_str = "".join(ch for ch in (ref or "") if ch.isalpha()).upper()
    idx = 0
    for ch in col_str:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _safe_parse_xml_bytes(xml_bytes: bytes, label: str = "xml", max_bytes: int = 10 * 1024 * 1024):
    """Safely parses XML bytes after blocking oversized payloads and DTD/ENTITY (XXE/Billion-Laughs) constructs."""
    import xml.etree.ElementTree as _ET
    if len(xml_bytes) > max_bytes:
        raise RuntimeError(f"XML payload '{label}' exceeds safety size cap ({max_bytes:,} bytes).")
    head_low = xml_bytes[:4096].lower()
    if b"<!doctype" in head_low or b"<!entity" in head_low or b"<!entity" in xml_bytes.lower():
        raise RuntimeError(f"Blocked unsafe DTD/ENTITY declaration inside '{label}'.")
    return _ET.fromstring(xml_bytes)


def extract_xlsx_as_csv_blocks(raw_bytes: bytes, filename: str = "workbook.xlsx", max_rows_per_sheet: int = 500) -> str:
    """
    Pure-stdlib Excel (.xlsx) reader using zipfile + xml.etree.ElementTree (zero pip installs).
    Includes ZIP-bomb (entry count + uncompressed byte cap) and DTD/XXE guards.
    Converts each non-empty worksheet into a fenced ```csv block so cubit_verifier audits it automatically.
    """
    import csv as _csv
    import io as _io
    import zipfile as _zipfile

    MAX_ZIP_ENTRIES = 200
    MAX_UNCOMPRESSED_TOTAL = 20 * 1024 * 1024  # 20 MB total uncompressed cap
    MAX_SHEETS = 20

    try:
        zf = _zipfile.ZipFile(_io.BytesIO(raw_bytes))
    except _zipfile.BadZipFile as exc:
        raise RuntimeError(f"Invalid .xlsx workbook: {filename}") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise RuntimeError(f"Blocked suspicious .xlsx archive ({len(infos)} entries > {MAX_ZIP_ENTRIES}): {filename}")
        total_uncompressed = sum(max(0, int(getattr(i, "file_size", 0) or 0)) for i in infos)
        if total_uncompressed > MAX_UNCOMPRESSED_TOTAL:
            raise RuntimeError(
                f"Blocked oversized/ZIP-bomb .xlsx archive ({total_uncompressed:,} uncompressed bytes > {MAX_UNCOMPRESSED_TOTAL:,}): {filename}"
            )
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root_ss = _safe_parse_xml_bytes(zf.read("xl/sharedStrings.xml"), label=f"{filename}:sharedStrings.xml")
            for si in root_ss.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    txt = "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t")
                    shared_strings.append(txt)

        sheet_titles: list[str] = []
        if "xl/workbook.xml" in names:
            root_wb = _safe_parse_xml_bytes(zf.read("xl/workbook.xml"), label=f"{filename}:workbook.xml")
            for sh in root_wb.iter():
                if sh.tag.endswith("}sheet") or sh.tag == "sheet":
                    nm = sh.attrib.get("name")
                    if nm:
                        sheet_titles.append(nm)

        sheet_files = sorted(
            [n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")],
            key=lambda s: int("".join(ch for ch in pathlib.Path(s).stem if ch.isdigit()) or "0"),
        )[:MAX_SHEETS]
        if not sheet_files:
            raise RuntimeError(f"No worksheets found inside .xlsx workbook: {filename}")

        blocks: list[str] = []
        for s_idx, sf in enumerate(sheet_files):
            root_sh = _safe_parse_xml_bytes(zf.read(sf), label=f"{filename}:{sf}")
            parsed_rows: list[list[str]] = []
            max_cols = 0
            for row_el in root_sh.iter():
                if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                    continue
                row_map: dict[int, str] = {}
                next_col = 0
                for c_el in row_el:
                    if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                        continue
                    ref = c_el.attrib.get("r", "")
                    col_i = _xlsx_col_ref_to_idx(ref) if ref else next_col
                    next_col = col_i + 1
                    c_type = c_el.attrib.get("t", "")
                    val_str = ""
                    if c_type == "inlineStr":
                        val_str = "".join(t.text or "" for t in c_el.iter() if t.tag.endswith("}t") or t.tag == "t")
                    else:
                        v_el = next((ch for ch in c_el if ch.tag.endswith("}v") or ch.tag == "v"), None)
                        raw_v = (v_el.text or "").strip() if v_el is not None else ""
                        if c_type == "s" and raw_v.isdigit():
                            ss_i = int(raw_v)
                            val_str = shared_strings[ss_i] if 0 <= ss_i < len(shared_strings) else raw_v
                        elif c_type == "b":
                            val_str = "TRUE" if raw_v == "1" else "FALSE"
                        else:
                            if raw_v and ("." in raw_v or "e" in raw_v.lower()):
                                try:
                                    fv = float(raw_v)
                                    rv = round(fv, 6)
                                    if abs(fv - rv) < 1e-9:
                                        val_str = f"{rv:.6f}".rstrip("0").rstrip(".")
                                    else:
                                        val_str = raw_v
                                except ValueError:
                                    val_str = raw_v
                            else:
                                val_str = raw_v
                    row_map[col_i] = val_str.strip()
                if any(v for v in row_map.values()):
                    row_max = max(row_map.keys()) + 1
                    max_cols = max(max_cols, row_max)
                    parsed_rows.append([row_map.get(i, "") for i in range(row_max)])
                if len(parsed_rows) >= max_rows_per_sheet:
                    break
            if not parsed_rows:
                continue
            # Separate leading 1-cell report title/banner rows (common in QuickBooks/NetSuite Excel exports)
            banner_lines: list[str] = []
            while len(parsed_rows) >= 3:
                non_empty_top = [c for c in parsed_rows[0] if c]
                if len(non_empty_top) >= 2:
                    break
                if non_empty_top:
                    banner_lines.append(non_empty_top[0])
                parsed_rows.pop(0)
            buf = _io.StringIO()
            writer = _csv.writer(buf, lineterminator="\n")
            for r in parsed_rows:
                writer.writerow(r + [""] * (max_cols - len(r)))
            sh_title = sheet_titles[s_idx] if s_idx < len(sheet_titles) else f"Sheet{s_idx + 1}"
            banner_note = ("\nSheet Notes: " + " | ".join(banner_lines)) if banner_lines else ""
            blocks.append(f"Attached Excel Sheet — {filename} [{sh_title}]:{banner_note}\n```csv\n{buf.getvalue().strip()}\n```")
        if not blocks:
            raise RuntimeError(f"Workbook '{filename}' contains only empty sheets.")
        return "\n\n".join(blocks)


def load_attached_files(paths: list[str], max_bytes_per_file: int = 500_000) -> str:
    """
    Loads one or more local text/CSV/TSV/Excel(.xlsx)/Markdown/JSON files for direct Cubit analysis.
    Wraps CSV/TSV/Excel sheets in fenced blocks so `cubit_verifier` automatically audits embedded tables.
    """
    blocks: list[str] = []
    for raw_p in paths:
        p_str = (raw_p or "").strip().strip('"').strip("'")
        if not p_str:
            continue
        p = pathlib.Path(p_str)
        if not p.is_absolute() and not p.exists():
            cand = PROJECT_ROOT / p
            if cand.exists():
                p = cand
        if not p.exists() or not p.is_file():
            raise RuntimeError(f"Attached file not found: {p_str}")
        raw_bytes = p.read_bytes()
        ext = p.suffix.lower()
        if ext == ".xlsx":
            if len(raw_bytes) > max_bytes_per_file * 4:
                raise RuntimeError(f"Excel file exceeds size cap ({max_bytes_per_file * 4:,} bytes): {p.name}")
            blocks.append(extract_xlsx_as_csv_blocks(raw_bytes, filename=p.name))
            continue
        truncated = False
        if len(raw_bytes) > max_bytes_per_file:
            raw_bytes = raw_bytes[:max_bytes_per_file]
            truncated = True
        try:
            content = raw_bytes.decode("utf-8-sig").strip()
        except UnicodeDecodeError:
            try:
                content = raw_bytes.decode("cp1252").strip()
            except UnicodeDecodeError as exc:
                raise RuntimeError(f"Attached file is not readable text/CSV: {p.name}") from exc
        if truncated:
            content += f"\n... [truncated at {max_bytes_per_file:,} bytes]"
        if ext in (".csv", ".tsv"):
            lang = "tsv" if ext == ".tsv" else "csv"
            blocks.append(f"Attached File — {p.name}:\n```{lang}\n{content}\n```")
        else:
            blocks.append(f"Attached File — {p.name}:\n{content}")
    return "\n\n".join(blocks)


def run_interactive_repl(
    api_key: str,
    initial_mode: str | None = None,
    show_work: bool = False,
    auto_save: bool = False,
    model: str | None = None,
    allow_fallback: bool = True,
    compact: bool = True,
    deep: bool = False,
    force_frontier: bool = False,
    pack: str | None = None,
) -> int:
    forced_mode = initial_mode if initial_mode in VALID_MODES else None
    state = {
        "mode": forced_mode or "auto",
        "pack": get_pack_config(pack)["name"],
        "show_work": show_work,
        "auto_save": auto_save,
        "compact": compact,
        "multi": False,
        "deep": deep,
        "specialist": False,
        "frontier": force_frontier,
        "attachments": [],
        "turns": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "thoughts_tokens": 0,
    }
    last_prompt = DEFAULT_TEST_PROMPTS[0]

    print("=" * 72)
    print(f"CUBIT {CUBIT_VERSION} — Interactive Session (Pack: {state['pack']})")
    print(f"Fast: {MODEL_FAST} | Frontier: {MODEL_FRONTIER} | Packs: {', '.join(list_available_packs())}")
    print(
        "Commands: /pack <enterprise|builder> | /mode <auto|audit|resolve|concord|matrix> | "
        "/specialist | /deep | /frontier | /work | /save | /budget | /status | /quit"
    )
    print("=" * 72)

    while True:
        flags = [state["pack"], state["mode"]]
        if state["specialist"]:
            flags.append("specialist")
        if state["deep"]:
            flags.append("deep")
        if state["frontier"]:
            flags.append("frontier")
        if state["multi"]:
            flags.append("multi")
        tag = "+".join(flags)
        try:
            raw_line = input(f"\ncubit[{tag}]> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Cubit session.")
            break

        cmd, arg = parse_repl_command(raw_line)
        if not cmd and not arg:
            continue

        if cmd in ("/quit", "/exit", "/q"):
            tot = state["prompt_tokens"] + state["completion_tokens"] + state["thoughts_tokens"]
            print(
                f"Session ended ({state['turns']} turns | "
                f"{state['prompt_tokens']} in + {state['completion_tokens']} out + "
                f"{state['thoughts_tokens']} thoughts = {tot} total tokens)."
            )
            break

        if cmd in ("/help", "/h"):
            print(
                "Slash commands:\n"
                f"  /pack <name>          Switch guideline pack (available: {', '.join(list_available_packs())})\n"
                "  /mode <auto|audit|resolve|concord|matrix>  Switch active mode\n"
                "  /specialist           Toggle 3-lens Parallel Specialist Flash (--specialist)\n"
                "  /deep                 Toggle 2-Pass Adversarial Critique on Fast tier\n"
                "  /frontier             Toggle forcing Frontier tier directly\n"
                "  /work                 Toggle showing ===WORK=== below ===ANSWER===\n"
                "  /save                 Toggle auto-saving runs to runs/\n"
                "  /attach <file_path>   Attach a local CSV/TSV/XLSX/MD/TXT file to your next prompts\n"
                "  /files                List currently attached local files\n"
                "  /detach               Clear all attached local files\n"
                "  /multi                Toggle parallel multi-lens orchestration\n"
                "  /full                 Toggle compact vs. full guidelines\n"
                "  /tier1                Toggle Free Tier (4.2s) vs. Paid Tier 1 (0.2s) pacing\n"
                "  /budget [prompt]      Show offline system-token budget & complexity score\n"
                "  /status               Show active pack, cooldowns, and session tokens\n"
                "  /quit                 Exit session"
            )
            continue

        if cmd == "/pack":
            avail = list_available_packs()
            target = arg.lower()
            if target in avail:
                state["pack"] = target
                print(f"[Cubit] Active pack set to: {state['pack']}")
            else:
                print(f"[Cubit] Available packs: {', '.join(avail)}")
            continue

        if cmd == "/mode":
            target = arg.lower()
            if target == "auto" or target in VALID_MODES:
                state["mode"] = target
                print(f"[Cubit] Mode set to: {state['mode']}")
            else:
                print(f"[Cubit] Valid modes: auto, {', '.join(VALID_MODES)}")
            continue

        if cmd == "/specialist":
            state["specialist"] = not state["specialist"]
            print(f"[Cubit] Parallel Specialist Flash (--specialist): {'ON' if state['specialist'] else 'OFF'}")
            continue

        if cmd == "/deep":
            state["deep"] = not state["deep"]
            print(f"[Cubit] 2-Pass Adversarial Critique (--deep): {'ON' if state['deep'] else 'OFF'}")
            continue

        if cmd == "/frontier":
            state["frontier"] = not state["frontier"]
            print(f"[Cubit] Force Frontier tier (--frontier): {'ON' if state['frontier'] else 'OFF'}")
            continue

        if cmd == "/work":
            state["show_work"] = not state["show_work"]
            print(f"[Cubit] Show work: {'ON' if state['show_work'] else 'OFF'}")
            continue

        if cmd == "/save":
            state["auto_save"] = not state["auto_save"]
            print(f"[Cubit] Auto-save run notes: {'ON' if state['auto_save'] else 'OFF'}")
            continue

        if cmd == "/multi":
            state["multi"] = not state["multi"]
            print(f"[Cubit] Parallel multi-mode: {'ON' if state['multi'] else 'OFF'}")
            continue

        if cmd == "/full":
            state["compact"] = not state["compact"]
            print(f"[Cubit] Guidelines mode: {'COMPACT' if state['compact'] else 'FULL'}")
            continue

        if cmd == "/tier1":
            if get_min_call_interval() > 1.0:
                os.environ["CUBIT_API_TIER"] = "tier1"
                print(f"[Cubit] Switched to Tier 1 pacing ({get_min_call_interval()}s).")
            else:
                os.environ.pop("CUBIT_API_TIER", None)
                print(f"[Cubit] Switched to Free Tier pacing ({get_min_call_interval()}s).")
            continue

        if cmd == "/budget":
            probe = arg or last_prompt
            eff_mode = state["mode"] if state["mode"] in VALID_MODES else (heuristic_route(probe) or "audit")
            print(json.dumps(estimate_prompt_budget(eff_mode, probe, compact=state["compact"], pack=state["pack"]), indent=2))
            continue

        if cmd == "/status":
            print(json.dumps({
                "version": CUBIT_VERSION,
                "pack": state["pack"],
                "available_packs": list_available_packs(),
                "mode": state["mode"],
                "specialist": state["specialist"],
                "deep": state["deep"],
                "frontier": state["frontier"],
                "multi": state["multi"],
                "compact": state["compact"],
                "show_work": state["show_work"],
                "auto_save": state["auto_save"],
                "model_fast": MODEL_FAST,
                "model_frontier": MODEL_FRONTIER,
                "pacer_interval_s": get_min_call_interval(),
                "active_cooldowns": _read_cooldowns(),
                "session_tokens": {
                    "turns": state["turns"],
                    "prompt": state["prompt_tokens"],
                    "completion": state["completion_tokens"],
                    "thoughts": state["thoughts_tokens"],
                    "total": state["prompt_tokens"] + state["completion_tokens"] + state["thoughts_tokens"],
                },
            }, indent=2))
            continue

        if cmd == "/attach":
            if not arg:
                print("[Cubit] Usage: /attach <path/to/file.csv>")
                continue
            try:
                load_attached_files([arg])
                state["attachments"].append(arg)
                print(f"[Cubit] Attached ({len(state['attachments'])} active): {arg}")
            except RuntimeError as exc:
                print(f"[Cubit] {exc}")
            continue

        if cmd == "/files":
            if state["attachments"]:
                print("[Cubit] Attached files:\n  - " + "\n  - ".join(state["attachments"]))
            else:
                print("[Cubit] No files currently attached (use /attach <path>).")
            continue

        if cmd == "/detach":
            state["attachments"].clear()
            print("[Cubit] Cleared all attached files.")
            continue

        if cmd:
            print(f"[Cubit] Unknown command: {cmd} (type /help)")
            continue

        eff_prompt = arg
        if state["attachments"]:
            try:
                att_blk = load_attached_files(state["attachments"])
                if att_blk:
                    eff_prompt = f"{arg}\n\n{att_blk}"
            except RuntimeError as exc:
                print(f"[Cubit] Attachment error: {exc}")
                continue

        last_prompt = eff_prompt
        try:
            if state["multi"]:
                t0 = time.perf_counter()
                chosen = select_multi_modes(eff_prompt)
                print(f"[Multi-Lens | pack={state['pack']}] Running {', '.join(chosen)} in parallel...")
                bundle = run_nexus_multi(
                    api_key=api_key,
                    modes=chosen,
                    prompt=eff_prompt,
                    synthesize=True,
                    model=model,
                    allow_fallback=allow_fallback,
                    compact=state["compact"],
                    tier=("specialist" if state["specialist"] else "hybrid"),
                    force_frontier=state["frontier"],
                    deep=state["deep"],
                    pack=state["pack"],
                )
                turn_p, turn_c, turn_th = 0, 0, 0
                sections: list[str] = []
                for m, res in bundle["lenses"].items():
                    turn_p += res.usage.get("prompt", 0)
                    turn_c += res.usage.get("completion", 0)
                    turn_th += res.usage.get("thoughts", 0)
                    sections.append(f"## [{m.upper()} | {res.model_tier_used} | {res.model_used}]\n\n{res.text}")
                if bundle["synthesis"] is not None:
                    s = bundle["synthesis"]
                    turn_p += s.usage.get("prompt", 0)
                    turn_c += s.usage.get("completion", 0)
                    turn_th += s.usage.get("thoughts", 0)
                    sections.append(f"## [MATRIX SYNTHESIS | {s.model_tier_used} | {s.model_used}]\n\n{s.text}")
                combined = "\n\n---\n\n".join(sections)
                issues: list[str] = []
                elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
                print("\n" + combined)
                if state["auto_save"]:
                    saved = save_run_note(
                        "multi_lens", arg, combined, issues,
                        model_used=model or MODEL_FRONTIER,
                        model_tier_used="multi_lens",
                        latency_ms=elapsed_ms,
                        total_tokens=turn_p + turn_c + turn_th,
                        pack_used=state["pack"],
                    )
                    print(f"\n[Saved -> {saved.name}]")
                tier_label = "multi_lens"
            else:
                if state["mode"] in VALID_MODES:
                    mode = state["mode"]
                else:
                    h_route = heuristic_route(eff_prompt)
                    mode = h_route if h_route else classify_with_model(api_key, eff_prompt)
                res = run_cubit_routed(
                    api_key=api_key,
                    mode=mode,
                    prompt=eff_prompt,
                    compact=state["compact"],
                    tier=("specialist" if state["specialist"] else "hybrid"),
                    force_frontier=state["frontier"],
                    deep=state["deep"],
                    model_override=model,
                    allow_fallback=allow_fallback,
                    pack=state["pack"],
                )
                turn_p = res.usage.get("prompt", 0)
                turn_c = res.usage.get("completion", 0)
                turn_th = res.usage.get("thoughts", 0)
                elapsed_ms = res.latency_ms
                issues = res.compliance_issues
                tier_label = res.model_tier_used

                print(f"\n[{mode.upper()} | {state['pack']} | {res.model_tier_used} | {res.model_used}]")
                if mode in ("audit", "resolve"):
                    parsed = parse_cubit_response(res.text)
                    print(format_for_display(parsed, show_work=state["show_work"]))
                else:
                    print(res.text)

                if state["auto_save"]:
                    saved = save_run_note(
                        mode, arg, res.text, issues,
                        model_used=res.model_used,
                        model_tier_used=res.model_tier_used,
                        latency_ms=res.latency_ms,
                        total_tokens=res.total_tokens,
                        pack_used=state["pack"],
                    )
                    print(f"[Saved -> {saved.name}]")

            state["turns"] += 1
            state["prompt_tokens"] += turn_p
            state["completion_tokens"] += turn_c
            state["thoughts_tokens"] += turn_th
            sess_tot = state["prompt_tokens"] + state["completion_tokens"] + state["thoughts_tokens"]
            if issues:
                print(f"[Compliance Warnings: {'; '.join(issues)}]", file=sys.stderr)
            print(
                f"\n[Telemetry: tier={tier_label} | {elapsed_ms}ms | "
                f"{turn_p} in + {turn_c} out + {turn_th} thoughts = {turn_p + turn_c + turn_th} tok | "
                f"session: {sess_tot} tok]"
            )
        except Exception as exc:
            print(f"[Error] {exc}", file=sys.stderr)

    return 0


def run_routing_tests(args: argparse.Namespace) -> int:
    prompts = args.test_prompts if args.test_prompts else DEFAULT_TEST_PROMPTS
    api_key = get_api_key()

    all_rows: list[dict] = []
    matches = 0
    fallbacks = 0
    disagreements = 0

    for idx, prompt in enumerate(prompts, start=1):
        h_route = heuristic_route(prompt)
        c_route = classify_with_model(api_key, prompt)
        effective = h_route if h_route else c_route

        if h_route is None:
            status = "fallback->classifier"
            fallbacks += 1
        elif h_route == c_route:
            status = "match"
            matches += 1
        else:
            status = "diff"
            disagreements += 1

        all_rows.append(
            {
                "index": idx,
                "prompt": prompt,
                "heuristic": h_route,
                "classifier": c_route,
                "effective": effective,
                "status": status,
            }
        )

    shown_rows = all_rows
    if args.matches_only:
        shown_rows = [r for r in all_rows if r["status"] == "match"]
    elif args.disagreements_only:
        shown_rows = [r for r in all_rows if r["status"] == "diff"]
    elif args.fallbacks_only:
        shown_rows = [r for r in all_rows if r["status"] == "fallback->classifier"]

    payload = {
        "captured": datetime.date.today().isoformat(),
        "results": shown_rows,
        "summary": {
            "total_prompts": len(all_rows),
            "shown_rows": len(shown_rows),
            "heuristic_matches": matches,
            "classifier_fallbacks": fallbacks,
            "disagreements": disagreements,
        },
    }

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"{'#':<3} {'Heuristic':<10} {'Classifier':<10} {'Status':<20} Prompt")
        print("-" * 80)
        for r in shown_rows:
            h_str = r["heuristic"] or "-"
            print(f"{r['index']:<3} {h_str:<10} {r['classifier']:<10} {r['status']:<20} {r['prompt'][:50]}")
        print(
            f"\nSummary: {len(all_rows)} total | {matches} match | "
            f"{fallbacks} fallback | {disagreements} diff"
        )

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    if args.save_json:
        DEFAULT_SAVE_DIR.mkdir(parents=True, exist_ok=True)
        out_json = DEFAULT_SAVE_DIR / f"{stamp}_test-prompts_routing-results.json"
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved JSON -> {out_json}", file=sys.stderr if args.json else sys.stdout)

    if args.save_table:
        DEFAULT_SAVE_DIR.mkdir(parents=True, exist_ok=True)
        out_md = DEFAULT_SAVE_DIR / f"{stamp}_test-prompts_routing-table.md"
        md_lines = [
            "| # | Heuristic | Classifier | Effective | Status | Prompt |",
            "|---|---|---|---|---|---|",
        ]
        for r in shown_rows:
            md_lines.append(
                f"| {r['index']} | {r['heuristic'] or '-'} | {r['classifier']} | "
                f"{r['effective']} | {r['status']} | {r['prompt'].replace('|', '/')} |"
            )
        out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"Saved table -> {out_md}", file=sys.stderr if args.json else sys.stdout)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Cubit {CUBIT_VERSION}: Enterprise Neuro-Symbolic Decision & Pre-Check CLI.")
    parser.add_argument("prompt", nargs="?", default=None, help="Prompt text to run")
    parser.add_argument("-i", "--chat", action="store_true", help="Launch interactive Cubit REPL session")
    parser.add_argument("--pack", default=None, help="Guideline pack name (default: enterprise; e.g. builder)")
    parser.add_argument("--note", default=None, help="Path to a Markdown/text file to use as the prompt")
    parser.add_argument("--attach", action="append", default=[], help="Attach local CSV/TSV/XLSX/MD/TXT/JSON file(s) to analyze (repeatable)")
    parser.add_argument("--force-mode", choices=VALID_MODES, default=None, help="Force a specific reasoning mode")
    parser.add_argument("--multi-mode", nargs="*", default=None, help="Run multiple Cubit modes simultaneously")
    parser.add_argument("--no-synthesis", action="store_true", help="Print parallel lenses without Matrix synthesis")
    parser.add_argument("--frontier", action="store_true", help="Bypass fast tier and route directly to MODEL_FRONTIER")
    parser.add_argument("--deep", action="store_true", help="Run 2-Pass Adversarial Critique when executing on MODEL_FAST")
    parser.add_argument("--specialist", action="store_true", help="Run 3 parallel focused Flash specialists + synthesis")
    parser.add_argument("--model", default=None, help="Override target reasoning model")
    parser.add_argument("--no-fallback", action="store_true", help="Disable automatic fallback cascade")
    parser.add_argument("--full-ledger", action="store_true", help="Inject full pack guidelines verbatim")
    parser.add_argument("--tier1", action="store_true", help="Use paid Tier 1 pacing (0.2s interval instead of 4.2s)")
    parser.add_argument("--budget-report", action="store_true", help="Print offline token budget & complexity score and exit")
    parser.add_argument("--reset-cooldown", action="store_true", help="Clear cached model cooldowns & pacer")
    parser.add_argument("--pack-status", action="store_true", help="Print active pack & runtime configuration and exit")
    parser.add_argument("--show-work", action="store_true", help="Display full work section below answer")
    parser.add_argument("--compare-baseline", action="store_true", help="Also run raw baseline model")
    parser.add_argument("--compare-routes", action="store_true", help="Show heuristic vs. classifier route")
    parser.add_argument("--dry-run", action="store_true", help="Show routing & complexity decision without calling API")
    parser.add_argument("--save-note", action="store_true", help="Save full output to runs/")

    parser.add_argument("--test-prompts", nargs="*", default=None, help="Run batch routing tests")
    parser.add_argument("--matches-only", action="store_true")
    parser.add_argument("--disagreements-only", action="store_true")
    parser.add_argument("--fallbacks-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--save-json", action="store_true")
    parser.add_argument("--save-table", action="store_true")

    args = parser.parse_args()
    pack_name = get_pack_config(args.pack)["name"]

    if args.tier1:
        os.environ["CUBIT_API_TIER"] = "tier1"

    if args.reset_cooldown:
        reset_model_cooldowns()

    if args.pack_status:
        print(json.dumps({
            "version": CUBIT_VERSION,
            "active_pack": pack_name,
            "available_packs": list_available_packs(),
            "model_fast": MODEL_FAST,
            "model_frontier": MODEL_FRONTIER,
            "pacer_interval_s": get_min_call_interval(),
            "cooldown_429_s": MODEL_COOLDOWN_429_SECONDS,
            "guideline_counts": load_pack_guideline_counts(pack=pack_name),
            "resolved_paths": {
                k: str(resolve_role_path(k, pack=pack_name))
                for k in ("principle_ledger", "goals_layer", "precedents")
            },
            "active_cooldowns": _read_cooldowns(),
        }, indent=2))
        return 0

    if args.budget_report:
        sample_prompt = args.prompt or DEFAULT_TEST_PROMPTS[0]
        mode = args.force_mode or heuristic_route(sample_prompt) or "audit"
        compact = not args.full_ledger
        print(json.dumps(estimate_prompt_budget(mode=mode, prompt=sample_prompt, compact=compact, pack=pack_name, frontier=args.frontier), indent=2))
        return 0

    try:
        if args.test_prompts is not None:
            return run_routing_tests(args)

        if args.chat:
            api_key = get_api_key()
            return run_interactive_repl(
                api_key=api_key,
                initial_mode=args.force_mode,
                show_work=args.show_work,
                auto_save=args.save_note,
                model=args.model,
                allow_fallback=(not args.no_fallback),
                compact=(not args.full_ledger),
                deep=args.deep,
                force_frontier=args.frontier,
                pack=pack_name,
            )

        prompt_text = args.prompt
        if args.note:
            note_path = pathlib.Path(args.note)
            if not note_path.is_absolute() and not note_path.exists():
                note_path = PROJECT_ROOT / note_path
            if not note_path.exists():
                print(f"Error: Note file not found: {note_path}", file=sys.stderr)
                return 1
            prompt_text = note_path.read_text(encoding="utf-8").strip()

        if args.attach:
            att_block = load_attached_files(args.attach)
            if prompt_text:
                prompt_text = f"{prompt_text}\n\n{att_block}"
            else:
                prompt_text = f"Audit the attached file(s) for arithmetic errors, structural risks, and actionable recommendations.\n\n{att_block}"

        if not prompt_text:
            parser.print_help()
            return 1

        allow_fallback = not args.no_fallback
        compact = not args.full_ledger

        if args.multi_mode is not None:
            chosen_modes = [m.lower() for m in args.multi_mode if m.lower() in VALID_MODES]
            if not chosen_modes:
                chosen_modes = select_multi_modes(prompt_text)
            if args.dry_run:
                print(f"[Dry Run] Multi-mode lenses ({pack_name}): {', '.join(chosen_modes)}")
                return 0

            api_key = get_api_key()
            bundle = run_nexus_multi(
                api_key=api_key,
                modes=chosen_modes,
                prompt=prompt_text,
                synthesize=(not args.no_synthesis),
                model=args.model,
                allow_fallback=allow_fallback,
                compact=compact,
                tier=("specialist" if args.specialist else "hybrid"),
                force_frontier=args.frontier,
                deep=args.deep,
                pack=pack_name,
            )
            sections: list[str] = []
            tot_tok = 0
            tot_ms = 0
            for m, res in bundle["lenses"].items():
                tot_tok += res.total_tokens
                tot_ms = max(tot_ms, res.latency_ms)
                sections.append(f"## [{m.upper()} | {res.model_tier_used} | {res.model_used}]\n\n{res.text}")
            if bundle["synthesis"] is not None:
                s = bundle["synthesis"]
                tot_tok += s.total_tokens
                tot_ms += s.latency_ms
                sections.append(f"## [MATRIX SYNTHESIS | {s.model_tier_used} | {s.model_used}]\n\n{s.text}")
            combined = "\n\n---\n\n".join(sections)
            print(combined)
            if args.save_note:
                saved = save_run_note(
                    "multi_lens", prompt_text, combined, [],
                    model_used=args.model or MODEL_FRONTIER,
                    model_tier_used="multi_lens",
                    latency_ms=tot_ms,
                    total_tokens=tot_tok,
                    pack_used=pack_name,
                )
                print(f"\nSaved run note -> {saved}")
            return 0

        h_route = heuristic_route(prompt_text)
        if args.force_mode:
            mode = args.force_mode
        elif args.dry_run and not args.compare_routes:
            eff = h_route or "audit"
            t2 = count_matched_tier2_for_prompt(prompt_text, mode=eff, pack=pack_name)
            cx = score_prompt_complexity(prompt_text, eff, t2)
            tier = "direct_frontier" if args.frontier else ("specialist_flash" if (args.specialist or cx >= COMPLEXITY_DEEP_THRESHOLD) else ("fast_deep" if args.deep else "fast"))
            print(f"[Dry Run] Pack={pack_name} | Heuristic route: {h_route or 'None'} | complexity={cx} (tier2={t2}) -> {tier}")
            return 0
        else:
            api_key = get_api_key()
            if args.compare_routes:
                c_route = classify_with_model(api_key, prompt_text)
                mode = h_route if h_route else c_route
                print(f"[Route] heuristic={h_route or 'None'} | classifier={c_route} | effective={mode}")
            else:
                mode = h_route if h_route else classify_with_model(api_key, prompt_text)

        if args.dry_run:
            t2 = count_matched_tier2_for_prompt(prompt_text, mode=mode, pack=pack_name)
            cx = score_prompt_complexity(prompt_text, mode, t2)
            tier = "direct_frontier" if args.frontier else ("specialist_flash" if (args.specialist or cx >= COMPLEXITY_DEEP_THRESHOLD) else ("fast_deep" if args.deep else "fast"))
            print(f"[Dry Run] Pack={pack_name} | Selected mode: {mode} | complexity={cx} (tier2={t2}) -> {tier}")
            return 0

        api_key = get_api_key()
        res = run_cubit_routed(
            api_key=api_key,
            mode=mode,
            prompt=prompt_text,
            compact=compact,
            tier=("specialist" if args.specialist else "hybrid"),
            force_frontier=args.frontier,
            deep=args.deep,
            model_override=args.model,
            allow_fallback=allow_fallback,
            pack=pack_name,
        )

        th_tok = res.usage.get("thoughts", 0)
        th_note = f" ({th_tok} thoughts)" if th_tok else ""
        header = f"[{mode.upper()} | {pack_name} | {res.model_tier_used} | {res.model_used} | {res.latency_ms}ms | {res.total_tokens} tok{th_note}]\n"
        if mode in ("audit", "resolve"):
            parsed = parse_cubit_response(res.text)
            print(header)
            print(format_for_display(parsed, show_work=args.show_work))
        else:
            print(header)
            print(res.text)

        if res.compliance_issues:
            print("\n[Compliance Warnings]", file=sys.stderr)
            for issue in res.compliance_issues:
                print(f"  - {issue}", file=sys.stderr)

        baseline_output = None
        if args.compare_baseline:
            baseline_output = run_baseline_model(api_key, prompt_text, model=args.model)
            print("\n" + "=" * 60)
            print("[RAW BASELINE MODEL (NO GUIDELINES)]\n")
            print(baseline_output)

        if args.save_note:
            saved = save_run_note(
                mode, prompt_text, res.text, res.compliance_issues, baseline_output,
                model_used=res.model_used,
                model_tier_used=res.model_tier_used,
                latency_ms=res.latency_ms,
                total_tokens=res.total_tokens,
                pack_used=pack_name,
            )
            print(f"\nSaved run note -> {saved}")

        return 0
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
