"""
Answer-First output contract, parser, formatter, format compliance gate,
mode-aware targeted repair prompt builder, and idempotent blind-judge normalizer
for Cubit v1.0.0-alpha.

Zero third-party dependencies (Python stdlib only).
"""

import re
from dataclasses import dataclass

CUBIT_VERSION = "v1.0.0-alpha"
OUTPUT_VERSION = CUBIT_VERSION

ANSWER_MARKER = "===ANSWER==="
WORK_MARKER = "===WORK==="

OUTPUT_CONTRACT_INSTRUCTIONS = (
    f"STRICT FORMAT: Start on line 1 with `{ANSWER_MARKER}`, then give the direct verdict (no preamble/filler). "
    f"Next, put `{WORK_MARKER}` on its own line with concise structured reasoning."
)

MODE_CONTRACTS = {
    "audit": (
        "===ANSWER===: 1–3 crisp plain-English sentences (<= 500 chars) stating verdict (flawed/sound/conditional), refusing spin, and naming the core defect; zero internal codes or bracket tags.\n"
        "===WORK===: Tight plain-English bullets surfacing every hidden assumption, derived calculation, statistical/causal flaw, or blast-radius gap, plus one concrete fix/measurement."
    ),
    "resolve": (
        "===ANSWER===: 1–3 crisp plain-English sentences (<= 500 chars) stating the decisive recommended path (breaking false binaries when a better third option exists); zero internal codes or bracket tags.\n"
        "===WORK===: Tight plain-English bullets steelmanning the opposing constraint, showing derived math and downside/incentive risks, plus concrete next steps with containment/rollback gates."
    ),
}

_BLIND_EPISTEMIC_TAG_RE = re.compile(
    r"\s*\[(?:Inference|Quotation|Paraphrase|Speculation|ESCALATE)\]",
    flags=re.IGNORECASE,
)
_BLIND_SECTION_PREFIX_RE = re.compile(
    r"\b(?:Ledger|Principle)\s+checks?\s*:",
    flags=re.IGNORECASE,
)
_BLIND_PROVIDER_LABEL_RE = re.compile(
    r"\b(?:\d+\.\s*)?(?:Cubit\s+v\d+(?:\.\d+)*(?:-[a-z0-9]+)?\s*\+\s*(?:Flash|Neon|Hybrid|Frontier|Specialist)|Fair\s+Prompted\s+(?:Flash|Neon)|Raw\s+(?:Flash|Neon))"
    r"(?:\s*\([^)]+\))?",
    flags=re.IGNORECASE,
)
# Dynamic verifier tag stripper: catches any [UPPER_SNAKE_TAG] verifier category (including future additions)
# while preserving single-word acronyms like [GDPR], [SOC2], [HIPAA].
_BLIND_VERIFIER_TAG_RE = re.compile(r"\[[A-Z]{2,}(?:_[A-Z0-9]{2,}){1,4}\]\s*")
_BLIND_VERIFIER_HEADER_RE = re.compile(r"(?im)^\s*VERIFIED QUANTITATIVE PRE-CHECK[^\n]*\n?")
_CLEAN_EMPTY_TICKS_RE = re.compile(r"``+")
_CLEAN_EMPTY_BOLD_RE = re.compile(r"\*\*\s*\*\*")
_CLEAN_EMPTY_PARENS_RE = re.compile(r"\(\s*[,;:\u2014\u2013\-]*\s*\)")
_CLEAN_TRAILING_COMMA_PAREN_RE = re.compile(r",\s*\)")
_CLEAN_EMPTY_BRACKETS_RE = re.compile(r"\[\s*\]")
_CLEAN_BULLET_PUNCT_RE = re.compile(r"(?m)^([ \t]*[-*][ \t]+)[:;,\u2014\u2013\-]+[ \t]*")
_CLEAN_LINE_LEAD_PUNCT_RE = re.compile(r"(?m)^([ \t]*)[:;,\u2014\u2013]+[ \t]*")
_CLEAN_DUP_COMMAS_RE = re.compile(r",\s*,+")
_CLEAN_SPACE_BEFORE_CLOSE_PAREN_RE = re.compile(r"[ \t]+\)")
_CLEAN_SPACE_AFTER_OPEN_PAREN_RE = re.compile(r"\([ \t]+")
_CLEAN_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,;:])")
_CLEAN_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_CLEAN_TRAILING_LINE_WS_RE = re.compile(r"(?m)[ \t]+$")
_CLEAN_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class ParsedCubitResponse:
    answer: str
    work: str
    compliant_format: bool
    raw: str


def build_answer_first_instruction(mode: str) -> str:
    mode_block = MODE_CONTRACTS.get(mode.lower(), "")
    parts = [OUTPUT_CONTRACT_INSTRUCTIONS]
    if mode_block:
        parts.append(mode_block)
    return "\n".join(parts)


def parse_cubit_response(raw_text: str) -> ParsedCubitResponse:
    text = (raw_text or "").strip()
    if not text:
        return ParsedCubitResponse(answer="", work="", compliant_format=False, raw="")

    ans_idx = text.find(ANSWER_MARKER)
    work_idx = text.find(WORK_MARKER)
    if ans_idx != -1 and work_idx != -1 and ans_idx < work_idx:
        answer = text[ans_idx + len(ANSWER_MARKER) : work_idx].strip()
        work = text[work_idx + len(WORK_MARKER) :].strip()
        return ParsedCubitResponse(
            answer=answer,
            work=work,
            compliant_format=bool(answer and work),
            raw=text,
        )

    md_match = re.search(
        r"(?:^|\n)#{1,3}\s*work\b[^\n]*\n",
        text,
        flags=re.IGNORECASE,
    )
    if md_match:
        answer_raw = text[: md_match.start()].strip()
        answer = re.sub(
            r"^(?:#{1,3}\s*answer\b[^\n]*\n|" + re.escape(ANSWER_MARKER) + r"\s*)",
            "",
            answer_raw,
            flags=re.IGNORECASE,
        ).strip()
        work = text[md_match.end() :].strip()
        return ParsedCubitResponse(
            answer=answer,
            work=work,
            compliant_format=False,
            raw=text,
        )

    cleaned = text.replace(ANSWER_MARKER, "").replace(WORK_MARKER, "").strip()
    return ParsedCubitResponse(
        answer=cleaned,
        work="",
        compliant_format=False,
        raw=text,
    )


def format_for_display(parsed: ParsedCubitResponse, show_work: bool = False) -> str:
    if not parsed.answer and not parsed.work:
        return "<empty response>"

    if show_work:
        if parsed.work:
            return f"{parsed.answer}\n\n---\nWork:\n{parsed.work}"
        return parsed.answer

    if parsed.work:
        return f"{parsed.answer}\n\n[Run with --show-work to view full reasoning]"
    return parsed.answer


def check_answer_first_compliance(parsed: ParsedCubitResponse, max_answer_chars: int = 800) -> list[str]:
    issues: list[str] = []
    if not parsed.compliant_format:
        issues.append("Missing strict ===ANSWER=== / ===WORK=== delimiters.")
    if not parsed.answer:
        issues.append("Answer section is empty.")
    if not parsed.work:
        issues.append("Work section is empty.")
    if len(parsed.answer) > max_answer_chars:
        issues.append(f"Answer section too long ({len(parsed.answer)} chars > {max_answer_chars} limit).")
    if re.search(r"\[(?:Inference|Quotation|Paraphrase|Speculation)\]", parsed.answer, flags=re.IGNORECASE):
        issues.append("Answer section contains bracketed epistemic tags (remove or move to ===WORK===).")
    return issues


def build_repair_prompt(original_output: str, issues: list[str], mode: str = "audit") -> str:
    issue_lines = "\n".join(f"- {item}" for item in (issues or ["Fix format and verification compliance."]))
    m_low = (mode or "audit").strip().lower()
    if m_low in ("audit", "resolve"):
        format_rules = (
            "2. Fix any missing/broken `===ANSWER===` and `===WORK===` delimiters or excessive Answer length (<= 500 chars ideal, 800 max).\n"
            "3. Ensure every verified figure from the quantitative pre-check is stated accurately in plain English without omitting or contradicting any check.\n"
            "4. Keep `===ANSWER===` clean and free of bracket tags; do NOT emit internal guideline codes.\n"
            "5. Output ONLY the corrected `===ANSWER===` / `===WORK===` block with zero commentary.\n\n"
        )
    else:
        format_rules = (
            "2. Preserve the clean Markdown structure (do NOT add `===ANSWER===` or `===WORK===` markers).\n"
            "3. Ensure every verified figure from the quantitative pre-check is stated accurately in plain English without omitting or contradicting any check.\n"
            "4. Write in plain English with zero internal guideline codes.\n"
            "5. Output ONLY the corrected response with zero meta-commentary.\n\n"
        )
    return (
        "REPAIR TASK: Fix ONLY the flagged format/verification issues listed below.\n"
        "Rules:\n"
        "1. Preserve the core verdict, exact math, and factual reasoning.\n"
        f"{format_rules}"
        f"FLAGGED ISSUES:\n{issue_lines}\n\n"
        f"ORIGINAL OUTPUT:\n{(original_output or '').strip()}"
    )


def normalize_for_blind_judge(raw_output: str) -> str:
    text = raw_output or ""
    if not text.strip():
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(ANSWER_MARKER, "").replace(WORK_MARKER, "")
    text = _BLIND_PROVIDER_LABEL_RE.sub("Candidate Response", text)
    text = _BLIND_VERIFIER_HEADER_RE.sub("", text)
    text = _BLIND_VERIFIER_TAG_RE.sub("", text)
    text = _BLIND_EPISTEMIC_TAG_RE.sub("", text)
    text = _BLIND_SECTION_PREFIX_RE.sub("Key analysis:", text)

    # Clean empty markdown wrappers and punctuation artifacts without stripping legitimate Markdown bullets (`- `)
    text = _CLEAN_EMPTY_TICKS_RE.sub("", text)
    text = _CLEAN_EMPTY_BOLD_RE.sub("", text)
    text = _CLEAN_EMPTY_PARENS_RE.sub("", text)
    text = _CLEAN_TRAILING_COMMA_PAREN_RE.sub(")", text)
    text = _CLEAN_EMPTY_BRACKETS_RE.sub("", text)
    text = _CLEAN_BULLET_PUNCT_RE.sub(r"\1", text)
    text = _CLEAN_LINE_LEAD_PUNCT_RE.sub(r"\1", text)
    text = _CLEAN_DUP_COMMAS_RE.sub(",", text)
    text = _CLEAN_SPACE_BEFORE_CLOSE_PAREN_RE.sub(")", text)
    text = _CLEAN_SPACE_AFTER_OPEN_PAREN_RE.sub("(", text)
    text = _CLEAN_SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _CLEAN_MULTI_SPACE_RE.sub(" ", text)
    text = _CLEAN_TRAILING_LINE_WS_RE.sub("", text)
    text = _CLEAN_EXCESS_NEWLINES_RE.sub("\n\n", text)
    return text.strip()
