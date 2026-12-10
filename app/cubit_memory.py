"""
Cubit v1.0.0-alpha Episodic Precedent Memory (`cubit_memory.py`).

Keeps `Principle Ledger.md` permanently lean (20–25 atomic principles) while storing
high-signal, reusable operational precedents in `packs/<pack>/precedents.json`.
Retrieves only high-confidence matches using mtime-cached compiled trigger regexes,
deduplicated root stemming, and generic-domain stopword filtering so unrelated
prompts receive zero noise at <30ms even on 500KB multi-document packets.

Zero third-party dependencies (Python stdlib only).
"""

import datetime
import json
import os
import pathlib
import re
import threading
import time

from cubit_output import CUBIT_VERSION as MEMORY_VERSION

_WORD_RE = re.compile(r"[a-z]{3,}")
_STEM_RE = re.compile(r"(?:ation|ition|ment|ness|ing|ies|ied|ers|est|ion|ity|ous|ive|ed|es|ly|s)$")

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "our", "that", "the", "their", "this", "to",
    "we", "with", "your", "not", "can", "will", "should", "would", "if", "when",
    # High-frequency generic enterprise terms excluded from rule-body overlap to prevent noisy 1-hit retrievals
    "data", "model", "models", "review", "risk", "risks", "cost", "costs", "time",
    "rate", "rates", "audit", "metric", "metrics", "access", "account", "accounts",
    "system", "systems", "team", "teams", "month", "months", "year", "years", "day",
    "days", "customer", "customers", "enterprise", "company", "contract", "contracts",
    "policy", "control", "controls", "security", "revenue", "spend", "budget",
    "change", "changes", "issue", "issues", "report", "plan", "service", "user",
    "users", "client", "clients", "product", "order", "orders", "process", "tier",
    "level", "check", "checks", "limit", "limits", "cap", "caps", "term", "terms",
    "value", "only", "all", "new", "more", "most", "before", "after", "without",
    "within", "across", "rather", "than", "instead", "must", "need", "needs",
})

_CACHE_LOCK = threading.Lock()
_PRECEDENT_CACHE: dict[str, tuple[int, list[dict], list[tuple[list[tuple[str, re.Pattern, bool]], set[str]]]]] = {}


def _roots(text: str) -> set[str]:
    # Deduplicate raw lowercase words BEFORE stemming for ~20x faster large-document processing
    unique_words = set(_WORD_RE.findall((text or "").lower())) - _STOPWORDS
    out: set[str] = set()
    for w in unique_words:
        r = _STEM_RE.sub("", w)
        if r in _STOPWORDS:
            continue
        out.add(r if len(r) >= 3 else w)
    return out


def _compile_trigger(trig: str) -> tuple[str, re.Pattern, bool] | None:
    t_low = str(trig).lower().strip()
    if len(t_low) < 2:
        return None
    is_phrase = (" " in t_low) or ("-" in t_low)
    if len(t_low) <= 4 and not is_phrase:
        return t_low, re.compile(rf"\b{re.escape(t_low)}\b"), False
    return t_low, re.compile(rf"\b{re.escape(t_low)}"), is_phrase


def _prepare_entries(items: list[dict]) -> list[tuple[list[tuple[str, re.Pattern, bool]], set[str]]]:
    prepared: list[tuple[list[tuple[str, re.Pattern, bool]], set[str]]] = []
    for item in items:
        trigs = item.get("triggers")
        comp_trigs: list[tuple[str, re.Pattern, bool]] = []
        if isinstance(trigs, list):
            for tr in trigs:
                ct = _compile_trigger(str(tr))
                if ct is not None:
                    comp_trigs.append(ct)
        body_roots = _roots(f"{item.get('title', '')} {item.get('rule', '')}")
        prepared.append((comp_trigs, body_roots))
    return prepared


def _load_cached(pack_dir: pathlib.Path | None) -> tuple[list[dict], list[tuple[list[tuple[str, re.Pattern, bool]], set[str]]]]:
    if not pack_dir:
        return [], []
    path = pack_dir / "precedents.json"
    if not path.exists():
        return [], []
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return [], []
    key = str(path.resolve())
    with _CACHE_LOCK:
        hit = _PRECEDENT_CACHE.get(key)
        if hit is not None and hit[0] == mtime_ns:
            return hit[1], hit[2]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("precedents"), list):
            items = data["precedents"]
        elif isinstance(data, list):
            items = data
        else:
            items = []
    except (OSError, json.JSONDecodeError):
        return [], []
    prepared = _prepare_entries(items)
    with _CACHE_LOCK:
        _PRECEDENT_CACHE[key] = (mtime_ns, items, prepared)
    return items, prepared


def load_precedents(pack_dir: pathlib.Path | None) -> list[dict]:
    items, _ = _load_cached(pack_dir)
    return list(items)


def _score_prepared(
    p_low: str,
    p_roots: set[str],
    comp_trigs: list[tuple[str, re.Pattern, bool]],
    body_roots: set[str],
) -> int:
    if not comp_trigs:
        return 0
    score = 0
    tag_hits = 0
    phrase_hits = 0
    for t_low, pat, is_phrase in comp_trigs:
        if t_low in p_low and pat.search(p_low):
            tag_hits += 1
            if is_phrase:
                phrase_hits += 1
                score += 7
            else:
                score += 5
    if tag_hits == 0:
        return 0
    overlap = len(p_roots & body_roots)
    score += overlap * 2
    # Require >= 2 distinct trigger hits, OR a specific multi-word phrase hit + strong domain overlap
    if tag_hits == 1:
        if phrase_hits == 0 and overlap < 4:
            return 0
        if phrase_hits >= 1 and overlap < 2:
            return 0
    return score


def score_precedent(prompt: str, precedent: dict) -> int:
    trigs = precedent.get("triggers")
    if not isinstance(trigs, list):
        return 0
    comp_trigs = [ct for ct in (_compile_trigger(str(t)) for t in trigs) if ct is not None]
    if not comp_trigs:
        return 0
    p_low = (prompt or "").lower()
    p_roots = _roots(p_low)
    body_roots = _roots(f"{precedent.get('title', '')} {precedent.get('rule', '')}")
    return _score_prepared(p_low, p_roots, comp_trigs, body_roots)


def retrieve_precedents(
    prompt: str,
    pack_dir: pathlib.Path | None,
    top_k: int = 3,
    min_score: int = 12,
) -> list[dict]:
    """Returns up to `top_k` high-confidence operational precedents for the prompt."""
    precedents, prepared = _load_cached(pack_dir)
    if not precedents or not (prompt or "").strip():
        return []
    p_low = prompt.lower()
    p_roots = _roots(p_low)
    scored: list[tuple[int, int, dict]] = []
    for idx, (item, (comp_trigs, body_roots)) in enumerate(zip(precedents, prepared)):
        sc = _score_prepared(p_low, p_roots, comp_trigs, body_roots)
        if sc >= min_score:
            scored.append((sc, -idx, item))
    scored.sort(reverse=True)
    return [item for _, _, item in scored[:top_k]]


def format_precedents_for_prompt(precedents: list[dict], max_chars: int = 1200) -> str:
    if not precedents:
        return ""
    lines = ["MATCHED OPERATIONAL PRECEDENTS (apply only where directly relevant):"]
    total_len = len(lines[0])
    seen_ids: set[str] = set()
    added = 0
    for p in precedents:
        if not isinstance(p, dict):
            continue
        p_id = str(p.get("id") or "").strip()
        if p_id:
            if p_id in seen_ids:
                continue
            seen_ids.add(p_id)
        line = f"- {p.get('title', 'Precedent')}: {p.get('rule', '')}"
        if max_chars > 0 and added > 0 and (total_len + len(line) + 1) > max_chars:
            break
        lines.append(line)
        total_len += len(line) + 1
        added += 1
    return "\n".join(lines) if added > 0 else ""


def record_precedent(
    pack_dir: pathlib.Path,
    precedent_id: str,
    title: str,
    triggers: list[str],
    rule: str,
) -> pathlib.Path:
    """Appends or updates a structured operational precedent inside `packs/<pack>/precedents.json` atomically."""
    pack_dir.mkdir(parents=True, exist_ok=True)
    path = pack_dir / "precedents.json"
    existing = load_precedents(pack_dir)
    entry = {
        "id": precedent_id,
        "title": title,
        "triggers": list(triggers) if isinstance(triggers, (list, tuple)) else [],
        "rule": rule,
        "updated": datetime.date.today().isoformat(),
    }
    updated = [e for e in existing if e.get("id") != precedent_id]
    updated.append(entry)
    payload = {
        "version": MEMORY_VERSION,
        "description": "Episodic operational precedents retrieved selectively to compound accuracy without bloating the Principle Ledger.",
        "precedents": updated,
    }
    content = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    with _CACHE_LOCK:
        _PRECEDENT_CACHE.pop(str(path.resolve()), None)
    return path
