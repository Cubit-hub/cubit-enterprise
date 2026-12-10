"""
Cubit v1.0.0-alpha Local Web App (In-Memory Pre-Check Desk).

Provides a browser interface to drag and drop local .csv, .tsv, .xlsx (Excel),
.pdf (PDF), .md, .txt, or .json files, run instant $0 deterministic pre-checks,
or run a full Cubit v1.0.0-alpha neuro-symbolic decision/pre-check report.

Ephemeral privacy by design: uploaded files are processed strictly in memory and
never written to disk.

Usage:
  python app/cubit_web_app.py --port 8765
"""

import argparse
import base64
import binascii
import html
import json
import pathlib
import sys
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP_DIR = pathlib.Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import Cubit as cubit
import cubit_ingestion as ingestion
import cubit_verifier as cv
from cubit_output import parse_cubit_response

WEB_APP_VERSION = cubit.CUBIT_VERSION

MAX_BODY_BYTES = 15 * 1024 * 1024  # 15 MB request cap (accommodates base64-encoded PDFs & workbooks)
MAX_UPLOAD_FILES = 10
MAX_COMBINED_PROMPT_CHARS = 750_000
ALLOWED_WEB_TIERS = ("fast", "hybrid")
AUDIT_RATE_LIMIT_PER_MIN = 20
_RATE_LOCK = threading.Lock()
_AUDIT_RATE_BUCKETS: dict[str, list[float]] = {}

SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
    ("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'self'"),
)


def check_audit_rate_limit(client_ip: str, limit_per_min: int = AUDIT_RATE_LIMIT_PER_MIN, now_ts: float | None = None) -> bool:
    """Sliding-window per-IP rate limiter protecting live AI API spend."""
    import time
    now = time.monotonic() if now_ts is None else now_ts
    cutoff = now - 60.0
    with _RATE_LOCK:
        hist = [t for t in _AUDIT_RATE_BUCKETS.get(client_ip, []) if t > cutoff]
        if len(hist) >= limit_per_min:
            _AUDIT_RATE_BUCKETS[client_ip] = hist
            return False
        hist.append(now)
        _AUDIT_RATE_BUCKETS[client_ip] = hist
        return True


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Cubit Pre-Check Desk (Local App)</title>
<style>
  :root {
    --bg: #0b1120; --panel: #111827; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --accent2: #818cf8;
    --ok: #34d399; --warn: #fbbf24; --err: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  .wrap { max-width: 1060px; margin: 0 auto; padding: 28px 20px 60px; }
  header { display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; margin-bottom: 18px; }
  h1 { margin: 0; font-size: 1.55rem; letter-spacing: -0.02em; }
  .pill { display: inline-block; font-size: 0.78rem; padding: 4px 10px; border-radius: 999px; background: #1e293b; border: 1px solid var(--border); color: var(--accent); }
  .notice {
    background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 10px; padding: 10px 14px; font-size: 0.85rem; color: #cbd5e1; margin-bottom: 18px;
  }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 18px; }
  .dropzone {
    border: 2px dashed var(--border); border-radius: 10px; padding: 22px; text-align: center;
    cursor: pointer; transition: border-color 0.15s, background 0.15s; background: rgba(30, 41, 59, 0.45);
  }
  .dropzone.over { border-color: var(--accent); background: rgba(56, 189, 248, 0.1); }
  .files-list { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  .file-chip {
    background: var(--card); border: 1px solid var(--border); border-radius: 8px;
    padding: 5px 10px; font-size: 0.84rem; display: inline-flex; align-items: center; gap: 8px;
  }
  .file-chip button { background: none; border: none; color: var(--err); cursor: pointer; font-weight: 700; padding: 0; }
  textarea {
    width: 100%; min-height: 110px; margin-top: 14px; padding: 12px; border-radius: 10px;
    border: 1px solid var(--border); background: #0f172a; color: var(--text); font-family: inherit; font-size: 0.95rem;
  }
  .controls { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-top: 14px; }
  select {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 0.9rem;
  }
  .btn {
    border: none; border-radius: 8px; padding: 10px 16px; font-weight: 600; cursor: pointer;
    font-size: 0.92rem; transition: opacity 0.15s;
  }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn-free { background: var(--ok); color: #052e16; }
  .btn-ai { background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #0b1120; }
  .btn-sec { background: var(--card); color: var(--text); border: 1px solid var(--border); }
  .status { margin-top: 10px; font-size: 0.88rem; color: var(--muted); }
  .check-item {
    background: var(--card); border-left: 4px solid var(--warn); border-radius: 8px;
    padding: 10px 14px; margin-bottom: 10px;
  }
  .check-cat { font-size: 0.75rem; font-weight: 700; color: var(--warn); letter-spacing: 0.04em; text-transform: uppercase; }
  .answer-box {
    background: rgba(52, 211, 153, 0.08); border: 1px solid rgba(52, 211, 153, 0.35);
    border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; white-space: pre-wrap;
  }
  .work-box {
    background: #0f172a; border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; white-space: pre-wrap; font-size: 0.92rem; color: #e2e8f0;
  }
  .meta-bar { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.82rem; color: var(--muted); margin-bottom: 12px; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Cubit Pre-Check Desk <span class="pill">__VERSION__ · Local Utility</span></h1>
    </div>
    <span class="pill">Ephemeral In-Memory Processing · Structured Table Pre-Checks ($0)</span>
  </header>

  <div class="notice">
    <strong>Privacy & Scope Notice:</strong> Files uploaded here stay in local memory and are never saved to disk or used for training.
    <strong>Structured Table Pre-Checks ($0)</strong> deterministically check Excel, CSV, TSV, and Markdown tables; entity-bound prose math checks run during the full Cubit AI report.
    Cubit provides automated arithmetic, ledger, and structural <em>decision-support pre-checks</em> only — not a statutory CPA financial audit, tax opinion, or legal advice.
  </div>

  <div class="panel">
    <div id="dropzone" class="dropzone">
      <strong>Drag & drop files here</strong> (or click to browse)<br />
      <span style="color:var(--muted);font-size:0.86rem;">Supports Excel (.xlsx), PDF (.pdf), CSV, TSV, Markdown, TXT, and JSON — multiple files allowed</span>
      <input id="fileInput" type="file" multiple accept=".csv,.tsv,.xlsx,.pdf,.md,.txt,.json" class="hidden" />
    </div>
    <div id="filesList" class="files-list"></div>

    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;align-items:center;">
      <span style="font-size:0.82rem;color:var(--muted);">Try a 1-click sample:</span>
      <button id="sampleAi" class="btn btn-sec" style="padding:5px 10px;font-size:0.8rem;">Audit an AI Output</button>
      <button id="sampleCsv" class="btn btn-sec" style="padding:5px 10px;font-size:0.8rem;">Pre-Check Vendor CSV</button>
      <button id="sampleContract" class="btn btn-sec" style="padding:5px 10px;font-size:0.8rem;">Contract Clause Conflict</button>
      <a href="/api/sample.xlsx" download="sample_q4_ap_ledger.xlsx" class="btn btn-sec" style="padding:5px 10px;font-size:0.8rem;text-decoration:none;">Download Sample .xlsx</a>
    </div>

    <textarea id="promptBox" placeholder="Optional: Describe what you want checked (e.g., 'Audit this strategy memo' or 'Pre-check our Q4 vendor export') or paste text directly..."></textarea>

    <div class="controls">
      <select id="packSel" title="Principle Pack">
        <option value="enterprise">Pack: Enterprise (CFO / Ops)</option>
        <option value="builder">Pack: Builder (SMB / Founders / AI Audit)</option>
      </select>
      <select id="modeSel" title="Reasoning Mode">
        <option value="auto">Mode: Auto</option>
        <option value="audit">Mode: Audit (Verify Premises)</option>
        <option value="resolve">Mode: Resolve (Decision)</option>
        <option value="concord">Mode: Concord (Reconcile Teams)</option>
        <option value="matrix">Mode: Matrix (Blueprint)</option>
      </select>
      <select id="tierSel" title="Execution Tier">
        <option value="fast">Tier: Flash Fast (~$0.004 · ~12s)</option>
        <option value="hybrid">Tier: Specialist-First Hybrid (~$0.009 · ~20s)</option>
      </select>
      <button id="btnVerify" class="btn btn-free">1. Instant Table Pre-Check ($0)</button>
      <button id="btnAudit" class="btn btn-ai">2. Run Full Cubit Report</button>
      <button id="btnClear" class="btn btn-sec">Clear</button>
    </div>
    <div id="status" class="status">Ready. Drop a spreadsheet or paste a memo to begin.</div>
  </div>

  <div id="verifyPanel" class="panel hidden">
    <h2 style="margin-top:0;font-size:1.15rem;">Structured Table Pre-Checks ($0)</h2>
    <div id="verdictBanner" style="border-radius:10px;padding:12px 14px;margin-bottom:12px;font-weight:600;font-size:0.94rem;"></div>
    <div id="verifyList"></div>
  </div>

  <div id="reportPanel" class="panel hidden">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px;">
      <h2 style="margin:0;font-size:1.15rem;">Cubit Executive Report</h2>
      <button id="btnDownload" class="btn btn-sec" style="padding:6px 12px;font-size:0.84rem;">Download .md Report</button>
    </div>
    <div id="metaBar" class="meta-bar"></div>
    <div id="answerBox" class="answer-box"></div>
    <details open>
      <summary style="cursor:pointer;color:var(--accent);font-weight:600;margin-bottom:8px;">Detailed Reasoning & Verification Work</summary>
      <div id="workBox" class="work-box"></div>
    </details>
  </div>
</div>

<script>
const attachedFiles = [];
let lastReportMd = "";

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const filesList = document.getElementById("filesList");
const promptBox = document.getElementById("promptBox");
const statusEl = document.getElementById("status");
const verifyPanel = document.getElementById("verifyPanel");
const verifyList = document.getElementById("verifyList");
const reportPanel = document.getElementById("reportPanel");
const metaBar = document.getElementById("metaBar");
const answerBox = document.getElementById("answerBox");
const workBox = document.getElementById("workBox");

function renderFiles() {
  filesList.replaceChildren();
  attachedFiles.forEach((f, idx) => {
    const chip = document.createElement("span");
    chip.className = "file-chip";
    const label = document.createElement("span");
    label.textContent = `${f.name} (${Math.max(1, Math.round(f.size / 1024))} KB)`;
    const removeBtn = document.createElement("button");
    removeBtn.title = "Remove";
    removeBtn.textContent = "\u00d7";
    removeBtn.onclick = () => { attachedFiles.splice(idx, 1); renderFiles(); };
    chip.appendChild(label);
    chip.appendChild(removeBtn);
    filesList.appendChild(chip);
  });
}

async function ingestFiles(fileList) {
  for (const file of fileList) {
    const lowerName = file.name.toLowerCase();
    const isBinary = lowerName.endsWith(".xlsx") || lowerName.endsWith(".pdf");
    const content = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(new Error("Failed to read " + file.name));
      reader.onload = () => {
        if (isBinary) {
          const dataUrl = String(reader.result || "");
          const commaIdx = dataUrl.indexOf(",");
          resolve(commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl);
        } else {
          resolve(String(reader.result || ""));
        }
      };
      if (isBinary) reader.readAsDataURL(file);
      else reader.readAsText(file);
    });
    attachedFiles.push({ name: file.name, size: file.size, encoding: isBinary ? "base64" : "utf8", content });
  }
  renderFiles();
  statusEl.textContent = `Loaded ${attachedFiles.length} file(s) in memory. Ready to pre-check.`;
}

dropzone.onclick = () => fileInput.click();
fileInput.onchange = (e) => { ingestFiles(e.target.files); fileInput.value = ""; };
dropzone.ondragover = (e) => { e.preventDefault(); dropzone.classList.add("over"); };
dropzone.ondragleave = () => dropzone.classList.remove("over");
dropzone.ondrop = (e) => { e.preventDefault(); dropzone.classList.remove("over"); ingestFiles(e.dataTransfer.files); };

document.getElementById("btnClear").onclick = () => {
  attachedFiles.length = 0; renderFiles(); promptBox.value = "";
  verifyPanel.classList.add("hidden"); reportPanel.classList.add("hidden");
  statusEl.textContent = "Cleared.";
};

const FRIENDLY_LABELS = {
  TABLE_SUM_MISMATCH: "Broken Column Addition",
  PROSE_VS_TABLE_TOTAL: "Memo Total Contradicts Table Sum",
  TABLE_ROW_PRODUCT_MISMATCH: "Row Multiplication Error (Qty × Price)",
  TABLE_CORRECTED_TOTAL: "Corrected Grand Total After Row Fixes",
  TABLE_DUPLICATE_ROW_CHECK: "Potential Duplicate Line Item (Verify)",
  PROSE_CALC: "Entity-Bound Prose Calculation Check",
  TABLE_RECONCILED_NET_TOTAL: "True Reconciled Net Total",
  TABLE_MIXED_CURRENCY_SUM: "Mixed Currencies Added Together ($ / €)",
  TABLE_SHARE_PERCENT_MISMATCH: "Percentages Do Not Add to 100%",
  TABLE_WEIGHTED_AVG_MISMATCH: "Misleading Unweighted Average",
  TABLE_NEGATIVE_MARGIN_ROWS: "Items Priced Below Cost (Losing Money)",
  CROSS_TABLE_TOTAL_MISMATCH: "Two Tables Disagree on Total",
  SIMPSONS_PARADOX_TABLE: "Hidden Decline Masked by Mix Shift (Simpson's Paradox)",
  CAP_HEADROOM: "Budget Cap / Remaining Headroom Check",
  BURN_CLOCK: "Hours Remaining Before Budget Cap Breaches",
  COVENANT_RUNWAY: "Cash Runway Before Lender Covenant Breach",
  CASH_RUNWAY: "Total Cash Runway Check",
  TARGET_INFLOW_GAP: "Cash Offer Falls Short of Target",
  PERCENT_BASE_EXPOSURE: "Direct Dollar Impact of Percentage Clause",
  TABLE_PERCENT_EXPOSURE: "Portfolio-Wide Dollar Exposure",
  DAILY_MONTHLY_BURN: "Daily Spend Exceeds Monthly Budget",
  UNIT_COST_CEILING: "Maximum Sustainable Cost Per Unit",
  CONTRACT_MONTHLY_RATE: "Implied Monthly & Annual Fixed Obligation",
  SLA_DOWNTIME_BUDGET: "Allowed Monthly Downtime Under SLA",
  BAYES_BASE_RATE: "False-Alarm Rate Trap (Low Base Rate)",
  AB_MULTIPLE_COMPARISONS: "Unproven A/B Test (Too Many Variants Tested)",
  CAC_PAYBACK: "True Gross-Margin Customer Payback",
  COMPOUND_CHURN_RATE: "True Compounded Annual Customer Churn",
  LTV_CAC_SANITY: "Customer Lifetime Value vs. Acquisition Cost",
  RELATIVE_VS_PP_LIFT: "Misstated Percentage Lift",
  CONCENTRATION_RATIO_CHECK: "High Single-Vendor / Customer Concentration",
  BREAK_EVEN_VOLUME_CHECK: "Break-Even Volume & Contribution Margin",
  MULTI_YEAR_COMPOUND_CHECK: "Compounded Multi-Year Growth / Decline",
  MARGIN_VS_MARKUP_CHECK: "Markup Confused With Gross Margin",
  NET_DOLLAR_RETENTION_CHECK: "Incorrect Net Dollar Retention (NDR)",
  MRR_ARR_RUNRATE_MISMATCH: "Monthly Revenue (×12) Disagrees With Reported ARR",
  ROI_PAYBACK_SANITY_CHECK: "Payback Period & Year-1 ROI Math Error",
  QUEUE_CAPACITY_OVERLOAD_CHECK: "Workload Exceeds Team Capacity (Growing Backlog)",
  RAW_RATIO_VS_CLAIMED_PCT_CHECK: "Stated Percentage Does Not Match Raw Count",
  STACKED_PERCENT_TRAP: "Compounded Percentage / Stacked Discount Trap",
  CONTRACT_NOTICE_WINDOW_CHECK: "Contract Auto-Renewal Notice Deadline Alert",
  STAFFING_SHIFT_COVERAGE_CHECK: "24/7 Shift Staffing Impossible With Current Headcount",
  CROSS_DOC_CONFLICT_CHECK: "Conflicting Terms Across Contract Sections"
};

function escHtml(s) {
  return String(s || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderSimpleMarkdown(md) {
  const safe = escHtml(md || "");
  return safe
    .replace(/^### (.+)$/gm, '<h3 style="margin:14px 0 6px;color:var(--accent);font-size:1.02rem;">$1</h3>')
    .replace(/^## (.+)$/gm, '<h2 style="margin:16px 0 8px;color:var(--accent);font-size:1.12rem;">$1</h2>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code style="background:#1e293b;padding:1px 5px;border-radius:4px;font-size:0.88em;">$1</code>')
    .replace(/^\s*[-*]\s+(.+)$/gm, '<div style="margin:4px 0 4px 12px;">• $1</div>')
    .replace(/\n\n/g, '<br /><br />')
    .replace(/\n/g, '<br />');
}

function renderChecks(checks) {
  verifyPanel.classList.remove("hidden");
  const banner = document.getElementById("verdictBanner");
  verifyList.replaceChildren();
  if (!checks || checks.length === 0) {
    banner.style.background = "rgba(52, 211, 153, 0.12)";
    banner.style.border = "1px solid rgba(52, 211, 153, 0.4)";
    banner.style.color = "#6ee7b7";
    banner.textContent = "No structured-table discrepancies flagged ($0 check covers Excel, CSV, TSV, and Markdown tables). Click '2. Run Full Cubit Report' for entity-bound prose math and full strategic review.";
    return;
  }
  banner.style.background = "rgba(251, 191, 36, 0.12)";
  banner.style.border = "1px solid rgba(251, 191, 36, 0.45)";
  banner.style.color = "#fde68a";
  banner.textContent = `Hold / Review Required: Cubit flagged ${checks.length} structured-table pre-check finding(s) below. Click '2. Run Full Cubit Report' for entity-bound prose math, executive summary, and concrete next steps.`;
  checks.forEach(c => {
    const title = FRIENDLY_LABELS[c.category] || c.category;
    const item = document.createElement("div");
    item.className = "check-item";

    const header = document.createElement("div");
    header.style.display = "flex";
    header.style.justifyContent = "space-between";
    header.style.gap = "8px";
    header.style.alignItems = "baseline";
    header.style.flexWrap = "wrap";

    const catTitle = document.createElement("div");
    catTitle.className = "check-cat";
    catTitle.textContent = String(title || "");

    const catCode = document.createElement("span");
    catCode.style.fontSize = "0.7rem";
    catCode.style.color = "var(--muted)";
    catCode.textContent = String(c.category || "");

    const summary = document.createElement("div");
    summary.style.marginTop = "4px";
    summary.textContent = String(c.summary || "");

    header.appendChild(catTitle);
    header.appendChild(catCode);
    item.appendChild(header);
    item.appendChild(summary);
    verifyList.appendChild(item);
  });
}

async function callApi(endpoint) {
  const payload = {
    prompt: promptBox.value,
    mode: document.getElementById("modeSel").value,
    tier: document.getElementById("tierSel").value,
    pack: document.getElementById("packSel").value,
    files: attachedFiles
  };
  const btnV = document.getElementById("btnVerify");
  const btnA = document.getElementById("btnAudit");
  btnV.disabled = true; btnA.disabled = true;
  statusEl.textContent = endpoint === "/api/verify" ? "Running $0 structured-table pre-checks..." : "Running full Cubit neuro-symbolic audit...";
  try {
    const res = await fetch(endpoint, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || ("HTTP " + res.status));
    renderChecks(data.checks || []);
    if (endpoint === "/api/verify") {
      statusEl.textContent = `Structured table pre-check complete in ${data.elapsed_ms}ms ($0.00) — found ${(data.checks || []).length} finding(s).`;
    } else {
      reportPanel.classList.remove("hidden");
      metaBar.replaceChildren();
      const metaEntries = [
        ["Mode: ", String(data.mode || "")],
        ["Pack: ", String(data.pack || "enterprise")],
        ["Tier: ", String(data.tier_used || "")],
        ["Latency: ", `${(Number(data.latency_ms || 0) / 1000).toFixed(1)}s`],
        ["Tokens: ", Number(data.total_tokens || 0).toLocaleString()],
        ["Est. Cost: ", `$${Number(data.est_cost_usd || 0).toFixed(4)}`]
      ];
      metaEntries.forEach(([labelText, valueText]) => {
        const span = document.createElement("span");
        span.appendChild(document.createTextNode(labelText));
        const strong = document.createElement("strong");
        strong.textContent = valueText;
        span.appendChild(strong);
        metaBar.appendChild(span);
      });
      answerBox.innerHTML = renderSimpleMarkdown(data.answer || data.output);
      workBox.innerHTML = renderSimpleMarkdown(data.work || "(Full report shown above)");
      lastReportMd = `# Cubit Pre-Check Report\n\n- Mode: ${data.mode} | Pack: ${data.pack || "enterprise"} | Tier: ${data.tier_used} | Est. Cost: $${data.est_cost_usd.toFixed(4)}\n\n## Executive Summary\n\n${data.answer || ""}\n\n## Detailed Work\n\n${data.work || data.output}\n`;
      statusEl.textContent = `Full report complete in ${(data.latency_ms/1000).toFixed(1)}s (est. $${data.est_cost_usd.toFixed(4)}).`;
    }
  } catch (err) {
    statusEl.textContent = "Error: " + err.message;
  } finally {
    btnV.disabled = false; btnA.disabled = false;
  }
}

document.getElementById("btnVerify").onclick = () => callApi("/api/verify");
document.getElementById("btnAudit").onclick = () => callApi("/api/audit");

document.getElementById("sampleAi").onclick = () => {
  document.getElementById("packSel").value = "builder";
  document.getElementById("modeSel").value = "audit";
  promptBox.value = "Audit this ChatGPT launch strategy memo before we invest in paid ads:\n\n\"Our flagship product sells at a selling price of $180 with unit cost of $120, giving us a healthy 50.0% gross margin. Our agency tested 19 ad variants simultaneously and Variant #14 hit p=0.042, proving it wins. We are offering 20% + 15% + 10% stacked discounts totaling 45.0% off list price. Even though traffic dropped 25% in Q1 and then rebounded 25% in Q2, we are back to even.\"";
  statusEl.textContent = "Loaded AI-Output Audit prose sample. Click '2. Run Full Cubit Report' to run entity-bound prose math and strategic review.";
};
document.getElementById("sampleCsv").onclick = () => {
  document.getElementById("packSel").value = "enterprise";
  document.getElementById("modeSel").value = "audit";
  promptBox.value = "Pre-check this Q4 vendor invoice CSV before payment release:\n\nVendor,Qty,Unit Cost,Total Spend\nApex Cloud,20,$150.00,$3000.00\nBeacon Labs,15,$220.00,$2400.00\nGranite Sec,10,$410.00,$4100.00\nNorthwind IO,12,$180.00,$2160.00\nGranite Sec,10,$410.00,$4100.00\nTotal,67,-,$14200.00";
  statusEl.textContent = "Loaded Vendor CSV sample (has broken sum, row-product error, and potential duplicate row). Click '1. Instant Table Pre-Check ($0)'!";
};
document.getElementById("sampleContract").onclick = () => {
  document.getElementById("packSel").value = "builder";
  document.getElementById("modeSel").value = "audit";
  promptBox.value = "Pre-check this vendor MSA and Order Form before signing:\n\nToday is 2026-04-15. Our existing MSA auto-renews on 2026-06-01 and requires 60 days' prior written notice to cancel.\nMSA Section 4: Payment terms are Net 30, breach notification within 24 hours, and 99.95% monthly uptime SLA.\nOrder Form Exhibit B: Payment terms are Net 90, breach notification within 72 hours, and 99.9% monthly uptime SLA.";
  statusEl.textContent = "Loaded Contract Clause Conflict prose sample. Click '2. Run Full Cubit Report' to run entity-bound prose math and clause conflict review.";
};
document.getElementById("btnDownload").onclick = () => {
  const blob = new Blob([lastReportMd], { type: "text/markdown" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "cubit_precheck_report.md";
  a.click();
};
</script>
</body>
</html>
"""


def build_combined_prompt_from_payload(payload: dict) -> str:
    """Converts JSON request payload (inline prompt + uploaded in-memory files) into a clean Cubit prompt."""
    prompt_text = str(payload.get("prompt") or "").strip()
    files = payload.get("files") or []
    if not isinstance(files, list):
        raise ValueError("'files' must be a list of uploaded file objects.")
    if len(files) > MAX_UPLOAD_FILES:
        raise ValueError(f"Too many uploaded files ({len(files)} > max {MAX_UPLOAD_FILES}).")

    file_blocks: list[str] = []
    total_chars = len(prompt_text)

    for f_obj in files:
        if not isinstance(f_obj, dict):
            continue
        fname = pathlib.Path(str(f_obj.get("name") or "upload.txt")).name
        ext = pathlib.Path(fname).suffix.lower()
        enc = str(f_obj.get("encoding") or "utf8").lower()
        raw_content = str(f_obj.get("content") or "")
        if not raw_content:
            continue
        if ext in (".xlsx", ".pdf") or enc == "base64":
            try:
                raw_bytes = base64.b64decode(raw_content, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"Invalid base64 upload content for '{fname}': {exc}") from exc
            if ext == ".xlsx":
                if len(raw_bytes) > ingestion.DEFAULT_XLSX_MAX_BYTES:
                    raise ValueError(
                        f"Excel file '{fname}' exceeds size cap ({ingestion.DEFAULT_XLSX_MAX_BYTES:,} bytes)."
                    )
                blk = ingestion.extract_xlsx_as_csv_blocks(raw_bytes, filename=fname)
            elif ext == ".pdf":
                blk = ingestion.extract_pdf_text_blocks(raw_bytes, filename=fname)
            else:
                txt = raw_bytes.decode("utf-8-sig", errors="replace").strip()
                blk = f"Attached File — {fname}:\n{txt}"
        elif ext in (".csv", ".tsv"):
            lang = "tsv" if ext == ".tsv" else "csv"
            blk = f"Attached File — {fname}:\n```{lang}\n{raw_content.strip()}\n```"
        else:
            blk = f"Attached File — {fname}:\n{raw_content.strip()}"

        total_chars += len(blk)
        if total_chars > MAX_COMBINED_PROMPT_CHARS:
            raise ValueError(
                f"Combined prompt and extracted uploads exceed safety cap ({MAX_COMBINED_PROMPT_CHARS:,} characters)."
            )
        file_blocks.append(blk)

    att_text = "\n\n".join(file_blocks)
    if prompt_text and att_text:
        combined = f"{prompt_text}\n\n{att_text}"
    elif att_text:
        combined = f"Pre-check the attached file(s) for arithmetic errors, structural risks, and concrete next steps.\n\n{att_text}"
    else:
        combined = prompt_text

    if len(combined) > MAX_COMBINED_PROMPT_CHARS:
        raise ValueError(
            f"Combined prompt and extracted uploads exceed safety cap ({MAX_COMBINED_PROMPT_CHARS:,} characters)."
        )
    return combined


def _estimate_result_cost(res) -> float:
    sub_calls = [sc for sc in (getattr(res, "sub_calls", None) or []) if isinstance(sc, dict)]
    u = getattr(res, "usage", None) or {}
    return round(
        cubit.estimate_subcall_cost_usd(
            sub_calls,
            fallback_model=str(getattr(res, "model_used", "") or ""),
            prompt_tok=int(u.get("prompt", 0) or 0),
            completion_tok=int(u.get("completion", 0) or 0) + int(u.get("thoughts", 0) or 0),
            cached_tok=int(u.get("cached", 0) or 0),
        ),
        6,
    )


def handle_audit_payload(payload: dict, api_key: str | None = None) -> dict:
    """In-memory handler for /api/audit (runs deterministic pre-checks + live Cubit neuro-symbolic pass)."""
    combined = build_combined_prompt_from_payload(payload)
    if not combined:
        raise ValueError("Provide a prompt or upload at least one file.")
    pack = str(payload.get("pack") or "enterprise")
    tier = str(payload.get("tier") or "fast").lower().strip()
    if tier not in ALLOWED_WEB_TIERS:
        raise ValueError(
            f"Unsupported web tier '{tier}'. Allowed web tiers: {', '.join(ALLOWED_WEB_TIERS)}."
        )
    req_mode = str(payload.get("mode") or "auto").lower().strip()
    eff_key = api_key if api_key is not None else cubit.get_api_key()
    mode = req_mode if req_mode in cubit.VALID_MODES else (cubit.heuristic_route(combined) or cubit.classify_with_model(eff_key, combined))
    res = cubit.run_cubit_routed(
        api_key=eff_key,
        mode=mode,
        prompt=combined,
        compact=True,
        tier=tier,
        pack=pack,
    )
    # Surface ALL checks executed during routing (both structured-table checks AND PROSE_CALC checks)
    routed_checks = getattr(res, "verifier_report_checks", None)
    if isinstance(routed_checks, list) and routed_checks:
        checks_out = routed_checks
    else:
        rep = cv.run_deterministic_verifiers(combined)
        checks_out = [{"category": c.category, "summary": c.summary, "details": c.details} for c in rep.checks]

    parsed = parse_cubit_response(res.text) if mode in ("audit", "resolve") else None
    is_compliant = bool(parsed and parsed.compliant_format)
    return {
        "mode": mode,
        "pack": pack,
        "tier_used": res.model_tier_used,
        "model_used": res.model_used,
        "latency_ms": res.latency_ms,
        "total_tokens": res.total_tokens,
        "est_cost_usd": _estimate_result_cost(res),
        "checks": checks_out,
        "answer": parsed.answer if is_compliant else res.text,
        "work": parsed.work if is_compliant else "",
        "output": res.text,
    }


def build_sample_xlsx_bytes() -> bytes:
    """Generates a realistic minimal .xlsx workbook with a title banner, row-product error, duplicate, and sum mismatch."""
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/><Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/></Types>')
        zf.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        zf.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/></Relationships>')
        zf.writestr("xl/workbook.xml", '<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheets><sheet name="Q4_AP_Export" sheetId="1" r:id="rId1" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/></sheets></workbook>')
        strings = ["ACME Corp Q4 Vendor Payout Export", "Vendor", "Qty", "Unit Cost", "Total Spend", "Apex Cloud", "Beacon Labs", "Granite Security", "Northwind IO", "Total"]
        ss_xml = '<?xml version="1.0" encoding="UTF-8"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">' + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>"
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2" t="s"><v>2</v></c><c r="C2" t="s"><v>3</v></c><c r="D2" t="s"><v>4</v></c></row>'
            '<row r="3"><c r="A3" t="s"><v>5</v></c><c r="B3"><v>20</v></c><c r="C3"><v>150</v></c><c r="D3"><v>3000</v></c></row>'
            '<row r="4"><c r="A4" t="s"><v>6</v></c><c r="B4"><v>15</v></c><c r="C4"><v>220</v></c><c r="D4"><v>2400</v></c></row>'
            '<row r="5"><c r="A5" t="s"><v>7</v></c><c r="B5"><v>10</v></c><c r="C5"><v>410</v></c><c r="D5"><v>4100</v></c></row>'
            '<row r="6"><c r="A6" t="s"><v>8</v></c><c r="B6"><v>12</v></c><c r="C6"><v>180</v></c><c r="D6"><v>2160</v></c></row>'
            '<row r="7"><c r="A7" t="s"><v>7</v></c><c r="B7"><v>10</v></c><c r="C7"><v>410</v></c><c r="D7"><v>4100</v></c></row>'
            '<row r="8"><c r="A8" t="s"><v>9</v></c><c r="B8"><v>67</v></c><c r="D8"><v>14200</v></c></row>'
            '</sheetData></worksheet>'
        )
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return buf.getvalue()


def handle_verify_payload(payload: dict) -> dict:
    """Pure in-memory handler for /api/verify (runs $0 deterministic checks with zero disk or network I/O)."""
    import time
    combined = build_combined_prompt_from_payload(payload)
    if not combined:
        raise ValueError("Provide a prompt or upload at least one file.")
    t0 = time.perf_counter()
    rep = cv.run_deterministic_verifiers(combined)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "elapsed_ms": elapsed_ms,
        "check_count": len(rep.checks),
        "checks": [{"category": c.category, "summary": c.summary, "details": c.details} for c in rep.checks],
    }


class CubitWebHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[CubitWeb] {self.address_string()} - {fmt % args}\n")

    def _send_security_headers(self) -> None:
        for k, v in SECURITY_HEADERS:
            self.send_header(k, v)

    def _send_json(self, obj: dict, status: int = HTTPStatus.OK) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_security_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError(f"Request body must be between 1 byte and {MAX_BODY_BYTES:,} bytes.")
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object.")
        return parsed

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            page = HTML_PAGE.replace("__VERSION__", html.escape(WEB_APP_VERSION)).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self._send_security_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        if self.path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_security_headers()
            self.end_headers()
            return
        if self.path == "/api/health":
            self._send_json({"ok": True, "version": WEB_APP_VERSION, "packs": cubit.list_available_packs()})
            return
        if self.path == "/api/sample.xlsx":
            xb = build_sample_xlsx_bytes()
            self.send_response(HTTPStatus.OK)
            self._send_security_headers()
            self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            self.send_header("Content-Disposition", 'attachment; filename="sample_q4_ap_ledger.xlsx"')
            self.send_header("Content-Length", str(len(xb)))
            self.end_headers()
            self.wfile.write(xb)
            return
        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def _allowed_local_hosts(self) -> set[str]:
        hosts = {"127.0.0.1", "localhost", "::1"}
        try:
            bind_host = str(self.server.server_address[0] or "").strip().lower()
            if bind_host and bind_host not in ("0.0.0.0", "::"):
                hosts.add(bind_host)
        except Exception:
            pass
        return hosts

    def _validate_post_csrf(self) -> tuple[int, str] | None:
        """
        Blocks cross-origin CSRF attacks (including CORS simple requests using Content-Type: text/plain)
        and DNS-rebinding requests against the localhost Pre-Check Desk.
        """
        content_type = str(self.headers.get("Content-Type") or "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            return (HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json.")

        allowed_hosts = self._allowed_local_hosts()
        host_hdr = str(self.headers.get("Host") or "").strip()
        if host_hdr:
            parsed_host = urllib.parse.urlparse(f"http://{host_hdr}")
            req_hostname = (parsed_host.hostname or "").lower()
            if req_hostname not in allowed_hosts:
                return (HTTPStatus.FORBIDDEN, "Forbidden: invalid Host header.")

        sec_fetch_site = str(self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
            return (HTTPStatus.FORBIDDEN, "Forbidden: cross-site request blocked.")

        origin_hdr = str(self.headers.get("Origin") or "").strip()
        if origin_hdr:
            parsed_origin = urllib.parse.urlparse(origin_hdr)
            orig_scheme = (parsed_origin.scheme or "").lower()
            orig_hostname = (parsed_origin.hostname or "").lower()
            if orig_scheme not in ("http", "https") or orig_hostname not in allowed_hosts:
                return (HTTPStatus.FORBIDDEN, "Forbidden: cross-origin request blocked.")
            if host_hdr and parsed_origin.netloc.lower() != host_hdr.lower():
                return (HTTPStatus.FORBIDDEN, "Forbidden: Origin does not match Host.")

        return None

    def do_POST(self) -> None:
        try:
            if self.path not in ("/api/verify", "/api/audit"):
                self._send_json({"error": "Unknown API endpoint"}, status=HTTPStatus.NOT_FOUND)
                return

            csrf_err = self._validate_post_csrf()
            if csrf_err is not None:
                status_code, err_msg = csrf_err
                self._send_json({"error": err_msg}, status=status_code)
                return

            if self.path == "/api/audit":
                client_ip = (self.client_address[0] if self.client_address else "local")
                if not check_audit_rate_limit(client_ip):
                    self._send_json(
                        {"error": "Rate limit exceeded on /api/audit (max 20 requests/minute)."},
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                    )
                    return

            payload = self._read_json_body()

            if self.path == "/api/verify":
                self._send_json(handle_verify_payload(payload))
                return

            self._send_json(handle_audit_payload(payload))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), CubitWebHandler)


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Cubit {WEB_APP_VERSION} Local Web App (zero dependencies).")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1 localhost only)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser tab")
    args = parser.parse_args()

    srv = create_server(args.host, args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"Cubit {WEB_APP_VERSION} Pre-Check Desk running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Cubit Pre-Check Desk.")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
