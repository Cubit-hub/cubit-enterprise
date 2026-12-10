# Cubit Enterprise (`v1.0.0-alpha`)

[![Cubit Enterprise MCP server – quality and maintenance score on Glama](https://glama.ai/mcp/servers/Cubit-hub/cubit-enterprise/badges/score.svg)](https://glama.ai/mcp/servers/Cubit-hub/cubit-enterprise)

**Local-first, `$0` financial & operational spreadsheet pre-check desk and MCP verifier.**

Catch broken P&L or ledger totals, row-multiplication errors, duplicate invoices (while preserving credit memos), mixed currencies, and buried money-losing rows **before money moves or contracts get signed**—strictly in memory on your own machine, with zero cloud upload required for deterministic checks.

> **Honest Scope Notice:** Cubit Enterprise is automated pre-check and decision-support software. It is **not** a statutory CPA financial audit, tax opinion, or legal advice.

---

## Why Teams Use Cubit Enterprise

- **Zero-egress privacy (`$0` Instant Pre-Checks):** Drag and drop `.xlsx`, `.csv`, `.tsv`, or Markdown tables into the local browser desk (`127.0.0.1`). Files stay strictly in RAM, never touch disk, and require **no API key** for deterministic Python verification.
- **Real accounting math (not fragile LLM guessing):**
  - Section-aware P&L / Balance Sheet totals (`Total Revenue`, `Total COGS`, `Gross Profit`)
  - Row multiplication (`Qty × Unit Price` vs. stated line total) + cascading corrected grand totals
  - Potential duplicate line items with credit-memo / refund preservation
  - Mixed-currency column protection (`$` vs. `€` vs. `£` separate subtotals)
  - Buried negative-margin / underwater rows (`COGS > Sales` or `Unit Cost > Selling Price`)
  - Weighted-average & Simpson's Paradox detection, percentage-share sum checks, and same-period cross-table reconciliation
- **Low-cost AI audits (~1¢–2¢ per document):** When you optionally supply a `GEMINI_API_KEY`, Cubit anchors fast LLM reasoning with deterministic table checks and entity-bound prose math (`LLM extract -> safe AST compute -> synthesis`).
- **Native MCP Server for AI Agents:** Plug `cubit-tools` directly into **Antigravity**, **Claude Desktop**, or **Cursor** so your coding/research agent gets exact Python spreadsheet math instead of token-level arithmetic drift.

---

## 60-Second Quick Start

### Option 1: Local Web Pre-Check Desk (Easiest — `$0`, No API Key Needed)

**Windows (PowerShell one-command launcher):**
```powershell
.\start_web_desk.ps1
```
*(Automatically creates `.venv`, installs `openpyxl` and `pypdf` if missing, and opens `http://127.0.0.1:8765/`.)*

**macOS / Linux (or manual Windows):**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app/cubit_web_app.py --port 8765
```
Open `http://127.0.0.1:8765/`, click **Pre-Check Vendor CSV** or drag-and-drop any `.xlsx`/`.csv`, and click **1. Instant Table Pre-Check ($0)**.

To also run **2. Run Full Cubit Report**, set `GEMINI_API_KEY` in your shell before starting the app.

---

### Option 2: Connect as an MCP Server (Antigravity / Claude Desktop / Cursor)

Copy the configuration from [mcp_config.example.json](mcp_config.example.json) into your MCP host settings and replace `/path/to/cubit-enterprise` and `/path/to/your/documents`:

```json
{
  "mcpServers": {
    "cubit-tools": {
      "command": "/path/to/cubit-enterprise/.venv/Scripts/python.exe",
      "args": ["/path/to/cubit-enterprise/app/cubit_mcp_server.py"],
      "env": {
        "CUBIT_MCP_ALLOWED_ROOT": "/path/to/your/documents"
      }
    }
  }
}
```
*(On macOS/Linux, use `.venv/bin/python` for `command`.)*

**Exposed MCP tools:**
- `cubit_verify` — `$0` deterministic structured-table verification on inline text or sandboxed local files
- `cubit_verify_output` — `$0` post-generation audit checking whether a draft answer preserved verified table figures
- `cubit_budget` — `$0` offline complexity and token-budget estimator
- `cubit_audit` — Live Cubit decision-support pass (uses `GEMINI_API_KEY`, default `tier="fast"`)

---

### Option 3: CLI & Interactive REPL

```powershell
# $0 offline checks
.venv\Scripts\python.exe app/Cubit.py --help
.venv\Scripts\python.exe app/Cubit.py --budget-report
.venv\Scripts\python.exe app/Cubit.py --pack-status

# Live CLI audit (requires GEMINI_API_KEY; attachments sandboxed to CUBIT_ALLOWED_ROOT or repo root)
.venv\Scripts\python.exe app/Cubit.py "Pre-check this Q4 vendor export." --attach path/to/export.xlsx
.venv\Scripts\python.exe app/Cubit.py --chat
```

---

## Security & Privacy Architecture

- **Local-only binding & CSRF protection:** Web desk binds to `127.0.0.1` by default, enforces OWASP/CSP headers, requires `Content-Type: application/json` + same-origin `Origin`/`Host` validation on `POST`, rate-limits `/api/audit`, and blocks hidden high-spend tiers.
- **Hardened Excel & PDF ingestion:** Pre-parse ZIP-bomb streaming caps and encoding-aware (UTF-8 / UTF-16 / UTF-32) XXE (`<!DOCTYPE` / `<!ENTITY`) inspection across *every* archive member before `openpyxl` opens the workbook; page and extracted-character caps on `pypdf`.
- **Path sandboxing everywhere:** CLI `--attach` / `--note`, REPL `/attach`, and MCP file tools resolve paths against an allowlisted root (`Path.is_relative_to`), block `..` traversal, block dotfiles/secrets (`.env`, `.gemini_key`, `.git/`), and check file sizes *before* reading into RAM.

---

## Project Layout

- `app/` — Core pure-Python runtime (`Cubit.py`, `cubit_ingestion.py`, `cubit_verifier.py`, `cubit_prose_math.py`, `cubit_output.py`, `cubit_memory.py`, `cubit_web_app.py`, `cubit_mcp_server.py`)
- `packs/` — Secular reasoning packs (`enterprise/` default for finance/ops, `builder/` for SMB/founders/AI-output audits)
- `docs/` — Pilot user onboarding guide ([docs/PILOT_GUIDE.md](docs/PILOT_GUIDE.md))
- `eval/` — Promptfoo providers, batch runner, and budget-capped real-world field-test harness (`eval/run_field_test.py`)
- `tests/` — Fully offline `$0` `unittest` suite

## Offline Verification (`$0`)

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```
