# Cubit Enterprise (`v1.0.0-alpha`)

Cubit is a zero-dependency (Python stdlib only) neuro-symbolic pre-check and decision-support utility. It pairs deterministic Python math, table, date, and contract-clause verification (`$0` offline) with structured LLM reasoning (`audit`, `resolve`, `concord`, and `matrix` modes).

## Project Structure

- `app/` — Core runtime:
  - `Cubit.py` — CLI, interactive REPL, hybrid routing, specialist pipeline, and hardened `.xlsx`/file loader
  - `cubit_verifier.py` — `$0` deterministic math, table, calendar, staffing, and contract-clause verifier
  - `cubit_output.py` — Answer-First (`===ANSWER===` / `===WORK===`) parser, format gate, and blind-judge normalizer
  - `cubit_memory.py` — Selective episodic precedent retriever
  - `cubit_web_app.py` — Local in-memory browser Pre-Check Desk (HTTP + OWASP/CSP headers + rate limiter)
  - `cubit_mcp_server.py` — Local stdio JSON-RPC 2.0 MCP server (with path sandboxing)
- `packs/` — Secular reasoning packs (`enterprise/` default, `builder/` for SMB/founders/AI-output audits)
- `eval/` — Promptfoo providers, batch runner, and enterprise/non-financial benchmark YAML suites
- `tests/` — Fully offline `unittest` suites (zero live API calls)

## Quick Start

### 1. Offline CLI Checks (Zero API Calls)
```powershell
python app/Cubit.py --help
python app/Cubit.py --budget-report
python app/Cubit.py --pack-status
```

### 2. Live CLI & Interactive REPL
Set `GEMINI_API_KEY` in your environment, then run:
```powershell
python app/Cubit.py "Audit this vendor CSV before payment release." --attach path/to/export.csv
python app/Cubit.py --chat
```

### 3. Local Web App (Pre-Check Desk)
```powershell
python app/cubit_web_app.py --port 8765
```
Open `http://127.0.0.1:8765/`. Uploaded `.xlsx`, `.csv`, `.tsv`, `.md`, `.txt`, and `.json` files stay strictly in memory and are never written to disk. Use **1. Instant Pre-Check ($0)** offline without an API key, or **2. Run Full Cubit Report** with `GEMINI_API_KEY` set.

### 4. Local MCP Server (Stdio)
```powershell
python app/cubit_mcp_server.py
```
Exposes `cubit_verify`, `cubit_verify_output`, `cubit_budget`, and `cubit_audit`. File attachments are sandboxed to `CUBIT_MCP_ALLOWED_ROOT` (defaults to the repository root) and block path traversal and hidden dotfiles.

### 5. Run Offline Automated Tests
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```
