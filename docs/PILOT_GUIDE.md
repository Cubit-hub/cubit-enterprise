# Cubit Enterprise — 5-User Beta Pilot Guide (`v1.0.0-alpha`)

Welcome to the private beta pilot for **Cubit Enterprise**—a local-first, `$0` financial & operational spreadsheet pre-check desk and MCP verifier.

> **Important Scope Reminder:** Cubit Enterprise is automated pre-check and decision-support software, **not** a statutory CPA audit, tax opinion, or legal advice. Always verify flagged items against source accounting records before releasing payments or signing agreements.

---

## 1. 3-Minute Self-Guided Pilot Walkthrough (`$0`, No API Key Needed)

1. **Launch the Local Web Pre-Check Desk:**
   - **Windows:** Run `.\start_web_desk.ps1` from this folder (auto-sets up `.venv` and opens `http://127.0.0.1:8765/`).
   - **macOS / Linux:** Run `python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt && .venv/bin/python app/cubit_web_app.py`.
2. **Test the built-in sample (30 seconds):**
   - Click **Pre-Check Vendor CSV** -> click **1. Instant Table Pre-Check ($0)**.
   - Confirm Cubit flags the broken sum, row multiplication error, and potential duplicate line item instantly in memory.
3. **Test 1–2 of your own real files (2 minutes):**
   - Drag and drop a real (or anonymized) `.xlsx` or `.csv` file:
     - Best fits: **AP / vendor payout exports, P&Ls / Balance Sheets, monthly budgets, SKU pricing/COGS catalogs, or multi-currency spend sheets**.
   - Click **1. Instant Table Pre-Check ($0)**. Your file never leaves your laptop or touches disk.
   - *(Optional)* If you set `GEMINI_API_KEY`, click **2. Run Full Cubit Report** (~1¢–2¢ on Flash Fast) to test entity-bound prose math and full executive recommendations.

*(Developers / AI power users: you can also connect `cubit-tools` to Antigravity, Claude Desktop, or Cursor using [mcp_config.example.json](../mcp_config.example.json) and ask your assistant to call `cubit_verify` on a local spreadsheet.)*

---

## 2. Four Quick Pilot Feedback Questions

After testing 1–2 real spreadsheets or memos, please reply with quick, blunt answers (2 minutes):

1. **Did Cubit catch a real mistake, hidden loss, or duplicate you wanted flagged?** *(Or if the file was clean, did it stay quiet with zero false alarms?)*
2. **Did anything break, look confusing, or raise a false alarm on your real layout?** *(Sheet layout description helps enormously—no need to share confidential numbers.)*
3. **Which interface would you actually use weekly?** *(Local Web Desk, MCP inside Claude/Cursor/Antigravity, or CLI?)*
4. **What single missing capability would make this an easy "must-have" for your workflow?** *(e.g., PDF invoice table extraction, batch folder checks, QuickBooks/Xero templates, exportable client PDF reports?)*

---

## 3. Privacy Promise During Beta

- All `$0` Instant Pre-Checks run **100% locally in memory** on `127.0.0.1`—zero files written to disk, zero telemetry, zero external network calls.
- Optional live AI reports (`2. Run Full Cubit Report`) call Google Gemini strictly using your own `GEMINI_API_KEY`.
