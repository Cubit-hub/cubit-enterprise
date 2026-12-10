# Cubit Enterprise — Real-World Field-Test Drop Folder

Place real (or anonymized) business documents in this folder to evaluate Cubit Enterprise
before commercial release. Everything dropped here (except this `README.md`) is ignored by
Git so private financial exports, invoices, and memos are never committed.

## Supported File Formats
- Excel workbooks: `.xlsx`
- Spreadsheets: `.csv`, `.tsv`
- PDFs: `.pdf`
- Memos / contracts / notes: `.md`, `.txt`

*(Dotfiles like `.env` and this `README.md` are automatically skipped.)*

## 1. Zero-Cost Pre-Flight (`$0.00` — Always Run First)
Inspects every file locally, runs deterministic structured-table checks, checks whether
entity-bound prose math will trigger, surfaces parser warnings, and estimates worst-case
live API cost without making any API calls:

```powershell
.venv\Scripts\python.exe eval/run_field_test.py --dry-run
```

## 2. Budget-Capped Live Field Test (Requires `GEMINI_API_KEY` + Explicit Spend Cap)
Runs Arm A (Cubit Fast + Verifier + Prose Math) vs. Arm B (Frontier Text-Only Baseline —
No Code Execution), graded blind by a Frontier judge, with a hard USD circuit breaker
(default `$1.50`):

```powershell
.venv\Scripts\python.exe eval/run_field_test.py --live --max-budget-usd 1.50
```

Timestamped Markdown and JSON reports are written to `field_test_reports/` (also Git-ignored).
