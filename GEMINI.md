@'
# GEMINI.md — Cubit Enterprise Workspace Rules

## 1. Project Identity & Hard Boundaries
- **Purpose:** `cubit-enterprise` is a secular B2B decision-support and financial/operational pre-check utility.
- **Strict Separation:** This repo is permanently decoupled from any personal Obsidian vault. Never reference, import, or re-introduce personal vault paths, esoteric/cosmology terms, `scholar` mode, or internal `P`/`G`/`Pr` citation numbering.
- **Honest Claims:** Frame all outputs as automated pre-check and decision-support software—never as statutory CPA audits, legal advice, or "100% ground truth."

## 2. Plain-English Collaboration Protocol
The project owner manages scope, architecture, and risk in plain English and does not audit Python line-by-line.
- **Plan Before Editing:** Before modifying any code, inspect the live files on disk and present a short, plain-English plan listing: (1) exact files to create/edit, (2) what will change and why, and (3) how it will be verified. Wait for explicit approval.
- **Strict Ticket Scope:** Edit ONLY the files required for the active ticket. Do not perform unrequested refactors, add speculative UI features, or "clean up" unrelated modules. If you spot a separate bug, note it in your summary as a future ticket instead of editing out of scope.
- **Mandatory Closing Summary:** End every completed task with a **Plain-English Summary** stating: (a) exact files touched, (b) exact pass/fail counts from terminal test runs, (c) confirmation of `$0` live API spend (unless explicitly authorized), and (d) any remaining risks or limitations.

## 3. Architecture Guardrails
- **Structured Data vs. Prose:** Run deterministic Python checks only on typed, structured data (spreadsheets and parsed tables) using real parsers that preserve formatting, dates, currencies, and sheet mappings—never brittle custom XML/regex hacks.
- **No Prose Regex Treadmill:** Do not add unscoped, document-wide English regular expressions to parse unstructured memos or contracts, and never force the LLM to obey an unverified regex match over contextual reading. For quantitative claims in prose, use **LLM entity extraction -> sandboxed Python calculation -> synthesis**.
- **Single Source of Truth:** Maintain one shared version constant across all modules (`app/`, web app, MCP server). Keep modules focused and readable rather than growing monoliths.

## 4. Security, Privacy & Repo Hygiene
- **XSS Prevention:** Never interpolate dynamic strings (filenames, API responses, check summaries, rendered Markdown) into `innerHTML`. Use `document.createElement(...)`, `textContent`, and explicit HTML escaping.
- **Path Sandboxing:** Every file-attachment entry point (MCP, web, CLI) must resolve paths against an allowlisted root using `Path.is_relative_to(...)`, reject path traversal (`..`), and block dotfiles/secret files (`.env`, `.gemini_key`, `.git/`).
- **Resource & Error Safety:** Enforce upload and archive-decompression size caps to prevent memory exhaustion. Return HTTP `400` strictly for invalid client input and HTTP `500` for unexpected server exceptions—never disguise crashes as user errors.
- **Git Discipline:** Use Git commits for history. Never create manual `*_archive.py` or `(1)` copies, never commit `__pycache__/` or `*.pyc` files, never commit secrets (`.env`, `.gemini_key`), and never hardcode user-specific machine paths in code or docstrings.

## 5. Mandatory Automated Verification
- **No Unproven Claims:** Never declare a bug fixed or feature working by inspection alone. Run the automated test suite in the terminal and paste the actual pass/fail output.
- **Regression Coverage:** Every bug fix or security patch must include a dedicated automated test that fails without the fix and passes with it.
- **Zero-Cost Default:** Default all verification to `$0` offline tests (mocked API boundaries). Never make live Gemini API calls unless the owner explicitly approves the test and its estimated cost beforehand.

## 6. Zero Benchmark Theater
- **No Teaching to the Test:** Never author evaluation prompts using exact trigger phrasing engineered to match internal rules, and never add rules solely to pass a synthetic suite.
- **Honest Baselines & Judges:** Clearly label synthetic unit/fuzz suites as *regression tests*, not real-world accuracy. Any commercial accuracy benchmark must test uncurated real-world files, compare against tool-using baselines (not tool-less text models), and use a frontier-grade judge model.
'@ | Set-Content -Path "GEMINI.md" -Encoding UTF8

git add GEMINI.md
git commit -m "Add workspace rules (GEMINI.md)"
git status