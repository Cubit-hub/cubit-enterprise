"""
Cubit v1.0.0-alpha Local MCP Server (Zero-Dependency Python Stdlib, JSON-RPC 2.0 over Stdio).

Exposes Cubit's deterministic verifier engine and reasoning CLI as native Model Context
Protocol (MCP) tools for Antigravity, Claude Desktop, Cursor, or any MCP-compatible host:
  - `cubit_verify`:        $0 deterministic verification on structured tables (Excel .xlsx, CSV, TSV, Markdown tables)
  - `cubit_verify_output`: $0 post-generation audit checking if a draft output preserved verified structured-table figures
  - `cubit_budget`:        $0 offline complexity score, routing prediction, and token budget estimator
  - `cubit_audit`:         Live Cubit reasoning pass (uses GEMINI_API_KEY; default tier='fast', pack='enterprise')

Usage:
  python app/cubit_mcp_server.py
"""

import json
import os
import pathlib
import sys
import traceback

APP_DIR = pathlib.Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import Cubit as cubit
import cubit_verifier as cv

SERVER_INFO = {
    "name": "cubit-tools",
    "version": getattr(cubit, "CUBIT_VERSION", "v1.0.0-alpha"),
}
PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "cubit_verify",
        "description": (
            "Zero-cost ($0) deterministic Python verification on structured tables (Excel .xlsx, CSV, TSV, and Markdown tables): "
            "column sums, row products, potential duplicate line items, mixed currencies, negative margins, share percentages, "
            "weighted averages, Simpson's Paradox, and cross-table totals."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Inline prompt, memo, or tabular text to verify.",
                },
                "attach_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of local file paths (.csv, .tsv, .xlsx, .pdf, .md, .txt, .json) to attach and verify.",
                },
            },
        },
    },
    {
        "name": "cubit_verify_output",
        "description": (
            "Zero-cost ($0) closed-loop post-generation audit: checks whether a draft response preserved every "
            "verified structured-table figure detected in the source prompt/document."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_text": {"type": "string", "description": "Original prompt or document text."},
                "draft_output": {"type": "string", "description": "Draft answer or memo to check for dropped/contradicted numbers."},
            },
            "required": ["source_text", "draft_output"],
        },
    },
    {
        "name": "cubit_budget",
        "description": (
            "Zero-cost ($0) offline estimator returning predicted mode, complexity score, recommended tier "
            "(fast vs. specialist_flash), and estimated system/prompt token budget."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Prompt text to inspect."},
                "mode": {"type": "string", "description": "Optional mode override (audit|resolve|concord|matrix)."},
                "pack": {"type": "string", "description": "Principle pack name (enterprise|builder). Default: enterprise."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "cubit_audit",
        "description": (
            "Runs a live Cubit neuro-symbolic reasoning pass (uses GEMINI_API_KEY) on inline text and/or attached local files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Decision or audit question."},
                "attach_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional local files (.csv, .tsv, .xlsx, .pdf, .md, .txt, .json) to attach.",
                },
                "mode": {"type": "string", "description": "Optional mode (auto|audit|resolve|concord|matrix). Default: auto."},
                "tier": {"type": "string", "description": "Execution tier (fast|hybrid|specialist|frontier). Default: fast."},
                "pack": {"type": "string", "description": "Principle pack (enterprise|builder). Default: enterprise."},
            },
            "required": ["prompt"],
        },
    },
]


def _get_allowed_root() -> pathlib.Path:
    """Returns the resolved allowlisted root directory for MCP file attachments."""
    env_root = os.environ.get("CUBIT_MCP_ALLOWED_ROOT", "").strip()
    if env_root:
        return pathlib.Path(env_root).resolve()
    return cubit.PROJECT_ROOT.resolve()


def _validate_attach_paths(attach_files: list[str] | None) -> list[str]:
    """
    Resolves and validates every path in attach_files against the allowlisted root.
    Rejects path traversal / paths outside the allowed root and any dotfile / hidden segment.
    """
    if not attach_files:
        return []
    if not isinstance(attach_files, list):
        raise ValueError("'attach_files' must be a list of file paths.")

    allowed_root = _get_allowed_root()
    validated: list[str] = []
    for raw_p in attach_files:
        p_str = str(raw_p or "").strip().strip('"').strip("'")
        if not p_str:
            continue
        if "\x00" in p_str:
            raise PermissionError(f"Access denied: invalid path containing NUL byte ('{p_str}').")

        p = pathlib.Path(p_str)
        resolved = p.resolve() if p.is_absolute() else (allowed_root / p).resolve()

        if not resolved.is_relative_to(allowed_root):
            raise PermissionError(
                f"Access denied: attached file '{p_str}' is outside allowed root ({allowed_root})."
            )

        rel = resolved.relative_to(allowed_root)
        if not rel.parts:
            raise PermissionError(
                f"Access denied: attached path '{p_str}' must point to a file inside the allowed root."
            )

        raw_hidden = [part for part in p.parts if part not in (".", "..") and part.startswith(".")]
        if any(part.startswith(".") for part in rel.parts) or raw_hidden:
            raise PermissionError(
                f"Access denied: hidden or dotfile paths are blocked ('{p_str}')."
            )

        validated.append(str(resolved))
    return validated


def _combine_text_and_files(text: str, attach_files: list[str] | None) -> str:
    parts: list[str] = []
    if (text or "").strip():
        parts.append(text.strip())
    if attach_files:
        safe_paths = _validate_attach_paths(attach_files)
        if safe_paths:
            att_blk = cubit.load_attached_files(safe_paths)
            if att_blk:
                parts.append(att_blk)
    return "\n\n".join(parts)


def dispatch_tool(name: str, arguments: dict | None) -> dict:
    args = arguments or {}
    if name == "cubit_verify":
        try:
            combined = _combine_text_and_files(str(args.get("text") or ""), args.get("attach_files"))
        except (PermissionError, ValueError) as exc:
            return {"error": str(exc)}
        if not combined:
            return {"error": "Provide 'text' or at least one file in 'attach_files'."}
        rep = cv.run_deterministic_verifiers(combined)
        return {
            "check_count": len(rep.checks),
            "categories": [c.category for c in rep.checks],
            "formatted_block": rep.format_prompt_block(),
            "checks": [
                {"category": c.category, "summary": c.summary, "details": c.details}
                for c in rep.checks
            ],
        }

    if name == "cubit_verify_output":
        src = str(args.get("source_text") or "")
        draft = str(args.get("draft_output") or "")
        rep = cv.run_deterministic_verifiers(src)
        issues = cv.verify_output_against_checks(draft, rep)
        return {
            "compliant": len(issues) == 0,
            "source_check_count": len(rep.checks),
            "issue_count": len(issues),
            "issues": issues,
        }

    if name == "cubit_budget":
        prompt = str(args.get("prompt") or "")
        pack = str(args.get("pack") or "enterprise")
        mode = str(args.get("mode") or "").lower().strip()
        if mode not in cubit.VALID_MODES:
            mode = cubit.heuristic_route(prompt) or "audit"
        budget = cubit.estimate_prompt_budget(mode=mode, prompt=prompt, compact=True, pack=pack)
        t2 = cubit.count_matched_tier2_for_prompt(prompt, mode=mode, pack=pack)
        cx = cubit.score_prompt_complexity(prompt, mode, t2)
        return {
            "mode": mode,
            "pack": pack,
            "complexity": cx,
            "recommended_tier": "specialist_flash" if cx >= cubit.COMPLEXITY_DEEP_THRESHOLD else "fast",
            "budget": budget,
        }

    if name == "cubit_audit":
        try:
            combined = _combine_text_and_files(str(args.get("prompt") or ""), args.get("attach_files"))
        except (PermissionError, ValueError) as exc:
            return {"error": str(exc)}
        if not combined:
            return {"error": "Provide 'prompt' or 'attach_files'."}
        pack = str(args.get("pack") or "enterprise")
        tier = str(args.get("tier") or "fast").lower().strip()
        req_mode = str(args.get("mode") or "auto").lower().strip()
        api_key = cubit.get_api_key()
        if req_mode in cubit.VALID_MODES:
            mode = req_mode
        else:
            mode = cubit.heuristic_route(combined) or cubit.classify_with_model(api_key, combined)
        res = cubit.run_cubit_routed(
            api_key=api_key,
            mode=mode,
            prompt=combined,
            compact=True,
            tier=tier,
            pack=pack,
        )
        return {
            "mode": mode,
            "pack": pack,
            "tier_used": res.model_tier_used,
            "model_used": res.model_used,
            "latency_ms": res.latency_ms,
            "total_tokens": res.total_tokens,
            "verifier_checks": res.verifier_checks,
            "compliance_issues": res.compliance_issues,
            "output": res.text,
        }

    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc_message(msg: dict) -> dict | None:
    """Processes a single MCP JSON-RPC 2.0 request and returns a response dict (or None for notifications)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if msg_id is None and method in ("notifications/initialized", "notifications/cancelled"):
        return None

    try:
        if method == "initialize":
            client_ver = params.get("protocolVersion") or PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": client_ver,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            t_name = str(params.get("name") or "")
            t_args = params.get("arguments") or {}
            payload = dispatch_tool(t_name, t_args)
            is_err = isinstance(payload, dict) and "error" in payload and len(payload) == 1
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
                    "isError": is_err,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32000, "message": f"{type(exc).__name__}: {exc}"},
        }


def _read_next_message(stream) -> dict | None:
    """Reads either newline-delimited JSON-RPC (MCP stdio spec) or Content-Length framed messages."""
    while True:
        line = stream.readline()
        if not line:
            return None
        s = line.strip()
        if not s:
            continue
        if s.lower().startswith("content-length:"):
            try:
                length = int(s.split(":", 1)[1].strip())
            except ValueError:
                continue
            while True:
                hdr = stream.readline()
                if not hdr or not hdr.strip():
                    break
            body = stream.read(length)
            if not body:
                return None
            return json.loads(body)
        return json.loads(s)


def serve_stdio() -> int:
    """Main stdio loop: reads JSON-RPC messages from stdin, writes newline-delimited JSON responses to stdout."""
    for _ in iter(int, 1):
        try:
            msg = _read_next_message(sys.stdin)
            if msg is None:
                break
            resp = handle_jsonrpc_message(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
        except Exception:
            traceback.print_exc(file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(serve_stdio())
