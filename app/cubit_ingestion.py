"""
Cubit Enterprise modular file ingestion engine (Excel .xlsx, PDF .pdf, CSV/TSV, Markdown, TXT, JSON).

Uses pure-Python parsers (`openpyxl` for Excel workbooks, `pypdf` for PDF documents)
with pre-parse ZIP-bomb / XXE (DTD/ENTITY) security guards, explicit truncation and
uncached-formula warnings, and clean encrypted/scanned PDF handling.
"""

import csv
import datetime
import io
import os
import pathlib
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib

try:
    from cubit_output import OUTPUT_VERSION as INGESTION_VERSION
except ImportError:
    INGESTION_VERSION = "v1.0.0-alpha"

DEFAULT_MAX_ROWS_PER_SHEET = 2000
MAX_ZIP_ENTRIES = 200
MAX_UNCOMPRESSED_TOTAL = 20 * 1024 * 1024  # 20 MB uncompressed archive cap
MAX_XML_MEMBER_BYTES = 10 * 1024 * 1024    # 10 MB per archive member
MAX_SHEETS = 20

DEFAULT_XLSX_MAX_BYTES = 10 * 1024 * 1024  # 10 MB raw .xlsx cap
DEFAULT_PDF_MAX_BYTES = 10 * 1024 * 1024   # 10 MB raw .pdf cap
DEFAULT_PDF_MAX_PAGES = 50
DEFAULT_PDF_MAX_CHARS = 500_000            # 500k extracted character cap (prevents FlateDecode text bombs)
MIN_PDF_SELECTABLE_CHARS = 5


class InvalidFileInputError(ValueError, RuntimeError):
    """
    Raised when a user-supplied file (.xlsx, .pdf, CSV/text) is malformed, unsafe
    (XXE/ZIP-bomb), or exceeds size/resource caps.

    Inherits from both ValueError (so HTTP/MCP boundaries map it cleanly to HTTP 400 /
    client error) and RuntimeError (preserving backwards compatibility with callers).
    """


def get_allowed_root(
    default_root: pathlib.Path | None = None,
    env_var: str = "CUBIT_ALLOWED_ROOT",
) -> pathlib.Path:
    """Returns the resolved allowlisted root directory for local file attachments."""
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return pathlib.Path(env_val).resolve()
    if env_var != "CUBIT_ALLOWED_ROOT":
        fallback_val = os.environ.get("CUBIT_ALLOWED_ROOT", "").strip()
        if fallback_val:
            return pathlib.Path(fallback_val).resolve()
    if default_root is not None:
        return pathlib.Path(default_root).resolve()
    return pathlib.Path.cwd().resolve()


def validate_sandboxed_path(raw_path: str, allowed_root: pathlib.Path) -> pathlib.Path:
    """
    Resolves and validates a local file path against `allowed_root` using `Path.is_relative_to`.
    Rejects NUL bytes, path traversal (`..`), paths outside `allowed_root`, and any dotfile /
    hidden directory segment (e.g., `.env`, `.gemini_key`, `.git/`).
    """
    p_str = str(raw_path or "").strip().strip('"').strip("'")
    if not p_str:
        raise ValueError("File path cannot be empty.")
    if "\x00" in p_str:
        raise PermissionError(f"Access denied: invalid path containing NUL byte ('{p_str}').")

    root = pathlib.Path(allowed_root).resolve()
    p = pathlib.Path(p_str)
    resolved = p.resolve() if p.is_absolute() else (root / p).resolve()

    if not resolved.is_relative_to(root):
        raise PermissionError(
            f"Access denied: attached file '{p_str}' is outside allowed root."
        )

    if ".." in p.parts:
        raise PermissionError(
            f"Access denied: path traversal ('..') is blocked ('{p_str}')."
        )

    rel = resolved.relative_to(root)
    if not rel.parts:
        raise PermissionError(
            f"Access denied: attached path '{p_str}' must point to a file inside the allowed root."
        )

    raw_hidden = [part for part in p.parts if part not in (".", "..") and part.startswith(".")]
    if any(part.startswith(".") for part in rel.parts) or raw_hidden:
        raise PermissionError(
            f"Access denied: hidden or dotfile paths are blocked ('{p_str}')."
        )

    return resolved


def _contains_unsafe_dtd_or_entity(data: bytes) -> bool:
    """
    Encoding-aware DTD/ENTITY detector blocking ASCII, UTF-8, UTF-16LE/BE, and UTF-32LE/BE
    XXE/Billion-Laughs payloads (with or without BOM).
    """
    if not data:
        return False
    low = data.lower()
    if b"<!doctype" in low or b"<!entity" in low:
        return True
    if b"\x00" in data:
        # Stripping NUL bytes collapses UTF-16LE/BE and UTF-32LE/BE ASCII markup tokens cleanly
        compact = data.replace(b"\x00", b"").lower()
        if b"<!doctype" in compact or b"<!entity" in compact:
            return True
    # Explicit BOM-guided UTF-16/UTF-32 fallback decode for defense-in-depth
    for bom, enc in (
        (b"\xff\xfe\x00\x00", "utf-32"),
        (b"\x00\x00\xfe\xff", "utf-32"),
        (b"\xff\xfe", "utf-16"),
        (b"\xfe\xff", "utf-16"),
    ):
        if data.startswith(bom):
            try:
                decoded = data.decode(enc, errors="ignore").lower()
                if "<!doctype" in decoded or "<!entity" in decoded:
                    return True
            except UnicodeError:
                pass
            break
    return False

_CURRENCY_SYMBOLS = ("$", "€", "£", "¥")
_LOCALE_CURRENCY_RE = re.compile(r"\[\$([$€£¥])(?:-[0-9A-Fa-f]+)?\]")
_BRACKET_TAG_RE = re.compile(r"\[[^\]]*\]")
_QUOTED_TEXT_RE = re.compile(r'"([^"]*)"')
_DECIMAL_SPEC_RE = re.compile(r"\.([0#?]+)")

# Fast byte-level XML scan for uncached formula cells (supports default & namespaced OOXML like <x:c><x:f>)
_CELL_XML_RE = re.compile(rb"<(?:[A-Za-z0-9_]+:)?c\b[^>]*>.*?</(?:[A-Za-z0-9_]+:)?c>", flags=re.DOTALL)
_FORMULA_TAG_RE = re.compile(rb"<(?:[A-Za-z0-9_]+:)?f(?:\s|>|/)")
_NONEMPTY_VAL_TAG_RE = re.compile(rb"<(?:[A-Za-z0-9_]+:)?v(?:\s[^>]*)?>\s*[^<\s][^<]*</(?:[A-Za-z0-9_]+:)?v>")


def _xlsx_col_ref_to_idx(ref: str) -> int:
    """Converts Excel cell ref like 'C12' or 'AA4' to 0-based column index."""
    col_str = "".join(ch for ch in (ref or "") if ch.isalpha()).upper()
    idx = 0
    for ch in col_str:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _safe_parse_xml_bytes(xml_bytes: bytes, label: str = "xml", max_bytes: int = MAX_XML_MEMBER_BYTES):
    """Safely parses XML bytes after blocking oversized payloads and DTD/ENTITY (XXE/Billion-Laughs) constructs."""
    if len(xml_bytes) > max_bytes:
        raise InvalidFileInputError(f"XML payload '{label}' exceeds safety size cap ({max_bytes:,} bytes).")
    if _contains_unsafe_dtd_or_entity(xml_bytes):
        raise InvalidFileInputError(f"Blocked unsafe DTD/ENTITY declaration inside '{label}'.")
    return ET.fromstring(xml_bytes)


def _preflight_xlsx_archive(raw_bytes: bytes, filename: str) -> dict:
    """
    Runs ZIP-bomb and encoding-aware DTD/ENTITY (XXE) checks across EVERY archive member
    (regardless of file extension, defeating `.rels` target indirection like `.dat` and UTF-16 XML)
    BEFORE passing bytes to openpyxl.
    In the same single pass over worksheet XML bytes, detects formula cells that lack cached <v> values
    so openpyxl never has to read large sheets twice.
    """
    if not raw_bytes:
        raise InvalidFileInputError(f"Invalid .xlsx workbook (empty file): {filename}")
    if len(raw_bytes) > DEFAULT_XLSX_MAX_BYTES:
        raise InvalidFileInputError(
            f"Excel file exceeds size cap ({DEFAULT_XLSX_MAX_BYTES:,} bytes): {filename}"
        )
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except (zipfile.BadZipFile, zipfile.LargeZipFile, ValueError) as exc:
        raise InvalidFileInputError(f"Invalid .xlsx workbook: {filename}") from exc

    uncached_formula_count = 0
    worksheet_count = 0

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise InvalidFileInputError(
                f"Blocked suspicious .xlsx archive ({len(infos)} entries > {MAX_ZIP_ENTRIES}): {filename}"
            )

        declared_uncompressed = sum(max(0, int(getattr(i, "file_size", 0) or 0)) for i in infos)
        if declared_uncompressed > MAX_UNCOMPRESSED_TOTAL:
            raise InvalidFileInputError(
                f"Blocked oversized/ZIP-bomb .xlsx archive ({declared_uncompressed:,} uncompressed bytes > {MAX_UNCOMPRESSED_TOTAL:,}): {filename}"
            )

        actual_total_read = 0
        for info in infos:
            if info.is_dir():
                continue
            name = info.filename
            low_name = name.lower()

            if low_name.startswith("xl/worksheets/") and low_name.endswith(".xml"):
                worksheet_count += 1

            try:
                with zf.open(info, "r") as member_stream:
                    chunks: list[bytes] = []
                    member_read = 0
                    while True:
                        chunk = member_stream.read(65536)
                        if not chunk:
                            break
                        member_read += len(chunk)
                        actual_total_read += len(chunk)
                        if member_read > MAX_XML_MEMBER_BYTES:
                            raise InvalidFileInputError(
                                f"Archive member '{filename}:{name}' exceeds safety size cap ({MAX_XML_MEMBER_BYTES:,} bytes)."
                            )
                        if actual_total_read > MAX_UNCOMPRESSED_TOTAL:
                            raise InvalidFileInputError(
                                f"Blocked oversized/ZIP-bomb .xlsx archive ({actual_total_read:,} uncompressed bytes > {MAX_UNCOMPRESSED_TOTAL:,}): {filename}"
                            )
                        chunks.append(chunk)
                    member_bytes = b"".join(chunks)
            except InvalidFileInputError:
                raise
            except (zipfile.BadZipFile, zlib.error, RuntimeError, ValueError, EOFError) as exc:
                raise InvalidFileInputError(
                    f"Corrupt or unreadable member '{name}' inside .xlsx workbook '{filename}': {exc}"
                ) from exc

            # Scan EVERY archive member (not just .xml/.rels) so .rels targets like .dat cannot bypass XXE checks
            if _contains_unsafe_dtd_or_entity(member_bytes):
                raise InvalidFileInputError(
                    f"Blocked unsafe DTD/ENTITY declaration inside '{filename}:{name}'."
                )

            if low_name.startswith("xl/worksheets/") and low_name.endswith(".xml") and (b"<f" in member_bytes or b":f" in member_bytes):
                for cell_m in _CELL_XML_RE.finditer(member_bytes):
                    cell_xml = cell_m.group(0)
                    if _FORMULA_TAG_RE.search(cell_xml) and not _NONEMPTY_VAL_TAG_RE.search(cell_xml):
                        uncached_formula_count += 1

    if worksheet_count == 0:
        raise InvalidFileInputError(f"No worksheets found inside .xlsx workbook: {filename}")

    return {
        "worksheet_count": worksheet_count,
        "has_uncached_formulas": uncached_formula_count > 0,
        "uncached_formula_count": uncached_formula_count,
    }


def _split_excel_format_sections(number_format: str) -> list[str]:
    """Splits an Excel number_format string on unquoted semicolons."""
    sections: list[str] = []
    cur: list[str] = []
    in_quotes = False
    escaped = False
    for ch in number_format:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\":
            cur.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_quotes = not in_quotes
            cur.append(ch)
            continue
        if ch == ";" and not in_quotes:
            sections.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    sections.append("".join(cur))
    return sections


def _extract_currency_symbol(fmt_section: str) -> str:
    """Extracts a supported currency symbol ($, €, £, ¥) from an Excel number_format section."""
    loc_m = _LOCALE_CURRENCY_RE.search(fmt_section)
    if loc_m:
        return loc_m.group(1)

    for q_m in _QUOTED_TEXT_RE.finditer(fmt_section):
        quoted = q_m.group(1)
        for sym in _CURRENCY_SYMBOLS:
            if sym in quoted:
                return sym

    stripped = _BRACKET_TAG_RE.sub("", _QUOTED_TEXT_RE.sub("", fmt_section))
    for sym in _CURRENCY_SYMBOLS:
        if sym in stripped:
            return sym
    return ""


def _clean_number_str(val: float) -> str:
    """Formats a plain float/int cleanly without binary floating-point noise."""
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    rv = round(val, 6)
    if abs(val - rv) < 1e-9:
        return f"{rv:.6f}".rstrip("0").rstrip(".")
    return f"{val:.10g}"


def _format_excel_cell(value, number_format: str | None = None) -> str:
    """
    Formats an openpyxl cell value using its Python runtime type and Excel number_format.
      - datetime / date -> ISO YYYY-MM-DD (never 5-digit Excel serial numbers)
      - bool            -> TRUE / FALSE
      - % format        -> human-readable percentage (e.g. 0.185 -> 18.5%)
      - currency format -> preserves currency symbol ($, €, £, ¥) and decimal precision
      - plain numbers   -> clean decimal/integer string without float noise
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, datetime.datetime):
        return value.date().isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, datetime.time):
        return value.isoformat(timespec="seconds")
    if isinstance(value, str):
        return value.strip()

    if isinstance(value, (int, float)):
        fval = float(value)
        fmt = str(number_format or "").strip()
        if not fmt or fmt.lower() == "general":
            return _clean_number_str(fval)

        sections = _split_excel_format_sections(fmt)
        active = sections[0]
        if fval < 0 and len(sections) >= 2 and sections[1].strip():
            active = sections[1]
        elif fval == 0 and len(sections) >= 3 and sections[2].strip():
            active = sections[2]

        # Strip bracket tokens and quoted literals to inspect numeric placeholders
        structural = _BRACKET_TAG_RE.sub("", _QUOTED_TEXT_RE.sub("", active))
        dec_m = _DECIMAL_SPEC_RE.search(structural)
        dec_spec = dec_m.group(1) if dec_m else ""
        fmt_decimals = len(dec_spec)
        fixed_decimals = dec_spec.count("0")
        use_thousands = "," in structural

        # 1. Percentage format
        if "%" in structural:
            pct_val = fval * 100.0
            rounded_6 = round(pct_val, 6)
            if fmt_decimals > 0 and abs(rounded_6 - round(rounded_6, fmt_decimals)) < 1e-6:
                return f"{rounded_6:.{fmt_decimals}f}%"
            if fmt_decimals == 0 and abs(rounded_6 - round(rounded_6)) < 1e-6:
                return f"{int(round(rounded_6))}%"
            return f"{rounded_6:.4f}".rstrip("0").rstrip(".") + "%"

        # 2. Currency format
        cur_sym = _extract_currency_symbol(active) or _extract_currency_symbol(sections[0])
        if cur_sym:
            sign = "-" if fval < 0 else ""
            mag = abs(fval)
            if fmt_decimals > 0:
                if abs(mag - round(mag, fmt_decimals)) < 1e-6:
                    num_str = f"{mag:,.{fmt_decimals}f}" if use_thousands else f"{mag:.{fmt_decimals}f}"
                else:
                    raw_dec = f"{round(mag, 6):.6f}".rstrip("0").rstrip(".")
                    int_part, _, frac_part = raw_dec.partition(".")
                    int_fmt = f"{int(int_part):,}" if use_thousands else int_part
                    num_str = f"{int_fmt}.{frac_part}" if frac_part else int_fmt
            else:
                if abs(mag - round(mag)) < 1e-6:
                    num_str = f"{int(round(mag)):,}" if use_thousands else str(int(round(mag)))
                else:
                    num_str = f"{mag:,.2f}" if use_thousands else f"{mag:.2f}"
            return f"{sign}{cur_sym}{num_str}"

        # 3. Standard formatted number
        if fixed_decimals > 0 and abs(fval - round(fval, fmt_decimals)) < 1e-6:
            return f"{fval:,.{fmt_decimals}f}" if use_thousands else f"{fval:.{fmt_decimals}f}"
        if use_thousands and abs(fval - round(fval)) < 1e-9:
            return f"{int(round(fval)):,}"
        return _clean_number_str(fval)

    return str(value).strip()


def extract_xlsx_as_csv_blocks(
    raw_bytes: bytes,
    filename: str = "workbook.xlsx",
    max_rows_per_sheet: int = DEFAULT_MAX_ROWS_PER_SHEET,
) -> str:
    """
    Hardened Excel (.xlsx) reader using openpyxl (read_only=True, data_only=True).
    Runs ZIP-bomb and DTD/ENTITY (XXE) byte-level checks before passing bytes to openpyxl.
    Preserves sheet names, ISO dates, currency symbols/precision, percentages, QuickBooks-style
    banner rows, and emits explicit truncation and uncached-formula warnings.
    """
    try:
        import openpyxl
    except ImportError as exc:
        raise RuntimeError(
            "openpyxl is required to read .xlsx workbooks. Run: pip install -r requirements.txt"
        ) from exc

    if max_rows_per_sheet < 1:
        raise ValueError("max_rows_per_sheet must be >= 1.")

    preflight = _preflight_xlsx_archive(raw_bytes, filename=filename)

    try:
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
    except Exception as exc:
        raise InvalidFileInputError(f"Invalid .xlsx workbook: {filename} ({exc})") from exc

    blocks: list[str] = []
    skipped_hidden_sheets: list[str] = []
    sheet_cap_warning = ""
    try:
        all_sheetnames = list(wb.sheetnames)
        if len(all_sheetnames) > MAX_SHEETS:
            sheet_cap_warning = (
                f"[WARNING: Workbook '{filename}' has {len(all_sheetnames)} sheets; "
                f"truncated at {MAX_SHEETS} sheets]"
            )
        target_sheets = all_sheetnames[:MAX_SHEETS]

        for sh_title in target_sheets:
            ws = wb[sh_title]
            sheet_state = str(getattr(ws, "sheet_state", "visible") or "visible").lower()
            if sheet_state != "visible":
                skipped_hidden_sheets.append(sh_title)
                continue

            parsed_rows: list[list[str]] = []
            max_cols = 0
            truncated_sheet = False

            for row_cells in ws.iter_rows():
                formatted_row = [
                    _format_excel_cell(cell.value, getattr(cell, "number_format", None))
                    for cell in row_cells
                ]
                # Trim trailing empty cells per row
                while formatted_row and formatted_row[-1] == "":
                    formatted_row.pop()
                if not any(formatted_row):
                    continue
                if len(parsed_rows) >= max_rows_per_sheet:
                    truncated_sheet = True
                    break
                max_cols = max(max_cols, len(formatted_row))
                parsed_rows.append(formatted_row)

            if not parsed_rows:
                continue

            # Trim leading all-empty columns (e.g., reports indented into Column B)
            first_nonempty_col = min(
                (next((idx for idx, c in enumerate(r) if c != ""), len(r)) for r in parsed_rows),
                default=0,
            )
            if first_nonempty_col > 0:
                parsed_rows = [r[first_nonempty_col:] for r in parsed_rows]
                max_cols = max((len(r) for r in parsed_rows), default=0)

            # Separate leading 1-cell title banners AND 2-cell metadata rows (e.g., "Company: | ACME Corp")
            banner_lines: list[str] = []
            while len(parsed_rows) >= 3:
                non_empty_top = [c for c in parsed_rows[0] if c]
                if len(non_empty_top) == 1:
                    banner_lines.append(non_empty_top[0])
                    parsed_rows.pop(0)
                    continue
                if len(non_empty_top) == 2 and non_empty_top[0].rstrip().endswith(":"):
                    banner_lines.append(f"{non_empty_top[0]} {non_empty_top[1]}")
                    parsed_rows.pop(0)
                    continue
                break

            buf = io.StringIO()
            writer = csv.writer(buf, lineterminator="\n")
            for r in parsed_rows:
                # Escape triple backticks inside cell values so they can never break out of the ```csv fence
                safe_row = [c.replace("```", "`` `") if "```" in c else c for c in r]
                writer.writerow(safe_row + [""] * (max_cols - len(safe_row)))

            banner_note = ("\nSheet Notes: " + " | ".join(banner_lines)) if banner_lines else ""
            block_text = f"Attached Excel Sheet — {filename} [{sh_title}]:{banner_note}\n```csv\n{buf.getvalue().strip()}\n```"
            if truncated_sheet:
                block_text += f"\n[WARNING: Sheet '{sh_title}' truncated at {max_rows_per_sheet} rows]"
            blocks.append(block_text)
    finally:
        wb.close()

    if not blocks:
        if preflight["has_uncached_formulas"]:
            return (
                f"Attached Excel Workbook — {filename}:\n"
                f"[WARNING: Workbook '{filename}' contains formula cell(s) without cached values. "
                f"Open and re-save/recalculate the workbook in Excel so calculated totals are visible.]"
            )
        raise InvalidFileInputError(f"Workbook '{filename}' contains only empty sheets.")

    if skipped_hidden_sheets:
        blocks.append(
            f"[NOTE: Skipped {len(skipped_hidden_sheets)} hidden sheet(s) in '{filename}': "
            f"{', '.join(skipped_hidden_sheets)}]"
        )

    if sheet_cap_warning:
        blocks.append(sheet_cap_warning)

    if preflight["has_uncached_formulas"]:
        blocks.append(
            f"[WARNING: Workbook '{filename}' contains {preflight['uncached_formula_count']} formula cell(s) "
            f"without cached values. Open and re-save/recalculate the workbook in Excel so calculated totals are visible.]"
        )

    return "\n\n".join(blocks)


_PDF_TEXT_TRANSLATION = str.maketrans({
    "\u00a0": " ",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
})


def _normalize_pdf_text(text: str) -> str:
    """Normalizes common PDF typography (curly quotes, NBSP, ligatures) for clean downstream parsing."""
    return (text or "").translate(_PDF_TEXT_TRANSLATION).strip()


def extract_pdf_text_blocks(
    raw_bytes: bytes,
    filename: str = "document.pdf",
    max_bytes: int = DEFAULT_PDF_MAX_BYTES,
    max_pages: int = DEFAULT_PDF_MAX_PAGES,
    max_chars: int = DEFAULT_PDF_MAX_CHARS,
) -> str:
    """
    Pure-Python PDF (.pdf) text extractor using pypdf.
    Enforces file-size, page, and extracted-character caps, handles encrypted/corrupt PDFs
    cleanly via InvalidFileInputError (a ValueError subclass), formats selectable text
    page-by-page, and emits a visible warning for scanned/image-only PDFs.
    """
    try:
        import pypdf
        from pypdf import errors as pypdf_errors
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is required to read .pdf files. Run: pip install -r requirements.txt"
        ) from exc

    if len(raw_bytes) > max_bytes:
        raise InvalidFileInputError(f"PDF file '{filename}' exceeds size cap ({max_bytes:,} bytes).")
    if not raw_bytes:
        raise InvalidFileInputError(f"PDF file '{filename}' is empty.")
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1.")

    try:
        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
    except (pypdf_errors.PdfReadError, pypdf_errors.FileNotDecryptedError, pypdf_errors.DependencyError, ValueError) as exc:
        raise InvalidFileInputError(f"Invalid or unreadable PDF file '{filename}': {exc}") from exc
    except Exception as exc:
        raise InvalidFileInputError(f"Failed to parse PDF file '{filename}': {exc}") from exc

    if reader.is_encrypted:
        # Attempt empty-password decrypt for corporate PDFs with owner-only (print/edit) restrictions
        unlocked = False
        try:
            unlocked = bool(reader.decrypt(""))
        except Exception:
            unlocked = False
        if not unlocked:
            raise InvalidFileInputError(
                f"PDF file '{filename}' is encrypted or password-protected. "
                f"Remove the password protection and upload an unlocked copy."
            )

    try:
        total_pages = len(reader.pages)
    except (pypdf_errors.FileNotDecryptedError, pypdf_errors.DependencyError, pypdf_errors.PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise InvalidFileInputError(
            f"PDF file '{filename}' is encrypted or unreadable: {exc}"
        ) from exc

    pages_to_read = min(total_pages, max_pages)
    page_blocks: list[str] = []
    non_ws_chars = 0
    extracted_chars = 0
    truncated_chars = False

    for idx in range(pages_to_read):
        try:
            raw_text = reader.pages[idx].extract_text() or ""
        except (pypdf_errors.FileNotDecryptedError, pypdf_errors.DependencyError) as exc:
            raise InvalidFileInputError(
                f"PDF file '{filename}' is encrypted or password-protected. "
                f"Remove the password protection and upload an unlocked copy."
            ) from exc
        except (pypdf_errors.PdfReadError, zlib.error, ValueError, KeyError, TypeError, OverflowError, RuntimeError) as exc:
            raise InvalidFileInputError(
                f"Corrupt or unreadable content on page {idx + 1} of PDF '{filename}': {exc}"
            ) from exc
        cleaned = _normalize_pdf_text(raw_text)
        if cleaned:
            remaining = max_chars - extracted_chars
            if remaining <= 0:
                truncated_chars = True
                break
            if len(cleaned) > remaining:
                cleaned = cleaned[:remaining]
                truncated_chars = True
            non_ws_chars += len(re.sub(r"\s+", "", cleaned))
            extracted_chars += len(cleaned)
            page_blocks.append(f"--- Page {idx + 1} ---\n{cleaned}")
            if truncated_chars:
                break

    header = f"Attached PDF — {filename}:"
    parts: list[str] = [header]

    avg_chars_per_page = non_ws_chars / max(1, pages_to_read)
    appears_scanned = non_ws_chars < MIN_PDF_SELECTABLE_CHARS or (
        pages_to_read >= 3 and avg_chars_per_page < 15.0 and non_ws_chars < 20 * pages_to_read
    )
    if appears_scanned:
        if page_blocks:
            parts.append("\n\n".join(page_blocks))
        parts.append("[WARNING: PDF appears scanned or image-only; no selectable text extracted]")
    else:
        parts.append("\n\n".join(page_blocks))

    if truncated_chars:
        parts.append(f"[WARNING: PDF '{filename}' extracted text truncated at {max_chars:,} characters]")

    if total_pages > max_pages:
        parts.append(f"[WARNING: PDF '{filename}' truncated at {max_pages} of {total_pages} pages]")

    return "\n".join(parts)


def load_attached_files(
    paths: list[str],
    max_bytes_per_file: int = 500_000,
    project_root: pathlib.Path | None = None,
    max_xlsx_bytes: int = DEFAULT_XLSX_MAX_BYTES,
    max_pdf_bytes: int = DEFAULT_PDF_MAX_BYTES,
    allowed_root: pathlib.Path | None = None,
) -> str:
    """
    Loads one or more local CSV/TSV/Excel(.xlsx)/PDF(.pdf)/Markdown/TXT/JSON files for Cubit analysis.
    Enforces allowlisted-root path sandboxing (blocking `..` traversal and dotfiles/secrets) and
    pre-read file size caps (`stat().st_size` / bounded stream reads) before loading bytes into RAM.
    Wraps CSV/TSV/Excel sheets in fenced blocks so `cubit_verifier` automatically audits embedded tables.
    """
    eff_root = (
        pathlib.Path(allowed_root).resolve()
        if allowed_root is not None
        else get_allowed_root(default_root=project_root)
    )
    blocks: list[str] = []
    for raw_p in paths:
        p_str = (raw_p or "").strip().strip('"').strip("'")
        if not p_str:
            continue
        p = validate_sandboxed_path(p_str, allowed_root=eff_root)
        if not p.exists() or not p.is_file():
            raise InvalidFileInputError(f"Attached file not found: {p_str}")

        try:
            file_size = p.stat().st_size
        except OSError as exc:
            raise InvalidFileInputError(f"Unable to inspect attached file '{p.name}': {exc}") from exc

        ext = p.suffix.lower()
        if ext == ".xlsx":
            xlsx_cap = min(max_xlsx_bytes, DEFAULT_XLSX_MAX_BYTES)
            if file_size > xlsx_cap:
                raise InvalidFileInputError(f"Excel file exceeds size cap ({xlsx_cap:,} bytes): {p.name}")
            raw_bytes = p.read_bytes()
            blocks.append(extract_xlsx_as_csv_blocks(raw_bytes, filename=p.name))
            continue
        if ext == ".pdf":
            if file_size > max_pdf_bytes:
                raise InvalidFileInputError(f"PDF file '{p.name}' exceeds size cap ({max_pdf_bytes:,} bytes).")
            raw_bytes = p.read_bytes()
            blocks.append(extract_pdf_text_blocks(raw_bytes, filename=p.name, max_bytes=max_pdf_bytes))
            continue

        # Bounded stream read prevents OOM on multi-GB text/CSV files before truncation
        with p.open("rb") as fh:
            raw_bytes = fh.read(max_bytes_per_file + 1)
        truncated = len(raw_bytes) > max_bytes_per_file
        if truncated:
            raw_bytes = raw_bytes[:max_bytes_per_file]
        try:
            content = raw_bytes.decode("utf-8-sig").strip()
        except UnicodeDecodeError:
            try:
                content = raw_bytes.decode("cp1252").strip()
            except UnicodeDecodeError as exc:
                raise InvalidFileInputError(f"Attached file is not readable text/CSV: {p.name}") from exc
        if truncated:
            content += f"\n... [truncated at {max_bytes_per_file:,} bytes]"
        if ext in (".csv", ".tsv"):
            lang = "tsv" if ext == ".tsv" else "csv"
            blocks.append(f"Attached File — {p.name}:\n```{lang}\n{content}\n```")
        else:
            blocks.append(f"Attached File — {p.name}:\n{content}")
    return "\n\n".join(blocks)
