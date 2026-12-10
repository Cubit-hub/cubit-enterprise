"""
Cubit Enterprise modular file ingestion engine (Excel .xlsx, PDF .pdf, CSV/TSV, Markdown, TXT, JSON).

Uses pure-Python parsers (`openpyxl` for Excel workbooks, `pypdf` for PDF documents)
with pre-parse ZIP-bomb / XXE (DTD/ENTITY) security guards, explicit truncation and
uncached-formula warnings, and clean encrypted/scanned PDF handling.
"""

import csv
import datetime
import io
import pathlib
import re
import xml.etree.ElementTree as ET
import zipfile

try:
    from cubit_output import OUTPUT_VERSION as INGESTION_VERSION
except ImportError:
    INGESTION_VERSION = "v1.0.0-alpha"

DEFAULT_MAX_ROWS_PER_SHEET = 2000
MAX_ZIP_ENTRIES = 200
MAX_UNCOMPRESSED_TOTAL = 20 * 1024 * 1024  # 20 MB uncompressed archive cap
MAX_XML_MEMBER_BYTES = 10 * 1024 * 1024    # 10 MB per XML member
MAX_SHEETS = 20

DEFAULT_XLSX_MAX_BYTES = 10 * 1024 * 1024  # 10 MB raw .xlsx cap
DEFAULT_PDF_MAX_BYTES = 10 * 1024 * 1024   # 10 MB raw .pdf cap
DEFAULT_PDF_MAX_PAGES = 50
MIN_PDF_SELECTABLE_CHARS = 5

_CURRENCY_SYMBOLS = ("$", "€", "£", "¥")
_LOCALE_CURRENCY_RE = re.compile(r"\[\$([$€£¥])(?:-[0-9A-Fa-f]+)?\]")
_BRACKET_TAG_RE = re.compile(r"\[[^\]]*\]")
_QUOTED_TEXT_RE = re.compile(r'"([^"]*)"')
_DECIMAL_SPEC_RE = re.compile(r"\.([0#?]+)")

# Fast byte-level XML scan for uncached formula cells: <c ...>...<f...>...</c> lacking a non-empty <v>...</v>
_CELL_XML_RE = re.compile(rb"<c\b[^>]*>.*?</c>", flags=re.DOTALL)
_FORMULA_TAG_RE = re.compile(rb"<f(?:\s|>|/)")
_NONEMPTY_VAL_TAG_RE = re.compile(rb"<v(?:\s[^>]*)?>\s*[^<\s][^<]*</v>")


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
        raise RuntimeError(f"XML payload '{label}' exceeds safety size cap ({max_bytes:,} bytes).")
    head_low = xml_bytes[:4096].lower()
    if b"<!doctype" in head_low or b"<!entity" in head_low or b"<!entity" in xml_bytes.lower():
        raise RuntimeError(f"Blocked unsafe DTD/ENTITY declaration inside '{label}'.")
    return ET.fromstring(xml_bytes)


def _preflight_xlsx_archive(raw_bytes: bytes, filename: str) -> dict:
    """
    Runs ZIP-bomb and DTD/ENTITY (XXE) byte-level security checks BEFORE passing bytes to openpyxl.
    In the same single pass over worksheet XML bytes, detects formula cells that lack cached <v> values
    so openpyxl never has to read large sheets twice.
    """
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"Invalid .xlsx workbook: {filename}") from exc

    uncached_formula_count = 0
    worksheet_count = 0

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise RuntimeError(
                f"Blocked suspicious .xlsx archive ({len(infos)} entries > {MAX_ZIP_ENTRIES}): {filename}"
            )

        declared_uncompressed = sum(max(0, int(getattr(i, "file_size", 0) or 0)) for i in infos)
        if declared_uncompressed > MAX_UNCOMPRESSED_TOTAL:
            raise RuntimeError(
                f"Blocked oversized/ZIP-bomb .xlsx archive ({declared_uncompressed:,} uncompressed bytes > {MAX_UNCOMPRESSED_TOTAL:,}): {filename}"
            )

        actual_total_read = 0
        for info in infos:
            name = info.filename
            low_name = name.lower()
            is_xml_member = low_name.endswith(".xml") or low_name.endswith(".rels")
            if not is_xml_member:
                continue

            if low_name.startswith("xl/worksheets/") and low_name.endswith(".xml"):
                worksheet_count += 1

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
                        raise RuntimeError(
                            f"XML payload '{filename}:{name}' exceeds safety size cap ({MAX_XML_MEMBER_BYTES:,} bytes)."
                        )
                    if actual_total_read > MAX_UNCOMPRESSED_TOTAL:
                        raise RuntimeError(
                            f"Blocked oversized/ZIP-bomb .xlsx archive ({actual_total_read:,} uncompressed bytes > {MAX_UNCOMPRESSED_TOTAL:,}): {filename}"
                        )
                    chunks.append(chunk)
                member_bytes = b"".join(chunks)

            low_bytes = member_bytes.lower()
            if b"<!doctype" in low_bytes or b"<!entity" in low_bytes:
                raise RuntimeError(f"Blocked unsafe DTD/ENTITY declaration inside '{filename}:{name}'.")

            if low_name.startswith("xl/worksheets/") and low_name.endswith(".xml") and b"<f" in member_bytes:
                for cell_m in _CELL_XML_RE.finditer(member_bytes):
                    cell_xml = cell_m.group(0)
                    if _FORMULA_TAG_RE.search(cell_xml) and not _NONEMPTY_VAL_TAG_RE.search(cell_xml):
                        uncached_formula_count += 1

    if worksheet_count == 0:
        raise RuntimeError(f"No worksheets found inside .xlsx workbook: {filename}")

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
        raise RuntimeError(f"Invalid .xlsx workbook: {filename} ({exc})") from exc

    blocks: list[str] = []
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

            # Separate leading 1-cell report title/banner rows (common in QuickBooks/NetSuite Excel exports)
            banner_lines: list[str] = []
            while len(parsed_rows) >= 3:
                non_empty_top = [c for c in parsed_rows[0] if c]
                if len(non_empty_top) >= 2:
                    break
                if non_empty_top:
                    banner_lines.append(non_empty_top[0])
                parsed_rows.pop(0)

            buf = io.StringIO()
            writer = csv.writer(buf, lineterminator="\n")
            for r in parsed_rows:
                writer.writerow(r + [""] * (max_cols - len(r)))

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
        raise RuntimeError(f"Workbook '{filename}' contains only empty sheets.")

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
) -> str:
    """
    Pure-Python PDF (.pdf) text extractor using pypdf.
    Enforces file-size and page caps, handles encrypted/corrupt PDFs cleanly via ValueError,
    formats selectable text page-by-page, and emits a visible warning for scanned/image-only PDFs.
    """
    try:
        import pypdf
        from pypdf import errors as pypdf_errors
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is required to read .pdf files. Run: pip install -r requirements.txt"
        ) from exc

    if len(raw_bytes) > max_bytes:
        raise ValueError(f"PDF file '{filename}' exceeds size cap ({max_bytes:,} bytes).")
    if not raw_bytes:
        raise ValueError(f"PDF file '{filename}' is empty.")

    try:
        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
    except (pypdf_errors.PdfReadError, pypdf_errors.FileNotDecryptedError, pypdf_errors.DependencyError, ValueError) as exc:
        raise ValueError(f"Invalid or unreadable PDF file '{filename}': {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to parse PDF file '{filename}': {exc}") from exc

    if reader.is_encrypted:
        raise ValueError(
            f"PDF file '{filename}' is encrypted or password-protected. "
            f"Remove the password protection and upload an unlocked copy."
        )

    try:
        total_pages = len(reader.pages)
    except (pypdf_errors.FileNotDecryptedError, pypdf_errors.DependencyError, pypdf_errors.PdfReadError) as exc:
        raise ValueError(
            f"PDF file '{filename}' is encrypted or unreadable: {exc}"
        ) from exc

    pages_to_read = min(total_pages, max_pages)
    page_blocks: list[str] = []
    non_ws_chars = 0

    for idx in range(pages_to_read):
        try:
            raw_text = reader.pages[idx].extract_text() or ""
        except (pypdf_errors.FileNotDecryptedError, pypdf_errors.DependencyError) as exc:
            raise ValueError(
                f"PDF file '{filename}' is encrypted or password-protected. "
                f"Remove the password protection and upload an unlocked copy."
            ) from exc
        cleaned = _normalize_pdf_text(raw_text)
        non_ws_chars += len(re.sub(r"\s+", "", cleaned))
        if cleaned:
            page_blocks.append(f"--- Page {idx + 1} ---\n{cleaned}")

    header = f"Attached PDF — {filename}:"
    parts: list[str] = [header]

    if non_ws_chars < MIN_PDF_SELECTABLE_CHARS:
        if page_blocks:
            parts.append("\n\n".join(page_blocks))
        parts.append("[WARNING: PDF appears scanned or image-only; no selectable text extracted]")
    else:
        parts.append("\n\n".join(page_blocks))

    if total_pages > max_pages:
        parts.append(f"[WARNING: PDF '{filename}' truncated at {max_pages} of {total_pages} pages]")

    return "\n".join(parts)


def load_attached_files(
    paths: list[str],
    max_bytes_per_file: int = 500_000,
    project_root: pathlib.Path | None = None,
    max_xlsx_bytes: int = DEFAULT_XLSX_MAX_BYTES,
    max_pdf_bytes: int = DEFAULT_PDF_MAX_BYTES,
) -> str:
    """
    Loads one or more local CSV/TSV/Excel(.xlsx)/PDF(.pdf)/Markdown/TXT/JSON files for Cubit analysis.
    Wraps CSV/TSV/Excel sheets in fenced blocks so `cubit_verifier` automatically audits embedded tables.
    """
    blocks: list[str] = []
    for raw_p in paths:
        p_str = (raw_p or "").strip().strip('"').strip("'")
        if not p_str:
            continue
        p = pathlib.Path(p_str)
        if not p.is_absolute() and not p.exists() and project_root is not None:
            cand = project_root / p
            if cand.exists():
                p = cand
        if not p.exists() or not p.is_file():
            raise RuntimeError(f"Attached file not found: {p_str}")
        raw_bytes = p.read_bytes()
        ext = p.suffix.lower()
        if ext == ".xlsx":
            xlsx_cap = max(max_xlsx_bytes, max_bytes_per_file * 4)
            if len(raw_bytes) > xlsx_cap:
                raise RuntimeError(f"Excel file exceeds size cap ({xlsx_cap:,} bytes): {p.name}")
            blocks.append(extract_xlsx_as_csv_blocks(raw_bytes, filename=p.name))
            continue
        if ext == ".pdf":
            blocks.append(extract_pdf_text_blocks(raw_bytes, filename=p.name, max_bytes=max_pdf_bytes))
            continue
        truncated = False
        if len(raw_bytes) > max_bytes_per_file:
            raw_bytes = raw_bytes[:max_bytes_per_file]
            truncated = True
        try:
            content = raw_bytes.decode("utf-8-sig").strip()
        except UnicodeDecodeError:
            try:
                content = raw_bytes.decode("cp1252").strip()
            except UnicodeDecodeError as exc:
                raise RuntimeError(f"Attached file is not readable text/CSV: {p.name}") from exc
        if truncated:
            content += f"\n... [truncated at {max_bytes_per_file:,} bytes]"
        if ext in (".csv", ".tsv"):
            lang = "tsv" if ext == ".tsv" else "csv"
            blocks.append(f"Attached File — {p.name}:\n```{lang}\n{content}\n```")
        else:
            blocks.append(f"Attached File — {p.name}:\n{content}")
    return "\n\n".join(blocks)
