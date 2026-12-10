"""
Offline unit & integration tests for Ticket 3A:
  - Real Excel (.xlsx) ingestion via openpyxl (ISO dates, currency symbols/precision,
    percentages, named sheets, QuickBooks banner rows, row-cap truncation, uncached formulas)
  - Pre-parse XXE (DTD/ENTITY) and ZIP-bomb blocking before openpyxl opens the archive
  - Pure-Python PDF (.pdf) ingestion via pypdf (selectable text, page/size caps,
    scanned/image-only warning, encrypted PDF -> ValueError / HTTP 400)
  - End-to-end .pdf wiring through cubit_ingestion, CLI loader, Web App POST /api/verify,
    and sandboxed MCP cubit_verify

Zero live API calls ($0 offline).
"""

import base64
import datetime
import http.client
import io
import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest
import zipfile
from unittest import mock

import openpyxl
import pypdf

TESTS_DIR = pathlib.Path(__file__).resolve().parent
APP_DIR = TESTS_DIR.parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import Cubit as cubit
import cubit_ingestion as ingestion
import cubit_mcp_server as mcp
import cubit_prose_math as pm
import cubit_web_app as web


def _escape_pdf_literal(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_pdf_bytes(pages_lines: list[list[str]]) -> bytes:
    """
    Constructs a minimal, standards-compliant in-memory PDF 1.4 document with selectable
    Helvetica text using pure Python (no external PDF-generation libraries required).
    """
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder
    pages_id = add_obj(b"")    # placeholder
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for lines in pages_lines:
        stream_parts = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
        for i, line in enumerate(lines):
            esc = _escape_pdf_literal(line)
            if i == 0:
                stream_parts.append(f"({esc}) Tj")
            else:
                stream_parts.append(f"T* ({esc}) Tj")
        stream_parts.append("ET")
        stream_bytes = "\n".join(stream_parts).encode("latin-1", errors="replace")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>".encode("ascii")
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{idx} 0 obj\n".encode("ascii"))
        out.write(body)
        out.write(b"\nendobj\n")

    xref_pos = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.write(f"{off:010d} 00000 n \n".encode("ascii"))

    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return out.getvalue()


def _build_blank_pdf_bytes(num_pages: int = 1) -> bytes:
    """Builds a valid in-memory PDF with blank/image-only pages (zero selectable text)."""
    writer = pypdf.PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_encrypted_pdf_bytes(password: str = "secret123") -> bytes:
    """Builds a pure-Python RC4-encrypted PDF (no cryptography dependency required)."""
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt(user_password=password, algorithm="RC4-128")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestExcelIngestion(unittest.TestCase):
    def test_openpyxl_typed_formatting_dates_currencies_percentages_sheets_and_banner(self) -> None:
        wb = openpyxl.Workbook()

        # Sheet 1: QuickBooks-style banner row + ISO dates + USD currency + percentage floats
        ws1 = wb.active
        ws1.title = "Q4_Summary"
        ws1["A1"] = "ACME Corp — Q4 Revenue & Margin Export"
        ws1.append(["Close Date", "Vendor", "Amount", "Gross Margin"])

        ws1["A3"] = datetime.date(2026, 4, 15)
        ws1["A3"].number_format = "yyyy-mm-dd"
        ws1["B3"] = "Apex Cloud"
        ws1["C3"] = 12500.50
        ws1["C3"].number_format = "$#,##0.00"
        ws1["D3"] = 0.185
        ws1["D3"].number_format = "0.0%"

        ws1["A4"] = datetime.datetime(2026, 6, 1, 14, 30, 0)
        ws1["A4"].number_format = "mm/dd/yyyy"
        ws1["B4"] = "Beacon Labs"
        ws1["C4"] = -750.25
        ws1["C4"].number_format = "$#,##0.00;($#,##0.00)"
        ws1["D4"] = 0.25
        ws1["D4"].number_format = "0%"

        # Sheet 2: Euro currency + precision
        ws2 = wb.create_sheet(title="EU_Expenses")
        ws2.append(["Invoice Date", "Supplier", "Fee", "Discount"])
        ws2["A2"] = datetime.date(2026, 5, 20)
        ws2["A2"].number_format = "yyyy-mm-dd"
        ws2["B2"] = "Nordic GmbH"
        ws2["C2"] = 8420.75
        ws2["C2"].number_format = "[$€-407]#,##0.00"
        ws2["D2"] = 0.075
        ws2["D2"].number_format = "0.00%"

        buf = io.BytesIO()
        wb.save(buf)
        wb.close()

        extracted = ingestion.extract_xlsx_as_csv_blocks(buf.getvalue(), filename="q4_multi.xlsx")

        # Named sheets & QuickBooks banner preserved
        self.assertIn("Attached Excel Sheet — q4_multi.xlsx [Q4_Summary]:", extracted)
        self.assertIn("Attached Excel Sheet — q4_multi.xlsx [EU_Expenses]:", extracted)
        self.assertIn("Sheet Notes: ACME Corp — Q4 Revenue & Margin Export", extracted)

        # Real ISO dates (never 5-digit Excel serial numbers like 46127)
        self.assertIn("2026-04-15", extracted)
        self.assertIn("2026-06-01", extracted)
        self.assertIn("2026-05-20", extracted)
        self.assertNotIn("46127", extracted)

        # Currency symbols & decimal precision preserved
        self.assertIn('"$12,500.50"', extracted)
        self.assertIn("-$750.25", extracted)
        self.assertIn('"€8,420.75"', extracted)

        # Percentages rendered as readable percentages (never raw 0.185)
        self.assertIn("18.5%", extracted)
        self.assertIn("25%", extracted)
        self.assertIn("7.50%", extracted)
        self.assertNotIn(",0.185", extracted)

        # Backwards-compatible Cubit alias produces identical result
        self.assertEqual(
            cubit.extract_xlsx_as_csv_blocks(buf.getvalue(), filename="q4_multi.xlsx"),
            extracted,
        )

    def test_uncached_formula_warning_and_clean_workbook_close(self) -> None:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "CalcSheet"
        ws.append(["Item", "Qty", "Price", "Total"])
        ws.append(["Widget", 10, 25, "=B2*C2"])
        buf = io.BytesIO()
        wb.save(buf)
        wb.close()

        real_load = openpyxl.load_workbook
        closed_flags: list[bool] = []

        def _tracking_load(*args, **kwargs):
            loaded = real_load(*args, **kwargs)
            orig_close = loaded.close

            def _wrapped_close():
                closed_flags.append(True)
                return orig_close()

            loaded.close = _wrapped_close
            return loaded

        with mock.patch.object(openpyxl, "load_workbook", side_effect=_tracking_load) as m_load:
            out = ingestion.extract_xlsx_as_csv_blocks(buf.getvalue(), filename="formulas.xlsx")

        # Opened only once (no second openpyxl pass) and closed cleanly
        self.assertEqual(m_load.call_count, 1)
        self.assertEqual(closed_flags, [True])
        self.assertIn("[WARNING:", out)
        self.assertIn("formula cell(s) without cached values", out)
        self.assertIn("recalculate", out.lower())

    def test_row_cap_truncation_emits_explicit_warning(self) -> None:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "LargeLedger"
        ws.append(["RowID", "Amount"])
        for i in range(1, 15):
            ws.append([f"R-{i:03d}", i * 100])
        buf = io.BytesIO()
        wb.save(buf)
        wb.close()

        out = ingestion.extract_xlsx_as_csv_blocks(buf.getvalue(), filename="big.xlsx", max_rows_per_sheet=5)
        self.assertIn("[WARNING: Sheet 'LargeLedger' truncated at 5 rows]", out)
        self.assertIn("R-004", out)
        self.assertNotIn("R-005", out)

    def test_xxe_and_zip_bomb_blocked_before_openpyxl_opens(self) -> None:
        # 1. XXE / DTD payload
        xxe_buf = io.BytesIO()
        with zipfile.ZipFile(xxe_buf, "w") as zf:
            zf.writestr(
                "xl/sharedStrings.xml",
                '<!DOCTYPE lolz [<!ENTITY lol "lol">]><sst><si><t>&lol;</t></si></sst>',
            )
            zf.writestr("xl/worksheets/sheet1.xml", "<worksheet><sheetData/></worksheet>")

        with mock.patch.object(openpyxl, "load_workbook") as m_load:
            with self.assertRaises(RuntimeError) as ctx_xxe:
                ingestion.extract_xlsx_as_csv_blocks(xxe_buf.getvalue(), filename="evil.xlsx")
            m_load.assert_not_called()
        self.assertIn("DTD/ENTITY", str(ctx_xxe.exception))

        # 2. ZIP-bomb entry flood (>200 entries)
        flood_buf = io.BytesIO()
        with zipfile.ZipFile(flood_buf, "w") as zf:
            for idx in range(205):
                zf.writestr(f"xl/dummy_{idx}.xml", "<x/>")

        with mock.patch.object(openpyxl, "load_workbook") as m_load:
            with self.assertRaises(RuntimeError) as ctx_flood:
                ingestion.extract_xlsx_as_csv_blocks(flood_buf.getvalue(), filename="flood.xlsx")
            m_load.assert_not_called()
        self.assertIn("entries", str(ctx_flood.exception))

        # 3. ZIP-bomb oversized uncompressed XML payload (>20 MB)
        bomb_buf = io.BytesIO()
        with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/worksheets/sheet1.xml", b"<x>" + (b"A" * (21 * 1024 * 1024)) + b"</x>")

        with mock.patch.object(openpyxl, "load_workbook") as m_load:
            with self.assertRaises(RuntimeError) as ctx_bomb:
                ingestion.extract_xlsx_as_csv_blocks(bomb_buf.getvalue(), filename="bomb.xlsx")
            m_load.assert_not_called()
        self.assertIn("ZIP-bomb", str(ctx_bomb.exception))


class TestPdfIngestionAndEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.server = web.create_server("127.0.0.1", 0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        raw = json.dumps(payload).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(
                "POST",
                path,
                body=raw,
                headers={"Content-Type": "application/json", "Content-Length": str(len(raw))},
            )
            resp = conn.getresponse()
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body)
        finally:
            conn.close()

    def test_valid_pdf_extraction_page_cap_and_size_cap(self) -> None:
        pdf_bytes = _build_minimal_pdf_bytes([
            [
                "Vendor MSA Notice Summary",
                "Today is 2026-04-15.",
                "Our vendor MSA auto-renews on 2026-06-01 and requires 60 days' prior written notice to cancel.",
            ],
            ["Page two appendix clause: Net 30 payment terms."],
            ["Page three signature block."],
        ])

        out = ingestion.extract_pdf_text_blocks(pdf_bytes, filename="vendor_msa.pdf")
        self.assertIn("Attached PDF — vendor_msa.pdf:", out)
        self.assertIn("--- Page 1 ---", out)
        self.assertIn("--- Page 2 ---", out)
        self.assertIn("auto-renews on 2026-06-01", out)
        self.assertIn("Net 30 payment terms", out)
        self.assertNotIn("scanned or image-only", out)

        # Page cap emits explicit truncation warning
        out_capped = ingestion.extract_pdf_text_blocks(pdf_bytes, filename="vendor_msa.pdf", max_pages=2)
        self.assertIn("--- Page 2 ---", out_capped)
        self.assertNotIn("--- Page 3 ---", out_capped)
        self.assertIn("[WARNING: PDF 'vendor_msa.pdf' truncated at 2 of 3 pages]", out_capped)

        # Size cap raises ValueError
        with self.assertRaises(ValueError) as ctx_sz:
            ingestion.extract_pdf_text_blocks(pdf_bytes, filename="vendor_msa.pdf", max_bytes=100)
        self.assertIn("exceeds size cap", str(ctx_sz.exception))

    def test_scanned_empty_pdf_emits_explicit_warning(self) -> None:
        blank_pdf = _build_blank_pdf_bytes(num_pages=2)
        out = ingestion.extract_pdf_text_blocks(blank_pdf, filename="scanned_invoice.pdf")
        self.assertIn("[WARNING: PDF appears scanned or image-only; no selectable text extracted]", out)

    def test_encrypted_pdf_raises_value_error_and_returns_http_400_on_web_api(self) -> None:
        enc_pdf = _build_encrypted_pdf_bytes("topsecret")
        with self.assertRaises(ValueError) as ctx_enc:
            ingestion.extract_pdf_text_blocks(enc_pdf, filename="locked.pdf")
        self.assertIn("encrypted", str(ctx_enc.exception).lower())

        status, data = self._post_json(
            "/api/verify",
            {
                "prompt": "Pre-check locked PDF",
                "files": [
                    {
                        "name": "locked.pdf",
                        "encoding": "base64",
                        "content": base64.b64encode(enc_pdf).decode("ascii"),
                    }
                ],
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("encrypted", data["error"].lower())

    def test_pdf_end_to_end_via_web_api_mcp_and_cli_loader(self) -> None:
        pdf_bytes = _build_minimal_pdf_bytes([
            [
                "Today is 2026-04-15.",
                "Our vendor MSA auto-renews on 2026-06-01 and requires 60 days' prior written notice to cancel.",
                "Vendor,Spend",
                "Alpha,$10000",
                "Beta,$15000",
                "Total,$20000",
            ]
        ])

        # 1. Web App POST /api/verify over localhost HTTP (structured tables only at $0)
        status, data = self._post_json(
            "/api/verify",
            {
                "prompt": "",
                "files": [
                    {
                        "name": "msa_renewal.pdf",
                        "encoding": "base64",
                        "content": base64.b64encode(pdf_bytes).decode("ascii"),
                    }
                ],
            },
        )
        self.assertEqual(status, 200)
        cats_web = [c["category"] for c in data["checks"]]
        self.assertIn("TABLE_SUM_MISMATCH", cats_web)
        self.assertNotIn("CONTRACT_NOTICE_WINDOW_CHECK", cats_web)

        # Verify Web UI accepts .pdf, uses fast readAsDataURL, and has 15 MB body cap
        self.assertIn(".pdf", web.HTML_PAGE)
        self.assertIn("readAsDataURL", web.HTML_PAGE)
        self.assertNotIn("String.fromCharCode", web.HTML_PAGE)
        self.assertGreaterEqual(web.MAX_BODY_BYTES, 15 * 1024 * 1024)

        # 2. MCP cubit_verify & CLI load_attached_files (preserving Ticket 1 path sandboxing)
        with tempfile.TemporaryDirectory() as td_allowed, tempfile.TemporaryDirectory() as td_outside:
            allowed_root = pathlib.Path(td_allowed).resolve()
            outside_root = pathlib.Path(td_outside).resolve()

            allowed_pdf = allowed_root / "msa_renewal.pdf"
            allowed_pdf.write_bytes(pdf_bytes)
            outside_pdf = outside_root / "secret.pdf"
            outside_pdf.write_bytes(pdf_bytes)

            # CLI loader supports .pdf directly & prose-math signal gate detects prose dates/numbers
            cli_block = cubit.load_attached_files([str(allowed_pdf)])
            self.assertIn("Attached PDF — msa_renewal.pdf:", cli_block)
            self.assertIn("2026-06-01", cli_block)
            self.assertTrue(pm.has_quantitative_prose_signals(cli_block))

            # MCP cubit_verify works inside allowed root and blocks outside root
            with mock.patch.dict(os.environ, {"CUBIT_MCP_ALLOWED_ROOT": str(allowed_root)}):
                mcp_res = mcp.dispatch_tool("cubit_verify", {"attach_files": ["msa_renewal.pdf"]})
                self.assertNotIn("error", mcp_res)
                self.assertIn("TABLE_SUM_MISMATCH", mcp_res["categories"])
                self.assertNotIn("CONTRACT_NOTICE_WINDOW_CHECK", mcp_res["categories"])

                mcp_blocked = mcp.dispatch_tool("cubit_verify", {"attach_files": [str(outside_pdf)]})
                self.assertIn("error", mcp_blocked)
                self.assertIn("outside allowed root", mcp_blocked["error"].lower())


if __name__ == "__main__":
    unittest.main()
