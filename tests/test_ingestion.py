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
import zlib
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
            with self.assertRaises(ValueError) as ctx_bomb:
                ingestion.extract_xlsx_as_csv_blocks(bomb_buf.getvalue(), filename="bomb.xlsx")
            m_load.assert_not_called()
        self.assertIn("ZIP-bomb", str(ctx_bomb.exception))

    def test_utf16_xml_xxe_blocked_before_openpyxl_opens(self) -> None:
        for encoding in ("utf-16", "utf-16-le", "utf-16-be"):
            with self.subTest(encoding=encoding):
                xxe_xml = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE lolz [<!ENTITY lol "UTF16_EXPANDED">]><sst><si><t>&lol;</t></si></sst>'
                xxe_buf = io.BytesIO()
                with zipfile.ZipFile(xxe_buf, "w") as zf:
                    zf.writestr("xl/sharedStrings.xml", xxe_xml.encode(encoding))
                    zf.writestr("xl/worksheets/sheet1.xml", "<worksheet><sheetData/></worksheet>")

                with mock.patch.object(openpyxl, "load_workbook") as m_load:
                    with self.assertRaises(ValueError) as ctx:
                        ingestion.extract_xlsx_as_csv_blocks(xxe_buf.getvalue(), filename="utf16_xxe.xlsx")
                    m_load.assert_not_called()
                self.assertIn("DTD/ENTITY", str(ctx.exception))

    def test_non_xml_rels_target_xxe_and_zip_bomb_blocked_before_openpyxl_opens(self) -> None:
        # 1. XXE hidden inside non-.xml member (xl/sharedStrings.dat) referenced via workbook.xml.rels
        dat_xxe_buf = io.BytesIO()
        with zipfile.ZipFile(dat_xxe_buf, "w") as zf:
            zf.writestr(
                "xl/_rels/workbook.xml.rels",
                '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
                '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.dat"/>'
                "</Relationships>",
            )
            zf.writestr("xl/worksheets/sheet1.xml", "<worksheet><sheetData/></worksheet>")
            zf.writestr(
                "xl/sharedStrings.dat",
                '<!DOCTYPE lolz [<!ENTITY lol "EXPANDED_ENTITY">]><sst><si><t>&lol;</t></si></sst>',
            )

        with mock.patch.object(openpyxl, "load_workbook") as m_load:
            with self.assertRaises(ValueError) as ctx_dat_xxe:
                ingestion.extract_xlsx_as_csv_blocks(dat_xxe_buf.getvalue(), filename="dat_xxe.xlsx")
            m_load.assert_not_called()
        self.assertIn("DTD/ENTITY", str(ctx_dat_xxe.exception))

        # 2. ZIP-bomb hidden inside non-.xml member (xl/payload.dat)
        dat_bomb_buf = io.BytesIO()
        with zipfile.ZipFile(dat_bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/worksheets/sheet1.xml", "<worksheet><sheetData/></worksheet>")
            zf.writestr("xl/payload.dat", b"B" * (21 * 1024 * 1024))

        with mock.patch.object(openpyxl, "load_workbook") as m_load:
            with self.assertRaises(ValueError) as ctx_dat_bomb:
                ingestion.extract_xlsx_as_csv_blocks(dat_bomb_buf.getvalue(), filename="dat_bomb.xlsx")
            m_load.assert_not_called()
        self.assertIn("ZIP-bomb", str(ctx_dat_bomb.exception))

    def test_messy_excel_indented_col_b_two_col_banner_hidden_sheet_backticks_and_namespaced_formula(self) -> None:
        import cubit_verifier as cv

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Final_AP"
        # Column A completely blank (indented report starting in Column B) + 2-column metadata banners
        ws["B1"] = "Company:"
        ws["C1"] = "ACME Corp"
        ws["B2"] = "Period:"
        ws["C2"] = "Q4 2026"
        ws["B3"] = "Vendor"
        ws["C3"] = "Amount"
        ws["B4"] = "Alpha ```Note``` LLC"
        ws["C4"] = 10000
        ws["C4"].number_format = "$#,##0.00"
        ws["B5"] = "Beta Labs"
        ws["C5"] = 15000
        ws["C5"].number_format = "$#,##0.00"
        ws["B6"] = "Total"
        ws["C6"] = 99999
        ws["C6"].number_format = "$#,##0.00"

        # Hidden draft sheet that should be skipped so it never pollutes verification
        ws_draft = wb.create_sheet(title="Draft_Scratchpad")
        ws_draft.sheet_state = "hidden"
        ws_draft.append(["Vendor", "Amount"])
        ws_draft.append(["OldDraft", 500000])
        ws_draft.append(["Total", 500000])

        buf = io.BytesIO()
        wb.save(buf)
        wb.close()

        extracted = ingestion.extract_xlsx_as_csv_blocks(buf.getvalue(), filename="messy_ap.xlsx")
        self.assertIn("Company: ACME Corp", extracted)
        self.assertIn("Period: Q4 2026", extracted)
        self.assertIn("Skipped 1 hidden sheet(s)", extracted)
        self.assertNotIn("[Draft_Scratchpad]", extracted)
        self.assertNotIn("OldDraft", extracted)

        # Verifier must see the table cleanly despite Column B indent, 2-col banners, and triple backticks in cell
        rep = cv.run_deterministic_verifiers(extracted)
        sum_hits = [c for c in rep.checks if c.category == "TABLE_SUM_MISMATCH"]
        self.assertEqual(len(sum_hits), 1)
        self.assertAlmostEqual(sum_hits[0].details["actual_sum"], 25000.0, places=2)
        self.assertAlmostEqual(sum_hits[0].details["stated_total"], 99999.0, places=2)

        # Namespaced OOXML formula (<x:c><x:f>...</x:f></x:c>) must be detected by preflight
        ns_buf = io.BytesIO()
        with zipfile.ZipFile(ns_buf, "w") as zf:
            zf.writestr(
                "xl/worksheets/sheet1.xml",
                '<x:worksheet xmlns:x="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                '<x:sheetData><x:row r="1"><x:c r="A1"><x:f>SUM(B1:B2)</x:f></x:c></x:row></x:sheetData>'
                "</x:worksheet>",
            )
        pf = ingestion._preflight_xlsx_archive(ns_buf.getvalue(), filename="namespaced.xlsx")
        self.assertTrue(pf["has_uncached_formulas"])
        self.assertEqual(pf["uncached_formula_count"], 1)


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

            # CLI loader supports .pdf inside allowed root & blocks outside root / secrets
            cli_block = cubit.load_attached_files([str(allowed_pdf)], allowed_root=allowed_root)
            self.assertIn("Attached PDF — msa_renewal.pdf:", cli_block)
            self.assertIn("2026-06-01", cli_block)
            self.assertTrue(pm.has_quantitative_prose_signals(cli_block))
            with self.assertRaises(PermissionError):
                cubit.load_attached_files([str(outside_pdf)], allowed_root=allowed_root)

            # MCP cubit_verify works inside allowed root and blocks outside root
            with mock.patch.dict(os.environ, {"CUBIT_MCP_ALLOWED_ROOT": str(allowed_root)}):
                mcp_res = mcp.dispatch_tool("cubit_verify", {"attach_files": ["msa_renewal.pdf"]})
                self.assertNotIn("error", mcp_res)
                self.assertIn("TABLE_SUM_MISMATCH", mcp_res["categories"])
                self.assertNotIn("CONTRACT_NOTICE_WINDOW_CHECK", mcp_res["categories"])

                mcp_blocked = mcp.dispatch_tool("cubit_verify", {"attach_files": [str(outside_pdf)]})
                self.assertIn("error", mcp_blocked)
                self.assertIn("outside allowed root", mcp_blocked["error"].lower())

    def test_pdf_extracted_char_cap_and_per_page_error_mapped_to_value_error(self) -> None:
        pdf_bytes = _build_minimal_pdf_bytes([
            ["Line one with enough characters to test character truncation cleanly."],
            ["Page two should not be included after the char cap triggers."],
        ])
        out = ingestion.extract_pdf_text_blocks(pdf_bytes, filename="dense.pdf", max_chars=30)
        self.assertIn("[WARNING: PDF 'dense.pdf' extracted text truncated at 30 characters]", out)
        self.assertNotIn("Page two should not be included", out)

        # Simulate a corrupt FlateDecode stream error inside pypdf page.extract_text()
        fake_page = mock.Mock()
        fake_page.extract_text.side_effect = zlib.error("Error -3 while decompressing data")
        fake_reader = mock.Mock()
        fake_reader.is_encrypted = False
        fake_reader.pages = [fake_page]
        with mock.patch.object(pypdf, "PdfReader", return_value=fake_reader):
            with self.assertRaises(ValueError) as ctx_corrupt:
                ingestion.extract_pdf_text_blocks(pdf_bytes, filename="corrupt_page.pdf")
        self.assertIn("Corrupt or unreadable content on page 1", str(ctx_corrupt.exception))

    def test_cli_and_loader_path_sandboxing_and_pre_read_size_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td_root, tempfile.TemporaryDirectory() as td_outside:
            root = pathlib.Path(td_root).resolve()
            outside = pathlib.Path(td_outside).resolve()

            (root / ".env").write_text("GEMINI_API_KEY=secret\n", encoding="utf-8")
            (root / ".gemini_key").write_text("secret-key\n", encoding="utf-8")
            git_dir = root / ".git"
            git_dir.mkdir()
            (git_dir / "config").write_text("[core]\n", encoding="utf-8")
            sub = root / "sub"
            sub.mkdir()
            valid_note = root / "memo.txt"
            valid_note.write_text("Audit this Q4 vendor proposal.", encoding="utf-8")
            outside_file = outside / "secret.txt"
            outside_file.write_text("outside secret", encoding="utf-8")

            # Valid file inside allowed root succeeds
            self.assertEqual(cubit.load_note_file("memo.txt", allowed_root=root), "Audit this Q4 vendor proposal.")
            self.assertIn("Audit this Q4 vendor proposal.", cubit.load_attached_files(["memo.txt"], allowed_root=root))

            # Dotfiles, secret files, traversal ('..'), and outside paths are blocked for BOTH attach and note
            for bad_target in (
                ".env",
                ".gemini_key",
                ".git/config",
                "sub/../memo.txt",
                "../outside.txt",
                str(outside_file),
            ):
                with self.subTest(bad_target=bad_target):
                    with self.assertRaises(PermissionError):
                        cubit.load_attached_files([bad_target], allowed_root=root)
                    with self.assertRaises(PermissionError):
                        cubit.load_note_file(bad_target, allowed_root=root)

            # Pre-read stat().st_size cap blocks oversized .xlsx BEFORE read_bytes() is ever called
            big_xlsx = root / "huge.xlsx"
            big_xlsx.write_bytes(b"0" * 2048)
            with mock.patch.object(pathlib.Path, "read_bytes", side_effect=AssertionError("read_bytes must not run before stat check")):
                with self.assertRaises(ValueError) as ctx_big:
                    ingestion.load_attached_files(
                        [str(big_xlsx)],
                        allowed_root=root,
                        max_xlsx_bytes=1024,
                    )
            self.assertIn("exceeds size cap", str(ctx_big.exception))

            # Bounded stream read truncates oversized text/CSV without reading whole file into RAM
            big_csv = root / "huge.csv"
            big_csv.write_text("A,B\n" + ("1,2\n" * 500), encoding="utf-8")
            out_csv = ingestion.load_attached_files([str(big_csv)], allowed_root=root, max_bytes_per_file=64)
            self.assertIn("truncated at 64 bytes", out_csv)

    def test_owner_password_only_pdf_unlocked_and_page_number_scanned_pdf_warned(self) -> None:
        # 1. Owner-password-only PDF (empty user password, print/edit restriction only) unlocks cleanly
        base_pdf = _build_minimal_pdf_bytes([["Invoice #404: Total due $12,500 on Net 30 terms."]])
        reader_in = pypdf.PdfReader(io.BytesIO(base_pdf))
        writer = pypdf.PdfWriter()
        for page in reader_in.pages:
            writer.add_page(page)
        writer.encrypt(user_password="", owner_password="owner_only_lock", algorithm="RC4-128")
        owner_buf = io.BytesIO()
        writer.write(owner_buf)

        out_unlocked = ingestion.extract_pdf_text_blocks(owner_buf.getvalue(), filename="owner_locked.pdf")
        self.assertIn("Invoice #404", out_unlocked)
        self.assertNotIn("scanned or image-only", out_unlocked)

        # 2. Multi-page scanned PDF containing only page numbers ("1".."5") still emits scanned warning
        page_num_pdf = _build_minimal_pdf_bytes([["1"], ["2"], ["3"], ["4"], ["5"]])
        out_scanned = ingestion.extract_pdf_text_blocks(page_num_pdf, filename="scanned_pages.pdf")
        self.assertIn("[WARNING: PDF appears scanned or image-only; no selectable text extracted]", out_scanned)


if __name__ == "__main__":
    unittest.main()
