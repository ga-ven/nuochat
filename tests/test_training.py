import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

from nuochat.training import (
    MAX_PDF_PAGES, MAX_TRAINING_CHARS, load_document, load_training_document,
)


def _write_text_pdf(path):
    stream = b"BT /F1 12 Tf 20 100 Td (Course fee is 99 yuan.) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    data = b"%PDF-1.4\n"
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(data)
    data += f"xref\n0 {len(objects) + 1}\n".encode()
    data += b"0000000000 65535 f \n"
    for offset in offsets:
        data += f"{offset:010d} 00000 n \n".encode()
    data += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(data)


class TrainingDocumentTests(unittest.TestCase):
    def test_plain_text_and_gbk(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "工作资料.txt"
            path.write_text("课程咨询先确认年级。", encoding="utf-8")
            self.assertEqual(load_training_document(path).text, "课程咨询先确认年级。")
            path.write_bytes("收费必须核实。".encode("gb18030"))
            self.assertEqual(load_training_document(path).text, "收费必须核实。")

    def test_docx_paragraphs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "工作资料.docx"
            xml = (
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body><w:p><w:r><w:t>先问年级</w:t></w:r></w:p>'
                '<w:p><w:r><w:t>不确定时转人工</w:t></w:r></w:p></w:body></w:document>'
            )
            with ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", xml)
            self.assertEqual(load_training_document(path).text, "先问年级\n不确定时转人工")

    def test_pdf_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "工作资料.pdf"
            _write_text_pdf(path)
            self.assertIn("Course fee is 99 yuan.", load_training_document(path).text)

    def test_pdf_page_work_is_bounded(self):
        calls = []

        class TextPage:
            def extract_text(self):
                calls.append(1)
                return "x"

        reader = Mock(is_encrypted=False, pages=[TextPage() for _ in range(MAX_PDF_PAGES + 1)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "多页.pdf"
            path.write_bytes(b"%PDF-1.4")
            with patch("pypdf.PdfReader", return_value=reader):
                document = load_document(path)
        self.assertEqual(len(calls), MAX_PDF_PAGES)
        self.assertTrue(document.truncated)
        self.assertIn("PDF 页数或内容过长", document.text)

    def test_pdf_extracted_character_work_is_bounded(self):
        calls = []

        class TextPage:
            def extract_text(self):
                calls.append(1)
                return "x" * 10

        reader = Mock(is_encrypted=False, pages=[TextPage() for _ in range(MAX_PDF_PAGES)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "长页.pdf"
            path.write_bytes(b"%PDF-1.4")
            with patch("pypdf.PdfReader", return_value=reader):
                document = load_document(path, max_chars=25)
        self.assertEqual(len(calls), 3)
        self.assertTrue(document.truncated)
        self.assertLess(len(document.text), 100)

    def test_long_document_is_truncated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "工作资料.md"
            path.write_text("培" * (MAX_TRAINING_CHARS + 100), encoding="utf-8")
            document = load_training_document(path)
            self.assertTrue(document.truncated)
            self.assertIn("已截取前", document.text)
            self.assertLess(len(document.text), MAX_TRAINING_CHARS + 100)

    def test_csv_rows_are_preserved_as_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "课程.csv"
            path.write_text("年级,科目,费用\n三年级,数学,99\n", encoding="utf-8-sig")
            from nuochat.training import load_document
            text = load_document(path).text
            self.assertIn("年级\t科目\t费用", text)
            self.assertIn("三年级\t数学\t99", text)

    def test_large_csv_field_is_bounded_by_document_size(self):
        previous_limit = csv.field_size_limit()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "大字段.csv"
            path.write_text("x" * 200_000, encoding="utf-8")
            document = load_document(path)
        self.assertEqual(csv.field_size_limit(), previous_limit)
        self.assertTrue(document.truncated)
        self.assertTrue(document.text.startswith("x"))

    def test_csv_parser_errors_are_normalized(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "损坏.csv"
            path.write_text("a,b", encoding="utf-8")
            with patch("nuochat.training.csv.reader", side_effect=csv.Error("invalid")):
                with self.assertRaisesRegex(ValueError, "CSV"):
                    load_document(path)

    def test_deep_json_is_rejected_without_recursion_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "深层.json"
            path.write_text("[" * 2_000 + "0" + "]" * 2_000, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "层级过深"):
                load_document(path)

    def test_xlsx_shared_strings_and_inline_cells_are_read(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "课程.xlsx"
            namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
            rel_namespace = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
            workbook = (
                f'<workbook xmlns="{namespace}" xmlns:r="{rel_namespace}">'
                '<sheets><sheet name="课程表" sheetId="1" r:id="rId1"/></sheets></workbook>'
            ).encode()
            rels = (
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" '
                'Target="worksheets/sheet1.xml" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"/>'
                '</Relationships>'
            ).encode()
            shared = (
                f'<sst xmlns="{namespace}"><si><t>费用</t></si></sst>'
            ).encode()
            sheet = (
                f'<worksheet xmlns="{namespace}"><sheetData>'
                '<row r="1"><c r="A1" t="inlineStr"><is><t>年级</t></is></c>'
                '<c r="B1" t="s"><v>0</v></c></row>'
                '<row r="2"><c r="A2" t="inlineStr"><is><t>三年级</t></is></c>'
                '<c r="B2"><v>99</v></c></row>'
                '</sheetData></worksheet>'
            ).encode()
            with ZipFile(path, "w") as archive:
                archive.writestr("xl/workbook.xml", workbook)
                archive.writestr("xl/_rels/workbook.xml.rels", rels)
                archive.writestr("xl/sharedStrings.xml", shared)
                archive.writestr("xl/worksheets/sheet1.xml", sheet)
            from nuochat.training import load_document
            text = load_document(path).text
            self.assertIn("【课程表】", text)
            self.assertIn("年级\t费用", text)
            self.assertIn("三年级\t99", text)

    def test_empty_and_unsupported_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            empty = Path(directory) / "empty.txt"
            empty.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_training_document(empty)
            unsupported = Path(directory) / "training.exe"
            unsupported.write_bytes(b"not a document")
            with self.assertRaises(ValueError):
                load_training_document(unsupported)


if __name__ == "__main__":
    unittest.main()
