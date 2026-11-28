import csv
import io
import json
import re
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile


MAX_TRAINING_CHARS = 20_000
MAX_TRAINING_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 200
SUPPORTED_TRAINING_EXTENSIONS = (".txt", ".md", ".docx", ".pdf")
SUPPORTED_CONTENT_EXTENSIONS = (
    ".txt", ".md", ".docx", ".pdf", ".csv", ".xlsx", ".json",
)
_CSV_FIELD_LIMIT_LOCK = threading.Lock()


@dataclass(frozen=True)
class TrainingDocument:
    name: str
    text: str
    truncated: bool = False


def _decode_text(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("文本编码无法识别，请另存为 UTF-8 后重试")


def _validate_archive(archive, max_bytes):
    total = sum(info.file_size for info in archive.infolist() if not info.is_dir())
    if total > max(20 * 1024 * 1024, max_bytes * 20):
        raise ValueError("压缩文档解压后过大，请减少内容后再试")


def _zip_member(archive, name, max_bytes):
    try:
        info = archive.getinfo(name)
    except KeyError as exc:
        raise ValueError("文档结构不完整，无法读取正文") from exc
    if info.file_size > max(20 * 1024 * 1024, max_bytes * 5):
        raise ValueError("文档内部文件过大，无法安全读取")
    return archive.read(name)


def _docx_text(path, max_bytes):
    try:
        with ZipFile(path) as archive:
            _validate_archive(archive, max_bytes)
            root = ET.fromstring(_zip_member(archive, "word/document.xml", max_bytes))
    except (BadZipFile, KeyError, ET.ParseError) as exc:
        raise ValueError("Word 文档无法读取，请使用标准 .docx 文件") from exc
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    lines = []
    for paragraph in root.iter(namespace + "p"):
        parts = []
        for node in paragraph.iter():
            if node.tag == namespace + "t":
                parts.append(node.text or "")
            elif node.tag == namespace + "tab":
                parts.append("\t")
            elif node.tag in {namespace + "br", namespace + "cr"}:
                parts.append("\n")
        text = "".join(parts).strip()
        if text:
            lines.append(text)
    return "\n".join(lines)


def _pdf_text(path, max_chars):
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("当前程序缺少 PDF 读取组件，请更新程序") from exc
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("PDF 已加密，请先解除密码保护")
        parts = []
        total = 0
        truncated = False
        for index, page in enumerate(reader.pages):
            if index >= MAX_PDF_PAGES:
                truncated = True
                break
            part = (page.extract_text() or "").strip()
            if not part:
                continue
            remaining = max_chars - total
            if len(part) > remaining:
                if remaining > 0:
                    parts.append(part[:remaining])
                total = max_chars
                truncated = True
                break
            parts.append(part)
            total += len(part)
            if total >= max_chars:
                truncated = True
                break
        if truncated and parts:
            parts.append("[PDF 页数或内容过长，已截取]")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("PDF 无法读取，请使用文字版 PDF 或转为 Word/文本") from exc
    return "\n\n".join(part for part in parts if part), truncated


def _csv_text(path, max_bytes):
    text = _decode_text(path.read_bytes())
    rows = []
    with _CSV_FIELD_LIMIT_LOCK:
        previous_limit = csv.field_size_limit()
        csv.field_size_limit(max(1024, int(max_bytes)))
        try:
            for index, row in enumerate(csv.reader(io.StringIO(text))):
                if index >= 50_000:
                    rows.append("[表格行数过多，已截取前 50,000 行]")
                    break
                rows.append("\t".join(cell.strip() for cell in row).rstrip())
        except csv.Error as exc:
            raise ValueError("CSV 字段过大或格式无效，请减少内容后重试") from exc
        finally:
            csv.field_size_limit(previous_limit)
    return "\n".join(rows)


def _json_text(path):
    text = _decode_text(path.read_bytes())
    try:
        payload = json.loads(text)
        return json.dumps(payload, ensure_ascii=False, indent=2)
    except json.JSONDecodeError as exc:
        raise ValueError("JSON 文件格式无效") from exc
    except RecursionError as exc:
        raise ValueError("JSON 层级过深，无法安全读取") from exc


def _column_index(reference):
    letters = re.match(r"[A-Za-z]+", reference or "")
    if not letters:
        return 0
    value = 0
    for character in letters.group(0).upper():
        value = value * 26 + ord(character) - ord("A") + 1
    return value


def _xlsx_text(path, max_bytes):
    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_namespace = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    package_rel_namespace = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    try:
        with ZipFile(path) as archive:
            _validate_archive(archive, max_bytes)
            shared = []
            if "xl/sharedStrings.xml" in archive.namelist():
                root = ET.fromstring(_zip_member(archive, "xl/sharedStrings.xml", max_bytes))
                for item in root.findall(namespace + "si"):
                    shared.append("".join(node.text or "" for node in item.iter(namespace + "t")))

            targets = {}
            if "xl/_rels/workbook.xml.rels" in archive.namelist():
                rels = ET.fromstring(
                    _zip_member(archive, "xl/_rels/workbook.xml.rels", max_bytes))
                for relation in rels.findall(package_rel_namespace + "Relationship"):
                    target = relation.attrib.get("Target", "")
                    if relation.attrib.get("TargetMode") == "External":
                        continue
                    target = target.lstrip("/")
                    if not target.startswith("xl/"):
                        target = "xl/" + target
                    targets[relation.attrib.get("Id", "")] = target

            workbook = ET.fromstring(_zip_member(archive, "xl/workbook.xml", max_bytes))
            sheets = []
            for sheet in workbook.findall(".//" + namespace + "sheet"):
                name = sheet.attrib.get("name", "工作表")
                relation_id = sheet.attrib.get(rel_namespace + "id", "")
                target = targets.get(relation_id, "")
                if target and target in archive.namelist():
                    sheets.append((name, target))
            if not sheets:
                fallback = sorted(
                    (name for name in archive.namelist()
                     if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)),
                    key=lambda name: int(re.search(r"(\d+)\.xml$", name).group(1)),
                )
                sheets = [(f"工作表 {index}", name)
                          for index, name in enumerate(fallback, 1)]
            if not sheets:
                raise ValueError("Excel 文件中没有可读取的工作表")

            output = []
            for name, target in sheets:
                root = ET.fromstring(_zip_member(archive, target, max_bytes))
                output.append(f"【{name}】")
                for row in root.findall(".//" + namespace + "row"):
                    values = {}
                    maximum_column = 0
                    for cell in row.findall(namespace + "c"):
                        column = _column_index(cell.attrib.get("r", ""))
                        if not column:
                            continue
                        maximum_column = max(maximum_column, column)
                        cell_type = cell.attrib.get("t", "")
                        if cell_type == "inlineStr":
                            value = "".join(
                                node.text or "" for node in cell.iter(namespace + "t"))
                        else:
                            node = cell.find(namespace + "v")
                            value = node.text if node is not None and node.text else ""
                            if cell_type == "s" and value:
                                try:
                                    value = shared[int(value)]
                                except (ValueError, IndexError):
                                    value = ""
                            elif cell_type == "b":
                                value = "TRUE" if value == "1" else "FALSE"
                        values[column] = value.replace("\x00", "").strip()
                    if maximum_column:
                        width = min(maximum_column, 200)
                        line = "\t".join(values.get(index, "")
                                         for index in range(1, width + 1)).rstrip()
                        if line:
                            output.append(line)
            return "\n".join(output)
    except (BadZipFile, KeyError, ET.ParseError) as exc:
        raise ValueError("Excel 文件无法读取，请使用标准 .xlsx 文件") from exc


def _normalize_text(text, max_chars):
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.splitlines()]
    text = "\n".join(lines).strip()
    if not text:
        raise ValueError("未提取到文字；扫描版 PDF 请先做 OCR 或转为 Word/文本")
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars] + f"\n\n[内容过长，已截取前 {max_chars} 字符]"
    return text, truncated


def load_document(
    path,
    *,
    max_bytes=MAX_TRAINING_BYTES,
    max_chars=MAX_TRAINING_CHARS,
    extensions=SUPPORTED_CONTENT_EXTENSIONS,
):
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in extensions:
        supported = "、".join(extensions)
        raise ValueError(f"不支持的文件类型，仅支持：{supported}")
    try:
        size = source.stat().st_size
    except OSError as exc:
        raise ValueError("文件无法读取或已经不存在") from exc
    if size == 0:
        raise ValueError("文件内容为空")
    if size > max_bytes:
        raise ValueError(f"文件不能超过 {max_bytes // (1024 * 1024)} MB")
    parser_truncated = False
    try:
        if suffix in {".txt", ".md"}:
            text = _decode_text(source.read_bytes())
        elif suffix == ".docx":
            text = _docx_text(source, max_bytes)
        elif suffix == ".pdf":
            text, parser_truncated = _pdf_text(source, max_chars)
        elif suffix == ".csv":
            text = _csv_text(source, max_bytes)
        elif suffix == ".xlsx":
            text = _xlsx_text(source, max_bytes)
        else:
            text = _json_text(source)
    except OSError as exc:
        raise ValueError("文件无法读取，请确认文件已下载完成") from exc
    text, truncated = _normalize_text(text, max_chars)
    return TrainingDocument(source.name, text, truncated or parser_truncated)


def load_training_document(path):
    return load_document(
        path,
        max_bytes=MAX_TRAINING_BYTES,
        max_chars=MAX_TRAINING_CHARS,
        extensions=SUPPORTED_TRAINING_EXTENSIONS,
    )
