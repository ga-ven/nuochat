from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import tempfile
import unicodedata
import zipfile
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from xml.sax.saxutils import escape as xml_escape

from .config import AppConfig, default_config_path


LANGUAGE_EXTENSIONS = {
    "python": ".py", "py": ".py",
    "javascript": ".js", "js": ".js",
    "typescript": ".ts", "ts": ".ts",
    "tsx": ".tsx", "jsx": ".jsx",
    "java": ".java", "c": ".c", "cpp": ".cpp", "c++": ".cpp",
    "csharp": ".cs", "c#": ".cs", "go": ".go", "rust": ".rs",
    "ruby": ".rb", "php": ".php", "swift": ".swift",
    "kotlin": ".kt", "scala": ".scala", "sql": ".sql",
    "html": ".html", "css": ".css", "scss": ".scss",
    "json": ".json", "yaml": ".yaml", "yml": ".yml",
    "toml": ".toml", "xml": ".xml", "markdown": ".md", "md": ".md",
    "text": ".txt", "txt": ".txt", "csv": ".csv",
    "word": ".docx", "doc": ".docx", "docx": ".docx",
}
ALLOWED_EXTENSIONS = set(LANGUAGE_EXTENSIONS.values()) | {
    ".h", ".hpp", ".csproj", ".sln", ".vue", ".svelte", ".ini",
    ".cfg", ".conf", ".env.example", ".gitignore", ".dockerfile",
}
_ALLOWED_EXTENSIONS_ORDERED = tuple(sorted(ALLOWED_EXTENSIONS, key=len, reverse=True))
BLOCKED_EXTENSIONS = {
    ".exe", ".com", ".scr", ".bat", ".cmd", ".msi", ".dll",
    ".vbs", ".vbe", ".wsf", ".wsh", ".ps1", ".reg", ".lnk",
    ".jar", ".app", ".deb", ".rpm", ".dmg", ".iso",
}
WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}
_FILE_INTENT = re.compile(
    r"(?:生成|创建|输出|导出|保存|打包|写|做|来).{0,32}"
    r"(?:文件|附件|文档|代码文件|脚本文件|脚本|程序|项目|word|docx?)"
    r"|(?:文件|附件|文档|word|docx?).{0,16}"
    r"(?:形式|发送|给我|发我|下载|保存|生成|创建)"
    r"|(?:代码|脚本|程序|项目|回复|内容).{0,16}"
    r"(?:形式|保存|导出|打包|发送|给我|发我)"
    r"|(?:完整|整个|全部).{0,8}(?:代码|脚本|项目)"
    r"|(?:word|docx?).{0,16}(?:作文|文章|文档|文件|附件)",
    re.IGNORECASE,
)
_WORD_INTENT = re.compile(r"word|docx?", re.IGNORECASE)
_DOCUMENT_INTENT = re.compile(r"文档", re.IGNORECASE)
_CODE_FILE_INTENT = re.compile(
    r"代码|脚本|程序|项目|python|javascript|typescript|java|c\+\+|c#|csharp"
    r"|golang|\bgo\b|rust|ruby|php|swift|kotlin|scala|sql|html|css",
    re.IGNORECASE,
)
_CLARIFICATION_REPLY = re.compile(
    r"(?:请|麻烦).{0,16}(?:告诉我|提供|说明|描述|明确|补充|发送)"
    r"|(?:请问|能否).{0,30}[?？]"
    r"|(?:你需要|您需要|你想|您想).{0,20}(?:什么|哪些|哪)",
    re.IGNORECASE,
)
_REFUSAL_REPLY = re.compile(
    r"(?:无法|不能|不会|不支持|拒绝).{0,32}"
    r"(?:生成|创建|发送|提供|输出).{0,24}"
    r"(?:文件|附件|文档|二进制|word|docx?)"
    r"|(?:抱歉|对不起).{0,48}(?:无法|不能|不会|不支持|拒绝)",
    re.IGNORECASE,
)
_FILE_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:文件|附件|File|Filename)\s*[:：]\s*(.+?)\s*$",
    re.IGNORECASE,
)
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_INFO_FILENAME = re.compile(
    r"\b(?:filename|file|name)\s*[=:]\s*[\"']?([^\"'\s]+)",
    re.IGNORECASE,
)


def has_file_intent(text: str) -> bool:
    return bool(_FILE_INTENT.search(text or ""))


def requests_word_document(text: str) -> bool:
    value = text or ""
    return bool(
        _WORD_INTENT.search(value)
        or (_DOCUMENT_INTENT.search(value) and _FILE_INTENT.search(value))
    )


def is_file_refusal(text: str) -> bool:
    return bool(_REFUSAL_REPLY.search(text or ""))


class DeliveryError(RuntimeError):
    pass


@dataclass(frozen=True)
class CodeBlock:
    content: str
    language: str
    filename: str
    line_count: int
    start: int
    end: int
    heading_index: int | None = None


@dataclass(frozen=True)
class OutboundArtifact:
    path: Path
    filename: str
    size: int
    sha256: str
    language: str = ""

    @property
    def summary(self) -> str:
        return f"{self.filename}（{format_bytes(self.size)}）"


@dataclass(frozen=True)
class DeliveryPlan:
    caption: str
    artifacts: tuple[OutboundArtifact, ...] = ()

    @property
    def artifact_summary(self) -> str:
        return "；".join(artifact.summary for artifact in self.artifacts)


@dataclass(frozen=True)
class _PreparedFile:
    relative_path: str
    content: str
    language: str


def default_generated_files_dir() -> Path:
    return default_config_path().parent / "generated-files"


def format_bytes(size: int) -> str:
    value = max(0, int(size))
    if value < 1024:
        return f"{value} B"
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} KB"
    return f"{value / (1024 * 1024):.1f} MB"


def normalize_artifact_name(name: str) -> str:
    value = unicodedata.normalize("NFKC", str(name or "")).casefold()
    return re.sub(r"\s+", "", value)


def _safe_segment(value: str, fallback: str) -> str:
    candidate = unicodedata.normalize("NFC", str(value or "")).strip()
    candidate = re.sub(r"[<>:\"/\\|?*\x00-\x1f]", "_", candidate)
    candidate = candidate.strip().rstrip(" .")
    if not candidate or candidate in {".", ".."}:
        candidate = fallback
    stem, extension = os.path.splitext(candidate)
    if stem.upper() in WINDOWS_RESERVED:
        stem = "_" + stem
    candidate = stem + extension
    while len(candidate.encode("utf-8")) > 160:
        if len(stem.encode("utf-8")) <= 1:
            break
        stem = stem[:-1]
        candidate = stem + extension
    return candidate or fallback


def _safe_relative_path(value: str, fallback: str) -> str:
    raw = unicodedata.normalize("NFC", str(value or "")).replace("\\", "/")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raw = raw.rsplit("/", 1)[-1]
    parts = []
    for part in PurePosixPath(raw).parts:
        if part in {"", ".", "/"}:
            continue
        if part == "..":
            part = "_up_"
        parts.append(_safe_segment(part, "item"))
        if len(parts) >= 5:
            break
    if not parts:
        parts = [_safe_segment(fallback, "file.txt")]
    return "/".join(parts)


def _coerce_relative_path(value: str, language: str, fallback: str) -> str:
    relative = _safe_relative_path(value, fallback)
    parent, _, filename = relative.rpartition("/")
    filename = _coerce_filename(filename, language, fallback)
    return f"{parent}/{filename}" if parent else filename


def _allowed_extension(name: str) -> str:
    lowered = name.casefold()
    return next(
        (extension for extension in _ALLOWED_EXTENSIONS_ORDERED
         if lowered.endswith(extension)),
        "",
    )


def _coerce_filename(value: str, language: str, fallback: str) -> str:
    raw = str(value or "").replace("\\", "/").rsplit("/", 1)[-1]
    candidate = _safe_segment(raw or fallback, fallback)
    extension = _allowed_extension(candidate)
    detected_extension = extension or os.path.splitext(candidate)[1].casefold()
    fallback_extension = LANGUAGE_EXTENSIONS.get(language.casefold(), ".txt")
    if fallback_extension in BLOCKED_EXTENSIONS:
        fallback_extension = ".txt"
    if detected_extension == ".doc":
        extension = ".docx"
    elif extension not in ALLOWED_EXTENSIONS:
        extension = fallback_extension
    stem = candidate[:-len(detected_extension)] if detected_extension else candidate
    return _safe_segment(stem + extension, fallback)


def _parse_code_blocks(text: str) -> list[CodeBlock]:
    lines = text.splitlines()
    blocks = []
    index = 0
    while index < len(lines):
        opening = _FENCE.match(lines[index])
        if not opening:
            index += 1
            continue
        fence, info = opening.groups()
        marker = fence[0]
        closing = re.compile(
            r"^[ \t]*" + re.escape(marker) + r"{" + str(len(fence)) + r",}[ \t]*$"
        )
        end = index + 1
        while end < len(lines) and not closing.match(lines[end]):
            end += 1
        if end >= len(lines):
            index += 1
            continue
        content = "\n".join(lines[index + 1:end])
        info = (info or "").strip()
        filename = ""
        match = _INFO_FILENAME.search(info)
        if match:
            filename = match.group(1)
        tokens = info.split()
        language = tokens[0].casefold() if tokens else ""
        if not filename and tokens and "." in tokens[0] \
                and tokens[0].casefold() not in LANGUAGE_EXTENSIONS:
            filename = tokens[0]
            language = ""
        heading_index = None
        previous = index - 1
        while previous >= 0 and not lines[previous].strip():
            previous -= 1
        if previous >= 0:
            heading = _FILE_HEADING.match(lines[previous])
            if heading and not filename:
                filename = heading.group(1).strip().strip("`")
                heading_index = previous
        blocks.append(CodeBlock(
            content=content,
            language=language,
            filename=filename,
            line_count=sum(1 for line in content.splitlines() if line.strip()),
            start=index,
            end=end,
            heading_index=heading_index,
        ))
        index = end + 1
    return blocks


def _normalize_caption(text: str, limit: int = 1600) -> str:
    caption = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if len(caption) > limit:
        caption = caption[:limit].rstrip() + "\n\n（完整内容已整理为附件。）"
    return caption


def _prepared_files(
    blocks: list[CodeBlock], config: AppConfig,
) -> list[_PreparedFile]:
    prepared = []
    used_names = set()
    total = len(blocks)
    for index, block in enumerate(blocks, 1):
        suffix = "" if total == 1 else f"_{index}"
        fallback = f"generated_code{suffix}{LANGUAGE_EXTENSIONS.get(block.language, '.txt')}"
        relative_path = _coerce_relative_path(block.filename, block.language, fallback)
        parent, _, filename = relative_path.rpartition("/")
        extension = _allowed_extension(filename)
        stem = filename[:-len(extension)] if extension else filename
        counter = 2
        while filename.casefold() in used_names:
            filename = f"{stem}_{counter}{extension}"
            relative_path = f"{parent}/{filename}" if parent else filename
            counter += 1
        used_names.add(filename.casefold())
        content = block.content
        if content and not content.endswith("\n"):
            content += "\n"
        prepared.append(_PreparedFile(relative_path, content, block.language))
    return prepared


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(128 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_atomic(path: Path, content: str) -> None:
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


_DOCX_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""
_DOCX_ROOT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""


def _docx_plain_text(text: str) -> str:
    value = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"<[^>]+>", "", value)
    value = re.sub(r"[`*_~]", "", value)
    value = re.sub(r"[ \t]+", " ", value).strip()
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value)


def _docx_paragraph(kind: str, text: str) -> str:
    text = _docx_plain_text(text)
    if not text:
        return ""
    paragraph_properties = ""
    run_properties = (
        '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Microsoft YaHei"/>'
        '<w:sz w:val="22"/><w:szCs w:val="22"/>'
    )
    if kind == "title":
        paragraph_properties = '<w:pPr><w:jc w:val="center"/><w:spacing w:after="360"/></w:pPr>'
        run_properties += '<w:b/><w:sz w:val="36"/><w:szCs w:val="36"/>'
    elif kind == "heading1":
        paragraph_properties = '<w:pPr><w:spacing w:before="240" w:after="120"/></w:pPr>'
        run_properties += '<w:b/><w:sz w:val="32"/><w:szCs w:val="32"/>'
    elif kind == "heading2":
        paragraph_properties = '<w:pPr><w:spacing w:before="200" w:after="100"/></w:pPr>'
        run_properties += '<w:b/><w:sz w:val="28"/><w:szCs w:val="28"/>'
    elif kind == "heading3":
        paragraph_properties = '<w:pPr><w:spacing w:before="160" w:after="80"/></w:pPr>'
        run_properties += '<w:b/><w:sz w:val="24"/><w:szCs w:val="24"/>'
    elif kind == "bullet":
        paragraph_properties = '<w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr>'
        text = "• " + text
    elif kind == "number":
        paragraph_properties = '<w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr>'
    return (
        f"<w:p>{paragraph_properties}<w:r><w:rPr>{run_properties}</w:rPr>"
        f'<w:t xml:space="preserve">{xml_escape(text)}</w:t></w:r></w:p>'
    )


def _docx_document_xml(content: str) -> str:
    paragraphs = []
    for raw in (content or "").replace("\r\n", "\n").replace("\r", "\n").splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", line)
        bullet = re.match(r"^[-*+]\s+(.+)$", line)
        numbered = re.match(r"^\d+[.)]\s+(.+)$", line)
        if heading:
            level = len(heading.group(1))
            kind = "title" if level == 1 and not paragraphs else f"heading{min(level, 3)}"
            paragraphs.append(_docx_paragraph(kind, heading.group(2)))
        elif bullet:
            paragraphs.append(_docx_paragraph("bullet", bullet.group(1)))
        elif numbered:
            paragraphs.append(_docx_paragraph("number", line))
        else:
            paragraphs.append(_docx_paragraph("normal", line))
    if not paragraphs:
        paragraphs.append(_docx_paragraph("normal", content or ""))
    body = "".join(paragraphs)
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}"
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
        'w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>'
        "</w:sectPr></w:body></w:document>"
    )


def _docx_bytes(content: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", _DOCX_CONTENT_TYPES.encode("utf-8"))
        archive.writestr("_rels/.rels", _DOCX_ROOT_RELS.encode("utf-8"))
        archive.writestr(
            "word/document.xml", _docx_document_xml(content).encode("utf-8"),
        )
    return buffer.getvalue()


def _write_docx_atomic(path: Path, content: str) -> None:
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(_docx_bytes(content))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_zip_atomic(path: Path, files: list[_PreparedFile]) -> None:
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    os.close(handle)
    try:
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True,
        ) as archive:
            for item in files:
                relative = _safe_relative_path(item.relative_path, item.relative_path)
                if not _allowed_extension(relative):
                    relative += LANGUAGE_EXTENSIONS.get(item.language, ".txt")
                if relative.casefold().endswith(".docx"):
                    archive.writestr(relative, _docx_bytes(item.content))
                else:
                    archive.writestr(relative, item.content.encode("utf-8"))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _artifact(path: Path, language: str = "") -> OutboundArtifact:
    return OutboundArtifact(
        path=path,
        filename=path.name,
        size=path.stat().st_size,
        sha256=_sha256(path),
        language=language,
    )


def _write_artifacts(
    root: Path, request_id: str, files: list[_PreparedFile], config: AppConfig,
) -> tuple[OutboundArtifact, ...]:
    total_bytes = sum(len(item.content.encode("utf-8")) for item in files)
    if any(len(item.content.encode("utf-8")) > config.file_max_bytes for item in files):
        raise DeliveryError("附件内容超过单文件大小上限")
    if total_bytes > config.file_max_bytes * config.file_max_items:
        raise DeliveryError("附件总大小超过上限")
    safe_request_id = re.sub(r"[^A-Za-z0-9_-]", "_", request_id) or "request"
    request_dir = root / safe_request_id
    request_dir.mkdir(parents=True, exist_ok=False)
    try:
        preserve_paths = any("/" in item.relative_path for item in files)
        if len(files) > config.file_max_items or (len(files) > 1 and preserve_paths):
            target = request_dir / "generated_files.zip"
            _write_zip_atomic(target, files)
            artifacts = (_artifact(target, "zip"),)
        else:
            artifacts = []
            for item in files:
                target = request_dir / item.relative_path
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.name.casefold().endswith(".docx"):
                    _write_docx_atomic(target, item.content)
                else:
                    _write_text_atomic(target, item.content)
                artifacts.append(_artifact(target, item.language))
            artifacts = tuple(artifacts)
        if any(artifact.size > config.file_max_bytes for artifact in artifacts):
            raise DeliveryError("附件内容超过单文件大小上限")
        if sum(artifact.size for artifact in artifacts) > config.file_max_bytes * config.file_max_items:
            raise DeliveryError("附件总大小超过上限")
        return artifacts
    except Exception:
        shutil.rmtree(request_dir, ignore_errors=True)
        raise


def build_delivery_plan(
    reply_text: str,
    source_text: str,
    config: AppConfig,
    request_id: str,
    root: Path | None = None,
) -> DeliveryPlan:
    text = (reply_text or "").strip()
    if not text or not config.file_delivery_enabled:
        return DeliveryPlan(text)
    blocks = _parse_code_blocks(text)
    explicit = has_file_intent(source_text or "")
    selected_threshold = max(10, config.file_code_lines // 2)
    long_code = bool(blocks) and (
        max(block.line_count for block in blocks) >= config.file_code_lines
        or (
            len(text) >= config.file_reply_chars
            and max(block.line_count for block in blocks) >= selected_threshold
        )
    )
    if not blocks and not explicit:
        return DeliveryPlan(text)
    if not explicit and not long_code:
        return DeliveryPlan(text)
    if not blocks and (
        _CODE_FILE_INTENT.search(source_text or "")
        or (len(text) <= 300 and _CLARIFICATION_REPLY.search(text))
        or is_file_refusal(text)
    ):
        # 代码请求只收到追问、说明或拒绝时，不能把普通句子伪装成代码附件。
        return DeliveryPlan(text)
    if not blocks:
        word_document = requests_word_document(source_text or "")
        filename = "回复.docx" if word_document else "回复.txt"
        language = "docx" if word_document else "text"
        files = [_PreparedFile(filename, text + ("" if text.endswith("\n") else "\n"), language)]
        caption = "已整理成附件，请查收。"
    else:
        selected = blocks if explicit else [
            block for block in blocks if block.line_count >= selected_threshold
        ]
        if not selected:
            return DeliveryPlan(text)
        if requests_word_document(source_text or "") and len(selected) == 1:
            block = selected[0]
            raw_name = (block.filename or "回复.docx").replace("\\", "/")
            if not block.filename or not raw_name.casefold().endswith((".docx", ".doc")):
                parent, _, basename = raw_name.rpartition("/")
                stem = os.path.splitext(basename)[0] or "回复"
                raw_name = f"{parent}/{stem}.docx" if parent else f"{stem}.docx"
                selected = [replace(block, filename=raw_name, language="docx")]
        skipped = set()
        for block in selected:
            skipped.update(range(block.start, block.end + 1))
            if block.heading_index is not None:
                skipped.add(block.heading_index)
        lines = text.splitlines()
        caption = _normalize_caption("\n".join(
            line for index, line in enumerate(lines) if index not in skipped
        ))
        if not caption:
            caption = "已整理成附件，请查收。"
        files = _prepared_files(selected, config)
    directory = Path(root) if root is not None else default_generated_files_dir()
    try:
        artifacts = _write_artifacts(directory, request_id, files, config)
    except DeliveryError:
        raise
    except Exception as error:
        raise DeliveryError(f"附件生成失败：{type(error).__name__}") from error
    return DeliveryPlan(caption=caption, artifacts=artifacts)


def purge_expired_artifacts(
    root: Path,
    retention_hours: float,
    protected_paths=(),
    now: datetime | None = None,
) -> int:
    directory = Path(root)
    if not directory.is_dir():
        return 0
    protected_roots = {Path(path).resolve().parent for path in protected_paths}
    cutoff = (now or datetime.now().astimezone()).timestamp() - max(0, retention_hours) * 3600
    removed = 0
    for child in directory.iterdir():
        try:
            if child.resolve() in protected_roots:
                continue
            if child.is_symlink():
                if child.lstat().st_mtime < cutoff:
                    child.unlink()
                    removed += 1
                continue
            if not child.is_dir() or child.stat().st_mtime >= cutoff:
                continue
            shutil.rmtree(child)
            removed += 1
        except OSError:
            continue
    return removed
