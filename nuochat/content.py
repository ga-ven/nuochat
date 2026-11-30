import ipaddress
import json
import os
import queue
import re
import socket
import stat as stat_module
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
import httpcore

from . import __version__
from .delivery import ALLOWED_EXTENSIONS
from .training import SUPPORTED_CONTENT_EXTENSIONS, load_document


_MAX_FILE_SCAN_ENTRIES = 30_000
FILE_DOWNLOAD_STABLE_SECONDS = 1.0

_URL_PATTERN = re.compile(
    r"https?://[^\s<>\"'，。；！？、（）【】《》\u3400-\u4dbf\u4e00-\u9fff]+",
    re.IGNORECASE,
)
_FILE_EXTENSIONS = ALLOWED_EXTENSIONS | {
    ".doc", ".docx", ".pdf", ".zip", ".rar", ".7z", ".exe", ".msi",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp3", ".mp4",
}
_FILE_EXTENSION_PATTERN = "|".join(
    re.escape(extension.lstrip("."))
    for extension in sorted(_FILE_EXTENSIONS, key=len, reverse=True)
)
_FILE_PATTERN = re.compile(
    r"(?<![\w/\\])([^\s/\\:：*?\"<>|，。；！？、（）【】《》]*?\."
    + "(?:" + _FILE_EXTENSION_PATTERN + ")"
    + r")(?=$|\s|[，。；！？、）】》])",
    re.IGNORECASE,
)
_SIZE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(KB|K|MB|M|GB|G|B|字节)(?=$|\s|[，。；！？、）】》])",
    re.IGNORECASE,
)
_ARTICLE_MARKERS = ("公众号文章", "来自公众号", "阅读全文", "点击查看全文")
_BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt",
    "figcaption", "figure", "footer", "h1", "h2", "h3", "h4", "h5", "h6", "header",
    "hr", "li", "main", "nav", "ol", "p", "pre", "section", "table", "td", "th",
    "tr", "ul",
}
_SKIP_TAGS = {"script", "style", "noscript", "svg", "canvas", "iframe", "template"}


@dataclass(frozen=True)
class ContentReference:
    kind: str
    title: str
    text: str
    source: str
    status: str = "ok"
    truncated: bool = False
    detail: str = ""


@dataclass(frozen=True)
class FileHint:
    name: str
    size_bytes: int = 0
    size_label: str = ""
    size_tolerance_bytes: int = 0


def extract_urls(text):
    found = []
    seen = set()
    for match in _URL_PATTERN.finditer(text or ""):
        url = match.group(0).rstrip(".,;:!?)]}，。；！？、）】》")
        if url not in seen:
            seen.add(url)
            found.append(url)
    return found


def _size_in_bytes(value, unit):
    number = float(value)
    normalized = unit.upper()
    if normalized in {"B", "字节"}:
        return int(number)
    if normalized in {"K", "KB"}:
        return int(number * 1024)
    if normalized in {"M", "MB"}:
        return int(number * 1024 ** 2)
    return int(number * 1024 ** 3)


def _size_tolerance(value, unit):
    normalized = unit.upper()
    if normalized in {"B", "字节"}:
        return 0
    decimals = len(value.partition(".")[2])
    step = 10 ** (-decimals)
    multiplier = {
        "K": 1024, "KB": 1024,
        "M": 1024 ** 2, "MB": 1024 ** 2,
        "G": 1024 ** 3, "GB": 1024 ** 3,
    }[normalized]
    return max(1, int(step * multiplier))


def extract_file_hint(text):
    match = _FILE_PATTERN.search(text or "")
    if not match:
        return None
    name = match.group(1).strip("[]【】(){}<>'\"")
    size_match = _SIZE_PATTERN.search(text or "")
    size_bytes = 0
    size_label = ""
    tolerance = 0
    if size_match:
        size_label = f"{size_match.group(1)} {size_match.group(2).upper()}"
        size_bytes = _size_in_bytes(size_match.group(1), size_match.group(2))
        tolerance = _size_tolerance(size_match.group(1), size_match.group(2))
    return FileHint(name, size_bytes, size_label, tolerance)


def is_file_card(text):
    hint = extract_file_hint(text)
    if hint is None or extract_urls(text):
        return False
    value = text or ""
    return bool(hint.size_label) or any(
        marker in value for marker in ("[文件]", "文件：", "文件:", "附件：", "附件:")
    )


def is_article_card(text):
    value = text or ""
    if extract_urls(value) or extract_file_hint(value):
        return False
    return any(marker in value for marker in _ARTICLE_MARKERS)


class _ReadableHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.title_parts = []
        self.skip_depth = 0
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "title":
            self.in_title = True
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag.lower() in _BLOCK_TAGS and not self.skip_depth:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if self.skip_depth:
            return
        if tag == "title":
            self.in_title = False
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip_depth:
            return
        if self.in_title:
            self.title_parts.append(data)
        else:
            self.parts.append(data)

    @property
    def title(self):
        return re.sub(r"\s+", " ", "".join(self.title_parts)).strip()

    @property
    def text(self):
        value = "".join(self.parts).replace("\xa0", " ")
        lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip()
                 for line in value.splitlines()]
        return "\n".join(line for line in lines if line)


def _default_resolver(host, port):
    records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [record[4][0] for record in records]


def _check_deadline(deadline, monotonic):
    if deadline is not None and monotonic() >= deadline:
        raise ValueError("网页读取超时")


def _resolve_with_timeout(resolve, host, port, timeout=None):
    if timeout is None:
        return resolve(host, port)
    outcome = queue.Queue(maxsize=1)

    def run():
        try:
            outcome.put((True, resolve(host, port)))
        except Exception as exc:
            outcome.put((False, exc))

    threading.Thread(target=run, name="nuochat-dns", daemon=True).start()
    try:
        succeeded, value = outcome.get(timeout=max(0.001, timeout))
    except queue.Empty as exc:
        raise ValueError("链接域名解析超时") from exc
    if not succeeded:
        raise value
    return value


def _resolve_public_url(url, resolver=None, deadline=None, monotonic=None):
    clock = monotonic or time.monotonic
    _check_deadline(deadline, clock)
    try:
        parsed = urlparse(url)
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        host = (parsed.hostname or "").rstrip(".").lower()
    except ValueError as exc:
        raise ValueError("链接格式无效") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not host:
        raise ValueError("仅支持 HTTP 或 HTTPS 链接")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("不支持带登录凭据的链接")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan")):
        raise ValueError("已阻止访问本机或内网链接")
    resolve = resolver or _default_resolver
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        remaining = None if deadline is None else deadline - clock()
        _check_deadline(deadline, clock)
        try:
            addresses = _resolve_with_timeout(resolve, host, port, remaining)
        except OSError as exc:
            raise ValueError("链接域名无法解析") from exc
        _check_deadline(deadline, clock)
    else:
        addresses = [str(literal)]
    if not addresses:
        raise ValueError("链接域名无法解析")
    unique = []
    for address in addresses:
        try:
            public = ipaddress.ip_address(address).is_global
        except ValueError:
            public = False
        if not public:
            raise ValueError("已阻止访问本机、内网或保留地址")
        if str(address) not in unique:
            unique.append(str(address))
    return host, port, unique


def validate_public_url(url, resolver=None):
    _resolve_public_url(url, resolver)
    return url


class _PinnedSyncBackend(httpcore.SyncBackend):
    """Connect only to the public addresses validated for the current request."""

    def __init__(self):
        super().__init__()
        self._pins = {}

    def pin(self, host, port, addresses):
        self._pins[(host, port)] = tuple(addresses)

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        addresses = self._pins.get((host, port))
        if not addresses:
            raise httpcore.ConnectError("目标地址尚未通过公网校验")
        last_error = None
        for address in addresses:
            try:
                # Numeric addresses avoid a second DNS lookup and DNS rebinding.
                return super().connect_tcp(
                    address, port, timeout=timeout, local_address=local_address,
                    socket_options=socket_options,
                )
            except (OSError, httpcore.ConnectError) as exc:
                last_error = exc
        raise httpcore.ConnectError("无法连接已校验的公网地址") from last_error


class _PinnedHTTPTransport(httpx.HTTPTransport):
    def __init__(self):
        super().__init__(trust_env=False)
        self.pinned_backend = _PinnedSyncBackend()
        # httpx 0.28 exposes the pool internally; replace its backend before use.
        self._pool._network_backend = self.pinned_backend


def _decode_response(data, content_type):
    charset = ""
    match = re.search(r"charset\s*=\s*[\"']?([\w-]+)", content_type or "", re.IGNORECASE)
    if match:
        charset = match.group(1)
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for encoding in ([charset] if charset else []) + ["utf-8-sig", "gb18030"]:
        if not encoding:
            continue
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    raise ValueError("网页编码无法识别")


def _readable_content(data, content_type):
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    if media_type not in {
        "text/html", "application/xhtml+xml", "text/plain", "application/json",
        "text/json",
    }:
        raise ValueError("该链接不是可读取的网页或文本")
    decoded = _decode_response(data, content_type)
    if media_type in {"text/html", "application/xhtml+xml"}:
        parser = _ReadableHTML()
        parser.feed(decoded)
        parser.close()
        return parser.title, parser.text
    if media_type in {"application/json", "text/json"}:
        try:
            payload = json.loads(decoded)
            return "JSON 内容", json.dumps(payload, ensure_ascii=False, indent=2)
        except json.JSONDecodeError as exc:
            raise ValueError("链接返回的 JSON 格式无效") from exc
        except RecursionError as exc:
            raise ValueError("链接返回的 JSON 层级过深") from exc
    return "文本内容", decoded


class ContentResolver:
    def __init__(self, config, transport=None, resolver=None, sleep=None, monotonic=None):
        self.config = config
        self.transport = transport
        self.resolver = resolver or _default_resolver
        self._sleep = sleep or time.sleep
        self._monotonic = monotonic or time.monotonic
        self._cache = OrderedDict()

    def configure(self, config):
        self.config = config

    def _cache_get(self, key):
        if self.config.content_cache_minutes <= 0:
            return None
        item = self._cache.get(key)
        if not item:
            return None
        created, value = item
        if self._monotonic() - created > self.config.content_cache_minutes * 60:
            self._cache.pop(key, None)
            return None
        self._cache.move_to_end(key)
        return value

    def _cache_put(self, key, value):
        if self.config.content_cache_minutes <= 0:
            return
        self._cache[key] = (self._monotonic(), value)
        self._cache.move_to_end(key)
        while len(self._cache) > 64:
            self._cache.popitem(last=False)

    def resolve_urls(self, texts):
        urls = []
        for text in texts:
            for url in extract_urls(text):
                if url not in urls:
                    urls.append(url)
        references = []
        for url in urls[:self.config.content_max_items]:
            try:
                references.append(self._fetch_url(url))
            except (ValueError, httpx.HTTPError, OSError) as exc:
                references.append(ContentReference(
                    "link", _url_title(url), "", url, "failed", detail=str(exc),
                ))
        return references

    def _fetch_url(self, url):
        cached = self._cache_get(f"url:{url}")
        if cached is not None:
            return cached
        if self.config.use_proxy:
            raise ValueError("启用代理时无法固定网页目标地址，已跳过链接抓取")
        deadline = self._monotonic() + self.config.content_timeout
        transport = self.transport
        pinned_transport = None
        if transport is None:
            pinned_transport = _PinnedHTTPTransport()
            transport = pinned_transport
        current = url
        with httpx.Client(
            timeout=self.config.content_timeout,
            trust_env=False,
            transport=transport,
            follow_redirects=False,
        ) as client:
            for _ in range(5):
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    raise ValueError("网页读取超时")
                host, port, addresses = _resolve_public_url(
                    current, self.resolver, deadline=deadline,
                    monotonic=self._monotonic,
                )
                if pinned_transport is not None:
                    pinned_transport.pinned_backend.pin(host, port, addresses)
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    raise ValueError("网页读取超时")
                with client.stream(
                    "GET", current,
                    timeout=httpx.Timeout(remaining, read=min(remaining, 2.0)),
                    headers={
                        "User-Agent": f"NuoChat/{__version__} content-reader",
                        "Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9",
                    },
                ) as response:
                    _check_deadline(deadline, self._monotonic)
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location", "")
                        if not location:
                            raise ValueError("网页重定向缺少目标地址")
                        current = urljoin(current, location)
                        continue
                    if response.status_code >= 400:
                        raise ValueError(f"网页返回 HTTP {response.status_code}")
                    content_type = response.headers.get("content-type", "")
                    chunks = []
                    total = 0
                    for chunk in response.iter_bytes():
                        _check_deadline(deadline, self._monotonic)
                        total += len(chunk)
                        if total > self.config.content_max_bytes:
                            raise ValueError("网页内容超过大小限制")
                        chunks.append(chunk)
                        _check_deadline(deadline, self._monotonic)
                    title, text = _readable_content(b"".join(chunks), content_type)
                    _check_deadline(deadline, self._monotonic)
                text = text.strip()
                if not text:
                    raise ValueError("网页中没有提取到正文")
                truncated = len(text) > self.config.content_max_chars
                if truncated:
                    text = text[:self.config.content_max_chars] + "\n\n[网页内容过长，已截取]"
                reference = ContentReference(
                    "link", (title or _url_title(current))[:200], text, current[:2000],
                    truncated=truncated,
                )
                self._cache_put(f"url:{url}", reference)
                return reference
        raise ValueError("网页重定向次数过多")

    def resolve_file(self, hint, since=None, wait=0, save_to_received_dir=False,
                     stable_for=0.0):
        roots = self._candidate_roots(include_defaults=save_to_received_dir)
        path = self.find_file(
            hint.name, hint.size_bytes, since=since, wait=wait,
            size_tolerance=hint.size_tolerance_bytes, roots=roots,
            stable_for=stable_for,
        )
        if path is None:
            return ContentReference(
                "file", hint.name, "", hint.name, "failed",
                detail="未找到唯一且最近的匹配文件；请确认文件已保存或开启自动下载",
            )
        try:
            if save_to_received_dir:
                path = self._save_to_received_dir(path, allowed_roots=roots)
            stat = path.stat()
            key = f"file:{path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}"
            cached = self._cache_get(key)
            if cached is not None:
                return cached
            document = load_document(
                path,
                max_bytes=self.config.content_max_bytes,
                max_chars=self.config.content_max_chars,
            )
            reference = ContentReference(
                "file", document.name, document.text, path.name,
                truncated=document.truncated,
            )
            self._cache_put(key, reference)
            return reference
        except (ValueError, OSError) as exc:
            return ContentReference("file", hint.name, "", hint.name, "failed", detail=str(exc))

    def _save_to_received_dir(self, source, allowed_roots=None):
        configured = self.config.received_files_dir.strip()
        if not configured or source.suffix.lower() not in SUPPORTED_CONTENT_EXTENSIONS:
            return source
        source = source.resolve(strict=True)
        search_roots = []
        for candidate in (allowed_roots if allowed_roots is not None
                          else self._candidate_roots(include_defaults=True)):
            try:
                resolved = Path(candidate).expanduser().resolve(strict=True)
            except OSError:
                continue
            if source.is_relative_to(resolved):
                search_roots.append(resolved)
        if not search_roots:
            raise OSError("附件已离开允许的接收目录，拒绝复制")

        destination = Path(configured).expanduser().resolve()
        try:
            source.relative_to(destination)
            return source
        except ValueError:
            pass

        source_stat = source.lstat()
        if stat_module.S_ISLNK(source_stat.st_mode):
            raise OSError("附件路径已变化，拒绝复制")
        max_bytes = max(0, int(self.config.content_max_bytes))
        if source_stat.st_size > max_bytes:
            return source
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / source.name
        candidate = target
        if target.exists():
            stamp = time.strftime("%Y%m%d-%H%M%S")
            candidate = destination / (
                f"{source.stem}__received-{stamp}-{time.time_ns()}{source.suffix}"
            )

        input_handle = None
        temporary = None
        try:
            if source.resolve(strict=True) != source:
                raise OSError("附件路径已变化，拒绝复制")
            input_handle = os.open(
                source, os.O_RDONLY | getattr(os, "O_BINARY", 0),
            )
            opened_stat = os.fstat(input_handle)
            if not stat_module.S_ISREG(opened_stat.st_mode):
                raise OSError("附件不是普通文件，拒绝复制")
            identity = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
            if any(getattr(source_stat, field) != getattr(opened_stat, field)
                   for field in identity):
                raise OSError("附件在复制前已变化，请重试")
            if opened_stat.st_size > max_bytes:
                return source

            handle, temporary = tempfile.mkstemp(
                prefix=".nuochat-", suffix=source.suffix, dir=destination,
            )
            copied_size = 0
            with os.fdopen(handle, "wb") as output, os.fdopen(
                    input_handle, "rb") as input_stream:
                input_handle = None
                while True:
                    remaining = max_bytes + 1 - copied_size
                    chunk = input_stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    output.write(chunk)
                    copied_size += len(chunk)
                    if copied_size > max_bytes:
                        raise OSError("附件超过大小限制，已停止复制")
                output.flush()
                os.fsync(output.fileno())
            current_stat = source.stat()
            if any(getattr(current_stat, field) != getattr(opened_stat, field)
                   for field in identity):
                raise OSError("附件在复制过程中已变化，请重试")
            if copied_size != opened_stat.st_size:
                raise OSError("附件复制不完整，请重试")
            if candidate.exists():
                candidate = destination / (
                    f"{source.stem}__received-{time.time_ns()}{source.suffix}"
                )
            os.rename(temporary, candidate)
            temporary = None
            return candidate
        finally:
            if input_handle is not None:
                os.close(input_handle)
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

    def _candidate_roots(self, include_defaults=False):
        home = Path.home()
        configured = self.config.received_files_dir.strip()
        roots = []
        if configured:
            try:
                root = Path(configured).expanduser().resolve()
            except OSError:
                root = None
            if root is not None and root.is_dir():
                roots.append(root)
        if include_defaults or not configured:
            roots.extend([
                home / "Documents" / "WeChat Files",
                home / "Documents" / "Weixin Files",
                home / "Downloads",
            ])
        unique = []
        seen = set()
        for root in roots:
            try:
                resolved = root.resolve()
            except OSError:
                continue
            key = str(resolved).casefold()
            if resolved.is_dir() and key not in seen:
                seen.add(key)
                unique.append(resolved)
        return unique

    def _find_once(self, name, expected_size, since, size_tolerance=0, roots=None,
                   stable_for=0.0):
        wanted = name.casefold()
        name_matches = []
        visited = 0
        truncated = False
        now = time.time()
        for root in (roots if roots is not None else self._candidate_roots()):
            for directory, directories, files in os.walk(root, followlinks=False):
                directories[:] = [item for item in directories if not item.startswith(".")]
                for filename in files:
                    visited += 1
                    if visited > _MAX_FILE_SCAN_ENTRIES:
                        truncated = True
                        break
                    if filename.casefold() != wanted:
                        continue
                    candidate = Path(directory) / filename
                    try:
                        stat = candidate.stat()
                        resolved = candidate.resolve()
                        resolved.relative_to(root)
                    except (OSError, ValueError):
                        continue
                    if stat.st_size <= 0 or (since is not None and stat.st_mtime < since):
                        continue
                    if stable_for > 0 and now - stat.st_mtime < stable_for:
                        continue
                    size_ok = (
                        not expected_size
                        or abs(stat.st_size - expected_size) <= max(0, size_tolerance)
                    )
                    if size_ok:
                        name_matches.append(resolved)
                if truncated:
                    break
            if truncated:
                break
        unique = list(dict.fromkeys(name_matches))
        found = unique[0] if len(unique) == 1 and not truncated else None
        return found, truncated

    def find_file(self, name, expected_size=0, since=None, wait=0, size_tolerance=0,
                  roots=None, stable_for=0.0):
        safe_name = Path(name).name
        if not safe_name or safe_name != name or "\x00" in name:
            return None
        stable_for = max(0.0, float(stable_for))
        deadline = self._monotonic() + max(0.0, wait)
        while True:
            found, truncated = self._find_once(
                safe_name, expected_size, since, size_tolerance=size_tolerance,
                roots=roots, stable_for=stable_for,
            )
            if truncated:
                return None
            if found is not None:
                if stable_for <= 0:
                    return found
                remaining = deadline - self._monotonic()
                if remaining < stable_for:
                    return None
                try:
                    before = found.stat()
                    signature = (
                        before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
                    )
                except OSError:
                    continue
                self._sleep(stable_for)
                if self._monotonic() >= deadline:
                    return None
                confirmed, truncated = self._find_once(
                    safe_name, expected_size, since, size_tolerance=size_tolerance,
                    roots=roots, stable_for=stable_for,
                )
                if truncated:
                    return None
                try:
                    after = found.stat()
                    stable = signature == (
                        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
                    )
                except OSError:
                    stable = False
                if confirmed == found and stable:
                    return found
                continue
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                return None
            self._sleep(min(0.25, remaining))


def _url_title(url):
    try:
        return urlparse(url).hostname or "网页链接"
    except ValueError:
        return "网页链接"
