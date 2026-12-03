import hashlib
import re
import time
from collections import OrderedDict

from .models import MessageLine, UnreadCandidate

TEST_CHAT_TITLE = "文件传输助手"
SYSTEM_CHATS = (
    "微信团队", TEST_CHAT_TITLE, "腾讯新闻", "订阅号", "服务号", "公众号",
    "微信支付", "微信运动", "微信收款助手", "折叠的群聊",
)
_GROUP_SUFFIX = re.compile(r"[（(]\s*\d+\s*[)）]\s*$")
_TIME_ONLY = re.compile(r"\d{1,2}:\d{2}")
_COUNT_ONLY = re.compile(r"(?:\d+|[一二三四五六七八九十百千万]+)")
_TIME_LABEL = re.compile(
    r"(?:今天|昨天|前天|星期[一二三四五六日天])?\s*\d{1,2}:\d{2}"
)


def normalize_title(title: str) -> str:
    title = _GROUP_SUFFIX.sub("", title or "")
    return re.sub(r"[\s…\.]+", "", title)


def title_key(title: str) -> str:
    title = re.sub(r"\s+", " ", title or "").strip()
    title = re.sub(r"(?:\s*(?:…+|\.{3,}))+\s*$", "", title).strip()
    if re.search(r"[\u3400-\u9fff]", title):
        title = re.sub(r"\s+", "", title)
    return title


def is_system_chat(title: str) -> bool:
    return any(name in (title or "") for name in SYSTEM_CHATS)


def is_group_title(title: str) -> bool:
    return bool(_GROUP_SUFFIX.search(title or ""))


def is_test_chat(title: str) -> bool:
    return normalize_title(title) == normalize_title(TEST_CHAT_TITLE)


def message_key(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", "", text or "").encode("utf-8")).hexdigest()


# 微信 PC 端对 Unicode emoji 支持不稳定（常显示成方块），统一换成微信自带表情码。
_EMOJI_TO_WECHAT = {
    "😊": "[愉快]", "🙂": "[愉快]", "😄": "[愉快]", "😃": "[愉快]",
    "😁": "[憨笑]", "😂": "[憨笑]", "😆": "[憨笑]", "😍": "[花痴]",
    "🥰": "[爱心]", "😘": "[飞吻]", "😉": "[调皮]", "😜": "[调皮]",
    "🙏": "[抱拳]", "👍": "[强]", "👌": "[OK]", "✌": "[胜利]",
    "💪": "[加油]", "🎉": "[庆祝]", "🎊": "[庆祝]", "✨": "[玫瑰]",
    "❤": "[爱心]", "❤️": "[爱心]", "💕": "[爱心]", "🌹": "[玫瑰]",
    "🌸": "[玫瑰]", "😅": "[尴尬]", "😭": "[流泪]", "😔": "[难过]",
    "🤔": "[疑问]", "😴": "[睡]", "😎": "[酷]", "🤝": "[握手]",
    "☺": "[愉快]", "☺️": "[愉快]",
}


def normalize_wechat_emojis(text: str) -> str:
    """把模型输出的 Unicode emoji 换成微信自带表情码，避免显示成方块。"""
    if not text:
        return text
    result = text
    # 长键优先（如 ❤️ 要先于 ❤ 替换）
    for emoji in sorted(_EMOJI_TO_WECHAT, key=len, reverse=True):
        result = result.replace(emoji, _EMOJI_TO_WECHAT[emoji])
    return result


def _clean_unread_title(text: str) -> str:
    title = re.sub(r"^\s*\d{1,3}\+?\s+(?=\S)", "", text or "").strip()
    had_time = bool(_TIME_LABEL.search(title))
    title = _TIME_LABEL.sub("", title).strip()
    title = re.sub(r"\s+", " ", title).strip()
    if had_time or re.search(r"\s+\d{1,3}\+?$", title):
        title = re.sub(r"\s*\d{1,3}\+?$", "", title).strip()
    else:
        without_count = re.sub(r"\s*\d{1,3}\+?$", "", title).strip()
        if _GROUP_SUFFIX.search(without_count):
            title = without_count
    return title


def _same_current_row(title: str, current: str) -> bool:
    if not current:
        return False
    normalized = title_key(title)
    if normalized == current:
        return True
    # 列表行群名不带人数，当前会话标题带人数：去掉人数后相同即同一行。
    base = _GROUP_SUFFIX.sub("", current).strip()
    if base and base != current and normalized == title_key(base):
        return True
    return (
        normalized.startswith(current)
        and not re.search(r"[（(]", title)
        and not _GROUP_SUFFIX.search(title)
        and len(normalized) - len(current) >= 4
    )


_SYSTEM_PREVIEW = re.compile(r"撤回了一条消息|重新编辑|对方正在输入")


def _row_title_line(ocr_rows, line_y, line_text):
    """列表行内标题在上、预览在下：选中预览行时向上找回本行标题。"""
    current_y, current_text = float(line_y), line_text
    for _ in range(2):
        upper = None
        for row_y, text in ocr_rows:
            gap = current_y - float(row_y)
            if 10 <= gap <= 26 and text.strip():
                if upper is None or gap < current_y - float(upper[0]):
                    upper = (float(row_y), text.strip())
        if upper is None:
            break
        cleaned = _clean_unread_title(upper[1])
        if (not cleaned or _TIME_ONLY.fullmatch(cleaned)
                or cleaned.startswith("[") or re.search(r"[:：]", cleaned)
                or _SYSTEM_PREVIEW.search(cleaned)):
            break
        current_y, current_text = upper[0], cleaned
    return current_y, current_text


def match_unread_rows(badge_rows, ocr_rows, current_title: str, x0: int,
                      skip_system=True, only_title=None, include_current=False):
    tolerance = max(24, int(x0 * 0.12))
    current = title_key(current_title)
    candidates = []
    for badge_y in badge_rows:
        nearby = sorted(
            (float(row_y), text.strip())
            for row_y, text in ocr_rows
            if abs(float(row_y) - badge_y) <= tolerance
            and text.strip() and not _TIME_ONLY.fullmatch(text.strip())
            and not _TIME_LABEL.fullmatch(text.strip())
            and not _COUNT_ONLY.fullmatch(text.strip())
        )
        title = ""
        chosen_y = 0.0
        for row_y, row_text in nearby:
            cleaned = _clean_unread_title(row_text)
            if not cleaned or _TIME_ONLY.fullmatch(cleaned):
                continue
            # 红点附近可能先出现上一行的“发送者：预览”、红点数字或
            # “你撤回了一条消息”这类系统预览，跳过噪音取会话名。
            if (cleaned.startswith("[") or _SYSTEM_PREVIEW.search(cleaned)
                    or re.search(r"[:：]", cleaned)):
                continue
            title = cleaned
            chosen_y = row_y
            break
        if not title:
            continue
        chosen_y, title = _row_title_line(ocr_rows, chosen_y, title)
        normalized = title_key(title)
        if only_title and normalized != title_key(only_title):
            continue
        if only_title:
            if not include_current and current == normalized:
                continue
        elif current and not include_current and _same_current_row(title, current):
            continue
        if not skip_system or not is_system_chat(title):
            candidate = UnreadCandidate(int(chosen_y), title)
            duplicate = any(
                abs(candidate.y - existing.y) <= max(12, int(x0 * 0.03))
                and title_key(candidate.title) == title_key(existing.title)
                for existing in candidates
            )
            if not duplicate:
                candidates.append(candidate)
    return candidates


_REPLY_CODE_FENCE = re.compile(
    r"(?ms)(?P<fence>`{3,}|~{3,})[^\n]*\n.*?(?P=fence)[ \t]*"
)
_REPLY_INLINE_CODE = re.compile(r"`[^`\n]+`")
_REPLY_URL = re.compile(r"https?://[^\s<>\"'，。！？；：]+", re.IGNORECASE)
_REPLY_SENTENCE_END = re.compile(
    # 句末标点、中文逗号/顿号/分号/冒号、换行都算自然停顿；
    # 聊天口语里大量用逗号断句，只看句号会让整段话变成一个气泡。
    r"[。！？!?；;，,、：:～~\n]+[”’」』）)\]]*|\.{1,3}(?=\s|$)[”’」』）)\]]*"
)
_REPLY_ABBREVIATION = re.compile(
    r"(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S)\.$",
    re.IGNORECASE,
)
_REPLY_LONG_BREAK = re.compile(r"[，,、；;：:]\s*|\s+")


def _protected_reply_spans(text: str):
    spans = []
    for pattern in (_REPLY_CODE_FENCE, _REPLY_INLINE_CODE, _REPLY_URL):
        for match in pattern.finditer(text):
            start, end = match.span()
            if pattern is _REPLY_URL:
                end = start + len(match.group(0).rstrip(".,;:)]}"))
            if end > start:
                spans.append((start, end))
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _inside_reply_span(position: int, spans) -> bool:
    return any(start <= position < end for start, end in spans)


def _join_reply_parts(parts):
    joined = ""
    for part in parts:
        if not joined:
            joined = part
            continue
        # 中文之间直接连写；只有英文/数字相邻时才补空格，避免聊天里冒出多余空格。
        left = joined[-1] if joined else ""
        right = part[0] if part else ""
        ascii_pair = re.match(r"[A-Za-z0-9]", left) and re.match(r"[A-Za-z0-9]", right)
        joined += (" " if ascii_pair else "") + part
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _reply_sentence_pieces(text: str):
    spans = _protected_reply_spans(text)
    pieces = []
    start = 0
    for match in _REPLY_SENTENCE_END.finditer(text):
        if _inside_reply_span(match.start(), spans):
            continue
        if match.group(0).startswith(".") and _REPLY_ABBREVIATION.search(
                text[start:match.end()].strip()):
            continue
        piece = text[start:match.end()].strip()
        if piece:
            pieces.append(piece)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


# 家教单原文的行标记：这些行连同后面的【字段】块要整体发送，不能被切断。
_ORDER_LINE_RE = re.compile(
    r"^\s*(?:【[HC][^\】]*】|🔥|🫐|【学生】|【时间】|【次数】|【薪酬】|【要求】|【内容】|【地点】)"
)


def _protected_order_spans(text):
    """找出回复里嵌入的单子原文块，返回 [(start, end), ...]。

    连续的【字段】行属于同一块；遇到第一个普通文字行（含空行）即结束。
    """
    lines = text.splitlines(keepends=True)
    spans = []
    offset = 0
    block_start = None
    for line in lines:
        if _ORDER_LINE_RE.match(line):
            if block_start is None:
                block_start = offset
        elif block_start is not None:
            spans.append((block_start, offset))
            block_start = None
        offset += len(line)
    if block_start is not None:
        spans.append((block_start, len(text)))
    return spans


def _chat_pieces(text):
    """切成普通语义片段 + 受保护的单子原文块。"""
    spans = _protected_order_spans(text)
    if not spans:
        return _reply_sentence_pieces(text)
    pieces = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            pieces.extend(_reply_sentence_pieces(text[cursor:start]))
        block = text[start:end].strip()
        if block:
            pieces.append({"text": block, "protected": True})
        cursor = end
    if cursor < len(text):
        pieces.extend(_reply_sentence_pieces(text[cursor:]))
    return pieces


def _split_long_reply_piece(piece: str, max_chars: int):
    chunks = []
    remaining = piece
    while len(remaining) > max_chars:
        spans = _protected_reply_spans(remaining)
        crossing = any(
            start < max_chars < end for start, end in spans
        )
        candidates = []
        for match in _REPLY_LONG_BREAK.finditer(remaining, 0, max_chars + 1):
            if _inside_reply_span(match.start(), spans):
                continue
            cut = match.end() if match.group(0).strip() else match.start()
            if cut > max_chars + 1 or cut < max_chars // 2:
                continue
            candidates.append(cut)
        if candidates:
            cut = candidates[-1]
        elif crossing:
            break
        else:
            cut = max_chars
        chunk = remaining[:cut].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def split_reply_chunks(text: str, max_chars=60, target_chars=34):
    """把回复切成正常聊天的短气泡；单子原文块整体保留不切。"""
    reply = (text or "").strip()
    if not reply:
        return []
    max_chars = max(1, int(max_chars))
    target_chars = max(1, min(max_chars, int(target_chars)))
    min_tail = max(6, min(16, target_chars // 3))
    if len(reply) <= target_chars:
        return [reply]

    # 单子原文（【H/【C/🔥/🫐 起始的连续字段块）是不可分割单元。
    pieces = _chat_pieces(reply)
    if not pieces:
        return [reply]
    chunks = []
    current = []
    for piece in pieces:
        protected = piece.get("protected") if isinstance(piece, dict) else False
        piece_text = piece["text"] if isinstance(piece, dict) else piece
        if protected:
            # 单子块单独成条：先冲掉已攒的普通文字，再整块发出。
            if current:
                chunks.append(_join_reply_parts(current))
                current = []
            chunks.append(piece_text)
            continue
        candidate = _join_reply_parts(current + [piece_text])
        if current and len(candidate) > max_chars:
            chunks.append(_join_reply_parts(current))
            current = [piece_text]
        elif current and len(_join_reply_parts(current)) >= target_chars:
            chunks.append(_join_reply_parts(current))
            current = [piece_text]
        else:
            current.append(piece_text)
    if current:
        chunks.append(_join_reply_parts(current))

    # 受保护的单子块即使超过 max_chars 也整条保留，不按长度切断。
    protected_texts = {p["text"] for p in pieces if isinstance(p, dict) and p.get("protected")}
    result = []
    for chunk in chunks:
        if chunk in protected_texts or len(chunk) <= max_chars:
            result.append(chunk)
        else:
            result.extend(_split_long_reply_piece(chunk, max_chars))
    # 太短的尾巴并回上一条，避免「好的」「嗯嗯」单独占一个气泡。
    if len(result) > 1 and len(result[-1]) < min_tail:
        merged = _join_reply_parts(result[-2:])
        if len(merged) <= max_chars:
            result[-2:] = [merged]
    return result


def _tail_start(current_keys, previous_keys, window=3):
    """返回上一轮已见内容之后的新消息起始下标。

    微信把最新消息固定在输入框上方，旧消息整体上移，纵向坐标不能可靠判断
    新旧；改用“上一轮可见消息序列的后缀”作为锚点，锚点之后的内容才是新消息。
    找不到锚点时返回 None，由调用方改用文本去重兜底。
    """
    if not previous_keys or not current_keys:
        return None
    if len(previous_keys) <= len(current_keys) \
            and current_keys[:len(previous_keys)] == previous_keys:
        # 未滚动时新消息直接追加在旧序列后面；必须先识别这个前缀，
        # 否则连续相同文本会错误匹配到最右侧的新消息，反而漏掉它。
        return len(previous_keys)
    size = min(window, len(previous_keys), len(current_keys))
    while size > 0:
        tail = previous_keys[-size:]
        for index in range(0, len(current_keys) - size + 1):
            if current_keys[index:index + size] == tail:
                return index + size
        size -= 1
    return None


class ConversationMemory:
    SENT_MATCH_TTL_SECONDS = 60.0

    def __init__(self):
        self.initialized = False
        self.last_keys = []
        self.last_lines = []
        self.seen = set()
        self.emitted = set()
        self.images_initialized = False
        self.last_image_keys = []
        self.image_seen = set()
        self.image_emitted = set()
        self.sent_keys = set()
        self.sent_files = set()
        self.sent_text = ""
        self._pending_sent_texts = []
        self._pending_sent_files = {}

    @staticmethod
    def _normalize_sent_text(text):
        return re.sub(r"[\W_]+", "", text or "")

    def remember_sent_text(self, text):
        normalized = self._normalize_sent_text(text)
        if not normalized:
            return
        keys = {message_key(normalized)}
        # 一个自然气泡可能被 OCR 拆成多行，保留句子键避免误判为顾客新消息。
        for fragment in re.split(r"(?<=[。！？!?])\s*|\n+", text or ""):
            fragment_key = self._normalize_sent_text(fragment)
            if fragment_key:
                keys.add(message_key(fragment_key))
        self.sent_keys.update(keys)
        self.sent_text = (self.sent_text + normalized)[-4000:]
        key = message_key(normalized)
        previously_visible = any(
            message_key(self._normalize_sent_text(line.text)) == key
            for line in self.last_lines
        )
        # 若同样内容已在发送前可见，再按文本纠偏会吞掉客户随后发的同文消息。
        # 这种情况只依赖气泡方向，宁可不抑制，也不冒险漏掉真实客户输入。
        if not previously_visible:
            self._pending_sent_texts.append(
                (normalized, frozenset(keys), time.monotonic() + self.SENT_MATCH_TTL_SECONDS)
            )

    def remember_sent_file(self, filename, allow_match=True):
        normalized = str(filename or "").strip().casefold()
        if normalized:
            self.sent_files.add(normalized)
            if allow_match:
                self._pending_sent_files[normalized] = (
                    time.monotonic() + self.SENT_MATCH_TTL_SECONDS
                )

    def _active_sent_texts(self):
        now = time.monotonic()
        self._pending_sent_texts = [
            record for record in self._pending_sent_texts if record[2] > now
        ]
        return self._pending_sent_texts

    def _active_sent_files(self):
        now = time.monotonic()
        self._pending_sent_files = {
            name: deadline for name, deadline in self._pending_sent_files.items()
            if deadline > now
        }
        return self._pending_sent_files

    def is_sent_file(self, filename):
        normalized = str(filename or "").strip().casefold()
        return normalized in self._active_sent_files()

    def _matching_sent_texts(self, text):
        normalized = self._normalize_sent_text(text)
        if not normalized:
            return set()
        records = self._active_sent_texts()
        if not records:
            return set()
        key = message_key(normalized)
        chunks = [
            self._normalize_sent_text(chunk)
            for chunk in re.split(r"\s+", text.strip())
            if len(self._normalize_sent_text(chunk)) >= 4
        ]
        combined = "".join(record[0] for record in records)
        reordered = len(chunks) > 1 and all(chunk in combined for chunk in chunks)
        matches = set()
        for index, (sent, keys, _) in enumerate(records):
            if key in keys or (len(normalized) >= 8 and normalized in sent):
                matches.add(index)
            elif reordered and any(chunk in sent for chunk in chunks):
                # 仅接受完整片段乱序，不再用字符重合率猜测，避免吞掉金额/编号纠正。
                matches.add(index)
        return matches

    def is_sent_text(self, text):
        return bool(self._matching_sent_texts(text))

    def acknowledge_sent_texts(self, texts):
        matched = set()
        for text in texts:
            matched.update(self._matching_sent_texts(text))
        if matched:
            self._pending_sent_texts = [
                record for index, record in enumerate(self._pending_sent_texts)
                if index not in matched
            ]

    def acknowledge_sent_files(self, filenames):
        active = self._active_sent_files()
        for filename in filenames:
            active.pop(str(filename or "").strip().casefold(), None)

    @staticmethod
    def _ordered(lines):
        return sorted(lines, key=lambda line: line.y)

    @staticmethod
    def _line_key(line):
        key = message_key(line.text)
        sender = getattr(line, "sender", "")
        return f"{key}\0{sender}" if sender else key

    def unobserved_lines(self, lines):
        """返回位于旧锚点之后、本轮新出现的可见行；无锚点时宁可等待。"""
        if not self.initialized:
            return []
        ordered = self._ordered(lines)
        start = _tail_start([self._line_key(line) for line in ordered], self.last_keys)
        return ordered[start:] if start is not None else []

    def _fresh_text(self, lines, allow_latest=False):
        ordered = self._ordered(lines)
        incoming = [line for line in ordered if line.kind == "in"]
        if not self.initialized:
            if allow_latest and incoming:
                last = incoming[-1]
                if self._line_key(last) not in self.emitted:
                    return [last]
            return []
        start = _tail_start([self._line_key(line) for line in ordered], self.last_keys)
        if start is None:
            if allow_latest and incoming:
                last = incoming[-1]
                if self._line_key(last) not in self.emitted:
                    return [last]
            return []
        candidates = ordered[start:]
        fresh = []
        # 有可靠锚点时只去重本轮候选；历史 seen 不能吞掉连续发送的相同新消息。
        pending = set()
        for line in candidates:
            if line.kind != "in":
                continue
            key = self._line_key(line)
            if key in pending:
                continue
            fresh.append(line)
            pending.add(key)
        return fresh

    def preview(self, lines, allow_latest=False):
        return self._fresh_text(lines, allow_latest=allow_latest)

    def observe(self, lines, allow_latest=False):
        fresh = self._fresh_text(lines, allow_latest=allow_latest)
        ordered = self._ordered(lines)
        keys = [self._line_key(line) for line in ordered]
        self.emitted.update(self._line_key(line) for line in fresh)
        self.seen.update(self._line_key(line) for line in lines if line.kind == "in")
        if not self.initialized:
            self.initialized = True
            if keys:
                self.last_keys = keys
                self.last_lines = ordered
        elif keys and (not self.last_keys
                       or _tail_start(keys, self.last_keys) is not None):
            # 视图被滚动或整体替换时保留旧锚点，等锚点回到画面再继续比对。
            self.last_keys = keys
            self.last_lines = ordered
        if len(self.seen) > 500:
            self.seen = set(list(self.seen)[-400:])
        return fresh

    def _fresh_images(self, images, allow_latest=False):
        ordered = self._ordered(images)
        incoming = [image for image in ordered if image.kind == "in"]
        if not self.images_initialized:
            if allow_latest and incoming:
                last = incoming[-1]
                if hashlib.sha1(last.data).hexdigest() not in self.image_emitted:
                    return [last]
            return []
        keys = [hashlib.sha1(image.data).hexdigest() for image in ordered]
        start = _tail_start(keys, self.last_image_keys)
        if start is None:
            if allow_latest and incoming:
                last = incoming[-1]
                if hashlib.sha1(last.data).hexdigest() not in self.image_emitted:
                    return [last]
            return []
        candidates = ordered[start:]
        fresh = []
        pending = set()
        for image in candidates:
            if image.kind != "in":
                continue
            key = hashlib.sha1(image.data).hexdigest()
            if key in pending:
                continue
            fresh.append(image)
            pending.add(key)
        return fresh

    def preview_images(self, images, allow_latest=False):
        return self._fresh_images(images, allow_latest=allow_latest)

    def observe_images(self, images, allow_latest=False):
        fresh = self._fresh_images(images, allow_latest=allow_latest)
        ordered = self._ordered(images)
        keys = [hashlib.sha1(image.data).hexdigest() for image in ordered]
        self.image_emitted.update(hashlib.sha1(image.data).hexdigest() for image in fresh)
        self.image_seen.update(
            hashlib.sha1(image.data).hexdigest() for image in images if image.kind == "in")
        if not self.images_initialized:
            self.images_initialized = True
            if keys:
                self.last_image_keys = keys
        elif keys and (not self.last_image_keys
                       or _tail_start(keys, self.last_image_keys) is not None):
            self.last_image_keys = keys
        if len(self.image_seen) > 200:
            self.image_seen = set(list(self.image_seen)[-150:])
        return fresh


class ConversationStore:
    def __init__(self, limit=50):
        self.limit = limit
        self.items = OrderedDict()

    def get(self, title: str):
        memory = self.items.get(title)
        if memory is None:
            memory = ConversationMemory()
            self.items[title] = memory
            while len(self.items) > self.limit:
                self.items.popitem(last=False)
        return memory

    def clear(self):
        self.items.clear()
