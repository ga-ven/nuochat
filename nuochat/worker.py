import hashlib
import queue
import random
import re
import threading
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from . import automation, capture
from .capture import per_monitor_dpi
from .chat import (
    TEST_CHAT_TITLE, ConversationStore, is_group_title, is_system_chat, is_test_chat,
    match_unread_rows, split_reply_chunks, title_key,
)
from .config import AppConfig, default_config_path
from .content import (
    ContentReference, ContentResolver, FILE_DOWNLOAD_STABLE_SECONDS,
    extract_file_hint, is_article_card, is_file_card,
)
from .delivery import (
    DeliveryError, DeliveryPlan, OutboundArtifact, build_delivery_plan,
    default_generated_files_dir, normalize_artifact_name, purge_expired_artifacts,
)
from .engine import LLMClient, LLMError, build_model_messages, format_model_input
from .ocr import WeChatOCR
from .power import set_sleep_inhibition
from .safety import ReplyGuard
from .stats import ActivityRecord, MediaPreview


_GROUP_ID_SUFFIX = re.compile(r"[（(]\s*(\d+)\s*[)）]\s*$")
_RECIPIENT_PUNCTUATION = str.maketrans({
    "，": ",", "。": ".", "！": "!", "？": "?", "；": ";", "：": ":",
})
_RECIPIENT_DECORATION = re.compile(r"[★☆✦✧●•]+\s*$")


@dataclass(frozen=True)
class ReplyDraft:
    request_id: str
    instance_id: str
    title: str
    text: str
    source_text: str
    artifacts: tuple[OutboundArtifact, ...] = ()
    next_step: int = 0
    uncertain_step: int = -1
    at_target: str = ""

    @property
    def steps(self):
        steps = [("text", chunk) for chunk in split_reply_chunks(self.text)]
        steps.extend(("file", artifact) for artifact in self.artifacts)
        return tuple(steps)

    @property
    def remaining_text(self) -> str:
        return "\n".join(
            value for kind, value in self.steps[self.next_step:] if kind == "text"
        )


class ArtifactVerificationError(RuntimeError):
    pass


def _message_sender_label(line, group=False):
    if line.kind == "out":
        return "我方/助手"
    if line.sender:
        return f"群成员：{line.sender}"
    return "群成员（发送者未识别）" if group else "客户/用户"


def _image_sender_label(image, group=False):
    if image.kind == "out":
        return "我方/助手" if group else "我方"
    if image.sender:
        return f"群成员：{image.sender}"
    return "群成员（发送者未识别）" if group else "客户"


def _format_recognized_messages(lines, images=None, group=False):
    entries = []
    for line in lines:
        label = _message_sender_label(line, group)
        entries.append((float(line.y), f"[{label}] y={float(line.y):.1f}\n{line.text}"))
    for image in images or []:
        media_label = "视频画面" if image.media_type == "video" else "图片"
        sender_label = _image_sender_label(image, group)
        label = (f"{sender_label}·{media_label}" if group or image.sender
                 else f"{sender_label}{media_label}")
        detail = image.recognized_text.strip() or "未识别到图中文字"
        entries.append((float(image.y), f"[{label}] y={float(image.y):.1f}\n{detail}"))
    ordered = [text for _, text in sorted(entries, key=lambda item: item[0])]
    return "\n\n".join(ordered) if ordered else "本轮未识别到文字或图片消息"


def _format_media_summary(images=None, group=False):
    entries = []
    for index, image in enumerate(images or [], 1):
        media_label = "视频可见帧" if image.media_type == "video" else "聊天图片"
        label = f"{_image_sender_label(image, group)}·{media_label}"
        detail = image.recognized_text.strip() or "本机 OCR 未识别到文字"
        entries.append(f"{index}. {label}：{detail}")
    return "\n".join(entries)


def _save_media_previews(request_id, images):
    if not images:
        return ()
    root = default_config_path().parent / "workflow-media"
    root.mkdir(parents=True, exist_ok=True)
    previews = []
    for index, image in enumerate(images, 1):
        digest = hashlib.sha1(image.data).hexdigest()[:12]
        path = root / f"{request_id}-{index}-{digest}.jpg"
        path.write_bytes(image.data)
        previews.append(MediaPreview(
            str(path), image.media_type, image.sender, image.recognized_text,
        ))
    return tuple(previews)


def _group_at_target(title, lines, assistant_name):
    if not is_group_title(title) or not assistant_name:
        return ""
    name = re.sub(r"\s+", "", assistant_name)
    if not name:
        return ""
    # OCR 常把“@小柚 你好”读成“@小柚你好”，因此名字后紧跟汉字也算提及。
    pattern = re.compile(
        rf"@\s*{re.escape(name)}(?=\s|$|[，。！？!?、；;：:)）\]】\u3400-\u9fff])"
    )
    for line in reversed(lines):
        if line.kind != "in" or not line.sender:
            continue
        if pattern.search(line.text.replace("＠", "@")):
            return line.sender
    return ""


def _associate_image_senders(images, lines):
    updated = []
    for image in images:
        sender = ""
        if image.kind == "in":
            preceding = [
                line for line in lines
                if line.kind == "in" and line.y <= image.y + 2
            ]
            if preceding:
                nearest = max(preceding, key=lambda line: line.y)
                if image.y - nearest.y <= 60:
                    sender = nearest.sender
        updated.append(replace(image, sender=sender))
    return updated


def _format_content_references(references=None):
    labels = {"link": "链接", "article": "公众号文章", "file": "文件"}
    entries = []
    for reference in references or []:
        if reference.status == "ok":
            detail = f"{len(reference.text):,} 字符"
            if reference.truncated:
                detail += " · 已截取"
            entries.append(f"[{labels.get(reference.kind, '内容')}] {reference.title} · {detail}")
        else:
            entries.append(f"[{labels.get(reference.kind, '内容')}] {reference.title} · 读取失败")
    return "\n".join(entries)


class CopilotSignals(QObject):
    instances = Signal(list)
    status = Signal(str)
    log = Signal(str, str)
    draft = Signal(object)
    draft_resolved = Signal(str, bool)
    activity = Signal(object)
    activity_resolved = Signal(str, str)
    sent = Signal(str, str)
    connected = Signal(bool)


class CopilotWorker(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.signals = CopilotSignals()
        self.commands = queue.Queue()
        self.config = AppConfig()
        self.api_keys = {}
        self.instance_id = ""
        self.memory = ConversationStore()
        self.guard = ReplyGuard()
        self.llm = LLMClient()
        self.content = ContentResolver(self.config)
        self.delivery_root = default_generated_files_dir()
        self._last_artifact_cleanup = 0.0
        self.ocr = None
        self.drafts = {}
        self.pending_sends = []
        self.message_hashes = {}
        self.current_title = ""
        self._stopped = False
        self._session_locked = threading.Event()
        self._sleep_inhibited = False
        self._display_inhibited = False
        self._last_scan_error = ""
        self._scan_error_count = 0

    def stop(self):
        self._stopped = True
        self.commands.put(("stop", None))

    def configure(self, config, api_keys):
        self.commands.put(("configure", (config, api_keys)))

    def set_session_locked(self, locked):
        if locked:
            self._session_locked.set()
        else:
            self._session_locked.clear()
        self.commands.put(("session", bool(locked)))

    def select_instance(self, instance_id):
        self.commands.put(("instance", instance_id))

    def request_scan(self):
        self.commands.put(("scan", None))

    def refresh_instances(self):
        self.commands.put(("instances", None))

    def test_connection(self):
        self.commands.put(("test", None))

    def fill_draft(self, request_id):
        self.commands.put(("fill", request_id))

    def send_draft(self, request_id):
        self.commands.put(("send", request_id))

    def retry_draft(self, request_id):
        self.commands.put(("retry", request_id))

    def discard_draft(self, request_id):
        self.commands.put(("discard", request_id))

    def _get_ocr(self):
        if self.ocr is None:
            self.ocr = WeChatOCR()
            self.signals.log.emit("系统", "本地 OCR 模型已加载")
        return self.ocr

    @property
    def api_key(self):
        return self.api_keys.get("primary", "")

    @api_key.setter
    def api_key(self, value):
        if value:
            self.api_keys["primary"] = value
        else:
            self.api_keys.pop("primary", None)

    def _provider_chain(self):
        slots = (
            ("primary", "主用", self.config.base_url, self.config.model),
            ("backup", "备用", self.config.backup_base_url, self.config.backup_model),
            ("fallback", "兜底", self.config.fallback_base_url, self.config.fallback_model),
        )
        chain = []
        for slot, label, url, model in slots:
            key = self.api_keys.get(slot, "").strip()
            url = (url or "").strip()
            model = (model or "").strip()
            if key and url and model:
                chain.append((slot, label, replace(self.config, base_url=url, model=model), key))
        return chain

    def _generate_with_failover(self, title, lines, images=None, references=None):
        chain = self._provider_chain()
        if not chain:
            raise LLMError("请先在设置中至少配置一个可用的大模型通道")
        failures = []
        trace = []
        retry_text = bool(images)
        while True:
            degraded = bool(images) and not retry_text
            round_errors = []
            for slot, label, config, api_key in chain:
                try:
                    kwargs = {"images": images if retry_text else None}
                    if references:
                        kwargs["references"] = references
                    result = self.llm.generate_with_usage(
                        title, lines, config, api_key, **kwargs,
                    )
                except Exception as error:
                    round_errors.append(error)
                    failures.append(f"{label}通道（{type(error).__name__}）")
                    suffix = " · 纯文字" if degraded else ""
                    trace.append(f"{label}：失败（{type(error).__name__}）{suffix}")
                    self.signals.log.emit(
                        "错误", f"{title}：{label}通道请求失败（{type(error).__name__}）")
                    continue
                text = (result.text or "").strip()
                if not text:
                    failures.append(f"{label}通道（空回复）")
                    suffix = " · 纯文字" if degraded else ""
                    trace.append(f"{label}：空回复{suffix}")
                    self.signals.log.emit("错误", f"{title}：{label}通道返回了空回复")
                    continue
                suffix = " · 纯文字" if degraded else ""
                trace.append(f"{label}：成功（{result.model or config.model}）{suffix}")
                if slot != "primary":
                    self.signals.log.emit("模型", f"{title}：已切换到{label}通道")
                return replace(
                    result, text=text, model=result.model or config.model,
                    channel_trace="\n".join(trace),
                )
            if retry_text and any(
                getattr(error, "status_code", None) in {400, 404, 415, 422}
                for error in round_errors
            ):
                retry_text = False
                trace.append("图片输入不被接受：降级为纯文字重试")
                self.signals.log.emit("模型", f"{title}：图片输入不被接受，已降级为纯文字重试")
                continue
            break
        error = LLMError("所有通道均失败：" + "，".join(failures))
        error.channel_trace = "\n".join(trace)
        raise error

    def _paused_by_lock(self):
        return self.config.pause_when_locked and self._session_locked.is_set()

    def _update_power_state(self):
        inhibit_sleep = (
            self.config.monitoring
            and self.config.keep_awake_when_monitoring
            and not self._paused_by_lock()
        )
        keep_display = inhibit_sleep and self.config.keep_display_awake_when_monitoring
        if (inhibit_sleep, keep_display) == (self._sleep_inhibited, self._display_inhibited):
            return
        if set_sleep_inhibition(inhibit_sleep, keep_display):
            self._sleep_inhibited = inhibit_sleep
            self._display_inhibited = keep_display
            if inhibit_sleep:
                detail = "并保持显示器唤醒" if keep_display else "显示器仍可正常息屏"
                self.signals.log.emit("系统", f"监听期间已阻止系统睡眠，{detail}")
        elif inhibit_sleep:
            self.signals.log.emit("系统", "无法设置系统防睡眠，请检查 Windows 电源计划")

    def _session_state_changed(self, locked):
        self._update_power_state()
        if locked:
            if self.config.pause_when_locked:
                self.signals.status.emit("Windows 会话已锁屏，监听与自动发送已暂停")
                self.signals.log.emit("系统", "检测到 Windows 锁屏，已暂停扫描和自动发送")
            else:
                self.signals.log.emit("系统", "检测到 Windows 锁屏；按设置继续尝试处理")
        else:
            if self.config.monitoring:
                self.signals.status.emit("Windows 会话已解锁，监听继续")
                self.signals.log.emit("系统", "检测到 Windows 解锁，监听已恢复")
            else:
                self.signals.status.emit("Windows 会话已解锁；监听仍处于暂停状态")
                self.signals.log.emit("系统", "检测到 Windows 解锁；监听保持暂停")

    def _apply_config(self, config, api_keys):
        was_test_mode = self.config.test_mode
        self.config = config
        self.content.configure(config)
        self.guard = ReplyGuard(config.reply_cooldown, config.hourly_limit)
        if config.test_mode and not was_test_mode:
            self._cancel_pending_sends(emit_drafts=False)
        if isinstance(api_keys, str):
            api_keys = {"primary": api_keys}
        self.api_keys = {str(slot): str(value) for slot, value in (api_keys or {}).items()
                         if value}
        self._update_power_state()
        auto_send_active = config.auto_send or config.test_mode
        if not auto_send_active or not config.monitoring:
            self._cancel_pending_sends()
        else:
            waiting = []
            for due, request_id in self.pending_sends:
                draft = self.drafts.get(request_id)
                if draft and draft.artifacts and not config.auto_send_files:
                    self.signals.activity_resolved.emit(request_id, "待审核")
                    self.signals.draft.emit(draft)
                else:
                    waiting.append((due, request_id))
            self.pending_sends = waiting
        self.signals.connected.emit(bool(self.api_keys))
        if not self.api_keys:
            self.signals.status.emit("请先配置大模型 API Key")
        elif not config.monitoring:
            self.signals.status.emit("监听已暂停")
        elif self._paused_by_lock():
            self.signals.status.emit("Windows 会话已锁屏，监听与自动发送已暂停")
        elif config.test_mode:
            self.signals.status.emit("测试模式：仅处理文件传输助手并自动发送")
        else:
            self.signals.status.emit("API 已配置，等待新消息")

    def _cancel_pending_sends(self, emit_drafts=True):
        pending, self.pending_sends = self.pending_sends, []
        for _, request_id in pending:
            draft = self.drafts.get(request_id)
            if draft:
                self.signals.activity_resolved.emit(
                    request_id, "待审核" if emit_drafts else "已取消",
                )
                if emit_drafts:
                    self.signals.draft.emit(draft)
                else:
                    self.drafts.pop(request_id, None)

    def _auto_send_allowed(self, draft):
        if not (self.config.auto_send or self.config.test_mode):
            return False
        if draft.artifacts and not self.config.auto_send_files:
            return False
        return True

    def _random_reply_delay(self):
        if not self.config.random_reply_delay:
            return 0.0
        return round(random.uniform(
            self.config.random_delay_min, self.config.random_delay_max,
        ), 1)

    def _report_scan_error(self, error):
        message = str(error)
        if message == self._last_scan_error:
            self._scan_error_count += 1
        else:
            self._last_scan_error = message
            self._scan_error_count = 0
            self.signals.log.emit("错误", f"本轮扫描失败：{message}")
        self.signals.status.emit(f"本轮扫描失败：{message}")
        if self._scan_error_count in {5, 20}:
            self.signals.log.emit(
                "错误", f"同一扫描错误已重复 {self._scan_error_count + 1} 次，已降低重试频率")
        base = max(0.8, self.config.scan_interval)
        return min(10.0, base * (2 ** min(self._scan_error_count // 5, 3)))

    def _clear_scan_error(self):
        self._last_scan_error = ""
        self._scan_error_count = 0

    def _dispatch_pending_sends(self):
        if not self.config.monitoring or self._paused_by_lock():
            return
        now = time.monotonic()
        remaining = []
        for due, request_id in self.pending_sends:
            if due > now:
                remaining.append((due, request_id))
                continue
            draft = self.drafts.get(request_id)
            if draft and not self._auto_send_allowed(draft):
                self.signals.activity_resolved.emit(request_id, "待审核")
                self.signals.draft.emit(draft)
                continue
            if draft and not self._send(draft) and self._paused_by_lock():
                remaining.append((due, request_id))
        self.pending_sends = remaining

    def _refresh_instances(self):
        if self._paused_by_lock():
            self.signals.status.emit("Windows 会话已锁屏，已暂停窗口扫描")
            return []
        try:
            instances = capture.list_instances()
            self.signals.instances.emit(instances)
            if not instances:
                self.signals.status.emit("未发现聊天窗口窗口，请先登录聊天窗口")
            return instances
        except Exception as error:
            detail = str(error).strip()
            suffix = f"：{detail}" if detail else ""
            self.signals.status.emit(f"聊天窗口扫描失败：{type(error).__name__}{suffix}")
            return []

    def _snapshot(self, instance_id, previous_frame=None):
        instance = capture.resolve_instance(instance_id)
        if previous_frame is None:
            frame, _ = capture.wait_for_frame(instance.hwnd)
        else:
            frame, _ = capture.wait_for_changed_frame(instance.hwnd, previous_frame)
        if frame is None:
            raise RuntimeError("聊天窗口画面抓取失败，请恢复并保持窗口可见（程序不会自动弹出窗口）")
        instance = capture.resolve_instance(instance_id)
        area = capture.locate_chat_area(frame)
        if area is None:
            raise RuntimeError("未找到聊天区域，请保持聊天窗口默认布局")
        return instance, frame, area

    @staticmethod
    def _normalize_recipient_title(value):
        title = title_key(value).translate(_RECIPIENT_PUNCTUATION)
        title = _RECIPIENT_DECORATION.sub("", title).strip()
        suffix = _GROUP_ID_SUFFIX.search(title)
        if suffix:
            title = title[:suffix.start()] + f"({suffix.group(1)})"
        return title

    def _valid_title(self, candidate, actual):
        if self.config.test_mode:
            return is_test_chat(candidate) and is_test_chat(actual)
        wanted = self._normalize_recipient_title(candidate)
        found = self._normalize_recipient_title(actual)
        if wanted and wanted == found:
            return True
        if not wanted or not found:
            return False
        if re.search(r"(?:…+|\.{3,})\s*$", candidate or "") \
                and found.startswith(wanted):
            found_suffix = _GROUP_ID_SUFFIX.search(found)
            if not found_suffix:
                return True
            found_base = found[:found_suffix.start()]
            return len(found_base) - len(wanted) >= 2
        wanted_suffix = _GROUP_ID_SUFFIX.search(title_key(candidate))
        found_suffix = _GROUP_ID_SUFFIX.search(found)
        if wanted_suffix or not found_suffix or len(wanted) < 4:
            return False
        found_base = found[:found_suffix.start()]
        # 微信会话列表里的群名通常不带人数，聊天区标题才带“（6）”；
        # 此时去掉人数后缀后必须视为同一会话，否则群未读永远校验不过。
        if found_base == wanted:
            return True
        return found_base.startswith(wanted) and len(found_base) - len(wanted) >= 2

    @staticmethod
    def _body_digest(frame, area):
        height, width = frame.shape[:2]
        top = max(0, min(height, int(area.y_top)))
        bottom = max(top, min(height, int(area.y_in)))
        left = max(0, min(width, int(area.x0)))
        right = max(left, min(width, int(area.x1)))
        if bottom <= top or right <= left:
            left, right, top, bottom = 0, width, 0, height
        return hashlib.sha1(frame[top:bottom, left:right].tobytes()).digest()

    def _wait_conversation_loaded(self, instance_id, candidate, baseline, area,
                                  known_digest=None):
        # 点选会话后微信先刷新标题栏、消息区仍停留在旧会话；必须等消息区
        # 重绘并稳定后再读取，否则会把旧会话内容记到新会话名下。WGC 会缓存
        # 最后一帧，等待画面变化时要显式越过缓存，稳定后再连续复核。
        # 图片较多的群聊首次打开常超过 5 秒才重绘完成，等待过短会误报未刷新。
        deadline = time.monotonic() + 10.0
        stable = None
        streak = 0
        last_frame = None
        while time.monotonic() < deadline:
            time.sleep(0.10)
            try:
                if last_frame is not None and stable is None:
                    instance, frame, current_area = self._snapshot(
                        instance_id, previous_frame=last_frame,
                    )
                else:
                    instance, frame, current_area = self._snapshot(instance_id)
            except RuntimeError:
                continue
            last_frame = frame
            body = self._body_digest(frame, current_area)
            if body == baseline or body == known_digest:
                stable, streak = None, 0
                continue
            if body == stable:
                streak += 1
                if streak >= 2:
                    actual = self._get_ocr().title(frame, current_area)
                    if not self._valid_title(candidate.title, actual):
                        return None
                    return instance, frame, current_area, actual
            else:
                stable, streak = body, 0
        return None

    def _open_unread_candidate(self, instance_id, candidate, previous_frame,
                               previous_title=""):
        expect_change = bool(previous_title) and not self._valid_title(
            candidate.title, previous_title)
        baseline = None
        for attempt in range(8):
            if attempt == 0:
                instance, frame, area = self._snapshot(
                    instance_id, previous_frame=previous_frame,
                )
            else:
                instance, frame, area = self._snapshot(instance_id)
            actual = self._get_ocr().title(frame, area)
            if self._valid_title(candidate.title, actual):
                if expect_change and baseline is None and previous_frame is not None:
                    baseline = self._body_digest(previous_frame, area)
                if baseline is None:
                    return instance, frame, area, actual, ""
                loaded = self._wait_conversation_loaded(
                    instance_id, candidate, baseline, area,
                    known_digest=self.message_hashes.get(actual),
                )
                if loaded is None:
                    return None, frame, area, actual, "content"
                instance, frame, area, actual = loaded
                return instance, frame, area, actual, ""
            if attempt < 7:
                time.sleep(0.15)
        return None, frame, area, actual, "title"

    def _is_sent_message(self, title, text):
        memory = self.memory.get(title)
        hint = extract_file_hint(text)
        if hint and is_file_card(text) \
                and memory.is_sent_file(normalize_artifact_name(hint.name)):
            return True
        return memory.is_sent_text(text)

    def _is_test_sent(self, text):
        return self._is_sent_message(TEST_CHAT_TITLE, text)

    def _content_point(self, line, area):
        if line.right > line.left and line.bottom > line.top:
            return (line.left + line.right) / 2, (line.top + line.bottom) / 2
        return area.x0 + (area.x1 - area.x0) * 0.55, float(line.y)

    def _conversation_visible(self, instance_id, title):
        try:
            _, frame, area = self._snapshot(instance_id)
            actual = self._get_ocr().title(frame, area)
            return self._valid_title(title, actual)
        except Exception:
            return False

    def _close_overlay(self, instance_id, title):
        if self._conversation_visible(instance_id, title):
            return True
        try:
            automation.press_escape(instance_id)
            time.sleep(0.3)
        except Exception:
            pass
        restored = self._conversation_visible(instance_id, title)
        if not restored:
            self.signals.log.emit("内容", f"{title}：未能自动返回原会话，本轮暂停回复以避免发错对象")
        return restored

    def _capture_article(self, instance_id, title, line, area):
        clicked = False
        failure = None
        pages = []
        seen = set()
        try:
            x, y = self._content_point(line, area)
            clicked = True
            automation.click_message(instance_id, x, y)
            time.sleep(0.8)
            for page_index in range(self.config.article_max_pages):
                instance = capture.resolve_instance(instance_id)
                frame, _ = capture.grab(instance.hwnd)
                if frame is None:
                    raise RuntimeError("文章页面抓取失败")
                page_text = self._get_ocr().document_text(
                    frame, left=area.x0, top=55, right=area.x1,
                    bottom=frame.shape[0] - 20,
                )
                added = 0
                for text_line in page_text.splitlines():
                    key = "".join(text_line.split())
                    if key and key not in seen:
                        seen.add(key)
                        pages.append(text_line)
                        added += 1
                if not added and page_index > 0:
                    break
                if page_index + 1 < self.config.article_max_pages:
                    automation.scroll_window(
                        instance_id, (area.x0 + area.x1) // 2,
                        frame.shape[0] // 2, -3,
                    )
                    time.sleep(0.45)
        except Exception as error:
            failure = error
        if clicked:
            restored = self._close_overlay(instance_id, title)
            if not restored:
                return None, False
        if failure is not None:
            self.signals.log.emit("内容", f"{title}：公众号文章读取失败（{failure}）")
            return None, True
        text = "\n".join(pages).strip()
        if not text:
            reference = ContentReference(
                "article", line.text[:200], "", "微信内置浏览器页面", "failed",
                detail="文章页面没有识别到正文",
            )
        else:
            truncated = len(text) > self.config.content_max_chars
            if truncated:
                text = text[:self.config.content_max_chars] + "\n\n[文章内容过长，已截取]"
            reference = ContentReference(
                "article", line.text[:200], text, "微信内置浏览器页面",
                truncated=truncated,
            )
        return reference, True

    def _read_file_card(self, instance_id, title, line, area, hint):
        if not self.config.auto_download_files:
            return self.content.resolve_file(hint, since=time.time() - 2.0), True
        if not self.config.received_files_dir.strip():
            return ContentReference(
                "file", hint.name, "", hint.name, "failed",
                detail="请先在“内容理解”设置中选择接收文件目录，再开启自动下载",
            ), True
        clicked = False
        try:
            since = time.time()
            x, y = self._content_point(line, area)
            clicked = True
            automation.click_message(instance_id, x, y)
            reference = self.content.resolve_file(
                hint, since=since, wait=self.config.file_download_wait,
                save_to_received_dir=True, stable_for=FILE_DOWNLOAD_STABLE_SECONDS,
            )
        except Exception as error:
            reference = ContentReference(
                "file", hint.name, "", hint.name, "failed", detail=str(error),
            )
        if clicked:
            restored = self._close_overlay(instance_id, title)
            if not restored:
                return None, False
        return reference, True

    def _enrich_content(self, instance_id, title, fresh_lines, area):
        if not self.config.understand_content:
            return [], True
        self.content.configure(self.config)
        incoming = sorted(
            (line for line in fresh_lines if line.kind == "in"),
            key=lambda line: line.y, reverse=True,
        )
        references = []
        article_done = False
        file_done = False
        for line in incoming:
            if len(references) >= self.config.content_max_items:
                break
            if self.config.understand_articles and not article_done and is_article_card(line.text):
                article_done = True
                self.signals.status.emit(f"正在读取公众号文章：{title}")
                reference, safe = self._capture_article(instance_id, title, line, area)
                if not safe:
                    return [], False
                if reference:
                    references.append(reference)
            if self.config.understand_files and not file_done and is_file_card(line.text):
                hint = extract_file_hint(line.text)
                if hint:
                    file_done = True
                    self.signals.status.emit(f"正在读取聊天文件：{hint.name}")
                    reference, safe = self._read_file_card(
                        instance_id, title, line, area, hint,
                    )
                    if not safe:
                        return [], False
                    if reference:
                        references.append(reference)
        if self.config.fetch_links:
            remaining = self.config.content_max_items - len(references)
            if remaining > 0:
                self.signals.status.emit(f"正在读取聊天链接：{title}")
                references.extend(self.content.resolve_urls(
                    [line.text for line in incoming],
                )[:remaining])
        for reference in references:
            if reference.status == "ok":
                self.signals.log.emit(
                    "内容", f"{title}：已读取{reference.kind}《{reference.title}》"
                    f" · {len(reference.text):,} 字符",
                )
            else:
                self.signals.log.emit(
                    "内容", f"{title}：{reference.kind}《{reference.title}》读取失败"
                    f" · {reference.detail}",
                )
        return references[:self.config.content_max_items], True

    def _scan_once(self):
        if self._paused_by_lock():
            self.signals.status.emit("Windows 会话已锁屏，已暂停会话扫描")
            return
        if self.pending_sends:
            self.signals.status.emit("等待自动回复发送，暂停会话切换")
            return
        if not self.config.monitoring:
            self.signals.status.emit("监听已暂停")
            return
        if not self.instance_id:
            self.signals.status.emit("请选择一个聊天窗口")
            return
        if not self.api_keys:
            self.signals.status.emit("请先配置大模型 API Key")
            return
        instance, frame, area = self._snapshot(self.instance_id)
        ocr = self._get_ocr()
        title = ocr.title(frame, area)
        # 切换会话的瞬间标题栏可能还在重绘，读不到标题就再抓两帧；
        # 仍为空则本轮不点击任何会话，避免把“自己正在看的会话”当未读去点。
        for _ in range(2):
            if title:
                break
            time.sleep(0.12)
            instance, frame, area = self._snapshot(self.instance_id)
            title = ocr.title(frame, area)
        if not title:
            self.signals.status.emit("未识别到当前会话标题，本轮跳过")
            return
        badges = capture.find_unread_rows(frame, area.x0)
        selected_badges = {
            y for y in badges if capture.is_selected_row(frame, y, area.x0)
        }
        badges = [y for y in badges if y not in selected_badges]
        switched = False
        candidate_title = title if selected_badges else ""
        if self.config.test_mode:
            if not is_test_chat(title):
                if not badges:
                    self.signals.status.emit("测试模式：请向文件传输助手发送一条测试消息")
                    return
                rows = ocr.rows(frame, area.x0)
                candidates = match_unread_rows(
                    badges, rows, title, area.x0, skip_system=False,
                    only_title=TEST_CHAT_TITLE,
                )
                if not candidates:
                    self.signals.status.emit("测试模式：未找到文件传输助手的未读消息")
                    return
                candidate = candidates[0]
                automation.click_row(instance.instance_id, candidate.y)
                instance, frame, area, actual, reason = self._open_unread_candidate(
                    instance.instance_id, candidate, frame, title,
                )
                if instance is None:
                    if reason == "content":
                        self.signals.status.emit("测试模式：会话内容尚未刷新，本轮跳过")
                    else:
                        self.signals.status.emit("测试模式：文件传输助手标题校验失败，本轮跳过")
                    return
                title, candidate_title, switched = actual, actual, True
                self.signals.log.emit("系统", f"已打开测试会话：{title}")
            elif badges:
                rows = ocr.rows(frame, area.x0)
                candidates = match_unread_rows(
                    badges, rows, title, area.x0, skip_system=False,
                    only_title=TEST_CHAT_TITLE, include_current=True,
                )
                if candidates:
                    candidate = candidates[0]
                    automation.click_row(instance.instance_id, candidate.y)
                    instance, frame, area, actual, reason = self._open_unread_candidate(
                        instance.instance_id, candidate, frame, title,
                    )
                    if instance is None:
                        if reason == "content":
                            self.signals.status.emit("测试模式：会话内容尚未刷新，本轮跳过")
                        else:
                            self.signals.status.emit("测试模式：文件传输助手标题校验失败，本轮跳过")
                        return
                    title, candidate_title, switched = actual, actual, True
        elif self.config.auto_switch and badges:
            rows = ocr.rows(frame, area.x0)
            candidates = match_unread_rows(
                badges, rows, title, area.x0, skip_system=self.config.skip_system)
            if candidates:
                candidate = candidates[0]
                automation.click_row(instance.instance_id, candidate.y)
                instance, frame, area, actual, reason = self._open_unread_candidate(
                    instance.instance_id, candidate, frame, title,
                )
                if instance is None:
                    if reason == "content":
                        self.signals.log.emit(
                            "系统",
                            f"未读会话内容尚未刷新，本轮跳过：{candidate.title}",
                        )
                        self.signals.status.emit("未读扫描：会话内容尚未刷新，本轮跳过")
                    elif actual:
                        self.signals.log.emit(
                            "系统",
                            f"未读标题校验失败：列表“{candidate.title}”，聊天区“{actual}”",
                        )
                        self.signals.status.emit("未读扫描：会话标题校验失败，本轮跳过")
                    else:
                        self.signals.log.emit(
                            "系统",
                            f"聊天区标题未识别，本轮跳过：{candidate.title}",
                        )
                        self.signals.status.emit("未读扫描：聊天区标题未识别，本轮跳过")
                    return
                title, candidate_title, switched = actual, actual, True
            else:
                current_candidates = match_unread_rows(
                    badges, rows, title, area.x0,
                    skip_system=self.config.skip_system, include_current=True,
                )
                if not current_candidates:
                    self.signals.status.emit("未读扫描：没有可确认的客户会话")
                    return
                # 新消息就在当前已打开的会话里：直接读取，不重复点击列表行，
                # 避免把带消息预览的 OCR 标题拿去和真实标题做严格相等校验。
                candidate_title = title
        self.current_title = title
        if (not self.config.test_mode
                and ((self.config.skip_system and is_system_chat(title))
                     or (not self.config.reply_groups and is_group_title(title)))):
            self.signals.status.emit(f"正在跳过系统或群会话：{title}")
            return
        group_chat = is_group_title(title)
        raw_lines = ocr.messages(
            frame, area, short_text=self.config.test_mode, group=group_chat,
        )
        lines = raw_lines
        images = ocr.images(frame, area, lines) if self.config.understand_images else []
        images = _associate_image_senders(images, lines)
        memory = self.memory.get(title)
        unobserved_raw = memory.unobserved_lines(raw_lines)
        unobserved_ids = {id(line) for line in unobserved_raw}
        # 红点只用于触发扫描；只纠偏锚点之后的新行，历史同内容气泡不参与过滤。
        if self.config.test_mode and is_test_chat(title):
            lines = [
                replace(
                    line,
                    kind="out" if id(line) in unobserved_ids
                    and self._is_test_sent(line.text) else "in",
                )
                for line in raw_lines
            ]
            images = [replace(image, kind="in") for image in images]
        else:
            lines = [
                replace(
                    line,
                    kind="out" if id(line) in unobserved_ids
                    and self._is_sent_message(title, line.text) else line.kind,
                )
                for line in raw_lines
            ]
        if not lines and not images:
            self.signals.status.emit(f"{title}：暂未识别到消息")
            return
        digest = self._body_digest(frame, area)
        previous_digest = self.message_hashes.get(title)
        if switched and previous_digest is not None and digest == previous_digest:
            self.signals.status.emit(f"{title}：未读内容尚未刷新，本轮跳过")
            return
        if switched:
            self.signals.log.emit("系统", f"已打开未读会话：{title}")
        first_visit = not memory.initialized
        if digest == previous_digest:
            self.signals.status.emit(f"监听中：{title}")
            return
        # 已发送内容只在本次发送后的短暂窗口内纠偏；确认新出现后立即释放，
        # 客户之后引用同样文字或发送同名文件仍按新消息处理。
        memory.acknowledge_sent_texts(line.text for line in unobserved_raw)
        sent_file_names = set()
        for line in unobserved_raw:
            hint = extract_file_hint(line.text)
            if hint and is_file_card(line.text):
                name = normalize_artifact_name(hint.name)
                if memory.is_sent_file(name):
                    sent_file_names.add(name)
        memory.acknowledge_sent_files(sent_file_names)
        # 当前会话已有基线时，红点误报不能再通过“最新一条”兜底触发回复。
        # 只有首次进入或确实切换到未读会话时，才允许无锚点取最新消息。
        allow_latest = bool(candidate_title) and (switched or not memory.initialized)
        fresh_lines = memory.preview(lines, allow_latest=allow_latest)
        fresh_images = memory.preview_images(images, allow_latest=allow_latest)
        # 最后一道自我回复保护：即使 OCR 把本方气泡误判为 in，也不能拿刚发送的内容再次请求模型。
        fresh_lines = [
            line for line in fresh_lines
            if line.kind != "in" or not memory.is_sent_text(line.text)
        ]
        events = [
            (line.y,
             f"【群成员：{line.sender}】{line.text}"
             if group_chat and line.sender else line.text,
             None)
            for line in fresh_lines
        ]
        events.extend(
            (image.y,
             (f"[{'群成员：' + image.sender if image.sender else '群成员'}"
              f"{'视频画面' if image.media_type == 'video' else '图片'}"
              f":{hashlib.sha1(image.data).hexdigest()[:12]}] "
              f"{image.recognized_text}".strip())
             if group_chat else
             (f"[{'视频画面' if image.media_type == 'video' else '图片'}:"
              f"{hashlib.sha1(image.data).hexdigest()[:12]}]"),
             image)
            for image in fresh_images
        )
        if not events:
            memory.observe(lines, allow_latest=allow_latest)
            memory.observe_images(images, allow_latest=allow_latest)
            self.message_hashes[title] = digest
            if first_visit and not switched:
                self.signals.log.emit("系统", f"已建立会话基线：{title}")
            self.signals.status.emit(f"监听中：{title}")
            return
        _, source_text, _ = max(events, key=lambda event: event[0])
        references, safe_to_reply = self._enrich_content(
            instance.instance_id, title, fresh_lines, area,
        )
        if not safe_to_reply:
            self.signals.status.emit(f"内容读取后未回到原会话，已暂停回复：{title}")
            return
        if (self.config.understand_content
                and not self._conversation_visible(instance.instance_id, title)):
            self.signals.status.emit(f"内容读取后会话已切换，已暂停回复：{title}")
            return
        # 只有确认回到原会话后才提交扫描状态，失败时下一轮可重试同一消息。
        memory.observe(lines, allow_latest=allow_latest)
        memory.observe_images(images, allow_latest=allow_latest)
        self.message_hashes[title] = digest
        at_target = _group_at_target(title, fresh_lines, self.config.assistant_name)
        generation_kwargs = {"at_target": at_target} if at_target else {}
        if references:
            self._generate_reply(
                instance.instance_id, title, source_text, lines, images[-3:],
                references=references, **generation_kwargs,
            )
        else:
            self._generate_reply(
                instance.instance_id, title, source_text, lines, images[-3:],
                **generation_kwargs,
            )
        if candidate_title:
            self.signals.status.emit(f"已处理未读：{title}")
        else:
            self.signals.status.emit(f"监听中：{title}")

    def _generate_reply(
        self, instance_id, title, source_text, lines, images=None, references=None,
        at_target=None,
    ):
        decision = self.guard.check(
            title, source_text, reply_groups=self.config.reply_groups,
            skip_system=self.config.skip_system, test_mode=self.config.test_mode,
        )
        if not decision.allowed:
            self.signals.log.emit("安全", f"{title}：{decision.reason}")
            return
        images = images or []
        references = references or []
        group_chat = is_group_title(title)
        if at_target is None:
            at_target = _group_at_target(title, lines, self.config.assistant_name)
        request_id = uuid.uuid4().hex
        recognized_text = _format_recognized_messages(lines, images, group_chat)
        media_summary = _format_media_summary(images, group_chat)
        try:
            media_previews = _save_media_previews(request_id, images)
        except OSError:
            media_previews = ()
        content_summary = _format_content_references(references)
        if content_summary:
            recognized_text += "\n\n【外部内容】\n" + content_summary
        model_input = format_model_input(build_model_messages(
            title, lines, self.config, images=images, references=references,
        ))
        try:
            result = self._generate_with_failover(
                title, lines, images=images, references=references,
            )
        except Exception as error:
            activity = ActivityRecord(
                request_id=request_id,
                timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
                title=title,
                reply="",
                source_text=source_text[:1000],
                status="生成失败",
                auto_send=self.config.auto_send or self.config.test_mode,
                had_image=bool(images),
                model=self.config.model,
                context_messages=min(self.config.context_messages, len(lines)),
                visible_messages=len(lines),
                context_limit=self.config.context_messages,
                recognized_text=recognized_text,
                model_input=model_input,
                content_summary=content_summary,
                channel_trace=getattr(error, "channel_trace", ""),
                media_summary=media_summary,
                media_previews=media_previews,
            )
            self.signals.activity.emit(activity)
            self.signals.log.emit("错误", f"{title}：模型请求失败（{error}）")
            self.signals.status.emit("模型请求失败，未发送任何内容")
            return
        try:
            recent_incoming = [line.text for line in lines if line.kind == "in"][-3:]
            delivery_source = "\n".join([source_text, *recent_incoming])[-2000:]
            plan = build_delivery_plan(
                result.text, delivery_source, self.config, request_id,
                root=self.delivery_root,
            )
        except DeliveryError as error:
            self.signals.log.emit("附件", f"{title}：{error}，已保留为文字回复")
            plan = DeliveryPlan(result.text)
        draft = ReplyDraft(
            request_id, instance_id, title, plan.caption, source_text,
            artifacts=plan.artifacts, at_target=at_target,
        )
        self.drafts[request_id] = draft
        auto_send = self._auto_send_allowed(draft)
        activity = ActivityRecord(
            request_id=request_id,
            timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
            title=title,
            reply=(plan.caption if plan.artifacts else result.text)[:4000],
            source_text=source_text[:1000],
            status="自动发送中" if auto_send else "待审核",
            auto_send=auto_send,
            had_image=bool(images),
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            total_tokens=result.usage.total_tokens,
            model=result.model,
            context_messages=min(self.config.context_messages, len(lines)),
            visible_messages=len(lines),
            context_limit=self.config.context_messages,
            recognized_text=recognized_text,
            model_input=model_input,
            content_summary=content_summary,
            channel_trace=result.channel_trace,
            media_summary=media_summary,
            media_previews=media_previews,
            delivery_type="file" if plan.artifacts else "text",
            artifact_summary=plan.artifact_summary,
        )
        self.signals.activity.emit(activity)
        if plan.artifacts:
            self.signals.log.emit(
                "附件", f"{title}：已生成 {len(plan.artifacts)} 个附件：{plan.artifact_summary}")
        else:
            self.signals.log.emit("模型", f"{title}：已生成待审核回复")
        if auto_send:
            delay = self._random_reply_delay()
            if delay > 0:
                self.pending_sends.append((time.monotonic() + delay, request_id))
                self.signals.log.emit("自动回复", f"{title}：随机等待 {delay:.1f} 秒")
                self.signals.status.emit(f"自动回复将在 {delay:.1f} 秒后发送：{title}")
            else:
                if not self._send(draft) and self._paused_by_lock():
                    self.pending_sends.append((time.monotonic(), request_id))
        else:
            self.signals.draft.emit(draft)
            if plan.artifacts:
                self.signals.status.emit(f"附件回复待审核：{title}")
            else:
                self.signals.status.emit(f"有待审核回复：{title}")

    @staticmethod
    def _artifact_card_matches(line, artifact):
        if line.kind != "out":
            return False
        hint = extract_file_hint(line.text)
        if hint is None:
            return False
        if normalize_artifact_name(hint.name) != normalize_artifact_name(artifact.filename):
            return False
        if hint.size_bytes and abs(hint.size_bytes - artifact.size) \
                > max(hint.size_tolerance_bytes, artifact.size * 0.02, 64):
            return False
        if is_file_card(line.text):
            return True
        # 某些微信版本只让我方文件卡片识别出文件名，漏掉“448B”等大小文本。
        # 仅接受与目标附件完全同名的独立文件名，避免把普通提及误判为已发送。
        standalone = re.sub(
            r"^(?:\[文件\]|文件[:：]|附件[:：])\s*", "", line.text or "",
        ).strip()
        return normalize_artifact_name(standalone) == normalize_artifact_name(artifact.filename)

    def _verify_artifact_sent(self, instance_id, title, artifact, area):
        last_error = None
        for _ in range(8):
            try:
                instance, frame, current_area = self._snapshot(instance_id)
                actual = self._get_ocr().title(frame, current_area)
                if not self._valid_title(title, actual):
                    raise RuntimeError("会话已切换，为避免发错对象已停止")
                lines = self._get_ocr().messages(frame, current_area)
                if any(self._artifact_card_matches(line, artifact) for line in lines):
                    return
            except RuntimeError as error:
                if "会话已切换" in str(error):
                    raise
                last_error = error
            except Exception as error:
                last_error = error
            time.sleep(0.4)
        detail = f"（{type(last_error).__name__}）" if last_error else ""
        raise ArtifactVerificationError(
            f"附件已提交发送，但未在聊天区确认文件卡片：{artifact.filename}{detail}"
        )

    def _send_artifact(self, instance_id, title, area, artifact):
        automation.send_file(
            instance_id, area, artifact.path,
            allow_foreground=self.config.file_allow_foreground,
        )
        # 提交成功即记录；即使随后核对失败，也不能把已发出的文件卡片当成新输入。
        memory = self.memory.get(title)
        filename = normalize_artifact_name(artifact.filename)
        previously_visible = False
        for line in memory.last_lines:
            hint = extract_file_hint(line.text)
            if hint and is_file_card(line.text) \
                    and normalize_artifact_name(hint.name) == filename:
                previously_visible = True
                break
        memory.remember_sent_file(filename, allow_match=not previously_visible)
        try:
            self._verify_artifact_sent(instance_id, title, artifact, area)
        except ArtifactVerificationError:
            raise
        except Exception as error:
            raise ArtifactVerificationError(
                f"附件已提交发送，但核对失败：{artifact.filename}（{error}）"
            ) from error

    def _send(self, draft):
        if self._paused_by_lock():
            self.signals.status.emit("Windows 会话已锁屏，回复将在解锁后继续发送")
            return False
        steps = draft.steps
        next_index = max(0, min(draft.next_step, len(steps)))
        try:
            if draft.uncertain_step == next_index:
                self.signals.status.emit(
                    f"附件发送状态不确定，请先在微信核对：{draft.title}")
                return False
            decision = self.guard.check(
                draft.title, draft.source_text, reply_groups=self.config.reply_groups,
                skip_system=self.config.skip_system, test_mode=self.config.test_mode,
            )
            if not decision.allowed:
                raise RuntimeError(decision.reason)
            if not steps:
                raise RuntimeError("回复内容为空")
            if next_index >= len(steps):
                self.guard.mark_sent(draft.title, draft.source_text)
                self.drafts.pop(draft.request_id, None)
                self.signals.activity_resolved.emit(draft.request_id, "已发送")
                self.signals.draft_resolved.emit(draft.request_id, True)
                return True
            text_steps = sum(1 for kind, _ in steps if kind == "text")
            first_text_index = next(
                (index for index, (kind, _) in enumerate(steps) if kind == "text"), -1,
            )
            if text_steps > 1:
                self.signals.log.emit("发送", f"{draft.title}：将分 {text_steps} 条发送文字")
            for index in range(next_index, len(steps)):
                if self._paused_by_lock():
                    pending = replace(draft, next_step=index)
                    self.drafts[draft.request_id] = pending
                    self.signals.activity_resolved.emit(draft.request_id, "待审核")
                    self.signals.draft.emit(pending)
                    self.signals.status.emit(
                        f"Windows 会话已锁屏，剩余内容将在解锁后继续发送：{draft.title}")
                    return False
                instance, frame, area = self._snapshot(draft.instance_id)
                actual = self._get_ocr().title(frame, area)
                if not self._valid_title(draft.title, actual):
                    raise RuntimeError("会话已切换，为避免发错对象已停止")
                kind, value = steps[index]
                if kind == "text":
                    self.signals.status.emit(
                        f"正在分段发送 {index + 1}/{len(steps)}：{draft.title}")
                    at_target = draft.at_target if index == first_text_index else ""
                    if at_target:
                        automation.fill_reply(
                            draft.instance_id, area, value, at_target=at_target,
                        )
                    else:
                        automation.fill_reply(draft.instance_id, area, value)
                    automation.send_filled_reply(draft.instance_id, area)
                    self.memory.get(draft.title).remember_sent_text(value)
                else:
                    self.signals.status.emit(
                        f"正在发送附件 {index - text_steps + 1}/{len(draft.artifacts)}："
                        f"{value.filename} → {draft.title}")
                    self._send_artifact(draft.instance_id, draft.title, area, value)
                next_index = index + 1
                self.drafts[draft.request_id] = replace(draft, next_step=next_index)
                if next_index < len(steps):
                    gap = round(random.uniform(1.2, 3.6), 1)
                    time.sleep(gap)
            self.guard.mark_sent(draft.title, draft.source_text)
            self.drafts.pop(draft.request_id, None)
            self.signals.log.emit("发送", f"已发送给：{draft.title}")
            self.signals.sent.emit(draft.title, draft.text)
            self.signals.activity_resolved.emit(draft.request_id, "已发送")
            self.signals.draft_resolved.emit(draft.request_id, True)
            return True
        except Exception as error:
            uncertain = next_index if isinstance(error, ArtifactVerificationError) else -1
            self.signals.log.emit("发送", f"{draft.title}：发送失败（{error}）")
            pending = replace(
                draft, next_step=next_index,
                uncertain_step=uncertain,
            )
            self.drafts[draft.request_id] = pending
            status = "发送状态不确定" if uncertain >= 0 else "发送失败"
            if uncertain >= 0:
                self.signals.status.emit(
                    f"附件可能已发送，请先在微信核对再重试：{draft.title}")
            else:
                self.signals.status.emit(f"发送失败，剩余内容已转为待审核：{draft.title}")
            self.signals.draft.emit(pending)
            self.signals.activity_resolved.emit(draft.request_id, status)
            self.signals.draft_resolved.emit(draft.request_id, False)

    def _command(self, name, payload):
        if name == "configure":
            self._apply_config(*payload)
        elif name == "instance":
            self._cancel_pending_sends(emit_drafts=False)
            self.instance_id = payload
            self.current_title = ""
            self.message_hashes.clear()
            self.memory.clear()
            self.guard = ReplyGuard(self.config.reply_cooldown, self.config.hourly_limit)
            if payload:
                self.signals.log.emit("系统", "已绑定选中的聊天窗口")
        elif name == "session":
            self._session_state_changed(payload)
        elif name == "instances":
            self._refresh_instances()
        elif name == "scan":
            try:
                self._scan_once()
                self._clear_scan_error()
            except Exception as error:
                self._report_scan_error(error)
        elif name == "fill":
            if self._paused_by_lock():
                self.signals.status.emit("Windows 会话已锁屏，解锁后再填入回复")
                return
            draft = self.drafts.get(payload)
            if not draft:
                return
            try:
                decision = self.guard.check(
                    draft.title, draft.source_text, reply_groups=self.config.reply_groups,
                    skip_system=self.config.skip_system, test_mode=self.config.test_mode,
                )
                if not decision.allowed:
                    raise RuntimeError(decision.reason)
                _, frame, area = self._snapshot(draft.instance_id)
                actual = self._get_ocr().title(frame, area)
                if not self._valid_title(draft.title, actual):
                    raise RuntimeError("会话已切换，为避免填错对象已停止")
                remaining_text = draft.remaining_text
                if not remaining_text:
                    self.signals.log.emit(
                        "填入", f"{draft.title}：剩余内容仅包含附件，请使用“确认发送”")
                    return
                first_text_index = next(
                    (index for index, (kind, _) in enumerate(draft.steps) if kind == "text"), -1,
                )
                at_target = draft.at_target if draft.next_step <= first_text_index else ""
                if at_target:
                    automation.fill_reply(
                        draft.instance_id, area, remaining_text, at_target=at_target,
                    )
                else:
                    automation.fill_reply(draft.instance_id, area, remaining_text)
                self.signals.log.emit("填入", f"已填入：{draft.title}")
            except Exception as error:
                self.signals.log.emit("填入", f"填入失败：{error}")
        elif name == "send":
            draft = self.drafts.get(payload)
            if draft:
                self._send(draft)
        elif name == "retry":
            draft = self.drafts.get(payload)
            if draft:
                draft = replace(draft, uncertain_step=-1)
                self.drafts[payload] = draft
                self.signals.activity_resolved.emit(payload, "待审核")
                self._send(draft)
        elif name == "discard":
            if self.drafts.pop(payload, None):
                self.signals.log.emit("审核", "已丢弃一条待审核回复")
                self.signals.activity_resolved.emit(payload, "已丢弃")
        elif name == "test":
            chain = self._provider_chain()
            if not chain:
                self.signals.log.emit("连接", "请先填写至少一个通道的 Base URL、模型名称和 API Key")
                return
            from .models import MessageLine

            lines = [MessageLine("in", "请只回复：连接成功", 0)]
            for _, label, config, api_key in chain:
                try:
                    self.llm.generate("连接测试", lines, config, api_key)
                    self.signals.log.emit("连接", f"{label}通道（{config.model}）测试成功")
                except Exception as error:
                    self.signals.log.emit(
                        "连接", f"{label}通道（{config.model}）测试失败：{type(error).__name__}")

    def _cleanup_artifacts(self):
        protected = [
            artifact.path
            for draft in self.drafts.values()
            for artifact in draft.artifacts
        ]
        try:
            removed = purge_expired_artifacts(
                self.delivery_root, self.config.file_retention_hours,
                protected_paths=protected,
            )
            if removed:
                self.signals.log.emit("附件", f"已清理 {removed} 个过期附件目录")
        except Exception as error:
            self.signals.log.emit("附件", f"过期附件清理失败：{type(error).__name__}")

    def run(self):
        with per_monitor_dpi():
            try:
                self._cleanup_artifacts()
                self._last_artifact_cleanup = time.monotonic()
                self._refresh_instances()
                next_instances = time.monotonic() + 2
                next_scan = 0
                while not self._stopped:
                    try:
                        name, payload = self.commands.get(timeout=0.15)
                        if name == "stop":
                            break
                        self._command(name, payload)
                        if name in {"configure", "instance", "session"}:
                            next_scan = 0
                    except queue.Empty:
                        pass
                    self._dispatch_pending_sends()
                    now = time.monotonic()
                    if now - self._last_artifact_cleanup >= 3600:
                        self._cleanup_artifacts()
                        self._last_artifact_cleanup = now
                    if self.config.monitoring and not self._paused_by_lock() and now >= next_instances:
                        self._refresh_instances()
                        next_instances = now + 2
                    if (
                        self.config.monitoring and not self._paused_by_lock()
                        and self.api_keys and self.instance_id and now >= next_scan
                    ):
                        try:
                            self._scan_once()
                            self._clear_scan_error()
                            delay = max(0.8, self.config.scan_interval)
                        except Exception as error:
                            delay = self._report_scan_error(error)
                        next_scan = time.monotonic() + delay
            finally:
                capture.close_captures()
                if self._sleep_inhibited or self._display_inhibited:
                    set_sleep_inhibition(False)
                    self._sleep_inhibited = False
                    self._display_inhibited = False
