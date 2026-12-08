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
    match_unread_rows, normalize_wechat_emojis, split_reply_chunks, title_key,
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
from .models import UnreadCandidate
from .ocr import WeChatOCR
from .power import set_sleep_inhibition
from .safety import ReplyGuard
from .stats import ActivityRecord, MediaPreview
from .ordersource import OrderSource, parse_query, to_matches
from .workdata import (
    WorkEntry, format_lead_line, format_order_message, format_work_hints,
    load_work_entries, search_work_entries, strip_model_copied_orders,
)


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
    # 工作资料区命中的原单子：整条作为一个气泡发送，绝不参与语义切分。
    literal_texts: tuple[str, ...] = ()

    @property
    def steps(self):
        steps = [("text", chunk) for chunk in split_reply_chunks(self.text)]
        steps.extend(("text", text) for text in self.literal_texts)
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


_HISTORY_LABEL = re.compile(
    r"^\s*(?:[【\[\s]*(?:我方/助手|群成员(?:：[^】\]]+)?)[】\]]?|我方/助手\s*[：:])\s*",
)


def _strip_history_labels(text):
    """模型偶尔会模仿历史标签输出“【我方/助手】”，发送前剥掉。"""
    lines = []
    for line in (text or "").splitlines():
        cleaned = _HISTORY_LABEL.sub("", line)
        if cleaned.strip():
            lines.append(cleaned)
    return "\n".join(lines).strip()


def _has_assistant_mention(text, assistant_name):
    name = re.sub(r"\s+", "", assistant_name or "")
    if not name:
        return False
    flat = re.sub(r"\s+", "", (text or "").replace("＠", "@"))
    return ("@" + name) in flat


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
            # 昵称常带表情/图标（如“Gaven 🎅”），去掉后只留文字，
            # 让微信成员选择框按前缀模糊匹配。
            clean = re.sub(r"[^\w㐀-鿿]+", "", line.sender).strip()
            return clean or line.sender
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
    unread_queue = Signal(list)
    broadcast_result = Signal(str, str, int)   # group, status, count


class CopilotWorker(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.signals = CopilotSignals()
        self.commands = queue.Queue()
        self.config = AppConfig()
        self.api_keys = {}
        self.instance_id = ""
        self.unread_queue = []
        self._channel_health = {}
        self._last_channel_probe = 0.0
        self._list_scan_state = "down"
        self._list_scan_hold = 0.0
        self._baseline_selected = False
        self._list_digest = None
        self.memory = ConversationStore()
        self.guard = ReplyGuard()
        self.order_source = OrderSource()
        self._last_match_source = "local"
        self._last_broadcast_at = 0.0   # 上次群发结束时间，用于群间间隔
        # (会话, 客户正文hash) -> 已回复时间；堵住 OCR 昵称抖动导致的重复回复。
        self._recent_reply_keys: dict[tuple[str, str], float] = {}
        self.reply_dedupe_seconds = 60.0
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

    def broadcast(self, group: str, orders: list) -> None:
        """把单子逐条发到指定群（在 worker 线程内执行）。"""
        self.commands.put(("broadcast", (group, list(orders))))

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

    def _probe_channels(self):
        """启动/定时检测各模型通道，空回复或无意义内容视为不可用并让出优先位。"""
        if self.llm is None:
            return
        chain = self._provider_chain()
        if not chain:
            return
        lines = [MessageLine("in", "ping", 0.0)]
        health = {}
        for slot, label, config, api_key in chain:
            try:
                result = self.llm.generate_with_usage(
                    "健康检查", lines, config, api_key,
                )
                text = _strip_history_labels(result.text)
                ok = bool(re.search(r"[0-9A-Za-z㐀-鿿]", text))
            except Exception:
                ok = False
            health[slot] = ok
            self.signals.log.emit(
                "模型", f"通道检测：{label}{'可用' if ok else '不可用'}")
        self._channel_health = health
        self._last_channel_probe = time.monotonic()
        preferred = [label for slot, label, _, _ in chain if health.get(slot)]
        if preferred:
            self.signals.log.emit(
                "模型", "通道检测完成，优先使用：" + " / ".join(preferred))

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

    def _generate_with_failover(self, title, lines, images=None, references=None,
                                work_context=""):
        chain = sorted(
            self._provider_chain(),
            key=lambda item: 0 if self._channel_health.get(item[0], True) else 1,
        )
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
                        title, lines, config, api_key, work_context=work_context,
                        **kwargs,
                    )
                except Exception as error:
                    self._channel_health[slot] = False
                    round_errors.append(error)
                    failures.append(f"{label}通道（{type(error).__name__}）")
                    suffix = " · 纯文字" if degraded else ""
                    trace.append(f"{label}：失败（{type(error).__name__}）{suffix}")
                    self.signals.log.emit(
                        "错误", f"{title}：{label}通道请求失败（{type(error).__name__}）")
                    continue
                text = _strip_history_labels(result.text)
                if not text or not re.search(r"[0-9A-Za-z㐀-鿿]", text):
                    self._channel_health[slot] = False
                    # 空回复或只有“【我方/助手】”这类历史标签：换下一个通道兜底。
                    failures.append(f"{label}通道（空回复或无效内容）")
                    suffix = " · 纯文字" if degraded else ""
                    trace.append(f"{label}：空回复或仅标签{suffix}")
                    self.signals.log.emit(
                        "错误", f"{title}：{label}通道返回空回复、纯标签或无意义内容")
                    continue
                suffix = " · 纯文字" if degraded else ""
                self._channel_health[slot] = True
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
        previous_monitoring = self.config.monitoring
        was_test_mode = self.config.test_mode
        self.config = config
        if config.monitoring and not previous_monitoring:
            # 继续监听时重新切一次基准会话（文件传输助手），
            # 并强制在下一轮扫描前重新检测模型通道。
            self._baseline_selected = False
            self._last_channel_probe = 0.0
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
        # 长尾分布更接近真人：多数情况很快回，偶尔隔一会儿才回。
        low = self.config.random_delay_min
        high = self.config.random_delay_max
        if high <= low:
            return round(low, 1)
        delay = random.triangular(low, high, low + (high - low) * 0.25)
        if random.random() < 0.12:
            delay = random.uniform(low, high)
        return round(delay, 1)

    def _scan_wait(self):
        """扫描间隔加抖动，避免固定周期被识别为程序轮询。"""
        base = max(0.8, self.config.scan_interval)
        return round(base * random.uniform(0.75, 1.4), 2)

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

    def _confirm_current_chat(self, instance_id, title, attempts=3, delay=0.4):
        """发送前复核当前会话。

        消息区重绘的瞬间，标题 OCR 可能偶发读空或读错；一次不符就判定
        会话切换会把「已发出第一条、剩余未发」误报成发送失败。这里连续
        读取多次，任意一次匹配即放行，全部不符才算真的切换。
        """
        actual = ""
        instance = frame = area = None
        for attempt in range(max(1, attempts)):
            instance, frame, area = self._snapshot(instance_id)
            actual = self._get_ocr().title(frame, area)
            if self._valid_title(title, actual):
                return True, instance, frame, area, actual
            if attempt + 1 < attempts:
                time.sleep(delay)
        return False, instance, frame, area, actual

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
        actual = ""
        for attempt in range(8):
            if attempt == 0:
                try:
                    instance, frame, area = self._snapshot(
                        instance_id, previous_frame=previous_frame,
                    )
                except RuntimeError:
                    # 点选已是当前会话时画面不会变化；退回普通抓帧，
                    # 由标题校验和内容等待决定是否继续，而不是报扫描失败。
                    try:
                        instance, frame, area = self._snapshot(instance_id)
                    except RuntimeError:
                        return None, previous_frame, None, actual, "content"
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

    def _advance_hidden_scan(self, instance_id, frame, area):
        """列表一屏放不下时逐页下滚找未读；到底后回顶部，避免漏扫下方会话。"""
        if time.monotonic() < self._list_scan_hold:
            return False
        try:
            height, width = frame.shape[:2]
            left = max(0, int(area.x0 * 0.30))
            right = max(left + 1, int(area.x0) - 6)
            region = frame[int(area.y_top):int(area.y_in), left:right]
            digest = hashlib.sha1(region.tobytes()).digest()
            point_x = area.x0 * 0.5
            point_y = (area.y_top + area.y_in) / 2
            if self._list_scan_state == "down":
                if self._list_digest is not None and digest == self._list_digest:
                    self._list_scan_state = "top"
                    automation.scroll_window(instance_id, point_x, point_y, clicks=30)
                    time.sleep(0.5)
                    self._list_digest = None
                    self._list_scan_hold = time.monotonic() + 8.0
                    return False
                self._list_digest = digest
                automation.scroll_window(instance_id, point_x, point_y, clicks=-3)
                time.sleep(0.5)
                return True
            # 回到顶部后恢复正常逐页扫描
            self._list_scan_state = "down"
            self._list_digest = None
            return False
        except Exception:
            return False

    def _publish_unread_queue(self, labels):
        cleaned = []
        for label in labels:
            label = (label or "").strip()
            if label and label not in cleaned:
                cleaned.append(label)
        cleaned = cleaned[:10]
        if cleaned == self.unread_queue:
            return
        self.unread_queue = cleaned
        self.signals.unread_queue.emit(list(self.unread_queue))

    def _remove_unread_label(self, title):
        if title and title in self.unread_queue:
            self.unread_queue = [item for item in self.unread_queue if item != title]
            self.signals.unread_queue.emit(list(self.unread_queue))

    def _unread_labels(self, frame, area, title, selected_badges, active_badges):
        labels = [title] if selected_badges else []
        try:
            rows = self._get_ocr().rows(frame, area.x0)
        except Exception:
            rows = []
        for candidate in match_unread_rows(
                active_badges, rows, title, area.x0,
                skip_system=self.config.skip_system):
            labels.append(candidate.title)
        return labels

    def _mention_target_above_line(self, lines, frame, area):
        """直接放大 OCR @ 消息气泡正上方的区域，读群昵称。"""
        import cv2
        from .ocr import _texts_scaled
        ocr = self._get_ocr()
        name = self.config.assistant_name
        try:
            return self._mention_target_above_line_impl(lines, frame, area, ocr, name)
        except Exception:
            return ""

    def _mention_target_above_line_impl(self, lines, frame, area, ocr, name):
        for line in reversed(lines):
            if line.kind != "in" or not _has_assistant_mention(line.text, name):
                continue
            top = int(line.top) if line.top else int(line.y) - 20
            y0 = max(int(area.y_top), top - 46)
            y1 = max(y0 + 4, top - 2)
            x0 = int(area.x0)
            x1 = min(frame.shape[1], x0 + int((area.x1 - area.x0) * 0.5))
            crop = frame[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            result = _texts_scaled(ocr.reader, crop)
            best = ""
            for _, text, score in result or []:
                value = str(text).strip()
                if (score >= 0.5 and 2 <= len(value) <= 20
                        and not re.search(r"[，。！？!?：:；;@]", value)
                        and len(value) > len(best)):
                    best = value
            if best:
                cleaned = re.sub(r"[^\w㐀-鿿]+", "", best)
                return cleaned or best
        return ""

    def _mention_target_from_list(self, frame, area, assistant_name):
        """消息气泡没带发送者时，从列表预览“昵称：@小柚…”里取 @ 目标。"""
        name = re.sub(r"\s+", "", assistant_name or "")
        if not name:
            return ""
        try:
            rows = self._get_ocr().rows(frame, area.x0)
        except Exception:
            return ""
        for _, text in rows:
            flat = re.sub(r"\s+", "", (text or "").replace("＠", "@"))
            if ("@" + name) not in flat:
                continue
            match = re.match(r"^([^：:]{1,24})[：:]", (text or "").strip())
            if match:
                clean = re.sub(r"[^\w㐀-鿿]+", "", match.group(1)).strip()
                if clean:
                    return clean
        return ""

    def _bounce_via_baseline(self, instance_id, title, frame, area):
        """经文件传输助手中转再切回当前会话，让微信真正把它标记为已读。"""
        try:
            rows = self._get_ocr().rows(frame, area.x0)
        except Exception:
            rows = []
        base = _GROUP_ID_SUFFIX.sub("", title_key(title))[:6]

        def find(prefix):
            for row_y, text in rows:
                if title_key(text).startswith(prefix):
                    return int(row_y) + 12
            return None

        baseline_y = find(TEST_CHAT_TITLE)
        target_y = find(base)
        if baseline_y is None or target_y is None:
            return False
        try:
            automation.click_row(instance_id, baseline_y)
            time.sleep(0.6)
            automation.click_row(instance_id, target_y)
            time.sleep(0.6)
            _, check_frame, check_area = self._snapshot(instance_id)
            return self._valid_title(title, self._get_ocr().title(check_frame, check_area))
        except Exception:
            return False

    def _open_badge_row(self, instance_id, badge_y, previous_frame, previous_area,
                        previous_title):
        """按红点位置直接点开会话，用点开后的聊天区标题作为会话身份。"""
        baseline = self._body_digest(previous_frame, previous_area)
        automation.click_row(instance_id, badge_y)
        actual = ""
        unchanged = 0
        for attempt in range(8):
            if attempt == 0:
                try:
                    instance, frame, area = self._snapshot(
                        instance_id, previous_frame=previous_frame,
                    )
                except RuntimeError:
                    try:
                        instance, frame, area = self._snapshot(instance_id)
                    except RuntimeError:
                        return None
            else:
                instance, frame, area = self._snapshot(instance_id)
            actual = self._get_ocr().title(frame, area)
            if not actual:
                unchanged = 0
                time.sleep(0.15)
                continue
            if self._valid_title(actual, previous_title):
                # 标题暂时没变：可能点的就是当前会话，也可能标题栏还没刷新，
                # 连续约 0.9 秒不变才按“当前会话”处理。
                unchanged += 1
                if unchanged >= 6:
                    return instance, frame, area, actual, False
                time.sleep(0.15)
                continue
            loaded = self._wait_conversation_loaded(
                instance_id, UnreadCandidate(int(badge_y), actual), baseline, area,
                known_digest=self.message_hashes.get(actual),
            )
            if loaded is None:
                return None
            instance, frame, area, actual = loaded
            return instance, frame, area, actual, True
        return None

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
        if not self._baseline_selected and not self.config.test_mode:
            # 开始监听先切到基准会话（文件传输助手），再扫描未读。
            try:
                for row_y, text in ocr.rows(frame, area.x0):
                    if title_key(text).startswith(TEST_CHAT_TITLE):
                        automation.click_row(instance.instance_id, int(row_y) + 12)
                        time.sleep(0.5)
                        instance, frame, area = self._snapshot(self.instance_id)
                        self._baseline_selected = True
                        break
            except Exception:
                pass
        title = ocr.title(frame, area)
        # 切换会话的瞬间标题栏可能还在重绘，读不到标题就再抓两帧；
        # 仍为空则本轮不点击任何会话，避免把“自己正在看的会话”当未读去点。
        for _ in range(2):
            if title:
                break
            time.sleep(0.12)
            instance, frame, area = self._snapshot(self.instance_id)
            title = ocr.title(frame, area)
        switched = False
        candidate_title = ""
        pre_opened = False
        if not title:
            # 微信没有打开任何会话时标题必然为空；红点仍是可靠的未读信号，
            # 直接按红点打开会话再继续处理，不能因此跳过整个扫描。
            if not self.config.test_mode and self.config.auto_switch:
                pending = capture.find_unread_rows(frame, area.x0)
                if pending:
                    self._publish_unread_queue(
                        self._unread_labels(frame, area, "", set(), pending))
                    opened = self._open_badge_row(
                        instance.instance_id, min(pending), frame, area, "",
                    )
                    if opened is None:
                        self.signals.log.emit(
                            "系统", "未读会话尚未刷新或未能打开，本轮跳过")
                        self.signals.status.emit(
                            "未读扫描：未读会话尚未刷新，本轮跳过")
                        return
                    instance, frame, area, title, switched = opened
                    candidate_title = title if switched else ""
                    pre_opened = True
            if not pre_opened:
                self.signals.status.emit("未识别到当前会话标题，本轮跳过")
                return
        badges = capture.find_unread_rows(frame, area.x0)
        selected_badges = {
            y for y in badges if capture.is_selected_row(frame, y, area.x0)
        }
        badges = [y for y in badges if y not in selected_badges]
        current_unread = bool(selected_badges)
        if not pre_opened:
            candidate_title = title if selected_badges else ""
        # 窗口未聚焦时当前会话行不会高亮；红点若配对到当前会话标题，
        # 也按“当前会话有新消息”处理，直接读最新一条而不是点开自己。
        if (not pre_opened and not self.config.test_mode and self.config.auto_switch
                and badges and not selected_badges):
            try:
                rows = ocr.rows(frame, area.x0)
            except Exception:
                rows = []
            paired = match_unread_rows(
                badges, rows, title, area.x0, skip_system=self.config.skip_system,
                include_current=True)
            if paired and self._valid_title(paired[0].title, title):
                current_unread = True
                candidate_title = title
        if (not pre_opened and not self.config.test_mode and self.config.auto_switch
                and (badges or selected_badges or current_unread)):
            labels = self._unread_labels(frame, area, title, selected_badges, badges)
            if current_unread and not selected_badges and title not in labels:
                labels.insert(0, title)
            self._publish_unread_queue(labels)
        elif (not pre_opened and not self.config.test_mode
                and not badges and not selected_badges):
            self._publish_unread_queue([])
        if (not pre_opened and not self.config.test_mode and self.config.auto_switch
                and not badges and not selected_badges):
            if self._advance_hidden_scan(instance.instance_id, frame, area):
                self.signals.status.emit("已向下滚动查找未读会话")
                return
        if current_unread and not selected_badges:
            # 红点落在当前会话：先经文件传输助手中转再切回，微信才会消红点；
            # 返回失败则本轮不回复，避免把消息发到别的会话。
            if not self._bounce_via_baseline(instance.instance_id, title, frame, area):
                self.signals.status.emit(f"未能切回当前会话，本轮跳过：{title}")
                return
            badges = []
        if not pre_opened and self.config.test_mode:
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
        elif not pre_opened and self.config.auto_switch and badges:
            # 红点行就是未读信号；按红点位置直接点开，点开后的聊天区标题
            # 才是会话身份，不再用列表 OCR 文本配对，避免预览行错配。
            opened = self._open_badge_row(
                instance.instance_id, min(badges), frame, area, title,
            )
            if opened is None:
                self.signals.log.emit(
                    "系统", "未读会话尚未刷新或未能打开，本轮跳过")
                self.signals.status.emit("未读扫描：未读会话尚未刷新，本轮跳过")
                return
            instance, frame, area, actual, switched = opened
            # 标题没变说明红点本来就在当前会话：只按新消息处理，
            # 不把最新一条当未读再回复一次。
            title = actual
            candidate_title = actual if switched else ""
        self.current_title = title
        if (not self.config.test_mode
                and ((self.config.skip_system and is_system_chat(title))
                     or (not self.config.reply_groups and is_group_title(title)))):
            self.signals.status.emit(f"正在跳过系统或群会话：{title}")
            if candidate_title:
                self._remove_unread_label(title)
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
        allow_latest = bool(candidate_title) and (
            switched or current_unread or not memory.initialized)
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
        # @ 必须真实提及：触发消息里 @ 了助手但昵称没识别出来时，
        # 本轮先不提交观察状态、不回复，下一轮重试昵称识别。
        early_at_target = _group_at_target(title, fresh_lines, self.config.assistant_name)
        mention_pending = bool(self.config.assistant_name) and any(
            _has_assistant_mention(line.text, self.config.assistant_name)
            for line in fresh_lines if line.kind == "in"
        )
        if group_chat and mention_pending:
            # 最近消息里有人 @ 我：即使触发的是图片，也要 @ 回那个人。
            # 列表预览的字更大更清晰；有预览昵称时优先用它，气泡昵称常乱码。
            preview_target = self._mention_target_from_list(
                frame, area, self.config.assistant_name)
            if preview_target:
                early_at_target = preview_target
        if group_chat and mention_pending and not early_at_target:
            early_at_target = self._mention_target_above_line(fresh_lines, frame, area)
        if group_chat and mention_pending and not early_at_target:
            self.signals.log.emit(
                "安全", f"{title}：@ 提及未形成（发送者昵称未识别），本轮等待重试")
            self.signals.status.emit(f"@ 提及未形成，等待重试：{title}")
            return
        # 只有确认回到原会话后才提交扫描状态，失败时下一轮可重试同一消息。
        memory.observe(lines, allow_latest=allow_latest)
        memory.observe_images(images, allow_latest=allow_latest)
        self.message_hashes[title] = digest
        at_target = early_at_target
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
            self._remove_unread_label(title)
            self.signals.status.emit(f"已处理未读：{title}")
        else:
            self.signals.status.emit(f"监听中：{title}")

    def _find_work_matches(self, query):
        """按配置的单子来源检索；返回 WorkMatch 列表，并记录本次来源。"""
        import logging
        self._last_match_source = "local"
        source = getattr(self.config, "order_source", "api")
        if source != "local":
            self._last_match_source = "api"
        if source == "local":
            return search_work_entries(
                load_work_entries(extra_document=(
                    self.config.training_document_name,
                    self.config.training_document_text,
                )),
                query,
            )
        # 接口模式：按提问实时抓 + 筛，不再回退本地工作资料区。
        # 没有明确筛选线索（如只发「@小糯」）时不查接口，避免历史问单被误触发。
        try:
            parsed = parse_query(query)
            if not parsed.has_filter():
                return []
            if not parsed.city_id:
                # 没提城市时不抓全国（会把北京等外地单发出来），
                # 老师组业务在深圳，默认按深圳检索。
                from dataclasses import replace as _replace
                parsed = _replace(parsed, city_id=196, city_name="深圳市")
            entries = self.order_source.fetch(parsed)
            if entries:
                self._last_match_source = "api"
                return to_matches(entries)
        except Exception as error:
            logging.getLogger(__name__).warning("单子接口检索失败：%s", error)
        return []

    def _generate_reply(
        self, instance_id, title, source_text, lines, images=None, references=None,
        at_target=None,
    ):
        guard_text = _strip_history_labels(source_text) or source_text
        # 同一会话、同一客户正文在短时间内只回一次：
        # OCR 昵称抖动（lily/liyO）会让消息去重键变化，导致同一条消息被回两次。
        trigger = next(
            (line.text for line in reversed(lines or []) if line.kind == "in"), "")
        self._pending_dedupe_key = None
        if trigger:
            import hashlib as _hashlib
            dedupe_key = (
                title, _hashlib.sha1("".join(trigger.split()).encode("utf-8")).hexdigest())
            last_at = self._recent_reply_keys.get(dedupe_key, 0)
            if time.monotonic() - last_at < self.reply_dedupe_seconds:
                self.signals.log.emit(
                    "安全", f"{title}：相同消息刚回复过，跳过重复回复")
                return
            self._pending_dedupe_key = dedupe_key
        decision = self.guard.check(
            title, guard_text, reply_groups=self.config.reply_groups,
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
        # 单子来源：按配置走接口或本地；接口模式没有命中时不再回退本地。
        # 只用本轮真正的新消息做检索，不能拿列表预览里的历史提问，
        # 否则客户只发「@小糯」也会被历史「问单子」触发、把单子带出来。
        query_text = next(
            (line.text for line in reversed(lines) if line.kind == "in"), ""
        ) or guard_text
        work_matches = self._find_work_matches(query_text)
        if work_matches:
            source_label = "单子接口" if self._last_match_source == "api" else "工作资料区"
        work_originals = tuple(match.text for match in work_matches)
        # 所有命中单子合并成一条，字段逐行保留原格式，像手工转发的那样。
        work_message = format_order_message(work_matches) if work_matches else ""
        # 给模型的是精简提示：它只写一句引导语，原文由程序整块发出。
        work_context = format_work_hints(work_matches)
        if work_matches:
            names = "、".join(match.title for match in work_matches)
            self.signals.log.emit(source_label, f"{title}：命中 {len(work_matches)} 条 · {names}")
            recognized_text += f"\n\n【{source_label}检索】\n" + "\n\n".join(work_originals)
        model_input = format_model_input(build_model_messages(
            title, lines, self.config, images=images, references=references,
            work_context=work_context,
        ))
        try:
            result = self._generate_with_failover(
                title, lines, images=images, references=references,
                work_context=work_context,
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
        reply_text = _strip_history_labels(result.text)
        if not reply_text or not re.search(r"[0-9A-Za-z㐀-鿿]", reply_text):
            self.signals.log.emit(
                "安全", f"{title}：模型回复为空或仅含历史标签，已丢弃")
            self.signals.status.emit("模型回复无效，未发送任何内容")
            return
        # 模型可能把固定导入里的单子又抄一遍（带 ## 标题），剥掉只留引导语；
        # 原单子统一由程序按原始格式整块发出。
        reply_text = strip_model_copied_orders(reply_text, work_matches)
        # 命中单子时，引导语改由程序生成，条数保证准确，不让模型自由写数字。
        if work_matches:
            reply_text = format_lead_line(work_matches)
        # 模型若仍输出 Unicode emoji，统一换成微信自带表情码（微信里才显示得出来）。
        reply_text = normalize_wechat_emojis(reply_text)
        if reply_text and reply_text != result.text:
            result = replace(result, text=reply_text)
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
            literal_texts=(work_message,) if work_message else (),
        )
        self.drafts[request_id] = draft
        if self._pending_dedupe_key:
            self._recent_reply_keys[self._pending_dedupe_key] = time.monotonic()
            if len(self._recent_reply_keys) > 500:
                cutoff = time.monotonic() - self.reply_dedupe_seconds
                self._recent_reply_keys = {
                    k: v for k, v in self._recent_reply_keys.items() if v > cutoff}
        auto_send = self._auto_send_allowed(draft)
        activity = ActivityRecord(
            request_id=request_id,
            timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
            title=title,
            reply=("\n\n".join([
                (plan.caption if plan.artifacts else result.text),
                *work_originals,
            ]))[:4000],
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
        text_chunks = sum(1 for kind, _ in draft.steps if kind == "text")
        detail = f"{title}：本次回复将分 {text_chunks} 条文字发送"
        if plan.artifacts:
            detail += f"，附件 {len(plan.artifacts)} 个"
        if at_target:
            detail += f"；回复将 @ 提及 {at_target}"
        self.signals.log.emit("发送", detail)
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

    def _open_group_by_name(self, instance_id, group):
        """在会话列表里按群名找到并点开，返回 (是否成功, 说明)。"""
        instance, frame, area = self._snapshot(instance_id)
        if frame is None or area is None:
            return False, "画面抓取失败"
        try:
            rows = self._get_ocr().rows(frame, area.x0)
        except Exception as error:
            return False, f"会话列表识别失败：{error}"
        target = title_key(group)
        candidates = []
        for y, text in rows:
            key = title_key(text)
            if not key:
                continue
            if key == target or key.startswith(target) or target.startswith(key):
                candidates.append((y, text))
        if not candidates:
            return False, f"会话列表里找不到群：{group}"
        # 优先完全匹配，其次最长公共前缀。
        candidates.sort(key=lambda item: (
            0 if title_key(item[1]) == target else 1,
            -len(title_key(item[1])),
        ))
        y, _ = candidates[0]
        try:
            automation.click_row(instance_id, int(y))
            for _ in range(8):
                time.sleep(0.3)
                _, check_frame, check_area = self._snapshot(instance_id)
                if check_frame is None:
                    continue
                actual = self._get_ocr().title(check_frame, check_area)
                if actual and self._valid_title(group, actual):
                    return True, actual
            return False, "已点击群但未确认打开成功"
        except Exception as error:
            return False, f"打开群失败：{error}"

    def _send_broadcast(self, group, orders):
        """定时任务发单：打开目标群，逐条原样发送。"""
        if self._paused_by_lock():
            self.signals.broadcast_result.emit(group, "锁屏，已跳过", 0)
            return
        if not group:
            self.signals.broadcast_result.emit(group, "未指定群", 0)
            return
        instance_id = self.instance_id or next(
            (item.instance_id for item in self.instances), "")
        if not instance_id:
            self.signals.broadcast_result.emit(group, "未绑定微信窗口", 0)
            return
        ok, detail = self._open_group_by_name(instance_id, group)
        if not ok:
            self.signals.log.emit("定时任务", f"{group}：{detail}")
            self.signals.broadcast_result.emit(group, detail, 0)
            return
        # 风控：群与群之间拉开随机间隔；打开群后再停顿；每条之间长随机间隔。
        from .scheduler import (
            BROADCAST_GAP, BROADCAST_GROUP_GAP, BROADCAST_OPEN_PAUSE,
        )
        if self._last_broadcast_at:
            elapsed = time.monotonic() - self._last_broadcast_at
            wait = random.uniform(*BROADCAST_GROUP_GAP) - elapsed
            if wait > 0:
                time.sleep(wait)
        time.sleep(random.uniform(*BROADCAST_OPEN_PAUSE))
        sent = 0
        for index, order in enumerate(orders):
            if index:
                time.sleep(random.uniform(*BROADCAST_GAP))
            if self._paused_by_lock():
                break
            text = str(order or "").strip()
            if not text:
                continue
            try:
                _, frame, area = self._snapshot(instance_id)
                actual = self._get_ocr().title(frame, area)
                if not self._valid_title(group, actual):
                    raise RuntimeError("会话已切换，停止发送")
                automation.fill_reply(instance_id, area, text)
                automation.send_filled_reply(instance_id, area)
                sent += 1
            except Exception as error:
                self.signals.log.emit("定时任务", f"{group}：第 {sent + 1} 条发送失败（{error}）")
                break
        self._last_broadcast_at = time.monotonic()
        status = f"已发送 {sent}/{len(orders)} 条"
        self.signals.log.emit("定时任务", f"{group}：{status}")
        self.signals.status.emit(f"定时任务：{group} {status}")
        self.signals.broadcast_result.emit(group, status, sent)

    def _send(self, draft):
        if self._paused_by_lock():
            self.signals.status.emit("Windows 会话已锁屏，回复将在解锁后继续发送")
            return False
        steps = draft.steps
        next_index = max(0, min(draft.next_step, len(steps)))
        text_filled = False
        instance = None
        try:
            if draft.uncertain_step == next_index:
                self.signals.status.emit(
                    f"附件发送状态不确定，请先在微信核对：{draft.title}")
                return False
            guard_text = _strip_history_labels(draft.source_text) or draft.source_text
            decision = self.guard.check(
                draft.title, guard_text, reply_groups=self.config.reply_groups,
                skip_system=self.config.skip_system, test_mode=self.config.test_mode,
            )
            if not decision.allowed:
                raise RuntimeError(decision.reason)
            if not steps:
                raise RuntimeError("回复内容为空")
            if next_index >= len(steps):
                self.guard.mark_sent(draft.title, guard_text)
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
                ok, instance, frame, area, actual = self._confirm_current_chat(
                    draft.instance_id, draft.title)
                if not ok:
                    raise RuntimeError(
                        "会话已切换，为避免发错对象已停止"
                        f"（当前窗口：{actual or '未识别'}）")
                kind, value = steps[index]
                if kind == "text":
                    self.signals.status.emit(
                        f"正在分段发送 {index + 1}/{len(steps)}：{draft.title}")
                    at_target = draft.at_target if index == first_text_index else ""
                    if at_target and automation.user_recently_active():
                        self.signals.log.emit(
                            "发送", f"{draft.title}：你正在操作鼠标/键盘，本次跳过 @")
                        at_target = ""
                    elif at_target:
                        self.signals.log.emit(
                            "发送", f"{draft.title}：正在触发真实 @ 提及：{at_target}")
                    for fill_attempt in range(2):
                        if at_target:
                            automation.fill_reply(
                                draft.instance_id, area, value, at_target=at_target,
                            )
                        else:
                            automation.fill_reply(draft.instance_id, area, value)
                        text_filled = True
                        # 发送前由 automation 核对输入框内容：缺字（焦点被抢、
                        # 手动回车等）就抛错，清空重打一次，仍不完整才放弃。
                        try:
                            automation.send_filled_reply(
                                draft.instance_id, area, expected=value)
                        except automation.InputVerificationError as error:
                            automation.clear_input(instance.hwnd)
                            text_filled = False
                            if fill_attempt >= 1:
                                raise
                            self.signals.log.emit(
                                "发送", f"{draft.title}：{error}，清空后重打一次")
                            time.sleep(0.6)
                            continue
                        text_filled = False
                        break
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
            # 已填入但没发出去的文字要清掉，避免下次重发时拼接成重复内容。
            if text_filled and instance is not None:
                try:
                    automation.clear_input(instance.hwnd)
                except Exception:
                    pass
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
        elif name == "broadcast":
            group, orders = payload
            self._send_broadcast(group, orders)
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
                    if (self.config.monitoring and not self._paused_by_lock()
                            and self.api_keys and self.instance_id
                            and now - self._last_channel_probe >= 900):
                        try:
                            self._probe_channels()
                        except Exception:
                            self._last_channel_probe = now
                    if (
                        self.config.monitoring and not self._paused_by_lock()
                        and self.api_keys and self.instance_id and now >= next_scan
                    ):
                        try:
                            self._scan_once()
                            self._clear_scan_error()
                            delay = self._scan_wait()
                        except Exception as error:
                            delay = self._report_scan_error(error)
                        next_scan = time.monotonic() + delay
            finally:
                capture.close_captures()
                if self._sleep_inhibited or self._display_inhibited:
                    set_sleep_inhibition(False)
                    self._sleep_inhibited = False
                    self._display_inhibited = False
