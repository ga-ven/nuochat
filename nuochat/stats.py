import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path

from .config import default_config_path


PENDING_STATUSES = {"待审核", "自动发送中", "发送失败", "发送状态不确定"}


@dataclass(frozen=True)
class MediaPreview:
    path: str
    media_type: str = "image"
    sender: str = ""
    recognized_text: str = ""


@dataclass(frozen=True)
class ActivityRecord:
    request_id: str
    timestamp: str
    title: str
    reply: str
    source_text: str
    status: str
    auto_send: bool
    had_image: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    context_messages: int = 0
    visible_messages: int = 0
    context_limit: int = 0
    recognized_text: str = ""
    model_input: str = ""
    content_summary: str = ""
    channel_trace: str = ""
    media_summary: str = ""
    media_previews: tuple[MediaPreview, ...] = ()
    delivery_type: str = "text"
    artifact_summary: str = ""


@dataclass(frozen=True)
class ActivitySummary:
    today_generated: int = 0
    today_sent: int = 0
    today_auto_sent: int = 0
    today_manual_sent: int = 0
    today_prompt_tokens: int = 0
    today_completion_tokens: int = 0
    today_total_tokens: int = 0
    total_sent: int = 0
    total_tokens: int = 0
    today_customers: int = 0
    pending_total: int = 0
    failed_total: int = 0
    uncertain_total: int = 0
    oldest_pending_minutes: float = 0.0


def default_stats_path() -> Path:
    return default_config_path().with_name("stats.json")


def _record_date(record: ActivityRecord):
    try:
        return datetime.fromisoformat(record.timestamp).date()
    except (TypeError, ValueError):
        return date.min


class ActivityStore:
    def __init__(self, path=None, max_records=1000):
        self.path = Path(path) if path else default_stats_path()
        self.max_records = max_records
        self._records = self._load()

    def _load(self):
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return []
        if not isinstance(payload, list):
            return []
        records = []
        for item in payload[-self.max_records:]:
            if not isinstance(item, dict):
                continue
            try:
                records.append(ActivityRecord(
                    request_id=str(item["request_id"]),
                    timestamp=str(item["timestamp"]),
                    title=str(item.get("title", "")),
                    reply=str(item.get("reply", "")),
                    source_text=str(item.get("source_text", "")),
                    status=str(item.get("status", "待审核")),
                    auto_send=bool(item.get("auto_send", False)),
                    had_image=bool(item.get("had_image", False)),
                    prompt_tokens=max(0, int(item.get("prompt_tokens", 0))),
                    completion_tokens=max(0, int(item.get("completion_tokens", 0))),
                    total_tokens=max(0, int(item.get("total_tokens", 0))),
                    model=str(item.get("model", "")),
                    context_messages=max(0, int(item.get("context_messages", 0))),
                    visible_messages=max(0, int(item.get("visible_messages", 0))),
                    context_limit=max(0, int(item.get("context_limit", 0))),
                    recognized_text=str(item.get("recognized_text", "")),
                    model_input=str(item.get("model_input", "")),
                    content_summary=str(item.get("content_summary", "")),
                    channel_trace=str(item.get("channel_trace", "")),
                    media_summary=str(item.get("media_summary", "")),
                    media_previews=tuple(
                        MediaPreview(
                            path=str(preview.get("path", "")),
                            media_type=str(preview.get("media_type", "image")),
                            sender=str(preview.get("sender", "")),
                            recognized_text=str(preview.get("recognized_text", "")),
                        )
                        for preview in item.get("media_previews", [])
                        if isinstance(preview, dict) and preview.get("path")
                    ),
                    delivery_type=str(item.get("delivery_type", "text")),
                    artifact_summary=str(item.get("artifact_summary", "")),
                ))
            except (KeyError, TypeError, ValueError):
                continue
        return records

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            [asdict(record) for record in self._records],
            ensure_ascii=False,
            indent=2,
        ) + "\n"
        handle, temporary = tempfile.mkstemp(
            prefix=self.path.name + ".", dir=self.path.parent,
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        self._prune_media_previews()

    def _prune_media_previews(self):
        media_dir = self.path.parent / "workflow-media"
        if not media_dir.is_dir():
            return
        referenced = set()
        for record in self._records:
            for preview in record.media_previews:
                if not preview.path:
                    continue
                try:
                    referenced.add(Path(preview.path).resolve())
                except OSError:
                    continue
        for path in media_dir.glob("*.jpg"):
            if not re.fullmatch(r"[0-9a-f]{32}-\d+-[0-9a-f]{12}\.jpg", path.name):
                continue
            try:
                if path.resolve() not in referenced:
                    path.unlink()
            except OSError:
                continue

    def add(self, record: ActivityRecord):
        self._records = [item for item in self._records if item.request_id != record.request_id]
        self._records.append(record)
        self._records = self._records[-self.max_records:]
        self.save()

    def resolve(self, request_id: str, status: str):
        changed = False
        updated = []
        for record in self._records:
            if record.request_id == request_id:
                record = replace(record, status=status)
                changed = True
            updated.append(record)
        if changed:
            self._records = updated
            self.save()

    def recent(self, limit=8):
        return list(reversed(self._records[-limit:]))

    def pending(self):
        return [record for record in self._records
                if record.status in PENDING_STATUSES]

    def get(self, request_id):
        return next((record for record in reversed(self._records)
                     if record.request_id == request_id), None)

    def daily(self, days=7, today=None):
        """按天统计最近 N 天的生成量与发送量，返回从早到晚的 (日期, 生成, 发送)。"""
        days = max(1, int(days))
        today = today or datetime.now().astimezone().date()
        buckets = {}
        for offset in range(days):
            buckets[today - timedelta(days=days - 1 - offset)] = [0, 0]
        for record in self._records:
            bucket = buckets.get(_record_date(record))
            if bucket is None:
                continue
            if record.reply:
                bucket[0] += 1
            if record.status == "已发送":
                bucket[1] += 1
        return [(day, values[0], values[1]) for day, values in buckets.items()]

    def summary(self, today=None, now=None):
        now = now or datetime.now().astimezone()
        today = today or now.date()
        today_records = [record for record in self._records if _record_date(record) == today]
        generated = [record for record in today_records if record.reply]
        sent = [record for record in today_records if record.status == "已发送"]
        pending = self.pending()
        return ActivitySummary(
            today_generated=len(generated),
            today_sent=len(sent),
            today_auto_sent=sum(record.auto_send for record in sent),
            today_manual_sent=sum(not record.auto_send for record in sent),
            today_prompt_tokens=sum(record.prompt_tokens for record in today_records),
            today_completion_tokens=sum(record.completion_tokens for record in today_records),
            today_total_tokens=sum(record.total_tokens for record in today_records),
            total_sent=sum(record.status == "已发送" for record in self._records),
            total_tokens=sum(record.total_tokens for record in self._records),
            today_customers=len({record.title for record in generated}),
            pending_total=len(pending),
            failed_total=sum(record.status == "发送失败" for record in self._records),
            uncertain_total=sum(record.status == "发送状态不确定" for record in self._records),
            oldest_pending_minutes=_oldest_pending_minutes(pending, now),
        )


def _oldest_pending_minutes(records, now):
    """最久未处理的一条等了多少分钟；时间戳异常时忽略，不阻塞概览。"""
    oldest = 0.0
    for record in records:
        try:
            stamp = datetime.fromisoformat(record.timestamp)
        except (TypeError, ValueError):
            continue
        if stamp.tzinfo is None:
            stamp = stamp.astimezone()
        oldest = max(oldest, (now - stamp).total_seconds() / 60)
    return max(0.0, oldest)
