"""定时任务：按规则抓取家教单并自动发到指定微信群。

任务配置存在应用数据目录的 tasks.json；调度器用 QTimer 每分钟检查一次，
到点后抓取单子并通过 worker 的 broadcast 命令发到目标群。

抓取源是一个公开的 JSON 接口（前端页面 city-tutor-no-contact 背后的接口）。
单子正文取 content 字段原文，不做任何改写，方便直接转发。
"""
from __future__ import annotations

import json
import secrets
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterable

from PySide6.QtCore import QObject, QTimer, Signal

from .config import app_root

DEFAULT_SOURCE = "https://t.jiajiao91.com/user/city-tutor-no-contact"
API_URL = "https://t.jiajiao91.com/api/tutor/list"
PAGE_LIMIT = 100
MAX_PAGES = 3
FETCH_TIMEOUT = 20

# 发单节奏：按微信个人号使用规范收紧——禁止自动化操作/营销骚扰，
# 只能靠「少群 + 低频 + 长随机间隔」降低触发风控的概率，无法消除风险。
BROADCAST_MAX_GROUPS = 3            # 默认最多发几个群，宁少勿多
BROADCAST_MAX_ORDERS = 5            # 默认每群最多发几条，超出的下次任务再发
GROUP_LIMIT_HARD = 10               # 任务可设的群数硬上限，再高不建议
ORDER_LIMIT_HARD = 20               # 任务可设的每群条数硬上限
BROADCAST_OPEN_PAUSE = (3.0, 8.0)   # 打开群后到第一条之间的随机停顿（秒）
BROADCAST_GAP = (15.0, 40.0)        # 同一群相邻两条之间的随机间隔（秒）
BROADCAST_GROUP_GAP = (30.0, 90.0)  # 群与群之间的随机间隔（秒）
GROUP_COOLDOWN_SECONDS = 3600       # 同一群至少间隔 1 小时才允许再次群发


@dataclass(frozen=True)
class TaskConfig:
    """一条定时任务。"""

    id: str
    name: str
    enabled: bool = True
    source_url: str = DEFAULT_SOURCE
    city_id: int = 196          # 深圳市
    city_name: str = "深圳市"
    today_only: bool = True
    target_group: str = ""      # 旧版单群字段，保留兼容
    target_groups: tuple[str, ...] = ()  # 新版多群
    run_time: str = "09:00"     # 每天 HH:MM
    max_groups: int = BROADCAST_MAX_GROUPS  # 单次任务最多发几个群
    max_orders: int = BROADCAST_MAX_ORDERS  # 每群最多发几条
    last_run: str = ""
    last_status: str = "未运行"
    last_count: int = 0

    def groups(self) -> tuple[str, ...]:
        """兼容旧配置：新字段为空时用旧的单群字段。"""
        if self.target_groups:
            return tuple(self.target_groups)
        return (self.target_group,) if self.target_group else ()

    def display_command(self) -> str:
        groups = "、".join(self.groups()) or "未指定群"
        parts = [
            "抓取 " + (self.city_name or "全部城市"),
            "仅今日" if self.today_only else "全部日期",
            "→ " + groups,
        ]
        return " · ".join(parts)


@dataclass
class TaskState:
    """运行态，不持久化。"""

    running: bool = False
    message: str = ""


def tasks_path() -> Path:
    return app_root() / "tasks.json"


class TaskStore:
    """tasks.json 读写；原子替换避免写坏。"""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path is not None else tasks_path()

    def load(self) -> list[TaskConfig]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, TypeError):
            return []
        tasks = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            try:
                tasks.append(TaskConfig(**{
                    key: value for key, value in item.items()
                    if key in TaskConfig.__dataclass_fields__
                }))
            except TypeError:
                continue
        return tasks

    def save(self, tasks: Iterable[TaskConfig]) -> None:
        payload = [asdict(task) for task in tasks]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            prefix="tasks-", suffix=".json", dir=str(self.path.parent))
        try:
            with open(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            Path(tmp).replace(self.path)
        finally:
            if Path(tmp).exists():
                Path(tmp).unlink()


def _request_json(url: str, timeout: int = FETCH_TIMEOUT) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "Referer": DEFAULT_SOURCE,
            "User-Agent": "Mozilla/5.0 (NuoChat scheduler)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8-sig"))


def fetch_orders(*, city_id: int = 196, city_name: str = "深圳市",
                 today_only: bool = True, today: date | None = None,
                 fetcher: Callable[[str], dict] | None = None) -> list[str]:
    """抓取并筛选单子，返回 content 原文列表（按接口顺序，新的在前）。

    fetcher 可注入以便测试，不传则走真实 HTTP 接口。
    """
    today = today or date.today()
    day = today.isoformat()
    request = fetcher or _request_json
    result: list[str] = []
    seen: set[str] = set()
    for page in range(1, MAX_PAGES + 1):
        # 必须带 sort=time：接口默认按 is_top 置顶排序，最新单会被压到后面，
        # 只看第一页会误判「今日无单」（网页本身也是 sort=time）。
        query = urllib.parse.urlencode({
            "province_id": "",
            "city_id": city_id,
            "district_id": "",
            "subject_id": "",
            "grade": "",
            "keyword": "",
            "sort": "time",
            "teacher_type": "",
            "start_date": "",
            "end_date": "",
            "page": page,
            "limit": PAGE_LIMIT,
        })
        payload = request(f"{API_URL}?{query}")
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        if not rows:
            break
        stop = False
        for row in rows:
            if not isinstance(row, dict):
                continue
            created = str(row.get("create_time") or "")
            if today_only and created[:10] != day:
                # 接口按时间倒序，遇到更早的日期就可以停。
                if created[:10] and created[:10] < day:
                    stop = True
                    break
                continue
            if city_id:
                row_city = row.get("city") or {}
                if isinstance(row_city, dict) and row_city.get("id") not in (None, city_id):
                    continue
            elif city_name:
                row_city = row.get("city") or {}
                if isinstance(row_city, dict) and row_city.get("name") != city_name:
                    continue
            content = str(row.get("content") or "").strip()
            if content and content not in seen:
                seen.add(content)
                result.append(content)
        if stop:
            break
        total = payload.get("total") if isinstance(payload, dict) else None
        if isinstance(total, int) and page * PAGE_LIMIT >= total:
            break
    return result


class SchedulerSignals(QObject):
    task_started = Signal(str)
    task_finished = Signal(str, str, int)   # task_id, status, count
    message = Signal(str)


class Scheduler(QObject):
    """每分钟检查一次，到点执行启用的任务。"""

    def __init__(self, store: TaskStore | None = None, parent=None):
        super().__init__(parent)
        self.store = store or TaskStore()
        self.signals = SchedulerSignals()
        self._tasks: list[TaskConfig] = []
        self._state: dict[str, TaskState] = {}
        self._dispatch: Callable[[str, list[str]], None] | None = None
        self._fetch: Callable[[str], dict] | None = None
        self._busy_checker: Callable[[], bool] | None = None
        self._deferred: set[str] = set()   # 因自动回复未完成而推迟的任务
        self._group_sent_at: dict[str, float] = {}  # 群 -> 上次发单时间戳
        self.timer = QTimer(self)
        self.timer.setInterval(60_000)
        self.timer.timeout.connect(self.tick)
        self._last_minute = ""

    def set_dispatch(self, dispatch: Callable[[str, list[str]], None]) -> None:
        """设置发单回调：dispatch(group, orders)。"""
        self._dispatch = dispatch

    def set_fetcher(self, fetcher: Callable[[str], dict]) -> None:
        """注入抓包函数以便测试。"""
        self._fetch = fetcher

    def set_busy_checker(self, checker: Callable[[], bool]) -> None:
        """设置忙碌检查：自动回复还没发完时返回 True，定时任务让路。"""
        self._busy_checker = checker

    def is_busy(self) -> bool:
        return bool(self._busy_checker and self._busy_checker())

    def tasks(self) -> list[TaskConfig]:
        return list(self._tasks)

    def state(self, task_id: str) -> TaskState:
        return self._state.setdefault(task_id, TaskState())

    def reload(self) -> None:
        self._tasks = self.store.load()
        for task in self._tasks:
            self.state(task.id)

    def add(self, task: TaskConfig) -> None:
        self._tasks.append(task)
        self.state(task.id)
        self.store.save(self._tasks)

    def update(self, task: TaskConfig) -> None:
        self._tasks = [task if item.id == task.id else item for item in self._tasks]
        self.store.save(self._tasks)

    def remove(self, task_id: str) -> None:
        self._tasks = [item for item in self._tasks if item.id != task_id]
        self._state.pop(task_id, None)
        self.store.save(self._tasks)

    def start(self) -> None:
        self.reload()
        self.timer.start()

    def stop(self) -> None:
        self.timer.stop()

    def tick(self, now: datetime | None = None) -> None:
        now = now or datetime.now()
        minute = now.strftime("%Y-%m-%d %H:%M")
        if minute == self._last_minute:
            return
        self._last_minute = minute
        current = now.strftime("%H:%M")
        busy = self.is_busy()
        for task in self._tasks:
            if not task.enabled or task.run_time != current:
                continue
            if task.last_run[:10] == now.date().isoformat():
                continue
            if busy:
                # 自动回复优先：等它全部发完再跑，不标记 last_run，
                # 下一分钟继续检查（run_time 只匹配一分钟，故单独登记延迟队列）。
                self._defer(task)
                continue
            self.run(task.id)
        self._retry_deferred(busy)

    def _defer(self, task: TaskConfig) -> None:
        """自动回复未完成：登记推迟，状态提示等待。"""
        self._deferred.add(task.id)
        updated = replace(task, last_status="等待自动回复完成")
        self.update(updated)
        state = self.state(task.id)
        state.message = "等待自动回复完成"
        self.signals.message.emit(f"{task.name}：自动回复未完成，已推迟等待")

    def _retry_deferred(self, busy: bool) -> None:
        """自动回复完成后补跑被推迟的任务。"""
        if busy or not self._deferred:
            return
        pending = list(self._deferred)
        self._deferred.clear()
        for task_id in pending:
            task = next((item for item in self._tasks if item.id == task_id), None)
            if not task or not task.enabled:
                continue
            if task.last_run[:10] == date.today().isoformat():
                continue
            self.run(task_id)

    def run(self, task_id: str) -> tuple[str, int]:
        """立即执行一条任务，返回 (状态, 单子数)。"""
        task = next((item for item in self._tasks if item.id == task_id), None)
        if task is None:
            return "任务不存在", 0
        state = self.state(task_id)
        if state.running:
            return "正在运行", 0
        if self.is_busy():
            # 自动回复优先：所有入口（定时/手动）都先让路。
            self._defer(task)
            return "等待自动回复完成", 0
        state.running = True
        state.message = "抓取中"
        self.signals.task_started.emit(task_id)
        try:
            orders = fetch_orders(
                city_id=task.city_id,
                city_name=task.city_name,
                today_only=task.today_only,
                fetcher=self._fetch,
            )
            if not orders:
                status = "无符合条件的单子"
            elif not self._dispatch:
                status = "未连接发单通道"
            else:
                # 风控：群数设上限；同一群冷却期内的跳过；每群限量，多的留到下次。
                limit = max(1, min(ORDER_LIMIT_HARD,
                                   int(task.max_orders or BROADCAST_MAX_ORDERS)))
                batch = orders[:limit]
                group_limit = max(1, min(GROUP_LIMIT_HARD,
                                         int(task.max_groups or BROADCAST_MAX_GROUPS)))
                now_ts = time.monotonic()
                groups = list(dict.fromkeys(g for g in task.groups() if g))
                eligible = [
                    g for g in groups
                    if now_ts - self._group_sent_at.get(g, 0) >= GROUP_COOLDOWN_SECONDS
                ][:group_limit]
                skipped = [g for g in groups if g not in eligible]
                if not eligible:
                    status = "目标群均在冷却期，本次跳过"
                else:
                    for group in eligible:
                        self._dispatch(group, batch)
                        self._group_sent_at[group] = time.monotonic()
                    status = f"已发 {len(eligible)} 个群"
                    if skipped:
                        status += f"，跳过 {len(skipped)} 个（冷却/超限）"
                    if len(orders) > limit:
                        status += f"（每群 {limit} 条，剩余 {len(orders) - limit} 条）"
            updated = replace(
                task,
                last_run=datetime.now().isoformat(timespec="seconds"),
                last_status=status,
                last_count=len(orders),
            )
            self.update(updated)
            state.message = status
            self.signals.task_finished.emit(task_id, status, len(orders))
            return status, len(orders)
        except Exception as error:  # 抓单失败不能拖垮 UI
            status = f"失败：{error}"
            updated = replace(
                task,
                last_run=datetime.now().isoformat(timespec="seconds"),
                last_status=status[:120],
                last_count=0,
            )
            self.update(updated)
            state.message = status
            self.signals.task_finished.emit(task_id, status[:120], 0)
            return status, 0
        finally:
            state.running = False


def new_task_id() -> str:
    return datetime.now().strftime("%Y%m%d%H%M%S%f") + secrets.token_hex(3)
