"""单子接口检索：按客户提问从家教网接口实时找单子。

和 workdata 的本地检索返回同构的 WorkEntry，方便客服链路复用同一套
「检索 → 原文整块发送 → 模型只写引导语」的流程。

接口失败/超时时抛异常，由调用方回退到本地工作资料区，不让客服断供。
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from .scheduler import API_URL, DEFAULT_SOURCE, FETCH_TIMEOUT, PAGE_LIMIT, MAX_PAGES
from .workdata import WorkEntry, WorkMatch

# 城市别名 → 接口 city_id。只列常见城市，其它城市用关键词匹配。
_CITY_IDS = {
    "深圳": 196, "深圳市": 196, "南山": 196, "福田": 196, "宝安": 196,
    "龙岗": 196, "龙华": 196, "罗湖": 196, "坪山": 196, "光明": 196,
    "东莞": 210, "东莞市": 210, "珠海": 207, "珠海市": 207,
    "广州": 158, "广州市": 158, "佛山": 220, "佛山市": 220,
    "惠州": 212, "惠州市": 212, "中山": 211, "中山市": 211,
}

# 学科关键词（接口 subject 字段 / 单子正文都会带）
_SUBJECTS = ("数学", "英语", "语文", "物理", "化学", "物化", "科学", "政治",
             "历史", "地理", "生物", "全科", "奥数", "编程", "美术", "音乐")
_GRADE_WORDS = ("小学", "初中生", "高中", "高中生", "幼儿", "一年级", "二年级", "三年级",
                "四年级", "五年级", "六年级", "初一", "初二", "初三", "小学生",
                "高一", "高二", "高三", "小一", "小二", "小三", "小四", "小五", "小六")

# 深圳区名：客户说「宝安区」时要能筛出宝安的单，不能混进福田/南山。
_DISTRICTS = ("宝安", "南山", "福田", "罗湖", "龙岗", "龙华", "坪山", "光明",
              "盐田", "大鹏")

# 学段归一：把「初中生/初一/初二/初三」统一到「初中」，避免把高一/高二误判成初中。
def _normalize_grades(words):
    result = set()
    for word in words:
        if word in ("初一", "初二", "初三", "初中生"):
            result.add("初中")
        elif word in ("高一", "高二", "高三", "高中生"):
            result.add("高中")
        elif word in ("小一", "小二", "小三", "小四", "小五", "小六", "小学生"):
            result.add("小学")
        else:
            result.add(word)
    return tuple(result)

_RELATIVE_DAYS = (("今天", 0), ("今日", 0), ("昨天", -1), ("昨日", -1),
                  ("前天", -2), ("前日", -2))
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_MONTH_DAY_RE = re.compile(r"(\d{1,2})月(\d{1,2})[号日]?")

CACHE_SECONDS = 300  # 5 分钟，避免每条客户消息都打接口


@dataclass(frozen=True)
class OrderQuery:
    city_id: int = 0
    city_name: str = ""
    districts: tuple[str, ...] = ()
    subjects: tuple[str, ...] = ()
    grades: tuple[str, ...] = ()
    day: date | None = None
    keyword: str = ""

    def has_filter(self) -> bool:
        return bool(self.city_id or self.districts or self.subjects
                    or self.grades or self.day or self.keyword)


def parse_query(text: str, today: date | None = None) -> OrderQuery:
    """从客户提问里提取城市/学科/学段/日期线索。"""
    today = today or date.today()
    raw = text or ""
    city_id = 0
    city_name = ""
    for name, cid in _CITY_IDS.items():
        if name in raw:
            city_id = cid
            # 用规范城市名（深圳/东莞等），不要用「南山」这种区名当 city_name
            city_name = "深圳市" if cid == 196 else name.rstrip("市")
            break

    districts = tuple(word for word in _DISTRICTS if word in raw)
    subjects = tuple(word for word in _SUBJECTS if word in raw)
    grades = _normalize_grades(word for word in _GRADE_WORDS if word in raw)

    day = None
    iso = _ISO_DATE_RE.search(raw)
    if iso:
        try:
            day = date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
        except ValueError:
            day = None
    if day is None:
        for word, offset in _RELATIVE_DAYS:
            if word in raw:
                day = today + timedelta(days=offset)
                break
    if day is None:
        md = _MONTH_DAY_RE.search(raw)
        if md:
            try:
                candidate = date(today.year, int(md.group(1)), int(md.group(2)))
                if candidate > today:
                    candidate = candidate.replace(year=today.year - 1)
                day = candidate
            except ValueError:
                pass

    return OrderQuery(city_id=city_id, city_name=city_name, districts=districts,
                      subjects=subjects, grades=grades, day=day)


def _request_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={"Referer": DEFAULT_SOURCE, "User-Agent": "Mozilla/5.0 (NuoChat ordersource)",
                 "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT) as response:
        return json.loads(response.read().decode("utf-8-sig"))


class OrderSource:
    """带缓存的接口单子源。"""

    def __init__(self, fetcher=None, cache_seconds: int = CACHE_SECONDS):
        self._fetcher = fetcher or _request_json
        self.cache_seconds = cache_seconds
        self._cache: dict[tuple, tuple[float, list[WorkEntry]]] = {}
        self._lock = threading.Lock()

    def fetch(self, query: OrderQuery, today: date | None = None) -> list[WorkEntry]:
        """抓接口单子并转成 WorkEntry；失败直接抛异常让调用方回退。"""
        today = today or date.today()
        key = (query.city_id, query.day)
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(key)
            if hit and now - hit[0] < self.cache_seconds:
                return self._filter(hit[1], query)

        params = {
            "province_id": "", "city_id": query.city_id or "",
            "district_id": "", "subject_id": "", "grade": "", "keyword": "",
            "sort": "time", "teacher_type": "", "start_date": "", "end_date": "",
            "page": 1, "limit": PAGE_LIMIT,
        }
        entries: list[WorkEntry] = []
        seen: set[str] = set()
        for page in range(1, MAX_PAGES + 1):
            params["page"] = page
            url = API_URL + "?" + urllib.parse.urlencode(params)
            payload = self._fetcher(url)
            rows = payload.get("data", []) if isinstance(payload, dict) else []
            if not rows:
                break
            stop = False
            for row in rows:
                if not isinstance(row, dict):
                    continue
                created = str(row.get("create_time") or "")
                row_day = created[:10]
                if query.day is not None and row_day and row_day < query.day.isoformat():
                    stop = True
                    break
                content = str(row.get("content") or "").strip()
                if not content or content in seen:
                    continue
                seen.add(content)
                title = _first_line(content)
                entries.append(WorkEntry(
                    name=f"接口单_{row.get('id', '')}",
                    title=title,
                    text=content,
                    day=row_day,
                ))
            if stop:
                break
            total = payload.get("total") if isinstance(payload, dict) else None
            if isinstance(total, int) and page * PAGE_LIMIT >= total:
                break

        with self._lock:
            self._cache[key] = (time.monotonic(), entries)
        return self._filter(entries, query)

    @staticmethod
    def _filter(entries: list[WorkEntry], query: OrderQuery) -> list[WorkEntry]:
        result = []
        for entry in entries:
            if query.day is not None and entry.day != query.day.isoformat():
                continue
            # 区县必须匹配：问「宝安区」不能把福田/南山的单子发出来。
            if query.districts and not any(d in entry.text for d in query.districts):
                continue
            if query.subjects and not any(s in entry.text for s in query.subjects):
                continue
            # 学段严格匹配：单子正文也要归一化，避免「初中」误命中高一/高二。
            if query.grades:
                entry_words = _normalize_grades(
                    word for word in _GRADE_WORDS if word in entry.text)
                if not any(g in entry_words for g in query.grades):
                    continue
            result.append(entry)
        return result

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()


def to_matches(entries: list[WorkEntry], limit: int = 3) -> list[WorkMatch]:
    """接口条目直接转成检索命中（已按提问筛过），交给现有原文发送链路。"""
    return [
        WorkMatch(name=entry.name, title=entry.title, text=entry.text, score=10.0)
        for entry in entries[:limit]
    ]


def _first_line(content: str) -> str:
    for line in content.splitlines():
        line = line.strip()
        if line:
            return line[:80]
    return "接口单"
