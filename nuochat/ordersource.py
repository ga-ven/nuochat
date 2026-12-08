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

# 城市别名 → 接口 city_id（取自接口返回的 city 对象，不能用猜的）。
# 按名字长度倒序匹配，避免「北京市朝阳」先命中「北京」这类问题。
_CITY_IDS = {
    # 广东
    "深圳": 196, "深圳市": 196, "南山": 196, "福田": 196, "宝安": 196,
    "龙岗": 196, "龙华": 196, "罗湖": 196, "坪山": 196, "光明": 196, "盐田": 196,
    "东莞": 210, "东莞市": 210, "珠海": 207, "珠海市": 207,
    "广州": 158, "广州市": 158, "佛山": 220, "佛山市": 220,
    "惠州": 212, "惠州市": 212, "中山": 211, "中山市": 211,
    "汕头": 163, "汕头市": 163, "湛江": 218, "湛江市": 218,
    # 直辖市 / 一线
    "北京": 1, "北京市": 1, "朝阳": 1, "海淀": 1, "通州": 1,
    "上海": 2, "上海市": 2, "浦东": 2, "徐汇": 2,
    "天津": 4, "天津市": 4, "重庆": 5, "重庆市": 5,
    # 其它常见城市
    "杭州": 73, "杭州市": 73, "宁波": 75, "宁波市": 75,
    "南京": 50, "南京市": 50, "苏州": 55, "苏州市": 55, "无锡": 56,
    "成都": 167, "成都市": 167, "武汉": 87, "武汉市": 87,
    "长沙": 88, "长沙市": 88, "西安": 151, "西安市": 151,
    "厦门": 234, "厦门市": 234, "福州": 200, "福州市": 200,
    "青岛": 91, "青岛市": 91, "济南": 89, "济南市": 89,
    "郑州": 115, "郑州市": 115, "合肥": 135, "合肥市": 135,
    "昆明": 171, "昆明市": 171, "大连": 42, "大连市": 42,
    "沈阳": 40, "沈阳市": 40, "哈尔滨": 30, "哈尔滨市": 30,
    "长春": 34, "长春市": 34, "石家庄": 106, "石家庄市": 106,
    "南昌": 169, "南昌市": 169, "南宁": 228, "南宁市": 228,
    "贵阳": 174, "贵阳市": 174, "太原": 118, "太原市": 118,
    "兰州": 190, "兰州市": 190, "海口": 233, "海口市": 233,
}

# 匹配时按别名长度降序，避免短别名抢先命中。
_CITY_ALIASES = sorted(_CITY_IDS, key=len, reverse=True)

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
# 「这2天 / 近三天 / 最近2天」→ 从 today-(N-1) 到 today
_RECENT_DAYS_RE = re.compile(r"(?:这|近|最近|这几| past\s*)?\s*([0-9一二三四五六七八九十]+)\s*天(?:内|以来)?")
_CN_DIGITS = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}

# 每周次数：客户「一周5次/每周五次」和单子「一周三次/每周2-3次」
_WEEKLY_RE = re.compile(
    r"(?:一周|每周|每个星期|一星期)\s*([0-9一二三四五六七八九十]+)\s*次")
# 单子正文里「一周三次」「一周2-3次」「2次/周」
_WEEKLY_IN_ORDER_RE = re.compile(
    r"(?:一周|每周|每个星期|一星期)\s*([0-9一二三四五六七八九十]+(?:\s*[-~至]\s*[0-9一二三四五六七八九十]+)?)\s*次")


def _digit(token: str) -> int:
    token = token.strip()
    if token.isdigit():
        return int(token)
    if token in _CN_DIGITS:
        return _CN_DIGITS[token]
    return 0


def _order_weekly_counts(text: str) -> set[int]:
    """从单子正文提取每周次数集合；「2-3次」视为 2 和 3 都符合。"""
    result = set()
    for match in _WEEKLY_IN_ORDER_RE.finditer(text or ""):
        token = match.group(1)
        parts = re.split(r"\s*[-~至]\s*", token)
        for part in parts:
            count = _digit(part)
            if 1 <= count <= 7:
                result.add(count)
    return result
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
    day_start: date | None = None   # 近 N 天的起始日（含）
    teacher_gender: str = ""        # 男老师 / 女老师
    weekly_times: int = 0           # 每周次数（一周5次）
    keyword: str = ""

    def has_filter(self) -> bool:
        return bool(self.city_id or self.districts or self.subjects
                    or self.grades or self.day or self.day_start
                    or self.teacher_gender or self.weekly_times
                    or self.keyword)


def parse_query(text: str, today: date | None = None) -> OrderQuery:
    """从客户提问里提取城市/学科/学段/日期线索。"""
    today = today or date.today()
    raw = text or ""
    city_id = 0
    city_name = ""
    for name in _CITY_ALIASES:
        if name in raw:
            city_id = _CITY_IDS[name]
            # 用规范城市名（深圳/东莞等），不要用「南山」这种区名当 city_name
            city_name = {
                196: "深圳市", 1: "北京市", 2: "上海市", 4: "天津市", 5: "重庆市",
            }.get(city_id, name.rstrip("市"))
            break

    districts = tuple(word for word in _DISTRICTS if word in raw)
    subjects = tuple(word for word in _SUBJECTS if word in raw)
    grades = _normalize_grades(word for word in _GRADE_WORDS if word in raw)

    # 老师性别：「男老师/女老师/男老师优先」；只看老师要求，不看学生性别。
    teacher_gender = ""
    if "男女不限" in raw or "不限性别" in raw or "性别不限" in raw:
        teacher_gender = "不限"
    elif "女老师" in raw or "女教师" in raw:
        teacher_gender = "女"
    elif "男老师" in raw or "男教师" in raw:
        teacher_gender = "男"

    weekly_times = 0
    weekly_match = _WEEKLY_RE.search(raw)
    if weekly_match:
        weekly_times = _digit(weekly_match.group(1))

    day = None
    day_start = None
    recent = _RECENT_DAYS_RE.search(raw)
    if recent:
        token = recent.group(1)
        count = int(token) if token.isdigit() else _CN_DIGITS.get(token, 0)
        if 2 <= count <= 30:
            day = today
            day_start = today - timedelta(days=count - 1)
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
                      subjects=subjects, grades=grades, day=day,
                      day_start=day_start, teacher_gender=teacher_gender,
                      weekly_times=weekly_times)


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
        key = (query.city_id, query.day, query.day_start)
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
                earliest = query.day_start or query.day
                if earliest is not None and row_day and row_day < earliest.isoformat():
                    stop = True
                    break
                content = str(row.get("content") or "").strip()
                if not content or content in seen:
                    continue
                seen.add(content)
                title = _first_line(content)
                city_obj = row.get("city")
                city_name = ""
                if isinstance(city_obj, dict):
                    city_name = str(city_obj.get("name") or "").strip()
                elif city_obj:
                    city_name = str(city_obj).strip()
                entries.append(WorkEntry(
                    name=f"接口单_{row.get('id', '')}",
                    title=title,
                    text=content,
                    day=row_day,
                    city=city_name,
                    teacher_gender=str(row.get("teacher_gender") or "").strip(),
                    grade=str(row.get("grade") or "").strip(),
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
        wanted_city = query.city_name.rstrip("市") if query.city_name else ""
        for entry in entries:
            # 城市：接口单有结构化 city 字段时优先用它校验，
            # 避免 city_id 映射不准时抓错城市（如把北京单当深圳）。
            if wanted_city and entry.city and wanted_city not in entry.city:
                continue
            if query.day_start is not None:
                # 近 N 天：区间内都要，且必须有日期标记（无日期的不猜）。
                if not entry.day:
                    continue
                if not (query.day_start.isoformat() <= entry.day <= query.day.isoformat()):
                    continue
            elif query.day is not None and entry.day != query.day.isoformat():
                continue
            # 老师性别：只认单子「要求」行里明确写了性别的，避免把女生学生单当男老师单。
            if query.teacher_gender and query.teacher_gender != "不限":
                # 接口单优先用结构化 teacher_gender 字段（值如「男」「女」「不限」）
                if entry.teacher_gender:
                    entry_gender = entry.teacher_gender
                    if not ("不限" in entry_gender or query.teacher_gender in entry_gender):
                        continue
                else:
                    req = _teacher_gender_text(entry.text)
                    wanted = query.teacher_gender + "老师"
                    other = ("女" if query.teacher_gender == "男" else "男") + "老师"
                    flexible = ("男女不限" in req or "不限性别" in req
                                or "性别不限" in req)
                    # 要求行里得写了目标性别或「男女不限」，写了相反性别的排除。
                    if other in req or not (wanted in req or flexible):
                        continue
            # 每周次数：客户明确说了次数时，单子正文必须写明相同次数才命中；
            # 没写频次的单子不能猜，一律排除。
            if query.weekly_times and query.weekly_times not in _order_weekly_counts(entry.text):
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


def _teacher_gender_text(text: str) -> str:
    """取单子里明确写老师性别的那几行（【要求】行）。

    有些单子把「女孩」「女学生」写在【学生】里，那不是老师性别要求；
    没有【要求】行时才回退到全文。
    """
    lines = [line for line in (text or "").splitlines() if "要求" in line]
    return " ".join(lines) if lines else (text or "")


def _first_line(content: str) -> str:
    for line in content.splitlines():
        line = line.strip()
        if line:
            return line[:80]
    return "接口单"
