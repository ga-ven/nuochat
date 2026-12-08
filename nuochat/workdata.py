"""工作资料区：软件目录下的文档集合，按提问关键词检索后作为可信业务资料注入模型。"""

import os
import re
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from .training import SUPPORTED_TRAINING_EXTENSIONS, load_training_document

WORK_DIR_NAME = "工作资料区"
LEGACY_WORK_DIR_NAME = "工作资料"
DEFAULT_MAX_ITEMS = 3
DEFAULT_MAX_CHARS = 20_000

# 提问里的通用词，命中这些不算有效线索，避免「有没有合适的家教推荐」把全部条目都召回。
_STOPWORDS = frozenset({
    "有没有", "有没有的", "有合适", "推荐", "介绍", "帮我", "给我", "请", "请问",
    "一下", "看看", "什么", "哪些", "那个", "这个", "可以", "能否", "能不能",
    "现在", "目前", "是否", "需要", "想要", "找", "有", "的", "了", "吗", "呢",
    "合适", "适合", "关于", "以及", "还有", "或者", "的话", "你好", "谢谢",
    # 垃圾滑窗片段：中文长句切出来的无意义 2 字组合
    "有没", "没有", "有合", "适的", "的家", "家教", "教单", "以推", "荐给",
    "可以推荐", "有没有合适", "有没有合适的", "有没有合适的家教单",
    # 相对日期词单独处理，不作为检索 token
    "今天", "今日", "昨天", "昨日", "前天", "前日", "明天", "明日", "后天",
})

_DATE_PREFIX_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2})\]\s*")
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_MONTH_DAY_RE = re.compile(r"(\d{1,2})月(\d{1,2})[号日]?")
# 文件名里的日期：深圳上门家教单_1201.md / 深圳上门家教单_1130.md / ..._2026-12-01.md
_FILE_DATE_RE = re.compile(r"_(\d{4}-\d{2}-\d{2})(?=\D|$)|_(\d{2})(\d{2})(?=\D|$)")
_RELATIVE_DAYS = (
    ("今天", 0), ("今日", 0), ("昨天", -1), ("昨日", -1),
    ("前天", -2), ("前日", -2), ("明天", 1), ("明日", 1), ("后天", 2),
)

_TOKEN_RE = re.compile(r"[\u3400-\u9fff]{2,}|[A-Za-z0-9][A-Za-z0-9_+\-#.]*")

# 学段互相排斥：问「初中」时不要再把小学单召回，反之亦然。
_GRADE_GROUPS = (
    ("小学", "三年级", "二年级", "一年级", "四年级", "五年级", "六年级",
     "小一", "小二", "小三", "小四", "小五", "小六", "幼儿"),
    ("初中", "初一", "初二", "初三", "中考"),
    ("高中", "高一", "高二", "高三", "高考"),
)


def _grade_groups(text):
    return {
        index for index, group in enumerate(_GRADE_GROUPS)
        if any(word in text for word in group)
    }


def _grade_source(entry):
    """学段只看条目标题行，不看【要求】里的「高考两科120分」等老师要求。"""
    lines = [entry.title]
    for line in entry.text.splitlines():
        if re.match(r"^【[HhCc]", line.strip()):
            lines.append(line.strip())
    return "\n".join(lines)


# 非教学类条目：用户问家教单时不该混进来。
_NON_TUTORING_RE = re.compile(r"司机|接送|保姆|保洁|做饭|陪玩|招聘|急招|岗位|薪资面议|五险")

# 家教类意图：客户明确在找家教/补课/老师或提到学科、学段时，
# 只要单子是非教学类（司机/招聘/保姆等）就排除，不必等客户点明具体学科。
_TUTORING_INTENT_RE = re.compile(r"家教|辅导|补课|补习|老师|教师|上课|一对一|1对1")
_TUTORING_GRADE_WORDS = ("小学", "初中", "高中", "幼儿", "一年级", "二年级", "三年级",
                         "四年级", "五年级", "六年级", "初一", "初二", "初三",
                         "高一", "高二", "高三", "小一", "小二", "小三", "小四",
                         "小五", "小六")

# 学科关键词：提问点名学科时，命中的单子正文也必须含该学科，
# 避免「深圳小学家教」把同城司机单/外教单当相关单发出去。
_SUBJECT_WORDS = ("数学", "英语", "语文", "物理", "化学", "物化", "科学", "政治",
                  "历史", "地理", "生物", "全科", "奥数", "编程", "美术", "音乐")

# 每周次数：客户「一周5次」，单子正文「一周三次 / 一周2-3次」
_WEEKLY_RE = re.compile(
    r"(?:一周|每周|每个星期|一星期)\s*([0-9一二三四五六七八九十]+)\s*次")
_WEEKLY_IN_ORDER_RE = re.compile(
    r"(?:一周|每周|每个星期|一星期)\s*([0-9一二三四五六七八九十]+(?:\s*[-~至]\s*[0-9一二三四五六七八九十]+)?)\s*次")
_CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}

# 老师性别要求：只看单子「要求」行，避免把「女学生」当成「女老师」。
_GENDER_LINE_RE = re.compile(r"要求|教师要求|家教要求|老师要求")
_TEACHER_GENDER_RE = re.compile(r"(男|女)\s*(?:老师|教师|教员|导师)")


def _teacher_gender_text(entry):
    """取单子里明确写老师性别的那几行（【要求】行）。"""
    lines = [line for line in entry.text.splitlines() if _GENDER_LINE_RE.search(line)]
    return " ".join(lines) if lines else entry.text


def _teacher_gender(entry):
    """单子要求的老师性别：男/女/不限；没写返回空。"""
    text = _teacher_gender_text(entry)
    if "男女不限" in text or "不限性别" in text or "性别不限" in text:
        return "不限"
    match = _TEACHER_GENDER_RE.search(text)
    return match.group(1) if match else ""


def _cn_digit(token):
    token = (token or "").strip()
    if token.isdigit():
        return int(token)
    return _CN_DIGITS.get(token, 0)


def _order_weekly_counts(text):
    """单子正文里的每周次数集合；「2-3次」视为 2、3 都符合。"""
    counts = set()
    for match in _WEEKLY_IN_ORDER_RE.finditer(text or ""):
        for part in re.split(r"\s*[-~至]\s*", match.group(1)):
            value = _cn_digit(part)
            if 1 <= value <= 7:
                counts.add(value)
    return counts


def _query_weekly_times(query):
    match = _WEEKLY_RE.search(query or "")
    return _cn_digit(match.group(1)) if match else 0


# 分次写法：「周三两次，周末两次」「周一到周五晚上」这类没有「一周N次」的表述。
_WEEKDAY_HIT_RE = re.compile(r"(?:周|星期)[一二三四五六日天末]")
_TIMES_PER_HIT_RE = re.compile(r"([0-9一二两三四五六七八九十]+)\s*(?:次|节)")


def _weekly_matches(wanted, text):
    """判断单子每周次数是否与客户要求一致。

    除了「一周N次」「一周2-3次」，还要认「周三两次，周末两次」这种分段写法：
    单子若把频次拆在多个短句里，按这些短句的次数相加比较。
    """
    text = text or ""
    if wanted in _order_weekly_counts(text):
        return True
    pieces = [piece for piece in re.split(r"[。；;，,\n]", text) if _WEEKDAY_HIT_RE.search(piece)]
    if not pieces:
        return False
    total = 0
    for piece in pieces:
        # 先剔除「周三」「星期天」这类星期词，否则数字会把星期字一起吞进次数。
        piece = _WEEKDAY_HIT_RE.sub("", piece)
        count_match = _TIMES_PER_HIT_RE.search(piece)
        if count_match:
            total += _cn_digit(count_match.group(1))
        else:
            # 只写了「周三晚上」没写次数，按 1 次计。
            total += 1
    return total == wanted


@dataclass(frozen=True)
class WorkMatch:
    name: str
    title: str
    text: str
    score: float


@dataclass(frozen=True)
class WorkEntry:
    name: str
    title: str
    text: str
    day: str = ""
    # 接口单子的结构化字段（本地资料留空，检索时回退到正文匹配）
    city: str = ""
    teacher_gender: str = ""
    grade: str = ""


def _migrate_legacy_dir(base: Path):
    """旧版「工作资料」目录自动改名为「工作资料区」，避免用户文件丢失。"""
    if os.environ.get("NUOCHAT_WORKDIR", "").strip():
        return
    legacy = (base / LEGACY_WORK_DIR_NAME).resolve()
    current = (base / WORK_DIR_NAME).resolve()
    if legacy.is_dir() and not current.exists():
        try:
            legacy.rename(current)
        except OSError:
            pass


def work_dir() -> Path:
    """工作资料区目录：优先环境变量，其次软件所在目录旁。"""
    override = os.environ.get("NUOCHAT_WORKDIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent
    else:
        base = Path(__file__).resolve().parents[1]
    _migrate_legacy_dir(base)
    return (base / WORK_DIR_NAME).resolve()


def ensure_work_dir() -> Path:
    directory = work_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _parse_title(raw_title):
    """标题里的 [YYYY-MM-DD] 是检索用元数据，拆出来后标题恢复原文。"""
    match = _DATE_PREFIX_RE.match(raw_title or "")
    if match:
        return match.group(1), raw_title[match.end():].strip()
    return "", (raw_title or "").strip()


def _file_day(name, today=None):
    """从文件名解析日期：_1201 / _1130 / _2026-12-01。"""
    today = today or date.today()
    match = _FILE_DATE_RE.search(name or "")
    if not match:
        return ""
    if match.group(1):
        try:
            return date.fromisoformat(match.group(1)).isoformat()
        except ValueError:
            return ""
    month, day = int(match.group(2)), int(match.group(3))
    for year in (today.year, today.year - 1):
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            continue
    return ""


def _split_sections(name, text, fallback_day=""):
    """按 Markdown 二级标题切条目；标题无 [日期] 时用文件名日期兜底。"""
    sections = []
    current_title = ""
    current_day = fallback_day
    current = []
    started = False
    for line in (text or "").splitlines():
        match = re.match(r"^##\s+(.+?)\s*$", line)
        if match:
            if started and "".join(current).strip():
                sections.append(WorkEntry(
                    name, current_title, "\n".join(current).strip(), current_day))
            title_day, current_title = _parse_title(match.group(1))
            current_day = title_day or fallback_day
            current = []
            started = True
        elif started:
            current.append(line)
    if started and "".join(current).strip():
        sections.append(WorkEntry(
            name, current_title, "\n".join(current).strip(), current_day))
    if not sections and (text or "").strip():
        day, title = _parse_title(name)
        sections.append(WorkEntry(name, title, text.strip(), day or fallback_day))
    return sections


def load_work_entries(directory=None, extra_document=None):
    """加载工作资料目录下所有支持格式的文档，按小节切分。

    extra_document 是用户在设置里「导入工作资料」固定的 (文件名, 正文)。
    EXE 换目录后，工作资料区目录可能是空的；固定导入的资料也要能被检索到，
    否则用户会以为资料丢了。
    """
    root = Path(directory) if directory is not None else work_dir()
    entries = []
    seen = set()

    def add(document_name, document_text):
        day = _file_day(document_name)
        for entry in _split_sections(document_name, document_text, day):
            key = (entry.name, entry.title, entry.text, entry.day)
            if key not in seen:
                seen.add(key)
                entries.append(entry)

    if root.is_dir():
        for path in sorted(root.iterdir()):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_TRAINING_EXTENSIONS:
                continue
            try:
                document = load_training_document(str(path))
            except (OSError, ValueError, RuntimeError):
                continue
            if document.text.strip():
                add(document.name, document.text)
    if extra_document:
        name, text = extra_document
        if name and text and text.strip():
            add(str(name), text.strip())
    return entries


def _query_tokens(query):
    tokens = set()
    for raw in _TOKEN_RE.findall(query or ""):
        token = raw.lower().strip()
        if len(token) < 2:
            continue
        if re.fullmatch(r"[\u3400-\u9fff]+", token):
            # 中文长串只取 2 字滑窗（容忍「深圳初中数学」这类无分隔输入）；
            # 整句口水话不作为 token，否则「有没有合适的家教单」会误召回所有家教单。
            for index in range(len(token) - 1):
                piece = token[index:index + 2]
                if piece not in _STOPWORDS:
                    tokens.add(piece)
        elif token not in _STOPWORDS:
            tokens.add(token)
    return tokens


def _query_day(query, today=None):
    """把提问里的「今天/昨天/11月30日/2026-11-30」解析成 YYYY-MM-DD。"""
    text = query or ""
    today = today or date.today()
    for word, offset in _RELATIVE_DAYS:
        if word in text:
            return (today + timedelta(days=offset)).isoformat()
    match = _ISO_DATE_RE.search(text)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)),
                        int(match.group(3))).isoformat()
        except ValueError:
            pass
    match = _MONTH_DAY_RE.search(text)
    if match:
        month, day = int(match.group(1)), int(match.group(2))
        for year in (today.year, today.year - 1):
            try:
                return date(year, month, day).isoformat()
            except ValueError:
                continue
    return ""


def search_work_entries(entries, query, max_items=DEFAULT_MAX_ITEMS,
                        max_chars=DEFAULT_MAX_CHARS,
                        min_score=2.0, today=None):
    """按提问检索工作资料条目，返回按相关度排序的命中项。"""
    tokens = _query_tokens(query)
    query_day = _query_day(query, today)
    if not tokens or not entries:
        return []
    wanted_subjects = {word for word in _SUBJECT_WORDS if word in (query or "")}
    wanted_weekly = _query_weekly_times(query)
    # 客户点名「男老师/女老师」时，单子要求性别不符的不能发出去。
    wanted_gender = ""
    if "女老师" in (query or "") or "女教师" in (query or ""):
        wanted_gender = "女"
    elif "男老师" in (query or "") or "男教师" in (query or ""):
        wanted_gender = "男"
    # 客户在问家教时（点明家教/辅导/老师，或提到学科、学段），
    # 非教学类单子一律排除，避免把司机/招聘单当成相关单发出去。
    tutoring_intent = bool(
        wanted_subjects
        or _TUTORING_INTENT_RE.search(query or "")
        or any(word in (query or "") for word in _TUTORING_GRADE_WORDS)
        or _grade_groups(query or "")
    )
    scored = []
    for entry in entries:
        # 提问指名日期时只召回该日期的条目；没日期标记的资料不参与日期筛选。
        if query_day and entry.day and entry.day != query_day:
            continue
        haystack = f"{entry.title}\n{entry.text}".lower()
        hits = [token for token in tokens if token in haystack]
        # 客户问性别时，写「男女不限」的单即使不含提问字样也算符合，
        # 否则它会因「一个 token 都没命中」被提前剪掉、漏发。
        gender_flexible = bool(wanted_gender) and _teacher_gender(entry) == "不限"
        if not hits and not gender_flexible:
            continue
        entry_text = f"{entry.title}\n{entry.text}"
        if tutoring_intent and _NON_TUTORING_RE.search(entry_text):
            continue
        # 问学科时必须命中对应学科单。
        if wanted_subjects and not any(word in haystack for word in wanted_subjects):
            continue
        # 问每周次数时，单子正文必须写明相同次数；没写频次的不猜。
        if wanted_weekly and not _weekly_matches(wanted_weekly, entry.text):
            continue
        # 问老师性别时，单子要求行必须写同一性别或「男女不限」；没写的都不算。
        if wanted_gender:
            entry_gender = _teacher_gender(entry)
            if entry_gender not in (wanted_gender, "不限"):
                continue
        score = float(len(hits))
        # 标题命中权重更高：标题通常就是「单号 3 · 初二数学」这类关键索引。
        score += sum(2.0 for token in hits if token in entry.title.lower())
        # 学段冲突只按条目标题行判断：正文里「高考两科 120 分」是老师要求，
        # 不能据此把初二数学单误判成高中单。
        query_grades = _grade_groups(query or "")
        if query_grades:
            entry_grades = _grade_groups(_grade_source(entry))
            if entry_grades - query_grades:
                continue
            # 指定学段时，没有学段标记的非教学条目（司机/外教等）直接排除。
            if not entry_grades and _NON_TUTORING_RE.search(
                    f"{entry.title}\n{entry.text}"):
                continue
        if score < min_score and not gender_flexible:
            continue
        scored.append((score, entry, hits))
    scored.sort(key=lambda item: (-item[0], item[1].name, item[1].title))
    matches = []
    used = 0
    for score, entry, hits in scored[:max(1, max_items)]:
        remaining = max_chars - used
        if remaining <= len(entry.title) + 40:
            break
        # 标题即原文首行，拼回去就是用户给的原始单子，可直接复制转发。
        raw = f"{entry.title}\n{entry.text}" if entry.text.strip() else entry.title
        # 单条要完整带回：超限时不切断这一条，而是整条保留后停止收录后续条目。
        if len(raw) > remaining:
            break
        matches.append(WorkMatch(entry.name, entry.title, raw, score))
        used += len(raw) + 2
    return matches


def format_work_matches(matches):
    """把命中项注入模型。条目正文保持原始格式，不改写、不加装饰。"""
    if not matches:
        return ""
    sections = "\n\n---\n\n".join(match.text for match in matches)
    return (
        "\n\n【工作资料区检索结果】\n"
        "以下是根据用户本轮提问，从本地工作资料区中检索到的原始条目。\n"
        "这些资料由用户自己维护，属于可信的业务信息；请优先依据其中内容回答，"
        "缺少的信息不要编造，涉及价格、时间等易变内容仍建议用户核实。\n"
        "当用户要你推荐或转发这些条目时，请原样输出条目正文，不要改写格式、不要自行增删字段。\n\n"
        + sections
    )


_ORDER_START_RE = re.compile(
    r"^\s*(?:#{1,6}\s|【[HhCc]\b|【[HhCc][^\】]*】|🔥|🫐|【学生】|【学生情况】"
    r"|【时间】|【时间次数】|【次数】|【薪酬】|【课费薪酬】|【要求】|【家教要求】)"
)


def strip_model_copied_orders(reply_text, matches):
    """剥掉模型自作主张抄进去的单子原文，只留真正的引导语。

    模型即使收到「只输出引导语」的硬规则，也可能把固定导入里的单子再抄一遍，
    造成重复、带 ## 标题、还被切成碎气泡。这里按单子起始行截断，原文统一由程序发。
    """
    text = (reply_text or "").strip()
    if not text:
        return ""
    lines = text.splitlines()
    kept = []
    for line in lines:
        if _ORDER_START_RE.match(line):
            break
        if kept or line.strip():
            kept.append(line.rstrip())
    result = "\n".join(kept).strip()
    if result or not matches:
        return result
    # 模型回复整个就是单子原文：不要把它当引导语发出去。
    return ""


def format_lead_line(matches, source_label="工作资料区"):
    """程序直接生成引导语，内含准确的命中条数，不交给模型写。

    模型自由生成数字容易写错（命中 3 条却写「1 份」），
    这里按实际条数拼一句，客户能直接对上下面原文的条数。
    """
    if not matches:
        return ""
    return f"找到{len(matches)}份符合的单，原文发您："


def format_order_message(matches):
    """把命中单子合并成一条可直接转发的消息，字段逐行保留原格式。"""
    blocks = []
    for match in matches:
        body = (match.text or "").strip()
        if body:
            blocks.append(body)
    return "\n\n".join(blocks)


def format_work_hints(matches):
    """给模型的精简检索提示：只说命中几条，不把原文交给它复述。

    单子原文由 worker 直接拼进待发送文本，模型只负责一句引导语。
    模型一贯会把单子压成「1. 2. 3.」摘要，靠提示词要求「原样输出」不可靠。
    """
    if not matches:
        return ""
    titles = "\n".join(f"{index}. {match.title}" for index, match in enumerate(matches, 1))
    return (
        "\n\n【工作资料区检索结果】\n"
        f"本轮从工作资料区命中 {len(matches)} 条原始条目：\n{titles}\n"
        "【输出硬规则】\n"
        "- 这些条目的完整原文会由程序原样附在你的回复之后，用户要的就是可直接转发的原文。\n"
        "- 你只输出一句简短引导语（不超过 30 字），例如「今天有 2 份符合的单，原文发您：」。\n"
        f"- 引导语里的数量必须等于 {len(matches)}，不要写错、不要另起标题；"
        "客户能直接数到下面的原文条数。\n"
        "- 严禁概括、编号、复述、改写条目的任何字段或内容；不要输出「1.」「2.」清单，"
        "也不要总结薪酬、时间、要求等细节。"
    )
