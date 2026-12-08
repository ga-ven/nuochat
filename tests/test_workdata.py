import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from nuochat.workdata import (
    WorkEntry, format_lead_line, format_order_message, format_work_hints,
    format_work_matches, load_work_entries, search_work_entries,
    strip_model_copied_orders, work_dir,
)


class WorkDataTests(unittest.TestCase):
    def _entries(self):
        return [
            WorkEntry("单子.md", "单号 1 · 三年级数学（南山）",
                      "- 地区：深圳南山\n- 年级：三年级 数学\n- 薪酬：200/次\n- 标签：小学数学"),
            WorkEntry("单子.md", "单号 2 · 初二数学（前海）",
                      "- 地区：深圳南山\n- 年级：初二 数学\n- 薪酬：260/次\n- 标签：初中数学 中考"),
            WorkEntry("单子.md", "单号 3 · 初三物化（三湘海尚）",
                      "- 地区：深圳南山\n- 年级：初三 物理 化学\n- 薪酬：280/次\n- 要求：女老师 高考两科120分"),
            WorkEntry("单子.md", "单号 4 · 幼儿英语外教（碧海湾）",
                      "- 地区：深圳南山\n- 年级：3-5岁 幼儿 英语\n- 薪酬：时薪300起\n- 标签：白人外教"),
        ]

    def test_work_dir_defaults_to_software_directory(self):
        directory = work_dir()
        self.assertEqual(directory.name, "工作资料区")
        self.assertTrue(directory.is_absolute())

    def test_work_dir_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"NUOCHAT_WORKDIR": tmp}):
                self.assertEqual(work_dir(), Path(tmp).resolve())

    def test_load_entries_splits_by_markdown_heading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "单子.md"
            path.write_text(
                "# 深圳家教单\n> 说明文字不计入条目\n\n"
                "## 单号 1 · 三年级数学\n- 薪酬：200/次\n\n"
                "## 单号 2 · 初二数学\n- 薪酬：260/次\n",
                encoding="utf-8",
            )
            entries = load_work_entries(tmp)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].title, "单号 1 · 三年级数学")
        self.assertEqual(entries[1].title, "单号 2 · 初二数学")

    def test_load_entries_ignores_unsupported_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "note.exe").write_bytes(b"MZ")
            (Path(tmp) / "单子.txt").write_text("## 单号 1 · 数学\n- 深圳", encoding="utf-8")
            entries = load_work_entries(tmp)
        self.assertEqual(len(entries), 1)

    def test_search_matches_subject_and_city(self):
        matches = search_work_entries(
            self._entries(), "数学 深圳 初中 有没有合适的家教单 可以推荐给我")
        self.assertTrue(matches)
        self.assertIn("初二数学", matches[0].title)

    def test_search_excludes_conflicting_grade(self):
        matches = search_work_entries(self._entries(), "深圳 小学 数学")
        titles = [item.title for item in matches]
        self.assertTrue(any("三年级" in title for title in titles))
        self.assertFalse(any("初二" in title or "初三" in title for title in titles))

    def test_search_excludes_non_tutoring_order_when_subject_named(self):
        """问「深圳小学家教」不能把同城的司机单当相关单发出去。"""
        entries = [
            WorkEntry("单子.md", "深圳司机招聘", "- 地区：深圳南山\n- 岗位：司机 接送"),
            WorkEntry("单子.md", "单号 1 · 三年级数学", "- 地区：深圳南山\n- 年级：三年级 数学"),
        ]
        matches = search_work_entries(entries, "深圳小学家教 一周5次")
        titles = [item.title for item in matches]
        self.assertFalse(any("司机" in title for title in titles))
        # 频次不符的小学单也不该命中：单子没写每周 5 次。
        self.assertFalse(matches)

    def test_tutoring_intent_excludes_non_tutoring_even_without_subject(self):
        """客户只说「深圳小学家教」没点学科时，招聘/司机类单也要被排除。"""
        entries = [
            WorkEntry("单子.md", "深圳急招司机", "- 地区：深圳南山\n- 岗位：司机 接送\n- 薪资面议"),
            WorkEntry("单子.md", "单号 1 · 三年级家教", "- 地区：深圳南山\n- 年级：三年级 家教"),
        ]
        matches = search_work_entries(entries, "深圳小学家教 一周5次")
        titles = [item.title for item in matches]
        self.assertFalse(any("司机" in title or "招聘" in title for title in titles))
        # 没写频次的教训单也不猜。
        self.assertFalse(matches)

    def test_plain_query_still_returns_non_tutoring(self):
        """客户没表达家教意图时（如只问司机），不能被误排除。"""
        entries = [WorkEntry("单子.md", "深圳司机招聘", "- 地区：深圳南山\n- 岗位：司机 接送")]
        matches = search_work_entries(entries, "深圳 司机")
        self.assertEqual([item.title for item in matches], ["深圳司机招聘"])

    def test_search_filters_teacher_gender(self):
        """客户问「男老师的家教单」，要求女老师的单不能发出去。"""
        entries = [
            WorkEntry("单子.md", "🔥小五数学（福田）",
                      "【学生】女孩\n【要求】女老师，英语好"),
            WorkEntry("单子.md", "🍊小一数学（罗湖）",
                      "【学生】男孩\n【要求】男老师，有经验"),
            WorkEntry("单子.md", "🍇小三英语（南山）",
                      "【学生】女孩\n【要求】男女不限"),
        ]
        matches = search_work_entries(entries, "有适合男老师的家教单吗")
        # 男老师单 + 男女不限单都符合；女老师单必须排除。
        self.assertEqual([item.title for item in matches],
                         ["🍊小一数学（罗湖）", "🍇小三英语（南山）"])

    def test_gender_filter_ignores_student_gender(self):
        """单子写「女学生」但要求「男老师」时，问男老师应命中。"""
        entries = [
            WorkEntry("单子.md", "小一数学（罗湖）",
                      "【学生】女孩\n【要求】男老师，有经验"),
        ]
        matches = search_work_entries(entries, "有男老师的家教单吗")
        self.assertEqual(len(matches), 1)

    def test_search_matches_weekly_times_only_when_order_states_it(self):
        """客户说一周 5 次：单子必须写明一周 5 次才算匹配。"""
        entries = [
            WorkEntry("单子.md", "单号 1 · 三年级数学",
                      "- 地区：深圳南山\n- 年级：三年级 数学\n- 次数：一周5次"),
            WorkEntry("单子.md", "单号 2 · 四年级数学",
                      "- 地区：深圳南山\n- 年级：四年级 数学\n- 次数：一周3次"),
        ]
        matches = search_work_entries(entries, "深圳 小学数学 一周5次")
        self.assertEqual([item.title for item in matches], ["单号 1 · 三年级数学"])

    def test_search_matches_split_weekly_times(self):
        """单子写「周三两次，周末两次」共 4 次时，客户问一周 4 次应命中。"""
        entries = [
            WorkEntry("单子.md", "单号 1 · 小五数学",
                      "- 地区：深圳南山\n- 时间：周三两次，周末两次"),
            WorkEntry("单子.md", "单号 2 · 小五数学",
                      "- 地区：深圳南山\n- 时间：周三两次，周末一次"),
        ]
        matches = search_work_entries(entries, "深圳 小五数学 一周4次")
        self.assertEqual([item.title for item in matches], ["单号 1 · 小五数学"])

    def test_search_ignores_grade_word_in_requirement_text(self):
        """正文里的「高考两科120分」是老师要求，不应把初二单判成高中单。"""
        matches = search_work_entries(self._entries(), "初二数学 深圳")
        self.assertTrue(any("初二数学" in item.title for item in matches))

    def test_search_ignores_generic_words(self):
        matches = search_work_entries(self._entries(), "有没有合适的推荐")
        self.assertEqual(matches, [])

    def test_search_respects_max_items(self):
        matches = search_work_entries(self._entries(), "深圳 数学", max_items=1)
        self.assertEqual(len(matches), 1)

    def test_format_work_matches_empty(self):
        self.assertEqual(format_work_matches([]), "")

    def test_format_work_matches_marked_as_trusted(self):
        matches = search_work_entries(self._entries(), "初三物理")
        text = format_work_matches(matches)
        self.assertIn("工作资料区检索结果", text)
        self.assertIn("可信", text)

    def test_match_text_keeps_original_order_and_fields(self):
        """单子要能直接转发：标题即原文首行，正文逐字保留，不加【】包装。"""
        entries = [WorkEntry(
            "单子.md", "🔥上门家教+加急",
            "【h深圳市南山区三湘海尚初三物化】\n"
            "【学生】基础一般\n【次数】一周1-2次\n【薪酬】280/次\n【要求】女老师",
        )]
        matches = search_work_entries(entries, "初三物化 深圳")
        self.assertEqual(len(matches), 1)
        text = matches[0].text
        self.assertTrue(text.startswith("🔥上门家教+加急\n【h深圳市南山区"))
        self.assertIn("【学生】基础一般", text)
        self.assertIn("【薪酬】280/次", text)
        self.assertNotIn("【🔥上门家教+加急】", text)

    def test_format_work_matches_asks_model_to_quote_verbatim(self):
        matches = search_work_entries(self._entries(), "初三物理")
        text = format_work_matches(matches)
        self.assertIn("原样输出", text)

    def test_generic_query_does_not_manufacture_tokens(self):
        """「有没有合适的家教单」不能切出垃圾词去误召回。"""
        from nuochat.workdata import _query_tokens
        tokens = _query_tokens("有没有合适的家教单 可以推荐给我")
        self.assertNotIn("有合", tokens)
        self.assertNotIn("的家", tokens)
        self.assertNotIn("荐给", tokens)

    def test_date_tag_parsed_and_stripped_from_title(self):
        """日期标记要被解析出来，标题恢复原文以便原样转发。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "单子.md"
            path.write_text(
                "## [2026-11-30] 🫐今日新单\n【C 深圳市南山区小五数学】\n【薪酬】250/次",
                encoding="utf-8",
            )
            entries = load_work_entries(tmp)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].day, "2026-11-30")
        self.assertEqual(entries[0].title, "🫐今日新单")

    def test_query_day_relative_and_absolute(self):
        from datetime import date
        from nuochat.workdata import _query_day
        today = date(2026, 12, 1)
        self.assertEqual(_query_day("今天的单子", today), "2026-12-01")
        self.assertEqual(_query_day("昨天的小学数学", today), "2026-11-30")
        self.assertEqual(_query_day("前天", today), "2026-11-29")
        self.assertEqual(_query_day("11月30号的单", today), "2026-11-30")
        self.assertEqual(_query_day("2026-11-30 的单", today), "2026-11-30")

    def test_search_filters_by_today_vs_yesterday(self):
        from datetime import date
        entries = [
            WorkEntry("单子.md", "🔥今日新单", "【C 深圳小五数学】", "2026-12-01"),
            WorkEntry("单子.md", "🫐昨日新单", "【C 深圳小四数学】", "2026-11-30"),
        ]
        today = date(2026, 12, 1)
        now = search_work_entries(entries, "今天 深圳 数学", today=today)
        self.assertEqual(len(now), 1)
        self.assertIn("今日新单", now[0].title)
        before = search_work_entries(entries, "昨天 深圳 数学", today=today)
        self.assertEqual(len(before), 1)
        self.assertIn("昨日新单", before[0].title)

    def test_match_text_has_no_date_tag(self):
        """转发的单子不能出现 [2026-11-30] 这种检索元数据。"""
        entries = [WorkEntry("单子.md", "🫐今日新单", "【C 深圳小五数学】", "2026-11-30")]
        matches = search_work_entries(entries, "数学 深圳", today=None)
        self.assertEqual(len(matches), 1)
        self.assertNotIn("[2026-11-30]", matches[0].text)

    def test_file_name_date_fallback(self):
        """标题没打 [日期] 时，从文件名 _1201 / _1130 解析日期。"""
        from nuochat.workdata import _file_day
        self.assertEqual(_file_day("深圳上门家教单_1201.md"), "2026-12-01")
        self.assertEqual(_file_day("深圳上门家教单_1130.md"), "2026-11-30")
        self.assertEqual(_file_day("深圳上门家教单_2026-12-01.md"), "2026-12-01")
        self.assertEqual(_file_day("深圳上门家教单.md"), "")

    def test_file_date_applied_to_entries_without_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "深圳上门家教单_1130.md"
            path.write_text(
                "## 🫐今日新单\n【C 深圳小五数学】\n【薪酬】250/次",
                encoding="utf-8",
            )
            entries = load_work_entries(tmp)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].day, "2026-11-30")
        self.assertEqual(entries[0].title, "🫐今日新单")

    def test_specified_date_routes_to_that_file_only(self):
        """问指定日期只召回那个日期文件的单子。"""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "深圳上门家教单_1130.md").write_text(
                "## 🫐今日新单\n【C 深圳小五数学】\n【薪酬】250/次", encoding="utf-8")
            (Path(tmp) / "深圳上门家教单_1201.md").write_text(
                "## 🔥上门家教\n【H深圳初二数学】\n【薪酬】260/次", encoding="utf-8")
            entries = load_work_entries(tmp)
        old = search_work_entries(entries, "11月30号 深圳 数学", today=date(2026, 12, 1))
        self.assertEqual(len(old), 1)
        self.assertIn("_1130", old[0].name)
        new = search_work_entries(entries, "12月1号 深圳 数学", today=date(2026, 12, 1))
        self.assertEqual(len(new), 1)
        self.assertIn("_1201", new[0].name)

    def test_match_text_is_complete_never_truncated(self):
        """单子必须完整带回，不能出现截断标记。"""
        long_body = "\n".join(f"【字段{i}】内容{i}" for i in range(30))
        entries = [WorkEntry("单子.md", "🔥上门家教", long_body, "2026-12-01")]
        matches = search_work_entries(entries, "上门家教", today=None, max_chars=20000)
        self.assertEqual(len(matches), 1)
        self.assertIn("【字段29】内容29", matches[0].text)
        self.assertNotIn("截断", matches[0].text)

    def test_fixed_import_document_is_searchable_when_dir_empty(self):
        """EXE 旁工作资料区为空时，设置里固定导入的资料仍要能检索到。"""
        with tempfile.TemporaryDirectory() as tmp:
            entries = load_work_entries(
                tmp,
                extra_document=("深圳上门家教单_1201.md",
                                "## [2026-12-01] 🔥上门家教\n【H深圳南山初二数学】\n【薪酬】260/次"),
            )
        self.assertEqual(len(entries), 1)
        matches = search_work_entries(entries, "深圳 南山 初二数学")
        self.assertEqual(len(matches), 1)
        self.assertEqual(entries[0].day, "2026-12-01")
        self.assertIn("【薪酬】260/次", matches[0].text)

    def test_model_hints_do_not_leak_full_order_fields(self):
        """给模型的是引导语提示，不要把原单子字段交给它复述。"""
        entries = [WorkEntry("单子.md", "🔥上门家教",
                             "【H深圳南山初二数学】\n【学生】男孩\n【薪酬】260/次", "2026-12-01")]
        matches = search_work_entries(entries, "深圳 南山 初二数学")
        hints = format_work_hints(matches)
        self.assertIn("输出硬规则", hints)
        self.assertIn("一句简短引导语", hints)
        self.assertNotIn("【学生】", hints)
        self.assertNotIn("260/次", hints)

    def test_strip_model_copied_orders_keeps_only_greeting(self):
        """模型抄的带 ## 标题原文要剥掉，只留引导语。"""
        matches = [type("M", (), {"text": "【H深圳初二数学】\n【薪酬】260/次"})()]
        reply = ("Gaven，今天有 2 份符合的单，原文发您：\n"
                 "## [2026-12-01] 🔥上门家教\n"
                 "【H深圳市南山区同乐村三年级数学】\n【薪酬】200/次")
        self.assertEqual(strip_model_copied_orders(reply, matches),
                         "Gaven，今天有 2 份符合的单，原文发您：")

    def test_format_order_message_joins_all_orders_in_one_block(self):
        """多条单子合并成一条，字段换行与单子间空行都保留。"""
        a = type("M", (), {"text": "【H深圳初二数学】\n【学生】男孩\n【薪酬】260/次"})()
        b = type("M", (), {"text": "🔥上门家教+加急\n【H深圳初三物化】\n【薪酬】280/次"})()
        message = format_order_message([a, b])
        self.assertEqual(message.count("\n\n"), 1)
        self.assertIn("【学生】男孩\n【薪酬】260/次", message)
        self.assertTrue(message.startswith("【H深圳初二数学】"))

    def test_format_lead_line_counts_matches(self):
        """引导语由程序生成，条数等于实际命中数。"""
        matches = [object(), object(), object()]
        self.assertIn("3", format_lead_line(matches))
        self.assertEqual(format_lead_line([]), "")

    def test_legacy_dir_migration(self):
        """旧「工作资料」目录自动改名为「工作资料区」。"""
        from nuochat.workdata import _migrate_legacy_dir
        import os
        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / "工作资料"
            legacy.mkdir()
            (legacy / "深圳上门家教单_1130.md").write_text(
                "## 🫐今日新单\n【C 深圳小五数学】", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                _migrate_legacy_dir(Path(tmp))
            self.assertFalse(legacy.exists())
            self.assertTrue((Path(tmp) / "工作资料区" / "深圳上门家教单_1130.md").is_file())


if __name__ == "__main__":
    unittest.main()
