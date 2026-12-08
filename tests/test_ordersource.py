import unittest
from datetime import date

from nuochat.ordersource import OrderSource, OrderQuery, parse_query, to_matches


class OrderSourceTests(unittest.TestCase):
    def test_parse_query_extracts_city_subject_grade_and_day(self):
        q = parse_query("今天有没有深圳南山的初二数学单", today=date(2026, 12, 2))
        self.assertEqual(q.city_id, 196)
        self.assertEqual(q.city_name, "深圳市")
        self.assertIn("数学", q.subjects)
        self.assertIn("初中", q.grades)   # 初二归一到初中
        self.assertIn("南山", q.districts)
        self.assertEqual(q.day, date(2026, 12, 2))

    def test_parse_query_without_hints(self):
        q = parse_query("有没有合适的单子推荐", today=date(2026, 12, 2))
        self.assertFalse(q.has_filter())

    def test_fetch_filters_by_query(self):
        rows = [
            {"id": "1", "content": "【H深圳宝安区初二数学】\n【薪酬】260/次",
             "create_time": "2026-12-02 10:00:00"},
            {"id": "2", "content": "【H深圳福田区高一数学】\n【薪酬】280/次",
             "create_time": "2026-12-02 09:00:00"},
            {"id": "3", "content": "【H深圳宝安区初二数学】\n【薪酬】240/次",
             "create_time": "2026-12-01 10:00:00"},
        ]
        source = OrderSource(fetcher=lambda url: {"data": rows, "total": 3})
        q = OrderQuery(city_id=196, city_name="深圳市", districts=("宝安",),
                       subjects=("数学",), grades=("初中",), day=date(2026, 12, 2))
        entries = source.fetch(q, today=date(2026, 12, 2))
        # 只有第 1 条：宝安 + 初中 + 数学 + 今天；福田高一和昨天的都被排除。
        self.assertEqual(len(entries), 1)
        self.assertIn("260/次", entries[0].text)

    def test_high_school_not_matched_when_asking_middle_school(self):
        """问初中生不能把高一/高二的单子发出来。"""
        rows = [
            {"id": "1", "content": "【T深圳福田高一数学】\n【薪酬】300/次",
             "create_time": "2026-12-03 10:00:00"},
            {"id": "2", "content": "【T深圳南山高二数学】\n【薪酬】200/次",
             "create_time": "2026-12-03 09:00:00"},
        ]
        source = OrderSource(fetcher=lambda url: {"data": rows, "total": 2})
        q = parse_query("今天有没有宝安区初中生的单", today=date(2026, 12, 3))
        entries = source.fetch(q, today=date(2026, 12, 3))
        self.assertEqual(entries, [])

    def test_recent_days_and_teacher_gender_filter(self):
        """「这2天小学男老师」不能返回北京单、女老师单或旧单。"""
        rows = [
            {"id": "1", "content": "【Z深圳南山小三英语】\n【要求】男老师，有经验",
             "create_time": "2026-12-03 10:00:00"},
            {"id": "2", "content": "【BJ北京六年级女生英语】\n【要求】女老师",
             "create_time": "2026-12-03 09:00:00"},
            {"id": "3", "content": "【Z深圳宝安小四数学】\n【要求】男女不限",
             "create_time": "2026-12-03 09:30:00"},
            {"id": "4", "content": "【Z深圳福田小五数学】\n【要求】男老师",
             "create_time": "2026-12-01 09:00:00"},
        ]
        source = OrderSource(fetcher=lambda url: {"data": rows, "total": 4})
        q = parse_query("帮我看一下这2天有没有小学男老师的家教单",
                        today=date(2026, 12, 3))
        self.assertEqual(q.day_start, date(2026, 12, 2))
        self.assertEqual(q.day, date(2026, 12, 3))
        self.assertEqual(q.teacher_gender, "男")
        self.assertIn("小学", q.grades)
        entries = source.fetch(q, today=date(2026, 12, 3))
        # 男老师单 + 男女不限单都符合；北京单、女老师单、过期单排除。
        self.assertEqual(len(entries), 2)
        self.assertIn("小三英语", entries[0].text)
        self.assertIn("小四数学", entries[1].text)

    def test_beijing_city_is_recognized_and_shenzhen_orders_rejected(self):
        """问北京的单不能返回深圳单；city_id 用接口确认过的 1。"""
        from nuochat.ordersource import parse_query as pq
        q = pq("可以帮我筛选一下北京的小学一周5次的吗", today=date(2026, 12, 3))
        self.assertEqual(q.city_id, 1)
        self.assertEqual(q.city_name, "北京市")
        rows = [
            {"id": "1", "content": "BJ 北京海淀小四英语\n【时间】一周5次", "create_time": "2026-12-03 10:00:00",
             "city": {"name": "北京市"}, "teacher_gender": "", "grade": "小学"},
            {"id": "2", "content": "🔥深圳南山小三英语", "create_time": "2026-12-03 09:00:00",
             "city": {"name": "深圳市"}, "teacher_gender": "", "grade": "小学"},
        ]
        source = OrderSource(fetcher=lambda url: {"data": rows, "total": 2})
        entries = source.fetch(q, today=date(2026, 12, 3))
        self.assertEqual(len(entries), 1)
        self.assertIn("北京", entries[0].text)

    def test_weekly_times_filter_strict(self):
        """问「一周5次」只返回明确写了 5 次的单，1 次/3 次/没写的都排除。"""
        rows = [
            {"id": "1", "content": "【T北京海淀小四英语】\n【时间】一周五次",
             "create_time": "2026-12-03 10:00:00", "city": {"name": "北京市"}},
            {"id": "2", "content": "【T北京朝阳小三英语】\n【时间】一周一次 时间协商",
             "create_time": "2026-12-03 09:00:00", "city": {"name": "北京市"}},
            {"id": "3", "content": "【T北京西城小五英语】\n【时间】每周2-3次",
             "create_time": "2026-12-03 09:30:00", "city": {"name": "北京市"}},
            {"id": "4", "content": "【T北京东城小四英语】\n【薪酬】200/次",
             "create_time": "2026-12-03 08:30:00", "city": {"name": "北京市"}},
        ]
        source = OrderSource(fetcher=lambda url: {"data": rows, "total": 4})
        q = parse_query("北京小学一周5次的单", today=date(2026, 12, 3))
        self.assertEqual(q.weekly_times, 5)
        entries = source.fetch(q, today=date(2026, 12, 3))
        self.assertEqual(len(entries), 1)
        self.assertIn("一周五次", entries[0].text)

    def test_teacher_gender_allows_flexible_order(self):
        """问男老师：「男女不限」的单也算符合，要求女老师的单排除。"""
        rows = [
            {"id": "1", "content": "【Z深圳福田小五数学】\n【要求】女老师",
             "create_time": "2026-12-03 10:00:00", "city": {"name": "深圳市"}},
            {"id": "2", "content": "【Z深圳南山小三英语】\n【要求】男女不限",
             "create_time": "2026-12-03 09:00:00", "city": {"name": "深圳市"}},
            {"id": "3", "content": "【Z深圳罗湖小一数学】\n【要求】男老师，有经验",
             "create_time": "2026-12-03 09:30:00", "city": {"name": "深圳市"}},
        ]
        source = OrderSource(fetcher=lambda url: {"data": rows, "total": 3})
        q = parse_query("有适合男老师的家教单吗", today=date(2026, 12, 3))
        entries = source.fetch(q, today=date(2026, 12, 3))
        titles = [entry.title for entry in entries]
        self.assertIn("【Z深圳南山小三英语】", titles)
        self.assertIn("【Z深圳罗湖小一数学】", titles)
        self.assertNotIn("【Z深圳福田小五数学】", titles)

    def test_teacher_gender_structured_field_allows_flexible(self):
        """结构性 teacher_gender 字段写「不限」时，问男老师也要命中。"""
        rows = [
            {"id": "1", "content": "【Z深圳南山小三英语】\n【要求】男女不限",
             "create_time": "2026-12-03 09:00:00", "city": {"name": "深圳市"},
             "teacher_gender": "不限"},
            {"id": "2", "content": "【Z深圳福田小五数学】\n【要求】女老师",
             "create_time": "2026-12-03 10:00:00", "city": {"name": "深圳市"},
             "teacher_gender": "女"},
        ]
        source = OrderSource(fetcher=lambda url: {"data": rows, "total": 2})
        q = parse_query("有适合男老师的家教单吗", today=date(2026, 12, 3))
        titles = [entry.title for entry in source.fetch(q, today=date(2026, 12, 3))]
        self.assertIn("【Z深圳南山小三英语】", titles)
        self.assertNotIn("【Z深圳福田小五数学】", titles)

    def test_mention_only_query_has_no_filter(self):
        q = parse_query("@小糯", today=date(2026, 12, 3))
        self.assertFalse(q.has_filter())

    def test_cache_avoids_second_fetch(self):
        calls = []

        def fetcher(url):
            calls.append(url)
            return {"data": [], "total": 0}

        source = OrderSource(fetcher=fetcher)
        q = OrderQuery(city_id=196)
        source.fetch(q)
        source.fetch(q)
        self.assertEqual(len(calls), 1)

    def test_to_matches_keeps_original_text(self):
        from nuochat.workdata import WorkEntry
        entries = [WorkEntry("接口单_1", "【H深圳初二数学】",
                             "【H深圳初二数学】\n【薪酬】260/次", "2026-12-02")]
        matches = to_matches(entries)
        self.assertEqual(len(matches), 1)
        self.assertIn("【薪酬】260/次", matches[0].text)


if __name__ == "__main__":
    unittest.main()
