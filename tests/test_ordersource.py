import unittest
from datetime import date

from nuochat.ordersource import OrderSource, OrderQuery, parse_query, to_matches


class OrderSourceTests(unittest.TestCase):
    def test_parse_query_extracts_city_subject_grade_and_day(self):
        q = parse_query("今天有没有深圳南山的初二数学单", today=date(2026, 12, 2))
        self.assertEqual(q.city_id, 196)
        self.assertEqual(q.city_name, "深圳市")
        self.assertIn("数学", q.subjects)
        self.assertIn("初二", q.grades)
        self.assertEqual(q.day, date(2026, 12, 2))

    def test_parse_query_without_hints(self):
        q = parse_query("有没有合适的单子推荐", today=date(2026, 12, 2))
        self.assertFalse(q.has_filter())

    def test_fetch_filters_by_query(self):
        rows = [
            {"id": "1", "content": "【H深圳初二数学】\n【薪酬】260/次",
             "create_time": "2026-12-02 10:00:00"},
            {"id": "2", "content": "【H深圳初三英语】\n【薪酬】280/次",
             "create_time": "2026-12-02 09:00:00"},
            {"id": "3", "content": "【H深圳初二数学】\n【薪酬】240/次",
             "create_time": "2026-12-01 10:00:00"},
        ]
        source = OrderSource(fetcher=lambda url: {"data": rows, "total": 3})
        q = OrderQuery(city_id=196, city_name="深圳市", subjects=("数学",),
                       grades=("初二",), day=date(2026, 12, 2))
        entries = source.fetch(q, today=date(2026, 12, 2))
        self.assertEqual(len(entries), 1)
        self.assertIn("260/次", entries[0].text)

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
