import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

from nuochat.scheduler import (
    TaskConfig, TaskStore, fetch_orders, new_task_id,
)


class SchedulerTests(unittest.TestCase):
    def test_store_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = TaskStore(Path(tmp) / "tasks.json")
            task = TaskConfig(
                id="abc", name="深圳今日单", target_group="家教自动发单测试群",
                run_time="09:30",
            )
            store.save([task])
            loaded = store.load()
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].name, "深圳今日单")
            self.assertEqual(loaded[0].target_group, "家教自动发单测试群")
            self.assertEqual(loaded[0].run_time, "09:30")

    def test_fetch_filters_city_and_today(self):
        today = date(2026, 12, 2)

        def fake_fetch(url):
            if "page=1" in url:
                return {"data": [
                    {"content": "深圳今日单A", "create_time": "2026-12-02 10:00:00",
                     "city": {"id": 196, "name": "深圳市"}},
                    {"content": "深圳今日单B", "create_time": "2026-12-02 09:00:00",
                     "city": {"id": 196, "name": "深圳市"}},
                    {"content": "昨天单", "create_time": "2026-12-01 20:00:00",
                     "city": {"id": 196, "name": "深圳市"}},
                    {"content": "别的城市今日", "create_time": "2026-12-02 08:00:00",
                     "city": {"id": 200, "name": "珠海市"}},
                ], "total": 4}
            return {"data": [], "total": 4}

        orders = fetch_orders(city_id=196, city_name="深圳市", today_only=True,
                              today=today, fetcher=fake_fetch)
        self.assertEqual(orders, ["深圳今日单A", "深圳今日单B"])

    def test_fetch_all_dates_when_not_today_only(self):
        today = date(2026, 12, 2)
        rows = {"data": [
            {"content": "今日", "create_time": "2026-12-02 10:00:00",
             "city": {"id": 196, "name": "深圳市"}},
            {"content": "昨日", "create_time": "2026-12-01 10:00:00",
             "city": {"id": 196, "name": "深圳市"}},
        ], "total": 2}
        orders = fetch_orders(city_id=196, city_name="深圳市", today_only=False,
                              today=today, fetcher=lambda url: rows)
        self.assertEqual(orders, ["今日", "昨日"])

    def test_request_uses_time_sort(self):
        """接口默认按置顶排序，必须显式 sort=time 才能拿到今日新单。"""
        seen = []

        def fake_fetch(url):
            seen.append(url)
            return {"data": [], "total": 0}

        fetch_orders(city_id=196, city_name="深圳市", today_only=True,
                     fetcher=fake_fetch)
        self.assertTrue(seen)
        self.assertIn("sort=time", seen[0])
        self.assertIn("city_id=196", seen[0])

    def test_dedup_same_content(self):
        today = date(2026, 12, 2)
        rows = {"data": [
            {"content": "重复单", "create_time": "2026-12-02 10:00:00",
             "city": {"id": 196, "name": "深圳市"}},
            {"content": "重复单", "create_time": "2026-12-02 09:00:00",
             "city": {"id": 196, "name": "深圳市"}},
        ], "total": 2}
        orders = fetch_orders(city_id=196, city_name="深圳市", today_only=True,
                              today=today, fetcher=lambda url: rows)
        self.assertEqual(orders, ["重复单"])

    def test_display_command(self):
        task = TaskConfig(
            id="x", name="t", city_name="深圳市", today_only=True,
            target_group="家教自动发单测试群",
        )
        text = task.display_command()
        self.assertIn("深圳市", text)
        self.assertIn("仅今日", text)
        self.assertIn("家教自动发单测试群", text)

    def test_new_task_id_unique(self):
        self.assertNotEqual(new_task_id(), new_task_id())


if __name__ == "__main__":
    unittest.main()
