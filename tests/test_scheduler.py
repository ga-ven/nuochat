import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import Mock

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

    def test_multi_groups_dispatch_with_cap_and_cooldown(self):
        from nuochat.scheduler import (
            BROADCAST_MAX_GROUPS, GROUP_COOLDOWN_SECONDS, Scheduler,
        )
        from PySide6.QtWidgets import QApplication
        QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            scheduler = Scheduler(TaskStore(Path(tmp) / "tasks.json"))
            groups = [f"群{i}" for i in range(BROADCAST_MAX_GROUPS + 2)]
            task = TaskConfig(id="g1", name="多群", target_groups=tuple(groups),
                              max_orders=5)
            scheduler.add(task)
            dispatch = Mock()
            scheduler.set_dispatch(dispatch)
            from nuochat import scheduler as mod
            original = mod.fetch_orders
            mod.fetch_orders = lambda **kwargs: ["单A"]
            try:
                status, count = scheduler.run("g1")
            finally:
                mod.fetch_orders = original
            self.assertEqual(dispatch.call_count, BROADCAST_MAX_GROUPS)
            self.assertIn(f"已发 {BROADCAST_MAX_GROUPS} 个群", status)
            self.assertIn("跳过 2 个", status)
            # 再跑一次：已发的 3 个群在冷却期，只剩没发过的 2 个群补发。
            dispatch.reset_mock()
            from nuochat import scheduler as mod2
            mod2.fetch_orders = lambda **kwargs: ["单A"]
            try:
                status2, _ = scheduler.run("g1")
            finally:
                mod2.fetch_orders = original
            self.assertEqual(dispatch.call_count, 2)
            self.assertIn("跳过 3 个（冷却/超限）", status2)

    def test_configurable_group_and_order_limits_respect_hard_cap(self):
        from nuochat.scheduler import (
            GROUP_LIMIT_HARD, ORDER_LIMIT_HARD, Scheduler,
        )
        from PySide6.QtWidgets import QApplication
        QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            scheduler = Scheduler(TaskStore(Path(tmp) / "tasks.json"))
            task = TaskConfig(id="c1", name="可配置", target_group="群",
                              max_groups=GROUP_LIMIT_HARD + 50,
                              max_orders=ORDER_LIMIT_HARD + 50)
            scheduler.add(task)
            dispatch = Mock()
            scheduler.set_dispatch(dispatch)
            from nuochat import scheduler as mod
            original = mod.fetch_orders
            mod.fetch_orders = lambda **kwargs: [f"单{i}" for i in range(100)]
            try:
                status, count = scheduler.run("c1")
            finally:
                mod.fetch_orders = original
            # 硬上限生效：只有 1 个群，条数夹到 ORDER_LIMIT_HARD。
            self.assertEqual(dispatch.call_count, 1)
            self.assertEqual(len(dispatch.call_args.args[1]), ORDER_LIMIT_HARD)
            self.assertIn(f"每群 {ORDER_LIMIT_HARD} 条", status)

    def test_legacy_single_group_still_works(self):
        task = TaskConfig(id="x", name="旧任务", target_group="老群")
        self.assertEqual(task.groups(), ("老群",))
        self.assertIn("老群", task.display_command())

    def test_new_task_id_unique(self):
        self.assertNotEqual(new_task_id(), new_task_id())

    def test_default_max_orders_limits_batch(self):
        from nuochat.scheduler import BROADCAST_MAX_ORDERS
        task = TaskConfig(id="x", name="t")
        self.assertEqual(task.max_orders, BROADCAST_MAX_ORDERS)
        self.assertGreaterEqual(BROADCAST_MAX_ORDERS, 1)

    def test_busy_auto_reply_defers_then_retries(self):
        """自动回复未完成时不发单，完成后补跑。"""
        from nuochat.scheduler import Scheduler
        from PySide6.QtWidgets import QApplication
        QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            scheduler = Scheduler(TaskStore(Path(tmp) / "tasks.json"))
            task = TaskConfig(id="t1", name="优先测试", max_orders=10,
                              target_group="测试群")
            scheduler.add(task)
            dispatch = Mock()
            scheduler.set_dispatch(dispatch)
            busy = {"value": True}
            scheduler.set_busy_checker(lambda: busy["value"])

            status, count = scheduler.run("t1")
            self.assertEqual(status, "等待自动回复完成")
            dispatch.assert_not_called()
            self.assertIn("t1", scheduler._deferred)

            busy["value"] = False
            from nuochat import scheduler as mod
            original = mod.fetch_orders
            mod.fetch_orders = lambda **kwargs: ["单A"]
            try:
                scheduler._retry_deferred(False)
            finally:
                mod.fetch_orders = original
            dispatch.assert_called_once_with("测试群", ["单A"])
            self.assertNotIn("t1", scheduler._deferred)

    def test_tick_skips_paused_task(self):
        from nuochat.scheduler import Scheduler
        from PySide6.QtWidgets import QApplication
        QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            scheduler = Scheduler(TaskStore(Path(tmp) / "tasks.json"))
            scheduler.add(TaskConfig(id="p1", name="暂停任务", enabled=False,
                                     run_time="09:30"))
            run = Mock()
            scheduler.run = run
            scheduler.tick(datetime(2026, 12, 2, 9, 30))
            run.assert_not_called()

    def test_run_dispatches_only_up_to_max_orders(self):
        from nuochat.scheduler import Scheduler
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            scheduler = Scheduler(TaskStore(Path(tmp) / "tasks.json"))
            task = TaskConfig(id="t1", name="限制测试", max_orders=2,
                              city_name="深圳市", target_group="测试群")
            scheduler.add(task)
            fetcher = Mock(return_value={"data": [], "total": 0})
            scheduler.set_fetcher(fetcher)
            dispatch = Mock()
            scheduler.set_dispatch(dispatch)
            # 直接验证截断逻辑：注入 5 条，最多只分发 2 条。
            from nuochat import scheduler as mod
            original = mod.fetch_orders
            mod.fetch_orders = lambda **kwargs: ["单1", "单2", "单3", "单4", "单5"]
            try:
                status, count = scheduler.run("t1")
            finally:
                mod.fetch_orders = original
            dispatch.assert_called_once_with("测试群", ["单1", "单2"])
            self.assertIn("剩余 3 条", status)
            self.assertEqual(count, 5)


if __name__ == "__main__":
    unittest.main()
