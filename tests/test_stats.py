import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

from nuochat.stats import PENDING_STATUSES, ActivityRecord, ActivityStore, MediaPreview


class StatsTests(unittest.TestCase):
    def record(self, request_id, status="待审核", auto_send=False, tokens=120,
               context_messages=0, recognized_text="", model_input="",
               visible_messages=0, context_limit=0, channel_trace=""):
        return ActivityRecord(
            request_id=request_id,
            timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
            title="客户甲",
            reply="建议回复",
            source_text="客户问题",
            status=status,
            auto_send=auto_send,
            had_image=False,
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=tokens,
            model="test-model",
            context_messages=context_messages,
            recognized_text=recognized_text,
            model_input=model_input,
            visible_messages=visible_messages,
            context_limit=context_limit,
            channel_trace=channel_trace,
        )

    def test_records_persist_and_summary_tracks_workload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"
            store = ActivityStore(path)
            store.add(self.record("one"))
            store.add(self.record("two", status="已发送", auto_send=True))
            store.resolve("one", "已丢弃")

            loaded = ActivityStore(path)
            summary = loaded.summary()
            self.assertEqual(summary.today_generated, 2)
            self.assertEqual(summary.today_sent, 1)
            self.assertEqual(summary.today_auto_sent, 1)
            self.assertEqual(summary.today_manual_sent, 0)
            self.assertEqual(summary.today_total_tokens, 240)
            self.assertEqual(summary.total_tokens, 240)
            statuses = {record.request_id: record.status for record in loaded.recent(3)}
            self.assertEqual(statuses["one"], "已丢弃")

    def test_summary_counts_customers_backlog_and_oldest_wait(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ActivityStore(Path(directory) / "stats.json")
            now = datetime.now().astimezone()
            store.add(self.record("one", status="已发送", auto_send=True))
            store.add(replace(self.record("two", status="已发送"),
                              title="客户乙"))
            store.add(replace(
                self.record("three"),
                title="客户丙",
                status="发送状态不确定",
                timestamp=(now - timedelta(minutes=42)).isoformat(timespec="seconds"),
            ))
            store.add(replace(self.record("four", status="发送失败"), title="客户丁"))

            summary = store.summary()
            self.assertEqual(summary.today_customers, 4)
            self.assertEqual(summary.today_sent, 2)
            self.assertEqual(summary.pending_total, 2)
            self.assertEqual(summary.failed_total, 1)
            self.assertEqual(summary.uncertain_total, 1)
            self.assertGreaterEqual(summary.oldest_pending_minutes, 41.0)
            self.assertLess(summary.oldest_pending_minutes, 43.0)

    def test_daily_series_covers_requested_days_in_order(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ActivityStore(Path(directory) / "stats.json")
            now = datetime.now().astimezone()
            store.add(self.record("today", status="已发送"))
            store.add(replace(
                self.record("yesterday", status="已发送"),
                timestamp=(now - timedelta(days=1)).isoformat(timespec="seconds"),
            ))
            store.add(replace(
                self.record("stale", status="已发送"),
                timestamp=(now - timedelta(days=20)).isoformat(timespec="seconds"),
            ))

            series = store.daily(7, today=now.date())
            self.assertEqual(len(series), 7)
            self.assertEqual(series[-1][0], now.date())
            self.assertEqual(series[-1][2], 1)
            self.assertEqual(series[-2][2], 1)
            self.assertEqual(sum(item[2] for item in series), 2)
            self.assertEqual([item[0] for item in series], sorted(item[0] for item in series))

    def test_store_keeps_only_latest_records(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ActivityStore(Path(directory) / "stats.json", max_records=2)
            store.add(self.record("one"))
            store.add(self.record("two"))
            store.add(self.record("three"))
            self.assertEqual([record.request_id for record in store.recent(3)], ["three", "two"])

    def test_diagnostic_details_persist_and_can_be_loaded_by_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"
            store = ActivityStore(path)
            store.add(self.record(
                "one", context_messages=16,
                recognized_text="[客户/用户] 客户问题",
                model_input="[01] system\n规则\n\n[02] user\n客户问题",
                visible_messages=6,
                context_limit=16,
                channel_trace="主用：失败（LLMError）\n备用：成功（backup-model）",
            ))
            loaded = ActivityStore(path)
            record = loaded.get("one")
            self.assertEqual(record.context_messages, 16)
            self.assertEqual(record.visible_messages, 6)
            self.assertEqual(record.context_limit, 16)
            self.assertIn("客户问题", record.recognized_text)
            self.assertIn("[02] user", record.model_input)
            self.assertIn("备用：成功", record.channel_trace)
            self.assertIsNone(loaded.get("missing"))

    def test_content_summary_persists_without_storing_file_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"
            store = ActivityStore(path)
            summary = "[文件] 课程.pdf · 1,024 字符"
            store.add(replace(self.record("one"), content_summary=summary))
            record = ActivityStore(path).get("one")
            self.assertEqual(record.content_summary, summary)
            payload = path.read_text(encoding="utf-8")
            self.assertIn(summary, payload)
            self.assertNotIn("base64", payload)

    def test_media_preview_metadata_persists_without_image_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"
            store = ActivityStore(path)
            preview = MediaPreview(
                str(Path(directory) / "frame.jpg"), "video", "李四", "课程99元",
            )
            store.add(replace(
                self.record("media"), had_image=True,
                media_summary="群成员：李四·视频可见帧：课程99元",
                media_previews=(preview,),
            ))
            record = ActivityStore(path).get("media")
            self.assertEqual(record.media_previews, (preview,))
            self.assertIn("课程99元", record.media_summary)
            self.assertNotIn("base64", path.read_text(encoding="utf-8"))

    def test_artifact_summary_persists_and_uncertain_status_remains_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"
            store = ActivityStore(path)
            store.add(replace(
                self.record("file", status="发送状态不确定"),
                delivery_type="file", artifact_summary="demo.py（7 B）",
            ))
            record = ActivityStore(path).get("file")
            self.assertEqual(record.delivery_type, "file")
            self.assertEqual(record.artifact_summary, "demo.py（7 B）")
            self.assertIn(record.status, PENDING_STATUSES)
            self.assertNotIn("1234567", path.read_text(encoding="utf-8"))

    def test_pruned_records_remove_stale_media_previews(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            media_dir = root / "workflow-media"
            media_dir.mkdir()
            first = media_dir / f"{'a' * 32}-1-{'b' * 12}.jpg"
            unrelated = media_dir / "keep.jpg"
            first.write_bytes(b"first")
            unrelated.write_bytes(b"keep")
            store = ActivityStore(root / "stats.json", max_records=1)
            store.add(replace(
                self.record("one"), media_previews=(MediaPreview(str(first)),),
            ))
            second = media_dir / f"{'c' * 32}-1-{'d' * 12}.jpg"
            second.write_bytes(b"second")
            store.add(replace(
                self.record("two"), media_previews=(MediaPreview(str(second)),),
            ))
            self.assertFalse(first.exists())
            self.assertTrue(second.exists())
            self.assertTrue(unrelated.exists())

    def test_old_records_load_without_diagnostic_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"
            payload = [{
                "request_id": "old", "timestamp": datetime.now().astimezone().isoformat(),
                "title": "客户甲", "reply": "回复", "source_text": "问题",
                "status": "已发送", "auto_send": False, "had_image": False,
            }]
            path.write_text(json.dumps(payload), encoding="utf-8")
            record = ActivityStore(path).get("old")
            self.assertEqual(record.context_messages, 0)
            self.assertEqual(record.visible_messages, 0)
            self.assertEqual(record.context_limit, 0)
            self.assertEqual(record.recognized_text, "")
            self.assertEqual(record.model_input, "")
            self.assertEqual(record.content_summary, "")
            self.assertEqual(record.channel_trace, "")
            self.assertEqual(record.delivery_type, "text")
            self.assertEqual(record.artifact_summary, "")

    def test_generation_failure_is_not_counted_as_generated_reply(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ActivityStore(Path(directory) / "stats.json")
            store.add(replace(self.record("failed", status="生成失败"), reply=""))
            self.assertEqual(store.summary().today_generated, 0)
            self.assertEqual(len(store.recent()), 1)

    def test_invalid_stats_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"
            path.write_text("not json", encoding="utf-8")
            self.assertEqual(ActivityStore(path).recent(), [])


if __name__ == "__main__":
    unittest.main()
