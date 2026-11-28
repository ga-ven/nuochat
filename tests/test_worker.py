import unittest
from dataclasses import replace
from unittest.mock import Mock, call, patch

import numpy as np

from nuochat.chat import TEST_CHAT_TITLE, message_key
from nuochat.config import AppConfig
from nuochat.content import (
    ContentReference, FILE_DOWNLOAD_STABLE_SECONDS, extract_file_hint,
)
from nuochat.engine import LLMResult, LLMUsage
from nuochat.models import ChatImage, MessageLine
from nuochat.worker import CopilotWorker, ReplyDraft


class WorkerTests(unittest.TestCase):
    def make_worker(self, auto_send=False):
        worker = CopilotWorker()
        worker.config = AppConfig(auto_send=auto_send, random_reply_delay=False)
        worker.api_key = "test-only"
        worker.llm = Mock()
        worker.llm.generate_with_usage.return_value = LLMResult(
            "建议回复", LLMUsage(100, 20, 120), "test-model",
        )
        return worker

    def test_manual_mode_emits_draft_without_sending(self):
        worker = self.make_worker()
        drafts = []
        worker.signals.draft.connect(drafts.append)
        worker._send = Mock()
        lines = [MessageLine("in", "客户问题", 10)]
        worker._generate_reply("wechat:1:2", "客户甲", "客户问题", lines)
        self.assertEqual(len(drafts), 1)
        self.assertEqual(drafts[0].text, "建议回复")
        worker._send.assert_not_called()

    def test_generation_records_activity_and_token_usage(self):
        worker = self.make_worker()
        activities = []
        worker.signals.activity.connect(activities.append)
        lines = [MessageLine("in", "客户问题", 10), MessageLine("out", "历史回复", 20)]
        worker._generate_reply("wechat:1:2", "客户甲", "客户问题", lines)
        self.assertEqual(len(activities), 1)
        record = activities[0]
        self.assertEqual(record.title, "客户甲")
        self.assertEqual(record.reply, "建议回复")
        self.assertEqual(record.status, "待审核")
        self.assertEqual(record.prompt_tokens, 100)
        self.assertEqual(record.completion_tokens, 20)
        self.assertEqual(record.total_tokens, 120)
        self.assertEqual(record.model, "test-model")
        self.assertEqual(record.context_messages, 2)
        self.assertIn("[客户/用户]", record.recognized_text)
        self.assertIn("[我方/助手]", record.recognized_text)
        self.assertIn("[02] user\n客户问题", record.model_input)
        self.assertIn("[03] assistant\n历史回复", record.model_input)

    def test_generation_failure_records_model_input_for_diagnostics(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, context_messages=1)
        worker.llm.generate_with_usage.side_effect = RuntimeError("请求超时")
        activities = []
        worker.signals.activity.connect(activities.append)
        lines = [MessageLine("in", "旧问题", 10), MessageLine("in", "新问题", 20)]
        worker._generate_reply("wechat:1:2", "客户甲", "新问题", lines)
        self.assertEqual(len(activities), 1)
        record = activities[0]
        self.assertEqual(record.status, "生成失败")
        self.assertEqual(record.reply, "")
        self.assertEqual(record.context_messages, 1)
        self.assertIn("旧问题", record.recognized_text)
        self.assertIn("新问题", record.model_input)
        self.assertNotIn("旧问题", record.model_input)
        self.assertEqual(worker.drafts, {})

    def test_auto_mode_dispatches_send_immediately(self):
        worker = self.make_worker(auto_send=True)
        worker._send = Mock()
        worker._generate_reply("wechat:1:2", "客户甲", "客户问题", [])
        worker._send.assert_called_once()
        self.assertEqual(worker._send.call_args.args[0].title, "客户甲")

    def test_auto_mode_waits_for_random_interval(self):
        worker = self.make_worker(auto_send=True)
        worker.config = replace(
            worker.config, random_reply_delay=True,
            random_delay_min=10.0, random_delay_max=15.0,
        )
        worker._send = Mock()
        with patch("nuochat.worker.random.uniform", return_value=12.0), \
                patch("nuochat.worker.time.monotonic", return_value=100.0):
            worker._generate_reply("wechat:1:2", "客户甲", "客户问题", [])
        worker._send.assert_not_called()
        request_id = next(iter(worker.drafts))
        self.assertEqual(worker.pending_sends, [(112.0, request_id)])
        with patch("nuochat.worker.time.monotonic", return_value=111.9):
            worker._dispatch_pending_sends()
        worker._send.assert_not_called()
        with patch("nuochat.worker.time.monotonic", return_value=112.0):
            worker._dispatch_pending_sends()
        worker._send.assert_called_once()
        self.assertEqual(worker.pending_sends, [])

    def test_scan_pauses_while_auto_send_is_pending(self):
        worker = self.make_worker(auto_send=True)
        worker.instance_id = "wechat:1:2"
        worker.pending_sends = [(200.0, "request-1")]
        worker._snapshot = Mock()
        with patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        worker._snapshot.assert_not_called()
        click.assert_not_called()

    def test_paused_monitoring_skips_scan_and_pending_send(self):
        worker = self.make_worker(auto_send=True)
        worker.config = replace(worker.config, monitoring=False)
        worker.instance_id = "wechat:1:2"
        worker.pending_sends = [(0.0, "request-1")]
        worker._snapshot = Mock()
        worker._send = Mock()
        worker._scan_once()
        worker._dispatch_pending_sends()
        worker._snapshot.assert_not_called()
        worker._send.assert_not_called()

    def test_repeated_scan_error_is_logged_once_and_backed_off(self):
        worker = self.make_worker()
        logs = []
        worker.signals.log.connect(lambda category, message: logs.append((category, message)))
        delays = [worker._report_scan_error(RuntimeError("未找到聊天区域")) for _ in range(7)]
        self.assertEqual(len(logs), 2)
        self.assertGreater(delays[-1], delays[0])

    def test_disabling_auto_send_returns_pending_draft_for_review(self):
        worker = self.make_worker(auto_send=True)
        worker.config = replace(worker.config, random_reply_delay=True)
        worker._send = Mock()
        with patch("nuochat.worker.random.uniform", return_value=20.0), \
                patch("nuochat.worker.time.monotonic", return_value=100.0):
            worker._generate_reply("wechat:1:2", "客户甲", "客户问题", [])
        drafts = []
        worker.signals.draft.connect(drafts.append)
        with patch("nuochat.worker.set_sleep_inhibition", return_value=True):
            worker._apply_config(replace(worker.config, auto_send=False), "test-only")
        self.assertEqual(worker.pending_sends, [])
        self.assertEqual(len(drafts), 1)
        worker._send.assert_not_called()

    def test_monitoring_power_setting_follows_config(self):
        worker = self.make_worker()
        with patch("nuochat.worker.set_sleep_inhibition", return_value=True) as power:
            worker._apply_config(
                replace(
                    worker.config, monitoring=True, keep_awake_when_monitoring=True,
                    keep_display_awake_when_monitoring=False,
                ),
                "test-only",
            )
            worker._apply_config(
                replace(
                    worker.config, monitoring=True, keep_awake_when_monitoring=True,
                    keep_display_awake_when_monitoring=True,
                ),
                "test-only",
            )
            worker._apply_config(
                replace(worker.config, monitoring=False, keep_awake_when_monitoring=True),
                "test-only",
            )
        self.assertEqual(
            power.call_args_list,
            [call(True, False), call(True, True), call(False, False)],
        )
        self.assertFalse(worker._sleep_inhibited)
        self.assertFalse(worker._display_inhibited)

    def test_lock_pauses_scan_pending_send_and_fill(self):
        worker = self.make_worker(auto_send=True)
        worker.config = replace(
            worker.config, pause_when_locked=True, keep_awake_when_monitoring=False,
        )
        draft = ReplyDraft("request-1", "wechat:1:2", "客户甲", "建议回复", "客户问题")
        worker.drafts[draft.request_id] = draft
        worker.pending_sends = [(0.0, draft.request_id)]
        worker.instance_id = draft.instance_id
        worker._snapshot = Mock()
        worker._send = Mock()
        worker.set_session_locked(True)
        worker._command("session", True)

        worker._scan_once()
        worker._dispatch_pending_sends()
        worker._command("fill", draft.request_id)

        worker._snapshot.assert_not_called()
        worker._send.assert_not_called()
        self.assertEqual(worker.pending_sends, [(0.0, draft.request_id)])
        self.assertIn(draft.request_id, worker.drafts)

    def test_unlock_resumes_pending_auto_send(self):
        worker = self.make_worker(auto_send=True)
        worker.config = replace(
            worker.config, pause_when_locked=True, keep_awake_when_monitoring=False,
        )
        draft = ReplyDraft("request-1", "wechat:1:2", "客户甲", "建议回复", "客户问题")
        worker.drafts[draft.request_id] = draft
        worker.pending_sends = [(0.0, draft.request_id)]
        worker._send = Mock(return_value=True)
        worker.set_session_locked(True)
        worker._dispatch_pending_sends()
        worker._send.assert_not_called()

        worker.set_session_locked(False)
        worker._command("session", False)
        worker._dispatch_pending_sends()

        worker._send.assert_called_once_with(draft)
        self.assertEqual(worker.pending_sends, [])

    def test_lock_pause_can_be_disabled(self):
        worker = self.make_worker(auto_send=True)
        worker.config = replace(
            worker.config, pause_when_locked=False, keep_awake_when_monitoring=False,
        )
        draft = ReplyDraft("request-1", "wechat:1:2", "客户甲", "建议回复", "客户问题")
        worker.drafts[draft.request_id] = draft
        worker.pending_sends = [(0.0, draft.request_id)]
        worker._send = Mock(return_value=True)
        worker.set_session_locked(True)

        worker._dispatch_pending_sends()

        worker._send.assert_called_once_with(draft)

    def test_lock_during_multi_chunk_send_keeps_remaining_chunks(self):
        worker = self.make_worker(auto_send=True)
        worker.config = replace(worker.config, pause_when_locked=True)
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲", "第一句。第二句！第三句？", "客户问题")
        worker.drafts[draft.request_id] = draft
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), None, Mock()))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        resolved = []
        worker.signals.activity_resolved.connect(
            lambda request_id, status: resolved.append((request_id, status)))
        with patch("nuochat.worker.automation.fill_reply") as fill, \
                patch("nuochat.worker.automation.send_filled_reply") as send, \
                patch("nuochat.worker.time.sleep", side_effect=lambda _: worker.set_session_locked(True)):
            sent = worker._send(draft)

        self.assertFalse(sent)
        fill.assert_called_once_with("wechat:1:2", worker._snapshot.return_value[2], "第一句。")
        send.assert_called_once()
        self.assertEqual(worker.drafts[draft.request_id].text, "第二句！\n第三句？")
        self.assertEqual(resolved, [("request-1", "待审核")])

    def test_system_chat_never_calls_model(self):
        worker = self.make_worker()
        worker._generate_reply("wechat:1:2", "微信团队", "通知", [])
        worker.llm.generate_with_usage.assert_not_called()
        self.assertEqual(worker.drafts, {})

    def test_test_mode_auto_sends_to_file_transfer_assistant(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=True, auto_send=False)
        worker._send = Mock()
        worker._generate_reply("wechat:1:2", TEST_CHAT_TITLE, "测试消息", [])
        worker.llm.generate_with_usage.assert_called_once()
        worker._send.assert_called_once()
        self.assertEqual(worker._send.call_args.args[0].title, TEST_CHAT_TITLE)

    def test_test_mode_blocks_other_conversations(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=True)
        worker._generate_reply("wechat:1:2", "客户甲", "测试消息", [])
        worker.llm.generate_with_usage.assert_not_called()
        self.assertEqual(worker.drafts, {})

    def test_test_mode_scan_switches_only_to_file_transfer_assistant(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=True, auto_switch=False)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[(instance, frame, area), (instance, frame, area)])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = ["客户甲", TEST_CHAT_TITLE]
        worker._get_ocr.return_value.rows.return_value = [(100, TEST_CHAT_TITLE), (200, "客户乙")]
        worker._get_ocr.return_value.messages.return_value = [MessageLine("in", "测试消息", 20)]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100, 200]), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_called_once_with("wechat:1:2", 100)
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", TEST_CHAT_TITLE, "测试消息",
            worker._get_ocr.return_value.messages.return_value, [],
        )

    def test_run_uses_per_monitor_dpi_context(self):
        worker = self.make_worker()
        worker._stopped = True
        with patch("nuochat.worker.per_monitor_dpi") as dpi, \
                patch.object(worker, "_refresh_instances"):
            worker.run()
        dpi.return_value.__enter__.assert_called_once()
        dpi.return_value.__exit__.assert_called_once()

    def test_test_mode_processes_unread_current_conversation_on_first_scan(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=True, auto_switch=False)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[(instance, frame, area), (instance, frame, area)])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = TEST_CHAT_TITLE
        worker._get_ocr.return_value.rows.return_value = [(100, TEST_CHAT_TITLE)]
        worker._get_ocr.return_value.messages.return_value = [MessageLine("in", "测试消息", 20)]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_called_once_with("wechat:1:2", 100)
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", TEST_CHAT_TITLE, "测试消息",
            worker._get_ocr.return_value.messages.return_value, [],
        )

    def test_test_mode_treats_file_transfer_assistant_outgoing_image_as_incoming(self):
        worker = self.make_worker()
        worker.config = replace(
            worker.config, test_mode=True, auto_switch=False, understand_images=True,
        )
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area), (instance, frame, area),
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = TEST_CHAT_TITLE
        worker._get_ocr.return_value.rows.return_value = [(100, TEST_CHAT_TITLE)]
        worker._get_ocr.return_value.messages.return_value = []
        worker._get_ocr.return_value.images.return_value = [ChatImage("out", 20, b"image")]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row"):
            worker._scan_once()
        worker._generate_reply.assert_called_once()
        args = worker._generate_reply.call_args.args
        self.assertEqual(args[0], "wechat:1:2")
        self.assertEqual(args[1], TEST_CHAT_TITLE)
        self.assertTrue(args[2].startswith("[图片:"))
        self.assertEqual(args[3], [])
        self.assertEqual(args[4], [ChatImage("in", 20, b"image")])

    def test_test_mode_keeps_own_sent_reply_outgoing(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=True, auto_switch=False)
        worker._test_sent_messages.add(message_key("建议回复"))
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[(instance, frame, area), (instance, frame, area)])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = TEST_CHAT_TITLE
        worker._get_ocr.return_value.rows.return_value = [(100, TEST_CHAT_TITLE)]
        worker._get_ocr.return_value.messages.return_value = [
            MessageLine("out", "测试消息", 20), MessageLine("out", "建议回复", 30),
        ]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row"):
            worker._scan_once()
        worker._generate_reply.assert_called_once()
        lines = worker._generate_reply.call_args.args[3]
        self.assertEqual([line.kind for line in lines], ["in", "out"])

    def test_test_mode_current_conversation_without_unread_keeps_baseline(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=True, auto_switch=False)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), frame, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = TEST_CHAT_TITLE
        worker._get_ocr.return_value.messages.return_value = [MessageLine("in", "历史消息", 20)]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[]):
            worker._scan_once()
        worker._generate_reply.assert_not_called()

    def test_test_mode_send_rejects_similarly_named_conversation(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=True)
        draft = ReplyDraft("request-1", "wechat:1:2", TEST_CHAT_TITLE, "建议回复", "测试消息")
        worker.drafts[draft.request_id] = draft
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), None, Mock()))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "文件传输助手测试"
        with patch("nuochat.worker.automation.fill_reply") as fill, \
                patch("nuochat.worker.automation.send_filled_reply") as send:
            worker._send(draft)
        fill.assert_not_called()
        send.assert_not_called()
        self.assertIn(draft.request_id, worker.drafts)

    def test_send_fills_reply_and_marks_message_sent(self):
        worker = self.make_worker()
        resolved = []
        worker.signals.activity_resolved.connect(lambda request_id, status: resolved.append((request_id, status)))
        draft = ReplyDraft("request-1", "wechat:1:2", "客户甲", "建议回复", "客户问题")
        worker.drafts[draft.request_id] = draft
        instance = Mock(instance_id="wechat:1:2")
        area = Mock()
        worker._snapshot = Mock(return_value=(instance, None, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        with patch("nuochat.worker.automation.fill_reply") as fill, \
                patch("nuochat.worker.automation.send_filled_reply") as send:
            worker._send(draft)
        fill.assert_called_once_with("wechat:1:2", area, "建议回复")
        send.assert_called_once_with("wechat:1:2", area)
        self.assertFalse(worker.guard.check("客户甲", "客户问题").allowed)
        self.assertNotIn(draft.request_id, worker.drafts)
        self.assertEqual(resolved, [("request-1", "已发送")])

    def test_test_mode_send_records_reply_to_prevent_feedback_loop(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=True)
        draft = ReplyDraft(
            "request-1", "wechat:1:2", TEST_CHAT_TITLE, "建议回复", "测试消息")
        worker.drafts[draft.request_id] = draft
        instance = Mock(instance_id="wechat:1:2")
        area = Mock()
        worker._snapshot = Mock(return_value=(instance, None, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = TEST_CHAT_TITLE
        with patch("nuochat.worker.automation.fill_reply"), \
                patch("nuochat.worker.automation.send_filled_reply"):
            self.assertTrue(worker._send(draft))
        self.assertIn(message_key("建议回复"), worker._test_sent_messages)

    def test_send_stops_when_conversation_title_changed(self):
        worker = self.make_worker()
        draft = ReplyDraft("request-1", "wechat:1:2", "客户甲", "建议回复", "客户问题")
        worker.drafts[draft.request_id] = draft
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), None, Mock()))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户乙"
        with patch("nuochat.worker.automation.fill_reply") as fill, \
                patch("nuochat.worker.automation.send_filled_reply") as send:
            worker._send(draft)
        fill.assert_not_called()
        send.assert_not_called()
        self.assertIn(draft.request_id, worker.drafts)

    def test_failed_send_returns_draft_for_review(self):
        worker = self.make_worker(auto_send=True)
        draft = ReplyDraft("request-1", "wechat:1:2", "客户甲", "建议回复", "客户问题")
        worker.drafts[draft.request_id] = draft
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), None, Mock()))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户乙"
        drafts = []
        worker.signals.draft.connect(drafts.append)
        worker._send(draft)
        self.assertEqual(drafts, [draft])
        self.assertIn(draft.request_id, worker.drafts)

    def test_scan_generates_only_latest_unread_reply(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=False)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), frame, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        worker._get_ocr.return_value.messages.return_value = [
            MessageLine("in", "第一条", 20), MessageLine("in", "最新一条", 30),
        ]
        memory = worker.memory.get("客户甲")
        memory.initialized = True
        memory.floor_y = 10
        worker._generate_reply = Mock()
        worker._scan_once()
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "客户甲", "最新一条", worker._get_ocr.return_value.messages.return_value, [])

    def test_scan_generates_reply_for_image_only_message(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=False, understand_images=True)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), frame, area))
        image = ChatImage("in", 30, b"image-bytes")
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        worker._get_ocr.return_value.messages.return_value = []
        worker._get_ocr.return_value.images.return_value = [image]
        memory = worker.memory.get("客户甲")
        memory.initialized = True
        memory.images_initialized = True
        memory.image_floor_y = 10
        worker._generate_reply = Mock()
        worker._scan_once()
        args = worker._generate_reply.call_args.args
        self.assertTrue(args[2].startswith("[图片:"))
        self.assertEqual(args[3], [])
        self.assertEqual(args[4], [image])

    def test_generate_reply_passes_images_to_model(self):
        worker = self.make_worker()
        image = ChatImage("in", 20, b"image-bytes")
        worker._generate_reply("wechat:1:2", "客户甲", "[图片]", [], images=[image])
        self.assertEqual(worker.llm.generate_with_usage.call_args.kwargs["images"], [image])

    def test_send_splits_reply_with_random_gaps(self):
        worker = self.make_worker()
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲", "第一句。第二句！第三句？", "客户问题")
        worker.drafts[draft.request_id] = draft
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), None, Mock()))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        with patch("nuochat.worker.automation.fill_reply") as fill, \
                patch("nuochat.worker.automation.send_filled_reply") as send, \
                patch("nuochat.worker.random.uniform", return_value=2.5), \
                patch("nuochat.worker.time.sleep") as sleep:
            worker._send(draft)
        self.assertEqual([item.args[2] for item in fill.call_args_list],
                         ["第一句。", "第二句！", "第三句？"])
        self.assertEqual(send.call_count, 3)
        self.assertEqual(sleep.call_args_list, [call(2.5), call(2.5)])
        self.assertNotIn(draft.request_id, worker.drafts)

    def test_partial_send_keeps_only_unsent_chunks_for_review(self):
        worker = self.make_worker(auto_send=True)
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲", "第一句。第二句！第三句？", "客户问题")
        worker.drafts[draft.request_id] = draft
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), None, Mock()))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        drafts = []
        worker.signals.draft.connect(drafts.append)
        with patch("nuochat.worker.automation.fill_reply"), \
                patch("nuochat.worker.automation.send_filled_reply",
                      side_effect=[None, RuntimeError("输入失败")]), \
                patch("nuochat.worker.random.uniform", return_value=2.0), \
                patch("nuochat.worker.time.sleep"):
            worker._send(draft)
        self.assertEqual(worker.drafts[draft.request_id].text, "第二句！\n第三句？")
        self.assertEqual(drafts[-1].text, "第二句！\n第三句？")

    def test_discard_updates_activity_status(self):
        worker = self.make_worker()
        draft = ReplyDraft("request-1", "wechat:1:2", "客户甲", "建议回复", "客户问题")
        worker.drafts[draft.request_id] = draft
        resolved = []
        worker.signals.activity_resolved.connect(lambda request_id, status: resolved.append((request_id, status)))
        worker._command("discard", draft.request_id)
        self.assertEqual(resolved, [("request-1", "已丢弃")])
        self.assertNotIn(draft.request_id, worker.drafts)

    def test_instance_change_resets_account_scoped_guard(self):
        worker = self.make_worker()
        worker.guard.mark_sent("同名客户", "在吗", now=100)
        worker._command("instance", "wechat:3:4")
        self.assertTrue(worker.guard.check("同名客户", "在吗", now=101).allowed)
class ContentWorkerTests(unittest.TestCase):
    def make_worker(self, **settings):
        worker = CopilotWorker()
        options = {
            "understand_content": True, "fetch_links": False,
            "understand_articles": False, "understand_files": False,
            "random_reply_delay": False,
        }
        options.update(settings)
        worker.config = AppConfig(**options)
        worker.api_key = "test-only"
        worker.llm = Mock()
        worker.llm.generate_with_usage.return_value = LLMResult(
            "建议回复", LLMUsage(100, 20, 120), "test-model",
        )
        return worker

    def test_master_switch_blocks_all_content_processing(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, understand_content=False, fetch_links=True)
        worker.content = Mock()
        references, safe = worker._enrich_content(
            "wechat:1:2", "客户甲",
            [MessageLine("in", "https://example.com/course", 10)], Mock(),
        )
        self.assertEqual(references, [])
        self.assertTrue(safe)
        worker.content.resolve_urls.assert_not_called()

    def test_links_use_only_fresh_incoming_lines(self):
        worker = self.make_worker(fetch_links=True)
        reference = ContentReference(
            "link", "课程", "先确认年级。", "https://example.com/course",
        )
        worker.content = Mock()
        worker.content.resolve_urls.return_value = [reference]
        references, safe = worker._enrich_content(
            "wechat:1:2", "客户甲",
            [
                MessageLine("in", "https://example.com/course", 10),
                MessageLine("out", "https://example.com/old", 20),
            ],
            Mock(),
        )
        self.assertEqual(references, [reference])
        self.assertTrue(safe)
        worker.content.resolve_urls.assert_called_once_with(["https://example.com/course"])

    def test_file_name_mentioned_in_prose_does_not_trigger_download(self):
        worker = self.make_worker(understand_files=True)
        worker.content = Mock()
        worker._read_file_card = Mock()
        references, safe = worker._enrich_content(
            "wechat:1:2", "客户甲",
            [MessageLine("in", "请把 report.pdf 发给我", 10)], Mock(),
        )
        self.assertEqual(references, [])
        self.assertTrue(safe)
        worker._read_file_card.assert_not_called()

    def test_article_restoration_failure_is_fail_closed(self):
        worker = self.make_worker(understand_articles=True)
        worker._capture_article = Mock(return_value=(None, False))
        references, safe = worker._enrich_content(
            "wechat:1:2", "客户甲",
            [MessageLine("in", "公众号文章：课程说明", 10)], Mock(),
        )
        self.assertEqual(references, [])
        self.assertFalse(safe)
        worker._capture_article.assert_called_once()

    def test_article_capture_deduplicates_pages_and_closes_overlay(self):
        worker = self.make_worker(understand_articles=True, article_max_pages=2)
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        area = Mock(x0=20, x1=380, y_top=10, y_in=250)
        line = MessageLine("in", "公众号文章：课程说明", 20, 30, 15, 350, 45)
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.document_text.side_effect = [
            "课程说明\n先确认年级", "先确认年级\n第二页正文",
        ]
        worker._close_overlay = Mock(return_value=True)
        with patch("nuochat.worker.capture.resolve_instance", return_value=Mock(hwnd=123)), \
                patch("nuochat.worker.capture.grab", return_value=(frame, area)), \
                patch("nuochat.worker.automation.click_message") as click, \
                patch("nuochat.worker.automation.scroll_window") as scroll, \
                patch("nuochat.worker.time.sleep"):
            reference, safe = worker._capture_article("wechat:1:2", "客户甲", line, area)
        self.assertTrue(safe)
        self.assertEqual(reference.kind, "article")
        self.assertEqual(reference.text.count("先确认年级"), 1)
        self.assertIn("第二页正文", reference.text)
        click.assert_called_once_with("wechat:1:2", 190.0, 30.0)
        scroll.assert_called_once()
        worker._close_overlay.assert_called_once_with("wechat:1:2", "客户甲")

    def test_article_click_error_still_attempts_conversation_restore(self):
        worker = self.make_worker(understand_articles=True)
        area = Mock(x0=20, x1=380)
        line = MessageLine("in", "公众号文章：课程说明", 20)
        worker._close_overlay = Mock(return_value=False)
        with patch("nuochat.worker.automation.click_message", side_effect=RuntimeError("点击失败")), \
                patch("nuochat.worker.time.sleep"):
            reference, safe = worker._capture_article("wechat:1:2", "客户甲", line, area)
        self.assertIsNone(reference)
        self.assertFalse(safe)
        worker._close_overlay.assert_called_once_with("wechat:1:2", "客户甲")

    def test_file_auto_download_waits_and_returns_to_conversation(self):
        worker = self.make_worker(
            understand_files=True, auto_download_files=True,
            received_files_dir="D:/received", file_download_wait=10.0,
        )
        loaded = ContentReference("file", "课程.pdf", "课程正文", "课程.pdf")
        worker.content = Mock()
        worker.content.resolve_file.return_value = loaded
        worker._close_overlay = Mock(return_value=True)
        area = Mock(x0=20, x1=380)
        line = MessageLine("in", "[文件] 课程.pdf 1 MB", 20, 30, 15, 350, 45)
        with patch("nuochat.worker.automation.click_message") as click, \
                patch("nuochat.worker.time.time", return_value=100.0):
            reference, safe = worker._read_file_card(
                "wechat:1:2", "客户甲", line, area, extract_file_hint(line.text),
            )
        self.assertTrue(safe)
        self.assertEqual(reference, loaded)
        click.assert_called_once_with("wechat:1:2", 190.0, 30.0)
        worker.content.resolve_file.assert_called_once_with(
            extract_file_hint(line.text), since=100.0, wait=10.0,
            save_to_received_dir=True, stable_for=FILE_DOWNLOAD_STABLE_SECONDS,
        )
        worker._close_overlay.assert_called_once_with("wechat:1:2", "客户甲")

    def test_file_auto_download_requires_receive_directory_without_reading_other_files(self):
        worker = self.make_worker(
            understand_files=True, auto_download_files=True, received_files_dir="",
        )
        worker.content = Mock()
        worker.content.resolve_file.return_value = ContentReference(
            "file", "课程.pdf", "其他会话内容", "课程.pdf",
        )
        line = MessageLine("in", "[文件] 课程.pdf 1 MB", 20)
        with patch("nuochat.worker.automation.click_message") as click:
            reference, safe = worker._read_file_card(
                "wechat:1:2", "客户甲", line, Mock(x0=20, x1=380),
                extract_file_hint(line.text),
            )
        self.assertTrue(safe)
        self.assertEqual(reference.status, "failed")
        self.assertIn("接收文件目录", reference.detail)
        worker.content.resolve_file.assert_not_called()
        click.assert_not_called()

    def test_file_download_restoration_failure_is_fail_closed(self):
        worker = self.make_worker(
            understand_files=True, auto_download_files=True,
            received_files_dir="D:/received", file_download_wait=0.0,
        )
        worker.content = Mock()
        worker.content.resolve_file.return_value = ContentReference(
            "file", "课程.pdf", "", "课程.pdf", "failed",
        )
        worker._close_overlay = Mock(return_value=False)
        line = MessageLine("in", "[文件] 课程.pdf 1 MB", 20)
        with patch("nuochat.worker.automation.click_message"):
            reference, safe = worker._read_file_card(
                "wechat:1:2", "客户甲", line, Mock(x0=20, x1=380),
                extract_file_hint(line.text),
            )
        self.assertIsNone(reference)
        self.assertFalse(safe)

    def test_generation_passes_references_and_records_only_summary(self):
        worker = self.make_worker()
        activities = []
        worker.signals.activity.connect(activities.append)
        reference = ContentReference(
            "file", "课程.pdf", "课程正文", "课程.pdf", truncated=True,
        )
        worker._generate_reply(
            "wechat:1:2", "客户甲", "[文件] 课程.pdf 1 MB",
            [MessageLine("in", "[文件] 课程.pdf 1 MB", 10)], references=[reference],
        )
        kwargs = worker.llm.generate_with_usage.call_args.kwargs
        self.assertEqual(kwargs["references"], [reference])
        record = activities[0]
        self.assertIn("课程.pdf", record.content_summary)
        self.assertIn("已截取", record.content_summary)
        self.assertIn("课程正文", record.model_input)
        self.assertNotIn("课程正文", record.content_summary)
        self.assertIn("【外部内容】", record.recognized_text)

    def prepare_scan(self, worker, lines):
        worker.config = replace(worker.config, auto_switch=False)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), frame, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        worker._get_ocr.return_value.messages.return_value = lines
        memory = worker.memory.get("客户甲")
        memory.initialized = True
        memory.floor_y = 10
        worker._generate_reply = Mock()

    def test_scan_passes_content_references_to_generation(self):
        worker = self.make_worker(fetch_links=True)
        line = MessageLine("in", "https://example.com/course", 20)
        self.prepare_scan(worker, [line])
        reference = ContentReference("link", "课程", "课程正文", "https://example.com")
        worker._enrich_content = Mock(return_value=([reference], True))
        worker._scan_once()
        self.assertEqual(worker._generate_reply.call_args.kwargs, {"references": [reference]})

    def test_title_validation_is_exact_and_preserves_group_identity(self):
        worker = self.make_worker()
        self.assertTrue(worker._valid_title("张 三", "张三"))
        self.assertTrue(worker._valid_title("客户甲…", "客户甲"))
        self.assertTrue(worker._valid_title("A B", "A B"))
        self.assertFalse(worker._valid_title("A B", "AB"))
        self.assertFalse(worker._valid_title("A.B", "AB"))
        self.assertFalse(worker._valid_title("项目.群（3）", "项目群（3）"))
        self.assertFalse(worker._valid_title("张三", "张三（备用）"))
        self.assertFalse(worker._valid_title("项目群（3）", "项目群（4）"))
        self.assertFalse(worker._valid_title("", "客户甲"))

    def test_scan_skips_generation_when_content_view_cannot_be_closed(self):
        worker = self.make_worker(understand_articles=True)
        line = MessageLine("in", "公众号文章：课程说明", 20)
        self.prepare_scan(worker, [line])
        worker._enrich_content = Mock(side_effect=[([], False), ([], True)])
        worker._conversation_visible = Mock(return_value=True)
        statuses = []
        worker.signals.status.connect(statuses.append)
        worker._scan_once()
        worker._generate_reply.assert_not_called()
        self.assertTrue(any("未回到原会话" in status for status in statuses))
        memory = worker.memory.get("客户甲")
        self.assertNotIn("客户甲", worker.message_hashes)
        self.assertNotIn(message_key(line.text), memory.seen)
        self.assertNotIn(message_key(line.text), memory.emitted)
        self.assertEqual(memory.floor_y, 10)

        worker._scan_once()
        worker._generate_reply.assert_called_once()
        self.assertIn("客户甲", worker.message_hashes)

    def test_scan_rechecks_conversation_after_link_fetch(self):
        worker = self.make_worker(fetch_links=True)
        line = MessageLine("in", "https://example.com/course", 20)
        self.prepare_scan(worker, [line])
        reference = ContentReference("link", "课程", "课程正文", "https://example.com")
        worker._enrich_content = Mock(return_value=([reference], True))
        worker._conversation_visible = Mock(side_effect=[False, True])
        statuses = []
        worker.signals.status.connect(statuses.append)
        worker._scan_once()
        worker._generate_reply.assert_not_called()
        worker._conversation_visible.assert_called_once_with("wechat:1:2", "客户甲")
        self.assertTrue(any("会话已切换" in status for status in statuses))
        self.assertNotIn("客户甲", worker.message_hashes)
        self.assertNotIn(message_key(line.text), worker.memory.get("客户甲").emitted)

        worker._scan_once()
        worker._generate_reply.assert_called_once()
        self.assertEqual(worker._conversation_visible.call_count, 2)


if __name__ == "__main__":
    unittest.main()
