import hashlib
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import ANY, Mock, call, patch

import cv2
import numpy as np

from nuochat import automation
from nuochat.chat import TEST_CHAT_TITLE, message_key
from nuochat.config import AppConfig
from nuochat.content import (
    ContentReference, FILE_DOWNLOAD_STABLE_SECONDS, extract_file_hint,
)
from nuochat.delivery import DeliveryError, OutboundArtifact
from nuochat.engine import LLMError, LLMResult, LLMUsage
from nuochat.chat import split_reply_chunks
from nuochat.models import ChatArea, ChatImage, MessageLine
from nuochat.training import load_document
from nuochat.worker import ArtifactVerificationError, CopilotWorker, ReplyDraft


LONG_FIRST = "第一点，这边可以帮您安排试课，时间比较灵活。"
LONG_SECOND = "第二点，老师会先了解孩子情况再备课，您放心。"
LONG_THIRD = "第三点，费用是课后结算，有疑问随时沟通。"


class WorkerTests(unittest.TestCase):
    def make_worker(self, auto_send=False):
        worker = CopilotWorker()
        # 测试统一走本地资料源，避免真实联网影响断言。
        worker.config = AppConfig(auto_send=auto_send, random_reply_delay=False,
                                  order_source="local")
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

    def test_work_order_original_text_is_sent_as_whole_bubble(self):
        """命中的原单子整块发送，模型只写引导语；原文不被分段器切开。"""
        order = ("【H深圳南山初二数学】\n【学生】男孩，数学57分\n"
                 "【次数】周末1次，2h/次\n【薪酬】260/次\n【要求】男女不限")
        worker = self.make_worker()
        worker.config = replace(
            worker.config,
            training_document_name="深圳上门家教单_1201.md",
            training_document_text=f"## [2026-12-01] 🔥上门家教\n{order}",
        )
        worker.llm.generate_with_usage.return_value = LLMResult(
            "今天有1份符合的单，原文发您：", LLMUsage(100, 20, 120), "test-model",
        )
        drafts = []
        worker.signals.draft.connect(drafts.append)
        worker._send = Mock()
        question = "有没有深圳南山的初二数学单"
        with tempfile.TemporaryDirectory() as empty_dir, \
                patch.dict(os.environ, {"NUOCHAT_WORKDIR": empty_dir}):
            worker._generate_reply(
                "wechat:1:2", "客户甲", question, [MessageLine("in", question, 10)])

        self.assertEqual(len(drafts), 1)
        draft = drafts[0]
        self.assertEqual(draft.text, "找到1份符合的单，原文发您：")
        self.assertEqual(len(draft.literal_texts), 1)
        text_steps = [value for kind, value in draft.steps if kind == "text"]
        self.assertTrue(text_steps[-1].startswith("🔥上门家教"))
        self.assertIn(order, text_steps[-1])
        self.assertIn("【薪酬】260/次", text_steps[-1])

        # 模型侧只拿到精简提示，没有原单子字段可以复述。
        kwargs = worker.llm.generate_with_usage.call_args.kwargs
        self.assertIn("输出硬规则", kwargs["work_context"])
        self.assertNotIn("【薪酬】", kwargs["work_context"])

    def test_api_mode_does_not_fall_back_to_local_orders(self):
        """接口模式没命中时不再回退本地工作资料区，避免发出过期/错误单。"""
        order = "【H深圳南山初二数学】\n【要求】男女不限"
        worker = self.make_worker()
        worker.config = replace(
            worker.config,
            order_source="api",
            training_document_name="深圳上门家教单_1201.md",
            training_document_text=f"## [2026-12-01] 上门家教\n{order}",
        )
        worker.order_source = Mock()
        worker.order_source.fetch.return_value = []
        matches = worker._find_work_matches("有没有深圳南山的初二数学单")
        self.assertEqual(matches, [])
        worker.order_source.fetch.assert_called_once()

    def test_incomplete_input_is_retyped_once_before_giving_up(self):
        """输入框内容不完整时清空重打一次，第二次成功仍算发送成功。"""
        worker = self.make_worker()
        draft = ReplyDraft("request-1", "wechat:1:2", "客户甲", "建议回复", "客户问题")
        worker.drafts[draft.request_id] = draft
        worker._snapshot = Mock(return_value=(
            Mock(instance_id="wechat:1:2", hwnd=0x1234), None, Mock()))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        with patch("nuochat.worker.automation.fill_reply") as fill, \
                patch("nuochat.worker.automation.send_filled_reply",
                      side_effect=[automation.InputVerificationError("输入框文字不完整"), None]) as send, \
                patch("nuochat.worker.automation.clear_input") as clear, \
                patch("nuochat.worker.time.sleep"):
            self.assertTrue(worker._send(draft))
        self.assertEqual(fill.call_count, 2)
        self.assertEqual(send.call_count, 2)
        clear.assert_called_once_with(0x1234)
        self.assertNotIn(draft.request_id, worker.drafts)

    def test_incomplete_input_twice_aborts_to_review(self):
        """重打一次仍不完整才放弃，草稿保留待审核。"""
        worker = self.make_worker()
        draft = ReplyDraft("request-1", "wechat:1:2", "客户甲", "建议回复", "客户问题")
        worker.drafts[draft.request_id] = draft
        worker._snapshot = Mock(return_value=(
            Mock(instance_id="wechat:1:2", hwnd=0x1234), None, Mock()))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        drafts = []
        worker.signals.draft.connect(drafts.append)
        with patch("nuochat.worker.automation.fill_reply"), \
                patch("nuochat.worker.automation.send_filled_reply",
                      side_effect=automation.InputVerificationError("输入框文字不完整")), \
                patch("nuochat.worker.automation.clear_input"), \
                patch("nuochat.worker.time.sleep"):
            self.assertFalse(worker._send(draft))
        self.assertIn(draft.request_id, worker.drafts)
        self.assertEqual(len(drafts), 1)

    def test_same_question_with_ocr_name_jitter_not_replied_twice(self):
        """同一条消息 OCR 昵称抖动（lily/liyO）不能触发两次回复。"""
        worker = self.make_worker()
        drafts = []
        worker.signals.draft.connect(drafts.append)
        q = "信息费怎么收"
        worker._generate_reply(
            "wechat:1:2", "测试群", f"【群成员：lily】{q}",
            [MessageLine("in", q, 10, sender="lily")])
        # 30 秒后同一条消息，昵称被识别成 liyO —— 不应再回复。
        worker._recent_reply_keys = {
            k: v - 30 for k, v in worker._recent_reply_keys.items()}
        worker._generate_reply(
            "wechat:1:2", "测试群", f"【群成员：liyO】{q}",
            [MessageLine("in", q, 10, sender="liyO")])
        self.assertEqual(len(drafts), 1)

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
        self.assertEqual(record.visible_messages, 2)
        self.assertEqual(record.context_limit, 16)
        self.assertIn("[客户/用户]", record.recognized_text)
        self.assertIn("[我方/助手]", record.recognized_text)
        self.assertIn("[02] user\n客户问题", record.model_input)
        self.assertIn("[03] assistant\n历史回复", record.model_input)

    def test_group_generation_preserves_senders_and_mentions_original_sender(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, assistant_name="小柚")
        drafts = []
        activities = []
        worker.signals.draft.connect(drafts.append)
        worker.signals.activity.connect(activities.append)
        lines = [
            MessageLine("in", "第一条", 10, sender="张三"),
            MessageLine("in", "@小柚 在吗", 20, sender="李四"),
        ]
        worker._generate_reply(
            "wechat:1:2", "项目群（4）", "@小柚 在吗", lines,
        )
        self.assertEqual(drafts[0].at_target, "李四")
        self.assertIn("群成员：张三", activities[0].recognized_text)
        self.assertIn("群成员：李四", activities[0].recognized_text)
        self.assertIn("【群成员：张三】第一条", activities[0].model_input)
        self.assertIn("【群成员：李四】@小柚 在吗", activities[0].model_input)

    def test_group_generation_does_not_mention_back_for_other_recipient(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, assistant_name="小柚")
        drafts = []
        worker.signals.draft.connect(drafts.append)
        worker._generate_reply(
            "wechat:1:2", "项目群（4）", "@王五 在吗",
            [MessageLine("in", "@王五 在吗", 10, sender="李四")],
        )
        self.assertEqual(drafts[0].at_target, "")

    def test_group_generation_mentions_sender_when_ocr_drops_the_space(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, assistant_name="小柚")
        drafts = []
        worker.signals.draft.connect(drafts.append)
        worker._generate_reply(
            "wechat:1:2", "项目群（4）", "@小柚你是谁",
            [MessageLine("in", "@小柚你是谁", 10, sender="Gaven")],
        )
        self.assertEqual(drafts[0].at_target, "Gaven")

    def test_group_send_passes_at_target_to_wechat(self):
        worker = self.make_worker()
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "项目群（4）", "建议回复", "@小柚 在吗",
            at_target="李四",
        )
        worker.drafts[draft.request_id] = draft
        area = Mock()
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), None, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "项目群（4）"
        with patch("nuochat.worker.automation.fill_reply") as fill, \
                patch("nuochat.worker.automation.user_recently_active", return_value=False), \
                patch("nuochat.worker.automation.send_filled_reply"):
            self.assertTrue(worker._send(draft))
        fill.assert_called_once_with("wechat:1:2", area, "建议回复", at_target="李四")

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
        with patch("nuochat.worker.random.triangular", return_value=12.0), \
                patch("nuochat.worker.random.random", return_value=0.5), \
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
            "request-1", "wechat:1:2", "客户甲",
            LONG_FIRST + LONG_SECOND + LONG_THIRD, "客户问题")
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
        expected_chunks = split_reply_chunks(draft.text)
        fill.assert_called_once_with(
            "wechat:1:2", worker._snapshot.return_value[2],
            expected_chunks[0],
        )
        send.assert_called_once()
        self.assertEqual(worker.drafts[draft.request_id].next_step, 1)
        self.assertEqual(worker.drafts[draft.request_id].remaining_text, expected_chunks[1])
        self.assertEqual(worker.drafts[draft.request_id].text, draft.text)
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
        loaded_frame = np.full((200, 300, 3), 180, dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area), (instance, frame, area),
            (instance, loaded_frame, area), (instance, loaded_frame, area),
            (instance, loaded_frame, area),
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = [
            "客户甲", TEST_CHAT_TITLE, TEST_CHAT_TITLE, TEST_CHAT_TITLE,
            TEST_CHAT_TITLE, TEST_CHAT_TITLE,
        ]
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

    def test_real_mode_processes_unread_current_conversation_without_clicking(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=300, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(return_value=(instance, frame, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        worker._get_ocr.return_value.rows.return_value = [
            (100, "客户甲方便的话，请发我资料"),
        ]
        lines = [MessageLine("in", "方便的话，请发我资料", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.capture.is_selected_row", return_value=True), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_not_called()
        worker._snapshot.assert_called_once_with("wechat:1:2")
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "客户甲", "方便的话，请发我资料", lines, [],
        )

    def test_real_mode_processes_unread_selected_row_without_ocr_row_match(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=300, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(return_value=(instance, frame, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "Gaven ★"
        worker._get_ocr.return_value.rows.return_value = []
        lines = [MessageLine("in", "你是谁", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.capture.is_selected_row", return_value=True), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_not_called()
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "Gaven ★", "你是谁", lines, [],
        )

    def test_real_mode_waits_for_clicked_conversation_to_finish_switching(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        old_frame = np.zeros((200, 300, 3), dtype=np.uint8)
        new_frame = np.full((200, 300, 3), 200, dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, old_frame, area), (instance, old_frame, area),
            (instance, new_frame, area), (instance, new_frame, area),
            (instance, new_frame, area), (instance, new_frame, area),
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = [
            "心平气和,福蕴孙家(9)", "心平气和,福蕴孙家(9)", "Gaven ★",
            "Gaven ★", "Gaven ★", "Gaven ★", "Gaven ★",
        ]
        worker._get_ocr.return_value.rows.return_value = [(100, "Gaven")]
        lines = [MessageLine("in", "新消息", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row"), \
                patch("nuochat.worker.time.sleep"):
            worker._scan_once()
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "Gaven ★", "新消息", lines, [],
        )

    def test_real_mode_waits_past_cached_target_body_before_reply(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        old_frame = np.zeros((200, 300, 3), dtype=np.uint8)
        stale_frame = np.full((200, 300, 3), 100, dtype=np.uint8)
        fresh_frame = np.full((200, 300, 3), 200, dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, old_frame, area),
            (instance, stale_frame, area),
            (instance, stale_frame, area),
            (instance, fresh_frame, area),
            (instance, fresh_frame, area),
            (instance, fresh_frame, area),
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = [
            "客户甲", "deep breath", "deep breath",
        ]
        worker._get_ocr.return_value.rows.return_value = [(100, "deep breath")]
        lines = [MessageLine("in", "新消息", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        worker.message_hashes["deep breath"] = worker._body_digest(stale_frame, area)
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row"), \
                patch("nuochat.worker.time.sleep"):
            worker._scan_once()
        self.assertTrue(any(
            item.kwargs.get("previous_frame") is not None
            for item in worker._snapshot.call_args_list
        ))
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "deep breath", "新消息", lines, [],
        )

    def test_real_mode_stale_cached_target_body_is_not_logged_as_unread(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        old_frame = np.zeros((200, 300, 3), dtype=np.uint8)
        stale_frame = np.full((200, 300, 3), 100, dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, old_frame, area),
            *[(instance, stale_frame, area) for _ in range(20)],
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = [
            "客户甲", *(["deep breath"] * 20),
        ]
        worker._get_ocr.return_value.rows.return_value = [(100, "deep breath")]
        worker._get_ocr.return_value.messages.return_value = [
            MessageLine("in", "旧消息", 20),
        ]
        worker._generate_reply = Mock()
        worker.message_hashes["deep breath"] = worker._body_digest(stale_frame, area)
        logs = []
        worker.signals.log.connect(lambda source, text: logs.append(text))
        clock = iter(range(30))
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row"), \
                patch("nuochat.worker.time.sleep"), \
                patch("nuochat.worker.time.monotonic",
                      side_effect=lambda: next(clock)):
            worker._scan_once()
        worker._generate_reply.assert_not_called()
        self.assertFalse(any("已打开未读会话" in text for text in logs))
        self.assertTrue(any("尚未刷新" in text for text in logs))

    def test_wait_conversation_loaded_allows_slow_group_repaint(self):
        worker = self.make_worker()
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        old_frame = np.zeros((200, 300, 3), dtype=np.uint8)
        new_frame = np.full((200, 300, 3), 200, dtype=np.uint8)
        baseline = worker._body_digest(old_frame, area)
        worker._snapshot = Mock(side_effect=[
            *[(instance, old_frame, area) for _ in range(6)],
            *[(instance, new_frame, area) for _ in range(3)],
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "项目群（4）"
        clock = iter(range(20))
        with patch("nuochat.worker.time.sleep"), \
                patch("nuochat.worker.time.monotonic",
                      side_effect=lambda: next(clock)):
            loaded = worker._wait_conversation_loaded(
                "wechat:1:2", Mock(title="项目群（4）"), baseline, area,
            )
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded[3], "项目群（4）")

    def test_real_mode_wrong_conversation_after_click_never_generates_reply(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=300, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(return_value=(instance, frame, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = [
            "心平气和,福蕴孙家(9)", *(["心平气和,福蕴孙家(9)"] * 8),
        ]
        worker._get_ocr.return_value.rows.return_value = [(100, "Gaven")]
        worker._get_ocr.return_value.messages.return_value = [
            MessageLine("in", "群消息", 20),
        ]
        worker._generate_reply = Mock()
        logs = []
        worker.signals.log.connect(lambda source, text: logs.append(text))
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row"), \
                patch("nuochat.worker.time.sleep"):
            worker._scan_once()
        worker._generate_reply.assert_not_called()
        self.assertFalse(any("校验失败" in text for text in logs))

    def test_group_media_source_text_is_unique_per_frame(self):
        worker = self.make_worker()
        worker.config = replace(
            worker.config, auto_switch=True, reply_groups=True,
            understand_images=True, understand_content=False,
        )
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(return_value=(instance, frame, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "项目群（4）"
        worker._get_ocr.return_value.messages.return_value = []
        worker._get_ocr.return_value.images.return_value = [
            ChatImage("in", 20, b"group-image-bytes"),
        ]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.capture.is_selected_row", return_value=True):
            worker._scan_once()
        args = worker._generate_reply.call_args.args
        self.assertEqual(args[1], "项目群（4）")
        self.assertRegex(args[2], r"^\[群成员图片:[0-9a-f]{12}\]$")

    def test_click_without_repaint_skips_instead_of_failing_scan(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area),
            RuntimeError("聊天窗口画面抓取失败"),
        ] + [(instance, frame, area)] * 10)
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        worker._get_ocr.return_value.rows.return_value = [(100, "客户乙")]
        worker._get_ocr.return_value.messages.return_value = [
            MessageLine("in", "新消息", 20),
        ]
        worker._generate_reply = Mock()
        logs = []
        worker.signals.log.connect(lambda source, text: logs.append(text))
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row"), \
                patch("nuochat.worker.time.sleep"):
            worker._scan_once()
        worker._generate_reply.assert_not_called()
        self.assertFalse(any("校验失败" in text for text in logs))

    def test_badge_click_uses_opened_chat_title_as_identity(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True, reply_groups=True)
        worker.instance_id = "wechat:1:2"
        old_frame = np.zeros((200, 300, 3), dtype=np.uint8)
        new_frame = np.full((200, 300, 3), 200, dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, old_frame, area), (instance, old_frame, area),
            (instance, new_frame, area), (instance, new_frame, area),
            (instance, new_frame, area), (instance, new_frame, area),
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = [
            "客户甲", "客户甲", "项目群（4）", "项目群（4）", "项目群（4）", "项目群（4）",
        ]
        worker._get_ocr.return_value.rows.return_value = [
            (100, "你撤回了一条消息"),
        ]
        lines = [MessageLine("in", "群消息", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row") as click, \
                patch("nuochat.worker.time.sleep"):
            worker._scan_once()
        click.assert_called_once_with("wechat:1:2", 100)
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "项目群（4）", "群消息", lines, [],
        )

    def test_unread_queue_adds_detected_title_and_removes_processed(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True, reply_groups=True)
        worker.instance_id = "wechat:1:2"
        old_frame = np.zeros((200, 300, 3), dtype=np.uint8)
        new_frame = np.full((200, 300, 3), 200, dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, old_frame, area), (instance, old_frame, area),
            (instance, new_frame, area), (instance, new_frame, area),
            (instance, new_frame, area), (instance, new_frame, area),
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = [
            "客户甲", "客户甲", "项目群（4）", "项目群（4）", "项目群（4）", "项目群（4）",
        ]
        worker._get_ocr.return_value.rows.return_value = [(100, "项目群（4）")]
        worker._get_ocr.return_value.messages.return_value = [
            MessageLine("in", "群消息", 20),
        ]
        worker._generate_reply = Mock()
        queues = []
        worker.signals.unread_queue.connect(lambda labels: queues.append(list(labels)))
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row"), \
                patch("nuochat.worker.time.sleep"):
            worker._scan_once()
        self.assertIn(["项目群（4）"], queues)
        self.assertEqual(queues[-1], [])
        self.assertEqual(worker.unread_queue, [])

    def test_no_open_chat_still_opens_unread_from_badge(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True, reply_groups=True)
        worker.instance_id = "wechat:1:2"
        empty_frame = np.zeros((200, 300, 3), dtype=np.uint8)
        loaded_frame = np.full((200, 300, 3), 200, dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, empty_frame, area), (instance, empty_frame, area),
            (instance, empty_frame, area), (instance, empty_frame, area),
            (instance, loaded_frame, area), (instance, loaded_frame, area),
            (instance, loaded_frame, area),
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = [
            "", "", "", "项目群（4）", "项目群（4）",
        ]
        worker._get_ocr.return_value.rows.return_value = [(100, "项目群（4）")]
        lines = [MessageLine("in", "群消息", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row") as click, \
                patch("nuochat.worker.time.sleep"):
            worker._scan_once()
        click.assert_called_once_with("wechat:1:2", 100)
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "项目群（4）", "群消息", lines, [],
        )

    def test_current_row_badge_without_highlight_reads_latest_in_place(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(return_value=(instance, frame, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        worker._get_ocr.return_value.rows.return_value = [
            (40, TEST_CHAT_TITLE), (100, "客户甲"),
        ]
        lines = [MessageLine("in", "新消息", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._baseline_selected = True
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.capture.is_selected_row", return_value=False), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        self.assertEqual(
            click.call_args_list,
            [call("wechat:1:2", 52), call("wechat:1:2", 112)],
        )
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "客户甲", "新消息", lines, [],
        )

    def test_stale_body_under_new_title_never_generates_reply(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        group_frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(return_value=(instance, group_frame, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = (
            ["心平气和,福蕴孙家(9)"] + ["Gaven ★"] * 20
        )
        worker._get_ocr.return_value.rows.return_value = [(100, "Gaven")]
        worker._get_ocr.return_value.messages.return_value = [
            MessageLine("in", "群里的视频", 20),
        ]
        worker._generate_reply = Mock()
        logs = []
        worker.signals.log.connect(lambda source, text: logs.append(text))
        clock = iter(range(30))
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row"), \
                patch("nuochat.worker.time.sleep"), \
                patch("nuochat.worker.time.monotonic",
                      side_effect=lambda: next(clock)):
            worker._scan_once()
        worker._generate_reply.assert_not_called()
        self.assertNotIn("Gaven ★", worker.message_hashes)
        self.assertTrue(any("尚未刷新" in text for text in logs))

    def test_stale_group_body_is_not_read_after_switching_to_gaven(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        group_frame = np.zeros((200, 300, 3), dtype=np.uint8)
        gaven_frame = np.full((200, 300, 3), 200, dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, group_frame, area),
            (instance, group_frame, area),
            (instance, group_frame, area),
            (instance, group_frame, area),
            (instance, gaven_frame, area),
            (instance, gaven_frame, area),
            (instance, gaven_frame, area),
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = (
            ["心平气和,福蕴孙家(9)", "心平气和,福蕴孙家(9)"]
            + ["Gaven ★"] * 8
        )
        worker._get_ocr.return_value.rows.return_value = [(100, "Gaven")]
        lines = [MessageLine("in", "在忙吗", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row"), \
                patch("nuochat.worker.time.sleep"):
            worker._scan_once()
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "Gaven ★", "在忙吗", lines, [],
        )

    def test_real_mode_without_unread_ignores_own_ocr_drift(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        first_frame = np.zeros((200, 300, 3), dtype=np.uint8)
        changed_frame = np.full((200, 300, 3), 255, dtype=np.uint8)
        area = Mock(x0=300, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, first_frame, area), (instance, changed_frame, area),
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "deep breath"
        worker._get_ocr.return_value.messages.side_effect = [
            [MessageLine("in", "原始消息", 20)],
            [MessageLine("in", "原始消息", 20), MessageLine("in", "建议回复", 30)],
        ]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[]):
            worker._scan_once()
            worker.memory.get("deep breath").remember_sent_text("建议回复")
            worker._scan_once()

        worker._generate_reply.assert_not_called()

    def test_real_mode_red_avatar_false_unread_does_not_reply_to_own_message_without_anchor(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frames = [
            np.zeros((200, 300, 3), dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
        ]
        area = Mock(x0=300, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area) for frame in frames
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "deep breath"
        worker._get_ocr.return_value.rows.return_value = [(100, "deep breath")]
        worker._get_ocr.return_value.messages.side_effect = [
            [MessageLine("in", "原始消息", 20)],
            [MessageLine("in", "建议回复", 30)],
        ]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", side_effect=[[], [100]]), \
                patch("nuochat.worker.capture.is_selected_row", return_value=True):
            worker._scan_once()
            worker.memory.get("deep breath").remember_sent_text("建议回复")
            worker._scan_once()

        worker._generate_reply.assert_not_called()

    def test_real_mode_empty_switched_conversation_is_not_logged_as_unread(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frames = [
            np.zeros((200, 300, 3), dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
        ]
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area) for frame in frames
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = (
            ["客户甲"] + ["deep breath"] * 5
        )
        worker._get_ocr.return_value.rows.return_value = [(100, "deep breath08:14")]
        worker._get_ocr.return_value.messages.return_value = []
        worker._generate_reply = Mock()
        logs = []
        statuses = []
        worker.signals.log.connect(lambda source, text: logs.append(text))
        worker.signals.status.connect(statuses.append)
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_called_once_with("wechat:1:2", 100)
        worker._generate_reply.assert_not_called()
        self.assertFalse(any("已打开未读会话" in text for text in logs))
        self.assertTrue(any("暂未识别到消息" in text for text in statuses))

    def test_real_mode_group_unread_with_count_and_timestamp_is_processed(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True, reply_groups=True)
        worker.instance_id = "wechat:1:2"
        frames = [
            np.zeros((200, 300, 3), dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
        ]
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area) for frame in frames
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = (
            ["客户甲"] + ["项目群（4）"] * 5
        )
        worker._get_ocr.return_value.rows.return_value = [
            (100, "项目群（4）99+昨天17:27"),
            (105, "最新消息预览"),
        ]
        lines = [MessageLine("in", "群消息", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_called_once_with("wechat:1:2", 100)
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "项目群（4）", "群消息", lines, [],
        )

    def test_real_mode_group_unread_accepts_truncated_list_title(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True, reply_groups=True)
        worker.instance_id = "wechat:1:2"
        frames = [
            np.zeros((200, 300, 3), dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
        ]
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area) for frame in frames
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = (
            ["客户甲"] + ["心平气和,福蕴孙家(9)"] * 5
        )
        worker._get_ocr.return_value.rows.return_value = [
            (100, "心平气和，福蕴"),
            (105, "最新消息预览"),
        ]
        lines = [MessageLine("in", "群消息", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_called_once_with("wechat:1:2", 100)
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "心平气和,福蕴孙家(9)", "群消息", lines, [],
        )

    def test_real_mode_unread_accepts_merged_badge_count_and_title_decoration(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frames = [
            np.zeros((200, 300, 3), dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
        ]
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area) for frame in frames
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = (
            ["客户甲"] + ["Gaven ★"] * 5
        )
        worker._get_ocr.return_value.rows.return_value = [
            (100, "1 Gaven"),
            (105, "最新消息预览"),
        ]
        lines = [MessageLine("in", "新消息", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_called_once_with("wechat:1:2", 100)
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "Gaven ★", "新消息", lines, [],
        )

    def test_real_mode_group_list_title_without_member_count_is_accepted(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True, reply_groups=True)
        worker.instance_id = "wechat:1:2"
        frames = [
            np.zeros((200, 300, 3), dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
        ]
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area) for frame in frames
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = (
            ["Gaven"] + ["事业编+公务员+名校生+爸爸（6）"] * 5
        )
        worker._get_ocr.return_value.rows.return_value = [
            (100, "事业编+公务员+名校生+爸爸"),
        ]
        lines = [MessageLine("in", "群消息", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        logs = []
        worker.signals.log.connect(lambda source, text: logs.append(text))
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_called_once_with("wechat:1:2", 100)
        self.assertFalse(any("校验失败" in text for text in logs))
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "事业编+公务员+名校生+爸爸（6）", "群消息", lines, [],
        )

    def test_real_mode_current_group_without_count_in_list_is_not_clicked(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True, reply_groups=True)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(return_value=(instance, frame, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = (
            "事业编+公务员+名校生+爸爸（6）"
        )
        worker._get_ocr.return_value.rows.return_value = [
            (100, "事业编+公务员+名校生+爸爸"),
        ]
        lines = [MessageLine("in", "群消息", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.capture.is_selected_row", return_value=True), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_not_called()
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "事业编+公务员+名校生+爸爸（6）", "群消息", lines, [],
        )

    def test_real_mode_processes_numbered_group_avatar_badge(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, auto_switch=True, reply_groups=True)
        worker.instance_id = "wechat:1:2"
        frame = np.full((700, 1000, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (90, 204), 8, (240, 45, 50), -1)
        cv2.putText(frame, "1", (88, 208), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, (175, 204), 5, (240, 45, 50), -1)
        loaded = frame.copy()
        loaded[120:640, 320:960] = 255
        area = ChatArea(300, 92, 980, 666, (30, 30, 31), 32)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area), (instance, frame, area),
            (instance, loaded, area), (instance, loaded, area),
            (instance, loaded, area),
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = (
            ["客户甲"] + ["项目群（4）"] * 5
        )
        worker._get_ocr.return_value.rows.return_value = [(204, "项目群（4）")]
        lines = [MessageLine("in", "群消息", 500)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_called_once_with("wechat:1:2", 204)
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "项目群（4）", "群消息", lines, [],
        )

    def test_real_mode_switched_unread_does_not_reply_to_recently_sent_message(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frames = [
            np.zeros((200, 300, 3), dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
            np.full((200, 300, 3), 255, dtype=np.uint8),
        ]
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area) for frame in frames
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = (
            ["客户甲"] + ["客户乙"] * 5
        )
        worker._get_ocr.return_value.rows.return_value = [(100, "客户乙")]
        worker._get_ocr.return_value.messages.return_value = [
            MessageLine("in", "建议回复", 30),
        ]
        worker._generate_reply = Mock()
        memory = worker.memory.get("客户乙")
        memory.observe([MessageLine("in", "旧消息", 10)])
        memory.remember_sent_text("建议回复")
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()

        click.assert_called_once_with("wechat:1:2", 100)
        worker._generate_reply.assert_not_called()

    def test_real_mode_replies_to_new_message_without_unread_and_ignores_own_reply(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frames = [
            np.full((200, 300, 3), value, dtype=np.uint8)
            for value in (0, 255, 128, 64)
        ]
        area = Mock(x0=300, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area) for frame in frames
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        worker._get_ocr.return_value.messages.side_effect = [
            [MessageLine("in", "客户问题", 20)],
            [
                MessageLine("in", "客户问题", 20),
                MessageLine("in", "新的客户问题", 30),
            ],
            [
                MessageLine("in", "客户问题", 20),
                MessageLine("in", "新的客户问题", 30),
                MessageLine("in", "建议回复", 40),
            ],
            [
                MessageLine("in", "客户问题", 20),
                MessageLine("in", "新的客户问题", 30),
                MessageLine("in", "建议回复", 40),
                MessageLine("in", "下一条客户问题", 50),
            ],
        ]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[]):
            worker._scan_once()
            worker._scan_once()
            worker.memory.get("客户甲").remember_sent_text("建议回复")
            worker._scan_once()
            worker._scan_once()

        self.assertEqual(worker._generate_reply.call_count, 2)
        self.assertEqual(
            [item.args[2] for item in worker._generate_reply.call_args_list],
            ["新的客户问题", "下一条客户问题"],
        )

    def test_real_mode_does_not_treat_customer_file_mention_as_sent(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frames = [np.zeros((200, 300, 3), dtype=np.uint8),
                  np.full((200, 300, 3), 255, dtype=np.uint8)]
        area = Mock(x0=300, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[(instance, frame, area) for frame in frames])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        worker._get_ocr.return_value.messages.side_effect = [
            [MessageLine("in", "历史消息", 20)],
            [MessageLine("in", "历史消息", 20), MessageLine("in", "请再发 demo.py", 30)],
        ]
        worker.memory.get("客户甲").remember_sent_file("demo.py")
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[]):
            worker._scan_once()
            worker._scan_once()
        worker._generate_reply.assert_called_once()
        self.assertEqual(worker._generate_reply.call_args.args[2], "请再发 demo.py")

    def test_real_mode_allows_customer_same_file_after_own_card_was_seen(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frames = [np.full((200, 300, 3), value, dtype=np.uint8)
                  for value in (0, 255, 128)]
        area = Mock(x0=300, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[(instance, frame, area) for frame in frames])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        card = "[文件] demo.py 7 B"
        worker._get_ocr.return_value.messages.side_effect = [
            [MessageLine("in", "历史消息", 20)],
            [MessageLine("in", "历史消息", 20), MessageLine("in", card, 30)],
            [MessageLine("in", "历史消息", 20), MessageLine("out", card, 30),
             MessageLine("in", card, 40)],
        ]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[]):
            worker._scan_once()
            worker.memory.get("客户甲").remember_sent_file("demo.py")
            worker._scan_once()
            worker._scan_once()
        worker._generate_reply.assert_called_once()
        self.assertEqual(worker._generate_reply.call_args.args[2], card)

    def test_real_mode_does_not_suppress_customer_amount_correction(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frames = [np.zeros((200, 300, 3), dtype=np.uint8),
                  np.full((200, 300, 3), 255, dtype=np.uint8)]
        area = Mock(x0=300, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[(instance, frame, area) for frame in frames])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        worker._get_ocr.return_value.messages.side_effect = [
            [MessageLine("in", "历史消息", 20)],
            [MessageLine("in", "历史消息", 20),
             MessageLine("in", "订单金额为80元，请确认", 30)],
        ]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[]):
            worker._scan_once()
            worker.memory.get("客户甲").remember_sent_text("订单金额为100元，请确认")
            worker._scan_once()
        worker._generate_reply.assert_called_once()
        self.assertEqual(worker._generate_reply.call_args.args[2], "订单金额为80元，请确认")

    def test_real_mode_allows_customer_same_text_after_own_reply_was_seen(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frames = [np.full((200, 300, 3), value, dtype=np.uint8)
                  for value in (0, 255, 128)]
        area = Mock(x0=300, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[(instance, frame, area) for frame in frames])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        worker._get_ocr.return_value.messages.side_effect = [
            [MessageLine("in", "历史消息", 20)],
            [MessageLine("in", "历史消息", 20), MessageLine("in", "建议回复", 30)],
            [MessageLine("in", "历史消息", 20), MessageLine("out", "建议回复", 30),
             MessageLine("in", "建议回复", 40)],
        ]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[]):
            worker._scan_once()
            worker.memory.get("客户甲").remember_sent_text("建议回复")
            worker._scan_once()
            worker._scan_once()
        worker._generate_reply.assert_called_once()
        self.assertEqual(worker._generate_reply.call_args.args[2], "建议回复")

    def test_real_mode_old_identical_reply_does_not_suppress_customer_same_text(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frames = [np.full((200, 300, 3), value, dtype=np.uint8)
                  for value in (0, 255)]
        area = Mock(x0=300, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[(instance, frame, area) for frame in frames])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        old_lines = [MessageLine("in", "历史消息", 20),
                     MessageLine("out", "建议回复", 30)]
        worker._get_ocr.return_value.messages.side_effect = [
            old_lines,
            old_lines + [MessageLine("in", "建议回复", 40)],
        ]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[]):
            worker._scan_once()
            worker.memory.get("客户甲").remember_sent_text("建议回复")
            self.assertFalse(worker.memory.get("客户甲").is_sent_text("建议回复"))
            worker._scan_once()
        worker._generate_reply.assert_called_once()
        self.assertEqual(worker._generate_reply.call_args.args[2], "建议回复")

    def test_real_mode_switches_to_other_unread_before_current_conversation(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=False, auto_switch=True)
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        loaded = np.full((200, 300, 3), 255, dtype=np.uint8)
        area = Mock(x0=150, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[
            (instance, frame, area), (instance, frame, area),
            (instance, loaded, area), (instance, loaded, area),
            (instance, loaded, area),
        ])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.side_effect = (
            ["客户甲"] + ["客户乙"] * 5
        )
        worker._get_ocr.return_value.rows.return_value = [
            (100, "客户甲方便的话，请发我资料"), (200, "客户乙"),
        ]
        lines = [MessageLine("in", "你好", 20)]
        worker._get_ocr.return_value.messages.return_value = lines
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100, 200]), \
                patch("nuochat.worker.capture.is_selected_row", side_effect=lambda frame, y, x0: y == 100), \
                patch("nuochat.worker.automation.click_row") as click:
            worker._scan_once()
        click.assert_called_once_with("wechat:1:2", 200)
        switch_call = next(
            snapshot_call for snapshot_call in worker._snapshot.call_args_list
            if "previous_frame" in snapshot_call.kwargs
        )
        self.assertEqual(switch_call.args, ("wechat:1:2",))
        self.assertIs(switch_call.kwargs["previous_frame"], frame)
        worker._generate_reply.assert_called_once_with(
            "wechat:1:2", "客户乙", "你好", lines, [],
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
        worker.memory.get(TEST_CHAT_TITLE).observe([MessageLine("in", "更早消息", 10)])
        worker.memory.get(TEST_CHAT_TITLE).remember_sent_text("建议回复")
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(side_effect=[(instance, frame, area), (instance, frame, area)])
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = TEST_CHAT_TITLE
        worker._get_ocr.return_value.rows.return_value = [(100, TEST_CHAT_TITLE)]
        worker._get_ocr.return_value.messages.return_value = [
            MessageLine("out", "更早消息", 10), MessageLine("out", "测试消息", 20),
            MessageLine("out", "建议回复", 30),
        ]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]), \
                patch("nuochat.worker.automation.click_row"):
            worker._scan_once()
        worker._generate_reply.assert_called_once()
        lines = worker._generate_reply.call_args.args[3]
        self.assertEqual([line.kind for line in lines], ["in", "in", "out"])

    def test_test_mode_treats_merged_sent_reply_as_outgoing(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=True, auto_switch=False)
        worker.memory.get(TEST_CHAT_TITLE).observe([MessageLine("in", "更早消息", 10)])
        worker.memory.get(TEST_CHAT_TITLE).remember_sent_text("第一段回复")
        worker.memory.get(TEST_CHAT_TITLE).remember_sent_text("第二段回复")
        worker.instance_id = "wechat:1:2"
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        instance = Mock(instance_id="wechat:1:2")
        worker._snapshot = Mock(return_value=(instance, frame, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = TEST_CHAT_TITLE
        worker._get_ocr.return_value.messages.return_value = [
            MessageLine("out", "更早消息", 10),
            MessageLine("out", "第一段回复。 第二段回复。", 20),
            MessageLine("in", "新的测试消息", 30),
        ]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[]):
            worker._scan_once()
        lines = worker._generate_reply.call_args.args[3]
        self.assertEqual([line.kind for line in lines], ["in", "out", "in"])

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
        send.assert_called_once_with("wechat:1:2", area, expected="建议回复")
        self.assertFalse(worker.guard.check("客户甲", "客户问题").allowed)
        self.assertTrue(worker.memory.get("客户甲").is_sent_text("建议回复"))
        self.assertFalse(worker.memory.get("客户乙").is_sent_text("建议回复"))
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
        memory = worker.memory.get(TEST_CHAT_TITLE)
        self.assertIn(message_key("建议回复"), memory.sent_keys)
        self.assertEqual(memory.sent_text, "建议回复")

    def test_test_mode_send_normalizes_ocr_punctuation_drift(self):
        worker = self.make_worker()
        worker.config = replace(worker.config, test_mode=True)
        draft = ReplyDraft(
            "request-1", "wechat:1:2", TEST_CHAT_TITLE,
            "收到，已记录“NuoChat实机测试第二轮20261129 0817”。\n好的。",
            "测试消息",
        )
        worker.drafts[draft.request_id] = draft
        instance = Mock(instance_id="wechat:1:2")
        area = Mock()
        worker._snapshot = Mock(return_value=(instance, None, area))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = TEST_CHAT_TITLE
        with patch("nuochat.worker.automation.fill_reply"), \
                patch("nuochat.worker.automation.send_filled_reply"):
            self.assertTrue(worker._send(draft))
        self.assertEqual(
            worker.memory.get(TEST_CHAT_TITLE).sent_text,
            "收到已记录NuoChat实机测试第二轮202611290817好的",
        )
        self.assertTrue(worker._is_test_sent(
            '收到，已记录“NuoChat实机测试第二轮202611290817"'))
        self.assertTrue(worker._is_test_sent('好的"'))
        self.assertFalse(worker._is_test_sent("这是一条新的客户消息"))

    def test_test_mode_recognizes_reordered_ocr_fragments_of_sent_reply(self):
        worker = self.make_worker()
        sent = (
            "收到。\n\n这是一张可爱的卡通图片，画面是一个小女孩，头上顶着一个带樱桃的"
            "冰淇淋（或雪人造型），她正友好地挥着手，背景是粉色的，整体风格很温馨可爱。"
            "请问有什么我可以帮您的吗？"
        )
        worker.memory.get(TEST_CHAT_TITLE).remember_sent_text(sent)
        fragment = (
            "手，背景是粉色的，整体风格很温馨可爱。 这是一张可爱的卡通图片，画面是一个小女孩，"
            "头上顶着一个带樱桃的冰淇淋（或雪人造型），她正友好地挥着"
        )
        self.assertTrue(worker._is_test_sent(fragment))
        self.assertFalse(worker._is_test_sent("请您帮我确认这条全新消息"))
        self.assertFalse(worker._is_test_sent("这是一条新的客户消息，请认真处理"))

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
        memory.last_keys = [message_key("第一条")]
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]):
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
        old_image = ChatImage("out", 10, b"old-image")
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        worker._get_ocr.return_value.messages.return_value = []
        worker._get_ocr.return_value.images.return_value = [old_image, image]
        memory = worker.memory.get("客户甲")
        memory.observe_images([old_image])
        worker._generate_reply = Mock()
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]):
            worker._scan_once()
        args = worker._generate_reply.call_args.args
        self.assertTrue(args[2].startswith("[图片:"))
        self.assertEqual(args[3], [])
        self.assertEqual(args[4], [old_image, image])

    def test_generate_reply_passes_images_to_model(self):
        worker = self.make_worker()
        image = ChatImage("in", 20, b"image-bytes")
        with tempfile.TemporaryDirectory() as directory, \
                patch("nuochat.worker.default_config_path", return_value=Path(directory) / "config.json"):
            worker._generate_reply("wechat:1:2", "客户甲", "[图片]", [], images=[image])
        self.assertEqual(worker.llm.generate_with_usage.call_args.kwargs["images"], [image])

    def test_generate_reply_passes_video_frame_and_records_visible_text(self):
        worker = self.make_worker()
        image = ChatImage(
            "in", 20, b"video-frame", media_type="video", recognized_text="课程99元",
        )
        activities = []
        worker.signals.activity.connect(activities.append)
        with tempfile.TemporaryDirectory() as directory, \
                patch("nuochat.worker.default_config_path", return_value=Path(directory) / "config.json"):
            worker._generate_reply(
                "wechat:1:2", "客户甲", "[视频画面]", [], images=[image],
            )
            self.assertTrue(Path(activities[0].media_previews[0].path).is_file())
        self.assertEqual(worker.llm.generate_with_usage.call_args.kwargs["images"], [image])
        self.assertIn("客户视频画面", activities[0].recognized_text)
        self.assertIn("课程99元", activities[0].recognized_text)
        self.assertIn("视频可见帧", activities[0].media_summary)
        self.assertEqual(len(activities[0].media_previews), 1)
        self.assertNotIn("video-frame", activities[0].model_input)

    def test_send_keeps_short_reply_in_one_natural_message(self):
        worker = self.make_worker()
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲", "第一句。第二句！第三句？", "客户问题")
        worker.drafts[draft.request_id] = draft
        worker._snapshot = Mock(return_value=(Mock(instance_id="wechat:1:2"), None, Mock()))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        with patch("nuochat.worker.automation.fill_reply") as fill, \
                patch("nuochat.worker.automation.send_filled_reply") as send, \
                patch("nuochat.worker.time.sleep") as sleep:
            worker._send(draft)
        fill.assert_called_once_with("wechat:1:2", worker._snapshot.return_value[2], draft.text)
        send.assert_called_once()
        sleep.assert_not_called()
        self.assertNotIn(draft.request_id, worker.drafts)

    def test_send_splits_long_reply_with_random_gaps(self):
        worker = self.make_worker()
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲",
            LONG_FIRST + LONG_SECOND + LONG_THIRD, "客户问题")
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
                         split_reply_chunks(draft.text))
        self.assertEqual(send.call_count, len(split_reply_chunks(draft.text)))
        self.assertEqual(sleep.call_args_list, [call(2.5)])
        self.assertNotIn(draft.request_id, worker.drafts)

    def test_partial_send_keeps_only_unsent_chunks_for_review(self):
        worker = self.make_worker(auto_send=True)
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲",
            LONG_FIRST + LONG_SECOND + LONG_THIRD, "客户问题")
        worker.drafts[draft.request_id] = draft
        worker._snapshot = Mock(return_value=(
            Mock(instance_id="wechat:1:2", hwnd=0x1234), None, Mock()))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        drafts = []
        worker.signals.draft.connect(drafts.append)
        with patch("nuochat.worker.automation.fill_reply"), \
                patch("nuochat.worker.automation.send_filled_reply",
                      side_effect=[None, RuntimeError("输入失败")]), \
                patch("nuochat.worker.automation.clear_input") as clear, \
                patch("nuochat.worker.random.uniform", return_value=2.0), \
                patch("nuochat.worker.time.sleep"):
            worker._send(draft)
        # 没发出去的第二段已填入，失败时必须清空输入框，防止重发时拼接重复。
        clear.assert_called_once_with(0x1234)
        expected_chunks = split_reply_chunks(draft.text)
        self.assertEqual(worker.drafts[draft.request_id].next_step, 1)
        self.assertEqual(worker.drafts[draft.request_id].remaining_text, expected_chunks[1])
        self.assertEqual(drafts[-1].next_step, 1)
        self.assertEqual(drafts[-1].remaining_text, expected_chunks[1])
        self.assertEqual(drafts[-1].text, draft.text)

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
class DeliveryWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "generated-files"

    def make_worker(self, auto_send=False, **settings):
        worker = CopilotWorker()
        options = {"random_reply_delay": False, "order_source": "local"}
        options.update(settings)
        worker.config = AppConfig(auto_send=auto_send, **options)
        worker.api_key = "test-only"
        worker.llm = Mock()
        worker.delivery_root = self.root
        return worker

    def code_reply(self, lines=12):
        body = "\n".join(f"print({index})" for index in range(lines))
        return "说明如下：\n\n```python\n" + body + "\n```"

    def artifact(self, filename="demo.py", content=b"1234567"):
        path = self.root / "request-1" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return OutboundArtifact(
            path=path,
            filename=filename,
            size=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
            language="python",
        )

    def prepare_send(self, worker):
        area = Mock(x0=0, x1=300, y_top=10, y_in=100)
        worker._snapshot = Mock(return_value=(
            Mock(instance_id="wechat:1:2"), None, area,
        ))
        worker._get_ocr = Mock()
        worker._get_ocr.return_value.title.return_value = "客户甲"
        return area

    def test_generation_creates_pending_attachment_and_summary(self):
        worker = self.make_worker(file_code_lines=10)
        worker.llm.generate_with_usage.return_value = LLMResult(
            self.code_reply(), LLMUsage(100, 20, 120), "test-model",
        )
        drafts = []
        activities = []
        worker.signals.draft.connect(drafts.append)
        worker.signals.activity.connect(activities.append)

        worker._generate_reply(
            "wechat:1:2", "客户甲", "帮我看看这段代码", [MessageLine("in", "代码问题", 10)],
        )

        self.assertEqual(len(drafts), 1)
        self.assertEqual(drafts[0].text, "说明如下：")
        self.assertEqual([item.filename for item in drafts[0].artifacts], ["generated_code.py"])
        self.assertEqual(activities[0].delivery_type, "file")
        self.assertIn("generated_code.py", activities[0].artifact_summary)
        self.assertEqual(activities[0].status, "待审核")

    def test_generation_uses_recent_incoming_context_for_file_intent(self):
        worker = self.make_worker()
        worker.llm.generate_with_usage.return_value = LLMResult(
            "这是作文正文。", LLMUsage(100, 20, 120), "test-model",
        )
        drafts = []
        worker.signals.draft.connect(drafts.append)
        worker._generate_reply(
            "wechat:1:2", "客户甲", "开始",
            [
                MessageLine("in", "请生成一个500字word作文", 10),
                MessageLine("out", "历史回复", 15),
                MessageLine("in", "开始", 20),
            ],
        )

        self.assertEqual([item.filename for item in drafts[0].artifacts], ["回复.docx"])
        self.assertIn("这是作文正文。", load_document(drafts[0].artifacts[0].path).text)

    def test_delivery_failure_falls_back_to_original_text(self):
        worker = self.make_worker()
        worker.llm.generate_with_usage.return_value = LLMResult(
            "原始回复", LLMUsage(100, 20, 120), "test-model",
        )
        logs = []
        activities = []
        worker.signals.log.connect(lambda category, message: logs.append((category, message)))
        worker.signals.activity.connect(activities.append)
        with patch("nuochat.worker.build_delivery_plan", side_effect=DeliveryError("超出上限")):
            worker._generate_reply("wechat:1:2", "客户甲", "请生成代码文件", [])

        draft = next(iter(worker.drafts.values()))
        self.assertEqual(draft.text, "原始回复")
        self.assertEqual(draft.artifacts, ())
        self.assertEqual(activities[0].delivery_type, "text")
        self.assertTrue(any(category == "附件" and "已保留为文字回复" in message
                            for category, message in logs))

    def test_auto_send_files_requires_separate_opt_in(self):
        reply = self.code_reply()
        for allowed in (False, True):
            with self.subTest(allowed=allowed):
                worker = self.make_worker(auto_send=True, auto_send_files=allowed)
                worker.llm.generate_with_usage.return_value = LLMResult(
                    reply, LLMUsage(100, 20, 120), "test-model",
                )
                worker._send = Mock()
                drafts = []
                worker.signals.draft.connect(drafts.append)
                worker._generate_reply("wechat:1:2", "客户甲", "请生成代码文件", [])
                if allowed:
                    worker._send.assert_called_once()
                    self.assertEqual(drafts, [])
                else:
                    worker._send.assert_not_called()
                    self.assertEqual(len(drafts), 1)
                    self.assertTrue(drafts[0].artifacts)

    def test_disabling_auto_send_files_returns_pending_draft(self):
        worker = self.make_worker(
            auto_send=True, auto_send_files=True, random_reply_delay=True,
            random_delay_min=10, random_delay_max=10,
        )
        worker.llm.generate_with_usage.return_value = LLMResult(
            self.code_reply(), LLMUsage(100, 20, 120), "test-model",
        )
        worker._send = Mock()
        with patch("nuochat.worker.time.monotonic", return_value=100.0):
            worker._generate_reply("wechat:1:2", "客户甲", "请生成代码文件", [])
        request_id = next(iter(worker.drafts))
        self.assertEqual(len(worker.pending_sends), 1)
        drafts = []
        worker.signals.draft.connect(drafts.append)

        with patch("nuochat.worker.set_sleep_inhibition", return_value=True):
            worker._apply_config(
                replace(worker.config, auto_send_files=False), "test-only",
            )

        self.assertEqual(worker.pending_sends, [])
        self.assertEqual([draft.request_id for draft in drafts], [request_id])
        worker._send.assert_not_called()

    def test_artifact_card_matching_accepts_code_file_and_rejects_mismatch(self):
        artifact = self.artifact()
        worker = self.make_worker()
        self.assertTrue(worker._artifact_card_matches(
            MessageLine("out", "[文件] demo.py 7 B", 20), artifact,
        ))
        self.assertFalse(worker._artifact_card_matches(
            MessageLine("in", "[文件] demo.py 7 B", 20), artifact,
        ))
        self.assertTrue(worker._artifact_card_matches(
            MessageLine("out", "demo.py", 20), artifact,
        ))
        self.assertFalse(worker._artifact_card_matches(
            MessageLine("out", "请把 demo.py 发给我", 20), artifact,
        ))
        self.assertFalse(worker._artifact_card_matches(
            MessageLine("in", "demo.py", 20), artifact,
        ))
        self.assertFalse(worker._artifact_card_matches(
            MessageLine("out", "[文件] other.py 7 B", 20), artifact,
        ))
        self.assertFalse(worker._artifact_card_matches(
            MessageLine("out", "[文件] demo.py 8 KB", 20), artifact,
        ))

    def test_text_is_sent_before_artifact(self):
        worker = self.make_worker()
        artifact = self.artifact()
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲", "说明。", "客户问题",
            artifacts=(artifact,),
        )
        worker.drafts[draft.request_id] = draft
        area = self.prepare_send(worker)
        worker._send_artifact = Mock()
        with patch("nuochat.worker.automation.fill_reply") as fill, \
                patch("nuochat.worker.automation.send_filled_reply") as send, \
                patch("nuochat.worker.time.sleep"):
            sent = worker._send(draft)

        self.assertTrue(sent)
        fill.assert_called_once_with("wechat:1:2", area, "说明。")
        send.assert_called_once_with("wechat:1:2", area, expected="说明。")
        worker._send_artifact.assert_called_once_with(
            "wechat:1:2", "客户甲", area, artifact,
        )
        self.assertNotIn(draft.request_id, worker.drafts)

    def test_artifact_failure_after_text_retries_only_artifact(self):
        worker = self.make_worker()
        artifact = self.artifact()
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲", "说明。", "客户问题",
            artifacts=(artifact,),
        )
        worker.drafts[draft.request_id] = draft
        area = self.prepare_send(worker)
        worker._send_artifact = Mock(side_effect=RuntimeError("paste failed"))
        statuses = []
        worker.signals.activity_resolved.connect(
            lambda request_id, status: statuses.append(status),
        )
        with patch("nuochat.worker.automation.fill_reply") as fill, \
                patch("nuochat.worker.automation.send_filled_reply"), \
                patch("nuochat.worker.time.sleep"):
            worker._send(draft)
            pending = worker.drafts[draft.request_id]
            self.assertEqual(pending.next_step, 1)
            self.assertEqual(pending.remaining_text, "")
            self.assertEqual(statuses, ["发送失败"])
            worker._send_artifact.side_effect = None
            self.assertTrue(worker._send(pending))

        fill.assert_called_once()
        self.assertEqual(worker._send_artifact.call_count, 2)
        worker._send_artifact.assert_called_with("wechat:1:2", "客户甲", area, artifact)
        self.assertNotIn(draft.request_id, worker.drafts)

    def test_uncertain_artifact_requires_explicit_retry(self):
        worker = self.make_worker()
        artifact = self.artifact()
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲", "", "客户问题",
            artifacts=(artifact,),
        )
        worker.drafts[draft.request_id] = draft
        self.prepare_send(worker)
        worker._send_artifact = Mock(side_effect=ArtifactVerificationError("未确认"))
        statuses = []
        worker.signals.activity_resolved.connect(
            lambda request_id, status: statuses.append(status),
        )

        worker._send(draft)
        pending = worker.drafts[draft.request_id]
        self.assertEqual(pending.uncertain_step, 0)
        self.assertEqual(statuses, ["发送状态不确定"])
        self.assertFalse(worker._send(pending))
        self.assertEqual(worker._send_artifact.call_count, 1)

        worker._send_artifact.side_effect = None
        worker._command("retry", draft.request_id)
        self.assertEqual(worker._send_artifact.call_count, 2)
        self.assertNotIn(draft.request_id, worker.drafts)

    def test_verify_artifact_sent_accepts_matching_outgoing_card(self):
        worker = self.make_worker()
        artifact = self.artifact()
        area = self.prepare_send(worker)
        worker._get_ocr.return_value.messages.return_value = [
            MessageLine("out", "[文件] demo.py 7 B", 20),
        ]
        worker._verify_artifact_sent("wechat:1:2", "客户甲", artifact, area)

    def test_verify_artifact_sent_stops_when_conversation_changed(self):
        worker = self.make_worker()
        artifact = self.artifact()
        self.prepare_send(worker)
        worker._get_ocr.return_value.title.return_value = "客户乙"
        with self.assertRaisesRegex(RuntimeError, "会话已切换"):
            worker._verify_artifact_sent("wechat:1:2", "客户甲", artifact, Mock())

    def test_verify_artifact_snapshot_failure_is_uncertain_not_plain_failure(self):
        worker = self.make_worker()
        artifact = self.artifact()
        worker._snapshot = Mock(side_effect=RuntimeError("capture failed"))
        with patch("nuochat.worker.time.sleep"):
            with self.assertRaises(ArtifactVerificationError):
                worker._verify_artifact_sent("wechat:1:2", "客户甲", artifact, Mock())
        self.assertEqual(worker._snapshot.call_count, 8)

    def test_conversation_change_after_file_submission_is_uncertain(self):
        worker = self.make_worker()
        artifact = self.artifact()
        with patch("nuochat.worker.automation.send_file"), \
                patch.object(worker, "_verify_artifact_sent", side_effect=RuntimeError("会话已切换")):
            with self.assertRaisesRegex(ArtifactVerificationError, "附件已提交发送"):
                worker._send_artifact("wechat:1:2", "客户甲", Mock(), artifact)

    def test_submitted_file_is_remembered_even_when_verification_is_uncertain(self):
        worker = self.make_worker()
        artifact = self.artifact(filename="demo file.py")
        with patch("nuochat.worker.automation.send_file"), \
                patch.object(worker, "_verify_artifact_sent",
                             side_effect=ArtifactVerificationError("未确认")):
            with self.assertRaises(ArtifactVerificationError):
                worker._send_artifact("wechat:1:2", "客户甲", Mock(), artifact)
        self.assertTrue(worker._is_sent_message("客户甲", "[文件] demofile.py 7 B"))
        self.assertFalse(worker._is_sent_message("客户乙", "[文件] demofile.py 7 B"))

    def test_resending_visible_same_file_is_not_pending_filtered(self):
        worker = self.make_worker()
        artifact = self.artifact()
        memory = worker.memory.get("客户甲")
        memory.observe([MessageLine("out", "[文件] demo.py 7 B", 20)])
        with patch("nuochat.worker.automation.send_file"), \
                patch.object(worker, "_verify_artifact_sent"):
            worker._send_artifact("wechat:1:2", "客户甲", Mock(), artifact)
        self.assertFalse(memory.is_sent_file("demo.py"))

    def test_send_artifact_passes_foreground_permission(self):
        worker = self.make_worker(file_allow_foreground=True)
        artifact = self.artifact()
        with patch("nuochat.worker.automation.send_file") as send_file, \
                patch.object(worker, "_verify_artifact_sent"):
            worker._send_artifact("wechat:1:2", "客户甲", Mock(), artifact)
        send_file.assert_called_once_with(
            "wechat:1:2", ANY, artifact.path, allow_foreground=True,
        )
        self.assertTrue(worker.memory.get("客户甲").is_sent_file("demo.py"))
        self.assertFalse(worker.memory.get("客户乙").is_sent_file("demo.py"))

    def test_test_mode_records_sent_file_to_avoid_feedback_loop(self):
        worker = self.make_worker(test_mode=True)
        artifact = self.artifact()
        with patch("nuochat.worker.automation.send_file"), \
                patch.object(worker, "_verify_artifact_sent"):
            worker._send_artifact("wechat:1:2", TEST_CHAT_TITLE, Mock(), artifact)
        self.assertTrue(worker._is_test_sent("[文件] demo.py 7 B"))
        self.assertFalse(worker._is_test_sent("[文件] other.py 7 B"))

    def test_fill_is_blocked_when_only_artifact_remains(self):
        worker = self.make_worker()
        artifact = self.artifact()
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲", "说明。", "客户问题",
            artifacts=(artifact,), next_step=1,
        )
        worker.drafts[draft.request_id] = draft
        self.prepare_send(worker)
        logs = []
        worker.signals.log.connect(lambda category, message: logs.append((category, message)))
        with patch("nuochat.worker.automation.fill_reply") as fill:
            worker._command("fill", draft.request_id)
        fill.assert_not_called()
        self.assertTrue(any("仅包含附件" in message for _, message in logs))

    def test_cleanup_protects_artifacts_in_current_drafts(self):
        worker = self.make_worker(file_retention_hours=12)
        artifact = self.artifact()
        draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲", "", "客户问题",
            artifacts=(artifact,),
        )
        worker.drafts[draft.request_id] = draft
        with patch("nuochat.worker.purge_expired_artifacts", return_value=0) as purge:
            worker._cleanup_artifacts()
        purge.assert_called_once_with(self.root, 12, protected_paths=[artifact.path])


class ContentWorkerTests(unittest.TestCase):
    def make_worker(self, **settings):
        worker = CopilotWorker()
        options = {
            "understand_content": True, "fetch_links": False,
            "understand_articles": False, "understand_files": False,
            "random_reply_delay": False, "order_source": "local",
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

    def test_close_overlay_skips_keys_when_conversation_is_visible(self):
        worker = self.make_worker()
        worker._conversation_visible = Mock(return_value=True)
        with patch("nuochat.worker.automation.press_escape") as escape, \
                patch("nuochat.worker.time.sleep") as sleep:
            restored = worker._close_overlay("wechat:1:2", "客户甲")
        self.assertTrue(restored)
        worker._conversation_visible.assert_called_once_with("wechat:1:2", "客户甲")
        escape.assert_not_called()
        sleep.assert_not_called()

    def test_close_overlay_failure_does_not_send_back_navigation(self):
        worker = self.make_worker()
        worker._conversation_visible = Mock(return_value=False)
        with patch("nuochat.worker.automation.press_escape") as escape, \
                patch("nuochat.worker.automation.resolve_instance"), \
                patch("nuochat.worker.automation.u32") as user32, \
                patch("nuochat.worker.time.sleep"):
            restored = worker._close_overlay("wechat:1:2", "客户甲")
        self.assertFalse(restored)
        escape.assert_called_once_with("wechat:1:2")
        user32.SendMessageW.assert_not_called()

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
        anchor = MessageLine("out", "历史锚点", 5)
        memory.observe([anchor])
        worker._get_ocr.return_value.messages.return_value = [anchor] + lines
        worker._generate_reply = Mock()

    def test_scan_passes_content_references_to_generation(self):
        worker = self.make_worker(fetch_links=True)
        line = MessageLine("in", "https://example.com/course", 20)
        self.prepare_scan(worker, [line])
        reference = ContentReference("link", "课程", "课程正文", "https://example.com")
        worker._enrich_content = Mock(return_value=([reference], True))
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]):
            worker._scan_once()
        self.assertEqual(worker._generate_reply.call_args.kwargs, {"references": [reference]})

    def test_title_validation_is_exact_and_preserves_group_identity(self):
        worker = self.make_worker()
        self.assertTrue(worker._valid_title("张 三", "张三"))
        self.assertTrue(worker._valid_title("客户甲…", "客户甲"))
        self.assertTrue(worker._valid_title("客户甲…", "客户甲公司"))
        self.assertTrue(worker._valid_title("Gaven", "Gaven ★"))
        self.assertTrue(worker._valid_title("项目群(4)", "项目群（4）"))
        self.assertTrue(worker._valid_title("心平气和，福蕴", "心平气和,福蕴孙家(9)"))
        self.assertTrue(worker._valid_title("A B", "A B"))
        self.assertFalse(worker._valid_title("A B", "AB"))
        self.assertFalse(worker._valid_title("A.B", "AB"))
        self.assertFalse(worker._valid_title("项目.群（3）", "项目群（3）"))
        self.assertFalse(worker._valid_title("张三", "张三（备用）"))
        self.assertFalse(worker._valid_title("客户甲", "客户甲公司"))
        self.assertTrue(worker._valid_title("项目群聊", "项目群聊（3）"))
        self.assertTrue(worker._valid_title(
            "事业编+公务员+名校生+爸爸", "事业编+公务员+名校生+爸爸（6）",
        ))
        self.assertFalse(worker._valid_title("项目群…", "项目群（3）"))
        self.assertFalse(worker._valid_title("项目群（3）", "项目群（4）"))
        self.assertFalse(worker._valid_title("", "客户甲"))

    def test_confirm_current_chat_retries_transient_title_misread(self):
        """标题 OCR 偶发读空时重试，不能把一次误读当成会话已切换。"""
        worker = self.make_worker()
        worker._snapshot = Mock(return_value=(Mock(), Mock(), Mock()))
        ocr = Mock()
        ocr.title.side_effect = ["", "家教智能客服测试(7)"]
        worker._get_ocr = Mock(return_value=ocr)
        with patch("nuochat.worker.time.sleep"):
            ok, _, _, _, actual = worker._confirm_current_chat(
                "wechat:1:2", "家教智能客服测试(7)")
        self.assertTrue(ok)
        self.assertEqual(actual, "家教智能客服测试(7)")

    def test_confirm_current_chat_rejects_real_switch(self):
        """标题连续多次不符才判定会话切换。"""
        worker = self.make_worker()
        worker._snapshot = Mock(return_value=(Mock(), Mock(), Mock()))
        ocr = Mock()
        ocr.title.return_value = "另一个会话"
        worker._get_ocr = Mock(return_value=ocr)
        with patch("nuochat.worker.time.sleep"):
            ok, _, _, _, actual = worker._confirm_current_chat(
                "wechat:1:2", "家教智能客服测试(7)")
        self.assertFalse(ok)
        self.assertEqual(actual, "另一个会话")

    def test_scan_skips_generation_when_content_view_cannot_be_closed(self):
        worker = self.make_worker(understand_articles=True)
        line = MessageLine("in", "公众号文章：课程说明", 20)
        self.prepare_scan(worker, [line])
        worker._enrich_content = Mock(side_effect=[([], False), ([], True)])
        worker._conversation_visible = Mock(return_value=True)
        statuses = []
        worker.signals.status.connect(statuses.append)
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]):
            worker._scan_once()
            worker._generate_reply.assert_not_called()
            self.assertTrue(any("未回到原会话" in status for status in statuses))
            memory = worker.memory.get("客户甲")
            self.assertNotIn("客户甲", worker.message_hashes)
            self.assertNotIn(message_key(line.text), memory.seen)
            self.assertNotIn(message_key(line.text), memory.emitted)
            self.assertEqual(memory.last_keys, [message_key("历史锚点")])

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
        with patch("nuochat.worker.capture.find_unread_rows", return_value=[100]):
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


class FailoverTraceTests(unittest.TestCase):
    def make_worker(self):
        worker = CopilotWorker()
        worker.config = AppConfig(
            base_url="https://primary.invalid/v1", model="primary-model",
            backup_base_url="https://backup.invalid/v1", backup_model="backup-model",
            fallback_base_url="https://fallback.invalid/v1", fallback_model="fallback-model",
            random_reply_delay=False, order_source="local",
        )
        worker.api_keys = {
            "primary": "key-primary",
            "backup": "key-backup",
            "fallback": "key-fallback",
        }
        worker.llm = Mock()
        return worker

    def test_backup_success_is_recorded_in_trace(self):
        worker = self.make_worker()
        worker.llm.generate_with_usage.side_effect = [
            RuntimeError("primary down"),
            LLMResult("备用回复", LLMUsage(10, 2, 12), "backup-model"),
        ]
        result = worker._generate_with_failover("客户甲", [MessageLine("in", "问题", 10)])
        self.assertEqual(result.text, "备用回复")
        self.assertEqual(
            result.channel_trace, "主用：失败（RuntimeError）\n备用：成功（backup-model）",
        )

    def test_all_channels_failing_keeps_trace_on_error(self):
        worker = self.make_worker()
        worker.llm.generate_with_usage.side_effect = RuntimeError("down")
        with self.assertRaises(LLMError) as caught:
            worker._generate_with_failover("客户甲", [MessageLine("in", "问题", 10)])
        self.assertIn("主用：失败", caught.exception.channel_trace)
        self.assertIn("备用：失败", caught.exception.channel_trace)
        self.assertIn("兜底：失败", caught.exception.channel_trace)

    def test_image_rejection_falls_back_to_text_without_leaking_key(self):
        worker = self.make_worker()
        worker.config = replace(
            worker.config, backup_base_url="", fallback_base_url="",
        )
        rejected = LLMError("API 请求失败：HTTP 400")
        rejected.status_code = 400
        worker.llm.generate_with_usage.side_effect = [
            rejected,
            LLMResult("文字回复", LLMUsage(10, 2, 12), "primary-model"),
        ]
        image = ChatImage("in", 20, b"video-frame", media_type="video")
        result = worker._generate_with_failover(
            "客户甲", [MessageLine("in", "[视频]", 10)], images=[image],
        )
        self.assertEqual(result.text, "文字回复")
        self.assertEqual(worker.llm.generate_with_usage.call_args_list[0].kwargs["images"], [image])
        self.assertIsNone(worker.llm.generate_with_usage.call_args_list[1].kwargs["images"])
        self.assertIn("降级为纯文字重试", result.channel_trace)

    def test_missing_channels_are_rejected_before_trace(self):
        worker = self.make_worker()
        worker.api_keys = {}
        with self.assertRaises(LLMError):
            worker._generate_with_failover("客户甲", [MessageLine("in", "问题", 10)])
