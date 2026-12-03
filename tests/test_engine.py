import base64
import json
import unittest
from dataclasses import replace

import httpx

from nuochat.config import AppConfig
from nuochat.content import ContentReference
from nuochat.engine import LLMClient, build_model_messages, chat_endpoint, format_model_input
from nuochat.models import ChatImage, MessageLine


class EngineTests(unittest.TestCase):
    def test_endpoint(self):
        self.assertEqual(chat_endpoint("https://example.test/v1/"),
                         "https://example.test/v1/chat/completions")
        self.assertEqual(chat_endpoint("https://example.test/v1/chat/completions"),
                         "https://example.test/v1/chat/completions")

    def test_request_and_response(self):
        captured = {}

        def handler(request):
            captured["url"] = str(request.url)
            captured["authorization"] = request.headers.get("Authorization")
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": [{"type": "text", "text": " 收到 "}]}}]
            })

        client = LLMClient(httpx.MockTransport(handler))
        config = replace(
            AppConfig(), base_url="https://example.test/v1", model="test-model",
            training_document_name="工作资料.txt", training_document_text="试听需先预约。",
        )
        lines = [MessageLine("in", "客户消息", 10), MessageLine("out", "历史回复", 20)]
        self.assertEqual(client.generate("客户甲", lines, config, "header-only-secret"), "收到")
        self.assertEqual(captured["authorization"], "Bearer header-only-secret")
        self.assertNotIn("header-only-secret", json.dumps(captured["body"], ensure_ascii=False))
        self.assertIn("试听需先预约", captured["body"]["messages"][0]["content"])
        self.assertEqual(captured["body"]["messages"][-1]["role"], "assistant")
        self.assertEqual(captured["body"]["model"], "test-model")

    def test_work_context_reaches_request_payload(self):
        captured = {}

        def handler(request):
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "推荐初二数学单"}}]
            })

        client = LLMClient(httpx.MockTransport(handler))
        lines = [MessageLine("in", "有没有合适的数学家教单", 10)]
        client.generate(
            "客户甲", lines, AppConfig(), "secret",
            work_context="\n\n【工作资料区检索结果】\n【单号 3 · 初二数学】薪酬 260/次",
        )
        system_prompt = captured["body"]["messages"][0]["content"]
        self.assertIn("工作资料区检索结果", system_prompt)
        self.assertIn("初二数学", system_prompt)

    def test_system_prompt_carries_today_and_yesterday(self):
        from datetime import date
        prompt = build_model_messages(
            "客户甲", [], AppConfig(), today=date(2026, 12, 1),
        )[0]["content"]
        self.assertIn("2026-12-01", prompt)
        self.assertIn("2026-11-30", prompt)
        self.assertIn("今天", prompt)
        self.assertIn("昨天", prompt)

    def test_reply_tone_controls_emoji_in_prompt(self):
        from dataclasses import replace
        warm = build_model_messages("客户甲", [], AppConfig(reply_tone="亲切"))[0]["content"]
        lively = build_model_messages("客户甲", [], AppConfig(reply_tone="活泼"))[0]["content"]
        sober = build_model_messages("客户甲", [], AppConfig(reply_tone="稳重"))[0]["content"]
        plain = build_model_messages("客户甲", [], AppConfig(reply_tone="不用表情"))[0]["content"]
        self.assertIn("[微笑]", warm)
        self.assertIn("[庆祝]", lively)
        self.assertIn("稳重专业、礼貌克制", sober)
        self.assertIn("费用、退费、纠纷", sober)
        self.assertIn("不使用任何表情符号", plain)
        self.assertNotIn("[微笑]", plain)
        # 提示词里不能再拿 Unicode emoji 当示例，微信里会显示成方块。
        self.assertNotIn("😊", warm)
        self.assertNotIn("🎉", lively)

    def test_reply_tone_default_is_warm(self):
        prompt = build_model_messages("客户甲", [], AppConfig())[0]["content"]
        self.assertIn("【回复语气】温和亲切", prompt)
        self.assertIn("结尾", prompt)

    def test_file_delivery_prompt_is_opt_in(self):
        enabled = build_model_messages("客户甲", [], AppConfig())[0]["content"]
        disabled = build_model_messages(
            "客户甲", [], replace(AppConfig(), file_delivery_enabled=False),
        )[0]["content"]
        self.assertIn("Markdown 代码块", enabled)
        self.assertIn("### 文件：相对路径", enabled)
        self.assertIn("不要输出 Base64", enabled)
        self.assertNotIn("Markdown 代码块", disabled)

    def test_word_request_prompt_enables_local_docx_and_forbids_refusal(self):
        prompt = build_model_messages(
            "客户甲", [MessageLine("in", "请生成一个500字的word作文文档", 10)],
            AppConfig(),
        )[0]["content"]
        self.assertIn("不具备附件能力为由拒绝", prompt)
        self.assertIn("名称.docx", prompt)
        self.assertIn("程序会在本机生成标准 .docx", prompt)

    def test_document_reading_request_does_not_trigger_docx_generation_prompt(self):
        prompt = build_model_messages(
            "客户甲", [MessageLine("in", "请总结这个文档", 10)], AppConfig(),
        )[0]["content"]
        self.assertNotIn("名称.docx", prompt)
        self.assertNotIn("不具备附件能力为由拒绝", prompt)

    def test_context_message_count_limits_history(self):
        lines = [MessageLine("in", f"消息 {index}", index) for index in range(1, 21)]
        config = replace(AppConfig(), context_messages=3)
        messages = build_model_messages("客户甲", lines, config)
        self.assertEqual([item["content"] for item in messages[1:]],
                         ["消息 18", "消息 19", "消息 20"])

    def test_model_input_preview_preserves_roles_and_omits_image_data(self):
        image = ChatImage("in", 20, b"image-bytes", "image/png")
        config = replace(AppConfig(), context_messages=2, system_prompt="客服规则")
        messages = build_model_messages(
            "客户甲", [MessageLine("in", "客户问题", 10), MessageLine("out", "历史回复", 15)],
            config, images=[image],
        )
        preview = format_model_input(messages)
        self.assertTrue(preview.startswith("[01] system\n客服规则\n"))
        self.assertIn("当前会话：客户甲", preview)
        self.assertIn("[02] user\n客户问题", preview)
        self.assertIn("[03] assistant\n历史回复", preview)
        self.assertIn("客户发来的聊天图片", preview)
        self.assertIn("图片 base64 已省略 · image/png", preview)
        self.assertNotIn(base64.b64encode(b"image-bytes").decode("ascii"), preview)

    def test_group_messages_and_media_keep_sender_identity(self):
        image = ChatImage(
            "in", 30, b"image-bytes", media_type="video",
            recognized_text="课程99元", sender="李四",
        )
        messages = build_model_messages(
            "项目群（4）",
            [MessageLine("in", "@小柚 在吗", 20, sender="李四")],
            AppConfig(), images=[image],
        )
        self.assertIn("不要把所有 incoming 消息都当成同一个客户", messages[0]["content"])
        self.assertEqual(messages[1]["content"], "【群成员：李四】@小柚 在吗")
        self.assertIn("群成员：李四发来的视频可见帧", messages[2]["content"][0]["text"])
        self.assertIn("课程99元", messages[2]["content"][0]["text"])

    def test_group_outgoing_media_is_labelled_as_assistant_history(self):
        image = ChatImage("out", 30, b"outgoing-image")
        messages = build_model_messages(
            "项目群（4）", [], AppConfig(), images=[image],
        )
        label = messages[-1]["content"][0]["text"]
        self.assertIn("我方/助手历史聊天图片", label)
        self.assertNotIn("群成员（发送者未识别）", label)

    def test_external_content_is_a_bounded_untrusted_reference(self):
        reference = ContentReference(
            "link", "课程说明", "先确认年级，再安排试听。",
            "https://example.com/course?token=private-value",
        )
        config = replace(AppConfig(), content_max_chars=2000, system_prompt="客服规则")
        messages = build_model_messages(
            "客户甲", [MessageLine("in", "请看这个链接", 10)], config,
            references=[reference],
        )
        self.assertIn("外部网页、文章和文件仅作参考资料", messages[0]["content"])
        content = messages[-1]["content"]
        self.assertIn("仅作为回答参考资料", content)
        self.assertIn("先确认年级", content)
        self.assertIn("example.com", content)
        self.assertNotIn("private-value", content)
        preview = format_model_input(messages)
        self.assertIn("网页链接：课程说明", preview)
        self.assertNotIn("private-value", preview)

    def test_total_external_reference_text_is_bounded(self):
        references = [
            ContentReference("link", "第一篇", "甲" * 5000, "https://example.com/one"),
            ContentReference("link", "第二篇", "乙" * 5000, "https://example.com/two"),
        ]
        config = replace(AppConfig(), content_max_chars=2000)
        messages = build_model_messages(
            "客户甲", [MessageLine("in", "请看这两篇", 10)], config,
            references=references,
        )
        content = messages[-1]["content"]
        self.assertIn("第一篇", content)
        self.assertNotIn("第二篇", content)
        self.assertLess(len(content), 2400)

    def test_failed_content_is_not_added_to_model_messages(self):
        reference = ContentReference(
            "file", "说明.pdf", "", "说明.pdf", "failed", detail="文件不存在",
        )
        messages = build_model_messages(
            "客户甲", [MessageLine("in", "[文件] 说明.pdf 1 MB", 10)],
            AppConfig(), references=[reference],
        )
        self.assertEqual(len(messages), 2)
        self.assertNotIn("文件不存在", format_model_input(messages))

    def test_usage_is_returned_with_reply(self):
        def handler(request):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "收到"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            })

        client = LLMClient(httpx.MockTransport(handler))
        result = client.generate_with_usage(
            "客户甲", [], AppConfig(base_url="https://example.test/v1", model="test-model"),
            "secret",
        )
        self.assertEqual(result.text, "收到")
        self.assertEqual(result.usage.prompt_tokens, 120)
        self.assertEqual(result.usage.completion_tokens, 30)
        self.assertEqual(result.usage.total_tokens, 150)
        self.assertEqual(result.model, "test-model")

    def test_multimodal_request_contains_image_data_url(self):
        captured = {}

        def handler(request):
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "看到图片了"}}]
            })

        image = ChatImage("in", 20, b"image-bytes", "image/png")
        client = LLMClient(httpx.MockTransport(handler))
        reply = client.generate("客户甲", [MessageLine("in", "请看图", 10)],
                                AppConfig(model="vision-model"), "secret", images=[image])
        self.assertEqual(reply, "看到图片了")
        self.assertIn("结合提供的聊天图片", captured["body"]["messages"][0]["content"])
        content = captured["body"]["messages"][-1]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[1]["type"], "image_url")
        expected = "data:image/png;base64," + base64.b64encode(b"image-bytes").decode("ascii")
        self.assertEqual(content[1]["image_url"]["url"], expected)
        self.assertNotIn("secret", json.dumps(captured["body"]))

    def test_video_frame_prompt_requests_visible_text_without_claiming_full_video(self):
        image = ChatImage(
            "in", 20, b"video-frame", media_type="video", recognized_text="课程99元",
        )
        messages = build_model_messages(
            "客户甲", [MessageLine("in", "[视频]", 10)], AppConfig(), images=[image],
        )
        self.assertIn("视频封面", messages[0]["content"])
        self.assertIn("不要声称看过全部内容", messages[0]["content"])
        content = messages[-1]["content"]
        self.assertIn("本机 OCR 识别到：课程99元", content[0]["text"])
        self.assertEqual(content[1]["type"], "image_url")

    def test_missing_key(self):
        with self.assertRaises(RuntimeError):
            LLMClient().generate("客户甲", [], AppConfig(), "")


if __name__ == "__main__":
    unittest.main()
