import hashlib
import unittest
from unittest.mock import patch

from nuochat.chat import (
    TEST_CHAT_TITLE, ConversationMemory, is_group_title, is_system_chat, is_test_chat,
    match_unread_rows, message_key, normalize_title, split_reply_chunks, title_key,
)
from nuochat.models import ChatImage, MessageLine


class ChatTests(unittest.TestCase):
    def test_titles(self):
        self.assertEqual(normalize_title(" 项目群（3） "), "项目群")
        self.assertEqual(title_key(" 项目群（3） "), "项目群（3）")
        self.assertEqual(title_key("A B"), "A B")
        self.assertEqual(title_key("A B"), title_key(" A B "))
        self.assertNotEqual(title_key("A B"), title_key("AB"))
        self.assertTrue(is_group_title("项目群(12)"))
        self.assertTrue(is_system_chat("微信团队：新通知"))
        self.assertFalse(is_system_chat("客户张三"))

    def test_test_chat_title_matching_is_exact(self):
        self.assertTrue(is_test_chat(TEST_CHAT_TITLE))
        self.assertTrue(is_test_chat(" 文件传输助手 "))
        self.assertFalse(is_test_chat("文件传输助手测试"))
        self.assertFalse(is_test_chat("客户甲"))

    def test_unread_matching_can_filter_to_test_chat(self):
        rows = [(100, TEST_CHAT_TITLE), (200, "客户乙")]
        candidates = match_unread_rows(
            [100, 200], rows, "客户甲", 300, skip_system=False,
            only_title=TEST_CHAT_TITLE,
        )
        self.assertEqual([item.title for item in candidates], [TEST_CHAT_TITLE])

    def test_unread_matching_can_include_current_test_chat(self):
        rows = [(100, TEST_CHAT_TITLE)]
        self.assertEqual(
            match_unread_rows(
                [100], rows, TEST_CHAT_TITLE, 300, skip_system=False,
                only_title=TEST_CHAT_TITLE,
            ),
            [],
        )
        candidates = match_unread_rows(
            [100], rows, TEST_CHAT_TITLE, 300, skip_system=False,
            only_title=TEST_CHAT_TITLE, include_current=True,
        )
        self.assertEqual([item.title for item in candidates], [TEST_CHAT_TITLE])

    def test_unread_matching_can_include_current_customer_chat(self):
        rows = [(100, "客户甲方便的话，请发我资料")]
        self.assertEqual(
            match_unread_rows([100], rows, "客户甲", 300),
            [],
        )
        candidates = match_unread_rows(
            [100], rows, "客户甲", 300, include_current=True,
        )
        self.assertEqual([item.title for item in candidates], [rows[0][1]])

    def test_unread_matching_recovers_title_above_system_preview(self):
        rows = [(289.0, "心平气和，福蕴孙家"), (309.0, "你撤回了一条消息")]
        candidates = match_unread_rows([300], rows, "Gaven", 300)
        self.assertEqual([(c.y, c.title) for c in candidates],
                         [(289, "心平气和，福蕴孙家")])

    def test_unread_matching_ignores_lone_recalled_message_preview(self):
        rows = [(309.0, "你撤回了一条消息")]
        self.assertEqual(match_unread_rows([300], rows, "Gaven", 300), [])

    def test_unread_matching_recovers_news_title_above_summary(self):
        rows = [(290.0, "腾讯新闻"), (310.0, "若没意外，2027年开始，金价、房价。物")]
        candidates = match_unread_rows([300], rows, "Gaven", 300, skip_system=False)
        self.assertEqual([(c.y, c.title) for c in candidates], [(290, "腾讯新闻")])

    def test_unread_matching_skips_preview_with_colon_above_title(self):
        rows = [(312, "Tiger：[视频号]刘益宁3191的动态"), (354, "Gaven")]
        candidates = match_unread_rows([353], rows, "心平气和,福蕴孙家(9)", 300)
        self.assertEqual([(c.y, c.title) for c in candidates], [(354, "Gaven")])

    def test_unread_matching_skips_badge_digit_near_title(self):
        rows = [(99, "3"), (112, "Gaven：[链接]美股要通宵了"), (130, "Gaven")]
        candidates = match_unread_rows([105], rows, "心平气和,福蕴孙家(9)", 300)
        self.assertEqual([(c.y, c.title) for c in candidates], [(130, "Gaven")])

    def test_unread_matching_treats_suffixless_list_group_as_current_chat(self):
        rows = [(100, "事业编+公务员+名校生+爸爸")]
        self.assertEqual(
            match_unread_rows([100], rows, "事业编+公务员+名校生+爸爸（6）", 300),
            [],
        )
        candidates = match_unread_rows(
            [100], rows, "事业编+公务员+名校生+爸爸（6）", 300,
            include_current=True,
        )
        self.assertEqual(
            [item.title for item in candidates], ["事业编+公务员+名校生+爸爸"],
        )

    def test_unread_matching_finds_test_chat_from_similarly_named_current_chat(self):
        rows = [(100, TEST_CHAT_TITLE), (200, "文件传输助手测试")]
        candidates = match_unread_rows(
            [100], rows, "文件传输助手测试", 300,
            skip_system=False, only_title=TEST_CHAT_TITLE,
        )
        self.assertEqual([item.title for item in candidates], [TEST_CHAT_TITLE])

    def test_unread_matching_ignores_chinese_badge_and_split_timestamp(self):
        rows = [
            (157, "一"),
            (162, TEST_CHAT_TITLE),
            (168, "昨天 13:54"),
            (203, "https://example.com/ 请读..."),
        ]
        candidates = match_unread_rows(
            [163], rows, "心平气和，福蕴孙家(9)", 537,
            skip_system=False, only_title=TEST_CHAT_TITLE,
        )
        self.assertEqual([item.title for item in candidates], [TEST_CHAT_TITLE])

    def test_unread_matching_fails_closed(self):
        rows = [(200, "客户甲"), (205, "10:24"), (400, "微信团队"),
                (500, "项目群（4）"), (600, "在吗")]
        current = "客户甲"
        candidates = match_unread_rows([204, 404, 504, 600], rows, current, 300)
        self.assertEqual([item.title for item in candidates], ["项目群（4）", "在吗"])
        self.assertEqual(match_unread_rows([700], [], "", 300), [])

    def test_unread_matching_ignores_preview_but_accepts_timestamped_title(self):
        rows = [(200, "客户甲昨天21:12"), (205, "10:24"), (400, "微信团队"),
                (500, "项目群（4）"), (600, "昨天10:26")]
        candidates = match_unread_rows([204, 600], rows, "", 300)
        self.assertEqual([item.title for item in candidates], ["客户甲"])

    def test_unread_matching_ignores_badge_count(self):
        rows = [(200, "1"), (205, "客户甲今天10:24")]
        candidates = match_unread_rows([204], rows, "", 300)
        self.assertEqual([item.title for item in candidates], ["客户甲"])

    def test_unread_matching_strips_leading_badge_count_merged_with_title(self):
        rows = [(200, "1 Gaven"), (205, "最新消息预览")]
        candidates = match_unread_rows([204], rows, "", 300)
        self.assertEqual([item.title for item in candidates], ["Gaven"])

    def test_unread_matching_deduplicates_same_badge_row(self):
        rows = [(200, "deep breath08:14"), (205, "最新消息预览")]
        candidates = match_unread_rows([204, 214], rows, "", 300)
        self.assertEqual([item.title for item in candidates], ["deep breath"])
        self.assertEqual(match_unread_rows([204], rows, "deep breath", 300), [])
        self.assertEqual(
            [item.title for item in match_unread_rows([204], rows, "deepbreath", 300)],
            ["deep breath"],
        )

    def test_unread_matching_preserves_group_numbers_and_strips_badge_count(self):
        rows = [
            (200, "项目群（3）"),
            (400, "项目群（4）99+昨天17:27"),
            (405, "最新消息预览"),
        ]
        candidates = match_unread_rows([204, 404], rows, "项目群（3）", 300)
        self.assertEqual([item.title for item in candidates], ["项目群（4）"])

    def test_unread_matching_does_not_suppress_similarly_named_chat(self):
        rows = [(200, "张三（备用）")]
        candidates = match_unread_rows([204], rows, "张三", 300)
        self.assertEqual([item.title for item in candidates], ["张三（备用）"])

    def test_unread_matching_does_not_treat_preview_as_system_title(self):
        rows = [(200, "项目群（4）"), (205, "公众号文章预览")]
        candidates = match_unread_rows([204], rows, "", 300)
        self.assertEqual([item.title for item in candidates], ["项目群（4）"])

    def test_split_reply_chunks_preserves_natural_sentences(self):
        self.assertEqual(
            split_reply_chunks("你好！很高兴认识你。\n请问有什么可以帮你？"),
            ["你好！很高兴认识你。\n请问有什么可以帮你？"],
        )
        self.assertEqual(
            split_reply_chunks("Hello! How can I help? I am here."),
            ["Hello! How can I help? I am here."],
        )
        self.assertEqual(
            split_reply_chunks("版本号是3.14，明天见。好的"),
            ["版本号是3.14，明天见。好的"],
        )

    def test_long_reply_groups_complete_sentences_instead_of_one_sentence_per_message(self):
        # 正常聊天按语义切成短气泡，不再把多句话攒成 180 字的大段。
        first = "第一项说明：" + "甲" * 24 + "。"
        second = "第二项说明：" + "乙" * 24 + "。"
        text = first + second
        chunks = split_reply_chunks(text)
        self.assertEqual(len(chunks), 2)
        self.assertEqual("".join(chunks), text)  # 不丢字
        self.assertTrue(all(len(chunk) <= 60 for chunk in chunks))

    def test_long_sentence_split_keeps_break_punctuation_on_previous_chunk(self):
        first = "甲" * 40 + "，"
        second = "乙" * 10 + "。"
        chunks = split_reply_chunks(first + second)
        self.assertEqual(chunks, [first, second])
        self.assertTrue(chunks[0].endswith("，"))
        self.assertFalse(chunks[1].startswith("，"))

    def test_decimal_and_abbreviation_are_not_sentence_boundaries(self):
        text = "Mr. Smith knows version 3.14. He will come."
        self.assertEqual(
            split_reply_chunks(text, max_chars=40, target_chars=20),
            ["Mr. Smith knows version 3.14.", "He will come."],
        )

    def test_code_and_urls_remain_intact_inside_chunks(self):
        code = "```python\nprint(\"你好！\")\nprint(\"世界！\")\n```"
        url = "https://example.com/a?x=1"
        reply = "说明" * 60 + "。" + code + "请看" + url + "。"
        chunks = split_reply_chunks(reply)
        self.assertTrue(any(code in chunk for chunk in chunks))
        self.assertTrue(any(url in chunk for chunk in chunks))

    def test_chat_reply_splits_into_short_natural_bubbles(self):
        """像截图里那种 150 字长回复，要切成多条短气泡，不能一大段发出去。"""
        reply = (
            "@李晨 Eugene 小曜在～初中数学单我先帮您登记匹配，但发群前需要您先发文字简历和接单偏好哦。"
            "目前看到【南山区前海雷圳初二数学】周末1次2h、260/次，要求熟悉深圳中考且有经验，您看是否接受。"
            "简历里麻烦补充：可接地区、年级科目、空闲时间、期待薪资、学校/身份。"
            "收到后我先核对，再转对应客服确认是否安排～"
        )
        chunks = split_reply_chunks(reply)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(len(chunk) <= 60 for chunk in chunks))
        self.assertEqual("".join(chunks).replace(" ", ""), reply.replace(" ", ""))

    def test_no_spaces_inserted_between_chinese_chunks(self):
        chunks = split_reply_chunks("你好呀，今天天气不错，我们出去走走吧，你看怎么样呢？")
        self.assertEqual("".join(chunks), "你好呀，今天天气不错，我们出去走走吧，你看怎么样呢？")
        self.assertFalse(any(" " in chunk for chunk in chunks))

    def test_order_block_kept_whole_not_split(self):
        """家教单原文整块发送，不被气泡切分打断。"""
        order = (
            "好的，这边有一份合适的单子，给您看下：\n"
            "【H深圳市南山前海雷圳初二数学】\n"
            "【学生】男孩，数学57分左右\n"
            "【次数】周末1次，2h/次\n"
            "【薪酬】260/次\n"
            "【要求】男女不限，有家教经验\n"
            "您看这个可以接吗？方便的话发下简历～"
        )
        chunks = split_reply_chunks(order)
        block = "\n".join(order.splitlines()[1:6])
        self.assertTrue(any(block in chunk for chunk in chunks))
        self.assertEqual(sum(1 for c in chunks if "【薪酬】" in c), 1)

    def test_short_acknowledgement_does_not_become_a_separate_message(self):
        # 极短尾句（如「好嘞」）并回上一条，不单独占一个气泡。
        first = "甲" * 30 + "。"
        second = "乙" * 20 + "。"
        chunks = split_reply_chunks(first + second + "好嘞")
        self.assertLess(len(chunks), 3)
        self.assertTrue(any("好嘞" in chunk for chunk in chunks))

    def test_unicode_emojis_become_wechat_codes(self):
        from nuochat.chat import normalize_wechat_emojis
        text = "今天有2份符合的单，原文发您：😊🙏"
        result = normalize_wechat_emojis(text)
        self.assertEqual(result, "今天有2份符合的单，原文发您：[愉快][抱拳]")
        self.assertNotIn("😊", result)
        # 已经是微信表情码的不要重复处理
        self.assertEqual(normalize_wechat_emojis("好的 [玫瑰]"), "好的 [玫瑰]")

    def test_memory_baseline_and_new_messages(self):
        memory = ConversationMemory()
        lines = [MessageLine("in", "历史消息", 10), MessageLine("out", "历史回复", 20)]
        self.assertEqual(memory.observe(lines), [])
        self.assertEqual(memory.observe(lines), [])
        fresh = memory.observe(lines + [MessageLine("in", "新消息", 30)])
        self.assertEqual([line.text for line in fresh], ["新消息"])
        self.assertEqual(memory.observe(lines + [MessageLine("in", "新消息", 30)]), [])

    def test_memory_preview_does_not_consume_new_messages(self):
        memory = ConversationMemory()
        history = MessageLine("in", "历史消息", 5)
        memory.observe([history])
        line = MessageLine("in", "新消息", 20)
        duplicate = MessageLine("in", "新消息", 30)
        self.assertEqual(memory.preview([history, line, duplicate]), [line])
        self.assertEqual(memory.seen, {message_key("历史消息")})
        self.assertEqual(memory.emitted, set())
        self.assertEqual(memory.last_keys, [message_key("历史消息")])
        self.assertEqual(memory.observe([history, line, duplicate]), [line])
        self.assertEqual(memory.preview([history, line, duplicate]), [])

    def test_image_preview_does_not_consume_new_images(self):
        memory = ConversationMemory()
        history = ChatImage("in", 5, b"old-image")
        memory.observe_images([history])
        image = ChatImage("in", 20, b"new-image")
        duplicate = ChatImage("in", 30, b"new-image")
        self.assertEqual(memory.preview_images([history, image, duplicate]), [image])
        self.assertEqual(
            memory.image_seen, {hashlib.sha1(b"old-image").hexdigest()})
        self.assertEqual(memory.image_emitted, set())
        self.assertEqual(memory.observe_images([history, image, duplicate]), [image])
        self.assertEqual(memory.preview_images([history, image, duplicate]), [])

    def test_memory_detects_new_message_pinned_to_same_bottom_position(self):
        memory = ConversationMemory()
        first = MessageLine("in", "第一条测试", 700)
        memory.observe([first], allow_latest=True)
        # 机器人回复贴底显示后，旧消息整体上移
        memory.observe([MessageLine("in", "第一条测试", 640),
                        MessageLine("out", "收到啦～", 700)])
        fresh = memory.preview([MessageLine("in", "第一条测试", 640),
                                MessageLine("out", "收到啦～", 700),
                                MessageLine("in", "第二条测试", 700)])
        self.assertEqual([line.text for line in fresh], ["第二条测试"])

    def test_memory_detects_new_message_after_long_reply(self):
        memory = ConversationMemory()
        memory.observe([MessageLine("in", "第一条测试", 700)], allow_latest=True)
        memory.observe([MessageLine("in", "第一条测试", 600),
                        MessageLine("out", "这是一条很长的回复，会换行显示，占用了不少高度。", 700)])
        fresh = memory.preview([MessageLine("in", "第一条测试", 600),
                                MessageLine("out", "这是一条很长的回复，会换行显示，占用了不少高度。", 700),
                                MessageLine("in", "第二条测试", 710)])
        self.assertEqual([line.text for line in fresh], ["第二条测试"])

    def test_memory_detects_consecutive_identical_incoming_messages(self):
        memory = ConversationMemory()
        first = MessageLine("in", "重复消息", 20)
        memory.observe([first])
        repeated = MessageLine("in", "重复消息", 30)
        self.assertEqual(memory.preview([first, repeated]), [repeated])
        self.assertEqual(memory.observe([first, repeated]), [repeated])
        self.assertEqual(memory.preview([first, repeated]), [])

    def test_memory_keeps_same_text_from_different_group_senders(self):
        memory = ConversationMemory()
        first = MessageLine("in", "好的", 20, sender="张三")
        memory.observe([first])
        second = MessageLine("in", "好的", 30, sender="李四")
        duplicate = MessageLine("in", "好的", 40, sender="李四")
        self.assertEqual(memory.preview([first, second, duplicate]), [second])
        self.assertEqual(memory.observe([first, second, duplicate]), [second])
        self.assertEqual(memory.preview([first, second, duplicate]), [])

    def test_image_memory_detects_consecutive_identical_incoming_images(self):
        memory = ConversationMemory()
        first = ChatImage("in", 20, b"same-image")
        memory.observe_images([first])
        repeated = ChatImage("in", 30, b"same-image")
        self.assertEqual(memory.preview_images([first, repeated]), [repeated])
        self.assertEqual(memory.observe_images([first, repeated]), [repeated])
        self.assertEqual(memory.preview_images([first, repeated]), [])

    def test_sent_text_matching_rejects_amount_correction(self):
        memory = ConversationMemory()
        memory.remember_sent_text("订单金额为100元，请确认")
        self.assertTrue(memory.is_sent_text("订单金额为100元，请确认"))
        self.assertFalse(memory.is_sent_text("订单金额为80元，请确认"))

    def test_sent_text_matching_accepts_complete_reordered_fragments(self):
        memory = ConversationMemory()
        memory.remember_sent_text("第一段完整说明。第二段完整说明。")
        self.assertTrue(memory.is_sent_text("第二段完整说明。 第一段完整说明。"))
        self.assertFalse(memory.is_sent_text("第二段完整说明。 第一段不同内容。"))

    def test_memory_detects_repeated_message_after_older_line_scrolls_off(self):
        memory = ConversationMemory()
        first = MessageLine("in", "甲", 10)
        repeated = MessageLine("in", "A", 20)
        memory.observe([first, repeated])
        fresh = memory.preview([repeated, MessageLine("in", "A", 30)])
        self.assertEqual([line.text for line in fresh], ["A"])

    def test_memory_without_anchor_does_not_treat_unseen_history_as_new(self):
        memory = ConversationMemory()
        baseline = MessageLine("in", "已见消息", 10)
        memory.observe([baseline])
        unseen_history = MessageLine("in", "未见过的历史消息", 20)
        self.assertEqual(memory.preview([unseen_history]), [])
        self.assertEqual(memory.observe([unseen_history]), [])
        self.assertEqual(memory.last_keys, [message_key("已见消息")])

    def test_image_memory_without_anchor_does_not_treat_unseen_history_as_new(self):
        memory = ConversationMemory()
        baseline = ChatImage("in", 10, b"seen-image")
        memory.observe_images([baseline])
        unseen_history = ChatImage("in", 20, b"unseen-old-image")
        self.assertEqual(memory.preview_images([unseen_history]), [])
        self.assertEqual(memory.observe_images([unseen_history]), [])
        self.assertEqual(
            memory.last_image_keys, [hashlib.sha1(b"seen-image").hexdigest()])

    def test_sent_text_match_expires_and_acknowledgement_releases_it(self):
        memory = ConversationMemory()
        with patch("nuochat.chat.time.monotonic", return_value=100.0):
            memory.remember_sent_text("建议回复")
            self.assertTrue(memory.is_sent_text("建议回复"))
        memory.acknowledge_sent_texts(["建议回复"])
        self.assertFalse(memory.is_sent_text("建议回复"))
        with patch("nuochat.chat.time.monotonic", return_value=200.0):
            memory.remember_sent_text("另一条回复")
            self.assertTrue(memory.is_sent_text("另一条回复"))
        with patch("nuochat.chat.time.monotonic", return_value=261.0):
            self.assertFalse(memory.is_sent_text("另一条回复"))

    def test_previously_visible_same_reply_is_not_pending_filtered(self):
        memory = ConversationMemory()
        memory.observe([MessageLine("out", "建议回复", 20)])
        memory.remember_sent_text("建议回复")
        self.assertFalse(memory.is_sent_text("建议回复"))

    def test_sent_file_match_expires_and_acknowledgement_releases_it(self):
        memory = ConversationMemory()
        with patch("nuochat.chat.time.monotonic", return_value=100.0):
            memory.remember_sent_file("demo.py")
            self.assertTrue(memory.is_sent_file("demo.py"))
        memory.acknowledge_sent_files(["demo.py"])
        self.assertFalse(memory.is_sent_file("demo.py"))
        with patch("nuochat.chat.time.monotonic", return_value=200.0):
            memory.remember_sent_file("demo.py")
            self.assertTrue(memory.is_sent_file("demo.py"))
        with patch("nuochat.chat.time.monotonic", return_value=261.0):
            self.assertFalse(memory.is_sent_file("demo.py"))

    def test_memory_unread_emits_latest_once(self):
        memory = ConversationMemory()
        lines = [MessageLine("in", "第一条", 10), MessageLine("in", "最新一条", 20)]
        self.assertEqual([line.text for line in memory.observe(lines, True)], ["最新一条"])
        self.assertEqual(memory.observe(lines, True), [])
        self.assertEqual(message_key("你好 世界"), message_key("你好世界"))

    def test_image_memory_baseline_and_new_image(self):
        memory = ConversationMemory()
        first = ChatImage("in", 10, b"first-image")
        second = ChatImage("in", 20, b"second-image")
        self.assertEqual(memory.observe_images([first]), [])
        self.assertEqual(memory.observe_images([first, second]), [second])
        self.assertEqual(memory.observe_images([first, second]), [])

    def test_image_memory_unread_emits_latest_once(self):
        memory = ConversationMemory()
        first = ChatImage("in", 10, b"first-image")
        second = ChatImage("in", 20, b"second-image")
        self.assertEqual(memory.observe_images([first, second], True), [second])
        self.assertEqual(memory.observe_images([first, second], True), [])


if __name__ == "__main__":
    unittest.main()
