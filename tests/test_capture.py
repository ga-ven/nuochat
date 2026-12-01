import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from nuochat import automation
from nuochat.capture import (
    _PER_MONITOR_AWARE_V2, _rgb_frame, find_unread_rows, is_selected_row,
    locate_chat_area, per_monitor_dpi, wait_for_changed_frame, wait_for_frame,
)
from nuochat.models import ChatArea, MessageLine, WeChatInstance
from nuochat.ocr import WeChatOCR


class CaptureTests(unittest.TestCase):
    def test_wgc_frame_keeps_physical_resolution_and_rgb_order(self):
        bgr = np.array([[[10, 20, 30, 255], [40, 50, 60, 255]]], dtype=np.uint8)
        rgb = _rgb_frame(bgr)
        self.assertEqual(rgb.shape, (1, 2, 3))
        self.assertEqual(rgb[0, 0].tolist(), [30, 20, 10])
        self.assertEqual(rgb[0, 1].tolist(), [60, 50, 40])

    def test_instance_identity(self):
        first = WeChatInstance(1, 100, 200, 1000, 700)
        second = WeChatInstance(2, 100, 201, 1000, 700)
        self.assertNotEqual(first.instance_id, second.instance_id)
        self.assertEqual(first.instance_id, "wechat:100:200")

    def test_unread_components(self):
        frame = np.full((700, 1000, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (260, 220), 9, (240, 45, 50), -1)
        cv2.circle(frame, (260, 460), 9, (240, 45, 50), -1)
        cv2.circle(frame, (90, 460), 7, (240, 45, 50), -1)
        cv2.circle(frame, (600, 220), 30, (240, 45, 50), -1)
        rows = find_unread_rows(frame, 300)
        self.assertEqual(len(rows), 2)
        self.assertTrue(any(abs(row - 220) <= 2 for row in rows))
        self.assertTrue(any(abs(row - 460) <= 2 for row in rows))

    def test_unread_numbered_group_badge_on_avatar(self):
        frame = np.full((700, 1000, 3), 30, dtype=np.uint8)
        cv2.rectangle(frame, (75, 190), (120, 235), (70, 90, 110), -1)
        cv2.circle(frame, (92, 224), 5, (240, 45, 50), -1)
        cv2.circle(frame, (112, 204), 8, (240, 45, 50), -1)
        cv2.putText(frame, "1", (110, 208), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, (175, 204), 5, (240, 45, 50), -1)
        rows = find_unread_rows(frame, 300)
        self.assertEqual(len(rows), 1)
        self.assertTrue(abs(rows[0] - 204) <= 2)

    def test_unread_numbered_group_badge_scales_with_dpi(self):
        frame = np.full((647, 894, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (204, 551), 11, (240, 45, 50), -1)
        cv2.putText(frame, "1", (201, 557), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        self.assertTrue(any(abs(row - 551) <= 2 for row in find_unread_rows(frame, 537)))

    def test_unread_ignores_red_title_decoration(self):
        frame = np.full((700, 1000, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (175, 220), 6, (240, 45, 50), -1)
        self.assertEqual(find_unread_rows(frame, 294), [])

    def test_unread_components_at_narrow_window_scale(self):
        frame = np.full((647, 894, 3), 250, dtype=np.uint8)
        cv2.rectangle(frame, (500, 271), (514, 285), (240, 45, 50), -1)
        cv2.rectangle(frame, (148, 551), (189, 563), (240, 45, 50), -1)
        rows = find_unread_rows(frame, 537)
        self.assertIn(278, rows)
        self.assertNotIn(557, rows)

    def test_unread_muted_group_gray_dot_in_light_theme(self):
        frame = np.full((647, 894, 3), 250, dtype=np.uint8)
        cv2.circle(frame, (500, 551), 6, (170, 170, 170), -1)
        self.assertTrue(any(abs(row - 551) <= 2 for row in find_unread_rows(frame, 537)))

    def test_unread_muted_group_gray_dot_in_dark_theme(self):
        frame = np.full((647, 894, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (500, 551), 6, (180, 180, 180), -1)
        self.assertTrue(any(abs(row - 551) <= 2 for row in find_unread_rows(frame, 537)))

    def test_unread_ignores_gray_avatar_detail_beside_real_muted_badge(self):
        frame = np.full((647, 894, 3), 250, dtype=np.uint8)
        cv2.circle(frame, (170, 500), 6, (170, 170, 170), -1)
        cv2.circle(frame, (500, 551), 6, (170, 170, 170), -1)
        rows = find_unread_rows(frame, 537)
        self.assertFalse(any(abs(row - 500) <= 2 for row in rows))
        self.assertTrue(any(abs(row - 551) <= 2 for row in rows))

    def test_unread_ignores_non_circular_gray_avatar_detail(self):
        frame = np.full((647, 894, 3), 250, dtype=np.uint8)
        cv2.rectangle(frame, (154, 545), (160, 555), (170, 170, 170), -1)
        self.assertNotIn(550, find_unread_rows(frame, 537))

    def test_unread_ignores_elongated_red_avatar_detail(self):
        frame = np.full((647, 894, 3), 250, dtype=np.uint8)
        cv2.rectangle(frame, (129, 316), (141, 340), (240, 45, 50), -1)
        self.assertNotIn(328, find_unread_rows(frame, 537))

    def test_unread_empty_frames_fail_closed(self):
        self.assertEqual(find_unread_rows(np.empty((0, 100, 3), dtype=np.uint8), 300), [])
        self.assertEqual(find_unread_rows(np.empty((100, 0, 3), dtype=np.uint8), 300), [])

    def test_selected_row_detects_green_highlight_and_ignores_avatar(self):
        frame = np.full((700, 1000, 3), 30, dtype=np.uint8)
        frame[210:250, 200:296] = (20, 170, 105)
        frame[210:250, 80:140] = (30, 200, 80)
        cv2.circle(frame, (260, 230), 9, (240, 45, 50), -1)
        self.assertTrue(is_selected_row(frame, 230, 300))
        self.assertFalse(is_selected_row(frame, 100, 300))

    def test_selected_row_detects_light_theme_highlight(self):
        frame = np.full((700, 1000, 3), 245, dtype=np.uint8)
        frame[210:250, 200:296] = (190, 230, 200)
        self.assertTrue(is_selected_row(frame, 230, 300))

    def test_unread_right_badge_scan_scales_with_dpi(self):
        frame = np.full((700, 1200, 3), 30, dtype=np.uint8)
        cv2.circle(frame, (750, 220), 12, (240, 45, 50), -1)
        self.assertTrue(any(abs(row - 220) <= 2 for row in find_unread_rows(frame, 1000)))

    def test_unread_deduplication_scales_with_window(self):
        frame = np.full((647, 894, 3), 250, dtype=np.uint8)
        cv2.rectangle(frame, (500, 545), (505, 550), (240, 45, 50), -1)
        cv2.rectangle(frame, (500, 553), (505, 558), (240, 45, 50), -1)
        self.assertEqual(len(find_unread_rows(frame, 537)), 1)

    def test_narrow_window_chat_geometry_ignores_search_header(self):
        frame = np.full((647, 894, 3), 250, dtype=np.uint8)
        frame[:, :537] = 238
        frame[64:129, 140:451] = 250
        area = locate_chat_area(frame)
        self.assertIsNotNone(area)
        self.assertEqual(area.x0, 537)
        self.assertEqual(area.x1, 894)

    def test_chat_geometry(self):
        frame = np.full((700, 1000, 3), 30, dtype=np.uint8)
        frame[70:560, 300:980] = 245
        frame[90:92, 300:980] = 30
        frame[150:152, 300:980] = 30
        frame[530:532, 300:980] = 30
        frame[560:570, 300:980] = 30
        area = locate_chat_area(frame)
        self.assertIsNotNone(area)
        self.assertEqual(area.x0, 300)
        self.assertGreater(area.y_top, 80)
        self.assertGreater(area.y_in, 500)

    def test_dark_theme_chat_geometry_ignores_matching_icon_rail(self):
        frame = np.full((700, 1000, 3), 30, dtype=np.uint8)
        frame[:, :300] = 47
        frame[:, 8:68] = 30
        frame[90:92, 300:980] = 47
        frame[150:152, 300:980] = 47
        frame[530:532, 300:980] = 47
        frame[560:570, 300:980] = 47
        area = locate_chat_area(frame)
        self.assertIsNotNone(area)
        self.assertEqual(area.x0, 300)
        self.assertEqual(area.background, (30, 30, 30))
        self.assertGreater(area.y_top, 100)
        self.assertEqual(area.y_in, 530)

    def test_chat_geometry_uses_header_when_content_fills_center(self):
        frame = np.full((700, 1000, 3), 30, dtype=np.uint8)
        frame[:, :300] = 47
        frame[:, 8:68] = 30
        frame[168:505, 300:980] = 245
        frame[90:92, 300:980] = 47
        frame[530:532, 300:980] = 47
        frame[560:570, 300:980] = 47
        area = locate_chat_area(frame)
        self.assertIsNotNone(area)
        self.assertEqual(area.x0, 300)
        self.assertEqual(area.y_in, 530)

    def test_chat_geometry_merges_nearby_right_edge_interruption(self):
        frame = np.full((700, 1000, 3), 47, dtype=np.uint8)
        frame[70:560, 300:980] = 30
        frame[:, 965:968] = 200
        frame[90:92, 300:980] = 47
        frame[150:152, 300:980] = 47
        frame[530:532, 300:980] = 47
        frame[560:570, 300:980] = 47
        area = locate_chat_area(frame)
        self.assertIsNotNone(area)
        self.assertEqual(area.x0, 300)
        self.assertEqual(area.x1, 980)
        self.assertEqual(area.y_in, 530)

    def test_chat_geometry_merges_wide_content_interruption_at_high_dpi(self):
        frame = np.full((1132, 1564, 3), 30, dtype=np.uint8)
        frame[70:1100, 300:1500] = 245
        frame[90:92, 300:1500] = 30
        frame[150:152, 300:1500] = 30
        frame[400:500, 1200:1350] = 30
        frame[1060:1062, 300:1500] = 30
        frame[1100:1110, 300:1500] = 30
        area = locate_chat_area(frame)
        self.assertIsNotNone(area)
        self.assertEqual(area.x0, 300)
        self.assertGreaterEqual(area.x1, 1490)

    def test_chat_geometry_keeps_left_edge_when_media_fills_center(self):
        frame = np.full((1132, 1564, 3), 220, dtype=np.uint8)
        frame[:, 117:537] = 238
        frame[56:1086, 537:1545] = 250
        # 标题栏右侧和聊天区中段的大图片都会干扰局部背景占比。
        frame[56:250, 660:856] = 255
        frame[350:820, 552:903] = 100
        frame[868:870, 537:1545] = 230
        area = locate_chat_area(frame)
        self.assertIsNotNone(area)
        self.assertEqual(area.x0, 537)
        self.assertEqual(area.x1, 1545)
        self.assertEqual(area.y_in, 868)

    def test_minimized_window_capture_does_not_restore_window(self):
        with patch("nuochat.capture.u32") as user32, \
                patch("nuochat.capture.grab") as grab, \
                patch("nuochat.capture.time.sleep") as sleep:
            user32.IsIconic.return_value = True
            self.assertEqual(wait_for_frame(0x1234), (None, None))

        grab.assert_not_called()
        sleep.assert_not_called()
        user32.ShowWindow.assert_not_called()
        user32.SetWindowPos.assert_not_called()

    def test_changed_frame_waits_past_cached_frame(self):
        previous = np.zeros((20, 30, 3), dtype=np.uint8)
        cached = previous.copy()
        changed = np.full((20, 30, 3), 255, dtype=np.uint8)
        rect = (0, 0, 30, 20)
        with patch("nuochat.capture.u32") as user32, \
                patch("nuochat.capture.grab") as grab, \
                patch("nuochat.capture.time.sleep") as sleep:
            user32.IsIconic.return_value = False
            grab.side_effect = [(cached, rect), (cached, rect), (changed, rect)]
            frame, actual_rect = wait_for_changed_frame(0x1234, previous)
        self.assertIs(frame, changed)
        self.assertEqual(actual_rect, rect)
        self.assertEqual(grab.call_count, 3)
        sleep.assert_called()

    def test_title_ignores_unrelated_header_controls_on_same_line(self):
        frame = np.full((200, 1000, 3), 250, dtype=np.uint8)
        area = Mock(y_top=120, x0=300, x1=900)
        title_box = [[30, 60], [110, 60], [110, 90], [30, 90]]
        control_box = [[420, 62], [580, 62], [580, 92], [420, 92]]
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = Mock(return_value=([
            (title_box, "Gaven", 0.98),
            (control_box, "更多设置", 0.90),
        ], None))
        self.assertEqual(ocr.title(frame, area), "Gaven")

    def test_title_ignores_wider_message_text_below_header(self):
        frame = np.full((200, 1000, 3), 250, dtype=np.uint8)
        area = Mock(y_top=180, y_pane=40, y_in=800, x0=300, x1=900)
        title_box = [[90, 60], [450, 60], [450, 150], [90, 150]]
        message_box = [[90, 210], [1500, 210], [1500, 270], [90, 270]]
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = Mock(return_value=([
            (message_box, "为什么未读内容不刷新就不识别了", 0.99),
            (title_box, "deep breath", 0.98),
        ], None))
        self.assertEqual(ocr.title(frame, area), "deep breath")

    def test_black_or_login_frame_is_rejected(self):
        self.assertIsNone(locate_chat_area(np.zeros((700, 1000, 3), dtype=np.uint8)))

    def test_targeted_rows_keep_full_frame_coordinates(self):
        frame = np.full((700, 1000, 3), 250, dtype=np.uint8)
        ocr = WeChatOCR.__new__(WeChatOCR)
        box = [[10, 54], [110, 54], [110, 70], [10, 70]]
        ocr.reader = Mock(return_value=([(box, "客户甲", 0.9)], None))
        self.assertEqual(ocr.rows(frame, 300, centers=[200]), [(200.0, "客户甲")])

    def test_targeted_rows_preserve_text_on_selected_green_row(self):
        frame = np.full((700, 1000, 3), 30, dtype=np.uint8)
        frame[184:256, :300] = (20, 170, 105)
        cv2.putText(frame, "Customer", (100, 225), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (245, 245, 245), 1, cv2.LINE_AA)
        ocr = WeChatOCR.__new__(WeChatOCR)

        def read_crop(image, use_cls=False):
            self.assertEqual(image.ndim, 2)
            self.assertGreater(len(np.unique(image)), 8)
            box = [[10, 54], [110, 54], [110, 70], [10, 70]]
            return [(box, "客户甲", 0.9)], None

        ocr.reader = Mock(side_effect=read_crop)
        self.assertEqual(ocr.rows(frame, 300, centers=[220]), [(220.0, "客户甲")])

    def test_targeted_rows_include_first_conversation_title(self):
        frame = np.full((1132, 1564, 3), 250, dtype=np.uint8)
        ocr = WeChatOCR.__new__(WeChatOCR)

        def read_crop(image, use_cls=False):
            # 第一行标题位于窗口上部 15% 左右，旧裁剪起点会把它排除。
            if image.shape[0] < 70:
                return [], None
            box = [[10, 30], [320, 30], [320, 46], [10, 46]]
            return [(box, "文件传输助手昨天13:54", 0.95)], None

        ocr.reader = Mock(side_effect=read_crop)
        rows = ocr.rows(frame, 537, centers=[163])
        self.assertEqual(rows, [(155.0, "文件传输助手昨天13:54")])

    def test_targeted_rows_separate_title_from_count_timestamp_and_preview(self):
        frame = np.full((700, 1000, 3), 250, dtype=np.uint8)
        ocr = WeChatOCR.__new__(WeChatOCR)
        title_box = [[10, 10], [110, 10], [110, 26], [10, 26]]
        count_box = [[420, 10], [450, 10], [450, 26], [420, 26]]
        time_box = [[500, 10], [580, 10], [580, 26], [500, 26]]
        preview_box = [[10, 30], [200, 30], [200, 46], [10, 46]]
        ocr.reader = Mock(return_value=([
            (time_box, "昨天17:27", 0.95),
            (count_box, "99+", 0.95),
            (preview_box, "最新消息预览", 0.95),
            (title_box, "项目群（4）", 0.95),
        ], None))
        self.assertEqual(
            ocr.rows(frame, 600, centers=[200]),
            [(140 + 10 / 1.5, "项目群（4）"), (160.0, "最新消息预览")],
        )

    def test_targeted_rows_preserve_ascii_word_spaces(self):
        frame = np.full((700, 1000, 3), 250, dtype=np.uint8)
        ocr = WeChatOCR.__new__(WeChatOCR)
        first_box = [[10, 10], [50, 10], [50, 26], [10, 26]]
        second_box = [[60, 10], [110, 10], [110, 26], [60, 26]]
        ocr.reader = Mock(return_value=([
            (second_box, "breath", 0.95),
            (first_box, "deep", 0.95),
        ], None))
        self.assertEqual(ocr.rows(frame, 600, centers=[200]), [(140 + 10 / 1.5, "deep breath")])

    def test_title_uses_header_and_preserves_spaces(self):
        frame = np.full((200, 1000, 3), 250, dtype=np.uint8)
        area = Mock(y_top=120, x0=300, x1=900)
        box = [[30, 60], [210, 60], [210, 96], [30, 96]]
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = Mock(return_value=([(box, "deep breath", 0.95)], None))
        self.assertEqual(ocr.title(frame, area), "deep breath")

    def test_title_preserves_space_between_split_ascii_words(self):
        frame = np.full((200, 1000, 3), 250, dtype=np.uint8)
        area = Mock(y_top=120, x0=300, x1=900)
        first_box = [[30, 60], [80, 60], [80, 90], [30, 90]]
        second_box = [[90, 60], [160, 60], [160, 90], [90, 90]]
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = Mock(return_value=([
            (second_box, "breath", 0.95),
            (first_box, "deep", 0.95),
        ], None))
        self.assertEqual(ocr.title(frame, area), "deep breath")

    def test_centered_file_name_keeps_and_reads_small_size_label(self):
        frame = np.full((400, 600, 3), 235, dtype=np.uint8)
        area = ChatArea(40, 50, 580, 370, (235, 235, 235), 40)
        ocr = WeChatOCR.__new__(WeChatOCR)
        filename_box = [[170, 60], [310, 60], [310, 80], [170, 80]]
        size_box = [[20, 30], [80, 30], [80, 45], [20, 45]]
        ocr.reader = Mock(side_effect=[
            ([(filename_box, "report.pdf", 0.99)], None),
            ([(size_box, "12.5K", 0.92)], None),
        ])

        lines = ocr.messages(frame, area, short_text=True)

        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].kind, "in")
        self.assertEqual(lines[0].text, "report.pdf 12.5K")

    def test_group_messages_keep_distinct_sender_nicknames(self):
        frame = np.full((300, 600, 3), 250, dtype=np.uint8)
        cv2.rectangle(frame, (80, 18), (150, 30), (150, 150, 150), -1)
        cv2.rectangle(frame, (80, 42), (230, 62), (250, 250, 250), -1)
        cv2.rectangle(frame, (80, 98), (160, 110), (150, 150, 150), -1)
        cv2.rectangle(frame, (80, 122), (210, 142), (250, 250, 250), -1)
        area = ChatArea(0, 0, 600, 290, (250, 250, 250), 0)
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = Mock(return_value=([
            ([[80, 18], [150, 18], [150, 30], [80, 30]], "张三", 0.95),
            ([[80, 42], [230, 42], [230, 62], [80, 62]], "@小柚 请看第一条", 0.95),
            ([[80, 98], [160, 98], [160, 110], [80, 110]], "李四", 0.95),
            ([[80, 122], [210, 122], [210, 142], [80, 142]], "这是第二条", 0.95),
        ], None))
        lines = ocr.messages(frame, area, group=True)
        self.assertEqual([line.sender for line in lines], ["张三", "李四"])
        self.assertEqual([line.text for line in lines], ["@小柚 请看第一条", "这是第二条"])

    def test_group_messages_keep_dark_antialiased_text(self):
        frame = np.full((300, 600, 3), 250, dtype=np.uint8)
        cv2.putText(frame, "张三", (80, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(frame, "hello", (80, 62), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (30, 30, 30), 1, cv2.LINE_AA)
        area = ChatArea(0, 0, 600, 290, (250, 250, 250), 0)
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = Mock(return_value=([
            ([[80, 18], [150, 18], [150, 30], [80, 30]], "张三", 0.95),
            ([[80, 42], [230, 42], [230, 62], [80, 62]], "hello", 0.95),
        ], None))

        lines = ocr.messages(frame, area, group=True)

        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].sender, "张三")
        self.assertEqual(lines[0].text, "hello")

    def test_image_messages_are_extracted_without_writing_files(self):
        frame = np.full((400, 600, 3), 235, dtype=np.uint8)
        cv2.rectangle(frame, (80, 50), (260, 220), (20, 80, 200), -1)
        cv2.circle(frame, (170, 150), 35, (240, 240, 240), -1)
        cv2.rectangle(frame, (360, 260), (540, 360), (30, 180, 90), -1)
        area = ChatArea(40, 50, 580, 370, (235, 235, 235), 40)
        ocr = WeChatOCR.__new__(WeChatOCR)
        images = ocr.images(frame, area)
        self.assertEqual([image.kind for image in images], ["in", "out"])
        self.assertTrue(all(image.data.startswith(b"\xff\xd8") for image in images))
        self.assertTrue(all(image.mime_type == "image/jpeg" for image in images))

    def test_small_video_card_is_labelled_and_ocr_enhanced(self):
        frame = np.full((400, 600, 3), 235, dtype=np.uint8)
        cv2.rectangle(frame, (80, 50), (220, 100), (20, 80, 200), -1)
        cv2.circle(frame, (150, 75), 10, (240, 240, 240), -1)
        area = ChatArea(40, 50, 580, 370, (235, 235, 235), 40)
        ocr = WeChatOCR.__new__(WeChatOCR)
        box = [[5, 5], [100, 5], [100, 25], [5, 25]]
        ocr.reader = Mock(return_value=([(box, "课程99元", 0.9)], None))
        lines = [MessageLine("in", "[视频] 00:12", 75)]
        images = ocr.images(frame, area, lines)
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].media_type, "video")
        self.assertEqual(images[0].recognized_text, "课程99元")
        self.assertIn("[视频画面]", images[0].text)

    def test_video_frame_is_compressed_for_model_input(self):
        from nuochat.ocr import _encode_image

        frame = np.zeros((600, 1200, 3), dtype=np.uint8)
        encoded = _encode_image(frame, "video")
        decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertLessEqual(max(decoded.shape[:2]), 768)

    def test_per_monitor_dpi_restores_previous_context(self):
        with patch("nuochat.capture.u32") as user32:
            user32.SetThreadDpiAwarenessContext.side_effect = [123, 456]
            with per_monitor_dpi():
                pass
        self.assertEqual(user32.SetThreadDpiAwarenessContext.call_count, 2)
        self.assertEqual(user32.SetThreadDpiAwarenessContext.call_args_list[0].args[0].value,
                         _PER_MONITOR_AWARE_V2.value)
        self.assertEqual(user32.SetThreadDpiAwarenessContext.call_args_list[1].args[0], 123)

    def test_click_row_restores_dpi_context(self):
        instance = Mock(left=0, top=0, width=1000, height=700, hwnd=1)
        with patch("nuochat.automation.resolve_instance", return_value=instance), \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation.time.sleep"):
            user32.SetThreadDpiAwarenessContext.side_effect = [123, 456]
            user32.ScreenToClient.return_value = 1
            automation.click_row("wechat:1:2", 200)
        self.assertEqual(user32.SetThreadDpiAwarenessContext.call_count, 2)
        self.assertEqual(user32.SetThreadDpiAwarenessContext.call_args_list[0].args[0].value,
                         automation._PER_MONITOR_AWARE_V2.value)
        self.assertEqual(user32.SetThreadDpiAwarenessContext.call_args_list[1].args[0], 123)

if __name__ == "__main__":
    unittest.main()
