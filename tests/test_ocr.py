import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from nuochat.ocr import WeChatOCR


class FakeReader:
    def __init__(self, detections):
        self.detections = detections

    def __call__(self, image, use_cls=False):
        return self.detections, None


class FirstCallReader(FakeReader):
    """首次检测返回全部行，昵称二次放大识别时只返回昵称。"""

    def __init__(self, detections, refined):
        super().__init__(detections)
        self.refined = refined
        self.calls = 0

    def __call__(self, image, use_cls=False):
        self.calls += 1
        return (self.detections if self.calls == 1 else self.refined), None


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class MessageFilterTests(unittest.TestCase):
    def detect(self, detections, short_text):
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = FakeReader(detections)
        frame = np.full((200, 400, 3), 245, dtype=np.uint8)
        area = SimpleNamespace(x0=0, x1=400, y_top=0, y_in=200)
        return ocr.messages(frame, area, short_text=short_text)

    def test_short_message_is_kept_by_default(self):
        detections = [[box(30, 60, 70, 80), "在吗", 0.95]]
        lines = self.detect(detections, short_text=False)
        self.assertEqual([line.text for line in lines], ["在吗"])
        self.assertEqual([line.kind for line in lines], ["in"])

    def test_short_outgoing_message_is_kept_by_default(self):
        detections = [[box(330, 60, 370, 80), "在吗", 0.95]]
        lines = self.detect(detections, short_text=False)
        self.assertEqual([line.text for line in lines], ["在吗"])
        self.assertEqual([line.kind for line in lines], ["out"])

    def test_short_message_is_kept_in_short_text_mode(self):
        detections = [[box(30, 60, 70, 80), "在吗", 0.95]]
        lines = self.detect(detections, short_text=True)
        self.assertEqual([line.text for line in lines], ["在吗"])
        self.assertEqual(lines[0].kind, "in")

    def test_centered_timestamp_is_still_ignored(self):
        detections = [[box(180, 20, 220, 38), "10:24", 0.95]]
        self.assertEqual(self.detect(detections, short_text=True), [])

    def test_centered_system_divider_is_still_ignored(self):
        detections = [[box(150, 20, 250, 38), "以下为新消息", 0.95]]
        self.assertEqual(self.detect(detections, short_text=True), [])

    def test_wide_message_is_kept_without_short_text_mode(self):
        detections = [[box(30, 60, 330, 82), "这是一条比较长的测试消息内容", 0.95]]
        self.assertEqual(
            [line.text for line in self.detect(detections, short_text=False)],
            ["这是一条比较长的测试消息内容"],
        )

    def test_long_outgoing_message_with_green_bubble_is_outgoing(self):
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = FakeReader([
            [box(30, 60, 330, 82), "这是一条很长的我方回复内容", 0.95],
        ])
        frame = np.full((200, 400, 3), 245, dtype=np.uint8)
        frame[55:88, 20:335] = (144, 240, 144)
        area = SimpleNamespace(x0=0, x1=400, y_top=0, y_in=200)
        lines = ocr.messages(frame, area)
        self.assertEqual([line.kind for line in lines], ["out"])

    def test_long_outgoing_message_with_dark_green_bubble_is_outgoing(self):
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = FakeReader([
            [box(30, 60, 330, 82), "这是一条很长的我方回复内容", 0.95],
        ])
        frame = np.full((200, 400, 3), 30, dtype=np.uint8)
        frame[55:88, 20:335] = (40, 80, 40)
        area = SimpleNamespace(x0=0, x1=400, y_top=0, y_in=200)
        lines = ocr.messages(frame, area)
        self.assertEqual([line.kind for line in lines], ["out"])

    def test_long_incoming_message_with_white_bubble_remains_incoming(self):
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = FakeReader([
            [box(30, 60, 330, 82), "这是一条很长的对方消息内容", 0.95],
        ])
        frame = np.full((200, 400, 3), 235, dtype=np.uint8)
        frame[55:88, 20:335] = (250, 250, 250)
        area = SimpleNamespace(x0=0, x1=400, y_top=0, y_in=200)
        lines = ocr.messages(frame, area)
        self.assertEqual([line.kind for line in lines], ["in"])

    def test_dark_theme_group_message_bubble_is_not_treated_as_sender_label(self):
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = FirstCallReader(
            [
                [box(30, 30, 95, 46), "Gve", 0.95],
                [box(42, 60, 200, 85), "@小柚你是谁", 0.95],
            ],
            [[box(10, 8, 260, 48), "Gaven", 0.95]],
        )
        frame = np.full((200, 600, 3), 30, dtype=np.uint8)
        frame[50:100, 20:300] = (47, 47, 48)
        cv2.putText(frame, "Gaven", (32, 43), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (150, 150, 150), 1)
        cv2.putText(frame, "@x", (50, 78), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (235, 235, 235), 2)
        area = SimpleNamespace(x0=0, x1=600, y_top=0, y_in=200)
        lines = ocr.messages(frame, area, group=True)
        self.assertEqual([(line.text, line.kind, line.sender) for line in lines],
                         [("@小柚你是谁", "in", "Gaven")])

    def test_nonzero_chat_area_offset_does_not_flip_message_direction(self):
        ocr = WeChatOCR.__new__(WeChatOCR)
        ocr.reader = FakeReader([
            [box(460, 60, 720, 84), "nuochatlive.py 448B", 0.95],
            [box(20, 110, 250, 134), "demo.py 7B", 0.95],
        ])
        frame = np.full((240, 1000, 3), 245, dtype=np.uint8)
        area = SimpleNamespace(x0=500, x1=1000, y_top=40, y_in=200)
        lines = ocr.messages(frame, area)
        self.assertEqual([line.kind for line in lines], ["out", "in"])
        self.assertEqual(lines[0].left, 960)
        self.assertEqual(lines[1].left, 520)


if __name__ == "__main__":
    unittest.main()