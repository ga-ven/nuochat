import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nuochat import automation
from nuochat.models import ChatArea, WeChatInstance


class AutomationTests(unittest.TestCase):
    def setUp(self):
        self.instance = WeChatInstance(0x1234, 100, 200, 1000, 700)
        self.area = ChatArea(300, 150, 980, 600, (30, 30, 30), 60)

    def assert_no_foreground_input(self, user32):
        for name in (
            "GetForegroundWindow", "SetForegroundWindow", "BringWindowToTop",
            "AttachThreadInput", "SendInput", "keybd_event", "OpenClipboard",
            "ShowWindow", "SetWindowPos",
        ):
            getattr(user32, name).assert_not_called()

    def test_fill_uses_window_messages_without_activating_wechat(self):
        with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation.time.sleep"):
            user32.IsIconic.return_value = False
            user32.PostMessageW.return_value = 1
            user32.MapVirtualKeyW.return_value = 28
            automation.fill_reply("wechat:100:200", self.area, "中😀")

        self.assert_no_foreground_input(user32)
        characters = [item.args[2] for item in user32.SendMessageW.call_args_list
                      if item.args[1] == 0x102]
        self.assertEqual(characters, [ord("中"), 0xD83D, 0xDE00])
        self.assertEqual(user32.PostMessageW.call_count, 3)
        # 输入框落点带 ±2px 抖动：断言落在目标区域，而非精确像素。
        packed = user32.PostMessageW.call_args_list[0].args[3]
        click_x, click_y = packed & 0xFFFF, packed >> 16
        self.assertLessEqual(abs(click_x - 500), 3)
        self.assertLessEqual(abs(click_y - 642), 3)
        self.assertEqual(
            [item.args[1] for item in user32.SendMessageW.call_args_list[:4]],
            [0x100, 0x100, 0x101, 0x101],
        )

    def test_input_matches_detects_truncated_text(self):
        """输入框只剩开头几个字时不能算完整，避免把残句发出去。"""
        expected = "暂时没查到适合男老师的单呢，你可以补充下想接的地区和科目吗？"
        self.assertFalse(automation.input_matches("暂时没查到适合男老师", expected))
        self.assertTrue(automation.input_matches(expected, expected))
        # 换行/空格差异不算缺字。
        self.assertTrue(automation.input_matches(
            "暂时没查到适合男老师的单呢，你可以补充下想接的地区和科目吗？",
            "暂时没查到适合男老师的单呢，\n你可以补充下想接的地区和科目吗？"))
        # @提及会在正文前插入「@昵称」。
        self.assertTrue(automation.input_matches("@Tiger " + expected, expected))
        # 微信表情码可能被转成单个表情字符，允许少量长度容差。
        self.assertTrue(automation.input_matches("好🙂", "好[愉快]"))
        # 短句缺字也必须拦下。
        self.assertFalse(automation.input_matches("好的", "好的我看看"))

    def test_multiline_fill_activates_and_uses_real_paste(self):
        # 微信后台窗口不响应 WM_PASTE，多行必须短暂激活 + 真实 Ctrl+V。
        with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation._set_text_clipboard") as clipboard, \
                patch("nuochat.automation._activate_window") as activate, \
                patch("nuochat.automation._restore_foreground") as restore, \
                patch("nuochat.automation._send_ctrl_v") as paste, \
                patch("nuochat.automation.time.sleep"):
            user32.IsIconic.return_value = False
            user32.GetForegroundWindow.return_value = 0x9999
            automation.fill_reply(
                "wechat:100:200", self.area, "【H深圳初二数学】\n【薪酬】260/次")

        clipboard.assert_called_once_with("【H深圳初二数学】\n【薪酬】260/次")
        activate.assert_called_once_with(self.instance.hwnd)
        paste.assert_called_once_with()
        # 填充阶段不能恢复前台：否则随后 send_filled_reply 抓不到发送按钮。
        restore.assert_not_called()
        # 后台 WM_PASTE 不会被使用，否则粘贴不进输入框。
        self.assertFalse(any(item.args[1] == 0x0302
                             for item in user32.PostMessageW.call_args_list))
        self.assertFalse(any(item.args[1] == 0x102
                             for item in user32.SendMessageW.call_args_list))
        automation._pending_foreground_restore = None

    def test_multiline_foreground_restored_after_send(self):
        with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation._restore_foreground") as restore, \
                patch("nuochat.automation.grab", return_value=(np.zeros((600, 1000, 3), np.uint8), None)), \
                patch("nuochat.automation._send_button_position", return_value=(900, 500)), \
                patch("nuochat.automation._click_client_sync"), \
                patch("nuochat.automation.time.sleep"):
            user32.IsIconic.return_value = False
            automation._pending_foreground_restore = 0x9999
            automation.send_filled_reply("wechat:100:200", self.area)

        restore.assert_called_once_with(0x9999)
        self.assertIsNone(automation._pending_foreground_restore)

    def test_click_message_scales_wgc_pixels_to_client_coordinates(self):
        with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                patch("nuochat.automation.frame_scale", return_value=(0.5, 0.5)), \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation.time.sleep"):
            user32.ScreenToClient.return_value = 1
            user32.PostMessageW.return_value = 1

            automation.click_message("wechat:100:200", 400, 200)

        self.assert_no_foreground_input(user32)
        self.assertEqual(user32.PostMessageW.call_args_list[-1].args[3],
                         (100 << 16) | 200)

    def test_send_clicks_detected_background_send_button(self):
        frame = np.zeros((700, 1000, 3), dtype=np.uint8)
        frame[618:645, 942:970] = (25, 185, 116)
        area = ChatArea(300, 150, 980, 522, (30, 30, 30), 60)
        with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                patch("nuochat.automation.grab", return_value=(frame, None)), \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation.time.sleep"):
            user32.IsIconic.return_value = False
            automation.send_filled_reply("wechat:100:200", area)

        self.assert_no_foreground_input(user32)
        user32.PostMessageW.assert_not_called()
        self.assertEqual(user32.SendMessageW.call_count, 3)
        self.assertEqual(user32.SendMessageW.call_args_list[-1].args[:3],
                         (self.instance.hwnd, 0x0202, 0))
        # 落点带 ±2px 随机抖动：断言落在发送按钮区域内，而非精确像素。
        packed = user32.SendMessageW.call_args_list[-1].args[3]
        click_x, click_y = packed & 0xFFFF, packed >> 16
        self.assertLessEqual(abs(click_x - 956), 3)
        self.assertLessEqual(abs(click_y - 631), 3)

    def test_send_stops_when_button_is_not_available(self):
        frame = np.zeros((700, 1000, 3), dtype=np.uint8)
        with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                patch("nuochat.automation.grab", return_value=(frame, None)), \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation.time.sleep"):
            user32.IsIconic.return_value = False
            with self.assertRaisesRegex(RuntimeError, "发送按钮"):
                automation.send_filled_reply("wechat:100:200", self.area)
        user32.SendMessageW.assert_not_called()

    def test_send_stops_when_input_text_is_incomplete(self):
        """输入框只剩半截文字时不能点发送，避免发出残句。"""
        with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation.read_input_text",
                      return_value="暂时没查到适合男老师"), \
                patch("nuochat.automation.grab") as grab, \
                patch("nuochat.automation.time.sleep"):
            user32.IsIconic.return_value = False
            with self.assertRaisesRegex(RuntimeError, "不完整"):
                automation.send_filled_reply(
                    "wechat:100:200", self.area,
                    expected="暂时没查到适合男老师的单呢，你可以补充下想接的地区和科目吗？")
        grab.assert_not_called()
        user32.SendMessageW.assert_not_called()

    def test_send_without_expected_text_skips_verification(self):
        """未传 expected 的调用（如旧调用方）不触发输入框核对。"""
        with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation.read_input_text") as read, \
                patch("nuochat.automation.grab", return_value=(np.zeros((700, 1000, 3), np.uint8), None)), \
                patch("nuochat.automation._send_button_position", return_value=(900, 500)), \
                patch("nuochat.automation._click_client_sync"), \
                patch("nuochat.automation.time.sleep"):
            user32.IsIconic.return_value = False
            automation.send_filled_reply("wechat:100:200", self.area)
        read.assert_not_called()

    def test_background_click_failure_stops_fill(self):
        with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation.time.sleep"):
            user32.IsIconic.return_value = False
            user32.PostMessageW.return_value = 0
            with self.assertRaisesRegex(RuntimeError, "拒绝"):
                automation.fill_reply("wechat:100:200", self.area, "测试")
        user32.SendMessageW.assert_not_called()

    def test_minimized_window_is_not_restored_for_fill(self):
        with patch("nuochat.automation.resolve_instance", return_value=self.instance) as resolve, \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation._click_client") as click, \
                patch("nuochat.automation.time.sleep"):
            user32.IsIconic.return_value = True
            with self.assertRaisesRegex(RuntimeError, "最小化"):
                automation.fill_reply("wechat:100:200", self.area, "测试")

        resolve.assert_called_once_with("wechat:100:200")
        click.assert_not_called()
        user32.PostMessageW.assert_not_called()
        user32.SendMessageW.assert_not_called()
        self.assert_no_foreground_input(user32)

    def test_minimized_window_is_not_restored_for_send(self):
        with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                patch("nuochat.automation.grab") as grab, \
                patch("nuochat.automation.u32") as user32, \
                patch("nuochat.automation.time.sleep"):
            user32.IsIconic.return_value = True
            with self.assertRaisesRegex(RuntimeError, "最小化"):
                automation.send_filled_reply("wechat:100:200", self.area)

        grab.assert_not_called()
        user32.SendMessageW.assert_not_called()
        self.assert_no_foreground_input(user32)

    def test_dropfiles_payload_uses_wide_paths_and_double_terminator(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "附件.py"
            payload = automation._dropfiles_payload(path)
        header = struct.unpack("<IiiII", payload[:20])
        self.assertEqual(header, (20, 0, 0, 0, 1))
        text = payload[20:-4].decode("utf-16-le")
        self.assertTrue(text.endswith("附件.py"))
        self.assertTrue(payload.endswith(b"\x00\x00\x00\x00"))

    def test_background_file_send_uses_clipboard_without_activation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.py"
            path.write_text("print(1)\n", encoding="utf-8")
            with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                    patch("nuochat.automation.u32") as user32, \
                    patch("nuochat.automation.k32") as kernel32, \
                    patch("nuochat.automation.ctypes.memmove") as memmove, \
                    patch("nuochat.automation._click_client") as click, \
                    patch("nuochat.automation.send_filled_reply") as send, \
                    patch("nuochat.automation.time.sleep"):
                user32.IsIconic.return_value = False
                user32.GetForegroundWindow.return_value = 99
                user32.OpenClipboard.return_value = True
                user32.EmptyClipboard.return_value = True
                user32.SetClipboardData.return_value = 123
                user32.PostMessageW.return_value = 1
                kernel32.GlobalAlloc.return_value = 123
                kernel32.GlobalLock.return_value = 456
                kernel32.GlobalUnlock.return_value = True

                automation.send_file("wechat:100:200", self.area, path)

            user32.OpenClipboard.assert_called_once_with(None)
            kernel32.GlobalAlloc.assert_called_once()
            self.assertEqual(user32.SetClipboardData.call_args.args[0], automation._CF_HDROP)
            self.assertEqual(user32.SetClipboardData.call_args.args[1], 123)
            memmove.assert_called_once()
            user32.PostMessageW.assert_called_once_with(
                self.instance.hwnd, automation._WM_PASTE, 0, 0,
            )
            click.assert_called_once()
            send.assert_called_once_with("wechat:100:200", self.area)
            user32.CloseClipboard.assert_called_once()
            user32.GetForegroundWindow.assert_called_once()
            user32.SetForegroundWindow.assert_not_called()
            user32.SendInput.assert_not_called()
            user32.GlobalAlloc.assert_not_called()

    def test_file_send_uses_ctrl_v_without_activation_when_wechat_is_foreground(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.py"
            path.write_text("print(1)\n", encoding="utf-8")
            with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                    patch("nuochat.automation.u32") as user32, \
                    patch("nuochat.automation._activate_window") as activate, \
                    patch("nuochat.automation._restore_foreground") as restore, \
                    patch("nuochat.automation._set_file_clipboard"), \
                    patch("nuochat.automation._click_client"), \
                    patch("nuochat.automation._send_ctrl_v") as paste, \
                    patch("nuochat.automation.send_filled_reply") as send, \
                    patch("nuochat.automation.time.sleep"):
                user32.IsIconic.return_value = False
                user32.GetForegroundWindow.return_value = self.instance.hwnd

                automation.send_file("wechat:100:200", self.area, path)

            paste.assert_called_once()
            send.assert_called_once_with("wechat:100:200", self.area)
            user32.PostMessageW.assert_not_called()
            activate.assert_not_called()
            restore.assert_not_called()
            user32.SetForegroundWindow.assert_not_called()
            user32.BringWindowToTop.assert_not_called()

    def test_clipboard_ownership_failure_frees_memory_and_closes_clipboard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.py"
            path.write_text("print(1)\n", encoding="utf-8")
            with patch("nuochat.automation.u32") as user32, \
                    patch("nuochat.automation.k32") as kernel32, \
                    patch("nuochat.automation.ctypes.memmove"), \
                    patch("nuochat.automation.time.sleep"):
                user32.OpenClipboard.return_value = True
                user32.EmptyClipboard.return_value = True
                user32.SetClipboardData.return_value = None
                kernel32.GlobalAlloc.return_value = 123
                kernel32.GlobalLock.return_value = 456
                kernel32.GlobalUnlock.return_value = True

                with self.assertRaisesRegex(RuntimeError, "剪贴板"):
                    automation._set_file_clipboard(path)

            kernel32.GlobalFree.assert_called_once_with(123)
            user32.CloseClipboard.assert_called_once()

    def test_foreground_file_send_restores_previous_window(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.py"
            path.write_text("print(1)\n", encoding="utf-8")
            with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                    patch("nuochat.automation.u32") as user32, \
                    patch("nuochat.automation._activate_window") as activate, \
                    patch("nuochat.automation._restore_foreground") as restore, \
                    patch("nuochat.automation._set_file_clipboard"), \
                    patch("nuochat.automation._click_client"), \
                    patch("nuochat.automation._send_ctrl_v") as paste, \
                    patch("nuochat.automation.send_filled_reply"), \
                    patch("nuochat.automation.time.sleep"):
                user32.IsIconic.return_value = False
                user32.GetForegroundWindow.return_value = 99

                automation.send_file(
                    "wechat:100:200", self.area, path, allow_foreground=True,
                )

            activate.assert_called_once_with(self.instance.hwnd)
            paste.assert_called_once()
            restore.assert_called_once_with(99)
            user32.PostMessageW.assert_not_called()

    def test_foreground_file_send_restores_window_after_paste_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.py"
            path.write_text("print(1)\n", encoding="utf-8")
            with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                    patch("nuochat.automation.u32") as user32, \
                    patch("nuochat.automation._activate_window"), \
                    patch("nuochat.automation._restore_foreground") as restore, \
                    patch("nuochat.automation._set_file_clipboard"), \
                    patch("nuochat.automation._click_client"), \
                    patch("nuochat.automation._send_ctrl_v", side_effect=RuntimeError("paste")), \
                    patch("nuochat.automation.send_filled_reply") as send, \
                    patch("nuochat.automation.time.sleep"):
                user32.IsIconic.return_value = False
                user32.GetForegroundWindow.return_value = 99

                with self.assertRaisesRegex(RuntimeError, "paste"):
                    automation.send_file(
                        "wechat:100:200", self.area, path, allow_foreground=True,
                    )

            restore.assert_called_once_with(99)
            send.assert_not_called()

    def test_missing_or_minimized_file_send_does_not_touch_clipboard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.py"
            path.write_text("print(1)\n", encoding="utf-8")
            with patch("nuochat.automation.resolve_instance", return_value=self.instance), \
                    patch("nuochat.automation.u32") as user32, \
                    patch("nuochat.automation._set_file_clipboard") as clipboard:
                user32.IsIconic.return_value = True
                with self.assertRaisesRegex(RuntimeError, "最小化"):
                    automation.send_file(
                        "wechat:100:200", self.area, path, allow_foreground=True,
                    )
                user32.GetForegroundWindow.assert_not_called()
                clipboard.assert_not_called()


if __name__ == "__main__":
    unittest.main()
