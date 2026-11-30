import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication

from nuochat.window_border import INSTANCE_COLORS, WindowBorderManager


class WindowBorderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = WindowBorderManager()

    def tearDown(self):
        self.manager.close()
        self.app.processEvents()

    @staticmethod
    def instance(instance_id, hwnd):
        return Mock(instance_id=instance_id, hwnd=hwnd)

    def test_instance_colors_are_stable_and_distinct(self):
        first = self.instance("wechat:1:2", 101)
        second = self.instance("wechat:3:4", 103)
        self.manager.set_instances([first, second])
        first_color = self.manager.color_for(first.instance_id)
        second_color = self.manager.color_for(second.instance_id)
        self.assertNotEqual(first_color, second_color)
        self.manager.set_instances([second, first])
        self.assertEqual(self.manager.color_for(first.instance_id), first_color)
        self.assertEqual(self.manager.color_for(second.instance_id), second_color)

    def test_colors_remain_unique_beyond_fixed_palette(self):
        instances = [
            self.instance(f"wechat:{index}:1", 1000 + index)
            for index in range(len(INSTANCE_COLORS) + 3)
        ]
        self.manager.set_instances(instances)
        colors = [self.manager.color_for(item.instance_id) for item in instances]
        self.assertEqual(len(colors), len(set(colors)))

    def test_active_manager_positions_visible_window_border(self):
        instance = self.instance("wechat:1:2", 101)
        self.manager.set_instances([instance], instance.instance_id)

        def fill_rect(hwnd, pointer):
            rect = pointer._obj
            rect.left, rect.top = 10, 20
            rect.right, rect.bottom = 410, 320
            return True

        with patch("nuochat.window_border.u32.IsWindowVisible", return_value=True), \
                patch("nuochat.window_border.u32.IsIconic", return_value=False), \
                patch("nuochat.window_border.u32.GetForegroundWindow", return_value=101), \
                patch("nuochat.window_border.u32.GetWindowRect", side_effect=fill_rect), \
                patch.object(self.manager, "_device_pixel_ratio", return_value=1.0):
            self.manager.set_active(True)
        self.app.processEvents()
        border = self.manager._borders[instance.instance_id]
        self.assertTrue(border.isVisible())
        self.assertEqual(border.geometry(), QRect(6, 16, 408, 308))
        self.assertTrue(border._selected)
        self.manager.set_active(False)
        self.assertFalse(border.isVisible())
        self.assertFalse(self.manager._timer.isActive())

    def test_border_hides_when_another_app_is_foreground(self):
        instance = self.instance("wechat:1:2", 101)
        self.manager.set_instances([instance])
        with patch("nuochat.window_border.u32.IsWindowVisible", return_value=True), \
                patch("nuochat.window_border.u32.IsIconic", return_value=False), \
                patch("nuochat.window_border.u32.GetForegroundWindow", return_value=999):
            self.manager.set_active(True)
        border = self.manager._borders[instance.instance_id]
        self.assertFalse(border.isVisible())

    def test_minimized_window_does_not_show_border(self):
        instance = self.instance("wechat:1:2", 101)
        self.manager.set_instances([instance])
        with patch("nuochat.window_border.u32.IsWindowVisible", return_value=True), \
                patch("nuochat.window_border.u32.IsIconic", return_value=True):
            self.manager.set_active(True)
        border = self.manager._borders[instance.instance_id]
        self.assertFalse(border.isVisible())


if __name__ == "__main__":
    unittest.main()
