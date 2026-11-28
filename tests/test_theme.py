import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication

from nuochat.app import build_palette, build_stylesheet


class ThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_light_and_dark_stylesheets_are_distinct(self):
        light = build_stylesheet(False)
        dark = build_stylesheet(True)
        self.assertIn("#f3f6f4", light)
        self.assertIn("#161b18", dark)
        self.assertIn("QPushButton#themeButton:checked", dark)
        self.assertNotEqual(light, dark)

    def test_dark_palette_uses_dark_surfaces_and_readable_text(self):
        palette = build_palette(True)
        self.assertEqual(palette.color(QPalette.Window).name(), "#161b18")
        self.assertEqual(palette.color(QPalette.Base).name(), "#1b221d")
        self.assertEqual(palette.color(QPalette.Text).name(), "#e8efea")
        self.assertEqual(palette.color(QPalette.Highlight).name(), "#57b786")

    def test_light_palette_can_be_restored_after_dark_mode(self):
        self.app.setPalette(build_palette(True))
        self.app.setPalette(build_palette(False))
        self.assertEqual(
            self.app.palette(),
            self.app.style().standardPalette(),
        )


if __name__ == "__main__":
    unittest.main()
