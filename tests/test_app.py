import os
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QTabWidget, QWidget,
)

from nuochat import __app_name__, __exe_name__, __version__
from nuochat.app import CopilotWindow
from nuochat.config import AppConfig
from nuochat.power import WTS_SESSION_LOCK
from nuochat.stats import ActivityRecord, ActivityStore


class BrandingTests(unittest.TestCase):
    def test_product_name_is_bilingual(self):
        self.assertEqual(__app_name__, "NuoChat糯聊")
        self.assertEqual(__exe_name__, f"{__app_name__}-v{__version__}-windows-x64")
        self.assertTrue(__version__)


class SettingsDialogHarness(QMainWindow):
    _open_settings = CopilotWindow._open_settings

    def __init__(self):
        super().__init__()
        self.settings_dialog = None
        self.settings_pages = (("测试", QWidget()), ("内容理解", QWidget()))
        self.save_calls = []

    def _save(self, silent=False):
        self.save_calls.append(silent)

    def _save_silently(self):
        self._save(silent=True)


class SaveHarness(QMainWindow):
    _save = CopilotWindow._save
    _schedule_save = CopilotWindow._schedule_save
    _save_silently = CopilotWindow._save_silently
    _set_save_state = CopilotWindow._set_save_state
    _restore_save_button = CopilotWindow._restore_save_button

    def __init__(self):
        super().__init__()
        self._loading = False
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_feedback_timer = QTimer(self)
        self.save_feedback_timer.setSingleShot(True)
        self.save_status = QLabel()
        self.save_status.setObjectName("saveStatus")
        self.save_all_button = QPushButton("保存全部配置")
        self.save_all_button.setObjectName("saveAllButton")
        self.api_key_input = QLineEdit()
        self.backup_key_input = QLineEdit()
        self.fallback_key_input = QLineEdit()
        self.api_keys = {}
        self.worker = Mock()
        self._collect_config = Mock(return_value=AppConfig())
        self._set_connected = Mock()
        self._append_log = Mock()


class ActivityDetailHarness(QMainWindow):
    _show_activity_detail = CopilotWindow._show_activity_detail
    _redact_secrets = CopilotWindow._redact_secrets

    def __init__(self, store):
        super().__init__()
        self.activity_store = store
        self.api_keys = {"primary": "secret-value"}


class LimitsTabHarness(QMainWindow):
    _limits_tab = CopilotWindow._limits_tab
    _open_windows_signin_settings = CopilotWindow._open_windows_signin_settings
    nativeEvent = CopilotWindow.nativeEvent

    def __init__(self):
        super().__init__()
        self._loading = True
        self.setCentralWidget(self._limits_tab())
        self.worker = Mock()

    def _reset_limits(self):
        pass


class ContentTabHarness(QMainWindow):
    _content_tab = CopilotWindow._content_tab
    _update_content_understanding_state = CopilotWindow._update_content_understanding_state
    _choose_received_files_directory = CopilotWindow._choose_received_files_directory
    _reset_content = CopilotWindow._reset_content

    def __init__(self):
        super().__init__()
        self._base_config = AppConfig()
        self._append_log = Mock()
        self._schedule_save = Mock()
        self.setCentralWidget(self._content_tab())


class SettingsDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = SettingsDialogHarness()
        self.window._open_settings()

    def tearDown(self):
        self.window.settings_dialog.close()
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_save_all_button_is_left_of_close_button(self):
        dialog = self.window.settings_dialog
        save_button = dialog.findChild(QPushButton, "saveAllButton")
        close_button = next(
            button for button in dialog.findChildren(QPushButton)
            if button.text() == "关闭"
        )
        footer = dialog.layout().itemAt(dialog.layout().count() - 1).layout()

        self.assertIsInstance(footer, QHBoxLayout)
        self.assertEqual(save_button.text(), "保存全部配置")
        self.assertLess(footer.indexOf(save_button), footer.indexOf(close_button))

    def test_content_understanding_tab_is_available(self):
        tabs = self.window.settings_dialog.findChild(QTabWidget)
        self.assertIn("内容理解", [tabs.tabText(index) for index in range(tabs.count())])

    def test_save_all_button_saves_all_settings(self):
        save_button = self.window.settings_dialog.findChild(QPushButton, "saveAllButton")

        save_button.click()

        self.assertEqual(self.window.save_calls, [False])


class ContentTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = ContentTabHarness()

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_content_controls_follow_master_and_file_switches(self):
        self.assertFalse(self.window.understand_content.isChecked())
        for checkbox in (
            self.window.fetch_links, self.window.understand_articles,
            self.window.understand_files, self.window.auto_download_files,
        ):
            self.assertFalse(checkbox.isEnabled())
        self.assertFalse(self.window.received_files_dir.isEnabled())
        self.assertFalse(self.window.content_timeout.isEnabled())

        self.window.understand_files.setChecked(True)
        self.window.understand_content.setChecked(True)
        self.assertTrue(self.window.fetch_links.isEnabled())
        self.assertTrue(self.window.understand_articles.isEnabled())
        self.assertTrue(self.window.understand_files.isEnabled())
        self.assertTrue(self.window.received_files_dir.isEnabled())
        self.assertFalse(self.window.auto_download_files.isEnabled())

        self.window.received_files_dir.setText("D:/received")
        self.assertTrue(self.window.auto_download_files.isEnabled())
        self.window.understand_files.setChecked(False)
        self.assertFalse(self.window.received_files_dir.isEnabled())
        self.assertFalse(self.window.auto_download_files.isEnabled())
        self.window.understand_content.setChecked(False)
        self.assertFalse(self.window.fetch_links.isEnabled())
        self.assertFalse(self.window.content_max_chars.isEnabled())

    def test_directory_selector_updates_receive_path(self):
        self.window.understand_files.setChecked(True)
        self.window.understand_content.setChecked(True)
        with patch("nuochat.app.QFileDialog.getExistingDirectory", return_value="D:/received") as choose:
            self.window.choose_received_files_dir_button.click()
        choose.assert_called_once()
        self.assertEqual(self.window.received_files_dir.text(), "D:/received")

    def test_reset_restores_safe_content_defaults(self):
        self.window.understand_content.setChecked(True)
        self.window.fetch_links.setChecked(False)
        self.window.received_files_dir.setText("D:/received")
        self.window.auto_download_files.setChecked(True)
        self.window.content_max_chars.setValue(35_000)
        with patch("nuochat.app.QMessageBox.question", return_value=QMessageBox.Yes):
            self.window._reset_content()
        self.assertFalse(self.window.understand_content.isChecked())
        self.assertTrue(self.window.fetch_links.isChecked())
        self.assertTrue(self.window.understand_articles.isChecked())
        self.assertTrue(self.window.understand_files.isChecked())
        self.assertFalse(self.window.auto_download_files.isChecked())
        self.assertEqual(self.window.received_files_dir.text(), "")
        self.assertEqual(self.window.content_max_chars.value(), 20_000)
        self.window._schedule_save.assert_called_once()

    def test_collect_config_preserves_hidden_content_limits(self):
        loaded = replace(
            AppConfig(), content_max_bytes=8 * 1024 * 1024,
            content_cache_minutes=45,
        )
        with patch("nuochat.app.CopilotWorker"), patch("nuochat.app.QThread"), \
                patch("nuochat.app.ActivityStore"), patch("nuochat.app.SecretStore") as secrets, \
                patch("nuochat.app.load_config", return_value=loaded), \
                patch("nuochat.app.register_session_notifications", return_value=True), \
                patch.object(CopilotWindow, "_refresh_overview"):
            secrets.return_value.load_all.return_value = {}
            window = CopilotWindow()
        try:
            window.understand_content.setChecked(True)
            window.fetch_links.setChecked(False)
            window.understand_articles.setChecked(False)
            window.understand_files.setChecked(True)
            window.received_files_dir.setText("D:/received")
            window.auto_download_files.setChecked(True)
            window.content_timeout.setValue(25)
            window.content_max_chars.setValue(9000)
            window.content_max_items.setValue(4)
            window.article_max_pages.setValue(5)
            window.file_download_wait.setValue(12)
            config = window._collect_config()
            self.assertTrue(config.understand_content)
            self.assertFalse(config.fetch_links)
            self.assertFalse(config.understand_articles)
            self.assertTrue(config.understand_files)
            self.assertTrue(config.auto_download_files)
            self.assertEqual(config.received_files_dir, "D:/received")
            self.assertEqual(config.content_timeout, 25.0)
            self.assertEqual(config.content_max_chars, 9000)
            self.assertEqual(config.content_max_items, 4)
            self.assertEqual(config.article_max_pages, 5)
            self.assertEqual(config.file_download_wait, 12.0)
            self.assertEqual(config.content_max_bytes, 8 * 1024 * 1024)
            self.assertEqual(config.content_cache_minutes, 45)
        finally:
            window.save_timer.stop()
            window.save_feedback_timer.stop()
            window.close()
            window.deleteLater()
            self.app.processEvents()


class SaveFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = SaveHarness()

    def tearDown(self):
        self.window.save_timer.stop()
        self.window.save_feedback_timer.stop()
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_pending_changes_are_distinct_from_saved_state(self):
        self.window._schedule_save()
        self.assertTrue(self.window.save_timer.isActive())
        self.assertEqual(self.window.save_status.property("state"), "pending")
        self.assertIn("未保存", self.window.save_status.text())

    def test_manual_save_immediately_updates_button_and_status(self):
        with patch("nuochat.app.SecretStore"), patch("nuochat.app.save_config") as save:
            saved = self.window._save(silent=False)
        self.assertTrue(saved)
        save.assert_called_once()
        self.assertEqual(self.window.save_all_button.text(), "已保存")
        self.assertEqual(self.window.save_all_button.property("feedback"), "success")
        self.assertEqual(self.window.save_status.property("state"), "success")
        self.assertTrue(self.window.save_feedback_timer.isActive())
        self.window._restore_save_button()
        self.assertEqual(self.window.save_all_button.text(), "保存全部配置")

    def test_failed_save_is_visible_on_button_and_status(self):
        with patch("nuochat.app.SecretStore"), \
                patch("nuochat.app.save_config", side_effect=OSError("磁盘不可用")), \
                patch("nuochat.app.QMessageBox.warning") as warning:
            saved = self.window._save(silent=False)
        self.assertFalse(saved)
        warning.assert_called_once()
        self.assertEqual(self.window.save_all_button.text(), "保存失败")
        self.assertEqual(self.window.save_all_button.property("feedback"), "error")
        self.assertEqual(self.window.save_status.property("state"), "error")


class ActivityDetailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_detail_dialog_shows_recognized_and_model_input_without_secrets(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ActivityStore(Path(directory) / "stats.json")
            store.add(ActivityRecord(
                request_id="request-1",
                timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
                title="客户甲",
                reply="建议回复",
                source_text="客户问题",
                status="已发送",
                auto_send=True,
                had_image=False,
                model="test-model",
                context_messages=2,
                recognized_text="[客户/用户] secret-value\n客户问题",
                model_input="[01] system\n客服规则\n\n[02] user\n客户问题",
            ))
            window = ActivityDetailHarness(store)
            window._show_activity_detail()
            dialog = window.activity_detail_dialog
            tabs = dialog.findChild(QTabWidget)
            views = [tabs.widget(index) for index in range(tabs.count())]
            self.assertEqual(len(views), 3)
            self.assertIn("客户问题", views[0].toPlainText())
            self.assertNotIn("secret-value", views[0].toPlainText())
            self.assertIn("[02] user", views[1].toPlainText())
            self.assertIn("建议回复", views[2].toPlainText())
            dialog.close()
            window.close()
            window.deleteLater()
            self.app.processEvents()


class LimitsTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = LimitsTabHarness()

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_context_message_count_is_configurable(self):
        context = self.window.findChild(QSpinBox, "contextMessagesSpinBox")
        self.assertEqual(context.value(), 16)
        self.assertEqual(context.minimum(), 1)
        self.assertEqual(context.maximum(), 100)
        context.setValue(32)
        self.assertEqual(context.value(), 32)

    def test_display_awake_depends_on_sleep_inhibition(self):
        keep_awake = self.window.findChild(QCheckBox, "keepAwakeCheckBox")
        keep_display = self.window.findChild(QCheckBox, "keepDisplayAwakeCheckBox")
        pause_when_locked = self.window.findChild(QCheckBox, "pauseWhenLockedCheckBox")

        self.assertFalse(keep_awake.isChecked())
        self.assertFalse(keep_display.isChecked())
        self.assertFalse(keep_display.isEnabled())
        self.assertFalse(pause_when_locked.isChecked())
        pause_when_locked.setChecked(True)
        self.assertTrue(pause_when_locked.isChecked())
        keep_awake.setChecked(True)
        self.assertTrue(keep_display.isEnabled())

    def test_open_windows_signin_settings(self):
        button = self.window.findChild(QPushButton, "openSigninSettingsButton")
        with patch("nuochat.app.QDesktopServices.openUrl", return_value=True) as open_url:
            button.click()
        self.assertEqual(open_url.call_args.args[0].toString(), "ms-settings:signinoptions")

    def test_native_lock_event_pauses_worker(self):
        with patch("nuochat.app.session_change_state", return_value=WTS_SESSION_LOCK):
            self.window.nativeEvent("windows_generic_MSG", 123)
        self.window.worker.set_session_locked.assert_called_once_with(True)


if __name__ == "__main__":
    unittest.main()
