import os
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer, Qt, QUrl
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
    QScrollArea, QSpinBox, QTabWidget, QWidget,
)

from nuochat import __app_name__, __exe_name__, __version__
from nuochat.app import CopilotWindow
from nuochat.config import (
    AppConfig, DEFAULT_CHAT_PROMPT, PROMPT_TEMPLATES, load_model_config,
    save_model_config,
)
from nuochat.delivery import OutboundArtifact
from nuochat.power import WTS_SESSION_LOCK
from nuochat.stats import ActivityRecord, ActivityStore, MediaPreview
from nuochat.worker import ReplyDraft


class BrandingTests(unittest.TestCase):
    def test_product_name_is_bilingual(self):
        self.assertEqual(__app_name__, "NuoChat糯聊")
        self.assertEqual(__exe_name__, f"{__app_name__}-v{__version__}-windows-x64")
        self.assertTrue(__version__)

    def test_main_refuses_second_instance_without_creating_window(self):
        from nuochat.app import main

        with patch("nuochat.app.QApplication"), \
                patch("nuochat.app.InstanceLock") as lock_type, \
                patch("nuochat.app.QMessageBox.warning") as warning, \
                patch("nuochat.app.CopilotWindow") as window_type:
            lock_type.return_value.try_acquire.return_value = False
            with self.assertRaises(SystemExit) as caught:
                main()
            self.assertEqual(caught.exception.code, 0)
            window_type.assert_not_called()
            warning.assert_called_once()
            lock_type.return_value.release.assert_not_called()

    def test_main_refuses_legacy_instances_without_creating_window(self):
        from nuochat.app import main

        with patch("nuochat.app.QApplication"), \
                patch("nuochat.app.InstanceLock") as lock_type, \
                patch("nuochat.app.other_nuochat_window_pids", return_value=[1234]), \
                patch("nuochat.app.QMessageBox.warning") as warning, \
                patch("nuochat.app.CopilotWindow") as window_type:
            lock_type.return_value.try_acquire.return_value = True
            with self.assertRaises(SystemExit) as caught:
                main()
            self.assertEqual(caught.exception.code, 0)
            window_type.assert_not_called()
            warning.assert_called_once()
            self.assertIn("旧版本", warning.call_args.args[2])
            lock_type.return_value.release.assert_called()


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


class WorkflowDialogHarness(QMainWindow):
    _update_unread_queue = CopilotWindow._update_unread_queue
    _open_workflow = CopilotWindow._open_workflow
    _refresh_workflow = CopilotWindow._refresh_workflow
    _workflow_selected = CopilotWindow._workflow_selected
    _workflow_escape = CopilotWindow._workflow_escape
    _workflow_empty_html = CopilotWindow._workflow_empty_html
    _workflow_send_text = CopilotWindow._workflow_send_text
    _workflow_html = CopilotWindow._workflow_html
    _copy_workflow_input = CopilotWindow._copy_workflow_input
    _redact_secrets = CopilotWindow._redact_secrets

    def __init__(self, store):
        super().__init__()
        self.activity_store = store
        self.api_keys = {"primary": "secret-value"}
        self.dark_mode = False
        self.workflow_dialog = None

    def _build_task_tab(self):
        return QWidget()


class LimitsTabHarness(QMainWindow):
    _limits_tab = CopilotWindow._limits_tab
    _build_file_delivery_enabled = CopilotWindow._build_file_delivery_enabled
    _update_file_delivery_controls_state = CopilotWindow._update_file_delivery_controls_state
    _open_windows_signin_settings = CopilotWindow._open_windows_signin_settings
    nativeEvent = CopilotWindow.nativeEvent

    def __init__(self):
        super().__init__()
        self._loading = True
        self.file_delivery_enabled = self._build_file_delivery_enabled()
        self.setCentralWidget(self._limits_tab())
        self.worker = Mock()
        self._session_locked = False
        self.window_borders = Mock()
        self._update_window_borders = Mock()

    def _reset_limits(self):
        pass


class DraftReviewHarness(QMainWindow):
    _add_draft = CopilotWindow._add_draft
    _selected_draft = CopilotWindow._selected_draft
    _show_draft = CopilotWindow._show_draft
    _open_selected_file = CopilotWindow._open_selected_file
    _send = CopilotWindow._send

    def __init__(self):
        super().__init__()
        self.drafts = {}
        self.worker = Mock()
        self.file_allow_foreground = QCheckBox()
        self.draft_list = QListWidget(self)
        self.draft_list.currentRowChanged.connect(self._show_draft)
        self.draft_preview = QPlainTextEdit(self)
        self.open_file_button = QPushButton(self)
        self.fill_button = QPushButton(self)
        self.send_button = QPushButton(self)
        self.discard_button = QPushButton(self)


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


class PromptTabHarness(QMainWindow):
    _prompt_tab = CopilotWindow._prompt_tab
    _load_prompt_template = CopilotWindow._load_prompt_template

    def __init__(self):
        super().__init__()
        self.training_document_name = ""
        self.training_document_text = ""
        self._append_log = Mock()
        self._import_prompt_template = Mock()
        self._export_prompt_template = Mock()
        self._import_training_document = Mock()
        self._remove_training_document = Mock()
        self._open_work_dir = Mock()
        self.setCentralWidget(self._prompt_tab())


class ChannelsTabHarness(QMainWindow):
    _channels_tab = CopilotWindow._channels_tab
    _import_model_config = CopilotWindow._import_model_config
    _export_model_config = CopilotWindow._export_model_config

    def __init__(self):
        super().__init__()
        self.api_keys = {"primary": "saved-primary", "backup": "saved-backup"}
        self._append_log = Mock()
        self._save = Mock()
        self._test = Mock()
        self._clear_key = Mock()
        self.setCentralWidget(self._channels_tab())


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

    def test_settings_pages_scroll_without_expanding_dialog(self):
        dialog = self.window.settings_dialog
        self.assertEqual((dialog.width(), dialog.height()), (780, 620))
        self.assertLess(dialog.minimumSizeHint().height(), dialog.height())
        tabs = dialog.findChild(QTabWidget)
        for index, (_, page) in enumerate(self.window.settings_pages):
            scroll = tabs.widget(index)
            self.assertIsInstance(scroll, QScrollArea)
            self.assertTrue(scroll.widgetResizable())
            self.assertIs(scroll.widget(), page)
            self.assertEqual(scroll.frameShape(), QFrame.NoFrame)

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
            content_cache_minutes=45, file_delivery_enabled=False,
            auto_send_files=True, file_allow_foreground=True,
            file_code_lines=120, file_reply_chars=4500,
            file_max_bytes=3 * 1024 * 1024, file_max_items=4,
            file_retention_hours=48,
        )
        with patch("nuochat.app.CopilotWorker"), patch("nuochat.app.QThread"), \
                patch("nuochat.app.ActivityStore"), patch("nuochat.app.SecretStore") as secrets, \
                patch("nuochat.app.load_config", return_value=loaded), \
                patch("nuochat.app.save_config"), \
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
                window.file_delivery_enabled.setChecked(True)
                window.auto_send_files.setChecked(False)
                window.file_allow_foreground.setChecked(False)
                window.file_code_lines.setValue(150)
                window.file_reply_chars.setValue(6000)
                window.file_max_bytes_mb.setValue(2.5)
                window.file_max_items.setValue(2)
                window.file_retention_hours.setValue(72)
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
                self.assertTrue(config.file_delivery_enabled)
                self.assertFalse(config.auto_send_files)
                self.assertFalse(config.file_allow_foreground)
                self.assertEqual(config.file_code_lines, 150)
                self.assertEqual(config.file_reply_chars, 6000)
                self.assertEqual(config.file_max_bytes, round(2.5 * 1024 * 1024))
                self.assertEqual(config.file_max_items, 2)
                self.assertEqual(config.file_retention_hours, 72)
            finally:
                window.save_timer.stop()
                window.save_feedback_timer.stop()
                window.close()
                window.deleteLater()
                self.app.processEvents()


class PromptTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = PromptTabHarness()

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_assistant_name_accepts_group_nickname(self):
        self.assertEqual(self.window.assistant_name.placeholderText(), "例如：小柚")
        self.assertEqual(self.window.assistant_name.maxLength(), 100)
        self.window.assistant_name.setText("我的群昵称")
        self.assertEqual(self.window.assistant_name.text(), "我的群昵称")

    def test_template_selection_loads_immediately(self):
        self.assertEqual(self.window.prompt_template.itemText(0), "默认模板")
        self.assertEqual(self.window.prompt_template.itemData(0), DEFAULT_CHAT_PROMPT)
        self.assertFalse(any(
            button.text() == "载入模板"
            for button in self.window.findChildren(QPushButton)
        ))
        self.window.prompt_template.setCurrentIndex(1)
        self.assertEqual(
            self.window.system_prompt.toPlainText(),
            PROMPT_TEMPLATES[self.window.prompt_template.currentText()],
        )
        self.window.prompt_template.setCurrentIndex(0)
        self.assertEqual(self.window.system_prompt.toPlainText(), DEFAULT_CHAT_PROMPT)


class ChannelsTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = ChannelsTabHarness()

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_model_config_buttons_are_available(self):
        self.assertEqual(self.window.import_models_button.text(), "导入模型配置")
        self.assertEqual(self.window.export_models_button.text(), "导出模型配置")
        self.assertIn("API Key", self.window.import_models_button.toolTip())
        self.assertIn("API Key", self.window.export_models_button.toolTip())

    def test_import_model_config_updates_channels_without_touching_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models"
            config = AppConfig(
                base_url="https://primary.example/v1",
                model="primary-model",
                backup_base_url="https://backup.example/v1",
                backup_model="backup-model",
                fallback_base_url="https://fallback.example/v1",
                fallback_model="fallback-model",
            )
            target = save_model_config(path, config, "测试通道")
            self.window.api_key_input.setText("typed-primary")
            self.window.backup_key_input.setText("typed-backup")
            original_keys = dict(self.window.api_keys)
            with patch("nuochat.app.QFileDialog.getOpenFileName", return_value=(str(target), "")):
                self.window.import_models_button.click()
            self.assertEqual(self.window.base_url.text(), config.base_url)
            self.assertEqual(self.window.model.text(), config.model)
            self.assertEqual(self.window.backup_base_url.text(), config.backup_base_url)
            self.assertEqual(self.window.backup_model.text(), config.backup_model)
            self.assertEqual(self.window.fallback_base_url.text(), config.fallback_base_url)
            self.assertEqual(self.window.fallback_model.text(), config.fallback_model)
            self.assertEqual(self.window.api_key_input.text(), "typed-primary")
            self.assertEqual(self.window.backup_key_input.text(), "typed-backup")
            self.assertEqual(self.window.api_keys, original_keys)
            self.window._save.assert_called_once_with()

    def test_export_model_config_contains_only_current_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models"
            self.window.base_url.setText("https://primary.example/v1")
            self.window.model.setText("primary/model")
            self.window.backup_base_url.setText("https://backup.example/v1")
            self.window.backup_model.setText("backup-model")
            self.window.fallback_base_url.setText("")
            self.window.fallback_model.setText("")
            self.window.api_key_input.setText("must-not-export")
            with patch("nuochat.app.QFileDialog.getSaveFileName", return_value=(str(path), "")):
                self.window.export_models_button.click()
            target = path.with_name(path.name + ".nuochat-models.json")
            loaded = load_model_config(target)
            self.assertEqual(loaded.base_url, "https://primary.example/v1")
            self.assertEqual(loaded.model, "primary/model")
            self.assertEqual(loaded.backup_base_url, "https://backup.example/v1")
            self.assertEqual(loaded.backup_model, "backup-model")
            self.assertEqual(loaded.fallback_base_url, "")
            self.assertEqual(loaded.fallback_model, "")
            self.assertNotIn("must-not-export", target.read_text(encoding="utf-8"))

    def test_invalid_model_config_does_not_change_fields_or_save(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.nuochat-models.json"
            path.write_text("{", encoding="utf-8")
            self.window.base_url.setText("https://keep.example/v1")
            self.window.model.setText("keep-model")
            with patch("nuochat.app.QFileDialog.getOpenFileName", return_value=(str(path), "")), \
                    patch("nuochat.app.QMessageBox.warning") as warning:
                self.window.import_models_button.click()
            self.assertEqual(self.window.base_url.text(), "https://keep.example/v1")
            self.assertEqual(self.window.model.text(), "keep-model")
            self.window._save.assert_not_called()
            warning.assert_called_once()


class RunPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_file_delivery_switch_is_in_front_run_policy(self):
        with patch("nuochat.app.CopilotWorker"), patch("nuochat.app.QThread"), \
                patch("nuochat.app.ActivityStore"), patch("nuochat.app.SecretStore") as secrets, \
                patch("nuochat.app.load_config", return_value=AppConfig()), \
                patch("nuochat.app.save_config"), \
                patch("nuochat.app.register_session_notifications", return_value=True), \
                patch.object(CopilotWindow, "_refresh_overview"):
            secrets.return_value.load_all.return_value = {}
            window = CopilotWindow()
            try:
                run_boxes = [
                    box for box in window.findChildren(QGroupBox)
                    if box.title() == "运行策略"
                ]
                self.assertEqual(len(run_boxes), 1)
                run_box = run_boxes[0]
                enabled = run_box.findChild(QCheckBox, "fileDeliveryEnabledCheckBox")
                self.assertIs(enabled, window.file_delivery_enabled)
                self.assertEqual(enabled.text(), "长代码自动生成附件")
                self.assertTrue(enabled.isChecked())
                run_layout = run_box.layout()
                self.assertGreaterEqual(run_layout.indexOf(enabled), 0)
                self.assertLess(
                    run_layout.indexOf(enabled), run_layout.indexOf(window.auto_send),
                )

                limits_page = dict(window.settings_pages)["频率与连接"]
                self.assertIsNone(limits_page.findChild(
                    QCheckBox, "fileDeliveryEnabledCheckBox",
                ))

                enabled.setChecked(False)
                self.assertFalse(window._collect_config().file_delivery_enabled)
                self.assertFalse(window.auto_send_files.isEnabled())
                self.assertFalse(window.file_code_lines.isEnabled())
                enabled.setChecked(True)
                self.assertTrue(window._collect_config().file_delivery_enabled)
                self.assertTrue(window.auto_send_files.isEnabled())
                self.assertTrue(window.file_code_lines.isEnabled())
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


class WorkflowDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_workflow_entry_sits_beside_settings_and_not_inside_settings(self):
        with patch("nuochat.app.CopilotWorker"), patch("nuochat.app.QThread"), \
                patch("nuochat.app.ActivityStore"), patch("nuochat.app.SecretStore") as secrets, \
                patch("nuochat.app.save_config"), \
                patch("nuochat.app.register_session_notifications", return_value=True), \
                patch.object(CopilotWindow, "_refresh_overview"):
            secrets.return_value.load_all.return_value = {}
            window = CopilotWindow()
            try:
                self.assertIsNotNone(window.workflow_button)
                root_layout = window.workflow_button.parentWidget().layout()
                header = root_layout.itemAt(0).layout()
                index = header.indexOf(window.workflow_button)
                settings_index = header.indexOf(window.settings_button)
                self.assertGreaterEqual(index, 0)
                self.assertLess(index, settings_index)
                titles = [title for title, _ in window.settings_pages]
                self.assertNotIn("端到端工作流", titles)
            finally:
                window.save_timer.stop()
                window.save_feedback_timer.stop()
                window.close()
                window.deleteLater()
                self.app.processEvents()

    def test_workflow_dialog_shows_full_chain_without_secrets(self):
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
                visible_messages=6,
                context_limit=16,
                recognized_text="[客户/用户] secret-value\n客户问题",
                model_input="[01] system\n客服规则\n\n[02] user\n客户问题",
                content_summary="[链接] 课程 · 120 字符",
                channel_trace="主用：成功（test-model）",
            ))
            window = WorkflowDialogHarness(store)
            window._open_workflow()
            dialog = window.workflow_dialog
            document = window.workflow_view.document()
            text = document.toPlainText()
            self.assertIn("聊天采集", text)
            self.assertIn("本地 OCR", text)
            self.assertIn("上下文选择", text)
            self.assertIn("外部内容过滤", text)
            self.assertIn("实际模型输入", text)
            self.assertIn("模型通道尝试", text)
            self.assertIn("模型回复", text)
            self.assertIn("发送与结果", text)
            self.assertIn("客户问题", text)
            self.assertIn("建议回复", text)
            self.assertNotIn("secret-value", text)
            self.assertEqual(window.workflow_list.count(), 1)
            dialog.close()
            window.close()
            window.deleteLater()
            self.app.processEvents()

    def test_workflow_shows_ocr_media_thumbnail_and_sender(self):
        with tempfile.TemporaryDirectory() as directory:
            preview_path = Path(directory) / "frame.jpg"
            preview_path.write_bytes(b"jpeg-preview")
            store = ActivityStore(Path(directory) / "stats.json")
            store.add(ActivityRecord(
                request_id="media",
                timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
                title="项目群（4）",
                reply="建议回复",
                source_text="[群成员：李四·视频画面] 课程99元",
                status="待审核",
                auto_send=False,
                had_image=True,
                recognized_text="[群成员：李四·视频画面]\n课程99元",
                media_summary="群成员：李四·视频可见帧：课程99元",
                media_previews=(MediaPreview(
                    str(preview_path), "video", "李四", "课程99元",
                ),),
            ))
            window = WorkflowDialogHarness(store)
            window._open_workflow()
            text = window.workflow_view.document().toPlainText()
            self.assertIn("OCR 媒体采集", text)
            self.assertIn("群成员：李四", text)
            self.assertIn("视频可见帧", text)
            self.assertIn("课程99元", text)
            self.assertIn(preview_path.as_uri(), window.workflow_view.toHtml())
            window.workflow_dialog.close()
            window.close()
            window.deleteLater()
            self.app.processEvents()

    def test_old_record_is_marked_as_missing_instead_of_fabricated(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ActivityStore(Path(directory) / "stats.json")
            store.add(ActivityRecord(
                request_id="old",
                timestamp="2026-01-01T00:00:00+00:00",
                title="旧客户",
                reply="",
                source_text="",
                status="生成失败",
                auto_send=False,
                had_image=False,
            ))
            window = WorkflowDialogHarness(store)
            window._open_workflow()
            text = window.workflow_view.document().toPlainText()
            self.assertIn("旧记录未保存", text)
            self.assertIn("生成失败", text)
            window.workflow_dialog.close()
            window.close()
            window.deleteLater()
            self.app.processEvents()


class DraftReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = DraftReviewHarness()
        self.artifact = OutboundArtifact(
            Path("D:/tmp/demo.py"), "demo.py", 7, "0" * 64, "python",
        )
        self.draft = ReplyDraft(
            "request-1", "wechat:1:2", "客户甲", "说明。", "客户问题",
            artifacts=(self.artifact,), next_step=1,
        )

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_attachment_draft_shows_summary_progress_and_open_action(self):
        self.window._add_draft(self.draft)
        self.assertIn("· 附件", self.window.draft_list.currentItem().text())
        preview = self.window.draft_preview.toPlainText()
        self.assertIn("demo.py（7 B）", preview)
        self.assertIn("发送进度：已完成 1/2 个步骤", preview)
        self.assertTrue(self.window.open_file_button.isEnabled())
        self.assertFalse(self.window.fill_button.isEnabled())
        self.assertEqual(self.window.send_button.text(), "确认发送")

    def test_uncertain_attachment_requires_confirmation_before_retry(self):
        self.window._add_draft(replace(self.draft, uncertain_step=1))
        self.assertIn("附件可能已经发送", self.window.draft_preview.toPlainText())
        self.assertEqual(self.window.send_button.text(), "核对后重试")
        with patch("nuochat.app.QMessageBox.question", return_value=QMessageBox.No) as question:
            self.window._send()
        self.assertIn("核对后重试", question.call_args.args[1])
        self.window.worker.retry_draft.assert_not_called()
        self.window.worker.send_draft.assert_not_called()

        with patch("nuochat.app.QMessageBox.question", return_value=QMessageBox.Yes):
            self.window._send()
        self.window.worker.retry_draft.assert_called_once_with("request-1")
        self.window.worker.send_draft.assert_not_called()

    def test_normal_send_confirmation_lists_attachment_and_focus_warning(self):
        self.window.file_allow_foreground.setChecked(True)
        self.window._add_draft(self.draft)
        with patch("nuochat.app.QMessageBox.question", return_value=QMessageBox.Yes) as question:
            self.window._send()
        detail = question.call_args.args[2]
        self.assertIn("1 个附件", detail)
        self.assertIn("demo.py（7 B）", detail)
        self.assertIn("临时切换焦点", detail)
        self.window.worker.send_draft.assert_called_once_with("request-1")
        self.window.worker.retry_draft.assert_not_called()

    def test_open_selected_file_uses_local_artifact_path(self):
        self.window._add_draft(self.draft)
        with patch("nuochat.app.QDesktopServices.openUrl", return_value=True) as open_url:
            self.window._open_selected_file()
        url = open_url.call_args.args[0]
        self.assertIsInstance(url, QUrl)
        self.assertTrue(url.isLocalFile())
        self.assertEqual(Path(url.toLocalFile()), self.artifact.path)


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

    def test_file_delivery_controls_have_safe_opt_ins_and_ranges(self):
        enabled = self.window.file_delivery_enabled
        auto_send = self.window.findChild(QCheckBox, "autoSendFilesCheckBox")
        foreground = self.window.findChild(QCheckBox, "fileAllowForegroundCheckBox")
        lines = self.window.findChild(QSpinBox, "fileCodeLinesSpinBox")
        chars = self.window.findChild(QSpinBox, "fileReplyCharsSpinBox")
        items = self.window.findChild(QSpinBox, "fileMaxItemsSpinBox")
        retention = self.window.findChild(QSpinBox, "fileRetentionHoursSpinBox")
        self.assertIsNotNone(enabled)
        self.assertTrue(enabled.isChecked())
        self.assertFalse(auto_send.isChecked())
        self.assertFalse(foreground.isChecked())
        self.assertEqual((lines.minimum(), lines.maximum()), (10, 500))
        self.assertEqual((chars.minimum(), chars.maximum()), (500, 20_000))
        self.assertEqual((items.minimum(), items.maximum()), (1, 5))
        self.assertEqual((retention.minimum(), retention.maximum()), (1, 720))

        for control in (auto_send, foreground, lines, chars, items, retention):
            self.assertTrue(control.isEnabled())
        enabled.setChecked(False)
        for control in (auto_send, foreground, lines, chars, items, retention):
            self.assertFalse(control.isEnabled())
        enabled.setChecked(True)
        for control in (auto_send, foreground, lines, chars, items, retention):
            self.assertTrue(control.isEnabled())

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
        self.assertTrue(self.window._session_locked)
        self.window._update_window_borders.assert_called_once_with()


class OverviewHarness(QMainWindow):
    _build_overview = CopilotWindow._build_overview
    _refresh_overview = CopilotWindow._refresh_overview
    _open_workflow = CopilotWindow._open_workflow
    _format_count = staticmethod(CopilotWindow._format_count)
    _format_age = staticmethod(CopilotWindow._format_age)
    _format_record_time = staticmethod(CopilotWindow._format_record_time)

    def __init__(self, store, pending=()):
        super().__init__()
        self.activity_store = store
        self.pending_activity_ids = set(pending)
        self.dark_mode = False
        self.workflow_dialog = None
        self.setCentralWidget(self._build_overview())


class OverviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def record(self, request_id, title="客户甲", status="已发送", auto_send=True,
               timestamp=None, tokens=1200):
        return ActivityRecord(
            request_id=request_id,
            timestamp=timestamp or datetime.now().astimezone().isoformat(timespec="seconds"),
            title=title,
            reply="建议回复",
            source_text="客户问题",
            status=status,
            auto_send=auto_send,
            had_image=False,
            prompt_tokens=tokens - 200,
            completion_tokens=200,
            total_tokens=tokens,
            model="test-model",
        )

    def test_cards_show_customers_auto_ratio_and_backlog(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ActivityStore(Path(directory) / "stats.json")
            now = datetime.now().astimezone()
            store.add(self.record("one", auto_send=True))
            store.add(self.record("two", auto_send=False))
            store.add(self.record(
                "three", title="客户乙", status="待审核",
                timestamp=(now - timedelta(minutes=25)).isoformat(timespec="seconds")))
            harness = OverviewHarness(store, ["three"])
            try:
                harness._refresh_overview()
                self.assertEqual(harness.stat_customers.text(), "2")
                self.assertEqual(harness.stat_customers_sub.text(), "回复 3 条")
                self.assertEqual(harness.stat_sent.text(), "2")
                self.assertEqual(harness.stat_auto.text(), "50%")
                self.assertEqual(harness.stat_auto_sub.text(), "1 / 2 条")
                self.assertEqual(harness.stat_pending.text(), "1")
                self.assertIn("25 分钟", harness.stat_pending_sub.text())
                self.assertFalse(harness.overview_alert.isHidden())
                self.assertIn("待处理", harness.overview_alert.text())
            finally:
                harness.close()

    def test_quiet_overview_hides_alert_and_counts_recent_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ActivityStore(Path(directory) / "stats.json")
            store.add(self.record("one", tokens=1380))
            harness = OverviewHarness(store)
            try:
                harness._refresh_overview()
                self.assertTrue(harness.overview_alert.isHidden())
                self.assertEqual(harness.stat_tokens.text(), "1.4k")
                self.assertIn("近 7 日发送 1 条", harness.trend_caption.text())
                self.assertEqual(harness.activity_list.count(), 1)
            finally:
                harness.close()

    def test_count_and_age_formatting(self):
        self.assertEqual(CopilotWindow._format_count(0), "0")
        self.assertEqual(CopilotWindow._format_count(999), "999")
        self.assertEqual(CopilotWindow._format_count(1380), "1.4k")
        self.assertEqual(CopilotWindow._format_count(43210), "43k")
        self.assertEqual(CopilotWindow._format_age(0.4), "不到 1 分钟")
        self.assertEqual(CopilotWindow._format_age(25), "25 分钟")
        self.assertEqual(CopilotWindow._format_age(90), "1.5 小时")


if __name__ == "__main__":
    unittest.main()
