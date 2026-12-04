import html
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, QThread, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QBrush, QColor, QDesktopServices, QIcon, QPainter, QPalette, QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QTabWidget, QTextBrowser,
    QTextEdit, QVBoxLayout, QWidget,
)

from . import __app_name__, __version__
from .chat import TEST_CHAT_TITLE
from .config import (
    DEFAULT_CHAT_PROMPT, MAX_PROMPT_TEMPLATE_CHARS, MODEL_CONFIG_SUFFIX,
    PROMPT_TEMPLATE_SUFFIX, PROMPT_TEMPLATES, AppConfig, append_local_template,
    default_config_path, load_local_templates,
    load_config, load_model_config, load_prompt_template, save_config,
    save_model_config, save_prompt_template,
)
from .instance import InstanceLock, other_nuochat_window_pids
from .secrets import SecretStore
from .stats import PENDING_STATUSES, ActivityStore, default_stats_path
from .power import (
    WTS_SESSION_LOCK, WTS_SESSION_UNLOCK, register_session_notifications,
    session_change_state, unregister_session_notifications,
)
from .training import MAX_TRAINING_CHARS, load_training_document
from .workdata import ensure_work_dir, work_dir
from .scheduler import (
    BROADCAST_MAX_GROUPS, BROADCAST_MAX_ORDERS, DEFAULT_SOURCE,
    GROUP_LIMIT_HARD, ORDER_LIMIT_HARD, Scheduler, TaskConfig, new_task_id,
)
from .window_border import WindowBorderManager, instance_icon
from .worker import CopilotWorker


THEME_COLORS = {
    False: {
        "window": "#f3f6f4", "surface": "#ffffff", "surface_alt": "#f4f9f6",
        "input": "#fbfdfb", "border": "#dce5df", "input_border": "#cbd8d0",
        "text": "#18231e", "muted": "#63736b", "title": "#174c37",
        "accent": "#256c4e", "accent_hover": "#1d5b41", "accent_text": "#ffffff",
        "selected": "#e3efe8", "selected_text": "#174c37", "item_border": "#edf2ef",
        "status_bg": "#e3efe8", "status_text": "#215a42",
        "warning_bg": "#f7ead7", "warning_text": "#805b21",
        "disabled": "#aebdb4", "disabled_text": "#78867e",
        "version_bg": "#e3efe8", "version_text": "#4a6b5b",
        "tab_bg": "#e8efea", "scroll_track": "#edf2ef", "scroll_handle": "#b8c8be",
    },
    True: {
        "window": "#161b18", "surface": "#202722", "surface_alt": "#27312a",
        "input": "#1b221d", "border": "#35433a", "input_border": "#3d4b41",
        "text": "#e8efea", "muted": "#9aaba0", "title": "#8bd3ab",
        "accent": "#57b786", "accent_hover": "#49a575", "accent_text": "#102219",
        "selected": "#2f5d43", "selected_text": "#dff5e7", "item_border": "#2a352d",
        "status_bg": "#233c2e", "status_text": "#a9e0be",
        "warning_bg": "#473823", "warning_text": "#f2cd8a",
        "disabled": "#39443d", "disabled_text": "#738078",
        "version_bg": "#263d30", "version_text": "#a9e0be",
        "tab_bg": "#1a211c", "scroll_track": "#161b18", "scroll_handle": "#3a493f",
    },
}


def build_stylesheet(dark_mode=False):
    colors = THEME_COLORS[bool(dark_mode)]
    return f"""
        QMainWindow, QDialog, QWidget {{ background: {colors['window']}; color: {colors['text']}; }}
        QGroupBox {{ background: {colors['surface']}; border: 1px solid {colors['border']};
                     border-radius: 8px; margin-top: 10px; padding: 12px; font-weight: 600; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 4px;
                           color: {colors['title']}; }}
        QLabel#title {{ font-size: 23px; font-weight: 700; color: {colors['title']}; }}
        QLabel#version {{ color: {colors['version_text']}; background: {colors['version_bg']};
                         border-radius: 9px; padding: 2px 8px; font-size: 12px; font-weight: 600; }}
        QLabel#subtitle, QLabel#hint {{ color: {colors['muted']}; }}
        QLabel#status {{ background: {colors['status_bg']}; border-radius: 6px; padding: 9px;
                        color: {colors['status_text']}; font-weight: 600; }}
        QLabel#status[connected="true"] {{ background: {colors['status_bg']};
                                          color: {colors['status_text']}; }}
        QLabel#status[connected="false"] {{ background: {colors['warning_bg']};
                                           color: {colors['warning_text']}; }}
        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit, QTextBrowser {{
            background: {colors['input']}; border: 1px solid {colors['input_border']};
            border-radius: 5px; padding: 5px; selection-background-color: {colors['accent']};
            selection-color: {colors['accent_text']}; }}
        QComboBox QAbstractItemView {{ background: {colors['surface']}; color: {colors['text']};
                                      border: 1px solid {colors['border']};
                                      selection-background-color: {colors['selected']};
                                      selection-color: {colors['selected_text']}; }}
        QPushButton {{ background: {colors['accent']}; color: {colors['accent_text']}; border: 0;
                      border-radius: 5px; padding: 7px 16px; min-height: 22px; font-weight: 600; }}
        QPushButton:hover {{ background: {colors['accent_hover']}; }}
        QPushButton:pressed {{ background: {colors['accent_hover']}; }}
        QPushButton:disabled {{ background: {colors['disabled']}; color: {colors['disabled_text']}; }}
        QPushButton#themeButton {{ background: transparent; color: {colors['muted']};
                                  border: 1px solid {colors['border']}; padding: 6px 12px; }}
        QPushButton#themeButton:hover {{ background: {colors['surface_alt']}; color: {colors['text']}; }}
        QPushButton#themeButton:checked {{ background: {colors['selected']};
                                          color: {colors['title']}; border-color: {colors['accent']}; }}
        QPushButton#workflowButton {{ background: transparent; color: {colors['title']};
                                     border: 1px solid {colors['input_border']}; }}
        QPushButton#workflowButton:hover {{ background: {colors['surface_alt']};
                                           border-color: {colors['accent']}; }}
        QLabel#saveStatus[state="success"] {{ color: {colors['accent']}; font-weight: 600; }}
        QLabel#saveStatus[state="error"] {{ color: {colors['warning_text']}; font-weight: 600; }}
        QPushButton#saveAllButton[feedback="success"] {{ background: {colors['accent']}; }}
        QPushButton#saveAllButton[feedback="error"] {{ background: {colors['warning_text']}; }}
        QCheckBox {{ spacing: 6px; }}
        QFrame#statCard {{ background: {colors['surface_alt']}; border: 1px solid {colors['border']};
                          border-radius: 7px; }}
        QFrame#taskCard {{ background: {colors['surface_alt']}; border: 1px solid {colors['border']};
                          border-radius: 7px; }}
        QPushButton#primaryButton {{ background: {colors['accent']}; color: {colors['accent_text']}; }}
        QLabel#statCaption {{ color: {colors['muted']}; font-size: 12px; }}
        QLabel#statValue {{ color: {colors['title']}; font-size: 20px; font-weight: 700; }}
        QLabel#statSub {{ color: {colors['muted']}; font-size: 11px; }}
        QLabel#overviewAlert {{ background: {colors['warning_bg']}; color: {colors['warning_text']};
                               border-radius: 6px; padding: 5px 9px; font-size: 12px; }}
        QListWidget {{ background: {colors['input']}; border: 1px solid {colors['border']};
                      border-radius: 6px; }}
        QListWidget::item {{ padding: 5px 7px; border-bottom: 1px solid {colors['item_border']}; }}
        QListWidget::item:hover {{ background: {colors['surface_alt']}; }}
        QListWidget::item:selected {{ background: {colors['selected']}; color: {colors['selected_text']}; }}
        QTabWidget::pane {{ border: 1px solid {colors['border']}; background: {colors['surface']}; }}
        QTabBar::tab {{ background: {colors['tab_bg']}; color: {colors['muted']};
                       padding: 8px 14px; border: 1px solid {colors['border']};
                       border-bottom: none; border-top-left-radius: 5px; border-top-right-radius: 5px; }}
        QTabBar::tab:selected {{ background: {colors['surface']}; color: {colors['title']}; }}
        QTabBar::tab:hover {{ color: {colors['text']}; }}
        QScrollBar:vertical {{ background: {colors['scroll_track']}; width: 12px; margin: 0; }}
        QScrollBar::handle:vertical {{ background: {colors['scroll_handle']};
                                      min-height: 24px; border-radius: 5px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
        QScrollBar:horizontal {{ background: {colors['scroll_track']}; height: 12px; margin: 0; }}
        QScrollBar::handle:horizontal {{ background: {colors['scroll_handle']};
                                        min-width: 24px; border-radius: 5px; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; }}
        QSplitter::handle {{ background: {colors['border']}; }}
        QToolTip {{ background: {colors['surface_alt']}; color: {colors['text']};
                    border: 1px solid {colors['border']}; padding: 4px; }}
    """


def build_palette(dark_mode=False):
    app = QApplication.instance()
    palette = app.style().standardPalette() if app is not None else QPalette()
    if not dark_mode:
        return palette
    colors = THEME_COLORS[True]
    roles = {
        QPalette.Window: "window", QPalette.Base: "input", QPalette.AlternateBase: "surface_alt",
        QPalette.WindowText: "text", QPalette.Text: "text", QPalette.Button: "surface_alt",
        QPalette.ButtonText: "text", QPalette.Highlight: "accent",
        QPalette.HighlightedText: "accent_text", QPalette.ToolTipBase: "surface_alt",
        QPalette.ToolTipText: "text", QPalette.PlaceholderText: "muted", QPalette.Link: "title",
        QPalette.LinkVisited: "title", QPalette.Light: "surface", QPalette.Midlight: "border",
        QPalette.Mid: "input_border", QPalette.Dark: "window", QPalette.Shadow: "window",
    }
    for role, name in roles.items():
        palette.setColor(role, QColor(colors[name]))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText, QPalette.PlaceholderText):
        palette.setColor(QPalette.Disabled, role, QColor(colors["disabled_text"]))
    palette.setColor(QPalette.Disabled, QPalette.Base, QColor(colors["window"]))
    palette.setColor(QPalette.Disabled, QPalette.Button, QColor(colors["disabled"]))
    return palette


def apply_theme(app, dark_mode=False):
    if app is None:
        return
    app.setPalette(build_palette(bool(dark_mode)))
    app.setStyleSheet(build_stylesheet(bool(dark_mode)))


class TrendBars(QWidget):
    """近 7 日发送量迷你柱状图；最后一根高亮为今天，无坐标轴。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._values = []
        self._labels = []
        self._accent = QColor("#57b786")
        self._muted = QColor("#9aaba0")
        self.setFixedHeight(28)
        self.setFixedWidth(200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_series(self, values, labels=None, accent="#57b786", muted="#9aaba0"):
        self._values = [max(0, int(value)) for value in values]
        self._labels = list(labels or [])
        self._accent = QColor(accent)
        self._muted = QColor(muted)
        if len(self._labels) == len(self._values) and self._labels:
            self.setToolTip("\n".join(
                f"{label}：{value} 条"
                for label, value in zip(self._labels, self._values)))
        else:
            self.setToolTip("")
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        try:
            values = self._values
            if not values:
                return
            width = float(self.width())
            height = float(self.height())
            gap = 4.0
            bar_width = max(3.0, (width - gap * (len(values) - 1)) / len(values))
            peak = max(values) or 1
            base = height - 1.0
            painter.setPen(Qt.NoPen)
            for index, value in enumerate(values):
                bar_height = max(2.0, (value / peak) * (height - 6))
                color = QColor(self._accent if value > 0 else self._muted)
                if index != len(values) - 1:
                    color.setAlpha(110)
                painter.setBrush(color)
                painter.drawRoundedRect(
                    QRectF(index * (bar_width + gap), base - bar_height, bar_width, bar_height),
                    2, 2,
                )
        finally:
            painter.end()


class CopilotWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        icon = Path(__file__).resolve().parents[1] / "assets" / "icon.ico"
        self.setWindowIcon(QIcon(str(icon)) if icon.exists() else QIcon())
        self.setWindowTitle(f"{__app_name__} {__version__} · 桌面智能客服")
        self.setMinimumSize(920, 700)
        available = QApplication.primaryScreen().availableGeometry()
        width = max(self.minimumWidth(), min(1040, available.width() - 80))
        height = max(self.minimumHeight(), min(820, available.height() - 100))
        self.resize(width, height)
        self.move(
            available.x() + (available.width() - width) // 2,
            available.y() + (available.height() - height) // 2,
        )
        self.instances = []
        self.drafts = {}
        self.api_keys = {}
        self.selected_instance_id = ""
        self.training_document_name = ""
        self.training_document_text = ""
        self.activity_store = ActivityStore()
        self.pending_activity_ids = self._restore_pending_ids()
        self.settings_dialog = None
        self.workflow_dialog = None
        self.dark_mode = False
        self._connected = False
        self._session_locked = False
        self._base_config = AppConfig()
        self.window_borders = WindowBorderManager(self)
        self.scheduler = Scheduler(parent=self)
        self.scheduler.set_dispatch(self._dispatch_broadcast)
        # 自动回复优先：有待发的自动回复时，定时任务让路。
        self.scheduler.set_busy_checker(
            lambda: bool(getattr(self.worker, "pending_sends", None)))
        self.scheduler.signals.task_started.connect(self._task_started)
        self.scheduler.signals.task_finished.connect(self._task_finished)
        self.scheduler.signals.message.connect(
            lambda text: self._append_log("定时任务", text))
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(700)
        self.save_timer.timeout.connect(self._save_silently)
        self.save_feedback_timer = QTimer(self)
        self.save_feedback_timer.setSingleShot(True)
        self.save_feedback_timer.setInterval(1800)
        self.save_feedback_timer.timeout.connect(self._restore_save_button)
        self._loading = True
        self.worker = CopilotWorker()
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.signals.instances.connect(self._set_instances)
        self.worker.signals.status.connect(self._set_status)
        self.worker.signals.log.connect(self._append_log)
        self.worker.signals.draft.connect(self._add_draft)
        self.worker.signals.draft_resolved.connect(self._resolve_draft)
        self.worker.signals.activity.connect(self._record_activity)
        self.worker.signals.unread_queue.connect(self._update_unread_queue)
        self.worker.signals.activity_resolved.connect(self._resolve_activity)
        self.worker.signals.sent.connect(lambda title, _: self._set_status(f"已发送：{title}"))
        self.worker.signals.connected.connect(self._set_connected)
        self._build_ui()
        self._load()
        self._update_window_borders()
        self._session_notifications_registered = register_session_notifications(self.winId())
        if not self._session_notifications_registered:
            self._append_log("系统", "无法注册 Windows 锁屏通知，锁屏自动暂停不可用")
        self.thread.start()
        self.worker.configure(self._collect_config(), self.api_keys)
        self.worker.signals.broadcast_result.connect(self._broadcast_result)
        self.scheduler.start()

    def nativeEvent(self, eventType, message):
        if eventType == "windows_generic_MSG":
            state = session_change_state(message)
            if state == WTS_SESSION_LOCK:
                self._session_locked = True
                self._update_window_borders()
                self.worker.set_session_locked(True)
            elif state == WTS_SESSION_UNLOCK:
                self._session_locked = False
                self._update_window_borders()
                self.worker.set_session_locked(False)
        return False, 0

    def _build_file_delivery_enabled(self):
        checkbox = QCheckBox("长代码自动生成附件")
        checkbox.setObjectName("fileDeliveryEnabledCheckBox")
        checkbox.setToolTip("完整代码、脚本、Word 文档和多文件回复优先生成本地附件，并进入人工审核")
        checkbox.setChecked(AppConfig().file_delivery_enabled)
        return checkbox

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        if not self.windowIcon().isNull():
            logo = QLabel()
            logo.setPixmap(self.windowIcon().pixmap(46, 46))
            logo.setFixedSize(46, 46)
            header.addWidget(logo)
        title = QLabel(__app_name__)
        title.setObjectName("title")
        version = QLabel(f"v{__version__}")
        version.setObjectName("version")
        version.setToolTip(f"{__app_name__} {__version__}")
        subtitle = QLabel("本地 OCR  ·  大模型回复  ·  人工审核")
        subtitle.setObjectName("subtitle")
        header.addWidget(title)
        header.addWidget(version, 0, Qt.AlignVCenter)
        header.addWidget(subtitle)
        header.addStretch()
        self.dark_mode_button = QPushButton("深色模式")
        self.dark_mode_button.setObjectName("themeButton")
        self.dark_mode_button.setCheckable(True)
        self.dark_mode_button.setToolTip("切换深色/浅色界面，选择会自动保存")
        self.dark_mode_button.toggled.connect(self._dark_mode_toggled)
        header.addWidget(self.dark_mode_button)
        self.settings_button = QPushButton("设置")
        self.settings_button.clicked.connect(self._open_settings)
        self.workflow_button = QPushButton("工作台")
        self.workflow_button.setObjectName("workflowButton")
        self.workflow_button.setToolTip("查看聊天采集、OCR、外部内容、模型输入、通道切换和最终发送的完整链路")
        self.workflow_button.clicked.connect(self._open_workflow)
        header.addWidget(self.workflow_button)
        header.addWidget(self.settings_button)
        layout.addLayout(header)

        self.status = QLabel("正在初始化…")
        self.status.setObjectName("status")
        self.status.setProperty("connected", False)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        top = QHBoxLayout()
        instance_box = QGroupBox("聊天窗口")
        instance_form = QVBoxLayout(instance_box)
        instance_row = QHBoxLayout()
        self.instance_combo = QComboBox()
        self.instance_combo.setMinimumWidth(300)
        self.refresh_button = QPushButton("刷新")
        self.scan_button = QPushButton("立即扫描")
        self.pause_button = QPushButton("暂停监听")
        instance_row.addWidget(self.instance_combo, 1)
        instance_row.addWidget(self.refresh_button)
        instance_row.addWidget(self.scan_button)
        instance_row.addWidget(self.pause_button)
        instance_form.addLayout(instance_row)
        hint = QLabel("只处理选中的聊天窗口。实例关闭或重启后会停止，不会自动改选其他账号。")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        instance_form.addWidget(hint)
        top.addWidget(instance_box, 1)

        run_box = QGroupBox("运行策略")
        run_form = QGridLayout(run_box)
        run_form.setHorizontalSpacing(10)
        run_form.setVerticalSpacing(6)
        self.monitoring = QCheckBox("启用监听与采集")
        self.auto_switch = QCheckBox("自动处理未读消息")
        self.file_delivery_enabled = self._build_file_delivery_enabled()
        self.auto_send = QCheckBox("自动发送模型回复（高风险）")
        self.reply_groups = QCheckBox("允许回复群聊")
        self.skip_system = QCheckBox("跳过系统会话")
        self.monitoring.setChecked(True)
        self.auto_send.setChecked(False)
        self.reply_groups.setChecked(True)
        self.skip_system.setChecked(True)
        self.auto_send.stateChanged.connect(self._auto_send_changed)
        for index, checkbox in enumerate((self.monitoring, self.auto_switch,
                                          self.file_delivery_enabled, self.auto_send,
                                          self.reply_groups, self.skip_system)):
            run_form.addWidget(checkbox, index // 2, index % 2)
        top.addWidget(run_box)
        layout.addLayout(top)

        self.settings_pages = (
            ("模型通道", self._channels_tab()),
            ("客服话术", self._prompt_tab()),
            ("频率与连接", self._limits_tab()),
            ("内容理解", self._content_tab()),
            ("安全说明", self._safety_tab()),
        )

        overview = self._build_overview()

        review = QGroupBox("待审核回复")
        review_layout = QHBoxLayout(review)
        left = QVBoxLayout()
        self.draft_list = QListWidget()
        self.draft_list.currentRowChanged.connect(self._show_draft)
        left.addWidget(self.draft_list)
        review_layout.addLayout(left, 1)
        right = QVBoxLayout()
        self.draft_preview = QPlainTextEdit()
        self.draft_preview.setReadOnly(True)
        self.draft_preview.setPlaceholderText("收到新消息后，模型回复会出现在这里。")
        right.addWidget(self.draft_preview, 1)
        buttons = QHBoxLayout()
        self.open_file_button = QPushButton("打开附件")
        self.fill_button = QPushButton("填入聊天窗口")
        self.send_button = QPushButton("确认发送")
        self.discard_button = QPushButton("丢弃")
        self.open_file_button.setEnabled(False)
        self.fill_button.setEnabled(False)
        self.send_button.setEnabled(False)
        self.discard_button.setEnabled(False)
        self.open_file_button.clicked.connect(self._open_selected_file)
        self.fill_button.clicked.connect(self._fill)
        self.send_button.clicked.connect(self._send)
        self.discard_button.clicked.connect(self._discard)
        buttons.addWidget(self.open_file_button)
        buttons.addWidget(self.fill_button)
        buttons.addWidget(self.send_button)
        buttons.addWidget(self.discard_button)
        buttons.addStretch()
        right.addLayout(buttons)
        review_layout.addLayout(right, 2)

        logs = QGroupBox("运行日志")
        log_layout = QVBoxLayout(logs)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(800)
        self.log.setMinimumHeight(64)
        log_layout.addWidget(self.log)

        main_splitter = QSplitter(Qt.Vertical)
        main_splitter.setChildrenCollapsible(False)
        main_splitter.addWidget(overview)
        main_splitter.addWidget(review)
        main_splitter.addWidget(logs)
        main_splitter.setStretchFactor(0, 2)
        main_splitter.setStretchFactor(1, 2)
        main_splitter.setStretchFactor(2, 1)
        main_splitter.setSizes([268, 180, 78])
        layout.addWidget(main_splitter, 1)
        self._refresh_overview()

        apply_theme(QApplication.instance(), self.dark_mode)

    def _apply_theme(self):
        self.dark_mode_button.blockSignals(True)
        try:
            self.dark_mode_button.setChecked(self.dark_mode)
            self.dark_mode_button.setText("浅色模式" if self.dark_mode else "深色模式")
            self.dark_mode_button.setToolTip(
                "点击切换为浅色界面，选择会自动保存" if self.dark_mode
                else "点击切换为深色界面，选择会自动保存"
            )
        finally:
            self.dark_mode_button.blockSignals(False)
        apply_theme(QApplication.instance(), self.dark_mode)
        self._apply_windows_title_bar_theme()
        if getattr(self, "workflow_dialog", None) is not None \
                and self.workflow_dialog.isVisible():
            self._refresh_workflow()

    def _apply_windows_title_bar_theme(self):
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes

            value = ctypes.c_int(1 if self.dark_mode else 0)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                wintypes.HWND(int(self.winId())), 20, ctypes.byref(value), ctypes.sizeof(value),
            )
        except (AttributeError, OSError):
            pass

    def _dark_mode_toggled(self, checked):
        if self._loading:
            return
        self.dark_mode = bool(checked)
        self._apply_theme()
        self._schedule_save()

    def _channels_tab(self):
        widget = QWidget()
        form = QFormLayout(widget)
        form.setContentsMargins(10, 10, 14, 10)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(9)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.base_url = QLineEdit()
        self.base_url.setPlaceholderText("https://api.openai.com/v1")
        self.model = QLineEdit()
        self.model.setPlaceholderText("gpt-4o-mini")
        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.api_key_input.setPlaceholderText("留空表示保持已加密保存的密钥")
        self.backup_base_url = QLineEdit()
        self.backup_base_url.setPlaceholderText("可选，主用通道失败时自动切换")
        self.backup_model = QLineEdit()
        self.backup_model.setPlaceholderText("可选，例如 deepseek-chat")
        self.backup_key_input = QLineEdit()
        self.backup_key_input.setEchoMode(QLineEdit.Password)
        self.backup_key_input.setPlaceholderText("留空表示保持已加密保存的密钥")
        self.fallback_base_url = QLineEdit()
        self.fallback_base_url.setPlaceholderText("可选，备用也失败时的最后通道")
        self.fallback_model = QLineEdit()
        self.fallback_model.setPlaceholderText("可选，例如 qwen-plus")
        self.fallback_key_input = QLineEdit()
        self.fallback_key_input.setEchoMode(QLineEdit.Password)
        self.fallback_key_input.setPlaceholderText("留空表示保持已加密保存的密钥")
        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.import_models_button = QPushButton("导入模型配置")
        self.import_models_button.setToolTip("导入主用、备用、兜底通道的 Base URL 和模型名称，不包含 API Key")
        self.export_models_button = QPushButton("导出模型配置")
        self.export_models_button.setToolTip("导出当前模型通道为本地 JSON，不包含 API Key")
        self.save_button = QPushButton("保存设置与密钥")
        self.test_button = QPushButton("测试连接")
        self.clear_key_button = QPushButton("清除密钥")
        action_row.addWidget(self.import_models_button)
        action_row.addWidget(self.export_models_button)
        action_row.addWidget(self.save_button)
        action_row.addWidget(self.test_button)
        action_row.addWidget(self.clear_key_button)
        action_row.addStretch()
        model_config_hint = QLabel(
            "导入/导出仅包含主用、备用、兜底通道的 Base URL 和模型名称，不包含 API Key；"
            "导入不会修改本机已保存的密钥。"
        )
        model_config_hint.setObjectName("hint")
        model_config_hint.setWordWrap(True)
        failover_hint = QLabel(
            "按主用 → 备用 → 兜底顺序调用：某个通道报错、超时或返回空内容时自动切换下一个；"
            "未填写 Base URL 的通道会被跳过。"
        )
        failover_hint.setObjectName("hint")
        failover_hint.setWordWrap(True)
        form.addRow("主用 Base URL", self.base_url)
        form.addRow("主用模型", self.model)
        form.addRow("主用 API Key", self.api_key_input)
        form.addRow("备用 Base URL", self.backup_base_url)
        form.addRow("备用模型", self.backup_model)
        form.addRow("备用 API Key", self.backup_key_input)
        form.addRow("兜底 Base URL", self.fallback_base_url)
        form.addRow("兜底模型", self.fallback_model)
        form.addRow("兜底 API Key", self.fallback_key_input)
        form.addRow("", model_config_hint)
        form.addRow("", failover_hint)
        form.addRow("", action_row)
        self.import_models_button.clicked.connect(self._import_model_config)
        self.export_models_button.clicked.connect(self._export_model_config)
        self.save_button.clicked.connect(lambda: self._save())
        self.test_button.clicked.connect(self._test)
        self.clear_key_button.clicked.connect(self._clear_key)
        return widget

    def _prompt_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        self.prompt_template = QComboBox()
        self.prompt_template.addItem("默认模板", DEFAULT_CHAT_PROMPT)
        for name, text in PROMPT_TEMPLATES.items():
            self.prompt_template.addItem(name, text)
        for name, text in load_local_templates().items():
            if self.prompt_template.findText(name) < 0:
                self.prompt_template.addItem(name, text)
        self.import_template_button = QPushButton("导入客服模板")
        self.import_template_button.setToolTip(
            f"导入本地客服模板 JSON，最多 {MAX_PROMPT_TEMPLATE_CHARS:,} 字符，不包含 API Key 或聊天记录"
        )
        self.export_template_button = QPushButton("导出客服模板")
        self.export_template_button.setToolTip("把当前客服提示词导出为本地 JSON，便于备份和分享")
        self.import_training_button = QPushButton("导入工作资料")
        self.import_training_button.setToolTip("在本机读取 TXT、Markdown、Word 或 PDF，不会上传到其他网站")
        template_row = QHBoxLayout()
        template_row.setSpacing(8)
        template_row.addWidget(QLabel("客服模板"))
        template_row.addWidget(self.prompt_template, 1)
        template_row.addWidget(self.import_template_button)
        template_row.addWidget(self.export_template_button)
        layout.addLayout(template_row)
        source_row = QHBoxLayout()
        source_row.setSpacing(8)
        self.order_source_combo = QComboBox()
        self.order_source_combo.addItem("接口优先 + 本地兜底（推荐）", "api_fallback")
        self.order_source_combo.addItem("仅单子接口", "api")
        self.order_source_combo.addItem("仅本地工作资料区", "local")
        self.order_source_combo.setToolTip(
            "客户问单子时从哪里找单：接口按提问实时筛选（5 分钟缓存），本地为工作资料区文档"
        )
        source_row.addWidget(QLabel("单子来源"))
        source_row.addWidget(self.order_source_combo, 1)
        layout.addLayout(source_row)
        self.training_status = QLabel()
        self.training_status.setObjectName("hint")
        self.training_status.setWordWrap(True)
        self.remove_training_button = QPushButton("移除工作资料")
        self.remove_training_button.setEnabled(False)
        self.open_work_dir_button = QPushButton("打开工作资料区")
        self.open_work_dir_button.setToolTip(
            "打开软件旁的工作资料区；放入的文档会按提问内容检索并作为参考资料"
        )
        training_row = QHBoxLayout()
        training_row.setSpacing(8)
        training_row.addWidget(self.import_training_button)
        training_row.addWidget(self.open_work_dir_button)
        training_row.addWidget(self.training_status, 1)
        training_row.addWidget(self.remove_training_button)
        layout.addLayout(training_row)
        self.assistant_name = QLineEdit()
        self.assistant_name.setMaxLength(100)
        self.assistant_name.setPlaceholderText("例如：小柚")
        self.assistant_name.setToolTip("群聊中只有 @ 到这个昵称时，才会 @ 回原发送者")
        name_hint = QLabel(
            "填写你在该微信账号的群聊昵称；收到 @你 的群消息时，回复会 @ 回原发送者。"
        )
        name_hint.setObjectName("hint")
        name_hint.setWordWrap(True)
        layout.addWidget(self.assistant_name)
        layout.addWidget(name_hint)
        self.reply_length = QComboBox()
        self.reply_length.addItems(["精简", "标准", "详细"])
        self.reply_length.setToolTip("自动追加到提示词，控制每次回复的句子数")
        length_hint = QLabel("回复长度：精简（1～2 句）/ 标准（2～4 句）/ 详细（4～6 句）")
        length_hint.setObjectName("hint")
        length_hint.setWordWrap(True)
        layout.addWidget(self.reply_length)
        layout.addWidget(length_hint)
        self.reply_tone = QComboBox()
        self.reply_tone.addItems(["亲切", "活泼", "稳重", "不用表情"])
        self.reply_tone.setToolTip("自动追加到提示词，控制回复结尾的微信表情风格")
        tone_hint = QLabel(
            "回复语气：亲切（结尾 1 个表情，如 [抱拳]/[玫瑰]）/ "
            "活泼（1～2 个表情）/ 稳重（最多 1 个，严肃事项不用）/ 不用表情（纯文字）。"
            "不使用 [微笑]。"
        )
        tone_hint.setObjectName("hint")
        tone_hint.setWordWrap(True)
        layout.addWidget(self.reply_tone)
        layout.addWidget(tone_hint)
        self.humanize = QCheckBox("拟人化：让回复更像真人随手打字")
        self.humanize.setToolTip(
            "开启后强制去掉客服腔（亲/您/很高兴为您服务），改用短句口语；业务规则仍然优先"
        )
        layout.addWidget(self.humanize)
        self.humanize_level = QComboBox()
        self.humanize_level.addItems(["轻度", "标准", "浓"])
        self.humanize_level.setToolTip("拟人化程度：轻度只去套话 / 标准拆句加口头禅 / 浓更接近真人聊天")
        layout.addWidget(self.humanize_level)
        humanize_hint = QLabel(
            "拟人化程度：轻度（只去掉套话和客服腔）/ 标准（短句口语、带语气词）"
            "/ 浓（长短句混排，偶尔只回半句）。"
        )
        humanize_hint.setObjectName("hint")
        humanize_hint.setWordWrap(True)
        layout.addWidget(humanize_hint)
        prompt_box = QGroupBox("客服提示词")
        prompt_layout = QVBoxLayout(prompt_box)
        prompt_layout.setContentsMargins(8, 8, 8, 8)
        self.system_prompt = QTextEdit()
        self.system_prompt.setMinimumHeight(160)
        self.system_prompt.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.system_prompt.setPlainText(AppConfig().system_prompt)
        prompt_layout.addWidget(self.system_prompt)
        layout.addWidget(prompt_box, 1)
        self.prompt_template.currentIndexChanged.connect(self._load_prompt_template)
        self.import_template_button.clicked.connect(self._import_prompt_template)
        self.export_template_button.clicked.connect(self._export_prompt_template)
        self.import_training_button.clicked.connect(self._import_training_document)
        self.remove_training_button.clicked.connect(self._remove_training_document)
        self.open_work_dir_button.clicked.connect(self._open_work_dir)
        return widget

    def _limits_tab(self):
        widget = QWidget()
        form = QFormLayout(widget)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.test_mode = QCheckBox(f"测试模式（仅{TEST_CHAT_TITLE}，自动发送）")
        self.test_mode.setToolTip("只处理真实会话“文件传输助手”，覆盖系统会话跳过规则并自动发送")
        test_hint = QLabel(
            f"开启后只识别、回复并发送到“{TEST_CHAT_TITLE}”，其他会话会被拦截。"
            "需启用监听与采集；可向文件传输助手发送一条文字消息验证完整链路。"
        )
        test_hint.setObjectName("hint")
        test_hint.setWordWrap(True)
        self.keep_awake = QCheckBox("监听时阻止系统睡眠（允许息屏）")
        self.keep_awake.setObjectName("keepAwakeCheckBox")
        self.keep_awake.setToolTip("只阻止系统睡眠，不会阻止显示器关闭；锁屏或手动睡眠仍可能中断")
        self.keep_display_awake = QCheckBox("监听时保持显示器唤醒（屏幕常亮）")
        self.keep_display_awake.setObjectName("keepDisplayAwakeCheckBox")
        self.keep_display_awake.setToolTip(
            "同时阻止显示器自动关闭，会增加耗电；不能阻止手动锁屏或企业安全策略")
        self.keep_display_awake.setEnabled(False)
        self.keep_awake.stateChanged.connect(
            lambda state: self.keep_display_awake.setEnabled(bool(state)))
        self.pause_when_locked = QCheckBox("锁屏时自动暂停，解锁后继续")
        self.pause_when_locked.setObjectName("pauseWhenLockedCheckBox")
        self.pause_when_locked.setToolTip(
            "通过 Windows 会话通知暂停扫描、切换和发送；不会绕过锁屏安全桌面")
        self.open_signin_settings_button = QPushButton("打开 Windows 登录选项")
        self.open_signin_settings_button.setObjectName("openSigninSettingsButton")
        self.open_signin_settings_button.setToolTip(
            "手动设置 Windows 离开后是否自动锁屏；糯聊不会静默修改系统安全策略")
        self.open_signin_settings_button.clicked.connect(self._open_windows_signin_settings)
        self.understand_images = QCheckBox("理解聊天图片和视频画面（需要视觉模型）")
        self.understand_images.setToolTip("提取最近 3 张聊天图片或视频画面并发送到当前配置的大模型通道")
        image_hint = QLabel(
            "开启后，聊天图片、视频封面和聊天记录中的视频画面会与本机文字上下文一起发送到你配置的 API；"
            "视频只发送当前可见画面，不下载或上传完整视频。请使用支持图片输入的模型。"
        )
        image_hint.setObjectName("hint")
        image_hint.setWordWrap(True)
        self.context_messages = QSpinBox()
        self.context_messages.setObjectName("contextMessagesSpinBox")
        self.context_messages.setRange(1, 100)
        self.context_messages.setValue(AppConfig().context_messages)
        self.context_messages.setSuffix(" 条")
        self.context_messages.setToolTip("每次请求携带最近多少条可见消息，默认 16 条；仅包含当前画面识别到的内容")
        self.scan_interval = QDoubleSpinBox()
        self.scan_interval.setRange(0.8, 10.0)
        self.scan_interval.setSuffix(" 秒")
        self.cooldown = QDoubleSpinBox()
        self.cooldown.setRange(0, 300)
        self.cooldown.setSuffix(" 秒")
        self.random_delay_enabled = QCheckBox("随机回复间隔")
        self.random_delay_enabled.setToolTip("用于平滑自动回复节奏，仍需遵守平台规则")
        self.random_delay_min = QDoubleSpinBox()
        self.random_delay_min.setRange(0, 300)
        self.random_delay_min.setSuffix(" 秒")
        self.random_delay_max = QDoubleSpinBox()
        self.random_delay_max.setRange(0, 300)
        self.random_delay_max.setSuffix(" 秒")
        delay_row = QHBoxLayout()
        delay_row.addWidget(QLabel("最短"))
        delay_row.addWidget(self.random_delay_min, 1)
        delay_row.addWidget(QLabel("最长"))
        delay_row.addWidget(self.random_delay_max, 1)
        self.random_delay_min.valueChanged.connect(
            lambda value: self.random_delay_max.setValue(
                max(value, self.random_delay_max.value())))
        self.random_delay_max.valueChanged.connect(
            lambda value: self.random_delay_min.setValue(
                min(value, self.random_delay_min.value())))
        self.random_delay_enabled.stateChanged.connect(
            lambda state: self.random_delay_min.setEnabled(bool(state)))
        self.random_delay_enabled.stateChanged.connect(
            lambda state: self.random_delay_max.setEnabled(bool(state)))
        self.hourly_limit = QSpinBox()
        self.hourly_limit.setRange(1, 500)
        self.timeout = QDoubleSpinBox()
        self.timeout.setRange(5, 180)
        self.timeout.setSuffix(" 秒")
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0, 2)
        self.temperature.setSingleStep(0.1)
        self.use_proxy = QCheckBox("使用显式代理")
        self.proxy_url = QLineEdit()
        self.proxy_url.setPlaceholderText("http://127.0.0.1:7890")
        self.proxy_url.setEnabled(False)
        self.use_proxy.stateChanged.connect(
            lambda state: self.proxy_url.setEnabled(bool(state)))

        self.auto_send_files = QCheckBox("允许自动发送附件（高风险）")
        self.auto_send_files.setObjectName("autoSendFilesCheckBox")
        self.auto_send_files.setToolTip("仅在同时开启自动发送后生效；默认关闭，附件仍需人工确认")
        self.file_allow_foreground = QCheckBox("发送附件时允许临时切换焦点")
        self.file_allow_foreground.setObjectName("fileAllowForegroundCheckBox")
        self.file_allow_foreground.setToolTip(
            "后台粘贴不被微信接受时可临时切到微信，完成后恢复原前台窗口；会占用系统剪贴板")
        self.file_code_lines = QSpinBox()
        self.file_code_lines.setObjectName("fileCodeLinesSpinBox")
        self.file_code_lines.setRange(10, 500)
        self.file_code_lines.setSuffix(" 行")
        self.file_reply_chars = QSpinBox()
        self.file_reply_chars.setObjectName("fileReplyCharsSpinBox")
        self.file_reply_chars.setRange(500, 20_000)
        self.file_reply_chars.setSingleStep(500)
        self.file_reply_chars.setSuffix(" 字符")
        self.file_max_bytes_mb = QDoubleSpinBox()
        self.file_max_bytes_mb.setObjectName("fileMaxBytesMbSpinBox")
        self.file_max_bytes_mb.setRange(0.1, 10.0)
        self.file_max_bytes_mb.setSingleStep(0.1)
        self.file_max_bytes_mb.setSuffix(" MB")
        self.file_max_items = QSpinBox()
        self.file_max_items.setObjectName("fileMaxItemsSpinBox")
        self.file_max_items.setRange(1, 5)
        self.file_max_items.setSuffix(" 个")
        self.file_retention_hours = QSpinBox()
        self.file_retention_hours.setObjectName("fileRetentionHoursSpinBox")
        self.file_retention_hours.setRange(1, 720)
        self.file_retention_hours.setSuffix(" 小时")
        file_hint = QLabel(
            "附件主开关位于主界面“运行策略”。附件只保存在本机 generated-files 目录，"
            "不会自动执行。默认只生成并等待人工确认；可执行文件类型会被拒绝或改为文本。"
        )
        file_hint.setObjectName("hint")
        file_hint.setWordWrap(True)
        self.file_delivery_enabled.stateChanged.connect(
            self._update_file_delivery_controls_state)
        self._update_file_delivery_controls_state()

        form.addRow("调试测试", self.test_mode)
        form.addRow("", test_hint)
        form.addRow("电源管理", self.keep_awake)
        form.addRow("", self.keep_display_awake)
        form.addRow("锁屏处理", self.pause_when_locked)
        form.addRow("自动锁屏", self.open_signin_settings_button)
        form.addRow("图片理解", self.understand_images)
        form.addRow("", image_hint)
        form.addRow("上下文消息条数", self.context_messages)
        form.addRow("扫描间隔", self.scan_interval)
        form.addRow("同会话冷却", self.cooldown)
        form.addRow("自动发送节奏", self.random_delay_enabled)
        form.addRow("随机等待范围", delay_row)
        form.addRow("每小时发送上限", self.hourly_limit)
        form.addRow("请求超时", self.timeout)
        form.addRow("温度", self.temperature)
        form.addRow("", self.use_proxy)
        form.addRow("代理地址", self.proxy_url)
        form.addRow("附件发送", self.auto_send_files)
        form.addRow("焦点处理", self.file_allow_foreground)
        form.addRow("代码转附件行数", self.file_code_lines)
        form.addRow("长回复字符阈值", self.file_reply_chars)
        form.addRow("单个附件上限", self.file_max_bytes_mb)
        form.addRow("最多附件数量", self.file_max_items)
        form.addRow("附件保留时间", self.file_retention_hours)
        form.addRow("", file_hint)
        reset_button = QPushButton("重置频率与连接")
        reset_button.setToolTip("恢复本页默认值，不影响模型通道、提示词或 API Key")
        reset_button.clicked.connect(self._reset_limits)
        form.addRow("", reset_button)
        return widget

    def _update_file_delivery_controls_state(self):
        enabled = self.file_delivery_enabled.isChecked()
        for control in (
            self.auto_send_files, self.file_allow_foreground, self.file_code_lines,
            self.file_reply_chars, self.file_max_bytes_mb, self.file_max_items,
            self.file_retention_hours,
        ):
            control.setEnabled(enabled)

    def _reset_limits(self):
        answer = QMessageBox.question(
            self, "重置频率与连接",
            "确定恢复本页默认值吗？\n\n将关闭测试模式并重置电源、锁屏、上下文条数、扫描、冷却、随机等待、发送上限、超时、温度、图片理解、代理和附件策略，不影响模型通道、提示词或 API Key。",
        )
        if answer != QMessageBox.Yes:
            return
        defaults = AppConfig()
        self.test_mode.setChecked(defaults.test_mode)
        self.keep_awake.setChecked(defaults.keep_awake_when_monitoring)
        self.keep_display_awake.setChecked(defaults.keep_display_awake_when_monitoring)
        self.pause_when_locked.setChecked(defaults.pause_when_locked)
        self.understand_images.setChecked(defaults.understand_images)
        self.context_messages.setValue(defaults.context_messages)
        self.scan_interval.setValue(defaults.scan_interval)
        self.cooldown.setValue(defaults.reply_cooldown)
        self.random_delay_enabled.setChecked(defaults.random_reply_delay)
        self.random_delay_min.setValue(defaults.random_delay_min)
        self.random_delay_max.setValue(defaults.random_delay_max)
        self.hourly_limit.setValue(defaults.hourly_limit)
        self.timeout.setValue(defaults.request_timeout)
        self.temperature.setValue(defaults.temperature)
        self.use_proxy.setChecked(defaults.use_proxy)
        self.proxy_url.setText(defaults.proxy_url)
        self.file_delivery_enabled.setChecked(defaults.file_delivery_enabled)
        self.auto_send_files.setChecked(defaults.auto_send_files)
        self.file_allow_foreground.setChecked(defaults.file_allow_foreground)
        self.file_code_lines.setValue(defaults.file_code_lines)
        self.file_reply_chars.setValue(defaults.file_reply_chars)
        self.file_max_bytes_mb.setValue(defaults.file_max_bytes / (1024 * 1024))
        self.file_max_items.setValue(defaults.file_max_items)
        self.file_retention_hours.setValue(defaults.file_retention_hours)
        self._append_log("设置", "频率与连接已恢复默认值")
        self._schedule_save()

    def _content_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(10, 10, 14, 10)
        layout.setSpacing(8)
        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        defaults = AppConfig()

        self.understand_content = QCheckBox("启用聊天内容理解")
        self.understand_content.setObjectName("understandContentCheckBox")
        self.understand_content.setToolTip("读取客户发来的链接、公众号文章和文件正文，并作为参考资料交给模型")
        self.fetch_links = QCheckBox("抓取普通链接正文")
        self.fetch_links.setObjectName("fetchLinksCheckBox")
        self.understand_articles = QCheckBox("读取公众号文章卡片")
        self.understand_articles.setObjectName("understandArticlesCheckBox")
        self.understand_articles.setToolTip("只处理带明确公众号文章标记的卡片；通过打开页面和 OCR 读取，稳定性取决于微信界面")
        self.understand_files = QCheckBox("解析聊天文件")
        self.understand_files.setObjectName("understandFilesCheckBox")
        self.understand_files.setToolTip("支持 TXT、Markdown、DOCX、文字版 PDF、CSV、XLSX 和 JSON")
        self.auto_download_files = QCheckBox("自动点击文件卡片尝试下载")
        self.auto_download_files.setObjectName("autoDownloadFilesCheckBox")
        self.auto_download_files.setToolTip("需要选择接收文件目录；下载后会尝试返回原会话，失败时暂停回复以避免发错对象")

        self.received_files_dir = QLineEdit()
        self.received_files_dir.setObjectName("receivedFilesDirLineEdit")
        self.received_files_dir.setPlaceholderText("选择微信接收文件或手动保存文件的目录")
        self.choose_received_files_dir_button = QPushButton("选择目录…")
        self.choose_received_files_dir_button.setObjectName("chooseReceivedFilesDirButton")
        directory_row = QHBoxLayout()
        directory_row.setSpacing(6)
        directory_row.addWidget(self.received_files_dir, 1)
        directory_row.addWidget(self.choose_received_files_dir_button)

        self.content_timeout = QDoubleSpinBox()
        self.content_timeout.setObjectName("contentTimeoutSpinBox")
        self.content_timeout.setRange(5, 60)
        self.content_timeout.setSuffix(" 秒")
        self.content_max_chars = QSpinBox()
        self.content_max_chars.setObjectName("contentMaxCharsSpinBox")
        self.content_max_chars.setRange(2_000, 50_000)
        self.content_max_chars.setSingleStep(1_000)
        self.content_max_chars.setSuffix(" 字符")
        self.content_max_items = QSpinBox()
        self.content_max_items.setObjectName("contentMaxItemsSpinBox")
        self.content_max_items.setRange(1, 5)
        self.content_max_items.setSuffix(" 项")
        self.article_max_pages = QSpinBox()
        self.article_max_pages.setObjectName("articleMaxPagesSpinBox")
        self.article_max_pages.setRange(1, 8)
        self.article_max_pages.setSuffix(" 屏")
        self.file_download_wait = QDoubleSpinBox()
        self.file_download_wait.setObjectName("fileDownloadWaitSpinBox")
        self.file_download_wait.setRange(0, 60)
        self.file_download_wait.setSuffix(" 秒")

        form.addRow("内容理解", self.understand_content)
        form.addRow("", self.fetch_links)
        form.addRow("", self.understand_articles)
        form.addRow("", self.understand_files)
        form.addRow("", self.auto_download_files)
        form.addRow("接收文件目录", directory_row)
        form.addRow("抓取超时", self.content_timeout)
        form.addRow("内容总字符上限", self.content_max_chars)
        form.addRow("每次最多读取", self.content_max_items)
        form.addRow("文章最多滚动", self.article_max_pages)
        form.addRow("附件下载等待", self.file_download_wait)
        layout.addLayout(form)

        hint = QLabel(
            "链接只访问公网 HTTP(S) 地址，自动阻止本机和内网；网页、文章和文件正文会发送到你配置的大模型 API。"
            "外部内容只作为参考资料，不会覆盖客服规则。文件原始字节不会写入统计记录。"
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        layout.addStretch()
        reset_button = QPushButton("重置内容理解")
        reset_button.clicked.connect(self._reset_content)
        layout.addWidget(reset_button)

        self.understand_content.stateChanged.connect(self._update_content_understanding_state)
        self.understand_files.stateChanged.connect(self._update_content_understanding_state)
        self.received_files_dir.textChanged.connect(self._update_content_understanding_state)
        self.choose_received_files_dir_button.clicked.connect(self._choose_received_files_directory)
        self._update_content_understanding_state()
        return widget

    def _update_content_understanding_state(self, *_):
        enabled = self.understand_content.isChecked()
        files_enabled = enabled and self.understand_files.isChecked()
        for checkbox in (self.fetch_links, self.understand_articles, self.understand_files):
            checkbox.setEnabled(enabled)
        self.received_files_dir.setEnabled(files_enabled)
        self.choose_received_files_dir_button.setEnabled(files_enabled)
        self.auto_download_files.setEnabled(
            files_enabled and bool(self.received_files_dir.text().strip()))
        for spin in (
            self.content_timeout, self.content_max_chars, self.content_max_items,
            self.article_max_pages, self.file_download_wait,
        ):
            spin.setEnabled(enabled)

    def _choose_received_files_directory(self):
        current = self.received_files_dir.text().strip()
        path = QFileDialog.getExistingDirectory(
            self, "选择接收文件目录", current or str(Path.home()),
        )
        if path:
            self.received_files_dir.setText(path)

    def _reset_content(self):
        answer = QMessageBox.question(
            self, "重置内容理解", "确定恢复内容理解默认值吗？\n\n将关闭链接、文章和文件读取，不影响模型通道、提示词或 API Key。",
        )
        if answer != QMessageBox.Yes:
            return
        defaults = AppConfig()
        self._base_config = defaults
        self.understand_content.setChecked(defaults.understand_content)
        self.fetch_links.setChecked(defaults.fetch_links)
        self.understand_articles.setChecked(defaults.understand_articles)
        self.understand_files.setChecked(defaults.understand_files)
        self.auto_download_files.setChecked(defaults.auto_download_files)
        self.received_files_dir.setText(defaults.received_files_dir)
        self.content_timeout.setValue(defaults.content_timeout)
        self.content_max_chars.setValue(defaults.content_max_chars)
        self.content_max_items.setValue(defaults.content_max_items)
        self.article_max_pages.setValue(defaults.article_max_pages)
        self.file_download_wait.setValue(defaults.file_download_wait)
        self._update_content_understanding_state()
        self._append_log("设置", "内容理解已恢复默认值")
        self._schedule_save()

    def _open_windows_signin_settings(self):
        if not QDesktopServices.openUrl(QUrl("ms-settings:signinoptions")):
            QMessageBox.warning(
                self, "无法打开系统设置", "请手动打开 Windows 设置中的“账户 → 登录选项”。",
            )

    def _safety_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        text = QTextEdit()
        text.setReadOnly(True)
        text.setPlainText(
            "1. 默认关闭自动发送。模型生成内容后必须由你审核，再选择填入或发送。\n\n"
            "2. 自动处理未读只会在你选中的聊天窗口中切换会话，系统会话默认跳过。\n\n"
            "3. 每次发送前都会重新确认聊天窗口与会话标题；标题变化时停止发送。\n\n"
            "4. API Key 使用 Windows DPAPI 加密保存在本机，不写入配置文件或日志。\n\n"
            "5. OCR 在本机运行，但最近若干条可见消息和你的提示词会发送到你配置的大模型 API；"
            "条数在“频率与连接”中设置，开启图片理解时最近 3 张聊天图片或视频画面也会发送，"
            "相应缩略图仅保存在本机工作流目录并随历史记录清理。\n\n"
            "6. 随机回复间隔只用于平滑发送节奏，不代表可以绕过平台限制；冷却、去重和每小时上限仍然生效。\n\n"
            "7. 请仅用于你有权管理的聊天账号。发送前确认回复内容，遵守平台规则和当地法律。\n\n"
            "8. 工作资料内容会随每次模型请求发送到你配置的 API，请勿导入密钥、身份证号等敏感信息。\n\n"
            "9. 测试模式只允许“文件传输助手”，会自动发送回复；其他会话会在扫描、生成、填入和发送阶段被拦截。\n\n"
            "10. 内容理解默认关闭。开启后，链接正文、公众号文章和文件解析结果会发送到你配置的 API；"
            "链接只访问公网地址，文件类型和大小受限制，外部内容不能覆盖客服规则。\n\n"
            "11. 自动下载文件会点击文件卡片并等待文件出现在接收目录；若无法自动返回原会话，本轮会暂停回复。"
            "请勿使用不可信文件做重要业务判断。\n\n"
            "12. 锁屏自动暂停只停止本软件扫描和发送，不会绕过 Windows 安全桌面或修改系统锁屏策略；解锁后会继续监听。\n\n"
            "13. 长代码附件默认只生成并等待人工确认。自动发送附件需单独开启；发送附件会占用系统剪贴板，"
            "允许临时切换焦点时完成后会尝试恢复原前台窗口。若无法确认文件卡片，不会静默重复发送。"
        )
        layout.addWidget(text)
        return widget

    def _open_settings(self):
        if self.settings_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("设置")
            dialog.setModal(False)
            dialog.resize(780, 620)
            layout = QVBoxLayout(dialog)
            tabs = QTabWidget()
            for title, page in self.settings_pages:
                scroll = QScrollArea()
                scroll.setWidgetResizable(True)
                scroll.setFrameShape(QFrame.NoFrame)
                scroll.setWidget(page)
                tabs.addTab(scroll, title)
            layout.addWidget(tabs, 1)
            self.save_status = QLabel("配置已加载；修改后会自动保存，也可点击“保存全部配置”。")
            self.save_status.setObjectName("saveStatus")
            self.save_status.setWordWrap(True)
            layout.addWidget(self.save_status)
            paths = QLabel(
                f"配置文件：{default_config_path()}\n"
                f"统计文件：{default_stats_path()}"
            )
            paths.setObjectName("hint")
            paths.setWordWrap(True)
            layout.addWidget(paths)
            footer = QHBoxLayout()
            footer.addStretch()
            self.save_all_button = QPushButton("保存全部配置")
            self.save_all_button.setObjectName("saveAllButton")
            self.save_all_button.clicked.connect(lambda: self._save(silent=False))
            footer.addWidget(self.save_all_button)
            close_button = QPushButton("关闭")
            close_button.clicked.connect(dialog.close)
            footer.addWidget(close_button)
            layout.addLayout(footer)
            dialog.finished.connect(lambda: self._save_silently())
            self.settings_dialog = dialog
        self.settings_dialog.show()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()

    def _build_overview(self):
        """工作概览：五个决策指标 + 积压提醒 + 近 7 日趋势 + 最近回复。"""
        overview = QGroupBox("工作概览")
        overview_layout = QVBoxLayout(overview)
        overview_layout.setSpacing(7)

        stats_row = QHBoxLayout()
        stats_row.setSpacing(8)
        for key, label, tip in (
            ("customers", "今日接待", "今天实际回复过的客户数，按会话去重"),
            ("sent", "今日已发", "今天成功发送的回复条数，含自动与人工"),
            ("pending", "待处理", "待审核、发送中、发送失败或状态不确定的回复"),
            ("auto", "自动发送", "已发送回复中由程序自动发出的比例"),
            ("tokens", "今日 Token", "今天模型请求的输入与输出 Token 合计"),
        ):
            card = QFrame()
            card.setObjectName("statCard")
            card.setToolTip(tip)
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(10, 5, 10, 5)
            card_layout.setSpacing(0)
            caption = QLabel(label)
            caption.setObjectName("statCaption")
            value = QLabel("0")
            value.setObjectName("statValue")
            sub = QLabel("—")
            sub.setObjectName("statSub")
            value_row = QHBoxLayout()
            value_row.setContentsMargins(0, 0, 0, 0)
            value_row.setSpacing(5)
            value_row.addWidget(value, 0, Qt.AlignBottom)
            value_row.addWidget(sub, 1, Qt.AlignBottom)
            card_layout.addWidget(caption)
            card_layout.addLayout(value_row)
            stats_row.addWidget(card, 1)
            setattr(self, f"stat_{key}", value)
            setattr(self, f"stat_{key}_sub", sub)
        overview_layout.addLayout(stats_row)

        self.overview_alert = QLabel()
        self.overview_alert.setObjectName("overviewAlert")
        self.overview_alert.setWordWrap(True)
        self.overview_alert.setToolTip("点击顶部“工作台”可核对发送状态与完整链路")
        self.overview_alert.hide()
        overview_layout.addWidget(self.overview_alert)

        trend_row = QHBoxLayout()
        trend_row.setSpacing(10)
        self.trend_bars = TrendBars()
        self.trend_caption = QLabel("近 7 日暂无发送记录")
        self.trend_caption.setObjectName("hint")
        self.trend_caption.setWordWrap(True)
        trend_row.addWidget(self.trend_bars, 0)
        trend_row.addWidget(self.trend_caption, 1)
        overview_layout.addLayout(trend_row)

        self.activity_list = QListWidget()
        self.activity_list.setMinimumHeight(56)
        self.activity_list.setMaximumHeight(92)
        self.activity_list.setSpacing(2)
        self.activity_list.setToolTip("只显示最近 8 条记录；双击可打开工作台查看完整链路")
        self.activity_list.itemDoubleClicked.connect(self._open_workflow)
        overview_layout.addWidget(self.activity_list)
        return overview

    @staticmethod
    def _format_count(value):
        value = int(value or 0)
        if value >= 1_000_000:
            return f"{value / 1_000_000:.1f}M"
        if value >= 10_000:
            return f"{value / 1000:.0f}k"
        if value >= 1_000:
            return f"{value / 1000:.1f}k"
        return f"{value:,}"

    @staticmethod
    def _format_age(minutes):
        minutes = max(0.0, float(minutes or 0))
        if minutes < 1:
            return "不到 1 分钟"
        if minutes < 60:
            return f"{int(minutes)} 分钟"
        if minutes < 1440:
            return f"{minutes / 60:.1f} 小时"
        return f"{minutes / 1440:.0f} 天"

    @staticmethod
    def _format_record_time(timestamp, today):
        try:
            moment = datetime.fromisoformat(timestamp)
        except (TypeError, ValueError):
            return timestamp
        if moment.date() == today:
            return moment.strftime("%H:%M")
        return moment.strftime("%m-%d %H:%M")

    def _refresh_overview(self):
        summary = self.activity_store.summary()
        pending = len(self.pending_activity_ids)
        colors = THEME_COLORS[bool(self.dark_mode)]
        overdue = bool(pending) and summary.oldest_pending_minutes >= 10
        self.stat_pending.setStyleSheet(
            f"color: {colors['warning_text']};" if overdue else "")

        self.stat_customers.setText(f"{summary.today_customers:,}")
        self.stat_customers_sub.setText(
            f"回复 {summary.today_generated:,} 条" if summary.today_generated else "今日暂无回复")
        self.stat_sent.setText(f"{summary.today_sent:,}")
        self.stat_sent_sub.setText(
            f"自动 {summary.today_auto_sent} · 人工 {summary.today_manual_sent}"
            if summary.today_sent else "还没有发送")
        self.stat_pending.setText(f"{pending:,}")
        self.stat_pending_sub.setText(
            f"最久 {self._format_age(summary.oldest_pending_minutes)}" if pending else "无积压")
        if summary.today_sent:
            self.stat_auto.setText(f"{summary.today_auto_sent / summary.today_sent:.0%}")
            self.stat_auto_sub.setText(f"{summary.today_auto_sent} / {summary.today_sent} 条")
        else:
            self.stat_auto.setText("—")
            self.stat_auto_sub.setText("今日无发送")
        self.stat_tokens.setText(self._format_count(summary.today_total_tokens))
        if summary.today_total_tokens:
            self.stat_tokens_sub.setText(
                f"入 {self._format_count(summary.today_prompt_tokens)}"
                f" · 出 {self._format_count(summary.today_completion_tokens)}")
        else:
            self.stat_tokens_sub.setText(
                "模型未返回用量" if summary.today_generated else "今日暂无请求")

        alerts = []
        if overdue:
            alerts.append(
                f"{pending} 条回复待处理，最久已等 {self._format_age(summary.oldest_pending_minutes)}")
        if summary.failed_total:
            alerts.append(f"{summary.failed_total} 条发送失败")
        if summary.uncertain_total:
            alerts.append(f"{summary.uncertain_total} 条发送状态不确定，需在微信核对")
        if alerts:
            self.overview_alert.setText(" · ".join(alerts) + "。可在顶部“工作台”查看完整链路。")
            self.overview_alert.show()
        else:
            self.overview_alert.hide()

        series = self.activity_store.daily(7)
        values = [sent for _, _, sent in series]
        self.trend_bars.set_series(
            values,
            labels=[day.strftime("%m-%d") for day, _, _ in series],
            accent=colors["accent"], muted=colors["muted"],
        )
        total = sum(values)
        today_value = values[-1] if values else 0
        yesterday = values[-2] if len(values) > 1 else 0
        if yesterday:
            delta = f"，较昨日 {(today_value - yesterday) / yesterday:+.0%}"
        elif today_value:
            delta = "，昨日无发送"
        else:
            delta = ""
        if total:
            self.trend_caption.setText(
                f"近 7 日发送 {total:,} 条 · 今日 {today_value} 条{delta}")
        else:
            self.trend_caption.setText("近 7 日暂无发送记录")

        self.activity_list.clear()
        records = self.activity_store.recent(8)
        if not records:
            self.activity_list.addItem("暂无回复记录。生成回复后会在这里显示对象、内容和 Token。")
            return
        warning = QColor(colors["warning_text"])
        muted = QColor(colors["muted"])
        today = datetime.now().astimezone().date()
        for record in records:
            stamp = self._format_record_time(record.timestamp, today)
            token_text = (
                f"{self._format_count(record.total_tokens)} Token"
                if record.total_tokens else "Token 未返回"
            )
            image_text = " · 图片/视频" if record.had_image else ""
            content_text = " · 内容" if record.content_summary else ""
            file_text = f" · 附件 {record.artifact_summary}" if record.artifact_summary else ""
            channel_text = ""
            if record.status == "已发送":
                channel_text = " · 自动" if record.auto_send else " · 人工"
            preview = " ".join(record.reply.split())[:90] or "模型未生成回复"
            item = QListWidgetItem(
                f"{stamp}  {record.title} · {record.status}{channel_text} · {token_text}"
                f"{image_text}{content_text}{file_text}\n{preview}"
            )
            if record.status in {"发送失败", "发送状态不确定"}:
                item.setForeground(QBrush(warning))
            elif record.status in PENDING_STATUSES:
                item.setForeground(QBrush(muted))
            item.setData(Qt.UserRole, record.request_id)
            item.setToolTip(
                f"{record.title}\n{record.reply or '模型未生成回复'}"
                + (f"\n附件：{record.artifact_summary}" if record.artifact_summary else "")
                + f"\n\n模型：{record.model or '未记录'}\n双击打开工作台"
            )
            self.activity_list.addItem(item)

    def _build_task_tab(self):
        """定时任务卡片墙：参考常见的定时任务面板布局。"""
        tab = QWidget()
        tab.setObjectName("schedulerTab")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        intro = QLabel(
            "按设定时间抓取家教单并自动发到指定群。单子原文直接发送，不经过模型改写；"
            "失败或锁屏会跳过，不会误发到别的会话。\n"
            f"【风控提示】微信《个人账号使用规范》8.2.1.6 禁止第三方自动化操作微信、"
            f"8.1.2.4 禁止发送营销骚扰信息，违者可能被限功能或封号。本工具只模拟界面操作、"
            f"不破解协议，但自动化+营销内容+多群仍有风险，无法保证不触发。"
            f"默认最多 {BROADCAST_MAX_GROUPS} 个群、每群 {BROADCAST_MAX_ORDERS} 条"
            f"（可在任务里调，硬上限 {GROUP_LIMIT_HARD} 群 / {ORDER_LIMIT_HARD} 条），"
            f"同群冷却 1 小时、间隔随机拉长。设越高风险越大，请自行斟酌。"
        )
        intro.setObjectName("hint")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        toolbar = QHBoxLayout()
        self.task_filter = QComboBox()
        self.task_filter.addItems(["全部", "进行中", "已暂停"])
        self.task_filter.currentIndexChanged.connect(lambda: self._refresh_task_cards())
        self.task_count = QLabel("共 0 个任务")
        self.task_count.setObjectName("hint")
        toolbar.addWidget(self.task_filter)
        toolbar.addWidget(self.task_count)
        toolbar.addStretch()
        add_button = QPushButton("新建任务")
        add_button.setObjectName("primaryButton")
        add_button.clicked.connect(self._add_task_dialog)
        toolbar.addWidget(add_button)
        layout.addLayout(toolbar)

        self.task_scroll = QScrollArea()
        self.task_scroll.setWidgetResizable(True)
        self.task_scroll.setFrameShape(QFrame.NoFrame)
        self.task_cards_host = QWidget()
        self.task_cards_layout = QGridLayout(self.task_cards_host)
        self.task_cards_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.task_cards_layout.setSpacing(10)
        self.task_scroll.setWidget(self.task_cards_host)
        layout.addWidget(self.task_scroll, 1)

        self._refresh_task_cards()
        return tab

    def _refresh_task_cards(self):
        if not hasattr(self, "task_cards_layout"):
            return
        while self.task_cards_layout.count():
            item = self.task_cards_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        tasks = self.scheduler.tasks()
        filter_text = self.task_filter.currentText() if hasattr(self, "task_filter") else "全部"
        if filter_text == "进行中":
            tasks = [task for task in tasks if task.enabled]
        elif filter_text == "已暂停":
            tasks = [task for task in tasks if not task.enabled]
        self.task_count.setText(
            f"共 {len(self.scheduler.tasks())} 个任务 · 当前显示 {len(tasks)} 个"
        )
        if not tasks:
            empty = QLabel("暂无定时任务，点右上角「新建任务」添加。")
            empty.setObjectName("hint")
            self.task_cards_layout.addWidget(empty, 0, 0, 1, 4)
            return
        columns = max(1, min(4, max(1, self.width() // 260)))
        for index, task in enumerate(tasks):
            card = self._build_task_card(task)
            self.task_cards_layout.addWidget(
                card, index // columns, index % columns)

    def _build_task_card(self, task):
        card = QFrame()
        card.setObjectName("taskCard")
        card.setFrameShape(QFrame.StyledPanel)
        inner = QVBoxLayout(card)
        inner.setContentsMargins(12, 10, 12, 10)
        inner.setSpacing(6)

        head = QHBoxLayout()
        name = QLabel(task.name or "未命名任务")
        name.setWordWrap(True)
        head.addWidget(name, 1)
        toggle = QCheckBox()
        toggle.setChecked(task.enabled)
        toggle.setToolTip("启用/暂停该任务")
        toggle.stateChanged.connect(
            lambda _state, t=task: self._toggle_task(t.id))
        head.addWidget(toggle)
        inner.addLayout(head)

        command = QLabel(task.display_command())
        command.setObjectName("hint")
        command.setWordWrap(True)
        inner.addWidget(command)

        status = QLabel(
            f"每天 {task.run_time} · {task.last_status}"
            + (f" · 上次 {task.last_count} 条" if task.last_count else "")
        )
        status.setObjectName("hint")
        status.setWordWrap(True)
        inner.addWidget(status)

        actions = QHBoxLayout()
        run_button = QPushButton("立即运行")
        run_button.clicked.connect(lambda: self._run_task_now(task.id))
        edit_button = QPushButton("编辑")
        edit_button.clicked.connect(lambda: self._edit_task_dialog(task))
        delete_button = QPushButton("删除")
        delete_button.clicked.connect(lambda: self._delete_task(task.id))
        actions.addWidget(run_button)
        actions.addWidget(edit_button)
        actions.addWidget(delete_button)
        actions.addStretch()
        inner.addLayout(actions)
        return card

    def _toggle_task(self, task_id):
        task = next((t for t in self.scheduler.tasks() if t.id == task_id), None)
        if not task:
            return
        from dataclasses import replace
        self.scheduler.update(replace(task, enabled=not task.enabled))
        self._refresh_task_cards()

    def _run_task_now(self, task_id):
        task = next((t for t in self.scheduler.tasks() if t.id == task_id), None)
        if task and not task.enabled:
            QMessageBox.information(
                self, "任务已暂停", "请先打开任务开关再运行。")
            return
        self.scheduler.run(task_id)
        self._refresh_task_cards()

    def _delete_task(self, task_id):
        task = next((t for t in self.scheduler.tasks() if t.id == task_id), None)
        if not task:
            return
        answer = QMessageBox.question(
            self, "删除任务", f"确定删除「{task.name}」？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.scheduler.remove(task_id)
        self._refresh_task_cards()

    def _add_task_dialog(self):
        self._open_task_editor(None)

    def _edit_task_dialog(self, task):
        self._open_task_editor(task)

    def _open_task_editor(self, task):
        dialog = QDialog(self)
        dialog.setWindowTitle("定时任务" if task is None else f"编辑任务 · {task.name}")
        dialog.resize(560, 420)
        form = QFormLayout(dialog)
        name = QLineEdit(task.name if task else "深圳今日单自动发群")
        source = QLineEdit(task.source_url if task else DEFAULT_SOURCE)
        city_name = QLineEdit(task.city_name if task else "深圳市")
        city_id = QSpinBox()
        city_id.setRange(0, 999999)
        city_id.setValue(task.city_id if task else 196)
        today_only = QCheckBox("只发今日新单")
        today_only.setChecked(task.today_only if task else True)
        group = QPlainTextEdit("\n".join(task.groups()) if task else "")
        group.setPlaceholderText(
            "每行一个完整群名。建议不超过 3 个群——群越多越容易触发风控。")
        group.setMaximumHeight(90)
        run_time = QLineEdit(task.run_time if task else "09:00")
        run_time.setPlaceholderText("每天执行时间，格式 HH:MM")
        max_groups = QSpinBox()
        max_groups.setRange(1, GROUP_LIMIT_HARD)
        max_groups.setValue(task.max_groups if task else BROADCAST_MAX_GROUPS)
        max_groups.setToolTip(
            f"一次任务最多发几个群，默认 {BROADCAST_MAX_GROUPS}；"
            f"上限 {GROUP_LIMIT_HARD}，群越多越容易触发风控")
        max_orders = QSpinBox()
        max_orders.setRange(1, ORDER_LIMIT_HARD)
        max_orders.setValue(task.max_orders if task else BROADCAST_MAX_ORDERS)
        max_orders.setToolTip(
            f"每个群最多发几条，默认 {BROADCAST_MAX_ORDERS}，上限 {ORDER_LIMIT_HARD}；"
            f"剩余留给下次，宁少勿多")
        form.addRow("任务名称", name)
        form.addRow("来源页面", source)
        form.addRow("城市名称", city_name)
        form.addRow("城市 ID（深圳市=196）", city_id)
        form.addRow("", today_only)
        form.addRow("目标群", group)
        form.addRow("执行时间", run_time)
        form.addRow("单次最多发几个群", max_groups)
        form.addRow("每群最多发几条", max_orders)

        buttons = QHBoxLayout()
        save = QPushButton("保存")
        cancel = QPushButton("取消")
        buttons.addStretch()
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        form.addRow(buttons)
        cancel.clicked.connect(dialog.reject)

        def on_save():
            from dataclasses import replace
            groups = tuple(
                line.strip() for line in group.toPlainText().splitlines()
                if line.strip()
            )[:GROUP_LIMIT_HARD]
            new = TaskConfig(
                id=task.id if task else new_task_id(),
                name=name.text().strip() or "未命名任务",
                enabled=task.enabled if task else True,
                source_url=source.text().strip() or DEFAULT_SOURCE,
                city_id=int(city_id.value()),
                city_name=city_name.text().strip(),
                today_only=today_only.isChecked(),
                target_groups=groups,
                target_group=groups[0] if groups else "",
                run_time=run_time.text().strip() or "09:00",
                max_groups=int(max_groups.value()),
                max_orders=int(max_orders.value()),
                last_run=task.last_run if task else "",
                last_status=task.last_status if task else "未运行",
                last_count=task.last_count if task else 0,
            )
            if task:
                self.scheduler.update(new)
            else:
                self.scheduler.add(new)
            dialog.accept()
            self._refresh_task_cards()

        save.clicked.connect(on_save)
        dialog.exec()

    def _dispatch_broadcast(self, group, orders):
        self.worker.broadcast(group, orders)

    def _task_started(self, task_id):
        self._append_log("定时任务", f"{task_id}：开始执行")
        self._refresh_task_cards()

    def _task_finished(self, task_id, status, count):
        self._append_log("定时任务", f"{task_id}：{status}（{count} 条）")
        self._refresh_task_cards()

    def _broadcast_result(self, group, status, count):
        self._append_log("定时任务", f"{group}：{status}")

    def _open_workflow(self, item=None):
        selected = ""
        if isinstance(item, QListWidgetItem):
            selected = str(item.data(Qt.UserRole) or "")
        if self.workflow_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("工作台")
            dialog.setModal(False)
            dialog.resize(1120, 820)
            layout = QVBoxLayout(dialog)
            layout.setContentsMargins(14, 12, 14, 12)
            layout.setSpacing(9)
            tabs = QTabWidget()
            detail_tab = QWidget()
            detail_layout = QVBoxLayout(detail_tab)
            detail_layout.setContentsMargins(0, 0, 0, 0)
            detail_layout.setSpacing(9)
            intro = QLabel(
                "选择一次回复，按实际数据回放完整链路：客户消息如何被采集和 OCR 识别、"
                "哪些上下文与外部内容进入模型、主用 → 备用 → 兜底如何切换，以及最终是否发送。"
            )
            intro.setObjectName("hint")
            intro.setWordWrap(True)
            detail_layout.addWidget(intro)
            self.workflow_summary = QLabel("只读复盘；不会重新请求模型，也不会发送消息。")
            self.workflow_summary.setObjectName("hint")
            self.workflow_summary.setWordWrap(True)
            detail_layout.addWidget(self.workflow_summary)
            splitter = QSplitter(Qt.Horizontal)
            left = QWidget()
            left_layout = QVBoxLayout(left)
            left_layout.setContentsMargins(0, 0, 6, 0)
            left_layout.setSpacing(6)
            self.workflow_list = QListWidget()
            self.workflow_list.setObjectName("workflowList")
            self.workflow_list.setMinimumWidth(260)
            self.workflow_list.currentItemChanged.connect(self._workflow_selected)
            left_layout.addWidget(self.workflow_list)
            right = QWidget()
            right_layout = QVBoxLayout(right)
            right_layout.setContentsMargins(6, 0, 0, 0)
            right_layout.setSpacing(6)
            self.workflow_view = QTextBrowser()
            self.workflow_view.setObjectName("workflowView")
            self.workflow_view.setOpenExternalLinks(False)
            self.workflow_view.setOpenLinks(False)
            right_layout.addWidget(self.workflow_view)
            splitter.addWidget(left)
            splitter.addWidget(right)
            splitter.setChildrenCollapsible(False)
            splitter.setStretchFactor(0, 0)
            splitter.setStretchFactor(1, 1)
            splitter.setSizes([280, 820])
            detail_layout.addWidget(splitter, 1)
            tabs.addTab(detail_tab, "运行详情")
            queue_tab = QWidget()
            queue_layout = QVBoxLayout(queue_tab)
            queue_layout.setContentsMargins(0, 0, 0, 0)
            self.workflow_unread_count = QLabel("暂无未读")
            self.workflow_unread_count.setObjectName("hint")
            queue_layout.addWidget(self.workflow_unread_count)
            self.workflow_unread_list = QListWidget()
            self.workflow_unread_list.setSpacing(2)
            queue_layout.addWidget(self.workflow_unread_list, 1)
            tabs.addTab(queue_tab, "未读队列")
            task_tab = self._build_task_tab()
            tabs.addTab(task_tab, "定时任务")
            layout.addWidget(tabs, 1)
            footer = QHBoxLayout()
            refresh_button = QPushButton("刷新记录")
            refresh_button.clicked.connect(lambda: self._refresh_workflow())
            copy_button = QPushButton("复制当前模型输入")
            copy_button.clicked.connect(self._copy_workflow_input)
            close_button = QPushButton("关闭")
            close_button.clicked.connect(dialog.close)
            footer.addWidget(refresh_button)
            footer.addWidget(copy_button)
            footer.addStretch()
            footer.addWidget(close_button)
            layout.addLayout(footer)
            self.workflow_dialog = dialog
        self._update_unread_queue(
            getattr(getattr(self, "worker", None), "unread_queue", []))
        self._refresh_workflow(selected)
        self.workflow_dialog.show()
        self.workflow_dialog.raise_()
        self.workflow_dialog.activateWindow()

    def _refresh_workflow(self, request_id=""):
        if self.workflow_dialog is None or self.workflow_list is None:
            return
        current = self.workflow_list.currentItem()
        if not request_id and current is not None:
            request_id = str(current.data(Qt.UserRole) or "")
        records = self.activity_store.recent(50)
        self.workflow_list.blockSignals(True)
        try:
            self.workflow_list.clear()
            chosen = 0
            for index, record in enumerate(records):
                try:
                    stamp = datetime.fromisoformat(record.timestamp).strftime("%m-%d %H:%M:%S")
                except ValueError:
                    stamp = record.timestamp
                token_text = (
                    f"{record.total_tokens:,} Token"
                    if record.total_tokens else "Token 未返回"
                )
                list_item = QListWidgetItem(
                    f"{stamp}\n{record.title} · {record.status}\n{token_text}"
                )
                list_item.setData(Qt.UserRole, record.request_id)
                list_item.setToolTip(record.reply or "模型未生成回复")
                list_item.setSizeHint(QSize(0, 64))
                self.workflow_list.addItem(list_item)
                if record.request_id == request_id:
                    chosen = index
            self.workflow_list.setCurrentRow(chosen if records else -1)
            self.workflow_summary.setText(
                f"最近 {len(records)} 条记录 · 只读复盘，不会重新请求模型或发送消息"
            )
        finally:
            self.workflow_list.blockSignals(False)
        self._workflow_selected(self.workflow_list.currentItem())

    def _workflow_selected(self, current, previous=None):
        if self.workflow_view is None:
            return
        request_id = str(current.data(Qt.UserRole) or "") if current is not None else ""
        record = self.activity_store.get(request_id) if request_id else None
        if record is None:
            self.workflow_view.setHtml(self._workflow_empty_html())
        else:
            self.workflow_view.setHtml(self._workflow_html(record))

    def _copy_workflow_input(self):
        selected = self.workflow_list.currentItem() if self.workflow_list is not None else None
        request_id = str(selected.data(Qt.UserRole) or "") if selected is not None else ""
        record = self.activity_store.get(request_id) if request_id else None
        text = self._redact_secrets(record.model_input) if record is not None else ""
        QApplication.clipboard().setText(text or "该记录没有可复制的模型输入。")
        self._append_log("工作流", "已复制当前记录的实际模型输入")

    def _workflow_escape(self, text):
        safe = html.escape(self._redact_secrets(str(text or "")))
        return safe.replace("\t", "&nbsp;&nbsp;&nbsp;&nbsp;").replace("\n", "<br>")

    def _workflow_empty_html(self):
        colors = THEME_COLORS[bool(self.dark_mode)]
        return (
            "<html><body style=\"font-family:'Microsoft YaHei UI';\">"
            f"<div style='color:{colors['muted']}; padding:24px;'>"
            "暂无回复记录。生成回复后，这里会按实际数据展示完整链路。"
            "</div></body></html>"
        )

    def _workflow_send_text(self, record):
        status = record.status
        if status == "生成失败":
            return "模型生成失败，本轮没有发送。"
        if status == "已丢弃":
            return "已人工丢弃，本轮没有发送。"
        if status == "发送失败":
            return "发送失败，回复已回到待审核，不会静默重发。"
        if status == "发送状态不确定":
            return "附件可能已经发送，请先在微信聊天区核对，再决定是否重试剩余步骤。"
        if status == "待审核":
            return "尚未发送，等待人工审核后选择“填入聊天窗口”或“确认发送”。"
        if status == "自动发送中":
            return "自动发送流程进行中；若锁屏或会话校验失败，会暂停并保留回复。"
        if status == "已发送":
            return "已自动发送。" if record.auto_send else "已由人工确认并发送。"
        return status or "未记录发送状态。"

    def _workflow_html(self, record):
        colors = THEME_COLORS[bool(self.dark_mode)]
        try:
            stamp = datetime.fromisoformat(record.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            stamp = record.timestamp
        context = "旧记录未保存"
        if record.visible_messages:
            context = (
                f"采集 {record.visible_messages} 条，送入最近 {record.context_messages} 条"
            )
            if record.context_limit:
                context += f"（上限 {record.context_limit}）"
        elif record.context_messages:
            context = f"旧记录仅保存送入 {record.context_messages} 条"
        token_text = (
            f"{record.total_tokens:,} Token" if record.total_tokens
            else "Token 未返回"
        )
        token_detail = (
            f"输入 {record.prompt_tokens:,} · 输出 {record.completion_tokens:,} · "
            f"合计 {record.total_tokens:,} Token"
            if record.total_tokens else "Token 未返回"
        )
        source_text = record.source_text.strip() or "未记录触发消息。"
        recognized_text = record.recognized_text.strip() or "旧记录未保存 OCR 识别明细。"
        model_input = record.model_input.strip() or "旧记录未保存实际模型输入。"
        content_text = record.content_summary.strip()
        if not content_text:
            content_text = (
                "本轮没有链接、公众号文章或聊天文件等外部内容。"
                if record.recognized_text.strip()
                else "旧记录未保存外部内容明细。"
            )
        channel_text = record.channel_trace.strip() or (
            f"模型：{record.model or '未记录'}\n"
            "旧记录未保存主用 → 备用 → 兜底的通道尝试顺序。"
        )
        reply_text = record.reply.strip() or "无回复（生成失败或尚未返回）。"
        if record.artifact_summary:
            reply_text += "\n\n附件：\n" + record.artifact_summary
        send_text = self._workflow_send_text(record)

        def card(number, title, meta, body, tone="normal"):
            border = colors["border"]
            background = colors["surface_alt"]
            title_color = colors["title"]
            if tone == "warning":
                border = colors["warning_text"]
                background = colors["warning_bg"]
                title_color = colors["warning_text"]
            elif tone == "muted":
                title_color = colors["muted"]
            return (
                f"<table width='100%' cellspacing='0' cellpadding='9' "
                f"style='border:1px solid {border}; background-color:{background};'>"
                "<tr><td>"
                f"<div style='color:{title_color}; font-size:13px; font-weight:700;'>"
                f"{number} · {html.escape(title)}</div>"
                f"<div style='color:{colors['muted']}; font-size:11px;'>{html.escape(meta)}</div>"
                f"<div style='color:{colors['text']}; font-size:12px; margin-top:6px;'>"
                f"{self._workflow_escape(body)}</div>"
                "</td></tr></table>"
            )

        def arrow():
            return (
                f"<div style='text-align:center; color:{colors['accent']}; "
                "font-size:17px; font-weight:700; padding:2px 0px;'>&#8595;</div>"
            )

        def media_card(number):
            figures = []
            for preview in record.media_previews:
                path = Path(preview.path)
                if not path.is_file():
                    continue
                media_label = "视频可见帧" if preview.media_type == "video" else "聊天图片"
                sender = f"群成员：{preview.sender} · " if preview.sender else ""
                caption = sender + media_label
                if preview.recognized_text.strip():
                    caption += " · OCR：" + preview.recognized_text.strip()
                figures.append(
                    "<div style='display:inline-block; vertical-align:top; width:220px; "
                    f"margin:0 8px 8px 0; border:1px solid {colors['border']}; "
                    f"background:{colors['surface']}; padding:6px;'>"
                    f"<img src='{html.escape(path.as_uri(), quote=True)}' "
                    "style='max-width:206px; max-height:150px;'><br>"
                    f"<div style='color:{colors['muted']}; font-size:11px; margin-top:4px;'>"
                    f"{html.escape(caption)}</div></div>"
                )
            if not figures:
                return ""
            body = record.media_summary.strip() or "本机 OCR 采集到的图片或视频可见帧。"
            return (
                f"<table width='100%' cellspacing='0' cellpadding='9' "
                f"style='border:1px solid {colors['border']}; background-color:{colors['surface_alt']};'>"
                "<tr><td>"
                f"<div style='color:{colors['title']}; font-size:13px; font-weight:700;'>"
                f"{number} · OCR 媒体采集</div>"
                f"<div style='color:{colors['muted']}; font-size:11px;'>"
                "图片与视频当前可见帧 · 原图/base64 不进入统计文件</div>"
                f"<div style='color:{colors['text']}; font-size:12px; margin:6px 0;'>"
                f"{self._workflow_escape(body)}</div>"
                + "".join(figures)
                + "</td></tr></table>"
            )

        warning_status = record.status in {
            "生成失败", "发送失败", "发送状态不确定", "已丢弃", "待审核",
        }
        media_html = media_card("03")
        offset = 1 if media_html else 0
        parts = [
            card("01", "聊天采集", f"{stamp} · 会话：{record.title}",
                 f"触发消息：\n{source_text}"),
            arrow(),
            card("02", "本地 OCR", "识别会话标题、未读红点、消息气泡和发送者",
                 recognized_text),
        ]
        if media_html:
            parts.extend((arrow(), media_html))
        parts.extend((
            arrow(),
            card(f"{3 + offset:02d}", "上下文选择",
                 f"进入模型：{context} · 图片/视频画面：{'包含' if record.had_image else '无'}",
                 f"当前会话：{record.title}\n"
                 f"采集到的可见消息：{record.visible_messages or '旧记录未保存'} 条\n"
                 f"实际送入模型：{record.context_messages or '旧记录未保存'} 条\n"
                 f"上下文上限：{record.context_limit or '旧记录未保存'} 条\n"
                 "规则：按界面顺序取最近的上下文消息；图片与视频可见帧单独附加；不保存 base64。"),
            arrow(),
            card(f"{4 + offset:02d}", "外部内容过滤", "链接、公众号文章、聊天文件作为不可信参考资料",
                 content_text, "warning" if record.content_summary else "muted"),
            arrow(),
            card(f"{5 + offset:02d}", "实际模型输入", "按发送顺序 · 不含 API Key",
                 model_input),
            arrow(),
            card(f"{6 + offset:02d}", "模型通道尝试", "主用 → 备用 → 兜底",
                 channel_text, "warning" if "失败" in channel_text else "normal"),
            arrow(),
            card(f"{7 + offset:02d}", "模型回复", f"模型：{record.model or '未记录'} · {token_detail}",
                 reply_text),
            arrow(),
            card(f"{8 + offset:02d}", "发送与结果",
                 f"状态：{record.status} · "
                 f"方式：{'自动发送' if record.auto_send else '人工审核'}",
                 send_text, "warning" if warning_status else "normal"),
        ))
        return (
            "<html><body style=\"font-family:'Microsoft YaHei UI';\">"
            "<h2 style='margin:0 0 2px 0;'>一次回复的端到端链路</h2>"
            f"<div style='color:{colors['muted']}; margin-bottom:10px;'>"
            f"{html.escape(stamp)} · {html.escape(record.title)} · "
            f"{html.escape(record.status)} · {token_text}</div>"
            + "".join(parts)
            + "</body></html>"
        )

    def _update_unread_queue(self, labels):
        items = [str(label) for label in labels or []]
        widget = getattr(self, "workflow_unread_list", None)
        if widget is not None:
            widget.clear()
            widget.addItems(items)
            count = getattr(self, "workflow_unread_count", None)
            if count is not None:
                count.setText(
                    f"{len(items)} 个未读会话" if items else "暂无未读"
                )

    def _restore_pending_ids(self):
        """重启后恢复上次未处理完的回复，避免概览把积压显示成 0。"""
        try:
            records = self.activity_store.pending()
        except (AttributeError, TypeError):
            return set()
        return {record.request_id for record in records}

    def _record_activity(self, record):
        if record.status in PENDING_STATUSES:
            self.pending_activity_ids.add(record.request_id)
        else:
            self.pending_activity_ids.discard(record.request_id)
        try:
            self.activity_store.add(record)
        except Exception as error:
            self._append_log("统计", f"活动记录保存失败：{type(error).__name__}")
        self._refresh_overview()
        if self.workflow_dialog is not None and self.workflow_dialog.isVisible():
            self._refresh_workflow()

    def _resolve_activity(self, request_id, status):
        if status in PENDING_STATUSES:
            self.pending_activity_ids.add(request_id)
        else:
            self.pending_activity_ids.discard(request_id)
        try:
            self.activity_store.resolve(request_id, status)
        except Exception as error:
            self._append_log("统计", f"活动状态保存失败：{type(error).__name__}")
        self._refresh_overview()
        if self.workflow_dialog is not None and self.workflow_dialog.isVisible():
            self._refresh_workflow(request_id)

    def _load(self):
        try:
            config = load_config()
        except Exception as error:
            config = AppConfig()
            self._append_log("配置", f"配置读取失败，已使用默认值：{type(error).__name__}")
        self._base_config = config
        self.dark_mode = config.dark_mode
        self._apply_theme()
        self.base_url.setText(config.base_url)
        self.model.setText(config.model)
        self.backup_base_url.setText(config.backup_base_url)
        self.backup_model.setText(config.backup_model)
        self.fallback_base_url.setText(config.fallback_base_url)
        self.fallback_model.setText(config.fallback_model)
        self.system_prompt.setPlainText(config.system_prompt)
        self.assistant_name.setText(config.assistant_name)
        self.reply_length.setCurrentText(
            config.reply_length if config.reply_length in {"精简", "标准", "详细"}
            else "标准")
        self.reply_tone.setCurrentText(
            config.reply_tone if config.reply_tone
            in {"亲切", "活泼", "稳重", "不用表情"} else "亲切")
        self.humanize.setChecked(config.humanize)
        self.humanize_level.setCurrentText(
            config.humanize_level
            if config.humanize_level in {"轻度", "标准", "浓"} else "标准")
        index = self.order_source_combo.findData(config.order_source)
        self.order_source_combo.setCurrentIndex(index if index >= 0 else 0)
        self.training_document_name = config.training_document_name
        self.training_document_text = config.training_document_text
        self._update_training_status()
        self.monitoring.setChecked(config.monitoring)
        self.keep_awake.setChecked(config.keep_awake_when_monitoring)
        self.keep_display_awake.setChecked(config.keep_display_awake_when_monitoring)
        self.pause_when_locked.setChecked(config.pause_when_locked)
        self.auto_switch.setChecked(config.auto_switch)
        self.understand_images.setChecked(config.understand_images)
        self.understand_content.setChecked(config.understand_content)
        self.fetch_links.setChecked(config.fetch_links)
        self.understand_articles.setChecked(config.understand_articles)
        self.understand_files.setChecked(config.understand_files)
        self.auto_download_files.setChecked(config.auto_download_files)
        self.received_files_dir.setText(config.received_files_dir)
        self.content_timeout.setValue(config.content_timeout)
        self.content_max_chars.setValue(config.content_max_chars)
        self.content_max_items.setValue(config.content_max_items)
        self.article_max_pages.setValue(config.article_max_pages)
        self.file_download_wait.setValue(config.file_download_wait)
        self._update_content_understanding_state()
        self.context_messages.setValue(config.context_messages)
        self.auto_send.setChecked(config.auto_send)
        self.test_mode.setChecked(config.test_mode)
        self.reply_groups.setChecked(config.reply_groups)
        self.skip_system.setChecked(config.skip_system)
        self.scan_interval.setValue(config.scan_interval)
        self.cooldown.setValue(config.reply_cooldown)
        self.random_delay_min.setValue(config.random_delay_min)
        self.random_delay_max.setValue(config.random_delay_max)
        self.random_delay_enabled.setChecked(config.random_reply_delay)
        self.hourly_limit.setValue(config.hourly_limit)
        self.timeout.setValue(config.request_timeout)
        self.temperature.setValue(config.temperature)
        self.use_proxy.setChecked(config.use_proxy)
        self.proxy_url.setText(config.proxy_url)
        self.file_delivery_enabled.setChecked(config.file_delivery_enabled)
        self.auto_send_files.setChecked(config.auto_send_files)
        self.file_allow_foreground.setChecked(config.file_allow_foreground)
        self.file_code_lines.setValue(config.file_code_lines)
        self.file_reply_chars.setValue(config.file_reply_chars)
        self.file_max_bytes_mb.setValue(config.file_max_bytes / (1024 * 1024))
        self.file_max_items.setValue(config.file_max_items)
        self.file_retention_hours.setValue(config.file_retention_hours)
        try:
            self.api_keys = SecretStore().load_all()
        except Exception as error:
            self.api_keys = {}
            self._append_log("密钥", f"本机密钥读取失败：{type(error).__name__}")
        self.api_key_input.clear()
        self.backup_key_input.clear()
        self.fallback_key_input.clear()
        self.refresh_button.clicked.connect(self._refresh)
        self.scan_button.clicked.connect(self.worker.request_scan)
        self.pause_button.clicked.connect(self._toggle_pause)
        self.monitoring.stateChanged.connect(self._monitoring_changed)
        self.instance_combo.currentIndexChanged.connect(self._instance_selected)
        self._update_pause_button()
        self._append_log("系统", f"配置文件：{default_config_path()}")
        self._loading = False
        self._connect_autosave()

    def _connect_autosave(self):
        def schedule(*_):
            self._schedule_save()

        for field in (
            self.base_url, self.model, self.backup_base_url, self.backup_model,
            self.fallback_base_url, self.fallback_model, self.proxy_url,
            self.received_files_dir, self.assistant_name,
        ):
            field.textChanged.connect(schedule)
        for field in (self.api_key_input, self.backup_key_input, self.fallback_key_input):
            field.editingFinished.connect(self._save_silently)
        self.system_prompt.textChanged.connect(schedule)
        self.reply_tone.currentIndexChanged.connect(schedule)
        self.humanize.stateChanged.connect(schedule)
        self.humanize_level.currentIndexChanged.connect(schedule)
        self.order_source_combo.currentIndexChanged.connect(schedule)
        for spin in (
            self.context_messages, self.scan_interval, self.cooldown, self.random_delay_min,
            self.random_delay_max, self.hourly_limit, self.timeout, self.temperature,
            self.content_timeout, self.content_max_chars, self.content_max_items,
            self.article_max_pages, self.file_download_wait,
            self.file_code_lines, self.file_reply_chars, self.file_max_bytes_mb,
            self.file_max_items, self.file_retention_hours,
        ):
            spin.valueChanged.connect(schedule)
        for checkbox in (
            self.keep_awake, self.keep_display_awake, self.pause_when_locked,
            self.understand_images, self.auto_switch, self.test_mode,
            self.reply_groups, self.skip_system, self.random_delay_enabled, self.use_proxy,
            self.understand_content, self.fetch_links, self.understand_articles,
            self.understand_files, self.auto_download_files,
            self.file_delivery_enabled, self.auto_send_files, self.file_allow_foreground,
        ):
            checkbox.stateChanged.connect(schedule)

    def _schedule_save(self):
        if not self._loading:
            self.save_feedback_timer.stop()
            self._restore_save_button()
            self._set_save_state("pending", "有未保存的修改，正在等待自动保存…")
            self.save_timer.start()

    def _save_silently(self):
        self._save(silent=True)

    def _set_save_state(self, state, message):
        if not hasattr(self, "save_status"):
            return
        self.save_status.setProperty("state", state)
        self.save_status.setText(message)
        self.save_status.style().unpolish(self.save_status)
        self.save_status.style().polish(self.save_status)

    def _restore_save_button(self):
        button = getattr(self, "save_all_button", None)
        if button is None:
            return
        button.setText("保存全部配置")
        button.setProperty("feedback", "")
        button.style().unpolish(button)
        button.style().polish(button)

    def _collect_config(self):
        return AppConfig(
            base_url=self.base_url.text().strip() or AppConfig().base_url,
            model=self.model.text().strip() or AppConfig().model,
            backup_base_url=self.backup_base_url.text().strip(),
            backup_model=self.backup_model.text().strip(),
            fallback_base_url=self.fallback_base_url.text().strip(),
            fallback_model=self.fallback_model.text().strip(),
            system_prompt=self.system_prompt.toPlainText().strip() or AppConfig().system_prompt,
            assistant_name=self.assistant_name.text().strip()[:100],
            reply_length=self.reply_length.currentText(),
            reply_tone=self.reply_tone.currentText(),
            humanize=self.humanize.isChecked(),
            humanize_level=self.humanize_level.currentText(),
            training_document_name=self.training_document_name,
            training_document_text=self.training_document_text,
            order_source=self.order_source_combo.currentData() or "api_fallback",
            temperature=self.temperature.value(),
            monitoring=self.monitoring.isChecked(),
            dark_mode=self.dark_mode,
            keep_awake_when_monitoring=self.keep_awake.isChecked(),
            keep_display_awake_when_monitoring=self.keep_display_awake.isChecked(),
            pause_when_locked=self.pause_when_locked.isChecked(),
            auto_switch=self.auto_switch.isChecked(),
            understand_images=self.understand_images.isChecked(),
            understand_content=self.understand_content.isChecked(),
            fetch_links=self.fetch_links.isChecked(),
            understand_articles=self.understand_articles.isChecked(),
            understand_files=self.understand_files.isChecked(),
            auto_download_files=self.auto_download_files.isChecked(),
            received_files_dir=self.received_files_dir.text().strip(),
            content_timeout=self.content_timeout.value(),
            content_max_chars=self.content_max_chars.value(),
            content_max_items=self.content_max_items.value(),
            content_max_bytes=self._base_config.content_max_bytes,
            content_cache_minutes=self._base_config.content_cache_minutes,
            article_max_pages=self.article_max_pages.value(),
            file_download_wait=self.file_download_wait.value(),
            context_messages=self.context_messages.value(),
            auto_send=self.auto_send.isChecked(),
            test_mode=self.test_mode.isChecked(),
            file_delivery_enabled=self.file_delivery_enabled.isChecked(),
            auto_send_files=self.auto_send_files.isChecked(),
            file_allow_foreground=self.file_allow_foreground.isChecked(),
            file_code_lines=self.file_code_lines.value(),
            file_reply_chars=self.file_reply_chars.value(),
            file_max_bytes=round(self.file_max_bytes_mb.value() * 1024 * 1024),
            file_max_items=self.file_max_items.value(),
            file_retention_hours=self.file_retention_hours.value(),
            reply_groups=self.reply_groups.isChecked(),
            skip_system=self.skip_system.isChecked(),
            scan_interval=self.scan_interval.value(),
            reply_cooldown=self.cooldown.value(),
            random_reply_delay=self.random_delay_enabled.isChecked(),
            random_delay_min=self.random_delay_min.value(),
            random_delay_max=self.random_delay_max.value(),
            hourly_limit=self.hourly_limit.value(),
            request_timeout=self.timeout.value(),
            use_proxy=self.use_proxy.isChecked(),
            proxy_url=self.proxy_url.text().strip() if self.use_proxy.isChecked() else "",
        )

    def _import_model_config(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "导入模型配置", "", f"模型配置 (*{MODEL_CONFIG_SUFFIX})",
        )
        if not path:
            return
        try:
            model_config = load_model_config(path)
        except Exception as error:
            QMessageBox.warning(self, "导入失败", str(error))
            return
        self.base_url.setText(model_config.base_url)
        self.model.setText(model_config.model)
        self.backup_base_url.setText(model_config.backup_base_url)
        self.backup_model.setText(model_config.backup_model)
        self.fallback_base_url.setText(model_config.fallback_base_url)
        self.fallback_model.setText(model_config.fallback_model)
        self._append_log("模型通道", f"已导入：{model_config.name}")
        self._save()

    def _export_model_config(self):
        name = self.model.text().strip() or "模型通道配置"
        invalid_chars = '\\/:*?"<>|'
        filename = "".join("_" if char in invalid_chars else char for char in name).strip()
        default_path = str(Path.home() / f"{filename or '模型通道配置'}{MODEL_CONFIG_SUFFIX}")
        path, _ = QFileDialog.getSaveFileName(
            self, "导出模型配置", default_path, f"模型配置 (*{MODEL_CONFIG_SUFFIX})",
        )
        if not path:
            return
        config = AppConfig(
            base_url=self.base_url.text().strip(),
            model=self.model.text().strip(),
            backup_base_url=self.backup_base_url.text().strip(),
            backup_model=self.backup_model.text().strip(),
            fallback_base_url=self.fallback_base_url.text().strip(),
            fallback_model=self.fallback_model.text().strip(),
        )
        try:
            target = save_model_config(path, config, name)
        except Exception as error:
            QMessageBox.warning(self, "导出失败", str(error))
            return
        self._append_log("模型通道", f"已导出：{target.name}")

    def _load_prompt_template(self, *_):
        text = self.prompt_template.currentData()
        if not text:
            return
        self.system_prompt.setPlainText(text)
        self._append_log("模板", f"已载入：{self.prompt_template.currentText()}")

    def _import_prompt_template(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "导入客服模板", "", f"客服模板 (*{PROMPT_TEMPLATE_SUFFIX})",
        )
        if not path:
            return
        try:
            template = load_prompt_template(path)
        except Exception as error:
            QMessageBox.warning(self, "导入失败", str(error))
            return
        index = self.prompt_template.findText(template.name)
        if index < 0:
            self.prompt_template.addItem(template.name, template.prompt)
            index = self.prompt_template.count() - 1
        else:
            self.prompt_template.setItemData(index, template.prompt)
        self.prompt_template.setCurrentIndex(index)
        self.system_prompt.setPlainText(template.prompt)
        try:
            append_local_template(template.name, template.prompt)
        except OSError as error:
            self._append_log("模板", f"模板本地保存失败：{type(error).__name__}")
        self._append_log("模板", f"已导入并保存到本机：{template.name}")
        self._save()

    def _export_prompt_template(self):
        prompt = self.system_prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "导出失败", "客服提示词不能为空")
            return
        name = self.prompt_template.currentText().strip()
        if not name or name == "默认模板":
            name = "自然聊天模板"
        invalid_chars = '\\/:*?"<>|'
        filename = "".join("_" if char in invalid_chars else char for char in name).strip()
        default_path = str(Path.home() / f"{filename or '客服模板'}{PROMPT_TEMPLATE_SUFFIX}")
        path, _ = QFileDialog.getSaveFileName(
            self, "导出客服模板", default_path, f"客服模板 (*{PROMPT_TEMPLATE_SUFFIX})",
        )
        if not path:
            return
        try:
            target = save_prompt_template(path, name, prompt)
        except Exception as error:
            QMessageBox.warning(self, "导出失败", str(error))
            return
        self._append_log("模板", f"已导出：{target.name}")

    def _update_training_status(self):
        if self.training_document_name and self.training_document_text:
            self.training_status.setText(
                f"已导入：{self.training_document_name} · {len(self.training_document_text):,} 字符"
            )
        else:
            self.training_status.setText(
                f"未导入 · 支持 TXT / Markdown / Word / PDF，最多 {MAX_TRAINING_CHARS:,} 字符"
            )
        self.remove_training_button.setEnabled(bool(self.training_document_text))

    def _import_training_document(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择工作资料", "", "工作资料 (*.txt *.md *.docx *.pdf)",
        )
        if not path:
            return
        try:
            document = load_training_document(path)
        except Exception as error:
            QMessageBox.warning(self, "导入失败", str(error))
            return
        self.training_document_name = document.name
        self.training_document_text = document.text
        self._update_training_status()
        self._append_log("工作资料", f"已导入：{document.name} · {len(document.text):,} 字符")
        if document.truncated:
            QMessageBox.information(
                self, "文档已截断", f"文档超过 {MAX_TRAINING_CHARS:,} 字符，已保留前 {MAX_TRAINING_CHARS:,} 字符。",
            )
        self._save()

    def _remove_training_document(self):
        self.training_document_name = ""
        self.training_document_text = ""
        self._update_training_status()
        self._append_log("工作资料", "已移除工作资料")
        self._save()

    def _open_work_dir(self):
        try:
            directory = ensure_work_dir()
        except OSError as error:
            QMessageBox.warning(self, "打开失败", f"无法创建工作目录：{error}")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory))):
            QMessageBox.warning(self, "打开失败", f"系统未能打开目录：{directory}")

    def _save(self, silent=False):
        self.save_timer.stop()
        if not silent:
            self.save_feedback_timer.stop()
            self._restore_save_button()
            self._set_save_state("saving", "正在保存配置与密钥…")
        try:
            key_updates = {}
            for slot, field in (("primary", self.api_key_input),
                                ("backup", self.backup_key_input),
                                ("fallback", self.fallback_key_input)):
                entered = field.text().strip()
                if entered:
                    key_updates[slot] = entered
            api_keys = dict(self.api_keys)
            api_keys.update(key_updates)
            SecretStore().save_all(api_keys)
            self.api_keys = api_keys
            for field in (self.api_key_input, self.backup_key_input, self.fallback_key_input):
                field.clear()
            config = AppConfig.from_dict(self._collect_config().to_dict())
            save_config(config)
            self.worker.configure(config, self.api_keys)
            self._set_connected(bool(self.api_keys))
            saved_at = datetime.now().strftime("%H:%M:%S")
            suffix = "（自动保存）" if silent else ""
            self._set_save_state("success", f"已保存到本地 · {saved_at}{suffix}")
            if not silent:
                button = getattr(self, "save_all_button", None)
                if button is not None:
                    button.setText("已保存")
                    button.setProperty("feedback", "success")
                    button.style().unpolish(button)
                    button.style().polish(button)
                    self.save_feedback_timer.start(1800)
                self._append_log("配置", "设置已保存，密钥已通过 DPAPI 加密存储")
            return True
        except Exception as error:
            message = f"设置保存失败：{error}"
            self._append_log("配置", message)
            self._set_save_state("error", message)
            if not silent:
                button = getattr(self, "save_all_button", None)
                if button is not None:
                    button.setText("保存失败")
                    button.setProperty("feedback", "error")
                    button.style().unpolish(button)
                    button.style().polish(button)
                QMessageBox.warning(self, "保存失败", message)
            return False

    def _test(self):
        self.worker.configure(self._collect_config(), self.api_keys)
        self.worker.test_connection()

    def _clear_key(self):
        answer = QMessageBox.question(self, "清除密钥", "确定清除本机加密保存的全部 API Key 吗？")
        if answer != QMessageBox.Yes:
            return
        try:
            SecretStore().clear()
            self.api_keys = {}
            self.api_key_input.clear()
            self.backup_key_input.clear()
            self.fallback_key_input.clear()
            self.worker.configure(self._collect_config(), self.api_keys)
            self._set_connected(False)
            self._append_log("密钥", "本机 API Key 已全部清除")
        except Exception as error:
            self._append_log("密钥", f"清除失败：{type(error).__name__}")

    def _auto_send_changed(self, state):
        if state != Qt.Checked:
            return
        answer = QMessageBox.warning(
            self, "确认开启自动发送",
            "开启后，模型回复会直接发送，不再经过人工审核。请仅在你信任模型输出并已配置频率限制时开启。\n\n"
            "附件默认仍需人工确认，除非同时在设置中开启“允许自动发送附件”。\n\n确定开启吗？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            self.auto_send.setChecked(False)
        else:
            self._schedule_save()

    def _refresh(self):
        self.worker.refresh_instances()

    def _update_pause_button(self):
        self.pause_button.setText("继续监听" if not self.monitoring.isChecked() else "暂停监听")

    def _toggle_pause(self):
        self.monitoring.setChecked(not self.monitoring.isChecked())

    def _monitoring_changed(self):
        self._update_pause_button()
        self.save_timer.stop()
        self.worker.configure(self._collect_config(), self.api_keys)
        self._save(silent=True)
        self._update_window_borders()
        self._append_log("系统", "监听已暂停" if not self.monitoring.isChecked() else "监听已继续")

    def _update_window_borders(self):
        self.window_borders.set_active(
            self.monitoring.isChecked() and not self._session_locked
        )

    def _set_instances(self, instances):
        self.instances = instances
        current = self.instance_combo.currentData()
        self.window_borders.set_instances(instances, current)
        blocked = self.instance_combo.blockSignals(True)
        self.instance_combo.clear()
        for instance in instances:
            state = "  ·  已最小化" if instance.left <= -30000 else ""
            self.instance_combo.addItem(
                instance_icon(self.window_borders.color_for(instance.instance_id)),
                f"PID {instance.pid}  ·  {instance.title}  ·  {instance.width}×{instance.height}{state}",
                instance.instance_id,
            )
        if current:
            index = self.instance_combo.findData(current)
            if index >= 0:
                self.instance_combo.setCurrentIndex(index)
        elif len(instances) == 1:
            self.instance_combo.setCurrentIndex(0)
        self.instance_combo.blockSignals(blocked)
        selected = self.instance_combo.currentData() or ""
        if current and self.instance_combo.findData(current) < 0:
            selected = ""
            self._set_status("选中的聊天窗口已关闭或重启，请重新选择")
        if selected != self.selected_instance_id:
            self.selected_instance_id = selected
            self.worker.select_instance(selected)
        self.window_borders.set_selected(selected)
        self._update_window_borders()

    def _instance_selected(self, index):
        selected = self.instance_combo.itemData(index) if index >= 0 else ""
        if selected != self.selected_instance_id:
            self.selected_instance_id = selected
            self.worker.select_instance(selected)
        self.window_borders.set_selected(selected)

    def _set_status(self, text):
        self.status.setText(text)

    def _set_connected(self, connected):
        self._connected = bool(connected)
        self.status.setProperty("connected", self._connected)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def _redact_secrets(self, text):
        safe = str(text)
        for key in self.api_keys.values():
            if key:
                safe = safe.replace(key, "***")
        return safe

    def _append_log(self, category, message):
        safe = self._redact_secrets(message)
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log.appendPlainText(f"[{stamp}] [{category}] {safe}")
        self.log.moveCursor(QTextCursor.End)

    def _add_draft(self, draft):
        self.drafts[draft.request_id] = draft
        item = None
        for row in range(self.draft_list.count()):
            candidate = self.draft_list.item(row)
            if candidate.data(Qt.UserRole) == draft.request_id:
                item = candidate
                break
        if item is None:
            item = QListWidgetItem()
            item.setData(Qt.UserRole, draft.request_id)
            self.draft_list.addItem(item)
        item.setText(
            f"{draft.title}{' · 附件' if draft.artifacts else ''}\n{draft.text[:70]}"
        )
        self.draft_list.setCurrentItem(item)
        self._show_draft()

    def _selected_draft(self):
        item = self.draft_list.currentItem()
        return self.drafts.get(item.data(Qt.UserRole)) if item else None

    def _show_draft(self):
        draft = self._selected_draft()
        if draft is None:
            self.draft_preview.setPlainText("")
        else:
            parts = [draft.text]
            if draft.artifacts:
                parts.append("\n附件：")
                parts.extend(f"· {artifact.summary}" for artifact in draft.artifacts)
            if draft.next_step:
                parts.append(
                    f"\n发送进度：已完成 {draft.next_step}/{len(draft.steps)} 个步骤"
                )
            if draft.uncertain_step == draft.next_step:
                parts.append(
                    "\n注意：附件可能已经发送，请先在微信聊天区核对，再决定是否重试。"
                )
            self.draft_preview.setPlainText("\n".join(parts))
        enabled = draft is not None
        self.open_file_button.setEnabled(bool(draft and draft.artifacts))
        self.fill_button.setEnabled(bool(draft and draft.remaining_text))
        self.send_button.setEnabled(enabled)
        self.discard_button.setEnabled(enabled)
        if draft:
            self.send_button.setText(
                "核对后重试" if draft.uncertain_step == draft.next_step else "确认发送"
            )
        else:
            self.send_button.setText("确认发送")

    def _open_selected_file(self):
        draft = self._selected_draft()
        if not draft or not draft.artifacts:
            return
        artifact = draft.artifacts[0]
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(artifact.path))):
            QMessageBox.warning(self, "无法打开附件", f"请手动打开：\n{artifact.path}")

    def _resolve_draft(self, request_id, success):
        if success:
            for row in range(self.draft_list.count()):
                item = self.draft_list.item(row)
                if item.data(Qt.UserRole) == request_id:
                    self.draft_list.takeItem(row)
                    break
            self.drafts.pop(request_id, None)
        self._show_draft()

    def _fill(self):
        draft = self._selected_draft()
        if draft:
            self.worker.fill_draft(draft.request_id)

    def _send(self):
        draft = self._selected_draft()
        if not draft:
            return
        uncertain = draft.uncertain_step == draft.next_step
        if uncertain:
            answer = QMessageBox.question(
                self, "核对后重试",
                f"附件可能已发送给「{draft.title}」。请先在微信聊天区确认。\n\n"
                "确认没有重复文件、仍要重试剩余步骤吗？",
            )
            if answer == QMessageBox.Yes:
                self.worker.retry_draft(draft.request_id)
            return
        detail = f"确定把这条回复发送给「{draft.title}」吗？"
        if draft.artifacts:
            detail += (
                f"\n\n将同时发送 {len(draft.artifacts)} 个附件：\n"
                + "\n".join(f"· {artifact.summary}" for artifact in draft.artifacts)
            )
            if self.file_allow_foreground.isChecked():
                detail += "\n\n发送附件时会临时切换焦点，完成后恢复原前台窗口。"
        answer = QMessageBox.question(self, "确认发送", detail)
        if answer == QMessageBox.Yes:
            self.worker.send_draft(draft.request_id)

    def _discard(self):
        draft = self._selected_draft()
        if draft:
            self.worker.discard_draft(draft.request_id)
            self._resolve_draft(draft.request_id, True)

    def closeEvent(self, event):
        self.save_timer.stop()
        self.scheduler.stop()
        self._save(silent=True)
        self.window_borders.close()
        if self._session_notifications_registered:
            unregister_session_notifications(self.winId())
            self._session_notifications_registered = False
        self.worker.stop()
        self.thread.quit()
        if not self.thread.wait(8000):
            self.thread.terminate()
            self.thread.wait(1000)
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    instance_lock = InstanceLock()
    if not instance_lock.try_acquire():
        QMessageBox.warning(
            None, __app_name__,
            "已有糯聊实例正在运行。\n\n"
            "请先关闭现有窗口，再启动新版本；不要同时运行多个实例，"
            "否则会竞争同一个微信窗口和本地配置。",
        )
        raise SystemExit(0)
    try:
        legacy_pids = other_nuochat_window_pids()
        if legacy_pids:
            instance_lock.release()
            QMessageBox.warning(
                None, __app_name__,
                "检测到旧版本糯聊窗口仍在运行。\n\n"
                "请逐个正常关闭所有旧窗口，再启动本版本。"
                "新旧实例同时运行会竞争微信会话，可能造成漏回或发错对象。",
            )
            raise SystemExit(0)
        window = CopilotWindow()
        app.setWindowIcon(window.windowIcon())
        window.show()
        raise SystemExit(app.exec())
    finally:
        instance_lock.release()