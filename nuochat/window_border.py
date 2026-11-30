import ctypes
from ctypes import wintypes

from PySide6.QtCore import QObject, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

from .capture import u32


u32.GetForegroundWindow.argtypes = []
u32.GetForegroundWindow.restype = wintypes.HWND

INSTANCE_COLORS = (
    "#22C55E", "#3B82F6", "#F59E0B", "#A855F7", "#EC4899",
    "#06B6D4", "#F97316", "#84CC16", "#6366F1", "#14B8A6",
)


def instance_icon(color, size=14):
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(1, 1, size - 2, size - 2)
    painter.end()
    return QIcon(pixmap)


class InstanceBorder(QWidget):
    def __init__(self, color, parent=None):
        super().__init__(
            parent,
            Qt.Tool
            | Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.WindowTransparentForInput
            | Qt.WindowDoesNotAcceptFocus,
        )
        self._color = QColor(color)
        self._selected = False
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.NoFocus)

    def set_selected(self, selected):
        self._selected = bool(selected)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color = self._color
        if not self._selected:
            color.setAlpha(210)
        painter.setPen(QPen(color, 5 if self._selected else 3))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(self.rect().adjusted(3, 3, -3, -3), 9, 9)


class WindowBorderManager(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._instances = {}
        self._borders = {}
        self._colors = {}
        self._used_colors = set()
        self._next_color = 0
        self._selected = ""
        self._active = False
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._update_positions)

    def color_for(self, instance_id):
        if instance_id not in self._colors:
            while True:
                index = self._next_color
                self._next_color += 1
                if index < len(INSTANCE_COLORS):
                    color = INSTANCE_COLORS[index]
                else:
                    color = QColor.fromHsv(
                        int((index * 137.508) % 360), 185, 235,
                    ).name()
                if color not in self._used_colors:
                    break
            self._colors[instance_id] = color
            self._used_colors.add(color)
        return self._colors[instance_id]

    def set_instances(self, instances, selected_id=""):
        self._instances = {item.instance_id: item for item in instances}
        for instance_id in self._instances:
            self.color_for(instance_id)
        for instance_id in list(self._borders):
            if instance_id not in self._instances:
                border = self._borders.pop(instance_id)
                border.hide()
                border.deleteLater()
        for instance_id in self._instances:
            if instance_id not in self._borders:
                self._borders[instance_id] = InstanceBorder(
                    self.color_for(instance_id),
                )
        self.set_selected(selected_id)
        if self._active:
            self._update_positions()

    def set_selected(self, instance_id):
        self._selected = instance_id if instance_id in self._instances else ""
        for key, border in self._borders.items():
            border.set_selected(key == self._selected)

    def set_active(self, active):
        active = bool(active)
        if active == self._active:
            return
        self._active = active
        if active:
            self._timer.start()
            self._update_positions()
        else:
            self._timer.stop()
            for border in self._borders.values():
                border.hide()

    def _window_rect(self, hwnd):
        if not u32.IsWindowVisible(hwnd) or u32.IsIconic(hwnd):
            return None
        rect = wintypes.RECT()
        if not u32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        return QRect(rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)

    def _device_pixel_ratio(self, rect):
        center = rect.center()
        for screen in QApplication.screens():
            ratio = screen.devicePixelRatio()
            geometry = screen.geometry()
            physical = QRect(
                round(geometry.x() * ratio),
                round(geometry.y() * ratio),
                round(geometry.width() * ratio),
                round(geometry.height() * ratio),
            )
            if physical.contains(center):
                return ratio
        return QApplication.primaryScreen().devicePixelRatio()

    def _update_positions(self):
        if not self._active:
            return
        foreground = u32.GetForegroundWindow()
        for instance_id, border in self._borders.items():
            instance = self._instances.get(instance_id)
            if not instance or foreground != instance.hwnd:
                border.hide()
                continue
            rect = self._window_rect(instance.hwnd)
            if rect is None or rect.width() < 200 or rect.height() < 200:
                border.hide()
                continue
            ratio = self._device_pixel_ratio(rect)
            margin = 4
            border.setGeometry(
                round(rect.x() / ratio) - margin,
                round(rect.y() / ratio) - margin,
                round(rect.width() / ratio) + margin * 2,
                round(rect.height() / ratio) + margin * 2,
            )
            border.show()
            border.raise_()

    def close(self):
        self.set_active(False)
        for border in self._borders.values():
            border.close()
            border.deleteLater()
        self._borders.clear()
