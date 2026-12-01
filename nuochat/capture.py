import ctypes
import hashlib
import os
import threading
import time
from contextlib import contextmanager
from ctypes import wintypes

import cv2
import numpy as np

from .models import ChatArea, WeChatInstance

u32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
k32 = ctypes.windll.kernel32

_PER_MONITOR_AWARE_V2 = wintypes.HANDLE(-4)
u32.SetThreadDpiAwarenessContext.argtypes = [wintypes.HANDLE]
u32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
u32.IsIconic.argtypes = [wintypes.HWND]
u32.IsIconic.restype = wintypes.BOOL
u32.IsWindowVisible.argtypes = [wintypes.HWND]
u32.IsWindowVisible.restype = wintypes.BOOL
u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
u32.GetWindowThreadProcessId.restype = wintypes.DWORD
u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
u32.GetWindowTextW.restype = ctypes.c_int
u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
u32.GetWindowRect.restype = wintypes.BOOL
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.OpenProcess.restype = wintypes.HANDLE
k32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
]
k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
k32.GetProcessTimes.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME),
    ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME),
]
k32.GetProcessTimes.restype = wintypes.BOOL
k32.CloseHandle.argtypes = [wintypes.HANDLE]
k32.CloseHandle.restype = wintypes.BOOL


@contextmanager
def per_monitor_dpi():
    previous = u32.SetThreadDpiAwarenessContext(_PER_MONITOR_AWARE_V2)
    try:
        yield
    finally:
        u32.SetThreadDpiAwarenessContext(previous)


class _BitmapHeader(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("width", wintypes.LONG), ("height", wintypes.LONG),
        ("planes", wintypes.WORD), ("bits", wintypes.WORD), ("compression", wintypes.DWORD),
        ("image_size", wintypes.DWORD), ("x_ppm", wintypes.LONG), ("y_ppm", wintypes.LONG),
        ("colors_used", wintypes.DWORD), ("colors_important", wintypes.DWORD),
    ]


def _process_identity(pid):
    handle = k32.OpenProcess(0x1000, False, pid)
    if not handle:
        return "", 0
    try:
        name = ctypes.create_unicode_buffer(1024)
        length = wintypes.DWORD(1024)
        ok = k32.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(length))
        created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
        timed = k32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                    ctypes.byref(kernel), ctypes.byref(user))
        stamp = ((created.dwHighDateTime << 32) | created.dwLowDateTime) if timed else 0
        return (os.path.basename(name.value).lower() if ok else ""), stamp
    finally:
        k32.CloseHandle(handle)


def list_instances():
    groups = {}
    cache = {}

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def visit(hwnd, _):
        if not u32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value not in cache:
            cache[pid.value] = _process_identity(pid.value)
        executable, started = cache[pid.value]
        if executable not in {"weixin.exe", "wechat.exe"} or not started:
            return True
        title = ctypes.create_unicode_buffer(256)
        u32.GetWindowTextW(hwnd, title, 256)
        rect = wintypes.RECT()
        u32.GetWindowRect(hwnd, ctypes.byref(rect))
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if width < 200 and height < 200 and not u32.IsIconic(hwnd):
            return True
        key = (pid.value, started)
        groups.setdefault(key, []).append(WeChatInstance(
            hwnd=hwnd, pid=pid.value, started=started, width=width, height=height,
            left=rect.left, top=rect.top, title=title.value or "微信",
        ))
        return True

    u32.EnumWindows(visit, 0)
    instances = []
    for records in groups.values():
        main = [item for item in records if item.title == "微信"]
        chosen = max(main or records, key=lambda item: item.width * item.height)
        instances.append(chosen)
    return sorted(instances, key=lambda item: item.pid)


def resolve_instance(instance_id):
    for instance in list_instances():
        if instance.instance_id == instance_id:
            return instance
    raise RuntimeError("选中的聊天窗口已关闭或重启，请重新选择")


_FRAME_STATE_LOCK = threading.Lock()
_FRAME_STATES = {}
_WGC_LOCK = threading.Lock()
_WGC_SESSIONS = {}
_WGC_DISABLED = False


class _GraphicsCaptureSession:
    def __init__(self, hwnd):
        from windows_capture import WindowsCapture

        self.hwnd = hwnd
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._closed = threading.Event()
        self._frame = None
        self._control = None
        capture = WindowsCapture(
            cursor_capture=False,
            draw_border=False,
            minimum_update_interval=50,
            window_hwnd=hwnd,
        )

        @capture.event
        def on_frame_arrived(frame, control):
            bgr = np.ascontiguousarray(frame.frame_buffer[:, :, :3])
            with self._lock:
                self._frame = bgr
            self._ready.set()

        @capture.event
        def on_closed():
            self._closed.set()
            self._ready.set()

        self._control = capture.start_free_threaded()

    @property
    def finished(self):
        return self._closed.is_set() or (
            self._control is not None and self._control.is_finished()
        )

    def get(self, timeout):
        if self.finished:
            return None
        if self._frame is None and not self._ready.wait(timeout):
            return None
        if self.finished:
            return None
        with self._lock:
            return self._frame

    def stop(self):
        if self._control is not None:
            self._control.stop()


def _wgc_frame(hwnd, timeout=1.5):
    global _WGC_DISABLED
    with _WGC_LOCK:
        if _WGC_DISABLED:
            return None
        session = _WGC_SESSIONS.get(hwnd)
        if session is not None and session.finished:
            session.stop()
            _WGC_SESSIONS.pop(hwnd, None)
            session = None
        if session is None:
            try:
                session = _GraphicsCaptureSession(hwnd)
            except Exception:
                _WGC_DISABLED = True
                return None
            _WGC_SESSIONS[hwnd] = session
    return session.get(timeout)


def close_captures():
    with _WGC_LOCK:
        sessions = list(_WGC_SESSIONS.values())
        _WGC_SESSIONS.clear()
    for session in sessions:
        session.stop()


def _remember_frame_state(hwnd, frame_width, frame_height, window_width, window_height):
    state = (
        window_width / frame_width,
        window_height / frame_height,
        frame_width,
        frame_height,
    )
    with _FRAME_STATE_LOCK:
        _FRAME_STATES[hwnd] = state


def frame_scale(hwnd):
    with _FRAME_STATE_LOCK:
        state = _FRAME_STATES.get(hwnd)
    return state[:2] if state else (1.0, 1.0)


def frame_size(hwnd):
    with _FRAME_STATE_LOCK:
        state = _FRAME_STATES.get(hwnd)
    return state[2:] if state else (0, 0)


def _rgb_frame(frame):
    return np.ascontiguousarray(frame[:, :, :3][:, :, ::-1])


def grab(hwnd):
    if u32.IsIconic(hwnd):
        return None, None
    rect = wintypes.RECT()
    if not u32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None, None
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width < 200 or height < 200:
        return None, None
    frame = _wgc_frame(hwnd)
    if frame is not None and frame.size:
        _remember_frame_state(hwnd, frame.shape[1], frame.shape[0], width, height)
        return _rgb_frame(frame), (rect.left, rect.top, width, height)
    frame, screen_rect = _grab_print_window(hwnd)
    if frame is not None:
        _remember_frame_state(hwnd, frame.shape[1], frame.shape[0], width, height)
    return frame, screen_rect


def _grab_print_window(hwnd):
    rect = wintypes.RECT()
    if not u32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None, None
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width < 200 or height < 200:
        return None, None
    window_dc = u32.GetWindowDC(hwnd)
    if not window_dc:
        return None, None
    memory_dc = gdi32.CreateCompatibleDC(window_dc)
    bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
    try:
        if not memory_dc or not bitmap:
            return None, None
        gdi32.SelectObject(memory_dc, bitmap)
        if not u32.PrintWindow(hwnd, memory_dc, 2):
            return None, None
        header = _BitmapHeader()
        header.size = ctypes.sizeof(header)
        header.width, header.height = width, -height
        header.planes, header.bits, header.compression = 1, 32, 0
        buffer = ctypes.create_string_buffer(width * height * 4)
        copied = gdi32.GetDIBits(memory_dc, bitmap, 0, height, buffer, ctypes.byref(header), 0)
        if copied != height:
            return None, None
        bgra = np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 4)
        rgb = np.ascontiguousarray(bgra[:, :, 2::-1])
        return rgb, (rect.left, rect.top, width, height)
    finally:
        if bitmap:
            gdi32.DeleteObject(bitmap)
        if memory_dc:
            gdi32.DeleteDC(memory_dc)
        u32.ReleaseDC(hwnd, window_dc)


def locate_chat_area(frame):
    if frame is None:
        return None
    height, width = frame.shape[:2]
    sample = frame[::8, width // 2::8].reshape(-1, 3)
    colors, counts = np.unique(sample, axis=0, return_counts=True)
    background = tuple(int(value) for value in colors[counts.argmax()])
    distance = np.abs(frame.astype(np.int16) - np.asarray(background)).sum(axis=2)
    mask = distance <= 8
    header_top, header_bottom = max(20, height // 10), min(height // 5, height - 20)
    columns = np.maximum(
        mask[header_top:header_bottom].mean(axis=0),
        mask[height // 4:height * 3 // 4].mean(axis=0),
    )
    # 大图片或长消息可能占据聊天区中段，单纯按局部背景占比会把左边界推到内容右侧。
    # 整列颜色的下四分位数仍能识别真正的聊天面板，同时排除颜色不同的会话列表和图标栏。
    columns = np.maximum(columns, (np.quantile(distance, 0.25, axis=0) <= 8))
    column_match = columns > 0.30
    edges = np.diff(np.r_[False, column_match, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    minimum_left = max(20, int(width * 0.12))
    # 深色主题左侧图标栏可能与聊天区同色，取最长列段并合并窄内容造成的近邻断点。
    runs = [(int(end - start), int(start), int(end))
            for start, end in zip(starts, ends)
            if start >= minimum_left and end - start >= 4]
    if not runs:
        return None
    supported = [run for run in runs
                 if mask[:, run[1]:run[2]].mean() >= 0.25]
    if supported:
        runs = supported
    merged = []
    maximum_gap = max(12, int(width * 0.12))
    for length, start, end in runs:
        if merged and start - merged[-1][2] <= maximum_gap:
            previous_length, previous_start, previous_end = merged[-1]
            merged[-1] = (previous_length + length + start - previous_end,
                          previous_start, end)
        else:
            merged.append((length, start, end))
    merged = [run for run in merged if run[0] >= 120]
    if not merged:
        return None
    _, left, right = max(merged)
    rows = mask[:, left:right].mean(axis=1)
    pane_top = int(np.argmax(rows > 0.90))
    pane_bottom = height - int(np.argmax(rows[::-1] > 0.90))
    if (right - left < 120 or pane_bottom - pane_top < 160
            or left < max(20, int(width * 0.12)) or sum(background) < 10):
        return None
    panel = frame[pane_top:pane_bottom, left:right].astype(np.int16)
    separators = pane_top + np.where(
        (panel.std(axis=(1, 2)) < 4) & (rows[pane_top:pane_bottom] < 0.10)
    )[0]
    separated = [int(value) for index, value in enumerate(separators)
                 if index == 0 or value - separators[index - 1] > 3]
    input_candidates = [value for value in separated
                        if value > pane_top + (pane_bottom - pane_top) * 0.45]
    input_top = input_candidates[0] if input_candidates else pane_bottom
    header_candidates = [value for value in separated
                         if pane_top + 55 < value < input_top - 50]
    chat_top = header_candidates[-1] if header_candidates else pane_top + 60
    if input_top - chat_top < 50:
        return None
    return ChatArea(left, chat_top, right, input_top, background, pane_top)


def _red_mask(region):
    red = region[:, :, 0].astype(np.int16)
    green = region[:, :, 1].astype(np.int16)
    blue = region[:, :, 2].astype(np.int16)
    return ((red > 190) & (green < 135) & (blue < 135)
            & (red - green > 80) & (red - blue > 80)).astype(np.uint8)


def _unread_component_centers(mask, minimum_side, maximum_side, minimum_area,
                              minimum_fill, minimum_aspect, maximum_aspect):
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    centers = []
    for index in range(1, count):
        left, top, box_width, box_height, area = stats[index]
        if not (minimum_area <= area <= maximum_side * maximum_side * 4
                and minimum_side <= box_width <= maximum_side
                and minimum_side <= box_height <= maximum_side):
            continue
        fill = area / float(box_width * box_height)
        aspect = box_width / float(box_height)
        if (fill >= minimum_fill
                and minimum_aspect <= aspect <= maximum_aspect):
            centers.append(int(top + box_height // 2))
    return centers


def _numbered_avatar_unread_centers(frame, x0):
    _, width = frame.shape[:2]
    # 角标只在头像右上角；窗口过宽会把名字旁的红色表情/图标误判成未读。
    left = max(0, int(x0 * 0.24))
    right = min(width, int(x0 * 0.34))
    if right <= left:
        return []
    minimum_side = max(6, int(x0 * 0.025))
    maximum_side = max(minimum_side + 1, int(x0 * 0.075))
    contours, hierarchy = cv2.findContours(
        _red_mask(frame[:, left:right]), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE,
    )
    if hierarchy is None:
        return []
    centers = []
    for index, contour in enumerate(contours):
        if hierarchy[0][index][3] != -1:
            continue
        _, y, box_width, box_height = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if not (minimum_side <= box_width <= maximum_side
                and minimum_side <= box_height <= maximum_side
                and 0.75 <= box_width / box_height <= 1.33
                and area >= box_width * box_height * 0.45):
            continue
        hole_area = 0.0
        child = hierarchy[0][index][2]
        while child != -1:
            hole_area += cv2.contourArea(contours[child])
            child = hierarchy[0][child][0]
        if max(2.0, area * 0.04) <= hole_area <= area * 0.55:
            centers.append(int(y + box_height // 2))
    return centers


def find_unread_rows(frame, x0, band=170):
    if frame is None or x0 <= 4:
        return []
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        return []
    x0 = int(x0)
    scan_band = max(1, min(max(band, int(x0 * 0.32)), int(x0 * 0.30)))
    start = max(0, x0 - scan_band)
    end = min(width, x0 - 4)
    minimum_side = max(4, int(x0 * 0.012))
    maximum_side = min(
        max(minimum_side + 1, int(x0 * 0.09)), max(1, height // 6),
    )
    minimum_area = max(4, int((x0 * 0.018) ** 2 * 0.30))
    centers = []
    if end > start:
        centers.extend(_unread_component_centers(
            _red_mask(frame[:, start:end]),
            minimum_side, maximum_side, minimum_area,
            minimum_fill=0.42, minimum_aspect=0.55, maximum_aspect=2.2,
        ))

    # 群未读数字红标贴在头像右上角，不在会话行最右侧。
    centers.extend(_numbered_avatar_unread_centers(frame, x0))

    # 免打扰群聊的灰色未读点也在会话行最右侧；普通头像细节不算未读。
    if end > start:
        rgb = frame[:, start:end].astype(np.int16)
        spread = rgb.max(axis=2) - rgb.min(axis=2)
        brightness = rgb.mean(axis=2)
        gray_mask = ((spread <= 35) & (brightness >= 80)
                     & (brightness <= 210)).astype(np.uint8)
        gray_minimum = max(5, int(x0 * 0.012))
        gray_maximum = max(gray_minimum + 1, int(x0 * 0.030))
        gray_area = max(4, int(gray_minimum * gray_minimum * 0.25))
        centers.extend(_unread_component_centers(
            gray_mask, gray_minimum, gray_maximum, gray_area,
            minimum_fill=0.65, minimum_aspect=0.85, maximum_aspect=1.18,
        ))

    centers.sort()
    unique = []
    deduplicate = max(6, int(x0 * 0.015))
    for center in centers:
        if not unique or center - unique[-1] > deduplicate:
            unique.append(center)
    return unique


def is_selected_row(frame, y, x0):
    if frame is None or x0 <= 4:
        return False
    height, width = frame.shape[:2]
    center = int(y)
    if height <= 0 or width <= 0 or not 0 <= center < height:
        return False
    half_height = max(8, int(x0 * 0.025))
    left = max(0, int(x0 * 0.70))
    right = min(width, int(x0) - 4)
    top = max(0, center - half_height)
    bottom = min(height, center + half_height + 1)
    if right <= left or bottom <= top:
        return False
    # 只采样会话行右侧背景，避开头像和红色未读标记。
    sample = frame[top:bottom, left:right:2].reshape(-1, 3)
    if sample.size == 0:
        return False
    quantized = (sample // 16) * 16
    colors, counts = np.unique(quantized, axis=0, return_counts=True)
    index = int(counts.argmax())
    red, green, blue = (int(value) for value in colors[index])
    return (
        float(counts[index]) / len(sample) >= 0.45
        and green >= 80
        and green - max(red, blue) >= 18
    )


def wait_for_frame(hwnd, attempts=3, delay=0.12):
    if u32.IsIconic(hwnd):
        return None, None
    for _ in range(attempts):
        frame, rect = grab(hwnd)
        if frame is not None:
            return frame, rect
        time.sleep(delay)
    return None, None


def wait_for_changed_frame(hwnd, previous_frame, attempts=15, delay=0.10):
    """Wait for a post-click frame instead of returning the WGC cached frame."""
    if u32.IsIconic(hwnd) or previous_frame is None:
        return wait_for_frame(hwnd, attempts=attempts, delay=delay)
    previous_digest = hashlib.sha1(
        memoryview(np.ascontiguousarray(previous_frame)).cast("B")
    ).digest()
    for _ in range(attempts):
        frame, rect = grab(hwnd)
        if frame is not None:
            digest = hashlib.sha1(
                memoryview(np.ascontiguousarray(frame)).cast("B")
            ).digest()
            if digest != previous_digest:
                return frame, rect
        time.sleep(delay)
    return None, None
