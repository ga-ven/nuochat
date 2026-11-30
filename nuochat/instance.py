import ctypes
import os
import sys
from ctypes import wintypes
from pathlib import Path

from PySide6.QtCore import QLockFile

from . import __app_name__
from .config import app_root


ENUM_WINDOWS_PROC = (
    ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    if sys.platform == "win32" else None
)


def other_nuochat_window_pids():
    """Find visible NuoChat windows from older versions that do not hold our lock."""
    if sys.platform != "win32":
        return []
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    # Do not set EnumWindows.argtypes here. Other modules use their own callback
    # type; a global callback type makes ctypes reject otherwise valid enumerators.
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    found = set()
    current_pid = os.getpid()
    image_cache = {}

    def image_name(pid):
        if pid in image_cache:
            return image_cache[pid]
        process = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            image_cache[pid] = ""
            return ""
        try:
            buffer = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(buffer))
            if not kernel32.QueryFullProcessImageNameW(process, 0, buffer, ctypes.byref(size)):
                image_cache[pid] = ""
                return ""
            name = os.path.basename(buffer.value).casefold()
            image_cache[pid] = name
            return name
        finally:
            kernel32.CloseHandle(process)

    def window_title(hwnd):
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buffer = ctypes.create_unicode_buffer(length + 1)
        if not user32.GetWindowTextW(hwnd, buffer, len(buffer)):
            return ""
        return buffer.value.casefold()

    @ENUM_WINDOWS_PROC
    def visit(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value and pid.value != current_pid:
            if (image_name(pid.value).startswith("nuochat")
                    or __app_name__.casefold() in window_title(hwnd)):
                found.add(int(pid.value))
        return True

    user32.EnumWindows(visit, 0)
    return sorted(found)


class InstanceLock:
    """Keep one live NuoChat window per installation/data root."""

    def __init__(self, path=None, stale_lock_ms=30_000):
        self.path = Path(path) if path is not None else app_root() / ".nuochat.lock"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = QLockFile(str(self.path))
        self._lock.setStaleLockTime(max(0, int(stale_lock_ms)))
        self._acquired = False

    def try_acquire(self):
        if self._acquired:
            return True
        self._acquired = self._lock.tryLock(0)
        return self._acquired

    def release(self):
        if self._acquired:
            self._lock.unlock()
            self._acquired = False

    def __enter__(self):
        if not self.try_acquire():
            raise RuntimeError("NuoChat is already running")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
