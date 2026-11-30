import ctypes
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from nuochat.instance import InstanceLock, other_nuochat_window_pids


class InstanceLockTests(unittest.TestCase):
    def test_second_instance_cannot_acquire_same_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".nuochat.lock"
            first = InstanceLock(path)
            second = InstanceLock(path)
            try:
                self.assertTrue(first.try_acquire())
                self.assertFalse(second.try_acquire())
                self.assertFalse(second.try_acquire())

                first.release()
                self.assertTrue(second.try_acquire())
            finally:
                first.release()
                second.release()

    def test_independent_data_roots_have_independent_locks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = InstanceLock(root / "one" / ".nuochat.lock")
            second = InstanceLock(root / "two" / ".nuochat.lock")
            try:
                self.assertTrue(first.try_acquire())
                self.assertTrue(second.try_acquire())
            finally:
                first.release()
                second.release()

    def test_context_manager_releases_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".nuochat.lock"
            with InstanceLock(path):
                second = InstanceLock(path)
                try:
                    self.assertFalse(second.try_acquire())
                finally:
                    second.release()
            third = InstanceLock(path)
            try:
                self.assertTrue(third.try_acquire())
            finally:
                third.release()

    def test_default_lock_is_local_to_app_root(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("nuochat.instance.app_root", return_value=Path(directory)):
            lock = InstanceLock()
            self.addCleanup(lock.release)
            self.assertEqual(lock.path, Path(directory) / ".nuochat.lock")

    def test_legacy_detection_only_returns_visible_other_nuochat_windows(self):
        user32 = SimpleNamespace(
            IsWindowVisible=Mock(side_effect=lambda hwnd: hwnd not in {12, 14}),
            GetWindowTextLengthW=Mock(),
            GetWindowTextW=Mock(),
            GetWindowThreadProcessId=Mock(),
            EnumWindows=Mock(),
        )
        kernel32 = SimpleNamespace(
            OpenProcess=Mock(),
            QueryFullProcessImageNameW=Mock(),
            CloseHandle=Mock(return_value=True),
        )
        window_pids = {11: 200, 12: 300, 13: 100, 14: 400, 15: 200, 16: 500}
        image_paths = {
            200: r"C:\Apps\NuoChat-v0.4.3-windows-x64.exe",
            300: r"C:\Apps\WeChat.exe",
            400: r"C:\Apps\NuoChat-v0.4.3-windows-x64.exe",
        }
        window_titles = {16: "NuoChat糯聊 v0.4.7"}

        def window_process(hwnd, pid_pointer):
            pid_pointer._obj.value = window_pids[hwnd]
            return 1

        def window_text(hwnd, buffer, size):
            buffer.value = window_titles.get(hwnd, "")[:size - 1]
            return len(buffer.value)

        def enum_windows(callback, _):
            for hwnd in window_pids:
                callback(hwnd, 0)
            return True

        def process_image(process, _, buffer, __):
            buffer.value = image_paths[process]
            return True

        user32.GetWindowThreadProcessId.side_effect = window_process
        user32.GetWindowTextLengthW.side_effect = lambda hwnd: len(window_titles.get(hwnd, ""))
        user32.GetWindowTextW.side_effect = window_text
        user32.EnumWindows.side_effect = enum_windows
        kernel32.OpenProcess.side_effect = (
            lambda access, inherit, pid: pid if pid in image_paths else None
        )
        kernel32.QueryFullProcessImageNameW.side_effect = process_image
        fake_windll = SimpleNamespace(user32=user32, kernel32=kernel32)

        with patch("nuochat.instance.ctypes.windll", fake_windll, create=True), \
                patch("nuochat.instance.sys.platform", "win32"), \
                patch("nuochat.instance.os.getpid", return_value=100):
            self.assertEqual(other_nuochat_window_pids(), [200, 500])

    @unittest.skipUnless(sys.platform == "win32", "requires Windows window enumeration")
    def test_legacy_scan_does_not_break_capture_window_enumeration(self):
        from nuochat import capture

        other_nuochat_window_pids()
        with capture.per_monitor_dpi():
            self.assertIsInstance(capture.list_instances(), list)


if __name__ == "__main__":
    unittest.main()
