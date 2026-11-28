import unittest
from ctypes import addressof
from ctypes import wintypes
from unittest.mock import patch

from nuochat.power import (
    ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED, NOTIFY_FOR_THIS_SESSION,
    WM_WTSSESSION_CHANGE, WTS_SESSION_LOCK, register_session_notifications,
    session_change_state, set_sleep_inhibition, unregister_session_notifications,
)


class PowerTests(unittest.TestCase):
    def test_inhibit_sleep_without_requiring_display(self):
        with patch("nuochat.power._kernel32") as kernel32:
            kernel32.SetThreadExecutionState.return_value = 1
            self.assertTrue(set_sleep_inhibition(True))
            kernel32.SetThreadExecutionState.assert_called_once_with(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED,
            )

    def test_keep_display_awake(self):
        with patch("nuochat.power._kernel32") as kernel32:
            kernel32.SetThreadExecutionState.return_value = 1
            self.assertTrue(set_sleep_inhibition(True, keep_display=True))
            kernel32.SetThreadExecutionState.assert_called_once_with(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED,
            )

    def test_restore_power_policy(self):
        with patch("nuochat.power._kernel32") as kernel32:
            kernel32.SetThreadExecutionState.return_value = 1
            self.assertTrue(set_sleep_inhibition(False, keep_display=True))
            kernel32.SetThreadExecutionState.assert_called_once_with(ES_CONTINUOUS)

    def test_register_session_notifications(self):
        with patch("nuochat.power._wtsapi32") as wtsapi32:
            wtsapi32.WTSRegisterSessionNotification.return_value = 1
            wtsapi32.WTSUnRegisterSessionNotification.return_value = 1
            self.assertTrue(register_session_notifications(1234))
            self.assertTrue(unregister_session_notifications(1234))
            wtsapi32.WTSRegisterSessionNotification.assert_called_once_with(
                1234, NOTIFY_FOR_THIS_SESSION,
            )
            wtsapi32.WTSUnRegisterSessionNotification.assert_called_once_with(1234)

    def test_extract_lock_state_from_native_message(self):
        native_message = wintypes.MSG()
        native_message.message = WM_WTSSESSION_CHANGE
        native_message.wParam = WTS_SESSION_LOCK
        self.assertEqual(session_change_state(addressof(native_message)), WTS_SESSION_LOCK)
        native_message.message = 0
        self.assertIsNone(session_change_state(addressof(native_message)))


if __name__ == "__main__":
    unittest.main()
