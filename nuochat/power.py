import ctypes
from ctypes import wintypes


ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002
WM_WTSSESSION_CHANGE = 0x02B1
WTS_SESSION_LOCK = 0x7
WTS_SESSION_UNLOCK = 0x8
NOTIFY_FOR_THIS_SESSION = 0
_kernel32 = ctypes.windll.kernel32
_kernel32.SetThreadExecutionState.argtypes = [wintypes.DWORD]
_kernel32.SetThreadExecutionState.restype = wintypes.DWORD
_wtsapi32 = ctypes.windll.wtsapi32
_wtsapi32.WTSRegisterSessionNotification.argtypes = [wintypes.HWND, wintypes.DWORD]
_wtsapi32.WTSRegisterSessionNotification.restype = wintypes.BOOL
_wtsapi32.WTSUnRegisterSessionNotification.argtypes = [wintypes.HWND]
_wtsapi32.WTSUnRegisterSessionNotification.restype = wintypes.BOOL


def set_sleep_inhibition(enabled, keep_display=False):
    flags = ES_CONTINUOUS
    if enabled:
        flags |= ES_SYSTEM_REQUIRED
        if keep_display:
            flags |= ES_DISPLAY_REQUIRED
    return bool(_kernel32.SetThreadExecutionState(flags))


def register_session_notifications(hwnd):
    return bool(_wtsapi32.WTSRegisterSessionNotification(hwnd, NOTIFY_FOR_THIS_SESSION))


def unregister_session_notifications(hwnd):
    return bool(_wtsapi32.WTSUnRegisterSessionNotification(hwnd))


def session_change_state(message):
    try:
        native_message = wintypes.MSG.from_address(int(message))
    except (TypeError, ValueError):
        return None
    if native_message.message != WM_WTSSESSION_CHANGE:
        return None
    return int(native_message.wParam)
