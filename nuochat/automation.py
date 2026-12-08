import ctypes
import random
import re
import struct
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

from .capture import frame_scale, frame_size, grab, resolve_instance

u32 = ctypes.windll.user32
k32 = ctypes.windll.kernel32

u32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
u32.PostMessageW.restype = wintypes.BOOL
u32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
u32.SendMessageW.restype = wintypes.LPARAM
u32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
u32.SetThreadDpiAwarenessContext.argtypes = [wintypes.HANDLE]
u32.IsIconic.argtypes = [wintypes.HWND]
u32.IsIconic.restype = wintypes.BOOL
u32.OpenClipboard.argtypes = [wintypes.HWND]
u32.OpenClipboard.restype = wintypes.BOOL
u32.EmptyClipboard.argtypes = []
u32.EmptyClipboard.restype = wintypes.BOOL
u32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
u32.SetClipboardData.restype = wintypes.HANDLE
u32.GetClipboardData.argtypes = [wintypes.UINT]
u32.GetClipboardData.restype = wintypes.HANDLE
u32.CloseClipboard.argtypes = []
u32.CloseClipboard.restype = wintypes.BOOL
k32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
k32.GlobalAlloc.restype = wintypes.HANDLE
k32.GlobalLock.argtypes = [wintypes.HANDLE]
k32.GlobalLock.restype = wintypes.LPVOID
k32.GlobalUnlock.argtypes = [wintypes.HANDLE]
k32.GlobalUnlock.restype = wintypes.BOOL
k32.GlobalFree.argtypes = [wintypes.HANDLE]
k32.GlobalFree.restype = wintypes.HANDLE
u32.GetForegroundWindow.argtypes = []
u32.GetForegroundWindow.restype = wintypes.HWND
u32.SetForegroundWindow.argtypes = [wintypes.HWND]
u32.SetForegroundWindow.restype = wintypes.BOOL
u32.BringWindowToTop.argtypes = [wintypes.HWND]
u32.BringWindowToTop.restype = wintypes.BOOL
u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
u32.GetWindowThreadProcessId.restype = wintypes.DWORD
k32.GetCurrentThreadId.argtypes = []
k32.GetCurrentThreadId.restype = wintypes.DWORD
u32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
u32.AttachThreadInput.restype = wintypes.BOOL

_CF_HDROP = 15
_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002

# 多行文本粘贴需要临时激活微信，真正发送发生在 send_filled_reply，
# 因此恢复前台要延到发送之后；这里暂存「激活前的前台窗口」。
_pending_foreground_restore = None
_WM_PASTE = 0x0302
_KEYEVENTF_KEYUP = 0x0002
_INPUT_KEYBOARD = 1


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG), ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("value", _INPUTUNION)]


u32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
u32.SendInput.restype = wintypes.UINT

_PER_MONITOR_AWARE_V2 = wintypes.HANDLE(-4)


def _post_message(hwnd, message, flags, packed):
    if not u32.PostMessageW(hwnd, message, flags, packed):
        raise RuntimeError("聊天窗口拒绝了后台操作")


def click_row(instance_id, y):
    previous = u32.SetThreadDpiAwarenessContext(_PER_MONITOR_AWARE_V2)
    try:
        instance = resolve_instance(instance_id)
        _, scale_y = frame_scale(instance.hwnd)
        point = wintypes.POINT(instance.left + int(instance.width * 0.18),
                               instance.top + int(round(y * scale_y)))
        if not u32.ScreenToClient(instance.hwnd, ctypes.byref(point)):
            raise RuntimeError("无法定位聊天窗口会话行")
        packed = (int(point.y) << 16) | (int(point.x) & 0xFFFF)
        for message, flags in ((0x0201, 1), (0x0202, 0)):
            _post_message(instance.hwnd, message, flags, packed)
    finally:
        u32.SetThreadDpiAwarenessContext(previous)
    time.sleep(0.14)


def _frame_point(instance, x, y):
    scale_x, scale_y = frame_scale(instance.hwnd)
    point = wintypes.POINT(
        instance.left + int(round(x * scale_x)),
        instance.top + int(round(y * scale_y)),
    )
    if not u32.ScreenToClient(instance.hwnd, ctypes.byref(point)):
        raise RuntimeError("无法定位聊天窗口内容位置")
    return point.x, point.y


def click_message(instance_id, x, y):
    previous = u32.SetThreadDpiAwarenessContext(_PER_MONITOR_AWARE_V2)
    try:
        instance = resolve_instance(instance_id)
        client_x, client_y = _frame_point(instance, x, y)
        packed = (int(client_y) << 16) | (int(client_x) & 0xFFFF)
        for message, flags in ((0x0201, 1), (0x0202, 0)):
            _post_message(instance.hwnd, message, flags, packed)
    finally:
        u32.SetThreadDpiAwarenessContext(previous)
    time.sleep(0.18)


def scroll_window(instance_id, x, y, clicks=-3):
    previous = u32.SetThreadDpiAwarenessContext(_PER_MONITOR_AWARE_V2)
    try:
        instance = resolve_instance(instance_id)
        client_x, client_y = _frame_point(instance, x, y)
        packed = (int(client_y) << 16) | (int(client_x) & 0xFFFF)
        wheel = ((int(clicks) * 120) & 0xFFFF) << 16
        _post_message(instance.hwnd, 0x020A, wheel, packed)
    finally:
        u32.SetThreadDpiAwarenessContext(previous)


def press_escape(instance_id):
    instance = resolve_instance(instance_id)
    _window_key(instance.hwnd, 0x1B)
    _window_key(instance.hwnd, 0x1B, key_up=True)


def _input_position(instance, area):
    width, height = frame_size(instance.hwnd)
    if width <= 0 or height <= 0:
        width, height = instance.width, instance.height
    if 0 < area.y_in <= height and area.y_in < height - 20:
        return width // 2, area.y_in + min(42, max(24, (height - area.y_in) // 2))
    return int(width * 0.67), max(40, height - 76)


def _scaled_client_point(instance, x, y):
    scale_x, scale_y = frame_scale(instance.hwnd)
    return int(round(x * scale_x)), int(round(y * scale_y))


def _jitter_point(x, y):
    """在点位附近做亚像素级偏移，避免每次精确落到同一像素。"""
    return int(round(x + random.uniform(-2.0, 2.0))), int(round(y + random.uniform(-2.0, 2.0)))


def _click_client(instance, x, y):
    x, y = _scaled_client_point(instance, x, y)
    x, y = _jitter_point(x, y)
    packed = (int(y) << 16) | (int(x) & 0xFFFF)
    for message, flags in ((0x0200, 0), (0x0201, 1), (0x0202, 0)):
        _post_message(instance.hwnd, message, flags, packed)
        time.sleep(random.uniform(0.015, 0.035))


def _click_client_sync(instance, x, y):
    x, y = _scaled_client_point(instance, x, y)
    x, y = _jitter_point(x, y)
    packed = (int(y) << 16) | (int(x) & 0xFFFF)
    for message, flags in ((0x0200, 0), (0x0201, 1), (0x0202, 0)):
        u32.SendMessageW(instance.hwnd, message, flags, packed)
        time.sleep(random.uniform(0.02, 0.05))


def _window_key(hwnd, vk, key_up=False):
    scan = u32.MapVirtualKeyW(vk, 0)
    flags = 2 if key_up else 0
    u32.SendMessageW(hwnd, 0x101 if key_up else 0x100, vk, (scan << 16) | flags | 1)


def _press_ctrl_end(hwnd):
    _window_key(hwnd, 0x11)
    _window_key(hwnd, 0x23)
    _window_key(hwnd, 0x23, key_up=True)
    _window_key(hwnd, 0x11, key_up=True)


# 打字节奏参数：模拟人手按字速度，避免固定间隔被统计出程序特征。
_TYPE_DELAY_CJK = (0.09, 0.26)      # 汉字/全角：主间隔区间
_TYPE_DELAY_ASCII = (0.05, 0.16)    # 拉丁字母/数字
_TYPE_DELAY_SPACE = (0.03, 0.09)    # 空格
_TYPE_PAUSE_PUNCT = (0.15, 0.4)     # 标点后的短停顿
_TYPE_PAUSE_THINK = (0.6, 1.5)      # 偶发“思考”停顿
_TYPE_THINK_CHANCE = 0.08           # 每个字符触发思考停顿的概率
_TYPE_JITTER_CHANCE = 0.12          # 偶发的一次性抖动（手抖）概率
_TYPE_JITTER = (0.1, 0.35)


def _is_cjk(character):
    return ord(character) > 0x2E7F


def _typing_delay(character):
    """按字符类型给出一个带随机抖动的主间隔。"""
    if character in " \u3000":
        low, high = _TYPE_DELAY_SPACE
    elif _is_cjk(character):
        low, high = _TYPE_DELAY_CJK
    else:
        low, high = _TYPE_DELAY_ASCII
    delay = random.uniform(low, high)
    if random.random() < _TYPE_JITTER_CHANCE:
        delay += random.uniform(*_TYPE_JITTER)
    return delay


def _type_text(hwnd, text):
    # 后台窗口不响应全局粘贴，同步投递字符可保留用户当前前台窗口。
    text = text or ""
    for index, character in enumerate(text):
        code = ord(character)
        units = [code]
        if code > 0xFFFF:
            code -= 0x10000
            units = [0xD800 + (code >> 10), 0xDC00 + (code & 0x3FF)]
        for unit in units:
            u32.SendMessageW(hwnd, 0x102, unit, 1)
        time.sleep(_typing_delay(character))
        if character in "，。！？、,.!?;；\n":
            time.sleep(random.uniform(*_TYPE_PAUSE_PUNCT))
        elif random.random() < _TYPE_THINK_CHANCE:
            time.sleep(random.uniform(*_TYPE_PAUSE_THINK))


class _LastInputInfo(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def user_recently_active(threshold=1.5):
    """最近 threshold 秒内有鼠标/键盘输入，说明用户正在操作电脑。"""
    try:
        info = _LastInputInfo()
        info.cbSize = ctypes.sizeof(info)
        if not u32.GetLastInputInfo(ctypes.byref(info)):
            return False
        idle_ms = ctypes.windll.kernel32.GetTickCount() - int(info.dwTime)
        return idle_ms < int(threshold * 1000)
    except Exception:
        return False


def _force_foreground(hwnd):
    previous = u32.GetForegroundWindow()
    if int(previous or 0) == int(hwnd):
        return previous
    u32.ShowWindow(hwnd, 9)  # SW_RESTORE
    foreground = u32.GetForegroundWindow()
    foreground_thread = u32.GetWindowThreadProcessId(foreground, None) if foreground else 0
    current_thread = ctypes.windll.kernel32.GetCurrentThreadId()
    attached = False
    if foreground_thread and foreground_thread != current_thread:
        attached = bool(u32.AttachThreadInput(current_thread, foreground_thread, True))
    try:
        u32.SetForegroundWindow(hwnd)
        u32.BringWindowToTop(hwnd)
        u32.SetFocus(hwnd)
    finally:
        if attached:
            u32.AttachThreadInput(current_thread, foreground_thread, False)
    time.sleep(0.25)
    return previous


def _real_key(vk, key_up=False):
    # 真实键盘事件：微信的 @ 成员选择框只响应前台窗口的真实输入。
    u32.keybd_event(vk, 0, 2 if key_up else 0, 0)


def _real_unicode(text):
    for character in text:
        for unit in ([ord(character)] if ord(character) <= 0xFFFF else [
                0xD800 + ((ord(character) - 0x10000) >> 10),
                0xDC00 + ((ord(character) - 0x10000) & 0x3FF)]):
            u32.keybd_event(0, unit, 4, 0)      # KEYEVENTF_UNICODE
            u32.keybd_event(0, unit, 4 | 2, 0)


def _mention_via_picker(hwnd, nickname):
    """短暂激活微信，真实输入 @ 昵称并回车选中成员；失败则不发假 @。"""
    previous = _force_foreground(hwnd)
    try:
        if int(u32.GetForegroundWindow() or 0) != int(hwnd):
            return False
        time.sleep(0.15)
        # 用 Unicode 直接输入 @，避免中文输入法下 Shift+2 被拦截；
        # 微信收到“@”字符才会弹出成员选择框。
        _real_unicode("@")
        time.sleep(0.6)            # 等成员选择框弹出
        # 中英混排昵称 OCR 常只对一半；只输入最长的一段（中文或英文），
        # 让选择框按这一段模糊命中，选中的仍是真实成员。
        runs = re.findall(r"[㐀-鿿]+|[A-Za-z][A-Za-z0-9_.-]*", nickname)
        usable = [run for run in runs if len(run) >= 2]
        keyword = max(usable, key=len) if usable else nickname
        _real_unicode(keyword)
        time.sleep(0.6)            # 等候选过滤
        _real_key(0x0D)            # 回车选中真实提及
        _real_key(0x0D, key_up=True)
        time.sleep(0.3)
        return True
    finally:
        if previous and int(previous) != int(hwnd):
            u32.SetForegroundWindow(previous)


def _set_text_clipboard(text):
    """把纯文本放进系统剪贴板，配合 WM_PASTE 保留换行和原始格式。"""
    payload = (text or "").encode("utf-16-le") + b"\x00\x00"
    opened = False
    handle = None
    pointer = None
    locked = False
    try:
        for _ in range(8):
            if u32.OpenClipboard(None):
                opened = True
                break
            time.sleep(0.05)
        if not opened:
            raise RuntimeError("系统剪贴板正被占用，请稍后重试")
        if not u32.EmptyClipboard():
            raise RuntimeError("无法更新系统剪贴板")
        handle = k32.GlobalAlloc(_GMEM_MOVEABLE, len(payload))
        if not handle:
            raise RuntimeError("无法分配剪贴板内存")
        pointer = k32.GlobalLock(handle)
        if not pointer:
            raise RuntimeError("无法写入剪贴板内存")
        locked = True
        ctypes.memmove(pointer, payload, len(payload))
        k32.GlobalUnlock(handle)
        locked = False
        pointer = None
        if not u32.SetClipboardData(_CF_UNICODETEXT, handle):
            raise RuntimeError("微信无法读取文本剪贴板数据")
        handle = None
    finally:
        if locked and handle:
            k32.GlobalUnlock(handle)
        if handle:
            k32.GlobalFree(handle)
        if opened:
            u32.CloseClipboard()


_COMPARE_STRIP = re.compile(r"[\s\u200b\u200c\u200d\ufeff]+")
_EMOJI_CODE = re.compile(r"\[[^\[\]]{1,4}\]")


class InputVerificationError(RuntimeError):
    """输入框里的文字与预期不一致（缺字、残留或被其他操作打断）。"""


def _get_text_clipboard():
    """读取系统剪贴板里的纯文本；没有文本或读取失败返回空串。"""
    opened = False
    pointer = None
    try:
        for _ in range(8):
            if u32.OpenClipboard(None):
                opened = True
                break
            time.sleep(0.05)
        if not opened:
            return ""
        handle = u32.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return ""
        pointer = k32.GlobalLock(handle)
        if not pointer:
            return ""
        return ctypes.wstring_at(pointer)
    finally:
        if pointer:
            k32.GlobalUnlock(pointer)
        if opened:
            u32.CloseClipboard()


def read_input_text(hwnd):
    """读取微信输入框当前文字，用于发送前核对内容是否完整。

    通过 Ctrl+A / Ctrl+C 走剪贴板读取；读完把原来的文本剪贴板还回去。
    输入框不受支持或剪贴板被占用时返回空串。
    """
    previous = _get_text_clipboard()
    copied = ""
    for _ in range(3):
        _window_key(hwnd, 0x11)
        _window_key(hwnd, 0x41)
        _window_key(hwnd, 0x41, key_up=True)
        _window_key(hwnd, 0x11, key_up=True)
        time.sleep(0.06)
        _window_key(hwnd, 0x11)
        _window_key(hwnd, 0x43)
        _window_key(hwnd, 0x43, key_up=True)
        _window_key(hwnd, 0x11, key_up=True)
        time.sleep(0.12)
        copied = _get_text_clipboard()
        if copied:
            break
    if previous and copied != previous:
        try:
            _set_text_clipboard(previous)
        except RuntimeError:
            pass
    return copied


def clear_input(hwnd):
    """清空输入框，避免残留的半截文字拼进下一次发送。"""
    _window_key(hwnd, 0x11)
    _window_key(hwnd, 0x41)
    _window_key(hwnd, 0x41, key_up=True)
    _window_key(hwnd, 0x11, key_up=True)
    _window_key(hwnd, 0x2E)
    _window_key(hwnd, 0x2E, key_up=True)
    time.sleep(0.05)


def input_matches(actual, expected):
    """输入框内容是否完整包含预期正文。

    @提及会在正文前插入「@昵称」，所以按包含判断；微信表情会把
    「[愉快]」转成单个表情字符，因此有表情码时给少量长度容差。
    明显缺字（例如只打出开头几个字）一律视为不完整。
    """
    core = _COMPARE_STRIP.sub("", expected or "")
    seen = _COMPARE_STRIP.sub("", actual or "")
    if not core:
        return True
    if core in seen:
        return True
    code = _EMOJI_CODE.search(core)
    allowance = max(4, len(core) // 10) if code else 0
    head = min(len(core), 8)
    if code:
        head = min(head, code.start())
    return seen[:head] == core[:head] and len(seen) >= len(core) - allowance


def _restore_pending_foreground():
    """发送完成后把前台还给原本的窗口；没有待恢复项时什么都不做。"""
    global _pending_foreground_restore
    previous = _pending_foreground_restore
    _pending_foreground_restore = None
    if previous:
        try:
            _restore_foreground(previous)
        except Exception:
            pass


def fill_reply(instance_id, area, text, at_target=None):
    global _pending_foreground_restore
    instance = resolve_instance(instance_id)
    if u32.IsIconic(instance.hwnd):
        raise RuntimeError("微信窗口已最小化，请恢复窗口后再填入；程序不会自动弹出窗口")
    multiline = "\n" in (text or "")
    # 多行文本必须真实 Ctrl+V：微信后台窗口不响应 WM_PASTE，
    # 后台投递只会让输入框保持空白，后续找不到发送按钮。
    # 注意：填完不能立刻恢复前台，否则 send_filled_reply 抓不到发送按钮；
    # 前台恢复延到 send_filled_reply 真正发送之后。
    previous_foreground = u32.GetForegroundWindow() if multiline else None
    try:
        relative_x, relative_y = _input_position(instance, area)
        _click_client(instance, relative_x, relative_y)
        time.sleep(random.uniform(0.08, 0.2))
        _press_ctrl_end(instance.hwnd)
        if at_target:
            _mention_via_picker(instance.hwnd, at_target)
        if multiline:
            if previous_foreground != instance.hwnd:
                _activate_window(instance.hwnd)
                _pending_foreground_restore = previous_foreground
            _set_text_clipboard(text)
            _send_ctrl_v()
            time.sleep(0.15)
        else:
            _type_text(instance.hwnd, text)
    except Exception:
        # 填充失败也要把窗口还回去，别把微信留在前台。
        _restore_pending_foreground()
        raise


def _send_button_position(frame, area):
    height, width = frame.shape[:2]
    top = max(area.y_in, int(height * 0.55))
    region = frame[top:height, area.x0:width].astype(np.int16)
    red, green, blue = region[:, :, 0], region[:, :, 1], region[:, :, 2]
    mask = ((green > 120) & (green - red > 70) & (green - blue > 35)
            & (red < 120)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = []
    for x, y, box_width, box_height, size in stats[1:]:
        center_x = area.x0 + int(x + box_width // 2)
        center_y = top + int(y + box_height // 2)
        if (200 <= size <= 5000 and 20 <= box_width <= 90 and 18 <= box_height <= 60
                and center_x > area.x0 + (width - area.x0) * 0.55
                and center_y > area.y_in + (height - area.y_in) * 0.45):
            candidates.append((int(size), center_x, center_y))
    if not candidates:
        raise RuntimeError("未找到可用的发送按钮，请检查输入内容后手动发送")
    _, x, y = max(candidates)
    return x, y


def send_filled_reply(instance_id, area, expected=None):
    try:
        instance = resolve_instance(instance_id)
        if u32.IsIconic(instance.hwnd):
            raise RuntimeError("微信窗口已最小化，请恢复窗口后再发送；程序不会自动弹出窗口")
        # 输入完到点发送之间留一段“看一眼再发”的停顿，避免零延迟发出。
        time.sleep(random.uniform(0.4, 1.2))
        # 核对输入框：用户中途点击/滚动、手动回车都可能只打进半截文字，
        # 直接点发送会把残句发出去，因此缺字时抛错交给上层转待审核。
        if expected:
            typed = read_input_text(instance.hwnd)
            if not typed or not input_matches(typed, expected):
                detail = "没有读到已填入的文字" if not typed else "文字不完整"
                raise InputVerificationError(
                    f"输入框{detail}（预期 {len(expected)} 字，"
                    f"实读 {len(typed)} 字：{typed[:20]}），已停止发送")
        frame, _ = grab(instance.hwnd)
        if frame is None:
            raise RuntimeError("发送前画面抓取失败，请手动确认后发送")
        x, y = _send_button_position(frame, area)
        _click_client_sync(instance, x, y)
    finally:
        # 多行粘贴临时激活过微信，发送完（或失败后）把前台还给原窗口。
        _restore_pending_foreground()


def _dropfiles_payload(path: Path) -> bytes:
    encoded = str(path.resolve()).encode("utf-16-le")
    header = struct.pack("<IiiII", 20, 0, 0, 0, 1)
    return header + encoded + b"\x00\x00\x00\x00"


def _set_file_clipboard(path: Path) -> None:
    payload = _dropfiles_payload(path)
    opened = False
    handle = None
    locked = False
    try:
        for _ in range(8):
            if u32.OpenClipboard(None):
                opened = True
                break
            time.sleep(0.05)
        if not opened:
            raise RuntimeError("系统剪贴板正被占用，请稍后重试")
        if not u32.EmptyClipboard():
            raise RuntimeError("无法更新系统剪贴板")
        handle = k32.GlobalAlloc(_GMEM_MOVEABLE, len(payload))
        if not handle:
            raise RuntimeError("无法分配文件剪贴板数据")
        pointer = k32.GlobalLock(handle)
        if not pointer:
            raise RuntimeError("无法写入文件剪贴板数据")
        locked = True
        ctypes.memmove(pointer, payload, len(payload))
        k32.GlobalUnlock(handle)
        locked = False
        if not u32.SetClipboardData(_CF_HDROP, handle):
            raise RuntimeError("微信无法读取文件剪贴板数据")
        handle = None
    finally:
        if locked and handle:
            k32.GlobalUnlock(handle)
        if handle:
            k32.GlobalFree(handle)
        if opened:
            u32.CloseClipboard()


def _activate_window(hwnd) -> None:
    """把微信切到前台。Windows 对后台进程切前台有限制，需要多种方式重试。"""
    target_thread = u32.GetWindowThreadProcessId(hwnd, None)
    current_thread = k32.GetCurrentThreadId()
    attached = False
    if target_thread and target_thread != current_thread:
        attached = bool(u32.AttachThreadInput(current_thread, target_thread, True))
    try:
        u32.BringWindowToTop(hwnd)
        # Windows 只允许「用户刚交互过」或「当前前台进程」切换焦点。
        # 后台运行时第一次常失败，重试 + 轻点 Alt 可显著提高成功率。
        for attempt in range(4):
            if u32.GetForegroundWindow() == hwnd:
                break
            if attempt:
                u32.keybd_event(0x12, 0, 0, 0)      # Alt down
                u32.keybd_event(0x12, 0, 2, 0)      # Alt up
                try:
                    u32.AllowSetForegroundWindow(-1)
                except Exception:
                    pass
            u32.BringWindowToTop(hwnd)
            if u32.SetForegroundWindow(hwnd):
                break
            time.sleep(0.15 + attempt * 0.1)
        if u32.GetForegroundWindow() != hwnd:
            # 常规方式失败时再试完整版（含 SW_RESTORE + 前台线程 Attach）。
            try:
                _force_foreground(hwnd)
            except Exception:
                pass
        if u32.GetForegroundWindow() != hwnd:
            raise RuntimeError(
                "无法把微信窗口切到前台（多行文本粘贴需要真实焦点）。"
                "请点一下微信窗口后再试，或把回复改成分条短句发送。")
        time.sleep(0.15)
    finally:
        if attached:
            u32.AttachThreadInput(current_thread, target_thread, False)


def _restore_foreground(hwnd) -> None:
    if not hwnd:
        return
    _activate_window(hwnd)


def _send_ctrl_v() -> None:
    def event(vk, flags):
        item = _INPUT()
        item.type = _INPUT_KEYBOARD
        item.value.ki.wVk = vk
        item.value.ki.dwFlags = flags
        return item

    events = (_INPUT * 4)(
        event(0x11, 0), event(0x56, 0),
        event(0x56, _KEYEVENTF_KEYUP), event(0x11, _KEYEVENTF_KEYUP),
    )
    sent = u32.SendInput(4, events, ctypes.sizeof(_INPUT))
    if sent != 4:
        raise RuntimeError("系统未接受附件粘贴快捷键")


def send_file(instance_id, area, path, allow_foreground=False):
    source = Path(path)
    if not source.is_file():
        raise RuntimeError("附件文件不存在或已被清理")
    instance = resolve_instance(instance_id)
    if u32.IsIconic(instance.hwnd):
        raise RuntimeError("微信窗口已最小化，请恢复窗口后再发送附件；程序不会自动弹出窗口")
    foreground = u32.GetForegroundWindow()
    already_foreground = foreground == instance.hwnd
    previous_foreground = foreground if allow_foreground else None
    if allow_foreground and not already_foreground:
        _activate_window(instance.hwnd)
    try:
        _set_file_clipboard(source)
        relative_x, relative_y = _input_position(instance, area)
        _click_client(instance, relative_x, relative_y)
        time.sleep(0.15)
        if allow_foreground or already_foreground:
            _send_ctrl_v()
        else:
            _post_message(instance.hwnd, _WM_PASTE, 0, 0)
        time.sleep(0.5)
        send_filled_reply(instance_id, area)
    finally:
        if allow_foreground and previous_foreground \
                and previous_foreground != instance.hwnd:
            try:
                _restore_foreground(previous_foreground)
            except Exception:
                pass
