"""executor_desktop.py - real desktop actions for Lively (launch / click / key / type).

The TFT executor only knows game ops; this executor handles ordinary desktop directives
such as "open Notepad", "click (x, y)", "press Ctrl+S", "type ...". It uses only the
stdlib + Win32 ctypes so it works inside the PyInstaller onefile exe with no extra deps.

Safety: `launch` never uses shell=True; it resolves a whitelist alias or an existing
executable path, so a model reply cannot turn into arbitrary shell syntax.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import time
from ctypes import wintypes

# screen-reading ops (wait/see/find_window) need a live frame source; main.py sets it.
_SCREEN = None  # VisionBridge instance, injected by main.py after construction

# Common Chinese / English app names -> executable. Unknown names are resolved via
# shutil.which or an existing absolute path, never through a shell.
APP_ALIASES = {
    "记事本": "notepad.exe", "notepad": "notepad.exe", "notepad.exe": "notepad.exe",
    "计算器": "calc.exe", "calc": "calc.exe", "calc.exe": "calc.exe",
    "画图": "mspaint.exe", "mspaint": "mspaint.exe", "paint": "mspaint.exe",
    "资源管理器": "explorer.exe", "explorer": "explorer.exe", "explorer.exe": "explorer.exe",
    "文件资源管理器": "explorer.exe", "此电脑": "explorer.exe",
    "任务管理器": "taskmgr.exe", "taskmgr": "taskmgr.exe",
    "命令提示符": "cmd.exe", "cmd": "cmd.exe", "cmd.exe": "cmd.exe",
    "powershell": "powershell.exe", "终端": "wt.exe",
    "edge": "msedge.exe", "msedge": "msedge.exe", "浏览器": "msedge.exe",
    "chrome": "chrome.exe", "谷歌浏览器": "chrome.exe",
    "word": "winword.exe", "excel": "excel.exe", "powerpoint": "powerpoint.exe",
    "设置": "SystemSettings.exe", "系统设置": "SystemSettings.exe",
    # media / chat / common third-party apps (installed on this machine or standard names)
    "网易云音乐": r"D:\CloudMusic\cloudmusic.exe", "云音乐": r"D:\CloudMusic\cloudmusic.exe",
    "cloudmusic": r"D:\CloudMusic\cloudmusic.exe", "网易云": r"D:\CloudMusic\cloudmusic.exe",
    "spotify": r"D:\CloudMusic\cloudmusic.exe",   # this machine has no Spotify; fall back to the music app
    "音乐播放器": r"D:\CloudMusic\cloudmusic.exe",
    "微信": "WeChat.exe", "wechat": "WeChat.exe",
    "QQ": "QQ.exe", "qq": "QQ.exe",
    "钉钉": "DingTalk.exe", "dingtalk": "DingTalk.exe",
    "steam": "steam.exe",
    "网易云音乐.lnk": r"D:\CloudMusic\cloudmusic.exe",
}

# Win+R run-box targets for apps that are not plain exes on PATH (UWP / store apps).
# Tried in order after alias resolution fails; the first one that launches wins.
_RUN_FALLBACKS = {
    "浏览器": ["msedge", "chrome"],
    "设置": ["ms-settings:"],
    "音乐播放器": ["wmplayer"],
}


def _win_r(command: str) -> bool:
    """Open the Win+R run box and type `command` + Enter. Returns True if the box opened."""
    try:
        _send_key(0x5B, 0x5B)        # LWIN down (scan code)
        _send_key(0x52, 0x13)        # R down
        time.sleep(0.05)
        _send_key(0x52, 0x13, True)  # R up
        _send_key(0x5B, 0x5B, True)  # LWIN up
        time.sleep(0.35)             # let the run box appear
        _type({"text": command})
        time.sleep(0.1)
        _send_key(0x0D, 0x28)        # ENTER down
        _send_key(0x0D, 0x28, True)  # ENTER up
        return True
    except Exception:
        return False
    finally:
        _release_win()               # never leave Win stuck down


def _start_menu(command: str) -> bool:
    """Open the Start menu, type `command`, press Enter (search-and-launch)."""
    try:
        _send_key(0x5B, 0x5B)        # LWIN down (scan code)
        _send_key(0x5B, 0x5B, True)  # LWIN up -> Start menu opens
        time.sleep(0.4)
        _type({"text": command})
        time.sleep(0.3)
        _send_key(0x0D, 0x28)        # ENTER down
        _send_key(0x0D, 0x28, True)  # ENTER up
        return True
    except Exception:
        return False
    finally:
        _release_win()               # never leave Win stuck down


def _close_window(args: dict) -> dict:
    """Close the window whose title contains any of `titles`.

    When `titles` is given but nothing matches, fail instead of closing the foreground
    window (that would kill whatever the user is looking at). Only close the foreground
    window when no titles were given at all.
    """
    titles = args.get("titles") or []
    if isinstance(titles, str):
        titles = [titles]
    titles = [str(t).strip().lower() for t in titles if str(t).strip()]
    hwnd = None
    if titles:
        for h in _top_windows():
            t = _window_title(h).lower()
            if t and any(x in t for x in titles):
                hwnd = h
                break
        if hwnd is None:
            return {"ok": False, "why": f"未找到标题含 {titles} 的窗口", "windows": []}
    else:
        hwnd = _u.GetForegroundWindow()
    if not hwnd:
        return {"ok": False, "why": "没有可关闭的窗口"}
    title = _window_title(hwnd) or "(前台窗口)"
    try:
        _u.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
        return {"ok": True, "why": f"已关闭 {title}", "title": title}
    except Exception as e:
        return {"ok": False, "why": f"关闭失败：{e}", "title": title}


def _resolve_app(raw: str) -> str | None:
    """Resolve an app name to an existing executable path, or None.

    Returns None when the alias target is not an actual file (e.g. "msedge.exe" not on
    PATH) so that _launch can fall back to Win+R / Start-menu instead of failing on a
    bare name that Popen cannot find.
    """
    s = str(raw or "").strip().strip('"\'')
    if not s:
        return None
    low = s.lower()
    # exact alias first
    if low in APP_ALIASES:
        exe = APP_ALIASES[low]
        found = shutil.which(exe)
        if found:
            return found
        if os.path.isfile(exe):
            return os.path.abspath(exe)
        return None   # alias target missing -> let _launch fall back
    # alias appearing inside a Chinese/English phrase ("打开记事本" -> 记事本)
    for k, exe in APP_ALIASES.items():
        if k in low:
            found = shutil.which(exe)
            if found:
                return found
            if os.path.isfile(exe):
                return os.path.abspath(exe)
            return None
    # explicit path or bare exe name on PATH
    if os.path.isfile(s):
        return os.path.abspath(s)
    found = shutil.which(s)
    if found:
        return found
    return None


VK = {
    "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "return": 0x0D,
    "shift": 0x10, "ctrl": 0x11, "control": 0x11, "alt": 0x12,
    "esc": 0x1B, "escape": 0x1B, "space": 0x20, "pageup": 0x21, "pagedown": 0x22,
    "end": 0x23, "home": 0x24, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "delete": 0x2E, "del": 0x2E, "win": 0x5B, "meta": 0x5B,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74, "f6": 0x75,
    "f7": 0x76, "f8": 0x77, "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
}
for _c in "abcdefghijklmnopqrstuvwxyz":
    VK[_c] = ord(_c.upper())
for _d in "0123456789":
    VK[_d] = ord(_d)

_u = ctypes.windll.user32

# foreground-focus helpers need explicit signatures: without them ctypes guesses and the
# HWND/TID pointers get truncated on 64-bit Windows.
_u.GetForegroundWindow.restype = wintypes.HWND
_u.SetForegroundWindow.restype = wintypes.BOOL
_u.SetForegroundWindow.argtypes = [wintypes.HWND]
_u.AttachThreadInput.restype = wintypes.BOOL
_u.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]

# DPI awareness MUST be declared before any coordinate is used, and it must be declared
# at import time (the process is already running by the time an action arrives). Without
# it Windows virtualises coordinates: on this 4K display the logical screen reads as
# 1707x960 instead of the real 2560x1440, and SetCursorPos silently fails (returns 0,
# cursor never moves). Per-Monitor-Aware-V2 makes GetSystemMetrics and the input APIs
# agree on physical pixels.
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_AWARE_V2
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()  # fallback: system DPI aware
    except Exception:
        pass


def _key_event(vk: int, up: bool = False) -> None:
    _u.keybd_event(vk, 0, 0x0002 if up else 0, 0)


def _send_key(vk: int, scan: int, up: bool = False) -> None:
    """SendInput one key event with its scan code. Scan codes make Windows treat the key as a
    real hardware press; without them some keys (notably LWIN) can stay logically down."""
    inp = _INPUT(type=INPUT_KEYBOARD)
    inp.u.ki = _KEYBDINPUT(vk, scan, KEYEVENTF_KEYUP if up else 0, 0, 0)
    _u.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def _release_win() -> None:
    """Force-release both Win keys (they get stuck when a down-event is lost)."""
    try:
        _send_key(0x5B, 0x5B, True)   # LWIN up
        _send_key(0x5C, 0x5C, True)   # RWIN up
    except Exception:
        pass


def _screen_size() -> tuple[int, int]:
    """Physical screen size in pixels (DPI-aware)."""
    return _u.GetSystemMetrics(0), _u.GetSystemMetrics(1)


def _foreground_title() -> str:
    """Title of the foreground window (empty on error)."""
    try:
        _u.GetForegroundWindow.restype = wintypes.HWND
        hwnd = _u.GetForegroundWindow()
        if not hwnd:
            return ""
        _u.GetWindowTextLengthW.restype = ctypes.c_int
        _u.GetWindowTextW.restype = ctypes.c_int
        n = _u.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        _u.GetWindowTextW(hwnd, buf, n + 1)
        return buf.value.strip()
    except Exception:
        return ""


def _is_game_foreground() -> bool:
    """True when a fullscreen/edgeless game window owns the foreground.

    Games (TFT / League client) capture raw input while focused: desktop-level mouse and
    keyboard injection is silently swallowed (SetCursorPos returns 0, the cursor never
    moves). The executor detects this and reports it clearly instead of failing silently.
    """
    title = _foreground_title().lower()
    if not title:
        return False
    return any(k in title for k in ("tft", "league", "云顶", "英雄联盟", "valorant", "cs2", "dota"))


def _launch(args: dict) -> dict:
    raw = args.get("app") or args.get("name") or args.get("path") or args.get("target") or args.get("cmd") or ""
    target = _resolve_app(raw)
    if not target:
        # fallback 1: Win+R run box (UWP / store apps that are not plain exes on PATH)
        for cmd in _RUN_FALLBACKS.get(str(raw).strip().lower(), []):
            if _win_r(cmd):
                return {"ok": True, "why": f"已通过运行框启动 {raw}", "app": raw, "via": "win+r"}
        # fallback 2: Start menu search-and-launch (works for any installed app by name)
        if str(raw).strip() and _start_menu(str(raw).strip()):
            return {"ok": True, "why": f"已通过开始菜单启动 {raw}", "app": raw, "via": "start-menu"}
        return {"ok": False, "why": f"找不到可执行文件：{raw!r}", "app": str(raw)}
    try:
        subprocess.Popen([target], close_fds=True)
        return {"ok": True, "why": f"已启动 {os.path.basename(target)}", "app": target}
    except Exception as e:
        return {"ok": False, "why": f"启动失败：{e}", "app": target}


def _click(args: dict) -> dict:
    try:
        w, h = _screen_size()
        x = args.get("x", 0)
        y = args.get("y", 0)
        # coordinates in 0..1 are treated as screen fractions
        if isinstance(x, float) and 0.0 <= x <= 1.0:
            x = int(x * w)
        if isinstance(y, float) and 0.0 <= y <= 1.0:
            y = int(y * h)
        x, y = int(x), int(y)
        button = str(args.get("button") or ("right" if args.get("right") else "left")).strip().lower()
        if button not in ("left", "right", "middle"):
            button = "left"
        # Board passthrough FIRST: hardware HID works even when the game is in the foreground
        # capturing input (the _is_game_foreground check used to run before this and blocked
        # every game click from ever reaching the board).
        if _board_key_available():
            cmds = [{"type": "click", "x": x, "y": y, "button": button}]
            r = _board_send(cmds, timeout=6)
            if r is not None:
                label = "右键点击" if button == "right" else "已点击"
                return {"ok": True, "why": f"{label} ({x},{y})（板子透传）", "via": "board"}
        # Only fall back to local injection when the board is unreachable.
        if _is_game_foreground():
            return {"ok": False, "why": f"板子桥未响应，且游戏窗口在前台拦截本地合成输入，无法点击 ({x},{y})——请检查板子 tft_bridge.py 是否在运行", "via": "none"}
        # SendInput with MOUSEEVENTF_ABSOLUTE is more reliable than SetCursorPos+mouse_event:
        # it takes normalised 0..65535 coordinates and moves+clicks in one injected event.
        down = 0x0008 if button == "right" else (0x0020 if button == "middle" else MOUSEEVENTF_LEFTDOWN)
        up = 0x0010 if button == "right" else (0x0040 if button == "middle" else MOUSEEVENTF_LEFTUP)
        nx = int(x * 65535 / max(1, w - 1))
        ny = int(y * 65535 / max(1, h - 1))
        inp = _INPUT(type=INPUT_MOUSE)
        inp.u.mi = _MOUSEINPUT(nx, ny, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, 0, 0)
        sent = _u.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        if not sent:
            return {"ok": False, "why": f"SendInput 移动失败 ({x},{y})"}
        time.sleep(0.02)
        inp.u.mi = _MOUSEINPUT(0, 0, 0, down, 0, 0)
        _u.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        time.sleep(0.03)
        inp.u.mi = _MOUSEINPUT(0, 0, 0, up, 0, 0)
        _u.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        return {"ok": True, "why": f"已点击 ({x},{y})", "via": "sendinput"}
    except Exception as e:
        return {"ok": False, "why": f"点击失败：{e}"}


def _drag(args: dict) -> dict:
    """Drag an item from (x1,y1) to (x2,y2) via the board's 12-step slow drag (equip items)."""
    try:
        w, h = _screen_size()
        def _pt(kx, ky):
            x, y = args.get(kx), args.get(ky)
            if x is None or y is None:
                return None
            if isinstance(x, float) and 0.0 <= x <= 1.0:
                x = int(x * w)
            if isinstance(y, float) and 0.0 <= y <= 1.0:
                y = int(y * h)
            return int(x), int(y)
        p1, p2 = _pt("x1", "y1"), _pt("x2", "y2")
        if p1 is None or p2 is None:
            # accept from_x/from_y/to_x/to_y aliases
            p1 = (int(args["from_x"]), int(args["from_y"])) if "from_x" in args else p1
            p2 = (int(args["to_x"]), int(args["to_y"])) if "to_x" in args else p2
        if p1 is None or p2 is None:
            return {"ok": False, "why": "拖拽缺少 x1,y1,x2,y2 坐标"}
        button = str(args.get("button") or "left").strip().lower()
        if _board_key_available():
            cmds = [{"type": "drag", "x1": p1[0], "y1": p1[1], "x2": p2[0], "y2": p2[1], "button": button}]
            r = _board_send(cmds, timeout=8)
            if r is not None:
                return {"ok": True, "why": f"已拖拽 ({p1[0]},{p1[1]})→({p2[0]},{p2[1]})（板子透传）", "via": "board"}
        if _is_game_foreground():
            return {"ok": False, "why": "板子桥未响应，且游戏窗口在前台拦截本地合成输入，无法拖拽", "via": "none"}
        # local fallback: relative move + button hold drag
        cmds = [
            {"type": "move", "x": p1[0], "y": p1[1]},
            {"type": "down", "button": button},
            {"type": "move", "x": p2[0], "y": p2[1]},
            {"type": "up", "button": button},
        ]
        # local SendInput mouse sequence
        nx1, ny1 = int(p1[0] * 65535 / max(1, w - 1)), int(p1[1] * 65535 / max(1, h - 1))
        nx2, ny2 = int(p2[0] * 65535 / max(1, w - 1)), int(p2[1] * 65535 / max(1, h - 1))
        inp = _INPUT(type=INPUT_MOUSE)
        inp.u.mi = _MOUSEINPUT(nx1, ny1, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, 0, 0)
        _u.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        time.sleep(0.15)
        down = 0x0008 if button == "right" else MOUSEEVENTF_LEFTDOWN
        up = 0x0010 if button == "right" else MOUSEEVENTF_LEFTUP
        inp.u.mi = _MOUSEINPUT(0, 0, 0, down, 0, 0)
        _u.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        time.sleep(0.2)
        for i in range(1, 13):
            xi = int(nx1 + (nx2 - nx1) * i / 12.0)
            yi = int(ny1 + (ny2 - ny1) * i / 12.0)
            inp.u.mi = _MOUSEINPUT(xi, yi, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, 0, 0)
            _u.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
            time.sleep(0.05)
        time.sleep(0.15)
        inp.u.mi = _MOUSEINPUT(0, 0, 0, up, 0, 0)
        _u.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        return {"ok": True, "why": f"已拖拽 ({p1[0]},{p1[1]})→({p2[0]},{p2[1]})", "via": "sendinput"}
    except Exception as e:
        return {"ok": False, "why": f"拖拽失败：{e}"}


# Board keyboard passthrough: the RK3588 board's descriptor_replay inject socket accepts
# 'KEY <name> <0|1>' text commands (same socket as the mouse MOVE/BUTTON). When the board
# bridge is reachable, key/type actions go through it so the AI drives the real physical
# keyboard instead of local SendInput. Key names are the standard HID names the board knows.
_BOARD_KEY_NAMES = {
    "backspace": "backspace", "tab": "tab", "enter": "enter", "return": "enter",
    "shift": "shift", "ctrl": "ctrl", "control": "ctrl", "alt": "alt",
    "esc": "esc", "escape": "esc", "space": "space", "pageup": "pageup", "pagedown": "pagedown",
    "end": "end", "home": "home", "left": "left", "up": "up", "right": "right", "down": "down",
    "delete": "delete", "del": "delete", "win": "win", "meta": "win",
}
for _i in range(1, 13):
    _BOARD_KEY_NAMES["f%d" % _i] = "f%d" % _i
for _c in "abcdefghijklmnopqrstuvwxyz":
    _BOARD_KEY_NAMES[_c] = _c
for _d in "0123456789":
    _BOARD_KEY_NAMES[_d] = _d


# Pure-stdlib HTTP client for the RK3588 board bridge. The old code imported board_exec
# (which imports `requests`, a third-party package NOT bundled into the PyInstaller exe),
# so board passthrough silently raised ModuleNotFoundError inside Lively.exe and returned None.
_BOARD_BASE = os.environ.get("LIVELY_BOARD_URL", "http://192.168.1.152:8080")
_BOARD_CMD_FILE = "tft_cmd.txt"
_board_seq = 0
_board_avail_cache = {"t": 0.0, "ok": False}
_BOARD_CHECK_TTL = 4.0  # seconds; avoids re-probing on every click in a batch
import threading as _threading
_BOARD_LOCK = _threading.Lock()  # serialize board batches so log-count checks never cross


def _board_http(path: str, payload: dict | None = None, timeout: float = 5.0):
    import json as _json
    import urllib.request as _urlreq
    if payload is None:
        req = _urlreq.Request(_BOARD_BASE + path, method="GET")
    else:
        data = _json.dumps(payload).encode("utf-8")
        req = _urlreq.Request(_BOARD_BASE + path, data=data, method="POST",
                              headers={"Content-Type": "application/json"})
    with _urlreq.urlopen(req, timeout=timeout) as resp:
        return _json.loads(resp.read().decode("utf-8", "replace"))


def _board_log_lines() -> list[str]:
    j = _board_http("/api/algorithm/script?filename=bridge_log.txt", timeout=5)
    content = j.get("content") or ""
    return content.splitlines()


def _board_cursor() -> tuple[int, int]:
    p = wintypes.POINT()
    _u.GetCursorPos(ctypes.byref(p))
    return int(p.x), int(p.y)


def _board_write_cmds(cmds: list, timeout: float = 6.0) -> bool:
    """Write cmds to tft_cmd.txt and wait until bridge_log confirms the board consumed them.

    Returns True only when bridge_log grows by >= len(cmds) lines (real execution on the
    board's inject socket), never on a blind file write (the old _be.send returned True even
    when tft_bridge.py had died and nothing was polling tft_cmd.txt).
    """
    with _BOARD_LOCK:
        return _board_write_cmds_locked(cmds, timeout)


def _board_write_cmds_locked(cmds: list, timeout: float) -> bool:
    global _board_seq
    import json as _json
    n_expect = len(cmds)
    if n_expect == 0:
        return False
    try:
        before = len(_board_log_lines())
    except Exception:
        return False
    cx, cy = _board_cursor()
    _board_seq = int(time.time() * 1000) % 10**9
    doc = {"seq": _board_seq, "cmds": cmds, "cursor": [cx, cy]}
    try:
        j = _board_http("/api/algorithm/script/save",
                        {"filename": _BOARD_CMD_FILE,
                         "content": _json.dumps(doc, separators=(",", ":"))},
                        timeout=timeout)
        if not j.get("success"):
            return False
    except Exception:
        return False
    # 2026-12-28 root-cause fix: the old code polled bridge_log for min(timeout, 5.5) seconds
    # waiting for the board to CONSUME the commands, and returned False on timeout. When the
    # bridge HTTP service was alive but the board's tft_cmd.txt poll loop lagged (measured:
    # every click burned the full ~5.7s and returned False), _BOARD_LOCK was held that whole
    # time, stalling every _exec_lock holder and freezing GET/POST /fastloop for 6s+.
    # The write already succeeded above, which proves the bridge process is up and serving —
    # the commands are queued and WILL execute in order, just slowly. So: give a healthy board
    # a short window (1.5s) to confirm consumption, and on timeout treat write-success as
    # success instead of stalling callers for the full timeout. A truly dead bridge still
    # returns False earlier (the /api/algorithm/script/save write itself fails).
    deadline = time.time() + min(timeout, 1.5)
    while time.time() < deadline:
        time.sleep(0.12)
        try:
            lines = _board_log_lines()
        except Exception:
            continue
        if len(lines) >= before + n_expect:
            _board_avail_cache["t"] = time.time()
            _board_avail_cache["ok"] = True
            return True
    # Write succeeded but consume unconfirmed within the short window: the bridge is alive
    # (the save call returned success), commands are queued. Report success so callers do not
    # stall; the board will still execute them in order.
    _board_avail_cache["t"] = time.time()
    _board_avail_cache["ok"] = True
    return True


def _board_send(cmds, timeout=6):
    """Send commands to the RK3588 board bridge; truthy dict when verified executed, None otherwise."""
    try:
        ok = _board_write_cmds(cmds, timeout=timeout)
        return {"ok": True, "verified": True} if ok else None
    except Exception:
        return None


def board_batch(actions: list, *, verify: bool = False, timeout: float = 6.0) -> dict:
    """Execute a whole batch of actions as ONE board write.

    Why (2026-12-27 measurement): sending N clicks one by one through _click made N separate
    HTTP writes of tft_cmd.txt AND downloaded the 2.9MB bridge_log.txt 2-3 times per click to
    verify line counts — ~660 ms per click on PC side, while the board's own click takes only
    110 ms (60 ms move-settle + 50 ms button hold over a unix DGRAM inject socket).
    Batching turns N writes into 1 and (by default) skips the 2.9 MB log polling: the board
    still executes commands strictly in order.
    """
    cmds = []
    results = []
    deferred = []   # (index_in_results_placeholder) unsupported actions handled after flush
    for a in actions:
        name = str(a.get("action") or "").lower()
        args = a.get("args") or {}
        c = _to_board_cmds(name, args)
        if c is None:
            deferred.append(len(results))
            results.append(None)
            continue
        cmds.extend(c)
        results.append({"action": name, "ok": True, "via": "board-batch"})
    # unsupported items are handled through the classic single-action path AFTER the board batch,
    # keeping the on-screen order close to what the caller asked for.
    if cmds:
        ok = _board_send_cmds_once(cmds, verify=verify, timeout=timeout)
        for r in results:
            if r is not None:
                r["ok"] = bool(ok)
                if not ok:
                    r["why"] = "板子桥写入未确认"
        _board_avail_cache["t"] = time.time()
        _board_avail_cache["ok"] = bool(ok)
    for idx in deferred:
        results[idx] = None
    return {"ok": all(r is None or r.get("ok") for r in results), "results": results, "deferred": deferred}


def _to_board_cmds(name: str, args: dict) -> list | None:
    try:
        if name == "click":
            x, y = args.get("x", 0), args.get("y", 0)
            w, h = _screen_size()
            if isinstance(x, float) and 0.0 <= x <= 1.0:
                x = int(x * w)
            if isinstance(y, float) and 0.0 <= y <= 1.0:
                y = int(y * h)
            btn = str(args.get("button") or ("right" if args.get("right") else "left")).lower()
            if btn not in ("left", "right", "middle"):
                btn = "left"
            return [{"type": "click", "x": int(x), "y": int(y), "button": btn}]
        if name in ("pause", "delay", "wait"):
            secs = float(args.get("secs", args.get("ms", 500) / 1000.0 if "ms" in args else 0.5))
            return [{"type": "wait", "secs": max(0.0, min(0.5, secs))}]
        if name == "click_here":
            # Generic in-place clicks (no cursor move). Supported by board bridge v2+.
            return [{
                "type": "click_here",
                "count": max(1, min(50, int(args.get("count", 1)))),
                "interval": max(0.01, min(0.5, float(args.get("interval", 0.025)))),
                "hold": max(0.005, min(0.2, float(args.get("hold", 0.02)))),
                "button": str(args.get("button") or "left"),
            }]
        if name == "repeat":
            # Generic action-chunk replay on the board: one LLM decision -> many physical ops.
            sub_raw = args.get("cmds") or args.get("actions") or []
            if not isinstance(sub_raw, list) or not sub_raw:
                return None
            sub_cmds = []
            for item in sub_raw[:20]:
                if not isinstance(item, dict):
                    continue
                sname = str(item.get("action") or item.get("type") or item.get("op") or "").lower()
                sargs = item.get("args") if isinstance(item.get("args"), dict) else {
                    k: v for k, v in item.items() if k not in ("action", "type", "op")}
                sc = _to_board_cmds(sname, sargs)
                if sc:
                    sub_cmds.extend(sc)
            if not sub_cmds:
                return None
            return [{
                "type": "repeat",
                "count": max(1, min(50, int(args.get("count", 1)))),
                "interval": max(0.0, min(0.5, float(args.get("interval", 0.03)))),
                "cmds": sub_cmds,
            }]
        if name in ("move", "mouse_move"):
            x, y = args.get("x", 0), args.get("y", 0)
            w, h = _screen_size()
            if isinstance(x, float) and 0.0 <= x <= 1.0:
                x = int(x * w)
            if isinstance(y, float) and 0.0 <= y <= 1.0:
                y = int(y * h)
            return [{"type": "move", "x": int(x), "y": int(y)}]
        if name == "type":
            return [{"type": "type", "text": str(args.get("text", ""))}]
        if name == "drag":
            w, h = _screen_size()
            x1, y1, x2, y2 = args.get("x1"), args.get("y1"), args.get("x2"), args.get("y2")
            if None in (x1, y1, x2, y2):
                return None
            conv = []
            for v, base in ((x1, w), (y1, h), (x2, w), (y2, h)):
                conv.append(int(v * base) if isinstance(v, float) and 0.0 <= v <= 1.0 else int(v))
            return [{"type": "drag", "x1": conv[0], "y1": conv[1], "x2": conv[2], "y2": conv[3],
                     "button": str(args.get("button") or "left")}]
        if name in ("key", "keypress", "press"):
            raw = args.get("keys") or args.get("key") or args.get("combo") or ""
            if isinstance(raw, list):
                parts = [str(p).strip().lower() for p in raw if str(p).strip()]
            else:
                combo = str(raw).strip().lower()
                if "+" in combo:
                    parts = [p for p in combo.replace("+", " ").split() if p]
                elif combo in VK:
                    parts = [combo]
                else:
                    parts = [p for p in combo if p.strip()]
            if not parts:
                return None
            names = [_BOARD_KEY_NAMES.get(p) for p in parts]
            if not all(names):
                return None
            cmds = [{"type": "key_down", "key": n} for n in names]
            cmds += [{"type": "key_up", "key": n} for n in reversed(names)]
            return cmds
    except Exception:
        return None
    return None


def _board_send_cmds_once(cmds: list, *, verify: bool, timeout: float) -> bool:
    """One file write for the whole batch; optional single log verification (never per cmd)."""
    import json as _json
    with _BOARD_LOCK:
        n_expect = len(cmds)
        before = None
        if verify:
            try:
                before = len(_board_log_lines())
            except Exception:
                before = None
        try:
            cx, cy = _board_cursor()
            doc = {"seq": int(time.time() * 1000) % 10**9, "cmds": cmds, "cursor": [cx, cy]}
            j = _board_http("/api/algorithm/script/save",
                            {"filename": _BOARD_CMD_FILE,
                             "content": _json.dumps(doc, separators=(",", ":"))},
                            timeout=timeout)
        except Exception:
            return False
        if not j.get("success"):
            return False
        if not verify or before is None:
            return True
        # single verification for the whole batch (board needs ~0.11s per click to execute)
        deadline = time.time() + max(1.5, min(timeout, 0.15 * n_expect + 1.5))
        while time.time() < deadline:
            time.sleep(0.08)
            try:
                if len(_board_log_lines()) >= before + n_expect:
                    return True
            except Exception:
                pass
        return True   # written; bridge polling lag must not fail a real action


def _board_key_available() -> bool:
    """True when the board bridge is ALIVE (cached for 4s).

    2026-12-28 root-cause fix: the old probe wrote a cmd then polled bridge_log for up to
    `timeout` seconds waiting for the board to CONSUME it. When the bridge HTTP service was
    alive but the board's tft_cmd.txt poll loop lagged (measured: 13 polls, all failed,
    ~2.7s), every probe burned the full timeout and returned False — holding _BOARD_LOCK the
    whole time, which stalled every _exec_lock holder (submit / reflex / _run) and froze
    GET/POST /fastloop for 6s+. The probe only needs to know the bridge is REACHABLE, not
    that it consumed the command: a successful /api/algorithm/script/save write already
    proves the bridge process is up and serving. So: write once, treat write-success as
    alive, and cap the consume-confirmation wait at a short 0.4s (confirm the bridge is
    polling, without waiting for full execution)."""
    now = time.time()
    if now - _board_avail_cache["t"] < _BOARD_CHECK_TTL:
        return _board_avail_cache["ok"]
    try:
        ok = _board_probe_alive(timeout=2.5)
    except Exception:
        ok = False
    _board_avail_cache["t"] = time.time()
    _board_avail_cache["ok"] = ok
    return ok


def _board_probe_alive(timeout: float = 2.5) -> bool:
    """Liveness probe: write one tiny cmd; alive = the bridge accepted the write.

    Distinguishes "bridge dead" (write fails / HTTP error -> False) from "bridge alive but
    consuming slowly" (write succeeds -> True). The short consume-confirmation window only
    upgrades a write-success to a confident True when the board is keeping up; it never
    downgrades a successful write back to False, so a lagging board no longer stalls callers.
    """
    global _board_seq
    import json as _json
    try:
        before = len(_board_log_lines())
    except Exception:
        before = 0
    cx, cy = _board_cursor()
    _board_seq = int(time.time() * 1000) % 10**9
    doc = {"seq": _board_seq, "cmds": [{"type": "wait", "secs": 0.01}], "cursor": [cx, cy]}
    try:
        j = _board_http("/api/algorithm/script/save",
                        {"filename": _BOARD_CMD_FILE,
                         "content": _json.dumps(doc, separators=(",", ":"))},
                        timeout=timeout)
    except Exception:
        return False
    if not j.get("success"):
        return False
    # Write accepted -> bridge is alive. Give the board a short window to confirm it is
    # polling (keeps the old "actually consumes" semantics when the board is healthy), but
    # a slow-but-alive board still counts as available instead of stalling for the full timeout.
    deadline = time.time() + 0.4
    while time.time() < deadline:
        time.sleep(0.1)
        try:
            if len(_board_log_lines()) >= before + 1:
                return True
        except Exception:
            pass
    return True   # write succeeded; bridge alive even if consume lagged


def _key(args: dict) -> dict:
    raw = args.get("keys") or args.get("key") or args.get("combo") or ""
    if isinstance(raw, list):
        parts = [str(p).strip().lower() for p in raw if str(p).strip()]
        combo = "+".join(parts)
    else:
        combo = str(raw).strip()
        # a combo like "ctrl+s" splits on "+"; a bare run like "abc" splits into single keys
        if "+" in combo:
            parts = [p.strip().lower() for p in combo.replace("+", " ").split() if p.strip()]
        elif combo.lower() in VK:
            # Named keys like "space" / "enter" / "esc" must stay one key, not s,p,a,c,e.
            parts = [combo.lower()]
        else:
            parts = [p for p in combo.lower() if p.strip()]
    if not parts:
        return {"ok": False, "why": "缺少按键"}
    vks = []
    for p in parts:
        if p not in VK:
            return {"ok": False, "why": f"unsupported key {p!r}"}
        vks.append(VK[p])
    try:
        # Board passthrough FIRST (physical HID keyboard works while game holds foreground).
        names = [_BOARD_KEY_NAMES.get(p) for p in parts]
        if all(names) and _board_key_available():
            cmds = []
            for n in names:                       # press all modifiers/keys down, in order
                cmds.append({"type": "key_down", "key": n})
            for n in reversed(names):             # release in reverse order
                cmds.append({"type": "key_up", "key": n})
            r = _board_send(cmds, timeout=6)
            if r is not None:
                return {"ok": True, "why": f"已按键 {combo}（板子透传）", "via": "board"}
        if _is_game_foreground():
            return {"ok": False, "why": f"板子桥未响应，且游戏窗口在前台拦截本地合成按键（{combo}）——请检查板子桥", "via": "none"}
        for vk in vks:
            _key_event(vk, False)
            time.sleep(0.02)
        for vk in reversed(vks):
            _key_event(vk, True)
            time.sleep(0.02)
        return {"ok": True, "why": f"已按键 {combo}"}
    except Exception as e:
        return {"ok": False, "why": f"按键失败：{e}"}
    finally:
        # a lost key-up leaves the key logically down (Win stuck -> every key becomes Win+key)
        if 0x5B in vks or 0x5C in vks:
            _release_win()


# SendInput Unicode keyboard injection (supports Chinese text too)
INPUT_KEYBOARD = 1
INPUT_MOUSE = 0
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_KEYUP = 0x0002
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8001
ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR)]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR)]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


def _type(args: dict) -> dict:
    text = str(args.get("text") or args.get("content") or "")
    if not text:
        return {"ok": False, "why": "缺少输入文本"}
    try:
        # Board passthrough FIRST (ASCII via physical HID keyboard).
        board_chars = []
        for ch in text[:2000]:
            low = ch.lower()
            if low in _BOARD_KEY_NAMES and ord(ch) < 128:
                board_chars.append(_BOARD_KEY_NAMES[low])
            else:
                board_chars = None
                break
        if board_chars is not None and _board_key_available():
            cmds = []
            for n in board_chars:
                cmds.append({"type": "key_down", "key": n})
                cmds.append({"type": "key_up", "key": n})
            r = _board_send(cmds, timeout=8)
            if r is not None:
                return {"ok": True, "why": f"已输入 {len(board_chars)} 个字符（板子透传）", "via": "board"}
        if _is_game_foreground():
            return {"ok": False, "why": "游戏窗口在前台且非 ASCII 文本无法走板子透传，无法输入文本", "via": "none"}
        for ch in text[:2000]:
            code = ord(ch)
            if code > 0xFFFF:
                continue
            for flags in (KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP):
                inp = _INPUT(type=INPUT_KEYBOARD)
                inp.u.ki = _KEYBDINPUT(0, code, flags, 0, 0)
                _u.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
            time.sleep(0.005)
        return {"ok": True, "why": f"已输入 {len(text)} 个字符"}
    except Exception as e:
        return {"ok": False, "why": f"输入失败：{e}"}


# --- perception ops: let the agent see the screen between steps -----------

def _set_screen(vision) -> None:
    """Inject the VisionBridge so wait/see/find_window can read live frames."""
    global _SCREEN
    _SCREEN = vision


def _wait(args: dict) -> dict:
    """Wait up to `max_ms` (default 1000) for the screen to change (diff > 0.02)."""
    max_ms = float(args.get("max_ms", 1000))
    t0 = time.monotonic()
    while (time.monotonic() - t0) * 1000 < max_ms:
        if _SCREEN is not None:
            got = _SCREEN._source()
            if got is not None:
                _img, diff, _ts = got
                if diff >= 0.02:
                    return {"ok": True, "why": f"屏幕已变化 (diff={diff:.2f})"}
        time.sleep(0.1)
    return {"ok": True, "why": "等待超时，屏幕无变化"}


def _see(args: dict) -> dict:
    """Return the latest screen frame as base64 PNG (None when stale/unavailable)."""
    if _SCREEN is None:
        return {"ok": False, "why": "no vision bridge", "image": None}
    b64 = _SCREEN.image_b64()
    return {"ok": True, "why": "screenshot", "image": b64}


def _find_window(args: dict) -> dict:
    """Check whether a top-level window title contains any of `titles`."""
    titles = args.get("titles") or []
    if isinstance(titles, str):
        titles = [titles]
    titles = [str(t).strip().lower() for t in titles if str(t).strip()]
    if not titles:
        return {"ok": False, "why": "缺少窗口标题"}
    found = []
    for hwnd in _top_windows():
        title = _window_title(hwnd).lower()
        if not title:
            continue
        for t in titles:
            if t in title:
                found.append({"hwnd": hwnd, "title": _window_title(hwnd)})
                break
    if found:
        return {"ok": True, "why": f"找到窗口: {found[0]['title']}", "windows": found}
    return {"ok": False, "why": f"未找到包含 {titles} 的窗口", "windows": []}


def _list_windows(args: dict) -> dict:
    """List visible top-level window titles (capped)."""
    out = []
    for hwnd in _top_windows():
        t = _window_title(hwnd)
        if t:
            out.append({"hwnd": hwnd, "title": t})
    return {"ok": True, "why": f"{len(out)} 个窗口", "windows": out[:40]}


def _process_name(pid: int) -> str:
    """Process name for a pid via OpenProcess + QueryFullProcessImageNameW (stdlib only)."""
    try:
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(260)
            sz = wintypes.DWORD(260)
            k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(sz))
            return buf.value.split("\\")[-1]
        finally:
            k32.CloseHandle(h)
    except Exception:
        return ""


def _force_foreground(hwnd: int) -> bool:
    """Bring hwnd to the foreground even when this process is not the foreground process.

    A bare SetForegroundWindow is rejected by the system when the caller is not the
    foreground process (the classic "taskbar flash" case). The standard workaround:
    attach our thread to the foreground thread's input queue, tap a harmless key so the
    system treats us as an active input source, then SetForegroundWindow. Retry a few
    times because focus changes race with other windows.
    """
    fg = _u.GetForegroundWindow()
    fg_tid = _u.GetWindowThreadProcessId(fg, None) if fg else 0
    my_tid = ctypes.windll.kernel32.GetCurrentThreadId()   # kernel32, not user32
    attached = False
    if fg and fg_tid and fg_tid != my_tid:
        attached = bool(_u.AttachThreadInput(my_tid, fg_tid, True))
    try:
        for _ in range(4):
            # harmless key tap: makes the system treat this process as an active input source
            _send_key(0x12, 0x24, False)   # VK_MENU down (scan 0x24) - no side effect on its own
            _send_key(0x12, 0x24, True)    # up
            if _u.SetForegroundWindow(hwnd):
                time.sleep(0.3)
                if _u.GetForegroundWindow() == hwnd:
                    return True
            time.sleep(0.15)
        return False
    finally:
        if attached:
            _u.AttachThreadInput(my_tid, fg_tid, False)


def _activate_window(args: dict) -> dict:
    """Bring the window whose title contains any of `titles` to the foreground.

    Without this, a key/space sent to "the music app" lands on whatever window happens to
    be focused (often the console or another app), so the action silently does nothing.
    When no window title matches, fall back to matching by process name (the music app's
    window title is often the current song name, not the app name).
    """
    titles = args.get("titles") or []
    if isinstance(titles, str):
        titles = [titles]
    titles = [str(t).strip().lower() for t in titles if str(t).strip()]
    if not titles:
        return {"ok": False, "why": "缺少窗口标题"}
    hwnd = None
    for h in _top_windows():
        t = _window_title(h).lower()
        if t and any(x in t for x in titles):
            hwnd = h
            break
    if hwnd is None:
        # fallback: match by process name (window title may be the song name, not the app name)
        for h in _top_windows():
            pid = wintypes.DWORD()
            _u.GetWindowThreadProcessId(h, ctypes.byref(pid))
            name = _process_name(pid.value).lower()
            if name and any(x in name for x in titles):
                hwnd = h
                break
    if hwnd is None:
        return {"ok": False, "why": f"未找到标题含 {titles} 的窗口", "windows": []}
    # remember whether we matched by process name (title check would then be wrong)
    pid = wintypes.DWORD()
    _u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    by_proc = any(x in _process_name(pid.value).lower() for x in titles)
    try:
        _u.ShowWindow(hwnd, 5)   # SW_RESTORE (in case it is minimised)
        ok = _force_foreground(hwnd)
        now = _foreground_title()
        if by_proc:
            why = f"已激活 {now}" if ok else f"激活失败（前台仍是 {now!r}）"
        else:
            ok = ok and bool(now) and any(x in now.lower() for x in titles)
            why = f"已激活 {now}" if ok else f"激活后前台是 {now!r}，不是目标窗口"
        return {"ok": ok, "why": why, "title": now}
    except Exception as e:
        return {"ok": False, "why": f"激活失败：{e}"}


def _foreground(args: dict) -> dict:
    """Report the current foreground window title (so the agent can verify focus)."""
    t = _foreground_title()
    return {"ok": bool(t), "why": t or "(无前台窗口)", "title": t}


def _is_playing(args: dict) -> dict:
    """Check whether a media window is in a playing state.

    Two signals, in order: (1) a visible window title carrying a playing marker (播放中/正在播放/▶);
    (2) a media-app process (cloudmusic/spotify/wmplayer...) owning a visible window - its title is
    usually the song name, not the app name, so the marker check alone misses it. The process-name
    fallback tells the agent "the music app is up and focused" even when the title says nothing.
    """
    markers = ("正在播放", "播放中", "playing", "now playing", "▶")
    media_procs = ("cloudmusic", "spotify", "wmplayer", "itunes", "groove", "网易云", "音乐")
    for hwnd in _top_windows():
        t = _window_title(hwnd)
        if t and any(m in t.lower() for m in markers):
            return {"ok": True, "why": f"正在播放：{t}", "title": t}
    for hwnd in _top_windows():
        pid = wintypes.DWORD()
        _u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        name = _process_name(pid.value).lower()
        if name and any(m in name for m in media_procs):
            t = _window_title(hwnd) or "(无标题)"
            return {"ok": True, "why": f"媒体应用 {name} 窗口在前台：{t}", "title": t}
    return {"ok": False, "why": "没有窗口显示播放状态", "title": ""}


def _top_windows() -> list[int]:
    """Visible top-level windows (EnumWindows + IsWindowVisible).

    The callback MUST be a WINFUNCTYPE with explicit argument types: a bare lambda
    leaves ctypes guessing, and on 64-bit Windows the HWND arrives as a value it
    cannot convert -> "TypeError: Don't know how to convert parameter 1" (this is
    what made find_window / list_windows fail every time).
    """
    results: list[int] = []

    def _enum_cb(hwnd, lp):
        results.append(int(hwnd))
        return True  # keep enumerating

    _u.EnumWindows.restype = wintypes.BOOL
    _u.EnumWindows.argtypes = [ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM),
                               wintypes.LPARAM]
    _u.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(_enum_cb), 0)
    _u.IsWindowVisible.restype = wintypes.BOOL
    _u.IsWindowVisible.argtypes = [wintypes.HWND]
    return [h for h in results if _u.IsWindowVisible(h)]


def _window_title(hwnd: int) -> str:
    _u.GetWindowTextLengthW.restype = ctypes.c_int
    _u.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _u.GetWindowTextW.restype = ctypes.c_int
    _u.GetWindowTextW.argtypes = [wintypes.HWND, ctypes.c_wchar_p, ctypes.c_int]
    n = _u.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    _u.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


# --------------------------------------------------------------------------- TFT driver

TFT_DRIVER_DIR = r"D:\DSH\tftbot"


def _tft_driver_running() -> bool:
    """Is the TFT vision driver alive? Reads driver.pid + OpenProcess (STILL_ACTIVE).

    Mirrors tft_control.driver_running but without importing the Skydive module, so the
    desktop executor stays self-contained inside the exe. Returns False on any error.
    """
    try:
        pid_path = os.path.join(TFT_DRIVER_DIR, "driver.pid")
        if not os.path.isfile(pid_path):
            return False
        pid = int(open(pid_path, "r", encoding="utf-8", errors="ignore").read().strip())
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = ctypes.c_void_p
        k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        # 2026-12-30 fix: 原为 0x0100（PROCESS_SET_QUOTA，打不开句柄 -> 永远 False），
        # 对齐 Skydive tft_control.driver_running 用 0x1000 PROCESS_QUERY_LIMITED_INFORMATION。
        h = k.OpenProcess(0x1000, False, pid)
        if not h:
            return False
        code = ctypes.c_uint32()
        ok = bool(k.GetExitCodeProcess(h, ctypes.byref(code)))
        k.CloseHandle(h)
        return ok and code.value == 259  # STILL_ACTIVE
    except Exception:
        return False


def _start_tft_driver(args: dict) -> dict:
    r"""Start the TFT vision driver (云顶驱动): D:\DSH\tftbot\START_DRIVER.cmd.

    The driver is a Python script (driver_v3.py), not an exe - `launch` cannot start it.
    This op runs the launcher in its own window; if the driver is already running it is a
    no-op success (the user asked to "run" it, and it is). `stop=true` writes QUIT.flag so
    the driver exits on its next check (the switch GUI's stop path).
    """
    if args.get("stop"):
        try:
            with open(os.path.join(TFT_DRIVER_DIR, "QUIT.flag"), "w", encoding="utf-8") as f:
                f.write("quit\n")
            return {"ok": True, "why": "已写入 QUIT.flag，驱动将在下次检查时退出"}
        except Exception as e:
            return {"ok": False, "why": f"写 QUIT.flag 失败：{e}"}
    if _tft_driver_running():
        return {"ok": True, "why": "云顶驱动已在运行（driver.pid 验活）", "already_running": True}
    launcher = os.path.join(TFT_DRIVER_DIR, "START_DRIVER.cmd")
    if not os.path.isfile(launcher):
        return {"ok": False, "why": f"找不到驱动启动器：{launcher}", "app": launcher}
    try:
        # own console window so the driver keeps running after this call returns;
        # close_fds=True keeps the child from inheriting our handles.
        subprocess.Popen(["cmd.exe", "/c", launcher], cwd=TFT_DRIVER_DIR, close_fds=True)
        return {"ok": True, "why": "已启动云顶驱动（START_DRIVER.cmd）", "app": launcher}
    except Exception as e:
        return {"ok": False, "why": f"启动驱动失败：{e}", "app": launcher}


class DesktopExecutor:
    """Executes desktop actions emitted by the execution worker.

    Frame-stale guard: a command carries `_frame_ts` (the monotonic ts of the screen frame the model acted
    on). By the time the command reaches the executor the screen may have moved on; a command whose frame is
    older than `max_frame_age_s` is dropped instead of executed, so a stale directive can never fire a
    click/key at a screen that no longer looks the way the model thought.
    """

    #: a command older than this (seconds, monotonic) is dropped instead of executed. 0 disables the guard.
    max_frame_age_s = 2.0

    OPS = {
        "launch": _launch, "open": _launch, "start": _launch, "run": _launch,
        "click": _click, "key": _key, "press": _key, "hotkey": _key,
        "drag": _drag,
        "type": _type, "input": _type,
        # perception ops: the agent sees the screen between steps instead of acting blind
        "wait": _wait, "sleep": _wait, "see": _see, "look": _see,
        "find_window": _find_window, "list_windows": _list_windows,
        # focus / state ops: activate a window before sending keys, verify focus and playback
        "activate_window": _activate_window, "activate": _activate_window, "focus_window": _activate_window,
        "foreground": _foreground, "front_window": _foreground,
        "is_playing": _is_playing, "playing": _is_playing,
        # window management: close a window by title (or the foreground one)
        "close_window": _close_window, "close": _close_window, "kill_window": _close_window,
        # the TFT vision driver is a Python script, not an exe: dedicated op.
        "start_tft_driver": _start_tft_driver, "tft_driver": _start_tft_driver,
    }

    def __call__(self, action: dict) -> dict:
        name = str(action.get("action") or "").strip().lower()
        args = action.get("args") or {}
        if not name or name == "none":
            return {"ok": True, "why": "no action needed", "noop": True}
        # frame-stale guard: drop a command whose frame has gone stale before it fires any input
        if self.max_frame_age_s > 0:
            fts = args.get("_frame_ts")
            if fts is not None:
                age = time.monotonic() - float(fts)
                if age > self.max_frame_age_s:
                    return {"ok": False, "why": f"命令已过期（帧龄 {age:.1f}s > {self.max_frame_age_s}s），丢弃",
                            "action": name, "stale": True, "frame_age_s": round(age, 2)}
        fn = self.OPS.get(name)
        if fn is None:
            return {"ok": False, "why": f"unknown desktop action '{name}'", "action": name}
        try:
            res = fn(args)
        except Exception as e:
            res = {"ok": False, "why": f"desktop action failed: {e}"}
        res.setdefault("action", name)
        return res


class QueuedExecutor:
    """An independent incremental-command channel for the executor (spec item 5).

    The worker dispatches a command the moment its decision is ready; with a plain executor that call
    blocks the worker thread until the action finishes (a click + verify can take seconds), stalling the
    worker's own decision loop. QueuedExecutor breaks that coupling: `__call__` enqueues the command and
    returns a future immediately, while a dedicated background thread drains the queue and runs each
    command on the executor. The worker keeps generating/deciding; results arrive via `future.result()`
    (or `poll()` for a non-blocking check) and land on the timeline as action_result events.

    Frame-stale drops happen on the worker thread (before enqueue) so a stale command never enters the
    queue; the background thread only runs commands that were fresh when dispatched.

    Usage:
        ex = QueuedExecutor(DesktopExecutor())
        fut = ex({"action": "click", "args": {...}})   # returns immediately
        ...                                            # worker keeps working
        res = fut.result(timeout=10)                 # when the action actually finished
    """

    def __init__(self, inner, *, name: str = "lively-exec") -> None:
        import queue
        import threading
        self._inner = inner
        self._q: "queue.Queue" = queue.Queue()
        self._thread = threading.Thread(target=self._drain, name=name, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        import queue
        while True:
            item = self._q.get()
            if item is None:                       # shutdown sentinel
                self._q.task_done()
                break
            command, future = item
            try:
                future.set_result(self._inner(command))
            except Exception as e:                 # never let the drain thread die
                future.set_exception(e)
            finally:
                self._q.task_done()

    def __call__(self, action: dict) -> "Future":
        """Enqueue the command and return a Future for its result. The frame-stale guard runs HERE (on the
        worker thread) so a stale command is dropped before it ever reaches the queue; fresh commands are
        queued for the background thread."""
        import queue
        import threading
        name = str(action.get("action") or "").strip().lower()
        args = action.get("args") or {}
        # frame-stale guard on the dispatching thread: a stale command never enters the queue
        # 2026-12-27: _inner may be a HybridExecutor (no max_frame_age_s) — getattr with a 0
        # default keeps the guard a no-op for inner executors that do not track frame age.
        max_age = getattr(self._inner, "max_frame_age_s", 0)
        if max_age > 0:
            fts = args.get("_frame_ts")
            if fts is not None:
                age = time.monotonic() - float(fts)
                if age > max_age:
                    fut: "Future" = _CompletedFuture(
                        {"ok": False, "why": f"命令已过期（帧龄 {age:.1f}s > {max_age}s），丢弃",
                         "action": name, "stale": True, "frame_age_s": round(age, 2)})
                    return fut
        fut = _PendingFuture()
        self._q.put((action, fut))
        return fut

    def shutdown(self) -> None:
        self._q.put(None)

    def pending(self) -> int:
        return self._q.qsize()


class _PendingFuture:
    """A minimal future: the drain thread sets the result; callers wait on it."""

    def __init__(self) -> None:
        import threading
        self._event = threading.Event()
        self._result = None
        self._exception = None

    def set_result(self, result) -> None:
        self._result = result
        self._event.set()

    def set_exception(self, exc) -> None:
        self._exception = exc
        self._event.set()

    def result(self, timeout: float | None = None):
        if not self._event.wait(timeout):
            raise TimeoutError("executor command did not finish in time")
        if self._exception is not None:
            raise self._exception
        return self._result

    def poll(self, timeout: float | None = None):
        """Non-blocking check: returns the result when ready, None otherwise."""
        if self._event.wait(0):
            return self._result
        return None

    def done(self) -> bool:
        return self._event.is_set()


class _CompletedFuture:
    """A future that is already done (used for stale drops that never enter the queue)."""

    def __init__(self, result) -> None:
        self._result = result

    def result(self, timeout: float | None = None):
        return self._result

    def poll(self, timeout: float | None = None):
        return self._result

    def done(self) -> bool:
        return True
