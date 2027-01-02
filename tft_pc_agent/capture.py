# -*- coding: utf-8 -*-
"""capture.py —— 端游窗口抓帧 + 1280x720 逻辑坐标 ↔ 屏幕物理像素换算（Main 维护）。

职责边界（ARCH.md）：
- 只做「找到云顶客户端/对局窗口 → 抓客户区 → 缩放到 1280x720 → 逻辑坐标 → 屏幕像素」；
- **不做任何鼠标/键盘 I/O**（唯一出口是 transport_board.BoardTransport）；
- **不 import 旧 driver_v3.py**（旧驱动只作封存对照）。

与旧驱动的差异（刻意简化，已在 CHANGELOG/报告中注明未做线上校准）：
- 窗口枚举用 Win32 EnumWindows + Toolhelp32 进程名快照（无 subprocess，无管道阻塞风险）；
- 抓帧只用 mss（DWM 合成像素）；云顶窗口被遮挡时抓到上层窗口 → 由上层 perception 的
  HUD 缺失去发现，不在这里猜。
- 坐标换算严格沿用旧驱动口径：screen = origin + logical / 1280 * client_w（720 同理）。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

LOGICAL_W, LOGICAL_H = 1280, 720

# 旧驱动验证过的云顶渲染/客户端进程名（小写）。
GAME_PROC_NAMES = (
    "tfttencentclient-win64-shipping.exe",
    "leagueclientux.exe",
    "leagueclient.exe",
    "league of legends.exe",
)

# 可接受的客户区下限（窗口最小化/重建时 GetClientRect 给 0，必须拒绝）。
MIN_CW, MIN_CH = 640, 360

_DPI_DONE = False


class CaptureError(RuntimeError):
    """窗口几何无效 / 抓帧失败。调用方不得用无效几何换算点击坐标。"""


def _ensure_dpi_aware() -> None:
    global _DPI_DONE
    if _DPI_DONE:
        return
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass
    _DPI_DONE = True


def _user32():
    return ctypes.windll.user32


# ---------------------------------------------------------------------------
# 进程名快照（Toolhelp32，无 subprocess）
# ---------------------------------------------------------------------------

def _enum_process_names() -> dict:
    """返回 {pid: exe_lower}；失败返回 {}。"""
    k32 = ctypes.windll.kernel32
    TH32CS_SNAPPROCESS = 0x2

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wt.DWORD),
            ("cntUsage", wt.DWORD),
            ("th32ProcessID", wt.DWORD),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", wt.DWORD),
            ("cntThreads", wt.DWORD),
            ("th32ParentProcessID", wt.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wt.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    k32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
    k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    k32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.Process32FirstW.restype = wt.BOOL
    k32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.Process32NextW.restype = wt.BOOL
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = wt.BOOL

    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        return {}
    out = {}
    try:
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(pe))
        while ok:
            out[int(pe.th32ProcessID)] = str(pe.szExeFile).lower()
            ok = k32.Process32NextW(snap, ctypes.byref(pe))
    except Exception:
        pass
    finally:
        try:
            k32.CloseHandle(snap)
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# 窗口几何
# ---------------------------------------------------------------------------

def geom_ok(g) -> bool:
    """窗口最小化/重建/关闭时 GetClientRect 给 (0,0)、ClientToScreen 给 -32000：必须拒绝。"""
    return (bool(g) and g[2] >= MIN_CW and g[3] >= MIN_CH
            and g[0] > -10000 and g[1] > -10000)


def client_geom(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """返回窗口客户区在屏幕上的物理位置与尺寸 (ox, oy, cw, ch)；失败返回 None。"""
    _ensure_dpi_aware()
    if not hwnd:
        return None
    u = _user32()
    cr = wt.RECT()
    if not u.GetClientRect(wt.HWND(hwnd), ctypes.byref(cr)):
        return None
    p = wt.POINT(0, 0)
    if not u.ClientToScreen(wt.HWND(hwnd), ctypes.byref(p)):
        return None
    return (int(p.x), int(p.y), int(cr.right - cr.left), int(cr.bottom - cr.top))


def logical_to_screen(lx: float, ly: float, geom) -> Tuple[int, int]:
    """1280x720 逻辑像素 → 屏幕物理像素。几何无效时抛 CaptureError（宁可不点也不乱点）。"""
    if not geom_ok(geom):
        raise CaptureError("invalid client geom: %r" % (geom,))
    ox, oy, cw, ch = geom
    return (int(round(ox + float(lx) / LOGICAL_W * cw)),
            int(round(oy + float(ly) / LOGICAL_H * ch)))


def _window_title(hwnd: int) -> str:
    u = _user32()
    buf = ctypes.create_unicode_buffer(256)
    u.GetWindowTextW(wt.HWND(hwnd), buf, 256)
    return buf.value or ""


def _window_pid(hwnd: int) -> int:
    pid = wt.DWORD(0)
    _user32().GetWindowThreadProcessId(wt.HWND(hwnd), ctypes.byref(pid))
    return int(pid.value)


def find_game_window() -> Optional[int]:
    """找云顶客户端/对局窗口句柄；找不到或几何都无效返回 None。

    匹配条件：标题恰为 ``TFT``，或属于 GAME_PROC_NAMES 的进程；客户区 ≥ 640x360；
    打分 = 面积 ×（前台 3×，否则 1×）+ 标题为 TFT 的面积加权 → 取最高分。
    """
    _ensure_dpi_aware()
    u = _user32()
    procs = _enum_process_names()
    game_pids = {pid for pid, nm in procs.items() if nm in GAME_PROC_NAMES}
    fg = int(u.GetForegroundWindow() or 0)

    WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    handles = []

    def _cb(h, _l):
        handles.append(int(h))
        return True

    cb = WNDENUMPROC(_cb)
    u.EnumWindows(cb, 0)

    best = None
    best_score = 0.0
    for h in handles:
        try:
            title = _window_title(h).strip()
            pid = _window_pid(h)
            if title != "TFT" and pid not in game_pids:
                continue
            g = client_geom(h)
            if not geom_ok(g):
                continue
            area = float(g[2] * g[3])
            score = area * (3.0 if h == fg else 1.0) + (area if title == "TFT" else 0.0)
            if score > best_score:
                best_score, best = score, h
        except Exception:
            continue
    return best


# ---------------------------------------------------------------------------
# 抓帧
# ---------------------------------------------------------------------------

@dataclass
class Frame:
    img: object                 # np.ndarray (720,1280,3) BGR uint8
    ts: float                   # time.time()
    geom: Tuple[int, int, int, int]
    hwnd: int
    grab_ms: float


class ScreenSource:
    """抓云顶客户区并缩放到 1280x720。线程安全（mss 实例非线程安全）。"""

    def __init__(self, target_size: Tuple[int, int] = (LOGICAL_W, LOGICAL_H),
                 window_refresh_s: float = 2.0):
        self.target_size = (int(target_size[0]), int(target_size[1]))
        self.window_refresh_s = float(window_refresh_s)
        self._lock = threading.RLock()
        self._sct = None
        self._hwnd = 0
        self._hwnd_t = 0.0
        self._geom = None

    # ---- 窗口/几何 ----
    def _refresh_hwnd(self, force: bool = False) -> int:
        now = time.time()
        if not force and self._hwnd and now - self._hwnd_t < self.window_refresh_s:
            return self._hwnd
        h = find_game_window()
        self._hwnd = int(h or 0)
        self._hwnd_t = now
        return self._hwnd

    def geom(self, refresh: bool = True) -> Optional[Tuple[int, int, int, int]]:
        """当前客户区几何 (ox, oy, cw, ch)；无效时返回 None（不抛）。"""
        with self._lock:
            if not self._hwnd:
                self._refresh_hwnd()
            g = client_geom(self._hwnd)
            if not geom_ok(g) and refresh:
                # 窗口可能重建/换句柄：刷新一次再试
                self._refresh_hwnd(force=True)
                g = client_geom(self._hwnd)
            if geom_ok(g):
                self._geom = g
                return g
            return None

    def require_geom(self) -> Tuple[int, int, int, int]:
        g = self.geom()
        if g is None:
            raise CaptureError("TFT window not found or invalid geom")
        return g

    def to_screen(self, lx: float, ly: float) -> Tuple[int, int]:
        """逻辑坐标 → 屏幕像素；用最近一次有效几何（没有则现查）。"""
        g = self._geom if geom_ok(self._geom) else self.geom()
        return logical_to_screen(lx, ly, g)

    # ---- 抓帧 ----
    def grab(self) -> Frame:
        import numpy as np
        t0 = time.time()
        with self._lock:
            if self._sct is None:
                import mss
                ctor = getattr(mss, "MSS", None) or mss.mss
                self._sct = ctor()
            g = self.geom()
            if g is None:
                raise CaptureError("TFT window not found or invalid geom")
            box = {"left": int(g[0]), "top": int(g[1]), "width": int(g[2]), "height": int(g[3])}
            shot = self._sct.grab(box)
            hwnd = self._hwnd
        arr = np.asarray(shot)                       # (H,W,4) BGRA
        img = arr[:, :, :3].copy() if arr.ndim == 3 else arr.copy()
        th, tw = self.target_size[1], self.target_size[0]
        if img.shape[1] != tw or img.shape[0] != th:
            import cv2
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        return Frame(img=img, ts=time.time(), geom=g, hwnd=hwnd,
                     grab_ms=(time.time() - t0) * 1000.0)

    def close(self) -> None:
        with self._lock:
            sct, self._sct = self._sct, None
        try:
            if sct is not None:
                sct.close()
        except Exception:
            pass


def _selftest(save_to: Optional[str] = None) -> int:
    """命令行自检：找窗口、打印几何、抓一帧、报告耗时与尺寸。"""
    print("TFT hwnd:", find_game_window())
    g = client_geom(find_game_window()) if find_game_window() else None
    print("client geom:", g, "ok:", geom_ok(g))
    src = ScreenSource()
    try:
        fr = src.grab()
    except CaptureError as e:
        print("grab failed:", e)
        return 2
    print("frame:", fr.img.shape, "grab_ms=%.1f" % fr.grab_ms, "geom=", fr.geom)
    if save_to:
        try:
            import cv2
            cv2.imwrite(save_to, fr.img)
            print("saved:", save_to)
        except Exception as e:  # noqa: BLE001
            print("save failed:", e)
    src.close()
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(_selftest(sys.argv[1] if len(sys.argv) > 1 else None))
