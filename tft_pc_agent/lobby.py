# -*- coding: utf-8 -*-
"""lobby.py —— 大厅/就位确认的最小判定（Main 维护）。

现状（诚实标注）：
- ``classify_screen`` 只根据 HUD/商店读数判断「是否在对局画面内」，稳定但粒度粗；
- ``detect_accept_prompt`` 是对 accept 按钮 ROI 的高亮像素比例启发式，**尚未用真实
  大厅/就位确认帧校准**（Phase 2 实盘采帧到位后需要用真帧回放标定）。因此
  ``LobbyWatcher(allow_accept=False)`` 默认只观察不产出 accept 动作。
"""
from __future__ import annotations

import time
from typing import Optional

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from layout import Layout, load_layout


def classify_screen(hud, shop) -> str:
    """'ingame' = 有 HUD 读数或商店打开；否则 'unknown'。"""
    if hud is not None and (getattr(hud, "stage", None) or getattr(hud, "gold", None) is not None
                            or getattr(hud, "level", None) is not None):
        return "ingame"
    if shop is not None and getattr(shop, "open", False):
        return "ingame"
    return "unknown"


def detect_accept_prompt(img, layout: Optional[Layout] = None) -> bool:
    """启发式：accept 按钮 ROI 内「高亮且有色」的像素占比 > 25% 视为出现「接受」按钮。

    未校准（无真实大厅帧 GT）。只用于观察/日志，不允许在未标定情况下驱动真实点击。
    """
    if img is None or cv2 is None:
        return False
    layout = layout or load_layout()
    try:
        x0, y0, x1, y1 = layout.roi("accept_btn", img.shape)
    except Exception:
        return False
    crop = img[y0:y1, x0:x1]
    if getattr(crop, "size", 0) == 0:
        return False
    try:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        bright = (hsv[..., 2] > 140) & (hsv[..., 1] > 40)
        return float(bright.mean()) > 0.25
    except Exception:
        return False


class LobbyWatcher:
    """连续 N 帧观察到接受提示且过了冷却 → 触发一次 accept 机会（是否真的点由 allow_accept 决定）。"""

    def __init__(self, allow_accept: bool = False, hold_frames: int = 2,
                 cooldown_s: float = 8.0, layout: Optional[Layout] = None):
        self.allow_accept = bool(allow_accept)
        self.hold_frames = max(1, int(hold_frames))
        self.cooldown_s = float(cooldown_s)
        self.layout = layout or load_layout()
        self._hits = 0
        self._last_fire = -1e9
        self.seen = 0

    def observe(self, img, ts: Optional[float] = None) -> bool:
        """返回 True 表示「可以发 accept 动作」（且 allow_accept=True）。"""
        ts = time.time() if ts is None else float(ts)
        hit = detect_accept_prompt(img, self.layout)
        self._hits = self._hits + 1 if hit else 0
        if hit:
            self.seen += 1
        if self._hits >= self.hold_frames and ts - self._last_fire >= self.cooldown_s:
            self._last_fire = ts
            self._hits = 0
            return bool(self.allow_accept)
        return False
