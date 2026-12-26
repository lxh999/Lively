"""executor_hybrid.py - route game ops to the TFT driver, desktop ops to Win32."""

from __future__ import annotations

import executor_tft
from executor_desktop import DesktopExecutor


class HybridExecutor:
    """One executor for both TFT game actions and ordinary desktop actions."""

    def __init__(self) -> None:
        self.tft = executor_tft.TFTExecutor()
        self.desktop = DesktopExecutor()

    def __call__(self, action: dict) -> dict:
        name = str(action.get("action") or "").strip().lower()
        if name in executor_tft.ACTION_MAP:
            return self.tft(action)
        return self.desktop(action)
