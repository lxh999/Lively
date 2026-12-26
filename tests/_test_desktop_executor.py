"""_test_desktop_executor.py - verify real desktop actions (launch/click/key/type)."""

from __future__ import annotations

import os
import subprocess
import sys
import time

sys.path.insert(0, ".")

from executor_desktop import DesktopExecutor, _resolve_app, _key, _click, _type, _is_game_foreground
from executor_hybrid import HybridExecutor


def _notepad_running() -> bool:
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq notepad.exe", "/FO", "CSV"],
                         capture_output=True, text=True,
                         encoding="gbk", errors="replace").stdout or ""
    return "notepad.exe" in out.lower()


def main() -> None:
    # 1. app resolution (pure)
    for phrase in ("记事本", "打开记事本", "notepad", "notepad.exe", "calc", "计算器"):
        assert _resolve_app(phrase), phrase
    assert _resolve_app("不存在的程序xyz123") is None
    print("  app alias resolution: OK")

    d = DesktopExecutor()
    assert d({"action": "none"})["ok"] is True
    assert d({"action": "unknown_op"})["ok"] is False
    assert _key({"keys": "not_a_key"})["ok"] is False
    # click: when a game owns the foreground it captures input, so the click is reported
    # as blocked (a clear failure, not a silent one); otherwise it must succeed.
    r = _click({"x": 10, "y": 10})
    if _is_game_foreground():
        assert r["ok"] is False and "游戏窗口在前台" in r["why"], r
    else:
        assert r["ok"] is True, r
    assert _type({"text": ""})["ok"] is False
    print("  input guards + click: OK")

    # 2. real launch of Notepad, then clean up
    before = _notepad_running()
    res = d({"action": "launch", "args": {"app": "打开记事本"}})
    assert res["ok"], res
    time.sleep(0.8)
    assert _notepad_running(), "Notepad did not actually start"
    print("  launch Notepad actually opened the app: OK")
    if not before:
        subprocess.run(["taskkill", "/IM", "notepad.exe", "/F"],
                       capture_output=True, text=True, encoding="gbk", errors="replace")

    # 3. hybrid routing
    h = HybridExecutor()
    assert h({"action": "launch", "args": {"app": "calc.exe"}})["ok"] is True
    time.sleep(0.5)
    subprocess.run(["taskkill", "/IM", "calc.exe", "/F"],
                   capture_output=True, text=True, encoding="gbk", errors="replace")
    tft_res = h({"action": "buy", "args": {"name": "吉格斯"}})
    assert tft_res["ok"] is False and ("云顶驱动未运行" in tft_res["why"]
                                       or tft_res.get("op") == "buy_name"), tft_res
    print("  hybrid routing (desktop vs TFT): OK")


if __name__ == "__main__":
    print("running desktop executor tests...")
    main()
    print("ALL PASSED")
