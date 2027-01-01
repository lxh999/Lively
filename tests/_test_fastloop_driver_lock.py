"""_test_fastloop_driver_lock.py — 单手互锁单测：云顶驱动(driver_v3)在跑时快环必须完全让位。

用真实探测器（executor_desktop._tft_driver_running：读 D:\\DSH\\tftbot\\driver.pid + OpenProcess）
而不是打桩：把 driver.pid 写成当前测试进程的 PID 即等价于「驱动活着」，测试结束一定恢复原状。
board_batch 被打桩成「一调用就记数」，用来断言快环绝没有把动作落到板子。
"""
from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import executor_desktop as ed  # noqa: E402
import fast_loop  # noqa: E402

PID_PATH = os.path.join(ed.TFT_DRIVER_DIR, "driver.pid")
BOARD_CALLS = []

_orig_board_batch = ed.board_batch


def _fake_board_batch(acts, verify=False):
    BOARD_CALLS.append(acts)
    return {"ok": True, "results": []}


class DummyApp:
    perception = None
    vision = None
    tl = None


def _set_driver_alive(on: bool) -> None:
    if on:
        os.makedirs(ed.TFT_DRIVER_DIR, exist_ok=True)
        with open(PID_PATH, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    else:
        try:
            os.unlink(PID_PATH)
        except FileNotFoundError:
            pass


def _wait_for(pred, timeout=3.0, step=0.02):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(step)
    return pred()


def main() -> None:
    had_pid = os.path.exists(PID_PATH)
    saved_pid = open(PID_PATH, encoding="utf-8").read() if had_pid else None
    ed.board_batch = _fake_board_batch
    try:
        # ---------- A. 驱动活着：start / submit / config / reflex 全被拒 ----------
        _set_driver_alive(True)
        assert fast_loop._tft_driver_holds_mouse() is True, "探测器应识别 driver.pid(=本进程) 为活着"
        fl = fast_loop.FastLoop(DummyApp())
        r = fl.start(goal="艾希+露露", dry_run=False, interval_ms=50)
        assert r.get("ok") is False and r.get("blocked") == "tft-driver", r
        assert fl.running is False and fl._thread is None, "被拒时绝不能起线程"
        r = fl.submit("点击右下角")
        assert r.get("ok") is False and r.get("blocked") == "tft-driver", r
        r = fl.config(dry_run=False)
        assert r.get("ok") is False and r.get("blocked") == "tft-driver", r
        r = fl.reflex_add({"name": "confirm", "roi": [0.4, 0.4, 0.6, 0.6], "actions": [{"action": "click", "x": 0.5, "y": 0.5}]})
        assert fl.running is False, "reflex_add 的 keep_alive 自启也必须被拒"
        st = fl.status()
        assert st["driver_holds_mouse"] is True and st["driver_blocked"] >= 3, st
        assert not BOARD_CALLS, f"驱动在跑时快环不得落板: {BOARD_CALLS}"
        print("A. driver alive -> start/submit/config/reflex all blocked, 0 board calls: OK")

        # ---------- B. 驱动不在：正常起，运行中驱动启动 -> 1 个周期内自停 ----------
        _set_driver_alive(False)
        fl2 = fast_loop.FastLoop(DummyApp())
        fl2._resolve_model = lambda: "stub"  # 不打网络
        fl2._decide = lambda model, cfg, last_desc, inject="", ep=None: (["N"], None, 1.0, "N")
        r = fl2.start(goal="六护卫", dry_run=False, interval_ms=50, keep_alive=True)
        assert r.get("ok") is True and fl2.running is True, r
        time.sleep(0.2)
        assert fl2.running is True, "无驱动时应正常跑"
        _set_driver_alive(True)                      # 驱动这时启动
        assert _wait_for(lambda: fl2.running is False, 2.0), "驱动启动后快环必须自己停下"
        assert fl2.driver_blocked >= 1, fl2.driver_blocked
        assert _wait_for(lambda: not (fl2._thread and fl2._thread.is_alive()), 1.5), "快环线程应退出"
        assert not BOARD_CALLS, f"驱动接管后不得落板: {BOARD_CALLS}"
        # 驱动活着时再次 submit 也被拒（不会偷偷再起）
        r = fl2.submit("随便点点")
        assert r.get("blocked") == "tft-driver" and fl2.running is False, r
        print("B. loop running -> driver starts -> self-freeze within one cycle, 0 board calls: OK")

        # ---------- C. 规划期间驱动启动：已算出的动作作废，绝不落板 ----------
        os.makedirs(ed.TFT_DRIVER_DIR, exist_ok=True)
        with open(PID_PATH, "w", encoding="utf-8") as f:
            f.write("969999")                        # 不存在的 pid：探测应为 False
        assert fast_loop._tft_driver_holds_mouse() is False, "死 pid 不应被当成驱动在跑"
        _set_driver_alive(False)
        fl3 = fast_loop.FastLoop(DummyApp())
        fl3._resolve_model = lambda: "stub"

        def _decide_then_driver_starts(model, cfg, last_desc, inject="", ep=None):
            _set_driver_alive(True)                  # 模型思考期间驱动启动
            return (["C 0.50 0.50"], None, 1.0, "C 0.50 0.50")

        fl3._decide = _decide_then_driver_starts
        r = fl3.start(goal="六护卫", dry_run=False, interval_ms=50, keep_alive=True)
        assert r.get("ok") is True, r
        assert _wait_for(lambda: fl3.running is False, 2.0), "驱动启动后快环应立即冻结"
        assert fl3.driver_blocked >= 1, fl3.driver_blocked
        assert not BOARD_CALLS, f"规划期间驱动启动时，旧计划不得落板: {BOARD_CALLS}"
        print("C. driver starts during planning -> planned click discarded, 0 board calls: OK")
    finally:
        ed.board_batch = _orig_board_batch
        if had_pid:
            with open(PID_PATH, "w", encoding="utf-8") as f:
                f.write(saved_pid or "")
        else:
            try:
                os.unlink(PID_PATH)
            except FileNotFoundError:
                pass
    print("ALL FASTLOOP DRIVER-LOCK TESTS PASSED")


if __name__ == "__main__":
    main()