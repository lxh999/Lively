"""_test_fastloop_routing.py - 验证实时指令走快环、真实工作走工人、coord 建议走快环。"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

from engine import MockEngine
from orchestrator import Orchestrator
from timeline import Timeline


class FakeFastLoop:
    """记录 submit() 调用的假快环。"""
    def __init__(self, ok=True, mode="local"):
        self.calls = []
        self._ok = ok
        self._mode = mode

    def submit(self, text):
        self.calls.append(text)
        return {"ok": self._ok, "mode": self._mode, "cmd_to_action_ms": 42.0}


def main() -> None:
    tl = Timeline()
    engine = MockEngine(responder=lambda m, s: ("好的。", ""))
    executed = []

    def executor(action):
        executed.append(action)
        return {"ok": True, "why": "done"}

    fl = FakeFastLoop()
    orch = Orchestrator(engine, executor=executor, timeline=tl,
                        heartbeat_interval=999, fast_loop=fl)
    orch.start()
    try:
        # 1. 桌面 GUI 指令（非任务、非真实工作）-> 快环
        orch.note_text("点击屏幕中心")
        time.sleep(0.3)
        assert fl.calls, "桌面 GUI 指令应走快环 submit()"
        print("  桌面 GUI 指令 -> 快环: OK", fl.calls[-1])

        # 2. 真实工作指令（写代码）-> 工人路径（不进快环）
        fl.calls.clear()
        orch.note_text("写一个贪吃蛇游戏")
        time.sleep(0.3)
        assert not fl.calls, "真实工作指令不应进快环"
        print("  真实工作指令 -> 工人路径（不进快环）: OK")

        # 3. 任务指令（去玩云顶）-> 任务模式（不进快环）
        fl.calls.clear()
        orch.note_text("去玩云顶之弈")
        time.sleep(0.3)
        assert not fl.calls, "任务指令不应进快环"
        print("  任务指令 -> 任务模式（不进快环）: OK")
    finally:
        orch.stop()

    # 4. coord 建议 -> 快环（非 agent: 前缀）
    tl2 = Timeline()
    engine2 = MockEngine(responder=lambda m, s: ("thought", ""))
    fl2 = FakeFastLoop()
    orch2 = Orchestrator(engine2, executor=executor, timeline=tl2,
                         heartbeat_interval=999, fast_loop=fl2)
    orch2.start()
    try:
        from trigger import Trigger, Priority
        # 模拟 coord thought：advice 是对局动作
        orch2._on_thought({"advice": "点击右下角蓝色开始按钮"}, None)
        time.sleep(0.2)
        assert fl2.calls, "coord 对局建议应走快环"
        print("  coord 对局建议 -> 快环: OK", fl2.calls[-1])

        # agent: 前缀建议 -> 工人路径
        fl2.calls.clear()
        orch2._on_thought({"advice": "agent: 写一个脚本"}, None)
        time.sleep(0.2)
        assert not fl2.calls, "agent: 建议不应进快环"
        print("  coord agent: 建议 -> 工人路径: OK")
    finally:
        orch2.stop()

    # 5. coord_standby=True：任务激活不打开触发门，coord 建议不执行（也不进快环）
    tl3 = Timeline()
    engine3 = MockEngine(responder=lambda m, s: ("thought", ""))
    fl3 = FakeFastLoop()
    orch3 = Orchestrator(engine3, executor=executor, timeline=tl3,
                         heartbeat_interval=999, fast_loop=fl3, coord_standby=True)
    orch3.start()
    try:
        orch3.set_task_active(True, name="云顶之弈")
        assert orch3.is_task_active() is True, "task_state 记账仍应保留"
        assert orch3._te.task_active is False, "standby 下触发器任务门必须保持关闭"
        orch3._on_thought({"advice": "点击右下角蓝色开始按钮"}, None)
        time.sleep(0.2)
        assert not fl3.calls, "standby 下 coord 建议不得进快环"
        # 非 standby 的控制组应保持原行为（上面步骤4已验证）
        print("  coord_standby -> 不触发 coord / 不执行建议: OK")
    finally:
        orch3.stop()

    print("ALL FASTLOOP ROUTING TESTS PASSED")


if __name__ == "__main__":
    main()