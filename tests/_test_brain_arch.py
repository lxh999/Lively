"""_test_brain_arch.py - verify the three-brain architecture:
  1. pure question -> a chat brain answers, NO worker woken
  2. screen change (task mode) -> coord brain plans -> delegates -> a worker completes it
  3. coord brain advice prefixed "agent:" -> a worker runs the tool loop
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

from engine import MockEngine
from orchestrator import Orchestrator


def _wait(orch, kinds_needed, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if kinds_needed <= {e.kind for e in orch.timeline.all()}:
            return True
        time.sleep(0.05)
    return False


def test_pure_question_brain_only():
    """A pure question is answered by a chat brain; no specialist worker is woken."""
    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            return "我是你的桌面助手。", ""
        return "ok", ""

    orch = Orchestrator(MockEngine(responder=responder), heartbeat_interval=999)
    orch.start()
    try:
        orch.note_text("你好，你是谁？")
        assert _wait(orch, {"reply"}), "chat brain did not reply"
        kinds = {e.kind for e in orch.timeline.all()}
        assert "action" not in kinds, "pure question should NOT wake a worker"
        assert "agent_step" not in kinds, "pure question should NOT wake a worker's tool loop"
        print("  pure question -> chat brain only, no worker: OK")
    finally:
        orch.stop()


def test_coord_brain_delegates_worker():
    """Screen change (task mode) -> coord brain plans -> advice wakes a worker -> action completes."""
    def responder(messages, session):
        if session == "lively-coord":
            return '{"thought": "dialog popped up", "advice": "click the OK button"}', ""
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            return '{"action": "click", "args": {"x": 0.5, "y": 0.5}, "why": "ok"}', ""
        return "done", ""

    orch = Orchestrator(MockEngine(responder=responder),
                        executor=lambda a: {"ok": True, "why": "x"}, heartbeat_interval=999)
    orch.start()
    try:
        orch.set_task_active(True, name="测试任务")
        orch.note_screen(0.9)
        assert _wait(orch, {"thought", "action", "action_result"}), "delegation chain incomplete"
        print("  coord brain plans -> delegates -> worker completes: OK")
    finally:
        orch.stop()


def test_coord_brain_delegates_agent():
    """Coord brain advice prefixed 'agent:' wakes a worker with the tool loop."""
    def responder(messages, session):
        if session == "lively-coord":
            return '{"thought": "need a script", "advice": "agent: 写一个统计文件的脚本"}', ""
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            return '{"tool": "done", "args": {}, "why": "done"}', ""
        return "done", ""

    orch = Orchestrator(MockEngine(responder=responder), heartbeat_interval=999)
    orch.start()
    try:
        orch.set_task_active(True, name="测试任务")
        orch.note_screen(0.9)
        assert _wait(orch, {"thought", "note"}), "agent delegation chain incomplete"
        # the worker ran (it emitted a done note)
        notes = [e for e in orch.timeline.all() if e.kind == "note"]
        assert any("worker" in str(e.data.get("why", "")).lower() or "done" in str(e.data.get("why", "")).lower()
                   for e in notes), f"worker never ran: {notes}"
        print("  coord brain advice 'agent:' -> worker tool loop woken: OK")
    finally:
        orch.stop()


if __name__ == "__main__":
    print("running brain architecture tests...")
    test_pure_question_brain_only()
    test_coord_brain_delegates_worker()
    test_coord_brain_delegates_agent()
    print("ALL PASSED")