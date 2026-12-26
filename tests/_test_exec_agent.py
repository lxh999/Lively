"""_test_exec_agent.py - a worker is a multi-step agent loop.

Deterministic checks (no GPU, no screen):
  * a multi-step directive is carried through steps until the model says done
  * a repeated identical action breaks the loop (no infinite re-launch)
  * a pure question does NOT wake a worker at all
"""

from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

from engine import MockEngine
from orchestrator import Orchestrator
from timeline import Timeline
from trigger import Trigger, Priority


def test_multi_step_then_done() -> None:
    executed = []
    state = {"n": 0}

    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            return "好的，我来处理。", ""
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            state["n"] += 1
            if state["n"] == 1:
                return '{"action": "launch", "args": {"app": "notepad"}, "why": "step1"}', ""
            if state["n"] == 2:
                return '{"action": "click", "args": {"x": 0.5, "y": 0.5}, "why": "step2"}', ""
            return '{"action": "done", "args": {}, "why": "task complete"}', ""
        return "ok", ""

    def executor(action):
        executed.append(action["action"])
        return {"ok": True, "why": "ok"}

    orch = Orchestrator(MockEngine(responder=responder), executor=executor,
                        heartbeat_interval=999)
    orch.start()
    try:
        orch.note_text("打开记事本并把窗口最大化")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            evs = orch.timeline.all()
            if any(e.kind == "note" and "task complete" in str(e.data.get("why", "")) for e in evs):
                break
            time.sleep(0.02)
        evs = orch.timeline.all()
        assert executed == ["launch", "click"], executed
        assert any(e.kind == "note" and "task complete" in str(e.data.get("why", "")) for e in evs), evs
        # every step's result landed on the shared timeline for the other branches
        results = [e for e in evs if e.kind == "action_result"]
        assert len(results) == 2, results
        print("  multi-step directive -> launch, click, done: OK")
    finally:
        orch.stop()


def test_repeated_action_breaks_loop() -> None:
    executed = []

    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            return "好的。", ""
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            return '{"action": "launch", "args": {"app": "notepad"}, "why": "again"}', ""
        return "ok", ""

    def executor(action):
        executed.append(action)
        return {"ok": True, "why": "ok"}

    orch = Orchestrator(MockEngine(responder=responder), executor=executor,
                        heartbeat_interval=999)
    orch.start()
    try:
        orch.note_text("打开我的文档")   # not a fast-path rule -> goes through the model
        # wait for the loop-breaker note (the second identical launch never ran); poll instead of a
        # fixed sleep so the test is not racing the (now streamed) worker turn
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            evs = orch.timeline.all()
            if any(e.kind == "note" and "repeated action" in str(e.data.get("why", "")) for e in evs):
                break
            time.sleep(0.02)
        evs = orch.timeline.all()
        assert len(executed) == 1, executed          # second identical launch never ran
        assert any(e.kind == "note" and "repeated action" in str(e.data.get("why", "")) for e in evs), evs
        print("  repeated action breaks the loop: OK")
    finally:
        orch.stop()


def test_pure_question_skips_worker() -> None:
    executed = []

    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            return "现在是下午三点半。", ""
        return "should never be asked", ""

    def executor(action):
        executed.append(action)
        return {"ok": True, "why": "ok"}

    orch = Orchestrator(MockEngine(responder=responder), executor=executor,
                        heartbeat_interval=999)
    orch.start()
    try:
        orch.note_text("现在几点了")
        time.sleep(0.5)
        assert not executed, executed                # worker branch never woke
        evs = orch.timeline.all()
        assert any(e.kind == "reply" for e in evs), evs
        print("  pure question -> dialogue only, worker untouched: OK")
    finally:
        orch.stop()


if __name__ == "__main__":
    print("running worker-agent loop tests...")
    test_multi_step_then_done()
    test_repeated_action_breaks_loop()
    test_pure_question_skips_worker()
    print("ALL PASSED")