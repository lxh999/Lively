"""_test_user_action.py - a user directive must drive BOTH dialogue and a worker."""

from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

from engine import MockEngine
from orchestrator import Orchestrator


def main() -> None:
    executed = []
    state = {"n": 0}

    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            return "好的，正在为你打开记事本。", "用户要求打开记事本"
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            state["n"] += 1
            if state["n"] == 1:
                # first step: actually launch the app
                return '{"action": "launch", "args": {"app": "notepad"}, "why": "用户要求打开记事本"}', ""
            # every later call repeats the SAME action: the worker loop must detect the
            # repetition and stop, not launch again
            return '{"action": "launch", "args": {"app": "notepad"}, "why": "用户要求打开记事本"}', ""
        return "ok", ""

    def executor(action):
        executed.append(action)
        return {"ok": True, "why": "launched notepad"}

    engine = MockEngine(responder=responder)
    orch = Orchestrator(engine, executor=executor, heartbeat_interval=999)
    orch.start()
    try:
        orch.note_text("帮我把窗口调大一点")   # not a fast-path rule -> goes through the model
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            evs = orch.timeline.all()
            if any(e.kind == "reply" for e in evs) and any(e.kind == "action_result" for e in evs):
                break
            time.sleep(0.02)
        # give the loop one more chance to (wrongly) act, then assert
        time.sleep(0.4)
        evs = orch.timeline.all()
        kinds = [e.kind for e in evs]
        assert "user_speech" in kinds, kinds
        assert "reply" in kinds, kinds
        assert "action" in kinds, kinds
        assert "action_result" in kinds, kinds
        assert len(executed) == 1 and executed[0]["action"] == "launch", executed
        assert executed[0]["args"]["app"] == "notepad", executed
        # the loop must have stopped on its own (repeated-action breaker)
        stops = [e for e in evs if e.kind == "note" and "repeated action" in str(e.data.get("why", ""))]
        assert stops, "loop did not break on repeated action"
        print("  user directive -> dialogue reply + real execution (repetition breaker): OK")
    finally:
        orch.stop()


if __name__ == "__main__":
    print("running user-action chain tests...")
    main()
    print("ALL PASSED")