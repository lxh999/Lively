"""_test_merged_action.py - the chat brain's confirmation + action JSON merge into one worker dispatch.

When the user gives a concrete directive, the chat brain replies with a confirmation AND appends an
action JSON. The orchestrator parses that JSON and dispatches the worker directly - the worker executes
the action verbatim (trigger.task = the JSON) without re-deriving the decision from the raw utterance.

This test verifies:
  1. the chat brain's reply carries the action JSON (parsed off the spoken text);
  2. the worker is dispatched with the action as its task;
  3. the worker executes the action (executor called once, with the right args);
  4. the spoken text has the JSON stripped (TTS never reads it aloud);
  5. a pure Q&A utterance (no action JSON) still falls back to intent routing (no worker dispatched).
"""

from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

from engine import MockEngine
from orchestrator import Orchestrator


def _run_case(utterance: str, chat_reply: str, expect_worker: bool) -> dict:
    """Run one utterance through the orchestrator; return the timeline + executed actions."""
    executed = []

    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            return chat_reply, ""
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            # the worker carries the chat brain's action verbatim; echo it back as done so the loop ends.
            return '{"action": "done", "args": {}, "why": "executed chat-brain action"}', ""
        return "ok", ""

    def executor(action):
        executed.append(action)
        return {"ok": True, "why": "executed"}

    engine = MockEngine(responder=responder)
    orch = Orchestrator(engine, executor=executor, heartbeat_interval=999)
    orch.start()
    try:
        orch.note_text(utterance)
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            evs = orch.timeline.all()
            if any(e.kind == "reply" for e in evs):
                break
            time.sleep(0.02)
        # give the worker a moment to run if one was dispatched
        time.sleep(0.5)
        return {"timeline": orch.timeline.all(), "executed": executed}
    finally:
        orch.stop()


def main() -> None:
    # case 1: concrete directive -> chat brain replies with confirmation + action JSON -> worker dispatched.
    # (use a phrasing the fast path does NOT match, so the utterance goes through the chat brain)
    r = _run_case("帮我看看任务管理器", "好的，正在为你打开任务管理器。\n{\"action\": \"launch\", \"args\": {\"app\": \"taskmgr\"}, \"why\": \"用户要求查看任务管理器\"}", expect_worker=True)
    evs = r["timeline"]
    reply = next(e for e in evs if e.kind == "reply")
    assert reply.data.get("action") == {"action": "launch", "args": {"app": "taskmgr"}, "why": "用户要求查看任务管理器"}, reply.data
    # the spoken text must have the JSON stripped (TTS never reads it aloud)
    assert "{" not in reply.data["text"] and "launch" not in reply.data["text"], reply.data["text"]
    assert reply.data["text"].strip() == "好的，正在为你打开任务管理器。", reply.data["text"]
    # the worker was dispatched and executed the action (executor called with launch/taskmgr)
    assert len(r["executed"]) == 1 and r["executed"][0]["action"] == "launch", r["executed"]
    assert r["executed"][0]["args"]["app"] == "taskmgr", r["executed"]
    print("  case 1: directive -> merged action JSON -> worker executes: OK")

    # case 2: pure Q&A -> chat brain replies without action JSON -> no worker dispatched.
    r = _run_case("现在几点了", "现在是下午三点。", expect_worker=False)
    evs = r["timeline"]
    reply = next(e for e in evs if e.kind == "reply")
    assert reply.data.get("action") is None, reply.data
    assert len(r["executed"]) == 0, r["executed"]  # no worker, no executor call
    print("  case 2: Q&A -> no action JSON -> no worker: OK")

    # case 3: directive but chat brain forgets the JSON -> falls back to intent routing (worker still dispatched).
    r = _run_case("帮我打开资源管理器", "好的，正在打开资源管理器。", expect_worker=True)
    evs = r["timeline"]
    reply = next(e for e in evs if e.kind == "reply")
    assert reply.data.get("action") is None, reply.data  # no JSON this time
    # intent routing still wakes a worker for "帮我打开资源管理器" (execution intent: 打开/资源管理器)
    assert any(e.kind == "action" for e in evs), [e.kind for e in evs]
    print("  case 3: directive without JSON -> intent-routing fallback: OK")

    print("ALL PASSED")


if __name__ == "__main__":
    print("running merged-action tests...")
    main()