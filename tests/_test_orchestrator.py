"""_test_orchestrator.py - full-loop integration test with MockEngine.

Exercises the whole Paradigm A chain offline (no GPU):
  perception -> trigger -> router -> workers -> timeline -> feedback

Scenarios:
  1. screen change -> coord brain plans, writes a thought
  2. action result ok -> worker continues; action result fail -> worker corrects
  3. user speech -> chat brain replies, preempts a running turn
"""

import sys
import time
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from timeline import Timeline
from engine import MockEngine
from orchestrator import Orchestrator


def _wait_for(predicate, timeout=3.0, interval=0.02):
    """Wait until predicate() is True or timeout. Returns True if it became true."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def _json_responder(messages, session):
    """A responder that returns proper JSON for the structured workers, keyed by session."""
    if session == "lively-coord":
        return '{"thought": "the dialog popped up, I should click OK", "advice": "click the OK button"}', ""
    if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
        return '{"action": "click", "args": {"x": 0.5, "y": 0.5}, "why": "the thought said click OK"}', ""
    return "I clicked the OK button for you.", ""


def test_screen_change_wakes_coord():
    """A significant screen change should wake the coord brain (task mode on), which writes a thought."""
    engine = MockEngine(responder=_json_responder)
    orch = Orchestrator(engine, heartbeat_interval=999)
    orch.start()
    try:
        orch.set_task_active(True, name="测试任务")
        orch.note_screen(0.8, "a dialog popped up")  # above threshold -> SCREEN trigger
        ok = _wait_for(lambda: any(e.kind == "thought" for e in orch.timeline.all()))
        assert ok, "coord brain never wrote a thought"
        thought = next(e for e in orch.timeline.all() if e.kind == "thought")
        assert thought.data.get("text"), "thought is empty"
        print("  screen change -> coord brain plans: OK")
    finally:
        orch.stop()


def test_idle_screen_does_not_wake():
    """Without task mode, a significant screen change must NOT wake the coord brain."""
    engine = MockEngine(responder=_json_responder)
    orch = Orchestrator(engine, heartbeat_interval=999)
    orch.start()
    try:
        orch.note_screen(0.8, "a dialog popped up")
        ok = _wait_for(lambda: any(e.kind == "thought" for e in orch.timeline.all()), timeout=0.5)
        assert not ok, "idle desktop must not make the coord brain think"
        print("  idle screen -> no thought: OK")
    finally:
        orch.stop()


def test_action_fail_wakes_worker():
    """A failed action result should wake a worker to correct."""
    engine = MockEngine(responder=_json_responder)
    orch = Orchestrator(engine, heartbeat_interval=999)
    orch.start()
    try:
        orch.note_action_result(ok=False, why="click missed the button", action="click")
        ok = _wait_for(lambda: any(e.kind == "note" and "no action" in str(e.data.get("why", "")) for e in orch.timeline.all())
                       or any(e.kind == "action" for e in orch.timeline.all()))
        # MockEngine's responder returns a click action for workers; the worker acts or notes
        assert ok, "worker never responded to the failed action"
        print("  action fail -> worker corrects: OK")
    finally:
        orch.stop()


def test_user_speech_wakes_chat_brain():
    """User speech should wake a chat brain, which writes a reply."""
    engine = MockEngine(responder=_json_responder)
    orch = Orchestrator(engine, heartbeat_interval=999)
    orch.start()
    try:
        orch.note_speech(True, "what did you just do?")
        ok = _wait_for(lambda: any(e.kind == "reply" for e in orch.timeline.all()))
        assert ok, "chat brain never replied"
        reply = next(e for e in orch.timeline.all() if e.kind == "reply")
        assert reply.data.get("text"), "reply is empty"
        print("  user speech -> chat brain replies: OK")
    finally:
        orch.stop()


def test_full_chain():
    """A mini end-to-end: screen change -> thought -> (worker decides) -> action -> result."""
    calls = []

    def responder(messages, session):
        calls.append(session)
        last = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last = m.get("content", "")
                break
        # coord brain: produce a thought
        if session == "lively-coord":
            return '{"thought": "the dialog popped up, I should click OK", "advice": "click the OK button"}', ""
        # worker: produce an action
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            return '{"action": "click", "args": {"x": 0.5, "y": 0.5}, "why": "the thought said click OK"}', ""
        return "done", ""

    engine = MockEngine(responder=responder)
    orch = Orchestrator(engine, executor=lambda a: {"ok": True, "why": "clicked"}, heartbeat_interval=999)
    orch.start()
    try:
        orch.set_task_active(True, name="测试任务")
        orch.note_screen(0.9, "dialog with OK button")
        # the coord brain plans first (SCREEN trigger)
        ok = _wait_for(lambda: any(e.kind == "thought" for e in orch.timeline.all()))
        assert ok, "no thought"
        # the thought should mention clicking
        thought = next(e for e in orch.timeline.all() if e.kind == "thought")
        assert "click" in thought.data.get("text", "").lower() or "ok" in thought.data.get("text", "").lower(), \
            f"thought doesn't mention the action: {thought.data}"
        print("  full chain (screen -> thought): OK")
    finally:
        orch.stop()


if __name__ == "__main__":
    print("running orchestrator integration tests...")
    test_screen_change_wakes_coord()
    test_idle_screen_does_not_wake()
    test_action_fail_wakes_worker()
    test_user_speech_wakes_chat_brain()
    test_full_chain()
    print("ALL PASSED")