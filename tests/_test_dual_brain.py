"""_test_dual_brain.py - the three-brain / three-worker design.

Covers the user's scenario: "you go play TFT" -> the coord brain keeps thinking about the
game and issuing directives to the workers, while the chat brains answer the user in
parallel. A user utterance never cancels the coord brain's thinking. Voice segments rotate
between chat1/chat2 so a long speech split by endpointing lands half on one and half on the
other, and a voice segment never cancels an in-flight answer.

Run with the default env python:
    C:/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe _test_dual_brain.py
"""

from __future__ import annotations

import time

from engine import MockEngine
from timeline import Timeline
from orchestrator import Orchestrator
from trigger import Trigger, Priority, CHAT_BRANCHES, WORKER_BRANCHES


def _make_engine():
    calls = []

    def responder(messages, session):
        calls.append(session)
        if session in ("lively-chat1", "lively-chat2"):
            return ("好，我去玩云顶了。", "")
        if session == "lively-coord":
            return ('{"thought": "对局进行中", "advice": "刷新商店找核心牌"}', "")
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            return ('{"action": "none", "args": {}, "why": "mock executor"}', "")
        return ("[mock]", "")

    return MockEngine(responder, latency=0.02), calls


def test_branches_registered():
    eng, _ = _make_engine()
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=0.3)
    branches = orch.router.branches
    assert set(branches.keys()) == {"chat1", "chat2", "coord",
                                    "worker1", "worker2", "worker3"}, branches.keys()
    print("PASS branches registered: chat1/chat2/coord/worker1/worker2/worker3")


def test_task_gate_idle():
    """Without a task, SCREEN / HEARTBEAT must NOT wake the coord brain."""
    eng, calls = _make_engine()
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=0.2)
    orch.start()
    time.sleep(0.15)
    orch.note_screen(0.9, "screen changed")   # significant change, but no task
    time.sleep(0.5)
    thoughts = [e for e in tl.all() if e.kind == "thought"]
    assert not thoughts, f"idle desktop must not make the coord brain think: {thoughts}"
    orch.stop()
    print("PASS idle gate: no thought without task mode")


def test_user_qa_no_task():
    """A question is answered by a chat brain only; no task mode activated."""
    eng, calls = _make_engine()
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=0.2)
    orch.start()
    time.sleep(0.15)
    orch.note_text("现在几点了")
    time.sleep(0.5)
    replies = [e for e in tl.all() if e.kind == "reply"]
    assert replies, "chat brain should answer"
    assert not orch.is_task_active()
    assert not any("coord" in c for c in calls), "coord brain must not run for a question"
    orch.stop()
    print("PASS Q&A: chat brain answers, no task mode")


def test_task_activation_and_overseer():
    """"你去玩云顶" activates task mode; the coord brain then thinks on screen changes and its advice wakes a worker."""
    eng, calls = _make_engine()
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=0.2)
    orch.start()
    time.sleep(0.15)
    orch.note_text("你去玩云顶")
    time.sleep(0.5)
    assert orch.is_task_active(), "task mode should be on"
    assert orch.task_name == "云顶之弈", orch.task_name
    # a question in between still goes to a chat brain
    orch.note_text("现在战况怎么样")
    time.sleep(0.5)
    assert any(e.kind == "reply" for e in tl.all()), "chat brain answers during task"
    # screen change wakes the coord brain
    orch.note_screen(0.9, "screen changed")
    time.sleep(0.6)
    thoughts = [e for e in tl.all() if e.kind == "thought"]
    assert thoughts, "coord brain should think on screen change"
    assert any(e.data.get("brain") == "coord" for e in thoughts), thoughts
    # the coord brain's advice woke a worker (the worker saw the task)
    assert any(c in ("lively-worker1", "lively-worker2", "lively-worker3") for c in calls), \
        f"advice should wake a worker: {calls}"
    # (a 'none' answer writes a note, not an action event - correct behaviour)
    orch.stop()
    print("PASS task activation + overseer loop + advice dispatch")


def test_user_does_not_cancel_coord():
    """A user utterance cancels only the CHAT brains' in-flight calls; the coord brain keeps thinking."""
    eng, calls = _make_engine()
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=0.2)
    orch.start()
    time.sleep(0.15)
    orch.note_text("你去玩云顶")
    time.sleep(0.4)
    # coord brain starts thinking (screen change)
    orch.note_screen(0.9, "screen changed")
    time.sleep(0.3)
    # user interrupts mid-thought with a new question
    orch.note_text("等一下，先回答我个问题")
    time.sleep(0.5)
    # the coord brain's turn still completed (not cancelled): a thought exists
    thoughts = [e for e in tl.all() if e.kind == "thought"]
    assert thoughts, "coord brain's thinking must survive a user interrupt"
    # and a chat brain answered the new question
    replies = [e for e in tl.all() if e.kind == "reply"]
    assert replies, "chat brain answers the interrupt"
    orch.stop()
    print("PASS scoped cancel: coord brain survives user interrupt")


def test_stop_task():
    """"别盯了" stops task mode; the coord brain goes quiet again."""
    eng, calls = _make_engine()
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=0.2)
    orch.start()
    time.sleep(0.15)
    orch.note_text("你去玩云顶")
    time.sleep(0.4)
    assert orch.is_task_active()
    orch.note_text("别盯了")
    time.sleep(0.5)
    assert not orch.is_task_active(), "stop intent should deactivate task mode"
    n_before = len([e for e in tl.all() if e.kind == "thought"])
    orch.note_screen(0.9, "screen changed")
    time.sleep(0.5)
    n_after = len([e for e in tl.all() if e.kind == "thought"])
    assert n_after == n_before, f"after stop, no more coord thoughts ({n_before} -> {n_after})"
    orch.stop()
    print("PASS stop task: coord brain stands down")


def test_chat_rotation_alternates():
    """Consecutive USER utterances alternate between chat1 and chat2 (the user's rotation rule)."""
    eng, calls = _make_engine()
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=999)
    orch.start()
    try:
        seen = []
        for i in range(4):
            orch.note_text(f"第{i}句：现在几点了")
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and len(seen) <= i:
                time.sleep(0.02)
            # the reply that just landed tells us which brain answered (via the session that ran)
            seen.append(len(calls))
        # collect the chat sessions that actually ran, in order
        chat_sessions = [c for c in calls if c in ("lively-chat1", "lively-chat2")]
        assert len(chat_sessions) >= 2, f"both chat brains should have run: {chat_sessions}"
        # alternation: no two consecutive utterances on the same brain (when both are free)
        alternates = all(chat_sessions[i] != chat_sessions[i + 1]
                         for i in range(len(chat_sessions) - 1))
        assert alternates, f"chat brains must alternate per utterance: {chat_sessions}"
        print("PASS chat rotation alternates per utterance")
    finally:
        orch.stop()


def test_voice_segment_does_not_cancel():
    """A voice segment never cancels an in-flight chat answer: the first half survives."""
    eng, calls = _make_engine()
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=999)
    orch.start()
    try:
        # first half of a long sentence -> chat1 starts answering (slow engine keeps it in flight)
        orch.note_voice("帮我把这个窗口的标题改成")
        time.sleep(0.15)
        # second half arrives while the first is still being answered -> must NOT cancel it
        orch.note_voice("云顶之弈设置")
        time.sleep(0.8)
        replies = [e for e in tl.all() if e.kind == "reply"]
        assert len(replies) >= 1, f"the first half's answer must survive: {replies}"
        # both segments landed on the timeline as voice user_speech events
        voice_evs = [e for e in tl.all() if e.kind == "user_speech" and e.data.get("source") == "voice"]
        assert len(voice_evs) == 2, voice_evs
        print("PASS voice segment does not cancel the in-flight answer")
    finally:
        orch.stop()


def test_worker_slot_not_stolen():
    """A directive already running on a worker slot is never stolen by a second directive."""
    eng, calls = _make_engine()
    tl = Timeline()
    # a slow worker: the first directive keeps worker1 busy for a while
    def responder(messages, session):
        calls.append(session)
        if session in ("lively-chat1", "lively-chat2"):
            return ("好。", "")
        if session == "lively-worker1":
            time.sleep(0.4)   # slow first step keeps the slot busy
            return ('{"action": "none", "args": {}, "why": "slow"}', "")
        return ('{"action": "none", "args": {}, "why": "mock"}', "")

    orch = Orchestrator(MockEngine(responder, latency=0.0), timeline=tl, heartbeat_interval=999)
    orch.start()
    try:
        # not fast-path rules (those are handled with zero model calls), so both go to workers
        orch.note_text("帮我把窗口调大一点")   # -> worker1 (first free slot)
        time.sleep(0.1)                        # worker1 now busy with its slow step
        orch.note_text("帮我把音量调小一点")   # -> must go to worker2, NOT steal worker1
        time.sleep(0.8)
        w1_calls = [c for c in calls if c == "lively-worker1"]
        w2_calls = [c for c in calls if c == "lively-worker2"]
        assert w1_calls, f"worker1 should have run: {calls}"
        assert w2_calls, f"worker2 should have taken the second directive: {calls}"
        print("PASS worker slot not stolen: second directive went to a free slot")
    finally:
        orch.stop()


if __name__ == "__main__":
    test_branches_registered()
    test_task_gate_idle()
    test_user_qa_no_task()
    test_task_activation_and_overseer()
    test_user_does_not_cancel_coord()
    test_stop_task()
    test_chat_rotation_alternates()
    test_voice_segment_does_not_cancel()
    test_worker_slot_not_stolen()
    print("\nALL DUAL-BRAIN TESTS PASSED")