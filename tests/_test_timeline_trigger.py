"""_test_timeline_trigger.py - smoke test for timeline.py + trigger.py.

Verifies the two core modules of Paradigm A work together:
  1. Timeline: append, recent, since, last, compaction, file persistence
  2. Trigger: priority ordering (USER > ACTION/SCREEN > HEARTBEAT), debounce, consume
"""

import sys
import time
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from timeline import Timeline, Event
from trigger import TriggerEngine, Priority, BRANCH_BY_PRIORITY


def test_timeline_basic():
    tl = Timeline()
    e1 = tl.append("screen", {"diff": 0.1, "desc": "desktop idle"})
    e2 = tl.append("user_speech", {"text": "open the browser"})
    e3 = tl.append("action", {"do": "click", "xy": [640, 465]})
    e4 = tl.append("action_result", {"ok": True})

    assert e1.seq == 0 and e2.seq == 1 and e3.seq == 2 and e4.seq == 3
    assert len(tl) == 4
    assert tl.last("action").data["do"] == "click"
    recent = tl.recent(2)
    assert [e.kind for e in recent] == ["action", "action_result"]
    assert tl.last("user_speech").data["text"] == "open the browser"
    print("  timeline basic: OK")


def test_timeline_since():
    tl = Timeline()
    t0 = time.monotonic()
    tl.append("screen", {"diff": 0.0})
    time.sleep(0.05)
    t1 = time.monotonic()
    tl.append("user_speech", {"text": "hi"})
    after = tl.since(t0, kinds={"user_speech"})
    assert len(after) == 1 and after[0].data["text"] == "hi"
    print("  timeline since: OK")


def test_timeline_compaction():
    tl = Timeline(max_events=20)
    for i in range(30):
        tl.append("note", {"i": i})
    # after compaction: 1 summary + ~10 kept = ~11 events
    assert len(tl) <= 20, f"expected <=20 after compaction, got {len(tl)}"
    assert tl.last("summary") is not None or any(e.kind == "summary" for e in tl.all())
    print(f"  timeline compaction: OK (len={len(tl)})")


def test_timeline_file():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "tl.jsonl"
        tl = Timeline(p)
        tl.append("screen", {"diff": 0.5})
        tl.append("reply", {"text": "done"})
        # reload
        tl2 = Timeline(p)
        assert len(tl2) == 2
        assert tl2.all()[0].kind == "screen"
        assert tl2.all()[1].data["text"] == "done"
        print("  timeline file persistence: OK")


def test_trigger_priority():
    tl = Timeline()
    te = TriggerEngine(tl, screen_diff_threshold=0.25, speech_min_duration=0.0, heartbeat_interval=999)

    # screen change below threshold -> no trigger
    te.note_screen(0.1)
    assert te.poll() is None

    # screen change above threshold -> SCREEN trigger (task brain; task mode must be on)
    te.set_task_active(True)
    ev = tl.append("screen", {"diff": 0.6})
    te.note_screen(0.6, ev)
    t = te.poll()
    assert t is not None and t.priority == Priority.SCREEN and t.branch == "coord"
    te.mark_consumed(t)
    assert te.poll() is None  # consumed

    print("  trigger screen priority: OK")


def test_trigger_user_preempts():
    tl = Timeline()
    te = TriggerEngine(tl, speech_min_duration=0.0, heartbeat_interval=999)

    # both a screen change AND user speech -> USER wins
    ev_screen = tl.append("screen", {"diff": 0.9})
    te.note_screen(0.9, ev_screen)
    ev_speech = tl.append("user_speech", {"text": "stop"})
    te.note_speech(True, ev_speech)

    t = te.poll()
    assert t is not None and t.priority == Priority.USER and t.branch == "chat1"
    te.mark_consumed(t)
    # after user consumed, screen trigger should still be pending (task mode on)
    te.set_task_active(True)
    t2 = te.poll()
    assert t2 is not None and t2.priority == Priority.SCREEN
    print("  trigger user preempts: OK")


def test_trigger_action_fail():
    tl = Timeline()
    te = TriggerEngine(tl, action_fail_grace=5.0, heartbeat_interval=999)
    ev = tl.append("action_result", {"ok": False, "why": "click missed"})
    te.note_action_result(ev)
    t = te.poll()
    assert t is not None and t.priority == Priority.ACTION and t.branch == "worker1"
    print("  trigger action fail: OK")


def test_trigger_heartbeat():
    tl = Timeline()
    te = TriggerEngine(tl, heartbeat_interval=0.05)
    te.set_task_active(True)  # heartbeat only patrols while a task is active
    time.sleep(0.06)
    t = te.poll()
    assert t is not None and t.priority == Priority.HEARTBEAT and t.branch == "coord"
    te.mark_consumed(t)
    assert te.poll() is None  # heartbeat consumed, won't fire again immediately
    print("  trigger heartbeat: OK")


def test_trigger_voice_no_cancel():
    """A voice segment (no_cancel=True) is marked non-preempting; typed text is not."""
    tl = Timeline()
    te = TriggerEngine(tl, speech_min_duration=0.0, heartbeat_interval=999)

    ev = tl.append("user_speech", {"text": "前半句", "source": "voice"})
    te.note_speech(True, ev, immediate=True, no_cancel=True)
    t = te.poll()
    assert t is not None and t.no_cancel is True, t
    te.mark_consumed(t)

    ev2 = tl.append("user_speech", {"text": "整句打字", "source": "console"})
    te.note_speech(True, ev2, immediate=True)
    t2 = te.poll()
    assert t2 is not None and t2.no_cancel is False, t2
    print("  trigger voice no_cancel flag: OK")


if __name__ == "__main__":
    print("running timeline + trigger smoke tests...")
    test_timeline_basic()
    test_timeline_since()
    test_timeline_compaction()
    test_timeline_file()
    test_trigger_priority()
    test_trigger_user_preempts()
    test_trigger_action_fail()
    test_trigger_heartbeat()
    test_trigger_voice_no_cancel()
    print("ALL PASSED")