"""_test_perception.py - test the perception layer's diff detection and orchestrator wiring.

dxcam needs a real screen, so we test the logic that doesn't: diff computation,
the ring buffer, and the wire_perception glue (frame -> timeline event -> trigger).
"""

import sys
import time
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from perception import ScreenPerception, wire_perception, DIFF_THRESHOLD
from timeline import Timeline
from orchestrator import Orchestrator
from engine import MockEngine


def test_diff_detection():
    """_diff should return ~0 for identical frames and >threshold for changed ones."""
    p = ScreenPerception(target_fps=30)
    # first frame: nothing to compare -> 0.0
    img1 = np.zeros((64, 64, 3), dtype=np.uint8)
    assert p._diff(img1) == 0.0
    # identical frame -> ~0
    assert p._diff(img1) < 0.001
    # changed frame -> above threshold
    img2 = np.full((64, 64, 3), 200, dtype=np.uint8)
    d = p._diff(img2)
    assert d > DIFF_THRESHOLD, f"expected diff > {DIFF_THRESHOLD}, got {d}"
    print(f"  diff detection: OK (changed diff={d:.3f})")


def test_ring_buffer():
    """latest() returns the most recent frame."""
    p = ScreenPerception(target_fps=30, ring_size=4)
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    with p._lock:
        p._ring.append((img, 0.5, 1.0))
        p._ring.append((img, 0.6, 2.0))
    latest = p.latest()
    assert latest is not None
    _, diff, ts = latest
    assert diff == 0.6 and ts == 2.0
    print("  ring buffer: OK")


def test_wire_perception():
    """wire_perception connects frames to the orchestrator's timeline + trigger."""
    orch = Orchestrator(MockEngine(), heartbeat_interval=999)
    p = ScreenPerception(target_fps=30)
    wire_perception(orch, p)
    # simulate a frame callback
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    p._on_frame(img, 0.5, time.monotonic())
    # the timeline should have a screen event
    events = orch.timeline.all()
    assert any(e.kind == "screen" for e in events), "no screen event appended"
    screen_ev = next(e for e in events if e.kind == "screen")
    assert screen_ev.data["diff"] == 0.5
    print("  wire_perception -> timeline: OK")


def test_significant_change_wakes_thinking():
    """A frame above threshold should eventually wake the coord brain (task mode on)."""
    def responder(messages, session):
        if session == "lively-coord":
            return '{"thought": "something changed", "advice": ""}', ""
        return "ok", ""

    orch = Orchestrator(MockEngine(responder=responder), heartbeat_interval=999)
    orch.start()  # <-- the main loop must run for triggers to be polled
    orch.set_task_active(True, name="测试任务")
    p = ScreenPerception(target_fps=30, diff_threshold=0.02)
    wire_perception(orch, p)
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    # first frame: diff 0 (no prev) -> not significant
    p._on_frame(img, 0.0, time.monotonic())
    # second frame: significant diff -> should trigger thinking
    p._on_frame(img, 0.5, time.monotonic())
    # wait for the trigger loop to pick it up and the coord brain to run
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if any(e.kind == "thought" for e in orch.timeline.all()):
            break
        time.sleep(0.05)
    orch.stop()
    assert any(e.kind == "thought" for e in orch.timeline.all()), "coord brain never woke"
    print("  significant change -> coord brain thinks: OK")


if __name__ == "__main__":
    print("running perception tests...")
    test_diff_detection()
    test_ring_buffer()
    test_wire_perception()
    test_significant_change_wakes_thinking()
    print("ALL PASSED")