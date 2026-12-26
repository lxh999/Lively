"""_test_queued_executor.py - the independent incremental-command channel (spec item 5).

QueuedExecutor decouples the worker's dispatch from action execution:
  - __call__ enqueues and returns a future immediately (the worker keeps generating/deciding);
  - a background thread drains the queue and runs each command on the inner executor;
  - results arrive via future.result() / poll() and land on the timeline as action_result;
  - the frame-stale guard runs on the DISPATCHING thread, so a stale command never enters the queue.
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

from executor_desktop import QueuedExecutor, DesktopExecutor


class FakeInner:
    """A minimal inner executor: records commands, optionally sleeps to simulate a slow action."""

    max_frame_age_s = 2.0

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.calls = []

    def __call__(self, action: dict) -> dict:
        self.calls.append(action)
        if self.delay:
            time.sleep(self.delay)
        return {"ok": True, "why": "fake", "action": action.get("action")}


def test_dispatch_returns_before_execution():
    """__call__ returns immediately; the action runs on the background thread afterwards."""
    inner = FakeInner(delay=0.3)
    ex = QueuedExecutor(inner)
    t0 = time.monotonic()
    fut = ex({"action": "click", "args": {"x": 1, "y": 2}})
    dispatch_ms = (time.monotonic() - t0) * 1000
    assert dispatch_ms < 50, f"dispatch blocked {dispatch_ms:.0f}ms (should be ~0)"
    assert not fut.done(), "future already done before the drain thread ran it"
    assert inner.calls == [], "action ran on the dispatching thread (should be queued)"
    res = fut.result(timeout=5)
    assert res["ok"] and res["action"] == "click", res
    assert len(inner.calls) == 1, inner.calls
    print(f"PASS dispatch returns immediately ({dispatch_ms:.1f}ms), action ran on background thread")


def test_multiple_commands_sequential():
    """Several commands enqueue and drain in order; each future resolves with its own result."""
    inner = FakeInner(delay=0.05)
    ex = QueuedExecutor(inner)
    futs = [ex({"action": f"cmd{i}", "args": {}}) for i in range(5)]
    results = [f.result(timeout=5) for f in futs]
    assert all(r["ok"] for r in results), results
    assert [c["action"] for c in inner.calls] == [f"cmd{i}" for i in range(5)], inner.calls
    print("PASS multiple commands drain in order")


def test_stale_command_never_enters_queue():
    """A stale frame is dropped on the dispatching thread; the inner executor never sees it."""
    inner = FakeInner()
    ex = QueuedExecutor(inner)
    old_ts = time.monotonic() - 10          # 10s old > max_frame_age_s (2s)
    fut = ex({"action": "click", "args": {"x": 1, "y": 2, "_frame_ts": old_ts}})
    assert fut.done(), "stale drop should be synchronous"
    res = fut.result(timeout=1)
    assert not res["ok"] and res.get("stale"), res
    time.sleep(0.1)                          # let the drain thread run (it should have nothing)
    assert inner.calls == [], f"stale command reached the inner executor: {inner.calls}"
    print("PASS stale command dropped on dispatch thread, never queued")


def test_fresh_command_with_frame_runs():
    """A fresh frame passes the guard and runs on the background thread."""
    inner = FakeInner()
    ex = QueuedExecutor(inner)
    fresh_ts = time.monotonic()
    fut = ex({"action": "click", "args": {"x": 3, "y": 4, "_frame_ts": fresh_ts}})
    res = fut.result(timeout=5)
    assert res["ok"], res
    assert len(inner.calls) == 1 and inner.calls[0]["args"]["x"] == 3, inner.calls
    print("PASS fresh command runs on background thread")


def test_poll_non_blocking():
    """poll() returns None while pending, the result once done."""
    inner = FakeInner(delay=0.2)
    ex = QueuedExecutor(inner)
    fut = ex({"action": "click", "args": {}})
    assert fut.poll() is None, "poll returned before the action finished"
    res = fut.result(timeout=5)
    assert fut.poll() == res, "poll after result should match result()"
    print("PASS poll: None while pending, result when done")


def main():
    test_dispatch_returns_before_execution()
    test_multiple_commands_sequential()
    test_stale_command_never_enters_queue()
    test_fresh_command_with_frame_runs()
    test_poll_non_blocking()
    print("ALL QUEUED-EXECUTOR TESTS PASS")


if __name__ == "__main__":
    main()