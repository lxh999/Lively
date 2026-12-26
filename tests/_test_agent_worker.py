"""_test_agent_worker.py - the WORKER's tool loop: real work through the local tool layer.

Deterministic checks (no GPU): a worker wakes on real-work directives, runs its tool loop
(write_file / run_cmd), records agent_step / agent_result on the shared timeline, breaks on
repeated calls, and stays silent on GUI directives (those go to the desktop action table).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

from engine import MockEngine
from orchestrator import Orchestrator
from timeline import Timeline


def _wait_for(tl: Timeline, pred, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred(tl):
            return True
        time.sleep(0.02)
    return False


def test_agent_writes_file_then_done() -> None:
    """A real-work directive wakes a worker; the loop writes a file and reports done."""
    tmp = Path(os.environ.get("TEMP", "/tmp")) / "_lively_agent_test.txt"
    if tmp.exists():
        tmp.unlink()
    state = {"n": 0}

    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            return "好的，马上处理。", ""
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            state["n"] += 1
            if state["n"] == 1:
                return ('{"tool": "write_file", "args": {"path": "%s", "content": "hello agent"}, '
                        '"why": "write the file"}' % str(tmp).replace("\\", "\\\\")), ""
            return '{"tool": "done", "args": {}, "why": "file written"}', ""
        return "ok", ""

    orch = Orchestrator(MockEngine(responder=responder), heartbeat_interval=999)
    orch.start()
    try:
        orch.note_text("帮我写一个测试文件保存到临时目录")
        assert _wait_for(orch.timeline, lambda tl: any(
            e.kind == "note" and "task done" in str(e.data.get("why", "")) for e in tl.all())), "done note never appeared"
        evs = orch.timeline.all()
        steps = [e for e in evs if e.kind == "agent_step"]
        results = [e for e in evs if e.kind == "agent_result"]
        assert len(steps) == 1 and steps[0].data["tool"] == "write_file", steps
        assert len(results) == 1 and results[0].data["ok"] is True, results
        assert tmp.exists() and tmp.read_text(encoding="utf-8") == "hello agent", "file not written"
        tmp.unlink()
        print("  worker writes a file and reports done: OK")
    finally:
        orch.stop()


def test_agent_runs_command() -> None:
    """run_cmd executes and its output lands on the timeline as agent_result."""
    state = {"n": 0}

    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            return "好的。", ""
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            state["n"] += 1
            if state["n"] == 1:
                return '{"tool": "run_cmd", "args": {"command": "echo agent_ok"}, "why": "run echo"}', ""
            return '{"tool": "done", "args": {}, "why": "command ran"}', ""
        return "ok", ""

    orch = Orchestrator(MockEngine(responder=responder), heartbeat_interval=999)
    orch.start()
    try:
        orch.note_text("运行一下echo命令看看输出")
        assert _wait_for(orch.timeline, lambda tl: any(
            e.kind == "note" and "task done" in str(e.data.get("why", "")) for e in tl.all())), "done never appeared"
        results = [e for e in orch.timeline.all() if e.kind == "agent_result"]
        assert results and results[0].data["tool"] == "run_cmd", results
        assert "agent_ok" in str(results[0].data.get("output", "")), results[0].data
        print("  worker runs a command and sees its output: OK")
    finally:
        orch.stop()


def test_agent_repeated_call_breaks_loop() -> None:
    """An identical (tool, args) call twice stops the loop instead of spinning."""

    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            return "好的。", ""
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            return '{"tool": "list_dir", "args": {"path": "."}, "why": "again"}', ""
        return "ok", ""

    orch = Orchestrator(MockEngine(responder=responder), heartbeat_interval=999)
    orch.start()
    try:
        orch.note_text("帮我搜索文件找一下配置")  # "搜索文件" -> agent intent, not fast-path
        assert _wait_for(orch.timeline, lambda tl: any(
            e.kind == "note" and "repeated tool call" in str(e.data.get("why", "")) for e in tl.all())), "loop not broken"
        steps = [e for e in orch.timeline.all() if e.kind == "agent_step"]
        assert len(steps) == 1, steps  # second identical call never ran
        print("  repeated tool call breaks the loop: OK")
    finally:
        orch.stop()


def test_gui_directive_does_not_wake_tool_loop() -> None:
    """A desktop-GUI directive wakes a worker's action table, never its tool loop."""
    called = {"tool": 0, "action": 0}

    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            return "好的。", ""
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            called["action"] += 1
            return '{"action": "done", "args": {}, "why": "x"}', ""
        return "ok", ""

    orch = Orchestrator(MockEngine(responder=responder), executor=lambda a: {"ok": True, "why": "ok"},
                        heartbeat_interval=999)
    orch.start()
    try:
        orch.note_text("打开控制面板")
        time.sleep(0.6)
        assert called["tool"] == 0, called  # tool loop never woke for a GUI directive
        assert called["action"] == 1, called
        print("  GUI directive -> worker action table only, tool loop untouched: OK")
    finally:
        orch.stop()


if __name__ == "__main__":
    print("running worker tool-loop tests...")
    test_agent_writes_file_then_done()
    test_agent_runs_command()
    test_agent_repeated_call_breaks_loop()
    test_gui_directive_does_not_wake_tool_loop()
    print("ALL PASSED")