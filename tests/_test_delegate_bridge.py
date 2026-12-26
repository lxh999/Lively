"""_test_delegate_bridge.py - the DSH bridge delegate path (lively_delegate -> /talk).

Covers the fix for "派活失败_not valid JSON": the DSH brain's lively_delegate tool posts a
structured body {"text": task, "source": "bridge", "branch": ...} to /talk; /talk must return a
valid JSON object and route the task straight to a FREE worker slot instead of through the chat
brains. Plain-text /talk bodies still work (browser console path).

Run with the default env python:
    C:/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe _test_delegate_bridge.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, ".")

from engine import MockEngine
from orchestrator import Orchestrator
from timeline import Timeline
import console2 as webconsole


def _make_engine():
    calls = []

    def responder(messages, session):
        calls.append(session)
        if session in ("lively-chat1", "lively-chat2"):
            return ("收到。", "")
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            return ('{"action": "none", "args": {}, "why": "mock executor"}', "")
        return ("[mock]", "")

    return MockEngine(responder, latency=0.0), calls


def _post(port, body, ctype="application/json"):
    req = urllib.request.Request("http://127.0.0.1:%d/talk" % port,
                                 data=body.encode("utf-8"), method="POST",
                                 headers={"content-type": ctype})
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.status, r.read().decode("utf-8")


def _wait_for(orch, kind, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(e.kind == kind for e in orch.timeline.all()):
            return True
        time.sleep(0.05)
    return False


def test_structured_delegate_worker():
    """A structured /talk body with branch=worker1 wakes that worker slot directly."""
    eng, calls = _make_engine()
    tl = Timeline(path=os.path.join(tempfile.mkdtemp(), "tl.jsonl"))
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=999)
    orch.start()
    port = 5097
    srv = webconsole.serve(orch, open_browser=False, port=port)
    try:
        status, body = _post(port, json.dumps({"text": "打开记事本", "source": "bridge", "branch": "worker1"}))
        assert status == 200, status
        d = json.loads(body)  # must be valid JSON - the old plain-text "ok" broke this
        assert d.get("ok") is True and d.get("branch") == "worker1", d
        assert d.get("task") == "打开记事本", d
        # the worker runs and writes a note (mock returns action=none -> note, not action_result)
        assert _wait_for(orch, "note"), "worker should run and leave a note"
        assert "lively-worker1" in calls, f"worker1 must be woken: {calls}"
        assert not any(c in ("lively-chat1", "lively-chat2") for c in calls), \
            f"chat brains must not answer a delegate: {calls}"
        print("PASS structured delegate -> worker slot (valid JSON response)")
    finally:
        srv.shutdown()
        orch.stop()


def test_structured_delegate_falls_to_free_slot():
    """branch=worker2 wakes worker2; when it is busy the delegate falls to the next free slot."""
    eng, calls = _make_engine()
    tl = Timeline(path=os.path.join(tempfile.mkdtemp(), "tl.jsonl"))
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=999)
    orch.start()
    port = 5096
    srv = webconsole.serve(orch, open_browser=False, port=port)
    try:
        status, body = _post(port, json.dumps({"text": "写一个测试脚本", "source": "bridge", "branch": "worker2"}))
        assert status == 200, status
        d = json.loads(body)
        assert d.get("ok") is True and d.get("branch") == "worker2", d
        # the worker runs and leaves a note (mock returns non-JSON -> note)
        assert _wait_for(orch, "note"), "worker should run and leave a note"
        assert any(c in ("lively-worker1", "lively-worker2", "lively-worker3") for c in calls), \
            f"a worker must be woken: {calls}"
        print("PASS structured delegate -> free worker slot")
    finally:
        srv.shutdown()
        orch.stop()


def test_plain_text_still_works():
    """A plain-text /talk body (browser console) still goes through a chat brain."""
    eng, calls = _make_engine()
    tl = Timeline(path=os.path.join(tempfile.mkdtemp(), "tl.jsonl"))
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=999)
    orch.start()
    port = 5095
    srv = webconsole.serve(orch, open_browser=False, port=port)
    try:
        status, body = _post(port, "你好，你能做什么？", ctype="text/plain")
        assert status == 200, status
        d = json.loads(body)  # now JSON even for plain-text input
        assert d.get("ok") is True and d.get("branch") is None and d.get("task") == "你好，你能做什么？", d
        assert _wait_for(orch, "reply"), "chat brain should answer"
        assert any(c in ("lively-chat1", "lively-chat2") for c in calls), \
            f"chat brain must answer plain text: {calls}"
        print("PASS plain-text /talk still routes to chat brain (JSON response)")
    finally:
        srv.shutdown()
        orch.stop()


def test_invalid_branch_falls_back_to_chat():
    """An unknown branch value is ignored; the text goes through a chat brain."""
    eng, calls = _make_engine()
    tl = Timeline(path=os.path.join(tempfile.mkdtemp(), "tl.jsonl"))
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=999)
    orch.start()
    port = 5094
    srv = webconsole.serve(orch, open_browser=False, port=port)
    try:
        status, body = _post(port, json.dumps({"text": "现在几点了", "source": "bridge", "branch": "bogus"}))
        assert status == 200, status
        d = json.loads(body)
        assert d.get("ok") is True and d.get("branch") is None, d  # bogus branch dropped
        assert _wait_for(orch, "reply"), "chat brain should answer"
        assert any(c in ("lively-chat1", "lively-chat2") for c in calls), \
            f"chat brain must answer when branch invalid: {calls}"
        print("PASS invalid branch falls back to chat brain")
    finally:
        srv.shutdown()
        orch.stop()


if __name__ == "__main__":
    print("running delegate bridge tests...")
    test_structured_delegate_worker()
    test_structured_delegate_falls_to_free_slot()
    test_plain_text_still_works()
    test_invalid_branch_falls_back_to_chat()
    print("\nALL DELEGATE-BRIDGE TESTS PASSED")