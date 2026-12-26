"""_test_dialogue_console.py - verify /talk -> USER trigger -> dialogue worker -> reply with reasoning."""

from __future__ import annotations

import json
import sys
import time
import urllib.request

sys.path.insert(0, ".")

from engine import MockEngine
from orchestrator import Orchestrator
from timeline import Timeline
import console2 as webconsole


def responder(messages, session):
    if session in ("lively-chat1", "lively-chat2"):
        return "收到，我马上处理。", "用户打招呼，先确认再行动"
    return "ok", ""


def main():
    engine = MockEngine(responder=responder)
    # an isolated timeline: the default Timeline() would load the real timeline.jsonl
    # from the working directory, polluting the assertions with live events.
    import tempfile, os
    tl = Timeline(path=os.path.join(tempfile.mkdtemp(), "test_tl.jsonl"))
    orch = Orchestrator(engine, timeline=tl, heartbeat_interval=999)
    orch.start()
    # an isolated port: a running Lively instance owns :5003 and would answer our
    # requests with its live timeline instead of this test's.
    port = 5099
    srv = webconsole.serve(orch, open_browser=False, port=port)
    try:
        # POST /talk
        req = urllib.request.Request("http://127.0.0.1:%d/talk" % port,
                                     data="你好，你能做什么？".encode("utf-8"), method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200
        # wait for the chat brain to answer
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if any(e.kind == "reply" for e in orch.timeline.all()):
                break
            time.sleep(0.05)
        with urllib.request.urlopen("http://127.0.0.1:%d/events" % port, timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        kinds = {e["kind"]: e["data"] for e in data["events"]}
        assert "user_speech" in kinds and kinds["user_speech"]["text"] == "你好，你能做什么？", kinds
        assert "reply" in kinds and kinds["reply"]["text"] == "收到，我马上处理。", kinds
        assert kinds["reply"].get("reasoning") == "用户打招呼，先确认再行动", kinds
        print("  /talk -> USER -> chat brain -> reply+reasoning: OK")
        # check page renders
        with urllib.request.urlopen("http://127.0.0.1:%d/" % port, timeout=5) as r:
            html = r.read().decode("utf-8")
        assert "Lively 对话控制台" in html and "/talk" in html
        render_chat = html.split("function renderChat", 1)[1].split("function renderTimeline", 1)[0]
        assert "user_speech" in render_chat and "reply" in render_chat
        for excluded in ("e.kind === 'thought'", "e.kind === 'action'", "e.kind === 'action_result'"):
            assert excluded not in render_chat, excluded
        print("  chat pane keeps only user_speech + reply: OK")
        # Patrol thoughts must never push the conversation out of the event snapshot
        for _ in range(320):
            orch.timeline.append("thought", {"text": "idle patrol", "reasoning": "no change"})
        with urllib.request.urlopen("http://127.0.0.1:%d/events" % port, timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        texts = [e["data"].get("text") for e in data["events"] if e["kind"] in ("user_speech", "reply")]
        assert "你好，你能做什么？" in texts and "收到，我马上处理。" in texts, texts
        print("  dialogue survives patrol flood: OK")
    finally:
        srv.shutdown()
        orch.stop()


if __name__ == "__main__":
    print("running dialogue console tests...")
    main()
    print("ALL PASSED")
