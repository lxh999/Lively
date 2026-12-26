"""_test_fastpath.py - rule fast path handles common commands with zero model calls."""

from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

import fastpath
from engine import MockEngine
from orchestrator import Orchestrator


def main() -> None:
    assert fastpath.match("喂喂")["kind"] == "reply"
    assert fastpath.match("你好")["kind"] == "reply"
    p = fastpath.match("打开记事本")
    assert p and p["kind"] == "action" and p["action"] == "launch" and p["args"]["app"] == "记事本", p
    p = fastpath.match("帮我打开计算器")
    assert p and p["action"] == "launch", p
    p = fastpath.match("打开西事吧。")          # SenseVoice mishearing of 记事本
    assert p and p["kind"] == "action" and p["args"]["app"] == "记事本", p
    print("  pinyin app-name correction (西事吧 -> 记事本): OK")
    for miss in ("把记事本里那段话读出来", "打开浏览器并搜索天气", "现在几点了", "把音量调大一点"):
        assert fastpath.match(miss) is None, miss
    print("  rule matching + false-positive guards: OK")

    executed = []
    engine = MockEngine(responder=lambda m, s: ("SHOULD NOT BE CALLED", ""))

    def executor(action):
        executed.append(action)
        return {"ok": True, "why": "opened " + str(action["args"].get("app"))}

    orch = Orchestrator(engine, executor=executor, heartbeat_interval=999)
    orch.start()
    try:
        t0 = time.monotonic()
        orch.note_text("打开记事本")   # fast path: zero model calls, action within ms
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            evs = orch.timeline.all()
            if any(e.kind == "action_result" for e in evs) and any(e.kind == "reply" for e in evs):
                break
            time.sleep(0.005)
        dt_ms = (time.monotonic() - t0) * 1000
        evs = orch.timeline.all()
        kinds = {e.kind: e for e in evs}
        assert "action_result" in kinds and kinds["action_result"].data["ok"] is True
        assert kinds["reply"].data["text"] == "好的，已打开记事本。"
        assert kinds["reply"].data.get("fastpath") is True
        assert len(executed) == 1 and executed[0]["action"] == "launch"
        assert engine.calls == [], "fast path must not call the model: %r" % (engine.calls,)
        print("  fast path end-to-end without model: %.0fms (incl. 20ms poll)" % dt_ms)
    finally:
        orch.stop()


if __name__ == "__main__":
    print("running fastpath tests...")
    main()
    print("ALL PASSED")
