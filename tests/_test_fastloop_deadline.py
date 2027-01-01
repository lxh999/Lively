"""_test_fastloop_deadline.py — 快环决策看门狗单测。

模拟同卡 35B 大脑每隔 10 轮抢一次卡：本地 stub 引擎对第 10/20/30… 个请求先 sleep 1.2s 再回。
断言：① 有 deadline_ms 时，单轮总耗时被压在 deadline 附近（不再出现 1.2s 的整轮）；
     ② 超时轮计入 timeouts / cycles，且不落板（不执行旧动作）；
     ③ 正常轮照常执行并计 ops。
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import executor_desktop as ed  # noqa: E402
import fast_loop  # noqa: E402

BOARD_CALLS = []
_orig_board_batch = ed.board_batch

STATE = {"req": 0, "stall": 1.2, "every": 10}
LOCK = threading.Lock()


def _fake_board_batch(acts, verify=False):
    BOARD_CALLS.append(acts)
    return {"ok": True, "results": []}


class _H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "stub-4b"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n:
            self.rfile.read(n)
        with LOCK:
            STATE["req"] += 1
            idx = STATE["req"]
        if idx % STATE["every"] == 0:
            time.sleep(STATE["stall"])   # 模拟 35B 抢卡：整轮被卡 1.2s
        payload = ("data: " + json.dumps({"choices": [{"delta": {"content": "C 0.5 0.5"}}]}) + "\n\n"
                   + "data: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(payload)
            self.wfile.flush()
        except Exception:
            pass


class _Vision:
    def jpeg_bytes(self, quality=78, max_side=640):
        return b"\xff\xd8\xff\xd9", (640, 360), 5


class _Perception:
    def ring(self):
        return []


class DummyApp:
    perception = _Perception()
    vision = _Vision()
    tl = None


def _wait_for(pred, timeout=6.0, step=0.02):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(step)
    return pred()


def main() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    ed.board_batch = _fake_board_batch
    orig_holds = fast_loop._tft_driver_holds_mouse
    fast_loop._tft_driver_holds_mouse = lambda: False
    try:
        # ---- A. 无看门狗：整轮会出现 ~1.2s 尖刺 ----
        STATE["req"] = 0
        fl = fast_loop.FastLoop(DummyApp(), basalt_url=url)
        fl.cfg["basalt_url"] = url
        fl._url = url
        st = fl.start(goal="测试", dry_run=False, interval_ms=50, deadline_ms=0,
                      keep_alive=True, max_tokens=16, basalt_url=url)
        assert st.get("ok"), st
        assert _wait_for(lambda: fl.cycles >= 12, timeout=15.0), fl.status()
        fl.stop()
        no_dl = [h["total_ms"] for h in fl.hist]
        assert max(no_dl) > 1000, f"无看门狗应能复现 1.2s 尖刺: {no_dl}"
        print("A. deadline_ms=0 -> 复现 1.2s 尖刺 ok (max=%.0fms, cycles=%d)" % (max(no_dl), fl.cycles))

        # ---- B. deadline_ms=300：尖刺被截断、超时轮不落板 ----
        BOARD_CALLS.clear()
        STATE["req"] = 0
        fl2 = fast_loop.FastLoop(DummyApp(), basalt_url=url)
        st = fl2.start(goal="测试", dry_run=False, interval_ms=50, deadline_ms=300,
                       keep_alive=True, max_tokens=16, basalt_url=url)
        assert st.get("ok"), st
        assert _wait_for(lambda: fl2.cycles >= 22, timeout=10.0), fl2.status()
        fl2.stop()
        s = fl2.status()
        tots = [h["total_ms"] for h in fl2.hist]
        assert s["timeouts"] >= 1, f"应有超时轮: {s}"
        assert max(tots) < 800, f"看门狗后不应再出现 1.2s 整轮: {tots}"
        assert s["cycles"] == len(fl2.hist), (s["cycles"], len(fl2.hist))
        # 超时轮（timeout=True）不落板，正常轮落板
        to_n = sum(1 for h in fl2.hist if h.get("timeout"))
        assert to_n == s["timeouts"], (to_n, s["timeouts"])
        assert len(BOARD_CALLS) <= s["cycles"] - to_n, (len(BOARD_CALLS), s["cycles"], to_n)
        assert s["ops_total"] > 0 and len(BOARD_CALLS) > 0, s
        cpm = s["cycles_per_min"]
        print("B. deadline_ms=300 -> timeouts=%d cycles=%d max=%.0fms ops=%d cycles_per_min=%.0f" % (
            s["timeouts"], s["cycles"], max(tots), s["ops_total"], cpm))
        assert cpm >= 300, f"端到端吞吐应 >= 300 轮/分: {cpm}"
        print("ALL FASTLOOP DEADLINE TESTS PASSED")
    finally:
        fast_loop._tft_driver_holds_mouse = orig_holds
        ed.board_batch = _orig_board_batch
        srv.shutdown()


if __name__ == "__main__":
    main()