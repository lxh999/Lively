"""_test_live_cancel.py - P0 tests for the 思考全双工 engine handle (core/engine.py).

Verifies:
  1. live_start returns a mutable LiveHandle (rid/session/done/cancelled/text/segments/frames);
  2. live_post_frame returns bool (True while running, False once done/cancelled/empty);
  3. live_consume(on_delta) delivers deltas incrementally, in order, then blocks until done;
  4. cancel_live(handle) stops generation (Mock: stream ends early; real HTTP/SSE: the server sees
     the client hang up and stops emitting early) and reports finish="cancelled";
  5. cancel(scope) also covers in-flight live sessions (by session name / reply_id / branch) and
     leaves other sessions alone.

Run:
  C:/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe _test_live_cancel.py
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, ".")

from engine import MockEngine, BasaltEngine, LiveHandle


# --------------------------------------------------------------------------- 1+2+3 mock basics


def test_mock_handle_and_callbacks():
    text = "".join(f"第{i}句。" for i in range(40))       # 240 chars -> 24 pieces x 10ms
    eng = MockEngine(responder=lambda m, s: (text, "thinking"))
    h = eng.live_start([{"role": "user", "content": "hi"}], session="sessA", reply_id="r1",
                       branch="chat1")
    assert isinstance(h, LiveHandle), type(h)
    assert h.session == "sessA" and h.reply_id == "r1" and h.branch == "chat1"
    assert not h.done.is_set() and not h.cancelled.is_set()
    # dict compatibility for legacy callers
    assert h["done"] is h.done and h["frames"] is h.frames and h.get("_rec") is h._rec
    # post a frame while running -> accepted
    assert eng.live_post_frame(h, "条件更新：先做A") is True
    assert h.frames and "条件更新" in h.frames[0]["text"]
    deltas = []
    t0 = time.monotonic()
    rep = eng.live_consume(h, on_delta=deltas.append, timeout=5.0)
    dt = time.monotonic() - t0
    assert rep.finish == "stop", rep.finish
    assert deltas, "on_delta never fired"
    assert "".join(deltas) == "".join(h.text) == rep.text, "deltas out of order / lost"
    assert "条件更新：先做A" in rep.text, "frame note missing from reply"
    assert h.done.is_set() and dt < 2.0, dt
    # after done: post_frame must report failure honestly (not swallow as success)
    assert eng.live_post_frame(h, "too late") is False
    assert eng.live_post_frame(h, "") is False
    # reasoning delta callback fired
    seen_r = []
    h2 = eng.live_start([{"role": "user", "content": "hi"}], session="sessR")
    eng.live_consume(h2, on_reasoning=seen_r.append, timeout=5.0)
    assert "".join(seen_r) == "thinking", seen_r
    print("PASS mock handle + post_frame bool + incremental ordered deltas")


def test_mock_cancel_stops_generation():
    text = "x" * 2400                                 # 24 pieces x 10ms = 240ms full stream
    eng = MockEngine(responder=lambda m, s: (text, ""))
    h = eng.live_start([{"role": "user", "content": "hi"}], session="sessB", reply_id="rB")
    deadline = time.monotonic() + 1.0
    while not h.text and time.monotonic() < deadline:
        time.sleep(0.002)
    assert h.text, "stream never started"
    t_cancel = time.monotonic()
    assert eng.cancel_live(h) is True
    assert h.cancelled.is_set()
    assert h.done.wait(0.5), "cancel did not end the stream promptly"
    stop_latency = time.monotonic() - t_cancel
    rep = eng.live_consume(h, timeout=1.0)
    assert rep.finish == "cancelled", rep.finish
    assert len(rep.text) < len(text) // 2, f"generation not stopped early: {len(rep.text)}/{len(text)}"
    assert eng.live_post_frame(h, "after cancel") is False
    print(f"PASS mock cancel_live: stopped early ({len(rep.text)}/{len(text)} chars), "
          f"stream ended in {stop_latency * 1000:.1f}ms, finish=cancelled")


def test_mock_cancel_scope_covers_live():
    eng = MockEngine(responder=lambda m, s: ("y" * 1200, ""))
    h1 = eng.live_start([{"role": "user", "content": "a"}], session="lively-chat1", reply_id="r1",
                        branch="chat1")
    h2 = eng.live_start([{"role": "user", "content": "b"}], session="lively-chat2", reply_id="r2",
                        branch="chat2")
    time.sleep(0.03)
    eng.cancel("lively-chat1")                        # scoped: only chat1's live session dies
    assert h1.done.wait(0.5) and h1.cancelled.is_set()
    assert not h2.cancelled.is_set()
    rep2 = eng.live_consume(h2, timeout=3.0)
    assert rep2.finish == "stop" and len(rep2.text) == 1200, (rep2.finish, len(rep2.text))
    # scope by reply_id / branch also matches
    h3 = eng.live_start([{"role": "user", "content": "c"}], session="lively-worker1", reply_id="r3",
                        branch="worker1")
    time.sleep(0.02)
    eng.cancel("r3")
    assert h3.done.wait(0.5) and h3.cancelled.is_set()
    print("PASS cancel(scope) covers in-flight live sessions only (scoped)")


# --------------------------------------------------------------------------- 4+5 real HTTP SSE


class _SSEState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sent = 0
        self.stopped = threading.Event()
        self.frame_ok = 0
        self.frame_unknown = 0


def _make_handler(state: _SSEState):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def _body(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(n) if n else b"{}"
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {}

        def do_POST(self):
            req = self._body()
            if self.path == "/v1/live/start":
                msgs = req.get("messages") or []
                last = str((msgs[-1] or {}).get("content", "")) if msgs else ""
                short = "short" in last
                total = 3 if short else 400
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    self.wfile.write(b'data: {"type": "live_start", "request_id": "req-42", "session": "x"}\n\n')
                    self.wfile.flush()
                    for i in range(total):
                        piece = "你好呀" if short else f"tok{i} "
                        self.wfile.write(("data: " + json.dumps({"type": "event", "kind": "content",
                                                                  "text": piece}) + "\n\n").encode("utf-8"))
                        self.wfile.flush()
                        with state.lock:
                            state.sent += 1
                        time.sleep(0.02)
                    self.wfile.write(b'data: {"type": "done", "finish": "stop"}\n\n')
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    state.stopped.set()
                return
            if self.path == "/v1/live/frame":
                sess = req.get("session")
                if sess == "sess-http":
                    with state.lock:
                        state.frame_ok += 1
                    body = b'{"ok": true}'
                    self.send_response(200)
                elif sess == "sess-short":
                    with state.lock:
                        state.frame_unknown += 1
                    body = b'{"error": "not_running"}'
                    self.send_response(409)
                else:
                    body = b'{"error": "unknown"}'
                    self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()
    return H


def test_basalt_engine_sse_cancel_and_consume():
    state = _SSEState()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        eng = BasaltEngine(f"http://127.0.0.1:{port}", timeout=10.0)

        # --- incremental consume until natural done (short session = 3 tokens then done)
        hs = eng.live_start([{"role": "user", "content": "short please"}], session="sess-short",
                            reply_id="rS")
        deltas = []
        rep = eng.live_consume(hs, on_delta=deltas.append, timeout=5.0)
        assert rep.finish == "stop", rep.finish
        assert rep.text == "你好呀" * 3, rep.text
        assert deltas == ["你好呀"] * 3, deltas      # each delta delivered in order, incrementally
        assert hs.rid == "req-42", hs.rid
        # post_frame against a session the server says is finished (409) -> False (honest)
        assert eng.live_post_frame(hs, "late") is False

        # --- long session: post_frame ok=True, then cancel_live drops the SSE connection
        h = eng.live_start([{"role": "user", "content": "long answer"}], session="sess-http",
                           reply_id="rL", branch="chat1")
        deadline = time.monotonic() + 2.0
        while not h.text and time.monotonic() < deadline:
            time.sleep(0.005)
        assert h.text, "SSE stream never delivered text"
        assert eng.live_post_frame(h, "改口：先做B") is True
        assert state.frame_ok == 1, state.frame_ok
        sent_before = state.sent
        t_cancel = time.monotonic()
        assert eng.cancel_live(h) is True
        assert h.done.wait(1.0), "live handle not done after cancel_live"
        cancel_latency = time.monotonic() - t_cancel
        assert state.stopped.wait(2.0), f"server never saw the client hang up (sent={state.sent})"
        time.sleep(0.15)
        sent_after = state.sent
        assert sent_after < 400, f"server kept generating after cancel: {sent_after}"
        rep = eng.live_consume(h, timeout=1.0)
        assert rep.finish in ("cancelled", "stop"), rep.finish
        assert rep.finish == "cancelled" or h.cancelled.is_set()
        assert eng.live_post_frame(h, "after cancel") is False
        print(f"PASS BasaltEngine SSE: cancel stopped server at token {sent_after}/400 "
              f"(client done in {cancel_latency * 1000:.1f}ms, {sent_after - sent_before} more tokens in flight)")

        # --- scoped cancel() also aborts a live session
        h2 = eng.live_start([{"role": "user", "content": "long again"}], session="sess-http2",
                            reply_id="rL2", branch="chat2")
        deadline = time.monotonic() + 2.0
        while not h2.text and time.monotonic() < deadline:
            time.sleep(0.005)
        eng.cancel("rL2")
        assert h2.done.wait(1.0) and h2.cancelled.is_set()
        print("PASS BasaltEngine.cancel(scope) covers live sessions")
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> None:
    test_mock_handle_and_callbacks()
    test_mock_cancel_stops_generation()
    test_mock_cancel_scope_covers_live()
    test_basalt_engine_sse_cancel_and_consume()
    print("ALL LIVE-CANCEL TESTS PASS")


if __name__ == "__main__":
    main()
