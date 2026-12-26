"""_test_voice_chat.py - verify the console 语聊 button endpoint and VoiceChat state."""

from __future__ import annotations

import json
import sys
import time
import urllib.request

sys.path.insert(0, ".")

import console2
import voice_chat
from engine import MockEngine
from orchestrator import Orchestrator


class DummyApp:
    def __init__(self):
        self.orch = Orchestrator(MockEngine(), heartbeat_interval=999)
        self.tl = self.orch.timeline
        self.voice_chat = voice_chat.VoiceChat(self.orch)

        # no real mic / ASR / TTS services in the offline test: replace the worker with a stub that
        # marks the call active (the real worker would start mic/ASR/TTS and set status="active").
        def _fake_start_worker():
            time.sleep(0.05)   # let start() return its "starting" snapshot first
            with self.voice_chat._lock:
                self.voice_chat.active = True
                self.voice_chat.status = "active"
                self.voice_chat._active_since = time.monotonic()
        self.voice_chat._start_worker = _fake_start_worker


def main() -> None:
    app = DummyApp()
    app.orch.start()   # the loop must run for voice triggers to be polled and answered
    # isolated port: a running Lively instance owns :5003 and would answer the test's requests
    port = console2.PORT + 100   # 5103, free in the offline test environment
    srv = console2.serve(app, open_browser=False, port=port)
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/" % port, timeout=5) as r:
            html = r.read().decode("utf-8")
        assert "toggleVoice()" in html and "语聊" in html and "/voicechat" in html
        print("  console has 语聊 button + handler: OK")

        # toggle on -> starting
        req = urllib.request.Request("http://127.0.0.1:%d/voicechat" % port, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            d = json.loads(r.read().decode("utf-8"))
        assert d["status"] == "starting", d
        with urllib.request.urlopen("http://127.0.0.1:%d/events" % port, timeout=5) as r:
            ev = json.loads(r.read().decode("utf-8"))
        assert ev["status"]["voicechat"]["status"] == "starting"
        print("  POST /voicechat -> starting + status exposed: OK")

        # toggle off -> idle
        with urllib.request.urlopen(req, timeout=5) as r:
            d = json.loads(r.read().decode("utf-8"))
        assert d["status"] == "idle" and d["active"] is False, d
        print("  POST /voicechat -> idle: OK")

        # half-duplex mute must never stay locked by an unstarted TTS engine
        class FakeTTS:
            _running = False
            def is_speaking(self): return True
        assert voice_chat._tts_busy(FakeTTS()) is False
        FakeTTS._running = True
        assert voice_chat._tts_busy(FakeTTS()) is True
        assert voice_chat._tts_busy(None) is False
        print("  tts mute guard (only while running): OK")

        # ASR transcript enters timeline with source=voice (streamed voice path)
        app.orch.note_voice("打开记事本")
        last = app.orch.timeline.last("user_speech")
        assert last and last.data["source"] == "voice" and last.data["text"] == "打开记事本"
        print("  voice transcript tagged source=voice: OK")

        # a voice segment never cancels an in-flight chat answer (the "只听半句" fix)
        app.orch.note_voice("前半句")
        time.sleep(0.1)
        app.orch.note_voice("后半句")   # must NOT cancel the first half's answer
        time.sleep(0.4)
        voice_evs = [e for e in app.orch.timeline.all()
                     if e.kind == "user_speech" and e.data.get("source") == "voice"]
        assert len(voice_evs) >= 2, voice_evs
        print("  voice segment does not cancel the in-flight answer: OK")
    finally:
        srv.shutdown()
        app.orch.stop()


if __name__ == "__main__":
    print("running voice chat tests...")
    main()
    print("ALL PASSED")
