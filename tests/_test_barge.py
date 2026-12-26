"""_test_barge.py - verify the barge-in buffer: speech captured while TTS speaks is kept and
dispatched once TTS goes quiet (the "后半句被吞" fix)."""

from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")
sys.path.append(r"D:\Skydive")

import numpy as np
import urllib.request
import urllib.parse

from timeline import Timeline
from orchestrator import Orchestrator
from engine import MockEngine
from voice_chat import VoiceChat


class FakeTTS:
    _running = True
    _thread = None
    _speaking = None

    def __init__(self):
        self.busy = True
        self.stats = {}

    def is_speaking(self):
        return self.busy


class FakeMic:
    """Just enough for VoiceChat.snapshot()'s mic_alive check."""
    _thread = None


def main() -> None:
    tl = Timeline()
    orch = Orchestrator(MockEngine(), timeline=tl, heartbeat_interval=999)
    orch.start()
    vc = VoiceChat(orch)

    tts = FakeTTS()
    vc.tts = tts
    vc._mic = FakeMic()   # snapshot() reads _mic._thread; keep it alive-looking
    import asr as _asr_mod
    vc._asr = _asr_mod.RemoteASR(base="http://127.0.0.1:5001")   # real ASR service
    # start ONLY the flush thread (not the full start()): the real _start_worker would replace
    # vc.tts with a live TTS engine and the flush loop would see it as idle and drop the buffer.
    import threading as _th
    _th.Thread(target=vc._barge_flush_loop, daemon=True, name="lively-barge").start()
    time.sleep(0.3)

    # buffer ~1s of real speech-like audio (TTS-synthesized "在计算器内输入五十乘一百")
    q = urllib.parse.urlencode({"text": "在计算器内输入五十乘一百", "avatarId": "chenxing"})
    with urllib.request.urlopen("http://127.0.0.1:5000/api/tts/predict-stream?" + q, timeout=30) as r:
        d = r.read()
    a = np.frombuffer(d, dtype=np.float32)
    a16 = (np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes()   # int16 for the mic path
    vc._barge.append(a16)

    time.sleep(0.4)
    assert len(vc._barge) == 1, "should still be buffered while TTS busy: %d" % len(vc._barge)

    tts.busy = False
    time.sleep(2.5)   # flush + ASR (~1.5s) + dispatch
    assert len(vc._barge) == 0, "barge buffer should be flushed when quiet: %d" % len(vc._barge)

    voice_evs = [e for e in orch.timeline.all()
                 if e.kind == "user_speech" and e.data.get("source") == "voice"]
    print("flushed; voice events:", [e.data.get("text") for e in voice_evs])
    assert voice_evs, "flushed segment should reach the timeline as a voice user_speech"
    print("PASS barge-in flush: buffered during TTS, flushed + dispatched when quiet")
    orch.stop()


if __name__ == "__main__":
    main()