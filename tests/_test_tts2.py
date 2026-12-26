"""_test_tts2.py - verify the deep-buffer speech player plays a sentence end to end."""

from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

from tts2 import TTSEngine2
import voice_chat


def main() -> None:
    t = TTSEngine2()
    t.start()
    assert t._running and t._thread.is_alive() and t._stream is not None
    assert t.is_speaking() is False
    t.say("这是一次缓冲测试。")
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not t.is_speaking():
        time.sleep(0.02)
    assert t.is_speaking() is True
    assert voice_chat._tts_busy(t) is True
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline and t.is_speaking():
        time.sleep(0.05)
    assert t.stats["say_calls"] == 1 and len(t.stats["first_chunk_ms"]) == 1, t.stats
    assert t.stats["first_chunk_ms"][0] > 0 and t.stats["total_ms"][0] > 0, t.stats
    assert t.is_speaking() is False
    assert voice_chat._tts_busy(t) is False
    print("  play sentence: first=%.0fms total=%.0fms underruns=%d" % (
        t.stats["first_chunk_ms"][0], t.stats["total_ms"][0], t.stats["underruns"]))
    t.stop()
    print("  stop: OK")


if __name__ == "__main__":
    print("running tts2 tests...")
    main()
    print("ALL PASSED")
