"""_test_real_scenario.py - simulate a real user voice session, end to end, with audible TTS.

The user speaks a sequence of directives (with pauses between them); each one goes through the real
chain: ASR -> orchestrator -> chat brain (confirmation + action JSON) -> worker executes -> TTS speaks
the confirmation aloud. We measure, per directive: speech-end -> chat reply first token -> worker action
-> TTS first audio byte, and print a per-directive latency table plus the session total.

TTS is audible: replies are played through the default output device (sounddevice), not just written to
the timeline. The mic is NOT used (we feed the ASR text directly), so the test is deterministic; the
audio path is the real one (TTS service + speaker).

Usage: python _test_real_scenario.py
"""

from __future__ import annotations

import sys
import time
import urllib.request
import urllib.parse

sys.path.insert(0, ".")
sys.path.append(r"D:\Skydive")

import numpy as np

from timeline import Timeline, Event
from orchestrator import Orchestrator
from engine import BasaltEngine

TTS = "http://127.0.0.1:5000"
ASR = "http://127.0.0.1:5001"
ENGINE = "http://127.0.0.1:8080"

# The user's directive sequence (with 1s pauses between groups, as specified).
DIRECTIVES = [
    "打开计算器",
    "打开记事本",
    "记事本里写首诗",
    "打开网易云音乐",
    "关闭记事本关闭计算器",
    "打开记事本",
    "打开任务管理器告诉我当前内存占用多少",
]


def synth(text: str) -> bytes:
    """TTS synth -> raw float32@32k PCM (for the ASR input)."""
    q = urllib.parse.urlencode({"text": text, "avatarId": "chenxing", "speed": "1.25"})
    with urllib.request.urlopen(TTS + "/api/tts/predict-stream?" + q, timeout=30) as r:
        return r.read()


def asr_transcribe(pcm32k: bytes) -> tuple[str, float]:
    import asr as _asr_mod
    remote = _asr_mod.RemoteASR(base=ASR)
    t0 = time.monotonic()
    text = remote.transcribe(pcm32k, 32000)
    return text, (time.monotonic() - t0) * 1000


def tts_first_byte(text: str) -> float:
    q = urllib.parse.urlencode({"text": text, "avatarId": "chenxing", "speed": "1.25"})
    t0 = time.monotonic()
    with urllib.request.urlopen(TTS + "/api/tts/predict-stream?" + q, timeout=30) as r:
        r.read(4096)
    return (time.monotonic() - t0) * 1000


def wait_for(tl: Timeline, pred, timeout: float = 30.0) -> Event | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for ev in tl.all():
            if pred(ev):
                return ev
        time.sleep(0.01)
    return None


def main() -> None:
    print("=== Lively real-user scenario (audible TTS, real engine + real executor) ===\n")

    # audible TTS engine (default output device)
    from tts2 import TTSEngine2
    dev = None
    try:
        import sounddevice as _sd
        dev = _sd.default.device[1]
        if dev is not None and dev < 0:
            dev = None
    except Exception:
        dev = None
    tts = TTSEngine2(base_url=TTS, device=dev)
    tts.start()

    tl = Timeline()
    eng = BasaltEngine(ENGINE)
    from executor_desktop import DesktopExecutor
    orch = Orchestrator(eng, executor=DesktopExecutor(), timeline=tl,
                        heartbeat_interval=999, exec_max_steps=4)
    orch.start()

    results = []
    t_session_start = time.monotonic()
    for i, directive in enumerate(DIRECTIVES):
        # 1. synthesize the directive as the "user's voice", then ASR it back (real ASR path).
        pcm = synth(directive)
        text, asr_ms = asr_transcribe(pcm)

        # 2. feed it into the orchestrator's voice path; measure from speech-end.
        t_ve = time.monotonic()
        orch.note_voice(text or directive)

        # 3. chat brain reply (first token + full) - the confirmation the user hears.
        reply_ev = wait_for(tl, lambda e: e.kind == "reply" and e.t >= t_ve, timeout=20.0)
        reply_first_ms = ((reply_ev.t - t_ve) * 1000) if reply_ev else None
        reply_text = (reply_ev.data.get("text", "") if reply_ev else "") or "好的"

        # 4. worker action (the merged-action path: chat brain's JSON dispatched directly).
        action_ev = wait_for(tl, lambda e: e.t >= t_ve and e.kind in ("action", "agent_step"), timeout=30.0)
        action_ms = ((action_ev.t - t_ve) * 1000) if action_ev else None

        # 5. TTS: speak the confirmation aloud (audible), measure first audio byte.
        tts_fb_ms = tts_first_byte(reply_text[:60])
        tts.say(reply_text[:60])

        results.append({
            "i": i + 1, "directive": directive, "asr_text": text, "asr_ms": asr_ms,
            "reply_first_ms": reply_first_ms, "action_ms": action_ms, "tts_fb_ms": tts_fb_ms,
            "reply_text": reply_text[:50],
        })
        print(f"  [{i+1}] {directive!r} -> ASR {asr_ms:.0f}ms ({text!r}) | "
              f"reply {reply_first_ms}ms | action {action_ms}ms | TTS fb {tts_fb_ms:.0f}ms")

        # 6. pause 1s between directives (the user's specified停顿), unless this is the last.
        if i < len(DIRECTIVES) - 1:
            time.sleep(1.0)

    t_session_end = time.monotonic()
    orch.stop()
    tts.stop()

    print("\n--- per-directive latency (speech-end -> ...) ---")
    print(f"{'#':>2} {'directive':<28} {'ASR':>6} {'reply':>7} {'action':>7} {'TTS fb':>7}")
    for r in results:
        print(f"{r['i']:>2} {r['directive']:<28} {r['asr_ms']:>6.0f} "
              f"{(r['reply_first_ms'] or 0):>7.0f} {(r['action_ms'] or 0):>7.0f} {r['tts_fb_ms']:>7.0f}")

    def avg(key):
        vals = [r[key] for r in results if r[key] is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    print(f"\n  averages: ASR {avg('asr_ms'):.0f}ms | reply {avg('reply_first_ms'):.0f}ms | "
          f"action {avg('action_ms'):.0f}ms | TTS fb {avg('tts_fb_ms'):.0f}ms")
    print(f"  session total wall: {(t_session_end - t_session_start)*1000:.0f}ms "
          f"({len(DIRECTIVES)} directives + pauses)")
    print("\n=== done ===")


if __name__ == "__main__":
    main()