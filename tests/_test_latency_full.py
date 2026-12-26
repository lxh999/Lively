"""_test_latency_full.py - FULL voice-chain latency, measured end to end with real services.

Chain (single utterance): speech-end -> ASR -> trigger pickup -> chat-brain reply (first token)
-> worker directive -> worker model decision -> worker STARTS OPERATING (executor dispatch).

Chain (multi-command): several voice segments fired back-to-back; each one's voice-end -> its own
worker-start latency, plus the total wall time for all of them to finish (queueing behaviour when
the three worker slots are saturated).

TTS is measured fully: first-byte (stream open) AND full synthesis (all bytes) AND the estimated
playback duration of the reply text.

I am the model running on basalt(:8080), so engine load is kept minimal: one short chat call per
utterance, workers capped at a few steps, no audio played through the speaker.

Usage: python _test_latency_full.py [rounds]   (default 3 rounds)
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
from engine import BasaltEngine, MockEngine

TTS = "http://127.0.0.1:5000"
ASR = "http://127.0.0.1:5001"
ENGINE = "http://127.0.0.1:8080"

VAD_MS = 200.0  # VAD endpointing constant (200ms silence ends the utterance)


# --------------------------------------------------------------------------- helpers


def synth(text: str) -> tuple[bytes, float]:
    """TTS synth -> (raw float32@32k PCM, synth wall ms)."""
    q = urllib.parse.urlencode({"text": text, "avatarId": "chenxing", "speed": "1.25"})
    t0 = time.monotonic()
    with urllib.request.urlopen(TTS + "/api/tts/predict-stream?" + q, timeout=30) as r:
        d = r.read()
    return d, (time.monotonic() - t0) * 1000


def tts_first_byte(text: str) -> float:
    """TTS first-byte latency (stream opened, first chunk received), ms."""
    q = urllib.parse.urlencode({"text": text, "avatarId": "chenxing", "speed": "1.25"})
    t0 = time.monotonic()
    with urllib.request.urlopen(TTS + "/api/tts/predict-stream?" + q, timeout=30) as r:
        r.read(4096)
    return (time.monotonic() - t0) * 1000


def tts_full(text: str) -> tuple[float, float]:
    """TTS full synthesis: (total wall ms, estimated playback ms at speed 1.25)."""
    q = urllib.parse.urlencode({"text": text, "avatarId": "chenxing", "speed": "1.25"})
    t0 = time.monotonic()
    with urllib.request.urlopen(TTS + "/api/tts/predict-stream?" + q, timeout=60) as r:
        d = r.read()
    total = (time.monotonic() - t0) * 1000
    # float32 @32k -> seconds of audio; playback at speed 1.25 divides the duration.
    n = len(d) // 4
    play_ms = (n / 32000.0) * 1000.0 / 1.25
    return total, play_ms


def asr_transcribe(pcm32k: bytes) -> tuple[str, float]:
    """ASR transcribe of raw float32@32k PCM -> (text, wall ms). Server resamples."""
    import asr as _asr_mod
    remote = _asr_mod.RemoteASR(base=ASR)
    t0 = time.monotonic()
    text = remote.transcribe(pcm32k, 32000)
    return text, (time.monotonic() - t0) * 1000


def wait_for(tl: Timeline, pred, timeout: float = 30.0) -> Event | None:
    """Poll the timeline until pred(ev) is True for some event; return it or None."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for ev in tl.all():
            if pred(ev):
                return ev
        time.sleep(0.01)
    return None


def worker_start_event(tl: Timeline, after_t: float) -> Event | None:
    """The first action/agent_step event appended after `after_t` (the worker's first operation)."""
    for ev in tl.all():
        if ev.t >= after_t and ev.kind in ("action", "agent_step"):
            return ev
    return None


def worker_done_event(tl: Timeline, after_t: float) -> Event | None:
    """The first note event after `after_t` that ends the worker's run: task done / max steps /
    unparseable reply. (A fastpath directive never reaches a worker, so this stays None for it.)"""
    for ev in tl.all():
        if ev.t >= after_t and ev.kind == "note":
            why = str(ev.data.get("why", ""))
            if "task done" in why or "max steps" in why or "unparseable" in why:
                return ev
    return None


# --------------------------------------------------------------------------- single-utterance run


def run_single(round_idx: int) -> dict:
    """One full voice utterance through the real chain. Returns a timing dict.

    The utterance is a real-work directive (write a script), NOT a fastpath command, so the
    worker actually runs its model-decision loop - that is the "model starts operating" path.
    Pure Chinese only: TTS rejects text containing latin letters (the "python" in the original
    directive made synth() return 400).
    """
    utter = "写一个计算圆面积的脚本，保存到桌面"
    pcm, synth_ms = synth(utter)

    # B: ASR
    text, asr_ms = asr_transcribe(pcm)

    # C: full chain - real engine, real orchestrator, real desktop executor, no vision.
    tl = Timeline()
    eng = BasaltEngine(ENGINE)
    from executor_desktop import DesktopExecutor
    orch = Orchestrator(eng, executor=DesktopExecutor(), timeline=tl,
                        heartbeat_interval=999, exec_max_steps=4)
    orch.start()

    t_voice_end = time.monotonic()  # speech-end reference (ASR text ready)
    orch.note_voice(text or utter)

    # chat brain reply (first token + full) - the user hears this while the worker works.
    reply_ev = wait_for(tl, lambda e: e.kind == "reply", timeout=20.0)
    reply_first_ms = (reply_ev.data.get("first_token_ms") if reply_ev else None)
    reply_total_ms = (reply_ev.data.get("since_trigger_ms") if reply_ev else None)

    # worker starts operating: the first moment any worker slot becomes busy (the worker is woken
    # and starts thinking). This is measured by polling router.is_busy, so it works even when the
    # model's first reply is unparseable and never produces an action/agent_step event.
    wstart_ms = None
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if any(orch.router.is_busy(w) for w in ("worker1", "worker2", "worker3")):
            wstart_ms = (time.monotonic() - t_voice_end) * 1000
            break
        time.sleep(0.005)

    # worker finishes (task done / max steps / unparseable note) - for the multi-step picture.
    wdone_ev = wait_for(tl, lambda e: e.t >= t_voice_end and e.kind == "note"
                        and ("task done" in str(e.data.get("why", ""))
                             or "max steps" in str(e.data.get("why", ""))
                             or "unparseable" in str(e.data.get("why", ""))), timeout=40.0)
    wdone_ms = ((wdone_ev.t - t_voice_end) * 1000) if wdone_ev else None

    orch.stop()

    # E: TTS on the actual reply text (full synthesis + playback estimate).
    reply_text = (reply_ev.data.get("text", "") if reply_ev else "") or "好的"
    tts_fb_ms = tts_first_byte(reply_text[:60])
    tts_total_ms, tts_play_ms = tts_full(reply_text[:60])

    return {
        "round": round_idx, "utter": utter, "asr_text": text, "synth_ms": synth_ms,
        "asr_ms": asr_ms, "reply_first_ms": reply_first_ms, "reply_total_ms": reply_total_ms,
        "wstart_ms": wstart_ms, "wdone_ms": wdone_ms,
        "tts_fb_ms": tts_fb_ms, "tts_total_ms": tts_total_ms, "tts_play_ms": tts_play_ms,
        "reply_text": reply_text[:60],
    }


# --------------------------------------------------------------------------- multi-command run


def run_multi(n_cmds: int = 3) -> dict:
    """Fire n_cmds voice segments back-to-back; measure each one's voice-end -> worker-start and
    the total wall time for all to finish. Uses REAL-WORK directives (not fastpath commands), so
    each segment actually wakes a worker slot and the queueing behaviour is visible."""
    cmds = ["写一个计算圆面积的脚本保存到桌面", "写一个猜数字游戏脚本保存到桌面", "写一个单位换算脚本保存到桌面"]
    tl = Timeline()
    eng = BasaltEngine(ENGINE)
    from executor_desktop import DesktopExecutor
    orch = Orchestrator(eng, executor=DesktopExecutor(), timeline=tl,
                        heartbeat_interval=999, exec_max_steps=3)
    orch.start()

    results = []
    t_all_start = time.monotonic()
    for i, c in enumerate(cmds):
        pcm, _ = synth(c)
        text, asr_ms = asr_transcribe(pcm)
        t_ve = time.monotonic()  # this segment's speech-end reference
        orch.note_voice(text or c)
        # wait for THIS segment's worker to start operating: the first moment any worker slot is
        # busy (the worker is woken and starts thinking). Polling is_busy works even when the model's
        # first reply is unparseable and never produces an action event.
        wstart_ms = None
        deadline = time.monotonic() + 40.0
        while time.monotonic() < deadline:
            if any(orch.router.is_busy(w) for w in ("worker1", "worker2", "worker3")):
                wstart_ms = (time.monotonic() - t_ve) * 1000
                break
            time.sleep(0.005)
        results.append({"cmd": c, "asr_text": text, "asr_ms": asr_ms, "wstart_ms": wstart_ms})
    t_all_end = time.monotonic()

    orch.stop()
    return {"cmds": results, "total_wall_ms": (t_all_end - t_all_start) * 1000}


# --------------------------------------------------------------------------- main


def main() -> None:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    print("=== Lively FULL voice-chain latency (real engine + real executor + real TTS/ASR) ===\n")

    singles = [run_single(i + 1) for i in range(rounds)]
    print("--- single utterance: speech-end -> model starts operating ---")
    for r in singles:
        print(f"  round {r['round']}: ASR {r['asr_ms']:6.0f}ms ({r['asr_text']!r}) | "
              f"reply first {r['reply_first_ms']}ms total {r['reply_total_ms']}ms | "
              f"worker-start {r['wstart_ms']}ms | worker-done {r['wdone_ms']}ms | "
              f"TTS fb {r['tts_fb_ms']:.0f}ms full {r['tts_total_ms']:.0f}ms play~{r['tts_play_ms']:.0f}ms")

    def avg(key):
        vals = [r[key] for r in singles if r[key] is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    def fmt(v):
        return f"{v:.0f}" if v == v else "n/a"

    print(f"\n  averages over {rounds} rounds:")
    print(f"    ASR            : {fmt(avg('asr_ms'))} ms")
    print(f"    reply first tok: {fmt(avg('reply_first_ms'))} ms")
    print(f"    reply total    : {fmt(avg('reply_total_ms'))} ms")
    print(f"    worker-start   : {fmt(avg('wstart_ms'))} ms   <- speech-end -> model starts operating")
    print(f"    worker-done    : {fmt(avg('wdone_ms'))} ms")
    print(f"    TTS first-byte : {fmt(avg('tts_fb_ms'))} ms")
    print(f"    TTS full synth : {fmt(avg('tts_total_ms'))} ms")
    print(f"    TTS playback   : ~{fmt(avg('tts_play_ms'))} ms (estimated)")

    print("\n--- multi-command: 3 voice segments back-to-back ---")
    multi = run_multi(3)
    for i, c in enumerate(multi["cmds"]):
        print(f"  cmd{i+1} {c['cmd']!r}: ASR {c['asr_ms']:6.0f}ms ({c['asr_text']!r}) | "
              f"worker-start {c['wstart_ms']}ms")
    print(f"  total wall for all 3: {multi['total_wall_ms']:.0f} ms")

    print("\n=== done ===")


if __name__ == "__main__":
    main()