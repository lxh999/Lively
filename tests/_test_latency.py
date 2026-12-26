"""_test_latency.py - full voice-chain latency, measured stage by stage with minimal load.

Chain: speech-end -> ASR -> trigger pickup/dispatch -> chat-brain engine call -> reply -> TTS first audio.
I am the model running on basalt(:8080), so this script keeps engine load to ONE short call and
never plays audio through the speaker (TTS latency is measured as HTTP first-byte time).
"""

from __future__ import annotations

import sys
import time
import urllib.request
import urllib.parse

sys.path.insert(0, ".")
sys.path.append(r"D:\Skydive")

import numpy as np

from timeline import Timeline
from orchestrator import Orchestrator
from engine import MockEngine, BasaltEngine
from voice_chat import VoiceChat

TTS = "http://127.0.0.1:5000"
ASR = "http://127.0.0.1:5001"
ENGINE = "http://127.0.0.1:8080"


def synth(text: str) -> bytes:
    q = urllib.parse.urlencode({"text": text, "avatarId": "chenxing", "speed": "1.25"})
    t0 = time.monotonic()
    with urllib.request.urlopen(TTS + "/api/tts/predict-stream?" + q, timeout=30) as r:
        d = r.read()
    return d, (time.monotonic() - t0) * 1000


def main() -> None:
    print("=== Lively full-chain latency (single utterance, minimal engine load) ===\n")

    # --- Stage B: ASR transcribe (real ASR service) ---
    utter = "打开计算器"
    pcm, synth_ms = synth(utter)
    # TTS returns float32 @32k. Send it raw with sr=32000 so the server resamples properly;
    # converting to int16@16k client-side without resampling gives SenseVoice a "speeded-up"
    # signal and unstable output.
    import asr as _asr_mod
    remote = _asr_mod.RemoteASR(base=ASR)
    t0 = time.monotonic()
    text = remote.transcribe(pcm, 32000)
    asr_ms = (time.monotonic() - t0) * 1000
    print(f"[B] ASR transcribe      : {asr_ms:7.1f} ms   (recognized: {text!r}, synth took {synth_ms:.0f} ms)")

    # --- Stage C: trigger pickup + dispatch (MockEngine orchestrator, zero engine load) ---
    tl = Timeline()
    orch = Orchestrator(MockEngine(), timeline=tl, heartbeat_interval=999)
    orch.start()
    t0 = time.monotonic()
    orch.note_voice(utter)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if tl.last("reply") is not None:
            break
        time.sleep(0.005)
    trigger_ms = (time.monotonic() - t0) * 1000
    orch.stop()
    print(f"[C] trigger+dispatch    : {trigger_ms:7.1f} ms   (note_voice -> mock reply landed)")

    # --- Stage D: chat-brain engine call (ONE real call, short output to keep load low) ---
    eng = BasaltEngine(ENGINE)
    prompt = ("你是对话主脑。用户说：打开计算器。直接简短回答。")
    first = {"t": None}

    def _on_delta(p):
        if first["t"] is None:
            first["t"] = time.monotonic()

    t0 = time.monotonic()
    reply = eng.chat_stream(
        [{"role": "system", "content": "你是 Lively 对话主脑，简洁回答。"},
         {"role": "user", "content": prompt}],
        on_delta=_on_delta, session="lively-latency-test",
        max_tokens=128, temperature=0.4, reasoning_effort="medium")
    brain_total = (time.monotonic() - t0) * 1000
    brain_first = (first["t"] - t0) * 1000 if first["t"] else brain_total
    print(f"[D] brain first-token   : {brain_first:7.1f} ms   (engine prefill+first decode)")
    print(f"[D] brain total         : {brain_total:7.1f} ms   (reply: {reply.text[:40]!r})")

    # --- Stage E: TTS first-audio-byte (HTTP stream, not played) ---
    q = urllib.parse.urlencode({"text": reply.text[:60] or "好的", "avatarId": "chenxing", "speed": "1.25"})
    t0 = time.monotonic()
    first_byte_ms = None
    with urllib.request.urlopen(TTS + "/api/tts/predict-stream?" + q, timeout=30) as r:
        chunk = r.read(4096)
        first_byte_ms = (time.monotonic() - t0) * 1000
    print(f"[E] TTS first-byte      : {first_byte_ms:7.1f} ms   (stream opened, first chunk received)")

    # --- Totals ---
    vad_ms = 200.0  # VAD endpointing constant (200ms silence ends the utterance)
    to_first_word = vad_ms + asr_ms + trigger_ms + brain_first + first_byte_ms
    to_full_reply = vad_ms + asr_ms + trigger_ms + brain_total + first_byte_ms
    print(f"\n[VAD] endpointing       : {vad_ms:7.1f} ms   (constant: 200ms silence)")
    print(f"\n>>> speech-end -> first spoken word : {to_first_word:8.1f} ms")
    print(f">>> speech-end -> full reply ready  : {to_full_reply:8.1f} ms")


if __name__ == "__main__":
    main()