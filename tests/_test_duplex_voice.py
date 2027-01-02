"""_test_duplex_voice.py - P2 tests for the 语音层真全双工 (D:\\Skydive\\voice.py MicListener + voice_chat.py).

Uses a fake sounddevice stream + fake AEC + fake VAD (no audio hardware, no services needed):
  1. full-duplex idle: residual audio -> VAD sentence -> on_speech fires (normal path unchanged)
  2. full-duplex over TTS: residual speech while tts_busy -> on_barge_signal fires ONCE per burst,
     on_speech STILL fires (the user's words are not dropped, the mic is never muted)
  3. partial: rolling window callback throttled ~200ms, carries recent residual frames
  4. half-duplex fallback (aec=None): mute_check skips frames, _barge_cb buffers raw frames, no barge signal
  5. VoiceChat wiring: _on_barge_signal -> duplex.on_barge (tts.cancel_current <150ms, duplex_barge event);
     _on_partial_pcm -> ASR -> orch.note_voice_partial (partial only, never classifies / moves turn state)

Run: C:/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe _test_duplex_voice.py
"""

from __future__ import annotations

import sys
import threading
import time

sys.path.insert(0, ".")
sys.path.append(r"D:\Skydive")

import numpy as np

import voice as voice_mod
from engine import MockEngine
from timeline import Timeline
from orchestrator import Orchestrator
from voice_chat import VoiceChat


class FakeStream:
    def __init__(self, cb):
        self.cb = cb

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeSD:
    def __init__(self):
        self.callback = None

    def InputStream(self, *, samplerate, channels, dtype, device, blocksize, callback):
        self.callback = callback
        return FakeStream(callback)


class FakeAEC:
    """Passthrough echo canceller: residual == mic (echo already gone, converged)."""

    def __init__(self):
        self.pushed = 0
        self.converged = True       # idealised canceller: residual IS near-end (no stats() -> guard skipped)
        self.erle_db = 20.0

    def push_reference(self, samples):
        self.pushed += 1

    def cancel_bytes(self, mic_bytes):
        return mic_bytes


class FakeVAD:
    """Speech = frame RMS above the gate (deterministic, works with synthetic audio)."""

    def __init__(self, gate=150.0):
        self.gate = gate

    def is_speech(self, frame, sr):
        arr = np.frombuffer(frame, dtype=np.int16).astype(np.float64)
        if arr.size == 0:
            return False
        return float(np.sqrt(np.mean(arr ** 2))) >= self.gate


SR = 16000
FRAME_MS = 30
FRAME_N = SR * FRAME_MS // 1000          # 480 samples


def _tone(rms, n=FRAME_N, freq=220.0, sr=SR):
    t = np.arange(n) / sr
    x = np.sin(2 * np.pi * freq * t)
    x = x * (rms / max(1e-9, np.sqrt(np.mean(x ** 2))))
    return np.clip(x, -32768, 32767).astype(np.int16)


def _make_mic(tmp_sd, **kw):
    mic = voice_mod.MicListener(on_speech=kw.pop("on_speech"), **kw)
    mic.vad = FakeVAD(150.0)
    mic.frame_ms = FRAME_MS
    mic.frame_len = FRAME_N
    mic._pad_frames = 3
    mic._stop_silence_frames = 5
    mic.start()
    time.sleep(0.05)
    return mic


def _feed(sd, frames, block=6):
    for i in range(0, len(frames), block):
        chunk = frames[i:i + block]
        block_arr = np.concatenate(chunk).reshape(-1, 1)
        sd.callback(block_arr, len(block_arr), None, None)
        time.sleep(0.005)


def test_fd_idle_and_vad_onspeech():
    sd = FakeSD()
    old_sd = voice_mod.sd
    voice_mod.sd = sd
    got = []
    energies = []
    try:
        aec = FakeAEC()
        mic = _make_mic(sd, on_speech=lambda pcm, sr: got.append((pcm, sr)), aec=aec,
                        energy_cb=energies.append, on_barge_signal=lambda: got.append("barge"),
                        on_partial=None)
        silent = [_tone(5)] * 3
        speech = [_tone(900)] * 12
        tail = [_tone(5)] * 8
        _feed(sd, silent + speech + tail)
        time.sleep(0.1)
        mic.stop()
        assert energies and max(energies) >= 500, f"energy_cb should report residual energy: {energies[:5]}"
        assert len(got) == 1 and got[0] != "barge", got
        pcm, sr = got[0]
        assert sr == SR and len(pcm) >= int(SR * 0.15) * 2 and isinstance(pcm, bytes)
        assert mic.stats["full_duplex"] is True and mic.stats["barge_signals"] == 0
        assert mic.stats["sentences"] == 1
        print(f"PASS full-duplex idle: on_speech once ({len(pcm) // 2 / SR:.2f}s audio), no barge, energy reported")
    finally:
        voice_mod.sd = old_sd


def test_fd_barge_and_onspeech_while_tts_busy():
    sd = FakeSD()
    old_sd = voice_mod.sd
    voice_mod.sd = sd
    got = []
    barges = []
    try:
        mic = _make_mic(sd, on_speech=lambda pcm, sr: got.append(pcm), aec=FakeAEC(),
                        mute_check=lambda: True,          # TTS is speaking the whole time
                        on_barge_signal=lambda: barges.append(time.monotonic()))
        silence = [_tone(4)] * 4
        speech = [_tone(1200)] * 8
        tail = [_tone(4)] * 14
        _feed(sd, silence + speech + tail)
        time.sleep(0.08)
        assert len(barges) == 1, f"barge signal must fire ONCE per burst, got {len(barges)}"
        assert len(got) == 1, f"user speech over TTS must still reach on_speech, got {len(got)}"
        assert mic.stats["barge_signals"] == 1 and mic.stats["sentences"] == 1
        # a second burst (after the ~0.35s reset window) fires the barge signal again
        time.sleep(0.42)
        _feed(sd, silence + [_tone(1200)] * 8 + tail)
        time.sleep(0.08)
        mic.stop()
        assert len(barges) == 2, f"second barge burst should signal again: {len(barges)}"
        assert len(got) == 2
        print("PASS full-duplex over TTS: barge once per burst + on_speech still delivered (mic never muted)")
    finally:
        voice_mod.sd = old_sd


def test_fd_partial_windows():
    sd = FakeSD()
    old_sd = voice_mod.sd
    voice_mod.sd = sd
    partials = []
    try:
        mic = _make_mic(sd, on_speech=lambda pcm, sr: None, aec=FakeAEC(),
                        on_partial=partials.append, partial_interval_s=0.1, partial_window_s=2.5)
        # ~0.9s of speech-like audio in 30ms frames, paced 30ms -> several windows
        for i in range(30):
            sd.callback(_tone(700).reshape(-1, 1), FRAME_N, None, None)
            time.sleep(0.03)
        time.sleep(0.05)
        mic.stop()
        assert len(partials) >= 2, f"expected multiple partial windows, got {len(partials)}"
        assert all(isinstance(p, bytes) and len(p) >= FRAME_N * 2 for p in partials)
        assert len(partials[-1]) > len(partials[0]), "rolling window should grow during speech"
        assert mic.stats["partials"] == len(partials)
        # total window bounded by partial_window_s (~2.5s)
        assert len(partials[-1]) <= int(SR * 2.6) * 2, len(partials[-1])
        print(f"PASS full-duplex partial: {len(partials)} windows, last {len(partials[-1]) // 2 / SR:.2f}s rolling")
    finally:
        voice_mod.sd = old_sd


def test_half_duplex_fallback_unchanged():
    sd = FakeSD()
    old_sd = voice_mod.sd
    voice_mod.sd = sd
    got = []
    barged = []
    barges = []
    energies = []
    try:
        mic = _make_mic(sd, on_speech=lambda pcm, sr: got.append(pcm),
                        mute_check=lambda: True, energy_cb=energies.append,
                        on_barge_signal=lambda: barges.append(1))
        mic._barge_cb = barged.append
        _feed(sd, [_tone(900)] * 6 + [_tone(5)] * 8)
        time.sleep(0.08)
        mic.stop()
        assert got == [], "half-duplex mute_check must still skip frames while TTS speaks"
        assert len(barged) >= 1 and sum(len(x) for x in barged) == 14 * FRAME_N * 2, \
            "legacy _barge_cb must receive all raw frames (buffered for flush)"
        assert barges == [], "no AEC -> no barge signal"
        assert mic.stats["full_duplex"] is False
        print("PASS half-duplex fallback: mute_check skips + _barge_cb buffers raw frames, no barge signal")
    finally:
        voice_mod.sd = old_sd


# --------------------------------------------------------------------------- VoiceChat wiring


class _FakeTTS:
    def __init__(self):
        self.cancels = []
        self.cancel_at = None
        self.said = []
        self._on_spoken = None

    def set_on_spoken(self, fn):
        self._on_spoken = fn

    def set_reference_cb(self, fn):
        self.ref_cb = fn

    def cancel_current(self):
        self.cancel_at = time.monotonic()
        self.cancels.append(self.cancel_at)

    def say(self, text, reply_id=None, idx=None):
        self.said.append((text, reply_id, idx))
        if reply_id and self._on_spoken:
            self._on_spoken({"reply_id": reply_id, "idx": idx})

    def is_speaking(self):
        return False


class _FakeASR:
    def __init__(self, text="你好啊"):
        self.text = text
        self.calls = 0

    def transcribe(self, pcm, sr):
        self.calls += 1
        return self.text


def test_voicechat_barge_and_partial_wiring():
    eng = MockEngine(responder=lambda m, s: ("", ""), latency=0.01)
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=5.0)
    tts = _FakeTTS()
    orch.set_tts(tts)
    vc = VoiceChat(orch, tts=tts)
    duplex = orch.duplex

    # --- partial: rolling window bytes -> ASR -> orch.note_voice_partial (never classifies/moves state)
    vc._asr = _FakeASR("今天天气")
    duplex.on_reply_start("r1", "lively-chat1")
    duplex.on_segment("r1", 0, "好的。", True)
    part = (_tone(800, n=int(SR * 0.4))).tobytes()
    vc._on_partial_pcm(part)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and duplex.partial_buf != "今天天气":
        time.sleep(0.01)
    assert duplex.partial_buf == "今天天气", duplex.partial_buf
    assert duplex.stats["utterances"] == 0, "partial must never be classified"
    assert duplex.current_turn() is not None and duplex.current_turn().reply_id == "r1"
    assert any(e.kind == "user_speech_partial" and e.data["text"] == "今天天气" for e in tl.all())
    # throttled: a second immediate call is ignored
    n_calls = vc._asr.calls
    vc._on_partial_pcm(part)
    assert vc._asr.calls == n_calls, "partial must be throttled"
    assert vc._on_partial_pcm(b"x" * 10) is None and vc._asr.calls == n_calls   # too short -> ignored
    print("PASS VoiceChat partial wiring: _on_partial_pcm -> ASR -> note_voice_partial (inert, throttled)")

    # --- barge: residual onset -> duplex.on_barge -> tts.cancel_current NOW (<150ms) + duplex_barge event
    duplex.on_spoken("r1", 0)
    t0 = time.monotonic()
    vc._on_barge_signal()
    lat = (tts.cancel_at - t0) * 1000 if tts.cancel_at else 9e9
    assert tts.cancels and lat < 150.0, f"barge -> tts.cancel_current took {lat:.1f}ms"
    assert duplex.snapshot()["barged"] is True
    assert any(e.kind == "duplex_barge" for e in tl.all())
    # the user only said "嗯" (backchannel): playback resumes from the cut segment
    assert duplex.note_utterance("嗯", kind="final") == "backchannel"
    assert any(r == "r1" for (_t, r, _i) in tts.said), tts.said
    print(f"PASS VoiceChat barge wiring: residual onset -> cancel_current in {lat:.2f}ms (<150ms), "
          f"backchannel resumes playback")


def main() -> None:
    test_fd_idle_and_vad_onspeech()
    test_fd_barge_and_onspeech_while_tts_busy()
    test_fd_partial_windows()
    test_half_duplex_fallback_unchanged()
    test_voicechat_barge_and_partial_wiring()
    print("ALL DUPLEX-VOICE TESTS PASS")


if __name__ == "__main__":
    main()
