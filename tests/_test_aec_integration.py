"""_test_aec_integration.py - 真实 AEC（core/aec.py）与语音层/播放层的联测（P2 验收补强，2027-01-02）.

和 `_test_duplex_voice.py` 的 FakeAEC 不同，这里用真实的 `aec.create_echo_canceller()`：

  1. TTS 参考信号走 `TTSEngine2._feed_ref`（32k float32 -> 16k 采样，播放前 tee）→ AEC：
     合成类语音 4s、140ms 延迟、0.5 衰减 + 3 个房间反射抽头，残余/混合能量比 ≤0.3、ERLE ≥10dB、
     延迟估计 140±30ms、converged=True。
  2. 真实 AEC + MicListener 全双工、TTS 播报中、麦克风里只有自己的回声：
     **0 条"自己回声被转成用户句子"**（on_speech 不触发）、barge_signals=0、echo_tail_blocks>0。
     （实测：AEC 后残余只剩混合的 ~6%，但 webrtcvad/FakeVAD 仍会把这种低电平语音状残余判成"说话"，
      所以 MicListener 的 near_ratio 回声尾巴守卫必须有：converged 且 残余/麦克风 RMS 比 < 0.40 → 丢弃。）
  3. 同一路 AEC 收敛后双讲：回声 + 近端说话同时存在 → 近端突破守卫，barge 触发（停播报）、
     on_speech 收到近端那句（近端语音没有被 AEC 吃掉）。

Run: C:/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe _test_aec_integration.py
"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, r"D:\Skydive")

import aec
from tts2 import TTSEngine2
import _test_duplex_voice as T

SR = 16000


def _ref_mic(n: int, seed: int, near: np.ndarray | None = None):
    ref = aec._speech_like(n, sr=SR, seed=seed)
    echo = aec._add_room_echo(ref, sr=SR, delay_ms=140.0, gain=0.5)
    rng = np.random.default_rng(1234 + seed)
    mic = echo + rng.normal(0.0, 0.0015, n)
    if near is not None:
        mic = mic + near
    return ref, mic, echo


def _i16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 32768.0), -32768, 32767).astype("<i2")


def test_real_aec_through_tts_tee():
    # NB: through the real tee path (32k->16k pair-average, float32) the adaptive filter needs ~5.3 s of
    # speech-like reference to converge (direct 16k push converges at ~2.2 s), so measure after 5.6 s.
    n = 7 * SR
    ref, _mic_unused, _echo = _ref_mic(n, 101)
    # 32k playback signal the TTS device would emit for this 16k reference; tts2._feed_ref pair-averages
    # it back to 16k for AEC: the echo in the room comes from that resampled playback waveform.
    ref32 = np.interp(np.arange(2 * n) / 2.0, np.arange(n), ref).astype(np.float32)
    ref16_from_tee = (ref32[0::2] + ref32[1::2]) / 2.0
    echo = aec._add_room_echo(ref16_from_tee, sr=SR, delay_ms=140.0, gain=0.5)
    rng = np.random.default_rng(1234 + 101)
    mic = echo + rng.normal(0.0, 0.0015, n)
    ec = aec.create_echo_canceller()
    assert isinstance(ec, aec.EchoCanceller), type(ec)
    st0 = ec.stats()
    assert st0["blocks"] == 0 and st0["ref_samples"] == 0 and st0["converged"] is False, st0   # clean start
    tts = TTSEngine2(prebuf_s=0.01)          # not started: only the reference tee is used
    tts.set_reference_cb(ec.push_reference)
    mic_i = _i16(mic)
    outs = []
    for i in range(0, n, aec.BLOCK):
        tts._feed_ref(ref32[2 * i:2 * i + 2 * aec.BLOCK])       # 640 float32 @32k -> 320 float32 @16k
        o = ec.cancel_bytes(mic_i[i:i + aec.BLOCK].tobytes())   # int16 bytes in -> int16 bytes out
        assert isinstance(o, bytes) and len(o) == min(aec.BLOCK, n - i) * 2
        outs.append(np.frombuffer(o, dtype="<i2"))
    out = np.concatenate(outs).astype(np.float64) / 32768.0
    s, e = int(5.6 * SR), n - aec.BLOCK
    ratio = float(np.sum(out[s:e] ** 2) / max(np.sum(mic[s:e] ** 2), 1e-12))
    erle = 10.0 * np.log10(max(np.sum(echo[s:e] ** 2), 1e-12) / max(np.sum(out[s:e] ** 2), 1e-12))
    delay_ms = ec.delay_samples * 1000.0 / SR
    assert ratio <= 0.30, f"residual/mic energy ratio {ratio:.4f} > 0.30"
    assert erle >= 10.0, f"ERLE {erle:.2f} dB < 10 dB"
    assert 110.0 <= delay_ms <= 170.0, f"delay estimate {delay_ms:.1f} ms (true 140)"
    assert ec.converged is True, ec.stats()
    print(f"PASS real AEC via tts2 tee: residual/mic={ratio:.3f}, ERLE={erle:.1f}dB, delay={delay_ms:.1f}ms, converged=True")
    return ref, mic, echo, ec


def test_echo_only_never_becomes_user_sentence():
    """TTS 播报全程，麦克风只有自己的回声：0 条 on_speech、0 次 barge（真实 AEC + 回声尾巴守卫）。"""
    sd = T.FakeSD()
    old_sd = T.voice_mod.sd
    T.voice_mod.sd = sd
    spoken, barges = [], []
    try:
        ec = aec.create_echo_canceller()
        mic = T._make_mic(sd, on_speech=lambda pcm, sr: spoken.append(pcm), aec=ec,
                          mute_check=lambda: True,                  # TTS speaking the whole time
                          on_barge_signal=lambda: barges.append(time.monotonic()))
        n = int(4.6 * SR)
        ref, micf, _echo = _ref_mic(n, 101)
        mic_i = _i16(micf)
        block = T.FRAME_N      # MicListener's sounddevice callback block (30 ms frames)
        for i in range(0, n - block, block):
            ec.push_reference(ref[i:i + block])              # TTS "written to device" (float32 @16k)
            sd.callback(mic_i[i:i + block].reshape(-1, 1), block, None, None)
            if i % (block * 8) == 0:
                time.sleep(0.004)
        time.sleep(0.15)
        mic.stop()
        st = mic.stats
        assert len(spoken) == 0, f"echo was turned into user sentence(s): {len(spoken)}"
        assert len(barges) == 0, f"echo-only barge false trigger: {len(barges)}"
        assert st["sentences"] == 0 and st["barge_signals"] == 0, st
        assert st.get("echo_tail_blocks", 0) > 40, st
        assert ec.converged is True, ec.stats()
        assert st.get("full_duplex") is True
        print(f"PASS echo-only under TTS: 0 user sentences, 0 barge, echo_tail_blocks={st['echo_tail_blocks']}, "
              f"ERLE={ec.erle_db:.1f}dB")
    finally:
        T.voice_mod.sd = old_sd


def test_double_talk_barge_and_near_end_sentence():
    """回声 + 近端同时说话（双讲）：近端突破守卫 -> barge 触发（停播报），on_speech 收到近端那句。"""
    sd = T.FakeSD()
    old_sd = T.voice_mod.sd
    T.voice_mod.sd = sd
    spoken, barges = [], []
    busy = [True]
    try:
        ec = aec.create_echo_canceller()
        mic = T._make_mic(sd, on_speech=lambda pcm, sr: spoken.append((pcm, sr)), aec=ec,
                          mute_check=lambda: busy[0],
                          on_barge_signal=lambda: (barges.append(time.monotonic()), busy.__setitem__(0, False)))
        block = T.FRAME_N      # sounddevice callback block = one 30 ms VAD frame
        n0 = int(4.6 * SR)
        ref0, mic0, _ = _ref_mic(n0, 101)
        mic0_i = _i16(mic0)
        for i in range(0, n0 - block, block):                 # phase 1: echo only, AEC converges
            ec.push_reference(ref0[i:i + block])
            sd.callback(mic0_i[i:i + block].reshape(-1, 1), block, None, None)
            if i % (block * 8) == 0:
                time.sleep(0.004)
        assert ec.converged is True and not barges and not spoken, (ec.stats(), len(barges), len(spoken))
        # phase 2: double talk - echo continues, near-end speech starts (same rms as the echo)
        n1 = int(2.4 * SR)
        near = aec._speech_like(n1, sr=SR, seed=404)
        near *= float(np.sqrt(np.mean(mic0[-SR:] ** 2))) / max(1e-9, float(np.sqrt(np.mean(near ** 2))))
        ref1, mic1, _ = _ref_mic(n1, 303, near=near)
        mic1_i = _i16(mic1)
        for i in range(0, n1 - block, block):
            if busy[0]:
                ec.push_reference(ref1[i:i + block])
                sd.callback(mic1_i[i:i + block].reshape(-1, 1), block, None, None)
            else:
                # TTS stopped (barge cancelled playback): the echo disappears within ~1 block; near-end continues
                sd.callback(_i16(near[i:i + block]).reshape(-1, 1), block, None, None)
            if i % (block * 8) == 0:
                time.sleep(0.004)
        for _ in range(10):                                    # tail silence so VAD closes the sentence
            sd.callback(np.zeros((block, 1), dtype="<i2"), block, None, None)
            time.sleep(0.004)
        time.sleep(0.15)
        mic.stop()
        assert len(barges) >= 1, "near-end speech during playback did not fire a barge signal"
        assert len(spoken) >= 1, "near-end sentence was not delivered to on_speech"
        pcm, sr = spoken[0]
        assert sr == SR and len(pcm) >= SR * 0.28 * 2, (sr, len(pcm))
        assert mic.stats["barge_signals"] >= 1 and mic.stats["sentences"] >= 1, mic.stats
        print(f"PASS double-talk: barge fired {len(barges)}x, near-end sentence delivered "
              f"({len(pcm) // 2 / SR:.2f}s), sentences={mic.stats['sentences']}")
    finally:
        T.voice_mod.sd = old_sd


def main() -> None:
    print("running real-AEC integration tests...")
    test_real_aec_through_tts_tee()
    test_echo_only_never_becomes_user_sentence()
    test_double_talk_barge_and_near_end_sentence()
    print("ALL AEC-INTEGRATION TESTS PASS")


if __name__ == "__main__":
    main()
