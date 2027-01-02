"""Lively 纯 NumPy AEC 模块的独立验收脚本。

直接运行：
    python core/_test_aec.py

不依赖 pytest；任何断言失败都会抛出 AssertionError。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

CORE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CORE_DIR))

import aec  # noqa: E402


SR = aec.SR
BLOCK = aec.BLOCK


def speech_like(n: int, seed: int, peak: float = 0.12) -> np.ndarray:
    return aec._speech_like(n, sr=SR, seed=seed, peak=peak)


def room_echo(ref: np.ndarray, delay_ms: float = 140.0) -> np.ndarray:
    return aec._add_room_echo(ref, sr=SR, delay_ms=delay_ms, gain=0.5)


def run_blocks(
    ec: aec.EchoCanceller,
    ref: np.ndarray,
    mic: np.ndarray,
    block: int = BLOCK,
) -> np.ndarray:
    return aec._process_blocks(ec, ref, mic, block=block)


def energy(x: np.ndarray) -> float:
    return float(np.dot(x, x))


def test_echo_and_no_reference() -> None:
    print("\n[1/4] 回声抑制 / 延迟估计 / 无参考保真")

    duration_s = 4.0
    n = int(SR * duration_s)
    rng = np.random.default_rng(1234)

    ref = speech_like(n, seed=101)
    echo = room_echo(ref, delay_ms=140.0)
    mic = echo + rng.normal(0.0, 0.0015, n)

    ec = aec.EchoCanceller(sr=SR, block=BLOCK)
    out_i16 = run_blocks(ec, ref, mic)
    out = out_i16.astype(np.float64) / 32768.0

    # 跳过启动期的延迟估计、自适应收敛和第一个音节的建立过程。
    start = int(1.5 * SR)
    end = n - BLOCK
    mic_e = mic[start:end]
    echo_e = echo[start:end]
    out_e = out[start:end]

    residual_ratio = energy(out_e) / max(energy(mic_e), 1e-12)
    measured_erle = 10.0 * np.log10(
        energy(echo_e) / max(energy(out_e), 1e-12)
    )
    reported_erle = ec.erle_db
    delay_ms = ec.delay_samples * 1000.0 / SR
    stats = ec.stats()

    print(f"  residual/mic energy ratio = {residual_ratio:.4f}")
    print(f"  measured ERLE             = {measured_erle:.2f} dB")
    print(f"  reported ERLE            = {reported_erle:.2f} dB")
    print(f"  estimated delay           = {delay_ms:.1f} ms")
    print(f"  converged                = {ec.converged}")
    print(f"  blocks/ref samples        = {stats['blocks']}/{stats['ref_samples']}")

    assert residual_ratio <= 0.30, (
        f"回声段残余能量比过高: {residual_ratio:.4f} > 0.30"
    )
    assert measured_erle >= 10.0, (
        f"实测 ERLE 不足 10 dB: {measured_erle:.2f} dB"
    )
    assert np.isfinite(reported_erle) and reported_erle >= 9.0, (
        f"ERLE 统计值异常或过低: {reported_erle}"
    )
    assert 0.0 <= ec.delay_samples <= int(0.35 * SR)
    assert abs(delay_ms - 140.0) <= 32.0, f"延迟估计偏差过大: {delay_ms:.1f} ms"
    assert stats["blocks"] == (n + BLOCK - 1) // BLOCK
    assert stats["ref_samples"] == n
    for key in ("blocks", "ref_samples", "est_delay_ms", "erle_db"):
        assert key in stats, f"stats 缺少 {key}"

    # 无参考（或参考仅为底噪）时，不应明显损伤近端人声。
    near_duration_s = 1.0
    near = speech_like(int(SR * near_duration_s), seed=202)
    ec_no_ref = aec.EchoCanceller(sr=SR, block=BLOCK)
    near_out_i16 = run_blocks(ec_no_ref, np.zeros(0, dtype=np.float64), near)
    near_out = near_out_i16.astype(np.float64) / 32768.0
    no_ref_ratio = energy(near_out) / max(energy(near), 1e-12)
    print(f"  no-reference energy ratio = {no_ref_ratio:.4f}")
    assert no_ref_ratio >= 0.80, (
        f"无参考时近端能量被明显损伤: {no_ref_ratio:.4f}"
    )


def test_double_talk() -> None:
    print("\n[2/4] 双讲近端保留")

    duration_s = 4.0
    n = int(SR * duration_s)
    split = n // 2
    rng = np.random.default_rng(4321)

    ref = speech_like(n, seed=303)
    echo = room_echo(ref, delay_ms=150.0)
    near = speech_like(n, seed=404)

    # 让双讲段的近端与回声具有可比能量，避免某一路的音节停顿主导指标。
    echo_rms = float(np.sqrt(np.mean(echo[split:] ** 2) + 1e-12))
    near_rms = float(np.sqrt(np.mean(near[split:] ** 2) + 1e-12))
    near *= echo_rms / max(near_rms, 1e-12)

    mic = echo + rng.normal(0.0, 0.0015, n)
    mic[split:] += near[split:]

    ec = aec.EchoCanceller(sr=SR, block=BLOCK)
    output_parts = []
    double_talk_seen = False
    for i in range(0, n, BLOCK):
        j = min(i + BLOCK, n)
        ec.push_reference(ref[i:j])
        output_parts.append(ec.process(mic[i:j]))
        double_talk_seen = (
            double_talk_seen or ec.stats()["double_talk"]
        )
    out_i16 = np.concatenate(output_parts)
    out = out_i16.astype(np.float64) / 32768.0

    start = split + int(0.35 * SR)
    end = n - BLOCK
    near_seg = near[start:end]
    out_seg = out[start:end]
    mic_seg = mic[start:end]

    near_energy = energy(near_seg)
    output_energy = energy(out_seg)
    mic_energy = energy(mic_seg)

    # 与近端原始波形的相关投影能量；独立回声/噪声与近端近似不相关。
    projection_energy = float(
        np.dot(out_seg, near_seg) ** 2 / max(near_energy, 1e-12)
    )
    near_keep_ratio = projection_energy / max(near_energy, 1e-12)
    output_to_near_energy = output_energy / max(near_energy, 1e-12)
    output_to_mic_energy = output_energy / max(mic_energy, 1e-12)

    print(f"  near projection keep ratio = {near_keep_ratio:.4f}")
    print(f"  output/near raw energy    = {output_to_near_energy:.4f}")
    print(f"  output/mic energy         = {output_to_mic_energy:.4f}")
    print(f"  double-talk triggered    = {double_talk_seen}")
    print(f"  final dt state           = {ec.stats()['double_talk']}")

    assert double_talk_seen, "双讲段未触发双讲保护"
    assert near_keep_ratio >= 0.60, (
        f"双讲时近端人声保留不足: {near_keep_ratio:.4f} < 0.60"
    )
    # 双讲段仍应比未处理麦克风的总能量低；近端保留不会导致回声完全不抑制。
    assert output_to_mic_energy <= 0.85, (
        f"双讲段回声抑制不明显，output/mic={output_to_mic_energy:.4f}"
    )


def test_self_check_create_and_latency() -> None:
    print("\n[3/4] 自检、create_echo_canceller 与实时耗时")

    ok, metrics = aec.self_test(verbose=False)
    print(f"  self_test ok={ok}")
    print("  metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"    {key} = {value:.4f}")
        else:
            print(f"    {key} = {value}")
    assert ok, f"内置 self_test 失败: {metrics}"

    created = aec.create_echo_canceller()
    backend = type(created).__name__ if created is not None else "None"
    print(f"  create_echo_canceller() -> {backend}")
    # 按需求允许返回 None；但默认 NumPy 实现的自检应通过。
    assert created is None or hasattr(created, "process")

    # 预热后连续测量 100 个真实 20ms 帧。
    n = 140 * BLOCK
    ref = speech_like(n, seed=505)
    echo = room_echo(ref, delay_ms=140.0)
    rng = np.random.default_rng(506)
    mic = echo + rng.normal(0.0, 0.0015, n)

    ec = aec.EchoCanceller(sr=SR, block=BLOCK)
    for i in range(30):
        ec.push_reference(ref[i * BLOCK : (i + 1) * BLOCK])
        ec.process(mic[i * BLOCK : (i + 1) * BLOCK])

    latencies = []
    for i in range(30, 130):
        ec.push_reference(ref[i * BLOCK : (i + 1) * BLOCK])
        frame = mic[i * BLOCK : (i + 1) * BLOCK]
        t0 = time.perf_counter()
        ec.process(frame)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    total_s = sum(latencies) / 1000.0
    p50 = float(np.percentile(latencies, 50))
    p99 = float(np.percentile(latencies, 99))
    print(f"  100-block total = {total_s:.4f} s ({total_s * 10:.3f} ms/block)")
    print(f"  p50 = {p50:.3f} ms, p99 = {p99:.3f} ms")

    assert total_s < 0.30, f"100 块处理耗时超过 0.3s: {total_s:.3f}s"
    assert p50 < 2.0, f"p50 处理耗时超过 2ms: {p50:.3f}ms"
    assert p99 < 5.0, f"p99 处理耗时超过 5ms: {p99:.3f}ms"


def test_abnormal_inputs_and_bytes() -> None:
    print("\n[4/4] 异常输入与 bytes 便捷接口")

    ec = aec.EchoCanceller(sr=SR, block=BLOCK)

    empty = ec.process(b"")
    assert empty.shape == (0,) and empty.dtype == np.int16

    short_int16 = ec.process(np.zeros(10, dtype=np.int16))
    assert short_int16.shape == (10,) and short_int16.dtype == np.int16

    short_float = ec.process(np.zeros(37, dtype=np.float32))
    assert short_float.shape == (37,) and short_float.dtype == np.int16

    # 未调用 push_reference 时直接处理，应原样返回且不抛异常。
    fresh = aec.EchoCanceller()
    before = np.arange(320, dtype=np.int16)
    after = fresh.process(before)
    assert after.shape == before.shape
    assert np.allclose(after.astype(np.float64), before.astype(np.float64), atol=1)

    canceled = ec.cancel_bytes(b"\x01\x00\x02\x00")
    assert isinstance(canceled, bytes)
    assert len(canceled) == 4

    # 奇数长度 bytes 不应让录音线程崩溃；截断为合法 int16 长度。
    odd = ec.cancel_bytes(b"\x01\x00\x02")
    assert isinstance(odd, bytes)

    ec.push_reference(None)
    ec.push_reference("not-audio")  # type: ignore[arg-type]
    ec.reset()
    assert ec.delay_samples == 0
    assert ec.stats()["blocks"] == 0

    print("  empty/short/odd/empty-reference/reset all handled")


def main() -> None:
    print(f"AEC test: SR={SR}, BLOCK={BLOCK}")
    test_echo_and_no_reference()
    test_double_talk()
    test_self_check_create_and_latency()
    test_abnormal_inputs_and_bytes()
    print("\nALL AEC TESTS PASS")


if __name__ == "__main__":
    main()
