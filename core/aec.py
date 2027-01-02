"""16 kHz 单声道回声消除（AEC）模块。

设计目标：
* TTS 参考信号由播放线程异步 push_reference()；
* 麦克风信号由录音回调线程 process() 实时处理；
* 先用归一化互相关估计参考到麦克风的延迟，再用带延迟头的块频域 NLMS
  建模直达声和短混响；
* 双讲时降低自适应步长，尽量保留近端人声；
* 任何数值或输入异常都退化为原始麦克风，避免录音线程崩溃。

模块顶层只依赖 Python 标准库和 numpy。speexdsp / webrtc-audio-processing
属于可选原生后端，导入失败时静默使用本文件的 numpy 实现。
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

SR = 16000
BLOCK = 320

_REF_RING_SECONDS = 1.5
_MIC_RING_SECONDS = 0.5
_DELAY_WINDOW = 768
_DELAY_INTERVAL_KNOWN = 1024
_DELAY_INTERVAL_INITIAL = 320
_DELAY_PEAK_THRESHOLD = 0.22
_DELAY_LOCKED_PEAK_THRESHOLD = 0.42
_DELAY_MIN_RMS = 1.5e-3
_DELAY_SMALL_CHANGE = 8
_DELAY_LARGE_CHANGE = 32
_DELAY_CONFIRM_VOTES = 2
_DELAY_LOCKED_CONFIRM_VOTES = 3
_DELAY_INITIAL_LOCK_CONFIDENCE = 0.50
_MU_INITIAL = 0.20
_MU_TRACK = 0.12
_MU_RECOVER = 0.15
_MU_DOUBLE_TALK = 0.002
_ERLE_CONVERGE_DB = 9.0
_DT_MIN_ERLE_DB = 5.0
_DT_HITS_TO_ACTIVE = 2
_GOOD_BLOCKS_TO_LOCK = 20


def _to_float_samples(samples: Any) -> np.ndarray:
    """把 bytes / int16 / float 等输入统一成一维 float64 [-1, 1]。"""
    try:
        if isinstance(samples, (bytes, bytearray, memoryview)):
            raw = bytes(samples)
            if len(raw) % 2:
                # 奇数长度不是合法 int16 序列；丢弃最后一个孤立字节。
                raw = raw[:-1]
            if not raw:
                return np.zeros(0, dtype=np.float64)
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
            return np.ascontiguousarray(arr)

        arr = np.asarray(samples)
        if arr.dtype.kind not in ("b", "i", "u", "f"):
            arr = np.asarray(arr, dtype=np.float64)
        else:
            arr = arr.astype(np.float64, copy=False)

        if arr.size == 0:
            return np.zeros(0, dtype=np.float64)

        peak = float(np.max(np.abs(arr)))
        # 整数 PCM 或看起来仍在 int16 量程内的浮点 PCM，按 32768 归一化。
        if arr.dtype.kind in ("i", "u") and peak > 1.5:
            arr = arr / 32768.0
        elif peak > 1.5:
            arr = arr / 32768.0

        arr = np.clip(arr, -1.0, 1.0)
        return np.ascontiguousarray(arr.reshape(-1))
    except Exception:
        return np.zeros(0, dtype=np.float64)


def _quantize_int16(x: np.ndarray) -> np.ndarray:
    try:
        x = np.asarray(x, dtype=np.float64)
        return np.clip(np.rint(x * 32768.0), -32768.0, 32767.0).astype("<i2")
    except Exception:
        return np.zeros(0, dtype="<i2")


class _SampleRing:
    """固定容量、按绝对样本序号寻址的环形缓冲区。"""

    __slots__ = ("data", "cap", "pos", "valid", "total")

    def __init__(self, cap: int):
        self.cap = int(cap)
        self.data = np.zeros(self.cap, dtype=np.float32)
        self.pos = 0
        self.valid = 0
        self.total = 0

    def reset(self) -> None:
        self.data.fill(0.0)
        self.pos = 0
        self.valid = 0
        self.total = 0

    def push(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 1 or x.size == 0:
            return
        n = int(x.size)
        self.total += n

        if n >= self.cap:
            self.data[:] = x[-self.cap:]
            self.pos = 0
            self.valid = self.cap
            return

        end = self.pos + n
        if end <= self.cap:
            self.data[self.pos:end] = x
        else:
            first = self.cap - self.pos
            self.data[self.pos:] = x[:first]
            self.data[: n - first] = x[first:]

        self.pos = end % self.cap
        self.valid = min(self.cap, self.valid + n)

    def read(self, start: int, end: int) -> np.ndarray:
        """读取绝对区间 [start, end)；尚未写入或已被覆盖的部分补零。"""
        start = int(start)
        end = int(end)
        length = end - start
        out = np.zeros(max(0, length), dtype=np.float64)
        if length <= 0 or end <= 0 or start >= self.total:
            return out

        base = self.total - self.valid
        avail_start = max(start, base, 0)
        avail_end = min(end, self.total)
        if avail_end <= avail_start:
            return out

        dst0 = avail_start - start
        dst1 = avail_end - start
        count = avail_end - avail_start
        # 环形缓冲区按绝对样本序号取模；容量未写满时 base 为 0，结果相同。
        src0 = avail_start % self.cap

        if src0 + count <= self.cap:
            out[dst0:dst1] = self.data[src0 : src0 + count]
        else:
            first = self.cap - src0
            out[dst0 : dst0 + first] = self.data[src0:]
            out[dst0 + first : dst1] = self.data[: count - first]
        return out


class EchoCanceller:
    """延迟对齐 + 块频域 NLMS 的单声道回声消除器。"""

    def __init__(
        self,
        sr: int = 16000,
        block: int = 320,
        max_delay_ms: float = 350.0,
        tail_ms: float = 96.0,
    ):
        self.sr = int(sr)
        self.block = int(block)
        self.max_delay_ms = float(max_delay_ms)
        self.tail_ms = float(tail_ms)

        self.max_delay = int(round(self.sr * self.max_delay_ms / 1000.0))
        self.tail_samples = int(round(self.sr * self.tail_ms / 1000.0))
        # 估计延迟可能有少量偏差；留 4ms 提前量，让真实直达声落在滤波器内。
        self.headroom = max(16, self.sr // 250)
        self.filter_len = self.tail_samples + self.headroom + 1
        self.fft_size = 1 << (self.filter_len + self.block - 2).bit_length()

        ref_cap = int(self.sr * _REF_RING_SECONDS)
        mic_cap = int(self.sr * _MIC_RING_SECONDS)
        self._ref = _SampleRing(ref_cap)
        self._mic = _SampleRing(mic_cap)

        self._lock = threading.RLock()

        self._delay = 0
        self._align_delay = 0
        self._delay_known = False
        self._delay_locked = False
        self._pending_delay = None
        self._pending_votes = 0
        self._next_delay_estimate = 0

        self._h = np.zeros(self.filter_len, dtype=np.float64)
        self._h_freq = np.fft.fft(self._h, n=self.fft_size)
        self._freq_power = np.full(self.fft_size, 1e-8, dtype=np.float64)

        self._blocks = 0
        self._update_count = 0
        self._erle_db = float("nan")
        self._erle_mic_energy = 0.0
        self._erle_err_energy = 0.0
        self._converged = False
        self._dt_active = False
        self._dt_hits = 0
        self._dt_clear = 0
        self._poor_blocks = 0
        self._good_blocks = 0
        self._last_delay_confidence = 0.0
        self._delay_estimate_count = 0
        self._ref_active = False     # TTS reference present in this block (exposed in stats for near-end guard)

    # ------------------------------------------------------------------
    # 公共状态
    # ------------------------------------------------------------------
    @property
    def delay_samples(self) -> int:
        with self._lock:
            return int(self._delay)

    @property
    def converged(self) -> bool:
        with self._lock:
            return bool(self._converged)

    @property
    def erle_db(self) -> float:
        with self._lock:
            return float(self._erle_db)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            erle = self._erle_db
            return {
                "blocks": int(self._blocks),
                "ref_samples": int(self._ref.total),
                "est_delay_ms": float(self._delay) * 1000.0 / self.sr,
                "erle_db": float(erle) if np.isfinite(erle) else None,
                "delay_samples": int(self._delay),
                "converged": bool(self._converged),
                "double_talk": bool(self._dt_active),
                "ref_active": bool(self._ref_active),
                "delay_confidence": float(self._last_delay_confidence),
                "delay_estimates": int(self._delay_estimate_count),
                "filter_len": int(self.filter_len),
                "fft_size": int(self.fft_size),
            }

    def reset(self) -> None:
        with self._lock:
            self._ref.reset()
            self._mic.reset()
            self._delay = 0
            self._align_delay = 0
            self._delay_known = False
            self._delay_locked = False
            self._pending_delay = None
            self._pending_votes = 0
            self._next_delay_estimate = 0
            self._h.fill(0.0)
            self._h_freq = np.fft.fft(self._h, n=self.fft_size)
            self._freq_power.fill(1e-8)
            self._blocks = 0
            self._update_count = 0
            self._erle_db = float("nan")
            self._erle_mic_energy = 0.0
            self._erle_err_energy = 0.0
            self._converged = False
            self._delay_locked = False
            self._dt_active = False
            self._dt_hits = 0
            self._dt_clear = 0
            self._poor_blocks = 0
            self._good_blocks = 0
            self._last_delay_confidence = 0.0
            self._delay_estimate_count = 0
            self._ref_active = False

    # ------------------------------------------------------------------
    # 输入
    # ------------------------------------------------------------------
    def push_reference(self, samples: Any) -> None:
        try:
            x = _to_float_samples(samples)
            if x.size:
                with self._lock:
                    self._ref.push(x)
        except Exception:
            # 参考线程绝不能因为音频格式问题影响 TTS 播放。
            return

    def cancel_bytes(self, mic_bytes: bytes) -> bytes:
        try:
            return self.process(mic_bytes).tobytes()
        except Exception:
            try:
                return bytes(mic_bytes)
            except Exception:
                return b""

    def process(self, mic: Any) -> np.ndarray:
        """处理一帧或任意长度的单声道麦克风数据，返回 int16 一维数组。"""
        try:
            x = _to_float_samples(mic)
            if x.size == 0:
                return np.empty(0, dtype="<i2")

            with self._lock:
                mic_start = self._mic.total
                self._mic.push(x)
                self._estimate_delay_if_due(mic_start + x.size)

                out = np.empty(x.size, dtype="<i2")
                pos = 0
                while pos < x.size:
                    n = min(self.block, x.size - pos)
                    chunk = x[pos : pos + n]
                    global_start = mic_start + pos
                    out[pos : pos + n] = self._process_chunk(chunk, global_start)
                    pos += n
                    self._blocks += 1
                return out
        except Exception:
            # fail-open：尽量把原始输入转成 int16；任何意外都不向录音线程抛出。
            try:
                return _quantize_int16(_to_float_samples(mic))
            except Exception:
                return np.empty(0, dtype="<i2")

    # ------------------------------------------------------------------
    # 延迟估计与自适应滤波
    # ------------------------------------------------------------------
    def _apply_delay(self, delay: int, reset_filter: bool) -> None:
        self._delay = max(0, int(delay))
        self._align_delay = max(0, self._delay - self.headroom)
        if reset_filter:
            self._h.fill(0.0)
            self._h_freq = np.fft.fft(self._h, n=self.fft_size)
            self._freq_power.fill(1e-8)
            self._update_count = 0
            self._erle_db = float("nan")
            self._erle_mic_energy = 0.0
            self._erle_err_energy = 0.0
            self._converged = False
            self._delay_locked = False
            self._dt_active = False
            self._dt_hits = 0
            self._dt_clear = 0
            self._poor_blocks = 0
            self._good_blocks = 0
            self._last_delay_confidence = 0.0

    def _estimate_delay_if_due(self, mic_end: int) -> None:
        if mic_end < self._next_delay_estimate:
            return
        interval = (
            _DELAY_INTERVAL_KNOWN if self._delay_known else _DELAY_INTERVAL_INITIAL
        )
        self._next_delay_estimate = mic_end + interval

        # 收敛后的固定声学延迟不再被周期性语音相关峰搬动；停止/重启播报
        # 只影响参考缓冲内容，不改变该延迟。
        if self._delay_locked:
            return

        try:
            if self._mic.total < _DELAY_WINDOW or self._ref.total < _DELAY_WINDOW:
                return

            m_start = mic_end - _DELAY_WINDOW
            mic = self._mic.read(m_start, mic_end)
            x_start = mic_end - _DELAY_WINDOW - self.max_delay
            x_end = mic_end
            ref = self._ref.read(x_start, x_end)

            if mic.size != _DELAY_WINDOW or ref.size != (
                _DELAY_WINDOW + self.max_delay
            ):
                # 启动阶段允许参考尚未填满；仍可计算已有的部分，但要求能量足够。
                if mic.size < _DELAY_WINDOW // 2 or ref.size < _DELAY_WINDOW:
                    return

            m_rms = float(np.sqrt(np.mean(mic * mic) + 1e-12))
            x_rms = float(np.sqrt(np.mean(ref * ref) + 1e-12))
            if m_rms < _DELAY_MIN_RMS or x_rms < _DELAY_MIN_RMS:
                return

            m = mic - float(np.mean(mic))
            x = ref - float(np.mean(ref))
            m_energy = float(np.dot(m, m))
            if m_energy < 1e-10:
                return

            nfft = 1 << (len(x) + len(m) - 2).bit_length()
            # np.convolve(x, m[::-1]) 的 FFT 实现。
            conv = np.fft.ifft(
                np.fft.fft(x, nfft) * np.fft.fft(m[::-1], nfft)
            ).real

            # 对 D=0..max_delay，对应卷积下标 W-1+max_delay-D。
            nums = conv[
                _DELAY_WINDOW - 1 : _DELAY_WINDOW - 1 + self.max_delay + 1
            ][::-1]

            x_sq = np.concatenate(([0.0], np.cumsum(x * x)))
            x_sum = np.concatenate(([0.0], np.cumsum(x)))
            delays = np.arange(self.max_delay + 1)
            starts = self.max_delay - delays
            ends = starts + _DELAY_WINDOW
            x_energy = x_sq[ends] - x_sq[starts]
            x_mean = (x_sum[ends] - x_sum[starts]) / _DELAY_WINDOW
            x_centered_energy = np.maximum(
                0.0, x_energy - _DELAY_WINDOW * x_mean * x_mean
            )

            denom = np.sqrt(m_energy * x_centered_energy + 1e-12)
            norm = nums / denom
            peak = int(np.argmax(np.abs(norm)))
            confidence = float(abs(norm[peak]))
            self._last_delay_confidence = confidence

            required_threshold = (
                _DELAY_LOCKED_PEAK_THRESHOLD
                if self._converged
                else _DELAY_PEAK_THRESHOLD
            )
            if confidence < required_threshold:
                return

            self._delay_estimate_count += 1
            candidate = peak
            if not self._delay_known:
                self._delay_known = True
                self._pending_delay = None
                self._pending_votes = 0
                self._apply_delay(candidate, True)
                if confidence >= _DELAY_INITIAL_LOCK_CONFIDENCE:
                    self._delay_locked = True
                return

            current = self._delay
            if abs(candidate - current) <= _DELAY_SMALL_CHANGE:
                # 估计抖动通常只有几个采样；没有必要频繁搬动滤波器。
                self._pending_delay = None
                self._pending_votes = 0
                return

            if (
                self._pending_delay is not None
                and abs(candidate - self._pending_delay) <= 16
            ):
                self._pending_votes += 1
            else:
                self._pending_delay = candidate
                self._pending_votes = 1

            required_votes = (
                _DELAY_LOCKED_CONFIRM_VOTES
                if self._converged
                else _DELAY_CONFIRM_VOTES
            )
            if self._pending_votes >= required_votes:
                reset_filter = abs(candidate - current) > _DELAY_LARGE_CHANGE
                self._apply_delay(candidate, reset_filter)
                self._pending_delay = None
                self._pending_votes = 0
        except Exception:
            # 延迟估计失败不影响当前帧的基本处理。
            return

    def _process_chunk(self, mic: np.ndarray, mic_start: int) -> np.ndarray:
        b = int(mic.size)
        ref_end = mic_start + b - self._align_delay
        ref_start = ref_end - self.fft_size
        x = self._ref.read(ref_start, ref_end)

        mic_energy = float(np.dot(mic, mic))
        x_cur = x[self.fft_size - b :]
        x_energy = float(np.dot(x_cur, x_cur))
        x_rms = float(np.sqrt(x_energy / max(b, 1)))

        # 没有当前参考能量时，历史滤波器也不会产生输出；直接保留原始输入。
        if x_energy < 1e-10:
            self._ref_active = False
            return _quantize_int16(mic)
        self._ref_active = bool(x_rms >= _DELAY_MIN_RMS)

        # 延迟尚未对齐时不更新滤波器，避免把延迟回声拟合到错误抽头。
        if not self._delay_known:
            return _quantize_int16(mic)

        x_fft = np.fft.fft(x)
        y_fft = x_fft * self._h_freq
        y = np.fft.ifft(y_fft).real
        y_tail = y[self.fft_size - b :]
        residual = mic - y_tail

        err_energy = float(np.dot(residual, residual))
        y_energy = float(np.dot(y_tail, y_tail))

        # 简单双讲检测：滤波器已有明显回声输出，且麦克风能量显著高于
        # 估计回声能量时，认为近端语音正在加入，降低更新速度。
        near_energy = max(0.0, mic_energy - y_energy)
        near_fraction = near_energy / max(mic_energy, 1e-12)
        rho = 0.0
        denom_rho = np.sqrt(mic_energy * x_energy + 1e-12)
        if denom_rho > 1e-12:
            rho = abs(float(np.dot(mic, x_cur))) / denom_rho

        reference_active = x_rms >= _DELAY_MIN_RMS
        if (
            self._erle_db >= _DT_MIN_ERLE_DB
            and self._update_count >= 10
            and reference_active
            and y_energy > 0.12 * mic_energy
        ):
            if near_fraction > 0.42 or (rho < 0.18 and near_fraction > 0.30):
                self._dt_hits += 1
                self._dt_clear = 0
                if self._dt_hits >= _DT_HITS_TO_ACTIVE:
                    self._dt_active = True
            elif reference_active:
                # 参考停顿往往同时伴随近端音节间隙；不要把这些帧当作
                # “近端已消失”，也不要在停顿中清零双讲命中计数。
                self._dt_clear += 1
                self._dt_hits = max(0, self._dt_hits - 1)
                if self._dt_clear >= 4 and near_fraction < 0.22:
                    self._dt_active = False

        error_ratio = err_energy / max(mic_energy, 1e-12)
        if not reference_active:
            # 参考处于停顿/底噪时不根据麦克风噪声更新滤波器。
            mu = 0.0
        elif self._dt_active:
            mu = _MU_DOUBLE_TALK
        elif not self._converged:
            mu = _MU_INITIAL
        elif error_ratio > 0.45:
            # 回声路径变化或重新对齐后需要较快追赶；双讲时已被上面冻结。
            mu = _MU_RECOVER
        else:
            mu = _MU_TRACK

        if x_energy > 1e-9 and mu > 0.0:
            error_padded = np.zeros(self.fft_size, dtype=np.float64)
            error_padded[self.fft_size - b :] = residual
            error_fft = np.fft.fft(error_padded)

            # 频域块 NLMS：逐频点用平滑参考功率归一化，避免语音共振峰
            # 导致时域标量归一化在窄带成分上的特征值过大。
            power = self._freq_power
            power *= 0.90
            power += 0.10 * (np.abs(x_fft) ** 2)
            denominator = power + 1e-7

            frequency_update = (
                mu * np.conj(x_fft) * error_fft / denominator
            )
            updated = np.fft.ifft(self._h_freq + frequency_update).real

            if not np.all(np.isfinite(updated)):
                self._h.fill(0.0)
                self._h_freq = np.fft.fft(self._h, n=self.fft_size)
                self._freq_power.fill(1e-7)
            else:
                # 只保留因果滤波器长度，丢弃频域循环卷积的非因果尾部。
                self._h = np.ascontiguousarray(updated[: self.filter_len])
                peak_coeff = float(np.max(np.abs(self._h)))
                if peak_coeff > 1.6:
                    self._h *= 1.6 / peak_coeff
                coeff_norm = float(np.linalg.norm(self._h))
                if coeff_norm > 2.4:
                    self._h *= 2.4 / coeff_norm
                self._h_freq = np.fft.fft(self._h, n=self.fft_size)

            self._update_count += 1

        # 用最近约 200ms 的能量和估计 ERLE；双讲时残差包含近端能量，
        # 因此冻结统计，避免把近端语音误算成回声未消除。
        if (
            reference_active
            and not self._dt_active
            and mic_energy > 1e-5
        ):
            erle_decay = 0.90
            self._erle_mic_energy = (
                erle_decay * self._erle_mic_energy + mic_energy
            )
            self._erle_err_energy = (
                erle_decay * self._erle_err_energy
                + max(err_energy, 1e-12)
            )
            if self._erle_mic_energy > 1e-9:
                self._erle_db = float(
                    10.0
                    * np.log10(
                        self._erle_mic_energy
                        / max(self._erle_err_energy, 1e-12)
                    )
                )

        if (
            reference_active
            and not self._dt_active
            and mic_energy > 1e-5
            and error_ratio < 0.35
            and np.isfinite(self._erle_db)
            and self._erle_db >= _ERLE_CONVERGE_DB
        ):
            self._good_blocks += 1
            if (
                self._good_blocks >= _GOOD_BLOCKS_TO_LOCK
                and self._update_count >= 30
            ):
                # 收敛状态一旦建立就不因参考停顿而回退；真正的路径突变由
                # 下方连续高误差计数和显式延迟重估处理。
                self._converged = True
                self._delay_locked = True
        elif reference_active and not self._dt_active:
            # 只在参考真正发声但当前块仍明显未收敛时缓慢回退；静音停顿不计。
            self._good_blocks = max(0, self._good_blocks - 1)

        if (
            reference_active
            and not self._dt_active
            and error_ratio > 0.55
            and mic_energy > 1e-6
        ):
            self._poor_blocks += 1
            self._good_blocks = 0
            if self._poor_blocks >= 8 and self._converged:
                # 回声路径可能变化；恢复较快追赶。系数范数异常时先收缩，
                # 避免错误对齐状态下继续放大。
                self._converged = False
                if float(np.linalg.norm(self._h)) > 2.0:
                    self._h *= 2.0 / float(np.linalg.norm(self._h))
                    self._h_freq = np.fft.fft(self._h, n=self.fft_size)
                self._poor_blocks = 0
        else:
            self._poor_blocks = max(0, self._poor_blocks - 1)

        return _quantize_int16(residual)


# ----------------------------------------------------------------------
# 合成自检
# ----------------------------------------------------------------------
def _speech_like(
    n: int, sr: int = SR, seed: int = 0, peak: float = 0.12
) -> np.ndarray:
    """生成含共振峰、音节包络和停顿的类语音信号（不是白噪声）。"""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / sr

    f0 = (
        118.0
        + 14.0 * np.sin(2.0 * np.pi * 0.63 * t)
        + 5.0 * np.sin(2.0 * np.pi * 1.71 * t + 1.3)
    )
    phase = 2.0 * np.pi * np.cumsum(f0) / sr

    voiced = np.zeros(n, dtype=np.float64)
    for k in range(1, 13):
        amplitude = 1.0 / (k ** 1.12)
        voiced += amplitude * np.sin(k * phase + rng.uniform(0.0, 2.0 * np.pi))

    syllable = (
        0.5
        + 0.5
        * np.sin(
            2.0 * np.pi * 3.05 * t
            + 0.8 * np.sin(2.0 * np.pi * 0.27 * t)
        )
    ) ** 1.7
    gate = np.clip((syllable - 0.18) / 0.35, 0.0, 1.0)
    breath = rng.normal(0.0, 0.006, n)

    signal = voiced * gate + breath
    max_abs = float(np.max(np.abs(signal))) if n else 0.0
    if max_abs > 1e-12:
        signal /= max_abs
    return signal.astype(np.float64) * peak


def _add_room_echo(
    reference: np.ndarray,
    sr: int = SR,
    delay_ms: float = 140.0,
    gain: float = 0.5,
) -> np.ndarray:
    n = reference.size
    delay = int(round(sr * delay_ms / 1000.0))
    echo = np.zeros(n, dtype=np.float64)

    if delay < n:
        echo[delay:] += gain * reference[: n - delay]

    # 简单房间反射：延迟和衰减递增。
    reflections = ((21, 0.22), (43, 0.14), (68, 0.08))
    for offset_ms, reflection_gain in reflections:
        offset = delay + int(round(sr * offset_ms / 1000.0))
        if offset < n:
            echo[offset:] += reflection_gain * reference[: n - offset]
    return echo


def _process_blocks(
    ec: EchoCanceller,
    reference: np.ndarray,
    mic: np.ndarray,
    block: int = BLOCK,
) -> np.ndarray:
    out = np.empty(mic.size, dtype="<i2")
    for i in range(0, mic.size, block):
        j = min(i + block, mic.size)
        ref_end = min(j, reference.size)
        if ref_end > i:
            ec.push_reference(reference[i:ref_end])
        out[i:j] = ec.process(mic[i:j])
    return out


def _synthetic_check(ec: EchoCanceller, verbose: bool = False) -> tuple[bool, dict[str, Any]]:
    sr = ec.sr
    block = ec.block
    duration = 4.0
    n = int(sr * duration)
    rng = np.random.default_rng(1234)

    reference = _speech_like(n, sr=sr, seed=101)
    echo = _add_room_echo(reference, sr=sr, delay_ms=140.0, gain=0.5)
    mic = echo + rng.normal(0.0, 0.0015, n)

    out_i16 = _process_blocks(ec, reference, mic, block=block)
    out = out_i16.astype(np.float64) / 32768.0

    start = int(1.5 * sr)
    end = n - block
    mic_energy = float(np.dot(mic[start:end], mic[start:end]))
    out_energy = float(np.dot(out[start:end], out[start:end]))
    echo_energy = float(np.dot(echo[start:end], echo[start:end]))
    residual_ratio = out_energy / max(mic_energy, 1e-12)
    measured_erle = 10.0 * np.log10(
        (echo_energy + 1e-12) / max(out_energy, 1e-12)
    )

    # 无参考时不应损伤近端信号。
    near_duration = 0.8
    near = _speech_like(int(sr * near_duration), sr=sr, seed=202)
    ec_no_ref = EchoCanceller(sr=sr, block=block)
    near_out = _process_blocks(ec_no_ref, np.zeros(0), near, block=block)
    near_f = near_out.astype(np.float64) / 32768.0
    no_ref_ratio = float(
        np.dot(near_f, near_f) / max(np.dot(near, near), 1e-12)
    )

    # 双讲：后半段叠加另一路类语音。
    dt_duration = 4.0
    dt_n = int(sr * dt_duration)
    dt_ref = _speech_like(dt_n, sr=sr, seed=303)
    dt_echo = _add_room_echo(dt_ref, sr=sr, delay_ms=150.0, gain=0.5)
    dt_near = _speech_like(dt_n, sr=sr, seed=404)
    dt_mic = dt_echo + rng.normal(0.0, 0.0015, dt_n)
    split = dt_n // 2
    # 让近端与回声在双讲段具有可比能量，避免某一路因音节停顿主导指标。
    echo_rms = float(np.sqrt(np.mean(dt_echo[split:] ** 2) + 1e-12))
    near_rms = float(np.sqrt(np.mean(dt_near[split:] ** 2) + 1e-12))
    dt_near *= echo_rms / max(near_rms, 1e-12)
    dt_mic[split:] += dt_near[split:]

    dt_ec = EchoCanceller(sr=sr, block=block)
    dt_out_i16 = _process_blocks(dt_ec, dt_ref, dt_mic, block=block)
    dt_out = dt_out_i16.astype(np.float64) / 32768.0
    seg_start = split + int(0.35 * sr)
    seg_end = dt_n - block
    near_seg = dt_near[seg_start:seg_end]
    out_seg = dt_out[seg_start:seg_end]
    near_energy = float(np.dot(near_seg, near_seg))
    output_energy = float(np.dot(out_seg, out_seg))
    projection = float(np.dot(out_seg, near_seg) ** 2) / max(near_energy, 1e-12)
    near_keep_ratio = projection / max(near_energy, 1e-12)
    dt_mic_energy = float(np.dot(dt_mic[seg_start:seg_end], dt_mic[seg_start:seg_end]))
    dt_total_ratio = output_energy / max(dt_mic_energy, 1e-12)

    metrics = {
        "duration_s": duration,
        "residual_ratio": residual_ratio,
        "erle_db_measured": measured_erle,
        "erle_db_reported": float(ec.erle_db) if np.isfinite(ec.erle_db) else None,
        "delay_samples": int(ec.delay_samples),
        "delay_ms": float(ec.delay_samples) * 1000.0 / sr,
        "no_reference_energy_ratio": no_ref_ratio,
        "double_talk_near_keep_ratio": near_keep_ratio,
        "double_talk_output_to_mic_ratio": dt_total_ratio,
        "double_talk_output_to_near_energy": output_energy / max(near_energy, 1e-12),
        "blocks": int(ec.stats()["blocks"]),
    }

    ok = (
        residual_ratio <= 0.5
        and no_ref_ratio >= 0.8
        and measured_erle >= 6.0
    )

    if verbose:
        print(f"[aec] residual/mic energy ratio = {residual_ratio:.4f}")
        print(f"[aec] measured ERLE = {measured_erle:.2f} dB")
        print(f"[aec] estimated delay = {metrics['delay_ms']:.1f} ms")
        print(f"[aec] no-ref energy ratio = {no_ref_ratio:.4f}")
        print(f"[aec] double-talk near projection keep = {near_keep_ratio:.4f}")
        print(f"[aec] double-talk output/mic energy = {dt_total_ratio:.4f}")
        print(f"[aec] ok={ok}")
    return ok, metrics


def self_test(verbose: bool = False) -> tuple[bool, dict[str, Any]]:
    """用合成回声、无参考和双讲场景做离线自检。"""
    try:
        ec = EchoCanceller(sr=SR, block=BLOCK)
        return _synthetic_check(ec, verbose=verbose)
    except Exception as exc:
        if verbose:
            print(f"[aec] self_test failed: {type(exc).__name__}: {exc}")
        return False, {"error": f"{type(exc).__name__}: {exc}"}


# ----------------------------------------------------------------------
# 可选原生后端
# ----------------------------------------------------------------------
class _NativeEchoCanceller:
    """可选 speexdsp / webrtc-audio-processing 后端的统一适配层。"""

    def __init__(self, native: Any, sr: int, block: int, max_delay: int):
        self._native = native
        self.sr = int(sr)
        self.block = int(block)
        self._max_delay = int(max_delay)
        self._lock = threading.RLock()
        self._ref = _SampleRing(int(sr * _REF_RING_SECONDS))
        self._mic_count = 0
        self._blocks = 0
        self._delay = 0
        self._erle_db = float("nan")
        self._erle_mic_energy = 0.0
        self._erle_err_energy = 0.0
        self._converged = False
        self._push_method = None
        self._process_method = None
        self._reset_method = None
        self._detect_methods()

    def _detect_methods(self) -> None:
        for name in ("process", "echo_cancellation", "process_frame", "process_stream"):
            method = getattr(self._native, name, None)
            if callable(method):
                self._process_method = method
                break
        self._push_method = getattr(self._native, "push_reference", None)
        self._reset_method = getattr(self._native, "reset", None)

    @property
    def delay_samples(self) -> int:
        return self._delay

    @property
    def converged(self) -> bool:
        return self._converged

    @property
    def erle_db(self) -> float:
        return self._erle_db

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "blocks": self._blocks,
                "ref_samples": self._ref.total,
                "est_delay_ms": self._delay * 1000.0 / self.sr,
                "erle_db": self._erle_db if np.isfinite(self._erle_db) else None,
                "delay_samples": self._delay,
                "converged": self._converged,
                "backend": "native",
            }

    def reset(self) -> None:
        with self._lock:
            self._ref.reset()
            self._mic_count = 0
            self._blocks = 0
            self._delay = 0
            self._erle_db = float("nan")
            self._erle_mic_energy = 0.0
            self._erle_err_energy = 0.0
            self._converged = False
            if callable(self._reset_method):
                try:
                    self._reset_method()
                except Exception:
                    pass

    def push_reference(self, samples: Any) -> None:
        try:
            x = _to_float_samples(samples)
            if x.size:
                with self._lock:
                    self._ref.push(x)
        except Exception:
            pass

    def process(self, mic: Any) -> np.ndarray:
        try:
            mic_f = _to_float_samples(mic)
            if mic_f.size == 0:
                return np.empty(0, dtype="<i2")

            with self._lock:
                start = self._mic_count
                self._mic_count += mic_f.size
                self._blocks += 1
                ref_f = self._ref.read(start, start + mic_f.size)

            mic_i16 = _quantize_int16(mic_f)
            ref_i16 = _quantize_int16(ref_f)

            if self._process_method is None:
                return mic_i16

            result = None
            try:
                result = self._process_method(mic_i16, ref_i16)
            except Exception:
                try:
                    result = self._process_method(
                        mic_i16.tobytes(), ref_i16.tobytes()
                    )
                except Exception:
                    return mic_i16

            if isinstance(result, (tuple, list)):
                result = result[0]

            if isinstance(result, (bytes, bytearray)):
                out = np.frombuffer(bytes(result), dtype="<i2")
            else:
                out = np.asarray(result)
                if out.dtype.kind == "f":
                    out = _quantize_int16(out)
                else:
                    out = out.astype("<i2", copy=False)

            if out.size != mic_i16.size:
                return mic_i16
            return np.ascontiguousarray(out)
        except Exception:
            return _quantize_int16(_to_float_samples(mic))

    def cancel_bytes(self, mic_bytes: bytes) -> bytes:
        try:
            return self.process(mic_bytes).tobytes()
        except Exception:
            return bytes(mic_bytes)


def _try_create_native(
    sr: int, block: int, max_delay_ms: float, tail_ms: float
) -> _NativeEchoCanceller | None:
    max_delay = int(sr * max_delay_ms / 1000.0)
    filter_len = max_delay + int(sr * tail_ms / 1000.0)

    # speexdsp / speexdsp-python
    try:
        import speexdsp  # type: ignore

        cls = None
        for name in ("EchoCanceller", "EchoState", "SpeexEchoState"):
            cls = getattr(speexdsp, name, None)
            if cls is not None:
                break

        if cls is not None:
            obj = None
            attempts = (
                (block, filter_len, sr),
                (block, filter_len),
                (block,),
                dict(
                    frame_size=block,
                    filter_length=filter_len,
                    sample_rate=sr,
                ),
                dict(
                    frame_size=block,
                    filter_size=filter_len,
                    sampling_rate=sr,
                ),
            )
            for args in attempts:
                try:
                    if isinstance(args, dict):
                        obj = cls(**args)
                    else:
                        obj = cls(*args)
                    if obj is not None:
                        break
                except Exception:
                    obj = None

            if obj is not None:
                # 尝试设置采样率；不同绑定的方法名不一致，全部容错。
                for setter_name in (
                    "set_sampling_rate",
                    "set_sample_rate",
                    "sampling_rate",
                ):
                    setter = getattr(obj, setter_name, None)
                    try:
                        if callable(setter):
                            setter(sr)
                        elif setter is not None:
                            setter = sr
                    except Exception:
                        pass
                return _NativeEchoCanceller(obj, sr, block, max_delay)
    except Exception:
        pass

    # webrtc-audio-processing
    try:
        import webrtc_audio_processing  # type: ignore

        factory = getattr(webrtc_audio_processing, "AudioProcessing", None)
        if factory is None:
            factory = getattr(webrtc_audio_processing, "create", None)
        if callable(factory):
            obj = factory()
            if obj is not None:
                for init_name in ("initialize", "init", "set_sample_rate"):
                    init = getattr(obj, init_name, None)
                    if callable(init):
                        try:
                            init(sr)
                            break
                        except Exception:
                            pass
                return _NativeEchoCanceller(obj, sr, block, max_delay)
    except Exception:
        pass

    return None


def create_echo_canceller(**kw: Any) -> "EchoCanceller | _NativeEchoCanceller | None":
    """优先原生后端，失败或自检不通过时使用 NumPy 实现。

    任何异常都返回 None，由调用方降级到原有半双工逻辑。
    """
    try:
        sr = int(kw.get("sr", SR))
        block = int(kw.get("block", BLOCK))
        max_delay_ms = float(kw.get("max_delay_ms", 350.0))
        tail_ms = float(kw.get("tail_ms", 96.0))

        native = None
        try:
            native = _try_create_native(
                sr, block, max_delay_ms, tail_ms
            )
        except Exception:
            native = None

        if native is not None:
            try:
                ok, _ = _synthetic_check(native)
                if ok:
                    try:
                        native.reset()
                    except Exception:
                        pass
                    return native
            except Exception:
                pass

        ec = EchoCanceller(
            sr=sr,
            block=block,
            max_delay_ms=max_delay_ms,
            tail_ms=tail_ms,
        )
        ok, _ = _synthetic_check(ec, verbose=False)
        if ok:
            # 2027-01-02: the self-check ran synthetic audio through THIS instance - hand back a clean
            # canceller (fresh buffers, zero filter, converged=False) so the caller starts from silence.
            try:
                ec.reset()
            except Exception:
                pass
            return ec
    except Exception:
        return None
    return None
