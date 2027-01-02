# -*- coding: utf-8 -*-
"""Skydive 语音层：麦克风 VAD 拾音 + AstraTTS-next 流式播报。

- 麦克风：pyaudiowpatch (WASAPI loopback 不需要，直接 MME/DirectSound 输入) +
  webrtcvad 端点检测，说完一句自动切分送指令层
- TTS：AstraTTS-next 流式端点 /api/tts/predict-stream，PCM float32@32k
  边收边播（sounddevice OutputStream），首块 ~0.28s
- 播报与拾音互不阻塞：say() 入播报队列，拾音线程始终在听
"""
import queue
import threading
import time
import urllib.parse
import urllib.request
from typing import Callable, Optional

import numpy as np

import config

try:
    import sounddevice as sd
except ImportError:
    sd = None

try:
    import webrtcvad
except ImportError:
    webrtcvad = None


def _find_device(hint: str, kind: str):
    """按名字模糊匹配设备索引。kind: 'input'|'output'。"""
    if sd is None:
        return None
    try:
        devs = sd.query_devices()
    except Exception:
        return None
    best = None
    for i, d in enumerate(devs):
        if hint.lower() in d.get("name", "").lower():
            ch = d.get("max_input_channels" if kind == "input" else "max_output_channels", 0)
            if ch > 0:
                best = i
                if "USB" in d.get("name", ""):
                    break  # 优先 USB 设备
    return best


def _auto_output_device():
    """自动选择输出设备。优先级：名字含'耳机' > 名字含 USB > 普通耳机/扬声器 > 其他非 HDMI。
    用户实际戴 USB 耳机；显示器音箱/扬声器（FiiO K7 等）排后，HDMI/虚拟设备排除。"""
    if sd is None:
        return None
    try:
        devs = sd.query_devices()
    except Exception:
        return None
    bad = ("hdmi", "nvidia high definition", "virtual", "sound mapper", "spdif", "vdvad")
    earphone = None     # 名字含"耳机"（最优先，含 USB 耳机）
    usb = None          # USB 输出设备
    spk = None          # 普通扬声器
    fallback = None
    for i, d in enumerate(devs):
        if d.get("max_output_channels", 0) <= 0:
            continue
        low = d.get("name", "").lower()
        if any(b in low for b in bad):
            continue
        if "耳机" in low and earphone is None:
            earphone = i
        elif "usb" in low and usb is None:
            usb = i
        elif any(g in low for g in ("扬声器", "speaker", "headphone", "headset")) and spk is None:
            spk = i
        elif fallback is None:
            fallback = i
    for cand in (earphone, usb, spk, fallback):
        if cand is not None:
            return cand
    return None


def list_output_devices():
    """列出可用输出设备 [{index,name,is_default}]。"""
    if sd is None:
        return []
    try:
        devs = sd.query_devices()
        default_out = sd.default.device[1]
        out = []
        for i, d in enumerate(devs):
            if d.get("max_output_channels", 0) > 0:
                out.append({"index": i, "name": d["name"], "is_default": i == default_out})
        return out
    except Exception:
        return []


def list_input_devices():
    if sd is None:
        return []
    try:
        devs = sd.query_devices()
        default_in = sd.default.device[0]
        out = []
        for i, d in enumerate(devs):
            if d.get("max_input_channels", 0) > 0:
                out.append({"index": i, "name": d["name"], "is_default": i == default_in})
        return out
    except Exception:
        return []


class TTSEngine:
    """AstraTTS-next 流式合成 + 播放。"""

    def __init__(self, base_url=None, avatar=None, speed=None, device=None, volume=1.0):
        if sd is None:
            raise RuntimeError("sounddevice 未安装")
        self.base = (base_url or config.TTS_URL).rstrip("/")
        self.avatar = avatar or config.TTS_AVATAR
        self.speed = speed or config.TTS_SPEED
        self.volume = float(volume)
        # 设备选择优先级：显式指定 > 自动路由 > 配置提示
        self.device = device if device is not None else _auto_output_device()
        if self.device is None:
            self.device = _find_device(config.SPK_DEVICE_HINT, "output")
        self._q = queue.Queue()
        self._stream = None
        self._running = False
        self._thread = None
        self._speaking = threading.Event()
        self._playback_until = 0.0   # 半双工保持期：播报结束后再 hold 一段时间
        self._cancel = threading.Event()  # 取消当前播报（用户开口打断）
        self._speak_start = 0.0           # 当前播报开始时间（打断静默期用）
        self.stats = {"say_calls": 0, "first_chunk_ms": [], "total_ms": []}

    def cancel_current(self):
        """请求取消当前播报：_speak 收流循环会安全提前退出（不 abort 流，保持流健康）。"""
        self._cancel.set()
        # 清空播报队列里未开始的条目
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass

    def set_volume(self, v):
        self.volume = float(max(0.0, min(2.0, v)))

    def set_device(self, idx):
        self.device = idx
        # 重建流
        if self._stream is not None:
            try:
                self._stream.abort()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._running:
            self._open_stream()

    def _open_stream(self):
        self._stream = sd.OutputStream(
            samplerate=32000, channels=1, dtype="float32",
            device=self.device, blocksize=1600,
        )
        self._stream.start()

    def speaking_now(self) -> bool:
        """当前是否正在播报（不含队列等待）。用于打断判定。"""
        return self._speaking.is_set()

    def start(self):
        self._open_stream()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="skydive-tts")
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self._stream:
            try:
                self._stream.abort()
                self._stream.close()
            except Exception:
                pass

    def say(self, text: str, priority=False):
        """文本入播报队列（非阻塞）。"""
        text = (text or "").strip()
        if not text:
            return
        self.stats["say_calls"] += 1
        self._q.put((text, priority))
        # 兜底：若 _loop 消费线程已死（异常退出），起线程合成，保证播报不丢且不阻塞调用方
        if self._thread is not None and not self._thread.is_alive():
            threading.Thread(target=self._safe_speak, args=(text,), daemon=True).start()

    def _safe_speak(self, text):
        try:
            self._speak(text)
        except Exception as e:
            print("[tts] 兜底合成失败: %s" % e)

    def say_blocking(self, text: str, timeout=30):
        """入队并等待播报完成（用于需要同步确认的场景）。"""
        self.say(text)
        t0 = time.time()
        while self.is_speaking() and time.time() - t0 < timeout:
            time.sleep(0.1)

    def _loop(self):
        while self._running:
            try:
                text, _ = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            self._speak(text)

    def _speak(self, text):
        params = urllib.parse.urlencode({"text": text, "avatarId": self.avatar, "speed": self.speed})
        url = self.base + "/api/tts/predict-stream?" + params
        self._cancel.clear()
        self._speaking.set()
        t0 = time.time()
        self._speak_start = t0
        first = None
        cancelled = False
        fetch_err = None

        # AstraTTS 服务端按 StreamingChunkSize=8 推理，每 100~400ms 才吐出一块
        # 224~288ms 音频；旧逻辑「收到 32ms 就立刻写声卡」会频繁 underrun，听感一顿一顿。
        # 改为「收流线程 + 抖动缓冲」：攒够 PREBUF 再起播，起播后按 50ms 匀速喂声卡。
        q = queue.Queue()

        def _fetch():
            try:
                req = urllib.request.Request(url)
                with urllib.request.urlopen(req, timeout=60) as r:
                    for chunk in _iter_pcm_chunks(r):
                        if chunk:
                            q.put(chunk)
            except Exception as e:
                q.put(("ERR", e))
            finally:
                q.put(None)

        threading.Thread(target=_fetch, daemon=True, name="skydive-tts-fetch").start()

        PREBUF_SAMPLES = int(32000 * 0.60)   # 600ms 起播缓冲，覆盖服务端常见推理间隙
        PLAY_SAMPLES = 1600                  # 50ms，与 OutputStream blocksize 一致
        buf = bytearray()
        eof = False
        started = False
        try:
            while True:
                if self._cancel.is_set():
                    cancelled = True
                    break
                # 先排空已到达的网络块
                while True:
                    try:
                        item = q.get_nowait()
                    except queue.Empty:
                        break
                    if item is None:
                        eof = True
                        break
                    if isinstance(item, tuple) and item and item[0] == "ERR":
                        fetch_err = item[1]
                        eof = True
                        break
                    buf.extend(item)

                if not started and (len(buf) // 4 >= PREBUF_SAMPLES or eof):
                    if len(buf) < 4:
                        break
                    started = True
                    first = (time.time() - t0) * 1000
                    self.stats["first_chunk_ms"].append(first)
                    if len(self.stats["first_chunk_ms"]) > 100:
                        self.stats["first_chunk_ms"] = self.stats["first_chunk_ms"][-100:]

                # 起播后按 50ms 匀速连续喂声卡，直到缓冲不足一块
                while started and len(buf) >= PLAY_SAMPLES * 4:
                    arr = np.frombuffer(bytes(buf[:PLAY_SAMPLES * 4]), dtype=np.float32)
                    if self.volume != 1.0:
                        arr = arr * self.volume
                    try:
                        self._stream.write(arr.reshape(-1, 1))
                    except Exception:
                        # 流已停（设备切换等），跳过写入不崩
                        pass
                    del buf[:PLAY_SAMPLES * 4]
                    if self._cancel.is_set():
                        cancelled = True
                        break
                if cancelled:
                    break

                if eof:
                    if len(buf) >= 4:
                        arr = np.frombuffer(bytes(buf), dtype=np.float32)
                        if self.volume != 1.0:
                            arr = arr * self.volume
                        pad = np.zeros(max(0, PLAY_SAMPLES - len(arr)), dtype=np.float32)
                        try:
                            self._stream.write(np.concatenate([arr, pad]).reshape(-1, 1))
                        except Exception:
                            pass
                        del buf[:]
                    break

                # 仅当缓冲不足以喂下一块（或尚未起播）时才阻塞等网络
                if not started or len(buf) < PLAY_SAMPLES * 4:
                    try:
                        item = q.get(timeout=0.05)
                        if item is None:
                            eof = True
                        elif isinstance(item, tuple) and item and item[0] == "ERR":
                            fetch_err = item[1]
                            eof = True
                        else:
                            buf.extend(item)
                    except queue.Empty:
                        pass
        except Exception as e:
            print("[tts] 合成失败: %s" % e)
        finally:
            if fetch_err is not None:
                print("[tts] 收流异常: %s" % fetch_err, flush=True)
            self._speaking.clear()
            self._cancel.clear()
            # 半双工保持期：sounddevice 缓冲里还有余音，再 hold 0.8s
            self._playback_until = time.time() + 0.8
            dt = (time.time() - t0) * 1000
            tag = "播报取消" if cancelled else "播报完成"
            print("[tts] %s %r 起播=%.0fms 总=%.0fms" %
                  (tag, text[:12], first if first else -1, dt), flush=True)
            self.stats["total_ms"].append(dt)
            if len(self.stats["total_ms"]) > 100:
                self.stats["total_ms"] = self.stats["total_ms"][-100:]

    def is_speaking(self):
        # 播报中 / 队列非空 / 半双工保持期内（防 TTS 余音被麦克风拾取）
        if time.time() < self._playback_until:
            return True
        return self._speaking.is_set() or not self._q.empty()


def _iter_pcm_chunks(resp):
    """从 HTTP 响应迭代读取 PCM 块。AstraTTS 返回连续 float32 字节流。"""
    # 短读块（4KB=125ms 音频）：首块更快出声，播放更跟手。
    BLOCK = 4096
    while True:
        data = resp.read(BLOCK)
        if not data:
            break
        yield data


class MicListener:
    """麦克风 VAD 拾音。检测一句话结束 -> 回调 on_speech(pcm_int16_bytes, sr)。

    实现：16k 单声道输入，webrtcvad 逐帧判停。
    - 语音起始：连续 N 帧有声
    - 语音结束：连续 M ms 静音
    - 最长一句上限 max_speech_s 秒强制切断
    """

    def __init__(self, on_speech: Callable[[bytes, int], None],
                 device=None, sr=None, aggressiveness=None,
                 mute_check: Optional[Callable[[], bool]] = None,
                 energy_cb: Optional[Callable[[float], None]] = None,
                 aec=None,
                 on_barge_signal: Optional[Callable[[], None]] = None,
                 on_partial: Optional[Callable[[bytes], None]] = None,
                 partial_interval_s: float = 0.2,
                 partial_window_s: float = 2.5):
        if sd is None or webrtcvad is None:
            raise RuntimeError("sounddevice / webrtcvad 未安装")
        self.on_speech = on_speech
        # 半双工保护：TTS 播报期间返回 True，拾音线程跳过帧（防自听干扰）
        self.mute_check = mute_check
        # 能量回调（每音频块一次）：供打断检测用，播报期间也持续上报
        self.energy_cb = energy_cb
        # 2027-01-02 真全双工：aec 是回声消除器（push_reference 由 TTS 播放层喂参考，
        # cancel_bytes(mic)->residual）。给了 aec 就进入全双工：播报期间不再屏蔽麦克风，
        # VAD / 能量 / 能量门限全部作用在「残余信号」上；自听回声被消掉，用户插话保留。
        # aec 为 None 时行为与旧半双工完全一致。
        self.aec = aec
        # 全双工呛声信号：TTS 播报中残余信号能量超门限（用户开口说话）→ 立即回调（停播报，<150ms）
        self.on_barge_signal = on_barge_signal
        self.barge_gate = 120.0          # 残余信号 RMS 门限（int16）
        self.near_factor = 2.2           # 播报中：残余 RMS 须 ≥ max(barge_gate, near_factor×回声尾巴底噪) 才算近端说话
        self.floor_boot_n = 8            # 底噪 bootstrap：收敛后前 N 个参考活跃块取中位数
        self._res_floor = None           # 自适应回声尾巴底噪（RMS int16）
        self._floor_buf = []
        self._barge_hits = 0
        self._barge_active = False
        self._barge_fired_t = 0.0
        # 流式 partial：滚动保留最近 partial_window_s 的残余音频，每 partial_interval_s 回调一次
        self.on_partial = on_partial
        self.partial_interval_s = float(partial_interval_s)
        self.partial_window_s = float(partial_window_s)
        self._partial_buf = []
        self._partial_last_t = 0.0
        self._speech_recent_t = 0.0
        self.sr = sr or config.AUDIO_SR
        self.device = device if device is not None else _find_device(config.MIC_DEVICE_HINT, "input")
        self.vad = webrtcvad.Vad(aggressiveness if aggressiveness is not None else config.VAD_AGGRESSIVENESS)
        self.frame_ms = config.VAD_FRAME_MS
        self.frame_len = int(self.sr * self.frame_ms / 1000)  # 样本数
        # 能量门限：int16 RMS 低于此值视为余音/环境音，不送 ASR（正常说话远高于此）
        self.energy_gate = getattr(config, "MIC_ENERGY_GATE", 150)
        self._peak_energy = 0.0  # 运行峰值能量，用于自适应放开门限
        self._running = False
        self._thread = None
        self._pad_frames = max(1, config.VAD_SPEECH_PAD_MS // self.frame_ms)
        self._stop_silence_frames = max(1, config.VAD_SILENCE_STOP_MS // self.frame_ms)
        self._max_speech_s = 20.0
        self.stats = {"sentences": 0, "barge_signals": 0, "partials": 0,
                      "full_duplex": bool(aec is not None), "echo_tail_blocks": 0}

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="skydive-mic")
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)

    def set_device(self, idx):
        """切换麦克风输入设备（重启拾音线程）。"""
        self.device = idx
        if self._running:
            self.stop()
            self.start()

    def set_gate(self, v):
        self.energy_gate = float(v)

    def _loop(self):
        ring_pad = []   # 语音开始前的缓冲帧
        speech = []     # 当前句的帧
        in_speech = False
        silence_run = 0
        speech_start = 0.0

        def on_audio(indata, frames, _time_info, status):
            nonlocal in_speech, silence_run, speech_start, ring_pad, speech
            if not self._running:
                return
            mono0 = indata[:, 0] if indata.ndim > 1 else indata
            raw0 = mono0.tobytes()
            tts_busy = bool(self.mute_check and self.mute_check())
            if self.aec is not None:
                # ---- 真全双工：麦克风常开，先过 AEC 得到残余信号（消掉 TTS 自听回声） ----
                try:
                    proc = self.aec.cancel_bytes(raw0)
                except Exception:
                    proc = raw0
                if proc is None:
                    proc = raw0
                if self.energy_cb is not None:
                    try:
                        self.energy_cb(self._energy(proc))
                    except Exception:
                        pass
                now = time.time()
                # (0) 回声尾巴守卫（2027-01-02 实测）：AEC 收敛后残余能量只剩混合的 ~6%（ERLE≈13-15 dB），
                # 但 webrtcvad 仍会把这种低电平(-46dB)语音状残余判成"说话"，且残余基准随播放音量变化。
                # 规则：播报中只有 AEC 已收敛、且残余 RMS 明显高于"回声尾巴底噪"（自适应中位数底噪 × near_factor）
                # 才算用户近端开口；否则当回声尾巴丢弃：不报 barge、不进 VAD/partial → 0 条回声被转成用户句子。
                # 底噪 floor：每次播报从收敛后的前 floor_boot_n 个参考活跃块取中位数做 bootstrap，之后只在
                # "判为尾巴"的参考活跃块上做慢速 EMA（判为近端时冻结，避免把用户声音学进底噪）。
                echo_tail = False
                if tts_busy:
                    try:
                        res_rms = self._energy(proc)
                        stats_fn = getattr(self.aec, "stats", None)
                        if not callable(stats_fn):
                            # 理想化假 AEC（无 stats，如测试替身）：残余即近端，不需要回声尾巴守卫
                            echo_tail = False
                            self._res_floor = None
                            self._floor_buf = []
                        else:
                            ast = stats_fn()
                            converged = bool(ast.get("converged", getattr(self.aec, "converged", False)))
                            ref_active = bool(ast.get("ref_active", True))
                            if not converged:
                                echo_tail = True
                            else:
                                if self._res_floor is None:
                                    if ref_active and res_rms > 0:
                                        self._floor_buf.append(res_rms)
                                        if len(self._floor_buf) >= self.floor_boot_n:
                                            self._res_floor = float(np.median(self._floor_buf))
                                    near_i = False
                                else:
                                    thr = max(self.barge_gate, self.near_factor * self._res_floor)
                                    near_i = (res_rms >= thr) and (res_rms >= self.barge_gate)
                                    if ref_active and not near_i:
                                        self._res_floor = 0.92 * self._res_floor + 0.08 * res_rms
                                echo_tail = not near_i
                    except Exception:
                        echo_tail = False
                    if echo_tail:
                        self.stats["echo_tail_blocks"] = self.stats.get("echo_tail_blocks", 0) + 1
                else:
                    self._res_floor = None
                    self._floor_buf = []
                # (a) 播报中残余语音能量超过门限 -> 呛声信号（立即停播报），一次爆发只报一次
                if self.on_barge_signal is not None:
                    if tts_busy:
                        if self._barge_active and (now - self._barge_fired_t) > 0.35:
                            self._barge_active = False      # previous burst is over: re-arm
                            self._barge_hits = 0
                        try:
                            e_res = 0.0 if echo_tail else self._energy(proc)
                        except Exception:
                            e_res = 0.0
                        if e_res >= self.barge_gate:
                            self._barge_hits += 1
                            if self._barge_hits >= 2 and not self._barge_active:
                                self._barge_active = True
                                self._barge_fired_t = now
                                self.stats["barge_signals"] += 1
                                try:
                                    self.on_barge_signal()
                                except Exception as e:
                                    print("[mic] on_barge_signal 回调失败: %s" % e)
                        elif not self._barge_active:
                            self._barge_hits = 0
                    else:
                        self._barge_active = False
                        self._barge_hits = 0
                if echo_tail:
                    # 残余只是回声尾巴：和半双工一样丢弃本块（不进 VAD、不发 partial、不攒句子）
                    in_speech = False
                    speech = []
                    ring_pad = []
                    silence_run = 0
                    return
                mono = np.frombuffer(proc, dtype=np.int16)
                raw = proc
            else:
                # 能量上报（始终上报，供打断检测；去抖由回调侧处理）
                if self.energy_cb is not None:
                    try:
                        e = float(np.sqrt(np.mean(mono0.astype(np.float64) ** 2)))
                        self.energy_cb(e)
                    except Exception:
                        pass
                if tts_busy:
                    # TTS 播报中：半双工。默认丢弃本块；若设置了 _barge_cb（Skydive2 语聊的抢话缓冲），
                    # 则把本块交给回调记录，播报结束后补送，避免「后半句被吞」。
                    if getattr(self, "_barge_cb", None) is not None:
                        try:
                            self._barge_cb(raw0)
                        except Exception:
                            pass
                    in_speech = False
                    speech = []
                    ring_pad = []
                    silence_run = 0
                    return
                mono = mono0
                raw = raw0
                now = time.time()
            # 按帧长切分（输入块可能不等于帧长，这里按字节重新切）
            flen = self.frame_len * 2  # int16
            for i in range(0, len(raw) - flen + 1, flen):
                frame = raw[i:i + flen]
                try:
                    is_speech = self.vad.is_speech(frame, self.sr)
                except Exception:
                    is_speech = False
                # (b) 流式 partial：滚动窗口 + 节流回调（只上报，不分类不迁移回合状态）
                if self.on_partial is not None:
                    self._partial_buf.append((now, frame))
                    keep = int(self.partial_window_s * 1000 / self.frame_ms) + 2
                    while len(self._partial_buf) > keep:
                        self._partial_buf.pop(0)
                    try:
                        if is_speech or self._energy(frame) >= self.barge_gate:
                            self._speech_recent_t = now
                    except Exception:
                        pass
                    if (now - self._partial_last_t) >= self.partial_interval_s and \
                       (now - self._speech_recent_t) <= 1.0 and self._partial_buf:
                        self._partial_last_t = now
                        self.stats["partials"] += 1
                        try:
                            self.on_partial(b"".join(f for (_t, f) in self._partial_buf))
                        except Exception:
                            pass

                if not in_speech:
                    ring_pad.append(frame)
                    if len(ring_pad) > self._pad_frames:
                        ring_pad.pop(0)
                    if is_speech:
                        in_speech = True
                        speech = list(ring_pad)  # 含前置缓冲
                        speech_start = time.time()
                        ring_pad = []
                        silence_run = 0
                else:
                    speech.append(frame)
                    if is_speech:
                        silence_run = 0
                    else:
                        silence_run += 1
                    # 句尾判定
                    if silence_run >= self._stop_silence_frames or \
                       time.time() - speech_start > self._max_speech_s:
                        pcm = b"".join(speech)
                        in_speech = False
                        speech = []
                        silence_run = 0
                        # 去掉尾部静音缓冲再回调
                        trimmed = self._trim_silence(pcm)
                        # 最短时长 0.28s（防鼠标/键盘单次爆音触发），再按能量门限过滤
                        min_bytes = int(self.sr * 0.28) * 2
                        if len(trimmed) >= min_bytes and len(trimmed) > self.frame_len * 2:
                            en = self._energy(trimmed)
                            # 自适应门限：VAD 已触发但能量低于固定门限时，
                            # 用运行峰值放开门限（解决麦克风音量偏低问题）
                            gate = max(self.energy_gate, self._peak_energy * 0.35)
                            if en >= gate:
                                # 2026-12-27: 计数移到能量过滤通过之后——噪音触发 VAD 但被
                                # 门限丢弃的"伪句"不再计入 sentences（否则 25 次/秒的误触发
                                # 会把统计刷爆，用户界面显示语聊在疯狂响应，实际全被丢弃）。
                                self.stats["sentences"] += 1
                                self._peak_energy = max(self._peak_energy, en)
                                try:
                                    self.on_speech(trimmed, self.sr)
                                except Exception as e:
                                    print("[mic] on_speech 回调失败: %s" % e)
                            # 否则 = TTS 余音/环境音，丢弃（不计入 sentences）

        # sounddevice.InputStream 回调在独立线程，阻塞写会拖慢拾音
        try:
            with sd.InputStream(samplerate=self.sr, channels=1, dtype="int16",
                               device=self.device, blocksize=self.frame_len,
                               callback=on_audio):
                while self._running:
                    time.sleep(0.2)
        except Exception as e:
            print("[mic] 输入流错误: %s" % e)

    @staticmethod
    def _energy(pcm: bytes) -> float:
        """int16 PCM 的 RMS 能量。"""
        arr = np.frombuffer(pcm, dtype=np.int16)
        if len(arr) == 0:
            return 0.0
        return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))

    def _trim_silence(self, pcm: bytes) -> bytes:
        """去掉句尾连续静音帧。"""
        flen = self.frame_len * 2
        frames = [pcm[i:i + flen] for i in range(0, len(pcm) - flen + 1, flen)]
        while frames:
            try:
                if self.vad.is_speech(frames[-1], self.sr):
                    break
            except Exception:
                break
            frames.pop()
        return b"".join(frames)


class VoiceIO:
    """语音层门面：拾音 -> 文本（ASR 回调）-> 指令层；TTS 播报。

    ASR 由外部注入（faster-whisper 等），未注入时语音指令走占位。
    call_mode：语音通话模式。开启后识别结果自动送对话（basalt 理解+TTS 回复），
    半双工：TTS 播报期间麦克风静音（mute_check 已保证），说完一句自动应答。
    """

    def __init__(self, bus, tts: TTSEngine, asr=None, on_text=None, speed=None,
                 energy_cb=None):
        self.bus = bus
        self.tts = tts
        self.asr = asr          # callable(pcm_bytes, sr) -> str
        self.on_text = on_text  # callable(text, source)
        self.mic = MicListener(self._on_sentence, mute_check=tts.is_speaking,
                               energy_cb=energy_cb)
        self._running = False
        self.call_mode = False  # 语音通话模式开关
        if speed:
            self.tts.speed = speed

    def start(self):
        self.mic.start()
        self._running = True

    def stop(self):
        self._running = False
        self.mic.stop()

    def say(self, text):
        self.tts.say(text)

    def set_call_mode(self, on: bool):
        self.call_mode = bool(on)
        # 进入通话模式先打个招呼（say 已异步化，不阻塞调用方）
        if self.call_mode:
            self.tts.say("语音通话已开启，请讲。", priority=True)

    def _on_sentence(self, pcm: bytes, sr: int):
        if self.asr is None:
            # 尝试远程 ASR 子进程（asr_server.py）
            try:
                import asr as _asr
                if _asr.server_ready():
                    self.asr = _asr.RemoteASR()
                    print("[voice] 已连接远程 ASR 子进程", flush=True)
                else:
                    print("[voice] 收到语音但无 ASR（%d 字节），忽略。" % len(pcm))
                    return
            except Exception:
                print("[voice] 收到语音但无 ASR（%d 字节），忽略。" % len(pcm))
                return
        try:
            # asr 可能是对象（有 .transcribe）或函数
            if hasattr(self.asr, "transcribe"):
                text = self.asr.transcribe(pcm, sr)
            else:
                text = self.asr(pcm, sr)
        except Exception as e:
            print("[voice] ASR 失败: %s" % e)
            return
        text = (text or "").strip()
        if not text:
            return
        # 进聊天框/决策层前的最后一道幻听拦截（即使服务端未重启也兜底）
        try:
            import asr as _asr_mod
            if _asr_mod.is_hallucination(text):
                print("[voice] 拦截幻听句（不入对话、不播报）: %s" % text, flush=True)
                return
        except Exception:
            pass
        print("[voice] 识别: %s" % text)
        # 语音输入区钩子（仅用户语音转写）
        if getattr(self, "on_recognized", None):
            try:
                self.on_recognized(text)
            except Exception:
                pass
        # 统一送 on_text（source 标记通道；通话模式与否由 main 的 _on_text 区分）
        if self.on_text:
            self.on_text(text, "voice_call" if self.call_mode else "voice")
