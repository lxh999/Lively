# -*- coding: utf-8 -*-
"""Skydive ASR：faster-whisper（ctranslate2 int8 推理，纯本地）。

模型目录默认 D:/Skydive/models/whisper-small（Systran/faster-whisper-small）。
首次使用若模型不存在，用 _dl_model.py 下载。
"""
import json
import os
import urllib.request

import numpy as np

import config

# 模型固定放 D:/Skydive/models（exe 在 dist/ 下也能找到，不随 frozen ROOT 变）
_SKYDIVE_ROOT = r"D:\Skydive"
MODEL_DIR = os.path.join(_SKYDIVE_ROOT, "models", "whisper-small")
ASR_SERVER = "http://127.0.0.1:5001"

# Whisper 在非语音段（白噪/风扇/游戏声/余音）上的经典字幕幻听句。
# 只用具体复合特征匹配，普通指令（如单独说“转发链接”“字幕”）绝不误杀。
import re
_HALLUCINATION_PATTERNS = [
    re.compile(r"请[点點]赞|点[点]*赞.{0,8}订阅|订阅.{0,8}(转发|打赏)|打赏支持"),
    re.compile(r"明镜.{0,8}点点|点点栏目|索兰娅|zither\s*harp", re.I),
    re.compile(r"字幕\s*(?:by|君|製作|制作|by\s*)", re.I),
    re.compile(r"优优独播|感[谢謝](?:收看|观看)|謝謝(?:收看|觀看)|谢谢(?:收看|观看)"),
]


def is_hallucination(text: str) -> bool:
    """纯函数：判定是否为 Whisper 典型非语音幻听/纯垃圾输出。真指令返回 False。"""
    t = (text or "").strip()
    if not t:
        return False
    for pat in _HALLUCINATION_PATTERNS:
        if pat.search(t):
            return True
    # 去掉标点后只剩同一个字重复 4 次以上（如“啊啊啊啊啊啊”）视为退化幻听
    compact = re.sub(r"[\s\W_]+", "", t, flags=re.UNICODE)
    if len(compact) >= 4 and len(set(compact)) == 1:
        return True
    return False


def energy_precheck(arr: np.ndarray, sr: int = 16000) -> bool:
    """纯函数：输入音频（float32，幅度 -1..1）能量与有效发声占比预筛。

    拦截：过短片段(<0.28s)、极低能量底噪、单个爆音后全是静音（有效帧占比<20%）。
    """
    if arr is None or arr.size < int(sr * 0.28):
        return False
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if rms * 32768.0 < 180.0:
        return False
    flen = int(sr * 0.02)          # 20ms 一帧
    if flen <= 0:
        return True
    n = arr.size // flen
    if n <= 0:
        return False
    frames = arr[:n * flen].reshape(n, flen)
    frms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    peak = float(frms.max()) if len(frms) else 0.0
    if peak <= 0:
        return False
    active_ratio = float(np.mean(frms >= 0.25 * peak))
    return active_ratio >= 0.20


def _model_dirs():
    return [os.path.join(_SKYDIVE_ROOT, "models", d)
            for d in ("whisper-medium", "whisper-small")]


def model_ready() -> bool:
    for d in _model_dirs():
        if os.path.exists(os.path.join(d, "model.bin")):
            return True
    return False


def best_model_dir():
    for d in _model_dirs():
        if os.path.exists(os.path.join(d, "model.bin")):
            return d
    return MODEL_DIR


def preferred_model_dir():
    """ASR 首选模型：small（快）。语音通话场景 small 够用，medium 太慢。"""
    d = os.path.join(_SKYDIVE_ROOT, "models", "whisper-small")
    if os.path.exists(os.path.join(d, "model.bin")):
        return d
    return best_model_dir()


def server_ready(timeout=1.0) -> bool:
    """ASR 子进程服务是否在线。"""
    try:
        urllib.request.urlopen(ASR_SERVER + "/ping", timeout=timeout)
        return True
    except Exception:
        # 405/404 也算在线（服务在跑但没 /ping）
        return False


class RemoteASR:
    """调 asr_server.py 子进程（exe 无 whisper 环境时用）。"""

    def __init__(self, base=ASR_SERVER):
        self.base = base

    def transcribe(self, pcm: bytes, sr: int = 16000) -> str:
        url = self.base + "/asr"
        if sr != 16000:
            url += "?sr=%d" % sr
        req = urllib.request.Request(url, data=pcm,
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode())
        txt = (d.get("text", "") or "").strip()
        if is_hallucination(txt):
            print("[asr] 拦截远程幻听句: %s" % txt, flush=True)
            return ""
        return txt


class WhisperASR:
    """faster-whisper 推理封装。transcribe(pcm_int16_16k) -> str。"""

    def __init__(self, model_dir=MODEL_DIR, device="cpu", compute_type="int8",
                 beam_size=5, language="zh"):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model_dir, device=device, compute_type=compute_type)
        from faster_whisper.vad import VadOptions
        # 只用于判定是否含人声（不拿它剪音频，避免剪断字间停顿伤识别准确率）
        self._vad_opts = VadOptions(threshold=0.5, min_speech_duration_ms=220,
                                    min_silence_duration_ms=400, speech_pad_ms=150)
        self.beam_size = beam_size
        self.language = language

    def transcribe(self, pcm: bytes, sr: int = 16000) -> str:
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if sr != 16000:
            # 抗混叠重采样（优先 scipy 多相重采样；缺失时退回线性插值）
            try:
                from math import gcd
                from scipy.signal import resample_poly
                g = gcd(int(sr), 16000)
                arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
            except Exception:
                n = max(1, int(len(arr) * 16000 / sr))
                arr = np.interp(np.linspace(0, len(arr) - 1, n), np.arange(len(arr)), arr).astype(np.float32)
        if not energy_precheck(arr, 16000):
            return ""
        # 四层防幻听（全部本地离线，保留 low/默认完整解码）：
        # 1) Silero VAD 只当守门员：整段无人声（纯噪声）直接返回空、不送 Whisper；
        #    判定有人声则把完整未剪切音频送模型，避免 VAD 拼接剪断音节伤准确率。
        # 2) no_speech_threshold=0.6 + log_prob_threshold=-1.0 原生阈值
        # 3) 分段 no_speech_prob / avg_logprob 复核
        # 4) 经典字幕幻听句黑名单
        from faster_whisper.vad import get_speech_timestamps
        try:
            ts = get_speech_timestamps(arr, self._vad_opts)
        except Exception:
            ts = [{"start": 0, "end": arr.size}]
        speech_samples = sum(int(s["end"]) - int(s["start"]) for s in (ts or []))
        if not ts or speech_samples < int(16000 * 0.22):
            return ""
        segments, _info = self.model.transcribe(
            arr, language=self.language, beam_size=self.beam_size,
            vad_filter=False,
            no_speech_threshold=0.6, log_prob_threshold=-1.0,
            condition_on_previous_text=False,
            no_repeat_ngram_size=2, temperature=0.0,
            initial_prompt="简体中文。",
        )
        kept, dropped = [], 0
        for s in segments:
            ns = float(getattr(s, "no_speech_prob", 0.0) or 0.0)
            lp = float(getattr(s, "avg_logprob", 0.0) or 0.0)
            if (ns > 0.65 and lp < -0.3) or lp < -1.2:
                dropped += 1
                continue
            kept.append(s.text)
        out = "".join(kept).strip()
        if is_hallucination(out):
            print("[asr] 拦截幻听句: %s" % out[:60], flush=True)
            return ""
        return out
