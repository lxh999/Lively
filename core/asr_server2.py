# -*- coding: utf-8 -*-
"""Skydive2 ASR service (127.0.0.1:5001) - Paraformer first, SenseVoice second, whisper fallback.

Paraformer (sherpa-onnx, non-autoregressive, int8) is the primary decoder: stable Chinese
accuracy on real speech, ~same speed as SenseVoice. SenseVoice stays as the second opinion
when Paraformer returns nothing or a known hallucination. whisper-small is the last resort.
"""
import json
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

sys.path.insert(0, r"D:\Skydive")

PORT = 5001
SV_DIR = r"D:\Skydive\models\sensevoice"
PARA_DIR = r"D:\Skydive\models\paraformer"
WHISPER_DIR = r"D:\Skydive\models\whisper-small"
PROMPT = ("以下是普通话的语音指令或对话，例如：喂喂，你好，打开记事本，打开计算器，"
          "帮我打开浏览器，点击，输入文字，暂停，继续。")

_HALLUCINATION = [
    re.compile(r"请[点點]赞|点[点]*赞.{0,8}订阅|订阅.{0,8}(转发|打赏)|打赏支持"),
    re.compile(r"明镜.{0,8}点点|点点栏目|索兰娅|zither\s*harp", re.I),
    re.compile(r"字幕\s*(?:by|君|製作|制作|by\s*)", re.I),
    re.compile(r"优优独播|感[谢謝](?:收看|观看)|謝謝(?:收看|觀看)|谢谢(?:收看|观看)"),
    re.compile(r"欢迎大家.{0,6}订阅|感谢观看|谢谢观看|订阅.{0,4}频道"),
]

_sv = None
_wh = None
_sv_failed = False
_pa = None


def is_hallucination(text):
    t = (text or "").strip()
    if not t:
        return False
    for pat in _HALLUCINATION:
        if pat.search(t):
            return True
    compact = re.sub(r"[\s\W_]+", "", t, flags=re.UNICODE)
    if len(compact) >= 4 and len(set(compact)) == 1:
        return True
    return False


def get_sv():
    global _sv, _sv_failed
    if _sv is None and not _sv_failed:
        try:
            import sherpa_onnx
            _sv = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=os.path.join(SV_DIR, "model.int8.onnx"),
                tokens=os.path.join(SV_DIR, "tokens.txt"),
                num_threads=4, language="zh", use_itn=True, provider="cpu")
        except Exception as e:
            print("[asr2] SenseVoice unavailable: %s" % e, flush=True)
            _sv_failed = True
    return _sv


def get_pa():
    global _pa
    if _pa is None:
        try:
            import sherpa_onnx
            _pa = sherpa_onnx.OfflineRecognizer.from_paraformer(
                paraformer=os.path.join(PARA_DIR, "model.int8.onnx"),
                tokens=os.path.join(PARA_DIR, "tokens.txt"),
                num_threads=4, provider="cpu")
        except Exception as e:
            print("[asr2] Paraformer unavailable: %s" % e, flush=True)
            _pa = False
    return _pa or None


def get_whisper():
    global _wh
    if _wh is None:
        from faster_whisper import WhisperModel
        _wh = WhisperModel(WHISPER_DIR, device="cpu", compute_type="int8", cpu_threads=8)
    return _wh


def _to_16k_f32(arr, sr):
    if sr == 16000:
        return arr
    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), 16000)
        return resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
    except Exception:
        n = max(1, int(len(arr) * 16000 / sr))
        return np.interp(np.linspace(0, len(arr) - 1, n), np.arange(len(arr)), arr).astype(np.float32)


def _sv_decode(arr):
    rec = get_sv()
    if rec is None:
        return ""
    s = rec.create_stream()
    s.accept_waveform(16000, arr.astype(np.float32))
    rec.decode_stream(s)
    return (s.result.text or "").strip()


def _pa_decode(arr):
    rec = get_pa()
    if rec is None:
        return ""
    s = rec.create_stream()
    s.accept_waveform(16000, arr.astype(np.float32))
    rec.decode_stream(s)
    return (s.result.text or "").strip()


def _whisper_decode(arr):
    segments, _info = get_whisper().transcribe(
        arr, language="zh", beam_size=8, vad_filter=False,
        no_speech_threshold=0.7, log_prob_threshold=-1.3,
        condition_on_previous_text=False, no_repeat_ngram_size=2,
        temperature=0.0, initial_prompt=PROMPT, without_timestamps=True,
    )
    return "".join(s.text for s in segments).strip()


_CMD_START = re.compile(
    r"^(?:喂|你好|你好呀|在吗|在不在|能听到|听到了吗|哈喽|嗨|hello|hi|"
    r"打开|启动|运行|开一下|开个|开启|调出|拉起|"
    r"点开|点下|点一下|"
    r"关掉|关闭|暂停|继续|停止|"
    r"点击|输入|按|"
    r"帮我|请|"
    r"把|"
    r"写|画|建|做|弄|整|搞|来|给|要|想|需要|"
    r"选|保存|存到|放到|放到桌面|"
    r"现在|"
    r"今天|"
    r"明天|"
    r"天气|"
    r"几点|"
    r"几号|"
    r"星期|"
    r"这是什么|"
    r"屏幕上|"
    r"看|"
    r"看看|"
    r"什么|"
    r"怎么|"
    r"为什么|"
    r"能不能|"
    r"可以|"
    r"好的|"
    r"谢谢|"
    r"不客气|"
    r"嗯|"
    # 常见开头词补录：转写正确但开头词不在词表时不再误判走 fallback
    r"语音|通话|已开启|请讲|"
    r"告诉|报告|汇报|"
    r"查一下|查下|查询|"
    r"设置|配置|"
    r"文件|文件夹|"
    r"计算器|计算机|"
    r"记事本|笔记本|"
    r"任务管理器|资源管理器|"
    r"浏览器|微信|网易云|"
    r"音乐|视频|图片|"
    r"桌面|回收站|"
    r"播放|下载|"
    r"最大化|最小化|"
    r"发给我|发一下|"
    r"总结|计划|备份|"
    r"提醒|清单|"
    r"翻译|"
    r"密码|"
    r"回车|"
    r"确定|取消)", re.I)


def _trusted(text: str) -> bool:
    """Plausible command/dialogue? Fast decoders sometimes produce odd onsets on synthetic
    voices ("打开记事本" -> "拿枪记事本"); such output goes to the next decoder for a second opinion."""
    t = (text or "").strip()
    if not t:
        return False
    return bool(_CMD_START.match(t))


def transcribe(pcm: bytes, sr: int = 16000) -> str:
    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if arr.size < int(16000 * 0.15):
        return ""
    arr = _to_16k_f32(arr, sr)
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if rms * 32768.0 < 45.0:
        return ""
    text = ""
    try:
        text = _pa_decode(arr)  # primary: Paraformer (~same speed, better Chinese accuracy)
    except Exception as e:
        print("[asr2] Paraformer decode error: %s" % e, flush=True)
    # fast path: Paraformer returned a plausible utterance -> use it (~40ms total)
    if text and not is_hallucination(text) and _trusted(text):
        return text
    # second opinion: SenseVoice (also fast, different model family)
    try:
        sv = _sv_decode(arr)
        if sv and not is_hallucination(sv) and _trusted(sv):
            return sv
    except Exception as e:
        print("[asr2] SenseVoice decode error: %s" % e, flush=True)
    # last resort: whisper-small (more accurate, slower) as the second opinion
    try:
        wh = _whisper_decode(arr)
        if wh and not is_hallucination(wh):
            return wh
    except Exception as e:
        print("[asr2] whisper decode error: %s" % e, flush=True)
    return text if not is_hallucination(text) else ""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b"pong"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        sr = 16000
        if "sr=32000" in (self.path or ""):
            arr = np.frombuffer(body, dtype=np.float32)
            arr = (np.clip(arr, -1, 1) * 32767).astype(np.int16)[::2]
            body = arr.tobytes()
        try:
            text = transcribe(body, sr)
        except Exception as e:
            print("[asr2] transcribe error: %s" % e, flush=True)
            text = ""
        resp = json.dumps({"text": text}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)


def main():
    print("[asr2] loading Paraformer %s ..." % PARA_DIR, flush=True)
    get_pa()
    try:
        _pa_decode(np.full(16000, 0.001, dtype=np.float32))  # warmup: first decode is slow
    except Exception:
        pass
    print("[asr2] loading SenseVoice %s ..." % SV_DIR, flush=True)
    get_sv()
    try:
        _sv_decode(np.full(16000, 0.001, dtype=np.float32))  # warmup: first decode is slow
    except Exception:
        pass
    print("[asr2] ready :%d" % PORT, flush=True)
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
