"""voice_chat.py - persistent voice call for Lively (push button once, keep talking).

Reuses the proven Skydive1 audio layer (MicListener VAD + RemoteASR + TTSEngine) and
auto-starts the two local voice services if they are not already running:
  * AstraTTS-next on 127.0.0.1:5000
  * faster-whisper ASR on 127.0.0.1:5001

Speech is transcribed -> Orchestrator.note_text(source="voice") -> USER trigger
(dialogue reply + real execution). TTS playback is handled by main.py's reply watcher;
MicListener's mute_check reads the shared TTSEngine.is_speaking() for half-duplex.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np

SKYDIVE_ROOT = r"D:\Skydive"
if SKYDIVE_ROOT not in sys.path:
    sys.path.append(SKYDIVE_ROOT)  # append: never shadow Lively's own modules

import config as _voice_cfg      # D:\Skydive\config.py
import asr as _asr_mod           # D:\Skydive\asr.py
import voice as _voice_mod       # D:\Skydive\voice.py

TTS_PORT = 5000
ASR_PORT = 5001
TTS_EXE = r"D:\AstraTTS-next\astra-server.exe"
ASR_SCRIPT = os.path.join(SKYDIVE_ROOT, "asr_server2.py")
PY_EXE = r"C:\Users\Administrator\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
CREATE_NEW_PROCESS_GROUP = 0x00000200


def _port_open(port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            return s.connect_ex(("127.0.0.1", port)) == 0
    except Exception:
        return False


def services_status(max_age: float = 3.0, probe_timeout: float = 0.25) -> dict:
    """TTS/ASR 端口存活探测，带 TTL 缓存且永不排队。
    2026-12-30：重启后音频服务未起时端口探测会各自等满超时；原先该函数在
    VoiceChat.snapshot() 的锁内被每个 /events 请求调用，串行排队把 :5003 拖到 30s+。
    现在：缓存 max_age 秒内直接返回；缓存过期时只有一个线程真去探测（非阻塞抢标记），
    其余线程立刻拿到上一次（哪怕稍旧）的结果。"""
    now = time.monotonic()
    cached = _SVC_CACHE.get("v") or {"tts": False, "asr": False}
    if now - _SVC_CACHE.get("t", 0.0) < max_age:
        return dict(cached)
    if not _SVC_PROBE_LOCK.acquire(blocking=False):
        return dict(cached)
    try:
        now = time.monotonic()
        if now - _SVC_CACHE.get("t", 0.0) < max_age:
            return dict(_SVC_CACHE.get("v") or cached)
        v = {"tts": _port_open(TTS_PORT), "asr": _port_open(ASR_PORT)}
        _SVC_CACHE["v"] = v
        _SVC_CACHE["t"] = time.monotonic()
        return dict(v)
    finally:
        _SVC_PROBE_LOCK.release()


_SVC_CACHE: dict = {"t": 0.0, "v": None}
_SVC_PROBE_LOCK = threading.Lock()


def _tts_busy(tts) -> bool:
    """True only while a *running* TTS engine is actually playing (half-duplex mute).

    A TTS engine that was never started (or whose consumer thread died) keeps items in
    its queue forever; is_speaking() would then stay True and silence the microphone
    permanently. Requiring _running avoids that failure mode entirely.
    """
    if tts is None or not getattr(tts, "_running", False):
        return False
    th = getattr(tts, "_thread", None)
    speaking_ev = getattr(tts, "_speaking", None)
    if th is not None and not th.is_alive() and not (speaking_ev is not None and speaking_ev.is_set()):
        return False  # consumer thread died: queued items will never be played
    try:
        return bool(tts.is_speaking())
    except Exception:
        return False


class VoiceChat:
    """Always-on microphone call controlled by the console's 语聊 button."""

    def __init__(self, orchestrator, *, tts=None) -> None:
        self.orch = orchestrator
        self.tts = tts
        self._lock = threading.RLock()
        self.active = False
        self.status = "idle"      # idle / starting / active / error
        self.error = ""
        self.last_asr = ""
        self.energy_last = 0.0
        self.energy_peak = 0.0
        self.sentences = 0
        self.energy_gate = 0.0
        self._noise = []
        self._mic = None
        self._asr = None
        self.device = None
        self._active_since = 0.0
        # Broadcast (TTS) switch: off = replies stay text-only, skipping the whole speech-synthesis
        # latency. The reply watcher in main.py checks this before calling tts.say().
        self.broadcast = True
        # Barge-in buffer: while TTS is speaking we still record the mic (instead of dropping
        # the frames), so a second half of a sentence spoken over the reply is not lost. When the
        # reply finishes, the buffered speech is transcribed and dispatched like any other segment.
        self._barge = []          # int16 frames captured during TTS playback
        self._barge_peak = 0.0    # loudest frame energy in the buffer (gate check on flush)
        # 2027-01-02 真全双工: aec (echo canceller) makes the mic always-on; residual speech over TTS
        # fires a barge signal (duplex.on_barge -> playback stops <150ms) and rolling partials
        # (on_partial -> ASR partial -> duplex partial event, never classified).
        self._aec = None
        self.last_partial = ""
        self._partial_inflight = False
        self._partial_last_t = 0.0
        self._barge_active = False
        self._barge_onset = 0.0
        self.duplex_mode = "half"   # "full" (AEC) | "half" (legacy mute_check)

    @property
    def speaking(self) -> bool:
        return bool(self.tts and self.tts.is_speaking())

    def _on_energy(self, e: float) -> None:
        """Per-block RMS from MicListener (int16 scale)."""
        self.energy_last = e
        if e > self.energy_peak:
            self.energy_peak = e
        # 2026-12-27: 滑动窗口持续记录能量（最近 ~4.5s），供运行期自适应门限用。
        # 固定门限在"房间底噪高/风扇噪音/键盘声"场景会失效：启动时测的底噪低
        # (gate=45)，运行中持续噪音 peak>gate 时 VAD 反复误触发（实测 25 次/秒），
        # 伪句转写为空全被丢弃——用户看到"语聊没反应"。滑动 75 分位（非峰值）
        # 作为运行底噪估计：低分位会被瞬时人声抬高，但 75 分位代表持续背景。
        self._noise.append(e)
        if len(self._noise) > 150:
            self._noise = self._noise[-150:]

    def snapshot(self) -> dict:
        # 2026-12-30：锁内只做内存字段的瞬时拷贝，所有可能阻塞的调用（TTS 播放状态、
        # 端口探测）一律移到锁外——否则 /events 的 HTTP 线程会在 self._lock 上排成长龙。
        with self._lock:
            mic = self._mic
            tts = self.tts
            alive = bool(mic and mic._thread and mic._thread.is_alive())
            data = {
                "active": self.active,
                "status": self.status,
                "error": self.error,
                "last_asr": self.last_asr,
                "energy": round(self.energy_last, 1),
                "energy_peak": round(self.energy_peak, 1),
                "energy_gate": round(self.energy_gate, 1),
                "sentences": self.sentences,
                "mic_alive": alive,
                "broadcast": self.broadcast,
                "device": self.device,
                "no_signal": bool(self.active and self._active_since
                                  and time.monotonic() - self._active_since > 5.0
                                  and self.energy_peak < 1.0),
                "aec": self._aec is not None,
                "duplex_mode": self.duplex_mode,
                "last_partial": self.last_partial,
                "tts": self._tts_stats(),
            }
        data["muted"] = _tts_busy(tts)
        data["services"] = services_status()
        try:
            d = getattr(self.orch, "duplex", None)
            if d is not None:
                data["duplex"] = d.snapshot()
        except Exception:
            pass
        return data

    def _tts_stats(self) -> dict:
        t = self.tts
        if t is None:
            return {}
        st = getattr(t, "stats", {}) or {}
        return {
            "first_ms": (st.get("first_chunk_ms") or [0])[-1],
            "total_ms": (st.get("total_ms") or [0])[-1],
            "underruns": st.get("underruns", 0),
            "calls": st.get("say_calls", 0),
        }

    def toggle(self) -> dict:
        stopped = False
        with self._lock:
            if self.active or self.status == "starting":
                self._stop_locked()
                stopped = True
        if not stopped:
            self.start()
        return self.snapshot()

    def toggle_broadcast(self) -> dict:
        """Flip the TTS broadcast switch. Off = replies are text-only (no speech latency)."""
        with self._lock:
            self.broadcast = not self.broadcast
            off = not self.broadcast
            tts = self.tts
        if off and tts is not None:
            try:
                tts.cancel_current()   # drop anything already queued for speech
            except Exception:
                pass
        return self.snapshot()

    def set_broadcast(self, on: bool) -> dict:
        with self._lock:
            self.broadcast = bool(on)
            off = not self.broadcast
            tts = self.tts
        if off and tts is not None:
            try:
                tts.cancel_current()
            except Exception:
                pass
        return self.snapshot()

    def start(self) -> dict:
        already = False
        with self._lock:
            if self.active or self.status == "starting":
                already = True
            else:
                self.status = "starting"
                self.error = ""
        if already:
            return self.snapshot()
        # Barge-in flush thread runs for the whole call (not just while the mic worker lives), so
        # buffered speech is always dispatched once TTS goes quiet. It reads self._asr when it fires.
        threading.Thread(target=self._barge_flush_loop, daemon=True,
                         name="lively-barge").start()
        threading.Thread(target=self._start_worker, daemon=True, name="lively-voicechat").start()
        return self.snapshot()

    def stop(self) -> dict:
        with self._lock:
            self._stop_locked()
        return self.snapshot()

    def _stop_locked(self) -> None:
        if self._mic is not None:
            try:
                self._mic.stop()
            except Exception:
                pass
            self._mic = None
        # 2027-01-02: stop feeding the AEC reference tee when the call ends
        if self._aec is not None and self.tts is not None:
            try:
                self.tts.set_reference_cb(None)
            except Exception:
                pass
            self._aec = None
        self.duplex_mode = "half"
        self.active = False
        self.status = "idle"
        self.energy_last = 0.0
        self.energy_peak = 0.0
        self.energy_gate = 0.0
        self.sentences = 0
        self._noise = []

    def _ensure_services(self) -> None:
        """Start local ASR/TTS services if they are down, then wait until ready."""
        if not _port_open(TTS_PORT) and os.path.isfile(TTS_EXE):
            subprocess.Popen([TTS_EXE], cwd=os.path.dirname(TTS_EXE), close_fds=True,
                             creationflags=CREATE_NEW_PROCESS_GROUP)
        if not _port_open(ASR_PORT) and os.path.isfile(ASR_SCRIPT):
            py = PY_EXE if os.path.isfile(PY_EXE) else sys.executable
            subprocess.Popen([py, "-u", ASR_SCRIPT], cwd=SKYDIVE_ROOT, close_fds=True,
                             creationflags=CREATE_NEW_PROCESS_GROUP)
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            if _port_open(TTS_PORT) and _port_open(ASR_PORT):
                try:
                    urllib.request.urlopen("http://127.0.0.1:%d/ping" % ASR_PORT, timeout=1.0)
                    return
                except Exception:
                    pass  # ASR process up but still loading the Whisper model
            time.sleep(0.5)
        missing = [name for name, ok in services_status().items() if not ok]
        raise RuntimeError("语音服务未就绪：" + ", ".join(missing))

    def _start_worker(self) -> None:
        try:
            self._ensure_services()
            # 2026-12-27: 启动期底噪测量线程——先启动测量，再开始拾音（顺序不变）；
            # 拾音启动后再拉起运行期自适应门限线程（_gate_adapt_loop）。
            asr = _asr_mod.RemoteASR(base="http://127.0.0.1:%d" % ASR_PORT)
            tts = self.tts
            if tts is None:
                try:
                    dev = None
                    try:
                        import sounddevice as _sd
                        dev = _sd.default.device[1]
                        if dev is None or dev < 0:
                            dev = None
                    except Exception:
                        dev = None
                    from tts2 import TTSEngine2
                    tts = TTSEngine2(base_url="http://127.0.0.1:%d" % TTS_PORT, device=dev)
                    tts.start()
                    try:
                        self.orch.set_tts(tts)
                    except Exception:
                        pass
                except Exception:
                    tts = None
            # 2027-01-02 真全双工: AEC module (echo canceller). Available -> mic always on, residual
            # VAD/energy/barge/partials; unavailable / self-test failed -> legacy half-duplex.
            aec = None
            try:
                import aec as _aec_mod
                aec = _aec_mod.create_echo_canceller()
            except Exception:
                aec = None
            if aec is not None and tts is not None and hasattr(tts, "set_reference_cb"):
                try:
                    tts.set_reference_cb(aec.push_reference)   # TTS playback -> AEC reference tee
                except Exception:
                    aec = None
            if aec is not None:
                self.duplex_mode = "full"
                mic = _voice_mod.MicListener(
                    on_speech=lambda pcm, sr: self._on_speech(asr, pcm, sr),
                    energy_cb=self._on_energy,
                    aec=aec,
                    on_barge_signal=self._on_barge_signal,
                    on_partial=self._on_partial_pcm,
                )
            else:
                self.duplex_mode = "half"
                mic = _voice_mod.MicListener(
                    on_speech=lambda pcm, sr: self._on_speech(asr, pcm, sr),
                    mute_check=lambda: _tts_busy(tts),
                    energy_cb=self._on_energy,
                )
            # fast endpointing: 200ms of silence ends the utterance (legacy default 450ms)
            mic._stop_silence_frames = max(1, 200 // mic.frame_ms)
            mic._pad_frames = max(1, 300 // mic.frame_ms)
            # Barge-in (half-duplex fallback only): while TTS speaks, keep recording instead of dropping
            # the frames, so the second half of a sentence spoken over the reply is not lost. In full
            # duplex the residual speech reaches on_speech directly (barge signal + live VAD path).
            if aec is None:
                mic._barge_cb = lambda pcm: self._on_barge(pcm)
            else:
                mic._barge_cb = None
            self._aec = aec
            mic.start()
            # 1.2s noise floor -> adaptive gate. Use the 25th percentile (not the max):
            # opening a device emits a click/pop and startup TTS may already be playing,
            # neither of which should raise the gate above quiet speech (measured floor ~1-3).
            self._noise = []
            time.sleep(1.2)
            base = float(np.percentile(self._noise, 25)) if self._noise else 1.0
            mic.energy_gate = min(150.0, max(45.0, base * 3.45))   # floor 15->45, cap 80->150 (user: "raise it more, you decide"). Quiet-room gate is now 45 vs speech RMS ~200-400 => >4x margin so normal speech still passes; noisy rooms scale with base*3.45 up to the 150 cap.
            self.energy_gate = mic.energy_gate
            # 2026-12-27: 运行期自适应门限线程。启动期 1.2s 测量的是"开机瞬间"底噪，
            # 房间噪音可能随后升高（风扇/键盘/远处说话），固定 gate 会漏放噪音进 VAD。
            # 每 2s 用滑动窗口 75 分位重估底噪并抬升 gate（只升不降，避免一次安静就把
            # gate 打回导致噪音风暴复发；上限 150 与启动期一致，下限 45 防死锁）。
            threading.Thread(target=self._gate_adapt_loop, daemon=True,
                             name="lively-gate-adapt").start()
            with self._lock:
                self._asr = asr
                self.tts = tts
                self._mic = mic
                self.device = mic.device
                self._active_since = time.monotonic()
                self.active = True
                self.status = "active"
        except Exception as e:
            with self._lock:
                self.error = str(e)
                self.status = "error"
                self.active = False

    def _gate_adapt_loop(self) -> None:
        """2026-12-27: 运行期门限自适应。每 2s 用滑动能量窗口重估底噪（75 分位，
        排除瞬时人声），若持续底噪抬高了，把 mic.energy_gate 抬到 3.0x 底噪（上限 150）。
        只升不降：一次安静窗口不代表噪音消失；下次重启或新通话重新标定。
        """
        while self.active:
            time.sleep(2.0)
            if not self.active:
                break
            mic = self._mic
            with self._lock:
                win = list(self._noise)
            if len(win) < 30 or mic is None:
                continue
            # 排除最近 1.2s 的块（可能正在说话）：只用窗口中较早的 75 分位作底噪估计
            early = win[:-60] if len(win) > 60 else win
            base = float(np.percentile(early, 75)) if early else float(np.percentile(win, 75))
            want = min(150.0, max(45.0, base * 3.0))
            with self._lock:
                if want > mic.energy_gate:
                    mic.energy_gate = want
                    self.energy_gate = want

    def _on_speech(self, asr, pcm: bytes, sr: int) -> None:
        self.sentences += 1
        # audio-video anchoring: stamp the moment the user STARTED speaking so the orchestrator can anchor the user_speech event to the frame on screen then ("把这个移到右边" -> which frame is "这个"). Best-effort: never let an anchoring failure break the voice path.
        try:
            self.orch.note_speech_start()
        except Exception:
            pass
        # ASR blocks ~1.5s; run off the sounddevice callback thread so capture never stalls.
        threading.Thread(target=self._transcribe_and_dispatch,
                         args=(asr, pcm, sr), daemon=True).start()

    def _on_barge_signal(self) -> None:
        """MicListener (audio thread): residual speech energy over TTS -> barge NOW.

        Stops playback within milliseconds (duplex.on_barge -> tts.cancel_current) and marks the turn
        as barged; the final transcript's classification (backchannel/steer/interrupt) decides what's next.
        """
        now = time.monotonic()
        self._barge_active = True
        self._barge_onset = now
        try:
            self.orch.note_speech_start()
        except Exception:
            pass
        d = getattr(self.orch, "duplex", None)
        if d is not None:
            try:
                d.on_barge()
                return
            except Exception:
                pass
        if self.tts is not None:
            try:
                self.tts.cancel_current()
            except Exception:
                pass

    def _on_partial_pcm(self, pcm: bytes) -> None:
        """MicListener rolling window (~every 200ms) -> ASR partial -> duplex partial event."""
        if not pcm or len(pcm) < 3200:          # shorter than ~0.1s: nothing to recognize
            return
        now = time.monotonic()
        with self._lock:
            if self._partial_inflight or (now - self._partial_last_t) < 0.15:
                return
            self._partial_inflight = True
            self._partial_last_t = now
            asr = self._asr
        if asr is None:
            with self._lock:
                self._partial_inflight = False
            return

        def _work() -> None:
            try:
                text = (asr.transcribe(self._boost(pcm), 16000) or "").strip()
                if text:
                    with self._lock:
                        dup = (text == self.last_partial)
                        self.last_partial = text
                    if not dup:
                        try:
                            self.orch.note_voice_partial(text)
                        except Exception:
                            pass
            except Exception:
                pass
            finally:
                with self._lock:
                    self._partial_inflight = False

        threading.Thread(target=_work, daemon=True, name="lively-partial").start()

    def _on_barge(self, pcm: bytes) -> None:
        """A frame captured while TTS was speaking: buffer it for the barge-in flush."""
        with self._lock:
            # audio-video anchoring for barge-in speech too (the user spoke over the reply). Stamp only on the FIRST buffered frame of a burst (the burst start = speech onset); later frames of the same burst keep the original onset. Best-effort.
            if not self._barge:
                try:
                    self.orch.note_speech_start()
                except Exception:
                    pass
            self._barge.append(pcm)
            if len(self._barge) > 400:      # ~12s of 30ms frames: cap the buffer
                self._barge = self._barge[-400:]

    def _barge_flush_loop(self) -> None:
        """When TTS goes quiet after a barge-in buffer, transcribe + dispatch it as one segment.

        A failed/empty transcription keeps the buffer (capped) so a transient ASR hiccup does not
        drop the user's second half; the next flush retry picks it up again. The speech-onset stamp is cleared once the burst is flushed so the next barge-in burst re-stamps its own onset.
        """
        while True:
            time.sleep(0.15)
            with self._lock:
                if not self._barge or _tts_busy(self.tts):
                    continue
                buf = b"".join(self._barge)
                self._barge = []
                asr = self._asr
            if asr is None or len(buf) < int(16000 * 0.25) * 2:   # no ASR yet / shorter than ~0.25s: not speech
                continue
            # 2026-12-27: 计数移到转写成功之后（与 _on_speech 一致）：flush 循环每 0.15s
            # 转一次，失败/空转写会把 sentences 虚刷（回声残留可刷到几百），之前"语聊在
            # 疯狂响应"的观感有一半来自这里。
            try:
                text = (asr.transcribe(self._boost(buf), 16000) or "").strip()
            except Exception:
                text = ""
            if text:
                self.sentences += 1
                with self._lock:
                    self.last_asr = text
                self.orch.note_voice(text)
                # clear the onset stamp so the next barge-in burst re-stamps (best-effort)
                try:
                    self.orch.note_speech_end()
                except Exception:
                    pass
            else:
                # empty/failed transcription: keep the buffer for the next retry (capped)
                with self._lock:
                    self._barge = [buf][-400:]

    @staticmethod
    def _boost(pcm: bytes, target_rms: float = 500.0) -> bytes:
        """Normalize quiet speech up to a healthy RMS so Whisper's energy precheck
        does not reject a low-gain microphone. Capped at 8x: amplifying noise more than
        that distorted short words ("喂喂" was heard as "拜拜"). Silence is left alone."""
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        if arr.size == 0:
            return pcm
        rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        if rms < 2.0:
            return pcm
        if rms < target_rms:
            gain = min(8.0, target_rms / rms)
            arr = np.clip(arr * gain, -32768.0, 32767.0)
        return arr.astype(np.int16).tobytes()

    def _transcribe_and_dispatch(self, asr, pcm: bytes, sr: int) -> None:
        try:
            text = (asr.transcribe(self._boost(pcm), sr) or "").strip()
        except Exception as e:
            with self._lock:
                self.error = "ASR 失败：%s" % e
            return
        if not text:
            return
        with self._lock:
            self.last_asr = text
        # Voice is streamed into the dialogue brains segment by segment (the user's rule): each VAD segment goes to the orchestrator's voice path, which rotates between chat1/chat2 so a long utterance split by endpointing lands half on one brain and half on the other. No global cancel here - the router's scoped cancel only touches the chat branches, so the coord brain's ongoing thinking is never interrupted by a new voice segment.
        self.orch.note_voice(text)

    def note_voice(self, text: str) -> None:
        """Feed a voice segment into the orchestrator's streaming voice path."""
        self.orch.note_voice(text)
