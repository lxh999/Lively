"""tts2.py - Lively speech player: AstraTTS stream with a deep jitter buffer.

Why not reuse Skydive1's streaming loop as-is: AstraTTS generates roughly at real time
with 100-400ms gaps between chunks (measured 9.7s of audio over 10.5s wall). The old
600ms pre-buffer regularly ran dry; when an MME output stream starves it repeats/garbles
the last block, which is heard as crackle / "current noise".

This player pre-buffers 1.5s (or until the stream ends), feeds 20ms blocks, and writes
20ms of silence whenever the network is late instead of letting the device starve.
"""

from __future__ import annotations

import queue
import threading
import time
import urllib.parse
import urllib.request

import numpy as np

SR = 32000
PLAY_SAMPLES = 640                      # 20ms blocks: finer grain than 50ms
DEFAULT_PREBUF_S = 2.0                  # 2s jitter buffer: generation slows under 35B/ASR load


class TTSEngine2:
    """Streaming TTS player with jitter buffer. Same state API as Skydive1 TTSEngine."""

    def __init__(self, base_url: str = "http://127.0.0.1:5000", device=None,
                 avatar: str = "chenxing", speed: str = "1.25", volume: float = 1.0,
                 prebuf_s: float = DEFAULT_PREBUF_S) -> None:
        import sounddevice as sd
        self._sd = sd
        self.base = base_url.rstrip("/")
        self.avatar = avatar
        self.speed = speed
        self.volume = float(volume)
        if device is None:
            try:
                device = sd.default.device[1]
            except Exception:
                device = None
        if device is not None and device < 0:
            device = None
        self.device = device
        self._prebuf = int(SR * prebuf_s)
        self._q: queue.Queue = queue.Queue()
        self._stream = None
        self._running = False
        self._thread = None
        self._speaking = threading.Event()
        self._cancel = threading.Event()
        self._playback_until = 0.0
        self._on_spoken = None          # fn(meta) when a segment actually starts playing (duplex on_spoken)
        self._ref_cb = None             # fn(float32 mono @16k) echo reference tee for the AEC (full duplex)
        self._playing_meta = None
        self.stats = {"say_calls": 0, "first_chunk_ms": [], "total_ms": [], "underruns": 0}

    # -- duplex hooks (2027-01-02) --
    def set_on_spoken(self, fn) -> None:
        """Report when a queued segment starts playing: fn({"reply_id":..,"idx":..}) (duplex.on_spoken)."""
        self._on_spoken = fn

    def set_reference_cb(self, fn) -> None:
        """Echo reference tee: fn(float32 mono array, 16kHz) for every block written to the device."""
        self._ref_cb = fn

    def _feed_ref(self, block: np.ndarray) -> None:
        """Hand what we are about to play to the AEC as its reference signal (32k -> 16k)."""
        cb = self._ref_cb
        if cb is None:
            return
        try:
            b = np.ascontiguousarray(block, dtype=np.float32).reshape(-1)
            if b.size >= 2:
                n = (b.size // 2) * 2
                b16 = 0.5 * (b[:n:2] + b[1:n:2])
            else:
                b16 = b
            cb(b16)
        except Exception:
            pass

    # -- lifecycle --
    def start(self) -> None:
        if self._stream is None:
            self._stream = self._sd.OutputStream(
                samplerate=SR, channels=1, dtype="float32",
                device=self.device, blocksize=PLAY_SAMPLES)
            self._stream.start()
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="lively-tts")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self._stream is not None:
            try:
                self._stream.abort()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    # -- public API (compatible with Skydive1 TTSEngine) --
    def say(self, text: str, reply_id: str | None = None, idx: int | None = None) -> None:
        """Queue a sentence for playback. Optional (reply_id, idx) tag the segment so the player can
        report it as spoken (duplex on_spoken) - needed for '已说到…' after an interrupt."""
        text = (text or "").strip()
        if not text:
            return
        self.stats["say_calls"] += 1
        meta = {"reply_id": reply_id, "idx": idx} if reply_id else None
        self._q.put((text, meta))

    def say_blocking(self, text: str, timeout: float = 60.0) -> None:
        self.say(text)
        t0 = time.time()
        while self.is_speaking() and time.time() - t0 < timeout:
            time.sleep(0.05)

    def is_speaking(self) -> bool:
        if time.time() < self._playback_until:
            return True
        return self._speaking.is_set() or not self._q.empty()

    def speaking_now(self) -> bool:
        return self._speaking.is_set()

    def cancel_current(self) -> None:
        self._cancel.set()
        self._playback_until = 0.0          # playback stops now: report not-speaking immediately
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass

    # -- worker --
    def _loop(self) -> None:
        while self._running:
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if isinstance(item, tuple):
                text, meta = item
            else:
                text, meta = item, None
            self._speak(text, meta)

    def _write(self, block: np.ndarray) -> None:
        try:
            self._stream.write(block.reshape(-1, 1))
        except Exception:
            pass  # device switched/stopped: skip, never crash the player
        self._feed_ref(block)               # echo reference: what the speaker is playing right now

    def _speak(self, text: str, meta: dict | None = None) -> None:
        self._cancel.clear()
        self._speaking.set()
        self._playing_meta = meta
        t0 = time.time()
        params = urllib.parse.urlencode({"text": text, "avatarId": self.avatar, "speed": self.speed})
        url = self.base + "/api/tts/predict-stream?" + params
        chunks: queue.Queue = queue.Queue()

        def _fetch() -> None:
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    while True:
                        b = r.read(8192)
                        if not b:
                            break
                        chunks.put(b)
            except Exception as e:
                chunks.put(("ERR", e))
            finally:
                chunks.put(None)

        threading.Thread(target=_fetch, daemon=True, name="lively-tts-fetch").start()

        buf = bytearray()
        eof = False
        started = False
        first_ms = None
        try:
            while True:
                # drain already-arrived bytes
                while True:
                    try:
                        item = chunks.get_nowait()
                    except queue.Empty:
                        break
                    if item is None:
                        eof = True
                        break
                    if isinstance(item, tuple):
                        eof = True
                        break
                    buf.extend(item)

                if not started:
                    if len(buf) // 4 >= self._prebuf or (eof and len(buf) >= 4):
                        started = True
                        first_ms = (time.time() - t0) * 1000
                        self.stats["first_chunk_ms"].append(first_ms)
                        if len(self.stats["first_chunk_ms"]) > 100:
                            self.stats["first_chunk_ms"] = self.stats["first_chunk_ms"][-100:]
                        if self._on_spoken is not None and meta:
                            try:
                                self._on_spoken(dict(meta))      # this segment is now being spoken
                            except Exception:
                                pass
                    else:
                        try:
                            item = chunks.get(timeout=0.02)
                        except queue.Empty:
                            if self._cancel.is_set():
                                break
                            continue
                        if item is None or isinstance(item, tuple):
                            eof = True
                        else:
                            buf.extend(item)
                        continue

                # play complete 20ms blocks
                while len(buf) >= PLAY_SAMPLES * 4:
                    arr = np.frombuffer(bytes(buf[:PLAY_SAMPLES * 4]), dtype=np.float32)
                    if self.volume != 1.0:
                        arr = arr * self.volume
                    self._write(arr)
                    del buf[:PLAY_SAMPLES * 4]
                    if self._cancel.is_set():
                        break
                if self._cancel.is_set():
                    break

                if eof:
                    if len(buf) >= 4:
                        arr = np.frombuffer(bytes(buf), dtype=np.float32)
                        pad = np.zeros(max(0, PLAY_SAMPLES - len(arr)), dtype=np.float32)
                        self._write(np.concatenate([arr, pad]))
                        buf.clear()
                    break

                # need more data: wait briefly, then feed silence so MME never starves
                try:
                    item = chunks.get(timeout=0.02)
                    if item is None or isinstance(item, tuple):
                        eof = True
                    else:
                        buf.extend(item)
                except queue.Empty:
                    self.stats["underruns"] += 1
                    self._write(np.zeros(PLAY_SAMPLES, dtype=np.float32))
        finally:
            self._speaking.clear()
            self._cancel.clear()
            self._playing_meta = None
            self._playback_until = time.time() + 0.6
            dt = (time.time() - t0) * 1000
            self.stats["total_ms"].append(dt)
            if len(self.stats["total_ms"]) > 100:
                self.stats["total_ms"] = self.stats["total_ms"][-100:]
