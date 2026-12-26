"""vision_bridge.py - connect the perception ring buffer to the workers' eyes.

The perception layer captures at 30fps and keeps the last N frames in a ring buffer
(cheap, no model call). When a worker wakes up, it needs to SEE the current screen - not
just the diff score. This module bridges the two:

  perception.latest()  ->  (img, diff, ts)
  VisionBridge.image_b64(max_age_s, max_side)  ->  base64 PNG (or None if too stale)

The bridge enforces two budgets:
  * max_age_s: if the latest frame is older than this, the screen has been static for a
    while; sending a stale frame would make the model act on outdated information. Return
    None and let the worker decide (it can still reason over the timeline text).
  * max_side: downscale before encoding so the VLM prefill stays cheap. <= 0 means NO
    downscale - feed the full-resolution frame so the model's pixel coordinates match the
    physical screen 1:1 (a downscaled frame makes every click coordinate wrong).

Encoding is done on demand (the worker calls it when it wakes), not on the capture thread -
the capture loop must never block on PIL.
"""

from __future__ import annotations

import base64
import io
import threading
import time
from collections import deque
from typing import Callable

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None


class VisionBridge:
    """Turns perception frames into VLM-ready image content for the workers.

    `source` is any callable returning (img, diff, ts) | None - in production it is
    perception.latest; in tests it can be a fake.

    The bridge also keeps a small frame history (ts only, no image copies) so the orchestrator can resolve audio-video frame anchors: when the user says "把这个移到右边", the frame that was on screen at speech onset is what "这个" refers to. frame_history(window_s) returns [(ts, ...)] within the window.
    """

    def __init__(self, source: Callable[[], tuple[np.ndarray, float, float] | None], *,
                 max_age_s: float = 2.0, max_side: int = 512, dedup_min_gap: float = 0.1,
                 history_size: int = 64,
                 source_series: Callable[[], list[tuple[np.ndarray, float, float]]] | None = None) -> None:
        if Image is None:
            raise RuntimeError("Pillow is required for vision_bridge; pip install pillow")
        self._source = source
        self._source_series = source_series   # the ring buffer: the frame series the model reads as a timeline
        self._max_age = max_age_s
        self._max_side = max_side
        # frame dedup for image_b64 (the model-side path): when the same frame (same ts) is asked for again within `dedup_min_gap`, return the cached encoding instead of re-encoding + re-prefilling it. jpeg_bytes (the live-view path) is NOT deduped - it must stay real-time. dedup_min_gap<=0 disables dedup.
        self._dedup_gap = dedup_min_gap
        self._cache: tuple[float, str] | None = None  # (ts, b64) of the last encoded frame
        # frame history for audio-video anchoring: monotonic ts of every distinct frame seen (no image copies - cheap). The orchestrator resolves a speech-start anchor against this. Thread-safe (the capture thread appends via note_frame; readers call frame_history).
        self._hist_lock = threading.Lock()
        self._hist: deque[float] = deque(maxlen=history_size)
        # (w, h) of the most recently encoded frame - the coordinate space the model sees. The
        # worker prompt quotes this so the model's click coordinates land in the same space.
        self.last_size = None
        self.stats = {"encodes": 0, "stale_skips": 0, "last_ms": 0.0, "dedup_hits": 0}

    def note_frame(self, ts: float) -> None:
        """Record a frame's monotonic ts into the history (called by whoever feeds frames)."""
        with self._hist_lock:
            if not self._hist or ts > self._hist[-1]:
                self._hist.append(ts)

    def frame_history(self, window_s: float = 1.0) -> list[float]:
        """The monotonic ts of frames seen within the last `window_s` seconds (newest last)."""
        now = time.monotonic()
        with self._hist_lock:
            return [t for t in self._hist if now - t <= window_s]

    def image_b64(self) -> str | None:
        """The latest frame as base64 PNG, or None if unavailable/too stale.

        Deduped: a repeated request for the SAME frame within `dedup_min_gap` returns the cached encoding (no re-encode, no extra prefill). A different frame always re-encodes.
        """
        got = self._source()
        if got is None:
            return None
        img, _diff, ts = got
        if time.monotonic() - ts > self._max_age:
            self.stats["stale_skips"] += 1
            return None
        # record the frame into the history for audio-video anchoring (cheap; every distinct frame)
        self.note_frame(ts)
        if (self._dedup_gap > 0 and self._cache is not None and self._cache[0] == ts
                and time.monotonic() - ts <= self._dedup_gap):
            self.stats["dedup_hits"] += 1
            return self._cache[1]
        b64 = self._encode(img)
        self._cache = (ts, b64)
        return b64

    def latest_ts(self) -> float | None:
        """The monotonic ts of the latest frame (None when nothing captured). The worker attaches this to the
        command it dispatches, so the executor can tell how old the frame the model acted on was."""
        got = self._source()
        return got[2] if got is not None else None

    def image_series_b64(self, max_frames: int = 4, min_gap_s: float = 0.15) -> list[tuple[str, float]]:
        """The frame series from the ring buffer, oldest first, as [(base64 PNG, ts)], sampled so consecutive
        frames differ enough and are at least `min_gap_s` apart. The model reads this series as a timeline and
        reads out what moved (a menu popping up, a page still loading, an animation not finished) - the
        video-stream perception the design asks for. Returns [] when no series source is wired or nothing fresh."""
        if self._source_series is None:
            return []
        try:
            frames = self._source_series()
        except Exception:
            return []
        if not frames:
            return []
        now = time.monotonic()
        out: list[tuple[str, float]] = []
        last_ts: float | None = None
        for img, _diff, ts in frames:
            if now - ts > self._max_age:
                continue                                   # stale: not part of the current timeline
            if last_ts is not None and (ts - last_ts) < min_gap_s:
                continue                                   # too close to the last kept frame: dedup
            out.append((self._encode(img), ts))
            last_ts = ts
            if len(out) >= max_frames:
                break
        return out

    def image_b64_with_ts(self) -> tuple[str | None, float | None]:
        """(base64 PNG, frame ts) for the latest frame, or (None, None) when unavailable/too stale. The ts is the
        frame's monotonic capture time: the worker carries it on the command so the executor can drop a command
        whose frame has gone stale by the time it is executed."""
        got = self._source()
        if got is None:
            return None, None
        img, _diff, ts = got
        if time.monotonic() - ts > self._max_age:
            self.stats["stale_skips"] += 1
            return None, None
        self.note_frame(ts)
        if (self._dedup_gap > 0 and self._cache is not None and self._cache[0] == ts
                and time.monotonic() - ts <= self._dedup_gap):
            self.stats["dedup_hits"] += 1
            return self._cache[1], ts
        b64 = self._encode(img)
        self._cache = (ts, b64)
        return b64, ts

    def jpeg_bytes(self, quality: int = 82, max_side: int = 0):
        """Latest frame as (jpeg_bytes, (width, height), age_ms) for HTTP live-view clients.

        Full resolution by default (max_side<=0) so click coordinates in pixel space map 1:1
        onto the physical screen. Returns None when no fresh frame is available.
        """
        got = self._source()
        if got is None:
            return None
        img, _diff, ts = got
        age_ms = (time.monotonic() - ts) * 1000.0
        if age_ms > self._max_age * 1000.0:
            return None
        h, w = img.shape[:2]
        scale = min(1.0, float(max_side) / max(h, w)) if max_side > 0 else 1.0
        rgb = img[:, :, ::-1] if img.ndim == 3 and img.shape[2] == 3 else img
        pil = Image.fromarray(np.ascontiguousarray(rgb))
        if scale < 1.0:
            pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=quality)
        return buf.getvalue(), pil.size, round(age_ms, 1)

    def image_content(self) -> list[dict]:
        """An OpenAI-style content block list for the engine (image + empty text placeholder
        is NOT added here; the caller appends its own text block). Returns [] when no frame."""
        b64 = self.image_b64()
        if not b64:
            return []
        return [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]

    def _encode(self, img: np.ndarray) -> str:
        t0 = time.monotonic()
        h, w = img.shape[:2]
        scale = min(1.0, float(self._max_side) / max(h, w)) if self._max_side > 0 else 1.0
        # dxcam gives BGR; PIL wants RGB
        rgb = img[:, :, ::-1] if img.ndim == 3 and img.shape[2] == 3 else img
        pil = Image.fromarray(np.ascontiguousarray(rgb))
        if scale < 1.0:
            pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
        self.last_size = pil.size   # (w, h) actually fed to the model -> its coordinate space
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        self.stats["encodes"] += 1
        self.stats["last_ms"] = round((time.monotonic() - t0) * 1000, 1)
        return base64.b64encode(buf.getvalue()).decode()