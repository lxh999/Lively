"""video_stream.py - the screen as a resident H.264 video stream (NVENC hardware encoding).

The perception layer captures at 30fps. Instead of keeping every frame as an independent PNG, this
encodes the screen into a continuous H.264 stream with NVENC (the RTX card's hardware encoder):
inter-frame prediction means only the CHANGED regions produce P-frame residual macroblocks - a static
screen costs almost no bits, a menu popping up costs only that menu's pixels. The model gets a
time-ordered frame series (a video) and reads out the dynamic process itself: a menu appearing, a page
still loading, an animation not finished.

`VideoStream.feed(img_bgr)` is called from the capture loop (cheap: NVENC runs on the GPU, the CPU
only hands the frame over). `recent_video_bytes(window_s)` returns the last `window_s` seconds of the
stream as an H.264 file's bytes, ready to feed the engine as a video_url (data: URL).

Design notes:
  * NVENC needs >= 256x256 (the encoder refuses smaller frames); we downscale the screen to a
    multiple-of-2 size that fits, keeping the aspect ratio.
  * The stream is a ring of encoded keyframe-aligned segments: we cut a new segment every `segment_s`
    seconds (each starting with a keyframe) so `recent_video_bytes` can hand back a decodable clip
    without decoding the whole history.
  * Encoding is lossy by design (H.264); the quality knob trades bits for fidelity. The model reads
    motion and layout, not pixel-exact text, so a moderate bitrate is plenty.
"""
from __future__ import annotations

import io
import os
import tempfile
import threading
import time
from collections import deque

import numpy as np

try:
    import av
except ImportError:
    av = None


class VideoStream:
    """The screen as a resident H.264 stream, NVENC-encoded.

    `feed(img_bgr)` from the capture loop; `recent_video_bytes(window_s)` for the worker. Thread-safe:
    the capture thread feeds, worker threads read.
    """

    def __init__(self, *, width: int = 1280, height: int = 720, fps: float = 15.0,
                 bitrate: int = 2_000_000, segment_s: float = 2.0, keep_s: float = 8.0,
                 codec: str = "h264_nvenc") -> None:
        if av is None:
            raise RuntimeError("PyAV is required for video_stream; pip install av")
        # NVENC needs even dimensions >= 256; snap to a multiple of 2 and clamp the small side up
        self.width = max(256, width - (width % 2))
        self.height = max(256, height - (height % 2))
        self.fps = fps
        self.bitrate = bitrate
        self.segment_s = segment_s
        self.keep_s = keep_s
        self.codec = codec
        self._lock = threading.Lock()
        # ring of encoded segments: each is (start_ts, mp4 bytes) - a self-contained, decodable clip
        self._segments: deque[tuple[float, bytes]] = deque()
        self._container = None                # the live mp4 container (created lazily on first feed)
        self._enc = None                      # the live NVENC encoder
        self._seg_path = None                 # the current segment's temp mp4 file
        self._seg_start = 0.0                 # monotonic ts of the current segment's first frame
        self._frame_count = 0
        self.stats = {"fed": 0, "encoded": 0, "segments": 0, "last_ms": 0.0, "errors": 0}

    # -- the capture side ------------------------------------------------------

    def feed(self, img_bgr: np.ndarray) -> None:
        """One captured frame (BGR, HxWx3) into the stream. Cheap: NVENC does the work on the GPU."""
        if img_bgr is None or av is None:
            return
        try:
            t0 = time.monotonic()
            frame = self._to_frame(img_bgr)
            if self._enc is None:
                self._open_encoder()
            assert self._enc is not None
            for packet in self._enc.encode(frame):
                self._container.mux(packet)   # the mp4 container writes the packet (moov on close)
            self._frame_count += 1
            self.stats["fed"] += 1
            self.stats["encoded"] += 1
            self.stats["last_ms"] = round((time.monotonic() - t0) * 1000, 2)
            # cut a new segment every segment_s: the current one becomes a decodable clip
            now = time.monotonic()
            if now - self._seg_start >= self.segment_s:
                self._close_segment(now)
            self._trim(now)
        except Exception as e:
            self.stats["errors"] += 1
            self.stats["last_error"] = f"{type(e).__name__}: {e}"

    def _open_encoder(self) -> None:
        """Open a fresh mp4 container + NVENC encoder. The container is a real file (mp4's moov atom needs
        to seek back on close, which a BytesIO sink does not support reliably); the segment's bytes are
        read back when it closes."""
        self._seg_start = time.monotonic()
        self._seg_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False, dir=None)
        self._container = av.open(self._seg_path.name, mode="w", format="mp4")
        self._enc = self._container.add_stream(self.codec, rate=int(self.fps))
        self._enc.width = self.width
        self._enc.height = self.height
        self._enc.pix_fmt = "yuv420p"
        self._enc.bit_rate = self.bitrate
        self._enc.max_b_frames = 0             # low-latency: no B-frames (the model reads live motion)
        self._enc.open()

    def _close_segment(self, now: float) -> None:
        """Finish the current segment (close the mp4 container, which flushes the encoder and writes the
        moov atom) and push its bytes into the ring; the temp file is removed after the read."""
        if self._container is not None:
            try:
                self._container.close()        # closes the muxer + encoder, writes the mp4 moov atom
            except Exception:
                pass
            self._container = None
            self._enc = None
        data = b""
        if self._seg_path is not None:
            try:
                with open(self._seg_path.name, "rb") as f:
                    data = f.read()
            except OSError:
                data = b""
            try:
                os.unlink(self._seg_path.name)
            except OSError:
                pass
            self._seg_path = None
        if data:
            with self._lock:
                self._segments.append((self._seg_start, data))
                self.stats["segments"] += 1
        self._seg_start = now

    def _trim(self, now: float) -> None:
        with self._lock:
            while self._segments and now - self._segments[0][0] > self.keep_s:
                self._segments.popleft()

    def _to_frame(self, img_bgr: np.ndarray):
        """BGR HxWx3 -> a yuv420p VideoFrame at the stream's size (downscaled, aspect kept)."""
        h, w = img_bgr.shape[:2]
        scale = min(self.width / w, self.height / h)
        nw, nh = max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)
        # nearest-neighbour resize is fine for the model's motion reading and avoids PIL on the hot path
        ys = (np.arange(nh) * h / nh).astype(np.int32).clip(0, h - 1)
        xs = (np.arange(nw) * w / nw).astype(np.int32).clip(0, w - 1)
        small = img_bgr[np.ix_(ys, xs)]
        rgb = small[:, :, ::-1]
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        return frame.reformat(format="yuv420p")

    # -- the worker side ------------------------------------------------------

    def recent_video_bytes(self, window_s: float = 4.0) -> bytes | None:
        """The most recent segment's mp4 bytes (a self-contained, decodable clip covering up to
        `window_s` of screen), or None when nothing is buffered yet. The worker feeds this to the engine
        as a video_url (data: URL); the engine samples frames from it (fps/max_frames) and the model reads
        the motion. Each segment is its own mp4, so the bytes are always a valid video on their own."""
        now = time.monotonic()
        with self._lock:
            segs = [(ts, data) for ts, data in self._segments if now - ts <= window_s]
        if not segs:
            return None
        # the newest segment: a complete mp4 clip (the encoder flushes on container close, so every
        # closed segment is decodable on its own)
        return segs[-1][1]

    def stop(self) -> None:
        with self._lock:
            if self._container is not None:
                try:
                    self._container.close()
                except Exception:
                    pass
                self._container = None
                self._enc = None
            if self._seg_path is not None:
                try:
                    os.unlink(self._seg_path.name)
                except OSError:
                    pass
                self._seg_path = None