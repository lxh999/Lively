r"""stream_sampler.py — generic frame-stream sampler for the strategic VLM lane.

Implements the model-facing half of the "continuous H.264 + 5 FPS + dedup + history trim"
design, with zero game-specific ROIs:

  * fps_cap (default 5 FPS): hard ceiling on how many frames per second are offered to a VLM.
  * Generic grid dedup: divides the frame into an N x M grid (default 8x4) and compares each
    cell's mean-abs-diff on a small grayscale thumbnail. Static or near-static frames are
    dropped; partially changed frames report which screen sectors changed.
  * History trimming: keeps only frames inside `window_s` and at most `max_kept` entries;
    `context_for_model()` returns a bounded number of the most informative frames (oldest
    first) plus timestamps so audio/vision alignment is preserved by the caller.

The encoder side is already handled by video_stream.py (NVENC H.264 mp4 ring segments); this
module decides *which moments* a large VLM should actually pay image tokens for.
"""
from __future__ import annotations

import collections
import time

import numpy as np

_DIRS = {
    (0, 0): "左上", (1, 0): "上方", (2, 0): "右上",
    (0, 1): "左方", (1, 1): "中心", (2, 1): "右方",
    (0, 2): "左下", (1, 2): "下方", (2, 2): "右下",
}


class StreamSampler:
    def __init__(self, *, fps_cap: float = 5.0, grid_cols: int = 8, grid_rows: int = 4,
                 window_s: float = 6.0, max_kept: int = 12, diff_thresh: float = 5.0,
                 min_cells_changed: int = 1, thumb_size: tuple[int, int] = (160, 90)) -> None:
        self.fps_cap = float(fps_cap)
        self.grid_cols = int(grid_cols)
        self.grid_rows = int(grid_rows)
        self.window_s = float(window_s)
        self.max_kept = int(max_kept)
        self.diff_thresh = float(diff_thresh)
        self.min_cells_changed = int(min_cells_changed)
        self.thumb_size = thumb_size  # (w, h)
        self._win: collections.deque = collections.deque()  # items: dict(ts, thumb, cells, jpeg, score)
        self._last_offer_ts = -1e9
        self._last_thumb: np.ndarray | None = None
        self.stats = {"offered": 0, "accepted": 0, "dup_dropped": 0, "fps_dropped": 0}

    def _to_thumb(self, frame) -> np.ndarray:
        # Subsample FIRST (never compute full-res float means), then resize to thumbnail.
        arr = np.asarray(frame)
        th, tw = self.thumb_size[1], self.thumb_size[0]
        sh = max(1, arr.shape[0] // (th * 2))
        sw = max(1, arr.shape[1] // (tw * 2))
        sub = arr[::sh, ::sw]
        if sub.ndim == 3 and sub.shape[2] >= 3:
            sub = (sub[..., 0].astype(np.float32) * 0.299
                   + sub[..., 1].astype(np.float32) * 0.587
                   + sub[..., 2].astype(np.float32) * 0.114)
        yi = np.linspace(0, sub.shape[0] - 1, th).astype(np.int32)
        xi = np.linspace(0, sub.shape[1] - 1, tw).astype(np.int32)
        return sub[np.ix_(yi, xi)].astype(np.float32)

    def offer(self, frame, ts: float | None = None, *, jpeg_bytes: bytes | None = None,
              force: bool = False) -> dict:
        ts = time.time() if ts is None else float(ts)
        self.stats["offered"] += 1

        # 1) FPS cap (always enforced, even for forced frames unless force bypasses cap? Keep cap strict
        #    except explicit force=True used by external event triggers.)
        min_gap = 1.0 / max(0.5, self.fps_cap)
        if not force and (ts - self._last_offer_ts) < min_gap:
            self.stats["fps_dropped"] += 1
            return {"accepted": False, "reason": "fps_cap"}

        thumb = self._to_thumb(frame)
        cells = np.zeros(self.grid_cols * self.grid_rows, dtype=np.float32)
        cells_changed = 0
        hot_sectors: list[str] = []

        if self._last_thumb is not None and thumb.shape == self._last_thumb.shape:
            diff = np.abs(thumb - self._last_thumb)
            ch = thumb.shape[0] // self.grid_rows
            cw = thumb.shape[1] // self.grid_cols
            grid = np.zeros((self.grid_rows, self.grid_cols), dtype=np.float32)
            for r in range(self.grid_rows):
                for c in range(self.grid_cols):
                    val = float(diff[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw].mean())
                    grid[r, c] = val
                    cells[r * self.grid_cols + c] = val
                    if val >= self.diff_thresh:
                        cells_changed += 1
                        # Map to coarse 3x3 compass sector
                        gr = min(2, int(r * 3 / self.grid_rows))
                        gc = min(2, int(c * 3 / self.grid_cols))
                        d = _DIRS[(gc, gr)]
                        if d not in hot_sectors:
                            hot_sectors.append(d)

        self._last_thumb = thumb
        self._last_offer_ts = ts

        # 2) Duplicate drop (only when we have a reference frame to compare against)
        if not force and self.stats["accepted"] > 0 and cells_changed < self.min_cells_changed:
            self.stats["dup_dropped"] += 1
            return {"accepted": False, "reason": "duplicate", "changed_cells": cells_changed}

        # 3) Accept and trim history window
        score = float(cells.mean()) + 0.5 * cells_changed
        self._win.append({
            "ts": ts, "thumb": thumb, "jpeg": jpeg_bytes,
            "cells_changed": cells_changed, "hot": hot_sectors, "score": score,
        })
        self._trim(ts)
        self.stats["accepted"] += 1
        return {
            "accepted": True,
            "reason": "ok",
            "ts": ts,
            "changed_cells": cells_changed,
            "hot_regions": hot_sectors[:5],
            "kept_frames": len(self._win),
        }

    def _trim(self, now_ts: float) -> None:
        cutoff = now_ts - self.window_s
        while self._win and self._win[0]["ts"] < cutoff:
            self._win.popleft()
        while len(self._win) > self.max_kept:
            self._win.popleft()

    def context_for_model(self, *, max_frames: int = 3) -> tuple[list, str]:
        """Pick up to `max_frames` informative frames from the current window.

        Always includes the newest accepted frame (the 'now' anchor), and fills remaining
        slots with the highest-change earlier frames, returned oldest-first so temporal order
        is natural for the VLM. Returns (frames, motion_summary_text).
        """
        if not self._win:
            return [], ""
        items = list(self._win)
        newest = items[-1]
        older = sorted(items[:-1], key=lambda x: x["score"], reverse=True)
        picked = older[:max(0, max_frames - 1)] + [newest]
        picked.sort(key=lambda x: x["ts"])

        base = newest["ts"]
        desc_parts = []
        for it in picked:
            dt = it["ts"] - base
            hot = "/".join(it["hot"][:3]) if it["hot"] else "画面稳定"
            desc_parts.append(f"t{dt:+.1f}s: {hot}")
        summary = f"最近{self.window_s:.0f}秒保留{len(items)}个变化帧，本次选{len(picked)}帧；" + "；".join(desc_parts)
        return picked, summary
