"""perception.py - the perception layer: 30fps screen capture + diff detection.

This is the "always-running belt" of Paradigm A. It captures the screen at a fixed
rate (default 30fps), computes a diff score against the previous frame, and feeds
the result to the orchestrator's trigger engine:

  * every frame -> timeline event (kind="screen") with its diff score
  * diff >= threshold -> trigger engine notes a significant change (wakes thinking)

Design notes:
  * dxcam (DXGI zero-copy) for capture: ~6ms/frame at 4K, >150fps capable. We cap
    at 30fps because that is the agreed stream rate - capturing faster just burns
    power without giving the model more to look at.
  * Diff is computed on a downscaled grayscale image (cheap): mean absolute difference
    of pixel intensities, normalized to 0..1. This is the "is anything happening"
    signal, not a semantic one - the semantic understanding happens in the workers.
  * The capture loop NEVER blocks on the model. It only appends to the timeline and
    pokes the trigger engine. Model calls happen in the workers, on their own threads.
  * Frames are kept in a small ring buffer so a worker that wakes up can grab the
    latest frame (for VLM encoding via the sidecar) without waiting for the next one.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

import numpy as np

try:
    import dxcam
except ImportError:
    dxcam = None

from timeline import Timeline


# diff detection params (tuned for desktop/game screens)
DOWN_SCALE = 8        # downscale factor for diff computation (4K -> ~480p equivalent)
DIFF_THRESHOLD = 0.02  # normalized mean-abs-diff above this = "significant change"
                         # (0..1 scale; 0.02 ~ subtle UI change, 0.1+ ~ major change)

# perceptible-frame gate params (the model-side effective perception rate). The capture loop keeps running at full speed (30fps); only the frames that reach the timeline / trigger are gated here: a frame is "perceptible" when it differs enough from the last PERCEPTIBLE frame AND at least `min_gap` has passed since it. This caps the model-side effective perception at ~1/percept_fps and dedups repeated frames - the server-side dedup + history-trim half of the design. The ring buffer still keeps every frame (img, diff, ts), so time/motion features stay available to the server.


class ScreenPerception:
    """30fps screen capture + diff detection, feeding the orchestrator.

    `on_frame` is called for every captured frame with (img, diff, ts). The orchestrator
    wires it to append a timeline event + poke the trigger engine.
    """

    def __init__(
        self,
        *,
        target_fps: float = 30.0,
        diff_threshold: float = DIFF_THRESHOLD,
        region: tuple[int, int, int, int] | None = None,  # (left, top, width, height); None = full screen
        on_frame: Callable[[np.ndarray, float, float], None] | None = None,
        ring_size: int = 8,
    ) -> None:
        if dxcam is None:
            raise RuntimeError("dxcam is not installed; run: pip install dxcam")
        self._target_fps = target_fps
        self._diff_threshold = diff_threshold
        self._region = region
        self._on_frame = on_frame
        self._ring: deque[tuple[np.ndarray, float, float]] = deque(maxlen=ring_size)
        self._lock = threading.Lock()
        self._small_prev: np.ndarray | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        self._cam = None
        self.stats = {"frames": 0, "changes": 0, "last_change_ts": 0.0, "fps": 0.0}
        self._fps_window: deque[float] = deque(maxlen=64)

    # -- lifecycle -------------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        # dxcam: DXGI desktop duplication, zero-copy. The numpy processor backend avoids cv2
        # (dxcam 6.x defaults to processor_backend="cv2", which crashes the capture loop when
        # cv2 is not installed - the frame stream then dies silently and /frame reports no frame).
        # Creation is retried: Windows reports DXGI_ERROR_DEVICE_REMOVED ("资源无法使用") when the
        # desktop-duplication device is busy (several instances started, or the display stack is
        # resetting) - it is transient, so retry for a few seconds before giving up. The capture
        # loop never dies on a missing frame (grab() -> None is skipped), so a late start is safe.
        kwargs = {"output_idx": 0, "output_color": "BGR", "processor_backend": "numpy"}
        if self._region:
            kwargs["region"] = self._region
        cam = None
        last_err = None
        for attempt in range(12):                      # up to ~6 s of retrying
            try:
                cam = dxcam.create(**kwargs)
                break
            except Exception as e:
                last_err = e
                time.sleep(0.5)
        if cam is None:
            raise RuntimeError(
                f"dxcam could not create the capture device after retries: {last_err}"
            ) from last_err
        self._cam = cam
        self._cam.start(target_fps=self._target_fps, video_mode=False)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="lively-perception")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cam is not None:
            try:
                self._cam.stop()
            except Exception:
                pass

    # -- the capture loop -------------------------------------------------------

    def _loop(self) -> None:
        while self._running:
            img = self._cam.grab()
            if img is None:
                time.sleep(0.002)
                continue
            now = time.monotonic()
            diff = self._diff(img)
            self.stats["frames"] += 1
            self._fps_window.append(now)
            # fps over the last ~2s
            while self._fps_window and now - self._fps_window[0] > 2.0:
                self._fps_window.popleft()
            self.stats["fps"] = round(len(self._fps_window) / 2.0, 1) if self._fps_window else 0.0

            significant = diff >= self._diff_threshold
            if significant:
                self.stats["changes"] += 1
                self.stats["last_change_ts"] = now

            with self._lock:
                self._ring.append((img, diff, now))

            if self._on_frame is not None:
                try:
                    self._on_frame(img, diff, now)
                except Exception as e:
                    # a bad callback must not kill the capture loop, but record the error
                    self.stats["callback_errors"] = self.stats.get("callback_errors", 0) + 1
                    self.stats["last_error"] = f"{type(e).__name__}: {e}"

    def _diff(self, img: np.ndarray) -> float:
        """Normalized mean-abs-diff against the previous frame, on a downscaled grayscale.

        Returns 0.0 for the first frame (nothing to compare) up to ~1.0 for a total change.
        """
        small = img[::DOWN_SCALE, ::DOWN_SCALE].mean(axis=2).astype(np.float32)
        if self._small_prev is None:
            self._small_prev = small
            return 0.0
        diff = float(np.abs(small - self._small_prev).mean()) / 255.0
        self._small_prev = small
        return diff

    # -- accessors --------------------------------------------------------------

    def latest(self) -> tuple[np.ndarray, float, float] | None:
        """The most recent (img, diff, ts), or None if nothing captured yet."""
        with self._lock:
            return self._ring[-1] if self._ring else None

    def ring(self) -> list[tuple[np.ndarray, float, float]]:
        """A snapshot of the whole ring buffer, oldest first - the frame series the model reads as a
        timeline (menu popping up, a page still loading, an animation not finished). Copy under the lock so
        the capture loop never mutates the list while a reader walks it."""
        with self._lock:
            return list(self._ring)

    def seconds_since_change(self) -> float:
        ts = self.stats["last_change_ts"]
        return time.monotonic() - ts if ts else float("inf")


# --------------------------------------------------------------------------- orchestrator wiring


def wire_perception(orch, perception: ScreenPerception, *, log_every: float = 1.0,
                    log_threshold: float | None = None, percept_fps: float = 10.0,
                    percept_min_gap: float = 0.1, percept_diff_min: float = 0.02) -> None:
    """Connect a ScreenPerception to an Orchestrator: every frame -> trigger, key frames -> timeline.

    Writing 30 screen events/s would flood the shared timeline (and the model's prompt)
    and drown out thoughts, actions and replies. Instead:
      * every frame updates the trigger engine's diff state (cheap, no log write)
      * significant changes AND a 1s quiet heartbeat write to the timeline
      * the image itself stays in the perception ring buffer for VLM encoding

    Perceptible-frame gate (the model-side effective perception rate): a frame only reaches the timeline / trigger when it differs enough from the last PERCEPTIBLE frame AND at least `percept_min_gap` has passed since it. This caps the model-side effective perception at ~percept_fps and dedups repeated frames (server-side dedup). The capture loop itself keeps running at full speed; the ring buffer keeps every frame so time/motion features stay available to the server.

    This is the one-line glue the main program uses:
        perception = ScreenPerception(target_fps=30)
        wire_perception(orch, perception)
        perception.start()
    """
    te = orch._te
    thr = log_threshold if log_threshold is not None else te._screen_threshold
    last_log = [0.0]
    # perceptible-frame gate state (all under one list so the closure can mutate it)
    gate = {"last_ts": 0.0, "last_small": None}

    def _on_frame(img: np.ndarray, diff: float, ts: float) -> None:
        now = time.monotonic()
        # -- perceptible-frame gate: dedup + rate cap on what reaches the model side --
        small = img[::DOWN_SCALE, ::DOWN_SCALE].mean(axis=2).astype(np.float32) if img is not None else None
        if small is not None and gate["last_small"] is not None:
            d_prev = float(np.abs(small - gate["last_small"]).mean()) / 255.0
        else:
            d_prev = diff  # first perceptible frame: use its own diff as the change signal
        if small is not None and d_prev >= percept_diff_min and (now - gate["last_ts"]) >= percept_min_gap:
            gate["last_ts"] = now
            if small is not None:
                gate["last_small"] = small
            perceptible = True
        else:
            perceptible = False

        if perceptible and (diff >= thr or (now - last_log[0]) >= log_every):
            last_log[0] = now
            orch.note_screen(diff, desc=f"frame diff={diff:.3f}")
        elif not perceptible:
            # still keep the trigger's diff/state fresh, without polluting the timeline
            te.note_screen(diff)

    perception._on_frame = _on_frame