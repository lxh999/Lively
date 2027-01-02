"""main.py - Lively main assembly: wire everything into a running system.

    perception (30fps screen) --> timeline --> trigger --> router --> workers
                                      ^                                      |
                                      |                                      v
                                   TTS  <---- reply events  <----  TFT executor (driver)

Run:
    python main.py            # uses BasaltEngine at http://127.0.0.1:8080 + TFT driver
    python main.py --mock     # MockEngine + no-op executor: full loop without GPU/driver

The assembly is deliberately thin: every piece is importable and testable on its own
(see _test_wiring.py), and main.py only decides how they connect and where the config
comes from. Engine URL, model, and thresholds are read from the environment with
sensible defaults so the same file works in the mock and real setups.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import webbrowser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from timeline import Timeline
from engine import BasaltEngine, MockEngine
from orchestrator import Orchestrator
from perception import ScreenPerception, wire_perception
from vision_bridge import VisionBridge

# config via env with defaults (same spirit as the Skydive config.py)
BASALT_URL = os.environ.get("LIVELY_BASALT_URL", "http://127.0.0.1:8080")
BASALT_MODEL = os.environ.get("LIVELY_BASALT_MODEL", "")  # empty = engine's loaded model
TTS_URL = os.environ.get("LIVELY_TTS_URL", "http://127.0.0.1:5000")
STREAM_FPS = float(os.environ.get("LIVELY_FPS", "30"))
SCREEN_DIFF_THRESHOLD = float(os.environ.get("LIVELY_DIFF", "0.25"))
HEARTBEAT = float(os.environ.get("LIVELY_HEARTBEAT", "15.0"))  # 15s: the task brain patrols less often so the chat brain never queues behind it


def _make_video_feeder(base_cb, video_stream):
    """Wrap the perception layer's frame callback so every captured frame also feeds the H.264 stream
    (NVENC on the GPU, cheap on the CPU). The base callback (timeline / trigger) still runs untouched."""
    def _cb(img, diff, ts):
        try:
            video_stream.feed(img)
        except Exception:
            pass                                   # a bad frame must never kill the capture loop
        if base_cb is not None:
            base_cb(img, diff, ts)
    return _cb


class Lively:
    """The assembled system. Owns the lifecycle; the Orchestrator owns the loop."""

    def __init__(self, *, mock: bool = False) -> None:
        self.mock = mock
        # In a PyInstaller onefile exe, __file__ points at the temporary extraction
        # directory; put the timeline log next to the exe instead (persists across runs).
        base_dir = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
        self.tl = Timeline(path=os.path.join(base_dir, "timeline.jsonl"))
        self.engine = MockEngine() if mock else BasaltEngine(BASALT_URL)

        # perception: 30fps screen capture + diff detection
        self.perception = ScreenPerception(target_fps=STREAM_FPS, diff_threshold=SCREEN_DIFF_THRESHOLD)
        # vision bridge: workers attach the latest fresh frame to their prompts.
        # max_side=0 = full resolution: the model sees the screen at native size, so its
        # pixel coordinates map 1:1 onto the physical screen (no downscale -> no coordinate
        # mismatch). basalt accepts up to 16,384 image tokens / 16.7M pixels per image, so a
        # 2560x1440 frame (~3.7M px) fits comfortably.
        self.vision = VisionBridge(self.perception.latest, max_age_s=2.0, max_side=0,
                                   source_series=self.perception.ring)
        # the screen as a resident H.264 stream (NVENC hardware encoding): inter-frame prediction means
        # only changed regions cost bits, and the worker attaches its recent clip to a live session so the
        # model reads the dynamic process (a menu popping up, a page still loading). Real mode only.
        self.video_stream = None
        if not mock:
            try:
                from video_stream import VideoStream
                self.video_stream = VideoStream(width=1280, height=720, fps=15.0,
                                                bitrate=2_000_000, segment_s=2.0, keep_s=8.0)
            except Exception as e:
                print(f"[lively] video stream unavailable ({e}); workers fall back to frame series")
                self.video_stream = None

        # executor: TFT driver in real mode, no-op in mock
        if mock:
            executor = None  # Orchestrator falls back to its no-op
            self.desktop_executor = None
        else:
            import executor_hybrid
            import executor_desktop
            hybrid = executor_hybrid.HybridExecutor()
            self.desktop_executor = executor_desktop.DesktopExecutor()
            # let the desktop executor's wait/see/find_window read live frames
            executor_desktop._set_screen(self.vision)
            # spec item 5: the independent incremental-command channel. The worker dispatches a command
            # and gets a future back immediately (it keeps generating/deciding); a background thread
            # runs the action. The frame-stale guard runs on the dispatching thread, so a stale command
            # never enters the queue.
            executor = executor_desktop.QueuedExecutor(hybrid)
        self.executor = executor

        # 2026-12-27: real-time fast loop. Game / desktop-GUI directives go through FastLoop.submit()
        # (local geometry <100ms, semantic planner ~1s) instead of the worker LLM queue (5-9s +
        # frame-stale drops). Real mode only: the loop needs the engine + the board executor.
        self.fast_loop = None
        if not mock:
            try:
                import fast_loop as _flmod
                self.fast_loop = _flmod.FastLoop(self, basalt_url=BASALT_URL)
                # real directives must actually fire: dry_run off. The loop stays idle until a
                # directive arrives (submit() wakes it); no background cycles run on an idle desktop.
                self.fast_loop.config(dry_run=False)
            except Exception as e:
                print(f"[lively] fast loop unavailable ({e}); directives fall back to the worker path")
                self.fast_loop = None

        self.orch = Orchestrator(
            self.engine, executor=executor, timeline=self.tl,
            screen_diff_threshold=SCREEN_DIFF_THRESHOLD, heartbeat_interval=HEARTBEAT,
            vision=self.vision, video_stream=self.video_stream,
            fast_loop=self.fast_loop,
            coord_standby=(os.environ.get("LIVELY_COORD_STANDBY", "1") != "0"),
        )
        wire_perception(self.orch, self.perception)
        # feed the screen into the H.264 stream from the capture loop (NVENC on the GPU, cheap on the CPU)
        if self.video_stream is not None:
            self.perception._on_frame = _make_video_feeder(self.perception._on_frame, self.video_stream)

        # TTS: dialogue replies are spoken (optional; only in real mode)
        self.tts = None
        if not mock:
            try:
                # append (not insert(0)) so Lively's own modules are never
                # shadowed by Skydive1's directory
                sys.path.append(r"D:\Skydive")
                from tts2 import TTSEngine2
                # Follow the Windows default output device: the old hard-coded "耳机 (USB AUDIO)"
                # preference sent speech to a device the user was not listening to (built-in
                # default is now the FiiO K7 speakers). TTSEngine2 adds a 1.5s jitter buffer
                # and silence-on-underrun to stop the crackling heard with the 600ms buffer.
                try:
                    import sounddevice as _sd
                    _default_out = _sd.default.device[1]
                    if _default_out is None or _default_out < 0:
                        _default_out = None
                except Exception:
                    _default_out = None
                self.tts = TTSEngine2(base_url=TTS_URL, device=_default_out)
            except Exception as e:
                print(f"[lively] TTS unavailable ({e}); replies will only be written to the timeline")

        # persistent voice call (console 语聊 button): auto-starts ASR/TTS services on demand
        from voice_chat import VoiceChat
        self.voice_chat = VoiceChat(self.orch, tts=self.tts)
        # 2027-01-02 duplex: TTS reports on_spoken (spoken segments) and stops NOW on barge/interrupt
        self.orch.set_tts(self.tts)

    def start(self) -> None:
        self.orch.start()
        self.perception.start()
        print(f"[lively] running: engine={'mock' if self.mock else BASALT_URL}, "
              f"fps={STREAM_FPS}, diff={SCREEN_DIFF_THRESHOLD}, heartbeat={HEARTBEAT}, "
              f"timeline={self.tl._path}", flush=True)
        # open the consoles: basalt engine console + Lively live console
        self._open_consoles()
        if self.tts:
            try:
                self.tts.start()   # open the output stream + start the playback queue consumer
            except Exception as e:
                print(f"[lively] TTS start failed ({e}); replies will be text-only", flush=True)
                self.tts = None
                self.voice_chat.tts = None
            else:
                print("[lively] TTS online:", TTS_URL)
                self.orch.set_tts(self.tts)
                import threading
                threading.Thread(target=_watch_replies, args=(self,), daemon=True).start()

    def _open_consoles(self) -> None:
        """Open the relevant browser consoles so the user can watch the system live.

        Browser launches run in a daemon thread: ShellExecute can block for seconds on
        Windows, and must never delay the console server or the main loop.
        """
        # 1. Lively API bridge: DSH is the dialogue console now, so this serves
        #    /events, /talk and /voicechat over HTTP without opening a browser window.
        try:
            import console2
            console2.serve(self, open_browser=False)
        except Exception as e:
            print(f"[lively] console unavailable ({e})", flush=True)
        # 2. basalt engine console (only in real mode; mock has no engine)
        if not self.mock:
            url = f"{BASALT_URL}/"
            print(f"[lively] opened engine console: {url}", flush=True)
            import threading
            threading.Thread(target=_async_open, args=(url,), daemon=True).start()

    def stop(self) -> None:
        self.orch.stop()
        self.perception.stop()
        print("[lively] stopped")


def _async_open(url: str) -> None:
    """Open a URL without blocking the caller (ShellExecute can hang on Windows)."""
    try:
        webbrowser.open(url)
    except Exception:
        pass


def _watch_replies(app: Lively) -> None:
    """Speak NEW dialogue replies as they land on the timeline (real mode only).

    Baselines on the timeline's monotonic append number (`n`), never on `seq`: `seq` is the
    in-memory index and gets reused after a compaction or a reload, which made the watcher
    treat already-spoken history as new and replay it at startup. With `n` the baseline is the
    last event that existed when this process started, so only replies appended afterwards are
    spoken - a restart stays silent until the user actually says something.
    """
    if app.tts is None:
        return
    seen_n = app.tl.last_n()
    while True:
        try:
            events = app.tl.all()
        except Exception:
            time.sleep(0.1)
            continue
        for e in events:
            if e.n <= seen_n:
                continue
            seen_n = e.n
            # Broadcast off: replies stay text-only, skipping the whole speech-synthesis latency.
            vc = getattr(app, "voice_chat", None)
            if vc is not None and not getattr(vc, "broadcast", True):
                continue
            if e.kind == "reply_segment":
                # 2027-01-02 duplex 按句播报: every FINAL sentence goes to TTS the moment it lands
                # (final=False revisions are live captions only, never spoken)
                if not e.data.get("final"):
                    continue
                seg = (e.data.get("text") or "").strip()
                if not seg:
                    continue
                try:
                    app.tts.say(seg, reply_id=e.data.get("reply_id"), idx=e.data.get("idx"))
                except Exception:
                    pass
                continue
            if e.kind in ("duplex_barge", "duplex_interrupt"):
                # stop playback now (the coordinator already called cancel_current; this is the backstop)
                try:
                    app.tts.cancel_current()
                except Exception:
                    pass
                continue
            if e.kind != "reply":
                continue
            if e.data.get("reply_id"):
                # duplex reply: its sentences were already queued to TTS via reply_segment events
                continue
            text = e.data.get("text", "").strip()
            if not text:
                continue
            app.tts.say(text)                  # legacy (fastpath / non-duplex) whole-text reply
        time.sleep(0.04)


def main() -> None:
    ap = argparse.ArgumentParser(description="Lively - real-time local desktop assistant")
    ap.add_argument("--mock", action="store_true", help="run with MockEngine + no-op executor (no GPU/driver)")
    ap.add_argument("--duration", type=float, default=0.0, help="run for N seconds then exit (0 = until Ctrl+C)")
    args = ap.parse_args()

    app = Lively(mock=args.mock)
    app.start()
    try:
        if args.duration > 0:
            time.sleep(args.duration)
        else:
            print("[lively] Ctrl+C to stop")
            while True:
                time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()


if __name__ == "__main__":
    main()