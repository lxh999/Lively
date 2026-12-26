"""_test_percept_gate.py - verify the perceptible-frame gate, vision dedup, screen cap and audio-video anchoring.

Runs offline: fake frames through wire_perception's callback, a fake vision source, and a fake frame history. No dxcam, no GPU, no screen.
"""

from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, ".")

from perception import ScreenPerception, wire_perception, DOWN_SCALE
from timeline import Timeline, Event
from orchestrator import Orchestrator
from engine import MockEngine


def _small(img):
    return img[::DOWN_SCALE, ::DOWN_SCALE].mean(axis=2).astype(np.float32)


def test_gate_rate_and_dedup():
    """A stream of distinct frames at ~30fps must produce at most ~percept_fps screen events/s; a static stream must produce none."""
    orch = Orchestrator(MockEngine(), heartbeat_interval=999)
    p = ScreenPerception(target_fps=30)
    wire_perception(orch, p, percept_fps=10.0, percept_min_gap=0.1, percept_diff_min=0.02)

    # -- distinct frames every 33ms for ~1s: expect ~10 perceptible events (rate cap), not 30 --
    base = np.zeros((64, 64, 3), dtype=np.uint8)
    n_events = 0
    t0 = time.monotonic()
    for i in range(30):
        img = base.copy()
        img[:, :, 0] = (i * 7) % 255  # distinct enough to pass the diff gate vs the last PERCEPTIBLE frame
        p._on_frame(img, 0.5, time.monotonic())
        time.sleep(0.033)
    n_events = sum(1 for e in orch.timeline.all() if e.kind == "screen")
    elapsed = time.monotonic() - t0
    rate = n_events / elapsed if elapsed > 0 else 0.0
    assert n_events <= 14, f"rate cap failed: {n_events} events in {elapsed:.2f}s"
    assert rate <= 12.0, f"rate cap failed: {rate:.1f}/s > ~10fps"

    # -- static frames: no new screen events beyond the first --
    before = sum(1 for e in orch.timeline.all() if e.kind == "screen")
    static = np.full((64, 64, 3), 128, dtype=np.uint8)
    for _ in range(15):
        p._on_frame(static, 0.0, time.monotonic())
        time.sleep(0.033)
    after = sum(1 for e in orch.timeline.all() if e.kind == "screen")
    assert after == before, f"static frames produced {after - before} extra screen events"
    print(f"  gate rate/dedup: OK ({n_events} events / {elapsed:.2f}s = {rate:.1f}/s; static +{after - before})")


def test_vision_dedup():
    """image_b64 dedups repeated requests for the SAME frame within dedup_min_gap; a new frame re-encodes."""
    from vision_bridge import VisionBridge

    now = time.monotonic()
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    box = {"img": img, "diff": 0.1, "ts": now}
    vb = VisionBridge(lambda: (box["img"], box["diff"], box["ts"]), max_age_s=2.0, dedup_min_gap=0.5)
    b1 = vb.image_b64()
    b2 = vb.image_b64()  # same ts within gap -> cached
    assert b1 is not None and b1 == b2 and vb.stats["dedup_hits"] == 1 and vb.stats["encodes"] == 1
    # new frame -> re-encode even inside the gap window (different ts)
    box["ts"] = time.monotonic() + 0.001
    b3 = vb.image_b64()
    assert b3 is not None and vb.stats["encodes"] == 2 and vb.stats["dedup_hits"] == 1
    # dedup disabled -> always encode
    vb2 = VisionBridge(lambda: (img, 0.1, time.monotonic()), dedup_min_gap=0.0)
    vb2.image_b64(); vb2.image_b64()
    assert vb2.stats["encodes"] == 2 and vb2.stats["dedup_hits"] == 0
    print("  vision dedup: OK")


def test_frame_history_and_anchor():
    """frame_history records distinct frame ts; _frame_anchor resolves the frame at speech onset."""
    from vision_bridge import VisionBridge

    now = time.monotonic()
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    box = {"img": img, "diff": 0.1, "ts": now}
    vb = VisionBridge(lambda: (box["img"], box["diff"], box["ts"]), max_age_s=2.0)
    vb.image_b64()  # records ts into history

    orch = Orchestrator(MockEngine(), heartbeat_interval=999, vision=vb)
    # no speech start -> no anchor
    orch.note_voice("把这个移到右边")
    ev = orch.timeline.last("user_speech")
    assert ev is not None and "frame_anchor" not in ev.data, "anchor should be absent without a speech-start stamp"

    # stamp speech onset ~now, then a frame arrives -> anchor resolves to that frame's ts
    orch.note_speech_start()
    box["ts"] = time.monotonic() + 0.001
    vb.image_b64()  # records the new ts into history
    orch.note_voice("把这个移到右边")
    ev = orch.timeline.last("user_speech")
    assert ev is not None and "frame_anchor" in ev.data, "anchor missing after speech-start stamp"
    anchor = ev.data["frame_anchor"]
    assert anchor["frame_ts"] > 0 and anchor["frame_id"] > 0
    # anchor is within 1s of the speech start (the frame closest to onset)
    assert abs(anchor["frame_ts"] - orch._speech_start_ts) <= 1.0

    # note_speech_end clears the stamp -> next utterance has no anchor again
    orch.note_speech_end()
    orch.note_voice("再说一句")
    ev2 = orch.timeline.last("user_speech")
    assert "frame_anchor" not in ev2.data, "anchor should be cleared after note_speech_end"
    print("  frame history + anchor: OK")


def test_snapshot_screen_cap():
    """_snapshot keeps at most screen_cap screen events (newest), plus all non-screen events."""
    from workers import _snapshot

    tl = Timeline()
    for i in range(30):
        tl.append("screen", {"diff": 0.5, "i": i})
        tl.append("note", {"i": i})
    snap = _snapshot(tl, {"screen", "note"}, n=64, screen_cap=5)
    screen_lines = [ln for ln in snap.splitlines() if " screen " in ln]
    note_lines = [ln for ln in snap.splitlines() if " note " in ln]
    assert len(screen_lines) == 5, f"expected 5 screen lines, got {len(screen_lines)}"
    assert len(note_lines) == 30, f"expected 30 note lines, got {len(note_lines)}"
    # newest screens kept: the last screen event (i=29) must be present, the oldest (i=0) must not
    assert any('"i": 29' in ln for ln in screen_lines), "newest screen event missing"
    assert not any('"i": 0' in ln for ln in screen_lines), "oldest screen event should be trimmed"
    # screen_cap<=0 disables the cap
    snap2 = _snapshot(tl, {"screen", "note"}, n=64, screen_cap=0)
    assert len([ln for ln in snap2.splitlines() if " screen " in ln]) == 30
    print("  snapshot screen cap: OK")


if __name__ == "__main__":
    print("running perceptible-gate tests...")
    test_gate_rate_and_dedup()
    test_vision_dedup()
    test_frame_history_and_anchor()
    test_snapshot_screen_cap()
    print("ALL PASSED")
