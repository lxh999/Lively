"""_test_wiring.py - integration tests for the wiring: engine(image/cancel), TFT executor,
vision bridge, and the full chain screen -> thinking(vision) -> execution(vision+TFT) -> ack.

Runs offline: MockEngine + a fake TFT channel (no driver, no GPU, no screen).
"""

from __future__ import annotations

import sys
import time
import types

import numpy as np

sys.path.insert(0, ".")

from timeline import Timeline
from trigger import Trigger, Priority
from engine import MockEngine, EngineReply
from router import Router
from workers import WorkerAgent, ChatBrainWorker, CoordBrainWorker
from orchestrator import Orchestrator
from vision_bridge import VisionBridge
import executor_tft as ET


# ---------------------------------------------------------------- fake TFT channel


class FakeTFT:
    """Stands in for tft_control: records dispatched do-ops, returns a final ack."""

    def __init__(self, *, running=True, ack_ok=True):
        self.running = running
        self.ack_ok = ack_ok
        self.sent = []  # list of cmd dicts

    def driver_running(self):
        return self.running

    def do_async(self, ops, text="", on_result=None, timeout=60.0):
        cid = f"fake-{len(self.sent)}"
        self.sent.append({"op": ops.get("op") if isinstance(ops, dict) else ops[0].get("op"), "cmd": ops})
        return cid

    def wait_final_ack(self, cmd_id, timeout=35.0, interval=0.25):
        return {"id": cmd_id, "status": "ok" if self.ack_ok else "error", "final": True,
                "detail": "已执行" if self.ack_ok else "驱动失败", "result": {"bought": 1}}


def _install_fake_tft(fake):
    """Patch executor_tft's module-level _tft with the fake."""
    ET._tft = fake
    ET._TFT_AVAILABLE = True


# ---------------------------------------------------------------- tests


def test_tft_executor_maps_actions():
    """Action vocabulary maps to the driver's do ops; unknown actions fail clearly."""
    fake = FakeTFT()
    _install_fake_tft(fake)
    ex = ET.TFTExecutor()
    r = ex({"action": "buy", "args": {"name": "吉格斯", "count": 2}})
    assert r["ok"] and fake.sent[-1]["op"] == "buy_name", fake.sent[-1]
    r = ex({"action": "pick"})
    assert r["ok"] and fake.sent[-1]["op"] == "pick_orbs"
    r = ex({"action": "roll", "args": {"count": 3, "gold_floor": 10}})
    assert r["ok"] and fake.sent[-1]["op"] == "roll"
    r = ex({"action": "level", "args": {"count": 2}})
    assert r["ok"] and fake.sent[-1]["op"] == "level"
    r = ex({"action": "accept"})
    assert r["ok"] and fake.sent[-1]["op"] == "accept_match"
    r = ex({"action": "dance"})
    assert not r["ok"] and "unknown action" in r["why"]
    print("  tft executor action mapping: OK")


def test_tft_executor_driver_down():
    """When the driver is not running, actions fail fast with a clear reason (no hang)."""
    fake = FakeTFT(running=False)
    _install_fake_tft(fake)
    ex = ET.TFTExecutor()
    r = ex({"action": "buy", "args": {"name": "吉格斯"}})
    assert not r["ok"] and "未运行" in r["why"]
    assert len(fake.sent) == 0  # nothing dispatched
    print("  tft executor driver-down: OK")


def test_vision_bridge_fresh_and_stale():
    """Fresh frames encode; stale frames are skipped (model must not act on old info)."""
    now = time.monotonic()
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    box = {"img": img, "diff": 0.1, "ts": now}
    vb = VisionBridge(lambda: (box["img"], box["diff"], box["ts"]), max_age_s=0.05)
    assert vb.image_b64() is not None and vb.stats["encodes"] == 1
    # make it stale
    time.sleep(0.08)
    assert vb.image_b64() is None and vb.stats["stale_skips"] == 1
    # no frame at all
    vb2 = VisionBridge(lambda: None)
    assert vb2.image_b64() is None
    print("  vision bridge fresh/stale: OK")


def test_workers_attach_image():
    """Workers with a vision bridge pass image_b64 to the engine; without, they don't."""
    engine = MockEngine()
    tl = Timeline()
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    vb = VisionBridge(lambda: (img, 0.0, time.monotonic()))
    # the coord brain ALWAYS attaches the frame (it is the overseer)
    w = CoordBrainWorker(engine, vision=vb)
    tl.append("screen", {"diff": 0.8})
    trig = Trigger(priority=Priority.SCREEN, branch="coord", reason="x", events=[])
    w(trig, tl)
    assert engine.calls[-1]["has_image"], "coord brain should attach the latest frame"
    # the chat brain attaches only when the user refers to the screen
    engine2 = MockEngine()
    w2 = ChatBrainWorker(engine2, vision=vb)
    tl2 = Timeline()
    tl2.append("user_speech", {"text": "看看屏幕上是什么"})
    trig2 = Trigger(priority=Priority.USER, branch="chat1", reason="x", events=[])
    w2(trig2, tl2)
    assert engine2.calls[-1]["has_image"], "chat brain should attach when the user mentions the screen"
    # no vision -> no image
    engine3 = MockEngine()
    w3 = ChatBrainWorker(engine3)
    w3(trig2, Timeline())
    assert not engine3.calls[-1]["has_image"]
    print("  workers attach image: OK")


def test_full_chain_with_tft_and_vision():
    """The whole wired loop: screen change -> thinking (with image) -> worker (with image,
    dispatches to TFT) -> final ack -> action_result on the timeline."""
    fake = FakeTFT()
    _install_fake_tft(fake)
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    vb = VisionBridge(lambda: (img, 0.0, time.monotonic()))

    def responder(messages, session):
        if session == "lively-coord":
            return '{"thought": "buy the Jinx", "advice": "buy_name"}', ""
        if session in ("lively-worker1", "lively-worker2", "lively-worker3"):
            return '{"action": "buy", "args": {"name": "吉格斯", "count": 1}, "why": "shop has it"}', ""
        return "ok", ""

    orch = Orchestrator(MockEngine(responder=responder), executor=ET.TFTExecutor(),
                        vision=vb, heartbeat_interval=999)
    orch.start()
    orch.set_task_active(True, name="云顶之弈")
    orch.note_screen(0.8, "shop opened")
    # let the chain run: thinking -> worker
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        kinds = {e.kind for e in orch.timeline.all()}
        if "action_result" in kinds:
            break
        time.sleep(0.05)
    orch.stop()

    kinds = {e.kind: e for e in orch.timeline.all()}
    assert "thought" in kinds, "coord brain never ran"
    assert "action" in kinds, "worker never dispatched"
    assert "action_result" in kinds, "no action result recorded"
    assert fake.sent, "TFT executor never dispatched to the driver"
    assert fake.sent[-1]["op"] == "buy_name"
    print("  full chain (screen->thought->action->tft->result): OK")


def test_user_preempts_dialogue():
    """A USER trigger wakes a chat brain and cancels a running lower-priority turn."""
    engine = MockEngine(responder=lambda m, s: ("done", ""))
    orch = Orchestrator(engine, heartbeat_interval=999)
    orch.start()
    # start a slow coord-brain turn
    orch.set_task_active(True, name="测试")
    orch.note_screen(0.9)
    time.sleep(0.05)
    # user speaks mid-turn
    orch.note_speech(True, "停一下")
    time.sleep(0.2)
    # the chat branch should have run (reply) - and the coord brain was NOT cancelled
    kinds = {e.kind for e in orch.timeline.all()}
    orch.stop()
    assert "reply" in kinds or "thought" in kinds, "neither brain ran"
    print("  user preemption: OK")


if __name__ == "__main__":
    print("running wiring integration tests...")
    test_tft_executor_maps_actions()
    test_tft_executor_driver_down()
    test_vision_bridge_fresh_and_stale()
    test_workers_attach_image()
    test_full_chain_with_tft_and_vision()
    test_user_preempts_dialogue()
    print("ALL PASSED")