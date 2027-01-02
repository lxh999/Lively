# -*- coding: utf-8 -*-
"""Agent B Phase2：ReceiptExecutor 离线单测（FakeTransport，零真实 IO）。"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)
sys.path.insert(0, PKG_ROOT)

from executor import ReceiptExecutor  # noqa: E402
from state_tracker import new_action  # noqa: E402

RUNS_DIR = os.path.join(PKG_ROOT, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)


class FakeTransport:
    def __init__(self):
        self.cmds = []

    def send(self, cmd):
        self.cmds.append(cmd)
        return {"ok": True, "seq": len(self.cmds)}


def occ(bench=(), board=()):
    return {
        "bench": {i: {"score": 0.9, "cls": "star1"} for i in bench},
        "board": {(r, c): {"score": 0.9} for (r, c) in board},
    }


def frame(gold=10, bench=(), board=(), shop=None, items=None,
          orbs=None, **kw):
    d = {
        "gold": gold,
        "occ": occ(bench, board),
        "shop": shop if shop is not None else [
            {"name": "贾克斯", "cost": 2, "gray": False} for _ in range(5)
        ],
    }
    if items is not None:
        d["items"] = items
    if orbs is not None:
        d["orbs"] = orbs
    d.update(kw)
    return d


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="exec_", dir=RUNS_DIR)
        self.t = 1_000.0
        self.fake = FakeTransport()
        self.ex = ReceiptExecutor(
            self.fake, window_s=0.3, max_attempts=2,
            fail_threshold=3, circuit_cooldown_s=10,
            clock=lambda: self.t,
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _submit(self, kind, args=None, expect=None, epoch=1):
        act = new_action(kind, args or {}, expect or {}, epoch=epoch)
        self.ex.submit(act, frame(bench=(0,)), now=self.t)
        return act

    def _poll(self, cur, dt=0.4, report=None):
        self.t += dt
        return self.ex.poll(cur, report=report, now=self.t)

    def _latest(self, outcomes, aid):
        return next(o for o in outcomes if o["aid"] == aid)

    # 1. 买入成功 -----------------------------------------------------------

    def test_buy_confirmed(self):
        act = new_action("buy", {"shop_index": 0, "cost": 2},
                         {"slot": ["bench", 0], "cost": 2})
        self.ex.submit(act, frame(gold=10, bench=()), now=self.t)
        cur = frame(gold=8, bench=(0,), shop=[
            {"name": "贾克斯", "cost": 2, "gray": True}] * 5)
        out = self._poll(cur)
        self.assertEqual(self._latest(out, act["aid"])["status"], "confirmed")
        self.assertEqual(len(self.fake.cmds), 1)

    # 2. 买入失败原因 -------------------------------------------------------

    def test_buy_no_gold(self):
        act = new_action("buy", {"shop_index": 0, "cost": 3},
                         {"slot": ["bench", 0], "cost": 3})
        self.ex.submit(act, frame(gold=2), now=self.t)
        out = self._poll(frame(gold=2, bench=()), dt=0.1)
        r = self._latest(out, act["aid"])
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["reason"], "no_gold")
        self.assertEqual(len(self.fake.cmds), 1)  # 确定性失败不重试

    def test_buy_bench_full(self):
        act = new_action("buy", {"shop_index": 0, "cost": 2},
                         {"slot": ["bench", 0], "cost": 2})
        pre = frame(gold=10, bench=tuple(range(9)))
        self.ex.submit(act, pre, now=self.t)
        cur = frame(gold=10, bench=tuple(range(9)), bench_full=True)
        out = self._poll(cur)
        self.assertEqual(self._latest(out, act["aid"])["reason"], "bench_full")
        self.assertEqual(len(self.fake.cmds), 1)

    def test_buy_already_bought(self):
        act = new_action("buy", {"shop_index": 1, "cost": 2},
                         {"slot": ["bench", 0], "cost": 2})
        self.ex.submit(act, frame(gold=10), now=self.t)
        cur = frame(gold=10, bench=(), shop=[
            {"name": "其他", "cost": 2, "gray": False},
            {"name": "贾克斯", "cost": 2, "sold": True, "gray": True},
        ] + [{"name": "x", "cost": 1, "gray": False}] * 3)
        out = self._poll(cur)
        self.assertEqual(self._latest(out, act["aid"])["reason"], "already_bought")

    def test_buy_click_missed_retries_once_then_abandon(self):
        act = new_action("buy", {"shop_index": 0, "cost": 2},
                         {"slot": ["bench", 0], "cost": 2})
        self.ex.submit(act, frame(gold=10, bench=()), now=self.t)

        # 第一次窗口超时：点击未达 -> 重试（attempts 为已发送次数，重试发送后为 2）。
        out1 = self._poll(frame(gold=10, bench=()))
        r1 = self._latest(out1, act["aid"])
        self.assertEqual(r1["status"], "retrying")
        self.assertEqual(r1["attempts"], 2)
        self.assertEqual(len(self.fake.cmds), 2)

        # 第二次仍无任何变化 -> 终态失败，不再第三次发送。
        out2 = self._poll(frame(gold=10, bench=()), dt=0.4)
        r2 = self._latest(out2, act["aid"])
        self.assertEqual(r2["status"], "failed")
        self.assertEqual(r2["reason"], "click_missed")
        self.assertEqual(r2["attempts"], 2)
        self.assertEqual(len(self.fake.cmds), 2)

    # 3. 拖拽 ---------------------------------------------------------------

    def test_drag_success(self):
        act = new_action("drag",
                         {"uid": 7, "from_slot": ["bench", 0],
                          "to_slot": ["bench", 3]},
                         {"from": ["bench", 0], "to": ["bench", 3]})
        self.ex.submit(act, frame(bench=(0,)), now=self.t)
        out = self._poll(frame(bench=(3,)))
        self.assertEqual(self._latest(out, act["aid"])["status"], "confirmed")

    # 4. 装备 ---------------------------------------------------------------

    def test_equip_consumed(self):
        act = new_action("equip",
                         {"uid": 7, "item_slot": 2, "item_id": "spear"},
                         {"uid": 7, "item_slot": 2})
        pre = frame(bench=(0,), items={2: {"id": "spear"}})
        self.ex.submit(act, pre, now=self.t)
        cur = frame(bench=(0,), items={2: None},
                    items_by_uid={7: ["spear"]})
        out = self._poll(cur)
        self.assertEqual(self._latest(out, act["aid"])["status"], "confirmed")

    # 5. 满席也允许捡球（核心硬约束） --------------------------------------

    def test_orb_allowed_when_bench_full(self):
        act = new_action("orb", {"cx": 640, "cy": 400},
                         {"cx": 640, "cy": 400, "radius": 50})
        full_pre = frame(bench=tuple(range(9)), bench_full=True,
                         orbs=[{"cx": 640, "cy": 400, "score": 0.9}])
        self.ex.submit(act, full_pre, now=self.t)
        # 满席状态下提交必须真实下发，且不得出现 bench_full 拒绝。
        self.assertEqual(len(self.fake.cmds), 1)
        cur = frame(bench=tuple(range(9)), bench_full=True, orbs=[])
        out = self._poll(cur)
        r = self._latest(out, act["aid"])
        self.assertEqual(r["status"], "confirmed")
        self.assertNotEqual(r["reason"], "bench_full")

    # 6. XP/roll ------------------------------------------------------------

    def test_xp_confirm(self):
        act = new_action("xp", {"cost": 4}, {"cost": 4})
        self.ex.submit(act, frame(gold=10, level=4, xp=0), now=self.t)
        out = self._poll(frame(gold=6, level=4, xp=50))
        self.assertEqual(self._latest(out, act["aid"])["status"], "confirmed")

    def test_roll_confirm_by_fingerprint(self):
        act = new_action("roll", {"cost": 2}, {"cost": 2})
        pre = frame(gold=10)
        pre["shop_fingerprint"] = "aaa"
        self.ex.submit(act, pre, now=self.t)
        cur = frame(gold=8)
        cur["shop_fingerprint"] = "bbb"
        out = self._poll(cur)
        self.assertEqual(self._latest(out, act["aid"])["status"], "confirmed")

    # 7. 熔断 ---------------------------------------------------------------

    def test_circuit_breaker_opens_after_threshold(self):
        self.ex.fail_threshold = 3
        self.ex.max_attempts = 1
        for i in range(3):
            act = new_action("buy", {"cost": 2}, {"slot": ["bench", i], "cost": 2})
            self.ex.submit(act, frame(gold=10), now=self.t)
            self._poll(frame(gold=10, bench=()), dt=0.4)
        self.assertTrue(self.ex.circuit_open)
        before = len(self.fake.cmds)
        act4 = new_action("buy", {"cost": 2}, {"slot": ["bench", 0]})
        receipt = self.ex.submit(act4, frame(gold=10), now=self.t)
        self.assertEqual(receipt["status"], "rejected")
        self.assertEqual(receipt["reason"], "circuit_open")
        self.assertEqual(len(self.fake.cmds), before)

        # 冷却结束后半开探测；成功即恢复。
        self.t += 11
        act5 = new_action("buy", {"shop_index": 0, "cost": 2},
                          {"slot": ["bench", 0], "cost": 2})
        self.ex.submit(act5, frame(gold=10, bench=()), now=self.t)
        cur = frame(gold=8, bench=(0,), shop=[
            {"gray": True, "sold": True}] * 5)
        out = self._poll(cur)
        self.assertEqual(self._latest(out, act5["aid"])["status"], "confirmed")
        self.assertFalse(self.ex.circuit_open)

    # 8. 3★ 与专用道具保护 -------------------------------------------------

    def test_three_star_sell_and_drag_blocked(self):
        for kind, args in (
            ("sell", {"uid": 99, "slot": ["bench", 0]}),
            ("drag", {"uid": 99, "from_slot": ["bench", 0],
                      "to_slot": ["bench", 1]}),
        ):
            act = new_action(kind, args)
            pre = frame(bench=(0,))
            pre["units"] = [{"uid": 99, "star": 3, "name": "贾克斯"}]
            r = self.ex.submit(act, pre, now=self.t)
            self.assertEqual(r["status"], "rejected")
            self.assertEqual(r["reason"], "protected_3star")
            self.assertEqual(len(self.fake.cmds), 0)

    def test_special_item_requires_dedicated_flow(self):
        act = new_action("equip", {
            "uid": 1, "item_slot": 0, "item_kind": "remover",
        }, {"item_kind": "remover"})
        r = self.ex.submit(act, frame(), now=self.t)
        self.assertEqual(r["status"], "rejected")
        self.assertIn("special_item", r["reason"])
        self.assertEqual(len(self.fake.cmds), 0)

        # 显式独立任务分支放行。
        act2 = new_action("equip", {
            "uid": 1, "item_slot": 0, "item_kind": "remover",
            "dedicated": True,
        }, {"item_kind": "remover", "special_allowed": True})
        r2 = self.ex.submit(act2, frame(), now=self.t)
        self.assertEqual(r2["status"], "sent")
        self.assertEqual(len(self.fake.cmds), 1)

    def test_memory_only_never_sends(self):
        act = new_action("sell", {
            "uid": 1, "slot": ["bench", 0], "memory_only": True,
        }, {"memory_only": True, "no_mouse": True})
        r = self.ex.submit(act, frame(), now=self.t)
        self.assertEqual(r["status"], "memory_only")
        self.assertEqual(len(self.fake.cmds), 0)

    # 9. ReconcileReport 终态覆盖 ------------------------------------------

    def test_reconcile_failed_terminates_without_retry(self):
        act = new_action("buy", {"cost": 2}, {"slot": ["bench", 0]})
        self.ex.submit(act, frame(gold=10), now=self.t)
        out = self._poll(frame(gold=10, bench=()),
                         report={"failed": [act["aid"]]})
        r = self._latest(out, act["aid"])
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["reason"], "reconcile_failed")
        self.assertEqual(len(self.fake.cmds), 1)

    def test_reconcile_confirmed(self):
        act = new_action("sell", {"uid": 1, "slot": ["bench", 0]},
                         {"slot": ["bench", 0]})
        self.ex.submit(act, frame(bench=(0,)), now=self.t)
        out = self._poll(frame(bench=()),
                         report={"confirmed": [act["aid"]]})
        self.assertEqual(self._latest(out, act["aid"])["status"], "confirmed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
