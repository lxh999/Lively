# -*- coding: utf-8 -*-
"""Agent B Phase2：StateTracker 离线确定性单测。

所有 checkpoint/临时文件都落在 ``tft_pc_agent/runs/_unittest/`` 下；
不读取、不写入任何 DSH 生产状态或日志。
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)
sys.path.insert(0, PKG_ROOT)

from state_tracker import (  # noqa: E402
    StateTracker,
    new_action,
    parse_slot,
    slot_to_json,
)

RUNS_DIR = os.path.join(PKG_ROOT, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)


def bench_occ(*indices, star=1):
    return {
        "bench": {i: {"cx": 100 + i * 70, "cy": 540, "score": 0.95,
                      "cls": f"star{star}", "star": star} for i in indices},
        "board": {},
        "orbs": [],
    }


def board_occ(cells, star=1):
    return {
        "board": {(r, c): {"cx": 100 + c * 70, "cy": 300 + r * 50,
                           "score": 0.95, "cls": f"star{star}", "star": star}
                  for (r, c) in cells},
        "bench": {},
        "orbs": [],
    }


def cls_at(slot, name="贾克斯", conf=0.96, margin=0.42, accepted=True):
    # 返回单格分类信息；调用方按需包成 {slot: info}。
    return {"name": name, "conf": conf, "margin": margin,
            "accepted": accepted,
            "reason": "ok" if accepted else "low_conf"}


def add_unit(tr, uid, name="贾克斯", star=1, slot=("bench", 0),
            known=True, conf=0.96, cost=2, items=None):
    tr.units[uid] = {
        "uid": uid, "name": name if known else "unknown", "star": star,
        "cost": cost, "items": items or [], "slot": slot, "known": known,
        "conf": conf, "last_seen": 1000.0,
    }
    return tr.units[uid]


class StateTrackerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="state_", dir=RUNS_DIR)
        self.t0 = 1_000_000.0

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def tracker(self, game_id="g1", **kw):
        kw.setdefault("now", self.t0)
        kw.setdefault("timeout_s", 1.2)
        kw.setdefault("max_attempts", 2)
        return StateTracker(game_id=game_id, **kw)

    # 1. 买入 -> 落位确认 -------------------------------------------------

    def test_buy_confirmed(self):
        tr = self.tracker()
        act = new_action(
            "buy",
            {"shop_index": 0, "cost": 2, "name": "贾克斯"},
            {"slot": ["bench", 0], "cost": 2}, epoch=1,
        )
        p = tr.apply_action_intent(act, now=self.t0)
        self.assertEqual(p["status"], "pending")
        self.assertNotIn(p["uid"], tr.units)  # 确认前不入主账本

        frame = {"gold": 8, "gold_before": 10, "shop": [
            {"name": "贾克斯", "cost": 2, "gray": True}],
        }
        report = tr.verify_and_sync(
            frame_state=frame,
            cls_results={("bench", 0): cls_at(("bench", 0))},
            occ_grid=bench_occ(0), now=self.t0 + 0.4,
        )
        self.assertIn(act["aid"], report["confirmed"])
        self.assertIn(p["uid"], report["added_units"])
        u = tr.units[p["uid"]]
        self.assertEqual(u["slot"], ("bench", 0))
        self.assertEqual(u["name"], "贾克斯")
        self.assertTrue(u["known"])

    def test_buy_failed_timeout_rolls_back(self):
        tr = self.tracker(max_attempts=1)
        act = new_action("buy", {"shop_index": 2, "cost": 3, "name": "贾克斯"},
                         {"slot": ["bench", 1]})
        p = tr.apply_action_intent(act, now=self.t0)
        report = tr.verify_and_sync(
            frame_state={"gold": 10}, cls_results={},
            occ_grid=bench_occ(), now=self.t0 + 1.3,
        )
        self.assertIn(act["aid"], report["failed"])
        self.assertEqual(tr.units, {})
        self.assertNotIn(act["aid"], tr.pending)
        # 失败后该槽位预约被释放；空备战席的首个可用槽仍是 0。
        self.assertEqual(tr._find_free_bench(tr.units), 0)

    # 2. 满席幽灵槽：空槽自动清账且零卖牌 --------------------------------

    def test_ghost_bench_slot_removed_without_sell(self):
        tr = self.tracker()
        # 8 个真实单位 + 1 个账本幽灵（bench8 视觉为空）。
        for i in range(8):
            add_unit(tr, 100 + i, slot=("bench", i))
        ghost = add_unit(tr, 999, name="杂牌甲", slot=("bench", 8))
        occ = bench_occ(*range(8))  # bench8 无锚点
        report = tr.verify_and_sync(occ_grid=occ, cls_results={},
                                    now=self.t0 + 0.1)
        self.assertIn(("bench", 8), report["removed_slots"])
        self.assertNotIn(999, tr.units)
        self.assertEqual(tr.removal_reasons[999], "empty_slot_vision")

        # 没有任何真实卖出动作被生成（clean_plan 只服务需要腾位的杂牌，
        # 而幽灵已被内存清掉；这里额外断言不存在指向该 uid 的 sell）。
        plan = tr.clean_plan(need_room=True, room_needed=5)
        self.assertFalse(any(a["args"].get("uid") == 999 for a in plan))
        self.assertTrue(all(a["kind"] == "sell" for a in plan))
        self.assertEqual(ghost["name"], "杂牌甲")  # 原记录可用于审计

    # 3. 拖拽确认与超时重试 -----------------------------------------------

    def test_drag_confirmed(self):
        tr = self.tracker()
        add_unit(tr, 7, name="贾克斯", slot=("bench", 0))
        act = new_action(
            "drag",
            {"uid": 7, "from_slot": ["bench", 0], "to_slot": ["bench", 4]},
            {"uid": 7, "from": ["bench", 0], "to": ["bench", 4]},
        )
        tr.apply_action_intent(act, now=self.t0)
        occ = bench_occ(4)  # 源空、目标有
        report = tr.verify_and_sync(
            occ_grid=occ,
            cls_results={("bench", 4): cls_at(("bench", 4))},
            now=self.t0 + 0.5,
        )
        self.assertIn(act["aid"], report["confirmed"])
        self.assertEqual(tr.units[7]["slot"], ("bench", 4))
        self.assertEqual(report["moved"][0]["uid"], 7)

    def test_drag_first_timeout_retry_then_fail(self):
        tr = self.tracker(max_attempts=2)
        add_unit(tr, 7, slot=("bench", 0))
        act = new_action("drag",
                         {"from_slot": ["bench", 0], "to_slot": ["bench", 4]},
                         {"from": ["bench", 0], "to": ["bench", 4]})
        p = tr.apply_action_intent(act, now=self.t0)
        # 第一次超时：仍在重试窗口，账本不动。
        tr.verify_and_sync(occ_grid=bench_occ(0), now=self.t0 + 1.3)
        self.assertEqual(tr.pending[act["aid"]]["status"], "retrying")
        self.assertEqual(tr.units[7]["slot"], ("bench", 0))
        # 第二次超时：终态失败回滚（拖拽失败不应改变格位）。
        report = tr.verify_and_sync(occ_grid=bench_occ(0),
                                    now=self.t0 + 2.7)
        self.assertIn(act["aid"], report["failed"])
        self.assertEqual(tr.units[7]["slot"], ("bench", 0))
        self.assertNotIn(act["aid"], tr.pending)

    # 4. 同名双单位靠 uid 区分 ---------------------------------------------

    def test_same_name_two_units_uid_move(self):
        tr = self.tracker()
        add_unit(tr, 1, name="贾克斯", slot=("bench", 0))
        add_unit(tr, 2, name="贾克斯", slot=("bench", 1))
        # 仅 uid=1 移动到 bench3；bench0 空，bench1 仍在。
        occ = bench_occ(1, 3)
        cls = {
            ("bench", 1): cls_at(("bench", 1)),
            ("bench", 3): cls_at(("bench", 3)),
        }
        report = tr.verify_and_sync(occ_grid=occ, cls_results=cls,
                                    now=self.t0 + 0.2)
        self.assertEqual(tr.units[1]["slot"], ("bench", 3))
        self.assertEqual(tr.units[2]["slot"], ("bench", 1))
        self.assertEqual(report["moved"][0]["uid"], 1)

    def test_pending_drag_uses_uid_even_when_classifier_unknown(self):
        tr = self.tracker()
        add_unit(tr, 2, name="贾克斯", slot=("bench", 1))
        act = new_action("drag",
                         {"uid": 2, "from_slot": ["bench", 1],
                          "to_slot": ["bench", 5]},
                         {"uid": 2, "from": ["bench", 1], "to": ["bench", 5]})
        tr.apply_action_intent(act, now=self.t0)
        # 目标低置信：只有 unknown 占位，仍按预测 uid 确认移动。
        report = tr.verify_and_sync(
            occ_grid=bench_occ(5),
            cls_results={("bench", 5): {
                "name": "unknown", "conf": 0.3, "margin": 0.05,
                "accepted": False, "reason": "low_conf"}},
            now=self.t0 + 0.3,
        )
        self.assertIn(act["aid"], report["confirmed"])
        self.assertEqual(tr.units[2]["slot"], ("bench", 5))

    # 5. 合并升星 ----------------------------------------------------------

    def test_merge_star_up(self):
        tr = self.tracker()
        for uid, i in ((1, 0), (2, 1), (3, 2)):
            add_unit(tr, uid, slot=("bench", i), star=1)
        survivor = tr.register_merge(
            1, [2, 3], to_slot=("bench", 0), new_star=2, now=self.t0)
        self.assertEqual(survivor["star"], 2)
        self.assertEqual(set(tr.units), {1})

    def test_merge_intent_confirmation(self):
        tr = self.tracker()
        for uid, i in ((1, 0), (2, 1), (3, 2)):
            add_unit(tr, uid, slot=("bench", i), star=1)
        act = new_action("drag", {
            "uid": 1, "from_slot": ["bench", 0], "to_slot": ["bench", 0],
            "merge": True, "consumed_uids": [2, 3], "target_star": 2,
        }, {
            "uid": 1, "from": ["bench", 0], "to": ["bench", 0],
            "merge": True, "consumed_uids": [2, 3], "target_star": 2,
        })
        tr.apply_action_intent(act, now=self.t0)
        occ = bench_occ(0, star=2)
        report = tr.verify_and_sync(
            occ_grid=occ,
            cls_results={("bench", 0): cls_at(("bench", 0), conf=0.98)},
            now=self.t0 + 0.4)
        self.assertIn(act["aid"], report["confirmed"])
        self.assertEqual(tr.units[1]["star"], 2)
        self.assertNotIn(2, tr.units)
        self.assertNotIn(3, tr.units)

    # 6. 3★ 禁卖 + 核心/未知保护 + 高置信杂牌 ------------------------------

    def test_clean_plan_protections_and_confidence(self):
        tr = self.tracker(sell_min_conf=0.90, sell_max_star=1)
        add_unit(tr, 1, name="贾克斯", star=3, slot=("bench", 0), conf=0.99)
        add_unit(tr, 2, name="贾克斯", star=1, slot=("bench", 1), conf=0.98)
        add_unit(tr, 3, name="杂牌甲", star=1, slot=("bench", 2), conf=0.97)
        add_unit(tr, 4, name="杂牌乙", star=2, slot=("bench", 3), conf=0.97)
        add_unit(tr, 5, name="unknown", star=1, slot=("bench", 4),
                 known=False, conf=0.2)
        add_unit(tr, 6, name="杂牌丙", star=1, slot=("bench", 5), conf=0.5)

        plan = tr.clean_plan(need_room=True, room_needed=10)
        uids = [a["args"]["uid"] for a in plan]
        self.assertEqual(uids, [3])  # 仅高置信 1★ 非核心；排序后第一个
        for a in plan:
            self.assertFalse(a["args"]["memory_only"])
            self.assertLess(a["args"]["star"], 3)
            self.assertNotIn(a["args"]["name"], tr.core_names)

        # 不需要腾位时不产生真实卖出（死亡内存清账另算）。
        self.assertEqual(tr.clean_plan(need_room=False), [])

        # 显式允许 2★ 非核心后，杂牌乙可进入候选；3★ 与核心仍被保护。
        plan2 = tr.clean_plan(need_room=True, room_needed=10,
                              allow_high_star=True)
        self.assertEqual({a["args"]["uid"] for a in plan2}, {3, 4})

    def test_memory_only_dead_cleanup_has_no_mouse(self):
        tr = self.tracker()
        add_unit(tr, 8, name="杂牌甲", slot=("bench", 0), conf=0.97)
        tr.mark_dead(8)
        plan = tr.clean_plan(need_room=False)
        self.assertEqual(len(plan), 1)
        a = plan[0]
        self.assertEqual(a["kind"], "sell")
        self.assertTrue(a["args"]["memory_only"])
        self.assertTrue(a["expect"]["no_mouse"])
        self.assertEqual(a["expect"]["gold_delta_min"], 0)

    def test_overpopulation_trim_protects_core(self):
        tr = self.tracker()
        # 等级 4，棋盘 5 人：1 个低星杂牌 + 4 个核心。
        cells = [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1)]
        for i, cell in enumerate(cells):
            add_unit(tr, 10 + i,
                     name="杂牌甲" if i == 0 else "贾克斯",
                     slot=("board", cell), conf=0.97)
        actions = tr.plan_overpopulation(level=4)
        self.assertEqual([a["args"]["uid"] for a in actions], [10])

        # 3★ 即使超人口也不裁剪。
        tr.units[10]["star"] = 3
        self.assertEqual(tr.plan_overpopulation(level=4), [])

    # 7. checkpoint 原子保存 / 跨局隔离 / 占用校验 ------------------------

    def test_checkpoint_atomic_and_game_isolation(self):
        tr = self.tracker(game_id="gA")
        add_unit(tr, 1, name="贾克斯", slot=("bench", 0), items=["朔极之矛"])
        add_unit(tr, 2, name="杂牌甲", slot=("board", (1, 1)))
        path = os.path.join(self.tmp, "ckpt_gA.json")
        tr.save_checkpoint(path)
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(
            [f for f in os.listdir(self.tmp) if f.endswith(".tmp") or ".tmp-" in f],
            [],
        )
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["game_id"], "gA")
        self.assertEqual(data["units"][0]["slot"], ["bench", 0])
        self.assertEqual(data["units"][0]["items"], ["朔极之矛"])

        # 同局 + 视觉占用通过：恢复。
        tr2 = StateTracker(game_id="gA", now=self.t0)
        occ = {"bench": {0: {"score": 0.9}},
               "board": {(1, 1): {"score": 0.9}}}
        n = tr2.load_checkpoint(path, occ)
        self.assertEqual(n, 2)
        self.assertEqual(tr2.units[1]["items"], ["朔极之矛"])

        # 跨 game_id：拒绝恢复。
        tr3 = StateTracker(game_id="gB", now=self.t0)
        n2 = tr3.load_checkpoint(path, occ)
        self.assertEqual(n2, 0)
        self.assertEqual(tr3.units, {})
        self.assertIn("game_id mismatch", tr3._load_warning)

        # 槽位当前无视觉占用：不恢复（防幽灵）。
        tr4 = StateTracker(game_id="gA", now=self.t0)
        n3 = tr4.load_checkpoint(path, {"bench": {}, "board": {}})
        self.assertEqual(n3, 0)

    def test_load_missing_file_returns_zero(self):
        tr = self.tracker()
        self.assertEqual(tr.load_checkpoint(
            os.path.join(self.tmp, "nope.json"), {"bench": {}}), 0)

    # 8. 槽位解析与 epoch --------------------------------------------------

    def test_slot_parsing(self):
        self.assertEqual(parse_slot(["bench", 3]), ("bench", 3))
        self.assertEqual(parse_slot(["board", [2, 4]]), ("board", (2, 4)))
        self.assertEqual(parse_slot("r1c7"), ("board", (1, 7)))
        self.assertEqual(parse_slot("bench:8"), ("bench", 8))
        self.assertEqual(slot_to_json(("board", (3, 2))), ["board", [3, 2]])

    def test_stale_epoch_intent_rejected(self):
        tr = self.tracker()
        tr.set_epoch(5)
        act = new_action("buy", {}, {"slot": ["bench", 0]}, epoch=2)
        p = tr.apply_action_intent(act, now=self.t0)
        self.assertEqual(p["status"], "rejected")
        self.assertIn("stale", p["reason"])
        self.assertNotIn(act["aid"], tr.pending)


if __name__ == "__main__":
    unittest.main(verbosity=2)
