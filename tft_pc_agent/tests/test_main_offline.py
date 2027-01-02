# -*- coding: utf-8 -*-
"""Main 层离线单测：main.py（编排/适配/门禁）+ transport_board.py（纯逻辑批）+ capture 坐标换算。

零真实 I/O：不抓屏、不 OCR、不点鼠标（p2venv python 运行）。
"""
from __future__ import annotations

import os
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)
sys.path.insert(0, PKG_ROOT)

import main as M  # noqa: E402
from capture import CaptureError, geom_ok, logical_to_screen  # noqa: E402
from items import ItemBarReading, ItemRec  # noqa: E402
from ocr_reader import HudReading, ShopCard, ShopReading  # noqa: E402
from perception import PerceivedFrame  # noqa: E402
from transport_board import BoardTransport, RecordingTransport, SELL_POINT  # noqa: E402


def make_pf(gold=20, lv=3, stage="2-1", cards=(), fp="fp1", occ=None, items=(),
            shop_open=True, augment=()):
    hud = HudReading(gold=gold, level=lv, xp_cur=0, stage=stage)
    hud.hp = 100
    shop = ShopReading(open=shop_open, cards=list(cards), fingerprint=fp,
                       n_named=sum(1 for c in cards if c.accepted))
    bar = ItemBarReading(items=list(items), n_occupied=len(items))
    occ = occ if occ is not None else {"board": {}, "bench": {}, "orbs": []}
    fs = {"gold": gold, "level": lv, "xp": 0, "hp": 100, "stage": stage,
          "shop_open": shop_open, "shop_fingerprint": fp,
          "items": {str(it.slot): (it.name if it.accepted and it.name else "unknown") for it in items},
          "n_items_occupied": len(items), "occ_grid": occ, "bench_full": len(occ.get("bench") or {}) >= 9}
    return PerceivedFrame(ts=time.time(), hud=hud, shop=shop, item_bar=bar, occ_grid=occ,
                          cls_results=None, frame_state=fs, screen="ingame",
                          augment_titles=list(augment))


def occ(bench=(), board=(), orbs=()):
    return {"board": {tuple(b): {"cls": "star1", "score": 0.9} for b in board},
            "bench": {int(i): {"cls": "star1", "score": 0.9} for i in bench},
            "orbs": list(orbs)}


def card(i, name, cost=2):
    return ShopCard(index=i, raw=name, name=name, accepted=True, cost=cost, has_text=True, source="t")


def _item(slot, name, accepted, kind):
    return ItemRec(slot=slot, name=name, api_name=name, kind=kind, sim=0.99, second_sim=0.1,
                   margin=0.5, accepted=accepted)


class TestGuards(unittest.TestCase):
    def test_dry_rejects_real_transport(self):
        class T:
            def send(self, cmd):
                return {"ok": True}
        with self.assertRaises(RuntimeError):
            M.Agent(mode="dry", transport=T())

    def test_live_requires_allow_and_occupancy(self):
        class T:
            def send(self, cmd):
                return {"ok": True}
        class P:
            occupancy = None
        with self.assertRaises(RuntimeError):
            M.Agent(mode="live", transport=T(), perception=P())
        with self.assertRaises(RuntimeError):
            M.Agent(mode="live", transport=T(), perception=P(), allow_live=True)
        with self.assertRaises(RuntimeError):
            M.Agent(mode="live", transport=T(), perception=type("P2", (), {"occupancy": lambda img: {}})(),
                    allow_live=False)
        # live 禁止 RecordingTransport
        with self.assertRaises(RuntimeError):
            M.Agent(mode="live", transport=RecordingTransport(),
                    perception=type("P2", (), {"occupancy": lambda img: {}})(), allow_live=True)

    def test_live_allows_only_default_kinds(self):
        class T:
            def send(self, cmd):
                return {"ok": True}
        ag = M.Agent(mode="live", transport=T(),
                     perception=type("P2", (), {"occupancy": lambda img: {}})(), allow_live=True)
        self.assertNotIn("augment", ag.allow_kinds)
        self.assertNotIn("accept", ag.allow_kinds)
        self.assertIn("buy", ag.allow_kinds)
        self.assertIn("orb", ag.allow_kinds)

    def test_parse_stage(self):
        self.assertEqual(M.parse_stage("2-5"), (2, 5))
        self.assertEqual(M.parse_stage(" 4–1 "), (4, 1))
        self.assertIsNone(M.parse_stage("abc"))
        self.assertIsNone(M.parse_stage(None))


class TestBuyFlow(unittest.TestCase):
    def test_buy_send_confirm_then_drag_to_board(self):
        tr = RecordingTransport()
        ag = M.Agent(mode="dry", transport=tr, game_id="t_buy")
        o1 = ag.tick(make_pf(gold=20, cards=[card(0, "贾克斯", 2)]))
        d1 = o1["dispatched"]
        self.assertEqual(d1["action"]["kind"], "buy")
        self.assertEqual(tr.cmds[-1]["type"], "tft_action")
        self.assertEqual(tr.cmds[-1]["action"]["args"]["shop_index"], 0)
        self.assertEqual(tr.cmds[-1]["action"]["args"]["gold_before"], 20)

        # 下一拍：金币 20→18，备战席 0 出现锚点 + 高置信分类
        p2 = make_pf(gold=18, cards=[], fp="fp2", occ=occ(bench=[0]))
        p2.cls_results = {("bench", 0): {"name": "贾克斯", "conf": 0.99, "margin": 0.5, "accepted": True}}
        o2 = ag.tick(p2)
        self.assertIn("confirmed", o2["report"])
        self.assertEqual(o2["report"]["confirmed"], 1)
        d2 = o2["dispatched"]
        self.assertEqual(d2["action"]["kind"], "drag")
        self.assertEqual(tuple(d2["action"]["args"]["from"]), ("bench", 0))
        self.assertEqual(tuple(d2["action"]["args"]["to"]), ("board", (2, 5)))
        u = [u for u in ag.tracker.units.values() if u["name"] == "贾克斯"][0]
        self.assertTrue(u["known"])

    def test_buy_blocked_when_bench_full_and_to_board(self):
        """满席 + to_board：适配器主动拦截（单次点击做不到），不会把 to_board 买牌发出去。"""
        tr = RecordingTransport()
        ag = M.Agent(mode="dry", transport=tr, game_id="t_full")
        for i in range(9):
            ag.tracker.units[100 + i] = {"uid": 100 + i, "name": "盖伦", "star": 1, "cost": 1,
                                         "items": [], "slot": ("bench", i), "known": True,
                                         "conf": 0.99, "last_seen": 0.0}
        # 棋盘 4 人（level 5 → 有空位），备战席 9 个不可上场的杂牌 → policy 首动作 = to_board buy
        o = ag.tick(make_pf(gold=30, lv=5, cards=[card(0, "贾克斯", 2)],
                            occ=occ(bench=range(9), board=[(1, 1), (1, 2), (1, 3), (1, 4)])))
        kinds = [a.get("kind") for a in o["decisions"]]
        self.assertEqual(kinds[0], "buy")
        self.assertIn("to_board", o["decisions"][0]["args"])
        # 被拦截：绝不出现 kind=buy 的下发（随后走的是卖杂牌腾格）
        d = o.get("dispatched")
        if d:
            self.assertNotEqual(d["action"]["kind"], "buy")
            self.assertEqual(d["action"]["kind"], "sell")
        for c in tr.cmds:
            self.assertNotEqual((c.get("action") or {}).get("kind"), "buy")
        # 直接调适配器验证 to_board 在满席时返回 None
        pf = make_pf(gold=30, lv=5, cards=[card(0, "贾克斯", 2)], occ=occ(bench=range(9)))
        st = ag._build_gamestate(pf)
        self.assertIsNone(ag._adapt({"kind": "buy", "args": {"shop_slot": 0, "to_board": [1, 1],
                                                             "name": "贾克斯"}}, st, pf,
                                    pre={"gold": 30, "shop_fingerprint": "fp1"}))

    def test_buy_to_bench_slot_from_policy(self):
        tr = RecordingTransport()
        ag = M.Agent(mode="dry", transport=tr, game_id="t_slot")
        for i in range(3):
            ag.tracker.units[100 + i] = {"uid": 100 + i, "name": "盖伦", "star": 1, "cost": 1,
                                         "items": [], "slot": ("bench", i), "known": True,
                                         "conf": 0.99, "last_seen": 0.0}
        o = ag.tick(make_pf(gold=30, lv=3, cards=[card(0, "贾克斯", 2)], occ=occ(bench=[0, 1, 2])))
        d = o["dispatched"]
        # 第一动作可能是清杂卖牌（bench_full→sellable 杂牌）或买牌；两者都必须合法且经 transport
        self.assertIn(d["action"]["kind"], ("buy", "sell"))
        self.assertEqual(tr.cmds[-1]["type"], "tft_action")


class TestSellAndEquip(unittest.TestCase):
    def _agent_with(self, units=(), items=()):
        tr = RecordingTransport()
        ag = M.Agent(mode="dry", transport=tr, game_id="t_x")
        for uid, name, slot in units:
            ag.tracker.units[uid] = {"uid": uid, "name": name, "star": 1, "cost": 1, "items": [],
                                     "slot": slot, "known": True, "conf": 0.99, "last_seen": 0.0}
        return ag, tr

    def test_sell_junk_adapted_and_batched(self):
        # level 3 / 棋盘 3 人（满编）→ _fill_board 不动；备战席 8 个体系不可卖 + 1 个盖伦可卖；
        # 商店有贾克斯但满席且无空位 → _buy_phase 不出 buy → _sell_junk 卖盖伦
        units = [(10 + i, "莉莉娅", ("board", (1, i + 1))) for i in range(3)]
        units += [(20 + i, "莉莉娅", ("bench", i)) for i in range(8)]
        units += [(11, "盖伦", ("bench", 8))]
        board = [(1, 1), (1, 2), (1, 3)]
        ag, tr = self._agent_with(units=units)
        o = ag.tick(make_pf(gold=5, lv=3, cards=[card(2, "贾克斯", 2)],
                            occ=occ(bench=range(9), board=board), shop_open=True))
        d = o["dispatched"]
        self.assertEqual(d["action"]["kind"], "sell")
        a = d["action"]["args"]
        self.assertEqual(tuple(a["from_slot"]), ("bench", 8))
        self.assertEqual(a["uid"], 11)
        # 同动作走 BoardTransport 纯逻辑批：拖到卖牌落点
        tb = BoardTransport(dry_run=True)
        batch = tb.build_batch(d["action"])
        self.assertTrue(any(c["type"] == "down" for c in batch))
        last_moves = [c for c in batch if c["type"] == "move"]
        self.assertEqual((last_moves[-1]["x"], last_moves[-1]["y"]), SELL_POINT)

    def test_equip_resolves_target_slot(self):
        ag, tr = self._agent_with(units=[(22, "贾克斯", ("board", (2, 5)))])
        it = _item(3, "朔极之矛", True, "completed")
        o = ag.tick(make_pf(gold=10, lv=5, stage="3-2", cards=[], occ=occ(board=[(2, 5)]), items=[it]))
        d = o["dispatched"]
        self.assertEqual(d["action"]["kind"], "equip")
        a = d["action"]["args"]
        self.assertEqual(a["item_slot"], 3)
        self.assertEqual(tuple(a["target_slot"]), ("board", (2, 5)))

    def test_equip_pair_sets_complete_with(self):
        ag, tr = self._agent_with(units=[(22, "贾克斯", ("board", (2, 5)))])
        its = [_item(1, "暴风大剑", True, "component"), _item(4, "女神之泪", True, "component")]
        o = ag.tick(make_pf(gold=10, lv=5, stage="3-2", cards=[], occ=occ(board=[(2, 5)]), items=its))
        d = o["dispatched"]
        self.assertEqual(d["action"]["kind"], "equip")
        a = d["action"]["args"]
        self.assertEqual(a["item_slot"], 1)
        self.assertEqual(a.get("complete_with"), 4)
        self.assertTrue(a.get("merge"))
        tb = BoardTransport(dry_run=True)
        self.assertEqual(sum(1 for c in tb.build_batch(d["action"]) if c["type"] == "down"), 2)

    def test_equip_rejects_unknown_item(self):
        ag, tr = self._agent_with(units=[(22, "贾克斯", ("board", (2, 5)))])
        it = _item(3, None, False, None)
        pf = make_pf(gold=10, lv=5, cards=[], occ=occ(board=[(2, 5)]), items=[it])
        o = ag.tick(pf)
        # unknown 不进 policy 的 item_bench（equip 阶段跳过），且适配器也会拒绝
        self.assertTrue(o["dispatched"] is None or o["dispatched"]["action"]["kind"] != "equip")
        self.assertIsNone(ag._adapt({"kind": "equip", "args": {"item_slot": 3, "target_uid": 22, "item": "unknown"}},
                                    ag._build_gamestate(pf), pf,
                                    pre={"gold": 10, "shop_fingerprint": "fp1"}))


class TestGatesAndPhases(unittest.TestCase):
    def test_combat_blocks_prep_actions(self):
        tr = RecordingTransport()
        ag = M.Agent(mode="dry", transport=tr, game_id="t_combat")
        for i in range(3):
            ag.tracker.units[100 + i] = {"uid": 100 + i, "name": "盖伦", "star": 1, "cost": 1, "items": [],
                                         "slot": ("bench", i), "known": True, "conf": 0.99, "last_seen": 0.0}
        # 商店关闭 + 有金币 → phase=combat；policy 会想卖杂牌/买牌，但门禁只放 orb
        o = ag.tick(make_pf(gold=30, lv=3, cards=[], shop_open=False, occ=occ(bench=[0, 1, 2])))
        self.assertEqual(o["phase"], "combat")
        self.assertIsNone(o["dispatched"])
        self.assertTrue(str(o["blocked"]).startswith("kind_not_allowed:"))

    def test_combat_allows_orb(self):
        tr = RecordingTransport()
        ag = M.Agent(mode="dry", transport=tr, game_id="t_orb")
        o = ag.tick(make_pf(gold=10, lv=3, cards=[], shop_open=False,
                            occ=occ(orbs=[(400.0, 500.0, 0.9)])))
        self.assertEqual(o["phase"], "combat")
        d = o["dispatched"]
        self.assertEqual(d["action"]["kind"], "orb")
        self.assertEqual((d["action"]["args"]["cx"], d["action"]["args"]["cy"]), (400, 500))

    def test_augment_blocked_in_live_allowlist(self):
        class T:
            def send(self, cmd):
                return {"ok": True}
        ag = M.Agent(mode="live", transport=T(),
                     perception=type("P", (), {"occupancy": lambda img: {}})(), allow_live=True)
        pf = make_pf(gold=10, lv=3, cards=[card(0, "贾克斯", 2)], augment=["珠光莲花", "治疗法球", "潘朵拉的装备"])
        o = ag.tick(pf)
        self.assertEqual(o["phase"], "augment")
        self.assertIsNone(o["dispatched"])
        self.assertEqual(o["blocked"], "kind_not_allowed:augment")

    def test_live_blocks_without_occ(self):
        class T:
            def send(self, cmd):
                return {"ok": True}
        ag = M.Agent(mode="live", transport=T(),
                     perception=type("P", (), {"occupancy": lambda img: {}})(), allow_live=True)
        pf = make_pf(gold=20, lv=3, cards=[card(0, "贾克斯", 2)])
        pf.occ_grid = None
        pf.frame_state.pop("occ_grid", None)
        o = ag.tick(pf)
        self.assertIsNone(o["dispatched"])
        self.assertEqual(o["blocked"], "live_requires_occupancy")

    def test_new_game_resets_context_and_bumps_epoch(self):
        ag = M.Agent(mode="dry", transport=RecordingTransport(), game_id="t_ng")
        ag.tick(make_pf(gold=10, lv=3, stage="4-5", cards=[]))
        e1 = ag.ctx.epoch
        ag.ctx.rerolls_done = 3
        ag.tick(make_pf(gold=10, lv=1, stage="1-1", cards=[]))
        self.assertEqual(ag.ctx.epoch, e1 + 1)
        self.assertEqual((ag.ctx.stage, ag.ctx.round), (1, 1))
        self.assertEqual(ag.ctx.rerolls_done, 0)


class TestBoardTransport(unittest.TestCase):
    def test_geom_and_logical_to_screen(self):
        self.assertFalse(geom_ok((0, 0, 0, 0)))
        self.assertFalse(geom_ok((-32000, -32000, 1280, 720)))
        self.assertTrue(geom_ok((100, 50, 1280, 720)))
        self.assertEqual(logical_to_screen(640, 360, (100, 50, 1280, 720)), (740, 410))
        self.assertEqual(logical_to_screen(0, 0, (100, 50, 2560, 1440)), (100, 50))
        with self.assertRaises(CaptureError):
            logical_to_screen(0, 0, (0, 0, 0, 0))

    def test_build_batch_all_kinds(self):
        tb = BoardTransport(dry_run=True)
        lay = tb.layout
        b = tb.build_batch({"kind": "buy", "args": {"shop_index": 1}})
        self.assertEqual(b[0]["type"], "click")
        cx, cy = lay.shop_slot(1).center
        self.assertEqual((b[0]["x"], b[0]["y"]), (cx, cy))
        self.assertEqual(tb.build_batch({"kind": "buy", "args": {"shop_index": 9}}), [])
        self.assertEqual(tb.build_batch({"kind": "carousel", "args": {}}), [])
        self.assertEqual(tb.build_batch({"kind": "augment", "args": {"index": 3}}), [])
        a = tb.build_batch({"kind": "augment", "args": {"index": 2}})
        self.assertEqual(a[0]["type"], "click")
        xp = tb.build_batch({"kind": "xp", "args": {}})
        self.assertEqual([xp[0]["x"], xp[0]["y"]], list(map(float, lay.cfg["shop"]["xp_btn"])))
        rl = tb.build_batch({"kind": "roll", "args": {}})
        self.assertEqual([rl[0]["x"], rl[0]["y"]], list(map(float, lay.cfg["shop"]["roll_btn"])))
        orb = tb.build_batch({"kind": "orb", "args": {"cx": 400, "cy": 500}})
        self.assertEqual((orb[0]["x"], orb[0]["y"]), (400.0, 500.0))
        eq = tb.build_batch({"kind": "equip", "args": {"item_slot": 3, "target_slot": ["bench", 1]}})
        self.assertEqual(sum(1 for c in eq if c["type"] == "down"), 1)
        eq2 = tb.build_batch({"kind": "equip", "args": {"item_slot": 3, "target_slot": ["bench", 1],
                                                        "complete_with": 4, "merge": True}})
        self.assertEqual(sum(1 for c in eq2 if c["type"] == "down"), 2)

    def test_send_dry_run_and_bad_geom(self):
        tb = BoardTransport(geom_fn=lambda: (100, 50, 1280, 720), dry_run=True)
        ack = tb.send({"type": "tft_action", "action": {"kind": "roll", "args": {}}})
        self.assertTrue(ack["ok"])
        self.assertTrue(ack["dry_run"])
        self.assertFalse(ack["sent"])
        n = len(tb.history)
        bad = BoardTransport(geom_fn=lambda: None, dry_run=True)
        with self.assertRaises(RuntimeError):
            bad.send({"type": "tft_action", "action": {"kind": "roll", "args": {}}})
        # 不支持的动作为 ok=False 不抛异常
        ack2 = tb.send({"type": "tft_action", "action": {"kind": "carousel", "args": {}}})
        self.assertFalse(ack2["ok"])
        self.assertEqual(len(tb.history), n + 1)
        # 真实 sender 注入（fake）：收到屏幕像素坐标
        got = []
        real = BoardTransport(geom_fn=lambda: (100, 50, 1280, 720), dry_run=False,
                              sender=lambda cmds: got.append(cmds) or {"ok": True})
        ack3 = real.send({"type": "tft_action", "action": {"kind": "orb", "args": {"cx": 100, "cy": 360}}})
        self.assertTrue(ack3["sent"])
        self.assertEqual((got[0][0]["x"], got[0][0]["y"]), (200, 410))


if __name__ == "__main__":
    unittest.main(verbosity=2)
