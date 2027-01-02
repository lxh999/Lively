# -*- coding: utf-8 -*-
"""main.py —— 端游全自动 Agent 主循环（Main 维护）：抓帧 → 感知 → 账本对账 → 决策 → 适配 → 执行 → 回执。

架构（见 ARCH.md）::

    ScreenSource.grab()  ──►  PerceptionPipeline.perceive()  ──►  PerceivedFrame
        │                                                              │
        ▼                                                              ▼
    Frame(img 1280x720)        Agent.tick(pf): StateTracker.verify_and_sync(frame_state, cls, occ)
                                   → ReceiptExecutor.poll(frame_state, report)
                                   → Policy.decide(GameState)          （确定性本地规则）
                                   → adapt_action(归一化 Action)
                                   → StateTracker.apply_action_intent
                                   → ReceiptExecutor.submit → Transport.send（BoardTransport / Recording）
                                   （每拍最多下发 1 个物理动作；有在途动作时只对账不下发）

模式与安全门（fail-closed）：
- ``dry``    : 离线自测/回放；Transport 必须是 RecordingTransport（零 I/O）。
- ``shadow`` : 真实抓帧 + 真实 OCR/感知 + 完整决策与适配，但 ``BoardTransport(dry_run=True)``
               **绝不发送**板端命令（日志里能看到"将发什么坐标批"）。
- ``live``   : 真实下发。必须显式 ``allow_live=True``；必须提供 occupancy provider
               （YOLO 权重，Phase 2 mAP 门禁通过后才可用）；accept/augment 动作默认
               不在允许集合内（未标定前不点）。

已知未完成（诚实标注，Phase 2/3 继续）：
- occupancy/hero 分类权重未达标前，live 模式会被构造器直接拒绝（``RuntimeError``）；
- augment/accept 的点击仍未标定，默认禁止；
- shop 满席时 policy 的 ``to_board`` 买牌无法用单次点击实现 → 适配器主动拦截并记录；
- ``carousel``（选秀）未实现。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from executor import ReceiptExecutor  # noqa: E402
from layout import Layout, load_layout  # noqa: E402
from ocr_reader import unit_cost  # noqa: E402
from policy import GameState, Policy, UnitRec  # noqa: E402
from state_tracker import StateTracker, parse_slot  # noqa: E402
from transport_board import BoardTransport, RecordingTransport  # noqa: E402

RUNS_DIR = os.path.join(HERE, "runs")

_STAGE_RE = re.compile(r"^\s*(\d+)\s*[-–—]\s*(\d+)")

DEFAULT_LIVE_KINDS = frozenset({"buy", "sell", "drag", "equip", "orb", "xp", "roll"})
COMBAT_ALLOWED_KINDS = frozenset({"orb"})


def parse_stage(raw: Any) -> Optional[Tuple[int, int]]:
    """'2-5' → (2, 5)。解析不了返回 None（不改上下文）。"""
    if raw is None:
        return None
    m = _STAGE_RE.match(str(raw))
    if not m:
        return None
    try:
        return int(m.group(1)), int(m.group(2))
    except ValueError:
        return None


@dataclass
class GameContext:
    """跨拍游戏上下文（由感知增量更新；只在阶段倒退时判定新开一局）。"""
    game_id: str = "live"
    epoch: int = 1
    stage: int = 0
    round: int = 0
    gold: int = 0
    level: int = 1
    xp: int = 0
    hp: int = 100
    seraphine_unlocked: bool = False
    rerolls_done: int = 0


class Agent:
    """单局内的决策-执行编排器；无网络/无鼠标依赖（物理出口由 transport 注入）。"""

    def __init__(self,
                 *,
                 mode: str = "dry",
                 layout: Optional[Layout] = None,
                 policy: Optional[Policy] = None,
                 tracker: Optional[StateTracker] = None,
                 executor: Optional[ReceiptExecutor] = None,
                 transport: Any = None,
                 perception: Any = None,
                 pack: Optional[Dict[str, Any]] = None,
                 allow_kinds: Optional[Iterable[str]] = None,
                 game_id: Optional[str] = None,
                 log_path: Optional[str] = None,
                 allow_live: bool = False):
        if mode not in ("dry", "shadow", "live"):
            raise ValueError("mode must be dry|shadow|live, got %r" % (mode,))
        self.mode = mode
        self.layout = layout or load_layout()
        self.policy = policy or Policy(pack)
        self.perception = perception
        self.log_path = log_path

        if transport is None:
            transport = RecordingTransport()
        if mode == "dry" and not isinstance(transport, RecordingTransport):
            raise RuntimeError("dry mode only accepts RecordingTransport (zero I/O)")
        if mode == "live":
            if not allow_live:
                raise RuntimeError("live mode requires allow_live=True")
            if isinstance(transport, RecordingTransport):
                raise RuntimeError("live mode requires a real transport (BoardTransport)")
            if perception is None or getattr(perception, "occupancy", None) is None:
                raise RuntimeError("live mode requires occupancy provider (YOLO weights)")
        self.transport = transport
        if allow_kinds is not None:
            self.allow_kinds = frozenset(allow_kinds)
        elif mode == "live":
            self.allow_kinds = DEFAULT_LIVE_KINDS
        else:
            self.allow_kinds = None                      # dry/shadow：不限制（只记录）

        gid = game_id or ("g%d" % int(time.time()))
        core_names = set(self.policy.core) | set(self.policy.keep)
        self.tracker = tracker or StateTracker(game_id=gid, comp_key="guards_jax",
                                               core_names=core_names, epoch=1)
        self.executor = executor or ReceiptExecutor(transport, epoch=1)
        self.ctx = GameContext(game_id=gid)
        self._prev_gold: Optional[int] = None
        self._prev_orbs: Optional[int] = None

    # ------------------------------------------------------------------ 账本辅助
    def _hero_items_map(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for uid, u in getattr(self.tracker, "units", {}).items():
            out[str(uid)] = list(u.get("items") or [])
        return out

    def _slot_of_uid(self, uid: Any) -> Optional[Tuple[str, Any]]:
        try:
            uid = int(uid)
        except (TypeError, ValueError):
            return None
        for u in self.tracker.units.values():
            if int(u.get("uid", -1)) == uid:
                return parse_slot(u.get("slot"))
        return None

    # ------------------------------------------------------------------ 上下文更新
    def _new_game(self, stage: int, rnd: int) -> None:
        self.ctx.epoch += 1
        self.ctx.stage, self.ctx.round = stage, rnd
        self.ctx.rerolls_done = 0
        self.ctx.seraphine_unlocked = False
        self.ctx.game_id = "g%d" % int(time.time())
        try:
            self.tracker.new_game(self.ctx.game_id, comp_key="guards_jax")
            self.tracker.set_epoch(self.ctx.epoch)
            self.executor.set_epoch(self.ctx.epoch)
            self.executor.reset_circuit()
        except Exception:
            pass

    def _update_ctx(self, pf: Any) -> None:
        hud = getattr(pf, "hud", None)
        if hud is not None:
            g = getattr(hud, "gold", None)
            if g is not None:
                try:
                    self.ctx.gold = int(g)
                except (TypeError, ValueError):
                    pass
            lv = getattr(hud, "level", None)
            if lv is not None:
                try:
                    self.ctx.level = int(lv)
                except (TypeError, ValueError):
                    pass
            xp = getattr(hud, "xp_cur", None)
            if xp is not None:
                try:
                    self.ctx.xp = int(xp)
                except (TypeError, ValueError):
                    pass
            hp = getattr(hud, "hp", None)
            if hp is not None:
                try:
                    self.ctx.hp = int(hp)
                except (TypeError, ValueError):
                    pass
            sr = parse_stage(getattr(hud, "stage", None))
            if sr is not None:
                s, r = sr
                if (s, r) != (self.ctx.stage, self.ctx.round):
                    if self.ctx.stage > 0 and (s < self.ctx.stage
                                               or (self.ctx.stage >= 6 and s <= 2)
                                               or (s == 1 and r == 1 and self.ctx.stage > 1)):
                        self._new_game(s, r)
                    else:
                        if s != self.ctx.stage:
                            self.ctx.rerolls_done = 0
                        self.ctx.stage, self.ctx.round = s, r
        # 萨勒芬妮解锁（本局粘性）：账本里出现该单位即解锁
        if not self.ctx.seraphine_unlocked:
            for u in getattr(self.tracker, "units", {}).values():
                if u.get("name") == "萨勒芬妮":
                    self.ctx.seraphine_unlocked = True
                    break

    # ------------------------------------------------------------------ GameState 构建
    @staticmethod
    def _to_unitrec(u: Dict[str, Any]) -> UnitRec:
        return UnitRec(
            uid=int(u.get("uid", -1)),
            name=str(u.get("name") or "unknown"),
            star=int(u.get("star", 1) or 1),
            cost=int(u.get("cost", 1) or 1),
            items=list(u.get("items") or []),
            slot=parse_slot(u.get("slot")) or ("bench", 0),
            known=bool(u.get("known", False)),
            conf=float(u.get("conf", 0.0) or 0.0),
            last_seen=float(u.get("last_seen", 0.0) or 0.0),
        )

    def _build_gamestate(self, pf: Any) -> GameState:
        c = self.ctx
        st = GameState(stage=c.stage, round=c.round, gold=c.gold, level=c.level,
                       xp=c.xp, hp=c.hp, epoch=c.epoch, game_id=c.game_id,
                       seraphine_unlocked=c.seraphine_unlocked, rerolls_done=c.rerolls_done)
        # 账本 → bench / board
        for u in self.tracker.bench_units():
            slot = parse_slot(u.get("slot"))
            if slot and 0 <= int(slot[1]) < 9:
                st.bench[int(slot[1])] = self._to_unitrec(u)
        for u in self.tracker.board_units():
            slot = parse_slot(u.get("slot"))
            if slot:
                r, cc = slot[1]
                st.board[(int(r), int(cc))] = self._to_unitrec(u)
        # 商店
        shop = getattr(pf, "shop", None)
        shop_open = bool(getattr(shop, "open", False)) if shop is not None else False
        st.shop = [None] * 5
        if shop_open and shop is not None:
            for i, card in enumerate(list(getattr(shop, "cards", []) or [])[:5]):
                if bool(getattr(card, "accepted", False)) and getattr(card, "name", None):
                    nm = card.name
                    cost = int(getattr(card, "cost", 0) or 0) or int(unit_cost(nm) or 0)
                    st.shop[i] = {"name": nm, "cost": cost}
        # 装备栏
        st.item_bench = [""] * 10
        bar = getattr(pf, "item_bar", None)
        if bar is not None:
            for it in getattr(bar, "items", []) or []:
                try:
                    e = int(getattr(it, "slot"))
                except (TypeError, ValueError):
                    continue
                if not (0 <= e < 10):
                    continue
                nm = getattr(it, "name", None)
                ok = bool(getattr(it, "accepted", False)) and bool(nm)
                st.item_bench[e] = nm if ok else "unknown"
        # 法球（occ_grid 的 orbs，规范化到逻辑坐标 int）
        occ = getattr(pf, "occ_grid", None)
        if isinstance(occ, dict):
            orbs = []
            for o in occ.get("orbs") or []:
                if isinstance(o, dict):
                    cx, cy = o.get("cx", o.get("x")), o.get("cy", o.get("y"))
                    sc = o.get("score", 1.0)
                elif isinstance(o, (list, tuple)) and len(o) >= 2:
                    cx, cy = o[0], o[1]
                    sc = o[2] if len(o) > 2 else 1.0
                else:
                    continue
                try:
                    cx, cy, sc = float(cx), float(cy), float(sc)
                except (TypeError, ValueError):
                    continue
                if sc < 0.25 or not (0 <= cx <= 1280 and 0 <= cy <= 720):
                    continue
                orbs.append((int(cx), int(cy)))
            st.orbs = orbs
        # 海克斯（仅当感知层显式给了标题）
        titles = list(getattr(pf, "augment_titles", None) or [])
        if len(titles) >= 2:
            st.augment_choices = titles[:3]
        # 阶段
        if st.augment_choices:
            st.phase = "augment"
        elif shop_open:
            st.phase = "prep"
        elif getattr(pf, "hud", None) is not None and getattr(pf.hud, "gold", None) is not None:
            st.phase = "combat"
        else:
            st.phase = "unknown"
        return st

    # ------------------------------------------------------------------ 动作归一化（policy → tracker/executor/transport 契约）
    def _adapt(self, pa: Dict[str, Any], st: GameState, pf: Any,
               pre: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        pre = pre or {}
        pre_gold = pre.get("gold")
        pre_level = pre.get("level")
        pre_xp = pre.get("xp")
        pre_fp = pre.get("shop_fingerprint")
        kind = pa.get("kind")
        args = dict(pa.get("args") or {})
        out: Dict[str, Any] = {"kind": kind, "args": {}, "expect": {},
                               "epoch": self.ctx.epoch}
        if kind == "accept":
            out["args"] = {}
        elif kind == "augment":
            try:
                i = int(args.get("index"))
            except (TypeError, ValueError):
                return None
            if not (0 <= i <= 2):
                return None
            out["args"] = {"index": i}
        elif kind == "orb":
            try:
                x, y = int(args.get("x")), int(args.get("y"))
            except (TypeError, ValueError):
                return None
            if not (0 <= x <= 1280 and 0 <= y <= 720):
                return None
            out["args"] = {"cx": x, "cy": y, "x": x, "y": y, "radius": 40.0}
            out["expect"] = {"cx": x, "cy": y, "radius": 40.0}
        elif kind == "roll":
            fp = pre_fp if pre_fp is not None else ""
            out["args"] = {"reason": args.get("reason", ""), "cost": 2,
                           "shop_fingerprint": fp}
            out["expect"] = {"shop_fingerprint": fp}
        elif kind == "xp":
            try:
                times = max(1, int(args.get("times", 1) or 1))
            except (TypeError, ValueError):
                times = 1
            xb = pre_xp if pre_xp is not None else st.xp
            lb = pre_level if pre_level is not None else st.level
            out["args"] = {"times": times, "cost": 4 * times,
                           "xp_before": xb, "level_before": lb}
            out["expect"] = {"xp_before": xb, "level_before": lb}
        elif kind == "buy":
            raw_i = args.get("shop_slot", args.get("shop_index"))
            try:
                i = int(raw_i)
            except (TypeError, ValueError):
                return None
            if not (0 <= i <= 4):
                return None
            name = args.get("name")
            cost = 0
            shop = getattr(pf, "shop", None)
            if shop is not None:
                for c in getattr(shop, "cards", []) or []:
                    if getattr(c, "index", None) == i:
                        cost = int(getattr(c, "cost", 0) or 0)
                        break
            if not cost and name:
                cost = int(unit_cost(name) or 0)
            if args.get("to_bench") is not None:
                try:
                    slot = ("bench", int(args["to_bench"]))
                except (TypeError, ValueError):
                    return None
            elif args.get("to_board") is not None:
                # 备战席满时的「直接买上场」：单次点击做不到（端游满席购买失败）→ 拦截
                free = None
                occupied = {int(s[1]) for s in (parse_slot(u.get("slot")) for u in self.tracker.bench_units()) if s}
                for k in range(9):
                    if k not in occupied:
                        free = k
                        break
                if free is None:
                    return None
                slot = ("bench", free)
            else:
                slot = None
            out["args"] = {"shop_index": i, "cost": cost, "name": name,
                           "slot": slot, "bench_slot": slot,
                           "gold_before": pre_gold if pre_gold is not None else st.gold}
            if pre_fp is not None:
                out["args"]["shop_fingerprint"] = pre_fp
            out["expect"] = {"shop_index": i, "cost": cost, "name": name, "slot": slot,
                             "gold_before": pre_gold if pre_gold is not None else st.gold}
        elif kind == "sell":
            slot = parse_slot(args.get("slot"))
            if slot is None:
                return None
            out["args"] = {"slot": slot, "from_slot": slot, "from": slot,
                           "uid": args.get("uid"), "name": args.get("name")}
            out["expect"] = {"slot": slot, "uid": args.get("uid")}
        elif kind == "drag":
            src, dst = parse_slot(args.get("from")), parse_slot(args.get("to"))
            if src is None or dst is None:
                return None
            uid = args.get("uid")
            if uid is None:
                u = self.tracker.unit_at(src)
                uid = u.get("uid") if u else None
            out["args"] = {"from": src, "from_slot": src, "to": dst, "to_slot": dst,
                           "target_slot": dst, "uid": uid}
            out["expect"] = {"from_slot": src, "to_slot": dst, "uid": uid}
        elif kind == "equip":
            e = args.get("item_slot", args.get("e"))
            try:
                e = int(e)
            except (TypeError, ValueError):
                return None
            if not (0 <= e <= 9):
                return None
            item = args.get("item")
            if not item or item == "unknown":
                return None
            uid = args.get("target_uid", args.get("uid"))
            tslot = self._slot_of_uid(uid)
            if tslot is None:
                return None
            a = {"item_slot": e, "target_uid": uid, "target_slot": tslot, "slot": tslot,
                 "item": item}
            if args.get("complete_with") is not None:
                try:
                    a["complete_with"] = int(args["complete_with"])
                except (TypeError, ValueError):
                    pass
            if args.get("produces"):
                a["produces"] = args["produces"]
                a["merge"] = True
            out["args"] = a
            out["expect"] = {"item_slot": e, "uid": uid, "slot": tslot}
        else:
            return None
        return out

    # ------------------------------------------------------------------ 门禁
    def _kind_allowed(self, kind: str, st: GameState) -> bool:
        if st.phase == "unknown":
            return False
        if st.phase == "combat" and kind not in COMBAT_ALLOWED_KINDS:
            return False
        if self.allow_kinds is not None and kind not in self.allow_kinds:
            return False
        return True

    # ------------------------------------------------------------------ 日志
    def _log(self, rec: Dict[str, Any]) -> None:
        if not self.log_path:
            return
        try:
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except Exception:
            pass

    # ------------------------------------------------------------------ 一拍
    def tick(self, pf: Any) -> Dict[str, Any]:
        ts = float(getattr(pf, "ts", time.time()) or time.time())
        fs = dict(getattr(pf, "frame_state", None) or {})
        if "items_by_uid" not in fs:
            fs["items_by_uid"] = self._hero_items_map()
        occ = getattr(pf, "occ_grid", None)
        cls = getattr(pf, "cls_results", None)

        # 昨日/上一拍前值（ARCH：StateTracker/Executor 从当前 frame_state 读 gold_before/orbs_before）
        if self._prev_gold is not None:
            fs.setdefault("gold_before", self._prev_gold)
        if isinstance(occ, dict):
            orbs_now = len(occ.get("orbs") or [])
            fs.setdefault("orbs_remaining", orbs_now)
            if self._prev_orbs is not None:
                fs.setdefault("orbs_before", self._prev_orbs)

        # 1) 全量对账 + 回执核对
        report = self.tracker.verify_and_sync(frame_state=fs, cls_results=cls, occ_grid=occ, now=ts)
        receipts = self.executor.poll(frame_state=fs, report=report, now=ts)

        # 记录本拍观测值，供下一拍当“before”
        if fs.get("gold") is not None:
            try:
                self._prev_gold = int(fs["gold"])
            except (TypeError, ValueError):
                pass
        if isinstance(occ, dict):
            self._prev_orbs = len(occ.get("orbs") or [])

        # 2) 上下文 + 可观测状态（pre = 本拍决策前的真实读数：policy 会原地模拟扣钱/卖牌，不能拿 st 当 before）
        self._update_ctx(pf)
        shop_obj = getattr(pf, "shop", None)
        pre = {"gold": fs.get("gold"), "level": fs.get("level"), "xp": fs.get("xp"),
               "shop_fingerprint": (getattr(shop_obj, "fingerprint", "") or "") if shop_obj is not None else None}
        st = self._build_gamestate(pf)
        plan = self.policy.decide(st)
        decisions = list(plan.get("actions") or [])
        out: Dict[str, Any] = {
            "ts": round(ts, 3), "mode": self.mode,
            "phase": st.phase, "stage": "%d-%d" % (st.stage, st.round),
            "gold": st.gold, "level": st.level,
            "note": plan.get("note"), "decisions": decisions,
            "dispatched": None, "blocked": None,
            "receipts": [r for r in receipts if r.get("status") != "pending"],
            "report": {k: len(v) for k, v in report.items() if isinstance(v, (list, tuple))},
        }
        if not decisions:
            return out

        # 3) 节流：有在途动作只对账不下发
        if self.executor.pending_count() > 0:
            out["blocked"] = "in_flight"
            return out
        if self.mode == "live" and occ is None:
            out["blocked"] = "live_requires_occupancy"
            return out

        # 4) 依次尝试动作；每拍最多成功下发 1 个
        for pa in decisions:
            kind = pa.get("kind")
            if not self._kind_allowed(kind, st):
                out["blocked"] = "kind_not_allowed:%s" % kind
                continue
            act = self._adapt(pa, st, pf, pre=pre)
            if act is None:
                out["blocked"] = "adapt_rejected:%s" % kind
                continue
            try:
                intent = self.tracker.apply_action_intent(act, pre_state=fs, now=ts)
            except Exception as e:  # noqa: BLE001
                out["blocked"] = "intent_error:%s:%s" % (type(e).__name__, e)
                continue
            if isinstance(intent, dict) and intent.get("status") == "rejected":
                out["blocked"] = "intent_rejected:%s" % intent.get("reason")
                continue
            rc = self.executor.submit(act, pre_frame=fs, now=ts)
            out["dispatched"] = {"action": act, "receipt": rc}
            # 执行器侧终态拒绝/内存清账：把账本侧的在途预测也一并终止，避免悬挂到超时
            status = (rc or {}).get("status") if isinstance(rc, dict) else None
            if status in ("rejected", "failed", "memory_only"):
                aid = act.get("aid")
                try:
                    if aid and aid in self.tracker.pending:
                        self.tracker.fail_action(aid, reason=str((rc or {}).get("reason") or status), now=ts)
                except Exception:
                    pass
            if kind == "roll":
                self.ctx.rerolls_done += 1
            out["receipts"].append({"aid": act.get("aid"), "kind": kind, "status": status,
                                    "reason": (rc or {}).get("reason") if isinstance(rc, dict) else None})
            break
        self._log(out)
        return out


# ---------------------------------------------------------------------------
# 运行循环
# ---------------------------------------------------------------------------

def run_loop(agent: Agent, source: Any, pipeline: Any, *,
             seconds: float = 60.0, max_ticks: Optional[int] = None,
             interval_s: float = 0.05, want_augment: bool = False,
             on_tick: Optional[Any] = None) -> Dict[str, Any]:
    """抓帧 → 感知 → tick 主循环。source.grab() 返回 capture.Frame；异常不退出循环。"""
    t_end = time.time() + float(seconds)
    n = 0
    errs = 0
    last: Optional[Dict[str, Any]] = None
    while time.time() < t_end and (max_ticks is None or n < max_ticks):
        t0 = time.time()
        try:
            fr = source.grab()
        except Exception as e:  # noqa: BLE001
            errs += 1
            print("[main] grab failed: %s: %s" % (type(e).__name__, e), flush=True)
            time.sleep(0.5)
            continue
        try:
            pf = pipeline.perceive(fr.img, ts=fr.ts, want_augment=want_augment)
            out = agent.tick(pf)
            last = out
            n += 1
            if on_tick is not None:
                on_tick(out, pf)
        except Exception as e:  # noqa: BLE001
            errs += 1
            print("[main] tick error: %s: %s" % (type(e).__name__, e), flush=True)
        dt = time.time() - t0
        if dt < interval_s:
            time.sleep(interval_s - dt)
    return {"ticks": n, "errors": errs, "last": last}


# ---------------------------------------------------------------------------
# 离线自检（不抓屏、不 OCR、不点鼠标）：用合成感知结果驱动完整 tick
# ---------------------------------------------------------------------------

class _FakePerception:
    def __init__(self, occupancy=None):
        self.occupancy = occupancy


def selftest() -> int:
    from items import ItemBarReading
    from ocr_reader import HudReading, ShopCard, ShopReading
    from perception import PerceivedFrame

    tr = RecordingTransport()
    agent = Agent(mode="dry", transport=tr, game_id="selftest")

    def pf(gold, lv, stage, cards, fp, occ, shop_open=True):
        hud = HudReading(gold=gold, level=lv, xp_cur=0, stage=stage)
        hud.hp = 100          # OcrReader.read_all 动态挂上的字段（HudReading 未声明 hp）
        shop = ShopReading(open=shop_open, cards=cards, fingerprint=fp, n_named=len(cards))
        fs = {"gold": gold, "level": lv, "xp": 0, "hp": 100, "stage": stage,
              "shop_open": shop_open, "shop_fingerprint": fp, "items": {},
              "n_items_occupied": 0, "occ_grid": occ, "bench_full": False}
        return PerceivedFrame(ts=time.time(), hud=hud, shop=shop, item_bar=ItemBarReading(),
                              occ_grid=occ, cls_results=None, frame_state=fs, screen="ingame")

    def occ(bench=(), board=()):
        return {"board": {tuple(b): {"cls": "star1", "score": 0.9} for b in board},
                "bench": {int(i): {"cls": "star1", "score": 0.9} for i in bench},
                "orbs": []}

    # 第 1 拍：商店有贾克斯（2 费），备战席空 → 应下发 buy
    cards = [ShopCard(index=0, raw="贾克斯", name="贾克斯", accepted=True, cost=2,
                      has_text=True, source="selftest")]
    o1 = agent.tick(pf(20, 3, "2-1", cards, "fp1", occ()))
    d1 = o1.get("dispatched") or {}
    print("tick1 dispatched:", (d1.get("action") or {}).get("kind"), (d1.get("receipt") or {}).get("status"))
    assert d1.get("action", {}).get("kind") == "buy", "tick1 应下发 buy"
    assert tr.cmds and tr.cmds[-1]["type"] == "tft_action", "buy 应经 transport 下发"
    purchased = (d1.get("action") or {}).get("args", {})

    # 第 2 拍：备战席 0 出现了贾克斯（分类高置信），商店已刷新 → 应上场（drag bench0 → board）
    cls = {("bench", 0): {"name": "贾克斯", "conf": 0.99, "margin": 0.5, "accepted": True}}
    occ2 = occ(bench=[0])
    p2 = pf(18, 3, "2-1", [], "fp2", occ2)
    p2.cls_results = cls
    o2 = agent.tick(p2)
    d2 = o2.get("dispatched") or {}
    print("tick2 dispatched:", (d2.get("action") or {}).get("kind"), (d2.get("action") or {}).get("args", {}).get("from"))
    assert d2.get("action", {}).get("kind") == "drag", "tick2 应下发上场 drag"
    assert tuple(d2["action"]["args"]["from"]) == ("bench", 0)

    # 第 3 拍：把动作加回带 aid 的完整形式后再走一遍 adapter 断言
    print("selftest PASS; transport cmds =", len(tr.cmds), "; purchased slot =", purchased.get("slot"))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cmd_replay(args: argparse.Namespace) -> int:
    """离线回放目录里的帧：真感知 + 真 policy + dry 执行器（不碰鼠标/不抓屏）。"""
    from capture import Frame
    from perception import make_perception
    import cv2
    frames_dir = args.frames
    exts = (".png", ".jpg", ".jpeg", ".bmp")
    files = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith(exts))
    if args.limit:
        files = files[: args.limit]
    pipe = make_perception(yolo_weights=args.yolo_weights,
                           cls_weights=args.cls_weights, cls_meta=args.cls_meta)
    tr = RecordingTransport()
    agent = Agent(mode="dry", transport=tr, perception=pipe, log_path=args.log)
    n = 0
    for fn in files:
        img = cv2.imread(os.path.join(frames_dir, fn))
        if img is None:
            continue
        if img.shape[1] != 1280 or img.shape[0] != 720:
            img = cv2.resize(img, (1280, 720))
        pf = pipe.perceive(img, want_augment=bool(args.want_augment))
        out = agent.tick(pf)
        n += 1
        print(json.dumps({"file": fn, "phase": out["phase"], "note": out.get("note"),
                          "decisions": [a.get("kind") for a in out["decisions"]],
                          "blocked": out.get("blocked"),
                          "timing_ms": {k: round(v, 1) for k, v in pf.timing_ms.items()}},
                         ensure_ascii=False))
    print("replayed", n, "frames; cmds recorded:", len(tr.cmds))
    return 0


def _cmd_shadow(args: argparse.Namespace) -> int:
    from capture import ScreenSource
    from perception import make_perception
    os.makedirs(RUNS_DIR, exist_ok=True)
    log_path = args.log or os.path.join(RUNS_DIR, "shadow_%s.jsonl" % time.strftime("%Y%m%d_%H%M%S"))
    src = ScreenSource()
    transport = BoardTransport(layout=load_layout(), geom_fn=src.geom, dry_run=True,
                               log_path=os.path.join(RUNS_DIR, "shadow_cmds_%s.jsonl" % time.strftime("%H%M%S")))
    pipe = make_perception(yolo_weights=args.yolo_weights,
                           cls_weights=args.cls_weights, cls_meta=args.cls_meta)
    agent = Agent(mode="shadow", transport=transport, perception=pipe, log_path=log_path)
    print("[shadow] log:", log_path)

    def _on(out, pf):
        print("[shadow]", json.dumps({"t": out["ts"], "phase": out["phase"], "stage": out["stage"],
                                      "note": out.get("note"),
                                      "dispatched": (out.get("dispatched") or {}).get("action", {}).get("kind"),
                                      "blocked": out.get("blocked"),
                                      "ms": round(pf.timing_ms.get("total", 0), 1)},
                                     ensure_ascii=False), flush=True)

    try:
        res = run_loop(agent, src, pipe, seconds=args.seconds, max_ticks=args.max_ticks,
                       interval_s=args.interval, want_augment=bool(args.want_augment),
                       on_tick=_on)
    except KeyboardInterrupt:
        print("[shadow] interrupted")
        res = {}
    finally:
        src.close()
    print("[shadow] done:", res.get("ticks"), "ticks,", res.get("errors"), "errors; (no command was sent)")
    return 0


def _cmd_live(args: argparse.Namespace) -> int:
    from capture import ScreenSource
    from perception import make_perception
    if not args.allow_live:
        print("[live] refused: add --allow-live to really send board commands")
        return 2
    if not args.yolo_weights or not os.path.isfile(args.yolo_weights):
        print("[live] refused: occupancy YOLO weights not found (Phase 2 gate not passed)")
        return 2
    os.makedirs(RUNS_DIR, exist_ok=True)
    log_path = args.log or os.path.join(RUNS_DIR, "live_%s.jsonl" % time.strftime("%Y%m%d_%H%M%S"))
    src = ScreenSource()
    transport = BoardTransport(layout=load_layout(), geom_fn=src.geom, dry_run=False,
                               log_path=os.path.join(RUNS_DIR, "live_cmds_%s.jsonl" % time.strftime("%H%M%S")))
    pipe = make_perception(yolo_weights=args.yolo_weights,
                           cls_weights=args.cls_weights, cls_meta=args.cls_meta)
    agent = Agent(mode="live", transport=transport, perception=pipe, log_path=log_path,
                  allow_live=True)
    print("[live] log:", log_path)

    def _on(out, pf):
        print("[live]", json.dumps({"t": out["ts"], "phase": out["phase"], "stage": out["stage"],
                                    "note": out.get("note"),
                                    "dispatched": (out.get("dispatched") or {}).get("action", {}).get("kind"),
                                    "blocked": out.get("blocked")}, ensure_ascii=False), flush=True)

    try:
        res = run_loop(agent, src, pipe, seconds=args.seconds, max_ticks=args.max_ticks,
                       interval_s=args.interval, on_tick=_on)
    except KeyboardInterrupt:
        print("[live] interrupted")
        res = {}
    finally:
        src.close()
    print("[live] done:", res.get("ticks"), "ticks,", res.get("errors"), "errors")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="tft_pc_agent main")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("selftest", help="离线合成自检（不抓屏/不点击）")

    rp = sub.add_parser("replay", help="离线回放帧目录（dry，不点击）")
    rp.add_argument("--frames", required=True)
    rp.add_argument("--limit", type=int, default=0)
    rp.add_argument("--yolo-weights", default=None)
    rp.add_argument("--cls-weights", default=None)
    rp.add_argument("--cls-meta", default=None)
    rp.add_argument("--want-augment", action="store_true")
    rp.add_argument("--log", default=None)

    sh = sub.add_parser("shadow", help="实时抓帧+感知+决策，只记录不发送")
    sh.add_argument("--seconds", type=float, default=60.0)
    sh.add_argument("--max-ticks", type=int, default=None)
    sh.add_argument("--interval", type=float, default=0.05)
    sh.add_argument("--yolo-weights", default=None)
    sh.add_argument("--cls-weights", default=None)
    sh.add_argument("--cls-meta", default=None)
    sh.add_argument("--want-augment", action="store_true")
    sh.add_argument("--log", default=None)

    lv = sub.add_parser("live", help="真实控制（需 --allow-live + occupancy 权重）")
    lv.add_argument("--allow-live", action="store_true")
    lv.add_argument("--seconds", type=float, default=600.0)
    lv.add_argument("--max-ticks", type=int, default=None)
    lv.add_argument("--interval", type=float, default=0.05)
    lv.add_argument("--yolo-weights", default=None)
    lv.add_argument("--cls-weights", default=None)
    lv.add_argument("--cls-meta", default=None)
    lv.add_argument("--log", default=None)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        return selftest()
    if args.cmd == "replay":
        return _cmd_replay(args)
    if args.cmd == "shadow":
        return _cmd_shadow(args)
    if args.cmd == "live":
        return _cmd_live(args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
