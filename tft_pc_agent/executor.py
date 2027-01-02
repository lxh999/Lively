# -*- coding: utf-8 -*-
"""Agent B / Phase 2：动作执行器与回执核对。

唯一鼠标出口是 :class:`Transport` 协议；本模块**不实现任何真实 HID/网络/板端
FIFO/鼠标 IO**，生产环境由 Main 注入写驱动 FIFO 的 Transport（例如沿用
``tft_cmd_drv.txt``），离线测试一律使用 FakeTransport。

回执窗口与失败分类对应 PLAN §3.4：
- buy：商店格置灰/金币减少/新单位锚点；失败区分
  ``no_gold`` / ``bench_full`` / ``already_bought`` / ``click_missed``；
- drag：源消失、目标出现；
- equip：装备栏格消失（或目标装备数 +1）；
- orb：同位置 orb 消失（**满席不拦截捡球**，本类不存在 bench_full 门）；
- xp/roll：等级经验变化 / 商店组合变化；
- sell：源消失且金币增加。

重试策略：瞬时点击未达（click_missed / 传输异常 / 超时）最多重试 1 次；
确定性拒绝（没钱、满席、已被买走、保护拦截、专用道具误走普通装备流）不重试。
连续终态失败超过阈值后熔断，直到显式 ``reset_circuit`` 或冷却结束。
"""
from __future__ import annotations

import copy
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

from state_tracker import ACTION_KINDS, parse_slot, normalize_occ_grid

# 专用道具：只能走独立显式任务分支，禁止进入普通 equip 穿戴流程。
SPECIAL_ITEM_KINDS = frozenset({"remover", "recombinator", "duplicator"})

DEFAULT_WINDOW_S = 1.2          # PLAN §3.4：0.3~1.2s 窗口
DEFAULT_MAX_ATTEMPTS = 2        # 首次 + 最多 1 次重试
DEFAULT_FAIL_THRESHOLD = 5
DEFAULT_CIRCUIT_COOLDOWN_S = 30.0


class Transport(Protocol):
    """唯一真实下发通道。生产实现负责写板端 FIFO/网络；测试用 FakeTransport。"""

    def send(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        """发送一条动作命令，返回驱动侧即时 ACK（可能不含最终视觉结果）。"""
        ...


class ReceiptExecutor:
    def __init__(self,
                 transport: Transport,
                 *,
                 window_s: float = DEFAULT_WINDOW_S,
                 max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                 fail_threshold: int = DEFAULT_FAIL_THRESHOLD,
                 circuit_cooldown_s: float = DEFAULT_CIRCUIT_COOLDOWN_S,
                 clock: Optional[Callable[[], float]] = None,
                 epoch: Optional[int] = None):
        self.transport = transport
        self.window_s = float(window_s)
        self.max_attempts = max(1, int(max_attempts))
        self.fail_threshold = int(fail_threshold)
        self.circuit_cooldown_s = float(circuit_cooldown_s)
        self._clock = clock or time.monotonic
        self.epoch = epoch

        self._pre_frames: Dict[str, Dict[str, Any]] = {}
        self._pending: Dict[str, Dict[str, Any]] = {}
        self.history: List[Dict[str, Any]] = []
        self.consecutive_failures = 0
        self.circuit_open_until: Optional[float] = None
        self.circuit_open = False

    # -- 时钟/熔断 -----------------------------------------------------------

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def reset_circuit(self) -> None:
        self.circuit_open = False
        self.circuit_open_until = None
        self.consecutive_failures = 0

    def _now(self, now: Optional[float]) -> float:
        return float(now) if now is not None else self._clock()

    def _circuit_allows(self, now: float) -> bool:
        if not self.circuit_open:
            return True
        if self.circuit_open_until is not None and now >= self.circuit_open_until:
            # 冷却结束：放行一次半开探测。
            self.circuit_open = False
            self.circuit_open_until = None
            return True
        return False

    def _record_terminal_failure(self, now: float) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.fail_threshold:
            self.circuit_open = True
            self.circuit_open_until = now + self.circuit_cooldown_s

    def _record_success(self) -> None:
        self.consecutive_failures = 0
        self.circuit_open = False
        self.circuit_open_until = None

    # -- 提交 ---------------------------------------------------------------

    def submit(self,
               action: Dict[str, Any],
               pre_frame: Optional[Dict[str, Any]] = None,
               now: Optional[float] = None) -> Dict[str, Any]:
        """登记预动作并通过唯一 Transport 下发。

        返回本次提交的即时回执 dict；被保护规则拦截或纯内存清理时**不调用**
        transport.send。
        """
        ts = self._now(now)
        if not isinstance(action, dict):
            raise ValueError("action must be a dict")
        kind = action.get("kind")
        if kind not in ACTION_KINDS:
            raise ValueError(f"unknown action kind: {kind!r}")
        aid = action.get("aid") or uuid.uuid4().hex
        action["aid"] = aid
        if self.epoch is not None and int(action.get("epoch", 0)) < self.epoch:
            return self._terminal(aid, kind, "rejected", "stale_epoch", ts, attempts=0)

        # 熔断：连续失败超阈值后停止真实下发。
        if not self._circuit_allows(ts):
            return self._terminal(aid, kind, "rejected", "circuit_open", ts, attempts=0)

        # 纯内存清账：绝不产生鼠标命令。
        if kind == "sell" and (action.get("args") or {}).get("memory_only"):
            receipt = self._terminal(aid, kind, "memory_only", "memory_cleanup_no_mouse",
                                     ts, attempts=0)
            return receipt

        # 3★ 护盾：sell/drag 的被操作单位不得是 3★（显式 override 仅供 Main
        # 在已确认的特殊换阵规则下使用，默认关闭）。
        protect = self._check_star_protection(action, pre_frame)
        if protect is not None:
            return self._terminal(aid, kind, "rejected", protect, ts, attempts=0)

        # 专用道具不得进入普通 equip 流程。
        special = self._check_special_item(action)
        if special is not None:
            return self._terminal(aid, kind, "rejected", special, ts, attempts=0)

        # 满席不得拦截 orb：这里刻意不读取 bench_full / occupancy 做 orb 拒绝。
        cmd = {"type": "tft_action", "action": copy.deepcopy(action)}
        self._pre_frames[aid] = copy.deepcopy(pre_frame or {})
        record = {
            "aid": aid,
            "kind": kind,
            "action": copy.deepcopy(action),
            "status": "sent",
            "reason": None,
            "attempts": 1,
            "created_at": ts,
            "deadline": ts + self.window_s,
            "last_frame": None,
        }
        self._pending[aid] = record
        try:
            ack = self.transport.send(cmd)
        except Exception as e:  # 传输异常：可重试的瞬时失败
            record["status"] = "send_error"
            record["reason"] = f"transport_error:{type(e).__name__}"
            record["last_ack"] = {"error": str(e)}
            return {
                "aid": aid, "status": "retryable_error",
                "reason": record["reason"], "attempts": 1,
                "deadline": record["deadline"],
            }

        record["last_ack"] = ack if isinstance(ack, dict) else {"raw": ack}
        return {
            "aid": aid, "status": "sent", "reason": None,
            "attempts": 1, "deadline": record["deadline"], "ack": record["last_ack"],
        }

    def _check_star_protection(self,
                               action: Dict[str, Any],
                               pre_frame: Optional[Dict[str, Any]]) -> Optional[str]:
        if action.get("kind") not in ("sell", "drag"):
            return None
        if (action.get("args") or {}).get("allow_protected") or \
           (action.get("expect") or {}).get("explicit_override"):
            return None
        uid = self._acted_uid(action)
        star = self._star_of_uid(uid, pre_frame)
        if star is None:
            # Action 自身显式携带 star 时也保护（账本可能尚未同步）。
            star = (action.get("args") or {}).get("star") or \
                   (action.get("expect") or {}).get("star")
        if star is not None and int(star) >= 3:
            return "protected_3star"
        return None

    @staticmethod
    def _acted_uid(action: Dict[str, Any]) -> Optional[int]:
        args = action.get("args") or {}
        expect = action.get("expect") or {}
        uid = args.get("uid", expect.get("uid"))
        if uid is None:
            return None
        try:
            return int(uid)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _star_of_uid(uid: Optional[int], frame: Optional[Dict[str, Any]]) -> Optional[int]:
        if uid is None or not isinstance(frame, dict):
            return None
        units = frame.get("units")
        if isinstance(units, dict):
            u = units.get(str(uid), units.get(uid))
            if isinstance(u, dict):
                return u.get("star")
        if isinstance(units, list):
            for u in units:
                if isinstance(u, dict) and u.get("uid") == uid:
                    return u.get("star")
        return None

    @staticmethod
    def _check_special_item(action: Dict[str, Any]) -> Optional[str]:
        if action.get("kind") != "equip":
            return None
        args = action.get("args") or {}
        expect = action.get("expect") or {}
        kind = args.get("item_kind", expect.get("item_kind"))
        if kind in SPECIAL_ITEM_KINDS:
            dedicated = bool(args.get("dedicated") or expect.get("special_allowed"))
            if not dedicated:
                return "special_item_requires_dedicated_flow"
        return None

    # -- 轮询回执 ------------------------------------------------------------

    def poll(self,
             frame_state: Optional[Dict[str, Any]] = None,
             report: Optional[Dict[str, Any]] = None,
             now: Optional[float] = None) -> List[Dict[str, Any]]:
        """对所有在途动作做一次回执核对。

        ``frame_state`` 为当前帧的标准化状态（金币/商店/占用/装备/法球等）；
        ``report`` 可传入 ``StateTracker.verify_and_sync`` 的 ReconcileReport，
        其 confirmed/failed 会作为终态权威结果（例如空槽清账）。
        返回本次所有在途动作的最新回执（含仍 pending 的状态）。
        """
        ts = self._now(now)
        frame = frame_state if isinstance(frame_state, dict) else {}
        report = report if isinstance(report, dict) else {}
        confirmed_set = set(report.get("confirmed") or [])
        failed_set = set(report.get("failed") or [])

        outcomes: List[Dict[str, Any]] = []
        for aid, rec in list(self._pending.items()):
            if rec["status"] in ("confirmed", "failed", "abandoned", "rejected"):
                continue

            if aid in confirmed_set:
                self._finish(rec, "confirmed", "reconciled", ts, terminal=True)
                outcomes.append(self._receipt(rec, ts))
                continue
            if aid in failed_set:
                # 账本侧已终态失败（例如超时且重试耗尽），执行器不再自动重发。
                self._finish(rec, "failed", "reconcile_failed", ts, terminal=True)
                outcomes.append(self._receipt(rec, ts))
                continue

            status, reason = self._evaluate(rec, frame, ts)
            if status == "confirmed":
                self._finish(rec, "confirmed", reason, ts, terminal=True)
            elif status == "retry":
                self._retry(rec, ts, reason)
            elif status == "failed":
                # 瞬时失败（点击未达/超时/传输异常）且还有重试次数时重试一次；
                # 没钱/满席/已买走/装备未消耗等确定性失败不重试。
                transient = reason in ("click_missed", "timeout", "transport_error")
                if transient and rec["attempts"] < self.max_attempts:
                    self._retry(rec, ts, reason)
                else:
                    self._finish(rec, "failed", reason, ts, terminal=True)
            # pending：未到窗口或证据不足。
            outcomes.append(self._receipt(rec, ts))

        return outcomes

    def _receipt(self, rec: Dict[str, Any], now: float) -> Dict[str, Any]:
        return {
            "aid": rec["aid"],
            "kind": rec["kind"],
            "status": rec["status"],
            "reason": rec.get("reason"),
            "attempts": rec["attempts"],
            "elapsed_s": round(now - rec["created_at"], 4),
        }

    def _evaluate(self, rec: Dict[str, Any], frame: Dict[str, Any],
                  now: float) -> tuple[str, str]:
        """返回 (status, reason)。status ∈ confirmed/retry/failed/pending。"""
        if now < rec["deadline"]:
            # 窗口内允许提前确认；只有拿到明确的确定性拒绝才立即失败。
            immediate = self._immediate_reject(rec, frame)
            if immediate is not None:
                return "failed", immediate
        else:
            # 超时：先尝试用帧证据做最终判定，否则按超时分类。
            pass

        kind = rec["kind"]
        pre = self._pre_frames.get(rec["aid"], {})
        try:
            if kind == "buy":
                return self._eval_buy(rec, pre, frame, now)
            if kind == "sell":
                return self._eval_sell(rec, pre, frame, now)
            if kind == "drag":
                return self._eval_drag(rec, pre, frame, now)
            if kind == "equip":
                return self._eval_equip(rec, pre, frame, now)
            if kind == "orb":
                return self._eval_orb(rec, pre, frame, now)
            if kind == "xp":
                return self._eval_xp(rec, pre, frame, now)
            if kind == "roll":
                return self._eval_roll(rec, pre, frame, now)
            if kind in ("accept", "augment", "carousel"):
                return self._eval_flag_action(kind, frame, now, rec["deadline"])
        except Exception as e:  # 解析异常不应炸掉主循环；按可重试点击问题处理。
            return "retry", f"eval_error:{type(e).__name__}"
        return "pending", "awaiting_receipt"

    def _immediate_reject(self, rec: Dict[str, Any], frame: Dict[str, Any]) -> Optional[str]:
        """窗口内的确定性拒绝：金币不足/满席/已买走。"""
        if rec["kind"] != "buy":
            return None
        args = rec["action"].get("args") or {}
        cost = args.get("cost")
        gold = frame.get("gold")
        if cost is not None and gold is not None and float(gold) < float(cost):
            return "no_gold"
        if frame.get("bench_full") is True or self._bench_full(frame):
            # 注意：这里仅用于 buy 的“满席”分类；orb 不调用本方法。
            return "bench_full"
        return None

    # -- 各动作回执 ----------------------------------------------------------

    @staticmethod
    def _occ(frame: Dict[str, Any]) -> Dict[tuple, Dict[str, Any]]:
        if not isinstance(frame, dict):
            return {}
        if "occ_grid" in frame:
            occ, _ = normalize_occ_grid(frame["occ_grid"])
            return occ
        if "occ" in frame:
            occ, _ = normalize_occ_grid(frame["occ"])
            return occ
        if "board" in frame or "bench" in frame:
            occ, _ = normalize_occ_grid(frame)
            return occ
        return {}

    @staticmethod
    def _bench_count(frame: Dict[str, Any], occ: Optional[Dict[tuple, Any]] = None) -> int:
        occ = occ if occ is not None else ReceiptExecutor._occ(frame)
        return sum(1 for s in occ if s[0] == "bench")

    @classmethod
    def _bench_full(cls, frame: Dict[str, Any]) -> bool:
        if frame.get("bench_full") is True:
            return True
        return cls._bench_count(frame) >= 9

    def _eval_buy(self, rec: Dict[str, Any], pre: Dict[str, Any],
                  cur: Dict[str, Any], now: float) -> tuple[str, str]:
        action = rec["action"]
        args = action.get("args") or {}
        expect = action.get("expect") or {}
        cost = args.get("cost", expect.get("cost"))
        idx = args.get("shop_index", expect.get("shop_index"))
        target = parse_slot(args.get("bench_slot") or args.get("slot")
                            or expect.get("slot") or expect.get("bench_slot"))

        pre_occ = self._occ(pre)
        cur_occ = self._occ(cur)
        gold_pre = pre.get("gold", cur.get("gold_before"))
        gold_now = cur.get("gold")
        gold_down = False
        if gold_pre is not None and gold_now is not None:
            try:
                delta = float(gold_pre) - float(gold_now)
                gold_down = delta >= max(1.0, float(cost or 1) - 1.0) if cost is not None else delta > 0
            except (TypeError, ValueError):
                gold_down = False

        gray = self._shop_card_gray(cur, idx)
        anchor = False
        if target is not None:
            anchor = target in cur_occ and target not in pre_occ
        else:
            # 任意备战席新锚点。
            anchor = any(s[0] == "bench" and s in cur_occ and s not in pre_occ
                         for s in cur_occ)

        if anchor and (gold_down or gray):
            return "confirmed", "buy_anchor"
        if gold_down and gray:
            return "confirmed", "buy_gold_shop"

        if now < rec["deadline"]:
            return "pending", "awaiting_buy_receipt"

        # 超时后的失败原因分类（优先级：没钱 > 满席 > 已买走 > 点击未达）。
        if cost is not None and gold_now is not None and float(gold_now) < float(cost):
            return "failed", "no_gold"
        if self._bench_full(cur) and not anchor:
            return "failed", "bench_full"
        if gray and not gold_down and not anchor:
            return "failed", "already_bought"
        if cur.get("reject_reason"):
            return "failed", str(cur["reject_reason"])
        return "failed", "click_missed"

    @staticmethod
    def _shop_card_gray(frame: Dict[str, Any], idx: Any) -> bool:
        shop = frame.get("shop")
        if isinstance(shop, list) and idx is not None:
            try:
                card = shop[int(idx)]
            except (IndexError, TypeError, ValueError):
                card = None
            if isinstance(card, dict):
                return bool(card.get("sold") or card.get("gray")
                            or card.get("bought") or card.get("empty"))
        sold = frame.get("shop_sold")
        if isinstance(sold, list) and idx is not None:
            try:
                return bool(sold[int(idx)])
            except (IndexError, TypeError, ValueError):
                return False
        return False

    def _eval_sell(self, rec: Dict[str, Any], pre: Dict[str, Any],
                   cur: Dict[str, Any], now: float) -> tuple[str, str]:
        src = self._source_slot(rec)
        pre_occ, cur_occ = self._occ(pre), self._occ(cur)
        gone = src is None or src not in cur_occ
        gold_up = False
        if pre.get("gold") is not None and cur.get("gold") is not None:
            gold_up = float(cur["gold"]) > float(pre["gold"])
        if gone and (gold_up or cur.get("sell_confirmed")):
            return "confirmed", "sell_source_gone"
        if now < rec["deadline"]:
            return "pending", "awaiting_sell_receipt"
        if src is not None and src in cur_occ:
            return "failed", "click_missed"
        return "failed", "sell_no_gold_change" if not gold_up else "click_missed"

    def _eval_drag(self, rec: Dict[str, Any], pre: Dict[str, Any],
                   cur: Dict[str, Any], now: float) -> tuple[str, str]:
        src = self._source_slot(rec)
        dst = self._target_slot(rec)
        pre_occ, cur_occ = self._occ(pre), self._occ(cur)
        src_gone = src is None or src not in cur_occ
        # 目标格当前有锚点，且源格已空（目标原本就有单位的情形由上层 uid/合并逻辑
        # 与 StateTracker 对账处理；执行器回执只负责“源消失+目标存在”的视觉证据）。
        dst_appeared = dst is not None and dst in cur_occ
        # 目标格“出现单位”用当前占用判断；若源/目标是同一格则视为无效拖拽。
        if src is not None and dst is not None and src == dst:
            return "failed", "drag_same_slot"
        if dst_appeared and src_gone:
            return "confirmed", "drag_moved"
        if now < rec["deadline"]:
            return "pending", "awaiting_drag_receipt"
        if dst is not None and dst in cur_occ and src is not None and src in cur_occ:
            return "failed", "target_occupied"
        return "failed", "click_missed"

    def _eval_equip(self, rec: Dict[str, Any], pre: Dict[str, Any],
                    cur: Dict[str, Any], now: float) -> tuple[str, str]:
        args = rec["action"].get("args") or {}
        expect = rec["action"].get("expect") or {}
        e = args.get("item_slot", expect.get("item_slot", args.get("e")))
        uid = self._acted_uid(rec)
        item_gone = self._item_slot_empty(cur, e)
        count_up = self._hero_items_increased(pre, cur, uid)
        if item_gone or count_up:
            return "confirmed", "equip_consumed"
        if now < rec["deadline"]:
            return "pending", "awaiting_equip_receipt"
        return "failed", "click_missed"

    @staticmethod
    def _item_slot_empty(frame: Dict[str, Any], e: Any) -> bool:
        items = frame.get("items") or frame.get("item_bar")
        if e is None:
            return bool(frame.get("item_consumed"))
        if isinstance(items, dict):
            val = items.get(str(e), items.get(e))
            return not val
        if isinstance(items, list):
            try:
                return not items[int(e)]
            except IndexError:
                return True
        return bool(frame.get("item_consumed"))

    @staticmethod
    def _hero_items_increased(pre: Dict[str, Any], cur: Dict[str, Any],
                              uid: Optional[int]) -> bool:
        if uid is None:
            return False
        def count(frame: Dict[str, Any]) -> Optional[int]:
            by = frame.get("items_by_uid")
            if isinstance(by, dict):
                val = by.get(str(uid), by.get(uid))
                if isinstance(val, list):
                    return len(val)
            return None
        a, b = count(pre), count(cur)
        return a is not None and b is not None and b > a

    def _eval_orb(self, rec: Dict[str, Any], pre: Dict[str, Any],
                  cur: Dict[str, Any], now: float) -> tuple[str, str]:
        # 关键硬约束：即使 bench_full / occ==9 也允许捡球，绝不在这里拦截。
        exp = rec["action"].get("expect") or {}
        args = rec["action"].get("args") or {}
        cx = args.get("cx", exp.get("cx"))
        cy = args.get("cy", exp.get("cy"))
        radius = float(args.get("radius", exp.get("radius", 45.0)))

        if cur.get("orb_picked"):
            return "confirmed", "orb_picked_flag"
        before = cur.get("orbs_before", pre.get("orbs_remaining"))
        remaining = cur.get("orbs_remaining")
        if isinstance(before, int) and isinstance(remaining, int) and remaining < before:
            return "confirmed", "orb_count_decreased"

        cur_orbs = self._orbs(cur)
        if cx is not None and cy is not None:
            still_there = any(
                (ox - float(cx)) ** 2 + (oy - float(cy)) ** 2 <= radius ** 2
                for ox, oy, _ in cur_orbs
            )
            if not still_there:
                return "confirmed", "orb_anchor_gone"
        elif not cur_orbs:
            return "confirmed", "all_orbs_gone"

        if now < rec["deadline"]:
            return "pending", "awaiting_orb_receipt"
        return "failed", "click_missed"

    @staticmethod
    def _orbs(frame: Dict[str, Any]) -> List[tuple]:
        if not isinstance(frame, dict):
            return []
        if "orbs" in frame:
            raw = frame["orbs"]
        elif isinstance(frame.get("occ_grid"), dict):
            raw = frame["occ_grid"].get("orbs")
        else:
            raw = None
        out = []
        for o in raw or []:
            if isinstance(o, dict):
                out.append((o.get("cx", o.get("x")), o.get("cy", o.get("y")), o.get("score", 1)))
            elif isinstance(o, (list, tuple)) and len(o) >= 2:
                out.append((o[0], o[1], o[2] if len(o) > 2 else 1))
        return out

    def _eval_xp(self, rec: Dict[str, Any], pre: Dict[str, Any],
                cur: Dict[str, Any], now: float) -> tuple[str, str]:
        cost = (rec["action"].get("args") or {}).get("cost")
        gold_now = cur.get("gold")
        if cost is not None and gold_now is not None and float(gold_now) < float(cost):
            return "failed", "no_gold"
        if cur.get("level_up") or self._xp_increased(pre, cur):
            return "confirmed", "xp_increased"
        if now < rec["deadline"]:
            return "pending", "awaiting_xp_receipt"
        return "failed", "click_missed"

    @staticmethod
    def _xp_increased(pre: Dict[str, Any], cur: Dict[str, Any]) -> bool:
        if cur.get("level") is not None and pre.get("level") is not None:
            try:
                if int(cur["level"]) > int(pre["level"]):
                    return True
            except (TypeError, ValueError):
                pass
        if cur.get("xp") is not None and pre.get("xp") is not None:
            try:
                return float(cur["xp"]) > float(pre["xp"])
            except (TypeError, ValueError):
                return False
        return False

    def _eval_roll(self, rec: Dict[str, Any], pre: Dict[str, Any],
                   cur: Dict[str, Any], now: float) -> tuple[str, str]:
        cost = (rec["action"].get("args") or {}).get("cost")
        if cost is not None and cur.get("gold") is not None and \
                float(cur["gold"]) < float(cost):
            return "failed", "no_gold"
        if self._shop_changed(pre, cur):
            return "confirmed", "shop_combination_changed"
        if now < rec["deadline"]:
            return "pending", "awaiting_roll_receipt"
        return "failed", "shop_unchanged"

    @staticmethod
    def _shop_changed(pre: Dict[str, Any], cur: Dict[str, Any]) -> bool:
        fp_now = cur.get("shop_fingerprint") or cur.get("shop_hash")
        fp_before = pre.get("shop_fingerprint") or pre.get("shop_hash")
        if fp_now is not None and fp_before is not None:
            return fp_now != fp_before
        if cur.get("shop_changed") is True:
            return True
        a, b = pre.get("shop"), cur.get("shop")
        if isinstance(a, list) and isinstance(b, list):
            def names(shop):
                return tuple((c.get("name") if isinstance(c, dict) else c) for c in shop)
            return names(a) != names(b)
        return False

    @staticmethod
    def _eval_flag_action(kind: str, cur: Dict[str, Any], now: float,
                          deadline: float) -> tuple[str, str]:
        flag = {
            "accept": ("accepted", "accept_confirmed"),
            "augment": ("augment_chosen", "augment_confirmed"),
            "carousel": ("carousel_taken", "carousel_confirmed"),
        }[kind]
        if any(cur.get(k) for k in flag):
            return "confirmed", f"{kind}_flag"
        if now < deadline:
            return "pending", f"awaiting_{kind}_receipt"
        return "failed", "click_missed"

    # -- 槽位解析 ------------------------------------------------------------

    @staticmethod
    def _source_slot(rec: Dict[str, Any]):
        action = rec["action"]
        args, expect = action.get("args") or {}, action.get("expect") or {}
        raw = (args.get("from_slot") or args.get("src") or args.get("from")
               or expect.get("from_slot") or expect.get("src"))
        return parse_slot(raw)

    @staticmethod
    def _target_slot(rec: Dict[str, Any]):
        action = rec["action"]
        args, expect = action.get("args") or {}, action.get("expect") or {}
        raw = (args.get("to_slot") or args.get("dst") or args.get("target_slot")
               or args.get("slot") or expect.get("to_slot") or expect.get("slot"))
        return parse_slot(raw)

    # -- 状态迁移 ------------------------------------------------------------

    def _retry(self, rec: Dict[str, Any], now: float, reason: str) -> None:
        if rec["attempts"] >= self.max_attempts:
            self._finish(rec, "failed", reason, now, terminal=True)
            return
        rec["attempts"] += 1
        rec["status"] = "retrying"
        rec["reason"] = reason
        rec["deadline"] = now + self.window_s
        cmd = {"type": "tft_action_retry", "action": copy.deepcopy(rec["action"]),
               "attempt": rec["attempts"]}
        try:
            self.transport.send(cmd)
        except Exception as e:
            rec["reason"] = f"transport_error:{type(e).__name__}"
            # 传输异常仍消耗一次重试；若已到上限则终态失败。
            if rec["attempts"] >= self.max_attempts:
                self._finish(rec, "failed", rec["reason"], now, terminal=True)

    def _finish(self, rec: Dict[str, Any], status: str, reason: str,
                now: float, terminal: bool = False) -> None:
        rec["status"] = status
        rec["reason"] = reason
        rec["finished_at"] = now
        if terminal:
            if status == "confirmed":
                self._record_success()
            else:
                self._record_terminal_failure(now)
        self.history.append({
            "aid": rec["aid"], "kind": rec["kind"], "status": status,
            "reason": reason, "attempts": rec["attempts"], "at": now,
        })
        # 终态后移出 active 表；保留在 history 供离线审计。
        if status in ("confirmed", "failed", "abandoned", "rejected"):
            self._pending.pop(rec["aid"], None)

    def _terminal(self, aid: str, kind: str, status: str, reason: str,
                  now: float, attempts: int) -> Dict[str, Any]:
        self.history.append({
            "aid": aid, "kind": kind, "status": status,
            "reason": reason, "attempts": attempts, "at": now,
        })
        if status in ("failed", "rejected"):
            # 保护/熔断属于确定性拒绝，不计入“可重试点击失败”的熔断计数也合理；
            # 但熔断本身已由 submit 控制，这里不重复累加。
            pass
        return {"aid": aid, "status": status, "reason": reason,
                "attempts": attempts, "deadline": now}

    def pending_count(self) -> int:
        return len(self._pending)

    def pending_aids(self) -> List[str]:
        return list(self._pending.keys())
