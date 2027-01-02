# -*- coding: utf-8 -*-
"""Agent B / Phase 2：uid 单位账本 + 预测-回执-全量视觉对账。

契约来源：ARCH.md「核心数据契约」与 PLAN-2027-01-02 §3.2。

设计要点（与用户硬约束一一对应）：
- 同名多单位永远靠 ``uid`` 区分；分类器只负责名字，不负责身份。
- 视觉空槽 + 账本有记录：默认**直接删内存账本**，绝不产生卖牌鼠标动作；
  拖拽/卖出在途的槽位有短保护窗，避免把移动中途的空位误删。
- 分类器低于双门限时，新槽位只建立 ``name="unknown"`` 的 uid 占位；
  已确认的旧名字不会被单帧低置信结果覆盖。
- 3★ 与核心名单默认禁卖；``clean_plan`` 只可能产出两类动作：
  高置信非体系杂牌的真实卖出，或 ``memory_only=True`` 的纯内存清账。
- checkpoint 为显式 IO：同目录临时文件 + ``os.replace`` 原子替换；
  仅恢复与当前帧视觉占用对账通过、且 ``game_id`` 相同的记录。

本模块全部是纯本地逻辑，不启动任何进程/鼠标/网络；时间可注入，便于离线确定性回放。
"""
from __future__ import annotations

import copy
import json
import os
import re
import time
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 常量与未标定占位阈值（显式标注：不是标定事实）
# ---------------------------------------------------------------------------

ACTION_KINDS = (
    "buy", "roll", "xp", "sell", "drag", "equip", "orb",
    "accept", "augment", "carousel",
)

# 仅作离线开发期的**未标定**兜底门限。真实阈值必须由
# tools/calibrate_thresholds.py 在独立验证集上标定后，通过构造参数/meta 注入，
# 并在 checkpoint/报告中保留 calibrated 状态。
UNCALIBRATED_TAU_CONF = 0.86
UNCALIBRATED_TAU_MARGIN = 0.40

# 六护卫贾克斯体系的保守默认核心名单（Phase 2 开发期保护）。
# 正式核心名单/羁绊由 Main 的 policy 与官方 comp 数据决定，可在构造时覆盖。
DEFAULT_CORE_NAMES = frozenset({"贾克斯", "内瑟斯", "萨勒芬妮"})

UNKNOWN_NAME = "unknown"

# UnitRec 字段顺序（ARCH.md 契约，禁止改名）。
UNIT_FIELDS = (
    "uid", "name", "star", "cost", "items", "slot",
    "known", "conf", "last_seen",
)

# ---------------------------------------------------------------------------
# 槽位与通用归一化工具
# ---------------------------------------------------------------------------

Slot = Tuple[str, Any]  # ("bench", i) 或 ("board", (r, c))


def parse_slot(value: Any, kind_hint: Optional[str] = None) -> Optional[Slot]:
    """把各种槽位写法归一化为 ``("bench", i)`` / ``("board", (r,c))``。

    支持：
    - 原生 tuple/list：``("bench", 0)``、``("board", (1,3))``、``(1,3)``（棋盘）；
    - JSON 反序列化后的 list：``["bench", 0]``；
    - 字符串：``"bench:0"``、``"board:1,3"``、``"r1c3"``、``"1-3"``。
    无法解析返回 ``None``（调用方按异常输入处理，不猜槽位）。
    """
    if value is None:
        return None

    # 纯整数键：仅在调用方给出 kind_hint 时可确定是备战席（棋盘是 (r,c) 二元组）。
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if kind_hint == "bench":
            return ("bench", int(value))
        return None

    # 原生结构
    if isinstance(value, (tuple, list)):
        if len(value) == 2 and isinstance(value[0], str) and value[0] in ("bench", "board"):
            kind = value[0]
            rest = value[1]
            if kind == "bench":
                try:
                    return ("bench", int(rest))
                except (TypeError, ValueError):
                    return None
            if isinstance(rest, (tuple, list)) and len(rest) == 2:
                try:
                    return ("board", (int(rest[0]), int(rest[1])))
                except (TypeError, ValueError):
                    return None
        # 裸 (r, c)
        if len(value) == 2 and all(isinstance(x, (int, float)) for x in value):
            try:
                return ("board", (int(value[0]), int(value[1])))
            except (TypeError, ValueError):
                return None
        return None

    if isinstance(value, dict):
        kind = value.get("kind") or value.get("type") or kind_hint
        if kind == "bench":
            idx = value.get("i", value.get("index", value.get("slot")))
            try:
                return ("bench", int(idx))
            except (TypeError, ValueError):
                return None
        if kind == "board":
            r = value.get("r", value.get("row"))
            c = value.get("c", value.get("col"))
            if r is not None and c is not None:
                return ("board", (int(r), int(c)))
        return None

    if isinstance(value, str):
        s = value.strip().lower().replace(" ", "")
        m = re.match(r"^(bench|b)\s*[:\-_]?\s*(\d+)$", s)
        if m:
            return ("bench", int(m.group(2)))
        m = re.match(r"^(board|br)?\s*[:\-_]?\s*r?(\d+)\s*[,x\-]\s*c?(\d+)$", s)
        if m:
            return ("board", (int(m.group(2)), int(m.group(3))))
        m = re.match(r"^r(\d+)c(\d+)$", s)
        if m:
            return ("board", (int(m.group(1)), int(m.group(2))))
        # 纯数字按备战席索引处理（仅当 hint 允许）
        if kind_hint == "bench" and re.fullmatch(r"\d+", s):
            return ("bench", int(s))
    return None


def slot_to_json(slot: Slot) -> List[Any]:
    kind, pos = slot
    if kind == "bench":
        return ["bench", int(pos)]
    return ["board", [int(pos[0]), int(pos[1])]]


def slot_key(slot: Slot) -> str:
    kind, pos = slot
    if kind == "bench":
        return f"bench:{int(pos)}"
    return f"board:{int(pos[0])},{int(pos[1])}"


def normalize_occ_grid(occ_grid: Any) -> Tuple[Dict[Slot, Dict[str, Any]], List[Tuple[float, float, float]]]:
    """把 vision_yolo 的 ``occ_grid`` 或简化占用 dict 归一化。

    返回 ``(occupied, orbs)``：
    - ``occupied[slot] = det dict``（空槽不会出现在键中；显式 ``False`` 会被剔除）；
    - ``orbs = [(cx, cy, score), ...]``。
    """
    occupied: Dict[Slot, Dict[str, Any]] = {}
    orbs: List[Tuple[float, float, float]] = []

    if not occ_grid:
        return occupied, orbs

    raw_board: Any = None
    raw_bench: Any = None
    if isinstance(occ_grid, dict):
        if "board" in occ_grid or "bench" in occ_grid:
            raw_board = occ_grid.get("board") or {}
            raw_bench = occ_grid.get("bench") or {}
            orbs = list(occ_grid.get("orbs") or [])
            if "anvils" in occ_grid:
                # anvil 与 orb 同属掉落物，保留在 det 中；这里不并入 orbs。
                pass
        else:
            # 简化形式：{slot: True/det}
            for k, v in occ_grid.items():
                slot = parse_slot(k)
                if slot is None:
                    continue
                if v is False or (isinstance(v, dict) and v.get("occupied") is False):
                    continue
                det = v if isinstance(v, dict) else {"occupied": bool(v)}
                occupied[slot] = det
            return occupied, orbs
    else:
        return occupied, orbs

    for kind, raw in (("board", raw_board), ("bench", raw_bench)):
        if not isinstance(raw, dict):
            continue
        for k, v in raw.items():
            slot = parse_slot(k, kind)
            if slot is None:
                continue
            if v is False or (isinstance(v, dict) and v.get("occupied") is False):
                continue
            det = v if isinstance(v, dict) else {"occupied": bool(v)}
            occupied[slot] = det

    norm_orbs: List[Tuple[float, float, float]] = []
    for o in orbs:
        if isinstance(o, dict):
            cx = o.get("cx", o.get("x"))
            cy = o.get("cy", o.get("y"))
            score = o.get("score", 1.0)
        elif isinstance(o, (tuple, list)) and len(o) >= 2:
            cx, cy = o[0], o[1]
            score = o[2] if len(o) >= 3 else 1.0
        else:
            continue
        try:
            norm_orbs.append((float(cx), float(cy), float(score)))
        except (TypeError, ValueError):
            continue
    return occupied, norm_orbs


def normalize_cls_results(cls_results: Any) -> Dict[Slot, Dict[str, Any]]:
    """归一化分类结果。

    接受：
    - ``{slot: {"name","conf","margin","accepted"}}``；
    - ``{slot: (name, conf, margin)}``；
    - list[dict]，每个 dict 带 ``slot``/``name``/``conf``/``margin``。
    无法解析的条目跳过（不猜名字）。
    """
    out: Dict[Slot, Dict[str, Any]] = {}
    if not cls_results:
        return out

    items: Iterable[Tuple[Any, Any]]
    if isinstance(cls_results, dict):
        items = cls_results.items()
    else:
        items = ((row.get("slot"), row) for row in cls_results if isinstance(row, dict))

    for raw_key, val in items:
        slot = parse_slot(raw_key)
        if slot is None:
            continue
        info: Dict[str, Any]
        if isinstance(val, dict):
            info = dict(val)
        elif isinstance(val, (tuple, list)) and len(val) >= 2:
            name = val[0]
            conf = float(val[1]) if val[1] is not None else 0.0
            margin = float(val[2]) if len(val) > 2 and val[2] is not None else 0.0
            info = {"name": name, "conf": conf, "margin": margin}
        else:
            continue
        if "name" not in info and "pred" in info:
            info["name"] = info["pred"]
        out[slot] = info
    return out


def _det_star(det: Mapping[str, Any]) -> Optional[int]:
    if not isinstance(det, dict):
        return None
    star = det.get("star")
    if star is None:
        cls = str(det.get("cls") or det.get("class") or "")
        m = re.search(r"star\s*([123])", cls)
        if m:
            star = int(m.group(1))
    try:
        star = int(star)
    except (TypeError, ValueError):
        return None
    return star if star in (1, 2, 3) else None


def new_action(kind: str,
               args: Optional[Dict[str, Any]] = None,
               expect: Optional[Dict[str, Any]] = None,
               epoch: int = 0,
               aid: Optional[str] = None) -> Dict[str, Any]:
    """生成符合 ARCH 契约的 Action（aid 缺省随机 uuid）。"""
    if kind not in ACTION_KINDS:
        raise ValueError(f"unknown action kind: {kind!r}")
    return {
        "aid": aid or uuid.uuid4().hex,
        "kind": kind,
        "args": dict(args or {}),
        "expect": dict(expect or {}),
        "epoch": int(epoch),
    }


# ---------------------------------------------------------------------------
# PendingAction
# ---------------------------------------------------------------------------

def _pending_from_action(action: Mapping[str, Any],
                         uid: Optional[int],
                         slot: Optional[Slot],
                         now: float,
                         timeout_s: float,
                         expected: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "aid": action.get("aid"),
        "kind": action["kind"],
        "epoch": int(action.get("epoch", 0)),
        "action": copy.deepcopy(dict(action)),
        "uid": uid,
        "slot": slot,
        "expected": copy.deepcopy(expected),
        "status": "pending",  # pending | retrying | confirmed | failed | rolled_back
        "attempts": 0,
        "reason": None,
        "created_at": now,
        "deadline": now + timeout_s,
        "confirmed_at": None,
    }


# ---------------------------------------------------------------------------
# StateTracker
# ---------------------------------------------------------------------------

class StateTracker:
    """uid 账本、预测回执、全量对账、合并/保护/裁剪与原子 checkpoint。"""

    def __init__(self,
                 game_id: str = "default",
                 comp_key: Optional[str] = None,
                 core_names: Optional[Iterable[str]] = None,
                 *,
                 sell_min_conf: float = 0.90,
                 sell_max_star: int = 1,
                 empty_grace_s: float = 0.0,
                 timeout_s: float = 1.2,
                 max_attempts: int = 2,
                 tau_conf: float = UNCALIBRATED_TAU_CONF,
                 tau_margin: float = UNCALIBRATED_TAU_MARGIN,
                 epoch: int = 0,
                 now: Optional[float] = None):
        self.game_id = str(game_id)
        self.comp_key = comp_key
        self.core_names = set(core_names) if core_names is not None else set(DEFAULT_CORE_NAMES)

        # 真实卖出的保守门限（非双门限分类阈值；未做标定，仅用于 Phase 2 安全默认）。
        self.sell_min_conf = float(sell_min_conf)
        # 默认只卖 1★ 杂牌；2★ 及以上非体系仅在显式安全换阵规则下放行。
        self.sell_max_star = int(sell_max_star)
        self.empty_grace_s = float(empty_grace_s)
        self.timeout_s = float(timeout_s)
        # 总尝试次数（首次 + 重试）。1 表示首次超时即终态失败。
        self.max_attempts = max(1, int(max_attempts))

        # 未标定的分类双门限兜底；真实值由 vision_cls/标定脚本注入。
        self.tau_conf = float(tau_conf)
        self.tau_margin = float(tau_margin)
        self.thresholds_calibrated = False

        self.epoch = int(epoch)
        self._clock = now

        self.units: Dict[int, Dict[str, Any]] = {}
        self._uid_seq = 0
        self.pending: Dict[str, Dict[str, Any]] = {}
        self.finished: Dict[str, Dict[str, Any]] = {}

        # 视觉缺失但被显式标记死亡/残影的 uid；clean_plan 只产出内存清账。
        self.dead_uids: set[int] = set()
        # 最近一次经济/HUD 提示（由 frame_state 同步）。
        self.gold_hint: Optional[int] = None
        self.level_hint: Optional[int] = None
        self.xp_hint: Optional[float] = None
        self.stage_hint: Optional[str] = None

        # 仅用于离线诊断，不进入 checkpoint 契约字段。
        self.identity_conflicts = 0
        self.removal_reasons: Dict[int, str] = {}

    # -- 时钟 ----------------------------------------------------------------

    def now(self, now: Optional[float] = None) -> float:
        if now is not None:
            return float(now)
        if self._clock is not None:
            return float(self._clock)
        return time.time()

    def set_clock(self, now: float) -> None:
        self._clock = float(now)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    # -- 基础查询 ------------------------------------------------------------

    def _next_uid(self) -> int:
        # 直接注入/恢复的账本可能未推进序号；同时考虑在途买入预测的 uid，
        # 保证单调且不与任何现有/预测单位撞号。
        max_existing = max(self.units.keys(), default=0)
        max_pending = 0
        for p in self.pending.values():
            uid = p.get("uid")
            if isinstance(uid, int):
                max_pending = max(max_pending, uid)
        self._uid_seq = max(self._uid_seq, max_existing, max_pending) + 1
        return self._uid_seq

    def unit_at(self, slot: Slot) -> Optional[Dict[str, Any]]:
        for u in self.units.values():
            if u["slot"] == slot:
                return u
        return None

    def bench_units(self) -> List[Dict[str, Any]]:
        return [u for u in self.units.values() if u["slot"][0] == "bench"]

    def board_units(self) -> List[Dict[str, Any]]:
        return [u for u in self.units.values() if u["slot"][0] == "board"]

    def _units_from_pre_state(self, pre_state: Any) -> Dict[int, Dict[str, Any]]:
        if isinstance(pre_state, StateTracker):
            return pre_state.units
        if isinstance(pre_state, dict):
            if isinstance(pre_state.get("units"), dict):
                return {int(k): copy.deepcopy(v) for k, v in pre_state["units"].items()}
            if isinstance(pre_state.get("units"), list):
                out = {}
                for u in pre_state["units"]:
                    uid = int(u["uid"])
                    out[uid] = copy.deepcopy(u)
                return out
        return self.units

    def _find_free_bench(self, units: Mapping[int, Dict[str, Any]]) -> Optional[int]:
        used = {u["slot"][1] for u in units.values() if u["slot"][0] == "bench"}
        reserved = {p["slot"][1] for p in self.pending.values()
                    if p["kind"] == "buy" and p.get("slot") and p["status"] in ("pending", "retrying")}
        for i in range(9):
            if i not in used and i not in reserved:
                return i
        return None

    def _resolve_uid(self, action: Mapping[str, Any],
                     units: Mapping[int, Dict[str, Any]],
                     *, require_slot: Optional[Slot] = None) -> Optional[int]:
        args = action.get("args") or {}
        expect = action.get("expect") or {}
        uid = args.get("uid", expect.get("uid"))
        if uid is not None:
            return int(uid)
        src = self._source_slot(action)
        if src is not None:
            for u in units.values():
                if u["slot"] == src:
                    return int(u["uid"])
        if require_slot is not None:
            for u in units.values():
                if u["slot"] == require_slot:
                    return int(u["uid"])
        return None

    @staticmethod
    def _source_slot(action: Mapping[str, Any]) -> Optional[Slot]:
        args = action.get("args") or {}
        expect = action.get("expect") or {}
        raw = (args.get("from_slot") or args.get("src") or args.get("from")
               or expect.get("from_slot") or expect.get("src"))
        return parse_slot(raw)

    @staticmethod
    def _target_slot(action: Mapping[str, Any]) -> Optional[Slot]:
        args = action.get("args") or {}
        expect = action.get("expect") or {}
        raw = (args.get("to_slot") or args.get("dst") or args.get("target_slot")
               or args.get("slot") or expect.get("to_slot") or expect.get("slot"))
        return parse_slot(raw)

    # -- 意图登记 ------------------------------------------------------------

    def apply_action_intent(self,
                           action: Dict[str, Any],
                           pre_state: Any = None,
                           now: Optional[float] = None) -> Dict[str, Any]:
        """动作下发前预测并登记 PendingAction。

        买入：预测 uid 与目标备战席；拖拽：预测 uid 移动；卖出：预测槽位消失。
        预测单位在确认前**不进入** ``units`` 主账本（失败/超时可干净回滚）。
        """
        if not isinstance(action, dict):
            raise ValueError("action must be a dict")
        kind = action.get("kind")
        if kind not in ACTION_KINDS:
            raise ValueError(f"unknown action kind: {kind!r}")

        ts = self.now(now)
        aid = action.get("aid") or uuid.uuid4().hex
        action["aid"] = aid
        # 过期 epoch 不产生新的预测（Main 负责作废；这里显式拒绝，避免旧动作污染）。
        if self.epoch and int(action.get("epoch", 0)) < self.epoch:
            return {
                "aid": aid, "kind": kind, "epoch": int(action.get("epoch", 0)),
                "status": "rejected", "reason": "stale_epoch", "attempts": 0,
                "created_at": ts, "deadline": ts + self.timeout_s,
                "expected": {}, "uid": None, "slot": None, "action": copy.deepcopy(action),
            }

        # 同一 aid 重试：保留原预测，重置尝试窗口（executor 也可显式调用 begin_attempt）。
        old = self.pending.get(aid)
        if old is not None and old["status"] in ("pending", "retrying"):
            old["attempts"] += 1
            old["deadline"] = ts + self.timeout_s
            old["created_at"] = ts
            old["action"] = copy.deepcopy(action)
            return old

        units = self._units_from_pre_state(pre_state)
        args = action.get("args") or {}
        expect = action.get("expect") or {}
        expected: Dict[str, Any] = {
            "before_gold": args.get("gold_before", expect.get("gold_before")),
            "before_level": args.get("level_before", expect.get("level_before")),
            "before_xp": args.get("xp_before", expect.get("xp_before")),
            "before_shop": args.get("shop_fingerprint", expect.get("shop_fingerprint")),
        }
        uid: Optional[int] = None
        slot: Optional[Slot] = None

        if kind == "buy":
            slot = self._target_slot(action)
            if slot is None or slot[0] != "bench":
                slot = ("bench", self._find_free_bench(units) if self._find_free_bench(units) is not None else -1)
            if slot[1] < 0:
                # 满席且没有显式目标：不预占，等视觉/回执决定；仍登记以便失败分类。
                slot = None
            name = args.get("name", expect.get("name"))
            uid = args.get("uid", expect.get("uid"))
            uid = int(uid) if uid is not None else self._next_uid()
            star = int(args.get("star", expect.get("star", 1)))
            cost = int(args.get("cost", expect.get("cost", 0)) or 0)
            expected.update({
                "uid": uid,
                "slot": slot,
                "shop_index": args.get("shop_index", expect.get("shop_index")),
                "cost": cost,
                "name": name,
                "star": star,
                "merge": bool(args.get("merge", expect.get("merge", False))),
                "consumed_uids": list(args.get("consumed_uids") or expect.get("consumed_uids") or []),
            })
            if slot is not None:
                expected["predicted_unit"] = {
                    "uid": uid,
                    "name": name if name else UNKNOWN_NAME,
                    "star": star,
                    "cost": cost,
                    "items": list(args.get("items") or []),
                    "slot": slot_to_json(slot),
                    "known": bool(name),
                    "conf": float(args.get("conf", 0.0) or 0.0),
                    "last_seen": ts,
                }

        elif kind == "drag":
            src = self._source_slot(action)
            dst = self._target_slot(action)
            if src is None or dst is None:
                raise ValueError("drag requires resolvable from_slot and to_slot")
            uid = self._resolve_uid(action, units, require_slot=src)
            expected.update({
                "uid": uid, "from": src, "to": dst,
                "merge": bool(args.get("merge", expect.get("merge", False))),
                "consumed_uids": [int(x) for x in (args.get("consumed_uids")
                                                   or expect.get("consumed_uids") or [])],
                "target_star": int(args.get("target_star", expect.get("target_star", 0)) or 0),
            })
            slot = dst

        elif kind == "sell":
            src = self._source_slot(action)
            uid = self._resolve_uid(action, units, require_slot=src)
            if src is None and uid is not None:
                u = units.get(uid)
                src = u["slot"] if u else None
            expected.update({
                "uid": uid, "slot": src,
                "memory_only": bool(args.get("memory_only", expect.get("memory_only", False))),
            })
            slot = src

        elif kind == "equip":
            uid = self._resolve_uid(action, units)
            item_slot = args.get("item_slot", expect.get("item_slot", args.get("e")))
            expected.update({
                "uid": uid,
                "item_slot": int(item_slot) if item_slot is not None else None,
                "item_id": args.get("item_id", expect.get("item_id")),
                "item_kind": args.get("item_kind", expect.get("item_kind")),
            })

        elif kind == "orb":
            cx = args.get("cx", expect.get("cx"))
            cy = args.get("cy", expect.get("cy"))
            expected.update({"cx": cx, "cy": cy,
                             "radius": float(args.get("radius", expect.get("radius", 45.0)))})

        elif kind in ("xp", "roll"):
            expected.update({
                "cost": args.get("cost", expect.get("cost")),
                "fingerprint": args.get("shop_fingerprint", expect.get("shop_fingerprint")),
            })

        else:  # accept / augment / carousel 等
            expected.update(dict(expect))

        pending = _pending_from_action(action, uid, slot, ts, self.timeout_s, expected)
        self.pending[aid] = pending
        return pending

    def begin_attempt(self, aid: str, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """执行器决定重试时显式调用：次数 +1 并刷新窗口。"""
        p = self.pending.get(aid)
        if p is None:
            return None
        ts = self.now(now)
        p["attempts"] += 1
        p["status"] = "retrying"
        p["deadline"] = ts + self.timeout_s
        return p

    # -- 显式确认/失败（执行器回执或主状态机可调用） --------------------------

    def confirm_action(self, aid: str, now: Optional[float] = None,
                       actual_slot: Optional[Slot] = None) -> bool:
        p = self.pending.get(aid)
        if p is None or p["status"] in ("confirmed", "failed", "rolled_back"):
            return False
        self._commit_confirmed(p, self.now(now), actual_slot)
        return True

    def fail_action(self, aid: str, reason: str = "failed",
                    now: Optional[float] = None) -> bool:
        p = self.pending.get(aid)
        if p is None or p["status"] in ("confirmed", "failed", "rolled_back"):
            return False
        self._rollback(p, reason, self.now(now))
        return True

    def mark_dead(self, uid: int) -> None:
        """标记经战斗结算/外部证据确认死亡的单位；clean_plan 可出纯内存动作。"""
        self.dead_uids.add(int(uid))

    # -- 主对账 --------------------------------------------------------------

    def verify_and_sync(self,
                        frame_state: Any = None,
                        cls_results: Any = None,
                        occ_grid: Any = None,
                        now: Optional[float] = None) -> Dict[str, Any]:
        """全量视觉对账，返回 :class:`ReconcileReport` 兼容 dict。

        frame_state 可选：``{"gold","level","xp","shop","shop_fingerprint",
        "items_by_uid","orbs_remaining","accepted",...}``。
        """
        ts = self.now(now)
        report: Dict[str, List[Any]] = {
            "confirmed": [],
            "failed": [],
            "removed_slots": [],
            "added_units": [],
            "moved": [],
        }

        occupied, orbs = normalize_occ_grid(occ_grid)
        cls_map = normalize_cls_results(cls_results)
        self._sync_economy(frame_state)

        # 1) 已在视野中的单位刷新 last_seen / 星级 / 未知占位名字。
        for slot, det in occupied.items():
            u = self.unit_at(slot)
            if u is not None:
                u["last_seen"] = ts
                star = _det_star(det)
                if star is not None and star != u["star"] and star >= u["star"]:
                    u["star"] = star
                self._apply_cls_to_existing(u, cls_map.get(slot), ts)

        # 2) 在途 PendingAction：能由当前视觉/经济确认的先确认。
        for aid, p in list(self.pending.items()):
            if p["status"] not in ("pending", "retrying"):
                continue
            if self._try_confirm_pending(p, occupied, orbs, cls_map, frame_state, ts):
                report["confirmed"].append(aid)
                if p["kind"] == "buy":
                    uid = p.get("uid") or (p.get("expected") or {}).get("uid")
                    if uid is not None:
                        report["added_units"].append(int(uid))
                if p["kind"] == "drag":
                    exp = p.get("expected") or {}
                    report["moved"].append({
                        "uid": exp.get("uid"),
                        "from": exp.get("from"),
                        "to": exp.get("to"),
                        "confirmed_by": "pending_intent",
                    })

        # 3) 移动检测：旧槽空、出现新的同名/同星锚点；同名多单位不猜身份，
        #    有唯一候选才更新格位（uid 由 pending drag 显式指定时优先）。
        self._detect_generic_moves(occupied, cls_map, ts, report)

        # 4) 空槽清账：视觉空 + 账本有 + 无在途保护 + 超过可选 grace。
        self._clean_empty_slots(occupied, ts, report)

        # 5) 新槽位建 uid 占位（pending 目标除外，避免与买入提交重复）。
        reserved_targets = {
            p.get("slot") for p in self.pending.values()
            if p["status"] in ("pending", "retrying") and p.get("slot") is not None
        }
        for slot, det in occupied.items():
            if self.unit_at(slot) is not None or slot in reserved_targets:
                continue
            # 若该槽已被“移动检测”认领，也不重复建账。
            if any(m.get("to") == slot for m in report["moved"]):
                continue
            cls_info = cls_map.get(slot)
            accepted_name, accepted = self._gate_cls(cls_info)
            star = _det_star(det) or 1
            uid = self._next_uid()
            self.units[uid] = {
                "uid": uid,
                "name": accepted_name if accepted == "ok" else UNKNOWN_NAME,
                "star": star,
                "cost": 0,
                "items": [],
                "slot": slot,
                "known": accepted == "ok",
                "conf": float((cls_info or {}).get("conf", 0.0) or 0.0),
                "last_seen": ts,
            }
            report["added_units"].append(uid)

        # 6) 超时终态：回滚预测并写 failed（首次超时且仍有重试次数时只重置窗口）。
        for aid, p in list(self.pending.items()):
            if p["status"] not in ("pending", "retrying"):
                continue
            if ts < p["deadline"]:
                continue
            if p["attempts"] + 1 >= self.max_attempts:
                reason = p.get("reason") or "timeout"
                self._rollback(p, reason, ts)
                report["failed"].append(aid)
            else:
                p["attempts"] += 1
                p["status"] = "retrying"
                p["deadline"] = ts + self.timeout_s

        # 7) 清掉已终态的 active 引用（保留 finished 历史）。
        for aid in list(self.pending.keys()):
            if self.pending[aid]["status"] in ("confirmed", "failed", "rolled_back"):
                self.finished[aid] = self.pending.pop(aid)

        return report

    # -- 分类门限 ------------------------------------------------------------

    def _gate_cls(self, info: Optional[Mapping[str, Any]]) -> Tuple[str, str]:
        """返回 ``(accepted_name, reason)``；reason 为 ok/low_conf/low_margin。"""
        if not info:
            return UNKNOWN_NAME, "low_conf"
        name = info.get("name") or info.get("pred") or UNKNOWN_NAME
        conf = float(info.get("conf", 0.0) or 0.0)
        margin = float(info.get("margin", 0.0) or 0.0)
        explicit_accepted = info.get("accepted")
        if explicit_accepted is False or info.get("reason") not in (None, "ok"):
            return UNKNOWN_NAME, str(info.get("reason") or "low_conf")
        if name in (UNKNOWN_NAME, "", "background", "unknown"):
            return UNKNOWN_NAME, "low_conf"
        if explicit_accepted is True:
            return str(name), "ok"
        if conf < self.tau_conf:
            return UNKNOWN_NAME, "low_conf"
        if margin < self.tau_margin:
            return UNKNOWN_NAME, "low_margin"
        return str(name), "ok"

    def _apply_cls_to_existing(self, u: Dict[str, Any],
                              info: Optional[Mapping[str, Any]],
                              now: float) -> None:
        if not info:
            return
        accepted_name, reason = self._gate_cls(info)
        conf = float(info.get("conf", 0.0) or 0.0)
        if accepted_name == "ok":
            if not u["known"]:
                # 买入时只拿到 unknown 占位；双门限通过后补全身份。
                u["name"] = accepted_name
                u["known"] = True
                u["conf"] = conf
            elif u["name"] == accepted_name:
                u["conf"] = max(float(u.get("conf") or 0.0), conf)
            else:
                # 高置信但与既有身份冲突：不硬覆盖，降级为 unknown 占位等待复核。
                # 星级/装备/格位/uid 保留，避免把一次误识别变成卖牌或错装。
                self.identity_conflicts += 1
                u["known"] = False
                u["name"] = UNKNOWN_NAME
                u["conf"] = 0.0
        # 低置信/低 margin：保持原 uid 与名字（若原本已确认），绝不硬猜。
        u["last_seen"] = now

    # -- Pending 视觉确认 ----------------------------------------------------

    def _try_confirm_pending(self,
                             p: Dict[str, Any],
                             occupied: Dict[Slot, Dict[str, Any]],
                             orbs: List[Tuple[float, float, float]],
                             cls_map: Dict[Slot, Dict[str, Any]],
                             frame_state: Any,
                             now: float) -> bool:
        kind = p["kind"]
        exp = p["expected"]
        action = p.get("action") or {}
        args = action.get("args") or {}

        if kind == "buy":
            target = exp.get("slot")
            anchor = target is not None and target in occupied
            if not anchor and target is None:
                # 未预测具体槽位时，接受任意“新出现”的备战席锚点（由调用方保证不抢老格）。
                anchor = any(s[0] == "bench" for s in occupied)
            gold_ok = self._gold_decreased(frame_state, exp.get("cost"))
            shop_ok = self._shop_bought(frame_state, args, exp)
            if anchor and (gold_ok or shop_ok or exp.get("name") is None):
                actual = target if anchor else self._new_bench_slot(occupied)
                self._commit_confirmed(p, now, actual)
                return True
            # 金币明确不足且金币未变化：不等待超时，由 executor 区分 no_gold；
            # tracker 仍保留 pending 到窗口结束（可能是采样延迟），不提前误删。
            return False

        if kind == "sell":
            slot = exp.get("slot")
            if slot is not None and slot not in occupied:
                self._commit_confirmed(p, now)
                return True
            return False

        if kind == "drag":
            dst = exp.get("to")
            src = exp.get("from")
            dst_ok = dst is not None and dst in occupied
            src_gone = src is None or src not in occupied
            # 合并：目标升星且消耗格清空。
            if exp.get("merge"):
                consumed = exp.get("consumed_uids") or []
                consumed_gone = all(
                    self._slot_of_uid(uid) is None or
                    self._slot_of_uid(uid) not in occupied
                    for uid in consumed
                )
                star = exp.get("target_star") or 2
                det = occupied.get(dst) if dst else None
                star_ok = (not det) or (_det_star(det) in (None, star))
                if dst_ok and consumed_gone and star_ok:
                    self._commit_confirmed(p, now, dst)
                    return True
                return False
            if dst_ok and src_gone:
                self._commit_confirmed(p, now, dst)
                return True
            # 源仍在、目标也在：可能是落点偏移；不自动移动，等待超时重试/放弃。
            return False

        if kind == "equip":
            item_slot = exp.get("item_slot")
            uid = exp.get("uid")
            item_gone = self._item_slot_gone(frame_state, item_slot)
            hero_items = self._hero_item_count(frame_state, uid)
            if item_gone or (hero_items is not None and hero_items > 0):
                self._commit_confirmed(p, now)
                return True
            return False

        if kind == "orb":
            if self._orb_gone(exp, orbs, frame_state):
                self._commit_confirmed(p, now)
                return True
            return False

        if kind == "xp":
            if self._xp_changed(frame_state, exp):
                self._commit_confirmed(p, now)
                return True
            return False

        if kind == "roll":
            if self._shop_changed(frame_state, exp):
                self._commit_confirmed(p, now)
                return True
            return False

        if kind in ("accept", "augment", "carousel"):
            flag = {
                "accept": ("accepted", "accept_ok"),
                "augment": ("augment_chosen", "augment_ok"),
                "carousel": ("carousel_taken", "carousel_ok"),
            }[kind]
            if isinstance(frame_state, dict) and any(frame_state.get(k) for k in flag):
                self._commit_confirmed(p, now)
                return True
        return False

    def _slot_of_uid(self, uid: Optional[int]) -> Optional[Slot]:
        if uid is None:
            return None
        u = self.units.get(int(uid))
        return u["slot"] if u else None

    def _new_bench_slot(self, occupied: Dict[Slot, Dict[str, Any]]) -> Optional[Slot]:
        for i in range(9):
            s = ("bench", i)
            if s in occupied:
                # 仅当该槽当前没有已确认账本单位才算“新锚点”。
                if self.unit_at(s) is None:
                    return s
        return None

    @staticmethod
    def _gold_decreased(frame_state: Any, cost: Any) -> bool:
        if not isinstance(frame_state, dict):
            return False
        cur = frame_state.get("gold")
        pre = frame_state.get("gold_before")
        if cur is None or pre is None:
            return False
        try:
            delta = float(pre) - float(cur)
        except (TypeError, ValueError):
            return False
        if cost is None:
            return delta > 0
        try:
            return delta + 1e-6 >= float(cost) - 1.0
        except (TypeError, ValueError):
            return delta > 0

    @staticmethod
    def _shop_bought(frame_state: Any, args: Mapping[str, Any], exp: Mapping[str, Any]) -> bool:
        if not isinstance(frame_state, dict):
            return False
        idx = args.get("shop_index", exp.get("shop_index"))
        shop = frame_state.get("shop")
        if isinstance(shop, list) and idx is not None:
            try:
                card = shop[int(idx)]
            except (IndexError, TypeError, ValueError):
                card = None
            if isinstance(card, dict):
                if card.get("sold") or card.get("gray") or card.get("bought") or card.get("empty"):
                    return True
        sold = frame_state.get("shop_sold")
        if isinstance(sold, list) and idx is not None:
            try:
                if bool(sold[int(idx)]):
                    return True
            except (IndexError, TypeError, ValueError):
                pass
        if frame_state.get("shop_changed") and frame_state.get("gold_decreased"):
            return True
        return False

    @staticmethod
    def _item_slot_gone(frame_state: Any, item_slot: Optional[int]) -> bool:
        if not isinstance(frame_state, dict) or item_slot is None:
            return False
        items = frame_state.get("items") or frame_state.get("item_bar")
        if isinstance(items, dict):
            # {e: item_id}；空值/缺键都表示该格无装备。
            return not items.get(str(item_slot), items.get(item_slot))
        if isinstance(items, list):
            try:
                return not items[int(item_slot)]
            except IndexError:
                return True
        return bool(frame_state.get("item_consumed"))

    @staticmethod
    def _hero_item_count(frame_state: Any, uid: Optional[int]) -> Optional[int]:
        if not isinstance(frame_state, dict) or uid is None:
            return None
        by_uid = frame_state.get("items_by_uid")
        if isinstance(by_uid, dict):
            val = by_uid.get(str(uid), by_uid.get(uid))
            if isinstance(val, list):
                return len(val)
        return None

    @staticmethod
    def _orb_gone(exp: Mapping[str, Any],
                  orbs: List[Tuple[float, float, float]],
                  frame_state: Any) -> bool:
        if isinstance(frame_state, dict):
            remaining = frame_state.get("orbs_remaining")
            before = frame_state.get("orbs_before")
            if isinstance(remaining, int) and isinstance(before, int) and remaining < before:
                return True
            if frame_state.get("orb_picked"):
                return True
        cx, cy, radius = exp.get("cx"), exp.get("cy"), exp.get("radius", 45.0)
        if cx is None or cy is None:
            # 无坐标时，只要全图 orb 数减少即认为成功（由调用方提供 before）。
            return bool(isinstance(frame_state, dict) and frame_state.get("orb_count_decreased"))
        for ox, oy, _ in orbs:
            if (ox - float(cx)) ** 2 + (oy - float(cy)) ** 2 <= float(radius) ** 2:
                return False
        return True

    @staticmethod
    def _xp_changed(frame_state: Any, exp: Mapping[str, Any]) -> bool:
        if not isinstance(frame_state, dict):
            return False
        if frame_state.get("level_up"):
            return True
        cur_xp = frame_state.get("xp")
        pre_xp = exp.get("before_xp")
        if cur_xp is not None and pre_xp is not None:
            try:
                if float(cur_xp) > float(pre_xp):
                    return True
            except (TypeError, ValueError):
                pass
        cur_level = frame_state.get("level")
        pre_level = exp.get("before_level")
        if cur_level is not None and pre_level is not None:
            try:
                return int(cur_level) > int(pre_level)
            except (TypeError, ValueError):
                pass
        return False

    @staticmethod
    def _shop_changed(frame_state: Any, exp: Mapping[str, Any]) -> bool:
        if not isinstance(frame_state, dict):
            return False
        fp = frame_state.get("shop_fingerprint") or frame_state.get("shop_hash")
        before = exp.get("before_shop") or exp.get("fingerprint")
        if fp is not None and before is not None:
            return fp != before
        if frame_state.get("shop_changed"):
            return True
        return False

    # -- 移动检测 / 空槽清账 / 新单位 ---------------------------------------

    def _active_guard_slots(self) -> Tuple[set, set]:
        """返回 (source_guards, target_reservations)：在途拖拽/卖出/买入保护槽。"""
        sources: set = set()
        targets: set = set()
        for p in self.pending.values():
            if p["status"] not in ("pending", "retrying"):
                continue
            kind = p["kind"]
            exp = p.get("expected") or {}
            if kind in ("drag", "sell"):
                src = exp.get("from") or exp.get("slot")
                if src is not None:
                    sources.add(src)
            if kind in ("drag", "buy"):
                dst = exp.get("to") or exp.get("slot")
                if dst is not None:
                    targets.add(dst)
        return sources, targets

    def _detect_generic_moves(self,
                              occupied: Dict[Slot, Dict[str, Any]],
                              cls_map: Dict[Slot, Dict[str, Any]],
                              now: float,
                              report: Dict[str, List[Any]]) -> None:
        sources, targets = self._active_guard_slots()
        # 缺失的账本单位（旧槽当前无占用）。
        missing = []
        for uid, u in list(self.units.items()):
            slot = u["slot"]
            if slot in occupied:
                continue
            if slot in sources:
                continue  # 拖拽在途，源格暂时为空是预期。
            missing.append(u)

        if not missing:
            return

        # 候选目标：当前无账本单位、非买入/拖拽预约、且有分类结果或星级的空格。
        candidates = []
        for slot, det in occupied.items():
            if self.unit_at(slot) is not None or slot in targets:
                continue
            info = cls_map.get(slot)
            name, reason = self._gate_cls(info)
            star = _det_star(det)
            candidates.append({"slot": slot, "name": name if reason == "ok" else None,
                               "star": star})

        used_candidates: set = set()
        # 先处理身份明确的高置信同名；同名多单位时要求“唯一候选 + 唯一缺失”。
        for u in sorted(missing, key=lambda x: (x["star"], x["uid"])):
            if u["slot"] in sources:
                continue
            same_name = [c for c in candidates
                         if c["slot"] not in used_candidates
                         and c["name"] is not None and u["known"]
                         and c["name"] == u["name"]
                         and (c["star"] is None or c["star"] == u["star"])]
            # 没有名字证据时，不允许把未知槽位强行指派给某个 uid（同名多单位区分）。
            if len(same_name) == 1:
                cand = same_name[0]
                old = u["slot"]
                u["slot"] = cand["slot"]
                u["last_seen"] = now
                used_candidates.add(cand["slot"])
                report["moved"].append({"uid": u["uid"], "from": old, "to": cand["slot"]})

    def _clean_empty_slots(self,
                           occupied: Dict[Slot, Dict[str, Any]],
                           now: float,
                           report: Dict[str, List[Any]]) -> None:
        sources, _targets = self._active_guard_slots()
        # 严格空槽清账（GOALS 硬约束）：视觉空 + 账本有，直接删内存，
        # 绝不产生卖牌动作。唯一例外是拖拽/卖出仍在回执窗口内的源格
        # （移动中途的短暂空位），以及显式配置的 missing grace（默认 0）。
        for uid, u in list(self.units.items()):
            slot = u["slot"]
            if slot in occupied or slot in sources:
                continue
            if (self.empty_grace_s > 0 and
                    now - float(u.get("last_seen") or 0.0) < self.empty_grace_s):
                continue
            self._remove_unit(uid, reason="empty_slot_vision", report=report)
            # 若对应卖出 pending 已因空槽确认，避免重复处理（pending 已在前面确认）。

    def _remove_unit(self, uid: int, reason: str,
                    report: Optional[Dict[str, List[Any]]] = None) -> Optional[Slot]:
        u = self.units.pop(uid, None)
        if u is None:
            return None
        self.removal_reasons[uid] = reason
        self.dead_uids.discard(uid)
        slot = u["slot"]
        if report is not None:
            report["removed_slots"].append(slot)
        # 清理相关 pending 预约（视觉空槽优先于卖出回执）。
        for aid, p in list(self.pending.items()):
            if p.get("uid") == uid and p["status"] in ("pending", "retrying"):
                p["status"] = "confirmed"
                p["confirmed_at"] = self.now()
                p["reason"] = reason
                self.finished[aid] = self.pending.pop(aid)
                if report is not None and aid not in report["confirmed"]:
                    report["confirmed"].append(aid)
        return slot

    # -- 合并升星 ------------------------------------------------------------

    def register_merge(self,
                        survivor_uid: int,
                        consumed_uids: Sequence[int],
                        to_slot: Optional[Slot] = None,
                        new_star: Optional[int] = None,
                        now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """显式登记一次三合一/升星合并。

        视觉上的“3 个同名 1★ 消失、1 个高星出现”可能有歧义，因此合并以
        买入/拖拽意图或策略层显式事件为准；本方法负责删除被消耗 uid 并提升星级。
        """
        ts = self.now(now)
        survivor = self.units.get(int(survivor_uid))
        if survivor is None:
            return None
        for uid in consumed_uids:
            self._remove_unit(int(uid), reason="merged_into_%s" % survivor_uid)
        if new_star is not None:
            survivor["star"] = int(new_star)
        elif survivor["star"] < 3:
            survivor["star"] += 1
        if to_slot is not None:
            survivor["slot"] = to_slot
        survivor["last_seen"] = ts
        return survivor

    # -- 经济同步 ------------------------------------------------------------

    def _sync_economy(self, frame_state: Any) -> None:
        if not isinstance(frame_state, dict):
            return
        if frame_state.get("gold") is not None:
            self.gold_hint = frame_state.get("gold")
        if frame_state.get("level") is not None:
            self.level_hint = frame_state.get("level")
        if frame_state.get("xp") is not None:
            self.xp_hint = frame_state.get("xp")
        if frame_state.get("stage") is not None:
            self.stage_hint = frame_state.get("stage")

    # -- 策略清理：只允许安全卖出 / 内存清账 ----------------------------------

    def _is_protected(self, u: Mapping[str, Any],
                      allow_high_star: bool = False,
                      allow_core: bool = False) -> bool:
        if int(u.get("star", 1)) >= 3:
            return True  # 3★ 护盾：任何鼠标卖出/拖拽目标默认禁止。
        if not allow_core and u.get("name") in self.core_names:
            return True
        if not allow_high_star and int(u.get("star", 1)) > self.sell_max_star:
            return True
        return False

    def _real_sell_action(self, u: Mapping[str, Any], epoch: Optional[int] = None) -> Dict[str, Any]:
        slot = u["slot"]
        return new_action(
            "sell",
            {
                "uid": int(u["uid"]),
                "slot": slot_to_json(slot),
                "name": u["name"],
                "star": int(u["star"]),
                "cost": int(u.get("cost") or 0),
                "memory_only": False,
            },
            {
                "uid": int(u["uid"]),
                "slot": slot_to_json(slot),
                "gold_delta_min": 1,
                "require_high_conf": True,
            },
            epoch=self.epoch if epoch is None else epoch,
        )

    def _memory_sell_action(self, u: Mapping[str, Any], reason: str = "dead_or_phantom",
                            epoch: Optional[int] = None) -> Dict[str, Any]:
        """纯内存清账 Action：执行器不得发送任何鼠标命令。"""
        slot = u["slot"]
        return new_action(
            "sell",
            {
                "uid": int(u["uid"]),
                "slot": slot_to_json(slot),
                "name": u["name"],
                "star": int(u["star"]),
                "cost": int(u.get("cost") or 0),
                "memory_only": True,
                "cleanup_reason": reason,
            },
            {
                "uid": int(u["uid"]),
                "slot": slot_to_json(slot),
                "memory_only": True,
                "no_mouse": True,
                "gold_delta_min": 0,
            },
            epoch=self.epoch if epoch is None else epoch,
        )

    def clean_plan(self,
                   need_room: bool = False,
                   gold: Optional[float] = None,
                   *,
                   room_needed: Optional[int] = None,
                   allow_high_star: bool = False,
                   allow_core: bool = False,
                   include_dead_memory: bool = True) -> List[Dict[str, Any]]:
        """生成安全清理动作。

        - 死亡/残影：默认产出 ``memory_only=True`` 的清账动作（不碰鼠标）；
        - 真实卖出：仅当 ``need_room`` 且存在高置信、非核心、低星杂牌时；
          默认按星级/置信度/uid 排序，最多清理 ``room_needed`` 个（默认 1）。
        - 3★ 与核心名单在未显式放行时绝不进入真实卖出。
        """
        actions: List[Dict[str, Any]] = []
        gold = gold if gold is not None else self.gold_hint

        # 1) 纯内存清账（不依赖 need_room；死亡证据或显式 ghost 标记）。
        if include_dead_memory:
            for uid in sorted(self.dead_uids):
                u = self.units.get(uid)
                if u is None:
                    continue
                # 3★ 的“死亡”若来自误检，默认仍不允许内存删除，需显式放行。
                if int(u["star"]) >= 3 and not allow_high_star:
                    continue
                actions.append(self._memory_sell_action(u, "confirmed_death"))

        # 2) 高置信杂牌真实卖出（仅在需要腾位时）。
        if not need_room:
            return actions

        if room_needed is None:
            room_needed = 1
        room_needed = max(1, int(room_needed))

        candidates = []
        active_uids = {
            p.get("uid") for p in self.pending.values()
            if p["status"] in ("pending", "retrying") and p.get("uid") is not None
        }
        for u in self.units.values():
            if int(u["uid"]) in active_uids:
                continue
            # 低置信 / unknown / 未确认名字：不产生真实卖出。
            if not u.get("known") or u.get("name") in (UNKNOWN_NAME, "", None):
                continue
            if float(u.get("conf") or 0.0) < self.sell_min_conf:
                continue
            if self._is_protected(u, allow_high_star=allow_high_star,
                                  allow_core=allow_core):
                continue
            # 只清理备战席杂牌；棋盘上的超人口裁剪走 plan_overpopulation。
            if u["slot"][0] != "bench":
                continue
            candidates.append(u)

        candidates.sort(key=lambda u: (
            int(u["star"]),
            float(u.get("conf") or 0.0),
            int(u["uid"]),
        ))
        for u in candidates[:room_needed]:
            actions.append(self._real_sell_action(u))
        return actions

    def plan_overpopulation(self,
                           level: int,
                           *,
                           board_capacity: Optional[int] = None,
                           allow_high_star: bool = False,
                           allow_core: bool = False,
                           max_extra: Optional[int] = None) -> List[Dict[str, Any]]:
        """超人口安全裁剪：棋盘人数超过等级上限时，按安全优先级给卖出动作。

        默认只允许 1★ 高置信非核心；2★ 非核心也必须显式 ``allow_high_star``，
        3★ 与核心名默认永远保护。
        """
        capacity = int(board_capacity if board_capacity is not None else level)
        board = self.board_units()
        excess = len(board) - capacity
        if excess <= 0:
            return []
        if max_extra is not None:
            excess = min(excess, max(0, int(max_extra)))

        candidates = []
        active_uids = {p.get("uid") for p in self.pending.values()
                       if p["status"] in ("pending", "retrying")}
        for u in board:
            if int(u["uid"]) in active_uids:
                continue
            if not u.get("known") or float(u.get("conf") or 0.0) < self.sell_min_conf:
                continue
            if self._is_protected(u, allow_high_star=allow_high_star,
                                  allow_core=allow_core):
                continue
            candidates.append(u)

        candidates.sort(key=lambda u: (
            int(u["star"]), float(u.get("conf") or 0.0), int(u["uid"])
        ))
        return [self._real_sell_action(u) for u in candidates[:excess]]

    # -- 合并/确认的内部提交 -------------------------------------------------

    def _commit_confirmed(self, p: Dict[str, Any], now: float,
                          actual_slot: Optional[Slot] = None) -> None:
        kind = p["kind"]
        exp = p.get("expected") or {}
        p["status"] = "confirmed"
        p["confirmed_at"] = now
        p["reason"] = None

        if kind == "buy":
            uid = p.get("uid") or exp.get("uid")
            pred = exp.get("predicted_unit") or {}
            slot = actual_slot or exp.get("slot") or p.get("slot")
            if uid is None:
                uid = self._next_uid()
            if uid not in self.units:
                name = pred.get("name") or exp.get("name") or UNKNOWN_NAME
                self.units[int(uid)] = {
                    "uid": int(uid),
                    "name": name if name != UNKNOWN_NAME else UNKNOWN_NAME,
                    "star": int(pred.get("star") or exp.get("star") or 1),
                    "cost": int(pred.get("cost") or exp.get("cost") or 0),
                    "items": list(pred.get("items") or []),
                    "slot": slot,
                    "known": bool(pred.get("known", name not in (None, "", UNKNOWN_NAME))),
                    "conf": float(pred.get("conf") or 0.0),
                    "last_seen": now,
                }
            else:
                u = self.units[int(uid)]
                if slot is not None:
                    u["slot"] = slot
                u["last_seen"] = now

        elif kind == "drag":
            uid = exp.get("uid") or p.get("uid")
            dst = actual_slot or exp.get("to") or p.get("slot")
            if uid is not None and int(uid) in self.units and dst is not None:
                u = self.units[int(uid)]
                if exp.get("merge"):
                    consumed = [int(x) for x in exp.get("consumed_uids", [])]
                    self.register_merge(int(uid), consumed, dst,
                                        new_star=exp.get("target_star") or None,
                                        now=now)
                else:
                    u["slot"] = dst
                    u["last_seen"] = now

        elif kind == "sell":
            uid = exp.get("uid") or p.get("uid")
            if uid is not None:
                self._remove_unit(int(uid), reason="action_confirmed")

        elif kind == "equip":
            uid = exp.get("uid") or p.get("uid")
            item_id = exp.get("item_id")
            if uid is not None and item_id and int(uid) in self.units:
                items = self.units[int(uid)]["items"]
                if item_id not in items:
                    items.append(str(item_id))

        # orb/xp/roll/accept/augment/carousel 不改单位账本。

    def _rollback(self, p: Dict[str, Any], reason: str, now: float) -> None:
        p["status"] = "rolled_back" if reason not in ("timeout",) else "failed"
        p["reason"] = reason
        p["confirmed_at"] = now
        kind = p["kind"]
        # 买入预测尚未入册；这里只需清理预约/可能的半提交。
        if kind == "buy":
            uid = p.get("uid") or (p.get("expected") or {}).get("uid")
            if uid is not None and int(uid) in self.units:
                # 若已经错误提交（例如视觉提前确认但最终超时），回滚该预测单位。
                u = self.units.pop(int(uid))
                self.removal_reasons[int(uid)] = "buy_rollback"
                # 不产生 removed_slots 报告：它从未被正式确认。
                _ = u
        # 拖拽/卖出失败时账本保持原状（未确认的移动不写 slot）。

    # -- checkpoint ----------------------------------------------------------

    def checkpoint_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "game_id": self.game_id,
            "comp_key": self.comp_key,
            "saved_at": time.time(),
            "epoch": self.epoch,
            "next_uid": self._uid_seq,
            "gold_hint": self.gold_hint,
            "level_hint": self.level_hint,
            "xp_hint": self.xp_hint,
            "stage_hint": self.stage_hint,
            "core_names": sorted(self.core_names),
            "units": [self._unit_to_json(u) for u in
                      sorted(self.units.values(), key=lambda x: x["uid"])],
        }

    def _unit_to_json(self, u: Dict[str, Any]) -> Dict[str, Any]:
        slot = u["slot"]
        return {
            "uid": int(u["uid"]),
            "name": str(u["name"]),
            "star": int(u["star"]),
            "cost": int(u.get("cost") or 0),
            "items": list(u.get("items") or []),
            "slot": slot_to_json(slot),
            "known": bool(u.get("known", u["name"] != UNKNOWN_NAME)),
            "conf": float(u.get("conf") or 0.0),
            "last_seen": float(u.get("last_seen") or 0.0),
        }

    def save_checkpoint(self, path: str) -> str:
        """原子写入：``path.tmp-<pid>-<uuid>`` + ``os.replace``。返回最终路径。"""
        path = os.path.abspath(path)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{path}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.checkpoint_dict(), f, ensure_ascii=False, indent=1)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        return path

    def load_checkpoint(self,
                        path: str,
                        occ_grid: Any,
                        game_id: Optional[str] = None) -> int:
        """只恢复 game_id 相同、且当前帧视觉占用对账通过的单位。

        返回成功恢复的单位数；跨局/文件损坏/槽位空均不恢复。
        """
        gid = str(game_id) if game_id is not None else self.game_id
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            self._load_warning = f"checkpoint not found: {path}"
            return 0
        except (json.JSONDecodeError, OSError) as e:
            self._load_warning = f"checkpoint unreadable: {e}"
            return 0

        if str(data.get("game_id")) != gid:
            self._load_warning = (
                f"game_id mismatch: file={data.get('game_id')!r} current={gid!r}; "
                "refusing to restore cross-game checkpoint"
            )
            return 0

        occupied, _ = normalize_occ_grid(occ_grid)
        self.units.clear()
        self._uid_seq = 0
        restored = 0
        for raw in data.get("units", []):
            slot = parse_slot(raw.get("slot"))
            if slot is None or slot not in occupied:
                continue  # 与当前帧视觉占用不一致：不恢复，避免幽灵账本。
            uid = int(raw["uid"])
            self.units[uid] = {
                "uid": uid,
                "name": str(raw.get("name") or UNKNOWN_NAME),
                "star": int(raw.get("star") or 1),
                "cost": int(raw.get("cost") or 0),
                "items": list(raw.get("items") or []),
                "slot": slot,
                "known": bool(raw.get("known", str(raw.get("name") or "") != UNKNOWN_NAME)),
                "conf": float(raw.get("conf") or 0.0),
                "last_seen": float(raw.get("last_seen") or 0.0),
            }
            self._uid_seq = max(self._uid_seq, uid)
            restored += 1

        if data.get("gold_hint") is not None:
            self.gold_hint = data["gold_hint"]
        if data.get("level_hint") is not None:
            self.level_hint = data["level_hint"]
        if data.get("xp_hint") is not None:
            self.xp_hint = data["xp_hint"]
        if data.get("stage_hint") is not None:
            self.stage_hint = data["stage_hint"]
        if data.get("comp_key") is not None:
            self.comp_key = data["comp_key"]
        if data.get("epoch") is not None:
            self.epoch = int(data["epoch"])
        self.game_id = gid
        self._load_warning = None
        return restored

    def new_game(self, game_id: str, comp_key: Optional[str] = None) -> None:
        """开始新一局：清空账本/在途/死亡标记与经济提示。"""
        self.game_id = str(game_id)
        self.comp_key = comp_key
        self.units.clear()
        self.pending.clear()
        self.finished.clear()
        self.dead_uids.clear()
        self.removal_reasons.clear()
        self._uid_seq = 0
        self.gold_hint = None
        self.level_hint = None
        self.xp_hint = None
        self.stage_hint = None
        self.identity_conflicts = 0
