# -*- coding: utf-8 -*-
"""tft_pc_agent.policy — 确定性本地规则策略（纯函数、无 IO、无 VLM、单次 decide <5ms）。

设计来源：GOALS.md Phase 4 与官方 14494 六护卫贾克斯原文（_s19_import/official_lineups_norm.json）。
策略只负责「这一拍想做什么动作」，不直接碰鼠标；动作交给 executor 执行并回执核对。

数据约定（与 ARCH.md 一致）：
  slot      : ("bench", i) i∈0..8 | ("board", (r, c)) r∈1..4 c∈1..7 | ("item", e) e∈0..9
  UnitRec   : uid:int, name:str, star:int, cost:int, items:list[str], slot:tuple, known:bool, conf:float
  GameState : stage, round, gold, level, hp, bench(9), board(dict{(r,c):UnitRec}), shop(5),
              item_bench(10, "" 表空), orbs(list[(x,y)]), augment_choices(list[str]),
              seraphine_unlocked:bool, rerolls_done:int, phase:str
  返回 RoundPlan : {"actions":[{"kind":..., "args":{...}}], "epoch":int, "note":str}
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- 数据类

SLOT_BENCH = "bench"
SLOT_BOARD = "board"
SLOT_ITEM = "item"


@dataclass
class UnitRec:
    uid: int
    name: str
    star: int = 1
    cost: int = 1
    items: List[str] = field(default_factory=list)
    slot: Tuple[str, Any] = ("bench", 0)
    known: bool = True
    conf: float = 0.0
    last_seen: float = 0.0


@dataclass
class GameState:
    stage: int = 1
    round: int = 1
    gold: int = 0
    level: int = 1
    xp: int = 0
    hp: int = 100
    bench: List[Optional[UnitRec]] = field(default_factory=lambda: [None] * 9)
    board: Dict[Tuple[int, int], UnitRec] = field(default_factory=dict)
    shop: List[Optional[Dict[str, Any]]] = field(default_factory=lambda: [None] * 5)
    item_bench: List[str] = field(default_factory=lambda: [""] * 10)
    orbs: List[Tuple[int, int]] = field(default_factory=list)
    augment_choices: List[str] = field(default_factory=list)
    seraphine_unlocked: bool = False
    rerolls_done: int = 0
    phase: str = "prep"          # lobby_accept | prep | combat | carousel | augment | result
    epoch: int = 0
    game_id: str = ""
    # 可选：商店本拍指纹由状态层给，policy 不用


# --------------------------------------------------------------------------- 常量表

# 端游基础合成配方（仅收录本方案用到的；神器/纹章/特殊装备不入表，由 items.py 的 kind 元数据拦住）
# key = 排序后的两散件元组（允许同名，如 狂徒=腰带+腰带）
RECIPES: Dict[Tuple[str, str], str] = {
    tuple(sorted(("暴风大剑", "女神之泪"))): "朔极之矛",
    tuple(sorted(("反曲之弓", "锁子甲"))): "泰坦的坚决",
    tuple(sorted(("暴风大剑", "负极斗篷"))): "饮血剑",
    tuple(sorted(("无用大棒", "巨人腰带"))): "莫雷洛秘典",
    tuple(sorted(("无用大棒", "负极斗篷"))): "虚空之杖",
    tuple(sorted(("巨人腰带", "巨人腰带"))): "狂徒铠甲",
    tuple(sorted(("巨人腰带", "负极斗篷"))): "振奋盔甲",
    tuple(sorted(("锁子甲", "负极斗篷"))): "石像鬼石板甲",
    tuple(sorted(("锁子甲", "巨人腰带"))): "日炎斗篷",
    tuple(sorted(("拳套", "无用大棒"))): "珠光护手",
    tuple(sorted(("无用大棒", "女神之泪"))): "大天使之杖",
    tuple(sorted(("拳套", "女神之泪"))): "正义之手",
    tuple(sorted(("暴风大剑", "无用大棒"))): "海克斯科技枪刃",
}
COMPONENTS = {"暴风大剑", "反曲之弓", "无用大棒", "女神之泪", "拳套", "锁子甲", "负极斗篷", "巨人腰带", "金铲铲"}
# 冕卫 的配方未在本表确认，暂不参与自动合成（等 items.py 官方配方表补齐）

# 官方 14494 站位（units_l9 原值；r 从上到下 1..4，c 从左到右 1..7）
DEFAULT_POS: Dict[str, Tuple[int, int]] = {
    "蕾欧娜": (1, 1), "凯南": (1, 2), "莉莉娅": (1, 3), "蔚": (1, 4),
    "奎桑提": (1, 5), "内瑟斯": (1, 7), "贾克斯": (2, 5), "萨勒芬妮": (4, 7),
    "泽丽": (4, 6), "巴德": (4, 4), "加里奥": (1, 1),
}

# 默认阵容包（guards_jax，与 s19_comp_packs.json 同步；调用方可传入覆盖）
DEFAULT_PACK: Dict[str, Any] = {
    "key": "guards_jax",
    "main_c": "贾克斯",
    "main_tank": "内瑟斯",
    "prefer": ["贾克斯", "内瑟斯", "莉莉娅", "凯南", "奎桑提", "蕾欧娜", "萨勒芬妮", "蔚"],
    "core": ["贾克斯", "内瑟斯"],
    "keep": ["贾克斯", "内瑟斯"],
    "early": ["莉莉娅", "凯南"],
    "level_roster": {
        "1": ["贾克斯", "内瑟斯"],
        "2": ["贾克斯", "内瑟斯"],
        "3": ["贾克斯", "内瑟斯", "莉莉娅"],
        "4": ["贾克斯", "内瑟斯", "莉莉娅", "凯南"],
        "5": ["贾克斯", "内瑟斯", "莉莉娅", "凯南", "奎桑提"],
        "6": ["贾克斯", "内瑟斯", "莉莉娅", "凯南", "奎桑提", "蕾欧娜"],
        "7": ["贾克斯", "内瑟斯", "莉莉娅", "凯南", "奎桑提", "蕾欧娜", "萨勒芬妮"],
        "8": ["贾克斯", "内瑟斯", "莉莉娅", "凯南", "奎桑提", "蕾欧娜", "萨勒芬妮", "蔚"],
        "9": ["贾克斯", "内瑟斯", "莉莉娅", "凯南", "奎桑提", "蕾欧娜", "萨勒芬妮", "蔚"],
    },
    "level9_extra": ["泽丽"],
    "item_plan": {
        "贾克斯": ["朔极之矛", "泰坦的坚决", "饮血剑"],
        "萨勒芬妮": ["莫雷洛秘典", "虚空之杖", "朔极之矛"],
        "内瑟斯": ["狂徒铠甲", "冕卫", "振奋盔甲"],
        "蕾欧娜": ["石像鬼石板甲", "狂徒铠甲", "振奋盔甲"],
    },
    "item_alt": {
        "贾克斯": ["正义之手", "海克斯科技枪刃", "珠光护手"],
        "萨勒芬妮": ["珠光护手", "大天使之杖"],
        "内瑟斯": ["石像鬼石板甲", "日炎斗篷"],
    },
    "item_priority": ["贾克斯", "萨勒芬妮", "内瑟斯", "蕾欧娜"],
    "level_plan": [[[2, 1], 4], [[2, 5], 5], [[3, 2], 6], [[4, 1], 7], [[4, 5], 8]],
    "economy": {"roll_level": 6, "roll_gold_floor": 50, "level_gold_floor": 20},
    "unlock": [{"unit": "萨勒芬妮", "rerolls": 4, "before": [2, 4]}],
    "augment_recommend": ["投资++", "炽天使之拥", "贸易中心"],
    "augment_replace": ["英勇福袋++", "反响", "悬枪济世", "他是电 他是光", "科学狂人"],
}


# --------------------------------------------------------------------------- 小工具

def _stage_key(stage: int, rnd: int) -> int:
    """把 (stage, round) 编成可比较整数：2-1 < 2-5 < 3-2 ... 轮次允许 1..7。"""
    return stage * 10 + rnd


def combine(a: str, b: str) -> Optional[str]:
    return RECIPES.get(tuple(sorted((a, b))))


def _slot_of(u: UnitRec) -> Tuple[str, Any]:
    return u.slot


class Policy:
    def __init__(self, pack: Optional[Dict[str, Any]] = None):
        self.pack = pack or DEFAULT_PACK
        self.prefer = list(self.pack.get("prefer") or [])
        self.core = list(self.pack.get("core") or [])
        self.keep = list(self.pack.get("keep") or [])
        self.level_roster = self.pack.get("level_roster") or {}
        self.level9_extra = list(self.pack.get("level9_extra") or [])
        self.item_plan = self.pack.get("item_plan") or {}
        self.item_alt = self.pack.get("item_alt") or {}
        self.item_priority = list(self.pack.get("item_priority") or ["贾克斯", "萨勒芬妮", "内瑟斯", "蕾欧娜"])
        self.level_plan = self.pack.get("level_plan") or []
        self.economy = self.pack.get("economy") or {}
        self.aug_rec = list(self.pack.get("augment_recommend") or [])
        self.aug_rep = list(self.pack.get("augment_replace") or [])

    # ---------------------------------------------------------------- 查询

    def is_comp(self, name: str) -> bool:
        return name in self.prefer or name in self.core or name in self.keep

    def purchasable(self, name: str, st: GameState) -> bool:
        if name == "萨勒芬妮" and not st.seraphine_unlocked:
            return False
        if name in self.prefer or name in self.keep:
            return True
        if st.level >= 9 and name in self.level9_extra:
            return True
        return False

    def desired_level(self, st: GameState) -> int:
        want = 1
        for node, lv in self.level_plan or []:
            if st.stage >= node[0] and (st.stage > node[0] or st.round >= node[1]):
                want = max(want, int(lv))
        return want

    def roster_for_level(self, lv: int) -> List[str]:
        keys = sorted((int(k) for k in self.level_roster.keys()))
        best = []
        for k in keys:
            if k <= lv:
                best = self.level_roster[str(k)]
        return list(best)

    def copies_of(self, st: GameState, name: str) -> int:
        n = 0
        for u in st.bench:
            if u and u.name == name and u.known:
                n += {1: 1, 2: 3, 3: 9}.get(u.star, 1)
        for u in st.board.values():
            if u and u.name == name and u.known:
                n += {1: 1, 2: 3, 3: 9}.get(u.star, 1)
        return n

    def has_3star(self, st: GameState, name: str) -> bool:
        for u in list(st.bench) + list(st.board.values()):
            if u and u.name == name and u.star >= 3:
                return True
        return False

    def floor_gold(self, st: GameState) -> int:
        """慢 D 底线：默认官方 50 金；低血止血 30；核心听牌冲刺 20。"""
        base = int(self.economy.get("roll_gold_floor", 50))
        if st.hp <= 45:
            base = min(base, 30)
        for c in self.core:
            if not self.has_3star(st, c) and self.copies_of(st, c) >= 8:
                base = min(base, 20)
        return base

    # ---------------------------------------------------------------- 主入口

    def decide(self, st: GameState, cmd: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        actions: List[Dict[str, Any]] = []
        notes: List[str] = []

        if cmd and cmd.get("type") == "stop":
            return {"actions": [], "epoch": st.epoch, "note": "cmd:stop"}

        if st.phase == "lobby_accept":
            return {"actions": [{"kind": "accept", "args": {}}], "epoch": st.epoch, "note": "accept"}

        # 1) 海克斯三选一 / 法球 优先
        if st.augment_choices:
            idx = self._pick_augment(st.augment_choices)
            actions.append({"kind": "augment", "args": {"index": idx}})
            notes.append("augment#%d" % idx)
            return {"actions": actions, "epoch": st.epoch, "note": ",".join(notes)}
        for (x, y) in st.orbs[:2]:
            actions.append({"kind": "orb", "args": {"x": int(x), "y": int(y)}})
        if actions:
            notes.append("orbs=%d" % len(actions))
            return {"actions": actions, "epoch": st.epoch, "note": ",".join(notes)}

        # 2) 上场补齐（备战席→棋盘空位）
        actions.extend(self._fill_board(st))

        # 3) 商店买牌（白名单）
        actions.extend(self._buy_phase(st))

        # 4) 清杂（只卖已确认的非体系实体牌）
        actions.extend(self._sell_junk(st))

        # 5) 解锁任务：2 阶段选秀前 4 次刷新
        if self._need_unlock_reroll(st):
            actions.append({"kind": "roll", "args": {"reason": "unlock_seraphine"}})
            notes.append("unlock_reroll")

        # 6) 升级
        want_lv = self.desired_level(st)
        if st.level < want_lv:
            lvl_floor = int(self.economy.get("level_gold_floor", 20))
            if st.gold - 4 >= lvl_floor:
                actions.append({"kind": "xp", "args": {"times": 1}})
                notes.append("xp->%d" % want_lv)

        # 7) 慢 D
        if self._should_roll(st):
            actions.append({"kind": "roll", "args": {"reason": "slow_d"}})
            notes.append("roll")

        # 8) 装备合成/穿戴
        actions.extend(self._equip_phase(st))

        # 9) 站位
        actions.extend(self._position_phase(st))

        plan = {"actions": actions, "epoch": st.epoch, "note": ",".join(notes) or "idle"}
        plan["_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        return plan

    # ---------------------------------------------------------------- 各阶段

    def _pick_augment(self, choices: List[str]) -> int:
        best_i, best_s = 0, -1
        for i, nm in enumerate(choices):
            s = 0
            for j, r in enumerate(self.aug_rec):
                if r and r in nm:
                    s = max(s, 100 - j * 5)
            for j, r in enumerate(self.aug_rep):
                if r and r in nm:
                    s = max(s, 60 - j * 3)
            if s > best_s:
                best_s, best_i = s, i
        return best_i

    def _free_bench(self, st: GameState) -> Optional[int]:
        for i, u in enumerate(st.bench):
            if u is None:
                return i
        return None

    def _board_count(self, st: GameState) -> int:
        return sum(1 for u in st.board.values() if u is not None)

    def _fill_board(self, st: GameState) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        roster = self.roster_for_level(st.level)
        while self._board_count(st) < st.level:
            if st.level >= 9:
                roster = roster + self.level9_extra
            benched = [(i, u) for i, u in enumerate(st.bench) if u is not None and u.known and u.name in roster]
            if not benched:
                break
            # 优先上体系，其次高星
            benched.sort(key=lambda t: (t[1].name not in roster, -t[1].star, t[0]))
            bi, bu = benched[0]
            free = self._next_free_board_cell(st, bu.name)
            if free is None:
                break
            out.append({"kind": "drag", "args": {"from": ["bench", bi], "to": ["board", list(free)], "uid": bu.uid}})
            # 本地模拟：把该单位挪到棋盘，避免同拍重复
            st.bench[bi] = None
            bu.slot = ("board", free)
            st.board[free] = bu
        return out

    def _next_free_board_cell(self, st: GameState, name: str) -> Optional[Tuple[int, int]]:
        pos = DEFAULT_POS.get(name)
        if pos and pos not in st.board:
            return pos
        for r in range(1, 5):
            for c in range(1, 8):
                if (r, c) not in st.board:
                    return (r, c)
        return None

    def _buy_phase(self, st: GameState) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        bought = 0
        # 优先核心，其次其他白名单
        order = sorted(range(5), key=lambda i: (
            0 if (st.shop[i] and st.shop[i].get("name") in self.core) else 1, i))
        for i in order:
            card = st.shop[i]
            if not card:
                continue
            nm = card.get("name") or ""
            cost = int(card.get("cost") or 0)
            if not self.purchasable(nm, st):
                continue
            if st.gold < cost:
                continue
            slot = self._free_bench(st)
            if slot is None:
                # 备战席满：只有能立刻上场腾格才买
                if self._board_count(st) < st.level and nm in self.roster_for_level(st.level):
                    free = self._next_free_board_cell(st, nm)
                    if free is not None:
                        out.append({"kind": "buy", "args": {"shop_slot": i, "to_board": list(free), "name": nm}})
                        st.gold -= cost
                        st.shop[i] = None
                        bought += 1
                        if bought >= 2:
                            break
                continue
            out.append({"kind": "buy", "args": {"shop_slot": i, "to_bench": slot, "name": nm}})
            st.gold -= cost
            st.shop[i] = None
            # 模拟占位，防止同拍多买撞同一格
            st.bench[slot] = UnitRec(uid=-1, name=nm, star=1, cost=cost, slot=("bench", slot))
            bought += 1
            if bought >= 2:
                break
        return out

    def _sellable(self, u: Optional[UnitRec]) -> bool:
        """只出售：已知身份、非体系、非3★、且不在 keep/main_c。unknown 一律不卖（像素空槽由账本清账）。"""
        if u is None or not u.known:
            return False
        if u.star >= 3:
            return False
        if u.name in self.keep or u.name in self.core or self.is_comp(u.name):
            return False
        return True

    def _sell_junk(self, st: GameState) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        bench_full = self._free_bench(st) is None
        has_buy = any(c and self.purchasable(c.get("name") or "", st) and st.gold >= int(c.get("cost") or 0) for c in st.shop)
        if not (bench_full or has_buy):
            return out
        for i, u in enumerate(st.bench):
            if self._sellable(u):
                out.append({"kind": "sell", "args": {"slot": ["bench", i], "uid": u.uid, "name": u.name}})
                st.bench[i] = None
                if len([a for a in out if a["kind"] == "sell"]) >= 2:
                    break
        return out

    def _need_unlock_reroll(self, st: GameState) -> bool:
        if st.seraphine_unlocked:
            return False
        if st.stage != 2 or st.round >= 4:      # 2-4 选秀前
            return False
        if st.rerolls_done >= 4:
            return False
        # 花 2 金刷新，但不要把自己刷到破产：保留 10 金余量或能保住利息
        if st.gold < 10:
            return False
        return True

    def _should_roll(self, st: GameState) -> bool:
        roll_lv = int(self.economy.get("roll_level", 6))
        if st.level != roll_lv:
            return False
        # 3-2 之后到 4 阶段前才是 6 级慢 D 区间；5 阶段后还没三就不卡 6 了（由 level_plan 拉人口）
        if _stage_key(st.stage, st.round) < _stage_key(3, 2):
            return False
        if st.stage >= 5:
            return False
        need = False
        for c in self.core:
            if not self.has_3star(st, c):
                need = True
        if not need:
            # 核心都 3 星后是否还追萨勒芬妮：官方说「来得多再追」——手上有 >=4 张才追
            if st.seraphine_unlocked and not self.has_3star(st, "萨勒芬妮") and self.copies_of(st, "萨勒芬妮") >= 4:
                need = True
        if not need:
            return False
        return st.gold > self.floor_gold(st)

    def _equip_phase(self, st: GameState) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        slots = [(e, nm) for e, nm in enumerate(st.item_bench) if nm]
        if not slots:
            return out
        units = list(st.board.values()) + [u for u in st.bench if u]
        # 1) 成装直接按优先级穿给计划拥有者
        for e, nm in slots:
            if nm not in COMPONENTS and nm not in ("金铲铲",):
                owner = self._owner_for_item(nm, units)
                if owner is not None and len(owner.items) < 3:
                    out.append({"kind": "equip", "args": {"item_slot": e, "target_uid": owner.uid, "item": nm}})
                    owner.items.append(nm)
                    st.item_bench[e] = ""
                    slots = [(a, b) for (a, b) in slots if a != e]
                    return out
        # 2) 两件散件 → 计划内成装：先穿第一件到目标，下一拍再穿第二件
        for idx, (e1, n1) in enumerate(slots):
            if n1 not in COMPONENTS:
                continue
            for e2, n2 in slots[idx + 1:]:
                if n2 not in COMPONENTS:
                    continue
                prod = combine(n1, n2)
                if not prod:
                    continue
                owner = self._owner_for_item(prod, units)
                if owner is not None and len(owner.items) < 3:
                    out.append({"kind": "equip", "args": {"item_slot": e1, "target_uid": owner.uid,
                                                           "item": n1, "complete_with": e2, "produces": prod}})
                    st.item_bench[e1] = ""
                    owner.items.append(n1)
                    return out
        # 3) 已挂在目标身上的散件 + 手上的配对散件 → 直接补完
        for u in units:
            if len(u.items) >= 3:
                continue
            for it in list(u.items):
                if it not in COMPONENTS:
                    continue
                for e, nm in slots:
                    if nm not in COMPONENTS:
                        continue
                    prod = combine(it, nm)
                    if prod and self._wants(u.name, prod) and len(u.items) < 3:
                        out.append({"kind": "equip", "args": {"item_slot": e, "target_uid": u.uid,
                                                               "item": nm, "produces": prod}})
                        st.item_bench[e] = ""
                        u.items.append(prod)
                        return out
        return out

    def _wants(self, unit_name: str, item: str) -> bool:
        return item in (self.item_plan.get(unit_name) or []) or item in (self.item_alt.get(unit_name) or [])

    def _owner_for_item(self, item: str, units: List[UnitRec]) -> Optional[UnitRec]:
        """按 item_priority（贾克斯 > 萨勒芬妮 > 内瑟斯 > 蕾欧娜）找第一个计划内、未满 3 件、且具备该装备的在场/备战单位。"""
        for owner_name in self.item_priority:
            if item not in (self.item_plan.get(owner_name) or []) and item not in (self.item_alt.get(owner_name) or []):
                continue
            cands = [u for u in units if u.known and u.name == owner_name and len(u.items) < 3]
            if not cands:
                continue
            # 优先已在棋盘上的，其次高星
            cands.sort(key=lambda u: (0 if u.slot and u.slot[0] == "board" else 1, -u.star))
            return cands[0]
        return None

    def _position_phase(self, st: GameState) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if st.phase != "prep":
            return out
        for (r, c), u in list(st.board.items()):
            if u is None or not u.known:
                continue
            want = DEFAULT_POS.get(u.name)
            if not want or want == (r, c):
                continue
            if want in st.board:
                continue
            out.append({"kind": "drag", "args": {"from": ["board", [r, c]], "to": ["board", list(want)], "uid": u.uid}})
            if len(out) >= 1:
                break
        return out


if __name__ == "__main__":
    p = Policy()
    st = GameState(stage=2, round=2, gold=30, level=4, hp=90, seraphine_unlocked=False, rerolls_done=1)
    st.shop = [{"name": "贾克斯", "cost": 2}, {"name": "盖伦", "cost": 1}, None, None, None]
    st.bench[0] = UnitRec(uid=1, name="内瑟斯", cost=2, slot=("bench", 0))
    st.orbs = [(400, 500)]
    import json
    print(json.dumps(p.decide(st), ensure_ascii=False, indent=1))
