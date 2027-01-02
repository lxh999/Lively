# -*- coding: utf-8 -*-
"""items.py — 装备/道具离线模板库与 kind 元数据（Agent A / Phase 1）。

单一事实来源（全部离线、只读、运行时零写入、零自学习）：
  - data/s19_items.json          CDragon 官方 S19（TFTSet19）道具清单：apiName / 中文名 / kind / composition / icon / tags
  - data/item_icons/<apiName>.png 官方图标（tools/fetch_item_icons.py 下载，128/64/32 px）
  - config/layout_pc.yaml        装备栏格位 ROI（layout.item_slot / layout.item_inner_box）

契约（供 executor / policy / main 使用）：
  - ItemDB.load() -> ItemDB；item_kind(name_or_api) -> "completed"|"component"|"radiant"|"artifact"|"emblem"|"support"|
    "consumable"|"remover"|"recombinator"|"duplicator"|"orb_box"|"other"|None
  - SPECIAL_KINDS = {"remover","recombinator","duplicator"}（与 executor.SPECIAL_ITEM_KINDS 一致：必须先被识别为这类才允许
    走 equip 通道保护）
  - ItemDB.recipe(name) -> (组件1, 组件2) | ()；ItemDB.craft(a, b) -> 合成结果名 | None
  - ItemRecognizer(layout).read_bar(img) -> ItemBarReading(items=[ItemRec...], n_occupied)
      ItemRec: {slot:int(e 0..9), name:str|None, api_name:str|None, kind:str|None, sim:float, second_sim:float,
                margin:float, accepted:bool, radio_equiv:bool, top:[(name,sim)...]}
    不输出 "类似" 的假名：未过门限 accepted=False 且 name=None（raw 提议仅放在 top 里供诊断）。
  - 光明版（radiant）与同名基础装备共用同一张官方图标（128 唯一图 / 172 道具），像素不可区分：按基础装备命名，
    ItemRec.radio_equiv=True 标记"可能为光明版"。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
ICON_DIR = os.path.join(DATA, "item_icons")
ITEMS_JSON = os.path.join(DATA, "s19_items.json")
# alt（蓝调）画风冻结模板包：名字未核定，仅用于判 alt_skin→unknown 拒识（见 tools/build_alt_skin_pack.py）
ALT_SKIN_NPZ = os.path.join(DATA, "alt_skin_templates.npz")

KIND_ORDER = ("component", "completed", "support", "emblem", "artifact", "radiant", "consumable",
              "remover", "recombinator", "duplicator", "orb_box", "other")
SPECIAL_KINDS = frozenset({"remover", "recombinator", "duplicator"})
# 可以穿在弈子身上并占装备格的 kind（用于 policy/executor 判断"可穿戴装备"）
EQUIPPABLE_KINDS = frozenset({"component", "completed", "support", "emblem", "artifact", "radiant"})


def _norm(s: str) -> str:
    """名称归一：去空白、全角/半角标点差异，保留中文与字母数字。"""
    if s is None:
        return ""
    return re.sub(r"[\s·•・.\-_/（）()【】\[\]《》\"'“”‘’]", "", str(s)).lower()


@dataclass(frozen=True)
class ItemInfo:
    api_name: str
    name: str
    kind: str
    composition: Tuple[str, ...] = ()
    icon: str = ""
    tags: Tuple[str, ...] = ()
    desc: str = ""


@dataclass
class ItemRec:
    slot: int
    name: Optional[str]
    api_name: Optional[str]
    kind: Optional[str]
    sim: float
    second_sim: float
    margin: float
    accepted: bool
    radio_equiv: bool = False
    top: List[Tuple[str, float]] = field(default_factory=list)
    alt_skin: bool = False      # True = 命中 alt(蓝调) 画风冻结模板 → 画风已知但名字未核定，强制 unknown
    alt_sim: float = 0.0
    reason: str = ""

    def as_dict(self) -> Dict:
        return {
            "slot": self.slot, "name": self.name, "api_name": self.api_name, "kind": self.kind,
            "sim": round(float(self.sim), 4), "second_sim": round(float(self.second_sim), 4),
            "margin": round(float(self.margin), 4), "accepted": self.accepted,
            "radio_equiv": self.radio_equiv, "top": [(n, round(float(s), 4)) for n, s in self.top],
            "alt_skin": self.alt_skin, "alt_sim": round(float(self.alt_sim), 4), "reason": self.reason,
        }


@dataclass
class ItemBarReading:
    items: List[ItemRec] = field(default_factory=list)   # 仅占用槽
    n_occupied: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def names(self) -> List[Optional[str]]:
        return [it.name for it in self.items]

    def by_slot(self) -> Dict[int, ItemRec]:
        return {it.slot: it for it in self.items}

    def unmatched_kinds(self) -> List[Tuple[int, Optional[str]]]:
        """(slot, kind) —— 未识别/未过门限的占用槽。"""
        return [(it.slot, it.kind) for it in self.items if not it.accepted]

    def as_dict(self) -> Dict:
        return {"items": [it.as_dict() for it in self.items], "n_occupied": self.n_occupied,
                "notes": self.notes}


class ItemDB:
    """官方道具清单 + 元数据（只读）。"""

    def __init__(self, items_json: str = ITEMS_JSON):
        with open(items_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.set_name: str = raw.get("set", "")
        self.source: str = raw.get("source", "")
        self.items: Dict[str, ItemInfo] = {}
        self._by_name: Dict[str, ItemInfo] = {}
        self._by_norm: Dict[str, ItemInfo] = {}
        for x in raw.get("items", []):
            info = ItemInfo(
                api_name=x["apiName"], name=x["name"], kind=x["kind"],
                composition=tuple(x.get("composition") or ()), icon=x.get("icon", ""),
                tags=tuple(x.get("tags") or ()), desc=x.get("desc", "") or "",
            )
            self.items[info.api_name] = info
            self._by_name.setdefault(info.name, info)
            self._by_norm.setdefault(_norm(info.name), info)
        self._build_recipes()

    # ---------- 元数据 ----------
    def _build_recipes(self) -> None:
        self.recipes: Dict[str, Tuple[str, ...]] = {}       # 结果中文名 -> 组件中文名
        self.craft_table: Dict[Tuple[str, str], str] = {}   # 无序组件对 -> 结果中文名
        for info in self.items.values():
            if not info.composition:
                continue
            comps = []
            ok = True
            for api in info.composition:
                ci = self.items.get(api)
                if ci is None:
                    ok = False
                    break
                comps.append(ci.name)
            if not ok:
                continue
            self.recipes[info.name] = tuple(comps)
            if len(comps) == 2:
                k = tuple(sorted(comps))
                # 冲突时保留非纹章/非冠冕（常规合成表优先），纹章等带特殊标记的另行可查
                if k not in self.craft_table or info.kind == "completed":
                    self.craft_table[k] = info.name

    def resolve(self, name_or_api: Optional[str]) -> Optional[ItemInfo]:
        if not name_or_api:
            return None
        if name_or_api in self.items:
            return self.items[name_or_api]
        if name_or_api in self._by_name:
            return self._by_name[name_or_api]
        return self._by_norm.get(_norm(name_or_api))

    def kind(self, name_or_api: Optional[str]) -> Optional[str]:
        info = self.resolve(name_or_api)
        return info.kind if info else None

    def is_special(self, name_or_api: Optional[str]) -> bool:
        return self.kind(name_or_api) in SPECIAL_KINDS

    def is_equippable(self, name_or_api: Optional[str]) -> bool:
        return self.kind(name_or_api) in EQUIPPABLE_KINDS

    def name(self, api_or_name: Optional[str]) -> Optional[str]:
        info = self.resolve(api_or_name)
        return info.name if info else None

    def recipe(self, name_or_api: Optional[str]) -> Tuple[str, ...]:
        info = self.resolve(name_or_api)
        if not info:
            return ()
        return self.recipes.get(info.name, ())

    def craft(self, a: str, b: str) -> Optional[str]:
        ia, ib = self.resolve(a), self.resolve(b)
        if not ia or not ib:
            return None
        return self.craft_table.get(tuple(sorted((ia.name, ib.name))))

    def by_kind(self, kind: str) -> List[ItemInfo]:
        return [x for x in self.items.values() if x.kind == kind]

    def icon_path(self, name_or_api: str) -> Optional[str]:
        info = self.resolve(name_or_api)
        if not info:
            return None
        p = os.path.join(ICON_DIR, info.api_name + ".png")
        return p if os.path.exists(p) else None


_DB: Optional[ItemDB] = None


def load_db() -> ItemDB:
    global _DB
    if _DB is None:
        _DB = ItemDB()
    return _DB


# ---------------------------------------------------------------------------
# 图标模板匹配
# ---------------------------------------------------------------------------
class ItemRecognizer:
    """官方图标模板匹配（确定性、只读、无自学习）。

    取向：像素空间窗口 cosine。每个图标与候选统一缩到 NORM×NORM 的 BGR 图；为抵抗端游图标的
    "左上角黄色层数角标"（消耗品计数等）叠加，对 4 种相对窗口分别取 cosine 并取最大：
      full [0:1, 0:1]、right [0:1, 0.38:1]、bottom [0.38:1, 0:1]、bottom-right [0.38:1, 0.38:1]
    同一官方图标对应的多个道具（基础/光明版）合并为同一模板组，组名取基础（非 radiant）名，
    radio_equiv 标记组内是否还有光明版兄弟。
    """

    NORM = 32
    WINDOWS = ((0.0, 0.0, 1.0, 1.0), (0.0, 0.38, 1.0, 1.0), (0.38, 0.0, 1.0, 1.0), (0.38, 0.38, 1.0, 1.0),
               (0.55, 0.55, 1.0, 1.0))

    def __init__(self, db: Optional[ItemDB] = None, icon_dir: str = ICON_DIR,
                 tau_accept: float = 0.70, tau_margin: float = 0.045, tau_hi: float = 0.90,
                 tau_floor: float = 0.62):
        self.db = db or load_db()
        self.icon_dir = icon_dir
        # tau_accept: Top1 绝对下限；tau_hi: 高置信直通；tau_margin: 非高置信时 top1-top2 最小差；
        # tau_floor: "是否占用"的匹配下限——低于此值的 crop 判为空槽/非装备栏背景（实测背景噪声 top1 ≤0.57）
        self.tau_accept = float(tau_accept)
        self.tau_margin = float(tau_margin)
        self.tau_hi = float(tau_hi)
        self.tau_floor = float(tau_floor)
        self.calibrated = False   # 本组阈值来自开发期见到的真实帧，尚未在独立图标 GT 集上标定
        self.groups: List[Dict] = []
        self._metas: List[ItemInfo] = []
        self._vecs = None         # (G, W*3*NORM*NORM) float32
        self._build()
        # alt 画风冻结模板包（可选）：命中且非官方同画风 → 强制 unknown（alt_skin=True），绝不给假名
        self.alt_tau = 0.96
        self._alt_vecs = None
        self._alt_ids: List[str] = []
        self._alt_only = None
        self._load_alt_skin()

    def _load_alt_skin(self) -> None:
        p = ALT_SKIN_NPZ
        if not os.path.exists(p):
            return
        try:
            z = np.load(p, allow_pickle=False)
            vecs = np.asarray(z["vecs"], dtype=np.float32)
            ids = [str(x) for x in z["ids"].tolist()]
            alt_only = np.asarray(z["alt_only"]).astype(bool) if "alt_only" in z.files else np.ones(len(ids), bool)
            if vecs.ndim == 2 and vecs.shape[0] == len(ids) and vecs.shape[1] == self._vecs.shape[1]:
                self._alt_vecs, self._alt_ids, self._alt_only = vecs, ids, alt_only
        except Exception:
            self._alt_vecs = None

    # ---- 模板构建 ----
    def _vec(self, bgr: np.ndarray) -> np.ndarray:
        parts = []
        h, w = bgr.shape[:2]
        for x0f, y0f, x1f, y1f in self.WINDOWS:
            x0, y0 = int(round(x0f * w)), int(round(y0f * h))
            x1, y1 = max(x0 + 1, int(round(x1f * w))), max(y0 + 1, int(round(y1f * h)))
            sub = bgr[y0:y1, x0:x1]
            r = cv2.resize(sub, (self.NORM, self.NORM), interpolation=cv2.INTER_AREA).astype(np.float32)
            v = r.reshape(-1) - r.mean()
            n = float(np.linalg.norm(v))
            parts.append(v / n if n > 1e-6 else v)
        return np.concatenate(parts).astype(np.float32)

    def _build(self) -> None:
        by_icon: Dict[str, Dict] = {}
        for info in self.db.items.values():
            p = os.path.join(self.icon_dir, info.api_name + ".png")
            if not os.path.exists(p):
                continue
            if info.icon in by_icon:          # 官方同一张图（如 光明版X 与 X 共用 icon 路径）→ 同一模板组
                by_icon[info.icon]["members"].append(info)
                continue
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                continue
            by_icon[info.icon] = {"icon": p, "img": img, "members": [info]}
        self.groups = []
        self._metas = []
        for _icon_key, g in by_icon.items():
            members = g["members"]
            kinds = {m.kind for m in members}
            base = [m for m in members if m.kind != "radiant"]
            rep = sorted(base or members, key=lambda m: (KIND_ORDER.index(m.kind) if m.kind in KIND_ORDER else 99,
                                                         m.api_name))[0]
            self._metas.append(rep)
            self.groups.append({
                "canonical": rep.name, "api_name": rep.api_name, "kind": rep.kind,
                "radio_equiv": "radiant" in kinds, "members": [m.name for m in members],
                "icon": g["icon"],
            })
        if not self.groups:
            self._vecs = np.zeros((0, 1), np.float32)
            return
        vecs = []
        for g in self.groups:
            img = cv2.imread(g["icon"], cv2.IMREAD_COLOR)
            if img.shape[0] != img.shape[1]:
                s = max(img.shape[:2])
                img = cv2.copyMakeBorder(img, 0, s - img.shape[0], 0, s - img.shape[1], cv2.BORDER_REPLICATE)
            vecs.append(self._vec(img))
        self._vecs = np.stack(vecs, 0)

    # ---- 匹配 ----
    def match_crop(self, crop_bgr: np.ndarray, topk: int = 3) -> List[Tuple[int, float, int]]:
        """返回 [(group_idx, sim, window_idx)] 按 sim 降序。"""
        if self._vecs is None or self._vecs.shape[0] == 0 or crop_bgr is None or crop_bgr.size == 0:
            return []
        v = self._vec(crop_bgr)
        n = len(self.WINDOWS)
        block = len(v) // n
        sims = np.zeros((len(self.groups), n), np.float32)
        for wi in range(n):
            seg = v[wi * block:(wi + 1) * block]
            sims[:, wi] = self._vecs[:, wi * block:(wi + 1) * block] @ seg
        best_win = sims.argmax(1)
        best = sims.max(1)
        order = best.argsort()[::-1][:max(1, topk)]
        return [(int(gi), float(best[gi]), int(best_win[gi])) for gi in order]

    def occupied(self, crop_bgr: np.ndarray) -> bool:
        """装备栏格是否有图标：内区灰度均值/标准差判据（实测标定，见 phase1 报告）。"""
        if crop_bgr is None or crop_bgr.size == 0:
            return False
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        return bool(gray.mean() >= 38.0 and gray.std() >= 14.0)

    def classify_slot(self, img: np.ndarray, slot: int, inner: Optional[Tuple[int, int, int, int]] = None,
                      topk: int = 3) -> Optional[ItemRec]:
        """对整帧 img 的装备格 slot 识别；空槽/非装备栏背景返回 None。"""
        if inner is None:
            from layout import load_layout  # 延迟导入避免环
            inner = load_layout().item_inner_box(slot, img.shape)
        x0, y0, x1, y1 = [int(v) for v in inner]
        x0, y0 = max(0, x0), max(0, y0)
        return self._classify_crop(img[y0:y1, x0:x1], int(slot), topk=topk)

    def _classify_crop(self, crop: np.ndarray, slot: int, topk: int = 3) -> Optional[ItemRec]:
        if crop is None or crop.size == 0 or not self.occupied(crop):
            return None
        m = self.match_crop(crop, topk=topk)
        if not m:
            return None
        gi1, s1, _ = m[0]
        if s1 < self.tau_floor:      # 背景/非装备栏（实测背景噪声 top1 ≤0.57）→ 不算占用
            return None
        # alt(蓝调) 画风冻结模板：命中 alt_only 模板 → 画风=alt，名字未核定 → 强制 unknown（拒识，不出假名）
        alt_sim = 0.0
        if self._alt_vecs is not None and self._alt_vecs.shape[0]:
            v = self._vec(crop)
            n = len(self.WINDOWS)
            block = len(v) // n
            asims = np.zeros((self._alt_vecs.shape[0], n), np.float32)
            for wi in range(n):
                seg = v[wi * block:(wi + 1) * block]
                asims[:, wi] = self._alt_vecs[:, wi * block:(wi + 1) * block] @ seg
            abest = asims.max(1)
            ai = int(abest.argmax())
            alt_sim = float(abest[ai])
            if alt_sim >= self.alt_tau and bool(self._alt_only[ai]):
                top = [(self.groups[gi]["canonical"], round(sim, 4)) for gi, sim, _ in m]
                return ItemRec(slot=slot, name=None, api_name=None, kind=None, sim=s1,
                               second_sim=(m[1][1] if len(m) > 1 else 0.0),
                               margin=(s1 - m[1][1] if len(m) > 1 else s1), accepted=False,
                               radio_equiv=False, top=top, alt_skin=True, alt_sim=alt_sim,
                               reason="alt_skin_unknown:" + self._alt_ids[ai])
        top = [(self.groups[gi]["canonical"], round(sim, 4)) for gi, sim, _ in m]
        s2 = m[1][1] if len(m) > 1 else 0.0
        margin = s1 - s2
        accepted = bool(s1 >= self.tau_accept and (s1 >= self.tau_hi or margin >= self.tau_margin))
        g1 = self.groups[gi1]
        return ItemRec(slot=slot, name=g1["canonical"] if accepted else None,
                       api_name=g1["api_name"] if accepted else None, kind=g1["kind"] if accepted else None,
                       sim=s1, second_sim=s2, margin=margin, accepted=accepted,
                       radio_equiv=bool(g1["radio_equiv"]), top=top, alt_sim=alt_sim,
                       reason="" if accepted else "below_threshold")

    def read_bar(self, img: np.ndarray, layout=None, n_slots: int = 10, inner_fn=None) -> ItemBarReading:
        """读取左侧装备栏 0..9 全部占用槽。"""
        if layout is None:
            from layout import load_layout
            layout = load_layout()
        out: List[ItemRec] = []
        for e in range(n_slots):
            xyxy = inner_fn(e) if inner_fn is not None else layout.item_inner_box(e, img.shape)
            x0, y0, x1, y1 = [int(v) for v in xyxy]
            x0, y0 = max(0, x0), max(0, y0)
            rec = self._classify_crop(img[y0:y1, x0:x1], e)
            if rec is not None:
                out.append(rec)
        return ItemBarReading(items=out, n_occupied=len(out))


def item_kind(name_or_api: Optional[str]) -> Optional[str]:
    return load_db().kind(name_or_api)


def is_special_item(name_or_api: Optional[str]) -> bool:
    return load_db().is_special(name_or_api)


_RECOG: Optional[ItemRecognizer] = None


def load_recognizer() -> ItemRecognizer:
    global _RECOG
    if _RECOG is None:
        _RECOG = ItemRecognizer()
    return _RECOG


def _selftest() -> None:
    db = load_db()
    print("items:", len(db.items), "recipes:", len(db.recipes), "craft_pairs:", len(db.craft_table))
    for nm in ("装备拆卸器", "金制装备拆卸器", "装备重铸器", "英雄复制器", "次级英雄复制器", "微型英雄复制器"):
        print("  special?", nm, db.kind(nm), db.is_special(nm))
    print("  craft 暴风大剑+拳套 ->", db.craft("暴风大剑", "拳套"))
    print("  recipe 无尽之刃 ->", db.recipe("无尽之刃"))
    print("  kind 珠光护手 ->", db.kind("珠光护手"), " 光明版珠光护手 ->", db.kind("光明版珠光护手"))
    rec = load_recognizer()
    print("templates:", len(rec.groups), "radio_equiv:", sum(1 for g in rec.groups if g["radio_equiv"]),
          "calibrated:", rec.calibrated, "tau:", rec.tau_accept, rec.tau_margin, rec.tau_hi)
    if cv2 is not None:
        for p in (r"D:\DSH\tftbot\shots\guard_last.png",):
            if os.path.exists(p):
                img = cv2.imread(p)
                if img is not None:
                    r = rec.read_bar(img)
                    print("  bar", os.path.basename(p), r.as_dict())


if __name__ == "__main__":
    _selftest()
