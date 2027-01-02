# -*- coding: utf-8 -*-
"""ocr_reader.py —— 端游本地确定性 OCR 读数（RapidOCR，零 VLM、零网络、零自学习）。

覆盖：
  - 商店 5 卡名字（官方 S19 弈子名表精确匹配；OCR 错字/残字一律拒识为 None，绝不出假名）
  - HUD：金币 / 等级 / 经验进度 / 阶段
  - 等级-经验上限表交叉校验（den 必在 XP_MAX[level] 或实测变体集合中，否则判不自洽）
  - 自机血量 HP（右侧玩家列表：自机行数字框高度显著大于其它行）
  - 海克斯卡标题（最佳努力）

实现要点（离线实测后的定稿方案）：
  - 所有裁剪坐标来自 layout.py（config/layout_pc.yaml 唯一坐标源）
  - 纯 rec 在 28x720 小字条上会掉字/截断（"奥拉夫"→"奥"），det+rec 稳定；
    为兼顾速度，把多块文本 ROI 竖直拼成一张 canvas（彼此拉开 10px），一次 det+rec 定位+识别，
    再用框中心 y 映射回各 ROI。整帧 HUD 一次 ~150-250ms，商店 5 名一次 ~200-300ms。
  - 商店槽位若 canvas 漏检：先用像素判断是"空槽"还是"有字但漏检"；
    有字则对该槽单卡做多尺度 det+rec 兜底。
  - 读名只读不写任何字典/模板库（无自学习、无落盘）。
"""
from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from layout import Layout, load_layout

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
UNITS_JSON = os.path.join(DATA, "s19_units.json")

# 端游 S19 等级 → 升到下一级所需经验上限（X/Y 中的 Y）。
# 由离线存档帧人工核对（reports/phase1_report.md 记录来源帧）：
#   lv2:2 lv3:6 lv4:10 lv5:20 lv6:36 lv7:60 lv8:68（12-29~01-02 现行版本）
#   变体（已在存档帧中实测出现，如"彩棱/强化符文"影响或旧热修）：lv4:8（12-22）、lv6:34（12-30 11:32~11:36）
#   lv9/lv10 在现有 388 张准备阶段帧中未出现 → 未实测，仅给占位不参与一致性硬校验。
XP_MAX = {1: 2, 2: 2, 3: 6, 4: 10, 5: 20, 6: 36, 7: 60, 8: 68}
XP_MAX_VARIANTS = {3: {4}, 4: {8}, 6: {34}}   # 实帧见过的上限变体（12-21~01-02 存档帧；3级0/4 见 01-01 hudfail_*）
XP_UNVERIFIED = {9, 10}
MAX_LEVEL = 10

_ENGINE_LOCK = threading.Lock()
_ENGINE = None


def _get_engine():
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                from rapidocr_onnxruntime import RapidOCR
                _ENGINE = RapidOCR()
    return _ENGINE


def _norm_text(s: str) -> str:
    """去掉 OCR 常见噪声字符（空白、点号、全角标点）。保留中文/字母/数字/连字符。"""
    if not s:
        return ""
    s = s.replace(" ", "").replace("\u3000", "")
    for ch in ("·", "•", "・", "‧", "∙", ".", "。", ",", "，", "、", "'", '"', ":", "：", "|", "_", "．"):
        s = s.replace(ch, "")
    return s.strip()


# ---------------- 官方名字表（只读加载） ----------------
_UNIT_NAMES: Optional[Dict[str, str]] = None  # normalized -> official name
_UNIT_COST: Optional[Dict[str, int]] = None


def _load_units():
    global _UNIT_NAMES, _UNIT_COST
    if _UNIT_NAMES is None:
        names: Dict[str, str] = {}
        cost: Dict[str, int] = {}
        try:
            with open(UNITS_JSON, encoding="utf-8") as f:
                d = json.load(f)
            for u in d.get("units", []):
                nm = u.get("name") or ""
                if not nm:
                    continue
                names[_norm_text(nm)] = nm
                cost[nm] = int(u.get("cost") or 0)
        except Exception:  # noqa: BLE001
            pass
        _UNIT_NAMES = names
        _UNIT_COST = cost
    return _UNIT_NAMES, _UNIT_COST


def official_unit_names() -> List[str]:
    names, _ = _load_units()
    return sorted(set(names.values()))


def _single_char_names() -> frozenset:
    names, _ = _load_units()
    return frozenset(k for k in names if len(k) == 1)


_SINGLE_CHAR_NAMES = _single_char_names()   # S19 实测：霞 / 烬 / 蔚 / 洛（PP-OCR 单字必漏，走 _single_char_rescue）


def unit_cost(name: str) -> int:
    _, cost = _load_units()
    return int(cost.get(name, 0))


def match_official_unit(raw_text: str) -> Tuple[Optional[str], str]:
    """把 OCR 原文映射到官方弈子名；只接受精确匹配（去掉点号/空白后）。返回 (name|None, reason)。"""
    names, _ = _load_units()
    if not raw_text:
        return None, "empty"
    n = _norm_text(raw_text)
    if not n:
        return None, "empty_after_norm"
    if n in names:
        return names[n], "exact"
    return None, "not_in_official_table"


# ---------------- 数据结构 ----------------
@dataclass
class ShopCard:
    index: int
    raw: str = ""
    name: Optional[str] = None
    score: float = 0.0
    accepted: bool = False
    reason: str = ""
    cost: int = 0
    source: str = ""        # canvas / fallback_s1.5 ...
    has_text: bool = False  # 像素层面是否有白色字迹（区分"空槽"与"漏检"）


@dataclass
class HudReading:
    gold: Optional[int] = None
    gold_raw: str = ""
    level: Optional[int] = None
    level_raw: str = ""
    xp_cur: Optional[int] = None
    xp_max: Optional[int] = None
    xp_raw: str = ""
    xp_consistent: Optional[bool] = None   # True=den 命中现行表/实测变体；False=不自洽；None=无读数
    xp_variant: bool = False
    stage: Optional[str] = None
    stage_raw: str = ""
    gold_source: str = ""     # ocr / tmpl / ""
    gold_tmpl_min_sim: float = 0.0
    notes: List[str] = field(default_factory=list)


@dataclass
class ShopReading:
    open: bool
    cards: List[ShopCard]
    fingerprint: str = ""   # 5 卡名字组合指纹（用于"有效刷新"计数）
    n_named: int = 0


# ---------------- 金币数字模板匹配（单字符 OCR 失效兜底） ----------------
_GOLD_TMPL = None


def _load_gold_templates():
    global _GOLD_TMPL
    if _GOLD_TMPL is None:
        p = os.path.join(DATA, "gold_digits.npz")
        try:
            z = np.load(p)
            _GOLD_TMPL = (z["digits"], z["vecs"].astype(np.float32))
        except Exception:  # noqa: BLE001
            _GOLD_TMPL = (np.array([]), np.zeros((0, 384), np.float32))
    return _GOLD_TMPL


class GoldDigitMatcher:
    """官方字体数字 0-9 的确定性像素模板匹配（模板来自人工核对帧，离线冻结于 data/gold_digits.npz）。
    无自学习、无写入。返回 (digits_str, min_sim, per_digit[(d,sim)])，无法判定时 digits_str=""。"""
    ROI_KEY = "gold_digits"
    NORM_WH = (16, 24)
    TAU_SIM = 0.60

    def __init__(self, layout: Layout):
        self.layout = layout

    def read(self, img) -> Tuple[str, float, List[Tuple[str, float]]]:
        digits, vecs = _load_gold_templates()
        if len(digits) == 0:
            return "", 0.0, []
        x0, y0, x1, y1 = self.layout.roi(self.ROI_KEY, img.shape)
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            return "", 0.0, []
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        m = (gray > 120).astype(np.uint8)
        cnt = m.sum(0)
        cols = np.where(cnt >= 2)[0]
        if len(cols) == 0:
            return "", 0.0, []
        runs = []
        s = cols[0]
        prev = cols[0]
        for c in cols[1:]:
            if c - prev > 1:
                runs.append((int(s), int(prev)))
                s = c
            prev = c
        runs.append((int(s), int(prev)))
        rows = np.where(m[:, :max(r[1] for r in runs) + 1].sum(1) >= 2)[0]
        if len(rows) < 4:
            return "", 0.0, []
        r0, r1 = int(rows.min()), int(rows.max())
        out_digits = []
        per = []
        for a, b in runs:
            if b - a + 1 < 2:
                continue
            c2 = gray[r0:r1 + 1, a:b + 1]
            v = cv2.resize(c2, self.NORM_WH, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            v = v - v.mean()
            n = float(np.linalg.norm(v))
            if n < 1e-6:
                continue
            v = v / n
            sims = vecs @ v
            bi = int(sims.argmax())
            per.append((str(digits[bi]), round(float(sims[bi]), 3)))
        good = [(d, s) for d, s in per if s >= self.TAU_SIM]
        if not good:
            return "", 0.0, per
        return "".join(d for d, _ in good), min(s for _, s in good), per


# ---------------- 读数器 ----------------
class OcrReader:
    def __init__(self, layout: Optional[Layout] = None, engine=None):
        self.layout = layout or load_layout()
        self._engine = engine
        self._gold_matcher = GoldDigitMatcher(self.layout)

    # ---------------- 通用：canvas det+rec ----------------
    @staticmethod
    def _text_pixel_count(bgr: np.ndarray) -> int:
        """统计"白色系文字"像素数（游戏内文字为白/米白低饱和亮色）。"""
        if bgr is None or bgr.size == 0:
            return 0
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = (g > 135) & (hsv[:, :, 1] < 115)
        return int(mask.sum())

    def _canvas_det_rec(self, tiles: List[Tuple[str, np.ndarray]], scale: float = 2.0,
                        gap: int = 10) -> Dict[str, List[dict]]:
        """把多块 (key, bgr) 小图竖直拼 canvas，一次 det+rec，按框中心 y 归到各 key。"""
        out: Dict[str, List[dict]] = {k: [] for k, _ in tiles}
        if not tiles:
            return out
        W = max(t.shape[1] for _, t in tiles)
        H = sum(t.shape[0] for _, t in tiles) + gap * (len(tiles) + 1)
        can = np.zeros((H, W + 12, 3), np.uint8)
        spans = []
        y = gap
        for k, t in tiles:
            can[y:y + t.shape[0], 6:6 + t.shape[1]] = t
            spans.append((k, y, y + t.shape[0]))
            y += t.shape[0] + gap
        up = cv2.resize(can, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        eng = self._engine or _get_engine()
        try:
            res, _ = eng(up, use_det=True, use_cls=False, use_rec=True)
        except Exception:  # noqa: BLE001
            return out
        for it in (res or []):
            try:
                box, txt, sc = it[0], it[1], float(it[2])
            except Exception:  # noqa: BLE001
                continue
            ys = [p[1] / scale for p in box]
            xs = [p[0] / scale for p in box]
            mid = (min(ys) + max(ys)) / 2.0
            # 归到最近的 tile 区间
            best = None
            for k, a, b in spans:
                if a - 3 <= mid <= b + 3:
                    best = k
                    break
            if best is None:
                # 取最近 span 中心
                best = min(spans, key=lambda s: abs((s[1] + s[2]) / 2.0 - mid))[0]
            out[best].append({"text": (txt or "").strip(), "score": sc,
                              "x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys)})
        return out

    def _single_det_rec(self, crop: np.ndarray, scale: float = 2.0) -> Tuple[str, float]:
        """单块图 det+rec（兜底用）。"""
        if crop is None or crop.size == 0:
            return "", 0.0
        eng = self._engine or _get_engine()
        up = crop if scale == 1.0 else cv2.resize(crop, None, fx=scale, fy=scale,
                                                  interpolation=cv2.INTER_CUBIC)
        try:
            res, _ = eng(up, use_det=True, use_cls=False, use_rec=True)
        except Exception:  # noqa: BLE001
            return "", 0.0
        parts = [(it[1].strip(), float(it[2])) for it in (res or []) if len(it) >= 3 and it[1]]
        if not parts:
            return "", 0.0
        # 横向排序拼接（同一条名字被切成两段时）
        parts_sorted = sorted(parts, key=lambda p: -p[1])
        return parts_sorted[0][0], parts_sorted[0][1]

    # ---------------- 商店 ----------------
    def _name_crops(self, img) -> List[np.ndarray]:
        crops = []
        for s in self.layout.shop_slots(img.shape):
            x0, y0, x1, y1 = s.name
            crops.append(img[y0:y1, x0:x1].copy())
        return crops

    def _single_char_rescue(self, crop: np.ndarray) -> Tuple[str, float]:
        """单字名救援：PP-OCR 的 det+rec 对"整个名字条只有一个汉字"（霞/烬/蔚/洛）恒返回空。
        仅当像素上只有一个窄字形（白字掩膜宽 ≤16px）时，裁紧成方形 + 补边，直接用
        text_recognizer 识别；只接受结果落在这 4 个官方单字名里且置信度 ≥0.35，否则返回空。"""
        if crop is None or crop.size == 0:
            return "", 0.0
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        m = (g > 150) & (hsv[:, :, 1] < 120)
        ys, xs = np.where(m)
        if len(xs) == 0:
            return "", 0.0
        bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        if bx1 - bx0 + 1 > 16 or by1 - by0 + 1 > 20:
            return "", 0.0          # 不是一个窄的单个字形
        tight = crop[max(0, by0 - 1):by1 + 2, max(0, bx0 - 1):bx1 + 2]
        h, w = tight.shape[:2]
        bg = int(np.median(g[g < 100])) if (g < 100).any() else 30
        eng = self._engine or _get_engine()
        tr = getattr(eng, "text_recognizer", None)
        if tr is None:
            return "", 0.0
        best_t, best_s = "", 0.0
        for pad in (2, 3, 4):
            S = max(h, w) + 2 * pad
            sq = np.full((S, S, 3), bg, np.uint8)
            sq[(S - h) // 2:(S - h) // 2 + h, (S - w) // 2:(S - w) // 2 + w] = tight
            for sc in (2, 4):
                up = cv2.resize(sq, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
                try:
                    out = tr([up])
                except Exception:  # noqa: BLE001
                    continue
                rec = out[0] if isinstance(out, tuple) else out
                if not rec:
                    continue
                txt, scv = rec[0][0], float(rec[0][1])
                if txt and len(_norm_text(txt)) == 1 and scv > best_s:
                    best_t, best_s = txt.strip(), scv
        if best_t and best_s >= 0.35 and _norm_text(best_t) in _SINGLE_CHAR_NAMES:
            return best_t, best_s
        return "", 0.0

    def read_shop(self, img) -> ShopReading:
        crops = self._name_crops(img)
        n = len(crops)
        # 1) canvas 一次 det+rec
        tiles = [("slot%d" % i, c) for i, c in enumerate(crops)]
        res = self._canvas_det_rec(tiles, scale=2.0)
        cards: List[ShopCard] = []
        named = []
        for i, crop in enumerate(crops):
            dets = res.get("slot%d" % i) or []
            has_text = self._text_pixel_count(crop) >= 45
            c = ShopCard(index=i, has_text=has_text)
            raw, sc, src = "", 0.0, ""
            if dets:
                dets.sort(key=lambda d: -d["score"])
                raw, sc, src = dets[0]["text"], dets[0]["score"], "canvas"
            nm, why = match_official_unit(raw)
            # 2) 如果是漏检 / 识别结果不在官方名表且像素上确有字迹 → 单卡多尺度兜底
            if nm is None and has_text:
                for fb_scale in (1.5, 2.0, 3.0):
                    t2, s2 = self._single_det_rec(crop, fb_scale)
                    if not t2:
                        continue
                    nm2, why2 = match_official_unit(t2)
                    if nm2 is not None:
                        raw, sc, src, nm, why = t2, s2, "fallback_%s" % fb_scale, nm2, why2
                        break
                    if not raw or s2 > sc:
                        raw, sc, src = t2, s2, "fallback_%s" % fb_scale
                        nm, why = nm2, why2
            # 3) 单字名（霞/烬/蔚/洛）PP-OCR det+rec 恒空 → 窄字形专用 rec-only 救援
            if nm is None and has_text:
                t3, s3 = self._single_char_rescue(crop)
                if t3:
                    nm, why = match_official_unit(t3)
                    if nm is not None:
                        raw, sc, src = t3, s3, "singlechar"
            if nm is not None:
                c.name, c.accepted, c.reason, c.cost = nm, True, why, unit_cost(nm)
                named.append(nm)
            else:
                c.name, c.accepted = None, False
                c.reason = why if has_text else "empty_slot"
            c.raw, c.score, c.source = raw, round(float(sc), 3), src
            cards.append(c)
        fp = "|".join((c.name or "?") for c in cards)
        return ShopReading(open=len(named) >= 1, cards=cards, fingerprint=fp, n_named=len(named))

    # ---------------- HUD ----------------
    def read_hud(self, img) -> HudReading:
        lay = self.layout
        keys = ["level", "xp", "gold", "stage"]
        tiles = []
        regions = {}
        for nm in keys:
            x0, y0, x1, y1 = lay.roi(nm, img.shape)
            regions[nm] = img[y0:y1, x0:x1].copy()
            tiles.append((nm, regions[nm]))
        res = self._canvas_det_rec(tiles, scale=2.0)

        def first_text(k):
            ds = res.get(k) or []
            if not ds:
                return "", 0.0
            ds.sort(key=lambda d: -d["score"])
            return ds[0]["text"], ds[0]["score"]

        h = HudReading()
        # level
        l_raw, _ = first_text("level")
        if not re.search(r"\d", l_raw or ""):
            t2, _ = self._single_det_rec(regions["level"], 2.5)
            if t2:
                l_raw = t2
        h.level_raw = l_raw
        m = re.search(r"(\d{1,2})", (l_raw or "").replace(" ", ""))
        if m:
            lv = int(m.group(1))
            if 1 <= lv <= MAX_LEVEL:
                h.level = lv
        # xp
        x_raw, _ = first_text("xp")
        if not re.search(r"\d+\s*/\s*\d+", (x_raw or "").replace(" ", "")):
            t2, _ = self._single_det_rec(regions["xp"], 2.5)
            if t2 and re.search(r"\d", t2):
                x_raw = t2
        h.xp_raw = x_raw
        x_norm = (x_raw or "").replace(" ", "")
        m = re.search(r"(\d+)\s*/\s*(\d+)", x_norm)
        if m:
            cur, mx = int(m.group(1)), int(m.group(2))
            h.xp_cur, h.xp_max = cur, mx
        if h.level is not None and h.xp_max is not None:
            if h.level in XP_MAX:
                if XP_MAX[h.level] == h.xp_max:
                    h.xp_consistent = True
                elif h.xp_max in XP_MAX_VARIANTS.get(h.level, set()):
                    h.xp_consistent = True
                    h.xp_variant = True
                else:
                    h.xp_consistent = False
                    h.notes.append("xp_den_mismatch: lv=%s den=%s expect=%s" %
                                   (h.level, h.xp_max, XP_MAX.get(h.level)))
            elif h.level in XP_UNVERIFIED:
                h.xp_consistent = None
                h.notes.append("xp_table_unverified_for_level_%s" % h.level)
        # gold
        g_raw, _ = first_text("gold")
        g_digits = re.sub(r"[^\d]", "", g_raw or "")
        oct_val = int(g_digits) if (g_digits and len(g_digits) <= 3 and 0 <= int(g_digits) <= 999) else None
        tm_str, tm_min_sim, _tm_per = self._gold_matcher.read(img)
        tm_val = int(tm_str) if (tm_str and len(tm_str) <= 3) else None
        h.gold_tmpl_min_sim = round(float(tm_min_sim), 3)
        if oct_val is None and tm_val is None:
            # 极少数情况 canvas 漏检两位以上数字：单独 det+rec 再试一次
            t2, _ = self._single_det_rec(regions["gold"], 3.0)
            g2 = re.sub(r"[^\d]", "", t2 or "")
            if g2 and len(g2) <= 3:
                oct_val, g_raw = int(g2), t2
        if oct_val is not None:
            h.gold, h.gold_source = oct_val, "ocr"
            if tm_val is not None and tm_val != oct_val:
                h.notes.append("gold_mismatch: ocr=%d tmpl=%d" % (oct_val, tm_val))
            if tm_str and tm_val == oct_val:
                g_raw = tm_str  # 规范化 raw
        elif tm_val is not None:
            h.gold, h.gold_source, g_raw = tm_val, "tmpl", tm_str
        h.gold_raw = g_raw
        # stage
        s_raw, _ = first_text("stage")
        h.stage_raw = s_raw
        m = re.search(r"(\d)\s*[-—–~]\s*(\d)", s_raw or "")
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if 1 <= a <= 9 and 1 <= b <= 9:
                h.stage = "%d-%d" % (a, b)
        return h

    # ---------------- 自机 HP ----------------
    def read_hp(self, img) -> Tuple[Optional[int], str]:
        x0, y0, x1, y1 = self.layout.roi("hp_col", img.shape)
        reg = img[y0:y1, x0:x1]
        eng = self._engine or _get_engine()
        sc = 2.0
        up = cv2.resize(reg, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        try:
            res, _ = eng(up, use_det=True, use_cls=False, use_rec=True)
        except Exception:  # noqa: BLE001
            return None, ""
        nums = []
        W = float(x1 - x0)
        for it in (res or []):
            try:
                box, txt = it[0], (it[1] or "").strip()
            except Exception:  # noqa: BLE001
                continue
            if not re.fullmatch(r"\d{1,3}", txt):
                continue
            v = int(txt)
            if not (1 <= v <= 100):
                continue
            xs = [p[0] / sc for p in box]
            ys = [p[1] / sc for p in box]
            if min(xs) < 0.55 * W:
                continue
            nums.append(((max(ys) - min(ys)), v, txt))
        if not nums:
            return None, ""
        nums.sort(key=lambda t: -t[0])
        return nums[0][1], nums[0][2]

    # ---------------- 海克斯卡标题（最佳努力） ----------------
    def read_augment_titles(self, img) -> List[Tuple[str, float]]:
        out = []
        for i in range(3):
            x0, y0, x1, y1 = self.layout.roi("augment_card_%d" % i, img.shape)
            reg = img[y0:y1, x0:x1]
            eng = self._engine or _get_engine()
            up = cv2.resize(reg, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            try:
                res, _ = eng(up, use_det=True, use_cls=False, use_rec=True)
            except Exception:  # noqa: BLE001
                res = []
            boxes = []
            for it in (res or []):
                try:
                    box, txt, sc = it[0], (it[1] or "").strip(), float(it[2])
                except Exception:  # noqa: BLE001
                    continue
                if txt:
                    boxes.append((min(p[1] for p in box), min(p[0] for p in box), txt, sc))
            boxes.sort()
            if boxes:
                out.append((boxes[0][2], boxes[0][3]))
            else:
                out.append(("", 0.0))
        return out

    # ---------------- 便捷汇总 ----------------
    def read_all(self, img) -> dict:
        hud = self.read_hud(img)
        shop = self.read_shop(img)
        hp, hp_raw = self.read_hp(img)
        hud.hp, hud.hp_raw = hp, hp_raw
        return {"hud": hud, "shop": shop}


if __name__ == "__main__":
    import sys
    r = OcrReader()
    for p in sys.argv[1:]:
        im = cv2.imread(p)
        res = r.read_all(im)
        h, s = res["hud"], res["shop"]
        print(os.path.basename(p), "hud:", h.gold, h.level, (h.xp_cur, h.xp_max), h.xp_consistent, h.stage, "hp", h.hp, h.notes)
        print("   shop:", s.open, [(c.name or c.raw) for c in s.cards])
