# -*- coding: utf-8 -*-
"""perception.py —— 单帧感知胶水层（Main 维护）：抓到的 BGR 帧 → PerceivedFrame。

把 Agent A/B 的感知模块按固定顺序串起来：
1. ``OcrReader.read_all``   → HUD（金币/等级/经验/血量/阶段）+ 商店 5 卡；
2. ``ItemRecognizer.read_bar`` → 左侧 10 格装备栏（含 alt 拒识/未过门限 → unknown）；
3. （可选）``OcrReader.read_augment_titles`` → 海克斯三选一标题；
4. （可选，需权重）occupancy provider → ``occ_grid``（board/bench 占用 + orbs）；
5. （可选，需权重）``HeroClassifier.classify_slots`` → 仅对已占用槽分类（双门限，未标定）。

**降级语义（Fail-closed）**：occupancy 权重不存在时 ``occ_grid=None``、cls=None，
``notes`` 里记录 ``degraded:no_occupancy``；Agent 在 live 模式下会因此拒绝下发动作
（见 main.py 的 live 守卫）。本模块自己做任何 I/O 以外的事，不写文件、不点鼠标。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from items import ItemBarReading, load_recognizer  # noqa: F401
from layout import Layout, load_layout
from ocr_reader import HudReading, OcrReader, ShopReading
from state_tracker import parse_slot


@dataclass
class PerceivedFrame:
    ts: float
    hud: Any = None
    shop: Any = None
    item_bar: Any = None
    augment_titles: List[str] = field(default_factory=list)
    occ_grid: Optional[Dict[str, Any]] = None
    cls_results: Optional[Dict[Any, Any]] = None
    frame_state: Dict[str, Any] = field(default_factory=dict)
    screen: str = "unknown"
    timing_ms: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    img: Any = None


class YoloOccupancy:
    """occupancy provider：包 ``vision_yolo.YoloDetector``，输出 ARCH 约定的 occ_grid dict。

    权重不存在时构造即抛 FileNotFoundError（不伪造占用）；只应在真实 mAP 门禁通过后启用。
    """

    def __init__(self, model_path: str, layout: Layout, **yolo_kw: Any):
        from vision_yolo import YoloDetector
        self.layout = layout
        self.det = YoloDetector(model_path, **yolo_kw)

    def __call__(self, img: Any) -> Dict[str, Any]:
        return self.det.map_to_slots(img, self.layout)


def _clean_augment_titles(titles: Any) -> List[str]:
    out: List[str] = []
    for t in titles or []:
        if not isinstance(t, str):
            continue
        s = t.strip()
        if 2 <= len(s) <= 14 and s not in out:
            out.append(s)
    return out


class PerceptionPipeline:
    """抓帧 → PerceivedFrame。所有子组件可注入（测试用假件，线上用真件）。"""

    def __init__(self,
                 layout: Optional[Layout] = None,
                 ocr: Optional[OcrReader] = None,
                 recognizer: Any = None,
                 occupancy: Optional[Callable[[Any], Dict[str, Any]]] = None,
                 classifier: Any = None,
                 *,
                 items_by_uid_fn: Optional[Callable[[], Dict[str, Any]]] = None,
                 want_augment: Optional[bool] = None):
        self.layout = layout or load_layout()
        self.ocr = ocr or OcrReader(layout=self.layout)
        self.recognizer = recognizer if recognizer is not None else load_recognizer()
        self.occupancy = occupancy
        self.classifier = classifier
        self.items_by_uid_fn = items_by_uid_fn
        self.want_augment = want_augment          # None=只在 occ_grid 外的独立判定（默认关）

    def perceive(self, img: Any, *, ts: Optional[float] = None,
                 want_augment: Optional[bool] = None) -> PerceivedFrame:
        t_all = time.time()
        ts = float(ts) if ts is not None else t_all
        timing: Dict[str, float] = {}
        notes: List[str] = []
        pf = PerceivedFrame(ts=ts, img=img)

        # 1) HUD + 商店
        t0 = time.time()
        res = self.ocr.read_all(img)
        hud: HudReading = res["hud"]
        shop: ShopReading = res["shop"]
        timing["ocr_all"] = (time.time() - t0) * 1000.0
        pf.hud, pf.shop = hud, shop

        # 2) 装备栏
        t0 = time.time()
        try:
            bar: ItemBarReading = self.recognizer.read_bar(img, layout=self.layout)
        except Exception as e:  # noqa: BLE001
            bar = ItemBarReading()
            notes.append("item_bar_failed:%s" % type(e).__name__)
        timing["item_bar"] = (time.time() - t0) * 1000.0
        pf.item_bar = bar

        # 3) 海克斯标题（可选，按需才 OCR）
        wa = self.want_augment if want_augment is None else want_augment
        if wa:
            t0 = time.time()
            try:
                titles = self.ocr.read_augment_titles(img)
            except Exception:  # noqa: BLE001
                titles = []
            pf.augment_titles = _clean_augment_titles(titles)
            timing["augment"] = (time.time() - t0) * 1000.0

        # 4) 占用 + 法球（需 YOLO 权重；缺失 → None）
        t0 = time.time()
        if self.occupancy is not None:
            try:
                occ = self.occupancy(img)
                if isinstance(occ, dict):
                    pf.occ_grid = occ
                else:
                    notes.append("occ_provider_bad_return")
            except Exception as e:  # noqa: BLE001
                notes.append("occ_failed:%s" % type(e).__name__)
        else:
            notes.append("degraded:no_occupancy")
        timing["occupancy"] = (time.time() - t0) * 1000.0

        # 5) 英雄分类（只对已占用槽；双门限，未标定默认由 vision_cls 标 calibrated=False）
        t0 = time.time()
        if pf.occ_grid is not None and self.classifier is not None:
            slots: List[Any] = []
            for k in (pf.occ_grid.get("board") or {}):
                s = parse_slot(k, "board")
                if s is not None:
                    slots.append(s)
            for k in (pf.occ_grid.get("bench") or {}):
                s = parse_slot(k, "bench")
                if s is not None:
                    slots.append(s)
            if slots:
                try:
                    pf.cls_results = self.classifier.classify_slots(
                        img, self.layout, getattr(img, "shape", None), slots)
                except Exception as e:  # noqa: BLE001
                    notes.append("cls_failed:%s" % type(e).__name__)
        timing["cls"] = (time.time() - t0) * 1000.0

        # 6) frame_state（executor / tracker 共用的标准帧字典）
        fs: Dict[str, Any] = {}
        if hud is not None:
            fs["gold"] = getattr(hud, "gold", None)
            fs["level"] = getattr(hud, "level", None)
            fs["xp"] = getattr(hud, "xp_cur", None)
            fs["hp"] = getattr(hud, "hp", None)
            fs["stage"] = getattr(hud, "stage", None)
        if shop is not None:
            fs["shop_open"] = bool(getattr(shop, "open", False))
            fs["shop_fingerprint"] = getattr(shop, "fingerprint", "") or ""
            cards = list(getattr(shop, "cards", []) or [])
            fs["shop_cards"] = [
                {"index": getattr(c, "index", i), "name": c.name if c.accepted else None,
                 "raw": getattr(c, "raw", ""), "cost": getattr(c, "cost", 0),
                 "accepted": bool(c.accepted)}
                for i, c in enumerate(cards)
            ]
        # 装备栏：占用槽 → 名字（accepted 才给真名，否则 "unknown"；空槽不出现）
        items_map: Dict[str, str] = {}
        if bar is not None:
            for it in getattr(bar, "items", []) or []:
                nm = getattr(it, "name", None)
                ok = bool(getattr(it, "accepted", False)) and bool(nm)
                items_map[str(getattr(it, "slot", ""))] = nm if ok else "unknown"
            fs["n_items_occupied"] = int(getattr(bar, "n_occupied", len(items_map)))
        fs["items"] = items_map
        if pf.occ_grid is not None:
            fs["occ_grid"] = pf.occ_grid
            bench_occ = pf.occ_grid.get("bench") or {}
            fs["bench_full"] = (len(bench_occ) >= 9)
        if self.items_by_uid_fn is not None:
            try:
                fs["items_by_uid"] = self.items_by_uid_fn()
            except Exception:
                pass
        if pf.cls_results:
            fs["cls_results"] = pf.cls_results

        pf.frame_state = fs
        pf.notes = notes
        timing["total"] = (time.time() - t_all) * 1000.0
        pf.timing_ms = timing

        # 7) 屏幕粗分类（仅作日志/门禁用；不参与点击决策）
        if hud is not None and (getattr(hud, "stage", None) or getattr(hud, "gold", None) is not None
                                or (shop is not None and getattr(shop, "open", False))):
            pf.screen = "ingame"
        else:
            pf.screen = "unknown"
        return pf


def make_perception(layout: Optional[Layout] = None,
                    yolo_weights: Optional[str] = None,
                    cls_weights: Optional[str] = None,
                    cls_meta: Optional[str] = None,
                    **kw: Any) -> PerceptionPipeline:
    """按权重可用性装配：缺权重 → 对应组件为 None（降级 fail-closed，不伪造）。"""
    lay = layout or load_layout()
    occ = None
    cls = None
    notes: List[str] = []
    import os
    if yolo_weights and os.path.isfile(yolo_weights):
        occ = YoloOccupancy(yolo_weights, lay)
    else:
        notes.append("missing:yolo_weights")
    if cls_weights and os.path.isfile(cls_weights):
        from vision_cls import HeroClassifier
        cls = HeroClassifier(cls_weights, cls_meta)
    else:
        notes.append("missing:cls_weights")
    pipe = PerceptionPipeline(layout=lay, occupancy=occ, classifier=cls, **kw)
    setattr(pipe, "degrade_notes", notes)
    return pipe
