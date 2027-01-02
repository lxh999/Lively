# -*- coding: utf-8 -*-
"""layout.py —— 端游感知坐标唯一入口。

读取 `config/layout_pc.yaml`（逻辑 1280x720 坐标），按实际帧尺寸自动缩放。
任何模块（ocr_reader / items / vision_* / state_tracker / executor）都不应再硬编码像素坐标。

约定：
  - frame_shape: (h, w) 或 (h, w, c)，单位像素
  - ROI 一律返回 (x1, y1, x2, y2) 整数像素，右/下为开区间（可直接 img[y1:y2, x1:x2]）
  - 格心返回 (cx, cy) 浮点逻辑缩放后的像素坐标
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Tuple

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_YAML = os.path.join(HERE, "config", "layout_pc.yaml")

LOGICAL_W, LOGICAL_H = 1280, 720


def _shape_hw(frame_shape) -> Tuple[int, int]:
    if frame_shape is None:
        return LOGICAL_H, LOGICAL_W
    if isinstance(frame_shape, (tuple, list)):
        return int(frame_shape[0]), int(frame_shape[1])
    return int(frame_shape[0]), int(frame_shape[1])  # numpy shape


@dataclass
class ShopSlot:
    index: int
    card: Tuple[int, int, int, int]
    name: Tuple[int, int, int, int]
    cost: Tuple[int, int, int, int]
    center: Tuple[float, float]


class Layout:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        lw, lh = cfg.get("logical_size", [LOGICAL_W, LOGICAL_H])
        self.logical_size = (int(lw), int(lh))
        self.logical_w, self.logical_h = self.logical_size

    # ---------- 缩放 ----------
    def scale(self, frame_shape) -> Tuple[float, float]:
        h, w = _shape_hw(frame_shape)
        return w / float(self.logical_w), h / float(self.logical_h)

    def _scale_xy(self, frame_shape):
        return self.scale(frame_shape)

    def pt(self, x: float, y: float, frame_shape=(LOGICAL_H, LOGICAL_W)) -> Tuple[float, float]:
        sx, sy = self._scale_xy(frame_shape)
        return x * sx, y * sy

    def _box(self, x0, y0, x1, y1, frame_shape) -> Tuple[int, int, int, int]:
        sx, sy = self._scale_xy(frame_shape)
        h, w = _shape_hw(frame_shape)
        X0 = max(0, min(w, int(round(x0 * sx))))
        Y0 = max(0, min(h, int(round(y0 * sy))))
        X1 = max(0, min(w, int(round(x1 * sx))))
        Y1 = max(0, min(h, int(round(y1 * sy))))
        if X1 <= X0:
            X1 = min(w, X0 + 1)
        if Y1 <= Y0:
            Y1 = min(h, Y0 + 1)
        return X0, Y0, X1, Y1

    # ---------- HUD / 场景 ROI ----------
    def roi(self, name: str, frame_shape=(LOGICAL_H, LOGICAL_W)) -> Tuple[int, int, int, int]:
        """按名字取 ROI。支持：
        stage/gold/level/xp/hp_col/self_hp_row/timer；
        shop_open；shop_card_i / shop_name_i / shop_cost_i (i=0..4)；
        item_slot_e (e=0..9)；augment_card_i (i=0..2)；accept_btn；result_area。
        """
        hud = self.cfg.get("hud", {})
        if name in hud:
            return self._box(*hud[name], frame_shape)
        shop = self.cfg.get("shop", {})
        if name == "shop_open":
            return self._box(*shop["open_probe"], frame_shape)
        if name == "accept_btn":
            return self._box(*self.cfg["lobby"]["accept_btn"], frame_shape)
        if name == "result_area":
            return self._box(*self.cfg["lobby"]["result_area"], frame_shape)
        if name.startswith("shop_card_"):
            i = int(name.rsplit("_", 1)[1])
            s = self.shop_slot(i, frame_shape)
            return s.card
        if name.startswith("shop_name_"):
            i = int(name.rsplit("_", 1)[1])
            return self.shop_slot(i, frame_shape).name
        if name.startswith("shop_cost_"):
            i = int(name.rsplit("_", 1)[1])
            return self.shop_slot(i, frame_shape).cost
        if name.startswith("item_slot_"):
            e = int(name.rsplit("_", 1)[1])
            ib = self.cfg["item_bar"]
            return self._box(ib["x"], ib["y0"] + ib["dy"] * e, ib["x"] + ib["w"],
                             ib["y0"] + ib["dy"] * e + ib["h"], frame_shape)
        if name.startswith("augment_card_"):
            i = int(name.rsplit("_", 1)[1])
            x0, x1 = self.cfg["augment"]["card_x"][i]
            y0, y1 = self.cfg["augment"]["card_y"]
            return self._box(x0, y0, x1, y1, frame_shape)
        raise KeyError("unknown roi name: %r" % (name,))

    # ---------- 商店 ----------
    def shop_slot(self, i: int, frame_shape=(LOGICAL_H, LOGICAL_W)) -> ShopSlot:
        shop = self.cfg["shop"]
        x0, x1 = shop["card_x"][int(i)]
        cy0, cy1 = shop["card_y"]
        ny0, ny1 = shop["name_y"]
        npx0 = shop.get("name_pad_left", 3)
        npx1 = shop.get("name_pad_right", 42)
        card = self._box(x0, cy0, x1, cy1, frame_shape)
        name = self._box(x0 + npx0, ny0, x1 - npx1, ny1, frame_shape)
        cw = shop.get("cost_w", 40)
        ky0, ky1 = shop.get("cost_y", [688, 716])
        cost = self._box(x1 - cw, ky0, x1, ky1, frame_shape)
        sx, sy = self._scale_xy(frame_shape)
        center = ((x0 + x1) / 2.0 * sx, (cy0 + cy1) / 2.0 * sy)
        return ShopSlot(i, card, name, cost, center)

    def shop_slots(self, frame_shape=(LOGICAL_H, LOGICAL_W)) -> Iterable[ShopSlot]:
        n = len(self.cfg["shop"]["card_x"])
        return [self.shop_slot(i, frame_shape) for i in range(n)]

    # ---------- 棋盘 / 备战席 / 装备栏 格心 ----------
    def board_cell(self, r: int, c: int, frame_shape=(LOGICAL_H, LOGICAL_W)) -> Tuple[float, float]:
        """r ∈ 1..4（r=1 近我方，屏幕下方），c ∈ 1..7（从左到右）。"""
        b = self.cfg["board"]
        if not (1 <= int(r) <= len(b["rows"])) or not (1 <= int(c) <= len(b["cols"])):
            raise ValueError("board cell out of range: r=%r c=%r" % (r, c))
        return self.pt(b["cols"][int(c) - 1], b["rows"][int(r) - 1], frame_shape)

    def all_board_cells(self):
        b = self.cfg["board"]
        return [(r, c) for r in range(1, len(b["rows"]) + 1) for c in range(1, len(b["cols"]) + 1)]

    def bench_slot(self, i: int, frame_shape=(LOGICAL_H, LOGICAL_W)) -> Tuple[float, float]:
        b = self.cfg["bench"]
        if not (0 <= int(i) < len(b["xs"])):
            raise ValueError("bench slot out of range: %r" % (i,))
        return self.pt(b["xs"][int(i)], b["y"], frame_shape)

    def bench_capture_box(self, i: int, frame_shape=(LOGICAL_H, LOGICAL_W)) -> Tuple[int, int, int, int]:
        b = self.cfg["bench"]
        cx = b["xs"][int(i)]
        s = b.get("crop_size", 76) / 2.0
        return self._box(cx - s, b.get("crop_cy", 540) - s, cx + s, b.get("crop_cy", 540) + s, frame_shape)

    def all_bench_slots(self):
        return list(range(len(self.cfg["bench"]["xs"])))

    def item_slot(self, e: int, frame_shape=(LOGICAL_H, LOGICAL_W)) -> Tuple[float, float]:
        ib = self.cfg["item_bar"]
        if not (0 <= int(e) < ib["n"]):
            raise ValueError("item slot out of range: %r" % (e,))
        return self.pt(ib["x"] + ib["w"] / 2.0, ib["y0"] + ib["dy"] * int(e) + ib["h"] / 2.0, frame_shape)

    def item_inner_box(self, e: int, frame_shape=(LOGICAL_H, LOGICAL_W)) -> Tuple[int, int, int, int]:
        """去掉描边后的图标内容区（模板匹配用）。"""
        x0, y0, x1, y1 = self.roi("item_slot_%d" % e, frame_shape)
        ib = self.cfg["item_bar"]
        dx0, dy0, dx1, dy1 = ib.get("inner", [2, 2, -2, -2])
        # inner 使用相对槽框像素的偏移（按整数写法：正数=向内缩进）
        ix0 = x0 + int(dx0)
        iy0 = y0 + int(dy0)
        ix1 = x1 - (ib["w"] - int(dx1)) if dx1 > 0 else x1 + int(dx1)
        iy1 = y1 - (ib["h"] - int(dy1)) if dy1 > 0 else y1 + int(dy1)
        return ix0, iy0, max(ix0 + 1, ix1), max(iy0 + 1, iy1)

    def all_item_slots(self):
        return list(range(self.cfg["item_bar"]["n"]))


_DEFAULT = None


def load_layout(path: str | None = None) -> Layout:
    global _DEFAULT
    if path is None and _DEFAULT is not None:
        return _DEFAULT
    p = path or DEFAULT_YAML
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    lay = Layout(cfg)
    if path is None:
        _DEFAULT = lay
    return lay


if __name__ == "__main__":
    lay = load_layout()
    print("logical", lay.logical_size)
    print("stage", lay.roi("stage"))
    print("gold", lay.roi("gold"), "level", lay.roi("level"), "xp", lay.roi("xp"))
    for s in lay.shop_slots():
        print("card", s.index, s.card, s.name, s.cost, s.center)
    print("board(1,1)", lay.board_cell(1, 1), "board(4,7)", lay.board_cell(4, 7))
    print("bench0", lay.bench_slot(0), "bench8", lay.bench_slot(8))
    for e in (0, 1, 9):
        print("item", e, lay.roi("item_slot_%d" % e), lay.item_slot(e), lay.item_inner_box(e))
    # 2560x1440 缩放校验
    print("2x stage", lay.roi("stage", (1440, 2560)), "2x item0", lay.roi("item_slot_0", (1440, 2560)))
