# -*- coding: utf-8 -*-
"""统一的端游页面阶段分类器（离线 CPU / 纯几何特征 + 可选 OCR）。

输出类别：
    settlement / prep / combat / augment / carousel / loading / unknown

设计原则：
1. 所有阈值和 ROI 都来自 config/layout_pc.yaml 的 ``page_classifier`` 段；
2. 几何信号优先于 OCR，OCR 失败时结算页/海克斯/选秀/黑屏仍可判别；
3. 每个命中或未命中的弱信号都进入 ``signals``，便于审计与评测；
4. 本模块只读图片和布局配置，不操作鼠标键盘，也不启动任何外部服务。
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:  # 作为包内模块运行时
    from .layout import Layout, load_layout
    from .ocr_reader import OcrReader
except ImportError:  # 测试/脚本把包根目录加入 sys.path 时
    from layout import Layout, load_layout
    from ocr_reader import OcrReader

PAGE_TYPES = (
    "settlement",
    "prep",
    "combat",
    "augment",
    "carousel",
    "loading",
    "unknown",
)

# manifest 中人工阶段标签到线上七分类的归一化。
# augment_tooltip_or_aftermath 是“海克斯事件后的提示/结算附近状态”，不是三选一面板；
# 评测时同时保留 raw label，避免把事件标签误写成面板视觉标签。
LABEL_NORMALIZATION = {
    "settlement": "settlement",
    "prep": "prep",
    "combat": "combat",
    "augment_cards": "augment",
    "augment_tooltip_or_aftermath": "augment_aftermath",
    "carousel": "carousel",
    "transition_black": "loading",
    "loading": "loading",
    "unlabeled": "unlabeled",
    None: "unlabeled",
}

_CN_NUM = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "1": 1, "2": 2,
    "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
}


def normalize_text(text: Optional[str]) -> str:
    """去掉空白和常见 OCR 噪声中的空格；不做繁简转换，因为样本均为简体中文。"""
    if not text:
        return ""
    return re.sub(r"\s+", "", str(text))


def rank_number_from_text(text: str) -> Optional[int]:
    """从“第六名 / 第6名”等 OCR 文本提取名次；无法提取时返回 None。"""
    norm = normalize_text(text)
    m = re.search(r"第\s*([一二两三四五六七八1-8])\s*名", norm)
    if not m:
        return None
    return _CN_NUM.get(m.group(1))


def _as_bgr(image: Any) -> np.ndarray:
    if isinstance(image, (str, bytes, os.PathLike)):
        path = os.fspath(image)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError("cannot read image: %s" % path)
        return img
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image
    raise TypeError("unsupported image type: %r" % type(image))


class PageClassifier:
    """根据一帧全屏游戏截图输出页面类型、置信度、分数和可解释信号。"""

    def __init__(self, layout: Optional[Layout] = None,
                 ocr_reader: Optional[OcrReader] = None,
                 thresholds: Optional[Dict[str, float]] = None):
        self.layout = layout or load_layout()
        self.ocr_reader = ocr_reader
        cfg = (self.layout.cfg or {}).get("page_classifier", {}) or {}
        self.rois = dict(cfg.get("rois", {}) or {})
        self.thresholds = {
            **self._default_thresholds(),
            **(cfg.get("thresholds", {}) or {}),
            **(thresholds or {}),
        }

    @staticmethod
    def _default_thresholds() -> Dict[str, float]:
        return {
            "settlement_button_blue": 0.10,
            "settlement_button_area_logical": 700.0,
            "settlement_band_count": 6,
            "settlement_band_coverage": 0.55,
            "settlement_band_gray": 98.0,
            "settlement_lattice_count": 6,
            "settlement_lattice_score": 0.62,
            "settlement_rank_count": 4,
            "settlement_edge_peak": 34.0,
            "settlement_edge_count": 6,
            "loading_dark_fraction": 0.82,
            "loading_mean": 48.0,
            "augment_purple_mean": 0.10,
            "augment_purple_cards": 2,
            "augment_card_dark_mean": 0.42,
            "carousel_neon_fraction": 0.012,
            "carousel_button_border": 0.055,
            "carousel_warm_fraction": 0.42,
            "combat_red_bars": 2,
            "prep_shop_text_px": 1100.0,
            "prep_shop_glyph_count": 12,
            "prep_shop_glyph_pixels": 450.0,
            "prep_sell_dark_fraction": 0.72,
            "prep_blue_grid_fraction": 0.014,
        }

    # ---------------- 基础图像工具 ----------------
    def _shape(self, image: Any) -> Tuple[int, int]:
        if isinstance(image, (tuple, list)):
            return int(image[0]), int(image[1])
        return int(image.shape[0]), int(image.shape[1])

    def _scale(self, img: np.ndarray) -> float:
        h, w = self._shape(img)
        return w / float(self.layout.logical_w)

    def roi(self, name: str, img: np.ndarray) -> Tuple[int, int, int, int]:
        """读取 page_classifier.rois；未知旧 ROI 回退到 layout.roi。"""
        h, w = self._shape(img)
        if name in self.rois:
            x0, y0, x1, y1 = self.rois[name]
            return self.layout._box(x0, y0, x1, y1, (h, w))
        return self.layout.roi(name, (h, w))

    def crop(self, img: np.ndarray, name: str) -> np.ndarray:
        x0, y0, x1, y1 = self.roi(name, img)
        if x1 <= x0 or y1 <= y0:
            return np.zeros((1, 1, 3), dtype=np.uint8)
        return img[y0:y1, x0:x1]

    @staticmethod
    def _hsv(img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    @staticmethod
    def _gray(img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _mask_fraction(mask: np.ndarray) -> float:
        if mask is None or mask.size == 0:
            return 0.0
        return float(np.count_nonzero(mask)) / float(mask.size)

    def _color_mask(self, hsv: np.ndarray, lower: Sequence[int],
                    upper: Sequence[int]) -> np.ndarray:
        return cv2.inRange(hsv, np.array(lower, dtype=np.uint8),
                           np.array(upper, dtype=np.uint8))

    def _components(self, mask: np.ndarray, min_area: float,
                    max_area: Optional[float] = None,
                    min_w: Optional[float] = None,
                    max_w: Optional[float] = None,
                    min_h: Optional[float] = None,
                    max_h: Optional[float] = None,
                    min_aspect: Optional[float] = None,
                    max_aspect: Optional[float] = None
                    ) -> List[Dict[str, float]]:
        """返回符合尺寸/面积/宽高比的连通域（坐标为原图像素）。"""
        if mask is None or mask.size == 0:
            return []
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        out: List[Dict[str, float]] = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < min_area or (max_area is not None and area > max_area):
                continue
            if min_w is not None and w < min_w:
                continue
            if max_w is not None and w > max_w:
                continue
            if min_h is not None and h < min_h:
                continue
            if max_h is not None and h > max_h:
                continue
            aspect = w / max(1, h)
            if min_aspect is not None and aspect < min_aspect:
                continue
            if max_aspect is not None and aspect > max_aspect:
                continue
            out.append({
                "x": float(x), "y": float(y), "w": float(w), "h": float(h),
                "area": float(area), "cx": float(centroids[i][0]),
                "cy": float(centroids[i][1]), "aspect": float(aspect),
            })
        return out

    @staticmethod
    def _white_text_pixels(bgr: np.ndarray) -> int:
        if bgr is None or bgr.size == 0:
            return 0
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = (gray > 135) & (hsv[:, :, 1] < 115)
        return int(np.count_nonzero(mask))

    @staticmethod
    def _text_glyphs(bgr: np.ndarray, scale: float) -> Tuple[int, int]:
        """返回小尺寸白色文字笔画连通域数量及总像素。

        亮石板、大按钮和大块高光通常形成超大连通域；商店名/出售文案是大量
        小笔画。该统计比单纯白色像素总数更抗结算页背景干扰。
        """
        if bgr is None or bgr.size == 0:
            return 0, 0
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = ((gray > 132) & (hsv[:, :, 1] < 125)).astype(np.uint8) * 255
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        count = 0
        pixels = 0
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if (10 * scale <= area <= 360 * scale * scale
                    and 3 * scale <= w <= 34 * scale
                    and 5 * scale <= h <= 30 * scale
                    and 0.25 <= w / max(1, h) <= 4.2):
                count += 1
                pixels += area
        return count, pixels

    def _periodic_row_lattice(self, gray: np.ndarray, scale: float) -> Dict[str, float]:
        """在可能的 8 行名次网格上搜索行中心，返回命中行数和间距。"""
        if gray is None or gray.size == 0:
            return {"count": 0, "spacing": 0.0, "start": 0.0, "score": 0.0}
        h = gray.shape[0]
        best = {"count": 0, "spacing": 0.0, "start": 0.0, "score": 0.0}
        strip = max(10, int(17 * scale))
        # 逻辑坐标范围：首行约 58-88，行距约 54-68；允许一两个 OCR/高亮造成的间隙。
        for start_logical in np.linspace(58, 90, 17):
            start = int(start_logical * scale)
            for spacing_logical in np.linspace(54, 68, 15):
                spacing = spacing_logical * scale
                centers = [start + i * spacing for i in range(8)]
                if centers[-1] >= h:
                    continue
                hits = 0
                dark_values = []
                for cy in centers:
                    cy_i = int(round(float(cy)))
                    y0, y1 = max(0, cy_i - strip), min(h, cy_i + strip)
                    if y1 <= y0:
                        continue
                    frac = float((gray[y0:y1] < 108).mean())
                    dark_values.append(frac)
                    if frac >= 0.40:
                        hits += 1
                if hits > best["count"] or (
                    hits == best["count"] and float(np.mean(dark_values)) > best["score"]
                ):
                    best = {
                        "count": hits,
                        "spacing": spacing_logical,
                        "start": start_logical,
                        "score": float(np.mean(dark_values)) if dark_values else 0.0,
                    }
        return best

    def _horizontal_bands(self, gray: np.ndarray, scale: float,
                          threshold: int = 128,
                          coverage: float = 0.42,
                          min_h_logical: float = 20.0,
                          max_h_logical: float = 82.0,
                          merge_gap_logical: float = 8.0
                          ) -> List[Dict[str, float]]:
        """统计横向暗色条目带。

        结算页每一行是半透明深色/高亮条；用“一行中暗像素占比”而不是固定颜色，
        可兼容第 6 名的金色高亮条。
        """
        if gray is None or gray.size == 0:
            return []
        row_frac = (gray < threshold).mean(axis=1)
        active = row_frac >= coverage
        raw: List[Tuple[int, int]] = []
        i = 0
        while i < len(active):
            if not active[i]:
                i += 1
                continue
            j = i
            while j < len(active) and active[j]:
                j += 1
            if (j - i) >= min_h_logical * scale:
                raw.append((i, j))
            i = j
        # 合并被文字/头像切断的小间隙
        merged: List[List[int]] = []
        gap_px = merge_gap_logical * scale
        for a, b in raw:
            if merged and a - merged[-1][1] <= gap_px:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        bands = []
        for a, b in merged:
            h = b - a
            if h > max_h_logical * scale:
                continue
            seg = row_frac[a:b]
            bands.append({
                "y0": a / scale, "y1": b / scale, "height": h / scale,
                "dark_fraction": float(seg.mean()) if len(seg) else 0.0,
                "max_fraction": float(seg.max()) if len(seg) else 0.0,
            })
        return bands

    def _vertical_edge_peaks(self, gray: np.ndarray, scale: float,
                             threshold: float) -> int:
        if gray is None or gray.size == 0:
            return 0
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        profile = np.abs(gy).mean(axis=1)
        kernel = np.ones(5, dtype=np.float32) / 5.0
        profile = cv2.filter2D(profile, -1, kernel).reshape(-1)
        min_dist = max(18, int(24 * scale))
        # 贪心非极大抑制：横向条目上下沿可能形成成对峰，只保留局部最强位置。
        candidates = [
            (float(profile[y]), y) for y in range(1, len(profile) - 1)
            if profile[y] >= threshold and profile[y] >= profile[y - 1]
            and profile[y] >= profile[y + 1]
        ]
        candidates.sort(reverse=True)
        kept: List[int] = []
        for _, y in candidates:
            if all(abs(y - k) >= min_dist for k in kept):
                kept.append(y)
        return len(kept)

    def _hollow_button(self, img: np.ndarray, scale: float) -> Dict[str, float]:
        """检测右下/底部带亮青色描边、内部较暗的矩形按钮。"""
        if img is None or img.size == 0:
            return {"border_fraction": 0.0, "interior_dark": 0.0, "area": 0.0}
        hsv = self._hsv(img)
        cyan = self._color_mask(hsv, (85, 105, 115), (108, 255, 255))
        h, w = cyan.shape
        t = max(3, int(4 * scale))
        border = np.zeros_like(cyan)
        border[:t, :] = 255
        border[-t:, :] = 255
        border[:, :t] = 255
        border[:, -t:] = 255
        border_frac = self._mask_fraction(cv2.bitwise_and(cyan, border))
        gray = self._gray(img)
        inner = gray[t:max(t + 1, h - t), t:max(t + 1, w - t)]
        interior_dark = float((inner < 90).mean()) if inner.size else 0.0
        comps = self._components(
            cyan, min_area=120 * scale * scale,
            max_area=12000 * scale * scale,
            min_w=30 * scale, max_w=240 * scale,
            min_h=12 * scale, max_h=80 * scale,
            min_aspect=1.2, max_aspect=8.0,
        )
        area = max((c["area"] / (scale * scale) for c in comps), default=0.0)
        return {
            "border_fraction": border_frac,
            "interior_dark": interior_dark,
            "area": area,
        }

    # ---------------- 几何特征 ----------------
    def extract_features(self, image: Any) -> Dict[str, Any]:
        img = _as_bgr(image)
        scale = self._scale(img)
        h, w = self._shape(img)
        hsv = self._hsv(img)
        gray = self._gray(img)

        def crop(name: str) -> np.ndarray:
            return self.crop(img, name)

        def frac(name: str, lower, upper) -> float:
            return self._mask_fraction(self._color_mask(self._hsv(crop(name)), lower, upper))

        features: Dict[str, Any] = {"width": w, "height": h, "scale": scale}

        # 全局/中央黑屏
        features["global_mean"] = float(gray.mean())
        features["global_std"] = float(gray.std())
        center = crop("loading_center")
        cg = self._gray(center)
        features["center_dark_fraction"] = float((cg < 55).mean()) if cg.size else 0.0
        features["center_mean"] = float(cg.mean()) if cg.size else 0.0

        # 结算页：横向条目带、名次徽章、右下按钮、顶部文字像素
        rows_img = crop("settlement_rows")
        rows_gray = self._gray(rows_img)
        bands = self._horizontal_bands(
            rows_gray, scale,
            threshold=int(self.thresholds["settlement_band_gray"]),
            coverage=self.thresholds["settlement_band_coverage"],
            min_h_logical=20, max_h_logical=82, merge_gap_logical=9,
        )
        lattice = self._periodic_row_lattice(rows_gray, scale)
        features["settlement_band_count"] = len(bands)
        features["settlement_lattice"] = lattice
        features["settlement_lattice_count"] = int(lattice["count"])
        features["settlement_bands"] = [
            {k: round(v, 2) for k, v in b.items()} for b in bands
        ]
        edge_roi = crop("settlement_rows")
        features["settlement_edge_peaks"] = self._vertical_edge_peaks(
            self._gray(edge_roi), scale, self.thresholds["settlement_edge_peak"]
        )
        rank_img = crop("settlement_rank_badges")
        rank_hsv = self._hsv(rank_img)
        saturated = (
            ((rank_hsv[:, :, 1] > 75) & (rank_hsv[:, :, 2] > 80))
            .astype(np.uint8) * 255
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        saturated = cv2.morphologyEx(saturated, cv2.MORPH_CLOSE, kernel)
        rank_comps = self._components(
            saturated,
            min_area=220 * scale * scale,
            max_area=5200 * scale * scale,
            min_w=14 * scale, max_w=58 * scale,
            min_h=14 * scale, max_h=58 * scale,
            min_aspect=0.55, max_aspect=1.8,
        )
        features["settlement_rank_count"] = len(rank_comps)
        features["settlement_rank_components"] = [
            {k: round(v, 1) for k, v in c.items()} for c in rank_comps[:12]
        ]
        button_img = crop("settlement_button")
        btn_hsv = self._hsv(button_img)
        blue_mask = self._color_mask(btn_hsv, (92, 95, 105), (116, 255, 255))
        features["settlement_button_blue_fraction"] = self._mask_fraction(blue_mask)
        btn_comps = self._components(
            blue_mask, min_area=250 * scale * scale,
            max_area=20000 * scale * scale,
            min_w=35 * scale, max_w=240 * scale,
            min_h=18 * scale, max_h=80 * scale,
            min_aspect=1.2, max_aspect=7.0,
        )
        features["settlement_button_area"] = max(
            (c["area"] / (scale * scale) for c in btn_comps), default=0.0
        )

        # 海克斯三选一：三张深色卡面 + 紫色霓虹框
        aug_purples, aug_darks, aug_card_hits = [], [], 0
        for i in range(3):
            x0, y0, x1, y1 = self.layout.roi("augment_card_%d" % i, img.shape)
            card = img[y0:y1, x0:x1]
            ch = self._hsv(card)
            pm = self._color_mask(ch, (122, 45, 55), (158, 255, 255))
            purple = self._mask_fraction(pm)
            dark = float((self._gray(card) < 72).mean()) if card.size else 0.0
            aug_purples.append(purple)
            aug_darks.append(dark)
            if purple >= self.thresholds["augment_purple_mean"] * 0.65 and dark >= 0.35:
                aug_card_hits += 1
        features["augment_purple_mean"] = float(np.mean(aug_purples)) if aug_purples else 0.0
        features["augment_purple_per_card"] = [round(v, 4) for v in aug_purples]
        features["augment_dark_mean"] = float(np.mean(aug_darks)) if aug_darks else 0.0
        features["augment_card_count"] = aug_card_hits

        # 选秀：环形舞台的紫色霓虹、暖色光束、底部空心确认按钮、青色光圈
        left = crop("carousel_left_neon")
        right = crop("carousel_right_neon")
        bottom = crop("carousel_bottom_neon")
        def neon_fraction(im: np.ndarray) -> float:
            return self._mask_fraction(
                self._color_mask(self._hsv(im), (124, 70, 90), (158, 255, 255))
            )
        lf, rf, bf = neon_fraction(left), neon_fraction(right), neon_fraction(bottom)
        features["carousel_neon_left"] = lf
        features["carousel_neon_right"] = rf
        features["carousel_neon_bottom"] = bf
        features["carousel_neon_fraction"] = float(np.mean([lf, rf, bf]))
        features["carousel_neon_regions"] = int(sum(
            v >= self.thresholds["carousel_neon_fraction"] for v in (lf, rf, bf)
        ))
        board = crop("board_center")
        board_hsv = self._hsv(board)
        warm = (
            ((board_hsv[:, :, 0] <= 28) | (board_hsv[:, :, 0] >= 165))
            & (board_hsv[:, :, 1] > 90) & (board_hsv[:, :, 2] > 105)
        )
        features["carousel_warm_fraction"] = float(warm.mean())
        cyan_board = self._color_mask(board_hsv, (84, 70, 115), (106, 255, 255))
        features["carousel_cyan_fraction"] = self._mask_fraction(cyan_board)
        carousel_btn = self._hollow_button(crop("carousel_button"), scale)
        features["carousel_button_border"] = carousel_btn["border_fraction"]
        features["carousel_button_interior_dark"] = carousel_btn["interior_dark"]
        features["carousel_button_area"] = carousel_btn["area"]

        # 战斗：红色敌方血条（细长水平连通域）
        red_mask = cv2.inRange(board_hsv, np.array([0, 95, 90], np.uint8),
                               np.array([10, 255, 255], np.uint8))
        red_mask |= cv2.inRange(board_hsv, np.array([170, 95, 90], np.uint8),
                                np.array([179, 255, 255], np.uint8))
        red_bars = self._components(
            red_mask,
            min_area=42 * scale * scale,
            max_area=950 * scale * scale,
            min_w=24 * scale, max_w=115 * scale,
            min_h=3 * scale, max_h=14 * scale,
            min_aspect=2.4, max_aspect=18.0,
        )
        features["combat_red_bar_count"] = len(red_bars)

        # 青色伤害数字/治疗数字通常是小而高饱和的连通域；黄色技能特效较多，
        # 不作为主要证据，只在 OCR/血条之外保留低权重的青色笔画统计。
        damage_masks = [
            self._color_mask(board_hsv, (84, 120, 140), (105, 255, 255)),
        ]
        damage_count = 0
        for dmask in damage_masks:
            damage_comps = self._components(
                dmask,
                min_area=18 * scale * scale,
                max_area=320 * scale * scale,
                min_w=4 * scale, max_w=42 * scale,
                min_h=7 * scale, max_h=28 * scale,
                min_aspect=0.45, max_aspect=4.5,
            )
            damage_count += len(damage_comps)
        features["damage_number_score"] = float(damage_count)

        # 备战：商店白字、出售面板、蓝色六边形棋盘/备战席描边、绿色友军血条
        shop = crop("shop_names")
        features["shop_text_pixels"] = float(self._white_text_pixels(shop))
        glyph_count, glyph_pixels = self._text_glyphs(shop, scale)
        features["shop_glyph_count"] = float(glyph_count)
        features["shop_glyph_pixels"] = float(glyph_pixels)
        sell = crop("sell_text")
        sell_gray = self._gray(sell)
        features["sell_panel_dark_fraction"] = float((sell_gray < 58).mean()) if sell_gray.size else 0.0
        features["sell_text_pixels"] = float(self._white_text_pixels(sell))
        sell_glyph_count, sell_glyph_pixels = self._text_glyphs(sell, scale)
        features["sell_glyph_count"] = float(sell_glyph_count)
        features["sell_glyph_pixels"] = float(sell_glyph_pixels)
        blue_grid = self._color_mask(board_hsv, (88, 70, 110), (106, 255, 255))
        features["prep_blue_grid_fraction"] = self._mask_fraction(blue_grid)
        green_mask = self._color_mask(board_hsv, (45, 80, 70), (85, 255, 255))
        green_bars = self._components(
            green_mask,
            min_area=35 * scale * scale, max_area=1200 * scale * scale,
            min_w=20 * scale, max_w=105 * scale,
            min_h=3 * scale, max_h=13 * scale, min_aspect=2.2,
        )
        features["prep_green_bar_count"] = len(green_bars)

        top = crop("top_hud_text")
        features["hud_text_pixels"] = float(self._white_text_pixels(top))
        features["hud_context"] = bool(
            features["hud_text_pixels"] >= 25
            and features["center_dark_fraction"] < 0.82
        )
        return features

    # ---------------- 可选 OCR ----------------
    def extract_ocr(self, image: Any,
                    reader: Optional[OcrReader] = None) -> Dict[str, Any]:
        """对少量关键 ROI 做一次拼接 OCR；任何失败都返回 error，不阻断几何分类。"""
        img = _as_bgr(image)
        reader = reader or self.ocr_reader
        if reader is None:
            try:
                reader = OcrReader(self.layout)
            except Exception as exc:  # noqa: BLE001
                return {"enabled": False, "text": "", "tiles": {}, "error": repr(exc)}

        tile_names = [
            "settlement_title", "settlement_button", "phase_banner",
            "augment_text", "shop_names", "sell_text",
        ]
        tiles: List[Tuple[str, np.ndarray]] = []
        for name in tile_names:
            try:
                tiles.append((name, self.crop(img, name)))
            except Exception:  # noqa: BLE001
                continue
        try:
            raw = reader._canvas_det_rec(tiles, scale=2.0)
        except Exception as exc:  # noqa: BLE001
            return {"enabled": False, "text": "", "tiles": {}, "error": repr(exc)}

        parsed: Dict[str, Any] = {}
        all_text: List[str] = []
        for name, _ in tiles:
            boxes = raw.get(name, []) or []
            texts = [str(b.get("text", "")).strip() for b in boxes if b.get("text")]
            joined = " ".join(texts)
            score = max((float(b.get("score", 0.0)) for b in boxes), default=0.0)
            parsed[name] = {"text": joined, "score": round(score, 4),
                            "boxes": [
                                {k: (round(float(v), 3) if isinstance(v, (int, float, np.floating)) else v)
                                 for k, v in b.items()}
                                for b in boxes[:8]
                            ]}
            if joined:
                all_text.append(joined)
        return {
            "enabled": True,
            "text": normalize_text(" ".join(all_text)),
            "raw_text": " ".join(all_text),
            "tiles": parsed,
        }

    # ---------------- 信号装配 ----------------
    @staticmethod
    def _signal(signals: List[Dict[str, Any]], name: str, hit: bool,
                weight: float, value: Any, detail: str = "") -> None:
        signals.append({
            "name": name,
            "hit": bool(hit),
            "weight": float(weight),
            "value": value,
            "score": float(weight) if hit else 0.0,
            "detail": detail,
        })

    def _text_hit(self, ocr: Dict[str, Any], patterns: Iterable[str]) -> Tuple[bool, str]:
        text = normalize_text((ocr or {}).get("text", ""))
        for pat in patterns:
            m = re.search(pat, text)
            if m:
                return True, m.group(0)
        return False, ""

    @staticmethod
    def _cjk_count(text: str) -> int:
        return len(re.findall(r"[\u4e00-\u9fff]", normalize_text(text or "")))

    def classify(self, image: Any,
                 features: Optional[Dict[str, Any]] = None,
                 ocr: Optional[Dict[str, Any]] = None,
                 ocr_mode: str = "never") -> Dict[str, Any]:
        """分类一帧。

        ocr_mode="never" 时只使用几何特征；"auto" 时若未传 ocr 则尝试 OCR；
        评测脚本通常预先提取并缓存 OCR，然后把结果通过 ``ocr`` 传入。
        """
        if features is None:
            features = self.extract_features(image)
        if ocr is None and ocr_mode == "auto":
            ocr = self.extract_ocr(image)
        if ocr is None:
            ocr = {"enabled": False, "text": "", "tiles": {}}

        signals: List[Dict[str, Any]] = []
        scores: Dict[str, float] = {k: 0.0 for k in PAGE_TYPES if k != "unknown"}
        threshold = self.thresholds

        def add(cls: str, name: str, hit: bool, weight: float,
                value: Any, detail: str = "") -> None:
            self._signal(signals, name, hit, weight, value, detail)
            if hit and cls in scores:
                scores[cls] += weight

        # 1) 结算页 -------------------------------------------------
        title_hit, title_match = self._text_hit(
            ocr, [r"第\s*[一二两三四五六七八1-8]\s*名"]
        )
        button_text_hit, button_text = self._text_hit(
            ocr, [r"再玩一次", r"再玩", r"玩一次"]
        )
        rank_n = int(features.get("settlement_rank_count", 0))
        band_n = int(features.get("settlement_band_count", 0))
        lattice_n = int(features.get("settlement_lattice_count", 0))
        edge_n = int(features.get("settlement_edge_peaks", 0))
        btn_blue = float(features.get("settlement_button_blue_fraction", 0.0))
        btn_area = float(features.get("settlement_button_area", 0.0))
        button_geom = (
            btn_blue >= threshold["settlement_button_blue"]
            and btn_area >= threshold["settlement_button_area_logical"]
        )
        lattice_score = float((features.get("settlement_lattice") or {}).get("score", 0.0))
        bands_ok = band_n >= threshold["settlement_band_count"]
        lattice_ok = (
            lattice_n >= threshold["settlement_lattice_count"]
            and lattice_score >= threshold["settlement_lattice_score"]
        )
        rank_ok = rank_n >= threshold["settlement_rank_count"]
        edge_ok = edge_n >= threshold["settlement_edge_count"]

        add("settlement", "settlement_button_blue_region", button_geom, 0.32,
            {"blue_fraction": round(btn_blue, 4), "area_logical": round(btn_area, 1)},
            "右下蓝色主按钮的颜色面积/连通域")
        add("settlement", "settlement_rank_row_bands", bands_ok, 0.22, band_n,
            "横向名次条目带数量（阈值 %s）" % threshold["settlement_band_count"])
        add("settlement", "settlement_periodic_rank_lattice", lattice_ok, 0.12,
            {"count": lattice_n, **(features.get("settlement_lattice") or {})},
            "按名次行距搜索到的周期性横向条目中心")
        add("settlement", "settlement_rank_badges", rank_ok, 0.08, rank_n,
            "左侧彩色名次徽章连通域数量")
        add("settlement", "settlement_horizontal_edges", edge_ok, 0.04, edge_n,
            "名次列表横向边缘峰数量")
        add("settlement", "settlement_title_ocr", title_hit, 0.12, title_match,
            "顶部“第X名”OCR")
        add("settlement", "settlement_replay_ocr", button_text_hit, 0.10, button_text,
            "右下“再玩一次”OCR")

        settlement_row_structure = bands_ok or lattice_ok or rank_ok
        settlement_structural = button_geom or settlement_row_structure
        settlement_ocr = title_hit or button_text_hit
        settlement_gate = (
            scores["settlement"] >= 0.46
            and button_geom
            and settlement_row_structure
            and not (
                features.get("augment_card_count", 0) >= 2
                and features.get("augment_dark_mean", 0) >= threshold["augment_card_dark_mean"]
            )
        )

        # 2) 转场/黑屏 ----------------------------------------------
        dark = float(features.get("center_dark_fraction", 0.0))
        mean = float(features.get("center_mean", 255.0))
        loading_hit = (
            dark >= threshold["loading_dark_fraction"]
            and mean <= threshold["loading_mean"]
        )
        add("loading", "central_black_fraction", loading_hit, 0.82,
            {"dark_fraction": round(dark, 4), "mean": round(mean, 2)},
            "棋盘/中央区域近乎全黑且低方差")
        add("loading", "global_low_brightness",
            float(features.get("global_mean", 255)) < 35, 0.10,
            round(float(features.get("global_mean", 255)), 2),
            "整帧平均亮度很低（边缘 HUD 仍可见时也可成立）")

        # 3) 海克斯三选一 ------------------------------------------
        aug_purple = float(features.get("augment_purple_mean", 0.0))
        aug_dark = float(features.get("augment_dark_mean", 0.0))
        aug_cards = int(features.get("augment_card_count", 0))
        choose_hit, choose_text = self._text_hit(
            ocr, [r"选择一个", r"选一个", r"选择"]
        )
        aug_title_hit, aug_title = self._text_hit(
            ocr, [r"弈子配送", r"电火花", r"有用之材", r"变形重组器",
                  r"星界赐福", r"暴击符文", r"海克斯"]
        )
        aug_geom = (
            aug_purple >= threshold["augment_purple_mean"]
            and aug_dark >= threshold["augment_card_dark_mean"]
            and aug_cards >= threshold["augment_purple_cards"]
        )
        add("augment", "three_purple_dark_cards", aug_geom, 0.58,
            {"purple_mean": round(aug_purple, 4),
             "dark_mean": round(aug_dark, 4), "cards": aug_cards},
            "三张深色卡面的紫色霓虹/底色结构")
        add("augment", "augment_choose_text", choose_hit, 0.25, choose_text,
            "“选择一个”等海克斯选择文本")
        add("augment", "augment_known_title_text", aug_title_hit, 0.10, aug_title,
            "已知海克斯名称 OCR")
        add("augment", "augment_card_count_weak", aug_cards >= 2, 0.07, aug_cards,
            "仅统计满足紫色+暗色的卡面数量（弱信号）")

        # 4) 选秀 ---------------------------------------------------
        neon = float(features.get("carousel_neon_fraction", 0.0))
        neon_regions = int(features.get("carousel_neon_regions", 0))
        warm = float(features.get("carousel_warm_fraction", 0.0))
        btn_border = float(features.get("carousel_button_border", 0.0))
        btn_inner = float(features.get("carousel_button_interior_dark", 0.0))
        cyan = float(features.get("carousel_cyan_fraction", 0.0))
        carousel_button = (
            btn_border >= threshold["carousel_button_border"]
            and btn_inner >= 0.45
        )
        carousel_warm = warm >= threshold["carousel_warm_fraction"]
        carousel_neon = (
            neon >= threshold["carousel_neon_fraction"] and neon_regions >= 1
        )
        add("carousel", "purple_stage_neon", carousel_neon, 0.28,
            {"fraction": round(neon, 4), "regions": neon_regions},
            "选秀环形舞台边缘的紫色霓虹区域")
        add("carousel", "warm_orange_light_beams", carousel_warm, 0.22,
            round(warm, 4), "选秀舞台橙红光束/暖色占比")
        add("carousel", "bottom_hollow_confirm_button", carousel_button, 0.28,
            {"border": round(btn_border, 4), "interior_dark": round(btn_inner, 4),
             "area": round(float(features.get("carousel_button_area", 0)), 1)},
            "底部居中亮青色描边、暗色内部的按钮")
        add("carousel", "cyan_ring_or_orb", cyan >= 0.010, 0.10, round(cyan, 4),
            "选秀蓝色光环/小小英雄光球")
        carousel_ocr_hit, carousel_ocr = self._text_hit(ocr, [r"选秀", r"选择弈子"])
        add("carousel", "carousel_text_ocr", carousel_ocr_hit, 0.12, carousel_ocr,
            "选秀相关 OCR（真实采集帧可能没有该文本，因此仅作加分）")
        carousel_hits = sum([carousel_neon, carousel_warm, carousel_button, cyan >= 0.010])
        carousel_gate = (
            scores["carousel"] >= 0.43 and carousel_hits >= 2
        )

        # 5) 战斗 ---------------------------------------------------
        red_bars = int(features.get("combat_red_bar_count", 0))
        banner_hit, banner_text = self._text_hit(
            ocr, [r"战斗环节", r"战斗开始", r"战斗中"]
        )
        damage_hit = self._damage_number_present(features)
        add("combat", "battle_banner_ocr", banner_hit, 0.55, banner_text,
            "顶部“战斗环节”横幅")
        add("combat", "enemy_red_health_bars",
            red_bars >= threshold["combat_red_bars"], 0.32, red_bars,
            "棋盘内细长红色敌方血条连通域")
        add("combat", "damage_number_color_pixels", damage_hit, 0.08,
            features.get("damage_number_score", 0.0),
            "战斗伤害数字常用的高饱和青/黄像素（弱信号）")
        add("combat", "shop_or_bottom_ui_during_fight",
            int(features.get("shop_glyph_count", 0)) >= threshold["prep_shop_glyph_count"]
            or float(features.get("sell_panel_dark_fraction", 0)) > 0.75,
            0.05,
            {"shop_glyphs": features.get("shop_glyph_count"),
             "sell_dark": round(float(features.get("sell_panel_dark_fraction", 0)), 3)},
            "战斗中仍可能保留底部商店/出售面板；仅弱加分")
        combat_gate = (
            scores["combat"] >= 0.36
            and (banner_hit or red_bars >= threshold["combat_red_bars"] or damage_hit)
        )

        # 6) 备战 ---------------------------------------------------
        shop_px = float(features.get("shop_text_pixels", 0.0))
        shop_glyphs = int(features.get("shop_glyph_count", 0))
        shop_glyph_px = float(features.get("shop_glyph_pixels", 0.0))
        sell_dark = float(features.get("sell_panel_dark_fraction", 0.0))
        sell_glyphs = int(features.get("sell_glyph_count", 0))
        blue_grid = float(features.get("prep_blue_grid_fraction", 0.0))
        green_bars = int(features.get("prep_green_bar_count", 0))
        shop_ocr_text = str(((ocr or {}).get("tiles", {}) or {}).get("shop_names", {}).get("text", ""))
        shop_cjk = self._cjk_count(shop_ocr_text)
        sell_ocr_hit, sell_text = self._text_hit(ocr, [r"出售", r"卖出"])
        prep_shop_geom = (
            shop_glyphs >= threshold["prep_shop_glyph_count"]
            and shop_glyph_px >= threshold["prep_shop_glyph_pixels"]
        )
        prep_shop_ocr = shop_cjk >= 4
        prep_shop = prep_shop_geom or prep_shop_ocr
        prep_grid = blue_grid >= threshold["prep_blue_grid_fraction"]
        prep_green = green_bars >= 2
        sell_geom = (
            sell_dark >= threshold["prep_sell_dark_fraction"]
            and sell_glyphs >= 3
        )
        prep_sell = sell_ocr_hit and sell_dark >= 0.45
        add("prep", "open_shop_name_glyphs_or_ocr", prep_shop, 0.34,
            {"raw_white_px": round(shop_px, 1), "glyphs": shop_glyphs,
             "glyph_px": round(shop_glyph_px, 1), "cjk_chars": shop_cjk},
            "底部商店名的小笔画连通域或 OCR 中文字符")
        add("prep", "sell_panel_ocr", prep_sell, 0.22,
            {"text": sell_text, "dark_fraction": round(sell_dark, 3)},
            "单位出售面板 OCR 文本")
        add("prep", "sell_panel_dark_glyph_structure", sell_geom, 0.14,
            {"dark_fraction": round(sell_dark, 3), "glyphs": sell_glyphs},
            "出售/选中单位的深色底板与文字笔画")
        add("prep", "blue_bench_board_hex_grid", prep_grid, 0.18,
            round(blue_grid, 4), "备战期蓝色棋盘/六边形格线/备战席描边")
        add("prep", "friendly_green_health_bars", prep_green, 0.08, green_bars,
            "我方绿色血条（战斗中也会出现，因此权重较低）")
        hud_context = bool(features.get("hud_context", False))
        add("prep", "in_game_hud_context", hud_context, 0.08,
            round(float(features.get("hud_text_pixels", 0)), 1),
            "顶部阶段/金币等 HUD 存在，且不是黑屏或结算大列表")
        prep_gate = (
            scores["prep"] >= 0.40 and (
                prep_shop or prep_sell or sell_geom or prep_grid or prep_green
                or (hud_context and red_bars < threshold["combat_red_bars"])
            )
        )

        # 决策优先级：结算/黑屏/海克斯/选秀等覆盖层优先；战斗与备战互斥时，
        # 战斗必须有更强的敌方血条或横幅证据。
        if settlement_gate:
            page_type = "settlement"
        elif loading_hit and scores["loading"] >= 0.72:
            page_type = "loading"
        elif aug_geom or (choose_hit and scores["augment"] >= 0.42):
            page_type = "augment"
        elif carousel_gate:
            page_type = "carousel"
        elif combat_gate:
            page_type = "combat"
        elif prep_gate:
            page_type = "prep"
        else:
            # 有明确游戏 HUD 但缺少战斗/商店证据时，仍给低置信备战，
            # 避免把正常备战的短暂动画/选中面板一律归为 unknown。
            if hud_context and scores["prep"] >= 0.10:
                page_type = "prep"
            else:
                page_type = "unknown"

        ranked = sorted(
            ((k, float(v)) for k, v in scores.items() if k != "unknown"),
            key=lambda x: x[1], reverse=True,
        )
        best_type, best_score = ranked[0] if ranked else ("unknown", 0.0)
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        if page_type == "unknown":
            confidence = round(0.30 + 0.15 * max(0.0, 1.0 - best_score), 3)
        else:
            confidence = round(
                min(0.97, 0.43 + 0.48 * best_score + 0.08 * max(0.0, best_score - second_score)),
                3,
            )

        # 让最终类别和其分数位于 scores 顶部；unknown 分数表示“没有强类别”。
        scores["unknown"] = round(max(0.0, 1.0 - max(scores.values())), 4)
        scores = {k: round(float(v), 4) for k, v in scores.items()}
        signals.sort(key=lambda s: (not s["hit"], -s["weight"], s["name"]))

        return {
            "page_type": page_type,
            "confidence": confidence,
            "scores": scores,
            "signals": signals,
            "features": self._json_safe(features),
            "ocr": {
                "enabled": bool(ocr.get("enabled", False)),
                "text": ocr.get("text", ""),
                "raw_text": ocr.get("raw_text", ""),
                "error": ocr.get("error"),
                "tiles": ocr.get("tiles", {}),
            },
            "decision": {
                "settlement_gate": settlement_gate,
                "loading_gate": bool(loading_hit and scores["loading"] >= 0.72),
                "augment_gate": bool(aug_geom or (choose_hit and scores["augment"] >= 0.42)),
                "carousel_gate": carousel_gate,
                "combat_gate": combat_gate,
                "prep_gate": prep_gate,
                "best_visual_class": best_type,
                "best_visual_score": round(best_score, 4),
            },
        }

    @staticmethod
    def _damage_number_present(features: Dict[str, Any]) -> bool:
        """伤害数字是高饱和青色/黄色小连通域；这里只使用已计算的局部统计。

        当前实现保留扩展位：extract_features 中未单独存颜色连通域，避免每帧
        增加过多阈值；调用方也可在外部传入更细的 features。
        """
        val = float(features.get("damage_number_score", 0.0) or 0.0)
        return val >= 3.0

    @staticmethod
    def _json_safe(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): PageClassifier._json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [PageClassifier._json_safe(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (bool, str, int, float)) or obj is None:
            return obj
        return str(obj)


def classify_image(path: str, layout: Optional[Layout] = None,
                   ocr_reader: Optional[OcrReader] = None,
                   ocr_mode: str = "never") -> Dict[str, Any]:
    """便捷函数：读取文件并分类。OCR 默认关闭以保持离线快速和可重复。"""
    clf = PageClassifier(layout=layout, ocr_reader=ocr_reader)
    img = _as_bgr(path)
    return clf.classify(img, ocr_mode=ocr_mode)


def classify_many(image_paths: Iterable[str],
                   layout: Optional[Layout] = None,
                   ocr_reader: Optional[OcrReader] = None,
                   ocr_mode: str = "never") -> List[Dict[str, Any]]:
    clf = PageClassifier(layout=layout, ocr_reader=ocr_reader)
    return [classify_image(p, layout=layout, ocr_reader=ocr_reader, ocr_mode=ocr_mode)
            for p in image_paths]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Classify one TFT screenshot.")
    parser.add_argument("image", help="image path")
    parser.add_argument("--ocr", action="store_true", help="run optional OCR")
    args = parser.parse_args()
    result = classify_image(args.image, ocr_mode="always" if args.ocr else "never")
    print(json.dumps(result, ensure_ascii=False, indent=2))
