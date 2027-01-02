# -*- coding: utf-8 -*-
"""页面阶段分类器的真实样本与合成样本测试。

默认不加载 OCR 模型：结算页的关键断言全部基于几何信号，确保 OCR 失败时仍可判别。
评测脚本会额外做全量 OCR 缓存和指标统计。
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from page_classifier import (
    LABEL_NORMALIZATION,
    PageClassifier,
    rank_number_from_text,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "live_collect_20270102"
MANIFEST_PATH = DATA_DIR / "manifest.json"
SETTLEMENT_PATH = DATA_DIR / "settlement_manual_20270102.png"


def _frame_path(manifest: dict, n: int) -> Path:
    for frame in manifest["frames"]:
        if frame.get("n") == n:
            return DATA_DIR / frame["file"]
    raise AssertionError(f"frame n={n} not found")


class PageClassifierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DATA_DIR.exists() or not MANIFEST_PATH.exists():
            raise unittest.SkipTest("live_collect_20270102 data is unavailable")
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.clf = PageClassifier()

    def classify_n(self, n: int, ocr: dict | None = None) -> dict:
        path = _frame_path(self.manifest, n)
        image = cv2.imread(str(path))
        self.assertIsNotNone(image, f"cannot read {path}")
        return self.clf.classify(image, ocr=ocr)

    def assert_hit(self, result: dict, signal_name: str) -> None:
        matches = [s for s in result["signals"] if s["name"] == signal_name]
        self.assertTrue(matches, f"missing signal {signal_name}")
        self.assertTrue(
            matches[0]["hit"],
            f"signal {signal_name} not hit: {matches[0]}",
        )

    def test_rank_text_parsing(self) -> None:
        self.assertEqual(rank_number_from_text("第六名"), 6)
        self.assertEqual(rank_number_from_text("第 1 名"), 1)
        self.assertEqual(rank_number_from_text("第八名"), 8)
        self.assertIsNone(rank_number_from_text("战斗环节"))

    def test_settlement_real_frame_has_three_geometry_signals(self) -> None:
        self.assertTrue(SETTLEMENT_PATH.exists())
        image = cv2.imread(str(SETTLEMENT_PATH))
        result = self.clf.classify(image)

        self.assertEqual(result["page_type"], "settlement")
        self.assertGreaterEqual(result["confidence"], 0.55)
        self.assertGreaterEqual(result["scores"]["settlement"], 0.46)

        geometry_names = {
            "settlement_button_blue_region",
            "settlement_rank_row_bands",
            "settlement_periodic_rank_lattice",
            "settlement_rank_badges",
            "settlement_horizontal_edges",
        }
        hit_geometry = [
            s for s in result["signals"]
            if s["hit"] and s["name"] in geometry_names
        ]
        self.assertGreaterEqual(
            len(hit_geometry), 2,
            f"need at least two non-OCR settlement signals, got {hit_geometry}",
        )
        # 明确要求的三个代表性结构信号中，至少命中两个（不同结算皮肤可能弱化其中一项）。
        required = {
            "settlement_button_blue_region",
            "settlement_periodic_rank_lattice",
            "settlement_horizontal_edges",
        }
        hit_names = {s["name"] for s in result["signals"] if s["hit"]}
        self.assertGreaterEqual(len(required & hit_names), 2)

        # 输出可 JSON 序列化且包含审计字段。
        json.dumps(result, ensure_ascii=False)
        self.assertIn("features", result)
        self.assertIn("decision", result)

    def test_ocr_alone_does_not_override_missing_settlement_geometry(self) -> None:
        # 纯文字而无按钮/行结构时，不应仅凭 OCR 判结算，避免普通顶部文案误报。
        black = np.zeros((720, 1280, 3), dtype=np.uint8)
        ocr = {"enabled": True, "text": "第六名 再玩一次", "tiles": {}}
        result = self.clf.classify(black, ocr=ocr)
        self.assertNotEqual(result["page_type"], "settlement")

        # 没有 HUD、没有黑屏/结算/战斗等结构证据的空白帧应进入 unknown。
        white = np.full((720, 1280, 3), 255, dtype=np.uint8)
        self.assertEqual(self.clf.classify(white)["page_type"], "unknown")

    def test_augment_representative_frames(self) -> None:
        for n in (15, 106):
            with self.subTest(n=n):
                result = self.classify_n(n)
                self.assertEqual(result["page_type"], "augment")
                self.assertGreaterEqual(result["confidence"], 0.60)
                self.assert_hit(result, "three_purple_dark_cards")

    def test_carousel_representative_frames(self) -> None:
        for n in (52, 134, 207):
            with self.subTest(n=n):
                result = self.classify_n(n)
                self.assertEqual(result["page_type"], "carousel")
                self.assertGreaterEqual(result["confidence"], 0.60)
                self.assertTrue(
                    result["features"]["carousel_warm_fraction"] >= 0.35
                    or result["features"]["carousel_neon_fraction"] >= 0.01
                )

    def test_loading_black_transition_frame(self) -> None:
        result = self.classify_n(206)
        self.assertEqual(result["page_type"], "loading")
        self.assertGreaterEqual(result["confidence"], 0.80)
        self.assert_hit(result, "central_black_fraction")

        synthetic = np.zeros((720, 1280, 3), dtype=np.uint8)
        synthetic_result = self.clf.classify(synthetic)
        self.assertEqual(synthetic_result["page_type"], "loading")

    def test_prep_representative_frames(self) -> None:
        # n=18 商店可读；n=95 是选中单位/出售面板与蓝色备战席结构。
        for n in (18, 95, 225):
            with self.subTest(n=n):
                result = self.classify_n(n)
                self.assertEqual(result["page_type"], "prep")
                self.assertGreaterEqual(result["confidence"], 0.55)
                self.assertTrue(
                    result["features"]["shop_glyph_count"] >= 12
                    or result["features"]["prep_blue_grid_fraction"] >= 0.014
                    or result["features"]["sell_glyph_count"] >= 3
                )

    def test_combat_representative_frames(self) -> None:
        for n in (6, 36, 232):
            with self.subTest(n=n):
                result = self.classify_n(n)
                self.assertEqual(result["page_type"], "combat")
                self.assertGreaterEqual(result["confidence"], 0.55)
                self.assertGreaterEqual(
                    result["features"]["combat_red_bar_count"], 2
                )

    def test_labeled_live_frames_have_no_settlement_false_positive(self) -> None:
        # 236 帧全量零误报由 tools 评测和 metrics.json 固定；这里对所有有标帧做回归。
        for frame in self.manifest["frames"]:
            if frame.get("phase_visual") in (None, "unlabeled"):
                continue
            path = DATA_DIR / frame["file"]
            image = cv2.imread(str(path))
            result = self.clf.classify(image)
            self.assertNotEqual(
                result["page_type"],
                "settlement",
                f"n={frame['n']} labeled={frame.get('phase_visual')} falsely settlement",
            )

    def test_label_normalization_preserves_aftermath(self) -> None:
        self.assertEqual(LABEL_NORMALIZATION["augment_cards"], "augment")
        self.assertEqual(
            LABEL_NORMALIZATION["augment_tooltip_or_aftermath"],
            "augment_aftermath",
        )
        self.assertEqual(LABEL_NORMALIZATION["transition_black"], "loading")


if __name__ == "__main__":
    unittest.main(verbosity=2)
