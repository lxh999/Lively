# -*- coding: utf-8 -*-
"""Phase2 live 标注/分组/标签去重的离线单元测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from annotate_live_frames import (  # noqa: E402
    auto_occupancy,
    board_box,
    clip_box,
    occupancy_features,
    resolve_phase,
)
from build_live_hero_dataset import add_row, safe  # noqa: E402
from dataset_split import assign_groups  # noqa: E402
from train_live_occupancy import metrics_for  # noqa: E402


class FakeLayout:
    logical_w = 1280
    logical_h = 720
    cfg = {"board": {"half_span_x": 44, "half_span_y": 28}}

    def board_cell(self, r, c, shape):
        # 与真实 Layout.pt 一致：返回当前物理帧坐标。
        sx = shape[1] / self.logical_w
        sy = shape[0] / self.logical_h
        return (100.0 + c * 89) * sx, (200.0 + r * 45) * sy


class LiveAnnotationTests(unittest.TestCase):
    def test_clip_box_normalizes_and_clamps(self):
        self.assertEqual(clip_box((-10, -20, 10, 20), (720, 1280)), [0, 0, 10, 20])
        self.assertEqual(clip_box((1270, 710, 1400, 800), (720, 1280)),
                         [1270, 710, 1280, 720])
        with self.assertRaises(ValueError):
            clip_box((10, 10, 5, 20), (720, 1280))

    def test_board_box_scales_logical_coordinates(self):
        # 2560x1440 物理帧上，逻辑半宽 44 应变为 88。
        box = board_box(FakeLayout(), 0, 0, (1440, 2560))
        self.assertEqual(box, [112, 344, 288, 456])

    def test_occupancy_features_and_rule_separation(self):
        empty = np.zeros((56, 88, 3), dtype=np.uint8)
        occupied = np.zeros((56, 88, 3), dtype=np.uint8)
        occupied[10:45, 15:70] = np.array([210, 40, 180], dtype=np.uint8)
        for i in range(0, 56, 3):
            occupied[i, :, :] = np.where(i % 2, 255, 40).astype(np.uint8)
        fe0 = occupancy_features(empty)
        fe1 = occupancy_features(occupied)
        self.assertLess(fe0["std"], fe1["std"])
        self.assertGreater(fe1["sat_mean"], fe0["sat_mean"])
        occ0, score0 = auto_occupancy("bench", fe0)
        occ1, score1 = auto_occupancy("board", fe1)
        self.assertFalse(occ0)
        self.assertTrue(occ1)
        self.assertGreater(score1, score0)

    def test_resolve_phase_prefers_human_visual_label(self):
        frame = {"phase": "prep_or_combat", "phase_visual": "carousel"}
        phase, src = resolve_phase(frame, False)
        self.assertEqual(phase, "carousel")
        self.assertEqual(src, "manifest_phase_visual")

    def test_resolve_unknown_combat_shop_open_not_overclaimed(self):
        frame = {"phase": "prep_or_combat", "phase_visual": "unlabeled"}
        phase, src = resolve_phase(frame, True)
        self.assertEqual(phase, "prep_or_combat")
        self.assertIn("manifest_driver_coarse", src)

    def test_frame_time_groups_do_not_split_same_frame(self):
        rows = []
        for n, t in [(0, 100.0), (0, 100.0), (1, 106.0), (2, 112.0)]:
            for i in range(9):
                rows.append({"path": f"frame://{n}/{i}", "label": str(i % 2),
                             "game_id": "g", "stage": "unknown", "ts": t})
        out, stats = assign_groups(rows, val_frac=0.25, seed=1, time_bucket_s=30)
        self.assertEqual(stats["groups_with_both_splits"], 0)
        by_frame = {}
        for r in out:
            n = int(r["path"].split("//", 1)[1].split("/", 1)[0])
            by_frame.setdefault(n, set()).add(r["split"])
        self.assertTrue(all(len(v) == 1 for v in by_frame.values()))

    def test_metrics_confusion_and_f1(self):
        y = np.array([1, 1, 0, 0])
        p = np.array([0.9, 0.4, 0.2, 0.8])
        m = metrics_for(y, p, 0.5)
        self.assertEqual(m["confusion"], {"tp": 1, "fp": 1, "fn": 1, "tn": 1})
        self.assertAlmostEqual(m["f1"], 0.5, places=4)

    def test_hero_row_dedup_and_chinese_label_validation(self):
        seen = set()
        path = ROOT / "a.jpg"
        ok1 = add_row(None, seen, path=path, label="贾克斯", kind="manual",
                      ts=1.0, game_id="g", stage="1-1", source_frame="a.jpg",
                      score=1.0, frame_hash="h", content_hash="c1")
        ok2 = add_row(None, seen, path=path, label="贾克斯", kind="manual",
                      ts=1.0, game_id="g", stage="1-1", source_frame="a.jpg",
                      score=1.0, frame_hash="h", content_hash="c1")
        bad = add_row(None, seen, path=path, label="empty", kind="manual",
                      ts=1.0, game_id="g", stage="1-1", source_frame="a.jpg",
                      score=1.0, frame_hash="h", content_hash="c2")
        self.assertTrue(ok1)
        self.assertFalse(ok2)
        self.assertFalse(bad)
        self.assertEqual(safe("a/b:c.jpg"), "a_b_c.jpg")


if __name__ == "__main__":
    unittest.main()
