# -*- coding: utf-8 -*-
"""离线生成 HUD 金币数字模板（0-9）—— 确定性像素模板，替代单字符 OCR 失效问题。

背景（实测）：PP-OCRv3 rec 对本游戏 HUD 的**单个数字**（如金币 "5"/"6"/"9"/"4"）全部返回空，
两位及以上数字可正常识别。因此当金币为个位数时，用官方字体的确定性像素模板做匹配。

模板来源：人工核对过金币值的存档帧（两位数字把左右两个数字块切出来各归其位）：
  21(guard_last) 49(wait_1798599775) 27(live_1315) 58(live_1342) 22(sellfail_193547)
  36(sellfail_200144) 93(snap_now_0) 80(bar_now) 68(live_1337) 13(wait_1798829212)
覆盖 0-9 全部数字，每个数字 ≥1 个样例（多数 2 个）。

产物：data/gold_digits.npz  （键：digits -> (N,), vecs -> (N, D) 零均值单位范数，meta json 字段）
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
SHOTS = r"D:\DSH\tftbot\shots"
PROBE = r"D:\DSH\tftbot\_arch_probe"

# (目录, 文件名, 人工核对的金币真值)
SOURCES = [
    (SHOTS, "guard_last.png", "21"),
    (SHOTS, "wait_1798599775.png", "49"),
    (PROBE, "live_1315.png", "27"),
    (PROBE, "live_1342.png", "58"),
    (SHOTS, "sellfail_193547.png", "22"),
    (SHOTS, "sellfail_200144.png", "36"),
    (PROBE, "snap_now_0.png", "93"),
    (PROBE, "bar_now.png", "80"),
    (PROBE, "live_1337.png", "68"),
    (SHOTS, "wait_1798829212.png", "13"),
]
# 与 ocr_reader 中 GoldDigitMatcher 保持一致的 ROI 与归一化
ROI = (630, 586, 662, 614)   # x0,y0,x1,y1（逻辑 1280x720）
NORM_W, NORM_H = 16, 24


def segment_digit_boxes(gray_roi: np.ndarray):
    """返回 [(x0, x1)] 数字块列区间（相对 ROI），以及 (r0, r1) 行范围。"""
    m = (gray_roi > 120).astype(np.uint8)
    cnt = m.sum(0)
    cols = np.where(cnt >= 2)[0]
    if len(cols) == 0:
        return [], (0, 0)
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
    return runs, (int(rows.min()), int(rows.max()))


def digit_vector(gray_roi: np.ndarray, x0: int, x1: int, r0: int, r1: int) -> np.ndarray:
    crop = gray_roi[r0:r1 + 1, x0:x1 + 1]
    v = cv2.resize(crop, (NORM_W, NORM_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    v = v.ravel()
    v = v - v.mean()
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return np.zeros_like(v)
    return v / n


def main():
    digits = []
    vecs = []
    used = []
    for d_, fn, truth in SOURCES:
        p = os.path.join(d_, fn)
        if not os.path.exists(p):
            raise SystemExit("缺少存档帧: %s" % p)
        im = cv2.imread(p)
        x0, y0, x1, y1 = ROI
        gray = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        runs, (r0, r1) = segment_digit_boxes(gray)
        runs = [r for r in runs if r[0] < 30]
        if len(runs) != len(truth):
            raise SystemExit("切分失败 %s truth=%s runs=%s" % (fn, truth, runs))
        for (a, b), ch in zip(runs, truth):
            digits.append(ch)
            vecs.append(digit_vector(gray, a, b, r0, r1))
        used.append({"file": fn, "truth": truth, "runs": runs, "rows": [r0, r1]})
    digits = np.array(digits)
    vecs = np.stack(vecs).astype(np.float32)
    np.savez_compressed(os.path.join(DATA, "gold_digits.npz"), digits=digits, vecs=vecs)
    with open(os.path.join(DATA, "gold_digits_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"roi": ROI, "norm": [NORM_W, NORM_H], "sources": used,
                   "counts": {d: int((digits == d).sum()) for d in "0123456789"}}, f,
                  ensure_ascii=False, indent=1)
    print("digits:", "".join(digits.tolist()))
    print("counts:", {d: int((digits == d).sum()) for d in "0123456789"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
