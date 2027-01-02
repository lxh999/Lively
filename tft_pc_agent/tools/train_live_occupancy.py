# -*- coding: utf-8 -*-
"""Phase2 实盘槽位占用模型（CPU、轻量逻辑回归）。

标签层级（务必区分）：
- bench 监督标签来自旧驱动 v3 日志的 occ 槽位索引/occ_bench 计数；这是旧感知弱标签，
  不是人工逐格 GT。只有同时具备槽位集合且数量一致时才生成负样本；只有计数时不猜测位置。
- board 没有可靠逐格标签：本脚本不伪造 r/c 监督，只输出模型预测和无监督规则统计。
- 帧/30 秒组切分，同一帧所有槽位在同一 split；训练/验证不相交。
输出：
- runs/p2_live_20270102/occupancy_metrics.json
- runs/p2_live_20270102/occupancy_model.json
- runs/p2_live_20270102/occupancy_predictions.jsonl
- data/p2_live_20270102/annotations_ml.jsonl（原 annotations 的增强副本）
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "tools"))
from dataset_split import assign_groups  # noqa: E402

DEFAULT_DATA = PKG_ROOT / "data" / "p2_live_20270102"
DEFAULT_RUN = PKG_ROOT / "runs" / "p2_live_20270102"
FEATURES = [
    "mean", "std", "sat_mean", "sat_median", "edge_density",
    "color_dist_mean", "color_dist_p90", "dark_frac", "bright_frac",
]


def load_driver_events(path: Path) -> tuple[list[float], list[dict[str, Any]]]:
    times, rows = [], []
    if not path.exists():
        return times, rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            x = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(x.get("t"), (int, float)):
            times.append(float(x["t"])); rows.append(x)
    return times, rows


def informative_score(x: dict[str, Any]) -> int:
    score = 0
    occ = x.get("occ")
    if isinstance(occ, list) and occ and all(isinstance(v, int) for v in occ):
        score += 100
    if isinstance(x.get("occ_bench"), int):
        score += 50
    if isinstance(x.get("board"), list) and x["board"]:
        score += 35
    if isinstance(x.get("roster"), list) and x["roster"]:
        score += 25
    if isinstance(x.get("shop"), list):
        score += 10
    return score


def align_event(times, rows, t: float, max_dt: float = 4.0) -> dict[str, Any]:
    i = bisect.bisect_left(times, t)
    best = None
    for j in range(max(0, i - 20), min(len(times), i + 20)):
        dt = abs(times[j] - t)
        if dt > max_dt:
            continue
        cand = (informative_score(rows[j]) * 100 - dt, dt, rows[j])
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:
        return {}
    _, dt, x = best
    out = {"dt_s": round(dt, 3), "event_t": x.get("t")}
    for k in ("occ", "occ_bench", "board", "roster", "shop", "placed"):
        if k in x and x[k] not in (None, "", [], {}):
            out[k] = x[k]
    occ = x.get("occ")
    if isinstance(occ, list) and all(isinstance(v, int) for v in occ):
        count = x.get("occ_bench")
        # 只有数量与索引集合一致时，才把其余备战槽作为明确负样本。
        if not isinstance(count, int) or count == len(occ):
            out["bench_occupied_indices"] = sorted(set(occ))
    return out


def metrics_for(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    pred = (p >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall else None
    acc = (tp + tn) / len(y) if len(y) else None
    return {
        "n": int(len(y)), "positive": int(y.sum()), "negative": int(len(y) - y.sum()),
        "threshold": threshold, "accuracy": acc, "precision": precision, "recall": recall,
        "f1": f1, "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def train_logistic(x_train, y_train, x_val, y_val, epochs: int = 600, lr: float = 0.15):
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0
    ztr = (x_train - mean) / std
    zva = (x_val - mean) / std
    ztr = np.column_stack([np.ones(len(ztr)), ztr])
    zva = np.column_stack([np.ones(len(zva)), zva])
    w = np.zeros(ztr.shape[1])
    pos = max(1, int(y_train.sum())); neg = max(1, int(len(y_train) - pos))
    class_w = np.where(y_train == 1, len(y_train) / (2 * pos), len(y_train) / (2 * neg))
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-ztr @ w))
        grad = (ztr.T @ ((p - y_train) * class_w)) / len(y_train)
        w -= lr * grad
    ptr = 1 / (1 + np.exp(-ztr @ w))
    pva = 1 / (1 + np.exp(-zva @ w))
    return mean, std, w, ptr, pva


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--out-dir", default=str(DEFAULT_RUN))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    annotations = [json.loads(l) for l in (data_dir / "annotations.jsonl").read_text(encoding="utf-8").splitlines()]
    times, rows = load_driver_events(Path(r"D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\data\live_collect_20270102\v3_log_window.jsonl"))

    # 重建逐格弱标签；board 只有帧级名字，不分配坐标。
    weak_frames = 0
    bench_labeled_rows = []
    predictions = []
    ann_out = []
    for ann in annotations:
        event = align_event(times, rows, float(ann["t"]))
        if event:
            weak_frames += 1
        occupied = set(event.get("bench_occupied_indices") or [])
        has_exact = "bench_occupied_indices" in event
        for s in ann["slots"]:
            if s["kind"] == "bench":
                if has_exact:
                    s["weak_label"] = int(s["i"] in occupied)
                    s["label_source"] = "driver_occ_indices"
                else:
                    s["weak_label"] = None
                    if isinstance(event.get("occ_bench"), int):
                        s["label_source"] = "driver_occ_count_only_no_slot_mapping"
                if s.get("features") and s["weak_label"] is not None:
                    bench_labeled_rows.append({
                        "n": ann["n"], "t": ann["t"], "frame_sha1": ann["frame_sha1"],
                        "kind": "bench", "i": s["i"], "label": s["weak_label"],
                        "source": s["label_source"], "occ_score": s.get("occ_score"),
                        **s["features"],
                    })
            predictions.append({
                "n": ann["n"], "kind": s["kind"], "r": s.get("r"), "c": s.get("c"), "i": s.get("i"),
                "box": s["box"], "auto_score": s.get("occ_score"),
                "rule_occupancy": s.get("occupancy"), "weak_label": s.get("weak_label"),
            })
        ann["driver_weak_aligned"] = event
        ann_out.append(ann)

    # 帧级切分：同一 n 的所有槽位同组。
    split_rows = [{
        "path": f"frame://{x['n']}", "label": str(x["label"]),
        "game_id": "live_20270102", "stage": "unknown", "ts": x["t"],
        "n": x["n"], "frame_sha1": x["frame_sha1"],
    } for x in bench_labeled_rows]
    split_rows, split_stats = assign_groups(split_rows, 0.2, args.seed, 30)
    for x, sr in zip(bench_labeled_rows, split_rows):
        x["split"] = sr["split"]

    train = [x for x in bench_labeled_rows if x["split"] == "train"]
    val = [x for x in bench_labeled_rows if x["split"] == "val"]
    if not train or not val or len({x["label"] for x in train}) < 2 or len({x["label"] for x in val}) < 2:
        # 极端情况下仍输出规则统计，但不伪造训练指标。
        metrics = {
            "status": "insufficient_supervised_labels",
            "bench_labeled_cells": len(bench_labeled_rows),
            "train": len(train), "val": len(val),
            "frame_groups": split_stats,
            "note": "驱动 occ 弱标签不足两类或验证集缺类；未训练可信分类器。",
        }
        (out_dir / "occupancy_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return 0

    xtr = np.array([[x[f] for f in FEATURES] for x in train], dtype=float)
    ytr = np.array([x["label"] for x in train], dtype=int)
    xva = np.array([[x[f] for f in FEATURES] for x in val], dtype=float)
    yva = np.array([x["label"] for x in val], dtype=int)
    mean, std, w, ptr, pva = train_logistic(xtr, ytr, xva, yva)

    # 阈值在 train 上选最大 F1（固定候选），再在 val 报告；仍属于小样本乐观估计。
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.25, 0.75, 21):
        m = metrics_for(ytr, ptr, float(thr))
        if m["f1"] is not None and m["f1"] > best_f1:
            best_f1, best_thr = m["f1"], float(thr)
    train_metrics = metrics_for(ytr, ptr, best_thr)
    val_metrics = metrics_for(yva, pva, best_thr)
    rule_val = metrics_for(yva, np.array([x["occ_score"] for x in val]), 0.42)

    # 全量预测（不把验证集训练泄漏到模型权重；阈值来自 train）。
    all_x = np.array([[s["features"][f] if s.get("features") else 0.0 for f in FEATURES]
                      for ann in ann_out for s in ann["slots"]], dtype=float)
    zall = (all_x - mean) / std
    probs = 1 / (1 + np.exp(-(np.column_stack([np.ones(len(zall)), zall]) @ w)))
    pi = 0
    for ann in ann_out:
        for s in ann["slots"]:
            if s["kind"] in ("board", "bench"):
                p = float(probs[pi]); pi += 1
                s["ml_prob"] = round(p, 4)
                s["ml_occupancy"] = bool(p >= best_thr)
                s["ml_threshold"] = best_thr
                s["ml_label_source"] = "logistic_driver_weak" if s["kind"] == "bench" else "logistic_board_transfer_unsupervised"
                for pred in predictions:
                    if pred["n"] == ann["n"] and pred["kind"] == s["kind"] and (
                            pred.get("i") == s.get("i") and pred.get("r") == s.get("r")):
                        pred["ml_prob"] = round(p, 4)
                        pred["ml_occupancy"] = bool(p >= best_thr)

    metrics = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "ok",
        "label_protocol": {
            "bench": "driver v3 occ slot indices, only when count matches; weak/old-perception labels",
            "board": "no per-cell human or driver coordinate labels; board probabilities are cross-domain model transfer and not an accuracy claim",
            "frame_grouping": "same n/time-bucket 30s group; assign_groups",
        },
        "driver_aligned_frames": weak_frames,
        "bench_supervised_cells": len(bench_labeled_rows),
        "bench_label_counts": {"positive": int(sum(x["label"] for x in bench_labeled_rows)),
                               "negative": int(sum(1 - x["label"] for x in bench_labeled_rows))},
        "train_cells": len(train), "val_cells": len(val),
        "train_frames": len({x["n"] for x in train}), "val_frames": len({x["n"] for x in val}),
        "split_groups": split_stats,
        "threshold_selected_on_train": best_thr,
        "train_metrics": train_metrics, "val_metrics": val_metrics,
        "rule_baseline_val": rule_val,
        "board_predicted_cells": int(sum(s.get("ml_occupancy") for a in ann_out for s in a["slots"] if s["kind"] == "board")),
        "bench_predicted_cells": int(sum(s.get("ml_occupancy") for a in ann_out for s in a["slots"] if s["kind"] == "bench")),
    }
    (out_dir / "occupancy_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "occupancy_model.json").write_text(json.dumps({
        "model": "numpy_logistic_regression", "features": FEATURES,
        "mean": mean.tolist(), "std": std.tolist(), "weights": w.tolist(),
        "threshold": best_thr, "trained_on": "bench_driver_weak",
        "created_at": metrics["generated_at"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "occupancy_predictions.jsonl").open("w", encoding="utf-8") as f:
        for x in predictions:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with (data_dir / "annotations_ml.jsonl").open("w", encoding="utf-8") as f:
        for ann in ann_out:
            f.write(json.dumps(ann, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
