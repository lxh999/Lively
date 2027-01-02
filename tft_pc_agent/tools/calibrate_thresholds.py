# -*- coding: utf-8 -*-
"""Agent B / Phase 2：双门限 (TAU_C, TAU_M) 网格标定。

输入格式（JSONL 或 CSV）：

1. 全类别分数：
   ``{"path": "...", "label": "贾克斯", "scores": {"贾克斯": 0.93, ...}}``
2. 或已算好的 top1 + margin（CSV/JSONL）：
   ``path,label,pred_name,conf,margin``

CSV 宽表也支持：除 ``path/label/truth/game_id/stage/ts`` 与
``pred_name/conf/margin`` 外，其余列均视为类别概率/分数。

指标（PLAN §3.3 / GOALS Phase2）：
- 非体系误判为体系率：真值为非体系、且被双门限接受为某体系名的样本 / 全部非体系；
- 体系召回（严格）：真值体系且接受且预测名==真值 / 全部体系；
  另报“被接受的体系率”（不要求类别正确）作为参考。

搜索范围 TAU_C∈[0.80,0.92]、TAU_M∈[0.25,0.50]。在满足误判率 <1% 的
阈值对中选严格召回最高者；召回相同选更低门限（覆盖更多真实单位）。
若没有任何阈值满足误判率，返回最优折中并显式 ``feasible=false``。

注意：合成数据仅用于验证脚本本身，输出 ``data_kind="synthetic"``、
``calibrated=false``；真实标定必须使用按 game/stage/30s 桶切分的独立验证集，
并通过 ``--real --min-core-samples`` 等完整性检查。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)
sys.path.insert(0, PKG_ROOT)

try:
    from state_tracker import DEFAULT_CORE_NAMES  # noqa: E402
except Exception:  # pragma: no cover
    DEFAULT_CORE_NAMES = frozenset({"贾克斯", "内瑟斯", "萨勒芬妮"})

DEFAULT_OUT = os.path.join(PKG_ROOT, "runs", "threshold_recommendation.json")
DEFAULT_CURVE = os.path.join(PKG_ROOT, "runs", "threshold_curve.csv")
META_COLUMNS = {
    "path", "image", "file", "label", "truth", "true_name", "game_id",
    "stage", "ts", "timestamp", "pred", "pred_name", "name", "conf",
    "margin", "scores", "pred_scores", "probs",
}
UNKNOWN = {"unknown", "background", "bg", ""}


# ---------------------------------------------------------------------------
# 数据读取
# ---------------------------------------------------------------------------

def _row_from_dict(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    path = rec.get("path") or rec.get("image") or rec.get("file") or ""
    label = rec.get("label") or rec.get("truth") or rec.get("true_name") or ""
    scores: Dict[str, float] = {}
    raw_scores = (rec.get("scores") or rec.get("pred_scores") or rec.get("probs"))
    if isinstance(raw_scores, dict):
        for k, v in raw_scores.items():
            try:
                scores[str(k)] = float(v)
            except (TypeError, ValueError):
                continue

    conf = rec.get("conf")
    margin = rec.get("margin")
    pred_name = rec.get("pred_name") or rec.get("pred") or rec.get("name")

    if not scores and pred_name is not None and conf is not None:
        try:
            scores[str(pred_name)] = float(conf)
        except (TypeError, ValueError):
            pass
        # margin 无法从单类分数恢复；保留外部 margin 字段。
    if not label or (not scores and conf is None):
        return None

    return {
        "path": str(path),
        "label": str(label),
        "scores": scores,
        "conf": float(conf) if conf is not None else None,
        "margin": float(margin) if margin is not None else None,
        "pred_name": str(pred_name) if pred_name is not None else None,
    }


def load_rows(path: str) -> List[Dict[str, Any]]:
    ext = os.path.splitext(path)[1].lower()
    rows: List[Dict[str, Any]] = []
    if ext == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = _row_from_dict(json.loads(line))
                if row:
                    rows.append(row)
    elif ext == ".csv":
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for rec in reader:
                # 宽表：非元数据列全部是类别分数。
                wide = {k: v for k, v in rec.items()
                        if k and k not in META_COLUMNS and v not in (None, "")}
                if wide and not rec.get("scores"):
                    rec = dict(rec)
                    rec["scores"] = wide
                row = _row_from_dict(rec)
                if row:
                    rows.append(row)
    else:
        raise ValueError(f"不支持的输入格式: {path}")
    return rows


def load_core_names(args: argparse.Namespace) -> set:
    names = set(DEFAULT_CORE_NAMES)
    if args.core:
        names = {x.strip() for x in args.core.split(",") if x.strip()}
    if args.core_file:
        with open(args.core_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    names.add(line)
    return names


def top1(row: Dict[str, Any]) -> Tuple[str, float, float]:
    """返回 (top_name, conf, margin)。

    若输入只有 top1 conf/margin（无完整分数），margin 缺失时按 0 处理，
    此时该样本只能验证 TAU_C 门限；标定报告必须如实标注 margin 数据不足。
    """
    scores = row["scores"]
    if scores:
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        name = ordered[0][0]
        conf = ordered[0][1]
        margin = conf - ordered[1][1] if len(ordered) > 1 else 0.0
    else:
        name = row.get("pred_name") or "unknown"
        conf = row.get("conf") or 0.0
        margin = row.get("margin")
        if margin is None:
            margin = 0.0
    return name, float(conf), float(margin)


# ---------------------------------------------------------------------------
# 评估与搜索
# ---------------------------------------------------------------------------

def evaluate(rows: Sequence[Dict[str, Any]],
             tau_c: float,
             tau_m: float,
             core_names: set) -> Dict[str, Any]:
    n_core = n_non_core = 0
    fp_core_pred = 0          # 非体系真值被接受为体系名
    core_correct = 0          # 体系真值且接受且类别正确
    core_accepted = 0         # 体系真值被接受（任意名字）
    unknown = 0
    class_counts: Counter = Counter()

    for row in rows:
        truth = row["label"]
        name, conf, margin = top1(row)
        accepted = (
            name not in UNKNOWN
            and conf >= tau_c
            and margin >= tau_m
        )
        is_core_truth = truth in core_names
        class_counts[truth] += 1

        if not accepted:
            unknown += 1
        if is_core_truth:
            n_core += 1
            if accepted:
                core_accepted += 1
                if name == truth:
                    core_correct += 1
        else:
            n_non_core += 1
            if accepted and name in core_names:
                fp_core_pred += 1

    fp_rate = fp_core_pred / n_non_core if n_non_core else None
    strict_recall = core_correct / n_core if n_core else None
    accept_recall = core_accepted / n_core if n_core else None
    unknown_rate = unknown / len(rows) if rows else None

    return {
        "tau_conf": round(tau_c, 4),
        "tau_margin": round(tau_m, 4),
        "n": len(rows),
        "n_core": n_core,
        "n_non_core": n_non_core,
        "false_system_predictions": fp_core_pred,
        "non_system_fp_rate": fp_rate,
        "core_correct_recall": strict_recall,
        "core_accept_recall": accept_recall,
        "rejected_unknown_rate": unknown_rate,
    }


def grid_search(rows: Sequence[Dict[str, Any]],
                core_names: set,
                c_values: Optional[Sequence[float]] = None,
                m_values: Optional[Sequence[float]] = None) -> List[Dict[str, Any]]:
    c_values = c_values or [round(0.80 + 0.02 * i, 2) for i in range(7)]
    m_values = m_values or [round(0.25 + 0.05 * i, 2) for i in range(6)]
    grid: List[Dict[str, Any]] = []
    for tc in c_values:
        for tm in m_values:
            grid.append(evaluate(rows, tc, tm, core_names))
    return grid


def recommend(grid: Sequence[Dict[str, Any]],
              fp_limit: float = 0.01,
              recall_target: float = 0.92) -> Dict[str, Any]:
    feasible = [g for g in grid
                if g["non_system_fp_rate"] is not None
                and g["non_system_fp_rate"] < fp_limit]
    if feasible:
        # 召回最高；并列时选择更低门限（覆盖更多），再选 margin 更低。
        best = max(
            feasible,
            key=lambda g: (
                g["core_correct_recall"] if g["core_correct_recall"] is not None else -1,
                -g["tau_conf"], -g["tau_margin"],
            ),
        )
        meets_recall = (best["core_correct_recall"] or 0.0) >= recall_target
        return {
            "feasible": True,
            "meets_recall_target": meets_recall,
            "fp_limit": fp_limit,
            "recall_target": recall_target,
            "tau_conf": best["tau_conf"],
            "tau_margin": best["tau_margin"],
            "metrics": best,
            "selection": "max_correct_core_recall_under_fp_limit",
        }

    # 无可行阈值：折中最小化误判，再最大化召回；明确不可用于生产。
    best = min(
        grid,
        key=lambda g: (
            g["non_system_fp_rate"] if g["non_system_fp_rate"] is not None else 9.99,
            -(g["core_correct_recall"] or 0.0),
            g["tau_conf"], g["tau_margin"],
        ),
    )
    return {
        "feasible": False,
        "meets_recall_target": False,
        "fp_limit": fp_limit,
        "recall_target": recall_target,
        "tau_conf": best["tau_conf"],
        "tau_margin": best["tau_margin"],
        "metrics": best,
        "selection": "no_pair_met_fp_limit_best_compromise",
        "reason": "grid 内不存在 non_system_fp_rate < 1% 的阈值对；"
                  "需更多非体系负样本/更强模型，或放宽/收紧阈值后人工复核。",
    }


def write_curve_csv(grid: Sequence[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = ["tau_conf", "tau_margin", "n", "n_core", "n_non_core",
              "false_system_predictions", "non_system_fp_rate",
              "core_correct_recall", "core_accept_recall", "rejected_unknown_rate"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for g in grid:
            w.writerow({k: g.get(k) for k in fields})


def synthetic_demo(n_core: int = 120, n_non_core: int = 120,
                   seed: int = 7) -> List[Dict[str, Any]]:
    """生成**仅用于脚本自测**的分数分布；不代表任何真实模型/阈值结论。"""
    import random
    rng = random.Random(seed)
    core = sorted(DEFAULT_CORE_NAMES) + [f"体系英雄{i}" for i in range(8)]
    noncore = [f"非体系英雄{i}" for i in range(20)]
    rows: List[Dict[str, Any]] = []

    for i in range(n_core):
        name = rng.choice(core)
        # 多数高置信、margin 较大；少量边界样本。
        if i < int(n_core * 0.94):
            conf = rng.uniform(0.90, 0.995)
            margin = rng.uniform(0.32, 0.62)
        else:
            conf = rng.uniform(0.72, 0.89)
            margin = rng.uniform(0.12, 0.34)
        scores = {name: conf}
        others = sorted(core + noncore)
        for j, other in enumerate(others):
            if other == name:
                continue
            scores[other] = max(0.0, conf - margin - rng.random() * 0.05)
        rows.append({"path": f"synthetic/core/{i}.png", "label": name,
                     "scores": scores})

    for i in range(n_non_core):
        truth = rng.choice(noncore)
        # 约 1% 的非体系样本被高置信误判为体系（用于验证 <1% 边界）。
        high_fp = (i == 0)
        if high_fp:
            pred = rng.choice(core)
            conf, margin = 0.96, 0.48
        else:
            conf = rng.uniform(0.55, 0.86)
            margin = rng.uniform(0.03, 0.30)
            pred = truth if rng.random() < 0.6 else rng.choice(noncore)
        scores = {pred: conf}
        for other in noncore + core:
            if other == pred:
                continue
            scores[other] = max(0.0, conf - margin - rng.random() * 0.08)
        rows.append({"path": f"synthetic/noncore/{i}.png", "label": truth,
                     "scores": scores})
    return rows


def load_image_dir_as_rows(image_dir: str, model_path: str,
                           meta_path: Optional[str]) -> List[Dict[str, Any]]:
    """可选的“裁剪图 + ONNX 权重”模式：用 HeroClassifier 批量打分。"""
    import numpy as np
    from PIL import Image
    from vision_cls import HeroClassifier

    clf = HeroClassifier(model_path, meta_path)
    rows: List[Dict[str, Any]] = []
    for label in sorted(os.listdir(image_dir)):
        d = os.path.join(image_dir, label)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if os.path.splitext(fn)[1].lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            path = os.path.join(d, fn)
            img = np.asarray(Image.open(path).convert("RGB"))
            res = clf.classify_crops([img])[0]
            # classify_crops 只保留 top2；完整分数用于 margin 网格。
            scores = {item["name"]: item["conf"] for item in res.get("top2", [])}
            scores[res["raw_name"]] = res["conf"]
            rows.append({"path": path, "label": label, "scores": scores,
                         "conf": res["conf"], "margin": res["margin"]})
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="标定分类双门限并输出推荐 JSON/曲线 CSV")
    ap.add_argument("--scores", help="JSONL/CSV 分数文件")
    ap.add_argument("--image-dir", help="ImageFolder 裁剪目录（需配合 --model）")
    ap.add_argument("--model", help="分类 ONNX 路径（图像模式）")
    ap.add_argument("--meta", help="分类 meta JSON（图像模式）")
    ap.add_argument("--core", help="体系名单，逗号分隔；缺省用代码内保守默认")
    ap.add_argument("--core-file", help="体系名单文本文件（每行一个）")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--curve-csv", default=DEFAULT_CURVE)
    ap.add_argument("--fp-limit", type=float, default=0.01)
    ap.add_argument("--recall-target", type=float, default=0.92)
    ap.add_argument("--real", action="store_true",
                    help="声明输入为真实独立验证集；否则输出明确标记为非真实标定")
    ap.add_argument("--min-core-samples", type=int, default=100,
                    help="每类/总体最低体系样本量的完整性检查（默认 100）")
    ap.add_argument("--synthetic-demo", action="store_true",
                    help="用合成数据跑通脚本（结果不可用于真实门限）")
    args = ap.parse_args(argv)

    core_names = load_core_names(args)

    if args.synthetic_demo:
        rows = synthetic_demo()
        data_kind = "synthetic"
    elif args.image_dir:
        if not args.model:
            print("图像模式需要 --model", file=sys.stderr)
            return 2
        rows = load_image_dir_as_rows(args.image_dir, args.model, args.meta)
        data_kind = "real_images" if args.real else "unverified_images"
    elif args.scores:
        rows = load_rows(args.scores)
        data_kind = "real_scores" if args.real else "unverified_scores"
    else:
        ap.error("需要 --scores、--image-dir 或 --synthetic-demo")
        return 2

    if not rows:
        print("[calibrate] 没有可用样本", file=sys.stderr)
        return 2

    grid = grid_search(rows, core_names)
    rec = recommend(grid, args.fp_limit, args.recall_target)

    n_core = sum(1 for r in rows if r["label"] in core_names)
    enough = n_core >= args.min_core_samples
    calibrated = (
        args.real
        and rec["feasible"]
        and rec["meets_recall_target"]
        and enough
    )

    result = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "data_kind": data_kind,
        "calibrated": calibrated,
        "calibration_warning": (
            "阈值来自合成/未声明真实数据，或样本量/指标未达标；"
            "0.86/0.40 等默认值不是已标定事实。"
            if not calibrated else None
        ),
        "core_names": sorted(core_names),
        "n_rows": len(rows),
        "n_core_truth": n_core,
        "core_sample_check": {
            "required": args.min_core_samples,
            "passed": enough,
        },
        "recommended": rec,
        "threshold_grid": grid,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    write_curve_csv(grid, args.curve_csv)

    print(json.dumps({
        "data_kind": data_kind,
        "calibrated": calibrated,
        "n": len(rows),
        "recommended": {k: rec[k] for k in ("feasible", "tau_conf", "tau_margin",
                                            "meets_recall_target", "metrics")},
    }, ensure_ascii=False, indent=2))
    print(f"[calibrate] json -> {args.out}")
    print(f"[calibrate] curve -> {args.curve_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
