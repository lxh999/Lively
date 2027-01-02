# -*- coding: utf-8 -*-
"""Phase2 受限资源分类训练/评测入口（默认 CPU、小图、小 batch、短 epoch）。

设计目的：
- 不与 35B/4B 服务抢 GPU：默认 device=cpu、workers=0、AMP 关闭。
- 真实数据不足时仍可验证“ImageFolder -> 训练 -> ONNX/分数 JSONL -> 标定”链路；
  指标不能外推为生产门禁。
- 只写 --out 指定目录（默认 runs/p2_train/<name>），不写 DSH。

输出：
- <out>/weights/best.pt、last.pt（Ultralytics）
- <out>/eval_metrics.json：top1、逐类、混淆矩阵、样本数
- <out>/score_rows.jsonl：全类概率（供 calibrate_thresholds.py）
- <out>/predictions.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRETRAINED = Path(r"D:\DSH\tftbot\_p2\yolo11n-cls.pt")


def ensure_trainable_subset(split_dir: Path, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Ultralytics 要求 train/val 类别集合一致；只保留 train 与 val 都有的类别。

    仅有 val、没有 train 的稀有类无法学习，不删除原始清单，只在训练子集里排除，
    并把排除数量写入返回报告。
    """
    train = split_dir / "train"
    val = split_dir / "val"
    train_classes = {p.name for p in train.iterdir() if p.is_dir()} if train.exists() else set()
    val_classes = {p.name for p in val.iterdir() if p.is_dir()} if val.exists() else set()
    # 训练集保留所有类别（包括本次没有独立 val 的稀有类）；验证集仅保留能映射到
    # 训练类名的样本，避免 Ultralytics 因 val-only 类报错。
    train_keep = sorted(train_classes)
    val_keep = sorted(train_classes & val_classes)
    excluded_val_only = sorted(val_classes - train_classes)
    excluded_train_no_val = sorted(train_classes - val_classes)
    keep = train_keep
    for split, classes in (("train", train_keep), ("val", val_keep)):
        src_root = split_dir / split
        dst_root = out_dir / split
        dst_root.mkdir(parents=True, exist_ok=True)
        for cls in classes:
            src = src_root / cls
            dst = dst_root / cls
            if dst.exists():
                continue
            # 同盘用硬链接/复制；训练需要普通文件。优先硬链接，失败再复制。
            try:
                dst.mkdir(parents=True, exist_ok=True)
                for f in src.iterdir():
                    if f.is_file():
                        target = dst / f.name
                        if not target.exists():
                            try:
                                os.link(f, target)
                            except OSError:
                                shutil.copy2(f, target)
            except Exception:
                shutil.copytree(src, dst, dirs_exist_ok=True)
    stats = {
        "source": str(split_dir), "out": str(out_dir),
        "train_classes": train_keep, "val_classes_used": val_keep,
        "excluded_val_only_classes": excluded_val_only,
        "train_classes_without_val": excluded_train_no_val,
        "train_files": sum(len(list((out_dir / "train" / c).iterdir())) for c in train_keep),
        "val_files": sum(len(list((out_dir / "val" / c).iterdir())) for c in val_keep),
    }
    (out_dir / "trainable_subset.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir, stats


def evaluate(model, val_dir: Path, names: dict[int, str], out_dir: Path,
             imgsz: int, batch: int) -> dict[str, Any]:
    files = [p for p in sorted(val_dir.rglob("*"))
             if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    by_true: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    correct = 0
    top3_correct = 0
    for fp in files:
        truth = fp.parent.name
        res = model.predict(str(fp), imgsz=imgsz, batch=batch, device="cpu",
                           verbose=False, save=False)[0]
        probs = res.probs
        data = probs.data.detach().cpu().numpy().tolist()
        idx = int(probs.top1)
        conf = float(probs.top1conf)
        pred = names.get(idx, str(idx))
        ok = pred == truth
        correct += int(ok)
        top3_idx = sorted(range(len(data)), key=lambda i: data[i], reverse=True)[:3]
        top3_names = [names.get(i, str(i)) for i in top3_idx]
        top3_ok = truth in top3_names
        top3_correct += int(top3_ok)
        score = {names[i]: float(v) for i, v in enumerate(data)}
        row = {"path": str(fp), "label": truth, "pred": pred, "conf": conf,
               "margin": None, "scores": score, "correct": ok, "top3": top3_names,
               "top3_correct": top3_ok}
        # margin = top1-top2
        vals = sorted(data, reverse=True)
        row["margin"] = float(vals[0] - vals[1]) if len(vals) >= 2 else conf
        rows.append(row)
        by_true[truth].append(row)

    labels = sorted(names.values())
    matrix = {t: {p: 0 for p in labels} for t in labels}
    for r in rows:
        matrix[r["label"]][r["pred"]] += 1
    per_class = {}
    for label, rs in by_true.items():
        n = len(rs)
        c = sum(r["correct"] for r in rs)
        per_class[label] = {"n": n, "correct": c, "top1": round(c / n, 4) if n else None}

    metrics = {
        "n_val": len(files), "top1": round(correct / len(files), 4) if files else None,
        "top3": round(top3_correct / len(files), 4) if files else None,
        "correct": correct, "top3_correct": top3_correct,
        "per_class": per_class, "confusion_matrix": matrix,
        "note": "CPU 小模型、弱标签与多视觉域混合；top1/top3 仅描述该独立分组 val，不代表生产门禁。",
    }
    (out_dir / "eval_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "pred", "conf", "margin", "correct", "top3", "top3_correct"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    with (out_dir / "score_rows.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"path": r["path"], "label": r["label"],
                                "conf": r["conf"], "margin": r["margin"],
                                "scores": r["scores"]}, ensure_ascii=False) + "\n")
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True, help="dataset_split 输出目录（含 train/val）")
    ap.add_argument("--name", default="p2_cls_cpu")
    ap.add_argument("--out-root", default=str(PKG_ROOT / "runs" / "p2_train"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--model", default=str(DEFAULT_PRETRAINED))
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args(argv)

    split_dir = Path(args.split_dir)
    out_dir = Path(args.out_root) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    trainable_dir, subset_stats = ensure_trainable_subset(split_dir, out_dir / "trainable")
    print("[train] subset", json.dumps(subset_stats, ensure_ascii=False))

    from ultralytics import YOLO
    model_path = args.model if Path(args.model).exists() else "yolo11n-cls.pt"
    model = YOLO(model_path)
    if not args.skip_train:
        model.train(
            data=str(trainable_dir), epochs=args.epochs, imgsz=args.imgsz,
            batch=args.batch, device="cpu", workers=0, amp=False,
            project=str(Path(args.out_root)), name=args.name, exist_ok=True,
            verbose=True, plots=False,
        )

    best = out_dir / "weights" / "best.pt"
    if not best.exists():
        # Ultralytics 有时把运行目录放在 project/name，已是上述路径；再做一次查找。
        candidates = list(Path(args.out_root).glob(f"{args.name}/weights/best.pt"))
        if not candidates:
            print(f"[train] best.pt not found under {args.out_root}", file=sys.stderr)
            return 2
        best = candidates[0]

    eval_model = YOLO(str(best))
    names = eval_model.names
    if not isinstance(names, dict):
        names = {i: str(n) for i, n in enumerate(names)}
    metrics = evaluate(eval_model, trainable_dir / "val", names, out_dir,
                       args.imgsz, args.batch)
    print("[eval]", json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"},
                               ensure_ascii=False, indent=2))
    print("[artifacts]", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
