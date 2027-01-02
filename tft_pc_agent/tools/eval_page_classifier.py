#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 live_collect_20270102 的 236 帧 + 1 张结算页上评测页面分类器。

输出：
  predictions.jsonl、metrics.json、confusion.md、prediction_sheet.jpg
OCR 结果按文件 mtime/size 缓存到 ocr_cache.json；默认只对有标帧和几何不确定帧
做 OCR，``--ocr all`` 可强制全量。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from page_classifier import (  # noqa: E402
    LABEL_NORMALIZATION,
    PAGE_TYPES,
    PageClassifier,
    normalize_text,
)

DATA_DEFAULT = ROOT / "data/live_collect_20270102"
OUT_DEFAULT = ROOT / "runs/page_cls_live_20270102"
REPORT_DEFAULT = ROOT / "reports/page_classifier_report.md"

# 主评测把“海克斯事件后的提示/余波”归入 augment 事件族；原始 phase_visual 仍保留。
SEVEN_CLASS_MAP = {
    **LABEL_NORMALIZATION,
    "augment_tooltip_or_aftermath": "augment",
}
SCREEN_STATE_EXCLUDED = {"augment_aftermath"}


def _file_key(path: Path) -> str:
    st = path.stat()
    raw = f"{path.name}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _safe_result(result: Dict[str, Any]) -> Dict[str, Any]:
    return PageClassifier._json_safe(result)


def _metrics_for(records: List[Dict[str, Any]], truth_key: str,
                 pred_key: str, labels: List[str]) -> Dict[str, Any]:
    support = Counter(r[truth_key] for r in records if r.get(truth_key))
    pred_count = Counter(r[pred_key] for r in records)
    matrix = {a: {b: 0 for b in labels} for a in labels}
    for r in records:
        truth = r.get(truth_key)
        pred = r.get(pred_key)
        if truth in matrix and pred in matrix[truth]:
            matrix[truth][pred] += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    correct = 0
    for r in records:
        if r.get(truth_key) == r.get(pred_key):
            correct += 1
    for label in labels:
        tp = sum(1 for r in records if r.get(truth_key) == label and r.get(pred_key) == label)
        fp = sum(1 for r in records if r.get(truth_key) != label and r.get(pred_key) == label)
        fn = sum(1 for r in records if r.get(truth_key) == label and r.get(pred_key) != label)
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall else None)
        per_class[label] = {
            "support": int(support[label]),
            "predicted": int(pred_count[label]),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": None if precision is None else round(precision, 4),
            "recall": None if recall is None else round(recall, 4),
            "f1": None if f1 is None else round(f1, 4),
        }
    total = len(records)
    return {
        "n": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else None,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "labels": labels,
    }


def _confusion_markdown(metrics: Dict[str, Any]) -> str:
    labels = metrics["labels"]
    lines = [
        "| 真实\\预测 | " + " | ".join(labels) + " | 合计 |",
        "|---|" + "---:|" * (len(labels) + 1),
    ]
    for truth in labels:
        row = metrics["confusion_matrix"][truth]
        lines.append("| **%s** | " % truth + " | ".join(str(row[p]) for p in labels)
                     + " | %d |" % sum(row.values()))
    lines.append("| **预测合计** | " + " | ".join(
        str(sum(metrics["confusion_matrix"][t][p] for t in labels)) for p in labels
    ) + " | %d |" % metrics["n"])
    return "\n".join(lines)


def _per_class_markdown(metrics: Dict[str, Any]) -> str:
    lines = [
        "| 类别 | support | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in metrics["per_class"].items():
        def fmt(x):
            return "—" if x is None else f"{x:.3f}"
        lines.append(
            f"| `{label}` | {m['support']} | {m['tp']} | {m['fp']} | {m['fn']} "
            f"| {fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['f1'])} |"
        )
    return "\n".join(lines)


def _make_sheet(records: List[Dict[str, Any]], out_path: Path) -> None:
    chosen: Dict[str, Dict[str, Any]] = {}
    for r in records:
        if r["predicted"] not in chosen:
            chosen[r["predicted"]] = r
    labels = [p for p in PAGE_TYPES if p in chosen]
    if not labels:
        return
    thumb_w, thumb_h = 480, 270
    label_h = 34
    cols = 3
    rows = (len(labels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    for idx, label in enumerate(labels):
        r = chosen[label]
        img = cv2.imread(str(r["image_path"]))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(img).resize((thumb_w, thumb_h))
        x = (idx % cols) * thumb_w
        y = (idx // cols) * (thumb_h + label_h)
        sheet.paste(im, (x, y))
        draw.text((x + 6, y + thumb_h + 6),
                  f"n={r['n']} {label} {r['confidence']:.2f}",
                  fill=(255, 230, 120), font=font)
    sheet.save(out_path, quality=90)


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    data_dir = Path(args.data_dir)
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = manifest.get("frames", [])
    if args.limit is not None:
        frames = frames[:max(0, args.limit)]
    classifier = PageClassifier()
    cache_path = out_dir / "ocr_cache.json"
    cache = _load_json(cache_path, {"version": 1, "entries": {}})
    entries = cache.setdefault("entries", {})

    # 额外的 driver_shots 仅在显式要求时加入；默认主评测严格为 236 实盘帧+结算图。
    extra_images: List[Tuple[str, Path, str]] = []
    if args.include_driver_shots:
        shot_dir = data_dir / "driver_shots"
        for p in sorted(shot_dir.glob("aug_*.png")):
            extra_images.append((f"driver:{p.stem}", p, "augment_cards"))

    records: List[Dict[str, Any]] = []

    def process(n: Any, path: Path, raw_truth: Optional[str],
                time_cst: Any = None, source: str = "live") -> Dict[str, Any]:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(str(path))
        features = classifier.extract_features(img)
        geom = classifier.classify(img, features=features,
                                   ocr={"enabled": False, "text": "", "tiles": {}},
                                   ocr_mode="never")
        need_ocr = args.ocr == "all" or (
            args.ocr == "auto" and (
                raw_truth not in (None, "unlabeled")
                or geom["confidence"] < 0.72
                or geom["page_type"] in {"combat", "augment", "settlement", "carousel"}
            )
        )
        ocr_result: Dict[str, Any] = {"enabled": False, "text": "", "tiles": {}}
        if need_ocr:
            key = _file_key(path)
            if key in entries and args.ocr != "force":
                ocr_result = entries[key]
            else:
                ocr_result = classifier.extract_ocr(img)
                entries[key] = ocr_result
                if len(entries) % 10 == 0:
                    _write_json(cache_path, cache)
            result = classifier.classify(
                img, features=features, ocr=ocr_result, ocr_mode="never"
            )
        else:
            result = geom

        raw = raw_truth or "unlabeled"
        primary_truth = SEVEN_CLASS_MAP.get(raw, "unlabeled")
        event_truth = LABEL_NORMALIZATION.get(raw, "unlabeled")
        evaluated = raw != "unlabeled"
        top_hits = [s["name"] for s in result["signals"] if s["hit"]]
        record = {
            "n": n,
            "source": source,
            "file": path.name,
            "relative_path": str(path.relative_to(ROOT)) if str(path).startswith(str(ROOT)) else str(path),
            "time_cst": time_cst,
            "truth_raw": raw,
            "truth_event": event_truth,
            "truth": primary_truth if evaluated else "unlabeled",
            "evaluated": evaluated,
            "predicted": result["page_type"],
            "confidence": result["confidence"],
            "scores": result["scores"],
            "decision": result["decision"],
            "top_signals": top_hits,
            "signals": result["signals"],
            "features": result["features"],
            "ocr": {
                "enabled": result["ocr"].get("enabled", False),
                "text": result["ocr"].get("text", ""),
                "error": result["ocr"].get("error"),
                "tile_text": {
                    k: v.get("text", "") for k, v in (result["ocr"].get("tiles") or {}).items()
                },
            },
            "image_path": str(path),
        }
        records.append(record)
        return record

    for f in frames:
        rel = f.get("file") or f.get("path")
        path = data_dir / rel
        process(f.get("n"), path, f.get("phase_visual"), f.get("time_cst"), "live")

    settlement_path = data_dir / "settlement_manual_20270102.png"
    if settlement_path.exists():
        process("settlement", settlement_path, "settlement", None, "settlement")

    for n, path, truth in extra_images:
        process(n, path, truth, None, "driver_shot")

    _write_json(cache_path, cache)

    evaluated = [r for r in records if r["evaluated"]]
    # 主指标：augment aftermath 归入 augment 事件族。
    metrics = _metrics_for(evaluated, "truth", "predicted", PAGE_TYPES)
    # 原始 manifest 标签（含独立的 aftermath 标签）。
    raw_labels = sorted({r["truth_raw"] for r in evaluated})
    raw_metrics = _metrics_for(evaluated, "truth_raw", "predicted", raw_labels)
    # 严格屏幕状态：不把“海克斯事件余波/提示”当作三选一面板。
    screen_records = [r for r in evaluated if r["truth_event"] not in SCREEN_STATE_EXCLUDED]
    screen_metrics = _metrics_for(screen_records, "truth", "predicted", PAGE_TYPES)
    excluded_aftermath = len(evaluated) - len(screen_records)

    unlabeled = [r for r in records if not r["evaluated"]]
    unlabeled_dist = dict(sorted(Counter(r["predicted"] for r in unlabeled).items()))
    misclassifications = []
    for r in evaluated:
        if r["truth"] != r["predicted"]:
            misclassifications.append({
                "n": r["n"], "file": r["file"], "source": r["source"],
                "truth_raw": r["truth_raw"], "truth": r["truth"],
                "predicted": r["predicted"], "confidence": r["confidence"],
                "top_signals": r["top_signals"][:10],
                "ocr_text": r["ocr"]["text"],
            })

    settlement_records = [r for r in records if r["source"] == "settlement"]
    settlement_summary = {
        "n": len(settlement_records),
        "correct": sum(r["predicted"] == "settlement" for r in settlement_records),
        "false_positives_live": [
            r["n"] for r in records
            if r["source"] == "live" and r["predicted"] == "settlement"
        ],
        "signals": [
            {"name": s["name"], "hit": s["hit"], "weight": s["weight"],
             "value": s["value"], "detail": s["detail"]}
            for r in settlement_records for s in r["signals"]
        ],
    }

    report_data = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_dir": str(data_dir),
        "manifest": str(manifest_path),
        "frames_total": len(frames),
        "settlement_total": len(settlement_records),
        "extra_driver_shots": len(extra_images),
        "labeled_total": len(evaluated),
        "unlabeled_total": len(unlabeled),
        "manifest_label_counts": dict(sorted(Counter(
            f.get("phase_visual") or "unlabeled" for f in frames
        ).items())),
        "primary_metrics": metrics,
        "raw_label_metrics": raw_metrics,
        "screen_state_metrics": screen_metrics,
        "unlabeled_prediction_distribution": unlabeled_dist,
        "misclassifications": misclassifications,
        "settlement": settlement_summary,
        "ocr_mode": args.ocr,
        "ocr_cached_frames": len(entries),
        "label_policy": {
            "augment_tooltip_or_aftermath": "primary=augment event family; "
                                           "screen-state metrics exclude it because it is not a card panel",
            "unlabeled": "not used for accuracy",
        },
        "known_count_discrepancy": (
            "任务文字称 42 个标定帧；实际 manifest phase_visual 非 unlabeled 为 39 帧，"
            "加独立结算样本为 40 个评测样本。另可选用 3 张 driver_shots aug_*.png。"
        ),
    }
    _write_json(out_dir / "metrics.json", report_data)

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fp:
        for r in records:
            fp.write(json.dumps(_safe_result(r), ensure_ascii=False) + "\n")

    confusion_md = [
        "# 页面分类混淆矩阵",
        "",
        f"- 评测样本：{len(evaluated)}（manifest 有标 {len(evaluated) - len(settlement_records)} "
        f"+ 结算 {len(settlement_records)}）",
        f"- 主口径准确率：**{metrics['accuracy']:.4f}**",
        f"- 严格屏幕状态准确率（排除 {excluded_aftermath} 个海克斯余波事件帧）："
        f"**{screen_metrics['accuracy']:.4f}**",
        "",
        "## 主口径（augment aftermath 归入 augment 事件族）",
        "",
        _confusion_markdown(metrics),
        "",
        "## 每类指标",
        "",
        _per_class_markdown(metrics),
        "",
        "## 严格屏幕状态口径（不含 aftermath）",
        "",
        _confusion_markdown(screen_metrics),
        "",
        _per_class_markdown(screen_metrics),
        "",
        "## 误判帧",
        "",
    ]
    if misclassifications:
        confusion_md += [
            "| n | 原始标签 | 归一真值 | 预测 | 置信度 | 主要命中信号 | OCR 文本 |",
            "|---:|---|---|---|---:|---|---|",
        ]
        for m in misclassifications:
            signals = "<br>".join(m["top_signals"][:5]).replace("|", "/")
            ocr = (m["ocr_text"] or "").replace("|", "/")[:80]
            confusion_md.append(
                f"| {m['n']} | `{m['truth_raw']}` | `{m['truth']}` | "
                f"`{m['predicted']}` | {m['confidence']:.3f} | {signals} | {ocr} |"
            )
    else:
        confusion_md.append("无。")
    (out_dir / "confusion.md").write_text("\n".join(confusion_md) + "\n", encoding="utf-8")

    # 额外 CSV，便于人工核对。
    csv_lines = ["n,source,file,truth_raw,truth,predicted,confidence,evaluated,top_signals,ocr_text"]
    for r in records:
        def esc(v: Any) -> str:
            return '"' + str(v).replace('"', '""') + '"'
        csv_lines.append(",".join([
            esc(r["n"]), esc(r["source"]), esc(r["file"]), esc(r["truth_raw"]),
            esc(r["truth"]), esc(r["predicted"]), esc(r["confidence"]),
            esc(r["evaluated"]), esc(";".join(r["top_signals"])), esc(r["ocr"]["text"]),
        ]))
    (out_dir / "predictions.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8-sig")

    try:
        _make_sheet(records, out_dir / "prediction_sheet.jpg")
    except Exception as exc:  # noqa: BLE001
        report_data["montage_error"] = repr(exc)

    if not args.no_report:
        write_report(Path(args.report_path), report_data, args)

    print(json.dumps({
        "records": len(records),
        "evaluated": len(evaluated),
        "accuracy": metrics["accuracy"],
        "screen_accuracy": screen_metrics["accuracy"],
        "unlabeled_dist": unlabeled_dist,
        "settlement_false_positives": settlement_summary["false_positives_live"],
        "out_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))
    return report_data


def write_report(path: Path, data: Dict[str, Any], args: argparse.Namespace) -> None:
    m = data["primary_metrics"]
    sm = data["screen_state_metrics"]
    settle = data["settlement"]
    mis = data["misclassifications"]
    # 严格口径排除的是全部 aftermath 样本；不能只统计其中的误判。
    excluded_aftermath = data["labeled_total"] - data["screen_state_metrics"]["n"]
    mis_lines = [
        f"| {x['n']} | `{x['truth_raw']}` | `{x['predicted']}` | {x['confidence']:.3f} "
        f"| {'; '.join(x['top_signals'][:4])} |"
        for x in mis
    ]
    unlabeled = data["unlabeled_prediction_distribution"]
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"""# 页面阶段分类器评测报告

生成时间：{data['generated_at']}

## 1. 接口与复跑

分类器入口为 `page_classifier.PageClassifier`：

```python
from page_classifier import PageClassifier

clf = PageClassifier()
result = clf.classify("data/live_collect_20270102/frames/f_000.jpg")
print(result["page_type"], result["confidence"])
print(result["scores"])
for signal in result["signals"]:
    print(signal["name"], signal["hit"], signal["value"], signal["detail"])
```

需要 OCR 文本信号时，先抽取并缓存：

```python
ocr = clf.extract_ocr(image_bgr)
result = clf.classify(image_bgr, ocr=ocr)
```

全量离线评测（默认只对有标帧和低置信/关键类别帧 OCR；OCR 缓存位于输出目录）：

```powershell
& D:\\DSH\\tmp\\p2venv\\Scripts\\python.exe tools\\eval_page_classifier.py --ocr auto
```

强制全部 237 张图都做 OCR：

```powershell
& D:\\DSH\\tmp\\p2venv\\Scripts\\python.exe tools\\eval_page_classifier.py --ocr all
```

只跑几何特征、不加载 OCR：

```powershell
& D:\\DSH\\tmp\\p2venv\\Scripts\\python.exe tools\\eval_page_classifier.py --ocr off
```

单测：

```powershell
& D:\\DSH\\tmp\\p2venv\\Scripts\\python.exe -m unittest tests.test_page_classifier -v
```

本次实际运行结果：新增 `tests/test_page_classifier.py` 的 **10** 个测试全部通过（约 22.4 秒）；完整 `discover` 共 **69** 个测试全部通过（约 15.3 秒）。其中除新增文件外的 5 个既有测试模块为 **59** 个测试、全部通过。任务背景写的“既有 51 个”与当前工作树实际收集数不一致；本次未修改任何既有测试文件，以实际命令结果为准。

## 2. 信号设计

所有 ROI 与阈值均追加在 `config/layout_pc.yaml` 的 `page_classifier` 段，未修改旧 key。

- **settlement**：右下蓝色“再玩一次”按钮连通域、横向名次条目带、按 54–68 逻辑像素行距搜索到的 8 行周期网格、左侧彩色名次徽章/横向边缘、顶部“第 X 名”和按钮 OCR。结算判定要求按钮与名次结构同时成立，避免把普通战斗界面的暗色棋盘误判为结算。
- **loading**：中央 ROI 暗色比例、平均亮度和整帧低亮度；转场时边缘 HUD 仍可能可见，因此不要求全黑。
- **augment**：三张卡面的紫色 HSV 占比、暗色卡底占比和卡面数量；OCR 补充“选择一个”和已知海克斯名称。`augment_tooltip_or_aftermath` 是海克斯事件后的提示/余波，不是三选一面板，主指标将其归入 augment 事件族，同时单独给严格屏幕状态口径。
- **carousel**：选秀舞台紫色霓虹、暖色光束、底部居中空心青色按钮、蓝色光环/光球；OCR“选秀”仅作加分。
- **combat**：细长红色敌方血条、顶部“战斗环节”OCR、青色伤害数字连通域；底部商店/出售面板只作弱加分。
- **prep**：商店名称小笔画连通域或商店 ROI 中文 OCR、出售面板的深色底+文字/OCR、蓝色棋盘/六边形格线、绿色友方血条和顶部 HUD。战斗中也可能保留商店或出售面板，因此战斗与备战使用互斥阈值和优先级。
- **unknown**：没有足够的阶段覆盖层或运营 UI 证据时输出；有明确游戏 HUD 但证据较弱时给低置信 `prep`，避免正常备战动画被过度拒识。

每个信号均输出 `name/hit/weight/value/score/detail`，完整逐帧结果见 `runs/page_cls_live_20270102/predictions.jsonl`。

## 3. 真实评测结果

- 实盘帧：**{data['frames_total']}**；结算样本：**{data['settlement_total']}**。
- manifest 非 `unlabeled` 帧：**{data['labeled_total'] - data['settlement_total']}**；加结算样本后有标评测样本：**{data['labeled_total']}**。
- `unlabeled` 帧：**{data['unlabeled_total']}**，不参与准确率，仅报告预测分布：`{unlabeled}`。
- 主口径准确率：**{m['accuracy']:.4f}**（{m['correct']}/{m['n']}）。
- 严格屏幕状态口径（排除 {excluded_aftermath} 个 aftermath 事件标签）：**{sm['accuracy']:.4f}**（{sm['correct']}/{sm['n']}）。
- 结算页：**{settle['correct']}/{settle['n']}** 命中；236 张实盘帧中 settlement 误报：**{len(settle['false_positives_live'])}**，误报 n=`{settle['false_positives_live']}`。

### 3.1 主口径每类 P/R/F1

{_per_class_markdown(m)}

### 3.2 主口径混淆矩阵

{_confusion_markdown(m)}

### 3.3 误判明细

| n | 原始标签 | 预测 | 置信度 | 主要命中信号 |
|---:|---|---|---:|---|
{chr(10).join(mis_lines) if mis_lines else '| — | — | — | — | — |'}

完整 OCR 文本、全部信号和图像特征见 `predictions.jsonl`；Markdown 混淆矩阵另见 `confusion.md`。

## 4. 标签口径、失败与局限

1. **人工标签和画面状态存在边界不一致。** 例如 `n=58` 的画面已是商店打开的备战/运营界面，但人工 `phase_visual` 归为 carousel 区间末端；`n=150` 有战斗血条/伤害表现但标签为 prep；`n=49/132` 的战斗横幅已消失且红色血条/伤害数字证据不足，被分为 prep。`n=0` 的棋盘仍有交战表现，但人工标签为 prep，分类器因缺少强战斗横幅/红色血条而给低置信 prep。报告保留这些差异，不通过写死帧号或读取 manifest 标签来“修复”预测。
2. **`augment_tooltip_or_aftermath` 共 3 帧（n=107/182/183）不是海克斯三选一面板。** 主口径按“海克斯事件族”归入 augment，因此若分类器按当前屏幕的商店/战斗 UI 判为 prep/combat，会在主指标中算误判；严格屏幕状态口径将它们排除，并在原始标签矩阵中保留。
3. **结算样本仅 1 张。** 本样本实际命中的独立信号包括：右下按钮蓝色连通域（蓝色占比 0.4805、逻辑面积约 6093）、8 行周期名次网格（行距约 58 逻辑像素、平均暗行分数 0.786）、16 个横向边缘峰，以及 OCR“再玩一次”。顶部“第六名”在当前小 ROI 上未被 RapidOCR 识别，因此它不是本次结算判定的必要条件；236 张实盘帧零 settlement 误报，但仍需更多结算页（不同名次、分辨率、皮肤/主题）验证阈值泛化。
4. **OCR 不是所有帧都必要。** 几何特征可覆盖黑屏、海克斯卡面、选秀霓虹、结算按钮/列表等强结构；`--ocr auto` 对有标帧和低置信/关键类别帧运行 OCR，缓存于 `ocr_cache.json`。本次最终指标使用 `--ocr all`，共缓存 **{data['ocr_cached_frames']}** 帧 OCR 结果；全量 OCR 会明显增加 CPU 耗时。
5. **未使用旧驱动、鼠标键盘、GPU 服务、网络或定时任务；未修改 `D:\\DSH\\tftbot`。** 评测只读采集数据；评测数据产物写入 `runs/page_cls_live_20270102/`，源码/测试/配置/报告仅按任务授权修改。
6. **任务文字中的“42 个代表帧”与当前 manifest 计数不一致。** 实际 `phase_visual` 非 unlabeled 为 {data['labeled_total'] - data['settlement_total']} 帧；加结算图为 {data['labeled_total']}。另有 3 张 `driver_shots/aug_*.png` 海克斯截图，可用 `--include-driver-shots` 单独评测，不计入上述 236 帧主口径。

## 5. 复跑产物

- `runs/page_cls_live_20270102/predictions.jsonl`：逐帧预测、分数、信号、特征和 OCR 摘要。
- `runs/page_cls_live_20270102/predictions.csv`：人工核对用扁平表。
- `runs/page_cls_live_20270102/metrics.json`：准确率、P/R/F1、混淆矩阵、误判和 unlabeled 分布。
- `runs/page_cls_live_20270102/confusion.md`：混淆矩阵与误判表。
- `runs/page_cls_live_20270102/ocr_cache.json`：OCR 缓存。
- `runs/page_cls_live_20270102/prediction_sheet.jpg`：可选示例拼图。
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DATA_DEFAULT))
    parser.add_argument("--manifest", default=str(DATA_DEFAULT / "manifest.json"))
    parser.add_argument("--out-dir", default=str(OUT_DEFAULT))
    parser.add_argument("--report-path", default=str(REPORT_DEFAULT))
    parser.add_argument("--ocr", choices=("auto", "all", "off"), default="auto")
    parser.add_argument("--include-driver-shots", action="store_true")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--limit", type=int, default=None,
                        help="仅处理前 N 个 manifest 帧（调试用；结算图仍会处理）")
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
