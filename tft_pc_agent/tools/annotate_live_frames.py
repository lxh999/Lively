# -*- coding: utf-8 -*-
"""Phase2 实盘帧离线结构标注器（只读取采集目录，不写 DSH、不操作驱动/鼠标）。

输出：
- frames_index.jsonl：帧时间、HUD、缩放后的棋盘/备战/装备/商店矩形；
- annotations.jsonl：阶段来源、商店 OCR 名/置信度、逐槽 auto occupancy、
  可选驱动日志弱字段（occ/occ_bench/board/roster）；
- occupancy_features.jsonl：供 CPU 占用模型训练的裁剪特征与来源标签；
- qa/：抽样帧的标框拼图。

重要边界：
- OCR 名称是 weak_ocr，不是人工英雄 GT；
- auto occupancy 是视觉规则/模型特征，不是人工逐格真值；
- 驱动 board/roster 多为帧级名字，缺少稳定 r/c 映射时不伪造坐标；
- phase_visual 是采集方人工标签；未标注帧只给 manifest 粗阶段或 unknown。
"""
from __future__ import annotations

import argparse
import bisect
import dataclasses
import hashlib
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COLLECT = PKG_ROOT / "data" / "live_collect_20270102"
DEFAULT_OUT = PKG_ROOT / "data" / "p2_live_20270102"
DEFAULT_QA = PKG_ROOT / "runs" / "p2_live_20270102" / "qa"
QA_NS = [0, 18, 36, 49, 95, 132, 150, 176, 202, 225, 232, 235]
FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clip_box(box: tuple[float, float, float, float], shape: tuple[int, ...]) -> list[int]:
    h, w = shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, min(w - 1, int(round(x1))))
    y1 = max(0, min(h - 1, int(round(y1))))
    x2 = max(1, min(w, int(round(x2))))
    y2 = max(1, min(h, int(round(y2))))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid box {box} for shape {shape}")
    return [x1, y1, x2, y2]


def board_box(layout, r: int, c: int, shape: tuple[int, ...]) -> list[int]:
    cx, cy = layout.board_cell(r, c, shape)
    sx = shape[1] / layout.logical_w
    sy = shape[0] / layout.logical_h
    hx = float(layout.cfg.get("board", {}).get("half_span_x", 44)) * sx
    hy = float(layout.cfg.get("board", {}).get("half_span_y", 28)) * sy
    return clip_box((cx - hx, cy - hy, cx + hx, cy + hy), shape)


def occupancy_features(crop: np.ndarray) -> dict[str, float]:
    """计算与颜色/边缘/局部背景差异有关的轻量特征。"""
    if crop is None or crop.size == 0:
        return {}
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, w = gray.shape
    b = max(2, min(6, min(h, w) // 8))
    border = np.concatenate([
        crop[:b, :, :].reshape(-1, 3), crop[-b:, :, :].reshape(-1, 3),
        crop[:, :b, :].reshape(-1, 3), crop[:, -b:, :].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(crop.astype(np.float32) - bg, axis=2)
    edges = cv2.Canny(gray, 50, 150)
    dark = (gray < 45).mean()
    bright = (gray > 215).mean()
    return {
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "sat_mean": float(hsv[:, :, 1].mean()),
        "sat_median": float(np.median(hsv[:, :, 1])),
        "edge_density": float((edges > 0).mean()),
        "color_dist_mean": float(dist.mean()),
        "color_dist_p90": float(np.quantile(dist, 0.9)),
        "dark_frac": float(dark),
        "bright_frac": float(bright),
    }


def auto_occupancy(kind: str, feats: dict[str, float]) -> tuple[bool, float]:
    """无监督启发式；阈值来自离线观察，需人工/弱标签校准。返回 (label, score)。"""
    if not feats:
        return False, 0.0
    if kind == "bench":
        # 备战空槽通常低饱和、低边缘；英雄图标/装备有明显颜色与轮廓。
        score = (
            0.34 * min(1.0, max(0.0, (feats["std"] - 7.0) / 22.0)) +
            0.28 * min(1.0, max(0.0, (feats["sat_mean"] - 18.0) / 70.0)) +
            0.20 * min(1.0, feats["edge_density"] / 0.10) +
            0.18 * min(1.0, max(0.0, (feats["color_dist_mean"] - 12.0) / 35.0))
        )
        occupied = score >= 0.42 and feats["std"] >= 10.0 and (
            feats["edge_density"] >= 0.025 or feats["sat_mean"] >= 35.0 or
            feats["color_dist_mean"] >= 24.0
        )
    else:
        # 棋盘地形纹理更多，阈值略高。
        score = (
            0.30 * min(1.0, max(0.0, (feats["std"] - 9.0) / 24.0)) +
            0.25 * min(1.0, max(0.0, (feats["sat_mean"] - 20.0) / 75.0)) +
            0.23 * min(1.0, feats["edge_density"] / 0.12) +
            0.22 * min(1.0, max(0.0, (feats["color_dist_mean"] - 14.0) / 38.0))
        )
        occupied = score >= 0.48 and feats["std"] >= 12.0 and (
            feats["edge_density"] >= 0.035 or feats["sat_mean"] >= 42.0 or
            feats["color_dist_mean"] >= 28.0
        )
    return bool(occupied), round(float(score), 4)


def resolve_phase(frame: dict[str, Any], ocr_shop_open: bool | None = None) -> tuple[str, str]:
    visual = frame.get("phase_visual")
    if visual and visual != "unlabeled":
        return str(visual), "manifest_phase_visual"
    if frame.get("phase") == "augment":
        return "augment_driver", "manifest_phase_event"
    if frame.get("phase") == "carousel":
        return "carousel_driver", "manifest_phase_event"
    # prep_or_combat 不能仅凭商店是否打开区分；OCR 商店只作为证据，不伪造细分阶段。
    if frame.get("phase") in ("prep_or_combat", "prep", "combat"):
        return str(frame["phase"]), "manifest_driver_coarse"
    return "unknown", "no_phase_evidence"


def load_driver_log(path: Path) -> tuple[list[float], list[dict[str, Any]]]:
    times: list[float] = []
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return times, rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            x = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = x.get("t")
        if isinstance(t, (int, float)):
            times.append(float(t))
            rows.append(x)
    return times, rows


def nearest_driver(times: list[float], rows: list[dict[str, Any]], t: float,
                   max_dt: float = 3.0) -> dict[str, Any]:
    if not times:
        return {}
    i = bisect.bisect_left(times, t)
    candidates = []
    for j in (i - 1, i):
        if 0 <= j < len(times):
            dt = abs(times[j] - t)
            if dt <= max_dt:
                candidates.append((dt, rows[j]))
    if not candidates:
        return {}
    dt, x = min(candidates, key=lambda z: z[0])
    out = {"dt_s": round(dt, 3)}
    for key in ("occ", "occ_bench", "board", "roster", "shop", "placed", "sell", "items", "lv", "gold", "stage"):
        if key in x and x[key] not in (None, "", [], {}):
            out[key] = x[key]
    # occ 历史上是槽位索引列表；只在元素均为整数时作为弱位置标签。
    occ = x.get("occ")
    if isinstance(occ, list) and occ and all(isinstance(v, int) for v in occ):
        out["bench_weak_slots"] = occ
    if isinstance(x.get("occ_bench"), int):
        out["bench_weak_count"] = x["occ_bench"]
    return out


def draw_qa(image_bgr: np.ndarray, slots: list[dict[str, Any]], shop: list[dict[str, Any]],
            n: int, phase: str, out_path: Path) -> None:
    img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(str(FONT_PATH), 18)
    except Exception:
        font = ImageFont.load_default()
    colors = {"board": (80, 180, 255), "bench": (80, 255, 120),
              "item": (255, 220, 70), "shop": (255, 100, 220)}
    for s in slots:
        box = s["box"]
        color = colors.get(s["kind"], (255, 255, 255))
        if s.get("occupancy"):
            draw.rectangle(box, outline=color, width=4)
            label = f"{s['kind'][0]}{s.get('r') or s.get('i')}:1 {s.get('occ_score','')}"
        else:
            draw.rectangle(box, outline=(90, 90, 90), width=2)
            label = ""
        if label:
            draw.text((box[0], max(0, box[1] - 20)), label, fill=color, font=font)
    for c in shop:
        box = c.get("box")
        if box:
            draw.rectangle(box, outline=colors["shop"], width=3)
            if c.get("name"):
                draw.text((box[0], max(0, box[1] - 20)), c["name"], fill=colors["shop"], font=font)
    draw.text((20, 20), f"n={n} {phase}", fill=(255, 255, 0), font=font)
    img = img.resize((1280, 720), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=90)


def process_frame(frame: dict[str, Any], image_path: Path, layout, ocr,
                 driver_times, driver_rows, qa_dir: Path, write_qa: bool) -> tuple[dict, dict, list[dict]]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    shape = img.shape
    n = int(frame["n"])
    t = float(frame.get("t") or frame.get("mtime") or 0.0)
    frame_hash = sha1_file(image_path)

    hud_ocr = {}
    try:
        hud = ocr.read_hud(img)
        hud_ocr = dataclasses.asdict(hud)
    except Exception as e:  # OCR 失败不能阻塞整批
        hud_ocr = {"error": f"{type(e).__name__}: {e}"}
    hud_manifest = frame.get("hud") or {}
    hud_merged = {}
    for k in ("stage", "lv", "gold", "hp", "xp_cur", "xp_max"):
        ov = hud_ocr.get(k)
        mv = hud_manifest.get(k)
        hud_merged[k] = ov if ov not in (None, "") else mv
    # OCR 内部字段命名兼容。
    if hud_merged.get("xp_cur") is None:
        hud_merged["xp_cur"] = hud_ocr.get("xp_cur")
    if hud_merged.get("xp_max") is None:
        hud_merged["xp_max"] = hud_ocr.get("xp_max")

    try:
        shop_read = ocr.read_shop(img)
        shop_cards = []
        for c in shop_read.cards:
            box = None
            try:
                slot = layout.shop_slot(c.index, shape)
                box = list(slot.card)
            except Exception:
                pass
            shop_cards.append({
                "i": c.index, "name": c.name, "raw": c.raw,
                "score": round(float(c.score), 4), "accepted": bool(c.accepted),
                "reason": c.reason, "cost": c.cost, "box": box,
                "label_kind": "weak_ocr" if c.accepted and c.name else None,
            })
        shop_open = bool(shop_read.open)
        shop_fingerprint = shop_read.fingerprint
    except Exception as e:
        shop_open = None
        shop_fingerprint = None
        shop_cards = [{"i": i, "name": None, "score": 0.0, "accepted": False,
                       "reason": f"shop_ocr_error:{type(e).__name__}", "box": None}
                      for i in range(5)]

    phase, phase_source = resolve_phase(frame, shop_open)
    driver_weak = nearest_driver(driver_times, driver_rows, t)
    if driver_weak:
        # 时间对齐只用于弱标签；不把驱动日志的棋盘名强行分配给 r/c。
        phase_source += "+driver_log_aligned"

    slots: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    for r, c in layout.all_board_cells():
        box = board_box(layout, r, c, shape)
        crop = img[box[1]:box[3], box[0]:box[2]]
        feats = occupancy_features(crop)
        occ, score = auto_occupancy("board", feats)
        weak = None
        if isinstance(driver_weak.get("bench_weak_slots"), list):
            weak = None  # board 坐标语义不同，不把 bench 索引当 board 标签
        rec = {
            "kind": "board", "r": r, "c": c, "i": None, "box": box,
            "center": [round((box[0] + box[2]) / 2, 1), round((box[1] + box[3]) / 2, 1)],
            "occupancy": occ, "occ_score": score, "label_source": "auto_rule",
            "manual_label": None, "weak_label": None,
            "features": feats,
        }
        slots.append(rec)
        feature_rows.append({"n": n, "frame_hash": frame_hash, "source_path": str(image_path),
                             "kind": "board", "r": r, "c": c, "i": None, "box": box,
                             "auto_occupancy": occ, "occ_score": score,
                             "weak_occupancy": None, "label_source": "auto_rule", **feats})
    for i in layout.all_bench_slots():
        box = clip_box(layout.bench_capture_box(i, shape), shape)
        crop = img[box[1]:box[3], box[0]:box[2]]
        feats = occupancy_features(crop)
        occ, score = auto_occupancy("bench", feats)
        weak = None
        weak_source = None
        if i in (driver_weak.get("bench_weak_slots") or []):
            weak, weak_source = True, "driver_occ_slot_index"
        elif isinstance(driver_weak.get("bench_weak_count"), int):
            # 只有数量、没有槽位集合时不逐格指定，避免错误位置。
            weak = None
        rec = {
            "kind": "bench", "r": None, "c": None, "i": i, "box": box,
            "center": [round((box[0] + box[2]) / 2, 1), round((box[1] + box[3]) / 2, 1)],
            "occupancy": occ, "occ_score": score,
            "label_source": weak_source or "auto_rule",
            "manual_label": None, "weak_label": weak,
            "features": feats,
        }
        slots.append(rec)
        feature_rows.append({"n": n, "frame_hash": frame_hash, "source_path": str(image_path),
                             "kind": "bench", "r": None, "c": None, "i": i, "box": box,
                             "auto_occupancy": occ, "occ_score": score,
                             "weak_occupancy": weak, "label_source": weak_source or "auto_rule", **feats})
    for e in layout.all_item_slots():
        try:
            box = clip_box(layout.roi(f"item_slot_{e}", shape), shape)
        except Exception:
            cx, cy = layout.item_slot(e, shape)
            sx, sy = shape[1] / layout.logical_w, shape[0] / layout.logical_h
            box = clip_box((cx - 15 * sx, cy - 15 * sy, cx + 15 * sx, cy + 15 * sy), shape)
        slots.append({"kind": "item", "r": None, "c": None, "i": e, "box": box,
                      "center": [round((box[0] + box[2]) / 2, 1), round((box[1] + box[3]) / 2, 1)],
                      "occupancy": None, "occ_score": None, "label_source": "geometry_only",
                      "manual_label": None, "weak_label": None})

    board_count = sum(s["occupancy"] for s in slots if s["kind"] == "board")
    bench_count = sum(s["occupancy"] for s in slots if s["kind"] == "bench")
    index_rec = {
        "n": n, "time_cst": frame.get("time_cst"), "t": t,
        "source_file": str(image_path), "frame_sha1": frame_hash,
        "width": shape[1], "height": shape[0],
        "phase_manifest": frame.get("phase"),
        "phase_visual_manifest": frame.get("phase_visual"),
        "phase": phase, "phase_source": phase_source,
        "hud": hud_merged, "hud_ocr": hud_ocr, "hud_manifest": hud_manifest,
        "shop_open": shop_open, "shop_fingerprint": shop_fingerprint,
        "board_boxes": [s["box"] for s in slots if s["kind"] == "board"],
        "bench_boxes": [s["box"] for s in slots if s["kind"] == "bench"],
        "item_boxes": [s["box"] for s in slots if s["kind"] == "item"],
        "shop_boxes": [c["box"] for c in shop_cards],
    }
    annotation_rec = {
        "n": n, "time_cst": frame.get("time_cst"), "t": t,
        "frame_sha1": frame_hash, "phase": phase, "phase_source": phase_source,
        "hud": hud_merged, "shop_open": shop_open, "shop_fingerprint": shop_fingerprint,
        "shop_cards": shop_cards,
        "occupancy_summary": {"board_auto": board_count, "bench_auto": bench_count,
                              "board_weak_count": driver_weak.get("board") and len(driver_weak["board"]),
                              "bench_weak_count": driver_weak.get("bench_weak_count")},
        "slots": slots,
        "driver_weak": driver_weak,
        "label_protocol": {
            "shop": "weak_ocr accepted by OCR reader; not human GT",
            "occupancy": "auto_rule score; manual review file overrides when present",
            "driver_board_names": "frame-level weak names; no r/c assignment unless log gives coordinates",
        },
    }
    if write_qa and n in QA_NS:
        out = qa_dir / f"qa_n{n:03d}.jpg"
        draw_qa(img, slots, shop_cards, n, phase, out)
    return index_rec, annotation_rec, feature_rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect-dir", default=str(DEFAULT_COLLECT))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--qa-dir", default=str(DEFAULT_QA))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-qa", action="store_true")
    args = ap.parse_args(argv)

    collect = Path(args.collect_dir)
    out = Path(args.out_dir)
    qa = Path(args.qa_dir)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    qa.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((collect / "manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]
    if args.limit:
        frames = frames[:args.limit]

    sys.path.insert(0, str(PKG_ROOT))
    from layout import load_layout
    from ocr_reader import OcrReader
    layout = load_layout()
    ocr = OcrReader(layout)
    dtimes, drows = load_driver_log(collect / "v3_log_window.jsonl")

    idx_path = out / "frames_index.jsonl"
    ann_path = out / "annotations.jsonl"
    feat_path = out / "occupancy_features.jsonl"
    # 增量续写：若中断，已处理 n 不重复。
    done = set()
    if idx_path.exists():
        for line in idx_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["n"])
            except Exception:
                pass
    stats = Counter()
    with idx_path.open("a", encoding="utf-8") as fi, \
         ann_path.open("a", encoding="utf-8") as fa, \
         feat_path.open("a", encoding="utf-8") as ff:
        for frame in frames:
            n = int(frame["n"])
            if n in done:
                stats["skipped_cached"] += 1
                continue
            image_path = collect / frame["file"]
            idx, ann, feats = process_frame(
                frame, image_path, layout, ocr, dtimes, drows, qa, not args.no_qa)
            fi.write(json.dumps(idx, ensure_ascii=False) + "\n")
            fa.write(json.dumps(ann, ensure_ascii=False) + "\n")
            for row in feats:
                ff.write(json.dumps(row, ensure_ascii=False) + "\n")
            fi.flush(); fa.flush(); ff.flush()
            stats["frames"] += 1
            stats[f"phase:{ann['phase']}"] += 1
            stats["shop_named"] += sum(bool(c.get("name")) for c in ann["shop_cards"])
            stats["bench_weak"] += sum(s.get("weak_label") is True for s in ann["slots"] if s["kind"] == "bench")
            if stats["frames"] % 10 == 0:
                print(f"processed {stats['frames']}/{len(frames)}", flush=True)

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "collect_dir": str(collect), "out_dir": str(out),
        "requested_frames": len(frames), "new_frames": stats["frames"],
        "skipped_cached": stats["skipped_cached"],
        "phase_counts": {k.split(":", 1)[1]: v for k, v in stats.items() if k.startswith("phase:")},
        "shop_named_cards": stats["shop_named"],
        "bench_driver_weak_slots": stats["bench_weak"],
        "outputs": {"frames_index": str(idx_path), "annotations": str(ann_path),
                    "occupancy_features": str(feat_path), "qa_dir": str(qa)},
    }
    (out / "annotation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
