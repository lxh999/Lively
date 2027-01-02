# -*- coding: utf-8 -*-
"""Phase2 真实弱标签/GT 裁剪数据集构建器（只读 DSH，写 tft_pc_agent/data）。

输入：
- data/gt_phase1.json：124 帧人工核对的商店名、等级/经验/金币、装备槽名称；
- D:\\DSH\\tftbot\\_p2\\labeled\\<英雄>\\*.jpg：26 张买入时英雄裁图；
- D:\\DSH\\tftbot\\_p2\\crops\\meta.json：棋盘/备战自动裁剪坐标（仅几何核对）。

输出（不复制整盘截图，只写裁剪结果与清单）：
- data/p2_shop_cls/images/<英雄>/...jpg + manifest.jsonl
- data/p2_item_cls/images/<装备名>/...jpg + manifest.jsonl
- data/p2_unit_manual/images/<英雄>/...jpg + manifest.jsonl
- data/p2_build_summary.json、data/p2_geometry_metrics.json

诚实边界：
- GT 没有真实 game_id/stage；game_id 用 mtime 间隔 120s 的启发式连续采集段，
  stage 统一 unknown。切分仍按时间桶；装备额外按 items_state_v2 指纹簇绑定，
  避免同一装备图标跨 train/val。
- 商店/装备是独立视觉域；不能把商店卡指标冒充棋盘/备战英雄分类指标。
- 本脚本不产生任何检测框（star/orb/anvil）标签，也不把合成图混入真实集。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

PKG_ROOT = Path(__file__).resolve().parents[1]
DATA = PKG_ROOT / "data"
RUNS = PKG_ROOT / "runs"
DSH = Path(r"D:\DSH\tftbot")
GT_PATH = DATA / "gt_phase1.json"
LABELED = DSH / "_p2" / "labeled"
CROPS = DSH / "_p2" / "crops"
SHOTS = DSH / "shots"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
INVALID_FS = re.compile(r'[\\/:*?"<>|\r\n\t]+')


def safe_name(name: str) -> str:
    return INVALID_FS.sub("_", str(name)).strip(" .") or "unknown"


def session_ids(frames: list[dict[str, Any]], gap_s: float = 120.0) -> dict[str, str]:
    """按 mtime 间隔切启发式采集段；真实 game_id 缺失，不能声称是对局 ID。"""
    ordered = sorted(frames, key=lambda x: float(x.get("mtime") or 0))
    ids: dict[str, str] = {}
    idx = -1
    last = None
    for fr in ordered:
        ts = float(fr.get("mtime") or 0)
        if idx < 0 or last is None or ts - last > gap_s:
            idx += 1
            day = datetime.fromtimestamp(ts).strftime("%Y%m%d") if ts else "nodate"
            gid = f"{day}_heur{idx:02d}"
        ids[fr.get("path") or fr.get("file") or f"idx{len(ids)}"] = gid
        last = ts
    return ids


def image_quality(path: Path, im: Image.Image) -> dict[str, float]:
    try:
        stat = ImageStat.Stat(im.convert("L"))
        return {"mean": round(float(stat.mean[0]), 3), "std": round(float(stat.stddev[0]), 3)}
    except Exception:
        return {"mean": None, "std": None}


def save_crop(src: Path, box: tuple[int, int, int, int] | None, dst: Path) -> dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        if box is None:
            crop = im
            box = (0, 0, w, h)
        else:
            x1, y1, x2, y2 = box
            x1 = max(0, min(w, int(round(x1))))
            y1 = max(0, min(h, int(round(y1))))
            x2 = max(0, min(w, int(round(x2))))
            y2 = max(0, min(h, int(round(y2))))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"invalid crop box {box} for {w}x{h}")
            crop = im.crop((x1, y1, x2, y2))
        q = image_quality(src, crop)
        crop.save(dst, format="JPEG", quality=95)
        return {"width": crop.width, "height": crop.height, "box": [int(v) for v in box], **q}


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_gt_crops(layout, out_root: Path, gt: dict[str, Any]) -> tuple[list[dict], list[dict], dict]:
    frames = gt.get("frames", [])
    gid = session_ids(frames)
    shop_rows: list[dict] = []
    item_rows: list[dict] = []
    errors: list[dict] = []
    shop_counter: Counter = Counter()
    item_counter: Counter = Counter()

    for fi, fr in enumerate(frames):
        src = Path(fr.get("path") or fr.get("file") or "")
        if not src.is_absolute():
            src = SHOTS / src.name
        if not src.exists():
            errors.append({"frame_index": fi, "path": str(src), "error": "missing_source"})
            continue
        ts = float(fr.get("mtime") or src.stat().st_mtime)
        game_id = gid.get(fr.get("path") or fr.get("file") or str(src), "unknown_heur")
        date = datetime.fromtimestamp(ts).strftime("%Y%m%d_%H%M%S")
        with Image.open(src) as im:
            shape = (im.height, im.width, 3)

        # 商店：Agent A shop_slot(i).card 是逻辑/物理坐标，按真实帧 shape 缩放。
        for si, name in enumerate(fr.get("shop") or []):
            if not name:
                continue
            try:
                slot = layout.shop_slot(si, shape)
                if isinstance(slot, dict):
                    card = slot.get("card")
                else:
                    card = getattr(slot, "card", None)
                if card is None:
                    raise ValueError("shop_slot has no card ROI")
                label = str(name)
                dst = out_root / "shop" / "images" / safe_name(label) / f"{date}_f{fi:03d}_s{si}.jpg"
                meta = save_crop(src, tuple(card), dst)
                shop_counter[label] += 1
                shop_rows.append({
                    "path": str(dst), "label": label, "game_id": game_id, "stage": "unknown",
                    "ts": ts, "source_path": str(src), "source_frame": src.name,
                    "frame_index": fi, "slot": f"shop{si}", "roi": "shop_card",
                    "gt_source": "phase1_human_verified_shop",
                    "item_kind": None, "special": None, "items_state": None, **meta,
                })
            except Exception as e:
                errors.append({"frame_index": fi, "slot": f"shop{si}", "path": str(src),
                               "error": f"shop_crop_failed:{type(e).__name__}:{e}"})

        # 装备：GT 只给已命名且人工核对的 occupied slot；中心 52x52 裁剪。
        for it in fr.get("items") or []:
            try:
                ei = int(it.get("slot"))
                name = str(it.get("name") or "")
                if not name or ei < 0 or ei > 9:
                    continue
                center = layout.item_slot(ei, shape)
                cx, cy = float(center[0]), float(center[1])
                half = 26
                dst = out_root / "item" / "images" / safe_name(name) / f"{date}_f{fi:03d}_e{ei}.jpg"
                meta = save_crop(src, (cx - half, cy - half, cx + half, cy + half), dst)
                item_counter[name] += 1
                state = fr.get("items_state_v2")
                item_rows.append({
                    "path": str(dst), "label": name, "game_id": game_id, "stage": "unknown",
                    "ts": ts, "source_path": str(src), "source_frame": src.name,
                    "frame_index": fi, "slot": f"item{ei}", "roi": "item_center_52",
                    "gt_source": "phase1_item_manual_state_cluster",
                    "item_kind": it.get("kind"), "special": bool(it.get("special")),
                    "items_state": str(state) if state is not None else None,
                    "items_status": fr.get("items_status"), **meta,
                })
            except Exception as e:
                errors.append({"frame_index": fi, "slot": it.get("slot"), "path": str(src),
                               "error": f"item_crop_failed:{type(e).__name__}:{e}"})

    write_manifest(out_root / "shop" / "manifest.jsonl", shop_rows)
    write_manifest(out_root / "item" / "manifest.jsonl", item_rows)
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "gt_frames": len(frames), "source_frames_with_image": len({r["source_path"] for r in shop_rows + item_rows}),
        "shop_crops": len(shop_rows), "shop_classes": len(shop_counter),
        "shop_class_counts": dict(sorted(shop_counter.items(), key=lambda x: (-x[1], x[0]))),
        "item_crops": len(item_rows), "item_classes": len(item_counter),
        "item_class_counts": dict(sorted(item_counter.items(), key=lambda x: (-x[1], x[0]))),
        "item_state_clusters": len({r["items_state"] for r in item_rows if r["items_state"]}),
        "errors": errors,
        "game_id_note": "GT 无真实 game_id/stage；game_id 为 mtime 120s 间隔的启发式采集段，stage=unknown。",
        "label_quality_note": "shop 与 item 标签来自 data/gt_phase1.json 的人工核对 GT；不是模型伪标签。",
    }
    (out_root / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return shop_rows, item_rows, summary


def build_manual_units(out_root: Path) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    errors: list[dict] = []
    counter: Counter = Counter()
    for cls_dir in sorted(LABELED.iterdir() if LABELED.exists() else []):
        if not cls_dir.is_dir():
            continue
        label = cls_dir.name
        for src in sorted(cls_dir.glob("*")):
            if src.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                ts = src.stat().st_mtime
                date = datetime.fromtimestamp(ts).strftime("%Y%m%d_%H%M%S")
                dst_dir = out_root / "unit_manual" / "images" / safe_name(label)
                dst = dst_dir / f"{date}_{src.name}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                with Image.open(dst) as im:
                    im = im.convert("RGB")
                    q = image_quality(dst, im)
                    w, h = im.size
                counter[label] += 1
                rows.append({
                    "path": str(dst), "label": label,
                    "game_id": f"{datetime.fromtimestamp(ts).strftime('%Y%m%d')}_heur_manual",
                    "stage": "unknown", "ts": ts, "source_path": str(src),
                    "source_frame": src.name, "slot": "unknown_bench_capture",
                    "roi": "legacy_76x76_bench", "gt_source": "manual_filename_label",
                    "item_kind": None, "special": None, "items_state": None,
                    "width": w, "height": h, **q,
                })
            except Exception as e:
                errors.append({"path": str(src), "error": f"{type(e).__name__}:{e}"})
    write_manifest(out_root / "unit_manual" / "manifest.jsonl", rows)
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "unit_crops": len(rows), "classes": len(counter),
        "class_counts": dict(sorted(counter.items())), "errors": errors,
        "note": "只有 5 个英雄、26 张；不足以训练全英雄分类器，且不是棋盘全槽位真值。",
    }
    (out_root / "unit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows, summary


def geometry_check(layout) -> dict[str, Any]:
    meta_p = CROPS / "meta.json"
    if not meta_p.exists():
        return {"available": False, "reason": f"missing {meta_p}"}
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    by_ts: dict[str, Path] = {}
    for root_dir in (SHOTS, DSH / "_vid2", DSH / "_arch_probe", DSH / "_p2" / "raw"):
        if not root_dir.exists():
            continue
        for p in root_dir.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            m = re.search(r"(\d{10,13})", p.name)
            if m:
                key = m.group(1)[:10] if len(m.group(1)) == 13 else m.group(1)
                by_ts.setdefault(key, p)
    bench_err: list[float] = []
    board_err: list[float] = []
    found = 0
    missing = 0
    board_match_24 = board_match_32 = board_match_48 = 0
    bench_match_24 = bench_match_32 = bench_match_48 = 0
    for rec in meta:
        if not isinstance(rec, dict) or not rec.get("cx"):
            continue
        key = str(rec.get("f", ""))
        m = re.search(r"(\d{10,13})", key)
        src = by_ts.get(m.group(1)[:10] if m and len(m.group(1)) == 13 else (m.group(1) if m else ""))
        shape = (720, 1280, 3)  # GT/旧采集为 1280x720 逻辑帧；meta 坐标也是逻辑坐标
        if src is not None and src.exists():
            found += 1
            try:
                with Image.open(src) as im:
                    shape = (im.height, im.width, 3)
            except Exception:
                pass
        else:
            missing += 1
        cx, cy = float(rec["cx"]), float(rec.get("cy", rec.get("y", 0)))
        found += 1
        if rec.get("kind") == "bench":
            sm = re.search(r"_s(\d+)", str(rec.get("fn", "")))
            if not sm:
                continue
            i = int(sm.group(1))
            px, py = layout.bench_slot(i, shape)
            d = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
            bench_err.append(d)
            bench_match_24 += d <= 24
            bench_match_32 += d <= 32
            bench_match_48 += d <= 48
        else:
            ds = []
            for r in range(1, 5):
                for c in range(1, 8):
                    px, py = layout.board_cell(r, c, shape)
                    ds.append(((cx - px) ** 2 + (cy - py) ** 2) ** 0.5)
            d = min(ds)
            board_err.append(d)
            board_match_24 += d <= 24
            board_match_32 += d <= 32
            board_match_48 += d <= 48

    def stats(vals: list[float], matches: dict[int, int]) -> dict[str, Any]:
        if not vals:
            return {"n": 0}
        return {
            "n": len(vals), "median_px": round(statistics.median(vals), 2),
            "p95_px": round(sorted(vals)[int(0.95 * (len(vals) - 1))], 2),
            "max_px": round(max(vals), 2),
            "within_24px": {"count": matches.get(24, 0), "rate": round(matches.get(24, 0) / len(vals), 4)},
            "within_32px": {"count": matches.get(32, 0), "rate": round(matches.get(32, 0) / len(vals), 4)},
            "within_48px": {"count": matches.get(48, 0), "rate": round(matches.get(48, 0) / len(vals), 4)},
        }

    result = {
        "available": True,
        "meta_records": len(meta), "source_frames_matched": found, "source_frames_missing": missing,
        "bench_geometry": stats(bench_err, {24: bench_match_24, 32: bench_match_32, 48: bench_match_48}),
        "board_nearest_grid_geometry": stats(board_err, {24: board_match_24, 32: board_match_32, 48: board_match_48}),
        "interpretation": (
            "这是裁剪中心到 layout 格心的几何误差，不是带 r/c 真值的槽位分配准确率；"
            "board 仅能比较到最近格心，不能证明棋盘坐标语义或星级/英雄识别正确。"
        ),
    }
    (DATA / "p2_geometry_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA))
    ap.add_argument("--skip-geometry", action="store_true")
    args = ap.parse_args()
    out = Path(args.out) / "p2_weak"
    out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(PKG_ROOT))
    import layout  # Agent A 只读模块；若缺失，商店/装备裁剪失败但手动集仍可构建。
    layout_obj = layout.load_layout()

    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    shop, items, gt_summary = build_gt_crops(layout_obj, out, gt)
    units, unit_summary = build_manual_units(out)
    geom = {} if args.skip_geometry else geometry_check(layout_obj)

    all_summary = {
        "shop": gt_summary, "items": {k: v for k, v in unit_summary.items() if k != "class_counts"},
        "unit_manual": unit_summary, "geometry": geom,
        "outputs": {
            "shop_manifest": str(out / "shop" / "manifest.jsonl"),
            "item_manifest": str(out / "item" / "manifest.jsonl"),
            "unit_manifest": str(out / "unit_manual" / "manifest.jsonl"),
        },
        "detection_box_labels": {
            "available": False,
            "reason": "未发现 star1/star2/star3/orb/anvil 的 YOLO 框标注；_p2 旧 cache 是图像分类 ImageFolder。",
        },
    }
    (DATA / "p2_build_summary.json").write_text(
        json.dumps(all_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "shop": {k: gt_summary[k] for k in ("shop_crops", "shop_classes", "item_crops", "item_classes")},
        "unit": unit_summary["unit_crops"],
        "geometry": {k: geom.get(k) for k in ("bench_geometry", "board_nearest_grid_geometry")},
        "out": str(out),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
