# -*- coding: utf-8 -*-
"""把 live 标注中的商店英雄卡、旧人工/GT 裁剪合并为分层英雄分类清单。

标签层级：
- manual：_p2/labeled 买入时人工文件名标签（26 张，棋盘/备战视觉域）；
- shop_gt：上一阶段 data/p2_weak/shop 的 124 帧人工核对商店 GT（580 张，商店域）；
- weak_ocr：本次 236 帧 read_shop 的 OCR 接受结果（商店域，非人工 GT）。

注意：本次驱动日志没有可靠的“成功购买→最终棋盘/备战坐标”对，因此不把商店 OCR
伪装成棋盘英雄标签；棋盘/备战坐标英雄标签仍只有 26 张 manual。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

PKG_ROOT = Path(__file__).resolve().parents[1]
LIVE_DIR = PKG_ROOT / "data" / "live_collect_20270102"
LIVE_OUT = PKG_ROOT / "data" / "p2_live_20270102"
OLD_WEAK = PKG_ROOT / "data" / "p2_weak"
HERO_OUT = LIVE_OUT / "hero_dataset"
CHINESE_RE = re.compile(r"^[\u4e00-\u9fff·]{2,8}$")


def sha1_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_known_names() -> set[str]:
    p = PKG_ROOT / "data" / "s19_units.json"
    if not p.exists():
        return set()
    data = json.loads(p.read_text(encoding="utf-8"))
    names: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("name", "cn", "zh", "title") and isinstance(v, str) and CHINESE_RE.match(v):
                    names.add(v)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str) and CHINESE_RE.match(x):
            names.add(x)

    walk(data)
    return names


def safe(label: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", label)


def add_row(rows, seen, *, path: Path, label: str, kind: str, ts: float,
            game_id: str, stage: str, source_frame: str, score: float | None,
            frame_hash: str | None, content_hash: str, extra: dict | None = None) -> bool:
    if not label or not CHINESE_RE.match(label):
        return False
    if content_hash in seen:
        return False
    seen.add(content_hash)
    row = {
        "path": str(path), "label": label, "game_id": game_id, "stage": stage or "unknown",
        "ts": ts, "label_kind": kind, "label_score": score,
        "source_frame": source_frame, "source_frame_sha1": frame_hash,
        "content_sha1": content_hash,
    }
    if extra:
        row.update(extra)
    if rows is not None:
        rows.append(row)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERO_OUT))
    ap.add_argument("--ocr-threshold", type=float, default=0.50)
    ap.add_argument("--copy-new-crops", action="store_true",
                    help="把新帧商店卡裁剪复制到 hero_crops（默认直接引用原帧+box，训练时实时裁剪）")
    args = ap.parse_args()
    out = Path(args.out)
    crops_dir = out / "hero_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    known = load_known_names()

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    stats = Counter()
    rejected = Counter()

    # 1) 本次实盘 OCR 商店卡。
    ann_path = LIVE_OUT / "annotations.jsonl"
    index_path = LIVE_OUT / "frames_index.jsonl"
    source_by_n: dict[int, str] = {}
    if index_path.exists():
        for line in index_path.read_text(encoding="utf-8").splitlines():
            idx = json.loads(line)
            source_by_n[int(idx["n"])] = idx["source_file"]
    if ann_path.exists():
        for line in ann_path.read_text(encoding="utf-8").splitlines():
            ann = json.loads(line)
            img_path = Path(ann.get("source_file") or source_by_n.get(int(ann["n"]), ""))
            frame_hash = ann.get("frame_sha1")
            for card in ann.get("shop_cards", []):
                name = card.get("name")
                score = card.get("score") or 0.0
                if not card.get("accepted") or not name or score < args.ocr_threshold:
                    rejected["ocr_not_accepted_or_low"] += 1
                    continue
                if known and name not in known:
                    rejected["not_in_s19_name_table"] += 1
                    continue
                box = card.get("box")
                if not box or not img_path.exists():
                    rejected["missing_box_or_image"] += 1
                    continue
                if args.copy_new_crops:
                    img = cv2.imread(str(img_path))
                    x1, y1, x2, y2 = box
                    crop = img[max(0, y1):y2, max(0, x1):x2]
                    if crop.size == 0:
                        rejected["empty_crop"] += 1
                        continue
                    content = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
                    chash = sha1_bytes(content)
                    dst = crops_dir / safe(name) / f"n{ann['n']:03d}_s{card['i']}_{chash[:10]}.jpg"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists():
                        dst.write_bytes(content)
                    path = dst
                else:
                    # 不复制像素；用独立裁剪清单记录 box，训练脚本可实时裁剪。
                    chash = f"crop:{frame_hash}:{card['i']}:{box[0]},{box[1]},{box[2]},{box[3]}"
                    path = img_path
                ok = add_row(
                    rows, seen, path=path, label=name, kind="weak",
                    ts=float(ann.get("t") or 0.0), game_id="live_20270102",
                    stage=(ann.get("hud") or {}).get("stage") or "unknown",
                    source_frame=img_path.name, score=score, frame_hash=frame_hash,
                    content_hash=chash,
                    extra={"label_provenance": "ocr_shop_card", "visual_domain": "shop",
                           "box": box, "slot": f"shop{card['i']}",
                           "ocr_reason": card.get("reason"), "crop_mode": "saved" if args.copy_new_crops else "source_box"},
                )
                if ok:
                    stats["new_ocr"] += 1

    # 2) 旧商店人工 GT（phase1 已核对）。
    old_manifest = OLD_WEAK / "shop" / "manifest.jsonl"
    if old_manifest.exists():
        for line in old_manifest.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            p = Path(r["path"])
            if not p.exists():
                rejected["old_shop_missing"] += 1
                continue
            chash = sha1_file(p)
            ok = add_row(
                rows, seen, path=p, label=r["label"], kind="manual",
                ts=float(r.get("ts") or 0.0), game_id=r.get("game_id") or "phase1_gt",
                stage=r.get("stage") or "unknown", source_frame=Path(r.get("source_path", p)).name,
                score=1.0, frame_hash=None, content_hash=chash,
                extra={"label_provenance": "phase1_human_verified_shop", "visual_domain": "shop",
                       "human_verified": True, "slot": r.get("slot"), "roi": r.get("roi")},
            )
            if ok:
                stats["old_shop_gt"] += 1

    # 3) 人工买入英雄裁剪（棋盘/备战视觉域）。
    unit_manifest = OLD_WEAK / "unit_manual" / "manifest.jsonl"
    if unit_manifest.exists():
        for line in unit_manifest.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            p = Path(r["path"])
            if not p.exists():
                rejected["unit_missing"] += 1
                continue
            chash = sha1_file(p)
            ok = add_row(
                rows, seen, path=p, label=r["label"], kind="manual",
                ts=float(r.get("ts") or 0.0), game_id=r.get("game_id") or "manual_labeled",
                stage=r.get("stage") or "unknown", source_frame=Path(r.get("source_path", p)).name,
                score=1.0, frame_hash=None, content_hash=chash,
                extra={"label_provenance": "manual_filename_buy_or_bench",
                       "visual_domain": "bench_or_buy", "human_verified": True,
                       "slot": r.get("slot"), "roi": r.get("roi")},
            )
            if ok:
                stats["manual_unit"] += 1

    # 按时间和帧排序，保证确定性。
    rows.sort(key=lambda x: (x["ts"], x["source_frame"], x["slot"] or ""))
    manifest = out / "hero_manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    label_kind_counts = Counter(r["label_kind"] for r in rows)
    label_counts = Counter(r["label"] for r in rows)
    provenance_counts = Counter(r.get("label_provenance", "unknown") for r in rows)
    domain_counts = Counter(r.get("visual_domain", "unknown") for r in rows)
    kind_label = defaultdict(Counter)
    for r in rows:
        kind_label[r["label_kind"]][r["label"]] += 1

    tier_paths = {
        "manual": out / "labels_manual.jsonl",
        "weak": out / "labels_weak.jsonl",
        "pseudo": out / "labels_pseudo.jsonl",
    }
    tier_counts: dict[str, int] = {}
    for kind, path in tier_paths.items():
        tier_rows = [r for r in rows if r["label_kind"] == kind]
        tier_counts[kind] = len(tier_rows)
        with path.open("w", encoding="utf-8") as f:
            for r in tier_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 帧级 board/roster 名字只能证明“该帧曾出现”，没有稳定格位/购买落格绑定；
    # 单独落盘，禁止作为棋盘/备战裁剪分类标签。
    frame_presence_path = out / "labels_frame_presence_weak.jsonl"
    frame_rows: list[dict[str, Any]] = []
    frame_weak_path = LIVE_OUT / "annotations_ml.jsonl"
    if frame_weak_path.exists():
        for line in frame_weak_path.read_text(encoding="utf-8").splitlines():
            ann = json.loads(line)
            weak = ann.get("driver_weak_aligned") or {}
            names: list[str] = []
            sources: list[str] = []
            for field in ("board", "roster"):
                values = weak.get(field) or []
                if isinstance(values, str):
                    values = [values]
                for name in values:
                    if isinstance(name, str) and name and name not in names:
                        names.append(name)
                        sources.append(field)
            for name, source in zip(names, sources):
                is_dummy = name in {"假人", "训练假人", "dummy"}
                frame_rows.append({
                    "n": ann.get("n"), "t": ann.get("t"),
                    "time_cst": ann.get("time_cst"),
                    "game_id": "live_20270102",
                    "stage": (ann.get("hud") or {}).get("stage") or "unknown",
                    "source_frame": Path(ann.get("source_file") or source_by_n.get(int(ann["n"]), "")).name,
                    "label_kind": "weak", "label_scope": "frame_presence",
                    "label": name, "label_source": source,
                    "is_hero_name": (not is_dummy) and bool(CHINESE_RE.match(name)),
                    "is_dummy": is_dummy,
                    "bound_to_cell": False,
                    "usable_as_crop_label": False,
                    "event_t": weak.get("event_t"), "dt_s": weak.get("dt_s"),
                    "limitation": "driver board/roster is frame-level only; no stable (r,c)/bench slot or successful-purchase placement binding in this log window",
                })
    with frame_presence_path.open("w", encoding="utf-8") as f:
        for r in frame_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    frame_presence_valid = sum(r["is_hero_name"] for r in frame_rows)
    frame_presence_frames = len({r["n"] for r in frame_rows if r["is_hero_name"]})

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_rows": len(rows), "unique_content_hashes": len(seen),
        "label_kind_counts": dict(label_kind_counts),
        "tier_file_counts": tier_counts,
        "label_provenance_counts": dict(provenance_counts),
        "visual_domain_counts": dict(domain_counts),
        "n_labels": len(label_counts),
        "label_counts": dict(label_counts.most_common()),
        "kind_label_counts": {k: dict(v.most_common()) for k, v in kind_label.items()},
        "rejected": dict(rejected),
        "grouping": "dataset_split uses game_id+stage+30s timestamp bucket; exact content hash deduped before split; source frame grouping intended",
        "frame_presence_weak_rows": len(frame_rows),
        "frame_presence_valid_hero_rows": frame_presence_valid,
        "frame_presence_frames": frame_presence_frames,
        "frame_presence_manifest": str(frame_presence_path),
        "pseudo_label_note": "本次未生成跨帧聚类/模型伪标签：缺少可靠的成功购买→落格英雄坐标绑定；labels_pseudo.jsonl 故意为空。",
        "domain_warning": "manual includes phase1 human-verified shop GT and 26 bench/buy crops; weak are OCR shop-card crops plus separate frame-level presence names. Do not report shop/frame-presence accuracy as board/bench cell recognition.",
        "manifest": str(manifest),
        "tier_manifests": {k: str(v) for k, v in tier_paths.items()},
    }
    (out / "hero_dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in
                      ("total_rows", "n_labels", "label_kind_counts", "rejected")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
