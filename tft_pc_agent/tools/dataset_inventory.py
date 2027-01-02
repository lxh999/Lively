# -*- coding: utf-8 -*-
"""Phase2 只读数据盘点：不写 DSH，只把汇总写到 tft_pc_agent/data。

口径：
- files/images：递归文件/常见图片扩展；size_bytes。
- exact_unique_md5：按文件字节 MD5 的“全帧唯一内容数”（重复连拍会被折叠）。
- mtime_30s_buckets：按 LastWriteTime 30 秒桶近似连拍/时间分组；bucket_count 为非空桶数。
- crops：_p2/crops 下 board/bench 槽位裁剪；meta.json 提供原始帧键与坐标。
本脚本不识别英雄、不产生训练标签，也不复制 DSH 数据。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
DSH = Path(r"D:\DSH\tftbot")
ROOTS = ["shots", "_vid2", "_arch_probe", "_p2", "_p2\\crops", "_p2\\labeled",
         "_p2\\_ds_v1", "_p2\\_ds_v2", "_p2\\_s3_smoke_ds2", "_p2\\_s3_smoke_labeled",
         "_p2\\_s3_smoke_ds", "_p2\\_runs", "_p2\\eval", "_p2\\icons", "_p2\\raw"]


def md5_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def image_size(path: Path) -> list[int | None]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return [int(im.width), int(im.height)]
    except Exception:
        return [None, None]


def inventory_dir(root: Path, do_hash: bool = True, max_dim_samples: int = 20) -> dict[str, Any]:
    if not root.exists():
        return {"exists": False, "path": str(root)}
    files = [p for p in root.rglob("*") if p.is_file()]
    images = [p for p in files if p.suffix.lower() in IMAGE_EXTS]
    ext_counter = Counter(p.suffix.lower() or "<noext>" for p in files)
    sizes = [p.stat().st_size for p in files]
    mtimes = [p.stat().st_mtime for p in files]
    buckets: Counter[str] = Counter()
    hash_to_files: dict[str, list[str]] = defaultdict(list)
    dims: Counter[str] = Counter()
    dim_samples: list[dict[str, Any]] = []
    for i, p in enumerate(images):
        try:
            mt = datetime.fromtimestamp(p.stat().st_mtime)
            buckets[mt.strftime("%Y-%m-%d %H:%M:%S")[:-1] +
                    str((mt.second // 30) * 30).zfill(2)] += 1
        except Exception:
            pass
        if do_hash:
            try:
                h = md5_file(p)
                hash_to_files[h].append(str(p))
            except Exception as e:
                hash_to_files["<error:%s>" % type(e).__name__].append(str(p))
        if i < max_dim_samples:
            w, h = image_size(p)
            dims[f"{w}x{h}"] += 1
            if len(dim_samples) < max_dim_samples:
                dim_samples.append({"file": p.name, "width": w, "height": h})
    duplicate_groups = [
        {"md5": h, "count": len(ps), "examples": ps[:3]}
        for h, ps in hash_to_files.items()
        if h.startswith("<error") is False and len(ps) > 1
    ]
    # 尺寸只对前 max_dim_samples 张解码；这里额外汇总文件名中的常见裁剪尺寸（如 76x76）。
    name_size = Counter()
    for p in images:
        m = None
        import re
        m = re.search(r"_(\d+)x(\d+)\.(?:jpg|png|jpeg)$", p.name, re.I)
        if m:
            name_size[f"{m.group(1)}x{m.group(2)}"] += 1
    return {
        "exists": True,
        "path": str(root),
        "files": len(files),
        "images": len(images),
        "non_images": len(files) - len(images),
        "size_bytes": sum(sizes),
        "size_mb": round(sum(sizes) / 1024**2, 2),
        "extensions": dict(ext_counter.most_common()),
        "time_min": datetime.fromtimestamp(min(mtimes)).isoformat(timespec="seconds") if mtimes else None,
        "time_max": datetime.fromtimestamp(max(mtimes)).isoformat(timespec="seconds") if mtimes else None,
        "mtime_30s_buckets": len(buckets),
        "mtime_30s_top": buckets.most_common(10),
        "exact_unique_md5": len(hash_to_files) - (1 if "<error:" in next(iter(hash_to_files), "") else 0),
        "duplicate_image_groups": len(duplicate_groups),
        "duplicate_extra_files": sum(g["count"] - 1 for g in duplicate_groups),
        "duplicate_examples": duplicate_groups[:5],
        "sampled_dimensions": dict(dims),
        "filename_embedded_dimensions": dict(name_size.most_common(10)),
        "dimension_samples": dim_samples,
    }


def inventory_crops(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"path": str(root)}
    for kind in ("board", "bench", "items", "equipment", "item"):
        d = root / kind
        if d.exists():
            imgs = [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
            out[kind] = {"dir": str(d), "images": len(imgs),
                         "size_mb": round(sum(p.stat().st_size for p in imgs) / 1024**2, 2),
                         "sample_names": [p.name for p in imgs[:5]]}
    meta_p = root / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        out["meta_records"] = len(meta) if isinstance(meta, list) else None
        if isinstance(meta, list) and meta:
            kinds = Counter(x.get("kind", "?") for x in meta if isinstance(x, dict))
            frames = Counter(x.get("f") for x in meta if isinstance(x, dict))
            out["meta_kinds"] = dict(kinds)
            out["meta_unique_source_frames"] = len(frames)
            out["meta_sample"] = meta[:3]
            coords = Counter()
            for x in meta:
                if isinstance(x, dict) and x.get("cx") is not None:
                    coords[(x.get("cx"), x.get("cy"))] += 1
            out["meta_distinct_centers"] = len(coords)
            out["meta_top_centers"] = coords.most_common(10)
    # 旧 YOLO 标签缓存
    caches = []
    for p in root.rglob("*.cache"):
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
            caches.append({"path": str(p), "bytes": p.stat().st_size,
                           "head": txt[:500].replace("\n", " | ")})
        except Exception as e:
            caches.append({"path": str(p), "error": str(e)})
    out["yolo_caches"] = caches[:20]
    return out


def inventory_gt(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path)}
    d = json.loads(path.read_text(encoding="utf-8"))
    frames = d.get("frames", [])
    shop_names = Counter()
    shop_slots = 0
    frame_keys: Counter = Counter()
    missing_images = 0
    existing_images = 0
    sample_frames = []
    for fr in frames:
        if isinstance(fr, dict):
            frame_keys.update(fr.keys())
            # 常见商店字段名兼容
            for key in ("shop", "store", "cards", "offers", "names"):
                vals = fr.get(key)
                if isinstance(vals, list):
                    shop_slots += len(vals)
                    for v in vals:
                        if isinstance(v, str):
                            shop_names[v] += 1
                        elif isinstance(v, dict):
                            nm = v.get("name") or v.get("hero") or v.get("unit") or v.get("champion")
                            if nm:
                                shop_names[str(nm)] += 1
            fp = fr.get("path") or fr.get("file") or fr.get("image") or fr.get("png")
            if fp:
                if Path(str(fp)).exists():
                    existing_images += 1
                else:
                    missing_images += 1
            if len(sample_frames) < 2:
                sample_frames.append(fr)
    # 有些 GT 把商店直接展开为 s0..s4/shop_names
    for fr in frames:
        if isinstance(fr, dict):
            for k, v in fr.items():
                if k.lower().startswith(("s0", "s1", "s2", "s3", "s4")) and isinstance(v, (str, dict)):
                    shop_slots += 1
                    if isinstance(v, str):
                        shop_names[v] += 1
                    elif isinstance(v, dict):
                        nm = v.get("name") or v.get("hero")
                        if nm:
                            shop_names[str(nm)] += 1
    return {
        "exists": True,
        "path": str(path),
        "top_keys": list(d.keys()),
        "n_frames": len(frames),
        "frame_key_counts": dict(frame_keys),
        "shop_slot_records_detected": shop_slots,
        "unique_shop_names": len(shop_names),
        "top_shop_names": shop_names.most_common(30),
        "image_paths_existing": existing_images,
        "image_paths_missing": missing_images,
        "items_gt_meta": d.get("items_gt_meta"),
        "corrections": d.get("corrections"),
        "sample_frames": sample_frames,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\data\p2_inventory.json")
    ap.add_argument("--no-hash", action="store_true", help="跳过 MD5（快速模式；唯一数会退化为文件数）")
    args = ap.parse_args()

    result: dict[str, Any] = {"generated_at": datetime.now().isoformat(timespec="seconds"),
                              "dsh_read_only": True, "hash_enabled": not args.no_hash,
                              "roots": {}, "crops": {}, "gt": {}}
    for rel in ROOTS:
        p = DSH / rel
        if p.exists():
            result["roots"][rel] = inventory_dir(p, do_hash=not args.no_hash)
    result["crops"] = inventory_crops(DSH / "_p2" / "crops")
    result["gt"] = inventory_gt(Path(r"D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\data\gt_phase1.json"))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("OUT", out)
    for rel, info in result["roots"].items():
        if info.get("exists"):
            print(f"{rel:24s} files={info['files']:5d} img={info['images']:5d} "
                  f"uniq={info.get('exact_unique_md5','-'):>5} buckets={info.get('mtime_30s_buckets','-'):>5} "
                  f"dup={info.get('duplicate_image_groups','-')} mb={info['size_mb']}")
    print("crops", json.dumps({k: v for k, v in result["crops"].items() if k in
                               ("board", "bench", "items", "equipment", "item", "meta_records",
                                "meta_unique_source_frames", "meta_kinds", "meta_distinct_centers")},
                              ensure_ascii=False))
    gt = result["gt"]
    print("GT frames", gt.get("n_frames"), "shop slots", gt.get("shop_slot_records_detected"),
          "unique names", gt.get("unique_shop_names"), "existing imgs", gt.get("image_paths_existing"),
          "missing", gt.get("image_paths_missing"))
    print("GT keys", gt.get("frame_key_counts"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
