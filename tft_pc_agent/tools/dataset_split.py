# -*- coding: utf-8 -*-
"""Agent B / Phase 2 数据管线：按 ``game_id + stage + 30 秒时间桶`` 分组切分。

为什么不能按秒随机切（旧 ``_p2/build_dataset.py`` 的教训）：
同一静止棋子在相邻帧/相邻 1 秒内高度相似，若分散到 train/val，会造成
虚高准确率。本脚本把同一局、同一阶段、同一 30 秒桶的全部样本绑定到同一 split。

输入：
1. 图像目录：``<src>/<label>/*.jpg|png``，可选同名 ``<stem>.json`` sidecar，
   sidecar 字段：``game_id``/``game``、``stage``、``ts``/``timestamp``/``time``、
   ``label``/``name``；
2. JSONL 清单：每行 ``{"path": ..., "label": ..., "game_id": ...,
   "stage": ..., "ts": ...}``；
3. CSV 清单：表头同上（``path,label,game_id,stage,ts``）。

输出（默认写到 ``tft_pc_agent/runs/dataset_split/``）：
- ``split_manifest.jsonl``：每条样本的 group/split；
- ``train.txt`` / ``val.txt``：图片路径；
- ``stats.json``：文件数、分组数、类别分布、泄漏校验（cross_split_groups 必须为 0）。

可选 ``--copy`` 把文件复制为 ``<out>/<split>/<label>/<file>``（默认只写清单，
不复制、不移动原始数据）。

用法：
  python tools/dataset_split.py --src D:\\DSH\\tftbot\\_p2\\labeled --out runs\\ds1
  python tools/dataset_split.py --src manifest.jsonl --val-frac 0.2 --seed 7 --copy
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)
DEFAULT_OUT = os.path.join(PKG_ROOT, "runs", "dataset_split")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

TS_PATTERNS = (
    "%Y%m%d_%H%M%S_%f",
    "%Y%m%d_%H%M%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
)
STAGE_RE = re.compile(r"_s(\d+)[-_](\d+)", re.IGNORECASE)
TRAILING_INDEX_RE = re.compile(r"_[0-9]{1,4}$")


# ---------------------------------------------------------------------------
# 元数据解析
# ---------------------------------------------------------------------------

def parse_timestamp(value: Any, filename: str = "") -> Optional[float]:
    """把 epoch 秒/毫秒、常见文件名时间戳解析为 epoch 秒。"""
    if value is not None and value != "":
        try:
            f = float(value)
            if f > 1e12:  # 毫秒
                f /= 1000.0
            return f
        except (TypeError, ValueError):
            pass
    base = os.path.splitext(os.path.basename(filename or ""))[0]
    for pat in TS_PATTERNS:
        try:
            dt = datetime.strptime(base[:len(pat) + 2], pat)
            return dt.timestamp()
        except (ValueError, TypeError):
            continue
    m = re.search(r"(\d{8})_(\d{6})(?:_(\d{3}))?", base)
    if m:
        try:
            dt = datetime.strptime(m.group(1) + "_" + m.group(2), "%Y%m%d_%H%M%S")
            ts = dt.timestamp()
            if m.group(3):
                ts += int(m.group(3)) / 1000.0
            return ts
        except ValueError:
            return None
    return None


def normalize_stage(value: Any, filename: str = "") -> str:
    if value not in (None, ""):
        return str(value).strip()
    m = STAGE_RE.search(filename or "")
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return "unknown"


def infer_game_id(path: str, meta: Dict[str, Any]) -> str:
    for key in ("game_id", "game", "match_id", "session_id"):
        v = meta.get(key)
        if v not in (None, ""):
            return str(v)
    # 目录名形如 game_20270102_xxx 时取第一段；否则用父目录，
    # 保证同一局/同一次采集的未知样本仍被绑定（不会按秒乱切）。
    parent = os.path.basename(os.path.dirname(path)) or "unknown_game"
    return parent


def group_key(game_id: str, stage: str, ts: Optional[float],
              path: str, time_bucket_s: int, extra_key: str = "") -> str:
    suffix = f"|{extra_key}" if extra_key else ""
    if ts is not None:
        bucket = int(ts // max(1, time_bucket_s))
        return f"{game_id}|{stage}|{bucket}{suffix}"
    # 没有时间戳时：去掉末尾的帧序号（_001），把同一静止单位的连续帧绑定。
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = TRAILING_INDEX_RE.sub("", stem)
    return f"{game_id}|{stage}|nots|{os.path.dirname(path)}|{stem}{suffix}"


def read_sidecar(image_path: str) -> Dict[str, Any]:
    candidate = os.path.splitext(image_path)[0] + ".json"
    if not os.path.isfile(candidate):
        return {}
    try:
        with open(candidate, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def scan_image_dir(src: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for root, dirs, files in os.walk(src):
        # 类别通常是直接子目录；目录名即 label。
        rel = os.path.relpath(root, src)
        dir_label = "" if rel == "." else os.path.basename(rel)
        for fn in sorted(files):
            ext = os.path.splitext(fn)[1].lower()
            if ext not in IMG_EXTS:
                continue
            path = os.path.join(root, fn)
            meta = read_sidecar(path)
            label = meta.get("label") or meta.get("name") or dir_label or "unknown"
            ts = parse_timestamp(
                meta.get("ts", meta.get("timestamp", meta.get("time"))), path
            )
            rows.append({
                "path": os.path.abspath(path),
                "label": str(label),
                "game_id": infer_game_id(path, meta),
                "stage": normalize_stage(meta.get("stage"), path),
                "ts": ts,
                "source": "image_dir",
            })
    return rows


def read_manifest(src: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    ext = os.path.splitext(src)[1].lower()
    if ext == ".jsonl":
        with open(src, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"JSONL 第 {line_no} 行解析失败: {e}") from e
                rows.append(_manifest_row(rec))
    elif ext == ".csv":
        with open(src, "r", encoding="utf-8-sig", newline="") as f:
            for rec in csv.DictReader(f):
                rows.append(_manifest_row(rec))
    else:
        raise ValueError(f"不支持的清单格式: {src}（请用 .jsonl 或 .csv）")
    return rows


def _manifest_row(rec: Dict[str, Any]) -> Dict[str, Any]:
    path = rec.get("path") or rec.get("image") or rec.get("file")
    if not path:
        raise ValueError(f"清单记录缺少 path: {rec}")
    path = os.path.abspath(str(path))
    label = rec.get("label") or rec.get("name") or rec.get("class") or "unknown"
    ts = parse_timestamp(rec.get("ts", rec.get("timestamp", rec.get("time"))), path)
    meta = dict(rec)
    return {
        "path": path,
        "label": str(label),
        "game_id": infer_game_id(path, meta),
        "stage": normalize_stage(rec.get("stage"), path),
        "ts": ts,
        "source": "manifest",
    }


def load_records(src: str) -> List[Dict[str, Any]]:
    if os.path.isdir(src):
        return scan_image_dir(src)
    if os.path.isfile(src):
        return read_manifest(src)
    raise FileNotFoundError(f"src 不存在: {src}")


# ---------------------------------------------------------------------------
# 分组切分
# ---------------------------------------------------------------------------

def assign_groups(rows: List[Dict[str, Any]],
                  val_frac: float = 0.2,
                  seed: int = 7,
                  time_bucket_s: int = 30,
                  extra_fields: Sequence[str] = ()) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac 必须在 (0,1) 之间")
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        # 额外防泄漏维度（例如装备指纹状态、商店事件 ID）。同一指纹状态即使跨多个
        # 30 秒桶，也不能同时进入 train/val。
        extra_parts = [str(r.get(f, "")) for f in extra_fields if r.get(f) not in (None, "")]
        extra_key = "|".join(extra_parts)
        r["group"] = group_key(r["game_id"], r["stage"], r["ts"], r["path"],
                               time_bucket_s, extra_key)
        groups[r["group"]].append(i)

    keys = sorted(groups.keys())
    # 确定性随机：不依赖全局 random 状态。
    import random
    rng = random.Random(seed)
    rng.shuffle(keys)

    n_val_groups = int(round(len(keys) * val_frac)) if len(keys) >= 2 else 0
    if len(keys) == 1 and val_frac > 0:
        # 只有一个组时无法同时满足 train/val；保留全量 train，报告中显式说明。
        n_val_groups = 0
    val_keys = set(keys[:n_val_groups])

    split_counts = {"train": 0, "val": 0}
    group_split: Dict[str, str] = {}
    for g in keys:
        split = "val" if g in val_keys else "train"
        group_split[g] = split
        for i in groups[g]:
            rows[i]["split"] = split
            split_counts[split] += 1

    label_counts: Dict[str, Counter] = {"train": Counter(), "val": Counter()}
    for r in rows:
        label_counts[r["split"]][r["label"]] += 1

    stats = {
        "seed": seed,
        "val_frac": val_frac,
        "time_bucket_s": time_bucket_s,
        "n_files": len(rows),
        "n_groups": len(groups),
        "n_val_groups": n_val_groups,
        "split_files": split_counts,
        "split_groups": {
            "train": sum(1 for g in keys if group_split[g] == "train"),
            "val": sum(1 for g in keys if group_split[g] == "val"),
        },
        "labels": {
            "train": dict(sorted(label_counts["train"].items())),
            "val": dict(sorted(label_counts["val"].items())),
        },
        "groups_with_both_splits": 0,  # 必须为 0；下面二次校验。
        "single_group_warning": len(keys) == 1,
    }
    # 防泄漏硬校验：同一 group 绝不能跨 split。
    cross = 0
    for g, idxs in groups.items():
        splits = {rows[i]["split"] for i in idxs}
        if len(splits) > 1:
            cross += 1
    stats["groups_with_both_splits"] = cross
    return rows, stats


def write_outputs(rows: List[Dict[str, Any]], stats: Dict[str, Any],
                 out_dir: str, copy_files: bool = False) -> None:
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "split_manifest.jsonl")
    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for split in ("train", "val"):
        txt_path = os.path.join(out_dir, f"{split}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(r["path"] + "\n")
        if copy_files:
            for r in rows:
                if r["split"] != split:
                    continue
                dst_dir = os.path.join(out_dir, split, r["label"])
                os.makedirs(dst_dir, exist_ok=True)
                dst = os.path.join(dst_dir, os.path.basename(r["path"]))
                if not os.path.exists(dst):
                    shutil.copy2(r["path"], dst)

    stats_path = os.path.join(out_dir, "stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="按 game/stage/30s 桶分组切分数据集")
    ap.add_argument("--src", required=True, help="图片目录或 JSONL/CSV 清单")
    ap.add_argument("--out", default=DEFAULT_OUT, help="输出目录")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--time-bucket", type=int, default=30, help="时间桶秒数")
    ap.add_argument("--extra-fields", default="",
                    help="逗号分隔的额外分组字段，如 items_state,event_id；值拼入 group key")
    ap.add_argument("--copy", action="store_true", help="复制文件到 train/val 子目录")
    args = ap.parse_args(argv)

    rows = load_records(args.src)
    if not rows:
        print(f"[dataset_split] 未找到样本: {args.src}")
        return 2
    extra_fields = tuple(x.strip() for x in args.extra_fields.split(",") if x.strip())
    rows, stats = assign_groups(rows, args.val_frac, args.seed, args.time_bucket,
                                extra_fields=extra_fields)
    write_outputs(rows, stats, args.out, args.copy)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"[dataset_split] wrote {args.out}")
    if stats["groups_with_both_splits"] != 0:
        print("[dataset_split] 致命：存在跨 split 分组泄漏！", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
