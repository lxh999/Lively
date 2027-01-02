# -*- coding: utf-8 -*-
"""Agent B / Phase 2 数据管线：标注裁剪 QA 拼图（纯本地，不联网）。

输入：
- 图片目录（按 ``<label>/*.jpg`` 组织）；或
- JSONL/CSV 清单（``path`` + 可选 ``label``）。

输出：一张/多张带 ``类别 + 文件名`` 标签的 montage PNG，供人工抽检。
默认每个类别最多取 ``--max-per-class`` 张，整体最多 ``--max-total`` 张；
图片缺失或无法解码时画红色占位块，不会中断。

用法：
  python tools/dataset_qa.py --src D:\\DSH\\tftbot\\_p2\\labeled \\
      --out runs\\qa_labeled.png --cols 8 --thumb 96
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)
DEFAULT_OUT = os.path.join(PKG_ROOT, "runs", "qa_montage.png")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect(src: str, max_per_class: int) -> List[Tuple[str, str]]:
    """返回 ``(label, path)``；按类别分组并限量、确定性排序。

    目录模式递归扫描（兼容 ``<src>/<label>/*.jpg`` 与
    ``<src>/<game>/<stage>/<label>/*.jpg``），标签取图片的直接父目录名。
    """
    by_label: Dict[str, List[str]] = defaultdict(list)
    if os.path.isdir(src):
        for root, _dirs, files in os.walk(src):
            label = os.path.basename(root)
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                    by_label[label].append(os.path.join(root, fn))
    elif os.path.isfile(src):
        ext = os.path.splitext(src)[1].lower()
        if ext == ".jsonl":
            with open(src, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    path = rec.get("path") or rec.get("image")
                    if path:
                        by_label[str(rec.get("label") or "unknown")].append(path)
        elif ext == ".csv":
            with open(src, "r", encoding="utf-8-sig", newline="") as f:
                for rec in csv.DictReader(f):
                    path = rec.get("path") or rec.get("image") or rec.get("file")
                    if path:
                        by_label[str(rec.get("label") or "unknown")].append(path)
        else:
            raise ValueError(f"不支持的清单格式: {src}")
    else:
        raise FileNotFoundError(src)

    pairs: List[Tuple[str, str]] = []
    for label in sorted(by_label):
        files = sorted(by_label[label])[:max_per_class]
        pairs.extend((label, p) for p in files)
    return pairs


def _load_thumb(path: str, size: int) -> "Any":
    from PIL import Image, ImageDraw  # noqa: F401  (确保依赖存在)
    try:
        im = Image.open(path).convert("RGB")
        im.thumbnail((size, size), Image.Resampling.BILINEAR)
        return im
    except Exception:
        from PIL import Image
        return Image.new("RGB", (size, size), (120, 0, 0))


def build_montage(pairs: List[Tuple[str, str]],
                  out_path: str,
                  cols: int = 8,
                  thumb: int = 96,
                  label_h: int = 22,
                  title: Optional[str] = None) -> str:
    from PIL import Image, ImageDraw, ImageFont

    cols = max(1, cols)
    cell_w, cell_h = thumb, thumb + label_h
    title_h = 28 if title else 0
    rows = (len(pairs) + cols - 1) // cols
    canvas_w = cols * cell_w
    canvas_h = rows * cell_h + title_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    font = None
    for font_path in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.exists(font_path):
            try:
                font = ImageFont.truetype(font_path, 13)
                break
            except Exception:
                font = None

    if title:
        draw.text((6, 6), title, fill=(235, 235, 235), font=font)

    for idx, (label, path) in enumerate(pairs):
        r, c = divmod(idx, cols)
        x = c * cell_w
        y = title_h + r * cell_h
        im = _load_thumb(path, thumb)
        # 居中贴入
        ox = x + (cell_w - im.width) // 2
        oy = y + (thumb - im.height) // 2
        canvas.paste(im, (ox, oy))
        name = os.path.basename(path)
        text = f"{label}/{name}"
        text = text[:22]
        draw.rectangle([x, y + thumb, x + cell_w, y + cell_h], fill=(10, 10, 12))
        draw.text((x + 2, y + thumb + 3), text, fill=(210, 210, 210), font=font)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)
    return os.path.abspath(out_path)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="生成标注 QA 拼图")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--thumb", type=int, default=96)
    ap.add_argument("--max-per-class", type=int, default=12)
    ap.add_argument("--max-total", type=int, default=256)
    ap.add_argument("--title", default=None)
    args = ap.parse_args(argv)

    pairs = collect(args.src, args.max_per_class)
    if args.max_total > 0:
        pairs = pairs[:args.max_total]
    if not pairs:
        print("[dataset_qa] 没有可绘制的图片")
        return 2
    out = build_montage(pairs, args.out, args.cols, args.thumb,
                       title=args.title or os.path.basename(args.src.rstrip(os.sep)))
    print(f"[dataset_qa] {len(pairs)} tiles -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
