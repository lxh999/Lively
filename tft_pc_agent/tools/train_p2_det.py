# -*- coding: utf-8 -*-
"""Phase2 Stage-1 检测训练入口（默认 CPU、小图、小 batch、短 epoch）。

真实阻塞：当前未发现 star1/star2/star3/orb/anvil 的 YOLO 框标注。
没有 data.yaml 或 images/labels 时，本脚本不伪造训练，输出清晰错误并以码 2 退出。
数据补齐后示例：

  python tools/train_p2_det.py --data-yaml data/p2_det/det.yaml \
      --name yolo11n_p2_cpu --epochs 3 --imgsz 320 --batch 4 --device cpu
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]


def check_dataset(data_yaml: Path) -> dict:
    if not data_yaml.exists():
        return {"ok": False, "reason": f"missing data yaml: {data_yaml}"}
    try:
        import yaml
        cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    except Exception as e:
        return {"ok": False, "reason": f"yaml parse failed: {type(e).__name__}: {e}"}
    root = Path(cfg.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    images = root / "images"
    labels = root / "labels"
    n_img = len(list(images.rglob("*"))) if images.exists() else 0
    n_lbl = len(list(labels.rglob("*.txt"))) if labels.exists() else 0
    names = cfg.get("names")
    expected = {"star1", "star2", "star3", "orb", "anvil"}
    missing_classes = sorted(expected - set(names or []))
    ok = n_img > 0 and n_lbl > 0 and not missing_classes
    return {
        "ok": ok, "data_yaml": str(data_yaml), "root": str(root),
        "images": n_img, "label_files": n_lbl, "names": names,
        "missing_expected_classes": missing_classes,
        "reason": None if ok else "检测图片/标签不足或类别不全；禁止用裁剪分类图冒充检测框。",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-yaml", required=True)
    ap.add_argument("--name", default="yolo11n_p2_cpu")
    ap.add_argument("--out-root", default=str(PKG_ROOT / "runs" / "p2_train"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)

    info = check_dataset(Path(args.data_yaml))
    out_dir = Path(args.out_root) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset_check.json").write_text(
        json.dumps({"checked_at": datetime.now().isoformat(timespec="seconds"), **info},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if not info["ok"]:
        print("[train_det] 未开始训练：" + str(info["reason"]), file=sys.stderr)
        return 2
    if args.check_only:
        return 0

    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(
        data=args.data_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=0, amp=False, project=args.out_root,
        name=args.name, exist_ok=True, verbose=True, plots=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
