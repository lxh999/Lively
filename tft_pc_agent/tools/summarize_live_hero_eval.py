# -*- coding: utf-8 -*-
"""把英雄分类预测按 label_kind/domain 分层汇总，并计算简单 ECE。"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def ece(rows: list[dict[str, Any]], bins: int = 10) -> float:
    if not rows:
        return 0.0
    total = len(rows)
    out = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        part = [r for r in rows if lo <= float(r["conf"]) < hi or (b == bins - 1 and float(r["conf"]) == hi)]
        if not part:
            continue
        acc = sum(r["correct"] for r in part) / len(part)
        conf = sum(float(r["conf"]) for r in part) / len(part)
        out += len(part) / total * abs(acc - conf)
    return out


def summarize(pred_csv: Path, manifest: Path, split_stats: Path | None = None) -> dict[str, Any]:
    meta: dict[tuple[str, str], dict[str, str]] = {}
    conflicts = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        key = (r["label"], Path(r["path"]).name)
        item = {
            "label_kind": r["label_kind"],
            "label_provenance": r.get("label_provenance", "unknown"),
            "visual_domain": r.get("visual_domain", "unknown"),
            "game_id": r.get("game_id", "unknown"),
        }
        old = meta.get(key)
        if old and old != item:
            conflicts += 1
        meta[key] = item

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing_meta = 0
    with pred_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["label"], Path(row["path"]).name)
            m = meta.get(key)
            if not m:
                missing_meta += 1
                m = {"label_kind": "unmatched", "label_provenance": "unmatched",
                     "visual_domain": "unmatched", "game_id": "unknown"}
            r = {
                "correct": row["correct"] == "True",
                "top3_correct": row.get("top3_correct") == "True",
                "conf": float(row["conf"]),
                **m,
            }
            for dim in ("label_kind", "label_provenance", "visual_domain"):
                groups[f"{dim}:{m[dim]}"].append(r)
            groups["all"].append(r)

    result: dict[str, Any] = {"unmatched_predictions": missing_meta, "basename_meta_conflicts": conflicts}
    for name, rs in sorted(groups.items()):
        n = len(rs)
        result[name] = {
            "n": n,
            "top1": round(sum(r["correct"] for r in rs) / n, 4) if n else None,
            "top3": round(sum(r["top3_correct"] for r in rs) / n, 4) if n else None,
            "mean_conf": round(sum(r["conf"] for r in rs) / n, 4) if n else None,
            "ece10": round(ece(rs), 4),
        }
    if split_stats and split_stats.exists():
        s = json.loads(split_stats.read_text(encoding="utf-8"))
        result["split"] = {
            "n_files": s.get("n_files"), "n_groups": s.get("n_groups"),
            "split_files": s.get("split_files"), "split_groups": s.get("split_groups"),
            "groups_with_both_splits": s.get("groups_with_both_splits"),
        }
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split-stats")
    ap.add_argument("--out")
    args = ap.parse_args()
    result = summarize(Path(args.predictions), Path(args.manifest),
                       Path(args.split_stats) if args.split_stats else None)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
