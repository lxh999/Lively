# -*- coding: utf-8 -*-
"""tools/eval_phase1.py — Phase 1 离线感知门禁评测（Agent A）。

在**人工核对真值集** `data/gt_phase1.json` 上跑 OcrReader + ItemRecognizer，统计并对照 GOALS.md 的 Phase 1 门禁：
  - 商店卡名 OCR 准确率 ≥98%（错字被官方名表拒识，不允许输出假名）
  - 金币、等级准确率 ≥99%（等级-经验表交叉校验生效）
  - 装备识别 Top-1 ≥97%，remover/recombinator/duplicator 区分准确率 100%
  - 代码库内不存在运行时自学习写 icon_db 的路径（静态扫描）
只读：不写任何数据/图标库；结果写 runs/phase1_eval.json 与 stdout。

用法：
  python tools/eval_phase1.py                 # 全量评测 + 门禁
  python tools/eval_phase1.py --no-items      # 跳过装备栏（快速）
  python tools/eval_phase1.py --limit 20      # 只跑前 20 帧（调试）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2  # noqa: E402

from ocr_reader import OcrReader, official_unit_names, match_official_unit  # noqa: E402

GT_DEFAULT = os.path.join(ROOT, "data", "gt_phase1.json")
OUT_DEFAULT = os.path.join(ROOT, "runs", "phase1_eval.json")

GATES = {
    "shop_acc": (">=", 0.98),
    "gold_acc": (">=", 0.99),
    "level_acc": (">=", 0.99),
    "item_top1": (">=", 0.97),
    "special_distinct_acc": (">=", 1.00),
}


def _scan_no_online_learning():
    """静态扫描：代码库内不得存在运行时写 icon_db 的自学习路径（GOALS 非目标 5）。"""
    pat_write = re.compile(r"icon_db", re.I)
    pat_dump = re.compile(r"(json\.dump|json\.dumps|open\([^)]*['\"][wa]b?['\"]|\.write\()", re.I)
    hits = []
    for dp, _dn, fns in os.walk(ROOT):
        if any(seg in dp for seg in (os.sep + "runs", os.sep + "data", os.sep + "tests", "__pycache__")):
            continue
        for fn in fns:
            if not fn.endswith(".py"):
                continue
            p = os.path.join(dp, fn)
            try:
                src = open(p, "r", encoding="utf-8").read()
            except Exception:  # noqa: BLE001
                continue
            if not pat_write.search(src):
                continue
            for i, line in enumerate(src.splitlines(), 1):
                if pat_write.search(line) and pat_dump.search(line):
                    hits.append({"file": os.path.relpath(p, ROOT), "line": i, "text": line.strip()[:200]})
    # 运行时写库只可能出现在"同时含 icon_db 且含写操作"的行；自然语言注释/文档字符串里的说明不算（人工复核列于报告）
    return hits


def evaluate(gt_path: str, with_items: bool = True, limit: int = 0) -> dict:
    gt = json.load(open(gt_path, "r", encoding="utf-8"))
    frames = gt["frames"]
    if limit:
        frames = frames[:limit]
    reader = OcrReader()
    item_rec = None
    if with_items:
        from items import load_recognizer
        item_rec = load_recognizer()

    off_names = set(official_unit_names())

    shop_total = shop_correct = shop_wrong = shop_miss = 0
    shop_errors = []
    gold_total = gold_correct = 0
    gold_errors = []
    gold_by_source = Counter()
    lv_total = lv_correct = 0
    lv_errors = []
    xp_total = xp_ok = xpc_ok = xpc_known = 0
    xp_errors = []
    stage_total = stage_correct = 0
    hp_total = hp_correct = 0
    hp_errors = []
    item_occ = item_ok = item_wrong = item_rej = 0
    item_errors = []
    kind_ok = kind_total = 0
    spec_total = spec_ok = 0
    spec_errors = []
    times = []
    notes_counter = Counter()
    alt_frames_n = alt_slots = alt_accepted = alt_skin_unknown = alt_other_rej = 0
    alt_accepted_names = Counter()

    for fr in frames:
        img = cv2.imread(fr["path"])
        if img is None:
            notes_counter["image_missing"] += 1
            continue
        t = time.time()
        res = reader.read_all(img)
        dt = (time.time() - t) * 1000.0
        h = res["hud"]; s = res["shop"]

        # ---- shop（5 槽）----
        gt_shop = fr.get("shop") or []
        for i in range(5):
            g = gt_shop[i] if i < len(gt_shop) else None
            c = s.cards[i] if i < len(s.cards) else None
            p = c.name if c is not None else None
            if g:
                shop_total += 1
                if p == g:
                    shop_correct += 1
                else:
                    if p is not None:
                        shop_wrong += 1
                        if p not in off_names:
                            shop_errors.append({"file": fr["file"], "slot": i, "gt": g, "pred": p, "err": "NON_OFFICIAL_NAME"})
                        else:
                            shop_errors.append({"file": fr["file"], "slot": i, "gt": g, "pred": p, "err": "wrong_name"})
                    else:
                        shop_miss += 1
                        shop_errors.append({"file": fr["file"], "slot": i, "gt": g, "pred": None,
                                            "raw": (c.raw if c else ""), "reason": (c.reason if c else "")})

        # ---- hud ----
        gh = fr.get("hud") or {}
        if gh.get("gold") is not None:
            gold_total += 1
            if h.gold == gh["gold"]:
                gold_correct += 1
                gold_by_source[h.gold_source or "none"] += 1
            else:
                gold_errors.append({"file": fr["file"], "gt": gh["gold"], "pred": h.gold, "raw": h.gold_raw,
                                    "source": h.gold_source, "sim": h.gold_tmpl_min_sim})
        if gh.get("lv") is not None:
            lv_total += 1
            if h.level == gh["lv"]:
                lv_correct += 1
            else:
                lv_errors.append({"file": fr["file"], "gt": gh["lv"], "pred": h.level, "raw": h.level_raw})
        gxp = gh.get("xp")
        if gxp and gxp[1] is not None:
            xp_total += 1
            if h.xp_cur == gxp[0] and h.xp_max == gxp[1]:
                xp_ok += 1
            else:
                xp_errors.append({"file": fr["file"], "gt": gxp, "pred": [h.xp_cur, h.xp_max], "raw": h.xp_raw})
            xpc_known += 1
            if h.xp_consistent:
                xpc_ok += 1
        if gh.get("stage") is not None:
            stage_total += 1
            if h.stage == gh["stage"]:
                stage_correct += 1
        if gh.get("hp") is not None:
            hp_total += 1
            if h.hp == gh["hp"]:
                hp_correct += 1
            else:
                hp_errors.append({"file": fr["file"], "gt": gh["hp"], "pred": h.hp, "raw": h.hp_raw})
        for n in h.notes:
            notes_counter[n.split(":")[0]] += 1

        # ---- items ----
        if item_rec is not None:
            bar = item_rec.read_bar(img, layout=reader.layout)
            by_slot = bar.by_slot()
            for gi in (fr.get("items") or []):
                slot = gi["slot"]; gname = gi["name"]
                item_occ += 1
                r = by_slot.get(slot)
                kind_total += 1
                if r is not None and r.name == gname:
                    item_ok += 1
                    if r.kind is not None:
                        kind_ok += 1
                else:
                    if r is None:
                        item_rej += 1
                        item_errors.append({"file": fr["file"], "slot": slot, "gt": gname, "pred": None, "err": "not_occupied"})
                    elif r.name is None:
                        item_rej += 1
                        item_errors.append({"file": fr["file"], "slot": slot, "gt": gname, "pred": None,
                                            "sim": round(r.sim, 4), "top": r.top[:2], "err": "rejected"})
                    else:
                        item_wrong += 1
                        item_errors.append({"file": fr["file"], "slot": slot, "gt": gname, "pred": r.name,
                                            "sim": round(r.sim, 4), "top": r.top[:2], "err": "wrong_name"})
                if gi.get("special") or (gname in ("装备拆卸器", "金制装备拆卸器", "装备重铸器",
                                                   "英雄复制器", "次级英雄复制器", "微型英雄复制器")):
                    spec_total += 1
                    if r is not None and r.name == gname and r.kind == gi.get("kind", r.kind):
                        spec_ok += 1
                    else:
                        spec_errors.append({"file": fr["file"], "slot": slot, "gt": gname,
                                            "pred": (r.name if r else None), "kind": (r.kind if r else None),
                                            "top": (r.top[:2] if r else [])})
            # alt 画风帧（无名字真值）：只统计"是否守住不出假名"
            if fr.get("items_status") != "labelled":
                alt_frames_n += 1
                for r in bar.items:
                    alt_slots += 1
                    if r.accepted:
                        alt_accepted += 1
                        alt_accepted_names[r.name] += 1
                    elif getattr(r, "alt_skin", False):
                        alt_skin_unknown += 1
                    else:
                        alt_other_rej += 1

        times.append(dt)

    def ratio(a, b):
        return round(a / b, 4) if b else None

    res = {
        "gt_path": gt_path,
        "n_frames": len(frames),
        "shop": {"total": shop_total, "correct": shop_correct, "wrong_name": shop_wrong, "miss": shop_miss,
                 "acc": ratio(shop_correct, shop_total), "wrong_rate": ratio(shop_wrong, shop_total),
                 "errors": shop_errors[:80]},
        "gold": {"total": gold_total, "correct": gold_correct, "acc": ratio(gold_correct, gold_total),
                 "by_source": dict(gold_by_source), "errors": gold_errors[:40]},
        "level": {"total": lv_total, "correct": lv_correct, "acc": ratio(lv_correct, lv_total), "errors": lv_errors[:40]},
        "xp": {"total": xp_total, "correct": xp_ok, "acc": ratio(xp_ok, xp_total),
               "consistent": xpc_ok, "consistent_rate": ratio(xpc_ok, xpc_known), "errors": xp_errors[:40]},
        "stage": {"total": stage_total, "correct": stage_correct, "acc": ratio(stage_correct, stage_total)},
        "hp": {"total": hp_total, "correct": hp_correct, "acc": ratio(hp_correct, hp_total), "errors": hp_errors[:20]},
        "items": {"occupied": item_occ, "top1_correct": item_ok, "wrong": item_wrong, "rejected": item_rej,
                  "top1_acc": ratio(item_ok, item_occ), "kind_acc": ratio(kind_ok, kind_total),
                  "special_total": spec_total, "special_ok": spec_ok,
                  "special_distinct_acc": ratio(spec_ok, spec_total),
                  "errors": item_errors[:60], "special_errors": spec_errors[:40]},
        "latency_ms": {"mean": round(sum(times) / len(times), 1) if times else None,
                       "max": round(max(times), 1) if times else None},
        "notes": dict(notes_counter),
        "alt_palette": {"frames": alt_frames_n, "occupied_slots": alt_slots, "accepted": alt_accepted, "accepted_rate": ratio(alt_accepted, alt_slots), "alt_skin_unknown": alt_skin_unknown, "other_rejected": alt_other_rej, "accepted_names": dict(alt_accepted_names)},
    }
    gates = {}
    for k, (op, thr) in GATES.items():
        v = None
        if k == "shop_acc":
            v = res["shop"]["acc"]
        elif k == "gold_acc":
            v = res["gold"]["acc"]
        elif k == "level_acc":
            v = res["level"]["acc"]
        elif k == "item_top1":
            v = res["items"]["top1_acc"]
        elif k == "special_distinct_acc":
            v = res["items"]["special_distinct_acc"]
        gates[k] = {"value": v, "threshold": f"{op}{thr}", "pass": (v is not None and v >= thr)}
    res["gates"] = gates
    res["gate_all_pass"] = all(g["pass"] for g in gates.values())
    res["static_scan_icon_db_write_lines"] = _scan_no_online_learning()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=GT_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--no-items", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    res = evaluate(a.gt, with_items=not a.no_items, limit=a.limit)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("frames:", res["n_frames"], "latency_ms:", res["latency_ms"])
    for k in ("shop", "gold", "level", "xp", "stage", "hp"):
        r = res[k]
        print(f"  {k}: {json.dumps({kk: vv for kk, vv in r.items() if not isinstance(vv, (list, dict))}, ensure_ascii=False)}")
    it = res["items"]
    print("  items:", json.dumps({kk: vv for kk, vv in it.items() if not isinstance(vv, list)}, ensure_ascii=False))
    print("  gates:", json.dumps(res["gates"], ensure_ascii=False))
    print("  ALL PASS:", res["gate_all_pass"], "| static icon_db write lines:", len(res["static_scan_icon_db_write_lines"]))
    print("  out:", a.out)


if __name__ == "__main__":
    main()
