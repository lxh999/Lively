# -*- coding: utf-8 -*-
"""alt（蓝调）画风图标冻结模板包 v2：以 19 个 alt 装备栏"状态代表帧"逐槽裁剪为模板（非聚簇），
每模板记录官方模板组最高 cosine（用来区分：官方同画风共享 art vs 仅存在于 alt 画风的图标）。

输出 data/alt_skin_templates.npz（vecs/ids/alt_only） + data/alt_skin_manifest.json（alt_skin=true）
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from layout import load_layout
from items import ItemRecognizer, load_recognizer

lay = load_layout()
rec = load_recognizer()
gt = json.load(open(os.path.join(ROOT, "data", "gt_phase1.json"), encoding="utf-8"))
v2 = json.load(open(os.path.join(ROOT, "runs", "probe", "bar_states_v2.json"), encoding="utf-8"))
pb = {f["file"]: f["path"] for f in gt["frames"]}
alt_files = {f["file"] for f in gt["frames"] if f.get("items_status") != "labelled"}

tpls = []
for s in v2:
    rep = s["files"][0]
    if rep not in alt_files:
        continue
    img = cv2.imread(pb[rep])
    for sl in range(10):
        x0, y0, x1, y1 = [int(v) for v in lay.item_inner_box(sl, img.shape)]
        c = img[max(0, y0):y1, max(0, x0):x1]
        if c.size == 0 or not rec.occupied(c):
            continue
        m = rec.match_crop(c, topk=2)
        v = rec._vec(c)
        tpls.append({"id": "alt_s%02d_%d" % (s["id"], sl), "state": s["id"], "frame": rep, "slot": sl,
                     "vec": v, "bgr": c, "off": [(rec.groups[g]["canonical"], round(sm, 4)) for g, sm, _ in m],
                     "off_sim": m[0][1] if m else 0.0, "nframes": len(s["files"])})

print("alt templates:", len(tpls))
for t in tpls:
    print("%s %-22s slot%d frames=%-2d off_top=%s %.4f %.4f" % (
        t["id"], t["frame"][:22], t["slot"], t["nframes"], t["off"][0][0], t["off"][0][1],
        t["off"][1][1] if len(t["off"]) > 1 else 0))

# alt_only：官方最高 cosine < 0.90 的模板（alt 画风独有）；>=0.90 视作与官方同画风（官方分类器可处理）
OFF_COMPAT = 0.90
vecs = np.stack([t["vec"] for t in tpls], 0).astype(np.float32)
alt_only = np.array([bool(t["off_sim"] < OFF_COMPAT) for t in tpls])
np.savez_compressed(os.path.join(ROOT, "data", "alt_skin_templates.npz"), vecs=vecs,
                    ids=np.array([t["id"] for t in tpls]), alt_only=alt_only)
manifest = {"alt_skin": True, "built_at": "2027-01-02", "set": "TFTSet19",
            "purpose": "蓝调画风装备图标冻结模板（名字未核定→unknown）；仅用于拒绝假名，不产出名字",
            "method": "gt_phase1 中 19 个 alt 装备栏状态代表帧逐槽裁剪（occupied 内区）→ 每槽一条模板；与官方 128 模板组最高 cosine<0.90 记为 alt_only",
            "off_compat_threshold": OFF_COMPAT,
            "source_frames": sorted(alt_files), "n_templates": len(tpls),
            "n_alt_only": int(alt_only.sum()),
            "templates": [{"id": t["id"], "state": t["state"], "frame": t["frame"], "slot": t["slot"],
                           "nframes": t["nframes"], "official_top": t["off"],
                           "alt_only": bool(t["off_sim"] < OFF_COMPAT)} for t in tpls]}
json.dump(manifest, open(os.path.join(ROOT, "data", "alt_skin_manifest.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

# 拼图 12/张
F2 = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 14)
cols = []
for i, t in enumerate(tpls):
    im = Image.fromarray(cv2.resize(t["bgr"][:, :, ::-1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 18], fill=(255, 255, 255))
    d.text((2, 1), "%s %s" % (t["id"].split("_", 1)[1], "ALT" if alt_only[i] else "compat"), fill=(160, 0, 0), font=F2)
    cols.append(np.array(im))
    if len(cols) == 12:
        Image.fromarray(np.hstack(cols)).save(os.path.join(HERE, "alt_skin_v2_%02d.png" % (i // 12)))
        cols = []
if cols:
    Image.fromarray(np.hstack(cols)).save(os.path.join(HERE, "alt_skin_v2_%02d.png" % (len(tpls) // 12)))
print("alt_only:", int(alt_only.sum()), "of", len(tpls))
