# -*- coding: utf-8 -*-
"""离线拉取端游 S19 官方道具图标与元数据（一次性脚本，运行期不使用网络）。

数据来源：Riot 官方公开 CommunityDragon（cdragon）：
  - https://raw.communitydragon.org/latest/cdragon/tft/zh_cn.json      （已缓存在 data/cdragon_tft_zh_cn.json）
  - https://raw.communitydragon.org/latest/game/<item.icon>            （PNG 图标）

产物（全部落在 tft_pc_agent/data/）：
  - s19_items.json        端游 S19 道具清单（apiName/name/kind/composition/icon/tags）
  - s19_units.json        端游 S19 弈子名表（name/cost/traits/apiName，供 OCR 官方名表拒识用）
  - item_icons/<apiName>.png   官方图标原图
  - item_icons_manifest.json   下载结果（成功/失败/尺寸/sha1）

用法：
  python tools/fetch_item_icons.py            # 缺什么补什么（已存在且非空跳过）
  python tools/fetch_item_icons.py --force    # 强制重下
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
ICON_DIR = os.path.join(DATA, "item_icons")
SRC_JSON = os.path.join(DATA, "cdragon_tft_zh_cn.json")
CDRAGON_BASE = "https://raw.communitydragon.org/latest/game/"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")


def kind_of(tags, api_name="", composition=None):
    """由官方 tags 推导道具 kind（唯一口径，items.py 复用同一函数）。"""
    t = set(tags or [])
    if "Item.Equippable.Item.Remover" in t:
        return "remover"
    if "Item.Equippable.Item.Reforger" in t:
        return "recombinator"
    if "Item.Equippable.Item.Duplicator" in t:
        return "duplicator"
    if "Item.Equippable.Item.Radiant" in t:
        return "radiant"
    if "Item.Equippable.Item.Emblem" in t or "Item.Equippable.Item.Emblem.Elusive" in t:
        return "emblem"
    if "Item.Equippable.Item.Artifact" in t:
        return "artifact"
    if "Item.Equippable.Item.Support" in t:
        return "support"
    if "Item.Equippable.Item.Component" in t:
        return "component"
    if "Item.Equippable.Item.Craftable" in t:
        return "completed"
    if "Item.Equippable.Item.Tacticians" in t:
        return "consumable"
    if "Item.Equippable.Consumable" in t or "Consumable" in t:
        # 宝箱/掉落物箱子单独归 orb_box，避免混进普通消耗品
        if any(k in (api_name or "") for k in ("Chest", "Orb", "Anvil")):
            return "orb_box"
        return "consumable"
    if composition:
        return "completed"
    return "other"


def http_get(url, timeout=30, retries=3):
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(0.6 * (i + 1))
    raise RuntimeError("GET failed %s: %s" % (url, last))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    os.makedirs(ICON_DIR, exist_ok=True)
    if not os.path.exists(SRC_JSON):
        raise SystemExit("缺少 data/cdragon_tft_zh_cn.json：请先下载 cdragon tft zh_cn.json 到该路径")
    with open(SRC_JSON, encoding="utf-8") as f:
        cd = json.load(f)
    by_api = {it.get("apiName"): it for it in cd["items"]}
    s19 = [s for s in cd["setData"] if s.get("mutator") == "TFTSet19"]
    if not s19:
        raise SystemExit("cdragon 数据里找不到 TFTSet19")
    s19 = s19[0]

    items_out = []
    for api in s19["items"]:
        it = by_api.get(api) or {}
        comp = it.get("composition") or []
        tags = it.get("tags") or []
        items_out.append({
            "apiName": api,
            "name": it.get("name") or "",
            "kind": kind_of(tags, api, comp),
            "composition": list(comp),
            "icon": it.get("icon") or "",
            "tags": list(tags),
            "desc": (it.get("desc") or "")[:400],
        })
    with open(os.path.join(DATA, "s19_items.json"), "w", encoding="utf-8") as f:
        json.dump({"set": "TFTSet19", "source": "cdragon/latest/cdragon/tft/zh_cn.json",
                   "count": len(items_out), "items": items_out}, f, ensure_ascii=False, indent=1)

    units = []
    for c in s19.get("champions") or []:
        units.append({
            "apiName": c.get("apiName") or c.get("characterName") or "",
            "name": c.get("name") or "",
            "cost": c.get("cost"),
            "traits": c.get("traits") or [],
        })
    with open(os.path.join(DATA, "s19_units.json"), "w", encoding="utf-8") as f:
        json.dump({"set": "TFTSet19", "count": len(units), "units": units}, f, ensure_ascii=False, indent=1)

    manifest = {"downloaded": 0, "skipped": 0, "failed": [], "files": {}}
    for e in items_out:
        api = e["apiName"]
        icon = e["icon"]
        dst = os.path.join(ICON_DIR, api + ".png")
        if os.path.exists(dst) and os.path.getsize(dst) > 200 and not args.force:
            manifest["skipped"] += 1
            manifest["files"][api] = {"ok": True, "bytes": os.path.getsize(dst)}
            continue
        if not icon:
            manifest["failed"].append({"apiName": api, "why": "no_icon_field"})
            continue
        url = CDRAGON_BASE + icon.lstrip("/")
        try:
            data = http_get(url)
            if not data.startswith(b"\x89PNG"):
                manifest["failed"].append({"apiName": api, "why": "not_png", "url": url})
                continue
            with open(dst, "wb") as f:
                f.write(data)
            manifest["downloaded"] += 1
            manifest["files"][api] = {"ok": True, "bytes": len(data),
                                      "sha1": hashlib.sha1(data).hexdigest()[:12], "url": url}
        except Exception as ex:  # noqa: BLE001
            manifest["failed"].append({"apiName": api, "why": str(ex)[:160], "url": url})
    with open(os.path.join(DATA, "item_icons_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(json.dumps({"items": len(items_out), "units": len(units),
                      "downloaded": manifest["downloaded"], "skipped": manifest["skipped"],
                      "failed": manifest["failed"][:12], "failed_n": len(manifest["failed"])},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
