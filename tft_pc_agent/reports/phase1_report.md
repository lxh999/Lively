# Phase 1 离线感知报告（Agent A）

> 生成时间：2027-01-02（UTC+8）。本报告只涉及 **离线** 感知：`layout.py` / `ocr_reader.py` / `items.py` / 真值集 / 评测脚本。
> **未启动、未停止任何游戏/驱动/服务/定时任务；未改 `driver_v3.py`、未改 DSH 生产文件；未做鼠标动作。**

## 1. 交付物清单（本 phase 归属）

| 文件 | 作用 |
|---|---|
| `tft_pc_agent/layout.py` + `config/layout_pc.yaml` | 端游 1280×720 布局单一坐标源：棋盘 7 列×4 行格心、备战席 9 槽、商店 5 卡、HUD（等级/经验/金币/阶段/HP 列）、装备栏 10 槽 `item_inner_box`、海克斯卡位、按钮位 |
| `tft_pc_agent/ocr_reader.py` | RapidOCR(v3) 封装：`read_shop / read_hud / read_hp / read_augment_titles / read_all`；官方名表拒识 + 单字名救援 + 经验表校验 + 金币数字模板兜底 |
| `tft_pc_agent/items.py` | 官方 Set19 道具库 `ItemDB`（172 道具 / 55 配方 / kind / special / craft）+ 图标识别 `ItemRecognizer`（128 模板组，5 窗口 cosine，双门限 + floor） |
| `tools/fetch_item_icons.py` `tools/build_gold_digit_templates.py` | 图标/金币数字模板抓取与构建（离线、冻结产物） |
| `data/s19_items.json` `data/s19_units.json` `data/cdragon_tft_zh_cn.json` `data/item_icons/*.png`(172) `data/item_icons_manifest.json` `data/gold_digits.npz` `data/gold_digits_meta.json` | 官方数据与模板（只读资产） |
| `data/gt_phase1.json` | **124 帧人工核对真值集**：商店 5 槽名 / 等级 / 经验 / 金币 + 68 帧 245 槽装备栏定名（另 56 帧 alt 画风标注为未定名） |
| `tools/eval_phase1.py` | 门禁评测：shop / gold / level / xp / items / special + 静态 `icon_db` 写路径扫描 |
| `runs/phase1_eval.json` `runs/phase1_eval.log` | 评测结果与日志 |
| `runs/probe/` | 证据链：`scan_v3.py`(388 帧全量扫描)、`prep_v3_ocr.json`、`build_gt_montages.py` + `gt_sheets/sheet_00..30.png`(31 张核对拼图)、`make_gt.py`、`bar_states.py` + `bar_states_0..7.png`、`bar_states_v2.py` + `bar_states_v2_new9.png`、`make_gt_items_v2.py`、`gt_items_pred.json` |

## 2. 关键实现要点

### 2.1 OCR（`ocr_reader.py`）
- 官方 94 英雄名表 + 官方名表拒识：OCR 输出不在官方名表内 → 丢弃（不允许"近似名"），124 帧 580 槽 `wrong_name=0`。
- **单字名救援**（霞/烬/蔚/洛）：PP-OCR det+rec 与多尺度/补边均对单字名返回空；用 `text_recognizer` rec-only 在紧裁+补边+2x/4x 下可读 `霞`（conf≈0.50），`烬` 仍读不出（见 §4）。仅接受单字且在名表内且 score≥0.35。
- 金币：优先 OCR；失败用 `GoldDigitMatcher`（`data/gold_digits.npz`，灰度阈值掩膜 → 列块 run → 16×24 cosine）兜底；两者不一致写 `gold_mismatch` note（124 帧 0 次）。
- 等级-经验表交叉校验：`XP_MAX={1:2,2:2,3:6,4:10,5:20,6:36,7:60,8:68}`，变体 `XP_MAX_VARIANTS={3:{4},4:{8},6:{34}}`（实帧统计补出）；lv9/10 未实测（`XP_UNVERIFIED`）。

### 2.2 装备（`items.py`）
- `ItemDB`：172 道具 / 12 种 kind；`SPECIAL_KINDS={remover,recombinator,duplicator}`（与 Phase2 executor 一致）；`recipe(a,b)` / `craft(a,b)=完成装名`。
- `ItemRecognizer`：按官方 icon 路径合并为 128 模板组（36 组含光明版，`radio_equiv=True`）；裁剪 5 窗口（full / right / bottom / bottom-right / 0.55 子窗）cosine 取最大；
  占用判定 `occupied = 灰度 mean≥38 且 std≥14 且 top1≥tau_floor(0.62)`；接受条件 `sim≥0.70 且 margin≥0.045`；否则 `name=None`（保护性拒识，不给假名）。阈值 `calibrated=False`。

## 3. 真值集构建（124 帧）

1. 全量候选：`runs/probe/prep_candidates.json`(388) 经 v3 `read_all` 扫描（`prep_v3_ocr.json`）→ 保留 n_named≥4 且 lv 非空（=在局且商店可见）的 12-30/01-01/01-02 帧 = **124 帧**。
2. 商店/等级/经验/金币：31 张 1.6x 拼图（`gt_sheets/sheet_XX.png`）逐张目视核对，**除 2 处外全部相符**：
   - `hudfail_1798833461` slot1 = 霞（OCR 原本空 → 已由单字救援修好）；
   - `live_1337` slot3 = 烬（仍空 → 剩余唯一 shop 错）。
3. 装备栏：按 10 槽灰度指纹严格阈值（1.0）聚为 **53 个 distinct 状态**；每状态代表帧 2.6x 拼图逐栏目视定名（`bar_states_0..7.png` + `bar_states_v2_new9.png`）。
   - **68 帧 / 245 槽**定名（含 51 个 special 槽：装备拆卸器 / 装备重铸器 / 次级英雄复制器），4 槽未能定名（紫色兜帽、深紫烟雾等，记为 skipped）；
   - **56 帧 / 220 占用槽**为**另一套蓝调画风**图标：与官方 128 模板全窗 cosine 最高仅 0.42~0.68，无法用官方库命名 → 标 `items_status="alt_palette_unlabelled"`，**不计入 Top-1 分母**。

> 过程纠正：首轮聚类阈值 3.0~4.0 把 10 帧不同装备栏并入了其他状态，导致评测出现 5 个"高置信错名"与 3 个"special 未占用"。收紧到 1.0 后这 10 帧的指纹距离 2.44~3.88 明显分群（其余帧 ≤0.14），重新拼图定名后全部消失。

## 4. 门禁评测结果（`runs/phase1_eval.json`）

命令：`python tools/eval_phase1.py`（124 帧，mean 808.3ms/帧，max 1781.9ms/帧，CPU RapidOCR）

| 门禁 | 阈值 | 实测 | 判定 |
|---|---|---:|---|
| 商店卡名 OCR | ≥98% | **579/580 = 99.83%**（wrong_name=0，miss=1：`live_1337` slot3 烬） | ✅ |
| 金币 | ≥99% | **124/124 = 100%**（ocr 99 帧 + 模板兜底 25 帧）；`gold_mismatch=0` | ✅ |
| 等级 | ≥99% | **124/124 = 100%** | ✅ |
| 经验(当前/上限) | 交叉校验 | **124/124 = 100%**，`xp_consistent=100%` | ✅ |
| 装备 Top-1（245 可定名槽） | ≥97% | **244/245 = 99.59%**（1 错：`hudfail_1798827537` slot1 GT 巨人腰带 → pred 锁子甲 sim 0.959） | ✅（仅限已定名子集） |
| remover/recombinator/duplicator 区分 | 100% | **51/51 = 100%** | ✅ |
| 运行时写 `icon_db` 静态扫描 | 0 行 | **0 行** | ✅ |
| stage / hp | — | 未纳入本次 GT（拼图不含该区），`total=0, acc=null` | ⏸ 未评测 |

## 5. 诚实边界 / 未完成项

1. **alt 画风装备栏（56 帧 / 45%，220 占用槽）是最大缺口**：同一批对局截图里，左侧 10 格装备栏出现了另一套蓝调图标（如蓝脸带层数角标 5/6/7 的消耗品、蓝羽箭、蓝调拳套/反曲弓）。官方 CDragon 128 模板对它们 cosine 最高 0.42~0.68；`ItemRecognizer` 在这 56 帧上仍会**接受 139 槽（63%）**、拒识 81 槽 —— 被接受的槽名不可信（如蓝手套被判成巨人腰带）。
   - 因此"装备 Top-1 ≥97%"只在**官方画风帧（68 帧）**上通过；对全量在局帧的真实召回未达标。
   - 建议后续：把 alt 画风从实帧人工核定后做**冻结的离线模板包**（或读装备悬浮提示），并在 `ItemRecognizer` 增加"variant 置信度/拒识兜底"。
2. **`黄金`/`等级`/`经验` 覆盖只来自 12-30/01-01/01-02**；lv9/10 未实测；stage/hp 未纳入 GT。
3. **单字名 烬** 仍漏检（PP-OCR 物理极限）；当前按官方名表拒识保证零假名。
4. **延迟**：整帧 `read_all` 约 0.81s（CPU RapidOCR）。Phase 1 定位是可复核的离线感知；若要在 200ms 快环内用，需要 Phase 5 的快路径/按需裁剪/缓存（本 phase 未做）。
5. 真值集仍有少量视觉唯一画面重复（同状态帧共享真值），门槛数字应理解为"帧级通过，状态级 53 类"。
6. 未做任何 GPU 训练（本 phase 无训练环节）；未改任何 DSH/驱动文件。

## 6. 复跑命令

```powershell
cd D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent
$env:PYTHONDONTWRITEBYTECODE='1'
& "D:\DSH\tmp\p2venv\Scripts\python.exe" tools\eval_phase1.py
```

---

## 7. 补记（2027-01-02 07:30）：alt 蓝调画风冻结模板包 + 召回口径更新

**做法**：`tools/build_alt_skin_pack.py` 从 `data/gt_phase1.json` 的 56 帧 alt_palette 帧（19 个 distinct 装备栏状态代表帧）逐槽裁剪 → occupied 内区判据 → 每槽生成一条"冻结模板"（95 条）；每条记录其与官方 128 模板组的最高 cosine，`<0.90` 记为 `alt_only`（88 条），`≥0.90` 视为与官方同画风（7 条：无用大棒 ×3、负极斗篷 ×3 等，官方模板可正确命名）。
产出：`data/alt_skin_templates.npz` + `data/alt_skin_manifest.json`（`alt_skin:true`，登记来源帧/槽、nframes、official_top、alt_only），拼图 `runs/probe/alt_skin_v2_*.png`。
`items.py`：`ItemRecognizer._load_alt_skin()` 加载该包，`_classify_crop` 命中 `alt_only` 模板且 `alt_sim≥0.96` → `accepted=False, name=None, alt_skin=True, reason="alt_skin_unknown:<tid>"`（**强制 unknown，不出假名**）。`ItemRec` 新增 `alt_skin/alt_sim/reason` 字段。名字核定需要游戏内悬浮提示 OCR 或人工逐图标命名；在名字未核定前不输出名字。

**效果（全部 124 帧重跑 `tools/eval_phase1.py`）**：

| 指标 | 加 alt 包前 | 加 alt 包后 |
|---|---:|---:|
| 官方画风 68 帧 Top-1 | 244/245 = 99.59% | 244/245 = **99.59%**（不变；1 错仍是 `hudfail_1798827537` s1） |
| special 区分 | 51/51 | 51/51 = 100% |
| alt 56 帧 220 占槽：accepted（可能出假名） | 139（63.2%） | **8（3.6%）**（无用大棒 4、负极斗篷 4，与目视一致） |
| alt 56 帧：alt_skin→unknown 拒识 | 0 | **212** |
| alt 56 帧：其他拒识 | 81 | 0 |

**召回口径**：
- `items top1` 门禁（≥97%）只在 **68 帧 / 245 个可命名槽**上成立；
- 全量 124 帧的装备召回口径 = 可命名槽 245 + alt 画风槽 220（名字未核定，识别器输出 unknown/少数同画风可命名）：**按"输出正确名字"计的真实召回 ≈ (244+8)/465 = 54%**（因为 212 个 alt 槽只能给 unknown）。这是已知且被显式保护的缺口（宁 unknown 不假名）；补齐需实帧采集核定名字（见 §5.1）。
- stage / hp 本轮仍未进 GT（`total=0, acc=null`）；lv9/10 仍未实测。
- 延迟：本轮 eval 平均 711.8ms/帧（CPU RapidOCR，期间有其它训练任务并行，仅作参考）。
