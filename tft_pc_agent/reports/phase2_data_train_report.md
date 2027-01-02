# Phase 2 真实数据盘点、弱标签构建与受限训练报告

生成时间：2027-01-02 07:15（Asia/Shanghai）。

执行约束：未启动/重启 driver、basalt、Lively 或任何服务；未开 cron/看门狗；未写、删、改 `D:\DSH\tftbot` 下任何文件（仅只读枚举、读图、复制旧评测 JSON/CSV 到本包 `runs/`）；未修改 `layout.py`、`config/layout_pc.yaml`、`ocr_reader.py`、`items.py`、`policy.py`、`tests/test_policy.py`、`main.py` 等其他 Agent/Main 文件。训练全部 `device=cpu`、`workers=0`、`amp=False`。

---

## 0. 进度表

| 任务 | 状态 | 真实结果/证据 |
|---|---|---|
| 1) 存档画面与槽位裁剪盘点 | ✅ 完成 | 三目录图片 3714、跨目录 MD5 唯一 **3646**；棋盘/备战旧裁剪 **2351**；装备 GT 槽 **245**；商店非空 GT 卡 **580** |
| 2) 真实数据集构建与防泄漏切分 | ✅ 完成（标签量不足） | 3 个真实裁剪集：商店 580/49 类、装备 245/26 类、人工英雄 26/5 类；均按时间桶分组，装备额外按 53 个指纹状态绑定；跨 split 组泄漏 **0** |
| 3) 受限训练脚本/权重/日志 | ⚠️ 尽力完成，结果不可用于生产 | CPU 训练 2 个分类模型（各 2 epoch、64px）；商店 val top1 **0.0933**、装备全类训练版 val top1 **0.0690**；另有旧 5 样本 val 结果 top1=1.0 但严重过小。Stage-1 检测因 **0 个框标注**无法训练，已提供可运行入口和退出日志 |
| 4) 阈值/指标标定 | ❌ 未达门禁，不能标定生产阈值 | 真实商店 val 75 条、体系真值仅 2 条；任何网格阈值下体系正确召回/接受召回均为 **0**、拒绝率 100%。`calibrated=false`。检测 mAP、槽位真值吸附率、200 段回放准确率均**未验证** |
| 5) 报告与回执 | ✅ 本文件 | 命令、路径、哈希、阻塞和所需数据量见下文 |

**一句话结论：原始截图和旧裁剪数量不小，但“可用于英雄/检测训练的标注”严重不足：棋盘/备战英雄名标签只有 26 张、检测框为 0；商店 580 张与装备 245 张是独立视觉域的弱/GT 标签，不能冒充棋盘英雄分类或检测指标。没有任何 Phase 2 量化门禁可宣称达标。**

---

## 1. 数据盘点口径与数字

盘点脚本：`tools/dataset_inventory.py`
机器可读结果：`data/p2_inventory.json`。

### 1.1 全帧截图（按文件内容 MD5 去重 + 30 秒 mtime 桶）

| 目录 | 文件总数 | 图片数 | 内容唯一 MD5（目录内） | 30 秒时间桶 | 重复图片组/多余文件 | 大小 | 时间范围 |
|---|---:|---:|---:|---:|---:|---:|---|
| `D:\DSH\tftbot\shots` | 3304 | 3302 | 3240 | 1951 | 29 组 / 62 个重复文件 | 3332.67 MiB | 2026-12-21 01:03:41 ~ 2027-01-02 05:01:55 |
| `D:\DSH\tftbot\_vid2` | 334 | 280 | 275 | 41 | 5 组 / 5 个 | 216.85 MiB | 2026-12-29 09:52:57 ~ 10:13:38 |
| `D:\DSH\tftbot\_arch_probe` | 169 | 132 | 131 | 62 | 1 组 / 1 个 | 134.45 MiB | 2026-12-30 07:47:18 ~ 2027-01-02 05:33:48 |

跨三个采集根目录合并去重（`runs/p2_crossroot_hash.txt`）：

```text
cross_root_images=3714 unique_md5=3646
```

说明：

- “时间桶”按文件 `LastWriteTime` 切 30 秒；这是连拍/采集节奏近似，不等同真实对局 `stage` 或 game_id。
- 跨目录 MD5 去重只覆盖 `shots/_vid2/_arch_probe` 的图片；`_p2` 是裁剪/训练工作目录，未与原图做跨目录去重。
- 全帧唯一画面 **3646 张 > 1500**，但其中绝大多数没有英雄、星级、装备槽或检测框标签；**不能把“帧数够”等同于“训练标签够”**。

### 1.2 槽位/裁剪切片（与全帧分开计数）

`D:\DSH\tftbot\_p2\crops\meta.json` 共 **2351** 条，实际图片 **2351** 张（7.06 MiB）：

| 裁剪类型 | 图片数 | 来源帧键数 | 坐标字段 |
|---|---:|---:|---|
| `board/` 棋盘 | 1009 | 298 个源帧（board+bench 合计） | `cx,cy,y`、文件名含 `x.._y..` |
| `bench/` 备战席 | 1342 | 同上 | 文件名含 `_s<槽位>`，meta 含中心 |

这些是**已检测到的单位/血条相关裁剪**，不是所有棋盘/备战格的空槽采样；meta 没有英雄名、星级、r/c 真值。

装备：

- `data/gt_phase1.json`：124 帧、124 个原图路径均存在；商店非空槽 **580**（GT 商店记录 620，其中 40 个为空），英雄名 **49** 种。
- 装备 GT：`items_gt_meta` 标明 **68 个已标注帧、53 个装备视觉状态、245 个已命名装备槽、4 个跳过槽**；实际有非空 `items` 列表的帧为 **65**。
- 本次从原图按 Agent A `item_slot(e)` 中心裁剪并生成 **245 张**装备图、**26** 个装备名类别。
- 旧 `_p2/icons` 有 279 张，但属于图标素材/历史资源，**不是装备栏实时槽位裁剪**；不计入“可用装备栏槽位裁剪”。
- 没有独立的空装备槽裁剪目录；未命名/空槽不能被伪造成装备负样本。

人工英雄标签：

- `D:\DSH\tftbot\_p2\labeled`：**26** 张，5 类：内瑟斯 7、莉莉娅 8、奎桑提 5、凯南 3、贾克斯 3。
- 旧 `_p2\raw` 仅 2 个文件（其中 1 张与其他内容重复）；旧构建报告 `_ds_v2` 对 25 个候选剔除 2 张黑屏/低方差后得到 train 18 / val 5。
- 这些裁图来自买入时的备战席位置，**不覆盖棋盘全槽、星级和后续移动**。

### 1.3 检测框/星级标签

- 未发现 `star1/star2/star3/orb/anvil` 的 YOLO 检测标注文件或 `labels/*.txt`。
- `_p2` 下 8 个 `.cache` 均为旧分类 ImageFolder 的 `train.cache/val.cache`（`_ds_v1/_ds_v2/_s3_smoke_*`），不是检测框缓存。
- 因此 Stage-1 mAP50、召回、精确率和真实吸附准确率中的“槽位分类正确性”**均无法计算**。

---

## 2. 构建的真实数据集（无合成图混入）

构建器：`tools/build_phase2_weak_dataset.py`。

输出根：`data/p2_weak/`。每个数据集都有 `manifest.jsonl`（路径、标签、时间、启发式 game_id、stage、源帧、槽位、ROI、GT 来源、质量统计等）。

| 数据集 | 图片数 | 类别数 | 标签来源 | 路径 |
|---|---:|---:|---|---|
| 商店英雄卡 `shop` | **580** | 49 | 124 帧人工核对商店 GT；按 `shop_slot(i).card` 裁剪 | `data/p2_weak/shop/images/<英雄>/`、`manifest.jsonl` |
| 装备槽 `item` | **245** | 26 | 124 帧 GT 中已人工定名的 occupied 装备槽；按 `item_slot(e)` 52×52 中心裁剪 | `data/p2_weak/item/images/<装备名>/`、`manifest.jsonl` |
| 人工买入英雄 `unit_manual` | **26** | 5 | `_p2/labeled/<英雄>/*.jpg` 原文件复制 | `data/p2_weak/unit_manual/images/<英雄>/`、`manifest.jsonl` |

汇总：`data/p2_build_summary.json`。

关键诚实限制：

1. **商店卡 ≠ 棋盘/备战单位**。商店数据集可用于“商店头像/名字条域”的分类或后续商店动作闭环，但不能证明棋盘英雄识别、UID 追踪或星级分类达标。
2. **装备名 ≠ 英雄体系**。装备集可验证物品槽识别和专用道具保护所需的视觉输入，但不用于英雄体系召回率。
3. 真实分类训练样本合计 **851** 张（580+245+26），少于 PLAN 中“体系英雄每类约 100、常见非体系 30~50”的要求；其中棋盘/备战英雄域只有 **26** 张。
4. 没有使用任何合成图扩充这三个真实集。合成数据只存在于 Phase 2 早期工具自测：`runs/tool_ds/`、`runs/cal_synthetic.*` 等，且明确标记 `synthetic`，不参与本次训练指标。

### 2.1 game_id / stage 的真实情况

GT 没有 `game_id`、`stage` 字段；`data/gt_phase1.json` 明确说明人工核对范围是商店名、等级、经验、金币，且 stage/hp 未纳入真值。

本次未编造真实局 ID：

- `game_id` 使用“日期 + 按 mtime 间隔 >120 秒切出的启发式连续采集段”，字段为 `heuristic`；
- `stage` 全部为 `"unknown"`；
- 切分仍使用 30 秒时间桶；装备额外使用 `items_state_v2` 指纹状态作为分组维度，防止同一装备图标跨 train/val。

### 2.2 分组切分结果

切分器在原 `dataset_split.py` 上做了向后兼容扩展：新增可选 `extra_fields`（CLI `--extra-fields`），把额外字段拼入 group key；不传时行为不变。32 个既有 unittest 仍全部通过。

| 数据集 | 总样本 | 分组数 | train | val | train/val 分组数 | 跨 split 泄漏组 |
|---|---:|---:|---:|---:|---:|---:|
| 商店 `runs/p2_split/shop` | 580 | 72 | 503 | 77 | 58 / 14 | **0** |
| 装备 `runs/p2_split/item` | 245 | 44 | 216 | 29 | 35 / 9 | **0** |
| 人工英雄 `runs/p2_split/unit_manual` | 26 | 19 | 20 | 6 | 15 / 4 | **0** |

说明：

- 商店 val 覆盖 27 个英雄类；其中 `佛耶戈` 仅出现在 val，训练集没有对应类，训练子集将其排除出 val 指标（**1 条**），原始 manifest/复制数据仍保留。
- 装备 val 覆盖 8 个类；其余 18 个类没有独立 val。训练时保留全部 26 个训练类，避免把稀有类训练样本也丢掉；因此“训练集类别数”和“可计算 val 类别数”不同。
- 人工英雄 val 为 6 张（内瑟斯 1、奎桑提 2、莉莉娅 2、贾克斯 1；凯南 val=0），只能做机制/流程冒烟，不能作为模型精度结论。

QA 拼图（人工抽检入口）：

- `runs/p2_qa_shop_train.png`：256 tiles；
- `runs/p2_qa_item_train.png`：151 tiles；
- `runs/p2_qa_unit_train.png`：20 tiles。

---

## 3. 训练与评测（CPU、极小预算）

GPU 现状（训练前）：

```text
16303 MiB total, 14942 MiB used, 1054 MiB free, GPU-Util 5%
```

未停止或重启 35B(:8080)/4B(:8081) 服务，也未使用 GPU。实际训练日志显示 `device=cpu`、`CPU (AMD Ryzen 9 7950X3D)`。

### 3.1 Stage-2 分类脚本与产物

新增通用脚本：`tools/train_p2_cls.py`。

命令：

```powershell
$py="D:\DSH\tmp\p2venv\Scripts\python.exe"
# 装备：全训练类，2 epoch / 64px / batch 8
& $py tools\train_p2_cls.py `
  --split-dir runs\p2_split\item `
  --name item_cls_cpu_e2_full --epochs 2 --imgsz 64 --batch 8

# 商店：全训练类，2 epoch / 64px / batch 8
& $py tools\train_p2_cls.py `
  --split-dir runs\p2_split\shop `
  --name shop_cls_cpu_e2 --epochs 2 --imgsz 64 --batch 8
```

产物：

- `runs/p2_train/item_cls_cpu_e2_full/weights/best.pt`、`last.pt`
- `runs/p2_train/item_cls_cpu_e2_full/eval_metrics.json`、`predictions.csv`、`score_rows.jsonl`、`trainable/trainable_subset.json`
- `runs/p2_train/shop_cls_cpu_e2/` 同结构
- 完整控制台日志：`runs/p2_train_item_e2_full.log`、`runs/p2_train_shop_e2.log`

真实结果：

| 模型 | val 可评样本 | top1 | 正确数 | 可评类别数 | 解读 |
|---|---:|---:|---:|---:|---|
| 装备，全 26 训练类、2 epoch | 29 | **0.0690** | 2/29 | 8 | 类别极不平衡、每类样本少且训练轮数极少；**不是可用装备分类器**。 |
| 商店英雄，全 48 训练类、2 epoch | 75 | **0.0933** | 7/75 | 25 | 接近/略高于多分类随机水平，**不能用于英雄识别或阈值标定生产**。 |
| 装备旧冒烟版（仅 train/val 交集 8 类） | 29 | 0.5172 | 15/29 | 8 | 类别数少、2 epoch 且训练样本仅 93；同样不构成验收指标。 |

旧 `_p2` 模型评测被只读复制到本包：

- `runs/p2_train/legacy_cls_v2_metrics.json`
- `runs/p2_train/legacy_cls_v2_predictions.csv`

其结果为 **5 个 val 样本全部正确，top1=1.0**，但每个英雄只有 1 张 val；旧 `_ds_v2` 本身是 18 train/5 val。该数字只能说明管线曾经跑通，**置信区间极宽且存在同局/相邻帧泄漏风险，不能证明泛化或达到 92% 召回**。

### 3.2 双门限标定

对商店独立分组 val 的全概率导出 `score_rows.jsonl`，运行：

```powershell
& $py tools\calibrate_thresholds.py `
  --scores runs\p2_train\shop_cls_cpu_e2\score_rows.jsonl `
  --out runs\p2_calib_shop_real.json `
  --curve-csv runs\p2_calib_shop_real_curve.csv `
  --real
```

结果：

```json
{
  "data_kind": "real_scores",
  "calibrated": false,
  "n": 75,
  "n_core_truth": 2,
  "core_sample_check": {"required": 100, "passed": false},
  "recommended": {
    "tau_conf": 0.8,
    "tau_margin": 0.25,
    "feasible": true,
    "meets_recall_target": false,
    "metrics": {
      "non_system_fp_rate": 0.0,
      "core_correct_recall": 0.0,
      "core_accept_recall": 0.0,
      "rejected_unknown_rate": 1.0
    }
  }
}
```

解释：

- 0.0 的“非体系误判率”是**虚假的好结果**：弱模型在所有网格阈值下几乎都低于 0.8，75 条全部被拒，没有任何体系预测被接受。它不能证明误判率 `<1%`。
- 体系正确召回/接受召回均为 **0**，远低于 92% 目标。
- 体系真值只有 2 条（默认核心为 `贾克斯/内瑟斯/萨勒芬妮`，其中萨勒芬妮在本数据中未见），且 `--min-core-samples=100` 检查未通过。
- 阈值输出 `calibrated=false`；`0.86/0.40` 仍是早期未标定默认，不能作为已标定阈值。
- 装备分类的标签不是英雄体系，未用于体系误判/召回标定。

### 3.3 Stage-1 检测训练

当前没有检测框数据，未伪造训练。新增可运行入口：

`tools/train_p2_det.py`

它会检查 `data.yaml`、图片数、`labels/*.txt` 和 `star1/star2/star3/orb/anvil` 类别；不满足时写 `dataset_check.json` 并以退出码 2 停止。本次命令：

```powershell
& $py tools\train_p2_det.py --data-yaml data\p2_det\det.yaml --check-only
```

结果退出码 **2**，日志：`runs/p2_train_det_check.log`。关键原因：`data/p2_det/det.yaml` 不存在、检测标签为 0。

因此：

- YOLO mAP50：**未验证/无法计算**；
- 真实检测权重：**未训练产生**；
- 现有 `vision_yolo.py` 仍可在提供真实 ONNX 后使用，但不能把旧分类 `.pt` 当作检测模型。

---

## 4. 槽位几何代理指标（不是吸附准确率验收）

脚本：`tools/build_phase2_weak_dataset.py`
结果：`data/p2_geometry_metrics.json`。

对 `_p2/crops/meta.json` 的 2351 条中心，使用当前只读 `layout.py` 在 1280×720 逻辑坐标下计算最近格心距离：

| 区域 | n | 中位数 | P95 | 最大 | ≤24px | ≤32px | ≤48px |
|---|---:|---:|---:|---:|---:|---:|---:|
| 备战席 bench | 1342 | 4.0px | 4.0px | 4.0px | 100.00% | 100.00% | 100.00% |
| 棋盘最近格心 | 1009 | 23.0px | 37.0px | 118.93px | 50.25% | 92.37% | 99.80% |

重要限制：

1. meta 没有真实棋盘 `(r,c)` 标签，也没有“该裁剪对应哪个格”的人工真值；棋盘统计是“裁剪中心到**任一**格心的最小距离”，不是槽位分类准确率。
2. 棋盘单位精灵/血条/选中偏移会让中心偏离格心；48px 阈值较宽松。32px 内仅 92.37%，不能据此宣称“吸附 ≥99%”。
3. 备战席的 4px 固定差更像裁剪原点/坐标约定，仍需用已知槽位截图做端到端核对。
4. 没有 200 段带动作/槽位流转真值的回放，因此 `StateTracker` 槽位准确率 ≥98%、空槽 100% 自动清账的**真实回放指标未验证**；当前仍是 32 个离线机制单测（本次复跑 `Ran 32 tests ... OK`）。

---

## 5. 与 Phase 2 准出门禁的对照

| 门禁 | 目标 | 本次状态 | 证据/原因 |
|---|---:|---|---|
| 检测 mAP50 | ≥0.95 | **未验证** | 0 个检测框标注、未训练检测模型；`train_p2_det.py` 退出码 2。 |
| 格位吸附准确率 | ≥99% | **未验证**；仅几何代理 | 备战 4px 内 100%；棋盘 48px 内 99.8%、32px 内 92.37%，但无 r/c 真值，不能算槽位准确率。 |
| 非体系误判率 | <1% | **未验证/当前无意义** | 商店弱模型 75 条全部被拒，0 个接受预测；不是低误判证据。体系真值仅 2。 |
| 体系召回率 | ≥92% | **未达标（真实小样本结果为 0/2 接受）** | 商店 val 体系正确召回 0、接受召回 0；模型训练仅 2 epoch、49 类且样本严重不足。 |
| StateTracker 200 段回放槽位准确率 | ≥98% | **未验证** | 无 200 段连续帧+动作回执/槽位真值回放；现有 32 个确定性单测通过，但不代表真实分布。 |
| 空槽自动清账且 0 卖牌动作 | 机制通过；真实比率未统计 | 部分验证 | `tests/test_state_tracker.py` 覆盖幽灵槽与 `memory_only` 不发鼠标；缺真实回放误删率/时延统计。 |
| 满席捡球不被拦截 | 机制通过 | 部分验证 | `tests/test_executor.py` 覆盖 `bench_full=True` 下 orb 仍发送；未接真实 Transport/实盘。 |
| 阈值双门限标定 | 真实独立 val 且样本充足 | **未完成** | `calibrated=false`；默认 0.86/0.40 仍只是未标定占位。 |

**不能把上述 0.069/0.093、5/5 或几何距离百分比表述为 Phase 2 验收通过。**

---

## 6. 数据缺口与下一步（按优先级）

1. **棋盘/备战英雄与星级标签**
   - 现状仅 26 张买入英雄裁图、5 个类。
   - 需要从连续帧生成“买入事件 → 落格槽位 → 后续移动/合并/卖出”的 uid 轨迹；每体系核心类建议 ≥100，常见非体系 30~50（PLAN §3.3）。
   - 可利用 `data/gt_phase1.json` 的商店名、等级、金币和时间戳做购买弱监督，但必须补购买动作/实际落格回执；当前 GT 不含购买动作和棋盘落格结果。
2. **检测框与星级**
   - 需约 1,500~3,000 张覆盖备战/战斗/选秀/掉星的帧，标注 `star1/star2/star3/orb/anvil` 框；当前 0 框。
   - 若用槽位中心生成伪框，只能作为弱标签并需人工 QA；不能直接宣称 mAP。
3. **独立验证集与真实 game/stage**
   - 当前 GT 无 `game_id/stage`；需要导出真实局 ID、阶段、回合、动作 aid/回执。
   - 切分已支持 `game_id+stage+30s` 与额外状态字段；补字段后可直接重跑 `dataset_split.py`。
4. **200 段回放**
   - 保存帧、商店 OCR/GT、金币/等级、动作、uid、槽位、合并/卖出/装备事件；离线跑 `StateTracker.verify_and_sync`，统计槽位准确率、空槽清账时延、误删率、uid 交换率。
5. **装备/商店域模型**
   - 现有 245 装备槽、580 商店卡可继续训练，但类别长尾和 2 epoch 明显不足；建议先做类别均衡/更多 epoch 的 CPU 或极小 GPU 实验（显存上限 3GB），并把商店/装备指标与棋盘英雄指标分开报告。
6. **阈值标定**
   - 在每类样本量达标、独立 game/stage 留出集上运行：
     `tools/calibrate_thresholds.py --scores <score.jsonl> --real --core-file <core.txt> --min-core-samples 100`。
   - 只有 `calibrated=true` 且召回/误判同时满足，才能把推荐阈值写入生产 meta。

---

## 7. 复跑命令

在包根 `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent`：

```powershell
$py="D:\DSH\tmp\p2venv\Scripts\python.exe"

# 只读盘点
& $py tools\dataset_inventory.py

# 从 GT/旧标注生成真实裁剪集、清单和几何代理统计
& $py tools\build_phase2_weak_dataset.py

# 分组切分（装备额外按 items_state 指纹簇）
& $py tools\dataset_split.py --src data\p2_weak\shop\manifest.jsonl `
  --out runs\p2_split\shop --copy --val-frac 0.2 --seed 7
& $py tools\dataset_split.py --src data\p2_weak\item\manifest.jsonl `
  --out runs\p2_split\item --copy --val-frac 0.2 --seed 7 --extra-fields items_state
& $py tools\dataset_split.py --src data\p2_weak\unit_manual\manifest.jsonl `
  --out runs\p2_split\unit_manual --copy --val-frac 0.2 --seed 7

# QA 拼图
& $py tools\dataset_qa.py --src runs\p2_split\shop\train --out runs\p2_qa_shop_train.png
& $py tools\dataset_qa.py --src runs\p2_split\item\train --out runs\p2_qa_item_train.png
& $py tools\dataset_qa.py --src runs\p2_split\unit_manual\train --out runs\p2_qa_unit_train.png

# CPU 小模型（示例 epoch=2）
& $py tools\train_p2_cls.py --split-dir runs\p2_split\item `
  --name item_cls_cpu_e2_full --epochs 2 --imgsz 64 --batch 8
& $py tools\train_p2_cls.py --split-dir runs\p2_split\shop `
  --name shop_cls_cpu_e2 --epochs 2 --imgsz 64 --batch 8

# 真实分数标定（样本不足时 calibrated=false 是预期）
& $py tools\calibrate_thresholds.py `
  --scores runs\p2_train\shop_cls_cpu_e2\score_rows.jsonl `
  --out runs\p2_calib_shop_real.json `
  --curve-csv runs\p2_calib_shop_real_curve.csv --real

# 检测数据检查（当前预期退出码 2）
& $py tools\train_p2_det.py --data-yaml data\p2_det\det.yaml --check-only

# 既有账本/执行器回归
& $py -m unittest discover -s tests -p "test_*.py"
```

最后一次回归输出：`Ran 32 tests in 0.038s / OK`。

---

## 8. 本次新增/修改文件

### 新增源码与数据工具

- `tools/dataset_inventory.py`
- `tools/build_phase2_weak_dataset.py`
- `tools/train_p2_cls.py`
- `tools/train_p2_det.py`

### 修改的 B 归属工具（向后兼容扩展）

- `tools/dataset_split.py`：`group_key/assign_groups` 增加 `extra_fields`，CLI 增加 `--extra-fields`；默认行为与原契约一致。

### 数据产物（`data/p2_*`）

- `data/p2_inventory.json`
- `data/p2_build_summary.json`
- `data/p2_geometry_metrics.json`
- `data/p2_weak/shop/`、`data/p2_weak/item/`、`data/p2_weak/unit_manual/`（图片 + `manifest.jsonl` + 汇总 JSON）

### 运行产物（`runs/p2_*`）

- `runs/p2_crossroot_hash.txt`
- `runs/p2_split_shop.log`、`p2_split_item.log`、`p2_split_unit.log`
- `runs/p2_split/{shop,item,unit_manual}/`（train/val、manifest、stats、train.txt、val.txt）
- `runs/p2_qa_shop_train.png`、`p2_qa_item_train.png`、`p2_qa_unit_train.png`
- `runs/p2_train_item_e2.log`、`p2_train_shop_e2.log`、`p2_train_det_check.log`
- `runs/p2_train/item_cls_cpu_e2_full/`、`runs/p2_train/shop_cls_cpu_e2/`
- `runs/p2_train/legacy_cls_v2_metrics.json`、`legacy_cls_v2_predictions.csv`
- `runs/p2_calib_shop_real.json`、`p2_calib_shop_real_curve.csv`、`p2_calib_shop_real.log`

### 报告

- `reports/phase2_data_train_report.md`

未列出的是 `data/p2_weak/**/*.jpg` 与 `runs/p2_split/**/*.jpg` 等派生图片；数量见第 1、2 节。

---

## 9. 生产文件只读哈希与卫生

测试/脚本结束后只读复核：

```text
D:\DSH\tftbot\v3_log.jsonl
  SHA256=4F46A941D154BFC9AAD0903EE3010C620C29319EDAE336F3451F329CE3ACF49B
D:\DSH\tftbot\driver_v3.py
  SHA256=13E3FA8AD750B44C1F5342BCC7CEBC9FC97B2A3620B1FCF473856B87F034DAA0
```

这与 Phase 2 首次交付时记录的哈希一致；本次没有对 DSH 路径执行写入、删除、移动或追加。需要诚实说明：会话最开始没有留存更早的哈希基线，因此严格的“任务前/任务后”起始对照仍缺失；但本次所有写操作均位于 `Lively\tft_pc_agent\data`、`runs`、`tools`、`reports`，且未启动任何 driver、鼠标、FIFO、服务或定时任务。
