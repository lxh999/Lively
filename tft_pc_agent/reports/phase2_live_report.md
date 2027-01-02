# Phase 2 实盘感知扩充报告（2027-01-02）

> 范围：仅离线读取 `data/live_collect_20270102/`、旧 `D:\DSH\tftbot` 只读副本与本包数据；未启动/操作 `driver_v3.py`、鼠标键盘、basalt/Lively 服务、cron 或定时任务；未修改 `policy.py`、`tests/test_policy.py`、`layout.py`、`ocr_reader.py`、`items.py`、根 `manifest.json`、`CHANGELOG.md`、`data/alt_skin_manifest.json` 或 `D:\DSH\tftbot`。

## 0. 进度表

| 阶段 | 状态 | 整体进度/证据 | 未完成或阻塞 |
|---|---:|---|---|
| A. 236 帧结构标注 | 完成主体，人工全量几何审计未做 | 236/236 帧、12,272 个槽/商店框；12 张 QA、2 张人工目视；框越界 0 | 仅 2 张 QA 人工目视，不能给全量 IoU/吸附命中率；战斗中棋盘单位移动，固定格框不能稳定表示当前单位 |
| B. 英雄标签扩充 | 完成可验证的分层扩充；棋盘/备战逐格英雄标签未突破 | 可训练裁剪 **1,238 张/52 类**：人工 532（旧商店 GT 506 + 买入/备战 26）、OCR 弱标 706；另导出帧级弱名 74 条/39 帧；伪标签 0 | 无可靠“成功购买→落格 `(r,c)`/备战槽”绑定；`labels_pseudo.jsonl` 为空，未伪造棋盘/备战英雄坐标标签 |
| C. CPU 训练与指标 | 备战占用、英雄分类已训练；棋盘占用无真值；体系门限未达标 | 备战占用分组 val accuracy **0.9259**、F1 **0.9268**；英雄 top1 **0.2285**、top3 **0.3745**；分组泄漏 0 | 棋盘占用只输出跨域预测；英雄样本类别长尾且商店/备战域不同；双门限真实体系样本仅 5 条，`calibrated=false`；mAP、格位吸附、非体系误判、体系召回均不能宣称达标 |
| D. 报告 | 本文件完成 | `reports/phase2_live_report.md` | 后续若补人工逐格真值/购买落格闭环，需要新一轮采集或人工标注 |
| E. 测试 | 完成并通过 | 本轮新增 8 个测试；全量 `unittest discover`：**59/59 OK** | 无 |

**本轮离线扩充主体约 80%**：数据管道、分层清单、分组切分、CPU 训练、评测、QA 和测试已闭环；但距离生产感知门禁仍有明显数据缺口，尤其棋盘/备战英雄坐标真值、体系样本和独立阈值标定。

---

## 1. 数据盘点与口径

### 1.1 本轮实盘帧

输入目录：`D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\data\live_collect_20270102\`

- 原始帧：**236 张**，全部 `2560×1440`；时间约 `2027-01-02 07:26:12–07:49:52`，约 6 秒/帧。
- `manifest.json` 中 `phase_visual`：prep 6、combat 8、augment_cards 2、augment_tooltip_or_aftermath 3、carousel 19、transition_black 1、unlabeled 197。
- 标注器阶段输出：prep 6、`prep_or_combat` 194、combat 8、augment_cards 2、`augment_driver` 3、carousel 19、augment_tooltip_or_aftermath 3、transition_black 1。
- `phase_source`：
  - `manifest_phase_visual+driver_log_aligned`：39 帧；
  - `manifest_phase_event+driver_log_aligned`：3 帧；
  - `manifest_driver_coarse+driver_log_aligned`：194 帧。
- 阶段策略：人工 `phase_visual` 优先；缺失时使用 manifest 粗阶段/事件和日志证据。`prep_or_combat` 不凭“商店是否打开”强行细分。

HUD/OCR 覆盖：

| 字段 | 非空帧数（共236） |
|---|---:|
| stage | 236 |
| gold | 233 |
| hp | 183 |
| lv | 181 |
| xp_cur | 192 |
| xp_max | 211 |

商店：187 帧识别为打开；共 1,180 个商店槽位，标注器原始接受名称 **836** 个；其余 344 个为未接受/空槽。新英雄数据集构建器还会拒绝低分、非法中文名称和重复裁剪字节；最终入库 OCR 裁剪 **706** 张。

### 1.2 几何框与槽位特征

每帧按 `layout.load_layout()` 自动缩放生成：

| 槽位类型 | 每帧数 | 236 帧合计 |
|---|---:|---:|
| 棋盘 board | 28 | **6,608** |
| 备战 bench | 9 | **2,124** |
| 装备 item | 10 | **2,360** |
| 商店 shop | 5 | **1,180** |
| 合计框 | 52 | **12,272** |

其中棋盘+备战共 **8,732** 个槽位生成 9 维占用特征，写入 `occupancy_features.jsonl`。

框合法性程序检查：**12,272/12,272 均在图像范围内，0 个越界或非法宽高**。这只证明坐标裁剪合法，不证明语义吸附正确。

### 1.3 既有 DSH 只读盘点（沿用上一轮，未在本轮重新扫描）

`data/p2_inventory.json`（生成于 2027-01-02 07:04，只读哈希盘点）：

| 目录 | 文件/图片 | 内容 MD5 唯一图片 | 30 秒 mtime 桶 | 备注 |
|---|---:|---:|---:|---|
| `D:\DSH\tftbot\shots` | 3,304 文件 / 3,302 图片 | 3,240 | 1,951 | 另有 2 个非图片；重复图片组 29、多余重复文件 62 |
| `D:\DSH\tftbot\_vid2` | 334 文件 / 280 图片 | 275 | 41 | 54 个 `.py` 等非图片 |
| `D:\DSH\tftbot\_arch_probe` | 169 文件 / 132 图片 | 131 | 62 | 其中 `live_*.png` 约 108 张；另有脚本/日志 |
| `D:\DSH\tftbot\_p2` | 2,893 文件 / 2,828 图片 | 2,733 | 39 | 含裁剪、装备、模型、评测等；重复组 80、多余文件 95 |
| `_p2/crops` | 2,352 文件 / 2,351 图片 | 2,351 | 2 | board 1,009、bench 1,342；meta 覆盖 298 个源帧 |
| `_p2/labeled` | 26 图片 | 26 | 21 | 5 个英雄名的人工买入/备战标签 |

Phase1 人工 GT：`data/gt_phase1.json` 覆盖 **124 帧**、620 个商店槽记录、49 个商店英雄名；装备人工命名覆盖 **245 个槽位、68 帧、53 个装备状态**，另有 56 帧为未命名 alt 调色板装备。

**口径提醒：**

- “文件数”“图片数”“MD5 唯一数”“时间桶数”不是同一指标；时间桶按文件 mtime 近似，不等于游戏阶段或对局时间。
- 旧 `_p2/crops` 的 2,351 张是**裁剪切片**，不是 2,351 个独立完整对局画面；棋盘/备战槽计数也不等于独立英雄样本数，因为同一帧会产生多个槽、同一英雄跨帧重复。
- 本轮新采集的 236 个完整帧与旧盘未做跨目录内容哈希去重，不能把 `3,240+236` 直接称为全局唯一画面数；只能分别报告。
- 可用于英雄分类的**人工/弱标签裁剪总量为 1,238 张，低于 1,500**；其中真正的棋盘/备战英雄人工标签仍只有 **26 张**。未使用任何合成图冒充真实标签；合成仅可用于脚本自测。

---

## 2. A 项：逐帧结构标注

### 2.1 产物

目录：`data/p2_live_20270102/`

- `frames_index.jsonl`：236 行；帧号、时间、SHA1、文件、HUD、阶段等。
- `annotations.jsonl`：236 行；每帧商店 OCR、棋盘/备战/装备/商店框、占用规则特征、阶段来源和驱动日志弱对齐字段。
- `occupancy_features.jsonl`：8,732 行；9 维特征。
- `annotations_ml.jsonl`：236 行；加入弱监督对齐、模型概率、阈值和标签来源。
- `occupancy_predictions.jsonl`：逐槽预测结果。
- `annotation_summary.json`：汇总。

QA：`runs/p2_live_20270102/qa/`

- 12 张标框图：`qa_n000.jpg`、`qa_n018.jpg`、`qa_n036.jpg`、`qa_n049.jpg`、`qa_n095.jpg`、`qa_n132.jpg`、`qa_n150.jpg`、`qa_n176.jpg`、`qa_n202.jpg`、`qa_n225.jpg`、`qa_n232.jpg`、`qa_n235.jpg`。
- 英雄数据集拼图：
  - `qa/hero_train_mosaic.jpg`：97 个训练格；
  - `qa/hero_val_mosaic.jpg`：80 个验证格。

### 2.2 人工/规则抽查

`runs/p2_live_20270102/geometry_manual_review.json` 记录了代理实际打开的 2 张代表图：

- `n=18`（prep）：9 个备战框、5 个商店框目视可接受，记为 **14/14**；28 个静态棋盘格心/框形成正确网格。空地形纹理较强，初始规则存在误报，因此不把初始规则作为最终占用指标。
- `n=232`（combat）：备战 9 框、商店 5 框目视可接受，记为 **14/14**；棋盘静态网格视觉连贯，但战斗中单位移动且特效重叠，固定格框不能稳定代表移动后的单位位置。

因此可如实报告：

- 程序检查：**12,272/12,272 框未越界**；
- 人工目视：仅 **2 帧**，其中备战+商店 **28/28 个框**可接受；
- **未完成 236 帧逐格 IoU、中心距离或吸附命中率人工统计**，不能写“抽查命中率 99%”之类未经验证的数字。
- 旧数据曾有几何代理：备战 1,342 个中心距格心约 4 px；棋盘 1,009 个最近格心距离中 ≤24 px 占 50.25%、≤32 px 占 92.37%、≤48 px 占 99.80%。这不是真实 `(r,c)` 吸附标签或 IoU 准确率，不能替代本轮回放人工核对。

---

## 3. B 项：英雄标签扩充

### 3.1 分层清单

构建器：`tools/build_live_hero_dataset.py`。

输出目录：`data/p2_live_20270102/hero_dataset/`

| 文件 | 行数/说明 |
|---|---:|
| `hero_manifest.jsonl` | **1,238** 个去重后的裁剪样本；含路径、标签、游戏、阶段、时间、源帧、内容哈希、标签层级和视觉域 |
| `labels_manual.jsonl` | **532**：`label_kind=manual` |
| `labels_weak.jsonl` | **706**：`label_kind=weak`，本轮商店 OCR |
| `labels_pseudo.jsonl` | **0**：未生成可信伪标签，文件故意为空 |
| `labels_frame_presence_weak.jsonl` | **89 条原始帧级名字，其中 74 个有效英雄名、覆盖 39 帧**；不绑定格子，`usable_as_crop_label=false` |
| `hero_dataset_summary.json` | 类别、来源、域、拒绝/去重统计 |

人工层进一步拆为：

| 人工来源 | 数量 | 视觉域 | 说明 |
|---|---:|---|---|
| Phase1 人工核对商店 GT | **506** | shop | 原始旧商店清单 580 条，按裁剪字节 SHA1 去重 74 条；`human_verified=true` |
| 买入/备战文件名人工标签 | **26** | bench_or_buy | 内瑟斯 7、莉莉娅 8、奎桑提 5、凯南 3、贾克斯 3 |
| 合计 | **532** | shop 1,212 / bench_or_buy 26 | 商店 GT 与买入域不能混称为同一视觉分布 |

弱标签：

- 本轮实盘 OCR 商店裁剪 **706** 张、**46 个类**，来自 187 个商店打开帧；OCR 分数中位数约 **0.715**。该分数是 OCR/词典接受分数，不是人工准确率。
- 帧级 `board/roster` 弱名：原始 89 条，排除“假人”等非英雄后 **74 条、39 帧**。驱动日志存在 `board`、`roster`、`occ`、`placed` 等字段，但没有稳定的“成功购买→最终棋盘/备战槽位→英雄名”同记录绑定；`placed` 只有坐标列表，购买失败/满席/弃权记录也不能当作成功落格标签。因此这些帧级名字只用于 presence 分析，**未分配给任何棋盘或备战裁剪**。
- 伪标签为 0：没有可验证的跨帧聚类、购买落格或人工确认模板；没有用模型预测自我循环伪造人工标签。

类别规模：

- 总类别数：**52**。
- 人工层覆盖 **47** 类，OCR 弱层覆盖 **46** 类；两类并集 52。
- 样本最多的类：塔里克 65、伊莉丝 55、纳尔 53、吉格斯 47、布隆 45、奇亚娜 45、佐伊 44、凯隐 39、阿木木 39、凯南 37。
- 长尾仍明显；例如斯维因、艾克、蕾欧娜、佛耶戈、格雷福斯、洛克、盖伦等只有 1–2 个总样本。

**英雄标签扩充结论：**

- 若把商店人工 GT、OCR 弱标和买入标签合并计为“可用裁剪标签”，从原 `unit_manual=26` 扩到 **1,238**；
- 但严格按“棋盘/备战英雄逐格标签”口径，仍只有 **26** 张，且其中验证集仅 6 张；新增的 1,212 张属于商店卡视觉域，不能冒充棋盘/备战识别训练结果。

---

## 4. 分组切分、泄漏检查与 QA

切分工具：`tools/dataset_split.py`；输出：`runs/p2_live_20270102/hero_split/`。

分组键：`game_id + stage + 30 秒时间桶`，seed=7，val_frac=0.2。

| 指标 | 数值 |
|---|---:|
| 总样本 | 1,238 |
| 总分组 | 142 |
| 训练/验证文件 | **966 / 272** |
| 训练/验证组 | **114 / 28** |
| 同时出现在 train/val 的组 | **0** |
| 切分前内容 SHA1 重复 | 0（1,238 个唯一裁剪字节） |

旧商店 580 条中有 74 条字节重复，新 OCR 836 个接受记录中有 130 条在最终裁剪集合中重复或被非法名/哈希去重排除；合计去重 204 条。

验证集原始有 44 个类，训练集有 50 个类。`永恩`（val 3）、`约里克`（val 2）在训练集无样本；训练脚本的可训练交集评测目录保留 **267 张、42 个类**。原始 `val/` 仍保留 272 张和这两个未见类，未被删除。

局限：

- 精确字节哈希只能去除完全相同裁剪；相邻帧的同卡、同英雄近重复图仍可能存在。它们主要由 30 秒时间组约束，但若跨 30 秒且像素高度相似，仍可能有视觉相关性。
- 本轮没有做感知哈希（pHash/dHash）或跨帧特征聚类去重；这是后续防泄漏增强项。
- 旧游戏对局按 `game_id` 分组，新实盘为 `live_20270102`；不同对局不会因同一英雄类别而被视为同一时间组。

QA 拼图：

- `runs/p2_live_20270102/qa/hero_train_mosaic.jpg`（97 格）
- `runs/p2_live_20270102/qa/hero_val_mosaic.jpg`（80 格）

代理打开训练拼图做了目视抽查：商店头像、名称与目录标签在抽样格中基本一致；这不是全量 OCR 准确率审计。

---

## 5. C 项：CPU 训练与评测

### 5.1 备战席占用分类（唯一有独立弱监督指标的格子模型）

脚本：`tools/train_live_occupancy.py`。

标签对齐规则：

- 仅使用驱动日志中包含整数 `occ` 槽位索引集合、且 `occ_bench` 数量与索引数一致的事件；
- 正样本：被列在 `occ` 中的备战槽；
- 负样本：同一对齐帧中未被列出的其余备战槽；
- 只有数量、没有具体槽位时，不猜测具体空槽；
- 30 秒帧组切分，阈值只在 train 上按 F1 选择。

数据规模：

- 有明确槽位集合的备战格：**315**；正 131、负 184。
- train：234 格、26 帧、15 组；正 87、负 147。
- val：81 格、9 帧、4 组；正 44、负 37。
- train/val 同组泄漏：**0**。

模型：9 维标准化特征（均值、标准差、饱和度均值/中位数、边缘密度、颜色距离均值/P90、暗/亮像素比例）+ 类别加权逻辑回归。阈值 **0.525**。

验证集指标：

| 模型 | Accuracy | Precision | Recall | F1 | 混淆矩阵 |
|---|---:|---:|---:|---:|---|
| 逻辑回归（train 选阈） | **0.9259** | **1.0000** | **0.8636** | **0.9268** | TP 38 / FP 0 / FN 6 / TN 37 |
| 初始规则基线 | 0.6173 | 0.5867 | 1.0000 | 0.7395 | TP 44 / FP 31 / FN 0 / TN 6 |

训练集：accuracy 0.8974、precision/recall/F1 均为 0.8621；混淆 TP75/FP12/FN12/TN135。

全量预测：

- 棋盘预测占用 **2,110** 格；
- 备战预测占用 **670** 格。

**棋盘数字不能作为准确率**：本轮没有棋盘逐格人工标签，也没有可信的驱动 `(r,c)` 占用集合；战斗中单位移动还会使固定格框语义进一步漂移。模型对棋盘是跨视觉域迁移预测，只能用于生成候选/人工复核。

产物：

- `runs/p2_live_20270102/occupancy_metrics.json`
- `runs/p2_live_20270102/occupancy_model.json`
- `runs/p2_live_20270102/occupancy_predictions.jsonl`
- `data/p2_live_20270102/annotations_ml.jsonl`

### 5.2 英雄分类器

训练脚本：`tools/train_p2_cls.py`（本轮增加 top3 输出）。

命令实际使用：

```powershell
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\train_p2_cls.py `
  --split-dir runs\p2_live_20270102\hero_split `
  --name live_hero_cpu_e2 --epochs 2 --imgsz 64 --batch 8
```

训练强制 CPU；未抢占 GPU 上约 15.4 GB 的 35B/4B 服务显存。产物：

- 权重：`runs/p2_train/live_hero_cpu_e2/weights/best.pt`、`last.pt`
- 指标：`runs/p2_train/live_hero_cpu_e2/eval_metrics.json`
- 预测：`predictions.csv`、`score_rows.jsonl`
- 日志：`runs/p2_live_hero_train.log`

交集验证集 **267** 张、42 个类：

| 指标 | 数值 |
|---|---:|
| Top-1 accuracy | **0.2285**（61/267） |
| Top-3 accuracy | **0.3745**（100/267） |
| Macro top1（42 个有验证样本的类） | **0.1161** |
| Top1 为 0 的类数 | 33/42 |
| 平均预测置信度 | 0.1416 |
| 10 桶 ECE | **0.1246** |

分层结果由 `tools/summarize_live_hero_eval.py` 生成到 `runs/p2_live_20270102/hero_tier_metrics.json`：

| 层/域 | n | top1 | top3 | 平均 conf | ECE10 |
|---|---:|---:|---:|---:|---:|
| 全部交集验证集 | 267 | 0.2285 | 0.3745 | 0.1416 | 0.1246 |
| `manual`（旧商店 GT + 买入标签） | 75 | 0.2000 | 0.4000 | 0.1368 | 0.0760 |
| `weak`（OCR 商店） | 192 | 0.2396 | 0.3646 | 0.1435 | 0.1528 |
| 旧商店人工 GT | 69 | 0.2174 | 0.4348 | 0.1378 | 0.0934 |
| 买入/备战人工标签 | 6 | **0.0000** | **0.0000** | 0.1246 | 0.1246 |
| 商店视觉域 | 261 | 0.2337 | 0.3831 | 0.1420 | 0.1294 |
| 备战/买入视觉域 | 6 | 0.0000 | 0.0000 | 0.1246 | 0.1246 |

常见类相对较好，例如伊莉丝 6/6、塔里克 17/17、纳尔 16/18、妮蔻 11/14、奥拉夫 4/10；但这是 2 epoch、64 px、类别极不平衡且包含噪声弱标的 CPU 小模型，不能外推为生产英雄识别率。买入/备战域仅 6 个验证样本且全部错误，只能说明当前样本量与域差异下模型不具备该域泛化能力，不能据此声称“真实备战英雄识别准确率为 0”的总体结论。

### 5.3 双门限与体系指标

使用 `tools/calibrate_thresholds.py` 对英雄验证分数执行真实分数模式：

```powershell
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\calibrate_thresholds.py `
  --scores runs\p2_train\live_hero_cpu_e2\score_rows.jsonl `
  --real --min-core-samples 100 `
  --out runs\p2_live_20270102\hero_threshold_calibration.json `
  --curve-csv runs\p2_live_20270102\hero_threshold_curve.csv
```

输出：`runs/p2_live_20270102/hero_threshold_calibration.json`。

- 核心名使用 `state_tracker.DEFAULT_CORE_NAMES = {贾克斯, 内瑟斯, 萨勒芬妮}`。
- 267 行中核心真值仅 **5** 条，未达到 `min_core_samples=100`。
- 搜索网格在 `tau_conf∈[0.80,0.92]`、`tau_margin∈[0.25,0.50]` 内均无接受样本；推荐折中为 `(0.80,0.25)`，但接受率 0、严格体系召回 0。
- 脚本明确输出 `calibrated=false`；`feasible=true` 仅表示误判率约束下没有误报，不代表阈值可用，因为召回和样本量均不达标。
- 旧 Phase1 商店阈值标定也只有 2 条体系真值，结果同样不可用于生产。

因此本轮**不能报告**：

- 非体系误判率 `<1%` 的有效体系口径结论；
- 体系召回 `≥92%`；
- 英雄分类器已概率校准或已完成 `(conf, margin)` 生产标定。

占用模型的 0.525 阈值是 train F1 阈值，不是 Platt/Isotonic 概率校准；其 logistic 概率也应视为排序分数。

### 5.4 检测/mAP 与吸附门禁

- 本轮没有新增可用于 YOLO 检测训练的真实 bbox 标签；旧检测检查在无框标签时退出码 2，因此没有有意义的 mAP50 数字。
- 格位吸附没有逐格人工真值或成功落格坐标闭环；只有框越界检查、2 帧目视和旧几何距离代理。**不能宣称吸附准确率 ≥99%。**
- 体系召回、非体系误判率的缺失原因是：缺少足够体系标注、独立真实测试集、稳定的购买→落格→英雄名绑定，以及当前模型置信度/召回不足。

---

## 6. 复跑命令

在包根 `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent` 下，解释器为 `D:\DSH\tmp\p2venv\Scripts\python.exe`。

```powershell
# 1) 236 帧结构标注（增量写 JSONL；默认读取 live_collect_20270102）
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\annotate_live_frames.py

# 2) 备战占用弱标签训练与逐格预测
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\train_live_occupancy.py

# 3) 构建分层英雄裁剪集（--copy-new-crops 会从原帧导出商店卡）
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\build_live_hero_dataset.py --copy-new-crops

# 4) 30 秒时间组切分
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\dataset_split.py `
  --src data\p2_live_20270102\hero_dataset\hero_manifest.jsonl `
  --out runs\p2_live_20270102\hero_split `
  --copy --val-frac 0.2 --seed 7

# 5) CPU 英雄分类训练
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\train_p2_cls.py `
  --split-dir runs\p2_live_20270102\hero_split `
  --name live_hero_cpu_e2 --epochs 2 --imgsz 64 --batch 8

# 6) 分层指标和阈值标定
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\summarize_live_hero_eval.py `
  --predictions runs\p2_train\live_hero_cpu_e2\predictions.csv `
  --manifest data\p2_live_20270102\hero_dataset\hero_manifest.jsonl `
  --split-stats runs\p2_live_20270102\hero_split\stats.json `
  --out runs\p2_live_20270102\hero_tier_metrics.json

& D:\DSH\tmp\p2venv\Scripts\python.exe tools\calibrate_thresholds.py `
  --scores runs\p2_train\live_hero_cpu_e2\score_rows.jsonl `
  --real --min-core-samples 100 `
  --out runs\p2_live_20270102\hero_threshold_calibration.json `
  --curve-csv runs\p2_live_20270102\hero_threshold_curve.csv

# 7) 英雄 QA 拼图
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\dataset_qa.py `
  --src runs\p2_live_20270102\hero_split\train `
  --out runs\p2_live_20270102\qa\hero_train_mosaic.jpg `
  --max-per-class 2 --max-total 104 --cols 8

# 8) 测试
& D:\DSH\tmp\p2venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

日志：

- `runs/p2_annotate_live.log`
- `runs/p2_live_occupancy_train.log`
- `runs/p2_live_hero_split.log`
- `runs/p2_live_hero_train.log`
- `runs/p2_live_hero_eval.log`（汇总命令输出另存于 `hero_tier_metrics.json`）
- `runs/p2_live_unittest.log`

---

## 7. 新增/修改文件

### 新增源码与测试

- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tools\annotate_live_frames.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tools\train_live_occupancy.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tools\build_live_hero_dataset.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tools\summarize_live_hero_eval.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tests\test_p2_live_annotate.py`

### 修改源码

- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tools\train_p2_cls.py`
  - 评测增加 `top3`、`top3_correct`、CSV 字段和指标输出；未改训练数据格式。

### 主要数据/运行产物

- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\data\p2_live_20270102\frames_index.jsonl`
- `...\annotations.jsonl`
- `...\occupancy_features.jsonl`
- `...\annotations_ml.jsonl`
- `...\annotation_summary.json`
- `...\hero_dataset\hero_manifest.jsonl`
- `...\hero_dataset\hero_dataset_summary.json`
- `...\hero_dataset\labels_manual.jsonl`
- `...\hero_dataset\labels_weak.jsonl`
- `...\hero_dataset\labels_pseudo.jsonl`
- `...\hero_dataset\labels_frame_presence_weak.jsonl`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\runs\p2_live_20270102\occupancy_metrics.json`
- `...\occupancy_model.json`
- `...\occupancy_predictions.jsonl`
- `...\hero_split\stats.json`
- `...\hero_tier_metrics.json`
- `...\hero_threshold_calibration.json`
- `...\hero_threshold_curve.csv`
- `...\geometry_manual_review.json`
- `...\qa\*.jpg`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\runs\p2_train\live_hero_cpu_e2\eval_metrics.json`
- `...\predictions.csv`
- `...\score_rows.jsonl`
- `...\weights\best.pt`、`last.pt`

### 未修改/未触碰

- 未修改 `D:\DSH\tftbot` 下任何文件；未启动驱动、看门狗、鼠标键盘、Lively/basalt 服务或 cron。
- 未修改 `policy.py`、`tests/test_policy.py`、`layout.py`、`ocr_reader.py`、`items.py`、根 `manifest.json`、`CHANGELOG.md`、`data/alt_skin_manifest.json`。
- 结算页 `settlement_manual_20270102.png` 未作为训练标签；它只适合后续名次/结算/OCR 任务。

---

## 8. 未达标、阻塞与下一步

1. **棋盘逐格占用与英雄坐标标签缺失。** 当前只有备战槽驱动弱监督；棋盘模型输出不能报告准确率。需要：
   - 对代表性战斗/备战帧做逐格人工占用 CSV；或
   - 建立“购买成功事件→实际落格槽位/英雄名”的稳定日志关联，并排除满席、失败、卖出、替换、费卡/特效干扰。
2. **棋盘/备战英雄分类域不足。** 买入/备战人工验证仅 6 张且 top1/top3 均为 0；商店 OCR 与实际棋盘视觉域不同。需要按源帧分组补采买入瞬间、备战席、上场动画和战斗单位裁剪。
3. **体系样本不足，双门限未标定。** 真实核心验证样本仅 5 条，阈值网格无高置信接受；`calibrated=false`。需要至少每类/总体达到可统计样本量，并在独立对局/时间段验证。
4. **类别长尾与近重复。** 52 类中大量类只有个位数样本；精确哈希去重不足以防跨帧相似图。下一步应加感知哈希/特征聚类、按对局和时间桶双重约束，并评估类别加权、数据增强和更大的 CPU 友好模型。
5. **格位吸附/mAP 门禁未验证。** 无检测 bbox 真值、无逐格中心/IoU 人工矩阵；不能宣称 mAP50≥0.95、吸附≥99%、误判<1%、体系召回≥92%。
6. **耗时口径。** 本轮接续段可核验文件时间约为 08:03–08:17（约 14 分钟）；A 项首次全量 OCR 运行的精确墙钟时间未单独保留。

## 9. 最终测试

```text
Ran 59 tests in 0.085s
OK
```

其中本轮新增 `tests/test_p2_live_annotate.py` 8 个测试覆盖：坐标裁剪/缩放、占用特征分离、阶段优先级、30 秒帧组不跨 split、占用指标、英雄标签校验与去重。全量 discover 未受其他并行测试文件阻塞。
