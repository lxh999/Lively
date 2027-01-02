# 页面阶段分类器评测报告

生成时间：2027-01-02T08:33:31+08:00

## 1. 接口与复跑

分类器入口为 `page_classifier.PageClassifier`：

```python
from page_classifier import PageClassifier

clf = PageClassifier()
result = clf.classify("data/live_collect_20270102/frames/f_000.jpg")
print(result["page_type"], result["confidence"])
print(result["scores"])
for signal in result["signals"]:
    print(signal["name"], signal["hit"], signal["value"], signal["detail"])
```

需要 OCR 文本信号时，先抽取并缓存：

```python
ocr = clf.extract_ocr(image_bgr)
result = clf.classify(image_bgr, ocr=ocr)
```

全量离线评测（默认只对有标帧和低置信/关键类别帧 OCR；OCR 缓存位于输出目录）：

```powershell
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\eval_page_classifier.py --ocr auto
```

强制全部 237 张图都做 OCR：

```powershell
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\eval_page_classifier.py --ocr all
```

只跑几何特征、不加载 OCR：

```powershell
& D:\DSH\tmp\p2venv\Scripts\python.exe tools\eval_page_classifier.py --ocr off
```

单测：

```powershell
& D:\DSH\tmp\p2venv\Scripts\python.exe -m unittest tests.test_page_classifier -v
```

本次实际运行结果：新增 `tests/test_page_classifier.py` 的 **10** 个测试全部通过（约 22.4 秒）；完整 `discover` 共 **69** 个测试全部通过（约 15.3 秒）。其中除新增文件外的 5 个既有测试模块为 **59** 个测试、全部通过。任务背景写的“既有 51 个”与当前工作树实际收集数不一致；本次未修改任何既有测试文件，以实际命令结果为准。

## 2. 信号设计

所有 ROI 与阈值均追加在 `config/layout_pc.yaml` 的 `page_classifier` 段，未修改旧 key。

- **settlement**：右下蓝色“再玩一次”按钮连通域、横向名次条目带、按 54–68 逻辑像素行距搜索到的 8 行周期网格、左侧彩色名次徽章/横向边缘、顶部“第 X 名”和按钮 OCR。结算判定要求按钮与名次结构同时成立，避免把普通战斗界面的暗色棋盘误判为结算。
- **loading**：中央 ROI 暗色比例、平均亮度和整帧低亮度；转场时边缘 HUD 仍可能可见，因此不要求全黑。
- **augment**：三张卡面的紫色 HSV 占比、暗色卡底占比和卡面数量；OCR 补充“选择一个”和已知海克斯名称。`augment_tooltip_or_aftermath` 是海克斯事件后的提示/余波，不是三选一面板，主指标将其归入 augment 事件族，同时单独给严格屏幕状态口径。
- **carousel**：选秀舞台紫色霓虹、暖色光束、底部居中空心青色按钮、蓝色光环/光球；OCR“选秀”仅作加分。
- **combat**：细长红色敌方血条、顶部“战斗环节”OCR、青色伤害数字连通域；底部商店/出售面板只作弱加分。
- **prep**：商店名称小笔画连通域或商店 ROI 中文 OCR、出售面板的深色底+文字/OCR、蓝色棋盘/六边形格线、绿色友方血条和顶部 HUD。战斗中也可能保留商店或出售面板，因此战斗与备战使用互斥阈值和优先级。
- **unknown**：没有足够的阶段覆盖层或运营 UI 证据时输出；有明确游戏 HUD 但证据较弱时给低置信 `prep`，避免正常备战动画被过度拒识。

每个信号均输出 `name/hit/weight/value/score/detail`，完整逐帧结果见 `runs/page_cls_live_20270102/predictions.jsonl`。

## 3. 真实评测结果

- 实盘帧：**236**；结算样本：**1**。
- manifest 非 `unlabeled` 帧：**39**；加结算样本后有标评测样本：**40**。
- `unlabeled` 帧：**197**，不参与准确率，仅报告预测分布：`{'combat': 56, 'prep': 141}`。
- 主口径准确率：**0.8250**（33/40）。
- 严格屏幕状态口径（排除 3 个 aftermath 事件标签）：**0.8919**（33/37）。
- 结算页：**1/1** 命中；236 张实盘帧中 settlement 误报：**0**，误报 n=`[]`。

### 3.1 主口径每类 P/R/F1

| 类别 | support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `settlement` | 1 | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| `prep` | 6 | 5 | 6 | 1 | 0.455 | 0.833 | 0.588 |
| `combat` | 8 | 6 | 1 | 2 | 0.857 | 0.750 | 0.800 |
| `augment` | 5 | 2 | 0 | 3 | 1.000 | 0.400 | 0.571 |
| `carousel` | 19 | 18 | 0 | 1 | 1.000 | 0.947 | 0.973 |
| `loading` | 1 | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| `unknown` | 0 | 0 | 0 | 0 | — | — | — |

### 3.2 主口径混淆矩阵

| 真实\预测 | settlement | prep | combat | augment | carousel | loading | unknown | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **settlement** | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| **prep** | 0 | 5 | 1 | 0 | 0 | 0 | 0 | 6 |
| **combat** | 0 | 2 | 6 | 0 | 0 | 0 | 0 | 8 |
| **augment** | 0 | 3 | 0 | 2 | 0 | 0 | 0 | 5 |
| **carousel** | 0 | 1 | 0 | 0 | 18 | 0 | 0 | 19 |
| **loading** | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| **unknown** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **预测合计** | 1 | 11 | 7 | 2 | 18 | 1 | 0 | 40 |

### 3.3 误判明细

| n | 原始标签 | 预测 | 置信度 | 主要命中信号 |
|---:|---|---|---:|---|
| 49 | `combat` | `prep` | 0.706 | open_shop_name_glyphs_or_ocr; friendly_green_health_bars; in_game_hud_context; shop_or_bottom_ui_during_fight |
| 58 | `carousel` | `prep` | 0.706 | open_shop_name_glyphs_or_ocr; friendly_green_health_bars; in_game_hud_context; shop_or_bottom_ui_during_fight |
| 107 | `augment_tooltip_or_aftermath` | `prep` | 0.700 | open_shop_name_glyphs_or_ocr; damage_number_color_pixels; friendly_green_health_bars; in_game_hud_context |
| 132 | `combat` | `prep` | 0.700 | open_shop_name_glyphs_or_ocr; damage_number_color_pixels; friendly_green_health_bars; in_game_hud_context |
| 150 | `prep` | `combat` | 0.674 | open_shop_name_glyphs_or_ocr; enemy_red_health_bars; cyan_ring_or_orb; damage_number_color_pixels |
| 182 | `augment_tooltip_or_aftermath` | `prep` | 0.700 | open_shop_name_glyphs_or_ocr; cyan_ring_or_orb; damage_number_color_pixels; friendly_green_health_bars |
| 183 | `augment_tooltip_or_aftermath` | `prep` | 0.800 | open_shop_name_glyphs_or_ocr; blue_bench_board_hex_grid; cyan_ring_or_orb; damage_number_color_pixels |

完整 OCR 文本、全部信号和图像特征见 `predictions.jsonl`；Markdown 混淆矩阵另见 `confusion.md`。

## 4. 标签口径、失败与局限

1. **人工标签和画面状态存在边界不一致。** 例如 `n=58` 的画面已是商店打开的备战/运营界面，但人工 `phase_visual` 归为 carousel 区间末端；`n=150` 有战斗血条/伤害表现但标签为 prep；`n=49/132` 的战斗横幅已消失且红色血条/伤害数字证据不足，被分为 prep。`n=0` 的棋盘仍有交战表现，但人工标签为 prep，分类器因缺少强战斗横幅/红色血条而给低置信 prep。报告保留这些差异，不通过写死帧号或读取 manifest 标签来“修复”预测。
2. **`augment_tooltip_or_aftermath` 共 3 帧（n=107/182/183）不是海克斯三选一面板。** 主口径按“海克斯事件族”归入 augment，因此若分类器按当前屏幕的商店/战斗 UI 判为 prep/combat，会在主指标中算误判；严格屏幕状态口径将它们排除，并在原始标签矩阵中保留。
3. **结算样本仅 1 张。** 本样本实际命中的独立信号包括：右下按钮蓝色连通域（蓝色占比 0.4805、逻辑面积约 6093）、8 行周期名次网格（行距约 58 逻辑像素、平均暗行分数 0.786）、16 个横向边缘峰，以及 OCR“再玩一次”。顶部“第六名”在当前小 ROI 上未被 RapidOCR 识别，因此它不是本次结算判定的必要条件；236 张实盘帧零 settlement 误报，但仍需更多结算页（不同名次、分辨率、皮肤/主题）验证阈值泛化。
4. **OCR 不是所有帧都必要。** 几何特征可覆盖黑屏、海克斯卡面、选秀霓虹、结算按钮/列表等强结构；`--ocr auto` 对有标帧和低置信/关键类别帧运行 OCR，缓存于 `ocr_cache.json`。本次最终指标使用 `--ocr all`，共缓存 **237** 帧 OCR 结果；全量 OCR 会明显增加 CPU 耗时。
5. **未使用旧驱动、鼠标键盘、GPU 服务、网络或定时任务；未修改 `D:\DSH\tftbot`。** 评测只读采集数据；评测数据产物写入 `runs/page_cls_live_20270102/`，源码/测试/配置/报告仅按任务授权修改。
6. **任务文字中的“42 个代表帧”与当前 manifest 计数不一致。** 实际 `phase_visual` 非 unlabeled 为 39 帧；加结算图为 40。另有 3 张 `driver_shots/aug_*.png` 海克斯截图，可用 `--include-driver-shots` 单独评测，不计入上述 236 帧主口径。

## 5. 复跑产物

- `runs/page_cls_live_20270102/predictions.jsonl`：逐帧预测、分数、信号、特征和 OCR 摘要。
- `runs/page_cls_live_20270102/predictions.csv`：人工核对用扁平表。
- `runs/page_cls_live_20270102/metrics.json`：准确率、P/R/F1、混淆矩阵、误判和 unlabeled 分布。
- `runs/page_cls_live_20270102/confusion.md`：混淆矩阵与误判表。
- `runs/page_cls_live_20270102/ocr_cache.json`：OCR 缓存。
- `runs/page_cls_live_20270102/prediction_sheet.jpg`：可选示例拼图。
