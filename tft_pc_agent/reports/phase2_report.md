# Phase 2 交付报告（Agent B：视觉封装 + uid 账本 + 动作回执 + 离线回放测试）

生成时间：2027-01-02 05:50（Asia/Shanghai）。
范围：仅 Agent B 归属文件；未修改 `layout.py`、`config/layout_pc.yaml`、`ocr_reader.py`、`items.py`、`policy.py`、`main.py`、`core/fast_loop.py`，未修改任何 `D:\DSH` 文件。

---

## 1. 新增/改动文件绝对路径

### 源码（`tft_pc_agent/`）

- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\state_tracker.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\executor.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\vision_yolo.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\vision_cls.py`

### 数据/标定工具（`tools/`）

- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tools\dataset_split.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tools\dataset_qa.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tools\calibrate_thresholds.py`

### 测试（`tests/`）

- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tests\test_state_tracker.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tests\test_executor.py`

### 本地产物/日志（`runs/`，均为运行产物，可删）

- `runs\unittest_phase2.log`：最终一次全量 unittest 输出（`Ran 32 tests ... OK`）。
- `runs\_selftest_tools.py`：工具链与视觉封装一次性离线自测脚本。
- `runs\tool_ds\`、`runs\tool_split\`：合成数据与分组切分清单。
- `runs\qa_synthetic.png`：QA 拼图样例（14 tiles）。
- `runs\cal_synthetic.json` / `cal_synthetic.csv`：**合成数据**标定流程输出（`calibrated=false`）。
- `runs\cal_csv.json` / `cal_csv.csv`：CSV 宽表模式冒烟输出。
- 各测试的临时 checkpoint 目录在 `runs\state_*`、`runs\exec_*`，用例结束自动清理（`tearDown` rmtree）。

---

## 2. 测试命令与真实结果数字

解释器固定为 `D:\DSH\tmp\p2venv\Scripts\python.exe`（Python 3.13.14；onnxruntime 1.32.0、OpenCV 5.1.0、NumPy 2.6.0）。

### 2.1 全量 unittest（从包根目录）

```powershell
cd D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent
D:\DSH\tmp\p2venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

结果：

```text
................................
Ran 32 tests in 0.050s
OK
```

分模块：

```text
tests.test_state_tracker : Ran 16 tests ... OK
tests.test_executor      : Ran 16 tests ... OK
```

测试全部在内存 + `runs\` 临时目录进行；未启动驱动、未写板端 FIFO、未访问网络/服务、未开定时任务。

### 2.2 覆盖的必测场景（逐条）

`test_state_tracker.py`（16）：

1. 买入预测 uid 落位、金币/商店证据确认并写入 `added_units`；
2. 买入超时（`max_attempts=1`）回滚，`failed` 含 aid、主账本无该 uid；
3. 满席/幽灵槽：视觉空槽 + 账本有记录 → `removed_slots` 清账，`clean_plan` 不产生任何卖牌动作；
4. 拖拽确认（源空+目标有）与 `moved` 记录；
5. 拖拽首次超时进入 `retrying`、第二次终态 `failed` 且格位不变；
6. 同名双单位靠 uid 区分：唯一同名移动候选只更新对应 uid，另一 uid 不动；
7. 分类低置信时拖拽仍按预测 uid 确认（uid+unknown 占位不硬猜）；
8. 三合一合并升星（显式 `register_merge` 与 merge 意图回执两条路径）；
9. 3★ 禁卖、核心名禁卖、unknown/低置信禁卖、2★ 非核心默认不放行；
10. 不需要腾位时不产生真实卖出；死亡残影只产生 `memory_only=True` 无鼠标动作；
11. 超人口裁剪：只选低星非核心，3★ 即使超人口也不裁；
12. checkpoint 原子保存（无残留 `.tmp-*`）、JSON 槽位/装备往返；
13. 同 `game_id` + 视觉占用通过才恢复；跨 `game_id` 拒绝恢复（返回 0 且写 `_load_warning`）；当前帧空槽不恢复；
14. checkpoint 文件缺失返回 0；
15. 槽位字符串/列表/元组解析（`bench:8`、`r1c7`、`["board",[2,4]]` 等）；
16. 过期 epoch 的意图被拒绝（`stale_epoch`）。

`test_executor.py`（16）：

1. 买入成功（金币下降+目标锚点），仅 1 次 `Transport.send`；
2. 没钱 `no_gold`（确定性失败、不重试）；
3. 满席 `bench_full`；
4. 已被买走 `already_bought`（置灰且无金币变化/新锚点）；
5. 点击未达 `click_missed`：最多重试 1 次（共 2 次发送），第 2 次失败放弃；
6. 拖拽成功；
7. 装备消耗成功（装备格消失 / 目标装备数 +1）；
8. **满席（9 个 bench + `bench_full=True`）照样发 `orb` 并确认，无 bench_full 拦截**；
9. XP 升级确认；
10. 刷新指纹变化确认；
11. 连续失败阈值熔断（`fail_threshold=3`），熔断期 submit 不触达 Transport；冷却后半开探测成功并复位；
12. 3★ 的 sell/drag 被拦截且零发送；
13. `remover/recombinator/duplicator` 普通 equip 被拦截，`dedicated=True` 独立分支放行；
14. `memory_only` 卖出不发送任何鼠标命令；
15. `ReconcileReport.failed` 作为终态权威结果，不自动重试；
16. `ReconcileReport.confirmed` 直接确认。

### 2.3 数据工具与视觉封装冒烟（合成数据，非真实指标）

脚本：`runs\_selftest_tools.py`（可复跑）。

- `dataset_split.py`：构造 3 个 game/stage/30 秒桶（14 个文件、4 个分组），`val_frac=0.25, seed=7`。输出 `train=9/val=5` 文件、`train=3/val=1` 组，`groups_with_both_splits=0`（防泄漏校验通过）。
- `dataset_qa.py`：递归扫描 `game/stage/label` 嵌套目录，生成 `runs\qa_synthetic.png`（14 tiles）。
- `calibrate_thresholds.py`：
  - JSONL 全分数模式：240 条合成样本，网格 7×6=42 个阈值对；合成数据上推荐 `tau_conf=0.80, tau_margin=0.25`，`fp=0.00478`、严格体系召回 `0.9677`。
    **该数字仅证明脚本/网格/推荐逻辑可运行，不代表真实模型；输出明确为 `data_kind="synthetic"`、`calibrated=false`。**
  - CSV 宽表模式（2 行）冒烟通过。
- `vision_yolo.map_to_slots`：用 duck-typed 假 layout 验证 star 吸附到 `(1,1)`/bench0、`orb` 独立收集；真实 `layout.py` 冒烟（2560×1440 物理帧）：`board_cell(1,1)=(746.0,850.0)`、`bench_slot(0)=(578.0,1006.0)`、`item_slot(0)=(43.0,378.0)`，吸附 `(1,1)` 与 orb 正确。
- `vision_cls.HeroClassifier`：无权重构造默认抛清晰 `FileNotFoundError`；`allow_mock=True` 仅用于管线自测；双门限 `ok/low_conf/low_margin`、OOV 类表判定符合预期；`calibrated=False`，默认 `0.86/0.40` 仅为未标定占位。

---

## 3. Phase 2 准出门禁：真实结果状态（诚实标注“未验证”）

| 门禁（GOALS/PLAN） | 目标 | 本阶段状态 | 原因 / 阻塞 |
|---|---|---|---|
| Stage-1 val mAP50 | ≥0.95 | **未验证（无权重、无标注集、未训练）** | 本机没有端游 `star1/2/3/orb/anvil` 检测标注；`vision_yolo.py` 仅完成 letterbox/NMS/反变换/吸附与 ONNX 推理封装，未做真实训练，也未做任何 mAP 计算。 |
| 格位吸附准确率 | ≥99%（对存档帧真值） | **未验证（仅有合成几何冒烟）** | 缺少带格位真值的存档帧评测集；当前只验证最近格心贪心吸附的算法通路与真实 layout 坐标缩放。 |
| 非体系误判为体系率 | <1%（双门限后） | **未验证** | 没有按 `game_id+stage+30s` 桶隔离的全英雄 val；`calibrate_thresholds.py` 在合成数据上的 0.48% 不能作为真实结论。 |
| 体系识别召回 | ≥92% | **未验证** | 同上；且当前分类器无真实 ONNX 权重，`0.86/0.40` 是**未标定默认占位**（代码与 JSON 均标 `calibrated:false`）。 |
| StateTracker ≥200 段真实回放槽位准确率 | ≥98% | **未验证（仅 32 个确定性单测/合成帧序列）** | 缺少 200 段带人工槽位/星级真值的真实对局帧序列；单测覆盖了买入、幽灵清账、拖拽、合并、同名 uid、保护、checkpoint 等机制，但不能等价于真实回放准确率。 |
| 空槽 100% 自动清账、0 次靠卖牌清账 | 机制级已实现并通过单测；**真实帧比率未统计** | 部分验证 | 代码路径与“不产生鼠标卖牌动作”的断言通过；真实对局中遮挡/掉星/移动中途的误删风险需用回放统计与 `empty_grace_s` 标定。 |
| 满席捡球 0 拦截 | 机制级已实现并通过单测（bench_full 下 orb 正常下发/确认） | 部分验证 | 未接真实 Transport/实盘；`orb` 分支刻意不读取任何 `bench_full/occ>=9` 门。 |
| 动作回执/重试/熔断 | 机制级已实现并通过 16 个执行器单测 | 部分验证 | 未接板端 FIFO/真实鼠标；`Transport` 目前只有测试 `FakeTransport`。生产 Transport 由 Main/集成方注入，本包不实现 HID/网络 IO。 |

**不得把上表中的任何合成数字或默认阈值宣称为达标。** 报告中没有伪造 mAP、召回、误判率或回放准确率。

---

## 4. 数据现状与下一步所需数据（阻塞点）

### 4.1 只读盘点（未改动）

- `D:\DSH\tftbot\_p2\labeled\` 实际递归文件数为 **26**（子目录：贾克斯 3、凯南 3、奎桑提 5、莉莉娅 8、内瑟斯 7）。任务背景称“23 张买入标签”，与当前磁盘计数不一致（可能后续新增/含非 jpg 或多帧）；**样本量远低于** PLAN §3.3 要求的“体系 8 人每类 ≥100 张、常见非体系 30~50 张”，且类别高度集中在 5 个英雄，不足以训练全英雄分类器或标定阈值。
- 旧 `D:\DSH\tftbot\_p2\build_dataset.py`（按秒切分）与 `train_cls.py` 仅只读参考，未修改；新切分逻辑见 `tools/dataset_split.py`（`game_id+stage+30s` 桶、分组不跨 train/val、可选复制、统计与泄漏断言）。
- 旧 `_p2\icons\` 279 张为手游头像，不可作为端游装备图标；Agent A 已在 `data\item_icons\` 落地端游图标与 `s19_items.json` 等（本报告不展开，非 B 归属）。

### 4.2 解锁真实指标还需要

1. **检测数据集**：约 1,500~3,000 张端游帧（PLAN §3.3），覆盖备战/战斗/选秀/掉星闪光；标注 `star1/star2/star3/orb/anvil` 框，并保留帧的 `game_id/stage/ts`。
2. **分类数据集**：S19 全英雄约 90 类 + 背景类；体系核心每类 ≥100、常见非体系 30~50；优先用“商店 OCR 确认买入名 → 落格 uid 裁剪”的自动标签，配合人工 QA 拼图（`dataset_qa.py`）抽检。
3. **分组切分**：用 `dataset_split.py` 产出 train/val；val 必须按局/阶段/30 秒桶隔离，禁止同静止棋子跨集。
4. **阈值标定**：在真实独立 val 上运行 `calibrate_thresholds.py`（或 `--image-dir` + 真实 ONNX），输出 `calibrated:true` 的 meta（建议含 `tau_conf/tau_margin/names/calibrated`），再注入 `HeroClassifier` 与 `StateTracker`；当前默认值在标定前不得作为生产门限。
5. **200 段回放**：需要带槽位/星级/动作回执真值的连续帧序列（建议每局保存帧 + 商店 OCR + 金币/等级 + 实际动作 aid/回执），用 `StateTracker.verify_and_sync` 离线跑槽位准确率、空槽清账时延与误删率；现有 `tests/` 是机制单测，不是该验收。
6. **真实执行通道**：Main 注入实现 `Transport.send(cmd)` 的生产适配器（写驱动通道/FIFO），并在用户明确允许实盘后先做 `shadow`，再按 GOALS Phase 3 放开 orb→白名单买牌→高置信清杂。**当前未启动任何驱动/服务，也未做任何真实点击。**

### 4.3 与 Agent A / Main 的接口集成备注（不阻塞 B 单测，需联调确认）

- 开发期 `layout.py` 尚未落盘时，B 代码全部用 duck-typed 假 layout（`board_cell/bench_slot/item_slot/shop_slot/roi/logical_size`），不 import Agent A 模块。
- 联调时实测：`load_layout()` 与 `logical_size=(1280,720)`、`board_cell/bench_slot/item_slot` 在 2560×1440 物理帧上返回 2× 物理坐标，与 `vision_yolo` 缩放一致。
- 当前 Agent A 的 `shop_slot(...)` 返回的是 `ShopSlot` **对象**（有属性、无 `.keys()`），而 ARCH 契约文字描述为“含卡面与名字条 ROI 的 dict”。B 的执行器目前通过 `frame_state["shop"]`（卡名/费用/置灰/已买）与 `frame_state["gold"]` 取回执，**不直接调用 `shop_slot`**，因此不受影响；但若 Main 希望执行器按槽位取 ROI，需要 Agent A 提供 dict 或在适配层转换。该差异仅记录，未改动 Agent A 文件。
- `StateTracker` 的核心名单默认是保守开发值 `{"贾克斯","内瑟斯","萨勒芬妮"}`（构造可覆盖）；正式体系/核心/费用与合成配方应以 Main 的官方 comp 数据和 Agent A `items.py` 为准。
- `Action.epoch` 与 `StateTracker.set_epoch` 已实现过期意图拒绝；执行器侧 `set_epoch` 可由 Main 在 epoch 递增时同步。

---

## 5. 生产文件哈希与测试卫生

- 测试目录全部位于 `tft_pc_agent\runs\`（临时 checkpoint/截图/日志）与内存；没有向 `D:\DSH\tftbot\` 写入任何文件，没有运行 `driver_v3.py`、`_result_guard.py`、看门狗、cron 或任何轮询。
- 会话结束时只读哈希（SHA-256）与最后写入时间：

```text
D:\DSH\tftbot\v3_log.jsonl
  SHA256=4F46A941D154BFC9AAD0903EE3010C620C29319EDAE336F3451F329CE3ACF49B
  mtime=2027-01-02 05:02:10
D:\DSH\tftbot\driver_v3.py
  SHA256=13E3FA8AD750B44C1F5342BCC7CEBC9FC97B2A3620B1FCF473856B87F034DAA0
  mtime=2027-01-02 04:45:22
```

- 诚实限制：本会话开始时未预先留存 `v3_log.jsonl` 的哈希，因此无法提供严格意义上的“测试前后哈希相等”的起始对照；但上述 mtime（05:02:10）早于本次测试/工具命令的执行时间（约 05:2x–05:50），且本次没有任何针对该路径的写/删/追加操作。若需要严格证据，可在后续离线测试前由 Main 统一做一次前后哈希快照（B 侧测试夹具已支持把所有路径重定向到 `runs/`）。

---

## 6. 复跑方式

```powershell
cd D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent
$py="D:\DSH\tmp\p2venv\Scripts\python.exe"

# 1) 账本 + 执行器单测
& $py -m unittest discover -s tests -p "test_*.py" -v

# 2) 数据/标定/视觉冒烟（合成数据，输出到 runs/）
& $py runs\_selftest_tools.py

# 3) 真实数据就绪后的示例命令
& $py tools\dataset_split.py --src <标注目录或manifest.jsonl> `
    --out runs\ds_real --val-frac 0.2 --seed 7 --copy
& $py tools\dataset_qa.py --src <标注目录> --out runs\qa_real.png
& $py tools\calibrate_thresholds.py --scores <val_scores.jsonl> `
    --core-file <core_names.txt> --real `
    --out runs\threshold_real.json --curve-csv runs\threshold_real.csv
```

真实 ONNX 权重就位后：

```python
from vision_yolo import YoloDetector
from vision_cls import HeroClassifier
det = YoloDetector(r"runs\yolo11n_p2.onnx")          # 缺失会抛清晰 FileNotFoundError
clf = HeroClassifier(r"runs\hero_cls.onnx",
                     r"runs\hero_cls.meta.json")      # meta 内含 names/阈值/calibrated
```

---

## 7. 结论

- 契约字段（`UnitRec/Action/ReconcileReport`）与槽位、uid、epoch、game_id checkpoint 隔离等要求已在代码中落地，32 个离线单测全绿；工具链分组切分、QA 拼图、双门限网格搜索可跑通。
- **Phase 2 的量化准出门禁（mAP、吸附率、误判率、召回率、200 段回放准确率）全部未验证**，阻塞于真实端游标注数据、真实检测/分类权重和带真值的连续回放；本报告没有用合成数据或默认阈值冒充达标。
- 未启动任何鼠标/驱动/服务/定时任务，未改 DSH 与其他 Agent 归属文件。
