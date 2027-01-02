# tft_pc_agent — 端游版 AlphaJCC 架构模块契约（并行开发边界）

> 本目录是新驱动（替代 `D:\DSH\tftbot\driver_v3.py`）。总目标与阶段门禁见项目根 `../GOALS.md`；
> 审计证据见 `../PLAN-2027-01-02-AlphaJCC端游方案与改动审计.md`。
> 冻结边界：不改 `D:\DSH\tftbot\driver_v3.py`、不改 DSH 冻结文件、不启动鼠标/驱动、不开任何定时轮询。

## 目录与文件归属（并行开发时各写各的文件，不越界）

| 文件 / 目录 | 归属 | 作用 |
|---|---|---|
| `config/layout_pc.yaml`, `layout.py`, `ocr_reader.py`, `items.py`, `data/item_icons/`, `tools/eval_phase1.py`, `reports/phase1_*.md` | Agent A（Phase 1 感知） | 端游布局单一坐标源、RapidOCR 读数（商店/HUD/HP）、官方图标模板库与道具 kind 分类 |
| `vision_yolo.py`, `vision_cls.py`, `state_tracker.py`, `executor.py`, `tools/dataset*.py`, `tools/calibrate_thresholds.py`, `tests/test_state_tracker.py`, `tests/test_executor.py`, `reports/phase2_*.md` | Agent B（Phase 2 识别 + 账本） | Stage-1 检测封装、Stage-2 全英雄分类+双门限、uid 账本对账、动作回执执行器、离线回放测试 |
| `core/fast_loop.py`（Lively 根 `core/`）、`START-LIVELY.cmd`、`D:\basalt2\config\basalt_config-fastloop-4b.json`、`reports/phase5_*.md` | Agent C（Phase 5 快环） | 快环 ≥300 轮/分：流式早停、滑窗 `cycles_per_min`、4B 配置、启动脚本、mock 压测与重打包说明 |
| `policy.py`, `main.py`, `lobby.py`, `capture.py`, `perception.py`, `transport_board.py`, `README.md`, `CHANGELOG.md`, `tests/test_policy.py`, `tests/test_main_offline.py` | Main（主代理） | 规则策略、抓帧/感知胶水/主状态机、板端 Transport、文档与集成 |

## 核心数据契约（所有模块共用）

- 坐标空间：**逻辑 1280×720**（物理 2560×1440 为 2×）。所有 ROI/格心以逻辑坐标写进 `layout_pc.yaml`，`layout.py` 按帧尺寸自动缩放。
- 棋盘格：`(r, c)`，`r ∈ 1..4` 近我方在上，`c ∈ 1..7`；备战席槽 `i ∈ 0..8`；装备栏格 `e ∈ 0..9`。
- `UnitRec`：`{uid:int, name:str, star:int, cost:int, items:list[str], slot:tuple[str,int|(int,int)], known:bool, conf:float, last_seen:float}`
  - `uid` 是唯一键；同名多单位靠 `uid` 区分。`known=False` 时 `name="unknown"`（禁止拿 VLM 名字填实）。
- `Action`：`{aid:str, kind:"buy"|"roll"|"xp"|"sell"|"drag"|"equip"|"orb"|"accept"|"augment"|"carousel", args:{...}, expect:{...}, epoch:int}`
- `ReconcileReport`：`{confirmed:[aid...], failed:[aid...], removed_slots:[...], added_units:[...], moved:[...]}`
- `Policy.decide(state: GameState, cmd: Command|None) -> RoundPlan`：`RoundPlan = {actions:[Action...], epoch:int, note:str}`，纯本地、无 IO、<5ms。

## 主循环与归一化 Action（Main 实现，2027-01-02）

`main.py:Agent.tick(pf)` 每拍：`StateTracker.verify_and_sync(frame_state, cls, occ)` → `ReceiptExecutor.poll(frame_state, report)` → `Policy.decide(GameState)` → `Agent._adapt(policy动作 → 归一化 Action)` → `StateTracker.apply_action_intent` → `ReceiptExecutor.submit` → `Transport.send({"type":"tft_action","action":...})`。每拍最多下发 1 个物理动作；有在途动作只对账不下发。

- 归一化 Action args 约定（tracker/executor/transport 三方共用）：
  - `buy`：`shop_index,cost,name,slot("bench",i),gold_before,shop_fingerprint`
  - `sell`：`slot,from_slot,uid,name` ｜ `drag`：`from,from_slot,to,to_slot,uid`
  - `equip`：`item_slot,target_slot,target_uid,item`，两散件合成时带 `complete_with=e2,produces,merge=True`（同一批内两次拖拽）
  - `orb`：`cx,cy,x,y,radius`（逻辑坐标） ｜ `xp`：`times,cost,xp_before,level_before` ｜ `roll`：`reason,cost,shop_fingerprint`
- `frame_state` 约定：当前拍读数（`gold/level/xp/hp/stage/shop_open/shop_fingerprint/shop_cards/items/n_items_occupied/occ_grid/bench_full/cls_results`）+ 上一拍前值 `gold_before`/`orbs_before` + 当前法球数 `orbs_remaining`（Agent 自动维护）。
- 模式：`dry`（RecordingTransport，零 I/O）/ `shadow`（真抓帧真感知，`BoardTransport(dry_run=True)` 不发送）/ `live`（需 `allow_live=True` + occupancy 权重，默认只允许 buy/sell/drag/equip/orb/xp/roll）。
- 安全门：`phase=combat` 只放行 `orb`；`phase=unknown` 不下发；满席 `to_board` 买牌适配器拦截；未知装备名不穿；`carousel` 未实现（不产生鼠标命令）。

## 运行环境

- 含 CV/OCR/ONNX/训练库：`D:\DSH\tmp\p2venv\Scripts\python.exe`（已装 `rapidocr_onnxruntime`、`onnxruntime`、`opencv-python`、`torch`、`ultralytics`、`numpy`、`pillow`、`pyyaml`、`mss`）。
- GPU：RTX 5070 Ti 16GB，当前 35B Basalt 常驻约占 12GB，**训练/推理注意显存预算（≤3GB），不要杀 35B 服务**。
- 历史素材：`D:\DSH\tftbot\_arch_probe\live_*.png`、`D:\DSH\tftbot\shots\*.png`、`D:\DSH\tftbot\_p2\labeled\`（23 张买入标签）、`D:\DSH\tftbot\_p2\icons\`（279 张手游头像，不可当装备图标）。
- 旧驱动 `D:\DSH\tftbot\driver_v3.py` 只读参考：坐标、判定函数、抓帧实现可借鉴，但不要 import 它做新架构依赖。
