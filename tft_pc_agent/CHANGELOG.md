# tft_pc_agent CHANGELOG

> 新驱动（替代 `D:\DSH\tftbot\driver_v3.py`）的改动记录。每条记录：时间 / 执行者 / 文件 / 内容 / 验证。

## 2027-01-02

### 离线续跑 — 结算页登记 + 页面阶段分类器 + Phase 2 实盘感知扩充（OrganizerAgent / 页面分类器 / Phase2 识别与账本，已完成）

| 块 | 内容 | 证据 |
|---|---|---|
| ① 结算页登记 | 用户提供 `data\live_collect_20270102\settlement_manual_20270102.png`（2559×1440，原图未改，sha256 `1be433e3…`，4,180,022 B）：顶栏「棱彩音乐盛典 匹配 / 第六名 / 24:57 / 游戏ID」、8 行名次列表、**第6行高亮=玩家「黄仁勋」/羁绊「皮克蜥」**、右下「再玩一次」。已登记 `manifest.json:settlement_sample`、`coverage.settlement{covered:true,source:user_provided,n_frames:1}`、`representative_frames.settlement`；`frames[]` 仍 236 条未动 | `data\live_collect_20270102\manifest.json`、`reports\live_collect_20270102_report.md §3.1` |
| ② 页面阶段分类器 | 新增 `page_classifier.py`（输出 settlement/prep/combat/augment/carousel/loading/unknown + confidence/scores/signals/features/ocr）；`config\layout_pc.yaml` 仅末尾追加 `page_classifier` 段；`tests\test_page_classifier.py` 10 个测试；`tools\eval_page_classifier.py` + `runs\page_cls_live_20270102\{predictions.jsonl(237行),metrics.json,confusion.md,predictions.csv,prediction_sheet.jpg}`。**结算 1/1 正确（4 信号：蓝色「再玩一次」按钮连通域/8 行周期名次格/16 横向边缘峰/OCR「再玩一次」；顶部「第X名」OCR 本次未读出）；236 实盘帧 settlement 误报 0**。有标集 40（39 代表帧+结算图）主口径准确率 **33/40=0.8250**，剔除 3 个 augment 余波帧后 **33/37=0.8919**；各类 F1：settlement 1.000、prep 0.588、combat 0.800、augment 0.571、carousel 0.973、loading 1.000；197 unlabeled 帧预测分布 prep 141/combat 56 | `reports\page_classifier_report.md`、`runs\page_cls_live_20270102\` |
| ③ Phase 2 实盘扩充 | 新增 `tools\annotate_live_frames.py`、`train_live_occupancy.py`、`build_live_hero_dataset.py`、`summarize_live_hero_eval.py`、`tests\test_p2_live_annotate.py`(8 测试)；`tools\train_p2_cls.py` 加 top3。产物 `data\p2_live_20270102\`：236/236 帧结构标注（12,272 框：board 6,608/bench 2,124/item 2,360/shop 1,180，越界 0）、`occupancy_features.jsonl`(8,732 槽)、`hero_dataset\` 分层标签。英雄标签 **26→1,238 张/52 类**（人工 532=旧商店GT 506+买入/备战 26；OCR 弱标 706；伪标签 0；另帧级弱名 74 条/39 帧）；分组切分 966/272、142 组、泄漏 **0**；备战占用 CPU 模型 val acc **0.9259**/F1 **0.9268**（TP38 FP0 FN6 TN37，弱监督）；英雄分类 top1 **0.2285**、top3 **0.3745**、macro-top1 0.1161；双门限体系真值仅 5 条 → **calibrated=false** | `reports\phase2_live_report.md`、`runs\p2_live_20270102\`、`runs\p2_train\live_hero_cpu_e2\` |
| 卫生/回归 | 旧 driver_v3 **未启动**、0 残留（pid 文件仍 99652 但进程不存在）；`D:\DSH\tftbot` 未改（`v3_log.jsonl` mtime 仍 07:49:54）；未触碰 GPU/Lively/板桥服务与定时任务；`policy.py/tests\test_policy.py/layout.py/ocr_reader.py/items.py` 未改；全量 `unittest discover -s tests` → **Ran 69 tests OK** | 本轮核验命令输出 |

注：上一行「实盘采帧」条目的回归计数 51 为当时值；Phase2 追加 8 个 + 页面分类器追加 10 个后现为 69。代表帧实际为 39 个（此前口径写 42 有误，按 `manifest.json` 为准）。

### 实盘采帧 — 旧 driver_v3 真实对局补 Phase 2 素材（OrganizerAgent，已完成）

| 项 | 内容 | 证据 |
|---|---|---|
| 驱动 | 旧 `D:\DSH\tftbot\driver_v3.py` pid 99652，07:24:46 启 → 07:49:55 停（25 分钟预算到点强停）；1 局进行中（1-2→4-6，hp16，未结算） | `data/live_collect_20270102/_launch_meta.txt`、`v3_log_window.jsonl` |
| 素材 | 采样器 6 s/帧 → **236** 帧 2560×1440 + 驱动 shots 17 张(1280×720)；`manifest.json` 逐帧含 CST 时间、驱动日志 `phase`、HUD `stage/lv/gold/hp`、人工代表帧 `phase_visual` | `data/live_collect_20270102/{frames/,frames.jsonl,manifest.json,contact/,driver_shots/}` |
| 覆盖 | 备战✅(n=150/189/225 等) 战斗✅(n=36/176/232 等) 海克斯三选一✅(n=15/106 + driver aug_*.png 3张) 选秀✅(n=52-58/134-139/207-212) 转场黑屏 1 帧；**结算页未采到**（预算内对局未结束） | `manifest.json:coverage`、`contact/rep_*.jpg` |
| alt 核定 | **0 个**：离线 `ItemRecognizer` 236 帧 alt_skin 命中 0（常规画风）；但记录实盘真名证据（旧驱动 icon_db 自学习 11 条/9 名：金铲铲冠冕、拳套、英雄复制器×2、金铲铲×2、棘刺背心、负极斗篷、珠光护手、无用大棒、窃贼手套；n=225 tooltip「次级英雄复制器」） | `data/alt_skin_manifest.json:live_observation_20270102`、`archive/icon_db.json.new-20270102` |
| 归档 | `archive/{icon_db.json.new-20270102,pilot_state.json.new-20270102,unit_db.json.modified-20270102}`；`D:\DSH\tftbot\icon_db.json` 与 `pilot_state.json` 已移出原位 | `archive/` |
| 残留 | 0 个 driver_v3/_result_guard/_handoff/_t7_restart/sampler 进程；4B/35B/Lively 服务未动；未用定时任务/guard 脚本 | `Win32_Process` 核对、`reports/live_collect_20270102_report.md` |
| 回归 | `unittest discover -s tests` → Ran 51 tests OK | — |

### Phase 0 — 现场隔离与干净基线（Main 主代理，已完成）

| 项 | 动作 | 证据 |
|---|---|---|
| 隔离污染 `icon_db.json` | 04:05 在线自学习写入假装备（本命选择器#1 / 经纪人文章 / 幸运装备宝箱）的 194,588B 版本移入 `D:\DSH\tftbot\_quarantine_20270102\icon_db.json.polluted-20270102`，原路径不再存在 | `_quarantine_20270102\MANIFEST.json`（含 sha256） |
| 隔离残局 `pilot_state.json` | 第 12 局残局（布隆/阿狸 ledger + 旧 placed）移入同隔离目录 `pilot_state.json.round12-tail-20270102` | 同上 |
| 基线备份 | `driver_v3.py`（507,068B）复制为 `driver_v3.frozen-before-plan.py`；`s19_comp_packs.json` 备份 `s19_comp_packs.json.bak-before-plan-20270102` | 隔离目录 / tftbot |
| 测试卫生（runner） | 新增 `D:\DSH\tftbot\_arch_probe\run_isolated.py`：每个单测在独立临时沙箱子进程运行，import driver 后把 `HERE/LOG/GAMES/STATE_PATH/ICON_DB_PATH/UNIT_DB_PATH/_P2_RAW/_P2_RAW_LEGACY` 全改到沙箱，并做生产文件 sha256 + shots/labeled 目录前后比对 | 见下方验证 |
| 重写过时测试 | `_arch_probe/test_outsider_items.py` 由过时源码字符串断言重写为现行契约测试（旧拆卸器分支不得回潮、阵容包新数据契约、`_comp_item_cands` 行为、原像素回归保留） | 通过 |
| 阵容包数据修正 `guards_jax` | 按官方 14494：`item_plan` 贾克斯=[朔极之矛,泰坦的坚决,饮血剑]；萨勒芬妮恢复 [莫雷洛秘典,虚空之杖,朔极之矛]（原来空）；`item_alt` 萨勒芬妮=[珠光护手,大天使之杖]；新增 `item_priority=[贾克斯,萨勒芬妮,内瑟斯,蕾欧娜]`；`level_roster["9"]` 去掉白名单外的加里奥，新增 `level9_extra=["泽丽"]`；`unlock` 文案改 2-4 选秀前窗口；`economy.roll_gold_floor` 30→50；`guide`/`role_tag.note` 文案与装备表统一 | 旧驱动 `COMP_PACKS` 可加载；新契约测试通过 |
| 新包骨架 | 建 `Lively\tft_pc_agent\`（config/tools/reports/data/tests/runs）与 `ARCH.md` 模块契约/文件归属 | — |
| `policy.py` | 确定性本地规则策略（<5ms，无 IO）：买牌白名单、仅卖已确认非体系、2-4 选秀前 4 次解锁刷新、50 金慢 D + 低血 30 / 听牌 20 豁免、level_plan 升级、官方站位、装备按 贾克斯>萨勒芬妮>内瑟斯>蕾欧娜 优先级与配方表合成、海克斯推荐、满席照捡球 | `tests/test_policy.py` 24/24 通过，decide 平均 0.013ms |

**Phase 0 准出门禁验证**：
```
run_isolated.py（全量 26 个 test_*.py）：TOTAL 26  PASS 26  FAIL 0  (37.7s)
production files changed: NONE
production shots changed: False | labeled dirs changed: False
```
（运行前 `D:\DSH\tftbot\v3_log.jsonl` / `pilot_state.json` / `icon_db.json` / `unit_db.json` / `games.jsonl` / `comp_state.json` / `pool_slots.json` / `v3_issues.jsonl` 与 shots、_p2/labeled 前后完全一致。）

### 进行中（子代理 A/B/C 并行）
- Agent A：Phase 1 离线感知地基（layout_pc.yaml / ocr_reader / items 官方图标模板 / eval_phase1）
- Agent B：Phase 2 识别与 uid 账本（vision_yolo / vision_cls / state_tracker / executor / dataset / 标定 / 回放测试）
- Agent C：Phase 5 快环 ≥300 轮/分（core/fast_loop.py 流式早停 + 滑窗吞吐；4B 配置；START-LIVELY.cmd；mock 压测）

## 2027-01-02 07:10 · Phase 5 真实验收（dry_run:false，4B 快环 ≥300 轮/分）通过

- **重打包**：`core\Lively.spec` 以改后 `core/fast_loop.py` 重打 → `core\dist\Lively.exe`(292,784,989 B)，已复制为根 `Lively.exe`；旧版备份 `Lively.exe.bak-before-300rpm-20270102`(147,463,751 B)。
- **服务恢复/顺序**：4B 在 35B 驻留时 OOM（KV 需 206 MiB/可用 0）→ 停旧 Lively+35B → 起 4B `:8081`(loaded, n_ctx 2048) → 起 35B `:8080`(loaded, GPU 15420/16303 MiB) → 以 `LIVELY_FASTLOOP_URL=http://127.0.0.1:8081` 起新 Lively `:5003`（`/fastloop` 显示 basalt_url=:8081, dry_run=false）。
- **板端桥接**：原 `tft_bridge.py` 已死，按 `stop→start {"filename":"tft_bridge.py"}` 复启（pid 1173229），`tft_state.cmds_done` 随 op 精确递增、`cmd_errors=0`。
- **实测（安全验收页，Chrome TOPMOST 覆盖 TFT 结算页；策略只输出 `M 0.50 0.45`/`N`，监控 0 次非 move）**：
  `448/28: 564 cpm, p50 90.5, p95 124.5, to 0 | 448/32: 563, 89.8 | 448/48: 554, 90.2 | 512/28: 529, 95.4 | 512/32: 514, 105.6 | 512/48: 541, 92.0`（ops_per_min=cycles_per_min；每档 ops_total 与板端 cmds_done 增量逐一对齐 747/751/741/708/693/712）。
- 门禁：≥300 轮/分、p50≤200ms、超时率<1% → 6 档全部通过。脚本 `tft_pc_agent/tools/phase5_real_bench.py`，数据 `runs/phase5_real_20270102/real_bench.json`，报告 `reports/phase5_report.md` 附录。
- 口径：**非对局静态画面**的快环+动作门验收；对局内复杂画面未验。旧 driver_v3 未启动。

## 2027-01-02 07:30 · Phase 1：alt 蓝调画风图标冻结模板包（拒识不出假名）

- 新增 `tools/build_alt_skin_pack.py` → `data/alt_skin_templates.npz`(95 模板/88 alt_only) + `data/alt_skin_manifest.json`(alt_skin:true, 来源 19 个 alt 装备栏状态代表帧)。
- `items.py`：`ItemRec` 加 `alt_skin/alt_sim/reason`；命中 alt_only 模板 → unknown 拒识。
- 重跑 `tools/eval_phase1.py`：门禁全过（shop 99.83%、gold/level/xp 100%、items 244/245=99.59%、special 51/51=100%、静态扫描 0）；alt 56 帧 accepted 139→8（均为官方同画风的 无用大棒/负极斗篷），212 槽 alt_skin→unknown。全量装备名义召回口径写进 `reports/phase1_report.md` §7。

## 2027-01-02 07:40 · 主循环集成（Main）：capture / perception / lobby / transport_board / main

- **新增 `capture.py`**：Win32 EnumWindows + Toolhelp32 找云顶窗口（标题 TFT 或进程 TFTTencentClient/LeagueClientUx/LeagueClient/League of Legends），客户区 ≥640x360 且在前台加权；mss 抓客户区并缩放到 1280x720；`logical_to_screen` 沿用旧驱动口径（geom 无效抛 `CaptureError`，绝不带病算点击）。`p2venv` 安装 `mss 10.2.0`。只读自检：hwnd 1051346，geom (0,0,2560,1440)，帧 720x1280x3，grab ≈175ms（4K 区域）。
- **新增 `transport_board.py`**：`BoardTransport(layout, geom_fn, sender=None, dry_run, log_path)` 实现 `Transport.send({"type":"tft_action","action":...})`；`build_batch(action)` 纯函数把 buy/sell/drag/equip(含 `complete_with` 两段拖)/orb/xp/roll/augment/accept 翻译成逻辑 1280x720 HID 命令批（节奏沿用旧 `fast_drag_cmds`，卖牌落点 (640,676)），`_to_phys` 做屏幕像素换算，`dry_run=True` 不发送；`carousel`/未知动作返回 ok=False 不发命令；默认 sender 懒加载 `D:\DSH\tftbot\board_exec.send_fast`。附 `RecordingTransport`（测试用）。
- **新增 `perception.py`**：`PerceptionPipeline.perceive(img)` = `OcrReader.read_all`（HUD+商店）→ `ItemRecognizer.read_bar`（装备栏，accepted 才给名否则 unknown）→ 可选 augment OCR → 可选 occupancy provider（`YoloOccupancy` 包 `vision_yolo.YoloDetector`，缺权重即 None 并记 `degraded:no_occupancy`）→ 可选 `HeroClassifier.classify_slots`；产出 `PerceivedFrame`（hud/shop/item_bar/occ_grid/cls_results/frame_state/screen/timing_ms）。`make_perception(yolo_weights, cls_weights, cls_meta)` 缺权重降级不伪造。
- **新增 `lobby.py`**：`classify_screen`（HUD 读数判 ingame）、`detect_accept_prompt`（accept ROI 高亮占比启发式，**未校准**）、`LobbyWatcher(allow_accept=False 默认只观察)`。
- **新增 `main.py`**：`Agent.tick(pf)` 每拍 = `tracker.verify_and_sync(frame_state, cls, occ)` → `executor.poll` → `Policy.decide(GameState 由账本+感知构建)` → `_adapt`（policy → tracker/executor/transport 归一化 Action：buy 带 shop_index/cost/slot/gold_before/shop_fingerprint；sell 带 from_slot+uid；drag 带 from/to/from_slot/to_slot/uid；equip 解析 target_slot 并透传 complete_with/merge；orb cx/cy；xp/roll 带 before 值）→ `apply_action_intent` → `executor.submit`；每拍最多 1 个物理动作，有在途只对账；同时维护上一拍 `gold_before`/`orbs_before` 与当前 `orbs_remaining`。模式 `dry`（只允许 RecordingTransport）/ `shadow`（BoardTransport dry_run=True）/ `live`（必须 `allow_live=True` + occupancy provider + 真 Transport，默认只放行 buy/sell/drag/equip/orb/xp/roll）。门禁：`phase=combat` 只放行 orb；`phase=unknown` 不下发；满席 `to_board` 买牌适配器拦截（单次点击做不到，不发出）；未知装备名不穿；`carousel` 未实现不点。CLI：`selftest | replay --frames DIR | shadow --seconds N | live --allow-live --yolo-weights ...`。
- **新增 `tests/test_main_offline.py`（19 用例）**：dry/live 守卫、parse_stage、买入→下发→次拍金币前值确认→上场 drag、满席 to_board 拦截、卖杂牌适配与 BoardTransport 批、成装穿戴解析 target_slot、两散件 complete_with（一批 2 次 down）、combat 拦截/放行 orb、live allowlist 拦 augment、live 缺 occ 拦、新局 epoch、几何换算/physical sender 坐标、augment index/roll/xp/equip 批构造。
- **验证**：`main.py selftest` PASS（tick1 buy→sent，tick2 账本确认后上场 drag bench0→board，transport 2 条）；`test_main_offline` 19/19；`test_policy` 24/24（0.015ms）；`test_executor` 16/16；`test_state_tracker` 16/16；`py_compile` 5 个新模块 OK；`transport_board.py` 自检 10 动作批构造正常。
- **真实截图单帧冒烟（离线只读既有 jpg）**：`_probe_capture_main.jpg`（7:2x 抓到的 2-3 实时画面）→ gold=10 lv=4 xp=4/10 stage=2-3 hp=91；商店 5 卡 塔里克1/布隆3/伊莉丝1/伊泽瑞尔2/佐伊1 全对；装备栏 拆卸器/拳套/巨人腰带/暴风大剑 全对；screen=ingame；notes=['degraded:no_occupancy']；OCR 首跑 ~1.8s（CPU）。
- **未验证/已知缺口**：无 occupancy 权重 → live 被构造器拒绝；真帧 OCR 首跑 1.8s 不适合 200ms 环（编排主循环节拍未压测）；未跑过整局 shadow；accept/augment 未标定未放开。
