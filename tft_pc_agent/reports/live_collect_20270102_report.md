# 实盘采帧报告 — 旧 driver_v3 真实对局（2027-01-02 07:24:46–07:49:55）

> 授权：用户明确「继续」，并授权需要时用旧驱动跑实盘截图、不需要时及时关。
> 目的：给 Phase 2 补端游实盘素材（备战/战斗/海克斯/选秀/结算），同时尝试核定 alt 蓝调装备图标名字。

## 1. 运行摘要

| 项 | 值 |
|---|---|
| 驱动 | `D:\DSH\tftbot\driver_v3.py`，pid **99652**，cwd `D:\DSH\tftbot`，env `PYTHONPATH=D:\DSH\tmp\pylibs`，解释器 `C:\Users\Administrator\.workbuddy\binaries\python\versions\3.13.12\python.exe -u` |
| 启动时间 | **2027-01-02 07:24:46**（后台 Start-Process；stdout 空，stderr 仅 mss.getdata DeprecationWarning） |
| 停止时间 | **2027-01-02 07:49:55**（预算 25 分钟到点，`Stop-Process -Force`） |
| 运行时长 | 约 25 分 09 秒（1509 s） |
| 对局 | 1 局进行中：1-2 → 4-6，结束前 hp 16 / lv 7 / gold 85；**0 局结算**（`games.jsonl` 无新增，`_last_result.json` 仍为 04:37 第七名） |
| 辅助采样器 | `sampler.py` pid 73916，07:26:11 起每 6 s GET `http://127.0.0.1:5003/frame` |
| 帧数 | **236** 帧（`frames/`，2560×1440 全屏，约 116.7 MB）；`frames.jsonl` 逐帧时间/字节 |
| 驱动自身 shots | 本轮新增 **17** 个（`driver_shots/`：3 张 aug_*.png + 2 张 hudfail_*.png + 12 张 wait_*.png，1280×720） |
| 未使用 | `_t7_restart.py` / `_result_guard.py` / `_handoff_watch.py` / 定时任务 均未用 |
| 残留 | **0**（`Win32_Process` 无 driver_v3 / _result_guard / _handoff_watch / _t7_restart / sampler.py） |
| 其他服务 | :8081(4B) / :8080(35B) / :5003(Lively) 均在监听，Lively pid 59424 存活；采集结束已确认 |

### 驱动尾部日志摘要（v3_log.jsonl，窗口切片 `v3_log_window.jsonl` 共 1504 行）
- 最后 HUD 行：`stage 4-6, lv 7, gold 85, hp 16, tgt 8, vlm 18, act:[reposition…]`（07:49:45 附近）
- 末尾行：`{"t": 1798847391.2, "ledger_adopt_unknown": [8,"厄斐琉斯"], "zoom":"凯隐"}`；`{"t":1798847394.7,"fno":43,"path":["swap","field","reposition","sell_board_junk","items","buy","xp","roll"],"vlm":9,"vre":5.77}`
- 本局阶段推进：1-2 → 1-4 → 2-1 → 2-2 → 2-3 → 2-5 → 2-6 → 2-7 → 3-1 → 3-2 → 3-3 → 3-5 → 3-6 → 3-7 → 4-2 → 4-5 → 4-6
- 海克斯 3 次：2-1(07:27:46) 弈子配送/电火花/有用之材(pick2)；3-1(07:36:54) 变形重组器/星界赐福/暴击符文(pick3)；3-7(07:44:31) 天启骑士/对冲基金/潘朵拉的装备(pick3)
- 选秀 3 次：1-1(07:25:50 读 无用大棒/负极斗篷/女神之泪/锁子甲/拳套…，**早于采样器**)、2-4 附近(07:31:50)、3-5(07:40:00 附近)
- 发现旧驱动异常（供参考，未修）：`equip_fallback`/`equip_name_zoom_diff` 反复给「金铲铲冠冕/棘刺背心/拳套」到凯南/内瑟斯/贾克斯，`reads=["外援", …]` 仍 `verdict=trust_ledger`；`buy_name_conflict`/`buy_fail` 多次。

## 2. 采集目录

`D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\data\live_collect_20270102\`

| 路径 | 内容 |
|---|---|
| `frames/f_<epoch>_<n>.jpg` | 236 张实盘全屏帧（6 s 间隔） |
| `frames.jsonl` | 逐帧 `t/n/file/bytes` |
| `manifest.json` | 逐帧：`time_cst`、`t`、`phase`(驱动日志标记)、`phase_visual`(人工代表帧)、`hud{stage,lv,gold,hp,dt_s}`；另含阶段时间线、3 次海克斯卡名、覆盖结论、代表帧清单、离线条读摘要 |
| `v3_log_window.jsonl` | 驱动日志本轮窗口切片（1504 行） |
| `driver_shots/` | 驱动自身本轮 17 张（1280×720） |
| `archive/` | `icon_db.json.new-20270102`(22,343 B)、`pilot_state.json.new-20270102`(952 B)、`unit_db.json.modified-20270102`(89,906 B；原 66,117 B，驱动 +23,789 B) |
| `driver_stdout.log` / `driver_stderr.log` / `_launch_meta.txt` / `_pre_launch_screen*.jpg` / `_probe_a.jpg` | 启动记录 |
| `contact/sheet_0..5.jpg`、`rep_0..1.jpg`、`driver_aug_check.jpg` | 目视拼图（236 帧全景 + 代表帧核对 + 驱动 aug 核对） |
| `live_items_readout.json` | 离线 ItemRecognizer 对 236 帧装备栏读条原始结果 |
| `sampler.py`、`build_manifest.py`、`finalize_manifest.py`、`batch_items_live.py`、`make_contact.py`、`make_rep.py`、`scratch/` | 可复跑脚本与临时探针 |

## 3. 阶段覆盖（人工在拼图上核对）

| 阶段 | 覆盖 | 证据帧 |
|---|---|---|
| 备战期（棋盘+备战席+商店+装备栏+HUD 同屏） | ✅ | n=000(1-2) 018(1-4) 095(2-7) 150(3-5) 189(4-2) 225(4-5，含悬停「次级英雄复制器」tooltip) |
| 战斗期 | ✅ | n=006(1-2，顶栏「战斗环节」) 036(2-2) 049(2-3) 076(2-6) 132(3-3) 176(3-7) 202(4-2) 232(4-6，含伤害数字) |
| 海克斯三选一 | ✅（采样帧 2 张清晰 + 驱动 shots 3 张） | n=015(1-4，弈子配送/电火花/有用之材) n=106(3-1，变形重组器/星界赐福/暴击符文)；`driver_shots/aug_1798846610.png`(3-1 清晰)、`aug_1798846062.png`(2-1)、`aug_1798847066.png`(3-7) 后两张卡片动画未渲染完 |
| 选秀 | ✅ | n=052–058(2-3) 134–139(3-5) 207–212(4-5)；开局 1-1 选秀在采样器启动前未采到 |
| 转场黑屏 | 1 帧 | n=206 |
| 结算页 | ✅（用户补充样本，非采样帧） | `settlement_manual_20270102.png`（2559×1440，source=user_provided）；实盘采样帧内结算页仍为 **0** 张（预算到点时对局仍在 4-6，hp 16 未结束） |

### 3.1 结算页样本登记（2027-01-02，用户补充）

| 项 | 值 |
|---|---|
| 文件 | `data\live_collect_20270102\settlement_manual_20270102.png`（原图未改动；`sha256=1be433e384181163…`，4,180,022 B，2559×1440） |
| 来源 | `source=user_provided`（用户提供）；未写入 `frames.jsonl`、未加入 `manifest.frames[]` |
| 登记位置 | `manifest.json` → `settlement_sample`、`coverage.settlement`、`representative_frames.settlement`；预览 `contact\settlement_preview.jpg` |
| 内容要点 | 顶栏：`棱彩音乐盛典 匹配`、`第六名`、`24:57`、`游戏ID`；中部 8 行名次列表（1–8 名，名次徽章+头像+玩家名+羁绊+弈子头像排）；**第 6 行高亮 = 玩家「黄仁勋」，羁绊「皮克蜥」（Lively 席位）**；右下蓝色按钮「再玩一次」 |

> `phase_visual` 仅为代表帧人工标注（共 236 帧里 42 帧），其余 197 帧 `unlabeled`；不是逐帧精确 GT，做检测/分类训练前仍需补逐帧标注。

## 4. alt 蓝调图标核定

- **核定数：0**（alt_only 88 个模板全部维持 `name=None / unknown`）。
- 离线 `items.ItemRecognizer.read_bar` 对 236 张实盘帧跑装备栏：**alt_skin 命中 0**；`slot0` 在 233/236 帧恒读「装备拆卸器」(sim≈0.746)，疑为固定 HUD 元素误读；其余读出巨人腰带 413/负极斗篷 304/暴风大剑 205/装备重铸器 114/锁子甲 82/拳套 52/强袭者的链枷 29/棘刺背心 25/无用大棒 4 等，未逐槽人工核对，**仅作参考、不写入 GT**。
- 本轮实盘图标判为**常规画风**（官方模板能接受），未出现蓝调 alt 图标 → 无法把实盘真名绑定到 alt 模板 id。
- 但拿到了**实盘真名证据**（已写入 `data/alt_skin_manifest.json` 的 `live_observation_20270102`）：
  - 旧驱动在 `icon_db.json` 缺失下从实盘自学习：**11 条 / 9 个名字** = 金铲铲冠冕、拳套、英雄复制器×2、金铲铲×2、棘刺背心、负极斗篷、珠光护手、无用大棒、窃贼手套（`archive/icon_db.json.new-20270102`；日志 `icon_learn`、`items` 列表、`carousel_read`）。
  - 选秀读名：无用大棒、负极斗篷、女神之泪、锁子甲、拳套、反曲之弓。
  - 画面内可见 tooltip：n=225「次级英雄复制器」。
- alt 模板 ↔ 名字的对应关系待后续专门抓 alt 画风帧（悬停 tooltip OCR）再核定。

## 5. 安全与卫生

- 采集中鼠标只归驱动；未启动 `_t7_restart.py`/`_result_guard.py`/`_handoff_watch.py`/定时任务；未复制 icon_db 备份基线（缺文件下驱动自行重建）。
- 采后：`D:\DSH\tftbot\icon_db.json`、`pilot_state.json` 已**移出**原位归档到 `archive/`（原位已确认不存在）；`unit_db.json` 驱动有更新（66,117→89,906 B，新增 10 条 `unit_db_capture`：贾克斯/凯南×2/内瑟斯×3/凯南/贾克斯/凯南/莉莉娅），原位保留、副本归档；新 shots 已复制到 `driver_shots/`。
- 未改 `D:\DSH\tftbot\driver_v3.py`、未动 `policy.py`/`tests/test_policy.py`/`layout.py`/`ocr_reader.py`；未重启 4B/35B/Lively/板桥。
- 回归：`D:\DSH\tmp\p2venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"` → **Ran 51 tests OK**。
