# Lively

> 本地实时桌面助手：让 AI **边对话、边看屏幕、边动手** —— **双模型（35B 慢脑 + 4B 快脑）** + 双环快环架构，全链路（感知抓屏→4B 推理→冷却→HTTP 下发）中位 **256.6ms**（35B 空闲，100% <500ms）/ **480.1ms**（35B 双并发满载）。
>
> 本项目基于 basalt 引擎分支 [`lxh999/basalt-live-routes`](https://github.com/lxh999/basalt/tree/lxh999/basalt-live-routes) 开发（本地视觉大模型推理引擎，负责 live 路由与图像注入）。

Lively 是一个专门服务于本地大模型的自动化助手：它通过对话控制台与用户自然语言交互，用本地视觉大模型（VLM）感知屏幕并做决策，再通过 USB HID 硬件注入把键鼠动作落到真实屏幕上。核心设计是**战略与执行物理隔离**：
- **慢脑（35B）**：在 DSH 里负责对话、理解意图、制定阵容与经济策略，通过 `lively_play` 下发目标（goal）和策略（policy），不循环微操鼠标。
- **快脑（4B）**：独立引擎 + Lively FastLoop 持续自己看最新屏幕、输出动作码并执行，配合 0~50ms 纯像素 L0 反射、本地几何指令直通和同位置点击冷却。

- **通用**：任何软件、任何游戏都能驱动，不绑定特定应用
- **本地**：对话、感知、决策全部在本机完成，不依赖云端
- **低延迟**：全链路（30fps 感知 → 640px 推理 → 冷却 → 批量下发）中位 **256.6ms**（35B 空闲）；本地几何指令经 `/fastloop` 全链路中位 **1.18ms**（空闲）/ **18.8ms**（慢脑满载运行中）（2026-12-29 实测）

---

## 双模型架构（2026-12-28/29 核心升级）

> 完整架构图、二进制差异、显存预算、控制流与排障指南见 **[docs/DUAL-MODEL-ARCHITECTURE.md](docs/DUAL-MODEL-ARCHITECTURE.md)**。

```
┌────────────────────────────────────────────────────────────────────┐
│ 用户（语音 / 文字）                                                │
│        │                                                           │
│        ▼                                                           │
│  对话控制台 DSH :3080（默认模型 = 35B 慢脑，插件 lively-timeline）  │
│   │ ① LLM 推理（长上下文对话、战略思考）                            │
│   │     → basalt :8080（Qwen4-35B-A3B-abliterated-NVFP4, 512K×2槽）│
│   │ ② 工具调用 lively_play(goal, policy) ───────────┐              │
│   │ ③ 用户游戏插话旁路 submit / 喊停 estop+stop ──┐  │              │
│        ▼                                      ▼  ▼                 │
│  Lively API bridge :5003（FastLoop /fastloop）                      │
│   ├─ L0 ROI 视觉反射 reflex.py（纯像素模板匹配，0~50ms，0 token）   │
│   ├─ 本地几何指令直通（空闲~1.2ms）+ 同位置点击冷却（1.2s/容差0.03） │
│   └─ L1 VLM 规划环：每轮新抓屏 640px → POST :8081/v1/chat/...      │
│        │                              │                            │
│        │                ┌─────────────▼────────────────────────┐  │
│        │                │ 4B 快脑引擎 :8081（独立进程）         │  │
│        │                │ bin-4b/basalt.exe（含 qwen35 架构）   │  │
│        │                │ Qwen3.5-4B-Fast / 8K ctx / 1 槽       │  │
│        │                └──────────────────────────────────────┘  │
│        ▼ 动作码 C/R/M/K/T/N → 0~1 归一化坐标                       │
│  桌面执行器 executor_desktop.py（唯一「手」仲裁，_BOARD_LOCK 精简） │
│        │ 批量 HTTP → 写 tft_cmd.txt                                 │
│        ▼                                                           │
│  开发板（USB HID 桥，tft_bridge.py v2）                             │
│   └─ 20ms 轮询、SCALE=1.5 位移记账、rawgadget USB HID 硬件注入      │
└────────────────────────────────────────────────────────────────────┘
```

### 为什么是两个引擎、两个二进制？

| 项 | 慢脑 `:8080` | 快脑 `:8081` |
|---|---|---|
| 模型 | `Qwen4-35B-A3B-abliterated-NVFP4`（MoE 激活 3B） | `Qwen3.5-4B-NVFP4`（alias `Qwen3.5-4B-Fast`） |
| 二进制 | `bin/basalt.exe`（`qwen4exp;deepseek41`） | `bin-4b/basalt.exe`（额外编入 `qwen35`，支持 1024 宽视觉塔与 `v_heads=32` GDN） |
| 上下文 / 槽位 | 512K / 2 槽共享 KV 池 | 8K / 1 槽独占 |
| 关键配置 | `expert-cache: 1800`、`spec: 8`、`kv: int8` | `spec: 4`、`vision: dynamic`、`prompt-cache-root: 32` |
| 职责 | 对话、制定策略、调 `lively_play` 写 goal/policy | FastLoop 每 150ms 看新帧出最多 2 个动作码（`max_tokens: 48`） |

- **KV cache 互不干扰**：35B 跑几十 K 长 prefill 不会把 4B 快环的缓存挤出，快环也不会打断慢脑回复。
- **显存与启动顺序**：以 `nvidia-smi memory.used`（含桌面基线 ~1,965 MiB）计，4B 就绪后总占用 **6,364 MiB**，35B 也就绪后总占用 **14,835 MiB**（约 14.5 GiB，剩 1,161 MiB），双模型同时高负载峰值达 **15,428 MiB**（约 15.1 GiB，占 16,303 MiB 的 94.6%）——16GB 卡双模型高负载时显存余量不足 1GB（12-29 实测，替代早期记录的 13.2GB）。**必须先启动 4B，再启动 35B**（35B 的 expert-cache 裁到 1800 后给 4B 留足空间）。`START-LIVELY.cmd` 已按此顺序一键拉起并逐个等 `/health` 就绪。
- **DSH 插件桥接**：仓库新增 `dsh-plugin/lively-timeline/`，提供 `lively_play`、`lively_play_stop`、`lively_reflex` 工具以及用户插话旁路（驾驶模式下用户喊「停」直接 `estop+stop`，发动作指令直接 `submit` 给快环，不必等慢脑生成完回复）。

### 快环三层协同（fast loop）

| 层 | 职责 | 节奏 | 实测延迟 |
| --- | --- | --- | --- |
| L0 ROI 反射（`reflex.py`） | 弹窗/按钮 ROI 模板匹配即触发动作宏，命中一次后锁存、消失才复位，不问模型 | 随快环 tick | **0~50ms**（纯像素匹配估算，零 GPU 推理；未计入本次全链路压测） |
| 本地几何指令 | "点屏幕中心 / 按回车 / 连点 5 下"直接解析成动作下发 | 即时 | `/fastloop` HTTP 全链路中位 **1.18ms**（空闲）/ **18.8ms**（快环运行+35B 满载中） |
| L1 VLM 规划环（4B） | 复杂语义看最新屏幕出动作码（`C/R/M/K/T/N`，`;` 分隔最多 2 个） | 150ms 目标周期（实际周期见全链路表） | 全链路中位 **256.6ms**（35B 空闲）/ **480.1ms**（35B 双并发满载） |

防连点与急停：
- **同位置点击冷却**（`CLICK_COOLDOWN_S = 1.2`、容差 `0.03`）：静态画面下 4B 容易输出 `C/N` 交替（点一下、等、再点同位置），看起来像双击「开始游戏」。冷却窗口内的近点重复点击直接跳过，并在反馈里提示模型「同位置冷却中，已跳过」；移动、按键、拖拽不受影响。
- **estop 与 stop 分离**：`estop` 立即 `plan_epoch+1` 作废旧计划、清空待处理队列并 `_abort_inflight()` 掐断在途 HTTP 推理；`stop` 停循环。`lively_play_stop` 先 `estop` 再 `stop`。

---

## 性能基线（实测）

> 测试平台：**AMD Ryzen 9 7950X3D（16 核 32 线程）、NVIDIA GeForce RTX 5070 Ti（16GB 显存，共 16,303 MiB）、64GB 内存、2TB NVMe SSD**。
> 慢脑 `Qwen4-35B-A3B-abliterated-NVFP4`（4bit，512K 上下文，expert-cache 1800）+ 快脑 `Qwen3.5-4B-NVFP4`（4bit，8K 上下文）。
> 下表严格区分「全链路实测」「纯模型决策实测」与「历史基线」，不混用不同条件的数字。所有原始分位数与测试脚本已入库，可自行复跑。

### 表 A：全链路基准测试（2026-12-29 02:43 起，双模型同驻）

**测试拓扑（每一段都是生产代码，没有 mock 模型或调度逻辑）**：

```
ScreenPerception（dxcam 30fps 真抓屏）
  → VisionBridge.jpeg_bytes(q78, 640px)
  → 真实 HTTP POST :15003/fastloop（console2.serve）启动 FastLoop（dry_run=false, interval_ms=150）
  → 4B 流式推理（:8081）→ 动作码解析/_normalize → 同位置点击冷却
  → _ed.board_batch(verify=False) → HTTP POST /api/algorithm/script/save → 本地板子 HTTP 接收桩
```

**边界与安全说明（重要，决定数字怎么读）**：
- 测试当时物理开发板 `192.168.1.152` **离线**（ping 100% 丢包），因此用本地 HTTP 接收桩模拟板端接收 `tft_cmd.txt` 并立即返回 `success:true`。
- **已测入的环节**：30fps 抓屏、缩放+JPEG 编码、4B 视觉 prefill+流式解码、DSL 解析、冷却判断、板子指令翻译与 HTTP POST 往返（走真实 `board_batch`）。
- **未包含的物理段**：PC↔板子网线 RTT、板子闪存文件写入、板端 20ms 轮询周期与 USB HID 物理动作耗时（历史基线板端单次点击内置 settle 20ms + hold 25ms ≈ 45ms，外加 20ms 轮询粒度；作为参考，整圈真实上屏还要再加板侧约 65~150ms）。
- **零真实鼠标动作验证**：测试进程内给 `SendInput`/`keybd_event`/`_click`/`_key` 挂了熔断探针，全程 **0 次触发**；结束时系统光标位置与开始完全一致（偏移 `[0,0]`）。测完两台引擎均已停回关闭状态。

#### A1. 启动耗时与显存预算（按 START-LIVELY 顺序先 4B 后 35B）

| 阶段 | 实测值 | 说明 |
| --- | --- | --- |
| 4B 加载到 `/health` `loaded:true` | **4.03 秒** | 操作系统页缓存热态 |
| 35B 加载到 `loaded:true` | **20.04 秒** | 33GB 权重 mmap，比冷启动标称 40~90s 快很多 |
| 基线显存（引擎启动前，桌面占用） | 1,965 MiB | `nvidia-smi memory.used` |
| 仅 4B 就绪后显存 | **6,364 MiB** | 4B 净增量约 4,399 MiB（4.3 GiB） |
| 双模型都就绪（35B 空闲）显存 | **14,835 MiB**（剩 1,161 MiB 空闲） | 35B 净增量约 8,471 MiB（8.27 GiB） |
| 双模型高负载同时推理峰值显存 | **15,428 MiB**（≈15.1 GiB，占总量 94.6%） | 余量仅 ~875 MiB，较早期记录的 13.2GB 更紧张 |
| 高负载 GPU 利用率 | 均值 **94.9%** / 峰值 **98%** | 说明单卡算力争抢明显（见 A2） |
| 系统内存可用量变化 | 51.6 GB → **15.2 GB**（两引擎就绪后） | 35B 33GB 权重 mmap 驻留页缓存所致，64GB 内存机器够用 |

#### A2. VLM 全链路循环（`dry_run=false` 走通到 HTTP 批量下发）

对照条件：A 组 35B 引擎已加载但**空闲**；B 组 35B 引擎被 **2 个并发客户端连续请求长思考输出（`max_tokens=220`）**打满（模拟 DSH 慢脑激烈思考/规划的最坏场景）。

| 指标 | 35B 空闲（30s，104 轮） | 35B 双并发满载（35s，68 轮） |
| --- | --- | --- |
| 新图首 token（TTFT）中位 / p95 | **129.4ms / 144.8ms** | **292.6ms / 327.9ms** |
| 视觉决策耗时中位（取帧+编码+推理+解析） | **255.6ms**（p95 292.5ms） | **478.8ms**（p95 602.1ms） |
| 板子下发耗时中位（非冷却跳过轮，`exec_ms`） | **1.1ms**（p95 2.3ms） | **1.3ms**（p95 2.0ms） |
| **全链路总耗时中位**（`total_ms`：决策+锁+下发） | **256.6ms**（均值 260.2ms） | **480.1ms**（均值 485.0ms） |
| 全链路 p90 / p95 / p99 / 最大值 | 285.9 / 293.6 / 302.2 / 305.4ms | 575.6 / 603.4 / 609.8 / 613.2ms |
| **<500ms 占比** | **100%**（<300ms 占 98.1%） | **63.2%**（<300ms 占 0%） |
| 实际循环速率（轮/秒 / 等效周期） | **3.47 次/s**（约 288ms/轮） | **1.94 次/s**（约 515ms/轮） |
| 板子收到批量写入批次 | 95 批（3.17 批/s） | 63 批（1.80 批/s） |
| 点击冷却跳过次数 / 推理错误数 | 9 次 / **0 错误** | 4 次 / **0 错误** |
| 35B 慢脑侧解码吞吐 | — | 2 客户端合计 **100.6 tok/s**（16 个请求、3520 token 全成功） |

**全链路测试读出的三个关键结论（比单测推理数字更重要）**：
1. **KV 隔离确实消除了灾难性卡顿**：即使 35B 双并发长思考把 GPU 打到 95% 利用率，快环依然是 **0 错误**，单轮最大耗时封顶在 **613ms**（没有旧单引擎时代的 10~30 秒 KV 驱逐重算）。
2. **但单卡 16GB 上的「算力争抢」是真实的，不能把「KV 隔离」误读为「完全无干扰」**：35B 满载思考时，4B 的 TTFT 从 129ms 涨到 293ms，全链路中位从 257ms 涨到 480ms，<500ms 占比降到 63.2%。如果 DSH 慢脑使用默认的 `reasoningEffort: off`（短回答、不连发长思考），负载远低于本测试的最坏场景，快环会更接近 257ms 一档。要彻底消除算力争抢，需要第二张 GPU 给 4B 单独用。
3. **`interval_ms: 150` 是下限目标，不是保证周期**：实测 35B 空闲时模型自己就要算 ~256ms，所以真实决策频率是 ~3.5 次/秒（而非理论上的 6.7 次/秒）；慢脑满载时约 1.9 次/秒。`150ms` 只在模型快于 150ms 返回时才会通过 sleep 凑齐。

#### A3. 本地指令、控制面与插话/急停延迟（在快环运行 + 35B 双并发满载的同时测）

| 指标 | 实测中位 | p95 / 最大值 | 样本数 |
| --- | --- | --- | --- |
| 本地几何指令（`op:submit`）→ HTTP 板子桩收到写入（**循环空闲**） | **1.18ms HTTP 往返 / 0.6ms 内部耗时** | p95 1.4ms / max 2.35ms | 100（100 次全部真实写入） |
| 本地几何指令 `submit` HTTP 往返（**运行+慢脑满载中**） | **18.8ms** | p95 62.3ms / max 71.4ms | 40 |
| 本地几何指令 `submit` 内部命令→下发耗时（同上） | **16.9ms** | p95 60.4ms / max 69.8ms | 40 |
| `GET /fastloop` 查状态 HTTP 延迟（同上） | **1.1ms** | p95 1.9ms / p99 12.6ms | 80 |
| `POST op:config` 改配置 HTTP 延迟（同上） | **1.1ms** | p95 1.3ms / max 2.1ms | 20 |
| 语义插话 `submit` 应答 HTTP 延迟（立刻作废在途推理并唤醒，不等新推理算完） | **26.8ms** | p95 43.2ms / max 77.6ms | 12 |
| **语义插话从发出到下一条真实动作下发**（含等新 VLM 推理） | **510.6ms** | p90 687.3ms / max 695.8ms | 12 |
| 插话后旧在途推理被作废丢弃次数 | 12 次插话丢弃 **11** 次旧计划 | — | — |
| `estop`（急停）HTTP 返回耗时 | **5.7ms**（均值 10.0ms） | p95 28.5ms / max 28.5ms | 10 |
| `stop` HTTP 返回耗时 & 停止后 1.5s 内板子新写入数 | **9.3ms** & **0 次新写入** | — | 1 |

> 直接调用 `board_batch` 批量写本机 HTTP 桩本身：200 次测试中位 **0.52ms**（p95 0.6ms）——PC 端指令序列化+HTTP 批量下发开销极小，快环延迟的 99% 都在模型推理。

### 表 B：4B 纯视觉决策参考（2026-12-29 早些时候，4B 独占、35B 未加载）

条件：4B 独占 `:8081`（35B 未加载）；每轮 PIL 实抓当前桌面**新截图**，直接调用 `FastLoop._decide()`。纯推理测试，未执行板子下发。与表 A 差异来自「35B 是否同驻、是否走 30fps 感知桥与 HTTP 下发」。

| 指标 | 640px（默认，50 轮） | 512px（30 轮） |
| --- | --- | --- |
| 新截图首 token（TTFT）中位 / p90 | **109.2ms / 117.3ms** | **102.0ms / 112.9ms** |
| 视觉决策耗时中位（抓屏+编码+推理+解析） | **241.3ms** | **234.8ms** |
| 视觉决策耗时均值 / p90 | 247.3ms / 260.6ms | 235.5ms / 252.6ms |
| <500ms 占比 / 错误数 | **100% / 0** | **100% / 0** |

> 为什么 TTFT 有 16ms（历史）、109ms（表 B）和 129ms（表 A）三个数？**16ms** 是 12-28 固定同一张图重复发送、命中图像 KV 前缀缓存时的值；**109ms** 是 4B 独占时每轮换新 JPEG 的值；**129ms** 是双模型同驻（35B 加载占显存/带宽，但空闲）时每轮换新图的值。条件不同，数字都真实。

### 表 C：历史基线记录（标注日期，已被新数据取代的已注明）

| 指标 | 历史实测值 | 测试日期与现状说明 |
| --- | --- | --- |
| 固定同图 TTFT / 整轮推理 | 16ms / 63~78ms | 12-28，同一张 640px 图重复请求命中图像缓存 |
| FastLoop 47 轮整圈决策 | 中位 246ms，95.7% <500ms | 12-28 专项测试（与表 B 的 241.3ms 口径一致） |
| 早期 L1 dry-run 整圈耗时 | 640px ~474ms；512px 439.9ms；慢脑负载稳态 ~494ms | 12-28 较早一次整圈干跑（含调度/节流与负载，巧合的是与表 A 慢脑满载 480ms 同档） |
| 点击冷却防连点 | 81 轮抑制 43 次，整圈中位 ~216ms | 12-28「开始游戏」静态画面（表 A 中冷却也在正常工作） |
| 双模型同驻显存占用 | 旧记 ~13.2GB | **已被表 A1 取代**：12-29 用当前 `expert-cache:1800` 配置实测总占用 14,835 MiB（含 ~1,965 MiB 桌面基线），峰值 15,428 MiB |
| 板子探测 / 单次点击下发 | 0.6s / 1.75s（修复前 2.7s / 5.75s） | 12-28 板子真实在线时锁竞争修复后实测（板子真实在线的耗时口径；本次板子离线未重测） |
| 满负荷快环下查询 `/fastloop` | 旧记 中位 0ms，最大 125ms | 已被表 A3 更新：12-29 快环+35B 双负载下中位 **1.1ms**、p99 **12.6ms** |
| 本地几何指令 → 板子 | 旧记 ~23ms | **已被表 A3 取代**：12-29 实测空闲 HTTP 全链路 1.18ms、运行+慢脑负载下 18.8ms |
| 板端连点 / 单次点击内置耗时 | ~1800 次/分钟 / 45ms（settle 20+hold 25） | 12-27 板端实测基线，本次板子离线未重测 |
| 取帧 + JPEG 编码（1280 宽 q82） | 37ms | 12-27 基线（不同于表 A 的 640px q78） |
| /act 批下发 / 单模型引擎解码 | 20~40ms / 150~263 tok/s | 12-27 单模型基线（35B 双并发+4B 同跑时实测吞吐见表 A2） |

**复现方式**：仓库内置了同一套全链路测试脚本 `tests/bench_fullchain.py`（自带本地板子 HTTP 桩和本机 `SendInput` 熔断保护），以及本次完整原始数据 `docs/benchmarks/fullchain-2026-12-29.json`。启动双引擎后执行 `python tests/bench_fullchain.py` 即可复跑。

---

## 组件

| 组件               | 职责                            |
| ---------------- | ----------------------------- |
| 对话控制台（DSH，:3080） | 自然语言交互入口；默认模型走 `:8080` 35B 慢脑 |
| DSH 插件（`dsh-plugin/lively-timeline`） | 注册 `lively_see` / `lively_act` / `lively_play` / `lively_play_stop` / `lively_reflex`；历史截图 `image/offload` 卸载；游戏驾驶插话旁路与喊停 |
| Lively（:5003）    | API bridge：感知、FastLoop 快环、执行仲裁、语音/时间轴      |
| 35B 慢脑引擎（:8080）    | `bin/basalt.exe`，双槽 512K 上下文，负责战略推理 |
| 4B 快脑引擎（:8081）     | `bin-4b/basalt.exe`（含 `qwen35`），单槽 8K 上下文，专供 FastLoop |
| 开发板桥（`board/tft_bridge.py`） | USB HID 键鼠注入，20ms 轮询消费指令，v2 SCALE=1.5 相对位移记账 |

### Lively core/ 模块

| 文件                                              | 职责                                                |
| ----------------------------------------------- | ------------------------------------------------- |
| `main.py`                                       | 入口：读环境变量、装配感知/决策/执行/FastLoop                               |
| `console2.py`                                   | HTTP API 服务（:5003），全部路由见 API 一览                   |
| `perception.py`                                 | dxcam 30fps 抓屏 + 帧差 + 帧序列                         |
| `vision_bridge.py`                              | 帧编码 JPEG、source/image 序列                          |
| `video_stream.py`                               | NVENC H.264 连续编码 → mp4 环形缓冲（模型 video 模态）          |
| `stream_sampler.py`                             | **通用降重采样**：5FPS 上限 + 8×4 网格帧差 + 历史窗口裁剪（0.5ms/帧）   |
| `engine.py`                                     | 引擎客户端：live 路由、图像注入                                |
| `workers.py`                                    | 主脑/工人/协调器：历史压缩触发比控制                               |
| `fast_loop.py`                                  | **快环核心**：动作码 DSL、L0 反射调度、VLM 规划、`basalt_url` 运行时切换、点击冷却、estop/abort、同手仲裁   |
| `reflex.py`                                     | **L0 ROI 视觉反射引擎**：`present`（模板出现触发一次）/ `change`（区域变化触发），纯本地零 token |
| `executor_desktop.py`                           | 桌面执行器 + 板子桥（`_board_probe_alive` 写成功即判活、消费确认窗口 ≤0.4s、轮询上限 1.5s） |
| `orchestrator.py` / `router.py` / `fastpath.py` | 编排/路由/快速通道（`coord_standby` 默认开启，coord 分支交快环）                                        |
| `timeline.py`                                   | 时间轴记录（timeline.jsonl）                             |
| `trigger.py`                                    | 屏幕变化触发器（diff ≥ 0.05 唤醒决策）                         |
| `voice_chat.py` / `tts2.py`                     | 语音对话（自适应 VAD 门限 + barge 计数修正）/ 合成                                           |
| `agent_tools.py`                                | 对话控制台侧工具定义（lively_see / lively_act）               |

### dsh-plugin/lively-timeline/ 安装

将该目录复制为 DSH 的 `packages/lively-timeline/`，并在 DSH 的 `cordis.patch.yml` 中确认包含：

```yaml
- insert:
    - id: lively-timeline
      name: 'lively-timeline'
```

同时把 `agent-default-model` 设为 `basalt` provider 下的 `Qwen4-35B-A3B-abliterated-NVFP4`（并确认 provider 的 `models` 数组里有该模型 ID，否则下拉框不显示）。

---

## API 一览（Lively :5003）

| 路由                     | 方法       | 用途                                       |
| ---------------------- | -------- | ---------------------------------------- |
| `/health`              | GET      | 健康检查                                     |
| `/frame`               | GET      | 当前屏幕帧（JPEG）                              |
| `/act`                 | POST     | 执行动作批次（分批直发，`verify:true` 可整批确认）         |
| `/events` `/broadcast` | GET/POST | SSE 事件流                                  |
| `/talk` `/voicechat`   | POST     | 对话/语音通道                                  |
| `/fastloop`            | GET/POST | **快环控制**（op=start/stop/config/say/submit/estop/reflex_add/reflex_remove/reflex_clear/reflex） |

### /act 动作格式

```json
{"actions": [
  {"action":"click","args":{"x":0.5,"y":0.9}},
  {"action":"key","args":{"keys":"d"}},
  {"action":"repeat","args":{"count":5,"interval":0.04,"cmds":[...]}},
  {"action":"click_here","args":{"count":5,"interval":0.03}},
  {"action":"pause","args":{"secs":0.2}}
]}
```

- 坐标 x,y 为 0~1 屏幕比例（也可传像素值）
- `pause`/`wait` 硬钳制 ≤0.5s；`repeat` 子动作递归转像素、count≤100、总预算 8s
- 板端执行：`repeat`/`click_here` 板端本地连点（实测 ~1800 次/分钟上限）

### /fastloop 用法（低延迟通道，推荐）

```bash
# 启动（指定 4B 快脑引擎，先 dry_run 看动作码安全验证）
curl -X POST http://127.0.0.1:5003/fastloop -H "Content-Type: application/json" \
  -d '{"op":"start","goal":"当前目标","policy":"关键规则放在前200字内","basalt_url":"http://127.0.0.1:8081","dry_run":true,"think":false,"max_tokens":48,"image_max_side":640,"max_actions":2,"interval_ms":150}'

# 确认无误后改实点：{"op":"config","dry_run":false}
# 下指令（对话中随时）：{"op":"submit","text":"点屏幕中心"}   （say 为同义别名）
# 急停（作废在途计划+掐断流式推理）：{"op":"estop"}
# 退出循环：{"op":"stop"}
# 查状态：GET /fastloop
```

- 明确几何指令本地直通（空闲经 HTTP 全链路中位 1.18ms、快环+慢脑满载中位 18.8ms），复杂语义走 4B VLM 规划
- **勿与其他驱动方式同时操作同一画面**（两个司机抢方向盘）；驾驶时调策略用再次 `start` 更新 `goal/policy`，微操急停交给 `estop`

---

## 板端桥协议

PC 写入指令文件 `tft_cmd.txt`，板端 `tft_bridge.py` 20ms 轮询消费：

```json
{"seq": 123456, "cursor": [x, y], "cmds": [
  {"type":"click","x":2000,"y":300},
  {"type":"move","x":1000,"y":500},
  {"type":"key","key":"d"},
  {"type":"click_here","count":10,"interval":0.02,"hold":0.015},
  {"type":"repeat","count":3,"interval":0.04,"cmds":[...]},
  {"type":"wait","secs":0.2}
]}
```

- 板端按**真实发出的 HID 位移**累加光标记账，避免记账漂移导致的空点
- 坐标换算系数与分辨率/DPI 绑定：换分辨率必须重新实测校准（参考值：2560×1440、DPI96、加速关闭时 1 个 HID MOVE count ≈ 1.5 物理像素，v2 `SCALE=1.5`）
- 落点精度实测：0.00 / 1.00 / 1.00 / 2.24 px
- 单次点击内置耗时 45ms（settle 20ms + hold 25ms）

---

## 快速开始

1. **装好运行环境**：Python 3.x（构建用 PyInstaller）、basalt 引擎（需同时编译 `bin/basalt.exe` 与含 `qwen35` 的 `bin-4b/basalt.exe`）、一块支持 USB HID 注入的开发板（或等价 HID 桥）、Node.js 版 DSH。
2. **准备两份引擎配置**（模型路径按本机实际修改）：
   - `basalt_config-fastloop-4b.json`（4B 快脑，端口 8081）：
     ```json
     {
       "version": 2,
       "models": [{
         "model": "D:/models/Qwen3.5-4B-NVFP4.basalt",
         "alias": "Qwen3.5-4B-Fast",
         "gpu": "0", "kv": "int8", "vision": "dynamic",
         "max-context": 8192, "fit-max-tokens": true, "max-running": 1
       }],
       "engine": {
         "vram-reserve-mib": 512, "prefill": "auto:4096", "spec": 4,
         "adapt-every": 1, "prompt-cache-root": 32, "reasoning-budget-tokens": 256
       },
       "server": { "host": "127.0.0.1", "port": 8081, "request-lines": true, "open": false }
     }
     ```
   - `basalt_config-lively.json`（35B 慢脑，端口 8080）：
     ```json
     {
       "version": 2,
       "models": [{
         "model": "D:/models/Qwen4-35B-A3B-abliterated-NVFP4.basalt",
         "alias": "Qwen4-35B-A3B-abliterated-NVFP4",
         "gpu": "0", "kv": "int8", "vision": "dynamic",
         "max-context": 524288, "fit-max-tokens": true, "max-running": 2
       }],
       "engine": {
         "kv-resident": 20480, "expert-cache": 1800, "vram-reserve-mib": 512,
         "resident-experts": true, "ram-reserve-mib": 512,
         "prefill": "auto:16384", "prefill-cpu-share": 0.6,
         "spec": 8, "adapt-every": 1, "adapt-swaps": 160,
         "reasoning-budget-tokens": 65536, "prompt-cache-root": 32
       },
       "server": { "host": "127.0.0.1", "port": 8080, "request-lines": true, "open": false }
     }
     ```
3. **部署 Lively 与插件**：
   ```bash
   # 开发模式直接跑（若不走 DSH lively_play，想默认连 4B 可设环境变量 LIVELY_FASTLOOP_URL=http://127.0.0.1:8081）
   python core/main.py
   # 或构建单文件（在 core/ 下用 PyInstaller）
   pyinstaller Lively.spec
   ```
   把 `dsh-plugin/lively-timeline/` 放到 DSH `packages/` 下并启用；确认 DSH `agent-default-model` 指向 35B。
4. **一键启动**：运行 `START-LIVELY.cmd`（停旧 :8080/:8081 → **先起 4B :8081 并等就绪** → 再起 35B :8080 并等就绪 → Lively.exe → 开发板桥自检 → DSH）。路径和开发板 IP 都可通过环境变量覆盖（如 `set LIVELY_BOARD_IP=192.168.1.x`）。
5. **开始驱动**：在 DSH 里直接说「玩云顶」，35B 会调用 `lively_play` 把实时操作交给 4B 快环；想停就说「停止游戏」或调用 `lively_play_stop`。

> 注意：启动脚本默认会停掉占用 :8080 / :8081 的旧引擎进程；与其他服务共用显卡或端口时请手动管理。

---

## 已知限制

1. **4B 坐标精度边界**：4B 在部分按钮上存在水平方向 grounding 偏移（实测个别按钮偏左约 0.07 屏宽 / ~180px）。可调高 `image_max_side`（448~960）或用 `lively_reflex` 模板匹配兜底关键按钮。
2. **`policy` 长度上限 200 字符**：FastLoop 拼 prompt 时只取 `policy[:200]`，`goal` 完整保留。策略请精炼、硬规则放前面。
3. **点击冷却对「第一次就点偏」的影响**：1.2s 内同位置重试会被跳过（反馈文本会告知模型），需要模型换坐标或等冷却结束再试。
4. **快环动作持久化**：FastLoop 单轮动作只保存在内存近期历史（进程退出即失），不写入 `timeline.jsonl`；事后复盘查运行中的 `GET /fastloop` 或板端 `bridge_log.txt`。
5. **板端 `bridge_log.txt` 体积**：板子 HTTP 读文件接口只返回开头约 2.9MB；日志写满后按「读日志行数增长」判断消费会失效。请定期在板端清空/轮转日志（新探测逻辑已不再依赖它判活）。
6. **单卡算力争抢与真实周期上限（12-29 全链路实测）**：双模型分引擎只隔离了 KV 缓存，没有隔离 GPU 算力。当 35B 处于连续长思考高负载时，快环全链路中位从 257ms 升到 480ms（p95 603ms，<500ms 占 63.2%）；150ms 的 `interval_ms` 是下限目标，实际周期受推理耗时约束（空闲约 288ms/轮，慢脑满载约 515ms/轮）。显存峰值 15,428 MiB，16GB 卡上余量不足 1GB，不宜再给慢脑塞超大尺寸图片或叠第三个模型。
7. **长会话上下文膨胀与板端并发**：慢脑会话过长会拖慢 prefill，实时操作一律交快环；同一时刻只让一个驱动写板子指令文件；换分辨率/DPI 必须重校 `SCALE`；避免重复启动多个 Lively 实例。

---

## 致谢

Lively 站在这些开源项目的肩膀上，在此逐一感谢：

### 核心组件

- **[Basalt](https://github.com/jesdga95/basalt)** — 本地 LLM/VLM 推理引擎（基于 [Strata](https://github.com/Niko1221/Strata)、[ggml](https://github.com/ggml-org/ggml) / [llama.cpp](https://github.com/ggml-org/llama.cpp)），Lively 的 VLM 决策层直接构建在其分支 [`lxh999/basalt-live-routes`](https://github.com/lxh999/basalt/tree/lxh999/basalt-live-routes) 之上（live 路由 + 图像注入 + 双引擎 `qwen35` 架构适配）。
- **[DeepSeek Harness (dsh)](https://github.com/deepseek-ai/deepseek-harness)** — 对话控制台（:3080），Lively 的自然语言交互入口，`lively_see` / `lively_act` / `lively_play` 等工具注册于其上。
- **[Qwen4-35B-A3B](https://huggingface.co/Qwen)** — 慢脑视觉大模型（MoE，A3B 激活）。
- **[Qwen3.5-4B](https://huggingface.co/Qwen)** — 快脑轻量视觉大模型，独立跑在 `:8081` 支撑毫秒级实时动作决策。

### 感知 / 语音

- **[dxcam](https://github.com/ra1nty/DXcam)** — Windows 屏幕捕获（30fps 抓屏），Lively 的感知层基础。
- **[PyAV](https://github.com/PyAV/PyAV)** / **[FFmpeg](https://ffmpeg.org/)** — NVENC H.264 连续视频编码（模型 video 模态）。
- **[SoundDevice](https://python-sounddevice.readthedocs.io/)** — 麦克风音频采集。
- **[webrtcvad](https://github.com/wiseman/py-webrtcvad)** — 语音活动检测（VAD）。
- **[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)** — 离线语音识别（Paraformer / SenseVoice 模型）。
- **[faster-whisper](https://github.com/SYSTRAN/faster-whisper)** — ASR 兜底解码。

### 运行 / 构建

- **[NumPy](https://numpy.org/)** — 数组运算（帧差计算、ROI 模板匹配、音频处理）。
- **[Pillow](https://python-pillow.org/)** — 图像编解码。
- **[PyInstaller](https://pyinstaller.org/)** — 单文件 exe 打包。
- **[comtypes](https://github.com/enthought/comtypes)** — Windows COM 调用（桌面执行层）。

---

## License

Apache License 2.0（见 LICENSE 文件）
