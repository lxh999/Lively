# Phase 5 离线改造报告：FastLoop 早停、滑窗吞吐与 4B 配置

> 日期：2027-01-02  
> 归属：Agent C（Phase 5）。仅修改本任务允许的 `core/fast_loop.py`、`START-LIVELY.cmd`、`basalt_config-fastloop-4b.json`，并新增离线 mock 脚本/本报告/运行产物。  
> **重要诚实声明：本次没有启动或压测真实 4B 引擎，也没有重打包或替换 `Lively.exe`。以下 `cycles_per_min`、p50/p95/p99、动作完整率均为进程内 mock 或合成时间戳结果，只能证明代码逻辑，不能等同于真实 4B 推理达标。真实 `cycles_per_min ≥ 300`、p50 `total_ms ≤ 200ms`、超时率 `<1%`、动作合法率仍需用户批准后的双引擎与 `dry_run:false` 实跑验收。**

---

## 1. 进度表

| 项目 | 状态 | 证据/说明 |
|---|---:|---|
| Phase 5 离线代码改造 | **100%** | 早停、60s 滑窗、超时不计有效轮、状态字段扩展、4B 配置与启动地址均已改；Python AST 解析通过。 |
| 离线 mock 验证 | **100%** | `tools/phase5_mock_bench.py` 退出码 0，`all_logic_checks_passed=true`；结果见 `runs/phase5_20270102/phase5_mock_result.json`。 |
| 备份 | **100%** | 三个修改前文件均已保存为 `.bak-phase5-20270102`，未覆盖已有备份。 |
| 生产 `v3_log.jsonl` 哈希 | **未变** | 测试前后 SHA256 均为 `4F46A941...E3ACF49B`，长度 7,440,618。 |
| 生产 `timeline.jsonl` 哈希 | **发生外部追加，不能宣称未变** | 测试前 `7A5CD98B...DEBDFC6C4`，测试后 `D5FBA1DD...270AC2E3ED85`；mtime 从 05:35:09 变为 05:38:10。只读检查发现两个 03:37 启动的旧版 `Lively.exe`（PID 63748/86668）仍在写 `kind=screen` 帧差异事件。本次 mock 使用 `FakeApp.tl=None`，不启动 `_run`、不抓屏、不写 timeline；新增代码也未在旧 exe 中运行。未停止/重启该进程（遵守禁止启停真实服务约束）。 |
| 真实 4B/35B 双引擎验收 | **未开始，待用户批准** | 未启动 `:8081`/`:8080`，未执行 `START-LIVELY.cmd`（该脚本会 kill 现有引擎和 Lively.exe）。 |
| `Lively.exe` 备份与 PyInstaller 重打包 | **未执行，待用户批准** | 当前根目录 exe 仍是 2026-12-30 09:34:15、147,463,751 字节；未创建 `Lively.exe.bak-before-300rpm-20270102`。 |
| 60s `dry_run:false` 实跑验收 | **未执行，待用户批准** | 需在驱动停止、无鼠标抢占、且有安全验收动作/场景的窗口执行。 |

**Agent C 本阶段工作量估计：约 70%。** 剩余 30% 是必须由用户授权的真实引擎启动、exe 重打包、实盘/安全动作下发和 60s 稳态统计；这些不能用离线数字替代。

---

## 2. 改动清单与行号

行号以修改后的当前工作区为准；“修改前”为备份文件中的近似行号。

### 2.1 `core/fast_loop.py`

备份：

- `D:\workbuddy\2026-12-21-16-31-09\Lively\core\fast_loop.py.bak-phase5-20270102`
- 修改后大小约 64,032 字节；备份大小 52,900 字节。

| 内容 | 修改前位置 | 修改后位置 | 说明 |
|---|---:|---:|---|
| 新增 `math`、`urllib.error` 导入 | L24–L31 | **L24–L31** | 仅标准库，无新第三方依赖。 |
| System prompt 增加结束标记约定 | L55–L63 | **L57–L67** | 要求完整动作或 JSON 数组后追加 `|`，并说明标记不参与动作解析。 |
| 结束标记、窗口常量、百分位函数、跨 chunk SSE 行缓冲 | 无 | **L69–L102** | `FASTLOOP_END_MARKER="|"`、`FASTLOOP_WINDOW_S=60.0`；`_percentile()` 使用 nearest-rank；`_sse_data_lines()` 按字节缓冲，正确处理 UTF-8 多字节字符被 TCP/SSE 分块截断。 |
| 新增累计/滑窗字段 | `cycles/ops` 等约 L201–L212 | **L241–L262** | `cycles_total`、`completed_cycles_total`、`timeouts_total`、`started_mono`、`_valid_cycle_win`、`_timeout_win`。 |
| `start()` 重置新计数 | 约 L296–L305 | **L346–L361** | 每次启动清空有效/超时窗口和单调时钟。 |
| 滑窗速率与记录函数 | `_ops_per_min_locked()` 约 L373–L379 | **L429–L473** | `_rate_span_locked()`、`_trim_cycle_windows_locked()`、`_window_rate_locked()`、`_record_completed_cycle_locked()`、`_record_timeout_cycle_locked()`。 |
| `/fastloop` 状态字段扩展 | `_status_under_lock()` 约 L381–L428 | **L475–L549** | 保留原字段；`cycles_per_min` 改为近 60s 非超时完成轮速率；新增 `cycles_total`、`completed_cycles_total`、`timeouts_total`、`timeouts_per_min`、`timeout_rate`、`valid_cycles_in_window`、`timeouts_in_window`、`cycle_window_s`、`valid_samples`、`p50/p95/p99_total_ms` 等。 |
| 延迟统计增加 p50/p95/p99 | `_summ()` 约 L430–L439 | **L551–L563** | `mean/median/max/last` 保留，新增 `p50/p95/p99`。 |
| 超时轮记账 | `except _DecideTimeout` 约 L649–L655；超时结算约 L699–L709 | **L771–L781、L822–L838** | 超时仍保留在 `cycles`/`cycles_total`/`hist` 用于排查，但进入 `_timeout_win`，**不进入 `_valid_cycle_win`，不计入新的 `cycles_per_min`**。 |
| 有效完成轮记账 | 成功结算约 L735–L748 | **L843–L881** | 非超时正常路径增加 `completed_cycles_total`、有效窗口时间戳和显式 `"timeout": False`。 |
| 请求体显式 `stop` | payload 约 L815–L820 | **L947–L962** | 新增 `"stop": ["|"]`；保留 `stream:true`、`chat_template_kwargs.enable_thinking=false`、session/header 等原协议字段。若旧引擎返回 400 且错误体包含 `stop`，移除该字段后重试一次；其他错误不吞。 |
| 流式读取与早停 | `for raw in resp` 约 L841–L860 | **L971–L1016** | 使用 `_sse_data_lines()`；每个 content delta 累积后调用 `_is_complete_action_output()`，命中即 `break`，`finally` 关闭 response。未命中时仍读至 `[DONE]`，保持原兼容路径。 |
| 完整动作判定 | 无；`_parse()` 原在约 L925 | **L1081–L1148** | `_count_complete_action_codes()` 统计可解析 DSL/JSON 动作并单独识别无操作 `N`；`_is_complete_action_output()` 支持：显式行尾/结束标记/终止标点、闭合 JSON 对象或数组、达到动作数上限。 |

### 2.2 状态字段语义（重要）

为避免破坏旧仪表盘，**没有删除或改变 `cycles` 的累计含义**：

- `cycles` / `cycles_total`：累计终止决策轮，包含有效完成轮和看门狗超时轮；被新指令取代的 stale 轮仍按原逻辑计入 `dropped_stale`，不计入 `cycles`。
- `completed_cycles_total`：累计非超时、进入正常结算路径的完成轮（包括执行被冷却抑制、执行未确认、动作数为 0 的 `N` 等已完成决策周期）。
- `cycles_per_min`：**近 60 秒滑动窗口内的有效完成轮数 × 60 / 窗口秒数**。启动未满 60s 时，分母为已运行秒数（最少 1s）；稳态 60s 后分母固定 60s。
- `timeouts_per_min`：近 60s 超时轮速率；`timeout_rate` 为累计超时 / `cycles_total` 的百分比。
- `n_samples` 仍为最近 `hist` 条数（含超时）；新增 `valid_samples` 只统计非超时条目。
- `total_ms`、`decision_ms` 默认改为有效完成轮统计；旧的全量口径分别保留为 `total_ms_all`、`decision_ms_all`。超时延迟保留在 `timeout_ms` 和带 `"timeout": true` 的 `hist` 条目中。
- `hist` 仍只保留最近 300 条，因此接口里的 p50/p95/p99 是最近 300 轮的延迟分布；吞吐窗口使用独立时间戳列表，不受 hist 截断影响。

### 2.3 早停安全边界

多动作 DSL 中，第一个坐标完整后可能还有 `; K e`。因此不能仅凭“当前已经能解析出一个动作”就无条件关闭响应；实现采用以下安全条件：

1. 已出现明确行尾、结束标记 `|`、终止标点；或
2. JSON 对象/数组已完整闭合，且尾部只有空白、代码围栏或结束标记；或
3. 已达到本次允许的动作数上限（当前 prompt 最多 2 个动作；`max_actions=1` 时单个完整动作可立即结束）；或
4. 对无操作 `N`，在行尾/结束标记等明确终止位置识别，避免把尚未结束的多动作输出误判为完成。

若模型不输出 `|`、不换行且 `max_actions=2` 只生成一个动作，客户端不会提前截断，仍等待自然结束/`[DONE]`；这是为了不丢失第二个动作的保守行为。真实 4B 对 `|` 约定的遵从率需在实跑中确认。

### 2.4 `START-LIVELY.cmd`

备份：

- `D:\workbuddy\2026-12-21-16-31-09\Lively\START-LIVELY.cmd.bak-phase5-20270102`

修改：

- 修改前：`BASALT4B_EXE` 后直接是 `LIVELY_EXE`（原 L27–L28）。
- 修改后：**L27–L31**：

```bat
set "BASALT4B_EXE=D:\basalt\src\basalt\bin-4b\basalt.exe"
REM Phase5: FastLoop only uses the local 4B engine on :8081. Do NOT point
REM LIVELY_BASALT_URL (:8080 35B slow brain) at this address.
set "LIVELY_FASTLOOP_URL=http://127.0.0.1:8081"
set "LIVELY_EXE=D:\workbuddy\2026-12-21-16-31-09\Lively\Lively.exe"
```

只新增快环地址，没有设置或修改 `LIVELY_BASALT_URL`；35B 慢脑仍使用原 `:8080` 配置。`fast_loop.py` 原有优先级为：运行时 `basalt_url` 配置 > `LIVELY_FASTLOOP_URL` > 构造默认值，因此启动脚本环境变量可在未显式传 URL 时生效。

### 2.5 4B 配置

备份：

- `D:\basalt2\config\basalt_config-fastloop-4b.json.bak-phase5-20270102`

修改：

| 字段 | 修改前 | 修改后 | 当前行 |
|---|---:|---:|---:|
| `models[0].max-context` | 8192 | **2048** | **L10** |
| `engine.vram-reserve-mib` | **512** | **512（已满足，未产生数值 diff）** | **L16** |

其余字段保持不变，包括 `kv:"int8"`、`vision:"dynamic"`、`max-running:1`、`server.port:8081` 等。JSON 已用 Python 解析通过。

### 2.6 新增离线验证脚本

- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tools\phase5_mock_bench.py`
- 结果：
  - `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\runs\phase5_20270102\phase5_mock_result.json`
  - `...\last-run-stdout.json`
  - `...\production-hashes-before.txt`
  - `...\production-hashes-after.txt`

脚本只启动 `127.0.0.1:0` 临时 mock SSE 服务；FastLoop 使用 `FakeVision`，不抓真实屏幕、不连 `:8080/:8081`、不调用真实板端执行器；并把真实驱动探测替换为 `False`。

---

## 3. Mock 验证命令与输出数字

### 3.1 复现命令（PowerShell 7）

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
& "D:\DSH\tmp\p2venv\Scripts\python.exe" `
  "D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tools\phase5_mock_bench.py"
```

实际退出码：**0**；结果文件中：

```json
"real_engine_used": false,
"real_inference_accepted": false,
"all_logic_checks_passed": true
```

### 3.2 流式早停与多字节 SSE

mock 让服务端在首个完整点击动作后继续发送约 11 个词法块、每块延迟 30ms。

```json
"early_stop": {
  "elapsed_ms": 139.0,
  "decision_ms_returned": 138.8,
  "ttft_ms": 15.9,
  "raw": "C 0.50 0.50",
  "action_count": 1,
  "request_stop": ["|"],
  "request_stream": true,
  "request_enable_thinking": false,
  "passed": true
},
"multibyte_sse": {
  "decoded": "中",
  "passed": true
}
```

解释：客户端在完整动作解析后关闭连接，未等待 mock 设计的后续长流和 `[DONE]`。**139ms 是本地 mock 调度/HTTP 开销，不是真实 4B 首 token 或整轮延迟。**

### 3.3 超时与看门狗

慢响应 mock 延迟 300ms，客户端 `deadline_ms=80`：

```json
"timeout": {
  "timed_out": true,
  "elapsed_ms": 90.0,
  "error": "decision > 80ms"
}
```

### 3.4 低 `max_tokens` 动作完整率（合成词法代理）

每档 20 个混合样本：DSL 单/双动作、紧凑 JSON 单对象/动作数组。token 数按空白、字母数字和标点的正则词法块估算，**不是 Qwen/BPE 真实 tokenizer**；数字与标点可能被真实 BPE 拆成更多 token。样本中最大词法块数为 43，中位数为 5。

| `max_tokens_proxy` | 结构完整数 | 结构完整率 | 解析出预期动作数 | 解析完整率 | 解析截断率 |
|---:|---:|---:|---:|---:|---:|
| 4 | 3/20 | **15.0%** | 3/20 | **15.0%** | 85.0% |
| 8 | 12/20 | **60.0%** | 12/20 | **60.0%** | 40.0% |
| 12 | 16/20 | **80.0%** | 16/20 | **80.0%** | 20.0% |
| 16 | 16/20 | **80.0%** | 16/20 | **80.0%** | 20.0% |
| 24 | 18/20 | **90.0%** | 18/20 | **90.0%** | 10.0% |
| 32 | 18/20 | **90.0%** | 18/20 | **90.0%** | 10.0% |
| 48 | 20/20 | **100.0%** | 20/20 | **100.0%** | 0.0% |

该表只能说明：截断发生时解析器会正确判为不完整，且紧凑 DSL/JSON 在合成预算下的表现随预算上升；**不能证明真实 4B 在 `max_tokens=28/32/48` 下的动作合法率，也不能替代 50 轮真实动作抽样。**

### 3.5 滑窗、超时排除与延迟分布

#### 1 秒部分窗口

5 个 100ms 有效轮 + 1 个 500ms 超时轮：

```json
"partial_1s": {
  "valid_completed": 5,
  "cycles_total": 6,
  "timeouts": 1,
  "cycles_per_min": 300.0,
  "timeouts_per_min": 60.0,
  "window_s": 1.0,
  "passed": true
}
```

#### 60 秒窗口过期

10 个旧轮次后虚拟时间前进到 61s：

```json
"window_expiry": {
  "cumulative_cycles": 10,
  "valid_in_window": 0,
  "cycles_per_min": 0.0,
  "passed": true
}
```

#### 最近 60s 窗口

过期后新增 3 个有效轮和 1 个超时轮：

```json
"recent_60s": {
  "valid_in_window": 3,
  "timeouts_in_window": 1,
  "cycles_per_min": 3.0,
  "timeouts_per_min": 1.0,
  "passed": true
}
```

#### 600 轮合成延迟画像

598 个有效轮使用固定随机种子生成 60–140ms 均匀延迟，另注入 2 个 500ms 超时；虚拟总时长 60.8s：

```json
"latency_profile": {
  "synthetic_completed_rounds": 598,
  "synthetic_timeouts": 2,
  "virtual_elapsed_s": 60.8,
  "cycles_per_min": 590.0,
  "valid_cycles_in_window": 590,
  "timeouts_per_min": 2.0,
  "timeout_rate_pct": 0.33,
  "p50_ms": 100.3,
  "p95_ms": 135.9,
  "p99_ms": 138.8,
  "median_ms": 100.4,
  "status_total_ms": {
    "mean": 100.0,
    "median": 100.3,
    "p50": 100.3,
    "p95": 135.9,
    "p99": 138.8,
    "max": 139.9,
    "last": 67.0
  },
  "steady_rate_by_median_period_per_min": 597.5
}
```

其中 `cycles_per_min=590` 是因为统计时刻为 60.8s，滑窗只保留最后 60s 内的约 590 个有效时间戳。**这些数字是人为构造的延迟分布，不是真实 GPU、抓帧、JPEG 编码、网络、模型 decode、板端下发和执行耗时；不能作为 `≥300 轮/分` 的验收证据。**

---

## 4. 未做项与用户批准后的真实验收步骤

以下操作本次**均未执行**，且不自动重试/轮询：

1. 不启动、停止或重启 `Lively.exe`、4B `:8081`、35B `:8080`、驱动或任何服务；不开 cron/定时轮询。
2. 不运行 PyInstaller，不替换 `Lively.exe`。
3. 不做真实网络推理压测，不发真实鼠标动作。
4. 不修改 `D:\DSH\tftbot\driver_v3.py`、`D:\DSH\packages\lively-timeline\index.js`、Agent A/B 文件或其他冻结文件。

### 4.1 批准后先备份并打包

当前根目录 exe：

- `D:\workbuddy\2026-12-21-16-31-09\Lively\Lively.exe`
- 大小 147,463,751，mtime 2026-12-30 09:34:15。
- 尚未创建要求的备份。批准执行时建议：

```powershell
Copy-Item -LiteralPath `
  'D:\workbuddy\2026-12-21-16-31-09\Lively\Lively.exe' `
  -Destination `
  'D:\workbuddy\2026-12-21-16-31-09\Lively\Lively.exe.bak-before-300rpm-20270102'
```

现有 spec：

- `D:\workbuddy\2026-12-21-16-31-09\Lively\core\Lively.spec`
- 入口为 `core/main.py`，`pathex` 包含 `core` 与 `D:\Skydive`，`hiddenimports` 已包含 `fast_loop`。

建议从 `core` 目录执行既有打包方式：

```powershell
cd 'D:\workbuddy\2026-12-21-16-31-09\Lively\core'
& 'D:\DSH\tmp\p2venv\Scripts\python.exe' -m PyInstaller .\Lively.spec --noconfirm
```

打包产物预期在 `core\dist\Lively.exe`（2026-12-28 曾有一个 147,499,631 字节的旧产物）。确认构建成功后，再按项目既有发布流程复制/替换根目录 exe；替换前必须确认当前 Lively 进程已按用户授权停止。

### 4.2 批准后按 4B → 35B 顺序启动

可直接运行已修改的 `START-LIVELY.cmd`，但需明确：该脚本会 kill `:8080`、`:8081` 现有监听进程和 `Lively.exe`，并尝试启动 DSH 与板端 bridge；因此必须在用户明确批准重启后执行。

也可手动按顺序：

```powershell
# 1) 4B 先启动
& 'D:\basalt\src\basalt\bin-4b\basalt.exe' serve `
  --config 'D:\basalt2\config\basalt_config-fastloop-4b.json'

# 2) 确认 4B 模型和端口
curl.exe -s http://127.0.0.1:8081/v1/models
curl.exe -s http://127.0.0.1:8081/health

# 3) 4B ready 后再启动 35B（沿用原 Lively 配置）
```

真实验收前确认：

- `GET http://127.0.0.1:8081/v1/models` 返回 `Qwen3.5-4B-Fast`；
- `GET http://127.0.0.1:5003/fastloop` 的 `basalt_url` 为 `http://127.0.0.1:8081`；
- 云顶驱动 `driver_v3.py` 与看门狗保持停止；若后续用户明确允许实盘，再按用户指令启动。

### 4.3 60 秒真实快环验收

`dry_run:false` 会真实下发板端动作；只能在用户批准的安全桌面/木桩/明确无有害后果场景，或已完成 Phase 3 动作回执与鼠标互斥的受控对局中执行。建议参数扫描沿用审计方案：

```powershell
# 方案 A：512px / 32 tokens / 2 actions
$bodyA = @{
  op = 'start'
  goal = '当前为受控验收场景；只执行明确安全的验收动作。'
  interval_ms = 50
  dry_run = $false
  max_tokens = 32
  image_max_side = 512
  max_actions = 2
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri 'http://127.0.0.1:5003/fastloop' `
  -Method Post -ContentType 'application/json' -Body $bodyA
```

```powershell
# 方案 B：448px / 28 tokens / 1~2 actions
$bodyB = @{
  op = 'config'
  interval_ms = 50
  dry_run = $false
  max_tokens = 28
  image_max_side = 448
  max_actions = 1
} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri 'http://127.0.0.1:5003/fastloop' `
  -Method Post -ContentType 'application/json' -Body $bodyB
```

早停生效后的 C 组可在 `24~32` token 区间调参，但不得低于 `_apply_cfg()` 当前硬下限 16；`interval_ms` 不得低于 50。

连续稳态 60s 后读取：

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:5003/fastloop' -Method Get
```

准出门禁：

- `cycles_per_min ≥ 300`；
- `total_ms.p50` 或顶层 `p50_total_ms ≤ 200ms`，同时记录 p95/p99/mean；
- `timeouts_per_min` / `timeout_rate` 满足超时率 `<1%`；
- `valid_samples` 与实际有效轮数一致；
- 抽样最近 50 条 `last_actions`/日志，动作码合法率 100%，无截断 JSON、无杂牌误买/误卖等业务动作；
- 若 `dry_run:false` 实盘下发，还需核对板端回执、鼠标独占和驱动停止状态。

若使用 `lively_play` DSH 工具入口而不是直接 HTTP `/fastloop`，当前 `D:\DSH\packages\lively-timeline\index.js` 的 `max_tokens:48` 与图像尺寸夹限仍未改；本任务未获授权修改该 DSH 冻结文件。直接 HTTP 验收不需要该改动。

---

## 5. 风险与未验证项

1. **真实 4B 输出遵从度未知。** `|` 结束标记、单行 DSL、JSON 闭合和 stop 支持均只做了离线 mock/兼容处理。若模型不输出标记，单动作多动作场景可能仍等 EOS；这不会造成错误动作，但早停收益可能低于预期。
2. **`stop` 兼容降级只覆盖 HTTP 400 且错误体含 `stop`。** 若引擎以 200 响应但忽略未知字段，不会报错；此时依赖客户端结构判定。若错误码/错误文本不同，请求会按原异常路径失败，需要在真实启动日志中确认。
3. **真实 tokenizer 与 mock 不同。** 合成词法计数不能证明 `max_tokens=28/32/48` 的截断率；JSON 嵌套参数、数字位数和中文 key 的 BPE 长度都可能更长。真实验收应同时统计 `last_actions` 解析失败、截断原始文本和动作合法率。
4. **窗口速率的启动分母是主动选择。** 未满 60s 时按已运行秒数折算；若验收要求严格固定“最近 60s 内事件数 / 60”，则启动初期可能显示更低速率。稳态 60s 后两种口径一致。
5. **`timeline.jsonl` 不是本次测试脚本写入。** 已确认是旧 Lively 进程的屏幕帧事件；但测试前后哈希确实变化，若验收要求严格“测试窗口内任何生产状态文件零写入”，需要在用户批准后停止旧 Lively 再测，或把 Lively 数据目录/日志路径整体隔离。本次未被授权停止该进程。
6. **未做真实双引擎显存与并发测试。** 4B 上下文降到 2048、预留 512MiB 是配置层面的调整；实际 KV 显存、35B 共存、图像尺寸和编码耗时仍需按 GOALS 的独立验收窗口测量。
7. **未更新 `CHANGELOG.md`。** 本任务允许文件清单未包含它；如需写入变更日志，应由主代理或另行授权后处理。

---

## 6. 最终交付路径

修改/新增：

- `D:\workbuddy\2026-12-21-16-31-09\Lively\core\fast_loop.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\START-LIVELY.cmd`
- `D:\basalt2\config\basalt_config-fastloop-4b.json`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\tools\phase5_mock_bench.py`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\reports\phase5_report.md`
- mock 产物目录：`D:\workbuddy\2026-12-21-16-31-09\Lively\tft_pc_agent\runs\phase5_20270102\`

备份：

- `D:\workbuddy\2026-12-21-16-31-09\Lively\core\fast_loop.py.bak-phase5-20270102`
- `D:\workbuddy\2026-12-21-16-31-09\Lively\START-LIVELY.cmd.bak-phase5-20270102`
- `D:\basalt2\config\basalt_config-fastloop-4b.json.bak-phase5-20270102`

---

## 附：Phase 5 真实验收（2027-01-02 06:47~07:05，RTX 5070 Ti 16GB，真实 4B / 35B / 重打包 Lively.exe）

### 环境与步骤（实际执行）
1. 4B 在 35B 驻留时直启失败：`serve-fastloop-4b.log` 显示 KV 需 206 MiB / 可用 0 MiB（35B 占 12.3GB）。按授权顺序：停旧 Lively.exe(63748/86668) 与 35B(:8080) → 先起 `bin-4b\\basalt.exe serve --config basalt_config-fastloop-4b.json`，`:8081/health loaded=true n_ctx=2048`（GPU 用 6.9GB）→ 再起 35B `bin\\basalt.exe serve --config basalt_config-lively.json` → `:8080/health loaded=true`（GPU 15420/16303 MiB）。
2. 备份 `Lively.exe` → `Lively.exe.bak-before-300rpm-20270102`（147,463,751 B）；用 `core\\Lively.spec` + workbuddy 默认 venv PyInstaller 以改后 core 重打包（`core\\dist\\Lively.exe`，292,784,989 B，含新 `fast_loop.py`），复制覆盖根 `Lively.exe`；日志 `Lively\\logs\\build_20270102*.log`、`logs\\lively-300rpm-20270102.*.log`。
3. 以 `LIVELY_FASTLOOP_URL=http://127.0.0.1:8081`、`LIVELY_DIFF=0.05` 启动新 Lively.exe（pid 59424）：`:5003/fastloop` 返回 `basalt_url=http://127.0.0.1:8081`、`dry_run=false`。
4. 板端桥接：原 `tft_bridge.py` 已死（`script_running=false`）；按 `board_exec.revive_bridge` 同法 `stop → start {"filename":"tft_bridge.py"}` 复启（bridge pid 1173229，`tft_state.txt cmds_done` 正常递增，cmd_errors 0）。
5. 真实画面说明：TFT 客户端在前台显示「对局结算（第七名）」页，但**非对局中**。为安全起见用 Chrome 置顶窗口（`SetWindowPos TOPMOST`）显示本地 `safe_scene.html`（纯静态、无可点控件），`,/frame` 确认抓到的正是该安全页；策略限定只输出 `M 0.50 0.45`（板端仅鼠标 move，无点击）或 `N`；监控线程每 0.8s 读 `last_actions`，发现非 move 动作立刻 estop（全程 0 次触发）。
6. 脚本 `tools/phase5_real_bench.py`：每档 `stop → start(dry_run:false, interval_ms=50, max_actions:1, deadline_ms=500, think:false, keep_alive:true, temperature:0.1, basalt_url=:8081)`，跑 75s 取稳态末 `/fastloop` 快照；产物 `runs/phase5_real_20270102/real_bench.json` + `real_bench.log`。

### 结果（dry_run:false，6 档全部通过）

| image_max_side | max_tokens | cycles_per_min | ops_per_min | ops_total | 板端 cmds_done 增量 | p50 total_ms | p95 | p99 | timeout_rate | 判定 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 448 | 28 | **564.0** | **564.0** | 747 | +747 | **90.5** | 124.5 | 183.7 | 0.0% | ✅ |
| 448 | 32 | **563.0** | **563.0** | 751 | +751 | **89.8** | 124.9 | 200.1 | 0.0% | ✅ |
| 448 | 48 | **554.0** | **554.0** | 741 | +741 | **90.2** | 160.4 | 232.3 | 0.0% | ✅ |
| 512 | 28 | **529.0** | **529.0** | 708 | +708 | **95.4** | 135.7 | 214.5 | 0.0% | ✅ |
| 512 | 32 | **514.0** | **514.0** | 693 | +693 | **105.6** | 134.7 | 199.8 | 0.0% | ✅ |
| 512 | 48 | **541.0** | **541.0** | 712 | +712 | **92.0** | 124.5 | 196.9 | 0.0% | ✅ |

- 达标线（≥300 轮/分、p50≤200ms、超时率<1%）**6 档全部满足**；最佳 448/28：564 轮/分、p50 90.5ms、p95 124.5ms、17.7ms/轮余量（周期 105.5ms）。
- 动作合法率：监控采样 99~100 次/档全部为 `move`（共 594 次 move、0 非 move、0 被 `clicks_suppressed`；`last_error` 全空）；`ops_total` 与板端 `tft_state.cmds_done` 增量**逐档完全相等**（→ 每个 op 都真实经 board 下发通道执行）。
- `dry_run=false`、`basalt_url=http://127.0.0.1:8081`、`interval_ms=50`、`max_actions` 生效（启动配置）。
- 口径声明：**非对局画面**（静态安全页）的 dry_run:false 动作门+快环延迟验收；对局内的画面复杂度/动作序列延迟未在此次验证；未做任何对局内点击。

### 恢复状态
35B :8080 + 4B :8081 + 新 Lively.exe :5003 均在线运行；fastloop 已 `stop`（保持 idle）；board bridge 运行中（pid 1173229）；旧 driver_v3 未启动。
