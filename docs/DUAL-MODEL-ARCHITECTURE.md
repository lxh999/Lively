# Lively 双模型架构说明（35B 慢脑 + 4B 快环）

> 适用版本：2026-12-29 起的主线（`START-LIVELY.cmd` 双引擎启动版）
> 核心思想：**战略对话与实时微操物理隔离** —— 大模型负责想清楚，小模型负责不停手。

---

## 1. 为什么需要双模型

单模型同时承担「长对话/战略推理」和「实时看屏点鼠标」时会遇到三个结构性冲突：

1. **上下文互相挤压**：DSH 会话几十 K 到上百万 token，历史截图持续累积；同引擎 KV 池里一旦插入慢脑的大段 prefill，快环的 KV 缓存被逐出，单步延迟从几百毫秒恶化到 10~30 秒。
2. **回合节奏不匹配**：LLM 对话回合以「秒~几十秒」计，而游戏里点按钮、刷新商店、捡球需要 150ms 级的连续决策。让慢脑反复 `lively_see` + `lively_act` 微操，既慢又会形成「两个司机抢方向盘」。
3. **显存与二进制兼容性**：小模型 Qwen3.5-4B 采用 `qwen35` 架构（GDN `v_heads=32`、1024 宽视觉塔、`tie_word_embeddings`），旧编译的 35B 二进制并未编入 `qwen35`；同时 16GB 显卡要同时常驻两个模型，加载顺序和 expert cache 预算必须配合。

---

## 2. 总体架构图

```
                         ┌──────────────────────────────────────────┐
                         │  用户（文字 / 语音）                       │
                         └───────────────┬──────────────────────────┘
                                         │
                         ┌───────────────▼──────────────────────────┐
                         │  DSH 对话控制台 :3080                     │
                         │  插件 dsh-plugin/lively-timeline          │
                         │  ├─ lively_play / lively_play_stop        │
                         │  ├─ lively_reflex / lively_see / lively_act│
                         │  └─ 用户插话旁路 (agent/inbox/inserted)    │
                         └───────┬───────────────────────┬──────────┘
             LLM 推理 (慢脑)      │                       │ HTTP (毫秒级控制)
        ┌───────────────────────▼──┐                  ┌─▼─────────────────────────┐
        │ basalt 慢脑引擎 :8080     │                  │ Lively API bridge :5003   │
        │ bin/basalt.exe            │                  │  ├─ dxcam 30fps 抓屏/帧差 │
        │ Qwen4-35B-A3B-abliterated │                  │  └─ FastLoop (/fastloop)  │
        │ -NVFP4, 512K, 2 slots     │                  └─┬───────────────────┬─────┘
        │ 职责：聊天、定策略、下 goal│  op:start (goal,  │                  │
        │ 只下发 goal/policy，      │  policy, basalt   │  ┌───────────────▼─────┐
        │ 不循环微操                │  _url=:8081, ...) │  │ L0 ROI 视觉反射     │
        └──────────────────────────┘                  │  │ reflex.py 纯像素模板 │
                                                      │  │ 0~50ms，不耗 GPU    │
                                                      │  ├─────────────────────┤
                                                      │  │ L1 VLM 快环         │
                                                      │  │ 150ms 周期/640px 图 │
                                                      │  └───────────────┬─────┘
                                                      │  OpenAI /v1/chat/completions
                                                      │  ┌───────────────▼─────┐
                                                      │  │ basalt 快脑引擎     │
                                                      │  │ :8081 (独立进程)    │
                                                      │  │ bin-4b/basalt.exe   │
                                                      │  │ Qwen3.5-4B-Fast     │
                                                      │  │ 8K ctx, 1 slot      │
                                                      │  └─────────────────────┘
                                                      │
                                                      │ 动作 JSON (C/R/M/K/T/N → 归一化坐标)
                                            ┌─────────▼─────────────────────────────┐
                                            │ executor_desktop.py（唯一手仲裁者）    │
                                            │ 同位置点击冷却 1.2s / 容差 0.03        │
                                            │ 板子探测写成功即判活，消费确认 ≤0.4s   │
                                            └─────────┬─────────────────────────────┘
                                                      │ HTTP 写指令文件 (tft_cmd.txt)
                                            ┌─────────▼─────────────────────────────┐
                                            │ 开发板 (如 RK3588, :8080)             │
                                            │ tft_bridge.py v2 (20ms 轮询, SCALE=1.5)│
                                            │ rawgadget HID socket → USB HID 注入   │
                                            └───────────────────────────────────────┘
```

---

## 3. 两个模型的分工对照表

| 维度 | 慢脑（战略 / 对话） | 快脑（实时视觉动作） |
|---|---|---|
| 模型 | `Qwen4-35B-A3B-abliterated-NVFP4`（MoE，256 专家选 8） | `Qwen3.5-4B-NVFP4`（dense，alias `Qwen3.5-4B-Fast`） |
| 端口 | `http://127.0.0.1:8080` | `http://127.0.0.1:8081` |
| 可执行文件 | `bin/basalt.exe`（编译 `qwen4exp;deepseek41`） | `bin-4b/basalt.exe`（额外编入 `qwen35`） |
| 上下文 / 并发 | 524,288 tokens / `max-running: 2`（双槽 + KV 池） | 8,192 tokens / `max-running: 1`（单槽独占） |
| KV 类型 | int8，`kv-resident: 20480` | int8 |
| 投机解码 | `spec: 8` | `spec: 4` |
| MoE 专家驻留 | `resident-experts: true`, `expert-cache: 1800` | 稠密模型无需专家缓存 |
| 思考模式 | DSH 默认 `reasoningEffort: off`（也可按需开） | 强制 `think: false`（`enable_thinking=False`） |
| 输出预算 | 长文/多步规划（数千 token 级） | `max_tokens: 48`（动作码一行，最多 2 个动作） |
| 温度 | 对话默认 | `0.1`（稳定、低随机性） |
| 输入图像 | 会话附图（由 DSH 插件按 `image/offload` 卸载老图） | 每轮新抓屏幕缩放到最长边 `640px`（可调 448~960） |
| 调用方 | DSH 主循环（`agent-default-model`） | Lively FastLoop 线程（`fast_loop.py`） |
| 职责边界 | 理解用户意图、制定本局阵容与经济策略、写入/更新 `goal` 与 `policy`、必要时手动干预或停止 | 自己持续看最新屏幕，输出下一步键鼠动作码并立即执行 |

---

## 4. 为什么用两个 basalt 二进制

- `bin/basalt.exe` 编译时 `BASALT_MODELS` 只包含 `qwen4exp` 和 `deepseek41`（对应 35B 的架构族），**没有 `qwen35`**。
- 为支持 Qwen3.5-4B，单独用 `-DBASALT_BIN_DIR=.../bin-4b` 编译出 `bin-4b/basalt.exe`，`BASALT_MODELS` 增加 `qwen35`。增量编译不会覆盖正在运行的 `bin/basalt.exe`。
- 4B 适配涉及的架构细节（供自行编译者参考）：
  - GDN 层 `linear_num_value_heads = 32`（C++ 内核支持 32 / 48），隐藏维度 `n_embd = 2560`；
  - `tie_word_embeddings: true`：转换时需要补建 `output.weight`（与 embedding 共享权重）；
  - `rope_theta = 10_000_000` 且 `mrope_section = [11, 11, 10]`；
  - 视觉编码器塔宽 `E = 1024 / F = 4096 / head_dim = 64`（原 Basalt 写死 1152 / 4304 / 72，已模板化为可选参数，不影响旧模型调用）。
- 因为 `bin-4b` 同时也包含 `qwen4exp`，理论上 35B 也能在该二进制上跑，但默认启动脚本仍按「35B 走 `bin/basalt.exe`、4B 走 `bin-4b/basalt.exe`」分离，便于各自独立升级和重启。

---

## 5. 显存预算与启动顺序（重要）

以 **RTX 5070 Ti 16GB（16,303 MiB）** 为例（以下为 **2026-12-29 全链路测试时的 `nvidia-smi memory.used` 实测**，包含约 1,965 MiB 的桌面/系统显示基线占用）：

- 4B 就绪后：总显存占用 **6,364 MiB**（4B 自身净增约 **4,399 MiB ≈ 4.3 GiB**，含 CUDA context、KV 与运行缓冲）。
- 35B 也就绪后：总显存占用 **14,835 MiB**（35B 净增约 **8,471 MiB ≈ 8.27 GiB**；此时仅剩 **1,161 MiB** 空闲）。
- **双模型同时高负载推理峰值**：显存冲到 **15,428 MiB**（约 15.1 GiB，占总容量 **94.6%**，空闲只剩 ~875 MiB）——比早期记录的「13.2GB」更紧，所以 16GB 卡上双模型同驻时不要再给慢脑塞超大图片或叠第三个模型。
- 系统内存（64GB 机器实测）：两模型就绪后可用内存从 **51.6 GB** 降到 **15.2 GB**（35B 33GB 权重 mmap 页缓存驻留所致），内存余量充足但也在消耗。
- **必须先启动 4B，再启动 35B**：
  - 4B 先起来只占 ~4.3 GiB 净增量，35B 加载时能清楚看到剩余显存并按 `vram-reserve-mib: 512` 自动适配；
  - 反过来 35B 先吃满目标预算，4B 后启动时容易 CUDA OOM（显存分配失败）。
- 加载速度实测（操作系统页缓存热态）：4B **4.03 秒**就绪，35B **20.04 秒**就绪（冷启动标称 40~90s）。
- `START-LIVELY.cmd` 的 7 步流程严格按此顺序执行，并轮询 `/health` 直到 `loaded:true` 再进入下一步。所有路径与 `LIVELY_BOARD_IP` 均可用同名环境变量覆盖。

DSH 侧还要确认两处配置（缺一不可）：
1. `cordis.patch.yml` 的 `agent-default-model` 指向 `provider: basalt`、`model: Qwen4-35B-A3B-abliterated-NVFP4`（慢脑）。
2. provider `basalt` 下的 `models` 数组里同样包含该模型 ID，否则 Web UI 下拉列表仍显示旧模型。

---

## 6. 控制流：从 `lively_play` 到鼠标落下

### 6.1 进入驾驶模式

35B 慢脑调用 DSH 工具 `lively_play`：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `goal` | 必填（≤300 字符） | 长期目标，如阵容体系、经济纪律 |
| `policy` | 可选（≤200 字符） | 短策略要点。**注意：FastLoop 组 prompt 时只拼 `policy[:200]`，务必控制在 200 字以内并把最关键规则放前面** |
| `scope` | `"tft"` | L0 ROI 反射规则的作用域标签 |
| `interval_ms` | `150`（100~1000） | 快环目标周期 |
| `image_max_side` | `640`（448~960） | 快环送模型的截图最长边 |
| `basalt_url` | `"http://127.0.0.1:8081"` | 快环专用引擎地址；切换到新引擎时会清空缓存的 model id 并重新请求 `/v1/models` 解析 |

插件向 Lively `POST :5003/fastloop` 发送：
```json
{
  "op": "start",
  "goal": "...", "policy": "...", "scope": "tft",
  "goal_locked": true, "keep_alive": true, "dry_run": false, "think": false,
  "max_tokens": 48, "image_max_side": 640, "max_actions": 2,
  "interval_ms": 150, "temperature": 0.1,
  "basalt_url": "http://127.0.0.1:8081"
}
```

> 如果在非 DSH 环境直接用 Python 跑 `main.py`：FastLoop 构造时默认取环境变量 `LIVELY_BASALT_URL`（缺省 `http://127.0.0.1:8080`），也可被 `LIVELY_FASTLOOP_URL` 覆盖；要让它固定用 4B，启动前设 `LIVELY_FASTLOOP_URL=http://127.0.0.1:8081` 或在 `/fastloop` `config`/`start` 中传 `basalt_url`。

### 6.2 快环每轮做什么

1. 检查是否空闲超时（默认 `IDLE_STOP_S = 10s`，但 `lively_play` 传了 `keep_alive: true`，驾驶期间不会空闲自动停）。
2. 先跑 **L0 ROI 视觉反射规则**（`reflex.py`）：纯 NumPy 模板/差分匹配，命中 `present` 规则立即通过统一执行器发动作并锁存（UI 消失才复位，不会对着同一个弹窗狂点），不消耗任何 GPU token。
3. 若有待处理的用户插话或到达规划周期，截取当前帧编码 JPEG（最长边 640px），连同 `SYSTEM + 当前目标 + 策略要点 + 上次动作反馈` 发给 `:8081`。
4. 模型输出受限动作 DSL（最多 2 个动作，`;` 分隔）：
   - `C x y`：左键点击；`R x y`：右键点击；`M x y`：仅移动不点击
   - `K 键名`：按键（如 `e` / `d` / `f` / `enter` / `esc` / `tab`）
   - `T x1 y1 x2 y2`：拖拽；`N`：本步不操作
   - 坐标 `x,y` 为 `0~1` 屏幕比例，最多两位小数。
5. 解析与守卫：
   - 本地几何指令（如「点右下角」「按 D」）在 FastLoop 内直接解析下发，**不经过 VLM**（12-29 实测经 `/fastloop` HTTP 全链路中位：循环空闲 **1.18ms**，快环运行且 35B 满载中 **18.8ms**）。
   - **同位置点击冷却**：1.2 秒内坐标偏移 `|dx|,|dy| ≤ 0.03` 的重复点击被跳过，并在 `last_desc` 里注明「同位置冷却中，已跳过」告诉模型。这是专门治「静态画面模型输出 C/N 交替导致 400ms 重复点同一个按钮（像双击）」的机制。`move`、`key`、`drag` 不受此冷却影响。
   - 执行全程在 `_exec_lock` 内串行完成，L0 反射、VLM 动作、用户插话共用一个「手」，不会同时抢鼠标。

### 6.3 用户在 DSH 发插话时（旁路机制）

驾驶模式激活期间（`gameDrive.active == true`），插件监听 `agent/inbox/inserted`：

- **喊停类**（正则匹配「停止游戏 / 别玩了 / 别动鼠标 / 先停一下 / 停下来 / 暂停游戏」）：
  立即异步发送 `{"op":"estop"}` 再发 `{"op":"stop"}`，并把 `gameDrive.active` 置为 `false`。**不取消 DSH 当前文字回复**，两条路互不干扰。
- **动作类**（包含「点/按/买/卖/刷新/拖/装备/站位…」等关键词且长度 ≤200 字）：
  直接非阻塞 `{"op":"submit","text":...}` 投递给 FastLoop，**不等 DSH 慢脑生成完回复再动**。
  - 几何指令本地直通毫秒级生效；
  - 语义指令进入 FastLoop 后会递增 `plan_epoch` 并作废旧的在途 VLM 结果，尽快按新指令重新决策。
- 其余纯聊天内容仍只交给 35B 慢脑正常回答。

另有独立开关 `DSH_STEER_INTERRUPT=1`（默认关闭）：开启后，真人用户消息一入 DSH 收件箱就 `agent.cancel(keepInbox:true)` 打断 35B 在途生成并保留消息自动重跑（末尾追加不打乱前缀 KV 缓存）。

### 6.4 急停（estop）与停止（stop）的区别

- `estop`（`lively_play_stop` 第一步先调它）：
  - `plan_epoch += 1`：任何已在途或刚返回的旧计划因 epoch 不匹配直接作废，绝不会落到板子上；
  - 清空待处理信号量与注入文本；
  - `_abort_inflight()`：主动中止正在进行的流式 HTTP 推理连接，让线程立刻从 socket 读取中解脱。
- `stop`：让快环后台循环退出（`running = False`）。
- `lively_play_stop` 工具依次调用 `estop` → `stop`，确保「先保证不再出手，再停循环」。

---

## 7. 执行层与板端桥：为什么不会卡死快环

早期版本出现过「快环动不动就报 `lively_play` 超时、HTTP 查询 `/fastloop` 卡 6 秒以上」。根因不在模型推理慢，而是锁链被板子探测拖死：

- 锁层级为 `_BOARD_LOCK`（板子 HTTP IO）⊃ `_exec_lock`（动作执行）⊃ `_lock`（FastLoop 状态）。
- 旧的 `_board_key_available()` 走 `_board_write_cmds_locked`：写命令成功后还要轮询 `bridge_log.txt` 等板子消费确认，deadline 长达 2.5~5.5 秒。
- 当板子「HTTP 写入成功但消费慢」时，每次探测都持锁等满超时，连带 `/fastloop` 的所有 GET/POST（都要拿 `_lock` 查状态）一起冻结。

现在的处理（`executor_desktop.py`）：
1. 新增 `_board_probe_alive()`：**HTTP 写入成功即判桥接存活**；消费确认只是尽力而为的附加检查，窗口压到 **0.4s**，慢消费不再回退为 False。
2. `_board_write_cmds_locked` 消费轮询 deadline 从 5.5s 压到 **1.5s**，超时时只要写成功就返回 True（命令已进队列会按序执行）。
3. 板子真死时写命令 HTTP 失败，`board_batch` 返回 `{"ok": False, "why": "板子桥写入未确认"}`。**注意区分两条路径**：FastLoop 循环与 `submit` 只走 `board_batch`，失败后不会在本机鼠标上代点（只把「执行未确认」写进反馈提示模型）；只有旧的单动作 `/act` 执行路径（`executor_desktop.py` 里的 `_click` / `_key` 等）在 `_board_key_available()` 为 False 时才会回退到本地 `SendInput`。

实测效果（12-28 板子在线锁修复后）：探测 2.7s → **0.6s**；真实点击下发 5.75s → **1.75s**。
2026-12-29 全链路复测（快环 VLM 运行 + 35B 双并发满载同时压测）：`GET /fastloop` 查状态 HTTP 延迟中位 **1.1ms**（p95 1.9ms，p99 **12.6ms**），锁冻结问题已彻底消除。

板端 `board/tft_bridge.py`（v2）：
- 20ms 轮询 `tft_cmd.txt`，按 `SCALE = 1.5` 换算相对位移，按真实发出的 HID 位移累加光标记账，避免估算光标漂移；
- 支持 `click` / `move` / `key` / `click_here` / `repeat` / `wait` 原语，落点通过 `/tmp/rawgadget_mouse_inject.sock` 做 USB HID 硬件注入（可绕过 Vanguard 等反作弊对本地 SendInput 的拦截）。

---

## 8. 实测性能（RTX 5070 Ti 16GB）

### 8.1 2026-12-29 全链路基准测试（双模型同驻，02:43 起实测）

**测试链路**：全部使用生产代码（`ScreenPerception` dxcam 30fps 抓屏 → `VisionBridge.jpeg_bytes(q78, 640px)` → 真实 `console2.serve` HTTP `/fastloop` 接口 → `FastLoop`（`dry_run=false`、`interval_ms=150`）→ 4B `:8081` 流式推理 → DSL 解析/冷却 → `_ed.board_batch` → HTTP POST 写 `tft_cmd.txt`）。

- **板子侧口径**：当时物理开发板 `192.168.1.152` 不在线（ping 100% 丢包），因此 `LIVELY_BOARD_URL` 指向本机回环地址上的 HTTP 接收桩（模拟接收 `tft_cmd.txt` 保存并立即返回 `{"success":true}`，不执行键鼠）。**表中已含 PC 侧全部环节（含 HTTP 下发往返），不含物理网线 RTT、板端闪存写入、板端 20ms 轮询及 USB HID 执行**（历史实测板端单次点击本身约 45ms settle/hold，真实上屏请在此基础上再加板侧 ~65~150ms）。
- **零真实键鼠验证**：测试进程对 `SendInput` / `keybd_event` / `mouse_event` / `_click` / `_key` 挂熔断探针，全程 **0 次触发**；测试结束光标位置与开始完全一致（偏移 `[0,0]`）；测完 4B、35B 引擎均停回原状态。

#### ① 全链路 VLM 循环对比（35B 空闲 vs 35B 双并发长思考满载）

| 指标 | 35B 空闲（30s，104 轮） | 35B 双并发满载（35s，68 轮） |
|---|---|---|
| 新图首 token（TTFT）中位 / p95 | **129.4ms / 144.8ms** | **292.6ms / 327.9ms** |
| 视觉决策耗时中位 `decision_ms` | **255.6ms**（p95 292.5ms，max 304.2ms） | **478.8ms**（p95 602.1ms，max 612.1ms） |
| 板子 HTTP 下发 `exec_ms` 中位 / p95（非冷却跳过轮） | **1.1ms / 2.3ms** | **1.3ms / 2.0ms** |
| **全链路总耗时中位 `total_ms`**（决策+锁+下发） | **256.6ms**（均值 260.2ms） | **480.1ms**（均值 485.0ms） |
| `total_ms` p90 / p95 / p99 / max | 285.9 / 293.6 / 302.2 / 305.4ms | 575.6 / 603.4 / 609.8 / 613.2ms |
| **<500ms 占比** | **100%**（<300ms 占 98.1%） | **63.2%** |
| 实际循环速率（周期） | **3.47 轮/s**（约 288ms/轮） | **1.94 轮/s**（约 515ms/轮） |
| 板子桩实收批量批次 / 点击冷却抑制 / 错误数 | 95 批 / 9 次 / **0** | 63 批 / 4 次 / **0** |
| 35B 侧负载画像 | 空闲 | 2 并发客户端 `max_tokens=220` 连续生成：合计 **100.6 tok/s**、单请求中位 4.6s，GPU 利用率均值 **94.9%** |

#### ② 运行中的控制面、本地指令与插话/急停（在①的 35B 满载压力背景下测）

| 指标 | 中位 | p95 / p99 / max | 样本 |
|---|---|---|---|
| 本地几何指令经 HTTP `submit`（**循环空闲**时） | **HTTP 1.18ms / 内部 0.6ms** | HTTP p95 1.4ms | 100（实收写入 100 次） |
| 本地几何指令 `submit` HTTP 往返（**运行+慢脑满载**） | **18.8ms** | p95 62.3ms / max 71.4ms | 40 |
| 本地几何指令 `submit` 内部命令→下发（同上） | **16.9ms** | p95 60.4ms / max 69.8ms | 40 |
| `GET /fastloop` / `POST op:config` HTTP 延迟 | **1.1ms / 1.1ms** | GET p99 12.6ms；config max 2.1ms | 80 / 20 |
| 语义插话 `submit` HTTP 立即应答（作废在途旧推理） | **26.8ms** | p95 43.2ms / max 77.6ms | 12 |
| **语义插话 → 下一条真实动作下发**（等新 VLM 算完） | **510.6ms** | p90 687.3ms / max 695.8ms | 12（12 次插话作废 11 次旧在途计划） |
| `estop` HTTP 返回 | **5.7ms**（均值 10.0ms） | max 28.5ms | 10 |
| `stop` 返回及停止后 1.5s 内写入残留 | **9.3ms / 0 次新写入** | — | — |

#### ③ 结论（诚实解读）

1. **分引擎解决了 KV 驱逐灾难**：满载下 0 错误、最大单轮 613ms 封顶（对比单引擎共享 KV 时 10~30s 的卡死）；插话能在 ~27ms 内中止旧流并抢占，新动作在 ~511ms 中位落到执行队列。
2. **单卡 16GB 没有解决「GPU 算力争抢」**：35B 长思考满载时 GPU 利用率 ~95%，4B TTFT 翻倍（129→293ms），全链路中位翻倍（257→480ms）。日常 DSH 慢脑若 `reasoningEffort: off` 且回复短，负载远低于本测试的人造压力，快环更接近 257ms 档；若要保证高负载下也快，只能给 4B 配独立 GPU。
3. **150ms 只是下限目标**：`interval_ms` 是 `max(20ms, interval_ms - spent_ms)` 的 sleep 预算，推理本身超过 150ms 时快环按模型速度连续跑（实际约 288ms/轮空闲、515ms/轮满载）。
4. **显存余量紧**：双模型同驻空闲总占 14,835 MiB、双推理峰值 15,428 MiB（16,303 MiB 总量），空闲显存最低仅 ~875 MiB。

### 8.2 4B 视觉决策纯推理参考（2026-12-29 早些时候，4B 独占、35B 未加载）

测试条件：4B 独占 `:8081`（35B 未加载）；每轮用 PIL 实抓当前桌面**新截图**，直接调用 FastLoop 的 `_decide()`（JPEG q78 + 流式推理 + DSL 解析）并计时。纯模型推理，**零鼠标键盘/板子动作**；因此不含动作下发耗时。

| 指标 | 640px（默认，50 轮） | 512px（30 轮） |
|---|---|---|
| 新截图首 token（TTFT）中位 / p90 | **109.2ms / 117.3ms** | **102.0ms / 112.9ms** |
| 视觉决策耗时中位 | **241.3ms** | **234.8ms** |
| 视觉决策耗时均值 / p90 | 247.3ms / 260.6ms | 235.5ms / 252.6ms |
| <500ms 占比 / 错误数 | **100% / 0** | **100% / 0** |

### 8.3 其他历史实测记录（标注条件，勿与 8.1/8.2 混算）

| 指标 | 实测值 | 日期与条件说明 |
|---|---|---|
| 固定同图直连 TTFT / 整轮 | 16ms / 63~78ms | 12-28，**同一张 640px 图重复请求**命中视觉 KV 前缀缓存；真实快环每轮换新图时 TTFT 见 8.1/8.2 节（109~129ms） |
| FastLoop 47 轮决策 | 中位 246ms，95.7% <500ms | 12-28 专项测试（与 8.2 的 241.3ms 口径一致） |
| 早期 L1 dry-run 整圈 | 640px ~474ms；512px 439.9ms；慢脑负载稳态 ~494ms | 12-28 较早一次整圈 dry-run（含循环调度/节流开销及并发负载；其中慢脑负载 ~494ms 与 8.1 慢脑满载全链路 480ms 相近） |
| 静态画面点击冷却 | 81 轮抑制 43 次，整圈中位 ~216ms | 12-28「开始游戏」画面 |
| L0 ROI 反射 | 0~50ms 级 | 纯本地像素匹配估算，零 GPU 推理（8.1 未单独统计反射命中，因为默认无预置 ROI 规则） |
| 板子探测 / 单次点击下发 | 0.6s / 1.75s（修复前 2.7s / 5.75s） | 12-28 物理板子在线时实测（本次 12-29 全链路板子离线未重测该项） |
| 本地几何指令 → 板子 | 旧记 ~20~23ms（12-27） | **已被 8.1 节②取代**：12-29 实测空闲 HTTP 全链路 1.18ms、运行+慢脑负载中 18.8ms |

**复现入口**：`tests/bench_fullchain.py`（自带板子 HTTP 桩与本机键鼠注入熔断探针），完整分位数 JSON 见 `docs/benchmarks/fullchain-2026-12-29.json`。

---

## 9. 已知限制与排障要点（诚实清单）

1. **4B 坐标 grounding 偏差**：在部分按钮上实测 4B 给出的 x 比真实中心偏左约 0.07 屏宽（2560 宽下约 180px），y 偏差较小。这是模型能力限制，不是坐标换算 bug。缓解方法：适当调大 `image_max_side`（如 800~960）、提示词强调目标相对位置、或配合 `lively_reflex` 用模板匹配直接定位按钮。
2. **点击冷却的副作用**：1.2s 同位置冷却能防双击，但如果第一次点偏了，模型接着点同一个偏点也会被抑制 1.2s（`last_desc` 会提示冷却中）。若画面已变化，模型输出新坐标即可正常点击。
3. **`policy` 截断**：FastLoop 只把 `policy[:200]` 放进 system prompt，`goal` 完整放入。写策略时把「右键收球、E 卖牌、攒 50 金再 D」这类硬规则放在前 200 字。
4. **快环动作不落 `timeline.jsonl`**：FastLoop 每轮执行的动作只保存在内存的近期历史（最近 300 条）里，进程退出后丢失，`timeline.jsonl` 里只记屏幕帧和主链事件。事后复盘要靠：
   - 运行中 `GET /fastloop` 查 `status` / 近期历史；
   - 开发板上的 `bridge_log.txt`。
5. **板端日志读取截断**：开发板 `/api/algorithm/script?filename=bridge_log.txt` HTTP 接口只返回文件**开头约 2.9MB**。`bridge_log.txt` 涨到 2.9MB 后，PC 端按「拉日志数行数是否增长」判断消费会永远失败（这也是旧探测卡超时的帮凶之一）。建议定期在板端清空/轮转 `bridge_log.txt`，消费确认只看增量或改用轻量状态文件。
6. **一个时刻只能有一个鼠标司机**：FastLoop 运行时，不要再用 `lively_see` + `lively_act` 或 `/act` 循环微操同一画面；调策略用再次调用 `lively_play` 更新 `goal/policy`，急停微调用 `lively_play_stop`。
7. **单卡算力争抢导致慢脑满载时快环降速（12-29 全链路实测）**：双引擎隔离了 KV 池，但共用一块 5070 Ti 的 CUDA Core 与显存带宽。35B 双并发长思考时快环全链路中位从 257ms 升到 480ms（p95 603ms，<500ms 占 63.2%）。若你的 DSH 慢脑频繁长思考，可在 DSH 调低 35B 并发/推理长度，或给 4B 换独立显卡。
8. **显存余量 <1GB 时的溢出风险**：当前 `expert-cache: 1800` 配置下双模型同驻空闲显存总占 14,835 MiB，双推理峰值 15,428 MiB。若再给 35B 传超高分辨率原图或同时跑多个 35B 长 prefill，可能触发 KV/激活临时缓冲 OOM；必要时把 `expert-cache` 再调小（如 1500）或调低 `kv-resident`。
9. **`interval_ms: 150` 不等于每 150ms 必动一次**：周期下限受 VLM 推理耗时约束（实测空闲有效周期 ~288ms，满载 ~515ms）。如果需要更快微操，先把快环移到独占 GPU 或降低图像分辨率/输出 token 数，而不是继续调小 `interval_ms`（调小只省掉 sleep，不能让模型算得更快）。

---

## 10. 快速自检命令

```bash
# 1. 确认两个引擎各自加载了正确模型
curl -s http://127.0.0.1:8081/v1/models   # Qwen3.5-4B-Fast
curl -s http://127.0.0.1:8080/v1/models   # Qwen4-35B-A3B-abliterated-NVFP4

# 2. 查快环状态（应看到 basalt_url 指向 :8081，running/dry_run/clicks_suppressed 等）
curl -s http://127.0.0.1:5003/fastloop

# 3. 手动启动快环（指向 4B，实点前先 dry_run 验证输出动作码）
curl -X POST http://127.0.0.1:5003/fastloop -H "Content-Type: application/json" \
  -d '{"op":"start","goal":"点一下开始按钮","basalt_url":"http://127.0.0.1:8081","dry_run":true,"think":false,"image_max_side":640,"max_tokens":48,"max_actions":2}'

# 4. 急停并退出（不碰鼠标键盘的安全刹车）
curl -X POST http://127.0.0.1:5003/fastloop -H "Content-Type: application/json" -d '{"op":"estop"}'
curl -X POST http://127.0.0.1:5003/fastloop -H "Content-Type: application/json" -d '{"op":"stop"}'
```
