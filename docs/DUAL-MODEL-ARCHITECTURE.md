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

以 **RTX 5070 Ti 16GB** 为例：

- 4B（NVFP4 + 8K KV + CUDA context）常驻约 **4GB**。
- 35B-A3B（NVFP4 + `expert-cache: 1800` 常驻专家缓存裁剪）常驻约 **9GB** 左右，两者合计约 **13.2GB**，剩余空间留给抓屏/桌面/CUDA 临时缓冲。
- **必须先启动 4B，再启动 35B**：
  - 4B 先起来只占 ~4GB，35B 加载时能清楚看到剩余显存并按 `vram-reserve-mib: 512` 自动适配；
  - 反过来 35B 先吃满目标预算，4B 后启动时容易 CUDA OOM（显存分配失败）。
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
   - 本地几何指令（如「点右下角」「按 D」）在 FastLoop 内直接解析下发，**不经过 VLM**（全程约 20~30ms）。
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
3. 板子真死时写命令 HTTP 失败，正常返回 False/None 触发本地回退路径。

实测效果：探测 2.7s → **0.6s**；真实点击下发 5.75s → **1.75s**；满负荷快环下 GET `/fastloop` 中位 **0ms**（最大 125ms）。

板端 `board/tft_bridge.py`（v2）：
- 20ms 轮询 `tft_cmd.txt`，按 `SCALE = 1.5` 换算相对位移，按真实发出的 HID 位移累加光标记账，避免估算光标漂移；
- 支持 `click` / `move` / `key` / `click_here` / `repeat` / `wait` 原语，落点通过 `/tmp/rawgadget_mouse_inject.sock` 做 USB HID 硬件注入（可绕过 Vanguard 等反作弊对本地 SendInput 的拦截）。

---

## 8. 实测性能（RTX 5070 Ti 16GB）

### 8.1 2026-12-29 复测：4B 视觉决策纯推理耗时

测试条件：4B 独占 `:8081`（35B 未加载）；每轮用 PIL 实抓当前桌面**新截图**，直接调用 FastLoop 的 `_decide()`（JPEG q78 + 流式推理 + DSL 解析）并计时。纯模型推理，**零鼠标键盘/板子动作**；因此不含动作下发耗时（板子单次点击本身内置 settle 20ms + hold 25ms 约 45ms）。

| 指标 | 640px（默认，50 轮） | 512px（30 轮） |
|---|---|---|
| 新截图首 token（TTFT）中位 / p90 | **109.2ms / 117.3ms** | **102.0ms / 112.9ms** |
| 视觉决策耗时中位 | **241.3ms** | **234.8ms** |
| 视觉决策耗时均值 / p90 | 247.3ms / 260.6ms | 235.5ms / 252.6ms |
| <500ms 占比 / 错误数 | **100% / 0** | **100% / 0** |

### 8.2 其他历史实测记录（标注条件，勿与 8.1 混算）

| 指标 | 实测值 | 日期与条件说明 |
|---|---|---|
| 固定同图直连 TTFT / 整轮 | 16ms / 63~78ms | 12-28，**同一张 640px 图重复请求**命中视觉 KV 前缀缓存；真实快环每轮换新图时 TTFT 为 8.1 节的 ~109ms |
| FastLoop 47 轮决策 | 中位 246ms，95.7% <500ms | 12-28 专项测试（与 8.1 的 241.3ms 一致） |
| 早期 L1 dry-run 整圈 | 640px ~474ms；512px 439.9ms；慢脑负载稳态 ~494ms | 12-28 较早一次整圈 dry-run（含循环调度/节流开销及并发负载，所以高于 `_decide` 纯推理耗时；插件早期描述中的「~470ms」即来自这里） |
| 静态画面点击冷却 | 81 轮抑制 43 次，整圈中位 ~216ms | 12-28「开始游戏」画面 |
| L0 ROI 反射 | 0~50ms 级 | 纯本地像素匹配，零 GPU 推理 |
| 本地几何指令 → 板子 | ~20~23ms | 12-27 基线：0.2ms 解析 + HTTP |

显存方面：12-28 双引擎同驻 `loaded:true` 时实测合计约 **13.2GB / 16GB**（4B 独占时约 4GB）。两模型分进程、分 KV 池后互不挤缓存，慢脑跑长 prefill 时不会再把快环缓存逐出。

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
