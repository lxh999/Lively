# basalt live 路径透传：`max_tokens` / `enable_thinking` / `reasoning_effort`（2027-01-02）

## 背景
`/v1/live/start` 之前把请求交给 `inject_update(..., max_new=512)`，忽略请求里的 `max_tokens`，
`svc.prepare(base, None, {}, max_new, ...)` 传空 kwargs，也不带任何 thinking 控制：
- `max_tokens` 未透传，默认硬编码 512（思考 token 也计入这 512）；
- `enable_thinking` / `reasoning_effort` / `reasoning_budget` / `chat_template_kwargs` 全部被忽略，
  live 只能走模板默认（xhigh 思考）；
- 实测 `reasoning_effort=medium` 会把 512 吃光 → `finish=length`、`content` 为 0；
- 另外原 `done.finish` 依据 `written[-1] in stop_ids` 判断（stop token 从未写入 written），所以永远报 `length`；
  `reasoning_tokens` 写死 0；`t` 在空 pass 时可能未绑定。

chat 路径（`/v1/chat/completions`）的做法：`frontend.openai_to_messages` 末尾把请求里的
`enable_thinking`、`reasoning_effort`、`reasoning`、`reasoning_budget`、`chat_template_kwargs` 归一化成
模板 kwargs，`svc.prepare` 内部再走 `svc.thinking_kwargs(kwargs)`（含服务端默认 effort / minimal 映射），
`Service.run` 用 `svc.reasoning_budget(req)` + `svc.answer_budget(req, max_new, budget)` 留出回答预留
（`answer_room=auto`：`min(max(512, max_new//4), max_new//2)`，`max_new<32` 不预留），到预算时由服务端写入
`dialect.reasoning_close` 关闭思考并续写答案。

## 改动摘要（相对本仓库既有未提交改动的增量）
备份：改动前原文件已复制为同目录 `*.bak-before-live-passthrough-20270102`。

| 文件 | 增量（vs 备份） | 内容 |
|---|---|---|
| `serve/frontend.py` | +32 / -23 | 新增 `thinking_kwargs(req)`：把原 `openai_to_messages` 里的 thinking 归一化逻辑原样抽出（chat 与 live 共用，chat 行为不变）。 |
| `serve/handler_live.py` | +8 / -1 | `_live_start`：`max_tokens`/`max_completion_tokens` 显式传入时透传（显式 0 / -1 = 剩余上下文），两者都未传时保持原默认 512；`kw = thinking_kwargs(req)`；`svc.reasoning_budget(req)` 提前校验非法值（400）；把 `max_new`、`kwargs=kw`、`request=req` 传给 `inject_update`。 |
| `serve/live_service.py` | +78 / -12 | `inject_update(..., max_new=512, kwargs=None, request=None)`：`svc.prepare(base, None, kwargs, max_new, ...)` 透传 thinking kwargs；`thinking`/`reasoning_effort` 进入模板渲染与 `phase_sampling`；按 chat 路径计算 `budget = svc.answer_budget(request, max_new, svc.reasoning_budget(request))`，思考达到预算时在干净点写入 `dialect.reasoning_close` 并下一 pass 续写答案（保留回答预留，content 不会被思考挤成 0）；`cap = max(1, budget - thought)` 限制思考 pass；修复 `done.finish`（命中 stop token → `"stop"`；取消 → `"cancel"`；否则 `"length"`）与 `reasoning_tokens`（实际思考 token 数）及空 pass 的 `t` 未绑定；注入帧 token 记入跨 pass 的提示尾（`tail`），多 pass/预算回绕后注入帧不丢失。 |
| `serve/tests/test_live_frame.py` | +168 / -1 | 新增 `LiveThinkingEngine` + `LivePassthrough` 7 个用例（见下）。 |

未改动 `serve/handler_chat.py`、`serve/service.py`、`serve/service_core.py`、配置文件、4B 相关任何文件。

## 请求字段行为（`/v1/live/start`）
| 字段 | 行为 |
|---|---|
| `max_tokens` / `max_completion_tokens` | `>0`：整条回复（思考+答案，跨 pass 合计）上限；`0` / `-1`：剩余上下文；**两者都未传**：保持旧默认 512（向后兼容）。校验同 chat（非 int 报错）。 |
| `enable_thinking: false` | 只发送 `{"enable_thinking": false}`（覆盖其它 effort），模板渲染无思考提示，parser 不走 reasoning。 |
| `reasoning_effort` / `reasoning.effort` / `reasoning.enabled` / `chat_template_kwargs.{reasoning_effort,enable_thinking,thinking,preserve_reasoning}` / `reasoning_budget` | 与 chat 路径同一套 `thinking_kwargs(req)` 规则；未知 effort 值 400。 |
| `reasoning_budget_tokens` / `thinking_budget_tokens` / `reasoning_budget` / `thinking.budget_tokens` | 校验并进入 `svc.reasoning_budget(request)`；与 `answer_room` 预留取更严格者；显式非正数视为取消思考预算/opt-out（同 chat）。 |
| 未传任何 thinking 字段 | 与旧行为一致：模板默认思考开启；若服务端配置了 `reasoning_effort` 默认值则由 `svc.thinking_kwargs` 补上。 |

思考预算与回答预留：
- `max_new` 为思考+答案总预算；思考 pass 被 `budget` 封顶，达到预算在干净点（无 parser 缓冲/解 token 残留）写入
  `dialect.reasoning_close`（计入回复上限），下一 pass 继续生成答案；若剩余额度放不下 close tag 则结束为 `length`。
- `answer_room` 默认 `auto`：`max_new >= 32` 时预留 `min(max(512, max_new//4), max_new//2)`。
  例：`max_new=120` → 思考预算 60、关闭标签用掉几个 token，答案仍可完整输出（测试验证 `content` 非空且 `finish=stop`）。

## 单测
命令（cwd=`D:\basalt\src\basalt`，仓库自带 `.venv`）：
```powershell
.\.venv\Scripts\python.exe -m unittest serve.tests.test_live_frame.LivePassthrough -v
.\.venv\Scripts\python.exe -m unittest serve.tests.test_live_frame serve.tests.test_reasoning_effort serve.tests.test_reasoning_enabled
```
结果：
- `LivePassthrough` 7/7 OK：`thinking_kwargs` 归一化；`max_tokens` 透传 / 未传默认 512 / 0=剩余上下文；
  `enable_thinking=false` 渲染无思考模板且 `reasoning_tokens=0`；`reasoning_effort=low` 进入模板提示
  （"Reasoning effort is set to low"）且 reasoning 与 content 分流、finish=stop；
  思考预算回绕保住回答（content 含完整答案）；显式小预算（24）仍能回答；非法 `reasoning_budget_tokens` → 400。
- 合并回归：`Ran 59 tests ... OK`（含原有 live 帧注入/图片帧/过期帧/registry 测试）。

## 重启 :8080（仅 35B）
- 改动前记录（Lively `reports/` 下）：
  - `basalt-35b-proc-before-restart-20270102.json`（CIM：PID 53120 launcher `bin\basalt.exe serve --config D:\basalt2\config\basalt_config-lively.json`
    → 14680 python → 102280 监听 :8080 → 67716 engine basalt.exe + 完整 engine 参数）
  - `basalt-35b-env-before-restart-20270102.json`（PEB 读取的 cwd=`D:\basalt\src\basalt\` 及完整环境变量；
    PATH 前缀 `CUDA v13.4\bin;D:\basalt\src\basalt\bin`，与 `D:\basalt\scripts\engine-window.cmd` 一致）。
- 操作：`taskkill /PID 53120 /T /F` 只停 35B 树 → 4B :8081 (PID 50172) 与 Lively :5003 保持监听；
  在 `D:\basalt\src\basalt`、同 PATH 下启动 `bin\basalt.exe serve --config D:\basalt2\config\basalt_config-lively.json`，
  日志 `D:\basalt\logs\serve-win-35b-passthrough-20270102.log` / `.err.log`。
- 新进程：34908 launcher → 93572 → 58196 监听 :8080 → 83848 engine；`/health` 200，加载完成后
  `loaded:true, max_context:262144`；`/v1/models` 200；4B :8081 配置未动（本轮未启动/未重启 4B）。

## 真实 35B :8080 冒烟（Lively `reports/smoke_live_passthrough_20270102.txt`）
| 用例 | finish | content | reasoning | 首 reasoning / 首 content / 总耗时 |
|---|---|---|---|---|
| A 思考开（`enable_thinking=true, reasoning_effort=medium, max_tokens=4096`，chat brain 同款） | `stop` | 32 字，无 `<think>` 标签 | 36 字，单独走 reasoning | 1.087 s / 1.368 s / 1.619 s |
| B 思考关（`enable_thinking=false, max_tokens=1200`） | `stop` | 21 字 | 0 | — / 0.268 s / 0.409 s |
| C steer（`live_post_frame` 中途注入） | `stop` | 帧被接受（`true`），模型改口按补充输出（含 `<think></think>` 内联标签，Lively `_ThinkStripper` 会剔除） | 0 | 总 0.251 s |
| D interrupt（`cancel_live`） | `cancelled` | 取消前 4 字，停止增长 | — | done 30.1 ms |

Lively 真 Orchestrator e2e（`reports/smoke_duplex_passthrough_20270102.txt`）：
- steer：1 个 reply（`lively-chat1-1`），`reply_segment` 14 条（8 条 final）→ `reply` 171 字、`aborted=false`、`fallback=null`；
  note `chat steer -> live_post_frame ok=True`；模型按补充只数到 3 并以「好的收到。」收尾；`first_token_ms=1140`。
- interrupt：`duplex_interrupt` 延迟 48.8 ms；旧 reply `lively-chat1-2` 18 字、aborted、已播段 [0,1] 保留；
  新 reply `lively-chat2-3` 58 字、`first_token_ms=899`、`fallback=null`；TTS 已取消。

（注：首次 steer 用了不带「还有/顺便」等续接标记的「改成只数到3…」，规则判为 interrupt 并中断了旧回合，
这是分类规则预期行为；换成「还有，改成只数到3…」后 steer 正常。）

## 回滚
将各 `*.bak-before-live-passthrough-20270102` 复制回原名，重启 :8080 即可回到改动前（含仓库原有未提交改动）。

## Lively 重打包重启后的真 35B 冒烟（2027-01-02）
打包版 Lively.exe（292,856,527 B @ 09:28:14，PID 65988/102868，:5003）POST /talk → reply_id=lively-chat1-1，reply_segment（"你好"、"你好呀，我在呢～"）→ reply{text:"你好呀，我在呢～", reasoning:"User just wants a simple greeting, one sentence. No action needed.", aborted:false, first_token_ms:472}，duplex 回 idle；思考开启、content 非空、reasoning 独立、无 fallback。记录：Lively reports/smoke_packaged_lively_20270102.txt。
