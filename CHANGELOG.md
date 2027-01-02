# Lively CHANGELOG

## 2027-01-02 — 真全双工（语音/对话/思考）P0 → P1 → P2

方案唯一准绳：`PLAN-2027-01-02-真全双工.md`。详细报告与实测数据：`reports/duplex_report.md`。
备份：所有被改文件同目录留有 `*.bak-before-duplex-20270102`；`D:\Skydive\voice.py.bak-before-duplex-20270102`。
未触碰：`tft_pc_agent\` 与 basalt 服务（:8080/:8081/:5001/:5000 全程未被杀/未改）。

### P0 — 引擎层 live 句柄（`core/engine.py`）
- 新增 `LiveHandle`（线程安全的 live 回合句柄：rid/session/reply_id/branch/done/cancelled/text/reasoning/segments/frames/finish，兼容 dict 式访问 `handle["done"]`、`get("_rec")`）；`BasaltEngine.live_start(..., reply_id="", branch="") -> LiveHandle`。
- `live_post_frame(handle, text, ts) -> bool`：done/cancelled/空文本/HTTP 失败返回 False（router 据此回退 cancel+rerun），成功追加进 `handle.frames` 返回 True。
- `cancel_live(handle)`：置 cancelled → 关闭底层 HTTP 响应（服务端 `_client_cancel` 立即感知）→ notify；`cancel(scope)` 追加覆盖 `_live`（按 key/session/reply_id/branch）。
- `MockEngine` 同步实现（stream 24 片×10ms、帧注入追加 `[frame ts=..] text`、cancel 后 10ms 内结束 finish="cancelled"）。
- 新增 `core/_test_live_cancel.py`：含本地 http.server 假 SSE 服务端（cancel 后服务端只产出 5/400 token、客户端 15ms 内 done）、增量 delta 顺序、post_frame 布尔返回。

### P1 — 对话层真全双工（`duplex.py` + workers/router/trigger/orchestrator/tts2/main）
- 新增 `core/duplex.py`：
  - `classify_rules(text, active, phase, src)` 四分类：steer / interrupt / queue / backchannel（规则表见源码常量；`active=False` 时 → none；typed text 走 continuation→steer / 否则 interrupt）。
  - `TurnState` + `DuplexCoordinator`：`note_utterance(final|partial)`、`steer→inbox`（回合已结束则入 pending 不丢）、`queue→pending`、`requeue`、`take_inbox`、`attach_handle`、`on_barge`（先 cancel TTS 再记 `duplex_barge{t,reply_id,at_seg}`，保留 spoken 段用于续播）、`interrupt`（engine.cancel_live + tts.cancel_current，保留已播段，写 `duplex_interrupt{...,spoken,spoken_text}`，回 idle）、`_resume_speaking`（barge 后从被呛段重播）、`on_reply_start/on_segment(final|partial)/on_spoken/on_reply_end`、`drain_pending`（_draining_until 防双派）、`tick/snapshot/stats`。
- `core/trigger.py`：Trigger 增加 `disposition`；`note_speech(..., disposition=None)` 透传并在 consume 后清理。
- `core/router.py`：`attach_duplex`；仅当 `priority==USER and disposition is None and not no_cancel` 才走旧 `_try_inject`/legacy_preempt；`disp=="interrupt"` 也 preempt；busy 且 `disp is not None` → `_defer_to_duplex`（requeue 不丢话）；`_try_inject` 把 `live_post_frame=False` 视为失败回退 cancel+rerun。
- `core/workers.py`：`ChatBrainWorker` 新 `router/duplex` 参数；`_answer_user`：reply_id=`{session}-{seq}` → live 流式（20ms 轮询；steer → `live_post_frame("[用户补充] …")`；`_cut_ready` 按句界切 final 段、未完尾段每 ≥0.15s 发 final=False 修订；`{` 起 JSON 暂存解析 action；被 interrupt → aborted 保留已发段）→ 失败/退化时 `_answer_fallback`（chat_stream 兜底，同样按句发 reply_segment，fallback=True）。新增 `_ThinkStripper` 过滤 live 流里泄漏的 `<think>…</think>`。
- `core/orchestrator.py`：创建 `DuplexCoordinator`、`_make_duplex_classifier()`（BasaltEngine 且 `LIVELY_DUPLEX_LLM!="0"` 时用 4B :8081 做 `steer/interrupt/queue` 细分，1.5s 超时，异常→None→queue；URL env `LIVELY_DUPLEX_CLASSIFY_URL`）；`_loop` 每轮 `duplex.tick()`；`note_text/note_voice` 先 `duplex.note_utterance`，仅 none/interrupt 才 `note_speech(..., disposition=disp)`；新增 `note_voice_partial`、`_dispatch_drained`、`set_tts(tts)`（on_spoken → duplex.on_spoken；tts.cancel_current / say 注入 duplex）。`@property duplex`。
- `core/tts2.py`：`set_on_spoken(fn)`（`_speak` 开始时回调 meta{reply_id,idx}）；`set_reference_cb(fn)`（`_feed_ref`：32k float32 → 16k `(b[::2]+b[1::2])/2` → AEC 参考信号）；`say(text, reply_id=None, idx=None)`；`cancel_current` 清 `_playback_until/_playing_meta`。
- `core/main.py`：`Lively.__init__/start` 调 `orch.set_tts(self.tts)`；`_watch_replies` 重写：final `reply_segment` → `tts.say(seg, reply_id, idx)`；`duplex_barge/duplex_interrupt` → `tts.cancel_current()`；带 reply_id 的整段 `reply` 不重复播；无 reply_id（fastpath/legacy）整段播；broadcast 关闭全跳过。
- 新增 `core/_test_duplex.py`（规则四分类、coordinator、interrupt/barge、e2e steer/interrupt/queue/backchannel、轮换、live 退化兜底、think stripper）。

### P2 — 语音层真全双工（`D:\Skydive\voice.py` + `core\voice_chat.py` + `core\aec.py`）
- 新增 `core/aec.py`（纯 NumPy 块频域 NLMS + 延迟估计 + 双讲保护 + 环形缓冲 + 线程锁 + fail-open；`EchoCanceller(sr, block, max_delay_ms=350, tail_ms=96)`、`push_reference`、`process/cancel_bytes`、`delay_samples/converged/erle_db/stats`、`create_echo_canceller()`、`self_test()`；原生 speexdsp/webrtc 探测不可用 → 内置实现）。`stats()` 增 `ref_active`（本块是否有参考语音）。`create_echo_canceller()` 自检后 `reset()` 返回干净实例（修复自检污染现场）。
- `D:\Skydive\voice.py` `MicListener`：新增 `aec/on_barge_signal/on_partial/partial_interval_s/partial_window_s`。全双工路径：`proc = aec.cancel_bytes(raw0)`；**回声尾巴守卫**（AEC 未收敛→丢弃；收敛后以自适应「回声尾巴底噪」`floor`（前 8 个参考活跃块中位数 bootstrap，尾巴块 0.08 EMA 更新、近端时冻结）为基准，残余 RMS < `max(barge_gate, 2.2×floor)` 判为回声尾巴：不报 barge、不进 VAD/partial、不给 partial 记语音）；近端：残余 ≥ gate 连续 2 块 → `on_barge_signal`（一次爆发只报一次，0.35s 后复位）；每帧 rolling partial 节流回调。`aec=None` 保持原半双工（`_barge_cb(raw0)`）。stats 增 `barge_signals/partials/full_duplex/echo_tail_blocks`。
- `core/voice_chat.py`：`_start_worker` 尝试 `import aec; create_echo_canceller()`，成功且 tts 支持 `set_reference_cb` → `tts.set_reference_cb(aec.push_reference)`、`duplex_mode="full"`、`MicListener(aec=…, on_barge_signal=…, on_partial=…)`，否则旧半双工；`_on_barge_signal` → `duplex.on_barge()`（无 duplex 则 `tts.cancel_current()`）；`_on_partial_pcm` → 线程 ASR（`_boost` 16k）→ 去重 → `orch.note_voice_partial(text)`；`snapshot` 增 `aec/duplex_mode/last_partial` 与 `duplex` 快照。
- 新增 `core/_test_aec.py`（AEC 合成验收）、`core/_test_duplex_voice.py`（FakeAEC/FakeSD/FakeVAD 全双工、partial、半双工回退、VoiceChat 接线）、`core/_test_aec_integration.py`（真 AEC×tts2 tee×MicListener：播报中仅回声 → 0 条用户句子、0 次 barge；双讲 → barge 1 次且近端句子送达）。
- `core/Lively.spec` hiddenimports 增加 `duplex`、`aec`。

### 实测发现（basalt 35B `/v1/live/start`，服务端不改，客户端适配）
1. live 服务端固定 `max_new=512`（body `max_tokens` 未透传），思考 token 计入 512 → `reasoning_effort=medium` 会把额度吃光、finish=length 且 0 content。适配：live 路径 `enable_thinking=False`；且 `_answer_live` 遇「无 aborted、无已发段、text 为空」时**不关回合**，落回 `chat_stream`（自带更大预算，fallback=True，同 reply_id）。
2. 帧注入后 35B 可能把 `<think>…</think>` 当普通 content 吐出 → `_ThinkStripper` 流式过滤（标签跨 delta 拆分也处理）。
3. 真实冒烟：首 content 968ms；`live_post_frame` 被服务端接受（ok=True）且模型确实按补充改口重数；`cancel_live` 后 10.9ms 收到 done、finish=cancelled、text 冻结不再增长。真 Orchestrator e2e：steer 同 reply_id `lively-chat1-1` 注入生效（first_token 777ms）；interrupt 旧回合 23ms 内 aborted，新回合 `lively-chat1-3` first_token 602ms。

### 打包与重启（2027-01-02 08:49–08:53）
- 重打包成功：`core\_build_duplex.err.log`；新 `Lively.exe` 292,855,928 B @ 08:49:34；旧 exe 备份为 `Lively.exe.bak-before-duplex-20270102`。
- 仅重启 Lively.exe（未碰 basalt / 未用 START-LIVELY.cmd）。`GET :5003/events` → `status.voicechat` 出现新字段 `aec/duplex_mode/duplex` 快照；`POST /talk` 真 35B live 冒烟：`reply_segment lively-chat1-1`（final）→ `duplex_state speaking` → `reply` → `duplex_state idle`，`duplex.stats{utterances:1,none:1,segments:3}`、`tts.calls:1`。
- 详细验收矩阵与未验证项见 `reports/duplex_report.md`。

## 2027-01-02（续）— basalt live 透传闭环：`max_tokens`/`enable_thinking`/`reasoning_effort` + Lively 调回思考

用户批准给 basalt live 路径透传参数；basalt 侧改动另记 `D:\basalt\src\basalt\docs\live_passthrough.md`。详细证据见 `reports/duplex_report.md` §7。

### basalt 侧（D:\basalt\src\basalt，改前备份 `*.bak-before-live-passthrough-20270102`）
- `serve/frontend.py`（+32/-23）：新增 `thinking_kwargs(req)`，chat 与 live 共用同一套 enable_thinking / reasoning_effort / reasoning_budget / chat_template_kwargs 归一化；`openai_to_messages` 改调用它（chat 行为不变）。
- `serve/handler_live.py`（+8/-1）：`/v1/live/start` 的 `max_tokens`/`max_completion_tokens` 显式传入时透传（显式 0/-1=剩余上下文；两者都未传保持旧默认 512）；`thinking_kwargs(req)` 透传；`svc.reasoning_budget(req)` 校验非法值（400）；把 `max_new/kwargs/request` 传给 `inject_update`。
- `serve/live_service.py`（+78/-12）：`inject_update(..., max_new=512, kwargs=None, request=None)` 把 thinking kwargs 交给 `svc.prepare`（模板渲染 + `phase_sampling`）；按 chat 路径 `answer_budget(request, max_new, svc.reasoning_budget(request))` 给思考设预算并保留回答预留（`answer_room=auto`），到预算在干净点写 `dialect.reasoning_close` 并下一 pass 续写答案；思考 pass cap 受 `budget - thought` 限制；修复 done.finish 恒为 length（现 stop/cancel/length）、reasoning_tokens 恒 0、空 pass `t` 未绑定；注入帧 token 记入跨 pass 提示尾 `tail`（预算回绕/多 pass 不丢帧）。
- `serve/tests/test_live_frame.py`（+168/-1）：新增 `LiveThinkingEngine` + `LivePassthrough` 7 用例（thinking_kwargs 归一化、max_tokens 透传/默认512/0=剩余上下文、enable_thinking=false、reasoning_effort 进提示且 reasoning/content 分流 finish=stop、思考预算回绕保回答、显式小预算仍答、非法 reasoning_budget 400）；`LivePassthrough` 7/7 OK，`test_live_frame + test_reasoning_effort + test_reasoning_enabled` 合并 `Ran 59 tests OK`。
- 重启 :8080 35B：改前 CIM 进程记录 `reports/basalt-35b-proc-before-restart-20270102.json`、PEB cwd/env 记录 `reports/basalt-35b-env-before-restart-20270102.json`（旧链 53120→14680→102280→67716）；只停 35B 树后同 cwd/env 启动（新链 34908→93572→58196→83848；日志 `D:\basalt\logs\serve-win-35b-passthrough-20270102.log`）；`/health` loaded=true，:8081 4B（PID 50172）与配置未动。

### Lively 侧（改前备份 `core\*.bak-before-passthrough-20270102`，旧 exe 备份 `Lively.exe.bak-before-passthrough-20270102`）
- `core/engine.py`：新增 `live_start_body(...)`；`BasaltEngine.live_start` 显式发送 `max_tokens`/`enable_thinking`/`reasoning_effort`（无开关无 effort 的旧调用仍 `reasoning_effort=low` 向后兼容）。
- `core/workers.py`：`ChatBrainWorker._answer_live` 调回 `enable_thinking=True, reasoning_effort=REASONING("medium"), max_tokens=MAX_TOKENS(4096), temperature=0.4`；`_ThinkStripper` 与无内容回落 `chat_stream` 同 reply_id 兜底保留。
- `core/_test_duplex.py`：新增 `test_live_start_body_passthrough`、`test_chat_worker_live_passes_passthrough_args`；`_test_duplex`、`_test_live_cancel`、`_test_live_path`、`_test_wiring` 全过。

### 真 35B 冒烟（`reports/smoke_live_passthrough_20270102.txt`、`reports/smoke_duplex_passthrough_20270102.txt`）
- 思考开（enable_thinking=true, reasoning_effort=medium, max_tokens=4096）：finish=stop，content 32 字无 `<think>`，reasoning 36 字单独走 reasoning；首 reasoning 1.087s / 首 content 1.368s / 总 1.619s。
- 思考关（enable_thinking=false, max_tokens=1200）：finish=stop，content 21 字，reasoning 0；首 content 0.268s / 总 0.409s。
- steer（live_post_frame）帧接受 true、finish=stop、模型改口；interrupt（cancel_live）done 30.1ms、finish=cancelled。
- 真 Orchestrator e2e：steer 同 reply_id lively-chat1-1、reply_segment 14(8 final)→reply 171 字、aborted=false、fallback=null、first_token_ms=1140、note ok=True；interrupt 延迟 48.8ms，旧 lively-chat1-2 aborted 保留已播段，新 lively-chat2-3 58 字 first_token_ms=899、fallback=null。

### 重打包与重启（2027-01-02 09:28–09:3x）
- PyInstaller 成功：`dist\Lively.exe` 292,856,527 B @ 09:28:14（日志 `core\_build_passthrough.out.log/.err.log`）；复制到根目录替换（旧 292,855,928 B 已备份）。
- 仅重启 Lively.exe（旧 PID 60264/91008 → 新 65988 bootloader + 102868 监听 :5003）；未碰 basalt（:8080 PID 58196 保持，:8081 PID 50172 保持）。
- 打包版真 35B 冒烟（`reports/smoke_packaged_lively_20270102.txt`）：`POST /talk` → `reply_segment lively-chat1-1 idx0`（"你好" 非final → "你好呀，我在呢～" final）→ `reply{text:"你好呀，我在呢～", reasoning:"User just wants a simple greeting, one sentence. No action needed.", aborted:false, first_token_ms:472}` → duplex 回 idle；无 fallback；思考已开且 content 正常、reasoning 独立。
