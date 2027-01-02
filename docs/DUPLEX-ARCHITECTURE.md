# Lively 真全双工验收报告（2027-01-02）

方案：`PLAN-2027-01-02-真全双工.md`（P0 引擎层 → P1 对话层 → P2 语音层）。
变更清单：`CHANGELOG.md` 2027-01-02 条目。所有改动文件均有 `*.bak-before-duplex-20270102` 备份。
未触碰：`tft_pc_agent\`、basalt 服务（:8080 / :8081 / :5001 / :5000）。

## 1. 最终结果概览

| 层 | 模块 | 状态 |
|---|---|---|
| P0 | `core/engine.py`（LiveHandle / live_start / live_post_frame→bool / cancel_live / cancel 覆盖 live；MockEngine 同步） | 完成，单测全过 + 真 35B 冒烟过 |
| P1 | `core/duplex.py`（TurnState、DuplexCoordinator、规则四分类）、`trigger/router/workers/orchestrator/tts2/main` 接线 | 完成，单测 + e2e（Mock/真 35B）全过 |
| P2 | `core/aec.py`（纯 NumPy AEC）、`D:\Skydive\voice.py`（全双工 MicListener + 回声尾巴守卫 + partial + barge）、`core/voice_chat.py` 接线、`tts2` 参考信号 tee | 完成，AEC 单测 + 真 AEC×语音层联测全过 |
| 打包 | `core/Lively.spec` 增 `duplex`, `aec`；重打包 `Lively.exe` | 见 §6 |

## 2. 验收口径对照（方案 §3）

| 验收点 | 目标 | 实测/证据 | 结论 |
|---|---|---|---|
| barge → TTS 停播延迟 | < 150 ms（事件时间戳） | `_test_duplex_voice`：`on_barge_signal → tts.cancel_current` 0.02 ms；`_test_duplex`：`duplex.on_barge → cancel_current` 0.01 ms；真 35B e2e：interrupt 后旧回合 23 ms 内 aborted 关闭；`cancel_live` 真服务端 10.9 ms 内 done | ✅ |
| 播报中插话分类正确率 | 100%（interrupt/steer/queue/backchannel/空闲 none） | `_test_duplex.py::test_rules_*` 全绿：句首命令（停/别/不对/换个…排除「停车」等名词）、补充（还有/顺便/加上/再…）→ steer、phase=speaking 且 ≥4 字 → interrupt、phase=thinking 短句无疑问词 → steer、backchannel（嗯/哦/好/对/短语气词≤6字）→ backchannel、空闲 → none；typed text active：continuation→steer 否则 interrupt | ✅（规则路径） |
| 丢话率 | 0（queue 必达） | `_test_duplex`：queue → pending；steer 入 inbox、回合已结束也入 pending 不丢；worker 结束时剩余 inbox 转 pending；`drain_pending` 带 `_draining_until` 防双派（e2e queue 自动派发 PASS）；router busy 且 disp≠None → `_defer_to_duplex`（requeue） | ✅ |
| interrupt 后新回合首 token 延迟 | 记录实测 | 真 35B e2e：新回合 `lively-chat1-3` first_token=602 ms，since_trigger=629 ms（打断语「不对，换个内容，只数到五。」） | ✅ 已记录 |
| steer 不换回合、注入生效 | reply_id 不变；注入生效点 ≤1 窗口 + 首 token | 真 35B e2e：reply_id 保持 `lively-chat1-1`，note `chat steer -> live_post_frame ok=True`，模型输出按补充改口（数到 12）；first_token=777 ms。Mock e2e：1 reply、5 段、同一 reply_id | ✅ |
| AEC 播放中 0 条「自己回声转成用户句子」 | AEC 指标 + 全链 | AEC 单测（`_test_aec`）：残余/混合能量比 0.0884（≤0.30）、聚合 ERLE 10.51 dB（≥10）、延迟估计 140 ms、双讲近端保留 0.915（≥0.6）、100 块耗时 18 ms；真 AEC×tts2 tee×MicListener 联测（`_test_aec_integration`）：播报中仅回声 4.6 s → on_speech **0 条**、barge **0 次**、echo_tail_blocks=151、ERLE 17.6 dB；双讲（收敛后加近端）→ barge 1 次、近端句子 0.78 s 送达 on_speech | ✅（合成声学；真麦克风/真喇叭待现场验证，见 §5） |
| core 现有单测回归 | 全过 | 见 §4 | ✅（服务依赖项见 §5） |
| 重打包 Lively.exe + 冒烟 | 通过 | 见 §6 | 见 §6 |

## 3. 实测发现与客户端适配（basalt 服务端未改）

1. **live 路径 512 token 硬上限**：`handler_live._live_start → inject_update(max_new=512)`，请求体 `max_tokens` 未透传；思考 token 计入 512。`reasoning_effort=medium` 实测把 512 吃光（reasoning 810~2000 字、content 0、finish=length）；legacy `chat_stream` 同 prompt 正常（finish=stop，text 711 字，reasoning 1221 字，8.2 s）。
   - 适配：`ChatBrainWorker` live 路径改传 `enable_thinking=False`；且 `_answer_live` 结束若是「无 aborted、无已发段、text 空」（如回答仍被思考耗尽）→ 不 `on_reply_end`，记 note，返回 True 由 `_answer_fallback`（chat_stream，reasoning_effort=medium）用**同一 reply_id/回合**补答（fallback=True）。单测 `test_live_degenerate_falls_back_to_chat_stream` 覆盖。
   - 建议（留待批准，未做）：给 basalt live 透传 `max_tokens`/`enable_thinking`。
2. **帧注入后 `<think>` 泄漏进 content**：真 35B 在 steer 后输出 `…18<think>用户改主意了…</think>1、2…`，会被 TTS 念出来。适配：`_ThinkStripper` 流式剔除（跨 delta 拆分的开/闭标签都处理，单测 `test_think_stripper_split_deltas`）。
3. **AEC 自检污染 + 残余回声仍被 VAD 判「语音」**：
   - `create_echo_canceller()` 在同实例上跑 `_synthetic_check` 后未 reset，返回的实例已带 4 s 合成状态（blocks/ref_samples≠0、converged=True）。修复：自检通过后 `reset()` 再返回；`_test_aec_integration` 断言返回实例 `blocks==0, converged is False`。
   - 干净 AEC 实测：回声路径收敛约 2.2 s（直推 16k 参考）/约 5.3 s（经 tts2 32k→16k tee 参考路径）；收敛后残余/回声能量比 ~0.03–0.06（ERLE 13–17 dB），但残余仍是语音谱、RMS 150–220（int16），webrtcvad 仍把 68/82 帧判成语音 → 仅靠 AEC 会回声成句。
   - 适配：`MicListener` **回声尾巴守卫**（仅真实 AEC：`stats()` 存在时生效；测试替身 FakeAEC 无 stats → 视为理想消除、残余即近端）：AEC 未收敛 → 播报中整块丢弃；收敛后自适应「回声尾巴底噪」`floor`（每段播报从参考活跃块前 8 块中位数 bootstrap，尾巴块 0.08/0.92 EMA 更新、近端判定时冻结；`ref_active` 由 AEC `stats()` 提供），残余 RMS < `max(barge_gate=120, 2.2×floor)` 判为回声尾巴：不报 barge、不进 VAD/partial、清空句子状态。离线扫描：仅回声 4.6 s 假触发 0 块；双讲（近端=回声 RMS 及 0.5×回声）检出 33/119、27/119 块并命中 barge。
4. **`<think>` 之外**：真机麦克风/AEC 参考的物理时延（声卡播放缓冲）需计入 AEC 总延迟估计（当前 `max_delay_ms=350` 覆盖；若实际更大需调大）。

## 4. 测试证据（2027-01-02 最终回归，默认 Python env，cwd=`core`，PYTHONPATH=`core;D:\Skydive`）

新增/相关：
| 脚本 | 结果 | 关键断言 |
|---|---|---|
| `_test_live_cancel.py` | 全过 | 假 SSE 服务端 cancel → 服务端 token 5/400、客户端 15 ms done、finish=cancelled；delta 顺序；post_frame bool |
| `_test_duplex.py` | 全过（连跑 3 次稳定） | 规则四分类；coordinator partial/steer/queue/backchannel；interrupt（live cancel+tts stop+已播段保留+「已说到」上下文）；barge cancel 0.01 ms；e2e steer（同 reply_id、注入生效、分段 TTS 按序）；e2e interrupt（旧 aborted+新回复）；e2e queue 自动派发；backchannel 不唤醒；轮换 2 chat brain；live 退化兜底；think stripper |
| `_test_live_path.py` | ALL PASS | 原有 live 路径（含旧帧过期丢弃） |
| `_test_wiring.py` / `_test_orchestrator.py` | ALL PASS | 既有接线/全链路 |
| `_test_aec.py` | ALL AEC TESTS PASS | 残余比 0.0884、ERLE 10.51 dB、双讲保留 0.915、无参考保真 1.0、100 块 18 ms、p99 0.37 ms、异常输入 fail-open |
| `_test_duplex_voice.py` | ALL DUPLEX-VOICE TESTS PASS | 全双工 idle；播报中 barge 每爆发一次+on_speech 仍达（两段爆发各一次）；partial 8 窗；半双工回退不变；VoiceChat partial→ASR→note_voice_partial；barge→cancel_current 0.02 ms、backchannel 续播 |
| `_test_aec_integration.py` | ALL AEC-INTEGRATION TESTS PASS | 真 AEC×tts2 tee：残余/mic=0.029、ERLE 15.3 dB、delay 140.0 ms、converged；仅回声播报 0 句 0 barge；双讲 barge 1 次 + 近端句 0.78 s |

批量回归（`_test_*.py` 全部脚本）：
- 通过：`_test_agent_worker` `_test_brain_arch` `_test_delegate_bridge` `_test_desktop_executor` `_test_dialogue_console` `_test_engine_compact` `_test_exec_agent` `_test_fastpath` `_test_intent_split` `_test_live_path` `_test_merged_action` `_test_orchestrator` `_test_percept_gate` `_test_perception` `_test_queued_executor` `_test_timeline_n` `_test_timeline_trigger` `_test_tri_state` `_test_wiring` `_test_live_cancel`；`_test_dual_brain` `_test_user_action` `_test_fastloop_routing` 单独重跑通过（批量并发跑时因 0.3 s 等待窗口在负载下超时；`_try_fastpath` 首次调用 ~185 ms + 线程启动为既有开销，与本次改动无关；`_test_fastloop_routing` 批量直接失败、单独跑通过）。
- 环境依赖（与本次无关，基线同）：`_test_tts2`、`_test_barge` 需 TTS :5000（未运行，连接拒绝）；`_test_real_scenario` 需 TTS :5000 + ASR :5001；`_test_voice_chat` 在 :5000/:5001 未起时仍有原有的 toggle 竞态（测试假 worker 50 ms 后才置 active=True，断言时读到 active）。:5000/:5001 本次未启动（未获授权动机：GPU 已被 35B 占用，避免 OOM basalt）。
- `_test_fastloop_deadline` `_test_fastloop_driver_lock`：基线行为，未受本次影响。

真 basalt 35B 冒烟（服务端 :8080，未改未杀）：
- `live_start(enable_thinking=False)`：首 content delta 968 ms；
- `live_post_frame("[用户补充] 只数到十就行")` → True，服务端接受，模型输出里出现「用户改主意了…只数到十」并重新从头数；
- `cancel_live` → True，done 10.9 ms 后到达，finish=cancelled，text 长度取消前后 152→152（服务端停流）；
- 真 Orchestrator + BasaltEngine e2e：steer 同 reply_id=`lively-chat1-1`（first_token 777 ms）；interrupt 旧 reply=`lively-chat2-2` 23 ms 内 aborted（spoken_segments 保留），新 reply=`lively-chat1-3` first_token 602 ms、since_trigger 629 ms，text「1、2、3、4、5」。

## 5. 未验证 / 受限项（诚实声明）
- **真麦克风 + 真喇叭 + 真 TTS 播放**的端到端语音验收未做：本机 :5000（AstraTTS）/:5001（ASR）未运行，且 35B 占用显存（15420/16303 MiB），为避免 OOM basalt 未启动它们。AEC 与语音层用合成声学闭环验证（`_test_aec*`、`_test_duplex_voice`）。
- 4B :8081 语义细分分类器（`_make_duplex_classifier`）未连真 4B 验证（:8081 当前未监听）；不可用时自动回落规则结果（异常→None→queue）。规则路径已全测。
- `_test_tts2` / `_test_barge` / `_test_voice_chat` / `_test_real_scenario` 因 :5000/:5001 未起未回归（基线同）。

## 6. 打包与重启
- `core\Lively.spec`：`hiddenimports` 增 `duplex`、`aec`；`Analysis-00.toc` 确认两者均已打包（`aec.py` / `duplex.py`），`warn-Lively.txt` 无 missing `aec`/`duplex`。
- 打包命令（cwd=`Lively\core`，默认 env python 3.13.14 + PyInstaller 6.22.3）：`python -m PyInstaller --clean --noconfirm Lively.spec --distpath dist --workpath build` → 成功，日志 `core\_build_duplex.err.log`（stdout 空，PyInstaller 写 stderr）。产物 `core\dist\Lively.exe` 292,855,928 B @ 2027-01-02 08:49:34。
- 备份：旧 `Lively.exe`（292,784,989 B @ 06:46）→ `Lively.exe.bak-before-duplex-20270102`。
- 重启：仅停 Lively.exe 旧进程（PID 49400/59424），**未**使用 `START-LIVELY.cmd`（它会杀 :8080/:8081 basalt，绝对不跑）；以同样环境（`LIVELY_DIFF=0.05`、`LIVELY_FASTLOOP_URL=http://127.0.0.1:8081`、CUDA/basalt PATH）启动新 exe（PID 60264 bootloader + 91008 子进程），:5003 正常。
- 冒烟：
  - `GET /events` → `status.voicechat` 含新字段 `aec:false, duplex_mode:"half"` 及 `duplex{phase:"idle",stats{...}}`（旧 exe 无此字段）。
  - `POST /talk {"text":"请从一数到十五，每两个数字之间用顿号隔开，只输出数字，不要解释。"}` → 真实 35B live 路径：`reply_segment{reply_id:"lively-chat1-1", idx:0, final:true, text:"1、2、3、4、5、6、7、8、9、10、11、12、13、14、15"}` → `duplex_state speaking` → `reply{reply_id…, reasoning:"Simple request, just output numbers.", to_user…}` → `duplex_state idle`；`duplex.stats: utterances=1, none=1, segments=3`；`tts.calls=1`（TTS 服务未起，仅入队）。


---

## 7. 2027-01-02 续：basalt live 透传闭环（§3 的临时适配已调回）

上节 §3.1/§3.2 的「服务端不改」临时适配已按用户批准完成服务端修复并调回；basalt 侧详细说明见
`D:\basalt\src\basalt\docs\live_passthrough.md`。

### 7.1 basalt 侧（D:\basalt\src\basalt，备份 `*.bak-before-live-passthrough-20270102`）
- `serve/frontend.py`（+32/-23）：新增 `thinking_kwargs(req)`，chat/live 共用同一套 thinking 归一化（chat 行为不变）。
- `serve/handler_live.py`（+8/-1）：`/v1/live/start` 透传 `max_tokens`/`max_completion_tokens`（显式 0/-1=剩余上下文；都未传保持旧默认 512）、`thinking_kwargs(req)`、校验 `reasoning_budget`；全部传入 `inject_update`。
- `serve/live_service.py`（+78/-12）：`inject_update(..., kwargs, request)` 把 kwargs 交给 `svc.prepare`（thinking 渲染 + `phase_sampling`）；按 chat 路径 `answer_budget` 给思考设预算并保留回答预留（`answer_room=auto`），到预算在干净点写 `dialect.reasoning_close` 并续写答案（content 不再被挤成 0）；修复 `finish` 永远 length（现在命中 stop→`stop`、取消→`cancel`）与 `reasoning_tokens` 写死 0；注入帧 token 记入跨 pass 提示尾，预算续写/多 pass 后不丢帧。
- `serve/tests/test_live_frame.py`（+168/-1）：新增 `LivePassthrough` 7 用例；与 `test_reasoning_effort`/`test_reasoning_enabled` 合并回归 `Ran 59 tests OK`。
- 重启：仅 :8080 35B（旧 PID 53120→14680→102280→67716；先落盘 CIM 进程记录 `reports/basalt-35b-proc-before-restart-20270102.json` 与 PEB cwd/env 记录 `reports/basalt-35b-env-before-restart-20270102.json`）；新 PID 34908→93572→58196→83848；日志 `D:\basalt\logs\serve-win-35b-passthrough-20270102.log`。4B :8081 与配置 `basalt_config-fastloop-4b.json` 未动。

### 7.2 Lively 侧（备份 `core\*.bak-before-passthrough-20270102`）
- `core/engine.py`：新增 `live_start_body(...)` 构造 `/v1/live/start` 请求体；`BasaltEngine.live_start` 显式发送 `max_tokens`、`enable_thinking=True/False`、`reasoning_effort`（旧调用默认仍 `reasoning_effort=low`，向后兼容）。
- `core/workers.py`：`ChatBrainWorker._answer_live` 调回 `enable_thinking=True, reasoning_effort=self.REASONING("medium"), max_tokens=self.MAX_TOKENS(4096), temperature=0.4`；`_ThinkStripper` 与「无内容→chat_stream 同 reply_id 兜底」保留。
- `core/_test_duplex.py`：新增 `test_live_start_body_passthrough`、`test_chat_worker_live_passes_passthrough_args`；`_test_duplex` / `_test_live_cancel` / `_test_live_path` / `_test_wiring` 全过。

### 7.3 真 35B 冒烟（:8080；原始输出 `reports/smoke_live_passthrough_20270102.txt`、`reports/smoke_duplex_passthrough_20270102.txt`）
| 用例 | 结果 |
|---|---|
| A 思考开（`enable_thinking=true, reasoning_effort=medium, max_tokens=4096`） | `finish=stop`；content 32 字无 `<think>`；reasoning 36 字单独走 reasoning；首 reasoning 1.087s、首 content 1.368s、总 1.619s |
| B 思考关（`enable_thinking=false, max_tokens=1200`） | `finish=stop`；content 21 字；reasoning 0；首 content 0.268s、总 0.409s |
| C `live_post_frame` steer | 帧接受 `true`；`finish=stop`；模型按补充改口（输出含内联 `<think></think>`，Lively `_ThinkStripper` 会剔除） |
| D `cancel_live` interrupt | done 30.1ms；`finish=cancelled`；取消后停止增长 |
| Lively Orchestrator e2e steer（真 35B） | 1 个 reply（`lively-chat1-1`），`reply_segment` 14 条（8 final）→ `reply` 171 字，`aborted=false`，`fallback=null`；note `chat steer -> live_post_frame ok=True`；模型只数到 3 并「好的收到。」；`first_token_ms=1140` |
| Lively Orchestrator e2e interrupt（真 35B） | `duplex_interrupt` 延迟 48.8ms；旧 `lively-chat1-2` aborted、18 字、已播段 [0,1] 保留；新 `lively-chat2-3` 58 字、`first_token_ms=899`、`fallback=null`；TTS 已取消 |

备注：首次 steer 测试说「改成只数到3…」（无「还有/顺便」续接标记）被规则判为 interrupt（预期行为），改用「还有，改成只数到3…」后 steer 正常；真 35B 冒烟中 `reply_segment`→`reply` 正常。

### 7.4 重打包与重启
- 备份旧 exe：`Lively.exe.bak-before-passthrough-20270102`（292,855,928 B）。
- 重打包：cwd=`core`，`python -m PyInstaller --clean --noconfirm Lively.spec --distpath dist --workpath build`，日志 `core\_build_passthrough.err.log`。
- 仅重启 Lively.exe（环境 `LIVELY_DIFF=0.05`、`LIVELY_FASTLOOP_URL=http://127.0.0.1:8081`、PATH 前置 CUDA v13.4\bin + basalt bin，cwd=Lively 根；未碰 basalt 任何进程）；启动后验证 `:5003` 正常、`:8080` 仍健康、`:8081` 未动。

### 7.5 打包/重启实测结果（2027-01-02 09:28–09:35）
- PyInstaller（cwd=`core`）exit 0：`core\dist\Lively.exe` 292,856,527 B @ 09:28:14（`core\_build_passthrough.out.log` / `.err.log`）；备份旧 exe 292,855,928 B 为 `Lively.exe.bak-before-passthrough-20270102`；根目录 `Lively.exe` 已替换为 292,856,527 B。
- 仅重启 Lively.exe：旧 PID 60264/91008 → 新 65988（bootloader）+ 102868（监听 :5003）；basalt 35B :8080 保持 PID 58196（链 34908→93572→58196→83848，health loaded=true），4B :8081 PID 50172 保持未动。
- 打包版真 35B 冒烟（`reports/smoke_packaged_lively_20270102.txt`）：`POST :5003/talk {"text":"简单打个招呼，一句话就好。"}` → `user_speech` → `duplex_state lively-chat1-1` → `reply_segment idx0 "你好" final=false` → `reply_segment "你好呀，我在呢～" final=true` → `reply{reply_id:"lively-chat1-1", text:"你好呀，我在呢～", reasoning:"User just wants a simple greeting, one sentence. No action needed.", aborted:false, first_token_ms:472}` → `duplex_state ""`（idle），duplex.stats segments=2；无 fallback/无 aborted/无 think 泄漏。
