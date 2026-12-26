# Lively

> 本地实时桌面助手：让 AI **边对话、边看屏幕、边动手** —— 双环快环架构，指令到执行全链路 **<500ms**。
>
> 本项目基于 basalt 引擎分支 [`lxh999/basalt-live-routes`](https://github.com/lxh999/basalt/tree/lxh999/basalt-live-routes) 开发（本地视觉大模型推理引擎，负责 live 路由与图像注入）。

Lively 是一个专门服务于本地大模型的自动化助手：它通过对话控制台与用户自然语言交互，用本地视觉大模型（VLM）感知屏幕并做决策，再通过 USB HID 硬件注入把键鼠动作落到真实屏幕上。核心是一个**双环低延迟快环（fast loop）**：急停反射、几何指令直通、VLM 规划三环并行，插话不打断正在执行的计划。

- **通用**：任何软件、任何游戏都能驱动，不绑定特定应用
- **本地**：对话、感知、决策全部在本机完成，不依赖云端
- **低延迟**：插话→动作下发 <500ms

---

## 架构

```
┌──────────────────────────────────────────────────────────────┐
│ 用户（语音 / 文字）                                           │
│        │                                                      │
│        ▼                                                      │
│  对话控制台  :3080（DSH）                                    │
│        │ 工具调用（lively_see / lively_act / …）             │
│        ▼                                                      │
│  Lively API bridge  :5003                                   │
│   ├─ 感知：dxcam 30fps 抓屏 + 帧差触发 + 降重采样          │
│   ├─ 决策：本地 VLM 引擎 :8080（双槽、512K 上下文、KV 缓存）│
│   ├─ 双环快环 /fastloop：反射环 + 几何直通 + VLM 规划环     │
│   └─ 执行：批量 HTTP → 开发板桥 → USB HID 注入              │
│        │                                                      │
│        ▼                                                      │
│  开发板（USB HID 桥）                                       │
│   └─ 20ms 轮询、连点原语、真实位移光标记账                  │
└──────────────────────────────────────────────────────────────┘
```

### 双环快环（fast loop，核心设计）

| 环       | 职责                                      | 节奏       | 实测延迟                  |
| ------- | --------------------------------------- | -------- | --------------------- |
| 本地反射环   | 50ms tick 盯屏幕变化（0.5ms 帧差），急停/弹窗即停手，不问模型 | 50ms     | 64.9ms/tick           |
| 本地几何指令  | "点屏幕中心 / 按回车 / 连点 5 下"直接解析成动作下发         | 即时       | **0.2ms 解析，全程 ~23ms** |
| VLM 规划环 | 复杂语义指令唤醒模型看画面出动作块；插话不作废旧思考              | ~150ms/圈 | **插话→决策 54~57ms**     |

插话延迟控制靠三层配合：

1. **固定帧锚** —— planner 历史里的图永远用同一张 JPEG（画面变化由末尾文本承载），前缀逐字节稳定 → KV 缓存跨轮全命中
2. **注入指令固化进历史** —— 模型响应过的指令变成历史 user/assistant 轮（有界 8 轮），之后逐轮稳定 → 缓存全命中。注入轮是必须的一次重读（约 1s"学费"），下一轮立即恢复 99%+ 命中
3. **插话不作废当前计划** —— 当前计划本身就是对屏幕的正确反应，照常执行；新指令下一轮生效

---

## 性能基线（实测）

> 以下数据在单机环境下实测。测试平台：**AMD Ryzen 9 7950X3D（16 核 32 线程）、NVIDIA GeForce RTX 5070 Ti（16GB 显存）、64GB 内存、2TB NVMe SSD**。VLM 模型 Qwen4-35B-A3B（MoE，A3B 激活），4bit 量化，512K 上下文。

| 指标            | 实测            | 说明                    |
| ------------- | ------------- | --------------------- |
| 本地几何指令 → 板子   | **~23ms**     | 0.2ms 解析 + HTTP       |
| 插话 → 决策完成     | **54~57ms**   | 固化历史后                 |
| 插话注入轮（第一次重读）  | ~1.0s         | 固化前的一次性"学费"           |
| 连续轮决策（缓存全命中）  | **中位 106ms**  | `1415/1414c` 100% 命中  |
| 插话 → 动作下发（干跑） | **<500ms**    | 固化历史 + 反射环 + 几何直通共同达成 |
| 板端连点          | ~1800 次/分钟    | click_here 原语         |
| 取帧 + JPEG 编码  | 37ms          | 1280 宽 q82            |
| /act 批下发      | 20~40ms       | 分批直发                  |
| 引擎解码（干净）      | 150~263 tok/s | —                     |

> 物理限制说明：注入指令后**第一次**重读是必须的（约 1s），这是"学费"；固化后连续轮全部 100% 缓存命中。

---

## 组件

| 组件               | 职责                            |
| ---------------- | ----------------------------- |
| 对话控制台（DSH，:3080） | 自然语言交互入口，人设/规则/工具定义           |
| Lively（:5003）    | API bridge：感知、决策、双环快环、执行      |
| VLM 引擎（:8080）    | 本地视觉大模型推理（双槽、512K 上下文、KV 池共享） |
| 开发板桥             | USB HID 键鼠注入，20ms 轮询消费指令      |

### Lively core/ 模块

| 文件                                              | 职责                                                |
| ----------------------------------------------- | ------------------------------------------------- |
| `main.py`                                       | 入口：读环境变量、装配感知/决策/执行                               |
| `console2.py`                                   | HTTP API 服务（:5003），全部路由见 API 一览                   |
| `perception.py`                                 | dxcam 30fps 抓屏 + 帧差 + 帧序列                         |
| `vision_bridge.py`                              | 帧编码 JPEG、source/image 序列                          |
| `video_stream.py`                               | NVENC H.264 连续编码 → mp4 环形缓冲（模型 video 模态）          |
| `stream_sampler.py`                             | **通用降重采样**：5FPS 上限 + 8×4 网格帧差 + 历史窗口裁剪（0.5ms/帧）   |
| `engine.py`                                     | 引擎客户端：live 路由、图像注入                                |
| `workers.py`                                    | 主脑/工人/协调器：历史压缩触发比控制                               |
| `fast_loop.py`                                  | **双环快环**：本地解析器 + 反射环 + VLM 规划环（固定帧锚 + 固化历史插话优化）   |
| `executor_desktop.py`                           | 桌面执行器 + `board_batch()` 板子分批直发（repeat/click_here） |
| `orchestrator.py` / `router.py` / `fastpath.py` | 编排/路由/快速通道                                        |
| `timeline.py`                                   | 时间轴记录（timeline.jsonl）                             |
| `trigger.py`                                    | 屏幕变化触发器（diff ≥ 0.05 唤醒决策）                         |
| `voice_chat.py` / `tts2.py`                     | 语音对话/合成                                           |
| `agent_tools.py`                                | 对话控制台侧工具定义（lively_see / lively_act）               |

---

## API 一览（Lively :5003）

| 路由                     | 方法       | 用途                                       |
| ---------------------- | -------- | ---------------------------------------- |
| `/health`              | GET      | 健康检查                                     |
| `/frame`               | GET      | 当前屏幕帧（JPEG）                              |
| `/act`                 | POST     | 执行动作批次（分批直发，`verify:true` 可整批确认）         |
| `/events` `/broadcast` | GET/POST | SSE 事件流                                  |
| `/talk` `/voicechat`   | POST     | 对话/语音通道                                  |
| `/fastloop`            | GET/POST | **双环快环**（op=start/stop/config/say/estop） |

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
# 启动（干跑验证）
curl -X POST http://127.0.0.1:5003/fastloop -H "Content-Type: application/json" \
  -d '{"op":"start","goal":"当前目标","dry_run":false,"think":false,"max_tokens":200,"image_max_side":960}'

# 下指令（对话中随时）：{"op":"say","text":"点屏幕中心"}
# 急停：{"op":"estop"}   退出：{"op":"stop"}
# 查状态：GET /fastloop
```

- 明确几何指令本地直通（~23ms），复杂语义走 VLM 规划
- **勿与其他驱动方式同时操作同一画面**（两个司机抢方向盘）
- 长会话（>10 万 token）缓存必然被挤、每轮重读 10~30s，不适合逐帧驱动操作；实时操作一律走 /fastloop

---

## 板端桥协议

PC 写入指令文件，板端 20ms 轮询消费：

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
- 坐标换算系数与分辨率/DPI 绑定：换分辨率必须重新实测校准（参考值：2560×1440、DPI96、加速关闭时 1 个 HID MOVE count ≈ 1.5 物理像素）
- 落点精度实测：0.00 / 1.00 / 1.00 / 2.24 px
- 单次点击内置耗时 45ms（settle 20ms + hold 25ms）

---

## 快速开始

1. **装好运行环境**：Python 3.x（构建用 PyInstaller）、本地 VLM 引擎、一块支持 USB HID 注入的开发板（或等价 HID 桥）
2. **配置引擎**：本地 VLM 引擎开 512K 上下文、双槽、KV 池共享
3. **部署 Lively**：
   ```bash
   # 开发模式直接跑
   python core/main.py
   # 或构建单文件
   pyinstaller Lively.spec
   ```
4. **启动**：`START-LIVELY.cmd` 一键拉起（引擎 → Lively → 开发板桥 → 对话控制台）
5. **开始驱动**：通过对话控制台或 `/fastloop` 下指令

> 注意：默认会停掉占用引擎端口的旧进程；与已有服务共存时需手动管理端口。

---

## 已知限制

1. **长会话上下文爆炸**：每次取帧的截图永久留在对话历史，堆 30+ 张后每轮预填充 20~30s。对策：实时操作走 /fastloop；长会话定期重开。
2. **KV 缓存失效重读**：挤掉一张历史图会让其后全部缓存失效。对策：控制图片数、开新会话。
3. **引擎 prefill 偏慢**（6500~7300 tok/s）：全量重读是延迟放大器。对策：快环固化历史绕开。
4. **板端桥并发冲突**：所有调用方共用一个指令文件，多司机同时写会互相覆盖。对策：同一时刻只让一个驱动操作。
5. **SCALE 与分辨率绑定**：换分辨率/DPI 必须重新校准，否则落点系统性偏移。
6. **重复实例**：多次启动会叠加多个实例抢抓屏，启动前先杀干净旧实例。

---

## 致谢

Lively 站在这些开源项目的肩膀上，在此逐一感谢：

### 核心组件

- **[Basalt](https://github.com/jesdga95/basalt)** — 本地 LLM/VLM 推理引擎（基于 [Strata](https://github.com/Niko1221/Strata)、[ggml](https://github.com/ggml-org/ggml) / [llama.cpp](https://github.com/ggml-org/llama.cpp)），Lively 的 VLM 决策层直接构建在其分支 [`lxh999/basalt-live-routes`](https://github.com/lxh999/basalt/tree/lxh999/basalt-live-routes) 之上（live 路由 + 图像注入）。
- **[DeepSeek Harness (dsh)](https://github.com/deepseek-ai/deepseek-harness)** — 对话控制台（:3080），Lively 的自然语言交互入口，`lively_see` / `lively_act` 工具注册于其上。
- **[Qwen4-35B-A3B](https://huggingface.co/Qwen)** — 决策所用视觉大模型（MoE，A3B 激活）。

### 感知 / 语音

- **[dxcam](https://github.com/ra1nty/DXcam)** — Windows 屏幕捕获（30fps 抓屏），Lively 的感知层基础。
- **[PyAV](https://github.com/PyAV/PyAV)** / **[FFmpeg](https://ffmpeg.org/)** — NVENC H.264 连续视频编码（模型 video 模态）。
- **[SoundDevice](https://python-sounddevice.readthedocs.io/)** — 麦克风音频采集。
- **[webrtcvad](https://github.com/wiseman/py-webrtcvad)** — 语音活动检测（VAD）。
- **[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)** — 离线语音识别（Paraformer / SenseVoice 模型）。
- **[faster-whisper](https://github.com/SYSTRAN/faster-whisper)** — ASR 兜底解码。

### 运行 / 构建

- **[NumPy](https://numpy.org/)** — 数组运算（帧差计算、音频处理）。
- **[Pillow](https://python-pillow.org/)** — 图像编解码。
- **[PyInstaller](https://pyinstaller.org/)** — 单文件 exe 打包。
- **[comtypes](https://github.com/enthought/comtypes)** — Windows COM 调用（桌面执行层）。

---

## License

Apache License 2.0（见 LICENSE 文件）
