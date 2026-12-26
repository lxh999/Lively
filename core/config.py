# -*- coding: utf-8 -*-
"""Skydive 全局配置。所有路径/端口集中在此。"""
import os
import sys

# ---- basalt 引擎（Qwen4-35B-A3B，4 槽并发）----
BASALT_URL = "http://127.0.0.1:8080"
# 不写死模型名：启动时自动发现 8080 上已加载的模型，兼容两个启动选项。
# 引擎只加载一个模型（basalt 不校验 model 名），发现失败才退回默认值。
BASALT_MODEL_FALLBACK = "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0"
BASALT_MODEL = BASALT_MODEL_FALLBACK

# ---- AstraTTS-next（语音层锁定配置，见 D:/AstraTTS-next/README.md）----
TTS_URL = "http://127.0.0.1:5000"
TTS_AVATAR = "chenxing"   # 中文音色「晨星」（参考音频 Language: zh）；kurisu 为日语参考，说中文偏怪
TTS_SPEED = "1.25"   # 1.25x 语速：压播报时长，语音通话更跟手

# ---- 采集层 ----
CAPTURE_FPS = 30            # dxcam 目标帧率
CHANGE_THRESH = 1.2         # 画面变化阈值（缩小图平均像素差）

# ---- 14fps 异步流式（视觉 + 指令，硬冲并发）----
STREAM_FPS = 14.0           # 视觉/指令流式目标帧率（每 1/14 秒投一帧）
# VLM 语义理解并发槽：实测 basalt 图像编码串行锁下 6/10/14 路持续帧率都只有 ~3fps，加槽只拉长延迟。
# 改 4 槽负责语义描述，本地采集保持 STREAM_FPS(14fps) 全速 + 画面变化触发，省下 12+ 引擎槽给模型思考/指令/游戏。
STREAM_VISION_SLOTS = 4
STREAM_VISION_IDLE_INTERVAL = 2.5    # 画面无变化时最多 2.5s 仍刷新一次场景描述
STREAM_VISION_DIFF_THRESH = 3.0      # 96x54 灰度缩略图平均像素差阈值，达到即立即送 VLM
STREAM_INPUT_SLOTS = 2      # 冗余输入槽：视觉线程限流 14，输入请求不受限
STREAM_IMG_SIDE = 512       # 送模型的图像长边（实测 512px ≈ 196 token，精度/速度平衡：仍能读出窗口与指标）
STREAM_MAX_TOKENS = 256     # 文字/语音回答输出上限（不走视觉 64 的紧预算）
# 视觉流专用输出上限 64：basalt answer-room 公式下 reserve=32+收尾~14，思考预算约18，
# 思考仍开启（reasoning_effort="low"），每帧总输出从 ~135 token 降到 ~35 token，消除14路长思考自堵。
STREAM_VISION_MAX_TOKENS = 64
STREAM_MAX_INPUT_TOKENS = 800  # 每并发输入硬上限
STREAM_QUEUE_MAX = 28       # 帧队列容量（2 秒缓冲，满则丢最旧帧，绝不堆积排队）

# ---- 延迟红线 ----
RULE_PATH_BUDGET_MS = 150   # 规则指令路径预算：指令发出 -> 动作开始

# ---- 语音 ----
AUDIO_SR = 16000            # ASR/VAD 采样率
VAD_FRAME_MS = 30           # webrtcvad 帧长（10/20/30ms）
VAD_AGGRESSIVENESS = 3      # 0-3；用户反馈键盘声/环境音误触发回复（"ιι"），调到最严防误触发。若说话被切碎/吞字再降回 2
VAD_SPEECH_PAD_MS = 400     # 语音前后缓冲（多留 100ms 句首，防吞字）
VAD_SILENCE_STOP_MS = 450   # 连续静音多久算一句话说完（450ms 平衡误切/延迟）
MIC_DEVICE_HINT = "麦克风 (USB AUDIO)"   # 默认麦克风（sounddevice 索引模糊匹配）
SPK_DEVICE_HINT = "耳机 (USB AUDIO)"     # 默认播放设备
MIC_ENERGY_GATE = 260        # 拾音能量门限（int16 RMS）：150 过低会把房间底噪/游戏余音当说话送进 Whisper
                             # 实测用户麦克风说话 RMS ~200-400，门限须低于此值

# ---- 执行层 ----
MOVE_SETTLE_MS = 30         # 鼠标移动后稳定等待
CLICK_SETTLE_MS = 40        # 点击后稳定等待

# ---- 路径 ----
# PyInstaller onefile 下 __file__ 指向 temp 解包目录，models/logs 应落在 exe 旁边
if getattr(sys, "frozen", False):
    ROOT = os.path.dirname(sys.executable)
else:
    ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(ROOT, "logs")
SAMPLE_DIR = os.path.join(ROOT, "samples")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(SAMPLE_DIR, exist_ok=True)
