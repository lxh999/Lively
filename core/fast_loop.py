"""fast_loop.py — Lively 进程内的低延迟「看帧 → 决策 → 操作」小环。

为什么存在（2026-12-27 实测）：
  走 DSH 工具循环（lively_see / lively_act）每回合光模型侧 TTFT 就 1.7~2.4s（开思考、
  上下文堆了 40+ 张图，media_ms 约 5s，缓存击穿时 25s），再加工具调度与板子逐条确认，
  一回合 10~60 秒，不可能满足「流式输入思考到操作 < 500ms」。
  受控实测：1 张图 + 关思考 + max_tokens 64，模型 TTFT 86~101ms、整轮 157~172ms。
  本模块把这一最小闭环放进 Lively 进程内：内存取帧 → 引擎流式出动作 JSON → 板子批量下发，
  无 HTTP 工具往返、无上下文图片堆积，并对每一跳做毫秒级计时。

对外接口（挂在 console2 :5003）：
  POST /fastloop  {"op":"start","goal":"...","interval_ms":300,"think":false,"dry_run":false,
                   "max_tokens":120,"image_max_side":1280,"max_actions":3}
  POST /fastloop  {"op":"stop"}  /  {"op":"config", ...可改 interval_ms/goal/dry_run/think...}
  GET  /fastloop  状态 + 延迟统计（decision_ms / total_ms 的均值、中位数、p95、最大值）

单手互锁（2026-12-30）：TFT 云顶驱动（driver_v3，D:/DSH/tftbot）活着时它独占板端键鼠，
快环必须让位——start/submit/config 一律返回 {"ok":false,"blocked":"tft-driver"}，正在跑的循环
在每个周期、每次落板前都会被冻结（不再思考、不再点击）。只看 driver.pid 是否存活，
不看 PAUSE.flag：驱动进程在就归它，避免两边同时往板子写指令。
"""
from __future__ import annotations

import json
import math
import os
import re
import socket
import statistics
import threading
import time
import urllib.error
import urllib.request

def _tft_driver_holds_mouse() -> bool:
    """单手原则：云顶驱动 driver_v3 活着时由它独占板端键鼠，快环让位。

    复用 executor_desktop._tft_driver_running（driver.pid + OpenProcess STILL_ACTIVE），
    任何异常都按「没在跑」处理，绝不因探测失败把快环卡死。
    """
    try:
        import executor_desktop as _ed
        fn = getattr(_ed, "_tft_driver_running", None)
        return bool(fn()) if callable(fn) else False
    except Exception:
        return False


class _StalePlan(Exception):
    """In-flight VLM result superseded by a newer instruction/goal or stop."""


class _DecideTimeout(Exception):
    """VLM 决策超过 deadline_ms 看门狗：放弃这一轮，立刻进入下一轮（不再干等 1.2s 的引擎卡顿）。"""


SYSTEM = (
    "你是实时视觉操作快环。只看当前这张屏幕截图和目标，立刻输出下一步键鼠动作。"
    "只输出动作码一行，禁止解释、禁止markdown、禁止思考。最多给 2 个连续动作，用英文分号 ; 分隔。"
    "动作码或 JSON 动作数组完整输出后，立即在末尾追加结束标记 | 并停止；"
    "标记不是动作，也不要输出其他说明。"
    "动作码（坐标 x,y 为 0~1 小数，最多 2 位小数）："
    "C x y = 左键点击；R x y = 右键点击；M x y = 仅移动鼠标（不点击）；"
    "K 键名 = 按键（如 e / d / f / enter / esc / space / tab，可写 ctrl+s）；"
    "T x1 y1 x2 y2 = 从(x1,y1)拖到(x2,y2)；N = 本步无需操作。"
    "若屏幕上出现符合目标的确认/确定/开始按钮或明确指令目标，优先执行对应点击或按键。"
)

# 2027-01-02 Phase5：模型按 SYSTEM 约定在完整动作后输出该标记；服务端 stop 也使用它。
# 若旧引擎不支持 stop 字段，请求会降级为不带 stop，客户端仍可按标记/JSON 闭合/行尾提前结束。
FASTLOOP_END_MARKER = "|"
FASTLOOP_WINDOW_S = 60.0


def _percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile; deterministic for tiny online windows."""
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    idx = max(0, min(len(vals) - 1, math.ceil(q * len(vals)) - 1))
    return vals[idx]


def _sse_data_lines(raw_iter) -> "collections.abc.Iterator[bytes]":
    """Yield SSE lines from arbitrary byte chunks.

    HTTP response iteration is normally line-oriented, but explicitly buffering
    bytes keeps a multi-byte UTF-8 character split across two TCP/SSE chunks from
    being decoded before the complete sequence is available.
    """
    buf = b""
    for chunk in raw_iter:
        if not chunk:
            continue
        buf += bytes(chunk)
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if line.strip():
                yield line
    if buf.strip():
        yield buf

# ---- Universal local geometric command parser (zero game-specific logic) ----
# Any software/game understands "click center / click bottom-right / press enter".
# Commands that require scene understanding return None and go to the async VLM planner.
_DIR_MAP = [
    (("左上", "左上角", "top-left", "topleft"), (0.15, 0.15)),
    (("右上", "右上角", "top-right", "topright"), (0.85, 0.15)),
    (("左下", "左下角", "bottom-left", "bottomleft"), (0.15, 0.85)),
    (("右下", "右下角", "bottom-right", "bottomright"), (0.85, 0.85)),
    (("上方", "顶部", "上边", "上边沿", "top"), (0.5, 0.12)),
    (("下方", "底部", "下边", "下面", "bottom"), (0.5, 0.88)),
    (("左方", "左侧", "左边", "left"), (0.12, 0.5)),
    (("右方", "右侧", "右边", "right"), (0.88, 0.5)),
    (("中心", "中间", "正中", "中央", "屏幕中央", "屏幕中心", "center", "centre"), (0.5, 0.5)),
]
_KEY_ALIAS = {
    "回车": "enter", "回车键": "enter", "enter": "enter",
    "esc": "esc", "escape": "esc",
    "空格": "space", "空格键": "space", "space": "space",
    "tab": "tab", "制表键": "tab",
    "退格": "backspace", "backspace": "backspace",
    "删除": "delete", "delete": "delete",
    "上": "up", "下": "down", "左": "left", "右": "right",
    "方向键上": "up", "方向键下": "down", "方向键左": "left", "方向键右": "right",
}
for _i in range(1, 13):
    _KEY_ALIAS["f%d" % _i] = "f%d" % _i


def parse_local_command(text: str):
    """Return normalized-style [{'action','args'}] for unambiguous geometric/key/mouse
    commands, else None (hand over to VLM planner). Pure stdlib, ~microseconds."""
    if not text:
        return None
    t = str(text).strip().lower()
    if not t or len(t) > 80:
        return None
    # 0) pure pause/wait with explicit seconds (also handy for zero-side-effect latency probes)
    m = re.search(r"(?:停顿|等待|暂停)\s*(\d+(?:\.\d+)?)\s*(?:秒|s)", t)
    if m:
        secs = max(0.0, min(0.3, float(m.group(1))))
        return [{"action": "pause", "args": {"secs": secs}}]

    # 1) key press: starts with 按/按下/敲 or is exactly a key name
    key_body = None
    mk = re.match(r"^(?:按下|按一下|按|敲一下|敲)\s*([a-z0-9+\u4e00-\u9fff]+)$", t)
    if mk:
        key_body = mk.group(1)
    elif t in _KEY_ALIAS:
        key_body = t
    if key_body is not None:
        # single mapped key (combos with + go through if every part is an allowed key)
        parts = key_body.split("+")
        ok_parts = []
        for pt in parts:
            if pt in _KEY_ALIAS:
                ok_parts.append(_KEY_ALIAS[pt])
            elif re.fullmatch(r"[a-z0-9]", pt):
                ok_parts.append(pt)
            else:
                ok_parts = []
                break
        if ok_parts:
            return [{"action": "key", "args": {"keys": "+".join(ok_parts)}}]
        return None

    # 2) find optional direction word -> target coords (default None = current cursor)
    pos = None
    for words, xy in _DIR_MAP:
        if any(w in t for w in words):
            pos = xy
            break
    is_right = ("右键" in t)
    is_move = t.startswith(("移", "挪")) or "移动到" in t or "移到" in t
    is_click = ("点" in t or "click" in t) and not is_move
    if is_move and pos is not None:
        return [{"action": "move", "args": {"x": pos[0], "y": pos[1]}}]
    if is_click or (pos is not None and ("这里" in t or "那" in t)):
        # count: 连点5下 / 连续点 10 下 / double click
        count = 1
        mc = re.search(r"(?:连点|连续点|连续点击|点)\s*(\d+)\s*(?:下|次)?", t)
        if mc:
            count = max(1, min(20, int(mc.group(1))))
        elif "双击" in t:
            count = 2
        interval = 0.05
        button = "right" if is_right else "left"
        out = []
        if pos is not None:
            out.append({"action": "move", "args": {"x": pos[0], "y": pos[1]}})
            # click at explicit target coords so batch executes atomically on board
            if count <= 1:
                out.append({"action": "click", "args": {"x": pos[0], "y": pos[1], "button": button}})
                return out
            # move then repeat in-place clicks via repeat primitive wrapping click_here
            out.append({"action": "repeat", "args": {
                "count": count, "interval": interval,
                "cmds": [{"action": "click_here", "args": {"count": 1, "interval": 0.03, "button": button}}],
            }})
            return out
        # no position: ONLY allow bare in-place click commands ("点一下" / "连点5下" / "双击");
        # anything referring to an on-screen element ("点击那个亮着的按钮") must go to VLM.
        import re as _re
        bare = _re.sub(r"\d+", "N", t).replace("一下", "N下")
        if not _re.fullmatch(r"(?:连点|连续点击?|点|单击|双击|右键点击?|click)N?(?:下|次)?", bare) and "双击" not in bare:
            return None
        if count == 1:
            return [{"action": "click_here", "args": {"count": 1, "interval": 0.03, "button": button}}]
        return [{"action": "click_here", "args": {"count": count, "interval": interval, "button": button}}]
    return None


class FastLoop:
    def __init__(self, app, *, basalt_url: str = "http://127.0.0.1:8080") -> None:
        self._app = app
        self._url = (os.environ.get("LIVELY_FASTLOOP_URL") or basalt_url).rstrip("/")
        self._model = ""
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.cfg = {
            "goal": "",
            "policy": "",            # 慢脑下发的短策略卡（进 system，稳定前缀）
            "goal_locked": False,    # True 时 submit 不覆盖持久 goal，插话作为尾部临时指令
            "keep_alive": False,     # True 时不因空闲自动停循环（游戏对局常驻模式）
            "scope": "*",            # 反射规则作用域标签
            "interval_ms": 150,      # 目标周期（含思考/执行），不是额外 sleep
            "deadline_ms": 500,      # 单轮 VLM 决策看门狗（0=关）：超时立刻弃轮进下一轮，抗引擎卡顿尖刺
            "think": False,          # 关思考是 <500ms 的前提
            "dry_run": True,         # 默认干跑（只计时点击不下发），安全；生产 main.py 传 False
            "max_tokens": 48,        # 短码输出只需几个~十几个 token
            "image_max_side": 640,   # 实测 640 中位 ~474ms、512 中位 ~440ms，兼顾文字可读与 prefill 延迟
            "max_actions": 3,
            "temperature": 0.1,
            "basalt_url": self._url,   # 快环专用引擎地址（可指向独立小 VLM 实例 :8081），运行时经 config 修改即生效
            "model": "",               # 指定模型 id；留空则向该引擎 /v1/models 自动解析
        }
        self.running = False
        # 兼容字段：cycles 仍表示累计终止轮次（成功完成 + 看门狗超时）。
        # Phase5 起 cycles_per_min 只统计近 60s 内非超时完成轮次；窗口计数见
        # valid_cycles_in_window，累计有效完成数见 completed_cycles_total。
        self.cycles = 0
        self.cycles_total = 0
        self.completed_cycles_total = 0
        self.errors = 0
        self.timeouts = 0
        self.timeouts_total = 0
        self.last_error = ""
        self.hist: list[dict] = []   # 最近 300 轮计时（timeout 条目保留，供全量延迟核对）
        self.last_actions: list = []
        self.started_at = 0.0
        self.started_mono: float | None = None
        # 2026-12-30 ops 计数器（目标指标：Lively 操作上限 >= 3000 次/分钟）：
        # 每个真正下发到板端的 action 计 1 个 op，60s 滑动窗口算 ops_per_min。
        self.ops_total = 0
        self._ops_win: list[tuple[float, int]] = []   # (monotonic_ts, n_ops)
        # Phase5：有效完成轮与超时轮分别进入 60s 滑动窗口。
        self._valid_cycle_win: list[tuple[float, float]] = []  # (monotonic_ts, total_ms)
        self._timeout_win: list[tuple[float, float]] = []     # (monotonic_ts, decision_ms)

        # Dual-loop fields: local geometric/reflex path vs async VLM planner path
        self.wake = threading.Event()
        self.plan_epoch = 0            # bumped on every new external instruction / estop
        self.fast_hist: list[float] = []       # local command -> action dispatch ms
        self.semantic_hist: list[float] = []   # semantic submit -> VLM action dispatch ms
        self._pending_sem: list[tuple[float, int]] = []
        self.dropped_stale = 0         # planner outputs discarded because a newer instruction arrived
        self.reflex_ticks = 0
        self.reflex_interval_ms: list[float] = []
        self.scene_wakeups = 0
        self._thread_reflex: threading.Thread | None = None
        # 2026-12-28 极速闭环重构：删掉 anchor_b64 固定假锚图和多图 _hist。
        # 旧方案每轮发 9 张相同旧图且从不看新屏幕（蒙眼开车）。现在每轮只发 1 张当前真新图，
        # 布局为 system(稳定目标/策略前缀) -> user[新图 + 尾部可变短文本]，缓存命中 system 前缀。
        self._inject_text: str = ""                # 外部最新指令（尾部临时指令，不覆盖 goal_locked 目标）
        self._directive_rounds: int = 0            # 临时指令在尾部保留的轮数（消费后淡出）
        self._exec_lock = threading.RLock()         # 唯一动作仲裁锁：本地指令/反射/VLM 串行落鼠标
        self._resp_lock = threading.Lock()
        self._cur_resp = None                      # 在途 VLM HTTP 响应，供新指令/急停立即取消
        self.last_ttft_ms: float | None = None
        self._last_activity = time.monotonic()
        self.IDLE_STOP_S = 10.0
        # 2026-12-28 click-cooldown: on a static screen the VLM alternates C/N (click, wait,
        # click, wait...) every ~400ms, so a button that takes >400ms to react (e.g. TFT
        # "开始游戏" -> matching/loading) gets clicked repeatedly and looks like a double-click.
        # Remember the last click position + time; skip a repeat click at (nearly) the same
        # spot inside the cooldown window. A real scene change makes the model emit a different
        # action anyway, so this only suppresses true same-spot spam.
        self._last_click: tuple[float, float, float] | None = None   # (x, y, mono_time)
        self.CLICK_COOLDOWN_S = 1.2          # min seconds between two same-spot clicks
        self.CLICK_SAME_SPOT = 0.03          # |dx|,|dy| within this = "same button"
        self.clicks_suppressed = 0
        try:
            from reflex import ReflexEngine
            self.roi_reflex = ReflexEngine()
        except Exception:
            self.roi_reflex = None
        self.roi_reflex_hits: list[dict] = []
        # 2026-12-30 单手互锁：被云顶驱动挡下的次数 / 上次写 timeline 让位记录的时间
        self.driver_blocked = 0
        self._driver_yield_noted = 0.0


    # ---- public control ----
    def _yield_to_driver(self, where: str = "") -> dict | None:
        """云顶驱动在跑 -> 冻结快环并返回拒绝结果；否则返回 None（放行）。"""
        if not _tft_driver_holds_mouse():
            return None
        self.driver_blocked += 1
        was_running = self.running
        self._stop.set()
        with self._lock:
            self.running = False
        self._abort_inflight()
        now = time.monotonic()
        if was_running or (now - self._driver_yield_noted) > 5.0:
            self._driver_yield_noted = now
            try:
                tl = getattr(self._app, "tl", None)
                if tl is not None:
                    tl.append("note", {
                        "why": f"[fastloop] 云顶驱动(driver_v3)在运行，独占板端键鼠，快环让位（{where or 'guard'}）",
                        "worker": "fastloop",
                    })
            except Exception:
                pass
        return {
            "ok": False,
            "blocked": "tft-driver",
            "why": "云顶驱动(driver_v3)在运行并独占板端键鼠，快环已让位：不启动、不思考、不点击。"
                   "先停驱动（tft_driver_control op=estop_mouse/stop 或 tft_driver_stop）再启动快环。",
        }

    def start(self, **kw) -> dict:
        blocked = self._yield_to_driver("start")
        if blocked is not None:
            return blocked
        self._apply_cfg(kw)
        with self._lock:
            if self.running:
                # Already running: just update config and return immediately
                return {"ok": True, "already": True, "status": self._status_under_lock()}
            self._stop.clear()
            self.running = True
            self.cycles = 0
            self.cycles_total = 0
            self.completed_cycles_total = 0
            self.ops_total = 0
            self._ops_win = []
            self._valid_cycle_win = []
            self._timeout_win = []
            self.errors = 0
            self.timeouts = 0
            self.timeouts_total = 0
            self.last_error = ""
            self.hist = []
            self.started_at = time.time()
            self.started_mono = time.monotonic()
            self._thread = threading.Thread(target=self._run, name="lively-fastloop", daemon=True)
            self._thread.start()
            if self._thread_reflex is None or not self._thread_reflex.is_alive():
                self._thread_reflex = threading.Thread(target=self._reflex_run, name="lively-reflex", daemon=True)
                self._thread_reflex.start()
        return {"ok": True, "status": self.status()}

    def stop(self) -> dict:
        self._stop.set()
        with self._lock:
            self.running = False
        self._abort_inflight()
        return {"ok": True, "status": self.status()}

    def _abort_inflight(self) -> None:
        """Close and socket-shutdown the in-flight VLM stream so a new instruction never waits on it."""
        with self._resp_lock:
            r = self._cur_resp
            self._cur_resp = None
        if r is not None:
            try:
                sock = r.fp.raw._sock
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                r.close()
            except Exception:
                pass

    def config(self, **kw) -> dict:
        self._apply_cfg(kw)
        blocked = self._yield_to_driver("config")
        if blocked is not None:
            return blocked
        return {"ok": True, "status": self.status()}

    def _apply_cfg(self, kw: dict) -> None:
        with self._lock:
            for k in self.cfg:
                if k in kw and kw[k] is not None:
                    self.cfg[k] = kw[k]
            new_url = str(self.cfg.get("basalt_url") or self._url).rstrip("/")
            if new_url != self._url or ("model" in kw and kw["model"] is not None):
                self._url = new_url
                self._model = ""       # 引擎或模型变更后清掉旧模型缓存，下一轮重新解析
            self.cfg["basalt_url"] = self._url
            self.cfg["interval_ms"] = max(50, int(self.cfg["interval_ms"]))
            self.cfg["deadline_ms"] = max(0, min(5000, int(self.cfg.get("deadline_ms") or 0)))
            self.cfg["max_actions"] = max(1, min(12, int(self.cfg["max_actions"])))
            self.cfg["max_tokens"] = max(16, min(512, int(self.cfg["max_tokens"])))
            if self.roi_reflex is not None:
                self.roi_reflex.set_scope(self.cfg.get("scope") or "*")

    def _note_ops(self, n: int) -> None:
        """记 n 个已下发的板端操作（2026-12-30 ops/min 指标用）。线程安全，不放进已持锁路径。"""
        n = max(0, int(n or 0))
        if not n:
            return
        now = time.monotonic()
        with self._lock:
            self.ops_total += n
            self._ops_win.append((now, n))
            cut = now - 60.0
            if len(self._ops_win) > 6000 or (self._ops_win and self._ops_win[0][0] < cut):
                self._ops_win = [x for x in self._ops_win if x[0] >= cut]

    def _ops_per_min_locked(self) -> float:
        now = time.monotonic()
        w = [x for x in self._ops_win if now - x[0] <= FASTLOOP_WINDOW_S]
        if not w:
            return 0.0
        span = self._rate_span_locked(now)
        return round(sum(n for _, n in w) * 60.0 / span, 1)


    def _rate_span_locked(self, now: float) -> float:
        """Partial-window denominator during the first 60s after start.

        Once the loop has run for at least 60s, the sliding window is a full
        60s. Before that, dividing by elapsed active time avoids startup count
        being diluted by an artificial fixed 60s denominator.
        """
        if not self.started_at or self.started_mono is None:
            return FASTLOOP_WINDOW_S
        return max(1.0, min(FASTLOOP_WINDOW_S, now - self.started_mono))

    def _trim_cycle_windows_locked(self, now: float) -> None:
        cut = now - FASTLOOP_WINDOW_S
        self._valid_cycle_win = [(t, ms) for t, ms in self._valid_cycle_win if t >= cut]
        self._timeout_win = [(t, ms) for t, ms in self._timeout_win if t >= cut]

    def _window_rate_locked(self, win: list[tuple[float, float]], now: float) -> float:
        if not win:
            return 0.0
        span = self._rate_span_locked(now)
        return round(len(win) * 60.0 / span, 1)

    def _record_completed_cycle_locked(self, total_ms: float) -> None:
        now = time.monotonic()
        self.completed_cycles_total += 1
        self._valid_cycle_win.append((now, float(total_ms)))
        self._trim_cycle_windows_locked(now)
        if len(self._valid_cycle_win) > 10000:
            self._valid_cycle_win = self._valid_cycle_win[-10000:]

    def _record_timeout_cycle_locked(self, decision_ms: float) -> None:
        now = time.monotonic()
        self._timeout_win.append((now, float(decision_ms)))
        self._trim_cycle_windows_locked(now)
        if len(self._timeout_win) > 10000:
            self._timeout_win = self._timeout_win[-10000:]

    def _status_under_lock(self) -> dict:
        now_mono = time.monotonic()
        self._trim_cycle_windows_locked(now_mono)
        all_entries = list(self.hist)
        valid_entries = [h for h in all_entries if not h.get("timeout")]
        timeout_entries = [h for h in all_entries if h.get("timeout")]
        totals_all = [float(h["total_ms"]) for h in all_entries if h.get("total_ms") is not None]
        totals = [float(h["total_ms"]) for h in valid_entries if h.get("total_ms") is not None]
        decs = [float(h["decision_ms"]) for h in valid_entries if h.get("decision_ms") is not None]
        timeout_ms = [float(h["decision_ms"]) for h in timeout_entries if h.get("decision_ms") is not None]
        under500 = sum(1 for t in totals if t < 500) / len(totals) if totals else 0.0
        valid_rate = self._window_rate_locked(self._valid_cycle_win, now_mono)
        timeout_rate = self._window_rate_locked(self._timeout_win, now_mono)
        return {
            "running": self.running,
            "driver_holds_mouse": _tft_driver_holds_mouse(),
            "driver_blocked": self.driver_blocked,
            "dry_run": self.cfg["dry_run"],
            "keep_alive": self.cfg.get("keep_alive", False),
            "image_max_side": self.cfg["image_max_side"],
            "max_tokens": self.cfg["max_tokens"],
            "think": self.cfg["think"],
            "basalt_url": self._url,
            "model": self._model or self.cfg.get("model") or "",
            "goal": self.cfg["goal"][:80],
            "interval_ms": self.cfg["interval_ms"],
            "deadline_ms": self.cfg.get("deadline_ms", 0),
            # 向后兼容：cycles 仍是累计终止轮次（有效完成 + 超时）。
            # Phase5 起吞吐使用 cycles_per_min（仅近 60s 非超时完成轮），不要把
            # cycles/cycles_total 直接当有效吞吐。
            "cycles": self.cycles,
            "cycles_total": self.cycles_total,
            "completed_cycles_total": self.completed_cycles_total,
            "errors": self.errors,
            "timeouts": self.timeouts,
            "timeouts_total": self.timeouts_total,
            "timeouts_per_min": timeout_rate,
            "timeout_rate": round((self.timeouts / max(1, self.cycles_total)) * 100.0, 2),
            "last_error": self.last_error[-200:],
            "uptime_s": round(time.time() - self.started_at, 1) if self.started_at else 0,
            "ops_total": self.ops_total,
            "ops_per_min": self._ops_per_min_locked(),
            # 2027-01-02 Phase5：近 60s 滑动窗口、非超时完成轮次。启动未满 60s 时
            # 分母为已运行秒数（最少 1s）；稳态 60s 后分母固定 60s。
            "cycles_per_min": valid_rate,
            "valid_cycles_in_window": len(self._valid_cycle_win),
            "timeouts_in_window": len(self._timeout_win),
            "cycle_window_s": round(self._rate_span_locked(now_mono), 1),
            # n_samples 保留为全部最近 hist 条数（含超时）；valid_samples 是新的有效口径。
            "n_samples": len(totals_all),
            "valid_samples": len(totals),
            "decision_ms": self._summ(decs),
            "decision_ms_all": self._summ([float(h["decision_ms"]) for h in all_entries if h.get("decision_ms") is not None]),
            # total_ms 默认只统计非超时完成轮，避免看门狗超时污染 p50/p95/p99。
            "total_ms": self._summ(totals),
            "total_ms_all": self._summ(totals_all),
            "timeout_ms": self._summ(timeout_ms),
            "p50_total_ms": _percentile(totals, 0.50),
            "p95_total_ms": _percentile(totals, 0.95),
            "p99_total_ms": _percentile(totals, 0.99),
            "pct_cycles_under_500ms": round(under500 * 100, 1),
            "last_actions": self.last_actions,
            "local_cmd_ms": self._summ(self.fast_hist),
            "semantic_ms": self._summ(self.semantic_hist),
            "dropped_stale": self.dropped_stale,
            "clicks_suppressed": self.clicks_suppressed,
            "click_cooldown_s": self.CLICK_COOLDOWN_S,
            "roi_reflex": (self.roi_reflex.status() if self.roi_reflex is not None else {"count": 0}),
            "roi_reflex_recent": self.roi_reflex_hits[-5:],
            "reflex": {
                "ticks": self.reflex_ticks,
                "mean_tick_ms": round(statistics.mean(self.reflex_interval_ms), 1) if self.reflex_interval_ms else 0.0,
                "scene_wakeups": self.scene_wakeups,
            },
        }

    @staticmethod
    def _summ(vals: list) -> dict:
        if not vals:
            return {}
        return {
            "mean": round(statistics.mean(vals), 1),
            "median": round(statistics.median(vals), 1),
            "p50": round(_percentile(vals, 0.50) or 0.0, 1),
            "p95": round(_percentile(vals, 0.95) or 0.0, 1),
            "p99": round(_percentile(vals, 0.99) or 0.0, 1),
            "max": round(max(vals), 1),
            "last": round(vals[-1], 1),
        }

    def status(self) -> dict:
        with self._lock:
            return self._status_under_lock()

    # ---- local fast path + external instruction entry ----
    def submit(self, text: str) -> dict:
        """External instruction: local geometric commands execute immediately (<30ms dispatch).
        Semantic commands become a tail directive (or new goal if goal not locked), cancel any
        stale in-flight VLM request immediately, and wake the planner. Never blocks on the VLM."""
        import executor_desktop as _ed
        text = str(text or "").strip()
        if not text:
            return {"ok": False, "why": "empty text"}
        blocked = self._yield_to_driver("submit")
        if blocked is not None:
            return blocked
        t0 = time.monotonic()
        with self._lock:
            self.plan_epoch += 1
            ep = self.plan_epoch
            self._last_activity = time.monotonic()
        self._abort_inflight()
        self.wake.set()

        acts = parse_local_command(text)
        if acts:
            with self._exec_lock:
                with self._lock:
                    if self.plan_epoch != ep:
                        return {"ok": False, "mode": "stale_skipped", "cmd_to_action_ms": round((time.monotonic() - t0) * 1000.0, 1)}
                    dry = bool(self.cfg["dry_run"])
                exec_ms = 0.0
                ok = True
                if not dry:
                    te = time.monotonic()
                    bb = _ed.board_batch(acts, verify=False)
                    exec_ms = (time.monotonic() - te) * 1000.0
                    ok = bool(bb.get("ok"))
            dt = (time.monotonic() - t0) * 1000.0
            with self._lock:
                self.fast_hist.append(dt)
                if len(self.fast_hist) > 200:
                    self.fast_hist = self.fast_hist[-200:]
                self.last_actions = [{"action": a["action"], **(a.get("args") or {})} for a in acts[:3]]
            return {"ok": ok, "mode": "local", "cmd_to_action_ms": round(dt, 1),
                    "board_ms": round(exec_ms, 1), "dry_run": dry, "actions": acts}

        with self._lock:
            locked = bool(self.cfg.get("goal_locked"))
            if not locked:
                self.cfg["goal"] = text[:300]
            self._inject_text = text[:200]
            self._directive_rounds = 2   # 在尾部展示约 2 轮后淡出，持久目标仍在 system
            self._pending_sem.append((time.time(), ep))
            self._pending_sem = self._pending_sem[-8:]
        if not self.running:
            try:
                self.start()
            except Exception:
                pass
        return {"ok": True, "mode": "vlm-async", "note": "planner woken; stale VLM cancelled", "epoch": ep}

    def estop(self) -> dict:
        """Immediate soft stop: invalidate any in-flight VLM plan so it never reaches the board."""
        with self._lock:
            self.plan_epoch += 1
            self._pending_sem.clear()
            self._inject_text = ""
        self._abort_inflight()
        self.wake.set()
        return {"ok": True, "plan_epoch": self.plan_epoch}

    # ---- L0 ROI visual reflex rules (generic, zero LLM) ----
    def _cur_frame(self):
        perc = getattr(self._app, "perception", None)
        ring = perc.ring() if perc is not None and hasattr(perc, "ring") else []
        return ring[-1][0] if ring else None

    def reflex_add(self, rule: dict) -> dict:
        if self.roi_reflex is None:
            return {"ok": False, "why": "reflex engine unavailable"}
        r = self.roi_reflex.add_rule(rule, frame=self._cur_frame())
        if r.get("ok") and self.cfg.get("keep_alive") and not self.running:
            self.start()
        return r

    def reflex_set(self, rules: list, scope: str | None = None, replace: bool = True) -> dict:
        if self.roi_reflex is None:
            return {"ok": False, "why": "reflex engine unavailable"}
        r = self.roi_reflex.set_rules(rules, frame=self._cur_frame(), replace=replace, scope=scope)
        if rules and self.cfg.get("keep_alive") and not self.running:
            self.start()
        return r

    def _run_roi_reflex_once(self) -> None:
        """One L0 tick (~50ms cadence from _reflex_run). Executes at most one matched rule via the
        single-hand _exec_lock; never cancels user goals, never double-fires a still-visible popup."""
        if self.roi_reflex is None:
            return
        t_tick = time.monotonic()
        ring = []
        perc = getattr(self._app, "perception", None)
        if perc is not None and hasattr(perc, "ring"):
            try:
                ring = perc.ring()
            except Exception:
                ring = []
        if not ring:
            return
        frame = ring[-1][0]
        hits = self.roi_reflex.check_frame(frame, now_mono=t_tick)
        if not hits:
            return
        h = hits[0]
        with self._exec_lock:
            if _tft_driver_holds_mouse():
                self._yield_to_driver("reflex")
                return
            with self._lock:
                dry = bool(self.cfg["dry_run"])
                if self._stop.is_set():
                    return
            import executor_desktop as _ed
            ok = True
            if not dry:
                bb = _ed.board_batch(h["actions"], verify=False)
                ok = bool(bb.get("ok"))
                if ok:
                    self._note_ops(len(h["actions"]))
        dt = (time.monotonic() - t_tick) * 1000.0
        with self._lock:
            self.roi_reflex_hits.append({
                "t": round(time.time(), 3), "rule": h["rule"], "diff": h["diff"],
                "dispatch_ms": round(dt, 1), "ok": ok, "dry_run": dry,
            })
            if len(self.roi_reflex_hits) > 100:
                self.roi_reflex_hits = self.roi_reflex_hits[-100:]
            self._last_activity = time.monotonic()
            self.last_actions = [{"action": a["action"], **(a.get("args") or {})} for a in h["actions"][:3]]

    def _reflex_run(self) -> None:
        """Local scene reflex monitor (~50ms tick). Reads perception's existing ring buffer
        (zero extra screen capture) and wakes the planner early on big visual jumps."""
        last_ts = None
        last_tick = time.monotonic()
        while not self._stop.is_set():
            try:
                perc = getattr(self._app, "perception", None)
                ring = perc.ring() if perc is not None and hasattr(perc, "ring") else []
                if ring:
                    _img, diff, now = ring[-1]
                    if last_ts is not None and now != last_ts:
                        # Big whole-screen jump (scene/dialog switch) -> re-plan early
                        if float(diff) >= 0.35:
                            self.scene_wakeups += 1
                            self._last_activity = time.monotonic()   # a scene jump is activity too
                            self.wake.set()
                        last_ts = now
                now_m = time.monotonic()
                gap = (now_m - last_tick) * 1000.0
                last_tick = now_m
                if self.reflex_ticks > 5:
                    self.reflex_interval_ms.append(gap)
                    if len(self.reflex_interval_ms) > 200:
                        self.reflex_interval_ms = self.reflex_interval_ms[-200:]
                self.reflex_ticks += 1
            except Exception:
                pass
            try:
                self._run_roi_reflex_once()
            except Exception:
                pass
            self._stop.wait(0.05)

    # ---- loop body (async VLM planner) ----
    def _run(self) -> None:
        model = self._resolve_model()
        import executor_desktop as _ed

        last_desc = "无"
        while not self._stop.is_set():
            if _tft_driver_holds_mouse():
                self._yield_to_driver("loop")
                break
            t0 = time.monotonic()
            self.wake.clear()
            with self._lock:
                cfg = dict(self.cfg)
                ep = self.plan_epoch
                self._cur_ep = ep
                inject = self._inject_text
                keep_inject = self._directive_rounds > 0
                if self._directive_rounds > 0:
                    self._directive_rounds -= 1
            inject_use = inject if (inject and keep_inject) else ""
            stale = False
            timed_out = False
            decision_ms = 0.0
            ttft_ms = None
            norm: list = []
            raw_txt = ""
            exec_ms = 0.0
            try:
                actions, _u, ttft_ms, raw_txt = self._decide(model, cfg, last_desc, inject_use, ep=ep)
                decision_ms = (time.monotonic() - t0) * 1000.0
                norm = self._normalize(actions or [], cfg["max_actions"])
            except _StalePlan:
                stale = True
            except _DecideTimeout:
                # 看门狗：这一轮 VLM 超过 deadline_ms 没回，直接弃轮、不落板，马上进下一轮
                timed_out = True
                stale = True
                decision_ms = (time.monotonic() - t0) * 1000.0
                with self._lock:
                    self.timeouts += 1
                    self.timeouts_total += 1
            except Exception as e:
                with self._lock:
                    cur_ep = self.plan_epoch
                if self._stop.is_set() or cur_ep != ep:
                    stale = True
                else:
                    self._note_err(f"{type(e).__name__}: {e}")
                    stale = True

            exec_ok = True
            suppressed = False
            if not stale and not self._stop.is_set():
                with self._exec_lock:
                    with self._lock:
                        still_fresh = (self.plan_epoch == ep) and not self._stop.is_set()
                    if _tft_driver_holds_mouse():
                        # 规划期间驱动启动了：这份计划作废，绝不落板
                        self._yield_to_driver("exec")
                        stale = True
                    elif not still_fresh:
                        stale = True
                    elif norm and not cfg["dry_run"]:
                        # 2026-12-28 click-cooldown: skip a same-spot repeat click inside the
                        # cooldown window (static-screen C/N spam looks like a double-click).
                        if self._should_suppress_click(norm):
                            suppressed = True
                            with self._lock:
                                self.clicks_suppressed += 1
                        else:
                            te = time.monotonic()
                            try:
                                bb = _ed.board_batch(norm, verify=False)
                                exec_ok = bool(bb.get("ok"))
                                if exec_ok:
                                    self._note_ops(len(norm))
                            except Exception as e:
                                exec_ok = False
                                self._note_err(f"board: {type(e).__name__}: {e}")
                            exec_ms = (time.monotonic() - te) * 1000.0
                            self._record_click(norm)

            t_exec = time.monotonic()
            total_ms = (t_exec - t0) * 1000.0
            with self._lock:
                if stale:
                    if timed_out:
                        # 超时轮保留在 hist/cycles 累计字段中用于排查，但不计入近 60s
                        # 有效完成吞吐和默认 p50/p95/p99；超时率由 timeouts_per_min 单列。
                        self.cycles += 1
                        self.cycles_total += 1
                        self._record_timeout_cycle_locked(decision_ms)
                        self.hist.append({
                            "t": round(time.time(), 2), "decision_ms": round(decision_ms, 1),
                            "ttft_ms": None, "exec_ms": 0.0, "total_ms": round(decision_ms, 1),
                            "n": 0, "ok": False, "suppressed": False, "timeout": True,
                        })
                        if len(self.hist) > 300:
                            self.hist = self.hist[-300:]
                    else:
                        self.dropped_stale += 1
                        if inject_use and self._inject_text == inject:
                            self._inject_text = ""   # 指令已被新 goal 或新指令取代，清理尾部防陈旧
                else:
                    brief = self._brief(norm)
                    if suppressed:
                        # same-spot click was swallowed by the cooldown; tell the model so it
                        # does not immediately re-emit the identical click next round.
                        last_desc = brief + "(同位置冷却中,已跳过)"
                    else:
                        last_desc = brief if brief else ("N(本步不操作)" if raw_txt.strip() else last_desc)
                    if not exec_ok and not suppressed:
                        last_desc += "(执行未确认)"
                    rem_sem = []
                    for (t_sub, e_sub) in self._pending_sem:
                        if e_sub <= ep:
                            self.semantic_hist.append((time.time() - t_sub) * 1000.0)
                            if len(self.semantic_hist) > 200:
                                self.semantic_hist = self.semantic_hist[-200:]
                        else:
                            rem_sem.append((t_sub, e_sub))
                    self._pending_sem = rem_sem
                    if inject_use and self._inject_text == inject and not self._directive_rounds:
                        self._inject_text = ""
                    self.last_ttft_ms = round(ttft_ms, 1) if ttft_ms is not None else None
                    self.cycles += 1
                    self.cycles_total += 1
                    self._record_completed_cycle_locked(total_ms)
                    self.hist.append({
                        "t": round(time.time(), 2),
                        "decision_ms": round(decision_ms, 1),
                        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "exec_ms": round(exec_ms, 1),
                        "total_ms": round(total_ms, 1),
                        "n": len(norm),
                        "ok": bool(norm),
                        "suppressed": suppressed,
                        "timeout": False,
                    })
                    if len(self.hist) > 300:
                        self.hist = self.hist[-300:]
                    self.last_actions = [{"action": a["action"], **{k: v for k, v in (a.get("args") or {}).items() if k in ("x", "y", "keys", "count")}} for a in norm[:3]]

            with self._lock:
                target_ms = self.cfg["interval_ms"]
                keep_alive = bool(self.cfg.get("keep_alive"))
            spent = (time.monotonic() - t0) * 1000.0
            remain = max(0.0, (target_ms - spent) / 1000.0)
            if not keep_alive:
                with self._lock:
                    pending = bool(self._pending_sem) or bool(self._inject_text)
                if not pending and (time.monotonic() - self._last_activity) > self.IDLE_STOP_S:
                    break
            # 2026-12-30 端到端 300 轮/分：空转等待 20ms→2ms。实测每轮已 ~178ms（含 4B 推理），
            # 20ms 呼吸白扔 18ms/轮（≈ 省 10% 周期）；2ms 仍能挡住引擎异常秒回打满 CPU。
            self.wake.wait(max(0.002, remain))
        with self._lock:
            self.running = False

    def _resolve_model(self) -> str:
        with self._lock:
            if self._model:
                return self._model
        env_m = (self.cfg.get("model") or "").strip() or os.environ.get("LIVELY_BASALT_MODEL", "")
        m = env_m
        if not m:
            try:
                with urllib.request.urlopen(self._url + "/v1/models", timeout=5) as r:
                    d = json.loads(r.read().decode("utf-8", "replace"))
                    lst = d.get("data") or []
                    m = (lst[0].get("id") if lst else "") or "Qwen4-35B-A3B-abliterated-NVFP4"
            except Exception:
                m = "Qwen4-35B-A3B-abliterated-NVFP4"
        with self._lock:
            self._model = m
        return m

    def _decide(self, model: str, cfg: dict, last_desc: str, inject: str = "", ep: int | None = None):
        import base64
        vision = getattr(self._app, "vision", None)
        got = vision.jpeg_bytes(quality=78, max_side=cfg["image_max_side"]) if vision is not None else None
        if got is None:
            raise RuntimeError("no fresh frame from perception")
        jpg, (w, h), age_ms = got
        b64 = base64.b64encode(jpg).decode("ascii")

        goal = (cfg.get("goal") or "通用桌面助手：观察当前屏幕，无需动作时输出 N。").strip()
        policy = (cfg.get("policy") or "").strip()
        sys_prompt = SYSTEM + f"\n当前目标：{goal}"
        if policy:
            sys_prompt += f"\n策略要点：{policy[:200]}"

        tail_parts = []
        if inject:
            tail_parts.append(f"用户最新插话(优先响应)：{inject}")
        tail_parts.append(f"上次动作：{last_desc}。下一动作码：")
        tail_text = " ｜ ".join(tail_parts)

        # 布局：system（固定目标/策略前缀，跨轮命中 KV）-> user[1 张当前新图 + 末尾可变短文本]。
        # 新图在每轮 user 最前，变化文本只在图后，不污染任何可复用前缀，也不重复编码历史图。
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": tail_text},
            ]},
        ]
        payload = {
            "model": model, "messages": msgs, "max_tokens": int(cfg["max_tokens"]),
            "temperature": cfg["temperature"], "stream": True,
            "session": "lively-fastloop",
            "chat_template_kwargs": {"enable_thinking": False},
            # 与 SYSTEM 末尾约定一致；不支持 stop 的旧引擎会在首次 400 后降级。
            "stop": [FASTLOOP_END_MARKER],
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-session-id": "lively-fastloop",
            "x-session-conversations": "1",
            "x-priority": "fast",
        }
        req = urllib.request.Request(self._url + "/v1/chat/completions", data=body, headers=headers)
        t0 = time.monotonic()
        ttft = None
        parts: list[str] = []
        resp = None
        # 2026-12-30 看门狗：单轮决策超过 deadline_ms 就中止这一轮（同 GPU 的 35B 大脑每隔 ~1s
        # 抢一次卡，4B 会被卡 ~1.2s；实测无看门狗 40 轮均 216ms→260 轮/分，看门狗 450ms 后 164ms→335 轮/分）
        _dl = float(cfg.get("deadline_ms") or 0)
        _sock_to = (_dl / 1000.0) if _dl > 0 else 12.0
        try:
            try:
                resp = urllib.request.urlopen(req, timeout=_sock_to)
            except urllib.error.HTTPError as he:
                # 兼容未实现 OpenAI stop 的旧 Basalt/llama.cpp 构建：去掉该可选字段重试一次。
                err_body = b""
                try:
                    err_body = he.read() or b""
                except Exception:
                    pass
                if he.code != 400 or b"stop" not in err_body.lower():
                    raise
                payload.pop("stop", None)
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                req = urllib.request.Request(self._url + "/v1/chat/completions", data=body, headers=headers)
                resp = urllib.request.urlopen(req, timeout=_sock_to)
            with self._resp_lock:
                self._cur_resp = resp
            if ep is not None and (self._stop.is_set() or self.plan_epoch != ep):
                raise _StalePlan()
            for raw in _sse_data_lines(resp):
                if ep is not None and (self._stop.is_set() or self.plan_epoch != ep):
                    raise _StalePlan()
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                p = line[5:].strip()
                if p == "[DONE]":
                    break
                try:
                    d = json.loads(p)
                except Exception:
                    continue
                ch = (d.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                c = delta.get("content")
                if c:
                    if ttft is None:
                        ttft = (time.monotonic() - t0) * 1000.0
                    parts.append(c)
                    # Phase5 早停：完整 JSON/DSL 动作（或明确结束标记/行尾）到达后，
                    # 立即关闭响应，不再等待剩余 SSE chunk 与 [DONE]。
                    if self._is_complete_action_output("".join(parts), cfg.get("max_actions")):
                        break
                # 某些服务会在最后一个 content chunk 同时给 finish_reason；
                # 这里不额外改变原有 [DONE] 处理，finish_reason 后仍由 finally 关闭。
        except _StalePlan:
            raise
        except Exception as e:
            if ep is not None and (self._stop.is_set() or self.plan_epoch != ep):
                raise _StalePlan() from e
            if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError):
                raise _DecideTimeout(f"decision > {int(_sock_to * 1000)}ms") from e
            raise
        finally:
            with self._resp_lock:
                if self._cur_resp is resp and resp is not None:
                    self._cur_resp = None
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
        full = "".join(parts)
        return self._parse(full), (time.monotonic() - t0) * 1000.0, ttft, full

    @staticmethod
    def _parse_dsl(txt: str) -> list:
        """Parse compact action codes like 'C .85 .92; K e' into action dicts."""
        s = (txt or "").strip().strip('`').strip()
        out = []
        verbs = {"c": "click", "click": "click", "r": "right", "right": "right",
                 "m": "move", "move": "move", "k": "key", "key": "key",
                 "t": "drag", "drag": "drag", "n": "none", "none": "none"}
        for seg in re.split(r"[;\n；]", s):
            seg = seg.strip().strip('",，。 ')
            if not seg:
                continue
            m = re.match(r"^([A-Za-z]+)\b(.*)$", seg)
            if not m:
                continue
            kind = verbs.get(m.group(1).lower())
            rest = m.group(2).strip()
            if kind in (None, "none"):
                continue
            if kind in ("click", "right", "move"):
                nums = re.findall(r"[-+]?\d*\.?\d+", rest)
                if len(nums) >= 2:
                    x, y = float(nums[0]), float(nums[1])
                    if not (0 <= x <= 1 and 0 <= y <= 1):
                        # 模型给了像素坐标时的兜底换算按 0~1 裁剪（仅异常兜底）
                        continue
                    args = {"x": x, "y": y}
                    if kind == "right":
                        args["button"] = "right"
                    out.append({"action": "click" if kind != "move" else "move", "args": args})
            elif kind == "key":
                key = rest.split()[0].strip('",') if rest else ""
                if key:
                    out.append({"action": "key", "args": {"keys": key.lower()}})
            elif kind == "drag":
                nums = re.findall(r"[-+]?\d*\.?\d+", rest)
                if len(nums) >= 4:
                    vals = [float(v) for v in nums[:4]]
                    if all(0 <= v <= 1 for v in vals):
                        out.append({"action": "drag", "args": {"x1": vals[0], "y1": vals[1], "x2": vals[2], "y2": vals[3]}})
            if len(out) >= 3:
                break
        return out

    @staticmethod
    def _count_complete_action_codes(text: str) -> int:
        """Count parseable DSL/JSON actions, including explicit no-op N.

        ``_normalize`` intentionally drops ``N`` because it has no board side
        effect, but a completed N round is still a valid model decision and may
        justify early stream closure.
        """
        s = (text or "").strip()
        if not s:
            return 0
        s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
        try:
            parsed = FastLoop._parse(s)
        except Exception:
            parsed = []
        count = len(FastLoop._normalize(parsed, 12))
        for a in parsed if isinstance(parsed, list) else []:
            if isinstance(a, dict):
                name = str(a.get("action") or a.get("op") or "").strip().lower()
                if name in ("n", "none"):
                    count += 1
        # N is filtered by _parse_dsl; count its explicit DSL token separately.
        count += len(re.findall(
            r"(?:^|[;\n；])\s*(?:n|none)(?:\s*(?:[;\n；]|$))",
            s, flags=re.IGNORECASE,
        ))
        return count

    @staticmethod
    def _is_complete_action_output(text: str, max_actions: int = 3) -> bool:
        """True when a streaming delta sequence contains a safe complete output.

        Safety rule for multi-action DSL: a bare coordinate can be followed by
        ``;`` and another action.  We therefore early-close on an unambiguous
        terminal line/marker, a closed JSON value, or when the model has reached
        the configured action cap.  A single-action cap (``max_actions=1``) is
        immediately complete once its required fields are parseable.
        """
        s = (text or "").strip()
        if not s:
            return False
        if FastLoop._count_complete_action_codes(s) <= 0:
            return False

        # Explicit final line break / end marker / terminal punctuation.
        if re.search(r"(?:\r\n|\r|\n|[。！？!?|])\s*$", s):
            return True

        # A closed JSON object/array is structurally unambiguous.  Allow only
        # code-fence/whitespace/end-marker trailing noise.
        cleaned = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
        cleaned = cleaned.rstrip(FASTLOOP_END_MARKER).strip()
        if cleaned[:1] in ("[", "{"):
            try:
                decoder = json.JSONDecoder()
                _value, end = decoder.raw_decode(cleaned)
                tail = cleaned[end:].strip()
                if not tail or re.fullmatch(r"[|`\s]*", tail):
                    return True
            except Exception:
                pass

        try:
            cap = max(1, min(int(max_actions or 3), 2))  # SYSTEM prompt currently allows 2.
        except Exception:
            cap = 2
        return FastLoop._count_complete_action_codes(s) >= cap

    @staticmethod
    def _parse(txt: str) -> list:
        s = (txt or "").strip()
        if not s:
            return []
        s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
        # JSON 优先兼容（慢脑或模型习惯输出 JSON 时仍可解析）
        if "[" in s or "{" in s:
            start = s.find("[")
            if start >= 0:
                depth = 0
                for i in range(start, len(s)):
                    if s[i] == "[":
                        depth += 1
                    elif s[i] == "]":
                        depth -= 1
                        if depth == 0:
                            try:
                                arr = json.loads(s[start:i + 1])
                                if isinstance(arr, list) and arr:
                                    return arr
                            except Exception:
                                break
            start = s.find("{")
            if start >= 0:
                end = s.rfind("}")
                if end > start:
                    try:
                        obj = json.loads(s[start:end + 1])
                        if isinstance(obj, dict):
                            if isinstance(obj.get("actions"), list):
                                return obj["actions"]
                            return [obj]
                    except Exception:
                        pass
        return FastLoop._parse_dsl(s)

    @staticmethod
    def _normalize(arr: list, cap: int, _depth: int = 0) -> list:
        out = []
        allowed = {"click", "key", "press", "type", "drag", "pause", "move", "click_here", "repeat"}
        for a in arr[:cap]:
            if not isinstance(a, dict):
                continue
            if "action" not in a and "op" in a:
                a = dict(a)
                a["action"] = a.pop("op")
            name = str(a.get("action") or "").strip().lower()
            if name not in allowed:
                continue
            args = a.get("args") if isinstance(a.get("args"), dict) else {k: v for k, v in a.items() if k != "action"}
            args = dict(args)
            for kx in ("x", "y", "x1", "y1", "x2", "y2"):
                if kx in args:
                    try:
                        v = float(args[kx])
                    except Exception:
                        continue
                    args[kx] = max(0.0, min(1.0, v)) if 0.0 <= v <= 1.0 else v
            if name == "click_here":
                args["count"] = max(1, min(20, int(args.get("count", 1))))
                args["interval"] = max(0.01, min(0.5, float(args.get("interval", 0.04))))
            elif name == "repeat":
                if _depth >= 2:
                    continue
                sub = FastLoop._normalize(args.get("cmds") or args.get("actions") or [], 10, _depth + 1)
                if not sub:
                    continue
                args["count"] = max(1, min(20, int(args.get("count", 1))))
                args["interval"] = max(0.0, min(0.5, float(args.get("interval", 0.05))))
                args["cmds"] = sub
                args.pop("actions", None)
            elif name == "pause":
                args["secs"] = max(0.0, min(0.2, float(args.get("secs", 0.05))))
            out.append({"action": name, "args": args})
        return out

    @staticmethod
    def _brief(norm: list) -> str:
        parts = []
        for a in norm[:3]:
            args = a.get("args") or {}
            extra = ""
            if "x" in args and "y" in args:
                try:
                    x = args["x"]
                    y = args["y"]
                    extra = f"({x:.2f},{y:.2f})" if isinstance(x, float) and 0 <= x <= 1 else f"({x},{y})"
                except Exception:
                    extra = ""
            elif "keys" in args:
                extra = str(args["keys"])
            parts.append(f"{a['action']}{extra}")
        return "; ".join(parts)

    def _should_suppress_click(self, norm: list) -> bool:
        """True when the FIRST action is a click at (nearly) the same spot as the last
        click and inside the cooldown window — i.e. same-spot spam on a static screen.
        Records the click position when NOT suppressed so the next round can compare.
        Only click-family actions participate; move/key/drag pass through untouched."""
        if not norm:
            return False
        a0 = norm[0]
        if a0.get("action") not in ("click", "click_here"):
            return False
        args = a0.get("args") or {}
        if a0.get("action") == "click_here":
            # in-place clicks have no x/y; treat as same-spot only vs another click_here
            x, y = None, None
        else:
            x, y = args.get("x"), args.get("y")
            if not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
                return False
        now = time.monotonic()
        with self._lock:
            last = self._last_click
        if last is not None:
            lx, ly, lt = last
            if (now - lt) < self.CLICK_COOLDOWN_S:
                if x is None and y is None:
                    return True   # click_here vs click_here within cooldown
                if x is not None and y is not None:
                    if abs(x - lx) <= self.CLICK_SAME_SPOT and abs(y - ly) <= self.CLICK_SAME_SPOT:
                        return True
        return False

    def _record_click(self, norm: list) -> None:
        """Store the click position of the first click-family action for cooldown comparison."""
        if not norm:
            return
        a0 = norm[0]
        if a0.get("action") not in ("click", "click_here"):
            return
        args = a0.get("args") or {}
        x, y = args.get("x"), args.get("y")
        if not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
            x, y = None, None
        with self._lock:
            self._last_click = (float(x) if x is not None else 0.0,
                                float(y) if y is not None else 0.0,
                                time.monotonic())

    def _note_err(self, msg: str) -> None:
        with self._lock:
            self.errors += 1
            self.last_error = msg

    def _timeline_note(self, n: int) -> None:
        try:
            st = self.status()
            tm = st.get("total_ms") or {}
            dm = st.get("decision_ms") or {}
            tl = getattr(self._app, "tl", None)
            if tl is not None:
                tl.append("note", {
                    "why": f"[fastloop] 第{n}轮 模式={'干跑' if st['dry_run'] else '实点'} "
                           f"思考={'开' if st['think'] else '关'} 决策均值 {dm.get('mean')}ms / 全链路均值 "
                           f"{tm.get('mean')}ms 中位 {tm.get('median')}ms <500ms占比 {st['pct_cycles_under_500ms']}%",
                    "worker": "fastloop",
                })
        except Exception:
            pass
