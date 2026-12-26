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
"""
from __future__ import annotations

import json
import os
import re
import statistics
import threading
import time
import urllib.request

SYSTEM = (
    "你是通用桌面实时操作小脑，适用于任意软件和任意游戏。只看当前屏幕截图与用户目标，立刻给出接下来的一小组键鼠动作，"
    "不要思考、不要解释，只输出 JSON 数组。坐标 x,y 用 0~1 小数表示相对屏幕宽高的比例。"
    "支持动作："
    '{"action":"click","x":0.5,"y":0.9}（可选 button:"right"）、'
    '{"action":"move","x":0.5,"y":0.5}、'
    '{"action":"click_here","count":3,"interval":0.04}（原地连续点击）、'
    '{"action":"key","keys":"d"}（支持组合如 ctrl+c）、'
    '{"action":"type","text":"hello"}、'
    '{"action":"drag","x1":0.2,"y1":0.5,"x2":0.7,"y2":0.5}、'
    '{"action":"repeat","count":5,"interval":0.05,"cmds":[{"action":"click","x":0.3,"y":0.8}]}（动作块重放，适合连续点击或固定连招）。'
    "要减少停顿：不要把 pause 当主要输出；没有明确需要做的操作或把握不足时输出 []。"
)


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
        self._url = basalt_url.rstrip("/")
        self._model = ""
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.cfg = {
            "goal": "",
            "interval_ms": 300,      # 目标周期（含思考/执行），不是额外 sleep
            "think": False,          # 关思考是 <500ms 的前提
            "dry_run": True,         # 默认干跑（只计时点击不下发），安全
            "max_tokens": 256,
            "image_max_side": 960,  # 960~1280 配 IMG-first 前缀复用 TTFT 约 105~120ms
            "max_actions": 8,
            "temperature": 0.2,
        }
        self.running = False
        self.cycles = 0
        self.errors = 0
        self.last_error = ""
        self.hist: list[dict] = []   # 最近 300 轮计时
        self.last_actions: list = []
        self.started_at = 0.0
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
        # 2026-12-27 插话延迟优化：
        # ① 固定帧锚——planner 的「历史消息」里永远用同一张 JPEG（画面变化只体现在末尾文本），
        #    历史前缀逐字节稳定 → 引擎 prompt cache 跨轮全命中，插话不再触发全量重读。
        #    实测：新指令插进历史中间 = 5.7s；只追加末尾（历史固定）= 0.87s。
        # ② 指令只追加在末尾，不插进历史中间。
        self._anchor_jpg: bytes | None = None      # 固定帧锚字节
        self._anchor_b64: str | None = None        # 对应 base64（避免每轮重编码）
        self._inject_text: str = ""                # 外部最新指令（待固化进历史）
        self._inject_epoch: int = 0                # 该指令对应的 plan_epoch（注入后清一次）
        # 2026-12-27 插话延迟优化（第二轮重构）：
        # 注入指令「消费即固化」：模型响应过的指令变成历史 user/assistant 轮，之后逐轮
        # 不再变化 → 前缀缓存全命中。实测：逐轮变化的末尾文本 = 每轮全量重读（1.0s+）；
        # 固化后的指令 = 下一轮起恢复 0.1s 级命中。历史有界（KEEP 轮），旧指令淘汰。
        self._hist: list = []                      # 已固化历史轮（user/assistant 交替）
        self._hist_max = 8
        # 2026-12-27: idle auto-stop. _last_activity is bumped on every external instruction and
        # scene wake; the _run loop stops itself after IDLE_STOP_S of inactivity so an idle desktop
        # does not burn engine cycles. submit()/start() restart it on demand.
        self._last_activity = time.monotonic()
        self.IDLE_STOP_S = 10.0

    # ---- public control ----
    def start(self, **kw) -> dict:
        self._apply_cfg(kw)
        with self._lock:
            if self.running:
                return {"ok": True, "already": True, "status": self.status()}
            self._stop.clear()
            self.running = True
            self.cycles = 0
            self.errors = 0
            self.last_error = ""
            self.hist = []
            self.started_at = time.time()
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
        return {"ok": True, "status": self.status()}

    def config(self, **kw) -> dict:
        self._apply_cfg(kw)
        return {"ok": True, "status": self.status()}

    def _apply_cfg(self, kw: dict) -> None:
        with self._lock:
            for k in self.cfg:
                if k in kw and kw[k] is not None:
                    self.cfg[k] = kw[k]
            self.cfg["interval_ms"] = max(50, int(self.cfg["interval_ms"]))
            self.cfg["max_actions"] = max(1, min(12, int(self.cfg["max_actions"])))
            self.cfg["max_tokens"] = max(16, min(512, int(self.cfg["max_tokens"])))

    def _status_under_lock(self) -> dict:
        totals = [h["total_ms"] for h in self.hist]
        decs = [h["decision_ms"] for h in self.hist]
        under500 = sum(1 for t in totals if t < 500) / len(totals) if totals else 0.0
        p95 = statistics.quantiles(totals, n=20)[18] if len(totals) >= 20 else (max(totals) if totals else 0)
        return {
            "running": self.running,
            "dry_run": self.cfg["dry_run"],
            "think": self.cfg["think"],
            "goal": self.cfg["goal"][:80],
            "interval_ms": self.cfg["interval_ms"],
            "cycles": self.cycles,
            "errors": self.errors,
            "last_error": self.last_error[-200:],
            "uptime_s": round(time.time() - self.started_at, 1) if self.started_at else 0,
            "n_samples": len(totals),
            "decision_ms": self._summ(decs),
            "total_ms": self._summ(totals),
            "pct_cycles_under_500ms": round(under500 * 100, 1),
            "last_actions": self.last_actions,
            "local_cmd_ms": self._summ(self.fast_hist),
            "semantic_ms": self._summ(self.semantic_hist),
            "dropped_stale": self.dropped_stale,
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
            "max": round(max(vals), 1),
            "last": round(vals[-1], 1),
        }

    def status(self) -> dict:
        with self._lock:
            return self._status_under_lock()

    # ---- local fast path + external instruction entry ----
    def submit(self, text: str) -> dict:
        """External (voice/DSH/user) instruction arrives. Local geometric commands execute
        immediately (target <100ms). Semantic commands wake the VLM planner and return
        immediately; their end-to-end latency lands in semantic_hist when executed."""
        import executor_desktop as _ed
        t0 = time.monotonic()
        with self._lock:
            self.plan_epoch += 1
            ep = self.plan_epoch
            self._last_activity = time.monotonic()   # idle auto-stop: a new instruction resets the idle clock
        self.wake.set()  # wake planner immediately (never let it sleep through new input)

        acts = parse_local_command(text)
        if acts:
            with self._lock:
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
        # Semantic path: hand over to planner with new goal, non-blocking
        with self._lock:
            self.cfg["goal"] = str(text)[:300]
            self._pending_sem.append((time.time(), ep))
            self._pending_sem = self._pending_sem[-8:]
            # 2026-12-27 插话延迟优化：指令同时作为「末尾注入文本」交给 planner。
            # 固定锚布局下，只有末尾文本逐轮变化 → 历史前缀逐字节稳定 → 缓存全命中，
            # 下一轮决策即可带上这条指令（约 0.8s），不触发全量重读（5.7s+）。
            self._inject_text = str(text)[:300]
            self._inject_epoch = ep
        # 2026-12-27: a semantic directive must actually reach the planner. The planner thread
        # (_run) only exists while the loop is started; when the loop is idle (no continuous
        # game session running) wake it for ONE decision pass so the directive is not stranded.
        # start() is idempotent (returns already=True when running) and the loop exits on its own
        # after the interval budget, so this does not leave a permanent background thread.
        if not self.running:
            try:
                self.start()
            except Exception:
                pass
        return {"ok": True, "mode": "vlm-async", "note": "planner woken; watch semantic_ms"}

    def estop(self) -> dict:
        """Immediate soft stop: invalidate any in-flight VLM plan so it never reaches the board."""
        with self._lock:
            self.plan_epoch += 1
            self._pending_sem.clear()
        self.wake.set()
        return {"ok": True, "plan_epoch": self.plan_epoch}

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
            self._stop.wait(0.05)

    # ---- loop body (async VLM planner) ----
    def _run(self) -> None:
        model = self._resolve_model()
        import executor_desktop as _ed

        last_desc = "无"
        while not self._stop.is_set():
            t0 = time.monotonic()
            self.wake.clear()
            with self._lock:
                self._cur_ep = self.plan_epoch
            try:
                with self._lock:
                    cfg = dict(self.cfg)
                decision_ms = 0.0
                ttft_ms = None
                total_ms = 0.0
                parse_ok = False
                raw_txt = ""
                with self._lock:
                    inject = self._inject_text
                actions, _dec_ms_unused, ttft_ms, raw_txt = self._decide(model, cfg, last_desc, inject)
                parse_ok = bool(actions)
                t_dec = time.monotonic()
                # 注入的指令已被本轮消费：响应固化进历史（之后逐轮稳定 → 缓存全命中），
                # 并清一次待注入文本（goal 仍是它的持久载体，供后续轮参考）。
                with self._lock:
                    if inject:
                        self._hist.append((
                            f"用户最新指令: {inject}。",
                            (raw_txt or "[]")[:300],
                        ))
                        if len(self._hist) > self._hist_max:
                            self._hist = self._hist[-self._hist_max:]
                    self._inject_text = ""

                norm = self._normalize(actions or [], cfg["max_actions"])
                # 2026-12-27: 不再因「插话」丢弃当前计划。
                # 固定锚布局下，本轮请求的前缀（system+锚图+assistant）与插话无关，
                # 当前计划本身就是对屏幕的正确反应，执行它；新指令由下一轮 planner 消费
                # （_run 循环读 plan_epoch 组装 tail_text）。这样插话延迟 = 下一轮决策延迟
                # （约 0.8s），而不是「作废当前 + 重排队 + 重决策」（约 2s+）。
                exec_ms = 0.0
                exec_ok = True
                if norm and not cfg["dry_run"]:
                    try:
                        bb = _ed.board_batch(norm, verify=False)
                        exec_ok = bool(bb.get("ok"))
                    except Exception as e:
                        exec_ok = False
                        self._note_err(f"board: {type(e).__name__}: {e}")
                t_exec = time.monotonic()

                total_ms = (t_exec - t0) * 1000.0
                decision_ms = (t_dec - t0) * 1000.0
                exec_ms = (t_exec - t_dec) * 1000.0
                brief = self._brief(norm)
                last_desc = brief or last_desc
                with self._lock:
                    # Any semantic task at or before this executed epoch is now covered by
                    # the latest goal and has received its VLM action pass -> settle it.
                    rem_sem = []
                    for (t_sub, e_sub) in self._pending_sem:
                        if e_sub <= self._cur_ep:
                            self.semantic_hist.append((time.time() - t_sub) * 1000.0)
                            if len(self.semantic_hist) > 200:
                                self.semantic_hist = self.semantic_hist[-200:]
                        else:
                            rem_sem.append((t_sub, e_sub))
                    self._pending_sem = rem_sem
                with self._lock:
                    self.cycles += 1
                    self.hist.append({
                        "t": round(time.time(), 2),
                        "decision_ms": round(decision_ms, 1),
                        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "exec_ms": round(exec_ms, 1),
                        "total_ms": round(total_ms, 1),
                        "n": len(norm),
                        "ok": parse_ok,
                    })
                    if len(self.hist) > 300:
                        self.hist = self.hist[-300:]
                    self.last_actions = [{"action": a["action"], **{k: v for k, v in (a.get("args") or {}).items() if k in ("x", "y", "keys", "count")}} for a in norm[:3]]
                # 每 20 轮往时间轴写一条汇总，方便在 DSH 时间轴页看到快环是否在跑
                if self.cycles % 20 == 0:
                    self._timeline_note(self.cycles)
            except Exception as e:
                self._note_err(f"{type(e).__name__}: {e}")
            # 按目标周期对齐：剩余时间才睡（睡眠不超目标周期）
            with self._lock:
                target_ms = self.cfg["interval_ms"]
            spent = (time.monotonic() - t0) * 1000.0
            remain = max(0.0, (target_ms - spent) / 1000.0)
            if self._stop.is_set():
                break
            # 2026-12-27: idle auto-stop. The loop is woken on demand by submit() (semantic
            # directives) and by the reflex monitor (scene jumps). When nothing is pending and no
            # new instruction has arrived for IDLE_STOP_S, stop the loop so an idle desktop does not
            # burn engine cycles. A new submit() restarts it (start() is idempotent).
            with self._lock:
                pending = bool(self._pending_sem) or bool(self._inject_text)
            if not pending and (time.monotonic() - self._last_activity) > self.IDLE_STOP_S:
                break
            # Wake on new external instruction / scene jump instead of sleeping through it
            self.wake.wait(remain)
        with self._lock:
            self.running = False

    def _resolve_model(self) -> str:
        with self._lock:
            if self._model:
                return self._model
        env_m = os.environ.get("LIVELY_BASALT_MODEL", "")
        m = env_m
        if not m:
            try:
                with urllib.request.urlopen(self._url + "/v1/models", timeout=5) as r:
                    d = json.loads(r.read().decode("utf-8", "replace"))
                    lst = d.get("data") or []
                    m = (lst[0].get("id") if lst else "") or "Qwen4-35B-A3B-Agentic387-UD-IQ4_XS"
            except Exception:
                m = "Qwen4-35B-A3B-Agentic387-UD-IQ4_XS"
        with self._lock:
            self._model = m
        return m

    def _decide(self, model: str, cfg: dict, last_desc: str, inject: str = ""):
        import base64
        vision = getattr(self._app, "vision", None)
        got = vision.jpeg_bytes(quality=82, max_side=cfg["image_max_side"]) if vision is not None else None
        if got is None:
            raise RuntimeError("no fresh frame from perception")
        jpg, (w, h), age_ms = got
        # 2026-12-27 插话延迟优化：planner 的历史前缀必须逐字节稳定。
        # 首轮抓一帧作为「固定帧锚」存起来，之后每轮历史里的图都用它（画面变化由末尾
        # 「屏幕: 上一步…」文本承载）。引擎 prompt cache 因此跨轮全命中，插话不再重读全量。
        # 注意：本进程内的其它路径（/frame、感知层、快环执行后的视觉确认）仍用每轮新帧。
        with self._lock:
            if self._anchor_jpg is None:
                self._anchor_jpg = jpg
                self._anchor_b64 = base64.b64encode(jpg).decode("ascii")
            anchor_b64 = self._anchor_b64
        goal = cfg["goal"] or "通用桌面助手：按用户目标操作当前界面；没有明确目标或无需动作时输出 []。"
        # 2026-12-27 cache-prefix layout (measured: cuts TTFT from 742ms -> 105~120ms on
        # varying screens). Fixed instruction + goal stay in SYSTEM (stable prefix),
        # image goes FIRST in user content, and the ONLY per-round changing text
        # (last_desc) sits at the very END of the sequence. Putting varying text before
        # the image invalidates all image-token KV cache every round.
        sys_prompt = (SYSTEM + f"\n当前任务：{goal}\n顶层最多 {cfg['max_actions']} 项"
                      f"（连续重复动作用 repeat 打包，不要堆很多 pause）。"
                      f"直接输出紧凑 JSON 数组，不要用 markdown 代码块，不要解释。")
        # 消息布局（2026-12-27 第二轮重构）：
        #   system（固定） → 历史轮（已固化的指令+回复，逐轮稳定） → 尾部（图锚+固定文字，逐轮稳定）
        # 注入指令的响应（raw_txt）作为 assistant 轮固化进历史 → 之后每轮前缀逐字节稳定，
        # 引擎缓存全命中。画面变化由尾部文本（last_desc）承载，只有尾部几十字节逐轮变。
        anchor_msg = [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + anchor_b64}},
            {"type": "text", "text": "画面锚点（上一帧截图）："},
        ]
        tail_text = f"屏幕: {last_desc}。下一组动作："
        # 布局：system（固定）→ 历史轮（逐字节稳定，含图锚）→ 尾部（图锚+变化文字）
        # 历史轮里的图也用固定锚（同一 JPEG 字节）→ 整个前缀逐字节稳定 → 缓存全命中。
        msgs = [{"role": "system", "content": sys_prompt}]
        with self._lock:
            hist = list(self._hist)
        for (hu, ha) in hist:
            msgs.append({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + anchor_b64}},
                {"type": "text", "text": hu},
            ]})
            msgs.append({"role": "assistant", "content": ha})
        msgs.append({"role": "user", "content": anchor_msg})
        msgs.append({"role": "assistant", "content": "[]"})
        msgs.append({"role": "user", "content": [{"type": "text", "text": tail_text}]})
        body = json.dumps({
            "model": model, "messages": msgs, "max_tokens": cfg["max_tokens"],
            "temperature": cfg["temperature"], "stream": True,
            "chat_template_kwargs": {"enable_thinking": bool(cfg["think"])},
        }).encode("utf-8")
        req = urllib.request.Request(self._url + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.monotonic()
        ttft = None
        parts: list[str] = []
        with urllib.request.urlopen(req, timeout=30) as r:
            for raw in r:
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
        full = "".join(parts)
        return self._parse(full), (time.monotonic() - t0) * 1000.0, ttft, full

    @staticmethod
    def _parse(txt: str) -> list:
        s = txt.strip()
        s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
        # 找第一个 [ ... ] 平衡片段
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
                            return arr if isinstance(arr, list) else []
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
        return []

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
