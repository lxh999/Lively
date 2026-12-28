"""workers.py - three brains + three workers: chat1 / chat2 / coord / worker1 / worker2 / worker3.

Architecture (three-brain design, per the user's design):

  * ChatBrainWorker (chat1 / chat2) - 对话主脑 x2. The front ends the user talks to. Woken by
    USER triggers; the orchestrator rotates between them so a long utterance split by VAD
    endpointing lands half on one brain and half on the other. They answer questions directly
    (streamed to TTS) and confirm directives; the orchestrator's intent routing wakes a worker.
  * CoordBrainWorker (coord) - 协调主脑, low reasoning. The continuous overseer of an active
    task, active only while a task mode is on. Woken by SCREEN / HEARTBEAT: it watches the live
    screen (always with a fresh frame), thinks about the ongoing task, and keeps issuing advice
    to the workers - it talks to the workers ONLY, never answers the user directly. The chat
    brains answer the user in parallel.
  * WorkerAgent (worker1 / worker2 / worker3) - 工人 x3. All thinking disabled (enable_thinking=
    False), all agent-capable: each carries a directive to completion with BOTH the desktop-GUI
    action table (launch/click/key/type/...) AND the local tool layer (read_file/write_file/
    run_cmd/...). Each worker owns a task slot; a directive already running on a worker is never
    stolen by another directive (the router's free_worker() rule).

The brains think; the workers do. The chat brains never perform desktop actions or tool calls
themselves, and the coord brain's thinking is never cancelled by a user utterance.
"""

from __future__ import annotations
import os

import json
import re
import time
from typing import Callable

from timeline import Timeline, Event
from trigger import Trigger, Priority
from engine import EngineClient


# --------------------------------------------------------------------------- shared prompt helpers


def _snapshot(tl: Timeline, kinds: set[str], n: int = 48, screen_cap: int = 12,
              token_budget: int = 0) -> str:
    """A compact text snapshot of recent events of the given kinds.

    Near-zero screen diff events are collapsed (only the newest kept): a 30fps capture
    otherwise fills the prompt with dozens of identical `frame diff=0.000` lines, which
    lengthens prefill and delays the model's first token.

    Screen events are additionally capped at `screen_cap` (newest kept): even with the perceptible-frame gate in wire_perception, a fast-changing game screen can still stack up many screen lines; the cap is the explicit history-trim half of the design (server-side history trimming). Non-screen events are never capped beyond `n`.

    `token_budget` (the dual-slot design's per-role compression trigger): when positive, the
    snapshot is cut to roughly that many tokens (newest kept) - the front end (fast command
    stream) compresses at a low ratio so its prompts stay short and its turns quick, while the
    back end (deep reasoning) keeps a longer history. The estimate is chars/4, which is close
    enough for a trim decision; the exact token count is the engine's business.
    """
    events = tl.recent(n * 3, kinds=kinds)
    if "screen" in kinds:
        kept, last_static = [], None
        for e in events:
            if e.kind == "screen" and float((e.data or {}).get("diff") or 0) < 0.02:
                last_static = e
                continue
            kept.append(e)
        if last_static is not None:
            kept.append(last_static)
        # explicit history trim: keep only the newest `screen_cap` screen events (plus everything else), then cap the total at `n` (newest kept). screen_cap<=0 disables the screen cap.
        if screen_cap > 0:
            keep_ids = {id(e) for e in [x for x in kept if x.kind == "screen"][-screen_cap:]}
            kept = [e for e in kept if e.kind != "screen" or id(e) in keep_ids]
        events = sorted(kept, key=lambda x: x.seq)[-n:]
    else:
        events = events[-n:]
    if token_budget > 0:
        # per-role compression trigger: cut from the newest end until the snapshot fits the budget
        budget_chars = token_budget * 4
        kept_events: list[Event] = []
        used = 0
        for e in reversed(events):
            line = _render([e])
            if used + len(line) > budget_chars and kept_events:
                break
            kept_events.append(e)
            used += len(line)
        events = list(reversed(kept_events))
    return _render(events)


def _render(events: list[Event]) -> str:
    lines = []
    for e in events:
        data = json.dumps(e.data, ensure_ascii=False)
        if len(data) > 120:
            data = data[:117] + "..."
        lines.append(f"{e.t:.2f} {e.kind} {data}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- worker (agent-capable)


class WorkerAgent:
    """A worker slot: an agent that carries a directive to completion with BOTH hands.

    A single-shot "emit one JSON action" worker cannot do complex tasks: it has no way to plan
    several steps, no way to see the result of each step, and no way to correct a mistake. So a
    worker runs a loop:

        for step in 1..MAX_STEPS:
            1. read the timeline (what the user asked + what has already been done)
            2. ask the model for the NEXT step (JSON), with the current screen frame attached
               when the step needs to see (click / type / find / verify)
            3. dispatch it - either a desktop-GUI action (launch/click/key/type/...) via the
               executor, or a local tool (read_file/write_file/run_cmd/...) via agent_tools -
               and record action / action_result (or agent_step / agent_result) on the timeline
            4. if the model answers {"action": "done"} / {"tool": "done"}, the task is complete

    Every step's result lands on the shared timeline, so the brains see the real progress (and
    the user sees it in the DSH timeline). Thinking is DISABLED for workers (the user's rule:
    三个工人都关闭思考) - they act fast on the directive they are given.

    Task ownership: a worker slot owns its directive until it finishes. The router assigns a new
    directive only to a FREE slot (free_worker()), so two directives never fight over one worker.
    """

    SYSTEM = (
        "你是 Lively 的工人（worker）——负责把主脑或用户给的指令真正在这台 Windows 电脑上做完，"
        "而不是只给建议或口头回复。你同时有两套手：\n"
        "A) 桌面动作（每轮输出一个 JSON：{\"action\": \"<动作名>\", \"args\": {...}, \"why\": \"...\"}）："
        'launch/open: 启动程序，args={"app": "记事本|notepad.exe|calc.exe|绝对路径"}；'
        'click: 点击，args={"x": 像素或0..1比例, "y": 同上, "button": "left或right(可选，默认left)"}'
        '（像素坐标以当前附图的分辨率为准，见每轮提示里的"Attached screen"；鼠标键盘走开发板硬件透传，游戏前台也能直接点，不要试图切走游戏窗口）；'
        'drag: 拖拽物品，args={"x1": 起点x, "y1": 起点y, "x2": 终点x, "y2": 终点y, "button": "left(可选)"}（适合给弈子穿装备）；'
        'key: 按键或组合键，args={"keys": "ctrl+s|enter|alt+tab"}；'
        'type: 输入文本，args={"text": "..."}；'
        'wait: 等待屏幕变化，args={"max_ms": 毫秒}；'
        'see: 重新截取当前屏幕（当前屏幕已随每一轮自动附上，一般不需要再调），args={}；'
        'find_window: 查找窗口，args={"titles": ["记事本", "Notepad"]}；'
        'list_windows: 列出当前窗口，args={}；'
        'activate_window: 把窗口调到前台，args={"titles": ["网易云音乐", "CloudMusic"]}（发按键前必须先激活目标窗口，否则按键落到别的窗口上）；'
        'foreground: 查当前前台窗口标题，args={}；'
        'is_playing: 查是否有窗口在播放（标题含"正在播放/播放中"，或媒体应用 cloudmusic/spotify/wmplayer 等进程有可见窗口），args={}；'
        'close_window: 关闭窗口，args={"titles": ["记事本", "Notepad"]}（不传 titles 则关前台窗口）；'
        'buy/pick/roll/level/equip/sell/accept: 云顶之弈驱动动作，args={"name": "..."}；'
        'start_tft_driver: 启动/停止云顶驱动（TFT 视觉驱动 driver_v3，是 Python 脚本不是 exe，'
        '绝不能用 launch 启动游戏客户端来代替），args={}；停止用 args={"stop": true}。\n'
        "B) 本地工具（每轮输出一个 JSON：{\"tool\": \"<工具名>\", \"args\": {...}, \"why\": \"...\"}）："
        'read_file / write_file / list_dir / search_file / run_cmd / open_path / http_get。\n'
        "每轮只输出一个 JSON 对象，并以 @@READY@@ 结尾（例如 {\"action\": \"click\", \"args\": {...}, \"why\": \"...\"}@@READY@@）。"
        "先写 action 名，再写 args，最后写 why，然后输出 @@READY@@ 表示这条指令完整了。"
        "全部完成后输出 {\"action\": \"done\", \"args\": {}, \"why\": \"结果摘要\"}@@READY@@ "
        "（或 {\"tool\": \"done\", ...}@@READY@@）；确实做不了时输出 {\"action\": \"none\", ...}@@READY@@（或 {\"tool\": \"none\", ...}@@READY@@）。\n"
        "规则："
        "1) 复杂任务拆成多步：先做第一步，每步之后看屏幕/看输出确认效果，再决定下一步；"
        "2) 点击坐标必须来自当前屏幕画面，不要凭空猜坐标；"
        "3) 上一步失败就换方法重试，不要原样重复；launch 失败时先试绝对路径或英文名，"
        "再试开始菜单搜索（直接 launch 应用中文名），不要连试三个都找不到的名字；"
        "4) 发按键/输入前必须先 activate_window 把目标窗口调到前台，发完用 foreground 确认焦点、"
        "用 is_playing/see 确认效果；播放类指令（放歌/播放/暂停）必须确认窗口在前台且状态变化，"
        "没生效就换方法（点播放按钮/双击列表项/回车），不要连按同一个键装死；"
        "确认步骤（看屏幕/查状态）允许重复执行，只有连续两次完全相同的动作才算卡住；"
        "播放类指令的可靠做法：activate_window 后按空格切换播放/暂停，再用 is_playing 确认；"
        "is_playing 报 ok=true 只说明媒体应用窗口在前台（标题是歌名），不代表一定在播——"
        "若按空格后画面没变化，就点窗口底部播放栏的红色播放按钮（坐标从当前屏幕画面读，"
        "不要猜窗口外的坐标）；播放按钮只需单击一次，不要双击；"
        "4) 写文件用 write_file 一次写完整内容，内容较长时宁可分多次追加（append=true）；"
        "5) 跑命令后必须看输出：失败就换方法重试；"
        "6) 涉及删除、覆盖重要文件、系统级操作时格外小心，宁可问用户也不要乱来；"
        "7) 完成时 why 里写清楚做了什么、结果在哪。"
    )

    MAX_STEPS = 10           # max model calls per directive
    STEP_TIMEOUT_S = 180.0   # total wall-clock budget for one directive
    # dual-slot design: workers are the back end (deep reasoning) - compress their history at
    # the 50% trigger ratio (~256K tokens of the 512K context) so deep thinking keeps a long history
    HISTORY_TOKEN_BUDGET = 256_000

    def __init__(self, engine: EngineClient, executor: Callable[[dict], dict], *,
                 session_id: str = "lively-worker", vision=None, max_steps: int = 0,
                 live: bool = True, router=None, video_stream=None) -> None:
        self._engine = engine
        self._executor = executor
        self._session = session_id
        self._vision = vision
        # the screen as a resident H.264 stream (NVENC): the worker attaches its recent clip to a live
        # session so the model reads the dynamic process (a menu popping up, a page still loading), not
        # just a snapshot. None when video streaming is off.
        self._video_stream = video_stream
        self._max_steps = max_steps or self.MAX_STEPS
        # the router (optional): lets the worker register its in-flight live session so a USER
        # utterance can be injected into it instead of cancelling + re-running the turn.
        self._router = router
        # live path: when the engine exposes /v1/live/*, the decision call streams and the reply is
        # consumed while it is generated (frames posted meanwhile steer it, see _decide_live). When the
        # engine has no live routes (or live=False), the legacy blocking chat() path is used.
        self._live = live and getattr(engine, "live_available", None) is not None
        try:
            self._live = bool(self._live and engine.live_available())
        except Exception:
            self._live = False

    def __call__(self, trigger: Trigger, tl: Timeline) -> None:
        # 0. merged-action path: when the trigger carries an action JSON as its task (the chat brain
        #    decided the action itself), execute it directly - no model decision call for THAT step.
        #    But a single action is rarely the whole task ("放首歌" = launch + activate + play +
        #    verify), so after executing it we fall through into the normal loop and let the worker
        #    look at the screen and decide the next steps. The chat brain's action is seeded into
        #    the transcript so the loop knows what has already been done.
        task_raw = str(getattr(trigger, "task", "") or "")
        seeded_action = None
        if task_raw.strip().startswith("{"):
            decision = _parse_json_action(task_raw)
            if decision and ("action" in decision or "tool" in decision):
                self._execute_decision(decision, trigger, tl)
                seeded_action = decision

        # 1. the directive this loop is carrying. Priority order:
        #    a) a task explicitly delegated by the brain (trigger.task) - the brain already
        #       decided what to do, so the worker just carries it out;
        #    b) otherwise fall back to the triggering user event (legacy path).
        user_text = task_raw
        if not user_text:
            user_ev = next((e for e in trigger.events if e.kind == "user_speech"), None)
            if user_ev is None and trigger.priority == Priority.USER:
                user_ev = tl.last("user_speech")
            user_text = str(user_ev.data.get("text", "")) if user_ev else ""

        t0 = time.monotonic()
        import agent_tools
        # loop-breakers: identical (action,args) / (tool,args) seen before -> the model is stuck.
        # Only CONSECUTIVE repeats count: a repeat after an intervening different action is a legit
        # verify step (click -> see again), not a stuck loop. seen_actions/seen_calls hold the last
        # executed signature; last_action/last_tool track what ran immediately before.
        seen_actions: set[str] = set()
        seen_calls: set[str] = set()
        last_action = ""   # signature of the last executed desktop action ("" = none yet)
        last_tool = ""     # signature of the last executed tool call ("" = none yet)
        transcript: list[str] = []   # this run's tool-call transcript, replayed into later prompts
        # seed the transcript with the chat brain's already-executed action so the loop knows it
        if seeded_action is not None:
            _n = str(seeded_action.get("action") or seeded_action.get("tool") or "")
            _a = seeded_action.get("args") or {}
            transcript.append(f"step 0 (chat brain): {_n} {json.dumps(_a, ensure_ascii=False)[:160]} -> done")
            # the seeded action already fired: it IS the immediately-preceding action, so a repeat of it
            # on the next step is a stuck loop, not a legit verify step. Seed the loop-breakers with it.
            _sig = _n + "|" + json.dumps(_a, ensure_ascii=False, sort_keys=True)
            if "action" in seeded_action:
                last_action = _sig
            else:
                last_tool = _sig
        for step in range(1, self._max_steps + 1):
            # 2. fresh timeline snapshot (the worker's own results are in it); the back end
            #    (deep reasoning) compresses at the 50% trigger ratio - long history for deep thinking
            snap = _snapshot(tl, {"user_speech", "action", "action_result", "agent_step",
                                  "agent_result", "note", "screen"}, n=40,
                             token_budget=WorkerAgent.HISTORY_TOKEN_BUDGET)

            # 3. attach the CURRENT screen on EVERY step: the worker must always decide from what it
            #    sees, not from a keyword gate. A keyword gate ("点/按钮/屏幕/...") made the worker go
            #    blind after step 1 - it then guessed coordinates from memory and clicked the wrong
            #    thing (e.g. double-clicked a song title instead of the play button). The engine's
            #    vision budget is ample (up to 16,384 image tokens per image), so always attach.
            #    The frame's monotonic ts rides along: the command the worker dispatches carries it, so the
            #    executor can drop a command whose frame has gone stale by the time it runs.
            image_b64, frame_ts = (self._vision.image_b64_with_ts() if self._vision is not None
                                   else (None, None))

            hist = "\n".join(transcript[-12:]) or "(none yet)"
            # tell the model the exact resolution of the attached frame so its click coordinates are
            # in the same space (full-res frame -> physical pixels; a downscaled frame would shift them)
            _sz = getattr(self._vision, "last_size", None) if self._vision is not None else None
            _screen_line = (f"Attached screen: {_sz[0]}x{_sz[1]} px (click coordinates are in this space).\n"
                            if _sz else "")
            prompt = (
                f"Timeline:\n{snap}\n\n"
                f"{_screen_line}"
                f"Directive: {user_text or '(none)'}\n"
                f"Your tool calls so far this run:\n{hist}\n"
                f"Progress: step {step}/{self._max_steps}, elapsed {int(time.monotonic() - t0)}s\n"
                "Choose the NEXT step. If the task is fully done, output "
                '{"action": "done", "args": {}, "why": "..."}. Output ONE JSON object only, '
                'ending with @@READY@@ (e.g. {"action": "click", "args": {...}, "why": "..."}@@READY@@).'
            )
            # 3b. decide: stream the reply (live path) and dispatch the FIRST complete action JSON the
            #     moment it is balanced - the model is still generating the rest of the reply (e.g. the
            #     "why" field) when the action already fires. No live engine -> one blocking chat() call.
            step_result = self._run_decision_step(tl, prompt, image_b64, frame_ts, trigger, t0,
                                                  agent_tools, seen_actions, seen_calls,
                                                  last_action, last_tool, step, transcript)
            if step_result == "stop":
                return
            last_action, last_tool = step_result

            # 5. time budget exhausted: stop, do not start another model call
            if time.monotonic() - t0 > self.STEP_TIMEOUT_S:
                tl.append("note", {"why": f"{self._session}: step timeout, stopping"})
                return

        tl.append("note", {"why": f"{self._session}: reached max steps ({self._max_steps})"})

    def _video_part(self) -> dict | None:
        """The screen's recent H.264 clip as an OpenAI-style video part (a data: URL the engine samples
        frames from), or None when no video stream is wired or nothing is buffered yet. The engine decodes
        the clip and the model reads the motion over time."""
        if self._video_stream is None:
            return None
        try:
            data = self._video_stream.recent_video_bytes(window_s=4.0)
        except Exception:
            return None
        if not data:
            return None
        import base64
        return {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,"
                                                        + base64.b64encode(data).decode()},
                "fps": 4, "max_frames": 8}

    def _decide(self, tl: Timeline, *, system: str, prompt: str, image_b64: str | None,
                on_piece: Callable[[str], None] | None = None, step: int = 0) -> str | None:
        """One decision call. Live path (engine exposes /v1/live/*): open a streaming session and consume it
        while it generates, so frames posted meanwhile steer the reply (see _decide_live). No live engine:
        one blocking chat() call, exactly the legacy behaviour. Returns the full reply text, or None when the
        call was cancelled before it produced anything (a newer utterance took this branch)."""
        if self._live:
            return self._decide_live(tl, system=system, prompt=prompt, image_b64=image_b64,
                                     on_piece=on_piece, step=step)
        reply = self._engine.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            session=self._session, max_tokens=512, temperature=0.1, image_b64=image_b64,
            enable_thinking=False,   # workers never think (the user's rule)
        )
        return reply if isinstance(reply, str) else reply.text

    def _decide_live(self, tl: Timeline, *, system: str, prompt: str, image_b64: str | None,
                     on_piece: Callable[[str], None] | None = None, step: int = 0) -> str | None:
        """The streaming decision call: open a live session, then consume its SSE stream piece by piece.
        Each piece is handed to `on_piece` (the worker uses it to dispatch the first complete action JSON the
        moment it is balanced - the model is still writing the rest when the action already fires). Any frames
        the caller posted via live_post_frame() steer the reply mid-generation: basalt stops the pass, appends
        the frame after the tokens written so far, and continues (a changed condition, not a restart).
        Falls back to a blocking chat() when the live session cannot be opened (engine restarted, route gone)."""
        # spec item 3 (frame series): attach the ring buffer's recent frames as a time-ordered series, so the
        # model reads the dynamic process (a menu popping up, a page still loading, an animation not finished)
        # instead of a single snapshot. The latest frame rides image_b64 (the action's coordinate space);
        # the earlier ones are appended as timestamped user turns before the directive.
        messages = [{"role": "system", "content": system}]
        series = self._vision.image_series_b64() if self._vision is not None else []
        if len(series) > 1:
            # the series is oldest-first; the last one is the latest frame (already in image_b64), so the
            # earlier ones become timestamped user turns, then the directive carries the latest frame
            for b64, ts in series[:-1]:
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": f"[frame ts={ts:.3f}] earlier screen state"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]})
        # spec item 3 (video stream): the screen as a resident H.264 stream (NVENC, inter-frame prediction -
        # only changed regions cost bits). Attach its recent clip as a video part so the model reads the
        # motion over time (the menu popping up, the page still loading), not just the frames above.
        video_part = self._video_part()
        if video_part is not None:
            messages.append({"role": "user", "content": [
                {"type": "text", "text": "Recent screen video (H.264, the last few seconds):"},
                video_part]})
        messages.append({"role": "user", "content": prompt})
        # DIAG: what images actually go out per worker step (the 20 tok/s investigation)
        _n_img = sum(1 for m in messages if isinstance(m["content"], list)
                     for p in m["content"] if p.get("type") == "image_url")
        _has_vid = any(p.get("type") == "video_url" for m in messages
                       if isinstance(m["content"], list) for p in m["content"])
        print(f"[lively-diag] {self._session} step={step} images={_n_img} video={_has_vid} "
              f"series={len(series)} prompt_chars={len(prompt)}", flush=True)
        try:
            handle = self._engine.live_start(
                messages,
                session=self._session, max_tokens=512, temperature=0.1, image_b64=image_b64,
                enable_thinking=False,
            )
        except Exception:
            self._live = False                 # engine lost the live routes: stop trying
            reply = self._engine.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                session=self._session, max_tokens=512, temperature=0.1, image_b64=image_b64,
                enable_thinking=False,
            )
            return reply if isinstance(reply, str) else reply.text
        # register the in-flight session so the router can inject a USER utterance into it (a changed
        # condition bends the running reply; it is not cancelled and re-run). Only when the session
        # actually opened (handle is a dict) - a failed start must not register a dead handle.
        if self._router is not None and isinstance(handle, dict):
            try:
                self._router.register_live(self._session, handle)
            except Exception:
                pass
        text_parts: list[str] = []

        def feed(piece: str) -> None:
            text_parts.append(piece)
            if on_piece is not None:
                on_piece(piece)

        # consume in small slices so dispatch happens while the model is still generating; the loop
        # ends when the session's done event fires (the SSE stream closed / [DONE] seen). on_piece
        # receives the CUMULATIVE text so far, so the worker's balanced-JSON parser can dispatch the
        # first complete object the moment its closing brace arrives - even when the stream splits the
        # object across several pieces.
        # spec item 3 (token/frame interleave): while the session runs, the perception layer keeps
        # capturing. A SIGNIFICANT screen change (diff over the gate) is pushed into the in-flight
        # session as a text frame, so the model sees the screen move under it mid-generation (the
        # engine stops, appends the frame after the tokens written so far, and continues). The image
        # itself was attached at session start; this stream is the "what changed since" channel.
        deadline = time.monotonic() + 120.0
        seen = 0                                # pieces of rec["text"] already handed to on_piece
        push_count = 0                         # frame-budget guard: cap appended frames per live pass
        push_t0 = time.monotonic()
        last_push_ts = 0.0                     # monotonic ts of the last frame change pushed
        last_push_diff = 0.0                   # diff of the last pushed change (dedup baseline)
        while not handle["done"].is_set():
            if time.monotonic() > deadline:
                break
            rec = handle.get("_rec") or {}
            buf = rec.get("text") or []
            while seen < len(buf):
                piece = buf[seen]
                seen += 1
                if on_piece is not None:
                    on_piece("".join(buf))
            # push a significant screen change into the in-flight session (rate-limited, deduped)
            if self._vision is not None:
                try:
                    got = self._vision._source()
                    if got is not None:
                        _img, diff, ts = got
                        if (diff >= 0.05 and ts > last_push_ts
                                and (ts - last_push_ts) >= 0.3
                                and abs(diff - last_push_diff) > 0.02
                                and push_count < 12 and (time.monotonic() - push_t0) < 25.0):
                            last_push_ts, last_push_diff = ts, diff
                            push_count += 1
                            self._engine.live_post_frame(
                                handle, f"[screen] 画面变化 diff={diff:.3f}", ts=time.time())
                except Exception:
                    pass
            handle["done"].wait(0.02)
        # drain whatever remains after the session ended, then hand the FULL text back for a final
        # parse (covers the case where the object only balanced on the last piece)
        rec = handle.get("_rec") or {}
        buf = rec.get("text") or []
        while seen < len(buf):
            piece = buf[seen]
            seen += 1
            if on_piece is not None:
                on_piece("".join(buf))
        # the session is over: unregister it so the router never injects a USER utterance into a
        # finished session (it would land on a dead handle and be silently lost)
        if self._router is not None:
            try:
                self._router.unregister_live(self._session)
            except Exception:
                pass
        return "".join(buf) if buf else None

    def _run_decision_step(self, tl: Timeline, prompt: str, image_b64: str | None, frame_ts,
                           trigger, t0: float, agent_tools, seen_actions: set, seen_calls: set,
                           last_action: str, last_tool: str, step: int, transcript: list) -> tuple[str, str] | str:
        """Run one decision step with incremental dispatch: the reply streams, and the FIRST complete action
        JSON (balanced braces) is dispatched the moment it appears - the model is still generating the rest of
        the reply when the action already fires ("边生成边执行"). Returns:
          "stop"                     - the task is done / nothing to do / unparseable: caller returns
          (new_last_action, new_last_tool) - continue to the next step
        The loop-breaker rules are unchanged: a repeat of the immediately-preceding action/tool stops the run;
        a repeat after an intervening different action is a legit verify step."""
        dispatched = {"done": False, "result": None, "last_action": last_action, "last_tool": last_tool}
        # three-state progress: begin (action name seen) / delta (args growing) are recorded on the
        # timeline as they arrive; only the ready gate (@@READY@@ + balanced object) fires the action.
        # `tri` dedups the notes: a delta note is written only when the args actually changed (the same
        # state re-parsed from a longer cumulative buffer would otherwise spam the timeline).
        tri = {"state": "none", "name": None, "args_sig": None}

        def on_piece(cum: str) -> None:
            if dispatched["done"]:
                return
            state, partial, ready = _tri_state(cum)
            if state == "none":
                return
            name = None
            if isinstance(partial, dict):
                name = partial.get("action") or partial.get("tool")
            if state == "begin":
                if tri["state"] != "begin" and name:
                    tri["state"], tri["name"] = "begin", name
                    tl.append("note", {"why": f"{self._session}: [begin] action '{name}' seen, args streaming"})
                return
            if state == "delta":
                if name and name != tri["name"]:
                    tri["state"], tri["name"] = "delta", name
                else:
                    tri["state"] = "delta"
                if name:
                    # dedup: only write when the args snapshot actually changed
                    args_sig = json.dumps(partial.get("args") or {}, ensure_ascii=False, sort_keys=True)
                    if args_sig != tri["args_sig"]:
                        tri["args_sig"] = args_sig
                        tl.append("note", {"why": f"{self._session}: [delta] '{name}' args: {args_sig[:120]}"})
                return
            # ready: the closing brace AND the ready mark have arrived - fire the action
            if isinstance(partial, dict):
                self._dispatch_decision(tl, partial, trigger, t0, agent_tools, seen_actions, seen_calls,
                                        cum, step, dispatched, frame_ts, transcript)

        reply_text = self._decide(tl, system=self.SYSTEM, prompt=prompt, image_b64=image_b64,
                                  on_piece=on_piece, step=step)
        if reply_text is None:
            return "stop"                       # cancelled mid-decision
        if not dispatched["done"]:
            # no ready decision arrived while streaming (legacy path, no @@READY@@ mark, or the stream
            # never balanced): fall back to parsing the full reply (balanced object alone is enough here,
            # so a model that forgot the mark still works).
            decision = _parse_json_action(reply_text)
            if decision:
                self._dispatch_decision(tl, decision, trigger, t0, agent_tools, seen_actions, seen_calls,
                                        reply_text, step, dispatched, frame_ts, transcript)
        if dispatched["result"] == "stop":
            return "stop"
        return dispatched["last_action"], dispatched["last_tool"]

    def _dispatch_decision(self, tl: Timeline, decision: dict, trigger, t0: float, agent_tools,
                           seen_actions: set, seen_calls: set, reply_text: str, step: int,
                           dispatched: dict, frame_ts, transcript: list) -> None:
        """Dispatch one parsed decision (desktop action or local tool). Mirrors the legacy dispatch exactly:
        done/none stop the run, repeats of the immediately-preceding action/tool stop it, otherwise the
        action fires (carrying the frame ts so the executor can drop a stale command) or the tool runs."""
        import agent_tools as _at
        if "action" in decision:
            name = str(decision.get("action") or "").strip().lower()
            if name in _at.TOOLS:
                decision = {"tool": name, "args": decision.get("args") or {}}
            else:
                if name == "done":
                    tl.append("note", {"why": f"{self._session}: task done - " + str(decision.get("why", ""))[:300]})
                    dispatched["result"] = "stop"
                    dispatched["done"] = True
                    return
                if name == "none":
                    tl.append("note", {"why": f"{self._session}: " + str(decision.get("why", ""))[:300],
                                       "raw": reply_text[:200]})
                    dispatched["result"] = "stop"
                    dispatched["done"] = True
                    return
                args = decision.get("args") or {}
                if not isinstance(args, dict):
                    args = {}
                sig = name + "|" + json.dumps(args, ensure_ascii=False, sort_keys=True)
                if sig == dispatched["last_action"]:
                    tl.append("note", {"why": f"{self._session}: repeated action {name} - stopping",
                                       "raw": reply_text[:200]})
                    dispatched["result"] = "stop"
                    dispatched["done"] = True
                    return
                dispatched["last_action"] = sig
                seen_actions.add(sig)
                # the frame the model acted on rides on the command: the executor drops it when stale
                cmd_args = dict(args)
                if frame_ts is not None:
                    cmd_args["_frame_ts"] = frame_ts
                # incremental channel (spec item 5): a QueuedExecutor returns a future immediately and
                # runs the action on its background thread; we wait for the result here so action_result
                # still lands on the timeline. A plain executor returns the result dict directly.
                fut = self._executor({"action": name, "args": cmd_args})
                if hasattr(fut, "result"):            # QueuedExecutor future
                    try:
                        result = fut.result(timeout=30)
                    except Exception as e:
                        result = {"ok": False, "why": f"executor error: {e}"}
                else:
                    result = fut
                t_done = time.monotonic()
                tl.append("action", {"do": name, "args": args, "why": decision.get("why", ""),
                                     "worker": self._session,
                                     "model_ms": int((t_done - trigger.t) * 1000)})
                tl.append("action_result", {"ok": result.get("ok", False), "why": result.get("why", ""),
                                            "action": name, "worker": self._session,
                                            "since_trigger_ms": int((t_done - trigger.t) * 1000),
                                            "model_ms": int((t_done - trigger.t) * 1000),
                                            "exec_ms": int((t_done - t0) * 1000)})
                dispatched["done"] = True
                return
        if "tool" in decision:
            name = str(decision.get("tool") or "").strip().lower()
            if name == "done":
                tl.append("note", {"why": f"{self._session}: task done - " + str(decision.get("why", ""))[:300]})
                dispatched["result"] = "stop"
                dispatched["done"] = True
                return
            if name == "none":
                tl.append("note", {"why": f"{self._session}: " + str(decision.get("why", ""))[:300],
                                   "raw": reply_text[:200]})
                dispatched["result"] = "stop"
                dispatched["done"] = True
                return
            args = decision.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            sig = name + "|" + json.dumps(args, ensure_ascii=False, sort_keys=True)
            if sig == dispatched["last_tool"]:
                tl.append("note", {"why": f"{self._session}: repeated tool call {name} - stopping",
                                   "raw": reply_text[:200]})
                dispatched["result"] = "stop"
                dispatched["done"] = True
                return
            dispatched["last_tool"] = sig
            seen_calls.add(sig)
            t_call = time.monotonic()
            result = _at.dispatch(name, args)
            transcript.append(
                f"step {step}: {name} {json.dumps(args, ensure_ascii=False)[:160]} "
                f"-> ok={result.get('ok')} {str(result.get('why') or result.get('output') or '')[:200]}"
            )
            tl.append("agent_step", {"tool": name, "args": args, "why": decision.get("why", ""),
                                     "worker": self._session,
                                     "model_ms": int((t_call - trigger.t) * 1000)})
            tl.append("agent_result", {"tool": name, "ok": result.get("ok", False),
                                       "why": str(result.get("why", ""))[:300],
                                       "output": str(result.get("output", ""))[:2000],
                                       "path": result.get("path", ""), "worker": self._session,
                                       "since_trigger_ms": int((time.monotonic() - trigger.t) * 1000)})
            dispatched["done"] = True

    def _execute_decision(self, decision: dict, trigger: Trigger, tl: Timeline) -> None:
        """Execute one chat-brain-decided action/tool directly (the merged-action path).

        No model call: the chat brain already decided what to do, so the worker is a pure executor.
        Desktop actions go through self._executor; local tools go through agent_tools.dispatch. The
        action / action_result (or agent_step / agent_result) events land on the timeline exactly as
        the normal loop would write them, so the brains and the user see the same progress record.
        """
        import agent_tools
        t0 = time.monotonic()
        if "action" in decision:
            name = str(decision.get("action") or "").strip().lower()
            if name in agent_tools.TOOLS:
                # model emitted a tool name under the "action" key -> route to agent_tools
                decision = {"tool": name, "args": decision.get("args") or {}}
            else:
                args = decision.get("args") or {}
                if not isinstance(args, dict):
                    args = {}
                # the frame the chat brain acted on rides on the command: prefer the trigger's frame anchor
                # (the voice path stamps it), else the latest frame the worker can see. The executor drops a
                # command whose frame has gone stale by the time it runs.
                cmd_args = dict(args)
                anchor = (trigger.events[0].data.get("frame_anchor") if trigger.events else None) or {}
                fts = anchor.get("frame_ts")
                if fts is None and self._vision is not None:
                    fts = self._vision.latest_ts()
                if fts is not None:
                    cmd_args["_frame_ts"] = fts
                # incremental channel: a QueuedExecutor returns a future; wait for the result so
                # action_result still lands on the timeline (a plain executor returns the dict directly).
                fut = self._executor({"action": name, "args": cmd_args})
                if hasattr(fut, "result"):
                    try:
                        result = fut.result(timeout=30)
                    except Exception as e:
                        result = {"ok": False, "why": f"executor error: {e}"}
                else:
                    result = fut
                t_done = time.monotonic()
                tl.append("action", {"do": name, "args": args, "why": decision.get("why", ""),
                                     "worker": self._session, "merged": True,
                                     "model_ms": int((t_done - trigger.t) * 1000)})
                tl.append("action_result", {"ok": result.get("ok", False), "why": result.get("why", ""),
                                            "action": name, "worker": self._session, "merged": True,
                                            "since_trigger_ms": int((t_done - trigger.t) * 1000),
                                            "model_ms": int((t_done - trigger.t) * 1000),
                                            "exec_ms": int((t_done - t0) * 1000)})
                return
        if "tool" in decision:
            name = str(decision.get("tool") or "").strip().lower()
            args = decision.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            t_call = time.monotonic()
            result = agent_tools.dispatch(name, args)
            tl.append("agent_step", {"tool": name, "args": args, "why": decision.get("why", ""),
                                     "worker": self._session, "merged": True,
                                     "model_ms": int((t_call - trigger.t) * 1000)})
            tl.append("agent_result", {"tool": name, "ok": result.get("ok", False),
                                       "why": str(result.get("why", ""))[:300],
                                       "output": str(result.get("output", ""))[:2000],
                                       "path": result.get("path", ""), "worker": self._session,
                                       "merged": True,
                                       "since_trigger_ms": int((time.monotonic() - trigger.t) * 1000)})


READY_MARK = "@@READY@@"                          # the model ends each decision with this: the ready gate


def _json_balanced(text: str) -> dict | None:
    """Parse the FIRST balanced JSON object inside `text`, or None when none is complete yet.
    Used by the streaming worker path: the reply arrives piece by piece, so the object is only
    complete once its closing brace arrives - that is the moment the action is dispatched."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for j in range(start, len(text)):
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:j + 1])
                    except json.JSONDecodeError:
                        return None
    return None                                   # unbalanced so far: keep accumulating


def _tri_state(text: str) -> tuple[str, dict | None, bool]:
    """Three-state protocol parse of a streaming decision reply.

    The model emits the action name FIRST ({"action": "click", ...}), then streams the args, and ends the
    decision with the ready mark @@READY@@. This returns (state, partial, ready):
      - "none"    : no `{` arrived yet - nothing to report
      - "begin"   : the action name is known (a complete value), args still streaming - NOT executed yet
      - "delta"   : args are growing (the partial dict reflects what has arrived so far)
      - "ready"   : the closing brace AND the ready mark have arrived - the decision is complete and may fire
    `partial` is the best-effort parse of whatever has arrived (None when not parseable yet); `ready` is True
    only when the ready mark is present (the balanced object alone is not enough - the mark is the gate)."""
    start = text.find("{")
    if start < 0:
        return "none", None, False
    depth = 0
    in_str = False
    esc = False
    end = -1
    for j in range(start, len(text)):
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
    ready = text.find(READY_MARK) >= 0
    if end < 0:
        # the object is still streaming: the action name may already be complete ({"action": "click"
        partial = _partial_action(text[start:])
        if partial is None:
            return "none", None, False
        # action name known, args not complete yet: "begin" while the args object has not opened,
        # "delta" once it has ({"args": {... is arriving)
        if '"args"' in text[start:]:
            return "delta", partial, False
        return "begin", partial, False
    # the object is balanced; the ready mark decides whether it may fire
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return "begin", None, ready
    if not isinstance(obj, dict):
        return "begin", None, ready
    return ("ready" if ready else "delta"), obj, ready


def _partial_action(fragment: str) -> dict | None:
    """Best-effort parse of a PARTIAL JSON object (no closing brace yet): pull out the "action"/"tool"
    name and whatever args keys have arrived, so the begin/delta states can report progress. Returns None
    when even the action name is not yet complete."""
    import re
    m = re.search(r'"(action|tool)"\s*:\s*"([^"]*)"', fragment)
    if not m:
        return None
    out: dict = {m.group(1): m.group(2)}
    # args keys that have arrived so far (flat values only; nested objects are skipped)
    am = re.search(r'"args"\s*:\s*\{([^}]*)', fragment)
    if am:
        for km in re.finditer(r'"([^"]+)"\s*:\s*(?:"([^"]*)"|(-?\d+(?:\.\d+)?)|true|false)', am.group(1)):
            k = km.group(1)
            if k in ("action", "tool", "why"):
                continue
            out.setdefault("args", {})[k] = km.group(2) if km.group(2) is not None else km.group(3)
    return out


def _parse_json_action(text: str) -> dict | None:
    """Extract the FIRST complete JSON object from the model's reply.

    The reply may contain a timeline snapshot with its own JSON (e.g. screen events), so a naive `\\{.*\\}` would grab the wrong object. Instead, scan for the first `{` and try to parse a balanced object from there; if that fails, move to the next `{`.
    """
    i = 0
    n = len(text)
    while i < n:
        start = text.find("{", i)
        if start < 0:
            return None
        # try to parse a balanced object starting at `start`
        depth = 0
        j = start
        in_str = False
        esc = False
        while j < n:
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start : j + 1]
                        try:
                            return json.loads(candidate)
                        except json.JSONDecodeError:
                            break  # not valid JSON; try the next `{`
            j += 1
        i = start + 1
    return None


# --------------------------------------------------------------------------- brains


class ChatBrainWorker:
    """对话主脑 (chat brain): the front end the user talks to.

    Woken by USER triggers. It answers the user directly (streamed to TTS) and, when the utterance is a directive, decides who does it: a NEW task (e.g. "go play TFT") activates the coord brain via the orchestrator; ordinary work is delegated to a worker slot by the orchestrator's intent routing. The chat brain just talks - it never acts itself.

    It gets the full treatment: complete reasoning (medium), a long output budget, the full timeline context - and, unlike the coord brain, it is the branch whose in-flight answer is cancelled when the user interrupts with a new utterance (router's scoped cancel), so the chat stays responsive.

    Two instances (chat1 / chat2) share this class with different session ids; the orchestrator rotates between them so a long utterance split by VAD endpointing lands half on one and half on the other.
    """

    SYSTEM = (
        "你是 Lively 的对话主脑（chat）——用户直接跟你说话的前端。你负责：\n"
        "1) 回答用户的问题（自然、简洁，流式输出给用户听）；\n"
        "2) 用户下指令时，判断这是不是一个新任务：\n"
        "   - 新任务（如「去玩云顶」「帮我盯着这个任务」）→ 回复确认即可，编排器会唤醒协调主脑接管；\n"
        "   - 普通活儿（打开程序/点击/写代码）→ 回复确认，编排器会派给工人；\n"
        "3) 协调主脑在任务期间会持续思考发指令，你负责跟用户沟通任务进展。\n"
        "规则：\n"
        "- 用户问你问题 → 直接、自然地回答，不要派活；\n"
        "- 用户要你做新任务 → 简短确认（如「好，我去玩云顶了」），不要长篇大论；\n"
        "- 绝不声称做了某个动作，除非时间轴里有 action_result 事件证实；\n"
        "- 回答要简洁，别啰嗦。\n"
        "- 【动作指令】当用户要你做一件具体的事（打开程序/点击/输入/写文件/跑命令等），在确认语之后"
        "另起一行输出一个动作 JSON：{\"action\": \"<动作名>\", \"args\": {...}, \"why\": \"...\"}。"
        "动作名用：launch（启动程序，args={\"app\": \"记事本|calc.exe|...\"}）、click（args={\"x\":..,\"y\":..}）、"
        "key（args={\"keys\": \"ctrl+s\"}）、type（args={\"text\": \"...\"}）、write_file（args={\"path\":..,\"content\":..}）、"
        "run_cmd（args={\"command\": \"...\"}）。这个 JSON 会被编排器直接派给工人执行，你不用解释它。"
    )

    MAX_TOKENS = 4096          # long output budget
    REASONING = "medium"       # complete reasoning
    # dual-slot design: the front end (fast command stream) compresses its history at a low
    # trigger ratio - 20% of the 512K context (~102K tokens) - so its prompts stay short and
    # its turns quick; the back end (deep reasoning) keeps 50% (~256K).
    HISTORY_TOKEN_BUDGET = int(os.environ.get("LIVELY_CHAT_TOKEN_BUDGET", "16384"))  # 2026-12-28: 102K -> 16K, keep chat KV inside VRAM resident

    def __init__(self, engine: EngineClient, *, session_id: str = "lively-chat",
                 vision=None, on_text_delta: Callable[[str], None] | None = None) -> None:
        self._engine = engine
        self._session = session_id
        self._vision = vision
        self._on_text_delta = on_text_delta

    def __call__(self, trigger: Trigger, tl: Timeline) -> None:
        self._answer_user(trigger, tl)

    def _answer_user(self, trigger: Trigger, tl: Timeline) -> None:
        # full timeline context (the chat brain sees everything that happened), compressed to the
        # front-end trigger ratio so the prompt stays short
        snap = _snapshot(tl, {"screen", "user_speech", "action", "action_result",
                              "reply", "thought", "agent_step", "agent_result", "note"}, n=64,
                         token_budget=self.HISTORY_TOKEN_BUDGET)
        # The utterance this turn answers comes from the TRIGGER's own event, not tl.last(): when two
        # utterances are in flight at once (chat1 and chat2 answering concurrently), tl.last() would
        # hand both brains the NEWEST speech and the older one would go unanswered.
        last_speech = next((e for e in trigger.events if e.kind == "user_speech"), None) or tl.last("user_speech")
        user_text = last_speech.data.get("text", "") if last_speech else "(the user is speaking)"
        # attach a screen frame only when the user's words refer to the screen
        wants_vision = any(k in user_text for k in
                           ("看", "屏幕", "画面", "图", "桌面", "显示", "截图", "窗口", "这是", "什么在"))
        image_b64 = (self._vision.image_b64()
                     if self._vision is not None and wants_vision else None)
        prompt = f"Timeline:\n{snap}\n\nUser says: {user_text}\nRespond:"
        first = {"t": None}

        def _on_delta(piece: str) -> None:
            if first["t"] is None:
                first["t"] = time.monotonic()
            if self._on_text_delta is not None:
                self._on_text_delta(piece)

        reply = self._engine.chat_stream(
            [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": prompt}],
            on_delta=_on_delta,
            session=self._session, max_tokens=self.MAX_TOKENS, temperature=0.4,
            image_b64=image_b64, reasoning_effort=self.REASONING,
        )
        first_ms = int((first["t"] - trigger.t) * 1000) if first["t"] else None
        # The chat brain may append an action JSON after its confirmation (the merged-action path):
        # parse it so the orchestrator can dispatch the worker directly instead of re-deriving the
        # action from the raw utterance. The JSON is stripped from the spoken text so TTS never reads
        # it aloud. No JSON -> plain confirmation, the orchestrator falls back to intent routing.
        text, action = _split_action_json(reply.text)
        tl.append("reply", {"text": text, "reasoning": reply.reasoning, "to_user": user_text,
                            "since_trigger_ms": int((time.monotonic() - trigger.t) * 1000),
                            "first_token_ms": first_ms, **({"action": action} if action else {})})


def _split_action_json(text: str) -> tuple[str, dict | None]:
    """Split a chat-brain reply into (spoken text, action dict).

    The chat brain appends an action JSON on its own line after the confirmation when the user gave
    a concrete directive. Scan for the first `{`, parse a balanced object; if it looks like an action
    (has an "action" key), return it and strip it from the spoken text. Otherwise return the text as-is.
    """
    i = text.find("{")
    if i < 0:
        return text.strip(), None
    depth = 0
    j = i
    in_str = False
    esc = False
    n = len(text)
    while j < n:
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[i : j + 1]
                    try:
                        obj = json.loads(candidate)
                    except json.JSONDecodeError:
                        break  # not valid JSON; no action in this reply
                    if isinstance(obj, dict) and "action" in obj:
                        spoken = (text[:i] + text[j + 1 :]).strip()
                        return spoken, obj
                    break
        j += 1
    return text.strip(), None


class CoordBrainWorker:
    """协调主脑 (coord brain): the continuous overseer of an active task.

    Active ONLY while a task mode is on (the orchestrator turns it on when the user says e.g. "go play TFT"). Woken by SCREEN / HEARTBEAT triggers - the trigger engine gates those on task mode, so an idle desktop never makes this brain think.

    Every turn it: looks at the LIVE screen (always attaches a fresh frame - it is the overseer); reads the full timeline (what has happened, what the workers did); thinks about the ongoing task and writes a `thought` (with an `advice` when the next move is clear); the orchestrator turns the advice into a worker dispatch (ACTION trigger), so the task keeps moving forward while the chat brains answer the user in parallel.

    It talks to the WORKERS ONLY - it never answers the user directly (that is the chat brains' job). Its in-flight thinking is NEVER cancelled by a user utterance (router's scoped cancel only touches the chat branches) - that is the whole point of having three brains. Low reasoning (the user's rule: 一个低思考主脑只对接工人).
    """

    SYSTEM = (
        "你是 Lively 的协调主脑（coord）——一个正在执行的任务的持续监督者，只对接工人、不直接回答用户。当前任务由用户下达（例如「去玩云顶之弈」），你会不断被屏幕变化和心跳唤醒，每次都要：\n"
        "1) 看当前屏幕画面（已附上），判断任务进行到哪一步；\n"
        "2) 结合共享时间轴（用户指令、已执行的动作与结果、你的历史思考），想清楚下一步；\n"
        "3) 输出一句 JSON：{\"thought\": \"对局面的判断\", \"advice\": \"给工人的下一步指令\"}；没有明确下一步时 advice 留空字符串。\n"
        "规则：\n"
        "- advice 是给工人的具体指令（如「刷新商店找核心牌」「升级人口」「接受对局」）；\n"
        "- 任务已完成或中断时，thought 里说明，advice 留空；\n"
        "- 绝不声称做了某个动作，除非时间轴里有 action_result 事件证实；\n"
        "- 保持冷静、按节奏来，不要急。"
    )

    MAX_TOKENS = 1024          # a thought + advice is short; the long budget belongs to chat
    REASONING = "low"          # low reasoning: it never queues the chat brains; they keep medium
    # dual-slot design: the back end (deep reasoning) compresses at a high trigger ratio - 50%
    # of the 512K context (~256K tokens) - so it keeps a long history for deep thinking.
    HISTORY_TOKEN_BUDGET = 256_000

    def __init__(self, engine: EngineClient, *, session_id: str = "lively-coord",
                 vision=None, on_thought: Callable[[dict, Trigger], None] | None = None) -> None:
        self._engine = engine
        self._session = session_id
        self._vision = vision
        self._on_thought = on_thought

    def __call__(self, trigger: Trigger, tl: Timeline) -> None:
        self._plan(trigger, tl)

    def _plan(self, trigger: Trigger, tl: Timeline) -> None:
        # the coord brain ALWAYS looks at the live screen - it is the overseer; its history is
        # compressed to the back-end trigger ratio (long history for deep reasoning)
        snap = _snapshot(tl, {"screen", "user_speech", "action", "action_result",
                              "thought", "agent_step", "agent_result", "note", "reply"}, n=48,
                         token_budget=self.HISTORY_TOKEN_BUDGET)
        image_b64 = self._vision.image_b64() if self._vision is not None else None
        prompt = (f"Timeline:\n{snap}\n\nTrigger reason: {trigger.reason}\n"
                  "Assess the current task state and decide the next move. "
                  "Output ONE JSON object: {\"thought\": \"...\", \"advice\": \"...\"}.")
        reply = self._engine.chat(
            [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": prompt}],
            session=self._session, max_tokens=self.MAX_TOKENS, temperature=0.3, image_b64=image_b64,
            reasoning_effort=self.REASONING,
        )
        text = reply if isinstance(reply, str) else reply.text
        reasoning = "" if isinstance(reply, str) else getattr(reply, "reasoning", "")
        thought = _parse_json_action(text) or {"thought": text[:200]}
        tl.append("thought", {"text": thought.get("thought", ""), "advice": thought.get("advice", ""),
                              "reasoning": reasoning, "trigger": trigger.reason, "brain": "coord"})
        # hand the thought to the orchestrator: it decides whether the advice warrants waking a worker (an action directive becomes an ACTION trigger).
        if self._on_thought is not None:
            self._on_thought(thought, trigger)


# Backwards-compatible aliases: the old two-brain / two-worker names still resolve so old references keep working.
TaskBrainWorker = CoordBrainWorker
ExecutionWorker = WorkerAgent
AgentWorker = WorkerAgent
BrainWorker = ChatBrainWorker