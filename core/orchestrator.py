"""orchestrator.py - the main loop: perception -> trigger -> router -> brains -> workers -> timeline.

This is the top of Paradigm A. It owns:
  * the Timeline (shared truth)
  * the TriggerEngine (decides when)
  * the Router (dispatches to branches)
  * the three brains + three workers (decide what)

The loop is simple: poll the trigger engine on a timer; when a trigger fires, dispatch it to the router; the router runs the right worker in a thread; the worker reads the timeline, thinks, and writes back. Perception (screen/audio) feeds the trigger engine from other threads; the orchestrator itself never blocks on a model call.

Three-brain design (the user's): the CHAT brains (chat1/chat2) answer the user (USER triggers, rotated per utterance so a long speech split by VAD endpointing lands half on one and half on the other) while the COORD brain keeps thinking about an active task (SCREEN / HEARTBEAT triggers, gated on task mode). A user utterance never cancels the coord brain's thinking - the router's scoped cancel only touches the chat branches. When the user says e.g. "go play TFT", a chat brain's reply is a confirmation and the orchestrator activates task mode; the coord brain then keeps issuing directives to the workers until told to stop.

Three workers (worker1/worker2/worker3): all thinking disabled, all agent-capable. A directive is assigned to the first FREE worker slot (router.free_worker()); a busy slot keeps its directive until it finishes - workers never steal each other's directives.

Usage:
    orch = Orchestrator(engine, executor=..., screen_source=..., speech_source=...)
    orch.start()
    ...
    orch.stop()
"""

from __future__ import annotations

import os
import threading
import time
from typing import Callable

from timeline import Timeline, Event
from trigger import TriggerEngine, Priority, Trigger, CHAT_BRANCHES, WORKER_BRANCHES
from router import Router
from engine import EngineClient, BasaltEngine
from duplex import DuplexCoordinator
from workers import WorkerAgent, ChatBrainWorker, CoordBrainWorker


class Orchestrator:
    """Wires timeline + trigger + router + brains + workers into a running loop."""

    def __init__(
        self,
        engine: EngineClient,
        *,
        executor: Callable[[dict], dict] | None = None,
        timeline: Timeline | None = None,
        poll_interval: float = 0.02,  # 20ms: faster user-trigger pickup (was 50ms)
        screen_diff_threshold: float = 0.25,
        heartbeat_interval: float = 3.0,
        vision=None,  # optional VisionBridge: workers attach the latest screen frame; also used for audio-video frame anchoring (see _frame_anchor)
        video_stream=None,  # optional VideoStream: the screen as a resident H.264 stream; workers attach its recent clip to a live session
        on_tts_delta: Callable[[str], None] | None = None,  # first text token -> TTS
        exec_max_steps: int = 0,  # 0 = WorkerAgent default (10); for tests
        agent_max_steps: int = 0,  # 0 = WorkerAgent default (10); for tests
        fast_loop=None,  # optional FastLoop: real-time / game directives go through the fast loop (local geometry <100ms, semantic planner ~1s) instead of the worker LLM queue
        coord_standby: bool = False,  # when True, coord brain stays registered (6-branch topology unchanged) but is never woken by task triggers and never executes advice — external driver (e.g. DSH lively_act) owns the mouse and basalt KV cache
    ) -> None:
        # NOTE: use `is not None`, not `timeline or Timeline()` - Timeline implements
        # __len__, so an empty Timeline is falsy and would be silently discarded.
        self._tl = timeline if timeline is not None else Timeline()
        self._te = TriggerEngine(
            self._tl,
            screen_diff_threshold=screen_diff_threshold,
            heartbeat_interval=heartbeat_interval,
        )
        self._router = Router(self._tl, engine=engine)
        self._engine = engine
        # 2027-01-02 对话全双工: the single turn state machine shared by trigger/router/chat brains/voice/TTS.
        self._duplex = DuplexCoordinator(self._tl, engine=engine)
        self._duplex.set_on_new_turn(self._dispatch_drained)
        self._router.attach_duplex(self._duplex)
        try:
            _cls = self._make_duplex_classifier()
            if _cls is not None:
                self._duplex.set_classifier(_cls)
        except Exception:
            pass
        self._poll = poll_interval
        self._running = False
        self._thread: threading.Thread | None = None
        # keep the vision bridge for audio-video frame anchoring (_frame_anchor reads its frame history)
        self._vision = vision
        # 2026-12-27: real-time fast-loop channel. Game / desktop-GUI directives go through
        # FastLoop.submit() (local geometry executes in <100ms; semantic instructions wake the
        # planner for ~1s) instead of the worker LLM queue (5-9s per turn + frame-stale drops).
        # The worker path stays for multi-step real work (code / files / commands).
        self._fast_loop = fast_loop
        self._coord_standby = bool(coord_standby)
        # task mode state (the user's "go play TFT" scenario): the coord brain only thinks while a task is active; the chat brains tell the user what's happening.
        self._task_name = ""          # e.g. "云顶之弈" (empty = no task mode)
        self._task_active = False

        # audio-video frame anchoring state (the "把这个移到右边" case): when the user starts speaking we record the frame that was on screen at that moment (id + monotonic ts), so a later user_speech event can carry `frame_anchor` and the model can resolve what "这个" refers to. The voice path stamps the speech START time via note_speech_start(); _frame_anchor() resolves it against the vision bridge's frame history. All under _anchor_lock.
        self._anchor_lock = threading.Lock()
        self._speech_start_ts: float | None = None   # monotonic ts when the user started speaking (None = not speaking)

        # register the three brains + three workers. The chat brains are the front ends: they answer the user (rotated per utterance). The coord brain is the continuous overseer: it keeps thinking about the active task and delegates to the workers. The workers are woken by the brains or the orchestrator when a directive or the coord brain's advice calls for them - never directly by a trigger priority. Each worker owns a task slot; a directive already running on a worker is never stolen.
        self._executor = executor or _noop_executor
        steps = exec_max_steps or agent_max_steps or 0
        for wname in WORKER_BRANCHES:
            w = WorkerAgent(engine, self._executor, vision=vision, max_steps=steps,
                            session_id=f"lively-{wname}", router=self._router,
                            video_stream=video_stream)
            self._router.register(wname, w)
        for cname in CHAT_BRANCHES:
            c = ChatBrainWorker(engine, vision=vision, on_text_delta=on_tts_delta,
                                session_id=f"lively-{cname}", router=self._router,
                                duplex=self._duplex)
            self._router.register(cname, c)
        coord = CoordBrainWorker(engine, vision=vision, on_thought=self._on_thought)
        self._router.register("coord", coord)

    # -- task mode ------------------------------------------------------------

    def set_task_active(self, active: bool, *, name: str = "") -> None:
        """Turn task mode on/off. When on, SCREEN / HEARTBEAT triggers wake the coord brain (the trigger engine gates them); when off, the desktop stays quiet."""
        self._task_active = active
        self._task_name = name if active else ""
        # coord_standby: keep task_state bookkeeping for callers, but keep trigger engine's
        # task gate closed so SCREEN / HEARTBEAT never wake coord onto basalt.
        self._te.set_task_active(False if self._coord_standby else active)
        self._tl.append("task_state", {"active": active, "task": name, "source": "orchestrator",
                                       **({"coord_standby": True} if self._coord_standby else {})})

    def is_task_active(self) -> bool:
        return self._task_active

    @property
    def task_name(self) -> str:
        return self._task_name

    def _on_thought(self, thought: dict, trigger: Trigger) -> None:
        """The coord brain produced a thought. If its advice names an executable action, wake a FREE worker slot with an ACTION trigger so the advice actually gets done.

        This closes the think->act loop: the coord brain is the planner, the worker slots are the doers, and the advice is the handoff. Without this, a "buy the Jinx" thought would sit on the timeline forever.

        Advice for real work (code / files / commands / web) is prefixed "agent: " by the brain's system prompt; unprefixed advice with an action verb goes to a worker slot too (the workers are agent-capable now). The advice text is passed as the trigger's `task` so the worker carries the brain's directive out instead of re-deriving it from a raw user utterance. A busy slot is never stolen: the first free slot takes it.
        """
        advice = str(thought.get("advice") or "").strip()
        if not advice:
            return
        if self._coord_standby:
            # external driver owns mouse & engine; never push coord advice into fast_loop or workers
            return
        # 2026-12-27: coord advice for real-time / game work goes through the fast loop, not the
        # worker LLM queue. The coord brain's advice is a short action directive ("click the blue
        # start button", "buy the Jinx"); the worker path turns it into a 5-9s turn with frame-stale
        # drops. The fast loop executes it in <100ms (local) or ~1s (planner). Multi-step real work
        # ("agent: ..." advice, code/files) stays on the worker path.
        if self._fast_loop is not None and not advice.lower().startswith("agent:"):
            res = self._fast_loop.submit(advice)
            if res.get("ok") and res.get("mode") in ("local", "vlm-async"):
                self._tl.append("note", {
                    "why": f"fastloop(coord): {res.get('mode')} {advice[:80]}",
                    "worker": "fastloop",
                })
                return
        from trigger import Priority, Trigger as _Trigger
        slot = self._router.free_worker()
        if slot is None:
            # all three workers busy: leave the advice on the timeline for a free slot later
            self._tl.append("note", {"why": f"coord advice deferred (workers busy): {advice[:120]}"})
            return
        if advice.lower().startswith("agent:"):
            rest = advice[6:].strip()
            if rest:
                self._router.dispatch(_Trigger(
                    priority=Priority.ACTION, branch=slot,
                    reason=f"coord advised agent: {rest[:80]}", events=[], task=rest))
            return
        # advice is a short directive; only dispatch when it looks like an action directive (contains an action verb). Free-form advice stays as a timeline note for a worker to read on its own turn.
        _ADVICE_VERBS = ("buy", "pick", "roll", "level", "equip", "sell", "accept", "click", "key",
                         # Chinese action verbs the coord brain emits for TFT / desktop work
                         "买", "捡", "刷新", "升级", "卖", "接受", "点击", "按", "键",
                         "打开", "启动", "运行", "关掉", "关闭", "输入", "打字", "整理",
                         "安装", "卸载", "创建", "保存", "导出", "清空", "删除", "移动",
                         "复制", "重命名", "搜索", "播放", "暂停", "静音", "调大", "调小",
                         "切换", "等待", "查看", "截图", "找窗口", "确认", "检查", "验证")
        if not any(k in advice for k in _ADVICE_VERBS):
            return
        self._router.dispatch(_Trigger(
            priority=Priority.ACTION, branch=slot,
            reason=f"coord advised: {advice[:80]}", events=[], task=advice))

    # -- perception feeds (called from capture/ASR threads) ------------------

    def note_screen(self, diff: float, desc: str = "") -> None:
        """Feed a screen frame's diff score. Called by the capture thread."""
        ev = self._tl.append("screen", {"diff": diff, "desc": desc})
        self._te.note_screen(diff, ev)

    # -- audio-video frame anchoring ------------------------------------------

    def note_speech_start(self) -> None:
        """Record that the user STARTED speaking (called by the voice path at VAD onset).

        The frame on screen at this moment is what "这个" in a later utterance refers to; _frame_anchor() resolves it when the user_speech event is appended. Without this stamp there is no anchor (typed text / bridge delegates have no speech onset)."""
        with self._anchor_lock:
            self._speech_start_ts = time.monotonic()

    def note_speech_end(self) -> None:
        """Clear the speech-onset stamp (called after a voice segment has been dispatched, so the next burst re-stamps its own onset)."""
        with self._anchor_lock:
            self._speech_start_ts = None

    def _frame_anchor(self) -> dict | None:
        """Resolve the frame that was on screen when the user started speaking.

        Returns {"frame_id": int, "frame_ts": float} for the frame closest to the recorded speech-start time (within 1s), or None when there is no speech-start stamp / no vision bridge / no frame history. The vision bridge keeps a small frame history (frame_history) so the anchor can resolve even when the latest frame has already moved on."""
        with self._anchor_lock:
            start_ts = self._speech_start_ts
        if start_ts is None or self._vision is None:
            return None
        hist_fn = getattr(self._vision, "frame_history", None)
        if not callable(hist_fn):
            return None
        try:
            hist = hist_fn(1.0)  # frames within the last 1s (monotonic ts)
        except Exception:
            return None
        if not hist:
            return None
        best_ts = min(hist, key=lambda t: abs(t - start_ts))  # frame ts closest to speech start
        if abs(best_ts - start_ts) > 1.0:
            return None  # no frame near the speech start: no anchor rather than a wrong one
        return {"frame_id": int(best_ts * 1000), "frame_ts": round(best_ts, 4)}

    def note_speech(self, speaking: bool, text: str = "") -> None:
        """Feed user speech state. Called by the ASR thread."""
        ev = None
        if text:
            data = {"text": text, "source": "voice"}
            anchor = self._frame_anchor()
            if anchor:
                data["frame_anchor"] = anchor
            ev = self._tl.append("user_speech", data)
        self._te.note_speech(speaking, ev)

    def note_text(self, text: str, *, source: str = "console", branch: str = "") -> None:
        """A typed command or ASR transcript. Same highest-priority USER path as speech, so a correction interrupts whatever the workers are doing.

        When `branch` is given (the DSH bridge's lively_delegate path), the text is a directive for a worker slot: it goes straight to a FREE worker slot as an ACTION trigger instead of through the chat brains, so the bridge's delegate returns fast and the worker starts immediately. Without a branch the text is a user utterance and a chat brain answers it (rotated per utterance)."""
        text = (text or "").strip()
        if not text:
            return
        if branch in ("worker1", "worker2", "worker3"):
            _dispatch_direct(self, branch, text)
            return
        data = {"text": text, "source": source}
        anchor = self._frame_anchor()
        if anchor:
            data["frame_anchor"] = anchor
        ev = self._tl.append("user_speech", data)
        # 2027-01-02 duplex: typed text goes through the same turn state machine. Idle -> "none" (fresh
        # turn, legacy rotation/cancel); an active turn -> typed sentence interrupts (scoped cancel, the
        # legacy behaviour), a typed continuation ("还有…") steers into the running live reply.
        disp = self._duplex.note_utterance(text, kind="final", src="text", event=ev)
        try:
            self._tl.append("note", {"why": f"duplex: {disp} <- (text) {text[:60]}", "disposition": disp})
        except Exception:
            pass
        if disp in ("none", "interrupt"):
            self._te.note_speech(True, ev, immediate=True, disposition=disp)
        # typed text is already a complete utterance; end the speech state after the dialogue trigger is consumed (mark_consumed clears it)

    def note_voice(self, text: str) -> None:
        """A voice segment from the mic (streamed into the dialogue brains).

        The user's rule for voice chat: each VAD segment is fed to the orchestrator's voice path as it arrives, and the loop rotates between chat1/chat2 per segment - so a long utterance split by endpointing lands half on one brain and half on the other, instead of being dropped when a new segment cancels the previous one.

        2027-01-02 对话全双工: the transcript is classified by the DuplexCoordinator first:
          steer -> injected into the running reply (same reply_id, no new turn);
          interrupt -> live generation + playback cancelled now, spoken segments kept, fresh turn;
          queue -> pending until the active turn ends (never lost);
          backchannel -> ignored (resumes playback if a barge had paused it);
          none -> the utterance starts a fresh turn through the trigger engine (no_cancel: a voice
                  segment never cancels anything by itself; interrupt handles cancelling explicitly).

        The event carries `frame_anchor` (the frame on screen when the user started speaking) so the model can resolve deictic references like "把这个移到右边"."""
        text = (text or "").strip()
        if not text:
            return
        data = {"text": text, "source": "voice"}
        anchor = self._frame_anchor()
        if anchor:
            data["frame_anchor"] = anchor
        ev = self._tl.append("user_speech", data)
        disp = self._duplex.note_utterance(text, kind="final", src="voice", event=ev)
        try:
            self._tl.append("note", {"why": f"duplex: {disp} <- (voice) {text[:60]}", "disposition": disp})
        except Exception:
            pass
        if disp in ("none", "interrupt"):
            self._te.note_speech(True, ev, immediate=True, no_cancel=True, disposition=disp)

    def note_voice_partial(self, text: str) -> str:
        """Streaming ASR partial (语音层 on_partial): only updates partial_buf + timeline user_speech_partial;
        never classified, never moves the turn state."""
        return self._duplex.note_utterance((text or "").strip(), kind="partial", src="voice")

    def _dispatch_drained(self, item: dict) -> None:
        """A queued utterance left duplex.pending: start it as a fresh turn (same path as a new voice utterance)."""
        text = str((item or {}).get("text", "") or "").strip()
        if not text:
            return
        data = {"text": text, "source": str((item or {}).get("src") or "voice")}
        anchor = self._frame_anchor()
        if anchor:
            data["frame_anchor"] = anchor
        ev = self._tl.append("user_speech", data)
        self._te.note_speech(True, ev, immediate=True, no_cancel=True, disposition="none")

    def _make_duplex_classifier(self):
        """Optional fast classifier for the uncertain cases (active turn, no rule matched): one tiny
        request to the 4B engine on :8081, 1.5s timeout, any failure -> None -> the coordinator falls
        back to queue. Disabled for MockEngine / with LIVELY_DUPLEX_LLM=0."""
        if os.environ.get("LIVELY_DUPLEX_LLM", "1") == "0":
            return None
        if not isinstance(self._engine, BasaltEngine):
            return None
        url = os.environ.get("LIVELY_DUPLEX_CLASSIFY_URL", "http://127.0.0.1:8081")
        try:
            cls_engine = BasaltEngine(url, timeout=1.5)
        except Exception:
            return None
        sys_prompt = ("你是语音对话的“插话分类器”。助手正在生成或播报回复时，用户说了一句话。"
                      "只输出一个英文词：steer（对当前回答的补充信息）/ interrupt（打断、纠正或换话题）/ "
                      "queue（另一句独立的话，等当前回答完再处理）。")

        def classify(text: str, ctx: dict):
            try:
                rep = cls_engine.chat(
                    [{"role": "system", "content": sys_prompt},
                     {"role": "user", "content": f"当前状态：{ctx.get('phase', 'thinking')}。用户说：{text}\n分类："}],
                    session="lively-duplex-cls", max_tokens=4, temperature=0.0,
                    enable_thinking=False)
                out = (getattr(rep, "text", "") or "").strip().lower()
                for k in ("steer", "interrupt", "queue"):
                    if k in out:
                        return k
            except Exception:
                return None
            return None

        return classify

    def set_tts(self, tts) -> None:
        """Attach the TTS player to the duplex layer: barge/interrupt stop playback NOW
        (tts.cancel_current), a resumed playback after backchannel/steer re-speaks segments (tts.say),
        and tts reports on_spoken(reply_id, idx) when a segment actually starts playing."""
        if tts is None or self._duplex is None:
            return
        if hasattr(tts, "set_on_spoken"):
            try:
                tts.set_on_spoken(
                    lambda meta: self._duplex.on_spoken(str(meta.get("reply_id", "")), int(meta.get("idx", 0))))
            except Exception:
                pass
        try:
            self._duplex.set_tts(
                tts.cancel_current,
                lambda text, rid, idx: tts.say(text, reply_id=rid, idx=idx))
        except Exception:
            pass

    @property
    def duplex(self) -> DuplexCoordinator:
        return self._duplex

    def note_action_result(self, ok: bool, why: str = "", action: str = "") -> None:
        """Feed an action result. Called by the executor after dispatch."""
        ev = self._tl.append("action_result", {"ok": ok, "why": why, "action": action})
        self._te.note_action_result(ev)

    # -- the loop -------------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _dispatch_user_action(self, trigger: Trigger) -> None:
        """A user directive must also wake a worker slot, not only a chat brain.

        Router's USER preemption (and its scoped cancel of the chat branches) has already finished by the time this runs, so the worker turns will not be cancelled by the same trigger. ACTION priority does not set _cancel, so the chat brain and the worker branches run concurrently and the user gets a reply at the same time the computer is working.

        Branch selection by directive kind:
          * TASK intent (去玩云顶 / 开始盯 / 停止…) -> task mode: activate/deactivate the coord brain; the coord brain takes over the ongoing work from here on;
          * real-work intent (write code, run a command, edit a file...) -> a free worker slot;
          * desktop-GUI intent (open a program, click, type...) -> a free worker slot;
          * TFT-driver intent (云顶驱动/tft driver) -> a free worker slot with the dedicated start_tft_driver op (the driver is a Python script, not an exe); this wins over agent so a driver directive never gets routed to code work;
          * both -> one worker slot only (the workers are agent-capable now; waking two would duplicate work and burn model time).
        Pure Q&A / chit-chat (no intent) skips both: the chat brain answers it, and waking a worker for a question would only burn model time.

        Merged-action path: when the chat brain's reply already carries an action JSON (the chat brain
        decided the action itself), dispatch that action to a free worker slot directly - the worker
        executes it without re-deriving the decision from the raw utterance. This saves the worker's
        decision prefill (~1-2s) and keeps the confirmation and the action consistent. The chat brain's
        reply lands asynchronously, so this waits briefly for it; on timeout (or no action JSON) it falls
        back to the intent-routing path below.
        """
        ev = next((e for e in trigger.events if e.kind == "user_speech"), None)
        if ev is None:
            ev = self._tl.last("user_speech")
        if ev is None:
            return

        text = str(ev.data.get("text", "") or "")

        # 2026-12-27: real-time directives go through the fast loop FIRST, before the merged-action
        # path. A desktop-GUI directive (open/click/key/type/...) answered by the worker path takes
        # 5-9s (44k-token context + video stream + frame-stale drops); the fast loop executes local
        # geometry commands in <100ms and semantic ones via the planner in ~1s. Real-work intents
        # (write code / files / commands) and task intents stay on their original paths.
        if (self._fast_loop is not None
                and not _has_task_intent(text) and not _has_stop_task_intent(text)
                and not _has_agent_intent(text)
                and (_has_execution_intent(text) or _has_tft_driver_intent(text))):
            res = self._fast_loop.submit(text)
            if res.get("ok"):
                self._tl.append("note", {
                    "why": f"fastloop: {res.get('mode')} {text[:80]} -> {res.get('cmd_to_action_ms', res.get('note', ''))}",
                    "worker": "fastloop",
                })
                return
            # fast loop unavailable: fall through to the merged-action / worker paths below

        # merged-action path: wait briefly for the chat brain's reply, then use its action JSON if present.
        action = self._wait_chat_action(trigger, timeout=6.0)
        if action:
            self._dispatch_action_to_worker(action, ev, trigger)
            return

        # 1. task mode takes precedence: "去玩云顶" is a NEW TASK, not a one-off directive
        if _has_task_intent(text):
            self._handle_task_intent(text)
            return
        if _has_stop_task_intent(text):
            self.set_task_active(False)
            return
        want_agent = _has_agent_intent(text) and not _has_tft_driver_intent(text)
        want_exec = (_has_execution_intent(text) or _has_tft_driver_intent(text)) and not want_agent
        if not want_exec and not want_agent:
            return
        from trigger import Priority, Trigger as _Trigger
        slot = self._router.free_worker()
        if slot is None:
            self._tl.append("note", {"why": f"user directive deferred (workers busy): {text[:120]}"})
            return
        reason = f"user directive (agent): {text[:120]}" if want_agent else f"user directive: {text[:120]}"
        self._router.dispatch(_Trigger(
            priority=Priority.ACTION, branch=slot, reason=reason, events=[ev]))

    def _wait_chat_action(self, trigger: Trigger, *, timeout: float = 6.0) -> dict | None:
        """Wait for the chat brain's reply to this utterance and return its action JSON, or None.

        The chat brain runs asynchronously after dispatch, so its reply may not be on the timeline yet.
        Poll for a reply whose to_user matches this utterance; return its data["action"] when present.
        On timeout return None (the caller falls back to intent routing).
        """
        ev = next((e for e in trigger.events if e.kind == "user_speech"), None)
        if ev is None:
            ev = self._tl.last("user_speech")
        if ev is None:
            return None
        user_text = str(ev.data.get("text", "") or "")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for e in self._tl.all():
                if e.kind != "reply":
                    continue
                if str(e.data.get("to_user", "")) != user_text:
                    continue
                action = e.data.get("action")
                if isinstance(action, dict) and action.get("action"):
                    return action
                # a reply without an action JSON: this utterance was pure Q&A / chit-chat, no worker needed
                return None
            time.sleep(0.02)
        return None

    def _dispatch_action_to_worker(self, action: dict, ev: Event, trigger: Trigger) -> None:
        """Dispatch a chat-brain-decided action to a free worker slot (the merged-action path).

        The worker carries the action verbatim (trigger.task = the action JSON) so it executes without
        re-deriving the decision. A busy slot is never stolen: the first free slot takes it; when all
        three are busy the action is left on the timeline as a note for a free slot later.
        """
        from trigger import Priority, Trigger as _Trigger
        import json as _json
        slot = self._router.free_worker()
        if slot is None:
            self._tl.append("note", {"why": f"chat-brain action deferred (workers busy): {_json.dumps(action, ensure_ascii=False)[:120]}"})
            return
        task = _json.dumps(action, ensure_ascii=False)
        self._router.dispatch(_Trigger(
            priority=Priority.ACTION, branch=slot,
            reason=f"chat-brain action: {str(action.get('action', ''))[:60]}", events=[ev], task=task))

    def _handle_task_intent(self, text: str) -> None:
        """A user utterance starts a task (e.g. "去玩云顶"). Activate task mode: the coord brain wakes on the next SCREEN / HEARTBEAT trigger and starts overseeing. If the coord brain is already busy thinking, let it finish - its next turn sees the new task on the timeline (the user_speech event is already there)."""
        name = _task_name_from(text) or "任务"
        already = self._task_active and self._task_name == name
        self.set_task_active(True, name=name)
        if not already:
            self._tl.append("note", {"why": f"task mode activated: {name}"})
        # the coord brain's first turn happens on the next trigger; no need to wake it here (the screen is likely still changing, SCREEN will fire soon)

    def _exec_action(self, action: dict) -> dict:
        """Run one action through the executor and unwrap the result.

        The executor may be a QueuedExecutor (returns a Future resolved on its background thread) or a
        plain callable (returns the dict directly). 2026-12-27: fastpath used to treat the QueuedExecutor
        Future as a dict (`res.get(...)` -> AttributeError), which killed the whole orchestrator loop
        thread and made the assistant deaf to every later directive. Always unwrap futures here.
        """
        res = self._executor(action)
        if hasattr(res, "result"):
            try:
                res = res.result(timeout=30)
            except Exception as e:
                res = {"ok": False, "why": f"executor error: {e}"}
        if not isinstance(res, dict):
            res = {"ok": False, "why": f"executor returned {type(res).__name__}"}
        return res

    def _try_fastpath(self, trigger: Trigger) -> bool:
        """Handle common commands by rule, with zero model calls.

        Returns True when handled: the timeline gets action / action_result / reply immediately, so the action executes within milliseconds of the text arriving.
        """
        ev = next((e for e in trigger.events if e.kind == "user_speech"), None)
        if ev is None:
            return False
        text = str(ev.data.get("text", "") or "")
        try:
            import fastpath
            plan = fastpath.match(text)
        except Exception:
            plan = None
        if not plan:
            return False
        t0 = time.monotonic()
        if plan["kind"] == "reply":
            self._tl.append("reply", {"text": plan["text"], "reasoning": "", "to_user": text, "fastpath": True, "since_trigger_ms": int((t0 - trigger.t) * 1000), "first_token_ms": int((t0 - trigger.t) * 1000)})
            return True
        if plan["kind"] == "multi":
            # multi-directive: execute each sub-plan in order, collect replies, one combined reply
            replies = []
            for sub in plan.get("plans", []):
                if sub["kind"] == "reply":
                    replies.append(sub["text"])
                    continue
                action = {"action": sub["action"], "args": sub.get("args", {}), "why": sub.get("why", "")}
                self._tl.append("action", {"do": action["action"], "args": action["args"], "why": action["why"], "fastpath": True, "model_ms": int((time.monotonic() - t0) * 1000)})
                res = self._exec_action(action)
                t1 = time.monotonic()
                self._tl.append("action_result", {"ok": res.get("ok", False), "why": res.get("why", ""), "action": action["action"], "fastpath": True, "since_trigger_ms": int((t1 - t0) * 1000), "model_ms": 0, "exec_ms": int((t1 - t0) * 1000)})
                if res.get("ok"):
                    replies.append(sub.get("reply") or res.get("why", "好了"))
                else:
                    replies.append(f"{sub['args'].get('app', '')}没打开：{res.get('why', '')}")
            self._tl.append("reply", {"text": "，".join(replies) + "。", "reasoning": "", "to_user": text, "fastpath": True, "since_trigger_ms": int((time.monotonic() - t0) * 1000), "first_token_ms": int((time.monotonic() - t0) * 1000)})
            return True
        if plan["kind"] == "action":
            action = {"action": plan["action"], "args": plan.get("args", {}), "why": plan.get("why", "")}
            self._tl.append("action", {"do": action["action"], "args": action["args"], "why": action["why"], "fastpath": True, "model_ms": int((t0 - trigger.t) * 1000)})
            res = self._exec_action(action)
            t1 = time.monotonic()
            self._tl.append("action_result", {"ok": res.get("ok", False), "why": res.get("why", ""), "action": action["action"], "fastpath": True, "since_trigger_ms": int((t1 - trigger.t) * 1000), "model_ms": 0, "exec_ms": int((t1 - t0) * 1000)})
            # honest reply: only claim success when the launch actually succeeded
            if res.get("ok"):
                reply_text = plan.get("reply") or res.get("why", "好了")
            else:
                reply_text = f"{plan['args'].get('app', '')}没打开：{res.get('why', '')}"
            self._tl.append("reply", {"text": reply_text, "reasoning": "", "to_user": text, "fastpath": True, "since_trigger_ms": int((t1 - trigger.t) * 1000), "first_token_ms": int((t1 - trigger.t) * 1000)})
            return True
        return False

    def _loop(self) -> None:
        while self._running:
            try:
                # 2027-01-02 duplex: when no turn is active, dispatch the next queued utterance
                try:
                    self._duplex.tick()
                except Exception:
                    pass
                trigger = self._te.poll()
                if trigger is not None:
                    if trigger.priority == Priority.USER and self._try_fastpath(trigger):
                        self._te.mark_consumed(trigger)
                        time.sleep(self._poll)
                        continue
                    if trigger.priority == Priority.USER:
                        # rotate the two chat brains per utterance: a long speech split by VAD endpointing lands half on one brain and half on the other (the user's rule). A busy brain is skipped so the utterance is never dropped.
                        target = self._router.next_chat()
                        trigger.branch = target
                        self._router.mark_chat_used(target)
                    self._router.dispatch(trigger)
                    self._te.mark_consumed(trigger)
                    if trigger.priority == Priority.USER:
                        self._dispatch_user_action(trigger)
            except Exception:
                # 2026-12-27: a single bad trigger (e.g. fastpath executor future misuse) must never
                # kill the loop thread — the whole assistant would go deaf to every later directive.
                pass
            time.sleep(self._poll)

    # -- accessors -------------------------------------------------------------

    def set_tts_callback(self, cb: Callable[[str], None] | None) -> None:
        """Attach/detach the TTS writer after construction (main.py builds TTS later). Only the CHAT brains speak to the user; the coord brain's thoughts stay on the timeline (the user hears the chat brains, not the overseer's monologue)."""
        for cname in CHAT_BRANCHES:
            b = self._router._branches.get(cname)
            if b is not None:
                b.worker._on_text_delta = cb

    @property
    def timeline(self) -> Timeline:
        return self._tl

    @property
    def router(self) -> Router:
        return self._router


def _dispatch_direct(orch: "Orchestrator", branch: str, task: str) -> None:
    """Wake a worker slot directly with an explicit task (the DSH bridge path).

    The DSH brain calls lively_delegate(branch, task); the bridge posts it here so the worker gets the directive verbatim instead of re-deriving it from a raw utterance. The task is written to the timeline as a user_speech event (source="bridge") so the worker's turn sees it, then an ACTION trigger carries it to the slot. ACTION does not cancel anything, so the chat brains and any busy worker keep running in parallel. A busy slot is never stolen: the first free slot takes it.
    """
    from trigger import Priority, Trigger as _Trigger
    # An explicitly requested slot wins when it is free; only fall back to the first free slot
    # when the requested one is busy (never steal a running slot).
    slot = branch if (branch in ("worker1", "worker2", "worker3") and not orch._router.is_busy(branch)) else (orch._router.free_worker() or branch)
    ev = orch._tl.append("user_speech", {"text": task, "source": "bridge"})
    orch._router.dispatch(_Trigger(
        priority=Priority.ACTION, branch=slot,
        reason=f"bridge delegate: {task[:80]}", events=[ev], task=task))


def _noop_executor(action: dict) -> dict:
    """Default executor: does nothing, always succeeds. For tests / dry runs."""
    return {"ok": True, "why": "noop"}


# Directive markers that make a user utterance worth waking a worker for. Pure questions ("现在几点了", "你能做什么") fall through to the dialogue branch only.
_EXEC_INTENT = ("打开", "启动", "运行", "执行", "点击", "点一下", "按下", "按键", "输入", "打字", "找到", "查找", "打开程序", "帮我", "关掉", "关闭", "截个屏", "截图", "看屏幕", "买", "捡", "刷新", "升级", "卖", "接受", "整理", "安装", "卸载", "创建", "新建", "保存", "导出", "清空", "删除", "移动", "复制", "重命名", "搜索", "打开网页", "播放", "暂停", "静音", "调大", "调小", "切换", "任务管理器", "浏览器", "记事本", "计算器", "画图", "文件", "文件夹", "桌面")

# Directive markers that make a user utterance a NEW TASK (the coord brain takes over): the user asks the system to start/continue an ongoing activity ("go play TFT"), not a one-off action. Kept tight on purpose - over-triggering task mode would make the coord brain think forever on an idle desktop.
_TASK_INTENT = ("去玩", "去打", "开始玩", "开始打", "开始盯", "盯着", "继续玩", "继续打", "去云顶", "打云顶", "玩云顶", "云顶之弈", "tft", "TFT", "开始任务", "启动任务", "开始工作", "干活吧", "开始干活")

# Markers that STOP the current task (the coord brain stands down).
_STOP_TASK_INTENT = ("停止盯", "别盯了", "停一下", "暂停任务", "结束任务", "停止任务", "不用盯了", "先停", "停下", "别打了", "别玩了")


def _has_task_intent(text: str) -> bool:
    """True when the utterance starts a new task the coord brain should oversee."""
    t = (text or "").strip().lower()
    if not t:
        return False
    return any(k.lower() in t for k in _TASK_INTENT)


def _has_stop_task_intent(text: str) -> bool:
    """True when the utterance stops the current task."""
    t = (text or "").strip().lower()
    if not t:
        return False
    return any(k.lower() in t for k in _STOP_TASK_INTENT)


def _task_name_from(text: str) -> str:
    """Extract a short task name from the utterance (e.g. "云顶之弈" from "去玩云顶之弈")."""
    t = (text or "").strip()
    for k in ("云顶之弈", "云顶", "tft", "TFT"):
        if k in t:
            return "云顶之弈" if k in ("云顶之弈", "云顶") else "TFT"
    return ""


# The TFT vision driver is a Python script (START_DRIVER.cmd), not an exe, so the model's `launch` action cannot start it. These markers route a driver directive to a worker slot, whose action table has the dedicated `start_tft_driver` op. Without them a bare phrase like 「运行云顶驱动」 would not wake a worker at all.
_TFT_DRIVER_MARKERS = ("云顶驱动", "云顶之弈驱动", "tft驱动", "tft driver")


def _has_tft_driver_intent(text: str) -> bool:
    """True when the utterance asks to start/stop the TFT vision driver."""
    t = (text or "").strip().lower()
    return any(k in t for k in _TFT_DRIVER_MARKERS)


def _has_execution_intent(text: str) -> bool:
    """True when the utterance asks the computer to DO something (not just answer)."""
    t = (text or "").strip()
    if not t:
        return False
    return any(k in t for k in _EXEC_INTENT)


# Directive markers that make a user utterance worth waking a worker for real work (code / files / commands / web), not desktop-GUI manipulation. Kept specific on purpose: generic words like "帮我"/"文件" also appear in GUI directives, and over-triggering wastes model time.
_AGENT_INTENT = ("写代码", "写一个", "写个", "写一", "编写", "代码", "脚本", "函数", "python脚本", "python 脚本", "powershell", "cmd", "命令行", "终端", "跑一下", "运行一下", "运行脚本", "执行脚本", "编译", "构建", "打包", "改代码", "修bug", "修复", "调试", "重构", "优化代码", "报错", "保存到", "写入", "导出成", "写一份", "整理成", "查资料", "上网查", "百度一下", "google", "维基百科", "wikipedia", "搜索文件", "搜一下文件", "查一下文件", "爬取", "抓取", "下载", "api", "接口")


def _has_agent_intent(text: str) -> bool:
    """True when the utterance asks for real work a worker should do."""
    t = (text or "").strip().lower()
    if not t:
        return False
    return any(k.lower() in t for k in _AGENT_INTENT)