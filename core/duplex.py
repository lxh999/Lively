"""duplex.py - 对话全双工：任意时刻的话进入同一个回合状态机 (2027-01-02).

三层全双工里的「对话层」核心。一个 TurnState 代表"正在进行的一回合"：
  thinking (脑在生成) -> speaking (按句播报) -> idle (终态)。
所有入口语音/文字都经过 DuplexCoordinator.note_utterance 判成四种处置之一：

  steer        当前回合的补充信息（"还有…/顺便…"） -> 写入当前回合 inbox，worker 在切片边界取出并
               live_post_frame 注入正在生成的 live 会话（改条件，不重跑，reply_id 不变）
  interrupt    命令式打断（"停/别说了/等一下/不对/错了…"）或播报中换话题 -> 立刻 cancel_live +
               tts.cancel_current，保留已播段（spoken），记 duplex_interrupt，新话作为新回合立即派发
  queue        当前回合一言未尽时的另一句独立话 -> 进 pending，当前回合终态后自动派发（不丢）
  backchannel  纯语气词/应答（嗯/哦/好/对/行…）-> 不打断、不唤醒；若此前 on_barge 停了播报则续播
  none         当前空闲（或 partial）-> 不改变状态；由编排器开新回合

规则优先（纯语气词/命令式/补充标记命中就不调模型）；拿不准且配置了 4B 分类器才调一次，
超时/异常回落 queue。partial 只更新 partial_buf + timeline user_speech_partial，绝不分类/迁移状态。

Timeline 事件（新增）:
  reply_segment{reply_id, idx, text, final}
  duplex_state{phase, turn_id, reply_id, pending}
  duplex_steer{reply_id, text}
  duplex_queue{text, pending}
  duplex_interrupt{reply_id, branch, at_seg, spoken, spoken_text}
  duplex_barge{t, reply_id, at_seg}
  duplex_resume{reply_id, from_idx, n}
  user_speech_partial{text, src}
  reply{..., reply_id, aborted, spoken_segments, spoken_text?, fallback?}  (保留旧字段兼容 _watch_replies)

This module owns only the state machine + timeline records. The side effects are injected:
  engine        live cancel (cancel_live)
  tts_cancel    stop playback NOW (tts.cancel_current)
  speaker       re-speak a segment after a barge was resolved as backchannel/steer (tts.say)
  on_new_turn   dispatch a drained pending utterance as a fresh turn (orchestrator)
  classifier    optional 4B fast classifier callable(text, ctx) -> "steer"|"interrupt"|"queue"|None
"""

from __future__ import annotations

import collections
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

DISPOSITIONS = ("steer", "interrupt", "queue", "backchannel", "none")

# --------------------------------------------------------------------------- rules

_PUNCT = set(" \t\r\n，,。.！!？?、；;：:~～…—-\"'“”‘’()（）[]【】<>《》")


def _norm(text: str) -> str:
    return "".join(ch for ch in (text or "").strip() if ch not in _PUNCT)


# 纯语气词/应答（整句只由这些字组成且很短，或整词命中）——它们不是新指令，只是"我在听/嗯"。
_BACKCHANNEL_WORDS = {
    "ok", "okay", "ok啦", "嗯哼", "嗯呐", "可以", "好的", "好吧", "好滴", "好嘞", "行吧", "行嘞",
    "对的", "是的", "是啊", "对呀", "好呀", "好啊", "没问题", "收到", "明白", "知道了", "了解",
    "哈哈", "嘿嘿", "呵呵", "嗯嗯", "好好", "对对", "行行", "是是", "好哒", "嗯好", "好，行",
}
_BACKCHANNEL_CHARS = set("嗯哦噢啊呃诶唉好对是行哈嘿呀呐喽咯啦的")

# 命令式打断：句首/句中出现即视为"停下/纠正/换题"
_INTERRUPT_PREFIXES = ("停", "别", "改", "不要", "不用", "不对", "不是", "错", "换", "重来",
                       "打断", "等一下", "等会", "等等", "算了", "先停", "先别", "慢着")
_INTERRUPT_STOP_NOUNS = ("停车", "停靠", "停泊")
_INTERRUPT_PHRASES = ("别说了", "别讲了", "别吵", "闭嘴", "安静点", "安静", "等一下", "等等",
                      "等会儿", "不对", "不是这个", "不是这样", "错了", "算了", "打断", "重来",
                      "换一个", "换个话题", "换个", "先停", "停下来", "停一下", "停一停", "慢着",
                      "你听我说", "听我说", "别说下去")

# 补充/追加信息：继续说同一件事
_CONTINUATION_PREFIXES = ("还有", "顺便", "加上", "再加", "然后", "另外", "而且", "并且", "以及",
                          "接着", "再", "对了", "补充", "并且把", "另外把")

# 看起来是提问/换题（thinking 阶段短句不当作 steer 的关键词）
_QUESTION_WORDS = ("吗", "呢", "什么", "怎么", "为什么", "几", "哪", "谁", "多少", "是不是",
                   "能不能", "可不可以", "?")


def is_backchannel(text: str) -> bool:
    n = _norm(text).lower()
    if not n:
        return False
    if n in _BACKCHANNEL_WORDS:
        return True
    return len(n) <= 6 and all(ch in _BACKCHANNEL_CHARS for ch in n)


def is_interrupt_command(text: str) -> bool:
    n = _norm(text)
    if not n:
        return False
    if n.startswith("停") and n.startswith(_INTERRUPT_STOP_NOUNS):
        return any(p in n for p in _INTERRUPT_PHRASES)       # "停车场在哪" is not a stop command
    if n.startswith(_INTERRUPT_PREFIXES):
        return True
    return any(p in n for p in _INTERRUPT_PHRASES)


def is_continuation(text: str) -> bool:
    n = _norm(text)
    return bool(n) and n.startswith(_CONTINUATION_PREFIXES)


def classify_rules(text: str, *, active: bool, phase: str = "idle", src: str = "voice") -> str | None:
    """Rule-first four-way classification. Returns a disposition, or None when uncertain
    (caller may ask the fast classifier, default queue).

    Rules:
      * empty -> none
      * pure filler/ack -> backchannel (never wakes, never interrupts; resumes a barged playback)
      * idle -> none (a fresh turn)
      * typed text while a turn is active: continuation -> steer, anything else -> interrupt
        (keeps the legacy typed-text semantics: a typed sentence preempts the in-flight answer)
      * active turn:
          interrupt command -> interrupt
          continuation marker -> steer
          phase speaking and not a continuation -> interrupt (talking over = new topic)
          phase thinking and short non-question follow-up -> steer
          otherwise uncertain -> None (default queue)
    """
    raw = (text or "").strip()
    if not raw:
        return "none"
    if is_backchannel(raw):
        return "backchannel"
    if not active:
        return "none"
    if src == "text":
        if is_continuation(raw) and not is_interrupt_command(raw):
            return "steer"
        return "interrupt"
    if is_interrupt_command(raw):
        return "interrupt"
    if is_continuation(raw):
        return "steer"
    n = _norm(raw)
    if phase == "speaking":
        return "interrupt" if len(n) >= 4 else None
    if phase == "thinking":
        if len(n) <= 10 and not any(k in n for k in _QUESTION_WORDS):
            return "steer"
        return None
    return None


# --------------------------------------------------------------------------- turn state


@dataclass
class TurnState:
    """One duplex turn (a single reply / brain run)."""

    id: int
    branch: str = ""
    reply_id: str = ""
    phase: str = "thinking"          # thinking | speaking | idle
    segments: list = field(default_factory=list)      # [{"idx","text","final","spoken"}]
    handles: list = field(default_factory=list)       # LiveHandle(s) attached to this turn
    inbox: "queue.Queue" = field(default_factory=queue.Queue)   # steer texts for the worker
    pending: collections.deque = field(default_factory=collections.deque)  # shared with coordinator
    created_at: float = 0.0
    t_first: float = 0.0
    t_last: float = 0.0
    user_text: str = ""
    aborted: bool = False
    interrupted: bool = False
    barged: bool = False
    barge_t: float = 0.0
    barge_at_seg: int = 0
    finalized: bool = False
    _by_idx: dict = field(default_factory=dict, repr=False)

    def seg(self, idx: int) -> dict | None:
        return self._by_idx.get(idx)


# --------------------------------------------------------------------------- coordinator


class DuplexCoordinator:
    """The single turn state machine shared by orchestrator / router / chat worker / voice / tts."""

    MAX_TURNS = 32          # finished turns kept for late on_spoken / on_segment lookups

    def __init__(self, timeline=None, *, engine=None,
                 classifier: Callable[[str, dict], str | None] | None = None) -> None:
        self._tl = timeline
        self._engine = engine
        self._classifier = classifier
        self._lock = threading.RLock()
        self._id = 0
        self._turns: "collections.OrderedDict[str, TurnState]" = collections.OrderedDict()
        self._turn: TurnState | None = None
        self._pending: collections.deque = collections.deque()
        self._draining_until = 0.0     # guard: a drained utterance is on its way to a worker (no double drain)
        self.partial_buf = ""
        self._tts_cancel: Callable[[], None] | None = None
        self._speaker: Callable[[str, str, int], None] | None = None
        self._on_new_turn: Callable[[dict], None] | None = None
        self.last_barge_t = 0.0
        self._barge: dict | None = None
        self.stats = {"utterances": 0, "steer": 0, "interrupt": 0, "queue": 0, "backchannel": 0,
                      "none": 0, "barge": 0, "segments": 0, "llm_calls": 0, "drained": 0}

    # -- wiring (side effects injected) ---------------------------------------

    def set_engine(self, engine) -> None:
        self._engine = engine

    def set_tts(self, cancel_fn: Callable[[], None] | None = None,
                speak_fn: Callable[[str, str, int], None] | None = None) -> None:
        self._tts_cancel = cancel_fn
        self._speaker = speak_fn

    def set_classifier(self, fn: Callable[[str, dict], str | None] | None) -> None:
        self._classifier = fn

    def set_on_new_turn(self, fn: Callable[[dict], None] | None) -> None:
        self._on_new_turn = fn

    def _cancel_tts(self) -> None:
        fn = self._tts_cancel
        if fn is not None:
            try:
                fn()
            except Exception:
                pass

    # -- queries ----------------------------------------------------------------

    def current_turn(self) -> TurnState | None:
        with self._lock:
            return self._turn

    def turn_active(self) -> bool:
        with self._lock:
            t = self._turn
            return t is not None and not t.finalized and t.phase in ("thinking", "speaking")

    def is_interrupted(self, reply_id: str) -> bool:
        with self._lock:
            t = self._turns.get(reply_id)
            return bool(t is not None and (t.interrupted or t.aborted))

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    # -- timeline helpers ---------------------------------------------------------

    def _emit_state(self, phase: str, turn: TurnState | None = None) -> None:
        if self._tl is None:
            return
        with self._lock:
            t = turn if turn is not None else self._turn
            data = {"phase": phase, "turn_id": t.id if t is not None else 0,
                    "reply_id": t.reply_id if t is not None else "",
                    "branch": t.branch if t is not None else "",
                    "pending": len(self._pending)}
        try:
            self._tl.append("duplex_state", data)
        except Exception:
            pass

    def _note(self, kind: str, text: str, **extra) -> None:
        if self._tl is None:
            return
        try:
            self._tl.append("note", {"why": f"duplex: {kind}: {text[:120]}", "duplex": kind, **extra})
        except Exception:
            pass

    # -- utterance intake -----------------------------------------------------------

    def note_utterance(self, text: str, kind: str = "final", src: str = "voice",
                       event=None) -> str:
        """Feed one utterance (final transcript or typed text) into the turn state machine.

        Returns the disposition: steer | interrupt | queue | backchannel | none.
        `none` means: nothing was written to a turn -> the caller starts a fresh turn for this text.
        `partial` never classifies and never changes turn state.
        """
        raw = (text or "").strip()
        if kind == "partial":
            with self._lock:
                self.partial_buf = raw
            if raw and self._tl is not None:
                try:
                    self._tl.append("user_speech_partial", {"text": raw[:240], "src": src})
                except Exception:
                    pass
            return "none"
        if not raw:
            return "none"
        with self._lock:
            self.stats["utterances"] += 1
            turn = self._turn
            active = (turn is not None and not turn.finalized
                      and turn.phase in ("thinking", "speaking"))
            phase = turn.phase if active else "idle"
            turn_id = turn.id if turn is not None else 0
        disp = classify_rules(raw, active=active, phase=phase, src=src)
        if disp is None:
            disp = "queue" if active else "none"
            fn = self._classifier
            if fn is not None and active:
                self.stats["llm_calls"] += 1
                try:
                    r = fn(raw, {"phase": phase, "turn_id": turn_id})
                    if r in ("steer", "interrupt", "queue"):
                        disp = r
                except Exception:
                    disp = "queue"
        if not active and disp in ("steer", "interrupt", "queue"):
            disp = "none"
        self.stats[disp] = self.stats.get(disp, 0) + 1

        if disp == "backchannel":
            self._note("backchannel", raw)
            with self._lock:
                t = self._turn
                resume = bool(t is not None and t.barged and not t.finalized)
            if resume:
                self._resume_speaking(t)
            return disp
        if disp == "steer":
            self.steer(raw)
            return disp
        if disp == "queue":
            self.queue(raw, src=src, event=event)
            return disp
        if disp == "interrupt":
            self.interrupt()
            self._note("interrupt", raw)
            return disp
        self._note("new_turn", raw)
        return "none"

    # -- actions ----------------------------------------------------------------------

    def steer(self, text: str) -> bool:
        """Write a supplement into the current turn's inbox (worker posts it via live_post_frame).
        If the turn ended in between, keep the words as a queued utterance (never drop)."""
        text = (text or "").strip()
        if not text:
            return False
        now = time.monotonic()
        with self._lock:
            turn = self._turn
            if turn is None or turn.finalized or turn.phase not in ("thinking", "speaking"):
                self._pending.append({"text": text, "src": "voice", "t": now, "event": None})
                kept = self._pending
                n = len(kept)
                turn = None
            else:
                turn.inbox.put({"text": text, "t": now})
                turn.t_last = now
                n = len(self._pending)
        if turn is None:
            if self._tl is not None:
                try:
                    self._tl.append("duplex_queue", {"text": text[:120], "pending": n, "why": "steer_after_turn_end"})
                except Exception:
                    pass
            return False
        if self._tl is not None:
            try:
                self._tl.append("duplex_steer", {"reply_id": turn.reply_id, "text": text[:200]})
            except Exception:
                pass
        with self._lock:
            resume = bool(turn.barged and not turn.finalized)
        if resume:
            self._resume_speaking(turn)
        return True

    def queue(self, text: str, *, src: str = "voice", event=None) -> bool:
        """Queue an utterance behind the active turn; it is dispatched (in order) when the turn ends."""
        text = (text or "").strip()
        if not text:
            return False
        now = time.monotonic()
        with self._lock:
            self._pending.append({"text": text, "src": src, "t": now, "event": event})
            n = len(self._pending)
            t = self._turn
            phase = t.phase if (t is not None and not t.finalized) else "idle"
        if self._tl is not None:
            try:
                self._tl.append("duplex_queue", {"text": text[:120], "pending": n})
                self._tl.append("duplex_state", {"phase": phase, "turn_id": t.id if t else 0,
                                                 "reply_id": t.reply_id if t else "", "pending": n})
            except Exception:
                pass
        return True

    def requeue(self, text: str, *, src: str = "voice") -> bool:
        """Put an utterance (that could not be started right now, e.g. target branch still busy) back at the
        tail of pending and clear the drain guard so the orchestrator loop retries on its next tick."""
        text = (text or "").strip()
        if not text:
            return False
        with self._lock:
            self._pending.append({"text": text, "src": src, "t": time.monotonic(), "event": None})
            self._draining_until = 0.0
        return True

    def take_inbox(self, reply_id: str) -> list[str]:
        """Drain steer texts waiting for this reply (called by the chat worker each slice)."""
        out: list[str] = []
        with self._lock:
            turn = self._turns.get(reply_id)
            if turn is None or turn.finalized:
                return out
            while True:
                try:
                    it = turn.inbox.get_nowait()
                except Exception:
                    break
                t = it.get("text") if isinstance(it, dict) else str(it or "")
                if t:
                    out.append(t)
        return out

    def attach_handle(self, reply_id: str, handle) -> None:
        """Register the live session handle of a reply (interrupt cancels it; registered late = cancel now)."""
        if handle is None:
            return
        cancel_now = False
        with self._lock:
            turn = self._turns.get(reply_id)
            if turn is not None:
                turn.handles.append(handle)
                cancel_now = turn.interrupted
        if cancel_now and self._engine is not None:
            try:
                self._engine.cancel_live(handle)
            except Exception:
                pass

    # -- barge / interrupt -------------------------------------------------------------

    def on_barge(self) -> dict:
        """Voice layer barge signal (speech onset detected over TTS, waiting for ASR to finish).

        Stops playback NOW (tts.cancel_current), records duplex_barge, and marks the current turn
        as barged so the final transcript's classification can decide: backchannel/steer -> resume
        playback from the cut segment; interrupt -> new turn (spoken segments already kept).
        """
        now = time.monotonic()
        with self._lock:
            self.stats["barge"] += 1
            self.last_barge_t = now
            turn = self._turn
            if turn is not None:
                spoken = [s["idx"] for s in turn.segments if s.get("spoken")]
                if spoken:
                    at_seg = max(spoken)
                else:
                    at_seg = max([s["idx"] for s in turn.segments], default=0)
                turn.barged = True
                turn.barge_t = now
                turn.barge_at_seg = at_seg
            else:
                at_seg = 0
            info = {"t": round(now, 4), "reply_id": turn.reply_id if turn is not None else "",
                    "at_seg": int(at_seg)}
            self._barge = info
        # the <150ms requirement: stop the sound first, then write the record
        self._cancel_tts()
        if self._tl is not None:
            try:
                self._tl.append("duplex_barge", info)
            except Exception:
                pass
        return info

    def interrupt(self, scope: str | None = None) -> bool:
        """Abort the current turn: cancel its live generation + stop playback, keep already-spoken
        segments, emit duplex_interrupt. Returns False when no turn is active."""
        now = time.monotonic()
        with self._lock:
            turn = self._turn
            if turn is None or turn.finalized:
                return False
            turn.interrupted = True
            turn.aborted = True
            turn.phase = "idle"
            turn.finalized = False          # the worker still reports the final (aborted) reply via on_reply_end
            turn.barged = False
            handles = list(turn.handles)
            at_seg = len(turn.segments)
            spoken = [s["idx"] for s in turn.segments if s.get("spoken")]
            spoken_text = "".join(s["text"] for s in turn.segments if s.get("spoken"))
            self._turn = None
        engine = self._engine
        for h in handles:
            if engine is not None:
                try:
                    engine.cancel_live(h)
                except Exception:
                    pass
        self._cancel_tts()
        data = {"reply_id": turn.reply_id, "branch": turn.branch, "at_seg": int(at_seg),
                "spoken": spoken, "spoken_text": spoken_text[:400], "t": round(now, 4),
                "scope": scope or ""}
        if self._tl is not None:
            try:
                self._tl.append("duplex_interrupt", data)
            except Exception:
                pass
        self._emit_state("idle", None)
        return True

    def _resume_speaking(self, turn: TurnState | None) -> None:
        """Resume playback after a barge resolved to backchannel / steer: re-speak from the cut segment."""
        if turn is None or turn.finalized:
            return
        with self._lock:
            if not turn.barged:
                return
            turn.barged = False
            at = int(turn.barge_at_seg)
            segs = [s for s in turn.segments if s["idx"] >= at and s.get("final")]
        speaker = self._speaker
        if speaker is None or not segs:
            return
        for s in segs:
            try:
                speaker(s["text"], turn.reply_id, int(s["idx"]))
            except Exception:
                pass
        if self._tl is not None:
            try:
                self._tl.append("duplex_resume", {"reply_id": turn.reply_id, "from_idx": at, "n": len(segs)})
            except Exception:
                pass

    # -- reply lifecycle (called by the chat worker / main tts tracking) -------------------

    def on_reply_start(self, reply_id: str, branch: str = "") -> TurnState:
        """A brain started producing a reply: open a new turn in phase=thinking."""
        reply_id = reply_id or f"r{self._id + 1}"
        retired: TurnState | None = None
        with self._lock:
            if self._turn is not None and self._turn.reply_id != reply_id and not self._turn.finalized:
                old = self._turn
                old.aborted = True
                old.interrupted = True
                old.phase = "idle"
                retired = old
            self._id += 1
            now = time.monotonic()
            turn = TurnState(id=self._id, branch=branch or "", reply_id=reply_id, phase="thinking",
                             pending=self._pending, created_at=now, t_first=0.0, t_last=now)
            self._turn = turn
            self._draining_until = 0.0
            self._turns[reply_id] = turn
            while len(self._turns) > self.MAX_TURNS:
                k, v = next(iter(self._turns.items()))
                if v is self._turn:
                    break
                self._turns.pop(k, None)
        retired_handles = list(retired.handles) if retired is not None else []
        for h in retired_handles:
            if self._engine is not None:
                try:
                    self._engine.cancel_live(h)
                except Exception:
                    pass
        self._emit_state("thinking", turn)
        return turn

    def on_segment(self, reply_id: str, idx: int, text: str, final: bool) -> bool:
        """A reply sentence (final=True) or an in-progress revision (final=False) was produced."""
        idx = int(idx)
        changed_phase = False
        with self._lock:
            turn = self._turns.get(reply_id)
            if turn is None or turn.finalized or turn.interrupted:
                return False
            seg = turn._by_idx.get(idx)
            if seg is None:
                seg = {"idx": idx, "text": text or "", "final": bool(final), "spoken": False}
                turn._by_idx[idx] = seg
                turn.segments.append(seg)
                turn.segments.sort(key=lambda s: s["idx"])
            else:
                if text:
                    seg["text"] = text
                seg["final"] = bool(seg["final"] or final)
            now = time.monotonic()
            if final and not turn.t_first:
                turn.t_first = now
            turn.t_last = now
            if final and turn.phase == "thinking":
                turn.phase = "speaking"
                changed_phase = True
            self.stats["segments"] += 1
        if self._tl is not None:
            try:
                self._tl.append("reply_segment", {"reply_id": reply_id, "idx": idx,
                                                  "text": text or "", "final": bool(final)})
            except Exception:
                pass
        if changed_phase:
            self._emit_state("speaking", turn)
        return True

    def on_spoken(self, reply_id: str, idx: int) -> bool:
        """Playback of segment `idx` started (called by the TTS layer): mark it spoken."""
        idx = int(idx)
        changed = False
        with self._lock:
            turn = self._turns.get(reply_id)
            if turn is None:
                return False
            seg = turn._by_idx.get(idx)
            if seg is None:
                seg = {"idx": idx, "text": "", "final": True, "spoken": True}
                turn._by_idx[idx] = seg
                turn.segments.append(seg)
                turn.segments.sort(key=lambda s: s["idx"])
            seg["spoken"] = True
            turn.t_last = time.monotonic()
            if turn.phase == "thinking" and not turn.aborted:
                turn.phase = "speaking"
                changed = True
        if changed:
            self._emit_state("speaking", turn)
        return True

    def spoken_text(self, reply_id: str) -> str:
        with self._lock:
            turn = self._turns.get(reply_id)
            if turn is None:
                return ""
            return "".join(s["text"] for s in turn.segments if s.get("spoken"))

    def last_interrupted_context(self, within_s: float = 10.0) -> str:
        """Text the previous (interrupted) reply had already spoken, for the '已说到…' hand-off."""
        now = time.monotonic()
        with self._lock:
            for turn in reversed(self._turns.values()):
                if turn.interrupted and (now - turn.t_last) <= within_s:
                    said = "".join(s["text"] for s in turn.segments if s.get("spoken"))
                    if said.strip():
                        return said.strip()
                    return ""
                if not turn.interrupted and turn.finalized and (now - turn.t_last) > within_s:
                    break
        return ""

    def on_reply_end(self, reply_id: str, aborted: bool = False,
                     spoken_segments: list | None = None, **info) -> dict | None:
        """Terminal state of a reply: append the `reply` timeline event (legacy fields kept + reply_id,
        aborted, spoken_segments), close the turn (phase idle) and leave any queued utterances pending
        for drain_pending()/tick(). Returns the reply data (None when this reply was already finalized)."""
        leftover: list[str] = []
        turn: TurnState | None = None
        was_current = False
        with self._lock:
            turn = self._turns.get(reply_id)
            if turn is not None:
                if turn.finalized:
                    return None
                if aborted or turn.interrupted:
                    turn.aborted = True
                    aborted = True
                turn.finalized = True
                turn.phase = "idle"
                was_current = self._turn is turn
                if was_current:
                    self._turn = None
                # a steer that never reached the live session: keep it as a queued utterance (never drop)
                while True:
                    try:
                        it = turn.inbox.get_nowait()
                    except Exception:
                        break
                    t = it.get("text") if isinstance(it, dict) else str(it or "")
                    if t:
                        leftover.append(t)
                for t in leftover:
                    self._pending.append({"text": t, "src": "voice", "t": time.monotonic(), "event": None})
            else:
                was_current = self._turn is None
            spoken = list(spoken_segments) if spoken_segments is not None else (
                [s["idx"] for s in turn.segments if s.get("spoken")] if turn is not None else [])
            said = info.get("spoken_text")
            if said is None and turn is not None:
                said = "".join(s["text"] for s in turn.segments if s.get("spoken"))
            pending_n = len(self._pending)
            turn_id = turn.id if turn is not None else 0
            branch = turn.branch if turn is not None else ""
        data: dict = {"text": info.get("text", "") or "", "reasoning": info.get("reasoning", "") or "",
                      "to_user": info.get("to_user", "") or "", "reply_id": reply_id,
                      "aborted": bool(aborted), "spoken_segments": spoken}
        if said:
            data["spoken_text"] = str(said)[:400]
        for k in ("since_trigger_ms", "first_token_ms"):
            if info.get(k) is not None:
                data[k] = info[k]
        if info.get("action"):
            data["action"] = info["action"]
        if info.get("fallback"):
            data["fallback"] = True
        if self._tl is not None:
            try:
                self._tl.append("reply", data)
            except Exception:
                pass
        if was_current:
            self._emit_state("idle", None)
        return data

    # -- pending queue --------------------------------------------------------------------

    def drain_pending(self, limit: int = 1, force: bool = False) -> list[dict]:
        """Hand queued utterances to the on_new_turn callback as fresh turns. Only drains while no
        turn is active (a queued utterance waits for the current turn's terminal state)."""
        now = time.monotonic()
        out: list[dict] = []
        with self._lock:
            turn = self._turn
            if turn is not None and not turn.finalized and turn.phase in ("thinking", "speaking"):
                return out
            if not force and now < self._draining_until:
                return out
            while self._pending and len(out) < limit:
                out.append(self._pending.popleft())
            if out:
                self._draining_until = now + 5.0
                self.stats["drained"] += len(out)
        cb = self._on_new_turn
        for item in out:
            if cb is not None:
                try:
                    cb(item)
                except Exception:
                    pass
            if self._tl is not None:
                try:
                    self._tl.append("duplex_drain", {"text": str(item.get("text", ""))[:120],
                                                     "pending": self.pending_count()})
                except Exception:
                    pass
        return out

    def tick(self) -> None:
        """Called by the orchestrator loop each poll: dispatch the next queued utterance when idle."""
        with self._lock:
            if not self._pending:
                return
            if time.monotonic() < self._draining_until:
                return
            turn = self._turn
            if turn is not None and not turn.finalized and turn.phase in ("thinking", "speaking"):
                return
        self.drain_pending(limit=1)

    # -- introspection -----------------------------------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            t = self._turn
            return {
                "phase": t.phase if t is not None else "idle",
                "turn_id": t.id if t is not None else 0,
                "reply_id": t.reply_id if t is not None else "",
                "branch": t.branch if t is not None else "",
                "pending": len(self._pending),
                "pending_texts": [str(p.get("text", ""))[:80] for p in list(self._pending)[:5]],
                "partial": self.partial_buf,
                "barged": bool(t is not None and t.barged),
                "segments": [dict(s) for s in (t.segments if t is not None else [])],
                "inbox": t.inbox.qsize() if t is not None else 0,
                "last_barge_t": self.last_barge_t,
                "stats": dict(self.stats),
            }
