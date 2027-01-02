"""_test_duplex.py - P1 tests for 对话全双工 (core/duplex.py + workers/router/trigger/orchestrator/tts wiring).

Covers the plan's acceptance list:
  1. rule-based classification: steer / interrupt / queue / backchannel / none
  2. partial transcript: only updates partial_buf + timeline, never classifies / moves state
  3. steer -> posted into the RUNNING live session (live_post_frame), same reply_id, no new turn
  4. interrupt -> cancel_live + tts.cancel_current, spoken segments kept, fresh turn with "已说到…"
  5. queue -> dispatched automatically as a fresh turn after the current turn's terminal state
  6. backchannel -> never wakes, never interrupts (resumes a barged playback)
  7. barge -> tts.cancel_current within <150ms, duplex_barge recorded; backchannel/steer resumes
  8. one whole turn stays on ONE brain (steer/queue continuation); a NEW turn rotates

Run: C:/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe _test_duplex.py
"""

from __future__ import annotations

import sys
import threading
import time

sys.path.insert(0, ".")

from engine import MockEngine
from timeline import Timeline
from duplex import DuplexCoordinator, classify_rules, is_backchannel, is_interrupt_command
from orchestrator import Orchestrator


class FakeTTS:
    """Records say/cancel calls; reports on_spoken when a tagged segment starts playing."""

    def __init__(self, speak_delay: float = 0.0) -> None:
        self.said: list[tuple] = []
        self.cancels: list[float] = []
        self.cancel_at: float | None = None
        self._on_spoken = None
        self.speak_delay = speak_delay

    def set_on_spoken(self, fn):
        self._on_spoken = fn

    def cancel_current(self):
        self.cancels.append(time.monotonic())
        self.cancel_at = time.monotonic()

    def say(self, text, reply_id=None, idx=None):
        self.said.append((text, reply_id, idx))
        if reply_id and self._on_spoken is not None:
            self._on_spoken({"reply_id": reply_id, "idx": idx})

    def is_speaking(self):
        return False


def _events(tl, kind):
    return [e for e in tl.all() if e.kind == kind]


class _Watcher:
    """Mirror of main._watch_replies: reply_segment(final) -> tts.say; barge/interrupt -> cancel_current."""

    def __init__(self, tl, tts) -> None:
        self.tl, self.tts = tl, tts
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        seen = 0
        while not self._stop.is_set():
            for e in self.tl.all():
                if e.n <= seen:
                    continue
                seen = e.n
                if e.kind == "reply_segment" and e.data.get("final"):
                    t = (e.data.get("text") or "").strip()
                    if t:
                        self.tts.say(t, reply_id=e.data.get("reply_id"), idx=e.data.get("idx"))
                elif e.kind in ("duplex_barge", "duplex_interrupt"):
                    self.tts.cancel_current()
                elif e.kind == "reply" and not e.data.get("reply_id"):
                    t = (e.data.get("text") or "").strip()
                    if t:
                        self.tts.say(t)
            time.sleep(0.02)

    def stop(self):
        self._stop.set()


# --------------------------------------------------------------------------- 1. rules


def test_rules_four_way():
    # active turn, speaking
    assert classify_rules("还有，把颜色改成蓝色", active=True, phase="speaking") == "steer"
    assert classify_rules("顺便把窗口也调大", active=True, phase="speaking") == "steer"
    assert classify_rules("停一下", active=True, phase="speaking") == "interrupt"
    assert classify_rules("别说了，你听我说", active=True, phase="speaking") == "interrupt"
    assert classify_rules("不对，不是这个意思", active=True, phase="speaking") == "interrupt"
    assert classify_rules("今天天气怎么样", active=True, phase="speaking") == "interrupt"   # talked over = new topic
    assert classify_rules("嗯", active=True, phase="speaking") == "backchannel"
    assert classify_rules("嗯嗯", active=True, phase="thinking") == "backchannel"
    # active turn, thinking
    assert classify_rules("在记事本里", active=True, phase="thinking") == "steer"           # short follow-up
    assert classify_rules("帮我查一下明天下午的日程", active=True, phase="thinking") is None  # uncertain -> llm/queue
    assert classify_rules("还有把字体调大一点", active=True, phase="thinking") == "steer"
    # idle -> fresh turn / backchannel never wakes
    assert classify_rules("把字体调大一点", active=False) == "none"
    assert classify_rules("帮我打开记事本", active=False) == "none"
    assert classify_rules("好的", active=False) == "backchannel"
    assert classify_rules("", active=True) == "none"
    # typed text keeps legacy semantics
    assert classify_rules("别盯着了，先回答我", active=True, phase="speaking", src="text") == "interrupt"
    assert classify_rules("还有，记得用蓝色", active=True, phase="speaking", src="text") == "steer"
    assert is_backchannel("哦哦哦") and not is_backchannel("哦，我还有个问题")
    assert is_interrupt_command("先停下") and not is_interrupt_command("停车场在哪")
    print("PASS rules: steer/interrupt/queue/backchannel/none (voice + typed variants)")


# --------------------------------------------------------------------------- 2. coordinator unit


def test_coordinator_partial_and_classification():
    eng = MockEngine(responder=lambda m, s: ("", ""), latency=0.01)
    tl = Timeline()
    tts = FakeTTS()
    coord = DuplexCoordinator(tl, engine=eng)
    coord.set_tts(tts.cancel_current, lambda t, r, i: tts.say(t, reply_id=r, idx=i))

    turn = coord.on_reply_start("r1", "lively-chat1")
    coord.on_segment("r1", 0, "第一句。", True)
    coord.on_segment("r1", 1, "第二句。", True)
    coord.on_spoken("r1", 0)
    n_before = len(tl.all())

    # partial: only partial_buf + timeline event, no classification, no state change
    assert coord.note_utterance("你", kind="partial", src="voice") == "none"
    assert coord.note_utterance("你好啊", kind="partial", src="voice") == "none"
    assert coord.partial_buf == "你好啊"
    parts = _events(tl, "user_speech_partial")
    assert parts and parts[-1].data["text"] == "你好啊", parts
    assert coord.stats["utterances"] == 0, coord.stats            # partial never counted/classified
    assert coord.turn_active() and coord.current_turn() is turn
    assert len(tl.all()) == n_before + 2
    assert _events(tl, "duplex_state")[-1].data["phase"] == "speaking"

    # backchannel while active: no interrupt, no TTS cancel
    assert coord.note_utterance("嗯嗯", kind="final") == "backchannel"
    assert not tts.cancels and coord.turn_active()

    # steer goes into the inbox of the current turn (not a new turn)
    assert coord.note_utterance("还有把颜色改成蓝色", kind="final") == "steer"
    assert coord.take_inbox("r1") == ["还有把颜色改成蓝色"]
    assert coord.take_inbox("r1") == []
    assert coord.current_turn() is turn and coord.pending_count() == 0
    assert _events(tl, "duplex_steer")[-1].data["text"] == "还有把颜色改成蓝色"

    # reply end -> idle; spoken segments kept, reply event written
    end = coord.on_reply_end("r1", aborted=False, text="第一句。第二句。", to_user="hi",
                             since_trigger_ms=120, first_token_ms=40)
    assert end["reply_id"] == "r1" and end["spoken_segments"] == [0]
    assert not coord.turn_active()
    # a steer that never got consumed before the reply ended is kept as a queued utterance (never drop)
    # (r1's inbox is empty here, so nothing extra is queued)

    # queue: while the NEXT turn is still thinking (nothing speakable out yet), an independent
    # sentence waits in pending instead of interrupting the brain
    coord.on_reply_start("r1b", "lively-chat2")
    q = "帮我查一下明天下午的天气和日程安排"
    assert coord.note_utterance(q, kind="final") == "queue"
    assert coord.pending_count() == 1 and coord.current_turn().reply_id == "r1b"
    # tick while still active must NOT dispatch
    got = []
    coord.set_on_new_turn(got.append)
    coord.tick()
    assert got == [] and coord.pending_count() == 1
    coord.on_reply_end("r1b", aborted=False, text="好的。", to_user=q, since_trigger_ms=80, first_token_ms=20)
    assert not coord.turn_active() and coord.pending_count() == 1
    coord.tick()
    assert [g["text"] for g in got] == [q], got
    assert coord.pending_count() == 0
    coord.tick()
    assert len(got) == 1, "drain must not double-dispatch while the dispatched turn is starting"
    # the dispatched utterance starts a new turn -> guard clears -> next pending can drain later
    coord.on_reply_start("r3", "lively-chat1")
    assert _events(tl, "duplex_drain")
    print("PASS coordinator: partial inert, steer->inbox, queue->pending, end->drain once, backchannel idle-safe")


def test_coordinator_interrupt_keeps_spoken():
    eng = MockEngine(responder=lambda m, s: ("a" * 6000, ""), latency=0.01)
    tl = Timeline()
    tts = FakeTTS()
    coord = DuplexCoordinator(tl, engine=eng)
    coord.set_tts(tts.cancel_current, lambda t, r, i: tts.say(t, reply_id=r, idx=i))
    turn = coord.on_reply_start("r1", "lively-chat1")
    h = eng.live_start([{"role": "user", "content": "x"}], session="lively-chat1", reply_id="r1",
                       branch="lively-chat1")
    coord.attach_handle("r1", h)
    coord.on_segment("r1", 0, "已说的一句。", True)
    coord.on_segment("r1", 1, "说到一半。", True)
    coord.on_segment("r1", 2, "还没说。", True)
    coord.on_spoken("r1", 0)
    coord.on_spoken("r1", 1)

    assert coord.note_utterance("停一下", kind="final") == "interrupt"
    assert h.cancelled.is_set() and h.done.wait(0.5), "interrupt must cancel the live session"
    assert tts.cancels, "interrupt must stop playback"
    assert not coord.turn_active(), "interrupt closes the turn; new utterance becomes a fresh turn"
    assert coord.is_interrupted("r1")
    ir = _events(tl, "duplex_interrupt")[-1].data
    assert ir["reply_id"] == "r1" and ir["spoken"] == [0, 1] and ir["at_seg"] == 3, ir
    assert "已说的一句" in ir["spoken_text"]
    # late segments of the interrupted reply are ignored
    assert coord.on_segment("r1", 3, "迟到的一段。", True) is False
    # worker finalizes the aborted reply: spoken segments + spoken text kept, "已说到…" available
    end = coord.on_reply_end("r1", aborted=True, text="已说的一句。说到一半。")
    assert end and end["aborted"] is True and end["spoken_segments"] == [0, 1]
    ctx = coord.last_interrupted_context()
    assert "已说的一句。" in ctx and "还没说" not in ctx, ctx
    # a fresh turn opens on the new utterance
    coord.on_reply_start("r2", "lively-chat2")
    assert coord.turn_active() and coord.current_turn().reply_id == "r2"
    print("PASS interrupt: live cancelled + tts stopped + spoken kept + aborted reply + '已说到' context")


def test_coordinator_barge_and_resume():
    eng = MockEngine(responder=lambda m, s: ("", ""), latency=0.01)
    tl = Timeline()
    tts = FakeTTS()
    coord = DuplexCoordinator(tl, engine=eng)
    coord.set_tts(tts.cancel_current, lambda t, r, i: tts.say(t, reply_id=r, idx=i))
    coord.on_reply_start("r1", "lively-chat1")
    coord.on_segment("r1", 0, "第一句。", True)
    coord.on_segment("r1", 1, "第二句。", True)
    coord.on_spoken("r1", 0)

    t0 = time.monotonic()
    info = coord.on_barge()
    stop_latency = (tts.cancel_at - t0) * 1000 if tts.cancel_at else 9e9
    assert tts.cancels, "barge must stop playback"
    assert stop_latency < 150.0, f"barge -> cancel_current took {stop_latency:.1f}ms"
    assert info["at_seg"] == 0 and info["reply_id"] == "r1", info
    assert _events(tl, "duplex_barge")[-1].data["reply_id"] == "r1"
    assert coord.snapshot()["barged"] is True

    # user just said "嗯" (backchannel): playback resumes from the cut segment
    assert coord.note_utterance("嗯", kind="final") == "backchannel"
    assert [s[0] for s in tts.said] == ["第一句。", "第二句。"], tts.said
    assert all(s[1] == "r1" for s in tts.said)
    assert coord.snapshot()["barged"] is False
    assert _events(tl, "duplex_resume")[-1].data["from_idx"] == 0

    # barge again, this time the user supplements ("还有…") -> steer + resume
    tts.said.clear()
    coord.on_spoken("r1", 1)
    coord.on_barge()
    assert coord.note_utterance("还有记得要蓝色", kind="final") == "steer"
    assert coord.take_inbox("r1") == ["还有记得要蓝色"]
    assert [s[0] for s in tts.said] == ["第二句。"], tts.said
    print(f"PASS barge: cancel_current in {stop_latency:.2f}ms (<150ms), backchannel/steer resumes playback")


# --------------------------------------------------------------------------- 3. orchestrator end-to-end


def _mock_engine(text_for_chat: str):
    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            return (text_for_chat, "")
        if session == "lively-coord":
            return ('{"thought": "ok", "advice": ""}', "")
        return ('{"action": "none", "args": {}, "why": "mock"}', "")
    return MockEngine(responder, latency=0.01)


def _wait(pred, timeout=4.0, step=0.02):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(step)
    return False


def test_orchestrator_steer_same_reply():
    long_text = "好的，我来详细讲讲云顶之弈的玩法。" + "每一步都要先看装备再决定阵容。" * 4
    eng = _mock_engine(long_text)
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=5.0)
    tts = FakeTTS()
    orch.set_tts(tts)
    w = _Watcher(tl, tts)
    orch.start()
    try:
        time.sleep(0.15)
        orch.note_voice("请给我讲讲云顶之弈的玩法")
        assert _wait(lambda: _events(tl, "reply_segment")), "no streamed reply_segment"
        orch.note_voice("还有，记得先抢装备")
        assert _wait(lambda: _events(tl, "reply"), timeout=5.0), "no final reply"
        replies = _events(tl, "reply")
        assert len(replies) == 1, f"steer must NOT start a new turn: {len(replies)} replies"
        rep = replies[0].data
        assert rep["reply_id"].startswith("lively-chat"), rep
        assert "还有，记得先抢装备" in rep["text"], "steer supplement never reached the running reply"
        assert not rep.get("aborted")
        steers = _events(tl, "duplex_steer")
        assert len(steers) == 1 and steers[0].data["reply_id"] == rep["reply_id"]
        notes = [e.data.get("why", "") for e in _events(tl, "note")]
        assert any("chat steer -> live_post_frame ok=True" in w for w in notes), notes[-6:]
        # the reply was streamed sentence by sentence -> TTS received several final segments
        fin = [e.data for e in _events(tl, "reply_segment") if e.data.get("final")]
        assert len(fin) >= 2, fin
        # the watcher thread relays final segments to TTS asynchronously: wait until it has caught up
        assert _wait(lambda: len(tts.said) >= len(fin)), (len(tts.said), len(fin))
        assert [s[0] for s in tts.said][:len(fin)] == [d["text"] for d in fin], (tts.said, fin)
        assert all(s[1] == rep["reply_id"] for s in tts.said)
        said_idx = [s[2] for s in tts.said]
        assert said_idx == sorted(said_idx), f"segments must be spoken in order: {said_idx}"
        # spoken flags tracked via tts.on_spoken
        assert rep["spoken_segments"], rep
        print(f"PASS e2e steer: 1 reply ({len(fin)} streamed segments), supplement injected mid-generation, "
              f"same reply_id={rep['reply_id']}")
    finally:
        w.stop()
        orch.stop()


def test_orchestrator_interrupt_and_new_turn():
    long_text = "这是一段很长的回答，我会一直说下去。" * 8
    prompts = []

    def responder(messages, session):
        if session in ("lively-chat1", "lively-chat2"):
            prompts.append(str(messages[-1]["content"]))
            return (long_text, "")
        if session == "lively-coord":
            return ('{"thought": "ok", "advice": ""}', "")
        return ('{"action": "none", "args": {}, "why": "mock"}', "")

    eng = MockEngine(responder, latency=0.01)
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=5.0)
    tts = FakeTTS()
    orch.set_tts(tts)
    w = _Watcher(tl, tts)
    orch.start()
    try:
        time.sleep(0.15)
        orch.note_voice("请给我讲一个很长很长的故事")
        assert _wait(lambda: tts.said, timeout=3.0), "first sentence was never spoken"
        time.sleep(0.06)
        orch.note_voice("不对，换个话题，说说今天天气")
        assert _wait(lambda: _events(tl, "duplex_interrupt")), "no duplex_interrupt"
        assert _wait(lambda: len(_events(tl, "reply")) >= 2, timeout=6.0), \
            f"interrupted reply + fresh reply expected, got {len(_events(tl, 'reply'))}"
        ir = _events(tl, "duplex_interrupt")[0].data
        replies = _events(tl, "reply")
        old = next(r.data for r in replies if r.data.get("aborted"))
        assert old["reply_id"] == ir["reply_id"], (old.get("reply_id"), ir["reply_id"])
        assert old["text"], "aborted reply keeps what was already generated/spoken"
        assert old["spoken_segments"], "spoken segments must be kept after interrupt"
        new = next(r.data for r in replies if not r.data.get("aborted"))
        assert new["reply_id"] != old["reply_id"]
        assert tts.cancels, "interrupt must stop playback"
        # the fresh turn's prompt carries the "已说到…" hand-off context
        assert any("上一轮回复被用户打断" in p and "已播到" in p for p in prompts), prompts[-2:]
        assert orch.duplex.stats["interrupt"] >= 1
        print(f"PASS e2e interrupt: old reply aborted (spoken={old['spoken_segments']}), "
              f"fresh turn reply_id={new['reply_id']}, tts stopped, '已说到' in new prompt")
    finally:
        w.stop()
        orch.stop()


def test_orchestrator_queue_then_auto_dispatch():
    first_text = "第一回合的回答，内容比较长。" * 6
    seen_utter = []

    def responder(messages, session):
        user = str(messages[-1]["content"])
        seen_utter.append(user)
        if session in ("lively-chat1", "lively-chat2"):
            return (first_text, "")
        if session == "lively-coord":
            return ('{"thought": "ok", "advice": ""}', "")
        return ('{"action": "none", "args": {}, "why": "mock"}', "")

    eng = MockEngine(responder, latency=0.01)
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=5.0)
    tts = FakeTTS()
    orch.set_tts(tts)
    orch.start()
    try:
        time.sleep(0.15)
        orch.note_voice("请给我介绍一下云顶之弈这个游戏的基本规则")
        assert _wait(lambda: _events(tl, "reply_segment")), "no streamed segment"
        orch.note_voice("明天下午三点提醒我开会可以吗")     # uncertain while thinking -> queue
        assert orch.duplex.pending_count() == 1, orch.duplex.snapshot()
        assert _wait(lambda: len(_events(tl, "reply")) >= 2, timeout=8.0), \
            f"queued utterance was not auto-dispatched: {len(_events(tl, 'reply'))} replies"
        replies = _events(tl, "reply")
        assert len(replies) == 2
        assert not any(r.data.get("aborted") for r in replies)
        assert any("明天下午三点提醒我开会" in u for u in seen_utter), seen_utter
        assert _events(tl, "duplex_drain")
        assert orch.duplex.pending_count() == 0
        print("PASS e2e queue: queued utterance dispatched as a fresh turn after the first ended (nothing lost)")
    finally:
        orch.stop()


def test_orchestrator_backchannel_never_wakes():
    eng = _mock_engine("好的。")
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=5.0)
    orch.set_tts(FakeTTS())
    orch.start()
    try:
        time.sleep(0.15)
        orch.note_voice("嗯")
        orch.note_voice("嗯嗯")
        orch.note_voice("哦好的")
        time.sleep(0.6)
        assert not _events(tl, "reply"), "backchannel must never wake a brain"
        assert orch.duplex.pending_count() == 0
        assert orch.duplex.stats["backchannel"] == 3, orch.duplex.stats
        print("PASS e2e backchannel: 3 fillers -> no reply, no wake, no queue")
    finally:
        orch.stop()


def test_orchestrator_turn_sticks_to_one_brain_and_rotates():
    eng = _mock_engine("好的，明白了。")
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=5.0)
    orch.set_tts(FakeTTS())
    orch.start()
    try:
        time.sleep(0.15)
        orch.note_text("现在几点了")
        assert _wait(lambda: _events(tl, "reply")), "no reply 1"
        time.sleep(0.1)
        orch.note_text("再帮我看看天气")
        assert _wait(lambda: len(_events(tl, "reply")) >= 2), "no reply 2"
        states = [e.data for e in _events(tl, "duplex_state") if e.data.get("phase") == "thinking"]
        branches = [s["branch"] for s in states]
        assert branches[0] != branches[1], f"new turns should rotate across chat brains: {branches}"
        assert branches[0] in ("lively-chat1", "lively-chat2") and branches[1] in ("lively-chat1", "lively-chat2")
        print(f"PASS rotation: new turns rotate across brains {branches}")
    finally:
        orch.stop()


def test_live_degenerate_falls_back_to_chat_stream():
    """35B on basalt /v1/live/start can finish 'length' with only reasoning and zero content:
    the worker must not close the turn empty - it falls back to chat_stream with the same reply_id."""
    from engine import LiveHandle

    class EmptyLiveEngine(MockEngine):
        def live_start(self, *a, _h=LiveHandle, **k):
            h = _h(k.get("session") or "sess", reply_id=k.get("reply_id", ""), branch=k.get("branch", ""))
            h.finish = "length"
            h.reasoning.append("想了很多" * 30)
            h.mark_done()
            return h

    eng = EmptyLiveEngine(lambda m, s: ("第一句。第二句！", ""), latency=0.01)
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=5.0)
    orch.set_tts(FakeTTS())
    orch.start()
    try:
        time.sleep(0.15)
        orch.note_text("请详细介绍一下光合作用的原理")
        assert _wait(lambda: _events(tl, "reply")), "no reply after fallback"
        rep = _events(tl, "reply")[0].data
        assert rep.get("fallback") is True, rep
        assert "第一句" in rep.get("text", "") and "第二句" in rep.get("text", ""), rep
        segs = _events(tl, "reply_segment")
        assert segs and segs[0].data.get("reply_id") == rep.get("reply_id"), [s.data for s in segs]
        notes = [e.data.get("why", "") for e in _events(tl, "note")]
        assert any("no content" in n and "falling back" in n for n in notes), notes
        assert _wait(lambda: orch.duplex.snapshot().get("phase") == "idle"), orch.duplex.snapshot()
        print("PASS degenerate live -> chat_stream fallback:", rep.get("reply_id"), [s.data["text"] for s in segs])
    finally:
        orch.stop()


def test_think_stripper_split_deltas():
    from workers import _ThinkStripper
    raw = "1、2、3<think>用户改主意了</think>、4、5<thi"
    pieces = [raw[i:i + 3] for i in range(0, len(raw), 3)]
    s = _ThinkStripper()
    out = "".join(s.feed(p) for p in pieces)
    out += s.feed("nk>再来</think>、6")
    out += s.flush()
    assert out == "1、2、3、4、5、6", repr(out)
    s2 = _ThinkStripper()
    assert s2.feed("abc<thi") + s2.feed("nk>hidden") + s2.feed("</think>tail") + s2.flush() == "abctail"
    s3 = _ThinkStripper()
    assert s3.feed("a<b") + s3.feed("c") + s3.flush() == "a<bc"
    print("PASS think stripper: inline <think> spans split across deltas are dropped")


def test_live_start_body_passthrough():
    """live_start body carries max_tokens/enable_thinking/reasoning_effort; old defaults stay compatible."""
    from engine import live_start_body
    b = live_start_body([{"role": "user", "content": "hi"}], session="s1", max_tokens=4096,
                        enable_thinking=True, reasoning_effort="medium")
    assert (b["max_tokens"], b["enable_thinking"], b["reasoning_effort"], b["session"]) == (4096, True, "medium", "s1"), b
    assert b["stream"] is True and b["messages"][-1]["content"] == "hi", b
    off = live_start_body([{"role": "user", "content": "hi"}], enable_thinking=False, reasoning_effort="medium")
    assert off["enable_thinking"] is False and "reasoning_effort" not in off, off
    legacy = live_start_body([{"role": "user", "content": "hi"}])
    assert legacy["reasoning_effort"] == "low" and "enable_thinking" not in legacy and legacy["max_tokens"] == 512, legacy
    img = live_start_body([{"role": "user", "content": "what is this"}], image_b64="QUJD")
    assert isinstance(img["messages"][-1]["content"], list) and img["messages"][-1]["content"][0]["type"] == "image_url"
    print("PASS live_start_body: max_tokens/enable_thinking/reasoning_effort forwarded; defaults back-compat")


def test_chat_worker_live_passes_passthrough_args():
    """The chat brain's live turn asks basalt for thinking (enable_thinking=True + REASONING) and the full
    MAX_TOKENS budget; reply_segment -> reply still flows normally (no fallback)."""
    from workers import ChatBrainWorker

    class CaptureEngine(MockEngine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.live_calls: list[dict] = []

        def live_start(self, messages, **k):
            self.live_calls.append(dict(k))
            return super().live_start(messages, **k)

    eng = CaptureEngine(lambda m, s: ("好的，明白了。", ""), latency=0.01)
    tl = Timeline()
    orch = Orchestrator(eng, timeline=tl, heartbeat_interval=5.0)
    orch.set_tts(FakeTTS())
    orch.start()
    try:
        time.sleep(0.15)
        orch.note_text("现在几点了")
        assert _wait(lambda: _events(tl, "reply")), "no reply"
        calls = [c for c in eng.live_calls if str(c.get("session", "")).startswith("lively-chat")]
        assert calls, eng.live_calls
        c = calls[0]
        assert c["max_tokens"] == ChatBrainWorker.MAX_TOKENS, c
        assert c["enable_thinking"] is True, c
        assert c["reasoning_effort"] == ChatBrainWorker.REASONING, c
        assert c["temperature"] == 0.4, c
        assert _events(tl, "reply_segment"), "reply_segment missing"
        rep = _events(tl, "reply")[0].data
        assert not rep.get("fallback"), rep
        print("PASS chat worker live passthrough:",
              {k: c[k] for k in ("max_tokens", "enable_thinking", "reasoning_effort")})
    finally:
        orch.stop()


def main() -> None:
    test_rules_four_way()
    test_coordinator_partial_and_classification()
    test_coordinator_interrupt_keeps_spoken()
    test_coordinator_barge_and_resume()
    test_orchestrator_steer_same_reply()
    test_orchestrator_interrupt_and_new_turn()
    test_orchestrator_queue_then_auto_dispatch()
    test_orchestrator_backchannel_never_wakes()
    test_orchestrator_turn_sticks_to_one_brain_and_rotates()
    test_live_degenerate_falls_back_to_chat_stream()
    test_live_start_body_passthrough()
    test_chat_worker_live_passes_passthrough_args()
    test_think_stripper_split_deltas()
    print("ALL DUPLEX TESTS PASS")


if __name__ == "__main__":
    main()
