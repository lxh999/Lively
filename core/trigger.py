"""trigger.py - the trigger: decides WHEN a branch wakes up and thinks.

This is the key that resolves the "physical contradiction" of the real Skydive:
  perception is continuous (video 30fps, audio 16kHz), but decision is discrete
  (one forward pass per thought), and execution is asynchronous (keyboard/mouse
  waits for the system). The trigger bridges them: 90% of frames only update the
  timeline (cheap, no model call); only KEY events trigger a forward pass.

The trigger does NOT decide WHAT to think - that is the worker's job. It decides
WHO wakes up and at WHAT priority, so that:
  * the user's speech interrupts everything (highest priority, preempts);
  * a big screen change wakes the thinking branch;
  * a failed action wakes the execution branch to correct itself;
  * a heartbeat wakes the thinking branch to patrol (no event for a while).

Priority levels (higher wins when several fire at once):
  4 = USER      user is speaking / a command arrived  -> chat brain (对话主脑), preempts
  3 = ACTION    action result looks wrong              -> worker branch (correct)
  2 = SCREEN    significant screen change              -> coord brain (协调主脑)
  1 = HEARTBEAT nothing happened for a while           -> coord brain (patrol; gated on task mode)

The trigger is a pure decision function plus a small state machine. It reads the
timeline (to know what recently happened) and the perception signals (diff score,
speech detected), and emits Trigger events that the router dispatches to branches.

Branch names are resolved by the orchestrator at dispatch time (chat1/chat2 rotation,
worker slot assignment), so the mapping here only names the DEFAULT branch per priority.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable

from timeline import Event, Timeline


class Priority(IntEnum):
    HEARTBEAT = 1
    SCREEN = 2
    ACTION = 3
    USER = 4


# Which branch each priority wakes. THREE BRAINS + THREE WORKERS (the user's design):
#   * chat1 / chat2 (对话主脑 x2) - the front ends the user talks to. Woken by USER. The
#     orchestrator rotates between them so a long utterance split by VAD endpointing lands
#     half on one brain and half on the other (the "前半句给一个、后半句给另一个" rule).
#   * coord (协调主脑, low reasoning) - the continuous overseer of an active task. Woken by
#     SCREEN / HEARTBEAT, but ONLY while a task mode is active (the orchestrator gates this -
#     an idle desktop never makes it think). It talks to the workers ONLY: it never answers
#     the user directly. Its advice is dispatched to a worker by the orchestrator.
#   * worker1 / worker2 / worker3 (工人 x3) - all thinking disabled, all agent-capable. They
#     carry directives out (desktop GUI ops + local tools). Woken by the brains / the bridge /
#     the orchestrator - never directly by a trigger priority. Each worker owns a task slot;
#     a directive already running on a worker is never stolen by another directive.
BRANCH_BY_PRIORITY = {
    Priority.USER: "chat1",       # rotated to chat2 by the orchestrator per utterance
    Priority.SCREEN: "coord",     # low-reasoning overseer; talks to workers only
    Priority.ACTION: "worker1",   # failure correction goes to the first worker slot
    Priority.HEARTBEAT: "coord",  # patrol; gated on task mode like SCREEN
}

# The two dialogue brains, in rotation order. The orchestrator picks the next one per USER
# trigger so consecutive utterances alternate between them.
CHAT_BRANCHES = ("chat1", "chat2")

# The three worker slots, in dispatch order. A directive is assigned to the first free slot;
# a busy slot keeps its current directive until it finishes (no stealing).
WORKER_BRANCHES = ("worker1", "worker2", "worker3")


@dataclass(slots=True)
class Trigger:
    """One wake-up decision. The router consumes these and dispatches to branches."""

    priority: Priority
    branch: str
    reason: str
    events: list[Event] = field(default_factory=list)  # the events that caused this trigger
    t: float = field(default_factory=time.monotonic)
    # an explicit task handed to a specialist worker by the brain (or the fast path).
    # When set, the worker carries THIS task out instead of re-deriving it from the
    # user's raw utterance - the brain already decided what to do.
    task: str = ""
    # for a SCREEN / HEARTBEAT trigger: whether a task mode is active (the coord brain's
    # oversight target). The chat brains use this to decide whether a user utterance is
    # about the running task or a fresh directive.
    task_active: bool = False
    # a voice segment that must NOT preempt/cancel an in-flight chat answer. Set by the voice
    # path (note_voice): a long speech split by VAD endpointing arrives as several segments; the
    # first half is already being answered, and cancelling it would lose that half. The segment
    # instead queues behind the busy brain and runs when it frees up.
    no_cancel: bool = False
    # 2027-01-02 duplex: disposition decided by DuplexCoordinator.note_utterance for this utterance
    # ("none" = fresh turn, "interrupt" = preempt the in-flight turn and start a fresh one, ...).
    # None = legacy path (typed text / direct note_speech callers): unchanged behaviour.
    disposition: str | None = None


class TriggerEngine:
    """The trigger's state machine.

    Feed it perception signals (`note_screen`, `note_speech`, `note_action_result`) and
    call `poll()` on a timer; it returns the highest-priority Trigger that is due, or None.

    State it keeps:
      * last screen diff + when the last significant change was seen
      * whether the user is currently speaking (and since when)
      * the last action result (ok/fail) and how long ago
      * when the last heartbeat fired
      * whether a TASK MODE is active (coord brain oversight on - e.g. "go play TFT")

    All thresholds are constructor args so they can be tuned per scenario (desktop
    automation vs fast-paced game) without touching the logic.
    """

    def __init__(
        self,
        timeline: Timeline,
        *,
        screen_diff_threshold: float = 0.25,  # 0..1, fraction of changed pixels/blocks
        screen_change_min_gap: float = 0.1,  # seconds; debounce repeated changes (matches the ~10fps perceptible-frame gate in wire_perception)
        speech_min_duration: float = 0.25,  # seconds of speech before it counts
        heartbeat_interval: float = 3.0,  # seconds of silence before a patrol
        action_fail_grace: float = 1.5,  # seconds after a failed action to wake execution
        idle_heartbeat_limit: int = 4,  # stop patrolling after this many empty heartbeats
    ) -> None:
        self._tl = timeline
        self._lock = threading.Lock()

        self._screen_threshold = screen_diff_threshold
        self._screen_gap = screen_change_min_gap
        self._speech_min = speech_min_duration
        self._heartbeat = heartbeat_interval
        self._fail_grace = action_fail_grace
        self._idle_limit = idle_heartbeat_limit

        # state
        self._last_diff = 0.0
        self._last_significant_change = 0.0  # monotonic time of last big change
        self._pending_significant: Event | None = None  # the screen event that crossed threshold
        self._speech_start: float | None = None  # when user started speaking (None: silent)
        self._last_action_result: Event | None = None
        self._last_action_result_t = 0.0
        self._last_heartbeat = time.monotonic()
        self._pending_user: Event | None = None
        self._pending_no_cancel = False  # the pending USER trigger must not cancel an in-flight answer
        self._pending_disposition: str | None = None  # duplex disposition for the pending USER trigger
        # Utterances that arrived while one was already pending (two voice segments within one
        # poll tick, or a typed message right after speech). They queue here instead of being
        # dropped, so every utterance reaches a chat brain - the "只听半句" fix at the trigger layer.
        self._queued_user: list[tuple[Event, bool, str | None]] = []
        # consecutive heartbeats that produced no real event (user/action/screen change).
        # The coord brain otherwise loops forever on "nothing happened, what should the
        # team do?" burning engine slots; after the limit we stop patrolling until a
        # real event resets the counter.
        self._idle_heartbeats = 0
        # Task mode gate: SCREEN / HEARTBEAT only wake the coord brain while a task is
        # active (the orchestrator sets this when the user says e.g. "go play TFT").
        # An idle desktop never makes the coord brain think.
        self._task_active = False

    # -- perception feeds (called by the capture/ASR/action threads) ----------

    def note_screen(self, diff: float, event: Event | None = None) -> None:
        """A frame arrived with a diff score (0..1). If it crosses the threshold, mark a
        significant change (debounced by `screen_change_min_gap`)."""
        with self._lock:
            self._last_diff = diff
            now = time.monotonic()
            if diff >= self._screen_threshold and (now - self._last_significant_change) >= self._screen_gap:
                self._last_significant_change = now
                self._pending_significant = event
                self._idle_heartbeats = 0  # real event: resume patrolling

    def note_speech(self, speaking: bool, event: Event | None = None, *, immediate: bool = False,
                    no_cancel: bool = False, disposition: str | None = None) -> None:
        """The user started/stopped speaking. `event` is typically a user_speech event.

        `immediate=True` (typed text or a finished ASR transcript) skips the
        `speech_min_duration` debounce - the utterance is already complete.

        `no_cancel=True` marks the trigger as non-preempting (the voice path sets it): the new
        segment queues behind a busy chat brain instead of cancelling its in-flight answer.

        `disposition` (2027-01-02 duplex) is passed through to the Trigger the router consumes.
        """
        with self._lock:
            now = time.monotonic()
            if speaking:
                if self._speech_start is None:
                    self._speech_start = now - (self._speech_min if immediate else 0.0)
                    self._pending_user = event
                    self._pending_no_cancel = no_cancel
                    self._pending_disposition = disposition
                    self._idle_heartbeats = 0  # real event: resume patrolling
                elif event is not None:
                    # another utterance arrived while one is already pending: queue it instead of
                    # dropping it, so consecutive voice segments / rapid typed messages all get answered.
                    self._queued_user.append((event, no_cancel, disposition))
            else:
                self._speech_start = None
                self._pending_user = None
                self._pending_no_cancel = False
                self._pending_disposition = None

    def note_action_result(self, event: Event) -> None:
        """An action result arrived. If it looks failed, mark execution for correction."""
        with self._lock:
            self._last_action_result = event
            self._last_action_result_t = event.t
            self._idle_heartbeats = 0  # real event: resume patrolling

    # -- task mode gate -------------------------------------------------------

    def set_task_active(self, active: bool) -> None:
        """Turn the coord brain's oversight on/off. SCREEN / HEARTBEAT triggers are only
        emitted while a task is active; USER always passes through."""
        with self._lock:
            self._task_active = active
            if active:
                # a fresh task resumes patrolling immediately
                self._idle_heartbeats = 0

    @property
    def task_active(self) -> bool:
        with self._lock:
            return self._task_active

    # -- the decision ----------------------------------------------------------

    def poll(self) -> Trigger | None:
        """Return the highest-priority Trigger that is due, or None.

        Call this on a timer (e.g. every 50-100ms). It looks at all pending signals and
        picks the one that matters most right now.
        """
        with self._lock:
            now = time.monotonic()

            # 1. USER: speech is happening (or just happened) -> highest priority, preempts.
            #    The pending utterance is returned now; any extra queued utterances stay queued for
            #    the next poll tick (branch 1b re-arms them once the speech state is cleared).
            if self._speech_start is not None and (now - self._speech_start) >= self._speech_min:
                return Trigger(
                    priority=Priority.USER,
                    branch=BRANCH_BY_PRIORITY[Priority.USER],
                    reason="user is speaking",
                    events=[self._pending_user] if self._pending_user else [],
                    no_cancel=self._pending_no_cancel,
                    disposition=self._pending_disposition,
                )

            # 1b. A queued utterance whose speech state was already cleared (the previous one was
            #     consumed): re-arm it so it still gets answered instead of being stranded.
            if self._queued_user and self._speech_start is None:
                ev, nc, disp = self._queued_user.pop(0)
                self._speech_start = now - (self._speech_min if nc else 0.0)
                self._pending_user = ev
                self._pending_no_cancel = nc
                self._pending_disposition = disp
                return Trigger(
                    priority=Priority.USER,
                    branch=BRANCH_BY_PRIORITY[Priority.USER],
                    reason="user is speaking",
                    events=[ev],
                    no_cancel=nc,
                    disposition=disp,
                )

            # 2. ACTION: a recent action failed -> wake execution to correct
            if (
                self._last_action_result is not None
                and (now - self._last_action_result_t) <= self._fail_grace
                and not self._last_action_result.data.get("ok", True)
            ):
                return Trigger(
                    priority=Priority.ACTION,
                    branch=BRANCH_BY_PRIORITY[Priority.ACTION],
                    reason=f"action failed: {self._last_action_result.data.get('why', '?')}",
                    events=[self._last_action_result],
                )

            # 3. SCREEN: a significant change happened and hasn't been consumed -> wake
            #    the coord brain (only while a task is active - an idle desktop stays quiet)
            if self._pending_significant is not None:
                ev = self._pending_significant
                self._pending_significant = None  # consume it
                if not self._task_active:
                    return None
                return Trigger(
                    priority=Priority.SCREEN,
                    branch=BRANCH_BY_PRIORITY[Priority.SCREEN],
                    reason=f"screen changed (diff={self._last_diff:.2f})",
                    events=[ev],
                    task_active=True,
                )

            # 4. HEARTBEAT: nothing has happened for a while -> coord brain patrols
            #    (only while a task is active; an idle desktop never patrols)
            # Circuit-breaker: if the previous heartbeats produced no real event
            # (no user speech / action / significant screen change), the coord brain is
            # just spinning on "nothing happened, what next?" - stop patrolling after
            # `_idle_limit` empty beats so it stops burning engine slots. A real event
            # (note_speech / note_screen / note_action_result) resets the counter and
            # patrol resumes.
            if (now - self._last_heartbeat) >= self._heartbeat:
                self._last_heartbeat = now
                if not self._task_active:
                    return None
                if self._idle_heartbeats >= self._idle_limit:
                    return None  # idle-circuit open: stay silent until a real event
                self._idle_heartbeats += 1
                return Trigger(
                    priority=Priority.HEARTBEAT,
                    branch=BRANCH_BY_PRIORITY[Priority.HEARTBEAT],
                    reason="heartbeat: no events for a while",
                    events=[],
                    task_active=True,
                )

            return None

    def mark_consumed(self, trigger: Trigger) -> None:
        """Called by the router after a trigger has been dispatched, so the same
        significant change isn't re-triggered. Clears the heartbeat timer too."""
        with self._lock:
            if trigger.priority == Priority.HEARTBEAT:
                self._last_heartbeat = time.monotonic()
            elif trigger.priority == Priority.USER:
                self._speech_start = None
                self._pending_user = None
                self._pending_no_cancel = False
                self._pending_disposition = None
                # queued utterances survive: poll() re-arms the next one on the following tick.

    @property
    def last_diff(self) -> float:
        with self._lock:
            return self._last_diff