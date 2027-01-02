"""router.py - the branch router: dispatches triggers to the right worker, on the right slot.

The router is the middle layer between the trigger (decides WHO/WHEN) and the workers
(decide WHAT). Its responsibilities:

  1. Map a Trigger to a branch (chat1 / chat2 / coord / worker1 / worker2 / worker3) via the
     trigger's priority -> branch mapping. The orchestrator resolves the concrete branch at
     dispatch time (chat rotation, worker slot assignment); the router just runs it.
  2. Manage each branch's engine session (a stable session id per branch, so the engine's
     conversation cache reuses that branch's prompt prefix across turns).
  3. Handle preemption: when a USER trigger arrives, BOTH chat brains' in-flight answers are
     cancelled (the user is interrupting the conversation) - but the coord brain's ongoing
     oversight is NOT touched (it keeps thinking about the running task while a chat brain
     picks up the new utterance). This is the "three brains" rule.
  4. Serialize turns per branch: a branch never runs two turns at once (its session would be
     corrupted by concurrent writes), but different branches run concurrently. A worker slot
     that is busy keeps its current directive - a new directive never steals it.

The router does NOT call the engine directly - it calls a `worker` callable it is given
for each branch, so the workers (workers.py) own the "what to think" logic and the
router owns "who runs when" logic.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from timeline import Timeline
from trigger import Trigger, Priority, BRANCH_BY_PRIORITY, CHAT_BRANCHES


@dataclass(slots=True)
class Branch:
    """One branch's runtime state: its engine session, its busy flag, its worker."""

    name: str  # "chat1" / "chat2" / "coord" / "worker1" / "worker2" / "worker3"
    session_id: str
    worker: Callable[[Trigger, Timeline], None]  # the function that runs this branch's turn
    busy: bool = False
    last_run: float = 0.0
    turns: int = 0
    cancelled: bool = False  # set when this branch's in-flight turn is preempted by a newer utterance
    live: dict | None = None  # in-flight live session handle (when this branch runs on the live path)


class Router:
    """Dispatches triggers to branches, with preemption and per-branch serialization."""

    def __init__(self, timeline: Timeline, *, engine=None) -> None:
        self._tl = timeline
        self._engine = engine  # optional: used for scoped cancel() on USER preemption
        self._branches: dict[str, Branch] = {}
        self._lock = threading.Lock()
        self._cancel = threading.Event()  # set when a USER trigger preempts a running turn
        self._running: dict[str, threading.Thread] = {}  # branch -> its currently-running thread
        # live sessions keyed by session id: a USER preemption first tries to INJECT the new utterance
        # into the branch's in-flight live session (the model sees the changed condition and its next
        # action bends naturally); only when no live session is in flight does it cancel + re-run.
        self._live: dict[str, dict] = {}
        self._live_lock = threading.Lock()
        # chat rotation state: which brain took the last USER utterance. The next one goes to
        # the OTHER brain, so a long speech split by VAD endpointing lands half on chat1 and
        # half on chat2 (the user's rule). Deterministic alternation, not busy-luck.
        self._chat_turn = -1
        # 2027-01-02 duplex: optional DuplexCoordinator. When attached, triggers carrying a
        # `disposition` are never dropped on a busy branch (they park in duplex.pending) and
        # disposition="interrupt" preempts the target branch.
        self._duplex = None

    def attach_duplex(self, duplex) -> None:
        self._duplex = duplex

    @staticmethod
    def _trigger_text(trigger: Trigger) -> str:
        ev = next((e for e in (trigger.events or []) if e.kind == "user_speech"), None)
        if ev is not None:
            return str(ev.data.get("text", "") or "")
        return str(getattr(trigger, "task", "") or "")

    def _defer_to_duplex(self, trigger: Trigger) -> bool:
        """Park an utterance that could not start now in the coordinator's pending queue (never drop)."""
        if self._duplex is None:
            return False
        text = self._trigger_text(trigger).strip()
        if not text:
            return False
        try:
            if hasattr(self._duplex, "requeue"):
                return bool(self._duplex.requeue(text, src="voice"))
            return bool(self._duplex.queue(text, src="voice"))
        except Exception:
            return False

    def register(self, name: str, worker: Callable[[Trigger, Timeline], None], *, session_id: str | None = None) -> None:
        """Register a branch with its worker function. `session_id` defaults to the branch name."""
        with self._lock:
            self._branches[name] = Branch(
                name=name,
                session_id=session_id or f"lively-{name}",
                worker=worker,
            )

    def dispatch(self, trigger: Trigger) -> bool:
        """Dispatch a trigger to its branch. Returns True if dispatched, False if the branch
        is busy and the trigger was dropped (or preempted).

        Preemption: a USER trigger cancels only the TARGET chat brain's in-flight answer (the one
        it is about to run on); the other chat brain keeps answering, and the coord brain keeps
        thinking (the user interrupting a conversation must not stop the ongoing task oversight).
        A busy worker slot keeps its directive - no stealing.
        """
        branch_name = trigger.branch
        disp = getattr(trigger, "disposition", None)
        # USER preemption: the new utterance changes the condition of whatever is in flight. When the
        # target branch has an in-flight LIVE session, inject the utterance into it instead of cancelling:
        # the engine stops the pass, appends the new condition after the tokens written so far, and the
        # reply continues - the model's next action bends to the changed condition, it is not restarted
        # ("改口不是打断重跑，是后续动作的条件变了自然拐弯"). Only when there is no live session to
        # inject into does the legacy cancel + re-run happen.
        # 2027-01-02 duplex: an utterance that already went through DuplexCoordinator carries a
        # disposition. "interrupt" = fresh turn replacing the old one -> scoped preempt (no inject).
        # "none" = fresh turn -> no preempt, and a busy branch defers to duplex.pending (never drop).
        injected = False
        legacy_preempt = False
        if trigger.priority == Priority.USER and disp is None and not trigger.no_cancel:
            injected = self._try_inject(trigger)
            if injected:
                # the utterance landed in the branch's in-flight live session: the running turn keeps
                # going with the changed condition (no re-run, no cancel), so this dispatch is done.
                return True
            legacy_preempt = True
        preempt = legacy_preempt or (trigger.priority == Priority.USER and disp == "interrupt")
        with self._lock:
            branch = self._branches.get(branch_name)
            if branch is None:
                return False

            # preemption: USER cancels only the target chat brain's in-flight call, then runs
            # immediately. The other chat brain and the coord brain are never cancelled by a user
            # utterance. A voice segment (trigger.no_cancel) never cancels anything - it just joins
            # the queue, so a long speech split by endpointing never loses the half being answered.
            if preempt:
                self._cancel.set()
                if self._engine is not None and branch.session_id:
                    try:
                        self._engine.cancel(branch.session_id)
                    except Exception:
                        pass
                # mark the target branch's own in-flight turn as cancelled (per-branch, so a newer
                # utterance on the OTHER brain never kills this one's thread before it starts).
                branch.cancelled = True

        # The target chat branch waits for its own in-flight turn to finish (bounded), then the
        # new utterance runs. Coord / worker branches run in their own threads and keep going -
        # a heartbeat model call never delays the user's reply. Wait OUTSIDE the lock (the
        # worker's finally needs it). A voice segment waits too but is never cancelled.
        if preempt:
            deadline = time.monotonic() + 2.0
            while self.is_busy(branch_name) and time.monotonic() < deadline:
                time.sleep(0.02)
            self._cancel.clear()

        with self._lock:
            branch = self._branches.get(branch_name)
            if branch is None:
                return False
            if branch.busy:
                # duplex-dispatched utterances are never dropped: park them in duplex.pending so the
                # orchestrator loop dispatches them when the branch frees up.
                if disp is not None and self._defer_to_duplex(trigger):
                    return True
                # a non-USER trigger while the branch is busy: drop it (the branch is already
                # working; the next poll will re-evaluate if it still matters). For a worker
                # slot this is the "no stealing" rule: the running directive keeps the slot.
                return False

            branch.busy = True
            branch.turns += 1
            branch.last_run = time.monotonic()
            branch.cancelled = False  # this turn starts fresh; only a newer utterance cancels it

        # run the worker in a thread so the trigger loop keeps polling
        t = threading.Thread(target=self._run_branch, args=(branch, trigger), daemon=True)
        with self._lock:
            self._running[branch_name] = t
        t.start()
        return True

    def _run_branch(self, branch: Branch, trigger: Trigger) -> None:
        """Run one branch turn, respecting preemption.

        A worker turn can raise (engine connection reset, model timeout, tool crash).
        Without an except here the exception escapes the thread's run() and Python prints
        "Exception in thread ..." - and on a PyInstaller onefile build an unhandled thread
        exception can take the whole process down, which is exactly what happened when the
        engine was swapped under a running Lively (ConnectionResetError killed the process
        and every later directive went unanswered). Catch, log to the timeline, keep serving.
        """
        try:
            with self._lock:
                if branch.cancelled:
                    return  # preempted before we even started (a newer utterance took this branch)
            branch.worker(trigger, self._tl)
        except Exception as e:  # noqa: BLE001 - a broken turn must not kill the loop
            try:
                self._tl.append("note", {
                    "why": f"branch '{branch.name}' turn failed: {type(e).__name__}: {e}"[:300],
                    "branch": branch.name,
                })
            except Exception:
                pass  # timeline itself broken; nothing more we can do
        finally:
            with self._lock:
                branch.busy = False
                self._running.pop(branch.name, None)

    def preempt(self) -> None:
        """Externally request preemption (e.g. the ASR thread detected speech)."""
        self._cancel.set()

    # -- live session registry (the "changed condition, not a restart" path) ----------

    def register_live(self, session_id: str, handle: dict) -> None:
        """A branch registered its in-flight live session. The router uses it to inject a USER
        utterance into the running reply instead of cancelling and re-running it."""
        with self._live_lock:
            self._live[session_id] = handle

    def unregister_live(self, session_id: str) -> None:
        with self._live_lock:
            self._live.pop(session_id, None)

    def _try_inject(self, trigger: Trigger) -> bool:
        """Try to inject a USER utterance into the target branch's in-flight live session. Returns True
        when the injection landed (the branch's running turn will continue with the changed condition),
        False when there is nothing to inject into (the caller falls back to cancel + re-run)."""
        branch_name = trigger.branch
        with self._lock:
            branch = self._branches.get(branch_name)
            if branch is None:
                return False
            session_id = branch.session_id
        with self._live_lock:
            handle = self._live.get(session_id)
        if handle is None or handle.get("done") is None or handle["done"].is_set():
            return False                        # no in-flight live session for this branch
        ev = next((e for e in trigger.events if e.kind == "user_speech"), None)
        text = str(ev.data.get("text", "")) if ev else str(getattr(trigger, "task", "") or "")
        if not text.strip():
            return False
        try:
            ok = self._engine.live_post_frame(handle, text)
        except Exception:
            return False
        if ok is False:
            return False                        # engine refused / session gone: fall back to cancel+rerun
        self._tl.append("note", {"why": f"router: injected into in-flight live session ({branch_name}): {text[:120]}",
                                 "branch": branch_name, "injected": True})
        return True

    @property
    def branches(self) -> dict[str, Branch]:
        with self._lock:
            return dict(self._branches)

    def is_busy(self, name: str) -> bool:
        with self._lock:
            b = self._branches.get(name)
            return b.busy if b else False

    def free_worker(self) -> str | None:
        """The first worker slot that is not busy, or None when all three are busy.

        The orchestrator uses this to assign a directive to a free slot without stealing a
        running one - the "工人之间不抢指令" rule lives here.
        """
        with self._lock:
            for name in ("worker1", "worker2", "worker3"):
                b = self._branches.get(name)
                if b is not None and not b.busy:
                    return name
            return None

    def next_chat(self) -> str:
        """The chat brain to route the next USER utterance to (chat1/chat2 rotation).

        Deterministic alternation: each call flips to the OTHER brain than the last one that
        took an utterance, so consecutive voice segments land half on chat1 and half on chat2.
        If the flipped-to brain is still busy with its previous answer, the rotation falls back
        to the other brain rather than dropping the utterance."""
        with self._lock:
            self._chat_turn ^= 1
            target = CHAT_BRANCHES[self._chat_turn]
            b = self._branches.get(target)
            if b is not None and b.busy:
                other = CHAT_BRANCHES[self._chat_turn ^ 1]
                ob = self._branches.get(other)
                if ob is not None and not ob.busy:
                    self._chat_turn ^= 1
                    return other
            return target

    def mark_chat_used(self, name: str) -> None:
        """Record that `name` just took a USER utterance (bookkeeping only; the rotation is driven by next_chat)."""
        with self._lock:
            b = self._branches.get(name)
            if b is not None:
                b.last_run = time.monotonic()

    def cancel_chat(self, name: str) -> None:
        """Cancel one chat brain's in-flight answer (scoped cancel on a USER interrupt)."""
        if self._engine is None:
            return
        with self._lock:
            b = self._branches.get(name)
            sid = b.session_id if b else None
        if sid:
            try:
                self._engine.cancel(sid)
            except Exception:
                pass