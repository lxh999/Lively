"""timeline.py - the shared timeline: the single source of truth for the whole Lively loop.

Paradigm A's core abstraction. Instead of "N independent requests, each prefilling its own
prompt, none seeing the others", every branch (perception / execution / thinking / dialogue)
reads and writes ONE timestamped event log. The branches talk to each other through the log
itself - no notification mechanism, no shared KV pool, no cross-slot attention. The execution
branch writes "I clicked (640,465)"; the thinking branch reads the log on its next turn and
sees it. That is the "same path" the real Skydive needs, and it costs nothing but an append.

Design rules:
  * Append-only. Events are never mutated in place; a correction is a new event that references
    the old one (so the log stays a faithful record of what actually happened, including mistakes).
  * Bounded. The log grows forever; `compact()` folds old events into a summary so the model's
    context stays within the engine's window. The summary is itself an event (kind="summary").
  * Timestamps are monotonic (time.monotonic()), never wall-clock - the log is about ORDER, not
    about the time on the wall.
  * Every event carries a `kind` so the trigger and the workers can filter by what matters.

Event kinds:
  screen        a captured frame (diff score + optional description)
  audio         an audio segment arrived (user speech or ambient)
  user_speech   ASR produced text from the user
  action        an action was dispatched (buy/click/key/...)
  action_result the outcome of an action (ok/fail + what the screen showed)
  thought       a plan / correction / observation from the thinking branch
  reply         a reply spoken or shown to the user
  summary       a compaction summary of older events
  note          anything else worth recording (errors, state changes, ...)
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Iterator


# --------------------------------------------------------------------------- event


@dataclass(slots=True)
class Event:
    """One thing that happened on the timeline.

    `t` is the monotonic timestamp (seconds since an arbitrary origin, same clock as
    time.monotonic()). `kind` classifies it. `data` is the payload - keep it small and
    structured; big blobs (frame bytes, audio) go to disk and only a handle goes here.
    """

    t: float
    kind: str
    data: dict[str, Any] = field(default_factory=dict)
    seq: int = -1  # assigned by Timeline.append; -1 until then
    n: int = -1     # monotonic append number, never reused (survives compaction/reload)

    def to_json(self) -> str:
        return json.dumps(
            {"t": round(self.t, 4), "kind": self.kind, "seq": self.seq, "n": self.n, "data": self.data},
            ensure_ascii=False,
        )

    @staticmethod
    def from_json(line: str) -> "Event":
        d = json.loads(line)
        return Event(t=d["t"], kind=d["kind"], data=d.get("data", {}), seq=d.get("seq", -1),
                     n=d.get("n", -1))


# --------------------------------------------------------------------------- timeline


class Timeline:
    """The shared, append-only, bounded event log.

    Thread-safe: perception, execution, thinking and dialogue threads all append and read
    concurrently. `append` is the hot path (called at capture rate) and must stay O(1) -
    it appends to an in-memory list and, if a path was given, to a JSONL file.

    Compaction: when the event count exceeds `max_events`, the oldest events are folded into a
    single `summary` event (by `summarizer`, a callable that turns a list of Events into a
    short string) and dropped, so `recent()` stays bounded for the model's context window.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_events: int = 4096,
        summarizer: Callable[[list[Event]], str] | None = None,
        on_append: Callable[[Event], None] | None = None,
    ) -> None:
        self._events: list[Event] = []
        self._lock = threading.Lock()
        self._path = Path(path) if path else None
        self._max_events = max_events
        self._summarizer = summarizer or _default_summarizer
        self._on_append = on_append
        # Monotonic append counter. `seq` is the in-memory index and gets reused after a
        # compaction or a reload; `n` never does, so a "speak only new events" watcher can
        # baseline on it and never replay history. Seeded from the loaded file so a restart
        # keeps counting forward instead of restarting at 0.
        self._n_next = 0
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._load_existing()

    # -- writing ---------------------------------------------------------------

    def append(self, kind: str, data: dict[str, Any] | None = None, *, t: float | None = None) -> Event:
        """Append one event. Returns it. This is the hot path - keep it cheap."""
        ev = Event(t=t if t is not None else time.monotonic(), kind=kind, data=data or {})
        with self._lock:
            ev.seq = len(self._events)
            ev.n = self._n_next
            self._n_next += 1
            self._events.append(ev)
            if self._path is not None:
                self._append_file(ev)
            if len(self._events) > self._max_events:
                self._compact_locked()
        if self._on_append is not None:
            self._on_append(ev)
        return ev

    def _append_file(self, ev: Event) -> None:
        # one line, flushed: a crash loses at most the events since the last flush, and
        # the file stays a readable record for post-hoc analysis
        with self._path.open("a", encoding="utf-8") as f:
            f.write(ev.to_json() + "\n")

    def _load_existing(self) -> None:
        if not self._path.exists():
            return
        max_n = -1
        with self._path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        ev = Event.from_json(line)
                    except (json.JSONDecodeError, KeyError):
                        continue  # a torn line from a crash; skip it
                    if ev.n > max_n:
                        max_n = ev.n
                    self._events.append(ev)
        # Continue counting from the highest number already on disk, so events appended after a
        # restart never collide with (or look "older" than) events from the previous run.
        self._n_next = max_n + 1

    def _compact_locked(self) -> None:
        """Fold the oldest half into one summary event. Called with the lock held."""
        keep = self._max_events // 2
        split = len(self._events) - keep
        old = self._events[:split]
        if not old:
            return
        summary = self._summarizer(old)
        kept = self._events[split:]
        # The summary inherits the newest `n` of the folded block so it never reads as "newer"
        # than events that were already spoken; kept events keep their own monotonic numbers.
        self._events = [Event(t=old[-1].t, kind="summary", n=old[-1].n,
                              data={"text": summary, "covered": len(old)})] + kept
        if self._path is not None:
            self._rewrite_file()

    def _rewrite_file(self) -> None:
        with self._path.open("w", encoding="utf-8") as f:
            for ev in self._events:
                f.write(ev.to_json() + "\n")

    # -- reading ---------------------------------------------------------------

    def last_n(self) -> int:
        """The monotonic number of the most recent event (-1 when empty). Baseline for watchers."""
        with self._lock:
            return self._events[-1].n if self._events else -1

    def recent(self, n: int = 64, *, kinds: set[str] | None = None) -> list[Event]:
        """The last `n` events, optionally filtered to `kinds`. For building a model prompt."""
        with self._lock:
            evs = self._events
            if kinds is not None:
                evs = [e for e in evs if e.kind in kinds]
            return evs[-n:]

    def since(self, t: float, *, kinds: set[str] | None = None) -> list[Event]:
        """Events after monotonic time `t` (exclusive). For "what happened while I was thinking"."""
        with self._lock:
            evs = [e for e in self._events if e.t > t]
            if kinds is not None:
                evs = [e for e in evs if e.kind in kinds]
            return evs

    def last(self, kind: str) -> Event | None:
        """The most recent event of `kind`, or None."""
        with self._lock:
            for e in reversed(self._events):
                if e.kind == kind:
                    return e
            return None

    def all(self) -> list[Event]:
        with self._lock:
            return list(self._events)

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)

    def snapshot(self, n: int = 64) -> str:
        """A compact text snapshot of the last `n` events, for injecting into a prompt.

        Format: one line per event, `t  kind  data`. Small enough to fit in a prompt,
        structured enough for the model to reason over.
        """
        lines = []
        for e in self.recent(n):
            data = json.dumps(e.data, ensure_ascii=False)
            if len(data) > 200:
                data = data[:197] + "..."
            lines.append(f"{e.t:.2f}  {e.kind}  {data}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- default summarizer


def _default_summarizer(old: list[Event]) -> str:
    """A cheap, offline summary: counts by kind + the last action/result pair.

    Real Lively would hand this to the model, but a compact loop must not block on a
    model call during compaction - so the default is a deterministic textual summary.
    """
    from collections import Counter

    counts = Counter(e.kind for e in old)
    parts = [f"{k}x{v}" for k, v in sorted(counts.items())]
    last_action = next((e for e in reversed(old) if e.kind == "action"), None)
    tail = ""
    if last_action is not None:
        tail = f"; last action: {json.dumps(last_action.data, ensure_ascii=False)[:120]}"
    return f"compacted {len(old)} events ({', '.join(parts)}){tail}"